"""Modelo LSTM sequencial PyTorch sobre ultimas k partidas (R14).

Caracteristicas obrigatorias:
- PyTorch puro (`nn.LSTM` com `num_layers` em `{1, 2}`, `batch_first=True`, `dropout`
  inter-camadas somente quando `num_layers > 1`, `head_dropout` na cabeca densa);
  zero parametros Keras (`return_sequences`, `recurrent_dropout`).
- Selecao do ultimo timestep valido via `nn.utils.rnn.pack_padded_sequence(..., enforce_sorted=False)`.
  Partidas sem historico (`length == 0`) recebem vetor oculto `0.0` + vetor explicito
  de cobertura `[home_len / k, away_len / k]` (nunca inventa jogos, nunca falha no packing).
- `forward()` retorna 3 logits brutos na ordem canonica `("H", "D", "A")` para
  `nn.CrossEntropyLoss`; `softmax` e aplicado SOMENTE em `predict_proba()` sob
  `eval()` + `torch.no_grad()`.
- `SequentialFeatureScaler(standardize=True)` ajustado estritamente no treino ignorando
  posicoes de padding e serializado junto aos pesos (`lstm_weights.pt`, `weights_only=True`).
- Suporte a ablacao de ordem (`ablate_sequence_order`, `run_lstm_order_ablation`) para
  comparacao empirica neutra entre LSTM ordenada, LSTM sem ordem e XGBoost tabular.
- Windows: LSTM CUDA com duas camadas e dropout usa kernels ATen CUDA no forward
  de treino/inferencia, evitando falha nativa de shutdown do cuDNN (0xC0000409).
"""

from __future__ import annotations

import copy
import json
import sys
from contextlib import nullcontext
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn

from cbp.eval.leakage import FitCutoffAuditor
from cbp.eval.metrics import encode_labels
from cbp.eval.walk_forward import TemporalMatchRecord, WalkForwardHarness
from cbp.features.sequential import SequentialDataset, SequentialFeatureScaler
from cbp.models.base import (
    CANONICAL_CLASSES,
    BaseMatchModel,
    ModelArtifactMetadata,
    compute_model_schema_hash,
    utc_now_iso,
)
from cbp.models.dnn_model import resolve_torch_device, set_deterministic_seed

LSTM_REPRODUCIBILITY_ATOL: float = 1e-5

DEFAULT_LSTM_HYPERPARAMETERS: dict[str, Any] = {
    "sequence_length": 10,
    "hidden_size": 64,
    "num_layers": 1,
    "dropout": 0.2,
    "head_dropout": 0.25,
    "weight_decay": 1e-3,
    "learning_rate": 1e-3,
    "batch_size": 32,
    "max_epochs": 30,
    "patience": 5,
    "val_tail_fraction": 0.15,
    "random_state": 42,
}

AblationMode = Literal["shuffle", "reverse", "mean_pool"]


def lstm_search_space(
    trial: optuna.Trial, *, max_sequence_length: int = 10
) -> dict[str, Any]:
    """Espaco de busca Bayesiana (Optuna) para hiperparametros da LSTM sequencial."""
    seq_candidates = [k for k in (5, 10) if k <= max_sequence_length]
    if not seq_candidates:
        seq_candidates = [max(1, max_sequence_length)]
    return {
        "sequence_length": trial.suggest_categorical("sequence_length", seq_candidates),
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
        "num_layers": trial.suggest_int("num_layers", 1, 2),
        "dropout": trial.suggest_float("dropout", 0.1, 0.4),
        "head_dropout": trial.suggest_float("head_dropout", 0.1, 0.5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 3e-4, 5e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
    }


def slice_sequential_dataset(
    dataset: SequentialDataset, sequence_length: int
) -> SequentialDataset:
    """Mantem os `min(L, k)` passos validos mais recentes por lado em ordem cronologica, right-padded."""
    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 1:
        raise ValueError("sequence_length deve ser inteiro >= 1.")

    n_matches, cur_k, n_feat = dataset.shape
    if sequence_length == cur_k:
        return dataset

    n_step = n_feat // 2
    values = np.full((n_matches, sequence_length, n_feat), np.nan, dtype=np.float64)
    home_valid = np.zeros((n_matches, sequence_length), dtype=bool)
    away_valid = np.zeros((n_matches, sequence_length), dtype=bool)
    missing_mask = np.zeros((n_matches, sequence_length, n_feat), dtype=bool)
    home_lengths = np.zeros(n_matches, dtype=np.int64)
    away_lengths = np.zeros(n_matches, dtype=np.int64)

    for i in range(n_matches):
        h_len = int(dataset.home_lengths[i])
        if h_len > 0:
            take = min(h_len, sequence_length)
            start = h_len - take
            values[i, :take, :n_step] = dataset.values[i, start:h_len, :n_step]
            home_valid[i, :take] = True
            missing_mask[i, :take, :n_step] = dataset.missing_mask[i, start:h_len, :n_step]
            home_lengths[i] = take

        a_len = int(dataset.away_lengths[i])
        if a_len > 0:
            take = min(a_len, sequence_length)
            start = a_len - take
            values[i, :take, n_step:] = dataset.values[i, start:a_len, n_step:]
            away_valid[i, :take] = True
            missing_mask[i, :take, n_step:] = dataset.missing_mask[i, start:a_len, n_step:]
            away_lengths[i] = take

    padding_mask = ~(home_valid | away_valid)
    return SequentialDataset(
        match_ids=dataset.match_ids,
        values=values,
        home_valid_mask=home_valid,
        away_valid_mask=away_valid,
        padding_mask=padding_mask,
        missing_mask=missing_mask,
        home_lengths=home_lengths,
        away_lengths=away_lengths,
        feature_names=dataset.feature_names,
    )


def subset_sequential_dataset(
    dataset: SequentialDataset, match_ids: Sequence[str]
) -> SequentialDataset:
    """Seleciona linhas de `SequentialDataset` por `match_ids` na ordem exata solicitada."""
    pos_map = {mid: idx for idx, mid in enumerate(dataset.match_ids)}
    indices: list[int] = []
    for mid in match_ids:
        if mid not in pos_map:
            raise KeyError(f"match_id '{mid}' ausente no SequentialDataset.")
        indices.append(pos_map[mid])

    idx_arr = np.asarray(indices, dtype=np.int64)
    return SequentialDataset(
        match_ids=tuple(str(m) for m in match_ids),
        values=dataset.values[idx_arr].copy(),
        home_valid_mask=dataset.home_valid_mask[idx_arr].copy(),
        away_valid_mask=dataset.away_valid_mask[idx_arr].copy(),
        padding_mask=dataset.padding_mask[idx_arr].copy(),
        missing_mask=dataset.missing_mask[idx_arr].copy(),
        home_lengths=dataset.home_lengths[idx_arr].copy(),
        away_lengths=dataset.away_lengths[idx_arr].copy(),
        feature_names=dataset.feature_names,
    )


def ablate_sequence_order(
    dataset: SequentialDataset,
    *,
    mode: AblationMode = "shuffle",
    seed: int = 42,
) -> SequentialDataset:
    """Destroi a ordem temporal estritamente dentro dos passos validos de cada lado.

    Posicoes de padding e mascaras de comprimento/padding permanecem inalteradas.
    Modos suportados: `'shuffle'`, `'reverse'`, `'mean_pool'`.
    """
    if mode not in ("shuffle", "reverse", "mean_pool"):
        raise ValueError(f"Modo de ablacao invalido: {mode!r}. Use 'shuffle', 'reverse' ou 'mean_pool'.")

    rng = np.random.default_rng(seed)
    n_matches, _, n_feat = dataset.shape
    n_step = n_feat // 2

    values = dataset.values.copy()
    missing_mask = dataset.missing_mask.copy()

    for i in range(n_matches):
        for side_len, col_slice in (
            (int(dataset.home_lengths[i]), slice(0, n_step)),
            (int(dataset.away_lengths[i]), slice(n_step, n_feat)),
        ):
            if side_len <= 1:
                continue
            block = values[i, :side_len, col_slice]
            miss_block = missing_mask[i, :side_len, col_slice]
            if mode == "shuffle":
                perm = rng.permutation(side_len)
                values[i, :side_len, col_slice] = block[perm]
                missing_mask[i, :side_len, col_slice] = miss_block[perm]
            elif mode == "reverse":
                values[i, :side_len, col_slice] = block[::-1].copy()
                missing_mask[i, :side_len, col_slice] = miss_block[::-1].copy()
            else:  # mean_pool
                with np.errstate(all="ignore"):
                    col_means = np.nanmean(block, axis=0)
                values[i, :side_len, col_slice] = np.broadcast_to(col_means, block.shape).copy()
                missing_mask[i, :side_len, col_slice] = ~np.isfinite(values[i, :side_len, col_slice])

    return SequentialDataset(
        match_ids=dataset.match_ids,
        values=values,
        home_valid_mask=dataset.home_valid_mask.copy(),
        away_valid_mask=dataset.away_valid_mask.copy(),
        padding_mask=dataset.padding_mask.copy(),
        missing_mask=missing_mask,
        home_lengths=dataset.home_lengths.copy(),
        away_lengths=dataset.away_lengths.copy(),
        feature_names=dataset.feature_names,
    )


class SequenceLSTMNet(nn.Module):
    """Rede PyTorch `nn.LSTM` (1-2 camadas) + cabeca densa de 3 logits para `CrossEntropyLoss`."""

    def __init__(
        self,
        *,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        head_dropout: float = 0.25,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size deve ser >= 1.")
        if hidden_size < 1:
            raise ValueError("hidden_size deve ser >= 1.")
        if not (1 <= num_layers <= 2):
            raise ValueError(f"num_layers da LSTM deve estar em {{1, 2}}; recebido {num_layers}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout deve estar em [0, 1); recebido {dropout}.")
        if not (0.0 <= head_dropout < 1.0):
            raise ValueError(f"head_dropout deve estar em [0, 1); recebido {head_dropout}.")

        # Evita warning do PyTorch quando num_layers == 1
        inter_layer_dropout = float(dropout) if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=inter_layer_dropout,
        )
        self.head_dropout = nn.Dropout(p=float(head_dropout))
        self.head = nn.Linear(hidden_size + 2, num_classes)

        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.head_dropout_p = float(head_dropout)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        coverage: torch.Tensor,
    ) -> torch.Tensor:
        """Seleciona o ultimo timestep valido via `pack_padded_sequence` e retorna 3 logits brutos.

        Linhas com `lengths == 0` recebem estado oculto `0.0` sem falhar no packing.
        """
        batch_size = x.shape[0]
        h_last = torch.zeros((batch_size, self.hidden_size), dtype=x.dtype, device=x.device)

        nonzero_mask = lengths > 0
        if torch.any(nonzero_mask):
            x_nz = x[nonzero_mask]
            lengths_nz = lengths[nonzero_mask].to(dtype=torch.long, device="cpu")
            packed = nn.utils.rnn.pack_padded_sequence(
                x_nz, lengths_nz, batch_first=True, enforce_sorted=False
            )
            # Windows/cuDNN multilayer dropout can crash native shutdown after a
            # successful CUDA backward (0xC0000409). Keep nn.LSTM and all tensors
            # on CUDA, using ATen CUDA kernels for this affected backend path.
            # Regression covers the actual child-process exit, not just outputs.
            use_aten_cuda = (
                sys.platform == "win32" and x.is_cuda
                and self.num_layers > 1 and self.dropout > 0.0
            )
            backend = torch.backends.cudnn.flags(enabled=False) if use_aten_cuda else nullcontext()
            with backend:
                _, (h_n, _) = self.lstm(packed)
            h_last[nonzero_mask] = h_n[-1]

        combined = torch.cat([h_last, coverage], dim=1)
        return self.head(self.head_dropout(combined))


def _prepare_lstm_tensors(
    scaled_dataset: SequentialDataset, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Monta `(x, lengths, coverage)` com canais `[scaled_values || home_valid || away_valid]`."""
    n_matches, seq_len, _ = scaled_dataset.shape
    h_mask = scaled_dataset.home_valid_mask.astype(np.float32)[:, :, None]
    a_mask = scaled_dataset.away_valid_mask.astype(np.float32)[:, :, None]
    vals = scaled_dataset.values.astype(np.float32, copy=True)

    # Garante estritamente 0.0 em posicoes de padding
    n_step = vals.shape[2] // 2
    vals[:, :, :n_step] = np.where(scaled_dataset.home_valid_mask[:, :, None], vals[:, :, :n_step], 0.0)
    vals[:, :, n_step:] = np.where(scaled_dataset.away_valid_mask[:, :, None], vals[:, :, n_step:], 0.0)

    x_np = np.concatenate([vals, h_mask, a_mask], axis=2)
    lengths_np = np.maximum(scaled_dataset.home_lengths, scaled_dataset.away_lengths).astype(np.int64)
    coverage_np = np.stack(
        [
            scaled_dataset.home_lengths.astype(np.float32) / float(seq_len),
            scaled_dataset.away_lengths.astype(np.float32) / float(seq_len),
        ],
        axis=1,
    )

    x_t = torch.from_numpy(x_np).to(device)
    lengths_t = torch.from_numpy(lengths_np).to(device)
    coverage_t = torch.from_numpy(coverage_np).to(device)
    return x_t, lengths_t, coverage_t


class SequenceLSTMModel(BaseMatchModel):
    """Modelo P1 (H/D/A) baseado em LSTM PyTorch sobre `SequentialDataset`."""

    def __init__(
        self,
        *,
        hyperparameters: Mapping[str, Any] | None = None,
        device: str = "cuda",
        model_version: str = "lstm_p1_v1",
    ) -> None:
        merged = dict(DEFAULT_LSTM_HYPERPARAMETERS)
        if hyperparameters is not None:
            merged.update(dict(hyperparameters))

        num_layers = int(merged["num_layers"])
        if not (1 <= num_layers <= 2):
            raise ValueError(f"num_layers deve estar em {{1, 2}}; recebido {num_layers}.")

        self._hyperparameters: dict[str, Any] = merged
        self._device: torch.device = resolve_torch_device(device)
        self._default_version: str = model_version
        self._scaler: SequentialFeatureScaler = SequentialFeatureScaler(standardize=True)
        self._net: SequenceLSTMNet | None = None
        self._metadata: ModelArtifactMetadata | None = None
        self._fitted: bool = False
        self._best_epoch: int = 0
        self._epochs_trained: int = 0

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def net(self) -> SequenceLSTMNet:
        if self._net is None:
            raise RuntimeError("SequenceLSTMModel precisa ser ajustado com fit() antes.")
        return self._net

    @property
    def scaler(self) -> SequentialFeatureScaler:
        return self._scaler

    @property
    def metadata(self) -> ModelArtifactMetadata:
        if self._metadata is None:
            raise RuntimeError("SequenceLSTMModel precisa ser ajustado com fit() antes.")
        return self._metadata

    @property
    def best_epoch(self) -> int:
        return self._best_epoch

    @property
    def epochs_trained(self) -> int:
        return self._epochs_trained

    def fit(
        self,
        X: SequentialDataset,
        y: Sequence[str | int] | np.ndarray,
        *,
        cutoff_utc: str | None = None,
        cutoff_hours: int = 24,
        model_version: str | None = None,
        schema_hash: str | None = None,
        auxiliary_xg_cutoff_utc: str | None = None,
        xg_model_version: str | None = None,
    ) -> SequenceLSTMModel:
        if not isinstance(X, SequentialDataset) or X.shape[0] == 0:
            raise ValueError("X deve ser SequentialDataset nao vazio.")
        y_idx = encode_labels(list(y))
        if X.shape[0] != len(y_idx):
            raise ValueError(f"Tamanho de X ({X.shape[0]}) diverge de y ({len(y_idx)}).")
        present = set(int(v) for v in np.unique(y_idx))
        if present != {0, 1, 2}:
            raise ValueError(
                f"Treino do SequenceLSTMModel exige todas as 3 classes H/D/A; presentes: {sorted(present)}."
            )

        seed = int(self._hyperparameters["random_state"])
        set_deterministic_seed(seed)
        rng = np.random.default_rng(seed)

        seq_len = min(int(self._hyperparameters["sequence_length"]), X.shape[1])
        X_sliced = slice_sequential_dataset(X, seq_len)

        n_samples = X_sliced.shape[0]
        val_frac = float(self._hyperparameters.get("val_tail_fraction", 0.15))
        patience = int(self._hyperparameters.get("patience", 5))
        max_epochs = int(self._hyperparameters.get("max_epochs", 30))
        batch_size = max(1, int(self._hyperparameters.get("batch_size", 32)))
        lr = float(self._hyperparameters.get("learning_rate", 1e-3))
        weight_decay = float(self._hyperparameters.get("weight_decay", 1e-3))
        hidden_size = int(self._hyperparameters.get("hidden_size", 64))
        num_layers = int(self._hyperparameters.get("num_layers", 1))
        dropout = float(self._hyperparameters.get("dropout", 0.2))
        head_dropout = float(self._hyperparameters.get("head_dropout", 0.25))

        use_early_stop = False
        n_val = max(4, int(round(n_samples * val_frac))) if val_frac > 0.0 else 0
        if patience > 0 and n_val >= 4 and (n_samples - n_val) >= 8:
            y_sub = y_idx[:-n_val]
            if set(int(v) for v in np.unique(y_sub)) == {0, 1, 2}:
                use_early_stop = True

        if use_early_stop:
            X_fit_ds = subset_sequential_dataset(X_sliced, X_sliced.match_ids[:-n_val])
            y_fit_np = y_idx[:-n_val]
            X_es_ds = subset_sequential_dataset(X_sliced, X_sliced.match_ids[-n_val:])
            y_es_np = y_idx[-n_val:]
        else:
            X_fit_ds = X_sliced
            y_fit_np = y_idx
            X_es_ds = None
            y_es_np = None

        # Ajusta scaler exclusivamente no split de treino ignorando padding
        self._scaler = SequentialFeatureScaler(standardize=True)
        X_fit_scaled = self._scaler.fit_transform(X_fit_ds)
        X_es_scaled = self._scaler.transform(X_es_ds) if X_es_ds is not None else None

        x_tr_t, len_tr_t, cov_tr_t = _prepare_lstm_tensors(X_fit_scaled, self._device)
        y_tr_t = torch.from_numpy(y_fit_np.astype(np.int64)).to(self._device)

        if X_es_scaled is not None and y_es_np is not None:
            x_es_t, len_es_t, cov_es_t = _prepare_lstm_tensors(X_es_scaled, self._device)
            y_es_t = torch.from_numpy(y_es_np.astype(np.int64)).to(self._device)
        else:
            x_es_t = len_es_t = cov_es_t = y_es_t = None

        input_size = int(x_tr_t.shape[2])
        net = SequenceLSTMNet(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            head_dropout=head_dropout,
            num_classes=3,
        ).to(self._device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

        n_fit = X_fit_scaled.shape[0]
        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        epochs_run = 0

        for epoch in range(1, max_epochs + 1):
            epochs_run = epoch
            net.train()
            perm = rng.permutation(n_fit)

            for start in range(0, n_fit, batch_size):
                batch_idx = perm[start : start + batch_size]
                idx_t = torch.from_numpy(batch_idx.astype(np.int64)).to(self._device)
                xb = x_tr_t.index_select(0, idx_t)
                lb = len_tr_t.index_select(0, idx_t)
                cb = cov_tr_t.index_select(0, idx_t)
                yb = y_tr_t.index_select(0, idx_t)

                optimizer.zero_grad()
                logits = net(xb, lb, cb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            if use_early_stop and x_es_t is not None and len_es_t is not None and cov_es_t is not None and y_es_t is not None:
                net.eval()
                with torch.no_grad():
                    val_logits = net(x_es_t, len_es_t, cov_es_t)
                    val_loss = float(criterion(val_logits, y_es_t).cpu().item())
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(net.state_dict())
                    best_epoch = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break
            else:
                best_epoch = epoch

        if best_state is not None:
            net.load_state_dict(best_state)

        net.eval()
        self._net = net
        self._best_epoch = best_epoch
        self._epochs_trained = epochs_run

        feature_schema = tuple(X_sliced.feature_names)
        resolved_hash = schema_hash or compute_model_schema_hash(
            classes=CANONICAL_CLASSES,
            feature_schema=feature_schema,
            cutoff_hours=cutoff_hours,
            xg_model_version=xg_model_version,
        )
        hyper_with_arch = dict(self._hyperparameters)
        hyper_with_arch["sequence_length"] = int(seq_len)
        hyper_with_arch["input_size"] = int(input_size)
        hyper_with_arch["best_epoch"] = int(best_epoch)
        hyper_with_arch["epochs_trained"] = int(epochs_run)
        hyper_with_arch["reproducibility_atol"] = LSTM_REPRODUCIBILITY_ATOL

        self._metadata = ModelArtifactMetadata(
            model_name="lstm",
            model_version=model_version or self._default_version,
            classes=CANONICAL_CLASSES,
            feature_schema=feature_schema,
            schema_hash=resolved_hash,
            cutoff_utc=cutoff_utc or utc_now_iso(),
            cutoff_hours=cutoff_hours,
            created_at=utc_now_iso(),
            hyperparameters=hyper_with_arch,
            preprocessor_state=self._scaler.to_dict(),
            auxiliary_xg_cutoff_utc=auxiliary_xg_cutoff_utc,
            xg_model_version=xg_model_version,
            frozen=False,
        )
        self._fitted = True
        return self

    def predict_logits(self, X: SequentialDataset) -> np.ndarray:
        """Retorna logits brutos (N, 3) em modo `eval()` e `torch.no_grad()`."""
        if not self._fitted or self._net is None or self._metadata is None:
            raise RuntimeError("SequenceLSTMModel precisa ser ajustado com fit() antes.")
        if not isinstance(X, SequentialDataset) or X.shape[0] == 0:
            raise ValueError("X deve ser SequentialDataset nao vazio na predicao.")

        seq_len = int(self._metadata.hyperparameters["sequence_length"])
        X_sliced = slice_sequential_dataset(X, seq_len)
        X_scaled = self._scaler.transform(X_sliced)
        x_t, len_t, cov_t = _prepare_lstm_tensors(X_scaled, self._device)

        self._net.eval()
        with torch.no_grad():
            logits = self._net(x_t, len_t, cov_t).detach().cpu().numpy().astype(np.float64)
        return logits

    def predict_proba(self, X: SequentialDataset) -> np.ndarray:
        """Aplica softmax sobre logits sob `eval()` + `torch.no_grad()` retornando H/D/A."""
        logits = self.predict_logits(X)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        return self.normalize_and_validate_proba(probs)

    def save(self, artifact_dir: Path | str) -> Path:
        """Persiste pesos (`state_dict`) e manifesto JSON com `SequentialFeatureScaler`."""
        if not self._fitted or self._net is None or self._metadata is None:
            raise RuntimeError("Nao e possivel salvar SequenceLSTMModel nao ajustado.")
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self._net.state_dict(), out_dir / "lstm_weights.pt")
        (out_dir / "model_manifest.json").write_text(
            json.dumps(self._metadata.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load(
        cls,
        artifact_dir: Path | str,
        *,
        device: str = "cuda",
    ) -> SequenceLSTMModel:
        """Recarrega pesos (`weights_only=True`), scaler sequencial e metadados."""
        in_dir = Path(artifact_dir)
        manifest_raw = json.loads((in_dir / "model_manifest.json").read_text(encoding="utf-8"))
        meta = ModelArtifactMetadata.from_dict(manifest_raw)
        if meta.preprocessor_state is None:
            raise ValueError("model_manifest.json da LSTM nao contem preprocessor_state.")

        model = cls(
            hyperparameters=meta.hyperparameters,
            device=device,
            model_version=meta.model_version,
        )
        model._scaler = SequentialFeatureScaler.from_dict(meta.preprocessor_state)

        net = SequenceLSTMNet(
            input_size=int(meta.hyperparameters["input_size"]),
            hidden_size=int(meta.hyperparameters["hidden_size"]),
            num_layers=int(meta.hyperparameters["num_layers"]),
            dropout=float(meta.hyperparameters["dropout"]),
            head_dropout=float(meta.hyperparameters["head_dropout"]),
            num_classes=3,
        ).to(model._device)
        state_dict = torch.load(
            in_dir / "lstm_weights.pt",
            map_location=model._device,
            weights_only=True,
        )
        net.load_state_dict(state_dict)
        net.eval()

        model._net = net
        model._metadata = meta
        model._best_epoch = int(meta.hyperparameters.get("best_epoch", 0))
        model._epochs_trained = int(meta.hyperparameters.get("epochs_trained", 0))
        model._fitted = True
        return model


@dataclass(frozen=True, slots=True)
class SequenceAblationResult:
    """Comparacao empirica neutra nas mesmas dobras: LSTM ordenada vs sem ordem vs XGBoost."""

    ablation_mode: AblationMode
    n_oof_matches: int
    ordered_log_loss: float
    unordered_log_loss: float
    xgboost_log_loss: float
    ordered_brier: float
    unordered_brier: float
    xgboost_brier: float
    ordered_ece: float
    unordered_ece: float
    xgboost_ece: float
    order_delta_log_loss: float  # ordered - unordered (< 0 indica ganho da ordem)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ablation_mode": self.ablation_mode,
            "n_oof_matches": self.n_oof_matches,
            "ordered_log_loss": self.ordered_log_loss,
            "unordered_log_loss": self.unordered_log_loss,
            "xgboost_log_loss": self.xgboost_log_loss,
            "ordered_brier": self.ordered_brier,
            "unordered_brier": self.unordered_brier,
            "xgboost_brier": self.xgboost_brier,
            "ordered_ece": self.ordered_ece,
            "unordered_ece": self.unordered_ece,
            "xgboost_ece": self.xgboost_ece,
            "order_delta_log_loss": self.order_delta_log_loss,
        }


def run_lstm_order_ablation(
    *,
    records: Sequence[TemporalMatchRecord],
    harness: WalkForwardHarness,
    sequential_dataset: SequentialDataset,
    tabular_df: pd.DataFrame,
    labels_by_id: Mapping[str, str],
    ablation_mode: AblationMode = "shuffle",
    lstm_params: Mapping[str, Any] | None = None,
    xgb_params: Mapping[str, Any] | None = None,
    device: str = "cuda",
    seed: int = 42,
    fit_auditor: FitCutoffAuditor | None = None,
) -> SequenceAblationResult:
    """Executa ablacao de ordem nas mesmas dobras externas walk-forward (sem exigir ganho)."""
    from cbp.models.tuning import TuningBudget, run_nested_temporal_oof
    from cbp.models.xgboost_model import XGBoostMatchModel

    unordered_ds = ablate_sequence_order(sequential_dataset, mode=ablation_mode, seed=seed)
    base_lstm_params = dict(lstm_params or {"max_epochs": 10, "patience": 3, "hidden_size": 32})
    base_lstm_params["random_state"] = seed
    base_xgb_params = dict(xgb_params or {"n_estimators": 20, "max_depth": 3})
    base_xgb_params["random_state"] = seed

    def _seq_builder(ds: SequentialDataset):
        def _build(
            train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
        ) -> tuple[SequentialDataset, list[str], SequentialDataset, list[str]]:
            return (
                subset_sequential_dataset(ds, train_ids),
                [labels_by_id[m] for m in train_ids],
                subset_sequential_dataset(ds, val_ids),
                [labels_by_id[m] for m in val_ids],
            )

        return _build

    def _tab_builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        return (
            tabular_df.loc[list(train_ids)],
            [labels_by_id[m] for m in train_ids],
            tabular_df.loc[list(val_ids)],
            [labels_by_id[m] for m in val_ids],
        )

    fixed_space = lambda _trial: {}
    budget = TuningBudget(n_trials=1, seed=seed)

    res_ord = run_nested_temporal_oof(
        records=records,
        harness=harness,
        fold_data_builder=_seq_builder(sequential_dataset),
        model_factory=lambda p: SequenceLSTMModel(hyperparameters={**base_lstm_params, **p}, device=device),
        search_space=fixed_space,
        default_params=base_lstm_params,
        model_name="lstm_ordered",
        budget=budget,
        fit_auditor=fit_auditor,
    )
    res_unord = run_nested_temporal_oof(
        records=records,
        harness=harness,
        fold_data_builder=_seq_builder(unordered_ds),
        model_factory=lambda p: SequenceLSTMModel(hyperparameters={**base_lstm_params, **p}, device=device),
        search_space=fixed_space,
        default_params=base_lstm_params,
        model_name="lstm_unordered",
        budget=budget,
        fit_auditor=fit_auditor,
    )
    res_xgb = run_nested_temporal_oof(
        records=records,
        harness=harness,
        fold_data_builder=_tab_builder,
        model_factory=lambda p: XGBoostMatchModel(hyperparameters={**base_xgb_params, **p}),
        search_space=fixed_space,
        default_params=base_xgb_params,
        model_name="xgboost_tabular",
        budget=budget,
        fit_auditor=fit_auditor,
    )

    return SequenceAblationResult(
        ablation_mode=ablation_mode,
        n_oof_matches=len(res_ord.oof_match_ids),
        ordered_log_loss=res_ord.overall_metrics.log_loss,
        unordered_log_loss=res_unord.overall_metrics.log_loss,
        xgboost_log_loss=res_xgb.overall_metrics.log_loss,
        ordered_brier=res_ord.overall_metrics.brier_score,
        unordered_brier=res_unord.overall_metrics.brier_score,
        xgboost_brier=res_xgb.overall_metrics.brier_score,
        ordered_ece=res_ord.overall_metrics.ece,
        unordered_ece=res_unord.overall_metrics.ece,
        xgboost_ece=res_xgb.overall_metrics.ece,
        order_delta_log_loss=res_ord.overall_metrics.log_loss - res_unord.overall_metrics.log_loss,
    )


__all__ = [
    "AblationMode",
    "DEFAULT_LSTM_HYPERPARAMETERS",
    "LSTM_REPRODUCIBILITY_ATOL",
    "SequenceAblationResult",
    "SequenceLSTMModel",
    "SequenceLSTMNet",
    "ablate_sequence_order",
    "lstm_search_space",
    "run_lstm_order_ablation",
    "slice_sequential_dataset",
    "subset_sequential_dataset",
]
