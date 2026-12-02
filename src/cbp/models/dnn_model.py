"""Modelo DNN (MLP PyTorch 2-4 camadas) sobre features tabulares padronizadas (R13).

Caracteristicas obrigatorias:
- Arquitetura MLP com 2 a 4 camadas ocultas (`Linear -> BatchNorm1d -> ReLU -> Dropout`)
  e regularizacao L2 (`weight_decay` no otimizador `AdamW`).
- `forward()` retorna exclusivamente 3 `logits` brutos na ordem canonica `("H", "D", "A")`
  para `nn.CrossEntropyLoss`. `softmax` e aplicado SOMENTE em `predict_proba()` sob
  `eval()` + `torch.no_grad()`.
- Imputador de mediana + `StandardScaler` (`TabularFeaturePreprocessor(standardize=True)`)
  ajustados estritamente no split de treino e serializados junto aos pesos (`weights_only=True`).
- Early stopping temporal interno usa apenas a cauda final do proprio conjunto de treino
  (nunca consulta bloco OOF, calibracao P1 ou teste final 2026).
- CPU obrigatorio, GPU opcional (`device="cpu" | "auto" | "cuda"`). Tolerancia numerica
  documentada para reproducibilidade com seed em CPU: `DNN_REPRODUCIBILITY_ATOL = 1e-5`
  (igualdade bit a bit entre CPU e GPU nao e exigida).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn

from cbp.eval.metrics import encode_labels
from cbp.features.tabular import TabularFeaturePreprocessor
from cbp.models.base import (
    CANONICAL_CLASSES,
    BaseMatchModel,
    ModelArtifactMetadata,
    compute_model_schema_hash,
    utc_now_iso,
)

DNN_REPRODUCIBILITY_ATOL: float = 1e-5

DEFAULT_DNN_HYPERPARAMETERS: dict[str, Any] = {
    "n_layers": 2,
    "hidden_dim": 64,
    "dropout": 0.25,
    "weight_decay": 1e-3,
    "learning_rate": 1e-3,
    "batch_size": 32,
    "max_epochs": 30,
    "patience": 5,
    "val_tail_fraction": 0.15,
    "random_state": 42,
}


def resolve_torch_device(device: str = "cpu") -> torch.device:
    """Resolve dispositivo PyTorch (CPU obrigatorio por padrao; GPU opcional)."""
    norm = device.strip().lower()
    if norm == "cpu":
        return torch.device("cpu")
    if norm == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if norm.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(f"Dispositivo '{device}' solicitado, mas CUDA nao esta disponivel.")
        return torch.device(norm)
    raise ValueError(f"Dispositivo invalido: {device!r}. Use 'cpu', 'auto' ou 'cuda'.")


def set_deterministic_seed(seed: int) -> None:
    """Fixa seed deterministica em PyTorch CPU (e CUDA se disponivel)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dnn_search_space(trial: optuna.Trial) -> dict[str, Any]:
    """Espaco de busca Bayesiana (Optuna) para hiperparametros da DNN tabular."""
    return {
        "n_layers": trial.suggest_int("n_layers", 2, 4),
        "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 3e-4, 5e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
    }


class TabularMLPNet(nn.Module):
    """MLP PyTorch 2-4 camadas ocultas com BatchNorm1d, ReLU, Dropout e cabeca de 3 logits."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: Sequence[int],
        dropout: float = 0.25,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim deve ser >= 1.")
        dims = tuple(int(d) for d in hidden_dims)
        if not (2 <= len(dims) <= 4):
            raise ValueError(f"DNN exige entre 2 e 4 camadas ocultas; recebido {len(dims)}.")
        if any(d < 1 for d in dims):
            raise ValueError(f"Dimensoes ocultas devem ser >= 1; recebido {dims}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout deve estar em [0, 1); recebido {dropout}.")

        layers: list[nn.Module] = []
        in_d = input_dim
        for out_d in dims:
            layers.append(nn.Linear(in_d, out_d))
            layers.append(nn.BatchNorm1d(out_d))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            in_d = out_d

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_d, num_classes)
        self.input_dim = input_dim
        self.hidden_dims = dims
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retorna 3 logits brutos (sem softmax) para uso com `nn.CrossEntropyLoss`."""
        return self.head(self.backbone(x))


def _build_hidden_dims(n_layers: int, hidden_dim: int) -> tuple[int, ...]:
    if not (2 <= n_layers <= 4):
        raise ValueError(f"n_layers deve estar entre 2 e 4; recebido {n_layers}.")
    dims: list[int] = []
    cur = int(hidden_dim)
    for _ in range(n_layers):
        dims.append(max(16, cur))
        cur = max(16, cur // 2)
    return tuple(dims)


class TabularDNNModel(BaseMatchModel):
    """Modelo P1 (H/D/A) baseado em MLP PyTorch com imputacao + StandardScaler no treino."""

    def __init__(
        self,
        *,
        hyperparameters: Mapping[str, Any] | None = None,
        add_missing_indicators: bool = True,
        device: str = "cpu",
        model_version: str = "dnn_p1_v1",
    ) -> None:
        merged = dict(DEFAULT_DNN_HYPERPARAMETERS)
        if hyperparameters is not None:
            merged.update(dict(hyperparameters))

        n_layers = int(merged["n_layers"])
        hidden_dim = int(merged["hidden_dim"])
        if not (2 <= n_layers <= 4):
            raise ValueError(f"n_layers deve estar entre 2 e 4; recebido {n_layers}.")

        self._hyperparameters: dict[str, Any] = merged
        self._add_missing_indicators: bool = bool(add_missing_indicators)
        self._device: torch.device = resolve_torch_device(device)
        self._default_version: str = model_version
        self._preprocessor: TabularFeaturePreprocessor = TabularFeaturePreprocessor(
            standardize=True,
            add_missing_indicators=self._add_missing_indicators,
        )
        self._net: TabularMLPNet | None = None
        self._metadata: ModelArtifactMetadata | None = None
        self._fitted: bool = False
        self._best_epoch: int = 0
        self._epochs_trained: int = 0
        self._last_train_loss: float | None = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def net(self) -> TabularMLPNet:
        if self._net is None:
            raise RuntimeError("TabularDNNModel precisa ser ajustado com fit() antes.")
        return self._net

    @property
    def preprocessor(self) -> TabularFeaturePreprocessor:
        return self._preprocessor

    @property
    def metadata(self) -> ModelArtifactMetadata:
        if self._metadata is None:
            raise RuntimeError("TabularDNNModel precisa ser ajustado com fit() antes.")
        return self._metadata

    @property
    def best_epoch(self) -> int:
        return self._best_epoch

    @property
    def epochs_trained(self) -> int:
        return self._epochs_trained

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[str | int] | np.ndarray,
        *,
        cutoff_utc: str | None = None,
        cutoff_hours: int = 24,
        model_version: str | None = None,
        schema_hash: str | None = None,
        auxiliary_xg_cutoff_utc: str | None = None,
        xg_model_version: str | None = None,
    ) -> TabularDNNModel:
        if not isinstance(X, pd.DataFrame) or len(X) == 0:
            raise ValueError("X deve ser pd.DataFrame nao vazio.")
        y_idx = encode_labels(list(y))
        if len(X) != len(y_idx):
            raise ValueError(f"Tamanho de X ({len(X)}) diverge de y ({len(y_idx)}).")
        present = set(int(v) for v in np.unique(y_idx))
        if present != {0, 1, 2}:
            raise ValueError(
                f"Treino do TabularDNNModel exige todas as 3 classes H/D/A; presentes: {sorted(present)}."
            )

        seed = int(self._hyperparameters["random_state"])
        set_deterministic_seed(seed)
        rng = np.random.default_rng(seed)

        n_samples = len(X)
        val_frac = float(self._hyperparameters.get("val_tail_fraction", 0.15))
        patience = int(self._hyperparameters.get("patience", 5))
        max_epochs = int(self._hyperparameters.get("max_epochs", 30))
        batch_size = max(2, int(self._hyperparameters.get("batch_size", 32)))
        lr = float(self._hyperparameters.get("learning_rate", 1e-3))
        weight_decay = float(self._hyperparameters.get("weight_decay", 1e-3))
        dropout = float(self._hyperparameters.get("dropout", 0.25))
        n_layers = int(self._hyperparameters.get("n_layers", 2))
        hidden_dim = int(self._hyperparameters.get("hidden_dim", 64))

        # Split temporal interno para early stopping (cauda final do proprio treino)
        use_early_stop = False
        n_val = max(4, int(round(n_samples * val_frac))) if val_frac > 0.0 else 0
        if patience > 0 and n_val >= 4 and (n_samples - n_val) >= 8:
            y_sub_tr = y_idx[:-n_val]
            if set(int(v) for v in np.unique(y_sub_tr)) == {0, 1, 2}:
                use_early_stop = True

        if use_early_stop:
            X_fit_df = X.iloc[:-n_val]
            y_fit_np = y_idx[:-n_val]
            X_es_df = X.iloc[-n_val:]
            y_es_np = y_idx[-n_val:]
        else:
            X_fit_df = X
            y_fit_np = y_idx
            X_es_df = None
            y_es_np = None

        # Imputacao + StandardScaler ajustados ESTRITAMENTE no conjunto de treino
        self._preprocessor = TabularFeaturePreprocessor(
            standardize=True,
            add_missing_indicators=self._add_missing_indicators,
        )
        X_fit_arr = self._preprocessor.fit_transform(X_fit_df).to_numpy(dtype=np.float32, copy=True)
        X_es_arr = (
            self._preprocessor.transform(X_es_df).to_numpy(dtype=np.float32, copy=True)
            if X_es_df is not None
            else None
        )

        hidden_dims = _build_hidden_dims(n_layers, hidden_dim)
        net = TabularMLPNet(
            input_dim=X_fit_arr.shape[1],
            hidden_dims=hidden_dims,
            dropout=dropout,
            num_classes=3,
        ).to(self._device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

        X_tr_t = torch.from_numpy(X_fit_arr).to(self._device)
        y_tr_t = torch.from_numpy(y_fit_np.astype(np.int64)).to(self._device)
        X_es_t = torch.from_numpy(X_es_arr).to(self._device) if X_es_arr is not None else None
        y_es_t = (
            torch.from_numpy(y_es_np.astype(np.int64)).to(self._device)
            if y_es_np is not None
            else None
        )

        n_fit = len(X_fit_arr)
        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        epochs_run = 0
        last_train_loss = float("nan")

        for epoch in range(1, max_epochs + 1):
            epochs_run = epoch
            net.train()
            perm = rng.permutation(n_fit)
            epoch_losses: list[float] = []

            for start in range(0, n_fit, batch_size):
                batch_idx = perm[start : start + batch_size]
                # BatchNorm1d requer batch >= 2 em modo train()
                if len(batch_idx) < 2:
                    continue
                idx_t = torch.from_numpy(batch_idx.astype(np.int64)).to(self._device)
                xb = X_tr_t.index_select(0, idx_t)
                yb = y_tr_t.index_select(0, idx_t)

                optimizer.zero_grad()
                logits = net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu().item()))

            if epoch_losses:
                last_train_loss = float(np.mean(epoch_losses))

            if use_early_stop and X_es_t is not None and y_es_t is not None:
                net.eval()
                with torch.no_grad():
                    val_logits = net(X_es_t)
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
        self._last_train_loss = last_train_loss

        feature_schema = tuple(str(c) for c in X.columns)
        resolved_hash = schema_hash or compute_model_schema_hash(
            classes=CANONICAL_CLASSES,
            feature_schema=feature_schema,
            cutoff_hours=cutoff_hours,
            xg_model_version=xg_model_version,
        )
        hyper_with_arch = dict(self._hyperparameters)
        hyper_with_arch["input_dim"] = int(X_fit_arr.shape[1])
        hyper_with_arch["hidden_dims"] = list(hidden_dims)
        hyper_with_arch["best_epoch"] = int(best_epoch)
        hyper_with_arch["epochs_trained"] = int(epochs_run)
        hyper_with_arch["reproducibility_atol"] = DNN_REPRODUCIBILITY_ATOL

        self._metadata = ModelArtifactMetadata(
            model_name="dnn",
            model_version=model_version or self._default_version,
            classes=CANONICAL_CLASSES,
            feature_schema=feature_schema,
            schema_hash=resolved_hash,
            cutoff_utc=cutoff_utc or utc_now_iso(),
            cutoff_hours=cutoff_hours,
            created_at=utc_now_iso(),
            hyperparameters=hyper_with_arch,
            preprocessor_state=self._preprocessor.to_dict(),
            auxiliary_xg_cutoff_utc=auxiliary_xg_cutoff_utc,
            xg_model_version=xg_model_version,
            frozen=False,
        )
        self._fitted = True
        return self

    def predict_logits(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna logits brutos (N, 3) em modo `eval()` e `torch.no_grad()`."""
        if not self._fitted or self._net is None:
            raise RuntimeError("TabularDNNModel precisa ser ajustado com fit() antes.")
        if not isinstance(X, pd.DataFrame) or len(X) == 0:
            raise ValueError("X deve ser pd.DataFrame nao vazio na predicao.")

        X_proc = self._preprocessor.transform(X).to_numpy(dtype=np.float32, copy=True)
        X_t = torch.from_numpy(X_proc).to(self._device)
        self._net.eval()
        with torch.no_grad():
            logits = self._net(X_t).detach().cpu().numpy().astype(np.float64)
        return logits

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Aplica softmax sobre logits sob `eval()` + `torch.no_grad()` retornando H/D/A."""
        logits = self.predict_logits(X)
        logits_t = torch.from_numpy(logits)
        probs = torch.softmax(logits_t, dim=1).numpy()
        return self.normalize_and_validate_proba(probs)

    def save(self, artifact_dir: Path | str) -> Path:
        """Salva pesos PyTorch (`state_dict`) e manifesto JSON com imputador/scaler."""
        if not self._fitted or self._net is None or self._metadata is None:
            raise RuntimeError("Nao e possivel salvar TabularDNNModel nao ajustado.")
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self._net.state_dict(), out_dir / "dnn_weights.pt")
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
        device: str = "cpu",
    ) -> TabularDNNModel:
        """Recarrega pesos (`weights_only=True`), imputador, StandardScaler e metadados."""
        in_dir = Path(artifact_dir)
        manifest_raw = json.loads((in_dir / "model_manifest.json").read_text(encoding="utf-8"))
        meta = ModelArtifactMetadata.from_dict(manifest_raw)
        if meta.preprocessor_state is None:
            raise ValueError("model_manifest.json da DNN nao contem preprocessor_state.")

        model = cls(
            hyperparameters=meta.hyperparameters,
            add_missing_indicators=bool(meta.preprocessor_state.get("add_missing_indicators", True)),
            device=device,
            model_version=meta.model_version,
        )
        model._preprocessor = TabularFeaturePreprocessor.from_dict(meta.preprocessor_state)
        input_dim = int(meta.hyperparameters["input_dim"])
        hidden_dims = tuple(int(d) for d in meta.hyperparameters["hidden_dims"])
        dropout = float(meta.hyperparameters["dropout"])

        net = TabularMLPNet(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            num_classes=3,
        ).to(model._device)
        state_dict = torch.load(
            in_dir / "dnn_weights.pt",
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


__all__ = [
    "DEFAULT_DNN_HYPERPARAMETERS",
    "DNN_REPRODUCIBILITY_ATOL",
    "TabularDNNModel",
    "TabularMLPNet",
    "dnn_search_space",
    "resolve_torch_device",
    "set_deterministic_seed",
]
