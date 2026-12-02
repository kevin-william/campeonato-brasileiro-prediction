"""Stacking (Regressao Logistica Multinomial) e baselines de combinacao OOF (R16).

Garantias:
- Meta-aprendiz recebe EXCLUSIVAMENTE as probabilidades OOF (`3 * n_models` colunas na
  ordem canonica `H/D/A`); colunas brutas de features levantam `ValueError`.
- Selecao de regularizacao `C` (stacking) e pesos no simplex (`WeightedAverageEnsemble`)
  ocorre estritamente via validacao temporal interna expanding-window sobre OOF
  pre-calibracao (nunca reporta metrica in-sample como generalizacao e bloqueia
  calibracao P1 / temporada 2026).
- Comparacao fora da amostra contra `TrainFrequencyBaseline`, `XGBoost` sozinho,
  media simples e media ponderada — preservando universo global e intersecao pareada
  com odds de mercado via `evaluate_with_market_benchmark(...)`.
- Serializacao JSON pura (`to_dict` / `from_dict`, zero pickle) com nota explicita de
  nao causalidade nos coeficientes.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cbp.domain import MarketOdds
from cbp.eval.metrics import (
    CLASSES,
    ClassificationMetrics,
    MarketComparisonReport,
    TrainFrequencyBaseline,
    encode_labels,
    evaluate_classification,
    evaluate_with_market_benchmark,
    multiclass_log_loss,
    validate_probabilities,
)
from cbp.eval.walk_forward import TemporalSplitError
from cbp.models.base import CANONICAL_CLASSES
from cbp.models.dnn_model import resolve_torch_device
from cbp.models.oof import hash_match_ids, prob_columns_for_model

DEFAULT_C_GRID: tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

NON_CAUSAL_COEFFICIENTS_NOTE = (
    "Coeficientes da regressao logistica multinomial representam pesos empiricos de combinacao "
    "sobre probabilidades OOF dos modelos base, nao efeitos causais."
)

_ALLOWED_OOF_META_COLS: frozenset[str] = frozenset(
    {
        "match_id",
        "season",
        "kickoff_utc",
        "fold_id",
        "cutoff_utc",
        "auxiliary_xg_cutoff_utc",
        "y_true",
        "train_ids_sha256",
        "tuning_ids_sha256",
        "aux_xg_ids_sha256",
    }
)


def _cuda_tensor(values: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float64, device=resolve_torch_device("cuda"))


def _cuda_logistic_predict(X: np.ndarray, coef: np.ndarray, intercept: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits = _cuda_tensor(X) @ _cuda_tensor(coef).T + _cuda_tensor(intercept)
        return torch.softmax(logits, dim=1).cpu().numpy()


@dataclass(frozen=True)
class _CudaLogisticFit:
    coef_: np.ndarray
    intercept_: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _cuda_logistic_predict(X, self.coef_, self.intercept_)


def extract_oof_probability_matrix(
    oof_df: pd.DataFrame,
    model_names: Sequence[str],
    *,
    allow_oof_metadata_cols: bool = True,
) -> np.ndarray:
    """Extrai exclusivamente as `3 * len(model_names)` colunas OOF em ordem canonica H/D/A.

    Rejeita explicitamente qualquer coluna de feature bruta (nao-OOF) para impedir que o
    meta-aprendiz reaprenda features originais.
    """
    if not model_names:
        raise ValueError("model_names nao pode ser vazio.")
    if len(oof_df) == 0:
        raise ValueError("oof_df nao pode ser vazio.")

    expected_prob_cols: list[str] = []
    for name in model_names:
        expected_prob_cols.extend(prob_columns_for_model(name))

    missing = [c for c in expected_prob_cols if c not in oof_df.columns]
    if missing:
        raise ValueError(f"Colunas OOF ausentes para o meta-aprendiz: {missing}.")

    allowed = set(expected_prob_cols)
    if allow_oof_metadata_cols:
        allowed |= _ALLOWED_OOF_META_COLS

    unexpected = [
        str(c)
        for c in oof_df.columns
        if str(c) not in allowed and not (allow_oof_metadata_cols and str(c).endswith("_sha256"))
    ]
    if unexpected:
        raise ValueError(
            f"Colunas nao-OOF (features brutas) proibidas na entrada do meta-aprendiz: {unexpected}."
        )

    blocks: list[np.ndarray] = []
    for name in model_names:
        cols = list(prob_columns_for_model(name))
        arr = oof_df[cols].to_numpy(dtype=np.float64, copy=False)
        validate_probabilities(arr, n_expected=len(oof_df), atol=1e-6)
        blocks.append(arr)

    return np.hstack(blocks)


def assert_pre_calibration_oof(
    oof_df: pd.DataFrame,
    *,
    forbidden_match_ids: Iterable[str] = (),
    forbidden_seasons: Iterable[int] = (2026,),
    calibration_cutoff_utc: datetime | None = None,
) -> None:
    """Garante que `oof_df` nao contem linhas da calibracao P1 nem da temporada 2026."""
    forb_ids = {str(m) for m in forbidden_match_ids}
    if forb_ids and "match_id" in oof_df.columns:
        overlap = sorted(set(oof_df["match_id"].astype(str)) & forb_ids)
        if overlap:
            raise TemporalSplitError(
                f"Vazamento no treino do meta-aprendiz: IDs proibidos presentes ({overlap[:5]})."
            )

    forb_seasons = {int(s) for s in forbidden_seasons}
    if forb_seasons and "season" in oof_df.columns:
        bad_seasons = sorted(set(int(s) for s in oof_df["season"]) & forb_seasons)
        if bad_seasons:
            raise TemporalSplitError(
                f"Vazamento no treino do meta-aprendiz: temporadas proibidas presentes ({bad_seasons})."
            )

    if calibration_cutoff_utc is not None and "kickoff_utc" in oof_df.columns:
        for raw_ts in oof_df["kickoff_utc"]:
            ts = datetime.fromisoformat(str(raw_ts))
            if ts >= calibration_cutoff_utc:
                raise TemporalSplitError(
                    f"Vazamento no treino do meta-aprendiz: kickoff_utc {ts.isoformat()} "
                    f">= calibration_cutoff_utc {calibration_cutoff_utc.isoformat()}."
                )


def build_meta_temporal_splits(
    oof_df: pd.DataFrame,
    *,
    n_splits: int = 3,
    min_train_rows: int = 20,
    gap_rows: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Constroi splits expanding-window cronologicos sobre `oof_df` sem dividir `kickoff_utc` iguais."""
    n = len(oof_df)
    if n < min_train_rows + 3:
        return []

    if "kickoff_utc" in oof_df.columns:
        ts_series = oof_df["kickoff_utc"].astype(str).tolist()
    else:
        ts_series = [f"{i:09d}" for i in range(n)]

    # Agrupa indices contiguos de mesmo kickoff_utc
    groups: list[list[int]] = []
    for idx, ts in enumerate(ts_series):
        if groups and ts_series[groups[-1][0]] == ts:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    # Encontra primeiro grupo cujo prefixo tem >= min_train_rows
    cum = 0
    first_val_g: int | None = None
    for g_idx, grp in enumerate(groups):
        if cum >= min_train_rows:
            first_val_g = g_idx
            break
        cum += len(grp)

    if first_val_g is None or first_val_g >= len(groups):
        return []

    rem_groups = groups[first_val_g:]
    n_blocks = min(max(1, n_splits), len(rem_groups))
    # Particiona grupos restantes em n_blocks blocos contiguos
    block_sizes = [len(rem_groups) // n_blocks + (1 if i < len(rem_groups) % n_blocks else 0) for i in range(n_blocks)]

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    ptr = first_val_g
    for b_size in block_sizes:
        val_groups = groups[ptr : ptr + b_size]
        val_idx = np.asarray([i for g in val_groups for i in g], dtype=np.int64)
        train_end = max(0, int(val_idx[0]) - gap_rows)
        train_idx = np.arange(0, train_end, dtype=np.int64)
        if len(train_idx) >= min_train_rows and len(val_idx) >= 1:
            splits.append((train_idx, val_idx))
        ptr += b_size

    return splits


class StackedEnsemble:
    """Meta-aprendiz de stacking via Regressao Logistica Multinomial sobre probabilidades OOF."""

    def __init__(
        self,
        *,
        model_names: Sequence[str],
        c_grid: Sequence[float] = DEFAULT_C_GRID,
        n_temporal_splits: int = 3,
        min_train_rows: int = 20,
        seed: int = 42,
    ) -> None:
        if not model_names:
            raise ValueError("model_names nao pode ser vazio.")
        self._model_names: tuple[str, ...] = tuple(str(m) for m in model_names)
        self._c_grid: tuple[float, ...] = tuple(float(c) for c in c_grid)
        self._n_temporal_splits = int(n_temporal_splits)
        self._min_train_rows = int(min_train_rows)
        self._seed = int(seed)

        self._coef: np.ndarray | None = None  # shape (3, 3 * n_models)
        self._intercept: np.ndarray | None = None  # shape (3,)
        self._selected_c: float | None = None
        self._c_selection_scores: dict[str, float] = {}
        self._train_oof_ids_sha256: str | None = None
        self._frozen: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._coef is not None and self._intercept is not None

    @property
    def model_names(self) -> tuple[str, ...]:
        return self._model_names

    @property
    def classes(self) -> tuple[str, str, str]:
        return CANONICAL_CLASSES

    @property
    def coefficients(self) -> np.ndarray:
        if self._coef is None:
            raise RuntimeError("StackedEnsemble precisa ser ajustado com fit() antes.")
        return self._coef.copy()

    @property
    def intercept(self) -> np.ndarray:
        if self._intercept is None:
            raise RuntimeError("StackedEnsemble precisa ser ajustado com fit() antes.")
        return self._intercept.copy()

    @property
    def selected_c(self) -> float:
        if self._selected_c is None:
            raise RuntimeError("StackedEnsemble precisa ser ajustado com fit() antes.")
        return self._selected_c

    @property
    def c_selection_scores(self) -> dict[str, float]:
        return dict(self._c_selection_scores)

    def coefficients_table(self) -> dict[str, Any]:
        """Retorna tabela legivel de coeficientes com aviso explicito de nao causalidade."""
        coef = self.coefficients
        feature_cols: list[str] = []
        for name in self._model_names:
            feature_cols.extend(prob_columns_for_model(name))
        rows: dict[str, dict[str, float]] = {}
        for cls_idx, cls_name in enumerate(CANONICAL_CLASSES):
            rows[cls_name] = {
                col: float(coef[cls_idx, j]) for j, col in enumerate(feature_cols)
            }
        return {
            "classes": list(CANONICAL_CLASSES),
            "feature_columns": feature_cols,
            "coefficients": rows,
            "intercept": {cls: float(self.intercept[i]) for i, cls in enumerate(CANONICAL_CLASSES)},
            "selected_c": self.selected_c,
            "non_causal_note": NON_CAUSAL_COEFFICIENTS_NOTE,
        }

    def freeze(self) -> None:
        self._frozen = True

    def _fit_logreg(self, X: np.ndarray, y_idx: np.ndarray, c_val: float) -> _CudaLogisticFit:
        """Minimiza NLL multinomial + L2 exclusivamente em CUDA, sem penalizar intercepto.

        A escala CE(mean) + ||W||²/(2*C*N) preserva a parametrizacao de C do
        estimador multinomial anterior. Inicializacao zero torna o problema
        convexo deterministico sem consumir o estado aleatorio dos modelos base.
        """
        if not np.isfinite(c_val) or c_val <= 0:
            raise ValueError("C deve ser finito e positivo.")
        x_t = _cuda_tensor(X)
        y_t = torch.as_tensor(y_idx, dtype=torch.long, device=x_t.device)
        coef = torch.zeros((3, X.shape[1]), dtype=torch.float64, device=x_t.device, requires_grad=True)
        intercept = torch.zeros(3, dtype=torch.float64, device=x_t.device, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [coef, intercept], max_iter=500, tolerance_grad=1e-8,
            tolerance_change=1e-12, line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(x_t @ coef.T + intercept, y_t)
            loss = loss + coef.square().sum() / (2.0 * float(c_val) * len(X))
            if not torch.isfinite(loss):
                raise ValueError("Otimizacao CUDA do stacking produziu perda nao finita.")
            loss.backward()
            return loss

        optimizer.step(closure)
        return _CudaLogisticFit(coef.detach().cpu().numpy(), intercept.detach().cpu().numpy())

    def fit(
        self,
        oof_df: pd.DataFrame,
        y_true: Sequence[str | int] | None = None,
        *,
        forbidden_match_ids: Iterable[str] = (),
        forbidden_seasons: Iterable[int] = (2026,),
        calibration_cutoff_utc: datetime | None = None,
    ) -> StackedEnsemble:
        """Seleciona `C` via validacao temporal interna e ajusta regressao logistica multinomial."""
        if self._frozen:
            raise RuntimeError("Meta-aprendiz congelado: refit proibido.")
        assert_pre_calibration_oof(
            oof_df,
            forbidden_match_ids=forbidden_match_ids,
            forbidden_seasons=forbidden_seasons,
            calibration_cutoff_utc=calibration_cutoff_utc,
        )
        X = extract_oof_probability_matrix(oof_df, self._model_names)
        raw_y = list(y_true) if y_true is not None else oof_df["y_true"].astype(str).tolist()
        y_idx = encode_labels(raw_y)
        if set(int(v) for v in np.unique(y_idx)) != {0, 1, 2}:
            raise ValueError("StackedEnsemble exige as 3 classes H/D/A no conjunto OOF de treino.")

        splits = build_meta_temporal_splits(
            oof_df,
            n_splits=self._n_temporal_splits,
            min_train_rows=self._min_train_rows,
        )

        c_scores: dict[str, float] = {}
        if splits:
            best_c = self._c_grid[0]
            best_loss = float("inf")
            for c_val in self._c_grid:
                fold_losses: list[float] = []
                for tr_idx, va_idx in splits:
                    y_tr = y_idx[tr_idx]
                    if set(int(v) for v in np.unique(y_tr)) != {0, 1, 2}:
                        continue
                    clf = self._fit_logreg(X[tr_idx], y_tr, c_val)
                    probs = validate_probabilities(clf.predict_proba(X[va_idx]), atol=1e-6)
                    fold_losses.append(multiclass_log_loss(y_idx[va_idx], probs))
                if fold_losses:
                    mean_loss = float(np.mean(fold_losses))
                    c_scores[str(c_val)] = mean_loss
                    if mean_loss < best_loss:
                        best_loss = mean_loss
                        best_c = c_val
            chosen_c = best_c
        else:
            chosen_c = 1.0 if 1.0 in self._c_grid else self._c_grid[len(self._c_grid) // 2]

        final_clf = self._fit_logreg(X, y_idx, chosen_c)
        self._coef = np.asarray(final_clf.coef_, dtype=np.float64)
        self._intercept = np.asarray(final_clf.intercept_, dtype=np.float64)
        assert self._coef.shape == (3, 3 * len(self._model_names))
        assert self._intercept.shape == (3,)
        self._selected_c = float(chosen_c)
        self._c_selection_scores = c_scores
        if "match_id" in oof_df.columns:
            self._train_oof_ids_sha256 = hash_match_ids(oof_df["match_id"].astype(str).tolist())
        return self

    def predict_proba(self, X_or_df: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Retorna matriz (N, 3) de probabilidades H/D/A somando 1.0."""
        if not self.is_fitted or self._coef is None or self._intercept is None:
            raise RuntimeError("StackedEnsemble precisa ser ajustado com fit() antes.")
        if isinstance(X_or_df, pd.DataFrame):
            X = extract_oof_probability_matrix(X_or_df, self._model_names)
        else:
            X = np.asarray(X_or_df, dtype=np.float64)
            if X.ndim != 2 or X.shape[1] != 3 * len(self._model_names):
                raise ValueError(
                    f"Matriz de entrada deve ter shape (N, {3 * len(self._model_names)}); recebido {X.shape}."
                )
        probs = _cuda_logistic_predict(X, self._coef, self._intercept)
        return validate_probabilities(probs, n_expected=len(X), atol=1e-6)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted or self._coef is None or self._intercept is None:
            raise RuntimeError("StackedEnsemble nao ajustado.")
        return {
            "type": "stacked_logistic_multinomial",
            "frozen": self._frozen,
            "solver": "torch_lbfgs_float64",
            "device": "cuda",
            "classes": list(CANONICAL_CLASSES),
            "model_names": list(self._model_names),
            "selected_c": self._selected_c,
            "c_selection_scores": dict(self._c_selection_scores),
            "coef": self._coef.tolist(),
            "intercept": self._intercept.tolist(),
            "non_causal_note": NON_CAUSAL_COEFFICIENTS_NOTE,
            "train_oof_ids_sha256": self._train_oof_ids_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StackedEnsemble:
        model_names = tuple(str(m) for m in payload["model_names"])
        ens = cls(model_names=model_names)
        ens._coef = np.asarray(payload["coef"], dtype=np.float64)
        ens._intercept = np.asarray(payload["intercept"], dtype=np.float64)
        ens._selected_c = float(payload["selected_c"])
        ens._c_selection_scores = {
            str(k): float(v) for k, v in payload.get("c_selection_scores", {}).items()
        }
        ens._train_oof_ids_sha256 = payload.get("train_oof_ids_sha256")
        ens._frozen = bool(payload.get("frozen", False))
        if ens._coef.shape != (3, 3 * len(model_names)):
            raise ValueError(f"Shape invalido de coef_: {ens._coef.shape}.")
        return ens


def _simplex_grid(n_models: int, step: float = 0.1) -> list[np.ndarray]:
    """Gera grade deterministica de pesos nao negativos no simplex somando 1.0."""
    if n_models == 1:
        return [np.array([1.0], dtype=np.float64)]
    k_steps = int(round(1.0 / step))
    candidates: list[np.ndarray] = []
    for combo in itertools.product(range(k_steps + 1), repeat=n_models - 1):
        s = sum(combo)
        if s <= k_steps:
            weights = [*combo, k_steps - s]
            candidates.append(np.asarray(weights, dtype=np.float64) / float(k_steps))
    return candidates


class SimpleAverageEnsemble:
    """Baseline de media simples com pesos iguais `1 / n_models`."""

    def __init__(self, *, model_names: Sequence[str]) -> None:
        if not model_names:
            raise ValueError("model_names nao pode ser vazio.")
        self._model_names = tuple(str(m) for m in model_names)

    def predict_proba(self, X_or_df: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X_or_df, pd.DataFrame):
            X = extract_oof_probability_matrix(X_or_df, self._model_names)
        else:
            X = np.asarray(X_or_df, dtype=np.float64)
        n_models = len(self._model_names)
        reshaped = X.reshape(len(X), n_models, 3)
        with torch.no_grad():
            probs = _cuda_tensor(reshaped).mean(dim=1).cpu().numpy()
        return validate_probabilities(probs, n_expected=len(X), atol=1e-6)


class WeightedAverageEnsemble:
    """Media ponderada com pesos no simplex selecionados via validacao temporal interna."""

    def __init__(
        self,
        *,
        model_names: Sequence[str],
        grid_step: float = 0.1,
        n_temporal_splits: int = 3,
        min_train_rows: int = 20,
    ) -> None:
        if not model_names:
            raise ValueError("model_names nao pode ser vazio.")
        self._model_names = tuple(str(m) for m in model_names)
        self._grid_step = float(grid_step)
        self._n_temporal_splits = int(n_temporal_splits)
        self._min_train_rows = int(min_train_rows)
        self._weights: np.ndarray | None = None

    @property
    def weights(self) -> np.ndarray:
        if self._weights is None:
            raise RuntimeError("WeightedAverageEnsemble precisa ser ajustado com fit() antes.")
        return self._weights.copy()

    def fit(
        self,
        oof_df: pd.DataFrame,
        y_true: Sequence[str | int] | None = None,
        *,
        forbidden_match_ids: Iterable[str] = (),
        forbidden_seasons: Iterable[int] = (2026,),
        calibration_cutoff_utc: datetime | None = None,
    ) -> WeightedAverageEnsemble:
        assert_pre_calibration_oof(
            oof_df,
            forbidden_match_ids=forbidden_match_ids,
            forbidden_seasons=forbidden_seasons,
            calibration_cutoff_utc=calibration_cutoff_utc,
        )
        X = extract_oof_probability_matrix(oof_df, self._model_names)
        raw_y = list(y_true) if y_true is not None else oof_df["y_true"].astype(str).tolist()
        y_idx = encode_labels(raw_y)

        n_models = len(self._model_names)
        reshaped = _cuda_tensor(X.reshape(len(X), n_models, 3))
        splits = build_meta_temporal_splits(
            oof_df,
            n_splits=self._n_temporal_splits,
            min_train_rows=self._min_train_rows,
        )

        candidates = _simplex_grid(n_models, step=self._grid_step)
        best_w = np.full(n_models, 1.0 / n_models, dtype=np.float64)
        best_loss = float("inf")

        eval_indices = [va for _, va in splits] if splits else [np.arange(len(X))]
        for w in candidates:
            losses: list[float] = []
            for va_idx in eval_indices:
                va_t = torch.as_tensor(va_idx, dtype=torch.long, device=reshaped.device)
                blended = torch.einsum("nmc,m->nc", reshaped[va_t], _cuda_tensor(w))
                target_t = torch.as_tensor(y_idx[va_idx], dtype=torch.long, device=reshaped.device)
                losses.append(float(F.nll_loss(blended.clamp_min(1e-15).log(), target_t).item()))
            mean_loss = float(np.mean(losses))
            if mean_loss < best_loss:
                best_loss = mean_loss
                best_w = w

        self._weights = best_w / np.sum(best_w)
        return self

    def predict_proba(self, X_or_df: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self._weights is None:
            raise RuntimeError("WeightedAverageEnsemble precisa ser ajustado com fit() antes.")
        if isinstance(X_or_df, pd.DataFrame):
            X = extract_oof_probability_matrix(X_or_df, self._model_names)
        else:
            X = np.asarray(X_or_df, dtype=np.float64)
        n_models = len(self._model_names)
        reshaped = X.reshape(len(X), n_models, 3)
        with torch.no_grad():
            probs = torch.einsum("nmc,m->nc", _cuda_tensor(reshaped), _cuda_tensor(self._weights)).cpu().numpy()
        return validate_probabilities(probs, n_expected=len(X), atol=1e-6)

    def to_dict(self) -> dict[str, Any]:
        if self._weights is None:
            raise RuntimeError("WeightedAverageEnsemble nao ajustado.")
        return {
            "type": "weighted_average_simplex",
            "model_names": list(self._model_names),
            "weights": {m: float(w) for m, w in zip(self._model_names, self._weights, strict=True)},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WeightedAverageEnsemble:
        model_names = tuple(str(m) for m in payload["model_names"])
        ens = cls(model_names=model_names)
        w = np.asarray([float(payload["weights"][m]) for m in model_names], dtype=np.float64)
        if np.any(w < -1e-9) or abs(float(np.sum(w)) - 1.0) > 1e-6:
            raise ValueError(f"Pesos invalidos fora do simplex: {w}.")
        ens._weights = np.clip(w, 0.0, 1.0)
        ens._weights /= np.sum(ens._weights)
        return ens


@dataclass(frozen=True, slots=True)
class StackingComparisonReport:
    """Relatorio comparativo fora da amostra do stacking contra todos os baselines (R16)."""

    n_eval_matches: int
    eval_match_ids: tuple[str, ...]
    metrics_by_model: dict[str, ClassificationMetrics]
    market_reports_by_model: dict[str, MarketComparisonReport]

    def to_summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_eval_matches": self.n_eval_matches,
            "models": {},
        }
        for name, met in self.metrics_by_model.items():
            entry: dict[str, Any] = {
                "log_loss": met.log_loss,
                "brier_score": met.brier_score,
                "ece": met.ece,
                "accuracy": met.accuracy,
                "recall_by_class": dict(met.recall_by_class),
            }
            if name in self.market_reports_by_model:
                mr = self.market_reports_by_model[name]
                entry["market_benchmark"] = {
                    "n_paired_with_odds": mr.n_paired_with_odds,
                    "coverage_rate": mr.coverage_rate,
                    "mean_overround": mr.mean_overround,
                    "same_horizon_verified": mr.same_horizon_verified,
                    "horizon_note": mr.horizon_note,
                    "model_paired_log_loss": mr.model_paired.log_loss if mr.model_paired else None,
                    "market_paired_log_loss": mr.market_paired.log_loss if mr.market_paired else None,
                }
            out["models"][name] = entry
        return out


def compare_stacking_baselines_oof(
    oof_df: pd.DataFrame,
    *,
    model_names: Sequence[str],
    n_splits: int = 3,
    min_train_rows: int = 20,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    market_odds_by_match: Mapping[str, MarketOdds] | None = None,
    forbidden_match_ids: Iterable[str] = (),
    forbidden_seasons: Iterable[int] = (2026,),
    calibration_cutoff_utc: datetime | None = None,
    seed: int = 42,
) -> StackingComparisonReport:
    """Avalia fora da amostra (expanding-window) stacking vs baselines e benchmark de mercado."""
    assert_pre_calibration_oof(
        oof_df,
        forbidden_match_ids=forbidden_match_ids,
        forbidden_seasons=forbidden_seasons,
        calibration_cutoff_utc=calibration_cutoff_utc,
    )
    splits = build_meta_temporal_splits(
        oof_df, n_splits=n_splits, min_train_rows=min_train_rows
    )
    if not splits:
        raise ValueError("Dados OOF insuficientes para gerar splits temporais de avaliacao do stacking.")

    y_all = oof_df["y_true"].astype(str).tolist()
    match_ids_all = oof_df["match_id"].astype(str).tolist()
    simple_ens = SimpleAverageEnsemble(model_names=model_names)

    eval_ids: list[str] = []
    eval_y: list[str] = []
    preds_by_name: dict[str, list[np.ndarray]] = {
        "train_frequency_baseline": [],
        "simple_average": [],
        "weighted_average": [],
        "stacked_logistic": [],
    }
    for m_name in model_names:
        preds_by_name[m_name] = []

    for tr_idx, va_idx in splits:
        tr_df = oof_df.iloc[tr_idx].reset_index(drop=True)
        va_df = oof_df.iloc[va_idx].reset_index(drop=True)
        y_tr = tr_df["y_true"].astype(str).tolist()
        if set(y_tr) != {"H", "D", "A"}:
            continue

        eval_ids.extend(va_df["match_id"].astype(str).tolist())
        eval_y.extend(va_df["y_true"].astype(str).tolist())

        # Baseline de frequencias do treino
        freq_base = TrainFrequencyBaseline().fit(y_tr)
        preds_by_name["train_frequency_baseline"].append(freq_base.predict_proba(len(va_df)))

        # Modelos base individuais
        for m_name in model_names:
            cols = list(prob_columns_for_model(m_name))
            preds_by_name[m_name].append(va_df[cols].to_numpy(dtype=np.float64, copy=False))

        # Media simples
        preds_by_name["simple_average"].append(simple_ens.predict_proba(va_df))

        # Media ponderada no simplex (ajustada so no prefixo de treino)
        w_ens = WeightedAverageEnsemble(
            model_names=model_names, n_temporal_splits=2, min_train_rows=max(10, min_train_rows // 2)
        ).fit(tr_df)
        preds_by_name["weighted_average"].append(w_ens.predict_proba(va_df))

        # Stacking logistico (C selecionado so no prefixo de treino)
        s_ens = StackedEnsemble(
            model_names=model_names,
            c_grid=c_grid,
            n_temporal_splits=2,
            min_train_rows=max(10, min_train_rows // 2),
            seed=seed,
        ).fit(tr_df)
        preds_by_name["stacked_logistic"].append(s_ens.predict_proba(va_df))

    if not eval_y:
        raise RuntimeError("Nenhum split temporal de avaliacao do stacking teve as 3 classes H/D/A.")

    metrics_by_model: dict[str, ClassificationMetrics] = {}
    market_reports: dict[str, MarketComparisonReport] = {}

    for name, chunks in preds_by_name.items():
        probs = np.vstack(chunks)
        metrics_by_model[name] = evaluate_classification(eval_y, probs)
        if market_odds_by_match is not None:
            market_reports[name] = evaluate_with_market_benchmark(
                y_true=eval_y,
                model_probs=probs,
                match_ids=eval_ids,
                market_odds_by_match=market_odds_by_match,
                model_horizon="T-24h",
            )

    return StackingComparisonReport(
        n_eval_matches=len(eval_y),
        eval_match_ids=tuple(eval_ids),
        metrics_by_model=metrics_by_model,
        market_reports_by_model=market_reports,
    )


__all__ = [
    "DEFAULT_C_GRID",
    "NON_CAUSAL_COEFFICIENTS_NOTE",
    "SimpleAverageEnsemble",
    "StackedEnsemble",
    "StackingComparisonReport",
    "WeightedAverageEnsemble",
    "assert_pre_calibration_oof",
    "build_meta_temporal_splits",
    "compare_stacking_baselines_oof",
    "extract_oof_probability_matrix",
]
