"""Modelo de xG por chute (XGBoost binario), calibracao pos-hoc, metricas e agregacao (R09).

Caracteristicas principais:
- Classificador binario XGBoost (`objective="binary:logistic"`, `eval_metric="logloss"`)
  treinado exclusivamente em chutes ofensivos validos.
- Calibracao pos-hoc (`isotonic` ou `temperature`) ajustada estritamente em bloco
  temporal de calibracao separado do treino do modelo base e do bloco de avaliacao.
- Baselines de comparacao ajustados estritamente no treino:
  - `TrainGoalRateBaseline`: taxa empirica de gols por chute no treino.
  - `TrainTeamGoalAverageBaseline`: media de gols por time-partida no treino.
- Agregacao por partida/time (`xg_team`, `xg_diff`, `xg_chain`) com garantia de que
  `xg_team == sum(xg_prob)` e `0 <= xg_team <= n_valid_shots`.
- Serializacao reproduzivel sem pickle (XGBoost `.ubj` + `manifest.json` com parametros
  do calibrador, colunas de features, cutoff, regime e auditoria).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from xgboost import XGBClassifier

from cbp.gpu import assert_xgb_cuda, cuda_xgb_params, require_cuda
from cbp.domain import Shot, ShotResult
from cbp.xg.features import (
    ShotFeatureAuditReport,
    is_valid_offensive_shot,
    validate_no_forbidden_columns,
)

CalibrationMethod = Literal["isotonic", "temperature"]

BINARY_ECE_DEFINITION = (
    "Binary ECE with B uniform bins on [0, 1] ([0, 1/B), ..., [(B-1)/B, 1.0]): "
    "sum_b (|B_b| / N) * |mean(y_b) - mean(p_b)|."
)

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 120,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_weight": 5.0,
    "reg_lambda": 2.0,
    "random_state": 42,
    "n_jobs": 1,
    "tree_method": "hist",
    "device": "cuda",
}


class ShotEstimatorProtocol(Protocol):
    """Protocolo minimo para estimadores de xG por chute (permite fakes em testes)."""

    def fit_base(self, X_train: pd.DataFrame, y_train: np.ndarray) -> Any: ...

    def fit_calibrator(self, X_cal: pd.DataFrame, y_cal: np.ndarray) -> Any: ...

    def predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


def _validate_binary_target(y: Sequence[int] | np.ndarray, *, require_both_classes: bool = True) -> np.ndarray:
    arr = np.asarray(y, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Alvo binario y deve ser vetor 1D nao vazio.")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("Alvo binario y deve conter apenas 0 e 1.")
    if require_both_classes:
        n_pos = int(np.sum(arr == 1))
        n_neg = int(np.sum(arr == 0))
        if n_pos == 0 or n_neg == 0:
            raise ValueError(
                f"Alvo binario precisa conter ambas as classes (gols={n_pos}, nao_gols={n_neg})."
            )
    return arr


def _validate_binary_probs(probs: Sequence[float] | np.ndarray, *, n_expected: int | None = None) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Probabilidades devem ser vetor 1D nao vazio.")
    if n_expected is not None and arr.size != n_expected:
        raise ValueError(f"Quantidade de probabilidades ({arr.size}) diverge de y_true ({n_expected}).")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probabilidades contem NaN ou infinito.")
    if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
        raise ValueError("Probabilidades devem estar no intervalo [0.0, 1.0].")
    return np.clip(arr, 0.0, 1.0)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _logit(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(probs, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def fit_isotonic_cuda(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PAVA ponderada em CUDA; empates de x sao agregados antes da projecao.

    Cada rodada une simultaneamente corridas de blocos adjacentes violadores;
    medias, pesos e atualizacoes permanecem na GPU. Somente os limiares finais
    retornam para CPU para serializacao. Guardar todos os x distintos preserva
    a interpolacao inclusive nas extremidades de patamares constantes.
    """
    require_cuda()
    x_t = torch.as_tensor(p, dtype=torch.float64, device="cuda")
    y_t = torch.as_tensor(y, dtype=torch.float64, device="cuda")
    if x_t.ndim != 1 or len(x_t) == 0 or y_t.shape != x_t.shape:
        raise ValueError("PAVA exige vetores nao vazios e de mesmo tamanho.")
    order = torch.argsort(x_t, stable=True)
    xs, inverse, counts = torch.unique_consecutive(x_t[order], return_inverse=True, return_counts=True)
    weights = counts.to(torch.float64)
    sums = torch.zeros_like(xs).scatter_add_(0, inverse, y_t[order])
    means = sums / weights
    spans = torch.ones(len(xs), dtype=torch.long, device="cuda")
    while len(means) > 1:
        violations = means[:-1] > means[1:]
        if not bool(violations.any().item()):
            break
        starts = torch.cat((torch.ones(1, dtype=torch.bool, device="cuda"), ~violations))
        groups = starts.to(torch.long).cumsum(0) - 1
        n_groups = int(groups[-1].item()) + 1
        new_weights = torch.zeros(n_groups, dtype=torch.float64, device="cuda").scatter_add_(0, groups, weights)
        new_sums = torch.zeros_like(new_weights).scatter_add_(0, groups, means * weights)
        spans = torch.zeros(n_groups, dtype=torch.long, device="cuda").scatter_add_(0, groups, spans)
        means, weights = new_sums / new_weights, new_weights
    fitted = torch.repeat_interleave(means.clamp(0.0, 1.0), spans)
    return xs.cpu().numpy(), fitted.cpu().numpy()


def interpolate_isotonic_cuda(p: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Interpolacao linear em CUDA com extrapolacao constante nas extremidades."""
    require_cuda()
    x_t = torch.as_tensor(xs, dtype=torch.float64, device="cuda")
    y_t = torch.as_tensor(ys, dtype=torch.float64, device="cuda")
    p_t = torch.as_tensor(p, dtype=torch.float64, device="cuda")
    if len(x_t) == 1:
        return y_t[0].expand_as(p_t).cpu().numpy()
    p_t = p_t.clamp(x_t[0], x_t[-1])
    hi = torch.searchsorted(x_t, p_t).clamp(1, len(x_t) - 1)
    lo = hi - 1
    out = y_t[lo] + (p_t - x_t[lo]) * (y_t[hi] - y_t[lo]) / (x_t[hi] - x_t[lo])
    return out.clamp(0.0, 1.0).cpu().numpy()


class TemperatureCalibrator:
    """Calibracao pos-hoc por temperatura em log-odds: sigmoid(logit(p) / T)."""

    def __init__(self, *, temperature: float = 1.0) -> None:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature deve ser finito e > 0.")
        self.temperature: float = float(temperature)
        self._fitted: bool = False

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> TemperatureCalibrator:
        p = _validate_binary_probs(raw_probs)
        y = _validate_binary_target(y_true, require_both_classes=True)
        if len(p) != len(y):
            raise ValueError("Quantidade de probabilidades diverge de y_true.")
        require_cuda()
        p_t = torch.as_tensor(p, dtype=torch.float64, device="cuda").clamp(1e-7, 1 - 1e-7)
        logits = torch.logit(p_t)
        y_t = torch.as_tensor(y, dtype=torch.float64, device="cuda")
        raw_log_t = torch.zeros((), dtype=torch.float64, device="cuda", requires_grad=True)
        optimizer = torch.optim.LBFGS([raw_log_t], max_iter=100, tolerance_grad=1e-10,
                                      tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temperature = (2.5 * raw_log_t.tanh()).exp()
            loss = F.binary_cross_entropy_with_logits(logits / temperature, y_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float((2.5 * raw_log_t.detach().tanh()).exp().item())
        self._fitted = True
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        p = _validate_binary_probs(raw_probs)
        require_cuda()
        p_t = torch.as_tensor(p, dtype=torch.float64, device="cuda").clamp(1e-7, 1 - 1e-7)
        # Mantem o limite numerico historico dos bundles sem refit.
        return torch.sigmoid((torch.logit(p_t) / self.temperature).clamp(-35.0, 35.0)).cpu().numpy()

    def to_dict(self) -> dict[str, Any]:
        return {"type": "temperature", "temperature": self.temperature}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TemperatureCalibrator:
        cal = cls(temperature=float(payload["temperature"]))
        cal._fitted = True
        return cal


class IsotonicCalibrator:
    """Calibracao pos-hoc isotonica com serializacao JSON deterministica (sem pickle)."""

    def __init__(
        self,
        *,
        x_thresholds: Sequence[float] | None = None,
        y_thresholds: Sequence[float] | None = None,
    ) -> None:
        self._x_thresholds: np.ndarray | None = (
            np.asarray(x_thresholds, dtype=np.float64) if x_thresholds is not None else None
        )
        self._y_thresholds: np.ndarray | None = (
            np.asarray(y_thresholds, dtype=np.float64) if y_thresholds is not None else None
        )

    @property
    def is_fitted(self) -> bool:
        return self._x_thresholds is not None and self._y_thresholds is not None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> IsotonicCalibrator:
        p = _validate_binary_probs(raw_probs)
        y = _validate_binary_target(y_true, require_both_classes=True)
        self._x_thresholds, self._y_thresholds = fit_isotonic_cuda(p, y)
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("IsotonicCalibrator precisa ser ajustado com fit() antes.")
        assert self._x_thresholds is not None and self._y_thresholds is not None
        p = _validate_binary_probs(raw_probs)
        return interpolate_isotonic_cuda(p, self._x_thresholds, self._y_thresholds)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("IsotonicCalibrator nao ajustado.")
        assert self._x_thresholds is not None and self._y_thresholds is not None
        return {
            "type": "isotonic",
            "x_thresholds": [float(v) for v in self._x_thresholds],
            "y_thresholds": [float(v) for v in self._y_thresholds],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> IsotonicCalibrator:
        return cls(
            x_thresholds=payload["x_thresholds"],
            y_thresholds=payload["y_thresholds"],
        )


class ShotXGModel:
    """Modelo de xG por chute: XGBoost binario + calibrador pos-hoc em bloco separado."""

    def __init__(
        self,
        *,
        calibration_method: CalibrationMethod = "isotonic",
        xgb_params: Mapping[str, Any] | None = None,
    ) -> None:
        if calibration_method not in ("isotonic", "temperature"):
            raise ValueError(
                f"calibration_method invalido: {calibration_method!r}. "
                "Esperado 'isotonic' ou 'temperature'."
            )
        self.calibration_method: CalibrationMethod = calibration_method
        merged_params = dict(DEFAULT_XGB_PARAMS)
        if xgb_params is not None:
            merged_params.update(dict(xgb_params))
        merged_params["objective"] = "binary:logistic"
        merged_params["eval_metric"] = "logloss"
        self.xgb_params: dict[str, Any] = cuda_xgb_params(merged_params)
        self._clf: XGBClassifier = XGBClassifier(**self.xgb_params)
        self._calibrator: IsotonicCalibrator | TemperatureCalibrator | None = None
        self._feature_columns: tuple[str, ...] = ()
        self._base_fitted: bool = False

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self._feature_columns

    @property
    def is_fitted(self) -> bool:
        return self._base_fitted and self._calibrator is not None

    def _align_features(self, X: pd.DataFrame) -> np.ndarray:
        validate_no_forbidden_columns(X.columns)
        if not self._feature_columns:
            raise RuntimeError("ShotXGModel precisa ser ajustado com fit_base() antes.")
        missing = [c for c in self._feature_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Colunas de features ausentes na predicao: {missing}.")
        return X.loc[:, list(self._feature_columns)].to_numpy(dtype=np.float64, copy=False)

    def fit_base(self, X_train: pd.DataFrame, y_train: Sequence[int] | np.ndarray) -> ShotXGModel:
        """Ajusta o classificador binario XGBoost exclusivamente no conjunto de treino."""
        validate_no_forbidden_columns(X_train.columns)
        y = _validate_binary_target(y_train, require_both_classes=True)
        if len(X_train) != len(y):
            raise ValueError(f"Tamanho de X_train ({len(X_train)}) diverge de y_train ({len(y)}).")
        self._feature_columns = tuple(str(c) for c in X_train.columns)
        X_arr = X_train.to_numpy(dtype=np.float64, copy=False)
        self._clf = XGBClassifier(**self.xgb_params)
        require_cuda()
        self._clf.fit(X_arr, y)
        assert_xgb_cuda(self._clf)
        self._base_fitted = True
        self._calibrator = None
        return self

    def predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna probabilidades nao calibradas do XGBoost."""
        if not self._base_fitted:
            raise RuntimeError("ShotXGModel precisa ser ajustado com fit_base() antes.")
        if len(X) == 0:
            return np.asarray([], dtype=np.float64)
        assert_xgb_cuda(self._clf)
        X_arr = self._align_features(X)
        raw = self._clf.predict_proba(X_arr)[:, 1]
        return np.clip(np.asarray(raw, dtype=np.float64), 0.0, 1.0)

    def fit_calibrator(self, X_cal: pd.DataFrame, y_cal: Sequence[int] | np.ndarray) -> ShotXGModel:
        """Ajusta calibrador pos-hoc em bloco temporal separado do treino e da avaliacao."""
        if not self._base_fitted:
            raise RuntimeError("fit_base() deve ser chamado antes de fit_calibrator().")
        y = _validate_binary_target(y_cal, require_both_classes=True)
        if len(X_cal) != len(y):
            raise ValueError(f"Tamanho de X_cal ({len(X_cal)}) diverge de y_cal ({len(y)}).")
        raw_probs = self.predict_raw_proba(X_cal)
        if self.calibration_method == "isotonic":
            calibrator: IsotonicCalibrator | TemperatureCalibrator = IsotonicCalibrator().fit(raw_probs, y)
        else:
            calibrator = TemperatureCalibrator().fit(raw_probs, y)
        self._calibrator = calibrator
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna probabilidades calibradas de gol no intervalo [0.0, 1.0]."""
        if not self.is_fitted or self._calibrator is None:
            raise RuntimeError(
                "ShotXGModel precisa de fit_base() e fit_calibrator() antes de predict_proba()."
            )
        if len(X) == 0:
            return np.asarray([], dtype=np.float64)
        raw = self.predict_raw_proba(X)
        return np.clip(self._calibrator.transform(raw), 0.0, 1.0)

    def save(self, model_dir: Path | str) -> Path:
        """Salva booster XGBoost em `.ubj` e metadados/calibrador em JSON."""
        if not self.is_fitted or self._calibrator is None:
            raise RuntimeError("Nao e possivel salvar ShotXGModel nao ajustado/calibrado.")
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        booster_path = out_dir / "xgb_booster.ubj"
        self._clf.get_booster().save_model(str(booster_path))
        state = {
            "calibration_method": self.calibration_method,
            "xgb_params": self.xgb_params,
            "feature_columns": list(self._feature_columns),
            "calibrator": self._calibrator.to_dict(),
        }
        (out_dir / "model_state.json").write_text(
            json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load(cls, model_dir: Path | str) -> ShotXGModel:
        """Carrega booster `.ubj` e calibrador pos-hoc a partir de diretorio salvo."""
        in_dir = Path(model_dir)
        state = json.loads((in_dir / "model_state.json").read_text(encoding="utf-8"))
        model = cls(
            calibration_method=state["calibration_method"],
            xgb_params=state.get("xgb_params"),
        )
        model._feature_columns = tuple(state["feature_columns"])
        clf = XGBClassifier(**model.xgb_params)
        require_cuda()
        clf.load_model(str(in_dir / "xgb_booster.ubj"))
        clf.set_params(device="cuda")
        assert_xgb_cuda(clf)
        model._clf = clf
        model._base_fitted = True

        cal_payload = state["calibrator"]
        if cal_payload["type"] == "isotonic":
            model._calibrator = IsotonicCalibrator.from_dict(cal_payload)
        elif cal_payload["type"] == "temperature":
            model._calibrator = TemperatureCalibrator.from_dict(cal_payload)
        else:
            raise ValueError(f"Tipo de calibrador desconhecido: {cal_payload['type']!r}.")
        return model


# ---------------------------------------------------------------------------
# Baselines ajustados exclusivamente no treino
# ---------------------------------------------------------------------------


class TrainGoalRateBaseline:
    """Baseline de taxa empirica de gols por chute ajustada exclusivamente no treino."""

    def __init__(self) -> None:
        self._goal_rate: float | None = None

    @property
    def goal_rate(self) -> float:
        if self._goal_rate is None:
            raise RuntimeError("TrainGoalRateBaseline precisa ser ajustado com fit() antes.")
        return self._goal_rate

    def fit(self, y_train: Sequence[int] | np.ndarray) -> TrainGoalRateBaseline:
        y = _validate_binary_target(y_train, require_both_classes=False)
        require_cuda()
        self._goal_rate = float(torch.as_tensor(y, dtype=torch.float64, device="cuda").mean().item())
        return self

    def predict_proba(self, n_shots: int) -> np.ndarray:
        if self._goal_rate is None:
            raise RuntimeError("TrainGoalRateBaseline precisa ser ajustado com fit() antes.")
        if n_shots < 0:
            raise ValueError("n_shots deve ser >= 0.")
        return np.full(n_shots, self._goal_rate, dtype=np.float64)


class TrainTeamGoalAverageBaseline:
    """Baseline agregado de media de gols por time-partida ajustado no treino."""

    def __init__(self) -> None:
        self._mean_goals: float | None = None

    @property
    def mean_goals(self) -> float:
        if self._mean_goals is None:
            raise RuntimeError("TrainTeamGoalAverageBaseline precisa ser ajustado com fit() antes.")
        return self._mean_goals

    def fit(self, team_match_goals: Sequence[float] | np.ndarray) -> TrainTeamGoalAverageBaseline:
        arr = np.asarray(team_match_goals, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("team_match_goals deve ser vetor 1D nao vazio.")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("team_match_goals deve conter valores finitos >= 0.")
        require_cuda()
        self._mean_goals = float(torch.as_tensor(arr, dtype=torch.float64, device="cuda").mean().item())
        return self

    def predict(self, n_team_matches: int) -> np.ndarray:
        if self._mean_goals is None:
            raise RuntimeError("TrainTeamGoalAverageBaseline precisa ser ajustado com fit() antes.")
        if n_team_matches < 0:
            raise ValueError("n_team_matches deve ser >= 0.")
        return np.full(n_team_matches, self._mean_goals, dtype=np.float64)


# ---------------------------------------------------------------------------
# Metricas por chute e agregadas por partida/time
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BinaryEceResult:
    """Resultado detalhado de ECE binario em bins uniformes fixos em [0, 1]."""

    ece: float
    n_bins: int
    bin_edges: tuple[float, ...]
    bin_counts: tuple[int, ...]
    bin_observed_rates: tuple[float | None, ...]
    bin_mean_probs: tuple[float | None, ...]
    definition: str = BINARY_ECE_DEFINITION


def binary_log_loss(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-15,
) -> float:
    y = _validate_binary_target(y_true, require_both_classes=False).astype(np.float64)
    p = np.clip(_validate_binary_probs(y_prob, n_expected=len(y)), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def binary_brier_score(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> float:
    y = _validate_binary_target(y_true, require_both_classes=False).astype(np.float64)
    p = _validate_binary_probs(y_prob, n_expected=len(y))
    return float(np.mean((p - y) ** 2))


def binary_ece(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> BinaryEceResult:
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins deve ser inteiro >= 1.")
    y = _validate_binary_target(y_true, require_both_classes=False).astype(np.float64)
    p = _validate_binary_probs(y_prob, n_expected=len(y))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = len(y)
    counts: list[int] = []
    obs_rates: list[float | None] = []
    mean_probs: list[float | None] = []
    ece_val = 0.0

    for b in range(n_bins):
        low = edges[b]
        high = edges[b + 1]
        if b < n_bins - 1:
            mask = (p >= low) & (p < high)
        else:
            mask = (p >= low) & (p <= high)
        count = int(np.sum(mask))
        counts.append(count)
        if count == 0:
            obs_rates.append(None)
            mean_probs.append(None)
            continue
        obs = float(np.mean(y[mask]))
        mp = float(np.mean(p[mask]))
        obs_rates.append(obs)
        mean_probs.append(mp)
        ece_val += (count / n_total) * abs(obs - mp)

    return BinaryEceResult(
        ece=float(ece_val),
        n_bins=n_bins,
        bin_edges=tuple(float(e) for e in edges),
        bin_counts=tuple(counts),
        bin_observed_rates=tuple(obs_rates),
        bin_mean_probs=tuple(mean_probs),
    )


@dataclass(frozen=True, slots=True)
class ShotEvaluationMetrics:
    """Metricas por chute comparadas ao baseline de taxa empirica de gols do treino."""

    n_shots: int
    n_goals: int
    observed_goal_rate: float
    log_loss: float
    brier_score: float
    ece: float
    ece_detail: BinaryEceResult
    baseline_goal_rate: float
    baseline_log_loss: float
    baseline_brier_score: float
    baseline_ece: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_shots": self.n_shots,
            "n_goals": self.n_goals,
            "observed_goal_rate": self.observed_goal_rate,
            "log_loss": self.log_loss,
            "brier_score": self.brier_score,
            "ece": self.ece,
            "baseline_goal_rate": self.baseline_goal_rate,
            "baseline_log_loss": self.baseline_log_loss,
            "baseline_brier_score": self.baseline_brier_score,
            "baseline_ece": self.baseline_ece,
        }


def evaluate_shot_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    train_baseline: TrainGoalRateBaseline,
    n_bins: int = 10,
) -> ShotEvaluationMetrics:
    y = _validate_binary_target(y_true, require_both_classes=False)
    p = _validate_binary_probs(y_prob, n_expected=len(y))
    base_p = train_baseline.predict_proba(len(y))

    ece_detail = binary_ece(y, p, n_bins=n_bins)
    base_ece = binary_ece(y, base_p, n_bins=n_bins)
    return ShotEvaluationMetrics(
        n_shots=int(len(y)),
        n_goals=int(np.sum(y)),
        observed_goal_rate=float(np.mean(y)),
        log_loss=binary_log_loss(y, p),
        brier_score=binary_brier_score(y, p),
        ece=ece_detail.ece,
        ece_detail=ece_detail,
        baseline_goal_rate=train_baseline.goal_rate,
        baseline_log_loss=binary_log_loss(y, base_p),
        baseline_brier_score=binary_brier_score(y, base_p),
        baseline_ece=base_ece.ece,
    )


@dataclass(frozen=True, slots=True)
class AggregateEvaluationMetrics:
    """Metricas agregadas por time-partida (`|xg_team - goals|`) vs baseline de media de gols."""

    n_team_matches: int
    mae_xg_vs_goals: float
    baseline_mean_goals: float
    baseline_mae_goals: float
    total_xg: float
    total_goals: float
    bias_xg_minus_goals: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_team_matches": self.n_team_matches,
            "mae_xg_vs_goals": self.mae_xg_vs_goals,
            "baseline_mean_goals": self.baseline_mean_goals,
            "baseline_mae_goals": self.baseline_mae_goals,
            "total_xg": self.total_xg,
            "total_goals": self.total_goals,
            "bias_xg_minus_goals": self.bias_xg_minus_goals,
        }


def evaluate_team_match_aggregation(
    xg_team: Sequence[float] | np.ndarray,
    goals_team: Sequence[float] | np.ndarray,
    *,
    train_goal_avg_baseline: TrainTeamGoalAverageBaseline,
) -> AggregateEvaluationMetrics:
    xg_arr = np.asarray(xg_team, dtype=np.float64)
    g_arr = np.asarray(goals_team, dtype=np.float64)
    if xg_arr.ndim != 1 or xg_arr.size == 0 or xg_arr.shape != g_arr.shape:
        raise ValueError("xg_team e goals_team devem ser vetores 1D nao vazios de mesmo tamanho.")
    if not (np.all(np.isfinite(xg_arr)) and np.all(np.isfinite(g_arr))):
        raise ValueError("xg_team e goals_team nao podem conter NaN ou infinito.")

    base_pred = train_goal_avg_baseline.predict(len(g_arr))
    return AggregateEvaluationMetrics(
        n_team_matches=int(len(g_arr)),
        mae_xg_vs_goals=float(np.mean(np.abs(xg_arr - g_arr))),
        baseline_mean_goals=train_goal_avg_baseline.mean_goals,
        baseline_mae_goals=float(np.mean(np.abs(base_pred - g_arr))),
        total_xg=float(np.sum(xg_arr)),
        total_goals=float(np.sum(g_arr)),
        bias_xg_minus_goals=float(np.mean(xg_arr - g_arr)),
    )


# ---------------------------------------------------------------------------
# Agregacao por partida/time (`xg_team`, `xg_diff`, `xg_chain`) para P3/P1
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MatchMetadataForXG:
    """Metadados minimos de uma partida para agregacao de xG realizado."""

    match_id: str
    season: int
    kickoff_utc: datetime
    mandante_id: str
    visitante_id: str
    placar_m: int | None = None
    placar_v: int | None = None


@dataclass(frozen=True, slots=True)
class MatchXGRealized:
    """Alvo realizado de xG por partida/time com proveniencia completa (P3 / features)."""

    match_id: str
    season: int
    kickoff_utc: datetime
    mandante_id: str
    visitante_id: str
    xg_home: float
    xg_away: float
    xg_diff: float
    n_valid_shots_home: int
    n_valid_shots_away: int
    goals_home_offensive: int
    goals_away_offensive: int
    xg_chain_home: float
    xg_chain_away: float
    xg_chain_before_home: float
    xg_chain_before_away: float
    model_version: str
    cutoff: str
    is_oof: bool
    fold_id: str


def aggregate_match_xg(
    matches: Sequence[MatchMetadataForXG],
    shots: Sequence[Shot],
    shot_probs: Mapping[str, float],
    *,
    model_version: str,
    cutoff: str,
    is_oof: bool,
    fold_id: str = "",
    quarantined_match_ids: frozenset[str] | set[str] = frozenset(),
) -> list[MatchXGRealized]:
    """Agrega probabilidades por chute em `xg_team`, `xg_diff` e `xg_chain` por temporada.

    Garantias matematicas:
    - Apenas chutes ofensivos validos entram na soma (`is_valid_offensive_shot`).
    - `xg_team` e exatamente a soma de `shot_probs[shot.shot_id]` dos chutes validos do time
      na partida e e garantido no intervalo `[0.0, n_valid_shots]`.
    - `xg_diff == xg_home - xg_away`.
    - `xg_chain` e acumulado cronologicamente por `(season, team_id)` em ordem
      `(kickoff_utc, match_id)`.
    """
    shots_by_match: dict[str, list[Shot]] = defaultdict(list)
    for shot in shots:
        if is_valid_offensive_shot(shot, quarantined_match_ids=quarantined_match_ids):
            shots_by_match[shot.match_id].append(shot)

    ordered_matches = sorted(matches, key=lambda m: (m.kickoff_utc, m.match_id))
    cum_xg_by_season_team: dict[tuple[int, str], float] = defaultdict(float)

    results: list[MatchXGRealized] = []
    for m in ordered_matches:
        if m.match_id in quarantined_match_ids:
            continue

        m_shots = shots_by_match.get(m.match_id, [])
        xg_home = 0.0
        xg_away = 0.0
        n_home = 0
        n_away = 0
        goals_home = 0
        goals_away = 0

        for shot in m_shots:
            if shot.shot_id not in shot_probs:
                raise KeyError(
                    f"Probabilidade ausente para chute valido '{shot.shot_id}' da partida '{m.match_id}'."
                )
            prob = float(shot_probs[shot.shot_id])
            if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
                raise ValueError(
                    f"Probabilidade invalida para chute '{shot.shot_id}': {prob!r} (esperado [0, 1])."
                )
            if shot.team_id == m.mandante_id:
                xg_home += prob
                n_home += 1
                if shot.result is ShotResult.GOAL:
                    goals_home += 1
            elif shot.team_id == m.visitante_id:
                xg_away += prob
                n_away += 1
                if shot.result is ShotResult.GOAL:
                    goals_away += 1

        # Invariante explicita: xg_team em [0, n_valid_shots]
        if not (0.0 <= xg_home <= n_home + 1e-9):
            raise ValueError(
                f"Invariante violada para {m.match_id} (mandante): xg={xg_home} fora de [0, {n_home}]."
            )
        if not (0.0 <= xg_away <= n_away + 1e-9):
            raise ValueError(
                f"Invariante violada para {m.match_id} (visitante): xg={xg_away} fora de [0, {n_away}]."
            )

        before_home = cum_xg_by_season_team[(m.season, m.mandante_id)]
        before_away = cum_xg_by_season_team[(m.season, m.visitante_id)]
        after_home = before_home + xg_home
        after_away = before_away + xg_away
        cum_xg_by_season_team[(m.season, m.mandante_id)] = after_home
        cum_xg_by_season_team[(m.season, m.visitante_id)] = after_away

        results.append(
            MatchXGRealized(
                match_id=m.match_id,
                season=m.season,
                kickoff_utc=m.kickoff_utc,
                mandante_id=m.mandante_id,
                visitante_id=m.visitante_id,
                xg_home=xg_home,
                xg_away=xg_away,
                xg_diff=xg_home - xg_away,
                n_valid_shots_home=n_home,
                n_valid_shots_away=n_away,
                goals_home_offensive=goals_home,
                goals_away_offensive=goals_away,
                xg_chain_home=after_home,
                xg_chain_away=after_away,
                xg_chain_before_home=before_home,
                xg_chain_before_away=before_away,
                model_version=model_version,
                cutoff=cutoff,
                is_oof=is_oof,
                fold_id=fold_id,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Bundle congelado com proveniencia (§14: pre_p1_calibration vs full_dev_2025)
# ---------------------------------------------------------------------------

BundleRegime = Literal["pre_p1_calibration", "full_dev_2025"]


@dataclass(frozen=True, slots=True)
class XGModelBundleMetadata:
    """Metadados imutaveis de um bundle congelado do modelo de xG."""

    model_version: str
    regime: BundleRegime
    training_cutoff: str
    calibration_cutoff: str
    calibration_method: CalibrationMethod
    include_assisted: bool
    feature_columns: tuple[str, ...]
    parser_version: str | None
    created_at: str
    n_train_shots: int
    n_cal_shots: int
    audit_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "regime": self.regime,
            "training_cutoff": self.training_cutoff,
            "calibration_cutoff": self.calibration_cutoff,
            "calibration_method": self.calibration_method,
            "include_assisted": self.include_assisted,
            "feature_columns": list(self.feature_columns),
            "parser_version": self.parser_version,
            "created_at": self.created_at,
            "n_train_shots": self.n_train_shots,
            "n_cal_shots": self.n_cal_shots,
            "audit_report": self.audit_report,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> XGModelBundleMetadata:
        return cls(
            model_version=str(payload["model_version"]),
            regime=payload["regime"],
            training_cutoff=str(payload["training_cutoff"]),
            calibration_cutoff=str(payload["calibration_cutoff"]),
            calibration_method=payload["calibration_method"],
            include_assisted=bool(payload["include_assisted"]),
            feature_columns=tuple(payload["feature_columns"]),
            parser_version=payload.get("parser_version"),
            created_at=str(payload["created_at"]),
            n_train_shots=int(payload["n_train_shots"]),
            n_cal_shots=int(payload["n_cal_shots"]),
            audit_report=dict(payload.get("audit_report", {})),
        )


def save_xg_bundle(
    bundle_dir: Path | str,
    model: ShotXGModel,
    metadata: XGModelBundleMetadata,
) -> Path:
    """Salva modelo calibrado + manifesto de regime e proveniencia em `bundle_dir`."""
    out_dir = Path(bundle_dir)
    model.save(out_dir)
    (out_dir / "bundle_manifest.json").write_text(
        json.dumps(metadata.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_dir


def load_xg_bundle(bundle_dir: Path | str) -> tuple[ShotXGModel, XGModelBundleMetadata]:
    """Carrega modelo calibrado + manifesto de proveniencia a partir de `bundle_dir`."""
    in_dir = Path(bundle_dir)
    model = ShotXGModel.load(in_dir)
    manifest = json.loads((in_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    return model, XGModelBundleMetadata.from_dict(manifest)


__all__ = [
    "AggregateEvaluationMetrics",
    "BINARY_ECE_DEFINITION",
    "BinaryEceResult",
    "BundleRegime",
    "CalibrationMethod",
    "DEFAULT_XGB_PARAMS",
    "IsotonicCalibrator",
    "MatchMetadataForXG",
    "MatchXGRealized",
    "ShotEstimatorProtocol",
    "ShotEvaluationMetrics",
    "ShotXGModel",
    "TemperatureCalibrator",
    "TrainGoalRateBaseline",
    "TrainTeamGoalAverageBaseline",
    "XGModelBundleMetadata",
    "aggregate_match_xg",
    "binary_brier_score",
    "binary_ece",
    "binary_log_loss",
    "evaluate_shot_predictions",
    "evaluate_team_match_aggregation",
    "load_xg_bundle",
    "save_xg_bundle",
]
