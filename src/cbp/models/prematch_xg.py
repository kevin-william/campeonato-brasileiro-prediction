"""P3: Regressor pre-jogo de xG (duas saidas nao negativas: mandante e visitante) (R18).

Caracteristicas principais:
- Emite duas predicoes estritamente nao negativas (`xg_home_pred >= 0`, `xg_away_pred >= 0`)
  usando exclusivamente features disponiveis em `T-24h` geradas pelo `FeatureStore`.
- Bloqueia colunas pos-jogo (chutes da partida alvo, placar, resultado, xG realizado alvo,
  odds de fechamento e xG previsto circular).
- Baseline historico ajustado estritamente no treino (`TrainHistoricalXGBaseline`) com
  comparacao temporal de MAE e RMSE por lado (mandante e visitante), estratificada por
  cobertura do alvo OOF.
- Serializacao sem pickle (`home_booster.ubj`, `away_booster.ubj`, `preprocessor_state.json`,
  `model_state.json`, `bundle_manifest.json`) com `feature_schema_hash`, `cutoff_hours`,
  `xg_target_model_version`, `frozen` e versoes das dependencias.
- Inferencia aceita partidas futuras sem chutes, escalacao oficial ou resultado
  (`TargetMatchSpec`).
- Diagnosticos explicitamente separados (R18, PLANO §4.1.3):
  1. Desvio de criacao de chances: `xg_pred - xg_realized`
  2. Diagnostico de conversao: `goals - xg_realized`
  Nunca confundidos nem interpretados como prova causal.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from xgboost import XGBRegressor

from cbp.gpu import assert_xgb_cuda, cuda_xgb_params, require_cuda
from cbp.features.elo import ensure_utc
from cbp.features.store import FeatureBundleMetadata, FeatureStore
from cbp.features.tabular import TabularFeaturePreprocessor, TargetMatchSpec

P3_BUNDLE_FORMAT_VERSION = "1.0.0"

DEFAULT_P3_XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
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

FORBIDDEN_PREMATCH_COLUMNS: frozenset[str] = frozenset(
    {
        "placar_m",
        "placar_v",
        "goals_home",
        "goals_away",
        "xg_home",
        "xg_away",
        "xg_home_realized",
        "xg_away_realized",
        "xg_home_pred",
        "xg_away_pred",
        "xg_shot",
        "xg_diff_realized",
        "shots_home",
        "shots_away",
        "shots_total_target",
        "result",
        "label",
        "var_overturned",
        "closing_prob_h",
        "closing_prob_d",
        "closing_prob_a",
        "closing_odds_home",
        "closing_odds_draw",
        "closing_odds_away",
    }
)


class PreMatchXGSchemaError(ValueError):
    """Erro levantado quando o schema, cutoff ou colunas de entrada divergem do bundle P3."""


class PreMatchEstimatorProtocol(Protocol):
    """Protocolo minimo para regressores P3 (permite fakes deterministicos em testes)."""

    def fit(
        self,
        X_train: pd.DataFrame,
        y_home: Sequence[float] | np.ndarray,
        y_away: Sequence[float] | np.ndarray,
    ) -> Any: ...

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]: ...


def validate_no_forbidden_prematch_columns(columns: Sequence[str]) -> None:
    """Rejeita qualquer coluna pos-jogo, alvo realizado, odds de fechamento ou xG circular."""
    col_set = {str(c) for c in columns}
    forbidden_found = sorted(col_set & FORBIDDEN_PREMATCH_COLUMNS)
    if forbidden_found:
        raise PreMatchXGSchemaError(
            "Colunas proibidas detectadas na matriz pre-jogo P3 (risco de vazamento): "
            f"{forbidden_found}."
        )


def _validate_non_negative_targets(
    y: Sequence[float] | np.ndarray,
    *,
    name: str,
    n_expected: int | None = None,
) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} deve ser vetor 1D nao vazio.")
    if n_expected is not None and arr.size != n_expected:
        raise ValueError(f"{name} possui tamanho {arr.size}, esperado {n_expected}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contem NaN ou infinito.")
    if np.any(arr < -1e-12):
        raise ValueError(f"{name} deve ser estritamente nao negativo (>= 0).")
    return np.maximum(arr, 0.0)


def _validate_non_negative_predictions(
    preds: Sequence[float] | np.ndarray,
    *,
    name: str,
    n_expected: int | None = None,
) -> np.ndarray:
    arr = np.asarray(preds, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} deve ser vetor 1D.")
    if n_expected is not None and arr.size != n_expected:
        raise ValueError(f"{name} possui tamanho {arr.size}, esperado {n_expected}.")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contem NaN ou infinito.")
    if arr.size > 0 and np.any(arr < -1e-12):
        raise ValueError(f"{name} contem valores negativos (< 0).")
    return np.maximum(arr, 0.0)


# ---------------------------------------------------------------------------
# Estruturas de alvo OOF, predicao e proveniencia
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PreMatchXGTarget:
    """Alvo supervisionado de P3: xG realizado OOF (etapa 09) com proveniencia explicita."""

    match_id: str
    season: int
    kickoff_utc: datetime
    mandante_id: str
    visitante_id: str
    xg_home_realized: float
    xg_away_realized: float
    xg_model_version: str
    xg_cutoff: str
    is_oof: bool
    fold_id: str
    n_valid_shots_home: int = 0
    n_valid_shots_away: int = 0
    goals_home: int | None = None
    goals_away: int | None = None
    rodada: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.match_id, str) or not self.match_id.strip():
            raise ValueError("match_id deve ser string nao vazia.")
        object.__setattr__(self, "match_id", self.match_id.strip())
        object.__setattr__(
            self, "kickoff_utc", ensure_utc(self.kickoff_utc, field_name="kickoff_utc")
        )
        if not math.isfinite(self.xg_home_realized) or self.xg_home_realized < 0.0:
            raise ValueError(
                f"xg_home_realized deve ser finito e >= 0, recebido {self.xg_home_realized!r}."
            )
        if not math.isfinite(self.xg_away_realized) or self.xg_away_realized < 0.0:
            raise ValueError(
                f"xg_away_realized deve ser finito e >= 0, recebido {self.xg_away_realized!r}."
            )
        if not isinstance(self.xg_model_version, str) or not self.xg_model_version.strip():
            raise ValueError("xg_model_version deve ser string nao vazia.")
        if not isinstance(self.xg_cutoff, str) or not self.xg_cutoff.strip():
            raise ValueError("xg_cutoff deve ser string nao vazia.")
        if not self.is_oof:
            raise ValueError(
                f"Alvo P3 para partida {self.match_id!r} exige is_oof=True "
                "(previsoes in-sample do modelo auxiliar de xG sao proibidas)."
            )
        if self.n_valid_shots_home < 0 or self.n_valid_shots_away < 0:
            raise ValueError("Contagens de chutes validos devem ser >= 0.")

    @property
    def target_coverage_stratum(self) -> str:
        """Classifica a qualidade/cobertura estrutural do alvo OOF na partida."""
        if self.n_valid_shots_home > 0 and self.n_valid_shots_away > 0:
            return "both_sides_with_shots"
        if self.n_valid_shots_home > 0 or self.n_valid_shots_away > 0:
            return "single_side_with_shots"
        return "zero_valid_shots"

    def to_target_match_spec(self) -> TargetMatchSpec:
        """Converte para TargetMatchSpec estritamente pre-jogo (sem placar/chutes/xG)."""
        return TargetMatchSpec(
            match_id=self.match_id,
            season=self.season,
            kickoff_utc=self.kickoff_utc,
            mandante_id=self.mandante_id,
            visitante_id=self.visitante_id,
            rodada=self.rodada,
        )


@dataclass(frozen=True, slots=True)
class PreMatchXGPrediction:
    """Saida estruturada de P3 para uma partida (historica ou futura sem resultado)."""

    match_id: str
    xg_home_pred: float
    xg_away_pred: float
    model_version: str
    cutoff_hours: int
    feature_schema_hash: str | None
    xg_target_model_version: str | None

    def __post_init__(self) -> None:
        if not math.isfinite(self.xg_home_pred) or self.xg_home_pred < 0.0:
            raise ValueError(f"xg_home_pred deve ser finito e >= 0, recebido {self.xg_home_pred!r}.")
        if not math.isfinite(self.xg_away_pred) or self.xg_away_pred < 0.0:
            raise ValueError(f"xg_away_pred deve ser finito e >= 0, recebido {self.xg_away_pred!r}.")

    @property
    def xg_diff_pred(self) -> float:
        return self.xg_home_pred - self.xg_away_pred

    @property
    def xg_total_pred(self) -> float:
        return self.xg_home_pred + self.xg_away_pred

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "xg_home_pred": self.xg_home_pred,
            "xg_away_pred": self.xg_away_pred,
            "xg_diff_pred": self.xg_diff_pred,
            "xg_total_pred": self.xg_total_pred,
            "model_version": self.model_version,
            "cutoff_hours": self.cutoff_hours,
            "feature_schema_hash": self.feature_schema_hash,
            "xg_target_model_version": self.xg_target_model_version,
        }


# ---------------------------------------------------------------------------
# Regressor dual-output nao negativo (XGBoost + TabularFeaturePreprocessor)
# ---------------------------------------------------------------------------


class PreMatchXGRegressor:
    """Regressor pre-jogo de xG com duas saidas estritamente nao negativas (mandante e visitante)."""

    def __init__(
        self,
        *,
        xgb_params: Mapping[str, Any] | None = None,
        standardize: bool = False,
        add_missing_indicators: bool = True,
    ) -> None:
        merged = dict(DEFAULT_P3_XGB_PARAMS)
        if xgb_params is not None:
            merged.update(dict(xgb_params))
        objective = str(merged.get("objective", "reg:squarederror"))
        if objective not in {"reg:squarederror", "count:poisson", "reg:absoluteerror"}:
            raise ValueError(
                f"objective invalido para PreMatchXGRegressor: {objective!r}. "
                "Esperado 'reg:squarederror', 'count:poisson' ou 'reg:absoluteerror'."
            )
        self.xgb_params: dict[str, Any] = cuda_xgb_params(merged)
        self.preprocessor = TabularFeaturePreprocessor(
            standardize=standardize,
            add_missing_indicators=add_missing_indicators,
        )
        self._home_model: XGBRegressor | None = None
        self._away_model: XGBRegressor | None = None
        self._feature_columns: tuple[str, ...] = ()
        self._transformed_columns: tuple[str, ...] = ()
        self._fitted: bool = False
        self._fit_locked: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self._feature_columns

    def freeze(self) -> PreMatchXGRegressor:
        """Bloqueia refit do modelo e de seu preprocessador apos congelamento."""
        if not self._fitted:
            raise RuntimeError("P3 precisa estar ajustado antes de congelar.")
        self._fit_locked = True
        return self

    def fit(
        self,
        X_train: pd.DataFrame,
        y_home: Sequence[float] | np.ndarray,
        y_away: Sequence[float] | np.ndarray,
    ) -> PreMatchXGRegressor:
        """Ajusta preprocessador e dois regressores (mandante/visitante) somente no treino."""
        if self._fit_locked:
            raise RuntimeError("Bundle P3 congelado: refit proibido.")
        if len(X_train) == 0:
            raise ValueError("X_train nao pode ser vazio para ajustar PreMatchXGRegressor.")
        validate_no_forbidden_prematch_columns(list(X_train.columns))

        yh = _validate_non_negative_targets(y_home, name="y_home", n_expected=len(X_train))
        ya = _validate_non_negative_targets(y_away, name="y_away", n_expected=len(X_train))

        require_cuda()
        X_proc = self.preprocessor.fit_transform(X_train)

        home_reg = XGBRegressor(**self.xgb_params)
        away_reg = XGBRegressor(**self.xgb_params)
        home_reg.fit(X_proc, yh)
        away_reg.fit(X_proc, ya)
        assert_xgb_cuda(home_reg)
        assert_xgb_cuda(away_reg)

        self._home_model = home_reg
        self._away_model = away_reg
        self._feature_columns = tuple(str(c) for c in X_train.columns)
        self._transformed_columns = tuple(str(c) for c in X_proc.columns)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Retorna `(xg_home_pred, xg_away_pred)` estritamente finitos e >= 0.0."""
        if not self._fitted or self._home_model is None or self._away_model is None:
            raise RuntimeError("PreMatchXGRegressor precisa ser ajustado com fit() antes.")
        assert_xgb_cuda(self._home_model)
        assert_xgb_cuda(self._away_model)
        validate_no_forbidden_prematch_columns(list(X.columns))

        if len(X) == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty.copy()

        missing_cols = [c for c in self._feature_columns if c not in X.columns]
        if missing_cols:
            raise PreMatchXGSchemaError(
                f"Colunas ausentes na inferencia P3: {missing_cols}."
            )

        X_ordered = X.loc[:, list(self._feature_columns)]
        X_proc = self.preprocessor.transform(X_ordered)

        raw_home = np.asarray(self._home_model.predict(X_proc), dtype=np.float64)
        raw_away = np.asarray(self._away_model.predict(X_proc), dtype=np.float64)

        if not np.all(np.isfinite(raw_home)) or not np.all(np.isfinite(raw_away)):
            raise RuntimeError("PreMatchXGRegressor produziu predicao nao finita.")

        xg_home = np.maximum(raw_home, 0.0)
        xg_away = np.maximum(raw_away, 0.0)
        return xg_home, xg_away

    def predict_for_matches(
        self,
        feature_store: FeatureStore,
        target_matches: Sequence[TargetMatchSpec],
        *,
        model_version: str = "unversioned",
        expected_schema_hash: str | None = None,
        expected_cutoff_hours: int | None = None,
        xg_target_model_version: str | None = None,
    ) -> list[PreMatchXGPrediction]:
        """Inferencia end-to-end para partidas historicas ou futuras sem chutes/resultado."""
        if not target_matches:
            return []

        df, meta = feature_store.build_tabular(target_matches)
        if expected_cutoff_hours is not None and meta.cutoff_hours != expected_cutoff_hours:
            raise PreMatchXGSchemaError(
                f"Cutoff do FeatureStore ({meta.cutoff_hours}h) diverge do esperado "
                f"({expected_cutoff_hours}h)."
            )
        if expected_schema_hash is not None and meta.schema_hash != expected_schema_hash:
            raise PreMatchXGSchemaError(
                f"feature_schema_hash do FeatureStore ({meta.schema_hash}) diverge do bundle "
                f"({expected_schema_hash})."
            )

        xg_home, xg_away = self.predict(df)
        preds: list[PreMatchXGPrediction] = []
        for idx, match_id in enumerate(df.index):
            preds.append(
                PreMatchXGPrediction(
                    match_id=str(match_id),
                    xg_home_pred=float(xg_home[idx]),
                    xg_away_pred=float(xg_away[idx]),
                    model_version=model_version,
                    cutoff_hours=meta.cutoff_hours,
                    feature_schema_hash=meta.schema_hash,
                    xg_target_model_version=xg_target_model_version,
                )
            )
        return preds

    def save(self, out_dir: Path | str) -> Path:
        """Salva boosters XGBoost (.ubj) + preprocessador/estado em JSON (sem pickle)."""
        if not self._fitted or self._home_model is None or self._away_model is None:
            raise RuntimeError("PreMatchXGRegressor precisa estar ajustado antes de salvar.")
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        self._home_model.get_booster().save_model(str(target_dir / "home_booster.ubj"))
        self._away_model.get_booster().save_model(str(target_dir / "away_booster.ubj"))

        (target_dir / "preprocessor_state.json").write_text(
            json.dumps(self.preprocessor.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        model_state = {
            "xgb_params": self.xgb_params,
            "frozen": self._fit_locked,
            "feature_columns": list(self._feature_columns),
            "transformed_columns": list(self._transformed_columns),
        }
        (target_dir / "model_state.json").write_text(
            json.dumps(model_state, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return target_dir

    @classmethod
    def load(cls, in_dir: Path | str) -> PreMatchXGRegressor:
        """Carrega regressor P3 salvo em `.ubj` + `.json` (sem pickle)."""
        src_dir = Path(in_dir)
        model_state = json.loads((src_dir / "model_state.json").read_text(encoding="utf-8"))
        prep_state = json.loads((src_dir / "preprocessor_state.json").read_text(encoding="utf-8"))

        model = cls(
            xgb_params=model_state["xgb_params"],
            standardize=bool(prep_state["standardize"]),
            add_missing_indicators=bool(prep_state["add_missing_indicators"]),
        )
        model.preprocessor = TabularFeaturePreprocessor.from_dict(prep_state)

        home_reg = XGBRegressor(**model.xgb_params)
        require_cuda()
        home_reg.load_model(str(src_dir / "home_booster.ubj"))
        home_reg.set_params(device="cuda")
        assert_xgb_cuda(home_reg)
        away_reg = XGBRegressor(**model.xgb_params)
        away_reg.load_model(str(src_dir / "away_booster.ubj"))
        away_reg.set_params(device="cuda")
        assert_xgb_cuda(away_reg)

        model._home_model = home_reg
        model._away_model = away_reg
        model._feature_columns = tuple(str(c) for c in model_state["feature_columns"])
        model._transformed_columns = tuple(str(c) for c in model_state["transformed_columns"])
        model._fitted = True
        model._fit_locked = bool(model_state.get("frozen", False))
        return model


# ---------------------------------------------------------------------------
# Baseline historico de treino (sem vazamento)
# ---------------------------------------------------------------------------


class TrainHistoricalXGBaseline:
    """Baseline de medias historicas de xG ajustado exclusivamente no treino.

    Estima medias por time como mandante e visitante no conjunto de treino, com
    shrinkage opcional (`prior_strength`) para a media global da liga no treino
    (e fallback exato para a media global da liga para times nao vistos no treino).
    """

    def __init__(self, *, prior_strength: float = 0.0) -> None:
        if not math.isfinite(prior_strength) or prior_strength < 0.0:
            raise ValueError("prior_strength deve ser finito e >= 0.")
        self.prior_strength: float = float(prior_strength)
        self._league_home_mean: float = 0.0
        self._league_away_mean: float = 0.0
        self._home_team_means: dict[str, float] = {}
        self._away_team_means: dict[str, float] = {}
        self._fit_match_ids: frozenset[str] = frozenset()
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def fit_match_ids(self) -> frozenset[str]:
        return self._fit_match_ids

    @property
    def league_home_mean(self) -> float:
        return self._league_home_mean

    @property
    def league_away_mean(self) -> float:
        return self._league_away_mean

    def fit(
        self,
        *,
        home_team_ids: Sequence[str],
        away_team_ids: Sequence[str],
        y_home: Sequence[float] | np.ndarray,
        y_away: Sequence[float] | np.ndarray,
        match_ids: Sequence[str] | None = None,
    ) -> TrainHistoricalXGBaseline:
        n = len(home_team_ids)
        if n == 0 or len(away_team_ids) != n:
            raise ValueError("home_team_ids e away_team_ids devem ser nao vazios e de mesmo tamanho.")
        yh = _validate_non_negative_targets(y_home, name="y_home", n_expected=n)
        ya = _validate_non_negative_targets(y_away, name="y_away", n_expected=n)

        require_cuda()
        yh_t = torch.as_tensor(yh, dtype=torch.float64, device="cuda")
        ya_t = torch.as_tensor(ya, dtype=torch.float64, device="cuda")
        league_h, league_a = yh_t.mean(), ya_t.mean()

        def team_means(team_ids: Sequence[str], values: torch.Tensor, league: torch.Tensor) -> dict[str, float]:
            # Identidade/encoding e serializacao ficam no host; todas as estimativas
            # de soma, contagem, media e shrinkage sao calculadas na GPU.
            unique_teams = tuple(dict.fromkeys(str(tid) for tid in team_ids))
            lookup = {tid: idx for idx, tid in enumerate(unique_teams)}
            inverse = torch.as_tensor([lookup[str(tid)] for tid in team_ids], dtype=torch.long, device="cuda")
            sums = torch.zeros(len(unique_teams), dtype=torch.float64, device="cuda").scatter_add_(0, inverse, values)
            counts = torch.bincount(inverse, minlength=len(unique_teams)).to(torch.float64)
            estimates = (sums + self.prior_strength * league) / (counts + self.prior_strength)
            return dict(zip(unique_teams, estimates.cpu().tolist(), strict=True))

        self._home_team_means = team_means(home_team_ids, yh_t, league_h)
        self._away_team_means = team_means(away_team_ids, ya_t, league_a)
        self._league_home_mean = float(league_h.item())
        self._league_away_mean = float(league_a.item())
        self._fit_match_ids = frozenset(str(m) for m in match_ids) if match_ids is not None else frozenset()
        self._fitted = True
        return self

    def predict(
        self,
        home_team_ids: Sequence[str],
        away_team_ids: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("TrainHistoricalXGBaseline precisa ser ajustado com fit() antes.")
        if len(home_team_ids) != len(away_team_ids):
            raise ValueError("home_team_ids e away_team_ids devem ter o mesmo tamanho.")
        pred_h = np.asarray(
            [self._home_team_means.get(str(tid), self._league_home_mean) for tid in home_team_ids],
            dtype=np.float64,
        )
        pred_a = np.asarray(
            [self._away_team_means.get(str(tid), self._league_away_mean) for tid in away_team_ids],
            dtype=np.float64,
        )
        return np.maximum(pred_h, 0.0), np.maximum(pred_a, 0.0)


# ---------------------------------------------------------------------------
# Metricas por lado (MAE/RMSE) e estratificacao por cobertura do alvo
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SideRegressionMetrics:
    """Metricas de regressao (MAE, RMSE, media e vies) para um lado (mandante ou visitante)."""

    side: Literal["home", "away"]
    n_matches: int
    mae: float
    rmse: float
    mean_pred: float
    mean_actual: float
    bias: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "n_matches": self.n_matches,
            "mae": self.mae,
            "rmse": self.rmse,
            "mean_pred": self.mean_pred,
            "mean_actual": self.mean_actual,
            "bias": self.bias,
        }


@dataclass(frozen=True, slots=True)
class DualSideEvaluationMetrics:
    """Avaliacao completa de P3 por lado vs baseline de treino e estratificada por cobertura."""

    n_matches: int
    home: SideRegressionMetrics
    away: SideRegressionMetrics
    combined_mae: float
    combined_rmse: float
    baseline_home: SideRegressionMetrics | None = None
    baseline_away: SideRegressionMetrics | None = None
    baseline_combined_mae: float | None = None
    baseline_combined_rmse: float | None = None
    mae_improvement_vs_baseline: float | None = None
    rmse_improvement_vs_baseline: float | None = None
    by_coverage_stratum: dict[str, dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_matches": self.n_matches,
            "home": self.home.to_dict(),
            "away": self.away.to_dict(),
            "combined_mae": self.combined_mae,
            "combined_rmse": self.combined_rmse,
            "baseline_home": self.baseline_home.to_dict() if self.baseline_home else None,
            "baseline_away": self.baseline_away.to_dict() if self.baseline_away else None,
            "baseline_combined_mae": self.baseline_combined_mae,
            "baseline_combined_rmse": self.baseline_combined_rmse,
            "mae_improvement_vs_baseline": self.mae_improvement_vs_baseline,
            "rmse_improvement_vs_baseline": self.rmse_improvement_vs_baseline,
            "by_coverage_stratum": self.by_coverage_stratum or {},
        }


def compute_side_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    *,
    side: Literal["home", "away"],
) -> SideRegressionMetrics:
    yt = _validate_non_negative_targets(y_true, name=f"y_true_{side}")
    yp = _validate_non_negative_predictions(y_pred, name=f"y_pred_{side}", n_expected=yt.size)
    diff = yp - yt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mean_pred = float(np.mean(yp))
    mean_actual = float(np.mean(yt))
    return SideRegressionMetrics(
        side=side,
        n_matches=int(yt.size),
        mae=mae,
        rmse=rmse,
        mean_pred=mean_pred,
        mean_actual=mean_actual,
        bias=mean_pred - mean_actual,
    )


def evaluate_prematch_xg(
    *,
    y_home_true: Sequence[float] | np.ndarray,
    y_away_true: Sequence[float] | np.ndarray,
    y_home_pred: Sequence[float] | np.ndarray,
    y_away_pred: Sequence[float] | np.ndarray,
    baseline_home_pred: Sequence[float] | np.ndarray | None = None,
    baseline_away_pred: Sequence[float] | np.ndarray | None = None,
    coverage_strata: Sequence[str] | None = None,
) -> DualSideEvaluationMetrics:
    """Calcula MAE/RMSE por lado contra baseline de treino e estratificado por cobertura do alvo."""
    yh_t = _validate_non_negative_targets(y_home_true, name="y_home_true")
    ya_t = _validate_non_negative_targets(y_away_true, name="y_away_true", n_expected=yh_t.size)
    yh_p = _validate_non_negative_predictions(y_home_pred, name="y_home_pred", n_expected=yh_t.size)
    ya_p = _validate_non_negative_predictions(y_away_pred, name="y_away_pred", n_expected=yh_t.size)

    home_m = compute_side_metrics(yh_t, yh_p, side="home")
    away_m = compute_side_metrics(ya_t, ya_p, side="away")
    all_diff = np.concatenate([yh_p - yh_t, ya_p - ya_t])
    comb_mae = float(np.mean(np.abs(all_diff)))
    comb_rmse = float(np.sqrt(np.mean(all_diff * all_diff)))

    base_h_m: SideRegressionMetrics | None = None
    base_a_m: SideRegressionMetrics | None = None
    base_comb_mae: float | None = None
    base_comb_rmse: float | None = None
    mae_imp: float | None = None
    rmse_imp: float | None = None

    bh_p: np.ndarray | None = None
    ba_p: np.ndarray | None = None
    if baseline_home_pred is not None and baseline_away_pred is not None:
        bh_p = _validate_non_negative_predictions(
            baseline_home_pred, name="baseline_home_pred", n_expected=yh_t.size
        )
        ba_p = _validate_non_negative_predictions(
            baseline_away_pred, name="baseline_away_pred", n_expected=yh_t.size
        )
        base_h_m = compute_side_metrics(yh_t, bh_p, side="home")
        base_a_m = compute_side_metrics(ya_t, ba_p, side="away")
        base_diff = np.concatenate([bh_p - yh_t, ba_p - ya_t])
        base_comb_mae = float(np.mean(np.abs(base_diff)))
        base_comb_rmse = float(np.sqrt(np.mean(base_diff * base_diff)))
        mae_imp = base_comb_mae - comb_mae
        rmse_imp = base_comb_rmse - comb_rmse

    stratified: dict[str, dict[str, Any]] = {}
    if coverage_strata is not None:
        if len(coverage_strata) != yh_t.size:
            raise ValueError("coverage_strata deve ter o mesmo tamanho dos vetores avaliados.")
        by_key: dict[str, list[int]] = defaultdict(list)
        for idx, stratum in enumerate(coverage_strata):
            by_key[str(stratum)].append(idx)
        for stratum in sorted(by_key):
            idxs = np.asarray(by_key[stratum], dtype=np.int64)
            sub = evaluate_prematch_xg(
                y_home_true=yh_t[idxs],
                y_away_true=ya_t[idxs],
                y_home_pred=yh_p[idxs],
                y_away_pred=ya_p[idxs],
                baseline_home_pred=bh_p[idxs] if bh_p is not None else None,
                baseline_away_pred=ba_p[idxs] if ba_p is not None else None,
                coverage_strata=None,
            )
            stratified[stratum] = {
                "n_matches": sub.n_matches,
                "home": sub.home.to_dict(),
                "away": sub.away.to_dict(),
                "combined_mae": sub.combined_mae,
                "combined_rmse": sub.combined_rmse,
                "baseline_combined_mae": sub.baseline_combined_mae,
                "baseline_combined_rmse": sub.baseline_combined_rmse,
            }

    return DualSideEvaluationMetrics(
        n_matches=int(yh_t.size),
        home=home_m,
        away=away_m,
        combined_mae=comb_mae,
        combined_rmse=comb_rmse,
        baseline_home=base_h_m,
        baseline_away=base_a_m,
        baseline_combined_mae=base_comb_mae,
        baseline_combined_rmse=base_comb_rmse,
        mae_improvement_vs_baseline=mae_imp,
        rmse_improvement_vs_baseline=rmse_imp,
        by_coverage_stratum=stratified,
    )


# ---------------------------------------------------------------------------
# Diagnosticos separados: criacao de chances vs conversao (R18, PLANO §4.1.3)
# ---------------------------------------------------------------------------

CHANCE_CREATION_DIAGNOSTIC_NOTE = (
    "Diagnostico descritivo de criacao de chances (xg_pred - xg_realized): "
    "mede desvio entre expectativa pre-jogo de chances e xG realizado pos-jogo; "
    "NAO implica causalidade e permanece estritamente separado de conversao."
)

CONVERSION_DIAGNOSTIC_NOTE = (
    "Diagnostico descritivo de conversao/finalizacao (goals - xg_realized): "
    "mede diferenca entre gols marcados e xG realizado pelo modelo auxiliar de chutes; "
    "NAO implica causalidade e permanece estritamente separado do desvio de criacao de P3."
)


@dataclass(frozen=True, slots=True)
class ChanceCreationDiagnosticRow:
    """Desvio de criacao de chances por partida: `xg_pred - xg_realized`."""

    match_id: str
    xg_home_pred: float
    xg_home_realized: float
    creation_deviation_home: float
    xg_away_pred: float
    xg_away_realized: float
    creation_deviation_away: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "xg_home_pred": self.xg_home_pred,
            "xg_home_realized": self.xg_home_realized,
            "creation_deviation_home": self.creation_deviation_home,
            "xg_away_pred": self.xg_away_pred,
            "xg_away_realized": self.xg_away_realized,
            "creation_deviation_away": self.creation_deviation_away,
        }


@dataclass(frozen=True, slots=True)
class ChanceCreationDiagnosticReport:
    """Relatorio agregado do diagnostico de criacao de chances (`xg_pred - xg_realized`)."""

    diagnostic_type: Literal["chance_creation"]
    formula: str
    n_matches: int
    mean_deviation_home: float
    mean_deviation_away: float
    mae_home: float
    mae_away: float
    note: str
    rows: tuple[ChanceCreationDiagnosticRow, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnostic_type": self.diagnostic_type,
            "formula": self.formula,
            "n_matches": self.n_matches,
            "mean_deviation_home": self.mean_deviation_home,
            "mean_deviation_away": self.mean_deviation_away,
            "mae_home": self.mae_home,
            "mae_away": self.mae_away,
            "note": self.note,
            "rows": [r.to_dict() for r in self.rows],
        }


def compute_chance_creation_diagnostics(
    *,
    match_ids: Sequence[str],
    xg_home_pred: Sequence[float] | np.ndarray,
    xg_away_pred: Sequence[float] | np.ndarray,
    xg_home_realized: Sequence[float] | np.ndarray,
    xg_away_realized: Sequence[float] | np.ndarray,
) -> ChanceCreationDiagnosticReport:
    """Calcula diagnostico de criacao de chances (`xg_pred - xg_realized`) separado de gols."""
    n = len(match_ids)
    if n == 0:
        raise ValueError("match_ids nao pode ser vazio para diagnostico de criacao de chances.")
    hp = _validate_non_negative_predictions(xg_home_pred, name="xg_home_pred", n_expected=n)
    ap = _validate_non_negative_predictions(xg_away_pred, name="xg_away_pred", n_expected=n)
    hr = _validate_non_negative_targets(xg_home_realized, name="xg_home_realized", n_expected=n)
    ar = _validate_non_negative_targets(xg_away_realized, name="xg_away_realized", n_expected=n)

    dev_h = hp - hr
    dev_a = ap - ar
    rows = tuple(
        ChanceCreationDiagnosticRow(
            match_id=str(mid),
            xg_home_pred=float(hp[i]),
            xg_home_realized=float(hr[i]),
            creation_deviation_home=float(dev_h[i]),
            xg_away_pred=float(ap[i]),
            xg_away_realized=float(ar[i]),
            creation_deviation_away=float(dev_a[i]),
        )
        for i, mid in enumerate(match_ids)
    )
    return ChanceCreationDiagnosticReport(
        diagnostic_type="chance_creation",
        formula="xg_pred - xg_realized",
        n_matches=n,
        mean_deviation_home=float(np.mean(dev_h)),
        mean_deviation_away=float(np.mean(dev_a)),
        mae_home=float(np.mean(np.abs(dev_h))),
        mae_away=float(np.mean(np.abs(dev_a))),
        note=CHANCE_CREATION_DIAGNOSTIC_NOTE,
        rows=rows,
    )


@dataclass(frozen=True, slots=True)
class ConversionDiagnosticRow:
    """Diagnostico de conversao por partida: `goals - xg_realized` (separado de P3)."""

    match_id: str
    goals_home: float
    xg_home_realized: float
    conversion_gap_home: float
    goals_away: float
    xg_away_realized: float
    conversion_gap_away: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "goals_home": self.goals_home,
            "xg_home_realized": self.xg_home_realized,
            "conversion_gap_home": self.conversion_gap_home,
            "goals_away": self.goals_away,
            "xg_away_realized": self.xg_away_realized,
            "conversion_gap_away": self.conversion_gap_away,
        }


@dataclass(frozen=True, slots=True)
class ConversionDiagnosticReport:
    """Relatorio agregado do diagnostico de conversao (`goals - xg_realized`)."""

    diagnostic_type: Literal["conversion"]
    formula: str
    n_matches: int
    mean_conversion_gap_home: float
    mean_conversion_gap_away: float
    mae_home: float
    mae_away: float
    note: str
    rows: tuple[ConversionDiagnosticRow, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnostic_type": self.diagnostic_type,
            "formula": self.formula,
            "n_matches": self.n_matches,
            "mean_conversion_gap_home": self.mean_conversion_gap_home,
            "mean_conversion_gap_away": self.mean_conversion_gap_away,
            "mae_home": self.mae_home,
            "mae_away": self.mae_away,
            "note": self.note,
            "rows": [r.to_dict() for r in self.rows],
        }


def compute_conversion_diagnostics(
    *,
    match_ids: Sequence[str],
    goals_home: Sequence[float | int] | np.ndarray,
    goals_away: Sequence[float | int] | np.ndarray,
    xg_home_realized: Sequence[float] | np.ndarray,
    xg_away_realized: Sequence[float] | np.ndarray,
) -> ConversionDiagnosticReport:
    """Calcula diagnostico de conversao (`goals - xg_realized`) estritamente separado de P3."""
    n = len(match_ids)
    if n == 0:
        raise ValueError("match_ids nao pode ser vazio para diagnostico de conversao.")
    gh = _validate_non_negative_targets(goals_home, name="goals_home", n_expected=n)
    ga = _validate_non_negative_targets(goals_away, name="goals_away", n_expected=n)
    hr = _validate_non_negative_targets(xg_home_realized, name="xg_home_realized", n_expected=n)
    ar = _validate_non_negative_targets(xg_away_realized, name="xg_away_realized", n_expected=n)

    gap_h = gh - hr
    gap_a = ga - ar
    rows = tuple(
        ConversionDiagnosticRow(
            match_id=str(mid),
            goals_home=float(gh[i]),
            xg_home_realized=float(hr[i]),
            conversion_gap_home=float(gap_h[i]),
            goals_away=float(ga[i]),
            xg_away_realized=float(ar[i]),
            conversion_gap_away=float(gap_a[i]),
        )
        for i, mid in enumerate(match_ids)
    )
    return ConversionDiagnosticReport(
        diagnostic_type="conversion",
        formula="goals - xg_realized",
        n_matches=n,
        mean_conversion_gap_home=float(np.mean(gap_h)),
        mean_conversion_gap_away=float(np.mean(gap_a)),
        mae_home=float(np.mean(np.abs(gap_h))),
        mae_away=float(np.mean(np.abs(gap_a))),
        note=CONVERSION_DIAGNOSTIC_NOTE,
        rows=rows,
    )


# ---------------------------------------------------------------------------
# Serializacao de bundle congelado P3 (sem pickle)
# ---------------------------------------------------------------------------


def collect_runtime_versions() -> dict[str, str]:
    """Coleta versoes do ambiente para auditoria e reprodutibilidade do bundle P3."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "xgboost": xgb.__version__,
    }
    for pkg in ("scikit-learn", "cbp"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "unknown"
    versions["platform"] = sys.platform
    return versions


@dataclass(frozen=True, slots=True)
class PreMatchXGBundleMetadata:
    """Metadados imutaveis do bundle P3 (schema, cutoff, versao do alvo OOF e frozen)."""

    model_version: str
    bundle_format_version: str
    frozen: bool
    created_at: str
    cutoff_hours: int
    feature_schema_version: str
    feature_schema_hash: str
    feature_columns: tuple[str, ...]
    rolling_windows: tuple[int, ...]
    xg_target_model_version: str
    xg_target_is_oof_only: bool
    feature_xg_model_version: str | None
    feature_xg_is_oof: bool
    training_cutoff_utc: str
    dev_seasons: tuple[int, ...]
    n_train_matches: int
    n_excluded_no_target: int
    target_coverage_rate: float
    split_config_version: str
    selected_hyperparams: dict[str, Any]
    versions: dict[str, str]
    diagnostics_contract: dict[str, str]

    def __post_init__(self) -> None:
        if not self.xg_target_is_oof_only:
            raise ValueError("PreMatchXGBundleMetadata exige xg_target_is_oof_only=True.")
        if self.cutoff_hours < 0:
            raise ValueError("cutoff_hours deve ser >= 0.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "bundle_format_version": self.bundle_format_version,
            "frozen": self.frozen,
            "created_at": self.created_at,
            "cutoff_hours": self.cutoff_hours,
            "feature_schema_version": self.feature_schema_version,
            "feature_schema_hash": self.feature_schema_hash,
            "feature_columns": list(self.feature_columns),
            "rolling_windows": list(self.rolling_windows),
            "xg_target_model_version": self.xg_target_model_version,
            "xg_target_is_oof_only": self.xg_target_is_oof_only,
            "feature_xg_model_version": self.feature_xg_model_version,
            "feature_xg_is_oof": self.feature_xg_is_oof,
            "training_cutoff_utc": self.training_cutoff_utc,
            "dev_seasons": list(self.dev_seasons),
            "n_train_matches": self.n_train_matches,
            "n_excluded_no_target": self.n_excluded_no_target,
            "target_coverage_rate": self.target_coverage_rate,
            "split_config_version": self.split_config_version,
            "selected_hyperparams": self.selected_hyperparams,
            "versions": self.versions,
            "diagnostics_contract": self.diagnostics_contract,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PreMatchXGBundleMetadata:
        return cls(
            model_version=str(payload["model_version"]),
            bundle_format_version=str(payload["bundle_format_version"]),
            frozen=bool(payload["frozen"]),
            created_at=str(payload["created_at"]),
            cutoff_hours=int(payload["cutoff_hours"]),
            feature_schema_version=str(payload["feature_schema_version"]),
            feature_schema_hash=str(payload["feature_schema_hash"]),
            feature_columns=tuple(str(c) for c in payload["feature_columns"]),
            rolling_windows=tuple(int(w) for w in payload["rolling_windows"]),
            xg_target_model_version=str(payload["xg_target_model_version"]),
            xg_target_is_oof_only=bool(payload["xg_target_is_oof_only"]),
            feature_xg_model_version=payload.get("feature_xg_model_version"),
            feature_xg_is_oof=bool(payload.get("feature_xg_is_oof", True)),
            training_cutoff_utc=str(payload["training_cutoff_utc"]),
            dev_seasons=tuple(int(s) for s in payload["dev_seasons"]),
            n_train_matches=int(payload["n_train_matches"]),
            n_excluded_no_target=int(payload["n_excluded_no_target"]),
            target_coverage_rate=float(payload["target_coverage_rate"]),
            split_config_version=str(payload["split_config_version"]),
            selected_hyperparams=dict(payload.get("selected_hyperparams", {})),
            versions=dict(payload.get("versions", {})),
            diagnostics_contract=dict(payload.get("diagnostics_contract", {})),
        )


def build_p3_bundle_metadata(
    *,
    model_version: str,
    feature_meta: FeatureBundleMetadata,
    xg_target_model_version: str,
    training_cutoff_utc: datetime | str,
    dev_seasons: Sequence[int],
    n_train_matches: int,
    n_excluded_no_target: int,
    target_coverage_rate: float,
    split_config_version: str,
    selected_hyperparams: Mapping[str, Any],
    frozen: bool = True,
    created_at: datetime | None = None,
) -> PreMatchXGBundleMetadata:
    """Constroi metadados imutaveis do bundle P3 a partir de FeatureBundleMetadata."""
    ts = (created_at or datetime.now(tz=timezone.utc)).astimezone(timezone.utc).isoformat()
    cutoff_str = (
        ensure_utc(training_cutoff_utc, field_name="training_cutoff_utc").isoformat()
        if isinstance(training_cutoff_utc, datetime)
        else str(training_cutoff_utc)
    )
    return PreMatchXGBundleMetadata(
        model_version=model_version,
        bundle_format_version=P3_BUNDLE_FORMAT_VERSION,
        frozen=frozen,
        created_at=ts,
        cutoff_hours=feature_meta.cutoff_hours,
        feature_schema_version=feature_meta.schema_version,
        feature_schema_hash=feature_meta.schema_hash,
        feature_columns=feature_meta.tabular_columns,
        rolling_windows=feature_meta.windows,
        xg_target_model_version=xg_target_model_version,
        xg_target_is_oof_only=True,
        feature_xg_model_version=feature_meta.xg_model_version,
        feature_xg_is_oof=feature_meta.xg_is_oof,
        training_cutoff_utc=cutoff_str,
        dev_seasons=tuple(int(s) for s in dev_seasons),
        n_train_matches=int(n_train_matches),
        n_excluded_no_target=int(n_excluded_no_target),
        target_coverage_rate=float(target_coverage_rate),
        split_config_version=split_config_version,
        selected_hyperparams=dict(selected_hyperparams),
        versions=collect_runtime_versions(),
        diagnostics_contract={
            "chance_creation_formula": "xg_pred - xg_realized",
            "chance_creation_note": CHANCE_CREATION_DIAGNOSTIC_NOTE,
            "conversion_formula": "goals - xg_realized",
            "conversion_note": CONVERSION_DIAGNOSTIC_NOTE,
        },
    )


def save_prematch_xg_bundle(
    bundle_dir: Path | str,
    model: PreMatchXGRegressor,
    metadata: PreMatchXGBundleMetadata,
) -> Path:
    """Persiste bundle completo P3 sem pickle (`.ubj` + `.json`)."""
    out_dir = Path(bundle_dir)
    if metadata.frozen:
        model.freeze()
    model.save(out_dir)
    (out_dir / "bundle_manifest.json").write_text(
        json.dumps(metadata.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_dir


def load_prematch_xg_bundle(
    bundle_dir: Path | str,
) -> tuple[PreMatchXGRegressor, PreMatchXGBundleMetadata]:
    """Carrega regressor P3 e manifesto imutavel de `bundle_dir`."""
    in_dir = Path(bundle_dir)
    model = PreMatchXGRegressor.load(in_dir)
    manifest = json.loads((in_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    metadata = PreMatchXGBundleMetadata.from_dict(manifest)
    if metadata.frozen:
        model.freeze()
    return model, metadata


def predict_with_p3_bundle(
    bundle: Path | str | tuple[PreMatchXGRegressor, PreMatchXGBundleMetadata],
    feature_store: FeatureStore,
    target_matches: Sequence[TargetMatchSpec],
) -> list[PreMatchXGPrediction]:
    """Executa inferencia validando `cutoff_hours` e `feature_schema_hash` do bundle P3."""
    if isinstance(bundle, (Path, str)):
        model, metadata = load_prematch_xg_bundle(bundle)
    else:
        model, metadata = bundle
    return model.predict_for_matches(
        feature_store,
        target_matches,
        model_version=metadata.model_version,
        expected_schema_hash=metadata.feature_schema_hash,
        expected_cutoff_hours=metadata.cutoff_hours,
        xg_target_model_version=metadata.xg_target_model_version,
    )


__all__ = [
    "CHANCE_CREATION_DIAGNOSTIC_NOTE",
    "CONVERSION_DIAGNOSTIC_NOTE",
    "DEFAULT_P3_XGB_PARAMS",
    "FORBIDDEN_PREMATCH_COLUMNS",
    "P3_BUNDLE_FORMAT_VERSION",
    "ChanceCreationDiagnosticReport",
    "ChanceCreationDiagnosticRow",
    "ConversionDiagnosticReport",
    "ConversionDiagnosticRow",
    "DualSideEvaluationMetrics",
    "PreMatchEstimatorProtocol",
    "PreMatchXGBundleMetadata",
    "PreMatchXGPrediction",
    "PreMatchXGRegressor",
    "PreMatchXGSchemaError",
    "PreMatchXGTarget",
    "SideRegressionMetrics",
    "TrainHistoricalXGBaseline",
    "build_p3_bundle_metadata",
    "collect_runtime_versions",
    "compute_chance_creation_diagnostics",
    "compute_conversion_diagnostics",
    "compute_side_metrics",
    "evaluate_prematch_xg",
    "load_prematch_xg_bundle",
    "predict_with_p3_bundle",
    "save_prematch_xg_bundle",
    "validate_no_forbidden_prematch_columns",
]
