"""Modelo tabular XGBoost (`multi:softprob`) para P1 (H/D/A) sem pickle (R12)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from xgboost import XGBClassifier

from cbp.gpu import assert_xgb_cuda, cuda_xgb_params, require_cuda
from cbp.eval.metrics import encode_labels
from cbp.features.tabular import TabularFeaturePreprocessor
from cbp.models.base import (
    CANONICAL_CLASSES,
    BaseMatchModel,
    ModelArtifactMetadata,
    compute_model_schema_hash,
    utc_now_iso,
)

DEFAULT_XGB_MATCH_PARAMS: dict[str, Any] = {
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "n_estimators": 160,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5.0,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "random_state": 42,
    "n_jobs": 1,
    "tree_method": "hist",
    "device": "cuda",
}


def xgboost_search_space(trial: optuna.Trial) -> dict[str, Any]:
    """Espaco de busca Bayesiana (Optuna) para hiperparametros do XGBoost P1."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 60, 260, step=20),
        "max_depth": trial.suggest_int("max_depth", 2, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
    }


class XGBoostMatchModel(BaseMatchModel):
    """Classificador multiclasse H/D/A baseado em XGBoost + TabularFeaturePreprocessor."""

    def __init__(
        self,
        *,
        hyperparameters: Mapping[str, Any] | None = None,
        add_missing_indicators: bool = True,
        model_version: str = "xgb_p1_v1",
    ) -> None:
        merged = dict(DEFAULT_XGB_MATCH_PARAMS)
        if hyperparameters is not None:
            merged.update(dict(hyperparameters))
        merged["objective"] = "multi:softprob"
        merged["num_class"] = 3
        merged["eval_metric"] = "mlogloss"

        self._hyperparameters: dict[str, Any] = cuda_xgb_params(merged)
        self._add_missing_indicators: bool = bool(add_missing_indicators)
        self._default_version: str = model_version
        self._preprocessor: TabularFeaturePreprocessor = TabularFeaturePreprocessor(
            standardize=False,
            add_missing_indicators=self._add_missing_indicators,
        )
        self._clf: XGBClassifier = XGBClassifier(**self._hyperparameters)
        self._metadata: ModelArtifactMetadata | None = None
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def metadata(self) -> ModelArtifactMetadata:
        if self._metadata is None:
            raise RuntimeError("XGBoostMatchModel precisa ser ajustado com fit() antes.")
        return self._metadata

    @property
    def preprocessor(self) -> TabularFeaturePreprocessor:
        return self._preprocessor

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
    ) -> XGBoostMatchModel:
        if not isinstance(X, pd.DataFrame) or len(X) == 0:
            raise ValueError("X deve ser pd.DataFrame nao vazio.")
        y_idx = encode_labels(list(y))
        if len(X) != len(y_idx):
            raise ValueError(f"Tamanho de X ({len(X)}) diverge de y ({len(y_idx)}).")

        present = set(int(v) for v in np.unique(y_idx))
        if present != {0, 1, 2}:
            raise ValueError(
                f"Treino do XGBoostMatchModel exige todas as 3 classes H/D/A; presentes: {sorted(present)}."
            )

        require_cuda()
        # Ajusta preprocessador estritamente no split de treino
        self._preprocessor = TabularFeaturePreprocessor(
            standardize=False,
            add_missing_indicators=self._add_missing_indicators,
        )
        X_proc = self._preprocessor.fit_transform(X)

        self._clf = XGBClassifier(**self._hyperparameters)
        self._clf.fit(X_proc.to_numpy(dtype=np.float64, copy=False), y_idx)
        assert_xgb_cuda(self._clf)

        feature_schema = tuple(str(c) for c in X.columns)
        resolved_hash = schema_hash or compute_model_schema_hash(
            classes=CANONICAL_CLASSES,
            feature_schema=feature_schema,
            cutoff_hours=cutoff_hours,
            xg_model_version=xg_model_version,
        )
        self._metadata = ModelArtifactMetadata(
            model_name="xgboost",
            model_version=model_version or self._default_version,
            classes=CANONICAL_CLASSES,
            feature_schema=feature_schema,
            schema_hash=resolved_hash,
            cutoff_utc=cutoff_utc or utc_now_iso(),
            cutoff_hours=cutoff_hours,
            created_at=utc_now_iso(),
            hyperparameters=dict(self._hyperparameters),
            preprocessor_state=self._preprocessor.to_dict(),
            auxiliary_xg_cutoff_utc=auxiliary_xg_cutoff_utc,
            xg_model_version=xg_model_version,
            frozen=False,
        )
        self._fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted or self._metadata is None:
            raise RuntimeError("XGBoostMatchModel precisa ser ajustado com fit() antes.")
        if not isinstance(X, pd.DataFrame) or len(X) == 0:
            raise ValueError("X deve ser pd.DataFrame nao vazio na predicao.")

        assert_xgb_cuda(self._clf)
        X_proc = self._preprocessor.transform(X)
        raw = self._clf.predict_proba(X_proc.to_numpy(dtype=np.float64, copy=False))
        return self.normalize_and_validate_proba(raw)

    def save(self, artifact_dir: Path | str) -> Path:
        """Persiste booster em `.ubj` e metadados + preprocessador em JSON (sem pickle)."""
        if not self._fitted or self._metadata is None:
            raise RuntimeError("Nao e possivel salvar XGBoostMatchModel nao ajustado.")
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._clf.get_booster().save_model(str(out_dir / "xgb_booster.ubj"))
        (out_dir / "model_manifest.json").write_text(
            json.dumps(self._metadata.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load(cls, artifact_dir: Path | str) -> XGBoostMatchModel:
        """Recarrega booster `.ubj`, preprocessador e metadados a partir de `artifact_dir`."""
        in_dir = Path(artifact_dir)
        manifest_raw = json.loads((in_dir / "model_manifest.json").read_text(encoding="utf-8"))
        meta = ModelArtifactMetadata.from_dict(manifest_raw)
        if meta.preprocessor_state is None:
            raise ValueError("model_manifest.json nao contem preprocessor_state.")

        model = cls(
            hyperparameters=meta.hyperparameters,
            add_missing_indicators=bool(meta.preprocessor_state.get("add_missing_indicators", True)),
            model_version=meta.model_version,
        )
        model._preprocessor = TabularFeaturePreprocessor.from_dict(meta.preprocessor_state)
        clf = XGBClassifier(**model._hyperparameters)
        require_cuda()
        clf.load_model(str(in_dir / "xgb_booster.ubj"))
        clf.set_params(device="cuda")
        assert_xgb_cuda(clf)
        model._clf = clf
        model._metadata = meta
        model._fitted = True
        return model


__all__ = [
    "DEFAULT_XGB_MATCH_PARAMS",
    "XGBoostMatchModel",
    "xgboost_search_space",
]
