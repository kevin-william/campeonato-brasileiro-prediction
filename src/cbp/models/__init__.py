"""Modulo de modelos preditivos (P1 H/D/A), tuning temporal e serializacao (R12+)."""

from cbp.models.base import (
    CANONICAL_CLASSES,
    BaseMatchModel,
    ModelArtifactMetadata,
    compute_model_schema_hash,
    match_result_label,
)
from cbp.models.tuning import (
    DEFAULT_OPTUNA_TRIALS,
    FoldDataBuilder,
    InnerTuningResult,
    ModelFactory,
    NestedFoldResult,
    NestedOOFResult,
    SearchSpaceFn,
    TuningBudget,
    run_nested_temporal_oof,
    tune_on_inner_folds,
)
from cbp.models.xgboost_model import (
    DEFAULT_XGB_MATCH_PARAMS,
    XGBoostMatchModel,
    xgboost_search_space,
)

__all__ = [
    "BaseMatchModel",
    "CANONICAL_CLASSES",
    "DEFAULT_OPTUNA_TRIALS",
    "DEFAULT_XGB_MATCH_PARAMS",
    "FoldDataBuilder",
    "InnerTuningResult",
    "ModelArtifactMetadata",
    "ModelFactory",
    "NestedFoldResult",
    "NestedOOFResult",
    "SearchSpaceFn",
    "TuningBudget",
    "XGBoostMatchModel",
    "compute_model_schema_hash",
    "match_result_label",
    "run_nested_temporal_oof",
    "tune_on_inner_folds",
    "xgboost_search_space",
]
