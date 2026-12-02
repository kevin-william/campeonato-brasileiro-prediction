"""Modulo de modelos preditivos (P1 H/D/A, P3 xG pre-jogo), tuning temporal e serializacao (R12+)."""

from cbp.models.base import (
    CANONICAL_CLASSES,
    BaseMatchModel,
    ModelArtifactMetadata,
    compute_model_schema_hash,
    match_result_label,
)
from cbp.models.dnn_model import (
    DEFAULT_DNN_HYPERPARAMETERS,
    DNN_REPRODUCIBILITY_ATOL,
    TabularDNNModel,
    TabularMLPNet,
    dnn_search_space,
    resolve_torch_device,
    set_deterministic_seed,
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
    "DEFAULT_DNN_HYPERPARAMETERS",
    "DEFAULT_OPTUNA_TRIALS",
    "DEFAULT_XGB_MATCH_PARAMS",
    "DNN_REPRODUCIBILITY_ATOL",
    "FoldDataBuilder",
    "InnerTuningResult",
    "ModelArtifactMetadata",
    "ModelFactory",
    "NestedFoldResult",
    "NestedOOFResult",
    "SearchSpaceFn",
    "TabularDNNModel",
    "TabularMLPNet",
    "TuningBudget",
    "XGBoostMatchModel",
    "compute_model_schema_hash",
    "dnn_search_space",
    "match_result_label",
    "resolve_torch_device",
    "run_nested_temporal_oof",
    "set_deterministic_seed",
    "tune_on_inner_folds",
    "xgboost_search_space",
]
