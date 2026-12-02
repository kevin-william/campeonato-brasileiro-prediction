"""Camada de composicao: politica unica de fontes fora do dominio."""

from cbp.composition.source_policy import (
    DEFAULT_CANONICAL_DEFINITIONS,
    FamilyPolicy,
    MergedMetricResult,
    MetricDivergence,
    MetricFamily,
    MetricObservation,
    SemanticDefinition,
    SourcePolicy,
    build_default_source_policy,
)

__all__ = [
    "DEFAULT_CANONICAL_DEFINITIONS",
    "FamilyPolicy",
    "MergedMetricResult",
    "MetricDivergence",
    "MetricFamily",
    "MetricObservation",
    "SemanticDefinition",
    "SourcePolicy",
    "build_default_source_policy",
]
