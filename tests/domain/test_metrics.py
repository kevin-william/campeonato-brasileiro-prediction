"""Testes do registry de metricas canonicas do dominio (R01)."""

from __future__ import annotations

import math

import pytest

from cbp.domain import (
    DomainValidationError,
    DuplicateMetricError,
    Metric,
    MetricCoverage,
    MetricRegistry,
    MetricScope,
    UnknownMetricError,
    ValueDomain,
    build_default_registry,
)


def test_default_registry_separates_team_and_player_scopes_without_collision() -> None:
    """Chaves iguais em escopo TEAM e PLAYER representam metricas distintas."""
    registry = build_default_registry()

    for shared_key in ("goals", "shots_total", "shots_on_target", "saves", "fouls", "tackles"):
        team_metric = registry.get(MetricScope.TEAM, shared_key)
        player_metric = registry.get(MetricScope.PLAYER, shared_key)

        assert team_metric.scope is MetricScope.TEAM
        assert player_metric.scope is MetricScope.PLAYER
        assert team_metric.metric_id != player_metric.metric_id
        assert team_metric.definition != player_metric.definition


def test_default_registry_has_unique_scope_keys_and_no_artificial_count() -> None:
    """Catalogo inicial nao tem duplicatas por escopo e registra evidencias."""
    registry = build_default_registry()
    metrics = registry.all_metrics()

    ids = [m.metric_id for m in metrics]
    assert len(ids) == len(set(ids))
    assert len(registry.by_scope(MetricScope.TEAM)) > 0
    assert len(registry.by_scope(MetricScope.PLAYER)) > 0
    for metric in metrics:
        assert metric.unit
        assert metric.definition
        assert metric.evidence


def test_duplicate_metric_registration_is_rejected() -> None:
    """Registrar a mesma chave (escopo, key) duas vezes lanca DuplicateMetricError."""
    registry = build_default_registry()
    duplicate = Metric(
        scope=MetricScope.TEAM,
        key="shots_total",
        unit="count",
        definition="Definicao duplicada.",
        domain=ValueDomain(min_value=0.0, integer_only=True),
        evidence="test:dup",
    )
    with pytest.raises(DuplicateMetricError):
        registry.register(duplicate)


def test_unregistered_metrics_are_classified_as_extra() -> None:
    """Metricas fora do registry ficam classificadas como 'extra'."""
    registry = build_default_registry()
    assert registry.classify(MetricScope.TEAM, "possession_pct") == "canonical"
    assert registry.classify(MetricScope.TEAM, "metric_nao_catalogada") == "extra"

    with pytest.raises(UnknownMetricError):
        registry.get(MetricScope.TEAM, "metric_nao_catalogada")


def test_value_domain_validation_and_extensibility() -> None:
    """Dominio de valores valida limites, inteiros e NaN/inf; registry e extensivel."""
    registry = build_default_registry()

    assert registry.validate_value(MetricScope.TEAM, "possession_pct", 52.4) == 52.4
    assert registry.validate_value(MetricScope.PLAYER, "minutes_played", 90) == 90.0

    with pytest.raises(DomainValidationError, match="acima do maximo"):
        registry.validate_value(MetricScope.TEAM, "possession_pct", 105.0)
    with pytest.raises(DomainValidationError, match="inteiro"):
        registry.validate_value(MetricScope.TEAM, "corners", 3.5)
    with pytest.raises(DomainValidationError, match="finito"):
        registry.validate_value(MetricScope.TEAM, "xg_team", math.nan)
    with pytest.raises(DomainValidationError, match="numerico"):
        registry.validate_value(MetricScope.TEAM, "goals", True)

    custom_metric = Metric(
        scope=MetricScope.MATCH,
        key="attendance",
        unit="count",
        definition="Publico pagante registrado na partida.",
        domain=ValueDomain(min_value=0.0, integer_only=True),
        evidence="fixture:future_stadium_data",
    )
    registry.register(custom_metric)
    assert registry.classify(MetricScope.MATCH, "attendance") == "canonical"
    assert registry.validate_value(MetricScope.MATCH, "attendance", 45000) == 45000.0


def test_metric_coverage_inventory_by_season() -> None:
    """Registry inventaria cobertura observada por temporada sem exigir contagem fixa."""
    registry = MetricRegistry()
    cov = MetricCoverage(
        scope=MetricScope.TEAM,
        key="shots_total",
        season=2025,
        present_count=375,
        total_count=380,
    )
    registry.record_coverage(cov)

    found = registry.coverage_for(MetricScope.TEAM, "shots_total", 2025)
    assert found == cov
    assert found is not None
    assert found.coverage_rate == pytest.approx(375 / 380)
    assert registry.coverage_report() == (cov,)

    with pytest.raises(DomainValidationError, match="exceder"):
        MetricCoverage(
            scope=MetricScope.TEAM,
            key="shots_total",
            season=2025,
            present_count=381,
            total_count=380,
        )
