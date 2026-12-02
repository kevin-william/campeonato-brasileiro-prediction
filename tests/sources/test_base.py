"""Testes de contratos SourceAdapter, DTOs externos, capabilities e SourcePolicy (R02)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone

import pytest

from cbp.composition import (
    FamilyPolicy,
    MetricFamily,
    MetricObservation,
    SemanticDefinition,
    SourcePolicy,
    build_default_source_policy,
)
from cbp.domain import (
    CompetitionStatus,
    CompetitionType,
    MatchSide,
    MatchStatus,
    MatchVenueMode,
    MetricScope,
    SourceId,
)
from cbp.sources import (
    Capability,
    CompetitionDTO,
    DuplicateSourceError,
    MatchDetailDTO,
    MatchDTO,
    SourceAdapter,
    SourceCapabilities,
    SourceMatchKey,
    SourceNotFoundError,
    SourceRegistry,
    TeamDTO,
    TeamStatDTO,
    UnsupportedCapabilityError,
    ensure_capability,
)

UTC_T1 = datetime(2026, 2, 1, 18, 0, tzinfo=timezone.utc)
UTC_T2 = datetime(2026, 2, 1, 18, 5, tzinfo=timezone.utc)


class FakeScheduleAdapter:
    """Adapter fake que implementa apenas competicoes, times e lista de partidas."""

    def __init__(self, name: str = "fake_schedule") -> None:
        self.name = name
        self.capabilities = SourceCapabilities(
            operations=frozenset(
                {Capability.COMPETITIONS, Capability.TEAMS, Capability.MATCHES}
            ),
            seasons=frozenset({2026}),
        )

    def competitions(self, season: int) -> Iterable[CompetitionDTO]:
        ensure_capability(self, Capability.COMPETITIONS)
        return (
            CompetitionDTO(
                source=SourceId(self.name),
                external_id="comp_ext_3",
                nome="Brasileirao Serie A",
                temporada=season,
                tipo=CompetitionType.PONTOS_CORRIDOS,
                status=CompetitionStatus.EM_ANDAMENTO,
                fetched_at=UTC_T1,
            ),
        )

    def teams(self, competition_id: str) -> Iterable[TeamDTO]:
        ensure_capability(self, Capability.TEAMS)
        return (
            TeamDTO(
                source=SourceId(self.name),
                external_id="team_ext_3",
                nome="Atletico Mineiro",
                sigla="CAM",
                fetched_at=UTC_T1,
            ),
        )

    def matches(self, competition_id: str, season: int) -> Iterable[MatchDTO]:
        ensure_capability(self, Capability.MATCHES)
        return (
            MatchDTO(
                source=SourceId(self.name),
                external_id="match_ext_2706",
                external_competition_id=competition_id,
                season=season,
                rodada=1,
                data_hora=UTC_T1,
                home_team_external_id="team_ext_3",
                away_team_external_id="team_ext_2",
                placar_m=2,
                placar_v=2,
                status=MatchStatus.FINALIZADO,
                mando=MatchVenueMode.MANDANTE_NORMAL,
                fetched_at=UTC_T1,
            ),
        )

    def match_detail(self, match_key: SourceMatchKey) -> MatchDetailDTO:
        ensure_capability(self, Capability.MATCH_DETAIL)
        raise AssertionError("unreachable")


class FakeStatsAdapter(FakeScheduleAdapter):
    """Adapter fake com suporte a match_detail e team_stats."""

    def __init__(self, name: str = "fake_stats") -> None:
        super().__init__(name=name)
        self.capabilities = SourceCapabilities(
            operations=frozenset(
                {
                    Capability.COMPETITIONS,
                    Capability.TEAMS,
                    Capability.MATCHES,
                    Capability.MATCH_DETAIL,
                    Capability.TEAM_STATS,
                }
            ),
            team_metrics=frozenset({"shots_total", "possession_pct"}),
            seasons=frozenset({2025, 2026}),
        )

    def match_detail(self, match_key: SourceMatchKey) -> MatchDetailDTO:
        ensure_capability(self, Capability.MATCH_DETAIL)
        match = next(iter(self.matches(match_key.external_competition_id or "comp_ext_3", 2026)))
        stat = TeamStatDTO(
            source=SourceId(self.name),
            external_match_id=match_key.external_match_id,
            team_external_id="team_ext_3",
            side=MatchSide.HOME,
            metric_key="shots_total",
            value=14,
            fetched_at=UTC_T1,
            unit="count",
            definition_id="shots_including_blocked",
        )
        return MatchDetailDTO(match=match, team_stats=(stat,))


def test_fake_satisfies_protocol_and_dtos_use_external_ids_only() -> None:
    """Fake satisfaz Protocol runtime_checkable e produz DTOs com IDs externos."""
    adapter = FakeScheduleAdapter()
    assert isinstance(adapter, SourceAdapter)

    matches = list(adapter.matches("comp_ext_3", 2026))
    assert len(matches) == 1
    dto = matches[0]
    assert dto.external_id == "match_ext_2706"
    assert dto.home_team_external_id == "team_ext_3"
    assert dto.source == SourceId("fake_schedule")
    assert not hasattr(dto, "id")
    assert not hasattr(dto, "mandante_id")


def test_unsupported_capability_fails_explicitly_and_shots_not_announced() -> None:
    """Operacao sem capability falha com UnsupportedCapabilityError; Shot nao e anunciado."""
    adapter = FakeScheduleAdapter()
    assert "shots" not in {c.value for c in Capability}
    assert adapter.capabilities.supports(Capability.MATCHES) is True
    assert adapter.capabilities.supports(Capability.MATCH_DETAIL) is False

    key = SourceMatchKey(source=SourceId("fake_schedule"), external_match_id="match_ext_2706")
    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        adapter.match_detail(key)
    assert exc_info.value.source == "fake_schedule"
    assert exc_info.value.capability == "match_detail"

    registry = SourceRegistry([adapter])
    with pytest.raises(UnsupportedCapabilityError, match="match_detail"):
        registry.get_for_capability("fake_schedule", Capability.MATCH_DETAIL)


def test_source_registry_registration_and_extensible_source_without_domain_edit() -> None:
    """Registrar fonte nova nao requer editar o dominio e valida duplicatas/ausencia."""
    brand_new = FakeStatsAdapter(name="nova_fonte_2027")
    registry = SourceRegistry()
    registry.register(brand_new)

    assert "nova_fonte_2027" in registry
    assert registry.list_sources() == (SourceId("nova_fonte_2027"),)
    assert registry.by_capability(Capability.TEAM_STATS) == (brand_new,)
    assert brand_new.capabilities.supports_metric(MetricScope.TEAM, "shots_total") is True
    assert brand_new.capabilities.supports_metric(MetricScope.PLAYER, "shots_total") is False

    with pytest.raises(DuplicateSourceError):
        registry.register(brand_new)
    with pytest.raises(SourceNotFoundError):
        registry.get("inexistente")


def test_policy_priority_is_order_independent_and_preserves_divergent_observations() -> None:
    """Prioridade independe da ordem de chegada e preserva observacoes divergentes."""
    policy = build_default_source_policy()
    obs_df = MetricObservation(
        entity_id="match_2706:home",
        scope=MetricScope.TEAM,
        metric_key="goals",
        value=2,
        source=SourceId("dadosfutebol"),
        fetched_at=UTC_T1,
        unit="count",
        definition_id="official_match_goals",
    )
    obs_espn = MetricObservation(
        entity_id="match_2706:home",
        scope=MetricScope.TEAM,
        metric_key="goals",
        value=3,
        source=SourceId("espn"),
        fetched_at=UTC_T2,
        unit="count",
        definition_id="official_match_goals",
    )

    res_a = policy.merge_metrics([obs_df, obs_espn])[("match_2706:home", MetricScope.TEAM, "goals")]
    res_b = policy.merge_metrics([obs_espn, obs_df])[("match_2706:home", MetricScope.TEAM, "goals")]

    assert res_a == res_b
    assert res_a.status == "canonical"
    assert res_a.is_missing is False
    assert res_a.selected == obs_df
    assert set(res_a.raw_observations) == {obs_df, obs_espn}
    assert res_a.divergence is not None
    assert res_a.divergence.reason == "value_mismatch"
    assert res_a.divergence.max_abs_diff == pytest.approx(1.0)


def test_incompatible_definition_or_unit_is_rejected_as_fallback_and_isolated() -> None:
    """Divergencia semantica (§1.2) nao vira fallback numerico; fica sob chave propria."""
    base_policy = build_default_source_policy()
    # Mesmo se api_futebol estiver na lista de prioridade, definicao incompativel e rejeitada
    policy = base_policy.with_family_policy(
        FamilyPolicy(
            family=MetricFamily.TEAM_STATS,
            priority=(SourceId("espn"), SourceId("api_futebol")),
            allow_fallback=True,
        )
    )

    obs_espn = MetricObservation(
        entity_id="match_2706:cam",
        scope=MetricScope.TEAM,
        metric_key="shots_total",
        value=14,
        source=SourceId("espn"),
        fetched_at=UTC_T1,
        unit="count",
        definition_id="shots_including_blocked",
    )
    obs_af = MetricObservation(
        entity_id="match_2706:cam",
        scope=MetricScope.TEAM,
        metric_key="shots_total",
        value=5,
        source=SourceId("api_futebol"),
        fetched_at=UTC_T2,
        unit="count",
        definition_id="shots_excluding_blocked",
    )

    # Caso 1: apenas a fonte incompativel chegou -> ausencia explicita + isolada sob chave propria
    only_incompat = policy.merge_metrics([obs_af])[("match_2706:cam", MetricScope.TEAM, "shots_total")]
    assert only_incompat.selected is None
    assert only_incompat.is_missing is True
    assert only_incompat.status == "missing_incompatible"
    assert only_incompat.raw_observations == (obs_af,)
    assert "shots_total__api_futebol__shots_excluding_blocked" in only_incompat.incompatible_by_key
    assert only_incompat.divergence is not None
    assert only_incompat.divergence.reason == "semantic_mismatch"
    assert only_incompat.divergence.max_abs_diff is None

    # Caso 2: ambas chegaram em ordens inversas -> ESPN canonica vence, AF preservada separadamente
    both_ab = policy.merge_metrics([obs_espn, obs_af])[("match_2706:cam", MetricScope.TEAM, "shots_total")]
    both_ba = policy.merge_metrics([obs_af, obs_espn])[("match_2706:cam", MetricScope.TEAM, "shots_total")]
    assert both_ab == both_ba
    assert both_ab.selected == obs_espn
    assert both_ab.status == "canonical"
    assert len(both_ab.raw_observations) == 2
    assert "shots_total__api_futebol__shots_excluding_blocked" in both_ab.incompatible_by_key

    # Caso 3: unidade diferente tambem e rejeitada como fallback
    obs_ratio_poss = MetricObservation(
        entity_id="match_2706:cam",
        scope=MetricScope.TEAM,
        metric_key="possession_pct",
        value=0.524,
        source=SourceId("api_futebol"),
        fetched_at=UTC_T2,
        unit="ratio",
        definition_id="possession_pct_espn_method",
    )
    poss_res = policy.merge_metrics([obs_ratio_poss])[
        ("match_2706:cam", MetricScope.TEAM, "possession_pct")
    ]
    assert poss_res.selected is None
    assert poss_res.status == "missing_incompatible"


def test_equivalent_fallback_source_configured_without_changing_domain() -> None:
    """Fonte nova com unidade e definicao equivalentes funciona como fallback por configuracao."""
    policy = build_default_source_policy().with_family_policy(
        FamilyPolicy(
            family=MetricFamily.TEAM_STATS,
            priority=(SourceId("espn"), SourceId("verified_partner")),
            allow_fallback=True,
        )
    )
    partner_obs = MetricObservation(
        entity_id="match_2706:cam",
        scope=MetricScope.TEAM,
        metric_key="shots_total",
        value=14,
        source=SourceId("verified_partner"),
        fetched_at=UTC_T1,
        unit="count",
        definition_id="shots_including_blocked",
    )

    merged = policy.merge_metrics([partner_obs])[("match_2706:cam", MetricScope.TEAM, "shots_total")]
    assert merged.status == "fallback"
    assert merged.selected == partner_obs
    assert merged.is_missing is False
    assert merged.divergence is None

    # Injetabilidade: dois consumidores independentes compartilham a mesma instancia de SourcePolicy
    def ingest_consumer(p: SourcePolicy) -> SourceId | None:
        return p.select_source(MetricFamily.MATCH_SCHEDULE_SCORE, ["espn", "dadosfutebol"])

    def query_consumer(p: SourcePolicy) -> tuple[SourceId | None, int | None]:
        return p.resolve_family_value(
            MetricFamily.MATCH_SCHEDULE_SCORE,
            {"espn": 1, "dadosfutebol": 2},
        )

    assert ingest_consumer(policy) == SourceId("dadosfutebol")
    assert query_consumer(policy) == (SourceId("dadosfutebol"), 2)

    # Definicao canonica customizada para nova metrica
    custom_def = SemanticDefinition(
        scope=MetricScope.TEAM,
        metric_key="progressive_passes",
        unit="count",
        definition_id="prog_passes_10m",
    )
    extended_policy = policy.with_canonical_definition(custom_def)
    assert extended_policy.canonical_definitions[(MetricScope.TEAM, "progressive_passes")] == custom_def


def test_unverified_fallback_without_canonical_definition_is_rejected() -> None:
    """Sem fonte canonica e sem definicao canonica declarada, fallback nao e promovido."""
    policy = build_default_source_policy().with_family_policy(
        FamilyPolicy(
            family=MetricFamily.TEAM_STATS,
            priority=(SourceId("espn"), SourceId("partner_a"), SourceId("partner_b")),
            allow_fallback=True,
        )
    )

    # 'corners' nao tem SemanticDefinition em DEFAULT_CANONICAL_DEFINITIONS e ESPN esta ausente
    obs_a = MetricObservation(
        entity_id="match_2706:cam",
        scope=MetricScope.TEAM,
        metric_key="corners",
        value=6,
        source=SourceId("partner_a"),
        fetched_at=UTC_T1,
        unit="count",
        definition_id="corners_definition_a",
    )
    obs_b = MetricObservation(
        entity_id="match_2706:cam",
        scope=MetricScope.TEAM,
        metric_key="corners",
        value=5,
        source=SourceId("partner_b"),
        fetched_at=UTC_T2,
        unit="count",
        definition_id="corners_definition_b",
    )

    # Caso 1: fallback unico sem contrato semantico canonico declarado
    single_res = policy.merge_metrics([obs_a])[("match_2706:cam", MetricScope.TEAM, "corners")]
    assert single_res.selected is None
    assert single_res.is_missing is True
    assert single_res.status == "missing_incompatible"
    assert single_res.raw_observations == (obs_a,)
    assert "corners__partner_a__corners_definition_a" in single_res.incompatible_by_key
    assert single_res.divergence is not None
    assert single_res.divergence.reason == "semantic_mismatch"
    assert single_res.divergence.max_abs_diff is None

    # Caso 2: dois fallbacks conflitantes sem fonte canonica nem contrato declarado
    both_res = policy.merge_metrics([obs_b, obs_a])[("match_2706:cam", MetricScope.TEAM, "corners")]
    assert both_res.selected is None
    assert both_res.is_missing is True
    assert both_res.status == "missing_incompatible"
    assert set(both_res.raw_observations) == {obs_a, obs_b}
    assert "corners__partner_a__corners_definition_a" in both_res.incompatible_by_key
    assert "corners__partner_b__corners_definition_b" in both_res.incompatible_by_key
    assert both_res.divergence is not None
    assert both_res.divergence.reason == "semantic_mismatch"
    assert both_res.divergence.max_abs_diff is None

    # Caso 3: declarando explicitamente a definicao canonica, apenas o fallback equivalente e aceito
    declared_policy = policy.with_canonical_definition(
        SemanticDefinition(
            scope=MetricScope.TEAM,
            metric_key="corners",
            unit="count",
            definition_id="corners_definition_a",
        )
    )
    resolved = declared_policy.merge_metrics([obs_b, obs_a])[
        ("match_2706:cam", MetricScope.TEAM, "corners")
    ]
    assert resolved.status == "fallback"
    assert resolved.selected == obs_a
    assert resolved.is_missing is False
    assert "corners__partner_b__corners_definition_b" in resolved.incompatible_by_key
    assert resolved.divergence is not None
    assert resolved.divergence.reason == "semantic_mismatch"
