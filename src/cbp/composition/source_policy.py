"""Politica unica de prioridade e fallback entre fontes (PLANO §2.5, §11 e R02).

Esta politica vive fora do dominio e deve ser injetada em ingestao, store e consultas.

Regras:
- Prioridade e deterministica e independe da ordem de chegada das observacoes.
- merge_metrics preserva TODAS as observacoes brutas para auditoria e diagnostico
  de divergencias.
- Fallback so e permitido quando unidade e definicao semantica (definition_id) sao
  equivalentes. Observacoes semanticamente incompativeis nunca sao substituidas
  silenciosamente: ficam preservadas sob chaves proprias e a metrica canonica
  recebe indicador explicito de ausencia (selected=None, is_missing=True).
- A politica padrao e declaradamente provisoria (PLANO §11 #1); alteracoes de
  preferencia ou inclusao de novas fontes ocorrem por configuracao, sem editar o dominio.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, TypeVar

from cbp.domain import DomainValidationError, MetricScope, SourceId, validate_source_id

T = TypeVar("T")


class MetricFamily(StrEnum):
    """Familias de dados/metricas da tabela §2.5 do plano."""

    MATCH_SCHEDULE_SCORE = "match_schedule_score"
    TEAM_STATS = "team_stats"
    PLAYER_STATS = "player_stats"
    SHOTS_COMMENTARY = "shots_commentary"
    LINEUPS = "lineups"
    EVENTS = "events"
    MARKET_ODDS = "market_odds"
    PLAYER_IDENTITY = "player_identity"


@dataclass(frozen=True, slots=True)
class SemanticDefinition:
    """Contrato semantico usado para autorizar ou rejeitar fallback entre fontes."""

    scope: MetricScope
    metric_key: str
    unit: str
    definition_id: str
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.scope, MetricScope):
            raise DomainValidationError("Campo 'scope' deve ser MetricScope.")
        for attr in ("metric_key", "unit", "definition_id"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise DomainValidationError(f"Campo '{attr}' deve ser string nao vazia.")
            object.__setattr__(self, attr, val.strip().lower())

    def is_equivalent_to(self, other: SemanticDefinition) -> bool:
        """Equivalencia semantica exige mesmo escopo, mesma unidade e mesma definicao."""
        return (
            self.scope is other.scope
            and self.unit == other.unit
            and self.definition_id == other.definition_id
        )


@dataclass(frozen=True, slots=True)
class MetricObservation:
    """Observacao bruta com proveniencia e definicao semantica."""

    entity_id: str
    scope: MetricScope
    metric_key: str
    value: float
    source: SourceId
    fetched_at: datetime
    unit: str
    definition_id: str
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.entity_id, str) or not self.entity_id.strip():
            raise DomainValidationError("Campo 'entity_id' deve ser string nao vazia.")
        object.__setattr__(self, "entity_id", self.entity_id.strip())
        if not isinstance(self.scope, MetricScope):
            raise DomainValidationError("Campo 'scope' deve ser MetricScope.")
        for attr in ("metric_key", "unit", "definition_id"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise DomainValidationError(f"Campo '{attr}' deve ser string nao vazia.")
            object.__setattr__(self, attr, val.strip().lower())
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise DomainValidationError("Campo 'value' deve ser numerico.")
        numeric = float(self.value)
        if math.isnan(numeric) or math.isinf(numeric):
            raise DomainValidationError("Campo 'value' deve ser finito.")
        object.__setattr__(self, "value", numeric)
        object.__setattr__(self, "source", validate_source_id(self.source))
        if not isinstance(self.fetched_at, datetime) or self.fetched_at.tzinfo is None:
            raise DomainValidationError("Campo 'fetched_at' exige datetime timezone-aware.")
        object.__setattr__(self, "fetched_at", self.fetched_at.astimezone(timezone.utc))
        if self.observed_at is not None:
            if not isinstance(self.observed_at, datetime) or self.observed_at.tzinfo is None:
                raise DomainValidationError("Campo 'observed_at' exige datetime timezone-aware.")
            object.__setattr__(self, "observed_at", self.observed_at.astimezone(timezone.utc))

    @property
    def semantic_definition(self) -> SemanticDefinition:
        return SemanticDefinition(
            scope=self.scope,
            metric_key=self.metric_key,
            unit=self.unit,
            definition_id=self.definition_id,
        )

    @property
    def distinct_incompatible_key(self) -> str:
        """Chave propria para isolar observacoes semanticamente incompativeis."""
        return f"{self.metric_key}__{self.source}__{self.definition_id}"


@dataclass(frozen=True, slots=True)
class MetricDivergence:
    """Registro auditavel de divergencia numerica ou semantica entre fontes."""

    entity_id: str
    scope: MetricScope
    metric_key: str
    reason: Literal["value_mismatch", "semantic_mismatch"]
    observations: tuple[MetricObservation, ...]
    max_abs_diff: float | None = None


@dataclass(frozen=True, slots=True)
class MergedMetricResult:
    """Resultado da composicao de observacoes preservando dados brutos e ausencias."""

    entity_id: str
    scope: MetricScope
    metric_key: str
    selected: MetricObservation | None
    status: Literal["canonical", "fallback", "missing_incompatible", "missing"]
    raw_observations: tuple[MetricObservation, ...]
    incompatible_by_key: Mapping[str, tuple[MetricObservation, ...]] = field(default_factory=dict)
    divergence: MetricDivergence | None = None

    def __post_init__(self) -> None:
        frozen_map = MappingProxyType(
            {k: tuple(v) for k, v in sorted(self.incompatible_by_key.items())}
        )
        object.__setattr__(self, "incompatible_by_key", frozen_map)

    @property
    def is_missing(self) -> bool:
        return self.selected is None


@dataclass(frozen=True, slots=True)
class FamilyPolicy:
    """Regra de prioridade e fallback para uma familia de dados."""

    family: MetricFamily
    priority: tuple[SourceId, ...]
    allow_fallback: bool = True
    provisional: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.family, MetricFamily):
            raise DomainValidationError("Campo 'family' deve ser MetricFamily.")
        normalized = tuple(validate_source_id(src) for src in self.priority)
        if not normalized:
            raise DomainValidationError(f"FamilyPolicy '{self.family.value}' exige ao menos uma fonte.")
        if len(set(normalized)) != len(normalized):
            raise DomainValidationError(f"FamilyPolicy '{self.family.value}' contem fontes duplicadas.")
        object.__setattr__(self, "priority", normalized)

    @property
    def canonical_source(self) -> SourceId:
        return self.priority[0]

    @property
    def fallback_sources(self) -> tuple[SourceId, ...]:
        return self.priority[1:] if self.allow_fallback else ()


def _canonical_sort_key(obs: MetricObservation) -> tuple[str, datetime, str, str, float]:
    return (obs.source, obs.fetched_at, obs.unit, obs.definition_id, obs.value)


class SourcePolicy:
    """Resolvedor unico de prioridade e fallback entre fontes (injetavel)."""

    def __init__(
        self,
        family_policies: Mapping[MetricFamily, FamilyPolicy],
        canonical_definitions: Mapping[tuple[MetricScope, str], SemanticDefinition] | None = None,
        metric_family_overrides: Mapping[tuple[MetricScope, str], MetricFamily] | None = None,
        *,
        value_tolerance: float = 1e-9,
    ) -> None:
        self._family_policies = MappingProxyType(dict(family_policies))
        self._canonical_definitions = MappingProxyType(dict(canonical_definitions or {}))
        self._metric_family_overrides = MappingProxyType(dict(metric_family_overrides or {}))
        self._value_tolerance = float(value_tolerance)

    @property
    def family_policies(self) -> Mapping[MetricFamily, FamilyPolicy]:
        return self._family_policies

    @property
    def canonical_definitions(self) -> Mapping[tuple[MetricScope, str], SemanticDefinition]:
        return self._canonical_definitions

    def policy_for(self, family: MetricFamily) -> FamilyPolicy:
        if family not in self._family_policies:
            raise KeyError(f"Nenhuma politica configurada para familia '{family.value}'.")
        return self._family_policies[family]

    def priority_for(self, family: MetricFamily) -> tuple[SourceId, ...]:
        policy = self.policy_for(family)
        if policy.allow_fallback:
            return policy.priority
        return (policy.canonical_source,)

    def family_for_metric(self, scope: MetricScope, metric_key: str) -> MetricFamily:
        key = (scope, metric_key.strip().lower())
        if key in self._metric_family_overrides:
            return self._metric_family_overrides[key]
        if scope is MetricScope.TEAM:
            return MetricFamily.TEAM_STATS
        if scope is MetricScope.PLAYER:
            return MetricFamily.PLAYER_STATS
        return MetricFamily.MATCH_SCHEDULE_SCORE

    def select_source(
        self,
        family: MetricFamily,
        available_sources: Iterable[str | SourceId],
    ) -> SourceId | None:
        """Escolhe a fonte de maior prioridade independentemente da ordem de chegada."""
        available = {validate_source_id(src) for src in available_sources}
        for candidate in self.priority_for(family):
            if candidate in available:
                return candidate
        return None

    def resolve_family_value(
        self,
        family: MetricFamily,
        values_by_source: Mapping[str | SourceId, T],
    ) -> tuple[SourceId | None, T | None]:
        """Seleciona o valor pela prioridade da familia, independente da ordem do dict."""
        normalized = {validate_source_id(k): v for k, v in values_by_source.items()}
        chosen = self.select_source(family, normalized.keys())
        if chosen is None:
            return None, None
        return chosen, normalized[chosen]

    def with_family_policy(self, policy: FamilyPolicy) -> SourcePolicy:
        """Retorna nova SourcePolicy com politica atualizada para uma familia."""
        updated = dict(self._family_policies)
        updated[policy.family] = policy
        return SourcePolicy(
            updated,
            canonical_definitions=self._canonical_definitions,
            metric_family_overrides=self._metric_family_overrides,
            value_tolerance=self._value_tolerance,
        )

    def with_canonical_definition(self, definition: SemanticDefinition) -> SourcePolicy:
        """Retorna nova SourcePolicy adicionando/atualizando definicao semantica canonica."""
        updated = dict(self._canonical_definitions)
        updated[(definition.scope, definition.metric_key)] = definition
        return SourcePolicy(
            self._family_policies,
            canonical_definitions=updated,
            metric_family_overrides=self._metric_family_overrides,
            value_tolerance=self._value_tolerance,
        )

    def merge_metrics(
        self,
        observations: Iterable[MetricObservation],
        *,
        family: MetricFamily | None = None,
        expected_definitions: Mapping[tuple[MetricScope, str], SemanticDefinition] | None = None,
    ) -> dict[tuple[str, MetricScope, str], MergedMetricResult]:
        """Compoe observacoes preservando todas as leituras brutas e rejeitando fallback incompativel."""
        grouped: dict[tuple[str, MetricScope, str], list[MetricObservation]] = defaultdict(list)
        for obs in observations:
            grouped[(obs.entity_id, obs.scope, obs.metric_key)].append(obs)

        results: dict[tuple[str, MetricScope, str], MergedMetricResult] = {}
        for key in sorted(grouped, key=lambda item: (item[0], item[1].value, item[2])):
            entity_id, scope, metric_key = key
            resolved_family = family or self.family_for_metric(scope, metric_key)
            expected = (
                expected_definitions.get((scope, metric_key))
                if expected_definitions is not None
                else None
            ) or self._canonical_definitions.get((scope, metric_key))
            results[key] = self._merge_group(
                entity_id=entity_id,
                scope=scope,
                metric_key=metric_key,
                family=resolved_family,
                raw=grouped[key],
                expected_definition=expected,
            )
        return results

    def _merge_group(
        self,
        *,
        entity_id: str,
        scope: MetricScope,
        metric_key: str,
        family: MetricFamily,
        raw: list[MetricObservation],
        expected_definition: SemanticDefinition | None,
    ) -> MergedMetricResult:
        ordered_raw = tuple(sorted(raw, key=_canonical_sort_key))
        if not ordered_raw:
            return MergedMetricResult(
                entity_id=entity_id,
                scope=scope,
                metric_key=metric_key,
                selected=None,
                status="missing",
                raw_observations=(),
            )

        policy = self.policy_for(family)
        allowed_priority = self.priority_for(family)

        # Latest observation per source (deterministic even if multiple snapshots arrive)
        latest_by_source: dict[SourceId, MetricObservation] = {}
        for obs in ordered_raw:
            prev = latest_by_source.get(obs.source)
            if prev is None or (obs.fetched_at, obs.value) >= (prev.fetched_at, prev.value):
                latest_by_source[obs.source] = obs

        # Determine semantic reference: explicit canonical definition takes precedence;
        # otherwise, canonical source observation defines semantics when present.
        reference_def = expected_definition
        if reference_def is None and policy.canonical_source in latest_by_source:
            reference_def = latest_by_source[policy.canonical_source].semantic_definition

        compatible_by_source: dict[SourceId, MetricObservation] = {}
        incompatible_grouped: dict[str, list[MetricObservation]] = defaultdict(list)

        for obs in ordered_raw:
            is_compat = (
                reference_def is not None
                and obs.semantic_definition.is_equivalent_to(reference_def)
            )
            if not is_compat:
                incompatible_grouped[obs.distinct_incompatible_key].append(obs)

        for src, obs in latest_by_source.items():
            is_compat = (
                reference_def is not None
                and obs.semantic_definition.is_equivalent_to(reference_def)
            )
            if is_compat:
                compatible_by_source[src] = obs

        # Select strictly by priority order (arrival-order independent)
        selected: MetricObservation | None = None
        status: Literal["canonical", "fallback", "missing_incompatible", "missing"] = "missing"
        for idx, candidate_src in enumerate(allowed_priority):
            if candidate_src in compatible_by_source:
                selected = compatible_by_source[candidate_src]
                status = "canonical" if idx == 0 else "fallback"
                break

        if selected is None:
            status = "missing_incompatible" if incompatible_grouped else "missing"

        # Audit divergences across sources
        divergence: MetricDivergence | None = None
        if incompatible_grouped:
            divergence = MetricDivergence(
                entity_id=entity_id,
                scope=scope,
                metric_key=metric_key,
                reason="semantic_mismatch",
                observations=ordered_raw,
                max_abs_diff=None,
            )
        elif len(compatible_by_source) >= 2:
            vals = [obs.value for obs in compatible_by_source.values()]
            max_diff = max(vals) - min(vals)
            if max_diff > self._value_tolerance:
                divergence = MetricDivergence(
                    entity_id=entity_id,
                    scope=scope,
                    metric_key=metric_key,
                    reason="value_mismatch",
                    observations=ordered_raw,
                    max_abs_diff=max_diff,
                )

        return MergedMetricResult(
            entity_id=entity_id,
            scope=scope,
            metric_key=metric_key,
            selected=selected,
            status=status,
            raw_observations=ordered_raw,
            incompatible_by_key=incompatible_grouped,
            divergence=divergence,
        )


DEFAULT_CANONICAL_DEFINITIONS: Mapping[tuple[MetricScope, str], SemanticDefinition] = MappingProxyType(
    {
        (MetricScope.TEAM, "goals"): SemanticDefinition(
            scope=MetricScope.TEAM,
            metric_key="goals",
            unit="count",
            definition_id="official_match_goals",
            description="Gols oficiais do placar da partida.",
        ),
        (MetricScope.TEAM, "goals_conceded"): SemanticDefinition(
            scope=MetricScope.TEAM,
            metric_key="goals_conceded",
            unit="count",
            definition_id="official_match_goals_conceded",
            description="Gols sofridos oficiais do placar da partida.",
        ),
        (MetricScope.TEAM, "shots_total"): SemanticDefinition(
            scope=MetricScope.TEAM,
            metric_key="shots_total",
            unit="count",
            definition_id="shots_including_blocked",
            description="Total de finalizacoes incluindo finalizacoes bloqueadas.",
        ),
        (MetricScope.TEAM, "shots_on_target"): SemanticDefinition(
            scope=MetricScope.TEAM,
            metric_key="shots_on_target",
            unit="count",
            definition_id="shots_on_target_standard",
            description="Finalizacoes no gol (gols + defesas do goleiro).",
        ),
        (MetricScope.TEAM, "possession_pct"): SemanticDefinition(
            scope=MetricScope.TEAM,
            metric_key="possession_pct",
            unit="percent",
            definition_id="possession_pct_espn_method",
            description="Posse percentual (0-100) sob definicao canonica da fonte de estatisticas.",
        ),
        (MetricScope.TEAM, "passes_total"): SemanticDefinition(
            scope=MetricScope.TEAM,
            metric_key="passes_total",
            unit="count",
            definition_id="passes_attempted_total",
            description="Total de passes tentados.",
        ),
    }
)


def build_default_source_policy() -> SourcePolicy:
    """Constroi a politica provisoria padrao descrita em PLANO §2.5 e §11 #1."""
    policies = {
        MetricFamily.MATCH_SCHEDULE_SCORE: FamilyPolicy(
            family=MetricFamily.MATCH_SCHEDULE_SCORE,
            priority=(SourceId("dadosfutebol"), SourceId("espn")),
            allow_fallback=True,
            provisional=True,
            notes="dadosfutebol quando cobrir a temporada; fallback explicito para espn.",
        ),
        MetricFamily.TEAM_STATS: FamilyPolicy(
            family=MetricFamily.TEAM_STATS,
            priority=(SourceId("espn"),),
            allow_fallback=True,
            provisional=True,
            notes="ESPN canonica no MVP; fallback permitido apenas para fonte com definicao equivalente validada.",
        ),
        MetricFamily.PLAYER_STATS: FamilyPolicy(
            family=MetricFamily.PLAYER_STATS,
            priority=(SourceId("espn"),),
            allow_fallback=False,
            provisional=True,
            notes="ESPN exclusiva no MVP para estatisticas por jogador.",
        ),
        MetricFamily.SHOTS_COMMENTARY: FamilyPolicy(
            family=MetricFamily.SHOTS_COMMENTARY,
            priority=(SourceId("espn"),),
            allow_fallback=False,
            provisional=True,
            notes="Commentary ESPN e insumo unico do parser de chutes e xG do motor.",
        ),
        MetricFamily.LINEUPS: FamilyPolicy(
            family=MetricFamily.LINEUPS,
            priority=(SourceId("espn"),),
            allow_fallback=False,
            provisional=True,
            notes="ESPN no MVP; ausente permanece ausente.",
        ),
        MetricFamily.EVENTS: FamilyPolicy(
            family=MetricFamily.EVENTS,
            priority=(SourceId("espn"),),
            allow_fallback=False,
            provisional=True,
            notes="Eventos ESPN no MVP; sandbox fixo nao entra.",
        ),
        MetricFamily.MARKET_ODDS: FamilyPolicy(
            family=MetricFamily.MARKET_ODDS,
            priority=(SourceId("football_data"),),
            allow_fallback=False,
            provisional=True,
            notes="football-data.co.uk; abertura p/ feature somente com observed_at valido.",
        ),
        MetricFamily.PLAYER_IDENTITY: FamilyPolicy(
            family=MetricFamily.PLAYER_IDENTITY,
            priority=(SourceId("espn"), SourceId("api_futebol")),
            allow_fallback=True,
            provisional=True,
            notes="Direcao ESPN -> api_futebol para reconciliacao de atletas.",
        ),
    }
    return SourcePolicy(
        family_policies=policies,
        canonical_definitions=DEFAULT_CANONICAL_DEFINITIONS,
        metric_family_overrides={
            (MetricScope.TEAM, "goals"): MetricFamily.MATCH_SCHEDULE_SCORE,
            (MetricScope.TEAM, "goals_conceded"): MetricFamily.MATCH_SCHEDULE_SCORE,
        },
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
