"""Registry de metricas canonicas do dominio (PLANO §2.3 e R01).

Regras:
- Cada metrica e identificada pela chave composta (escopo, metric_key).
  Nomes iguais em escopo de time e jogador sao metricas distintas e nao colidem.
- O dominio define escopo, chave, unidade, definicao semantica e dominio de valores;
  a politica de fonte canonica e fallback pertence a camada de composicao (etapa 02).
- O catalogo inicial deriva exclusivamente de campos comprovados em fixtures/schemas
  locais e do motor de xG, sem exigir contagens artificiais.
- Metricas fora do registry sao classificadas como "extra" e exigem decisao explicita
  antes de entrar no pipeline de modelagem.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from cbp.domain.entities import DomainValidationError

_METRIC_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


class MetricRegistryError(DomainValidationError):
    """Erro base do registry de metricas."""


class DuplicateMetricError(MetricRegistryError):
    """Tentativa de registrar uma chave (escopo, metric_key) ja existente."""


class UnknownMetricError(MetricRegistryError, KeyError):
    """Metrica solicitada nao encontrada no registry."""


class MetricScope(StrEnum):
    TEAM = "team"
    PLAYER = "player"
    MATCH = "match"


@dataclass(frozen=True, slots=True)
class ValueDomain:
    """Dominio numerico valido para valores de uma metrica."""

    min_value: float | None = None
    max_value: float | None = None
    integer_only: bool = False

    def __post_init__(self) -> None:
        if self.min_value is not None and self.max_value is not None:
            if self.min_value > self.max_value:
                raise DomainValidationError(
                    f"ValueDomain invalido: min_value ({self.min_value}) > max_value ({self.max_value})."
                )

    def validate(self, value: float, *, metric_label: str = "metric") -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DomainValidationError(
                f"Valor de '{metric_label}' deve ser numerico, recebido {type(value).__name__}."
            )
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric):
            raise DomainValidationError(f"Valor de '{metric_label}' deve ser finito.")
        if self.integer_only and not numeric.is_integer():
            raise DomainValidationError(
                f"Valor de '{metric_label}' deve ser inteiro, recebido {numeric}."
            )
        if self.min_value is not None and numeric < self.min_value:
            raise DomainValidationError(
                f"Valor de '{metric_label}' ({numeric}) abaixo do minimo ({self.min_value})."
            )
        if self.max_value is not None and numeric > self.max_value:
            raise DomainValidationError(
                f"Valor de '{metric_label}' ({numeric}) acima do maximo ({self.max_value})."
            )
        return numeric


@dataclass(frozen=True, slots=True)
class Metric:
    """Definicao semantica de uma metrica canonica no dominio."""

    scope: MetricScope
    key: str
    unit: str
    definition: str
    domain: ValueDomain
    evidence: str

    def __post_init__(self) -> None:
        if not isinstance(self.scope, MetricScope):
            raise DomainValidationError("Campo 'scope' deve ser MetricScope.")
        if not isinstance(self.key, str) or not _METRIC_KEY_PATTERN.fullmatch(self.key.strip()):
            raise DomainValidationError(
                f"Chave de metrica invalida: {self.key!r}. Use snake_case [a-z][a-z0-9_]{{1,63}}."
            )
        object.__setattr__(self, "key", self.key.strip())
        for attr in ("unit", "definition", "evidence"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise DomainValidationError(f"Campo '{attr}' deve ser string nao vazia.")
            object.__setattr__(self, attr, val.strip())
        if not isinstance(self.domain, ValueDomain):
            raise DomainValidationError("Campo 'domain' deve ser ValueDomain.")

    @property
    def metric_id(self) -> tuple[MetricScope, str]:
        return (self.scope, self.key)


@dataclass(frozen=True, slots=True)
class MetricCoverage:
    """Inventario observado de cobertura de uma metrica em uma temporada."""

    scope: MetricScope
    key: str
    season: int
    present_count: int
    total_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.scope, MetricScope):
            raise DomainValidationError("Campo 'scope' deve ser MetricScope.")
        if not isinstance(self.key, str) or not self.key.strip():
            raise DomainValidationError("Campo 'key' deve ser string nao vazia.")
        object.__setattr__(self, "key", self.key.strip())
        if isinstance(self.season, bool) or not isinstance(self.season, int) or self.season < 1900:
            raise DomainValidationError(f"Temporada invalida: {self.season!r}.")
        if self.present_count < 0 or self.total_count < 0:
            raise DomainValidationError("Contagens de cobertura devem ser >= 0.")
        if self.present_count > self.total_count:
            raise DomainValidationError("present_count nao pode exceder total_count.")

    @property
    def coverage_rate(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.present_count / self.total_count


class MetricRegistry:
    """Catalogo de metricas canonicas indexado por (MetricScope, key)."""

    def __init__(self, metrics: Iterable[Metric] = ()) -> None:
        self._metrics: dict[tuple[MetricScope, str], Metric] = {}
        self._coverage: dict[tuple[MetricScope, str, int], MetricCoverage] = {}
        for metric in metrics:
            self.register(metric)

    def register(self, metric: Metric) -> None:
        if not isinstance(metric, Metric):
            raise DomainValidationError("Registro exige instancia de Metric.")
        if metric.metric_id in self._metrics:
            raise DuplicateMetricError(
                f"Metrica ja registrada para escopo '{metric.scope.value}' e chave '{metric.key}'."
            )
        self._metrics[metric.metric_id] = metric

    def get(self, scope: MetricScope, key: str) -> Metric:
        metric_id = (scope, key)
        if metric_id not in self._metrics:
            raise UnknownMetricError(
                f"Metrica nao registrada: scope='{scope.value}', key='{key}'."
            )
        return self._metrics[metric_id]

    def is_registered(self, scope: MetricScope, key: str) -> bool:
        return (scope, key) in self._metrics

    def classify(self, scope: MetricScope, key: str) -> Literal["canonical", "extra"]:
        """Classifica a metrica como 'canonical' (no registry) ou 'extra' (fora do registry)."""
        return "canonical" if self.is_registered(scope, key) else "extra"

    def validate_value(self, scope: MetricScope, key: str, value: float) -> float:
        metric = self.get(scope, key)
        return metric.domain.validate(value, metric_label=f"{scope.value}:{key}")

    def by_scope(self, scope: MetricScope) -> tuple[Metric, ...]:
        return tuple(
            metric
            for (m_scope, _), metric in sorted(self._metrics.items(), key=lambda item: item[0][1])
            if m_scope == scope
        )

    def all_metrics(self) -> tuple[Metric, ...]:
        return tuple(
            self._metrics[key]
            for key in sorted(self._metrics, key=lambda pair: (pair[0].value, pair[1]))
        )

    def record_coverage(self, coverage: MetricCoverage) -> None:
        if not isinstance(coverage, MetricCoverage):
            raise DomainValidationError("Cobertura exige instancia de MetricCoverage.")
        self._coverage[(coverage.scope, coverage.key, coverage.season)] = coverage

    def coverage_for(self, scope: MetricScope, key: str, season: int) -> MetricCoverage | None:
        return self._coverage.get((scope, key, season))

    def coverage_report(self) -> tuple[MetricCoverage, ...]:
        return tuple(
            self._coverage[k]
            for k in sorted(self._coverage, key=lambda item: (item[2], item[0].value, item[1]))
        )

    def __len__(self) -> int:
        return len(self._metrics)


_NON_NEG_INT = ValueDomain(min_value=0.0, integer_only=True)
_PERCENT_0_100 = ValueDomain(min_value=0.0, max_value=100.0, integer_only=False)
_NON_NEG_FLOAT = ValueDomain(min_value=0.0, integer_only=False)
_MINUTES_0_150 = ValueDomain(min_value=0.0, max_value=150.0, integer_only=True)


INITIAL_CANONICAL_METRICS: tuple[Metric, ...] = (
    # --- Escopo TEAM (evidenciadas em fixtures de partida e schemas locais) ---
    Metric(
        scope=MetricScope.TEAM,
        key="goals",
        unit="count",
        definition="Gols marcados pelo time na partida (incluindo gols contra a favor).",
        domain=_NON_NEG_INT,
        evidence="fixture:match_score",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="goals_conceded",
        unit="count",
        definition="Gols sofridos pelo time na partida.",
        domain=_NON_NEG_INT,
        evidence="fixture:match_score",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="possession_pct",
        unit="percent",
        definition="Percentual de posse de bola do time na partida (0 a 100).",
        domain=_PERCENT_0_100,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="shots_total",
        unit="count",
        definition="Total de finalizacoes do time na partida (incluindo bloqueadas quando contabilizadas no total).",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="shots_on_target",
        unit="count",
        definition="Finalizacoes do time no alvo (gols e chutes defendidos pelo goleiro).",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="shots_off_target",
        unit="count",
        definition="Finalizacoes do time para fora do alvo.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="shots_blocked",
        unit="count",
        definition="Finalizacoes do time bloqueadas por defensores adversarios.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="shots_woodwork",
        unit="count",
        definition="Finalizacoes do time na trave ou travessao.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="corners",
        unit="count",
        definition="Escanteios a favor do time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="fouls",
        unit="count",
        definition="Faltas cometidas pelo time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="offsides",
        unit="count",
        definition="Impedimentos marcados contra o time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="yellow_cards",
        unit="count",
        definition="Cartoes amarelos recebidos pelo time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="red_cards",
        unit="count",
        definition="Cartoes vermelhos recebidos pelo time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="saves",
        unit="count",
        definition="Defesas realizadas pelos goleiros do time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="tackles",
        unit="count",
        definition="Desarmes registrados pelo time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="interceptions",
        unit="count",
        definition="Interceptacoes realizadas pelo time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="passes_total",
        unit="count",
        definition="Total de passes tentados pelo time na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="pass_accuracy_pct",
        unit="percent",
        definition="Percentual de precisao de passes do time na partida (0 a 100).",
        domain=_PERCENT_0_100,
        evidence="schema:team_match_stats",
    ),
    Metric(
        scope=MetricScope.TEAM,
        key="xg_team",
        unit="xg",
        definition="Soma das probabilidades de gol dos chutes validos do time na partida (calculada pelo motor).",
        domain=_NON_NEG_FLOAT,
        evidence="engine:xg_aggregation",
    ),
    # --- Escopo PLAYER (chaves compartilhadas com TEAM nao colidem) ---
    Metric(
        scope=MetricScope.PLAYER,
        key="minutes_played",
        unit="minutes",
        definition="Minutos jogados pelo atleta na partida; ausencia de registro permanece None.",
        domain=_MINUTES_0_150,
        evidence="schema:player_appearance",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="goals",
        unit="count",
        definition="Gols marcados pelo atleta na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="assists",
        unit="count",
        definition="Assistencias registradas pelo atleta na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="shots_total",
        unit="count",
        definition="Total de finalizacoes realizadas pelo atleta na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="shots_on_target",
        unit="count",
        definition="Finalizacoes no alvo realizadas pelo atleta na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="yellow_cards",
        unit="count",
        definition="Cartoes amarelos recebidos pelo atleta na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="red_cards",
        unit="count",
        definition="Cartoes vermelhos recebidos pelo atleta na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="saves",
        unit="count",
        definition="Defesas realizadas pelo atleta (goleiro) na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="fouls",
        unit="count",
        definition="Faltas cometidas pelo atleta na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="tackles",
        unit="count",
        definition="Desarmes realizados pelo atleta na partida.",
        domain=_NON_NEG_INT,
        evidence="schema:player_match_stats",
    ),
    Metric(
        scope=MetricScope.PLAYER,
        key="xg_player",
        unit="xg",
        definition="Soma das probabilidades de gol dos chutes validos do atleta na partida.",
        domain=_NON_NEG_FLOAT,
        evidence="engine:xg_aggregation",
    ),
)


def build_default_registry() -> MetricRegistry:
    """Cria nova instancia do registry populada com o catalogo canonico inicial."""
    return MetricRegistry(INITIAL_CANONICAL_METRICS)


__all__ = [
    "DuplicateMetricError",
    "INITIAL_CANONICAL_METRICS",
    "Metric",
    "MetricCoverage",
    "MetricRegistry",
    "MetricRegistryError",
    "MetricScope",
    "UnknownMetricError",
    "ValueDomain",
    "build_default_registry",
]
