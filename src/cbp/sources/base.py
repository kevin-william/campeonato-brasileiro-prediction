"""Contratos base de adaptadores de fonte, capabilities e registry (PLANO §2.1 e R02).

Regras:
- SourceAdapter e um Protocol runtime_checkable com exatamente os metodos da §2.1.
- SourceCapabilities representa exclusivamente comportamento realmente implementado
  (nao anunciar Shot antes do parser da etapa 08).
- Invocar operacao nao suportada falha explicitamente com UnsupportedCapabilityError.
- SourceRegistry registra adapters por nome e capacidades sem alterar o dominio.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, runtime_checkable

from cbp.domain import MetricScope, SourceId, validate_source_id
from cbp.sources.dtos import (
    CompetitionDTO,
    MatchDTO,
    MatchDetailDTO,
    SourceMatchKey,
    TeamDTO,
)


class SourceError(RuntimeError):
    """Erro base da camada de fontes."""


class UnsupportedCapabilityError(SourceError):
    """Operacao ou entidade nao suportada pelo adapter solicitado."""

    def __init__(self, source: str, capability: Capability | str) -> None:
        cap_name = capability.value if isinstance(capability, Capability) else str(capability)
        self.source = source
        self.capability = cap_name
        super().__init__(
            f"Fonte '{source}' nao suporta a capacidade '{cap_name}'."
        )


class DuplicateSourceError(SourceError):
    """Tentativa de registrar dois adapters com o mesmo SourceId."""


class SourceNotFoundError(SourceError, KeyError):
    """Adapter nao registrado no SourceRegistry."""


class Capability(StrEnum):
    """Capacidades declaraveis por um SourceAdapter implementado.

    Nota (R02): Shot nao consta aqui porque e produzido pelo parser (etapa 08)
    a partir do commentary, nunca anunciado diretamente por um adapter sem parser.
    """

    COMPETITIONS = "competitions"
    TEAMS = "teams"
    MATCHES = "matches"
    MATCH_DETAIL = "match_detail"
    TEAM_STATS = "team_stats"
    PLAYER_STATS = "player_stats"
    LINEUPS = "lineups"
    PLAYER_APPEARANCES = "player_appearances"
    EVENTS = "events"
    COMMENTARY = "commentary"
    ROSTER = "roster"
    MARKET_ODDS = "market_odds"


@dataclass(frozen=True, slots=True)
class SourceCapabilities:
    """Declaracao verificavel do que uma fonte efetivamente preenche."""

    operations: frozenset[Capability] = field(default_factory=frozenset)
    team_metrics: frozenset[str] = field(default_factory=frozenset)
    player_metrics: frozenset[str] = field(default_factory=frozenset)
    seasons: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        ops = frozenset(self.operations)
        for op in ops:
            if not isinstance(op, Capability):
                raise TypeError(f"Capability invalida: {op!r}.")
        object.__setattr__(self, "operations", ops)
        object.__setattr__(self, "team_metrics", frozenset(self.team_metrics))
        object.__setattr__(self, "player_metrics", frozenset(self.player_metrics))
        object.__setattr__(self, "seasons", frozenset(self.seasons))

    def supports(self, capability: Capability) -> bool:
        return capability in self.operations

    def require(self, source_name: str, capability: Capability) -> None:
        if not self.supports(capability):
            raise UnsupportedCapabilityError(source_name, capability)

    def supports_metric(self, scope: MetricScope, key: str) -> bool:
        if scope is MetricScope.TEAM:
            return key in self.team_metrics
        if scope is MetricScope.PLAYER:
            return key in self.player_metrics
        return False


@runtime_checkable
class SourceAdapter(Protocol):
    """Interface padrao de fonte (PLANO §2.1)."""

    name: str
    capabilities: SourceCapabilities

    def competitions(self, season: int) -> Iterable[CompetitionDTO]: ...

    def teams(self, competition_id: str) -> Iterable[TeamDTO]: ...

    def matches(self, competition_id: str, season: int) -> Iterable[MatchDTO]: ...

    def match_detail(self, match_key: SourceMatchKey) -> MatchDetailDTO: ...


def ensure_capability(adapter: SourceAdapter, capability: Capability) -> None:
    """Valida que um adapter declara a capacidade exigida antes de usa-la."""
    adapter.capabilities.require(adapter.name, capability)


class SourceRegistry:
    """Registro extensivel de adapters por nome e capacidades implementadas."""

    def __init__(self, adapters: Iterable[SourceAdapter] = ()) -> None:
        self._adapters: dict[SourceId, SourceAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: SourceAdapter, *, replace: bool = False) -> None:
        if not isinstance(adapter, SourceAdapter):
            raise TypeError(
                f"Objeto {type(adapter).__name__} nao satisfaz o Protocol SourceAdapter."
            )
        if not isinstance(adapter.capabilities, SourceCapabilities):
            raise TypeError(
                f"Adapter '{adapter.name}' deve expor capabilities como SourceCapabilities."
            )
        source_id = validate_source_id(adapter.name)
        if source_id in self._adapters and not replace:
            raise DuplicateSourceError(
                f"Fonte '{source_id}' ja esta registrada no SourceRegistry."
            )
        self._adapters[source_id] = adapter

    def get(self, source_name: str | SourceId) -> SourceAdapter:
        source_id = validate_source_id(source_name)
        if source_id not in self._adapters:
            available = ", ".join(sorted(self._adapters))
            raise SourceNotFoundError(
                f"Fonte '{source_id}' nao registrada. Disponiveis: {available}."
            )
        return self._adapters[source_id]

    def get_for_capability(
        self,
        source_name: str | SourceId,
        capability: Capability,
    ) -> SourceAdapter:
        """Retorna adapter exigindo que ele implemente a capability solicitada."""
        adapter = self.get(source_name)
        ensure_capability(adapter, capability)
        return adapter

    def by_capability(self, capability: Capability) -> tuple[SourceAdapter, ...]:
        return tuple(
            adapter
            for _, adapter in sorted(self._adapters.items(), key=lambda item: item[0])
            if adapter.capabilities.supports(capability)
        )

    def list_sources(self) -> tuple[SourceId, ...]:
        return tuple(sorted(self._adapters))

    def __contains__(self, source_name: object) -> bool:
        if not isinstance(source_name, str):
            return False
        try:
            return validate_source_id(source_name) in self._adapters
        except ValueError:
            return False

    def __len__(self) -> int:
        return len(self._adapters)


__all__ = [
    "Capability",
    "DuplicateSourceError",
    "SourceAdapter",
    "SourceCapabilities",
    "SourceError",
    "SourceNotFoundError",
    "SourceRegistry",
    "UnsupportedCapabilityError",
    "ensure_capability",
]
