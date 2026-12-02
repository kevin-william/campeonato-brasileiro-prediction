"""Adaptador da fonte dadosfutebol (endpoints comprovados no plano free)."""

from cbp.sources.dadosfutebol.client import (
    DADOSFUTEBOL_CAPABILITIES,
    AccountQuotaStatus,
    DadosFutebolClient,
    register_dadosfutebol,
)
from cbp.sources.dadosfutebol.mapper import (
    DADOSFUTEBOL_SOURCE_ID,
    DadosFutebolMappingError,
    MappedRoundsResult,
    SeasonCoverageUnavailableError,
    SeasonMismatchError,
    StandingsRow,
    StatusDiagnostic,
    build_standings_table,
    map_competitions,
    map_rounds,
)

__all__ = [
    "AccountQuotaStatus",
    "DADOSFUTEBOL_CAPABILITIES",
    "DADOSFUTEBOL_SOURCE_ID",
    "DadosFutebolClient",
    "DadosFutebolMappingError",
    "MappedRoundsResult",
    "SeasonCoverageUnavailableError",
    "SeasonMismatchError",
    "StandingsRow",
    "StatusDiagnostic",
    "build_standings_table",
    "map_competitions",
    "map_rounds",
    "register_dadosfutebol",
]
