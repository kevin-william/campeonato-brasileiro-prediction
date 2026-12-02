"""Fonte aberta football-data.co.uk (`BRA.csv`) para odds historicas de mercado (R11)."""

from cbp.sources.football_data.client import (
    FOOTBALL_DATA_CAPABILITIES,
    FOOTBALL_DATA_SOURCE_ID,
    FootballDataClient,
    FootballDataFetchResult,
)
from cbp.sources.football_data.ingest import (
    FootballDataIngestReport,
    FootballDataIngestor,
    OddsCoverageSummary,
    compute_odds_coverage,
)
from cbp.sources.football_data.mapper import (
    BOOKMAKER_COLUMN_SPECS,
    FootballDataMatchRow,
    FootballDataParseReport,
    make_football_data_external_id,
    parse_bra_csv,
)

__all__ = [
    "BOOKMAKER_COLUMN_SPECS",
    "FOOTBALL_DATA_CAPABILITIES",
    "FOOTBALL_DATA_SOURCE_ID",
    "FootballDataClient",
    "FootballDataFetchResult",
    "FootballDataIngestReport",
    "FootballDataIngestor",
    "FootballDataMatchRow",
    "FootballDataParseReport",
    "OddsCoverageSummary",
    "compute_odds_coverage",
    "make_football_data_external_id",
    "parse_bra_csv",
]
