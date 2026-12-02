"""Ingestao segura de odds football-data com vinculo a partidas existentes e relatorio de cobertura (R07, R11).

Regras estritas:
- Usa `TeamAliasResolver` e `MatchIdentityResolver` (etapa 07) para vincular linhas
  do `BRA.csv` a partidas JA existentes no `StoreRepository`.
- NUNCA cria partidas novas a partir de CSV de odds, NUNCA inverte mandante/visitante
  e NUNCA associa partidas ambiguas.
- Persiste `MarketOdds` com `tipo`, `source`, `fetched_at` e `observed_at` somente
  quando comprovado (mantendo `None` para fechamento retrospectivo do `BRA.csv`).
- Nunca exige cobertura fixa: ausencia de odds nao bloqueia modelos e e registrada
  explicitamente no `OddsCoverageSummary`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import MappingProxyType

from cbp.domain import (
    EntityType,
    ExternalRef,
    IdentityMethod,
    MarketOdds,
    Match,
    OddsType,
)
from cbp.mapping.identity import MatchIdentityResolver
from cbp.mapping.overrides import OverrideRegistry
from cbp.mapping.team_alias import TeamAliasResolver
from cbp.sources.football_data.client import FootballDataClient
from cbp.sources.football_data.mapper import (
    FOOTBALL_DATA_SOURCE_ID,
    FootballDataMatchRow,
    FootballDataParseReport,
    parse_bra_csv,
)
from cbp.store.repository import StoreRepository


@dataclass(frozen=True, slots=True)
class OddsCoverageSummary:
    """Resumo auditavel de cobertura de odds no store."""

    total_matches_in_scope: int
    matches_with_odds: int
    matches_without_odds: int
    coverage_rate: float
    by_tipo: Mapping[str, int]
    by_bookmaker: Mapping[str, int]
    with_verified_observed_at: int
    retrospective_only_count: int


@dataclass(frozen=True, slots=True)
class FootballDataIngestReport:
    """Relatorio completo de uma execucao de ingestao de odds football-data."""

    parse_report: FootballDataParseReport
    matched_rows: int
    unmatched_rows: int
    persisted_odds: int
    skipped_unmatched_teams: int
    skipped_ambiguous_matches: int
    unmatched_details: tuple[str, ...]
    coverage: OddsCoverageSummary


def compute_odds_coverage(
    repository: StoreRepository,
    *,
    seasons: Iterable[int] | None = None,
    tipo: OddsType | None = None,
    source: str | None = None,
) -> OddsCoverageSummary:
    """Calcula cobertura real de odds no store para o escopo solicitado."""
    season_set = {int(s) for s in seasons} if seasons is not None else None
    matches = repository.list_matches()
    if season_set is not None:
        matches = [m for m in matches if m.season in season_set]

    total = len(matches)
    with_odds = 0
    by_tipo: Counter[str] = Counter()
    by_bookmaker: Counter[str] = Counter()
    verified_obs = 0
    retrospective_only = 0

    for match in matches:
        odds_list = repository.list_market_odds(match.id, tipo=tipo, source=source)
        if odds_list:
            with_odds += 1
            for odd in odds_list:
                by_tipo[odd.tipo.value] += 1
                by_bookmaker[odd.bookmaker] += 1
                if odd.observed_at is not None:
                    verified_obs += 1
                else:
                    retrospective_only += 1

    without_odds = total - with_odds
    rate = (with_odds / total) if total > 0 else 0.0
    return OddsCoverageSummary(
        total_matches_in_scope=total,
        matches_with_odds=with_odds,
        matches_without_odds=without_odds,
        coverage_rate=rate,
        by_tipo=MappingProxyType(dict(by_tipo)),
        by_bookmaker=MappingProxyType(dict(by_bookmaker)),
        with_verified_observed_at=verified_obs,
        retrospective_only_count=retrospective_only,
    )


class FootballDataIngestor:
    """Ingere odds de `BRA.csv` vinculando com seguranca a partidas existentes no store."""

    def __init__(
        self,
        repository: StoreRepository,
        *,
        team_resolver: TeamAliasResolver | None = None,
        match_resolver: MatchIdentityResolver | None = None,
        overrides: OverrideRegistry | None = None,
        kickoff_tolerance: timedelta = timedelta(hours=48),
    ) -> None:
        self._repo = repository
        self._overrides = overrides or OverrideRegistry()
        self._team_resolver = team_resolver or TeamAliasResolver(repository)
        self._match_resolver = match_resolver or MatchIdentityResolver(
            repository,
            overrides=self._overrides,
            kickoff_tolerance=kickoff_tolerance,
        )
        self._kickoff_tolerance = kickoff_tolerance

    def _find_existing_match(
        self,
        row: FootballDataMatchRow,
        *,
        home_team_id: str,
        away_team_id: str,
        matches_by_id: Mapping[str, Match],
    ) -> tuple[Match | None, IdentityMethod | None, float, str]:
        """Localiza partida existente com seguranca sem criar registros novos."""
        # 0. Override manual
        override = self._overrides.lookup(
            EntityType.MATCH, FOOTBALL_DATA_SOURCE_ID, row.external_match_id
        )
        if override is not None:
            target = matches_by_id.get(override.target_entity_id)
            if target is not None:
                return target, IdentityMethod.MANUAL_OVERRIDE, 1.0, "manual_override"
            return None, None, 0.0, f"override_target_missing:{override.target_entity_id}"

        # 1. ExternalRef ja persistida
        existing_ref = self._repo.get_external_ref(
            EntityType.MATCH, FOOTBALL_DATA_SOURCE_ID, row.external_match_id
        )
        if existing_ref is not None:
            target = matches_by_id.get(existing_ref.entity_id)
            if target is not None:
                return target, IdentityMethod.EXACT_ID, 1.0, "existing_external_ref"

        # 2. Chave composta verificada (season, mandante_id, visitante_id, data_hora)
        #    Mandante e visitante sao estritamente ordenados (nunca inverte A x B).
        same_fixture = [
            m
            for m in matches_by_id.values()
            if m.season == row.season
            and m.mandante_id == home_team_id
            and m.visitante_id == away_team_id
        ]
        if not same_fixture:
            return None, None, 0.0, "no_matching_fixture"

        if row.kickoff_utc is not None:
            within_tol = [
                m
                for m in same_fixture
                if m.data_hora is not None
                and abs(m.data_hora - row.kickoff_utc) <= self._kickoff_tolerance
            ]
            if len(within_tol) == 1:
                return (
                    within_tol[0],
                    IdentityMethod.COMPOSITE_KEY,
                    1.0,
                    "composite_key_within_tolerance",
                )
            if len(within_tol) > 1:
                return None, None, 0.0, "ambiguous_multiple_within_tolerance"

        # Caso unico na temporada (pontos corridos tem 1 confronto A x B por temporada)
        # so aceita se ambos concordarem em temporada e nao houver multiplas partidas
        if len(same_fixture) == 1:
            cand = same_fixture[0]
            if row.kickoff_utc is None or cand.data_hora is None:
                return (
                    cand,
                    IdentityMethod.COMPOSITE_KEY,
                    0.95,
                    "composite_key_unique_fixture_missing_kickoff",
                )
            # Se a diferenca excede tolerancia normal mas e partida adiada dentro de 45 dias
            if abs(cand.data_hora - row.kickoff_utc) <= timedelta(days=45):
                return (
                    cand,
                    IdentityMethod.COMPOSITE_KEY,
                    0.95,
                    "composite_key_postponed_unique_fixture",
                )
            return None, None, 0.0, "kickoff_outside_postponed_window"

        return None, None, 0.0, "ambiguous_multiple_fixtures"

    def ingest_parsed(
        self,
        parse_report: FootballDataParseReport,
        *,
        coverage_seasons: Iterable[int] | None = None,
    ) -> FootballDataIngestReport:
        """Persiste odds validadas de um `FootballDataParseReport` no `StoreRepository`."""
        matches_by_id = {m.id: m for m in self._repo.list_matches()}

        matched_rows = 0
        unmatched_rows = 0
        persisted_odds = 0
        skipped_teams = 0
        skipped_ambiguous = 0
        unmatched_details: list[str] = []

        for row in parse_report.rows:
            home_id = self._team_resolver.resolve_alias(FOOTBALL_DATA_SOURCE_ID, row.home_team)
            away_id = self._team_resolver.resolve_alias(FOOTBALL_DATA_SOURCE_ID, row.away_team)
            if home_id is None or away_id is None:
                unmatched_rows += 1
                skipped_teams += 1
                unmatched_details.append(
                    f"Linha {row.row_index}: time sem alias resolvido "
                    f"(home={row.home_team!r}->{home_id}, away={row.away_team!r}->{away_id})."
                )
                continue

            match, method, confidence, reason = self._find_existing_match(
                row,
                home_team_id=home_id,
                away_team_id=away_id,
                matches_by_id=matches_by_id,
            )
            if match is None or method is None:
                unmatched_rows += 1
                if "ambiguous" in reason:
                    skipped_ambiguous += 1
                unmatched_details.append(
                    f"Linha {row.row_index} ({row.season} {row.home_team} vs {row.away_team}): {reason}."
                )
                continue

            matched_rows += 1
            self._repo.upsert_external_ref(
                ExternalRef(
                    entity_type=EntityType.MATCH,
                    entity_id=match.id,
                    source=FOOTBALL_DATA_SOURCE_ID,
                    external_id=row.external_match_id,
                    metodo=method,
                    confianca=confidence,
                )
            )
            for dto in row.odds:
                self._repo.upsert_market_odds(
                    MarketOdds(
                        match_id=match.id,
                        bookmaker=dto.bookmaker,
                        home=dto.home,
                        draw=dto.draw,
                        away=dto.away,
                        tipo=dto.tipo,
                        source=dto.source,
                        fetched_at=dto.fetched_at,
                        observed_at=dto.observed_at,
                    )
                )
                persisted_odds += 1

        coverage = compute_odds_coverage(
            self._repo,
            seasons=coverage_seasons,
            source=str(FOOTBALL_DATA_SOURCE_ID),
        )
        return FootballDataIngestReport(
            parse_report=parse_report,
            matched_rows=matched_rows,
            unmatched_rows=unmatched_rows,
            persisted_odds=persisted_odds,
            skipped_unmatched_teams=skipped_teams,
            skipped_ambiguous_matches=skipped_ambiguous,
            unmatched_details=tuple(unmatched_details),
            coverage=coverage,
        )

    def ingest_csv_text(
        self,
        csv_text: str,
        *,
        fetched_at: datetime,
        seasons: Iterable[int] | None = None,
        exclude_seasons: Iterable[int] | None = None,
        bookmakers: Iterable[str] | None = None,
    ) -> FootballDataIngestReport:
        """Faz parse de texto CSV e persiste no store."""
        parsed = parse_bra_csv(
            csv_text,
            fetched_at=fetched_at,
            seasons=seasons,
            exclude_seasons=exclude_seasons,
            bookmakers=bookmakers,
        )
        return self.ingest_parsed(parsed, coverage_seasons=seasons)

    def ingest_csv_file(
        self,
        path: str | Path,
        *,
        fetched_at: datetime | None = None,
        seasons: Iterable[int] | None = None,
        exclude_seasons: Iterable[int] | None = None,
        bookmakers: Iterable[str] | None = None,
    ) -> FootballDataIngestReport:
        """Carrega CSV local e ingere odds no store (100% offline)."""
        fetched = FootballDataClient.load_csv_file(path, fetched_at=fetched_at)
        return self.ingest_csv_text(
            fetched.csv_text,
            fetched_at=fetched.fetched_at,
            seasons=seasons,
            exclude_seasons=exclude_seasons,
            bookmakers=bookmakers,
        )


__all__ = [
    "FootballDataIngestReport",
    "FootballDataIngestor",
    "OddsCoverageSummary",
    "compute_odds_coverage",
]
