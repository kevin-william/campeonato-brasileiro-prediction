"""Testes offline do client, mapper e ingestor football-data (`BRA.csv`) (R11)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from cbp.domain import (
    Competition,
    CompetitionStatus,
    CompetitionType,
    Match,
    MatchStatus,
    MatchVenueMode,
    OddsType,
    Team,
)
from cbp.sources.football_data import (
    FOOTBALL_DATA_SOURCE_ID,
    FootballDataClient,
    FootballDataIngestor,
    compute_odds_coverage,
    parse_bra_csv,
)
from cbp.store.db import SQLiteDatabase
from cbp.store.repository import StoreRepository

FIXTURE_PATH = Path("tests/fixtures/football_data/bra_sample.csv")
FETCHED_AT = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)


def _seed_store(tmp_path: Path) -> StoreRepository:
    db = SQLiteDatabase(tmp_path / "odds_test.sqlite")
    db.initialize_schema()
    repo = StoreRepository(db)

    repo.upsert_competition(
        Competition(
            id="comp_bra_serie_a_2022",
            nome="Campeonato Brasileiro Serie A",
            temporada=2022,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=CompetitionStatus.ENCERRADO,
        )
    )
    repo.upsert_competition(
        Competition(
            id="comp_bra_serie_a_2023",
            nome="Campeonato Brasileiro Serie A",
            temporada=2023,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=CompetitionStatus.ENCERRADO,
        )
    )

    teams = [
        Team(id="team_fluminense", nome="Fluminense FC", nome_popular="Fluminense"),
        Team(id="team_santos", nome="Santos FC", nome_popular="Santos"),
        Team(id="team_ceara", nome="Ceara SC", nome_popular="Ceara"),
        Team(id="team_flamengo", nome="CR Flamengo", nome_popular="Flamengo"),
        Team(id="team_red_bull_bragantino", nome="Red Bull Bragantino", nome_popular="RB Bragantino"),
        Team(id="team_avai", nome="Avai FC", nome_popular="Avai"),
        Team(id="team_atletico_mg", nome="Clube Atletico Mineiro", nome_popular="Atletico-MG"),
        Team(id="team_america_mg", nome="America Futebol Clube", nome_popular="America-MG"),
    ]
    for team in teams:
        repo.upsert_team(team)

    matches = [
        Match(
            id="m_2022_flu_san",
            competition_id="comp_bra_serie_a_2022",
            season=2022,
            rodada=1,
            data_hora=datetime(2022, 4, 9, 19, 30, tzinfo=timezone.utc),
            mandante_id="team_fluminense",
            visitante_id="team_santos",
            placar_m=0,
            placar_v=0,
            status=MatchStatus.FINALIZADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=FETCHED_AT,
        ),
        Match(
            id="m_2022_cea_fla",
            competition_id="comp_bra_serie_a_2022",
            season=2022,
            rodada=6,
            data_hora=datetime(2022, 5, 14, 19, 30, tzinfo=timezone.utc),
            mandante_id="team_ceara",
            visitante_id="team_flamengo",
            placar_m=2,
            placar_v=2,
            status=MatchStatus.FINALIZADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=FETCHED_AT,
        ),
        Match(
            id="m_2022_rbb_ava",
            competition_id="comp_bra_serie_a_2022",
            season=2022,
            rodada=16,
            data_hora=datetime(2022, 7, 9, 19, 30, tzinfo=timezone.utc),
            mandante_id="team_red_bull_bragantino",
            visitante_id="team_avai",
            placar_m=4,
            placar_v=0,
            status=MatchStatus.FINALIZADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=FETCHED_AT,
        ),
        Match(
            id="m_2023_amg_flu",
            competition_id="comp_bra_serie_a_2023",
            season=2023,
            rodada=1,
            data_hora=datetime(2023, 4, 15, 19, 0, tzinfo=timezone.utc),
            mandante_id="team_america_mg",
            visitante_id="team_fluminense",
            placar_m=0,
            placar_v=3,
            status=MatchStatus.FINALIZADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=FETCHED_AT,
        ),
        # Partida propositalmente sem odds no fixture (testa cobertura parcial)
        Match(
            id="m_2022_no_odds",
            competition_id="comp_bra_serie_a_2022",
            season=2022,
            rodada=2,
            data_hora=datetime(2022, 4, 17, 21, 0, tzinfo=timezone.utc),
            mandante_id="team_santos",
            visitante_id="team_fluminense",
            placar_m=1,
            placar_v=0,
            status=MatchStatus.FINALIZADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=FETCHED_AT,
        ),
    ]
    for match in matches:
        repo.upsert_match(match)

    return repo


def test_parse_real_pre2026_fixture_offline() -> None:
    fetched = FootballDataClient.load_csv_file(FIXTURE_PATH, fetched_at=FETCHED_AT)
    report = parse_bra_csv(fetched.csv_text, fetched_at=fetched.fetched_at)

    assert len(report.rows) == 20
    assert all(row.season in {2022, 2023, 2024, 2025} for row in report.rows)
    assert all(row.season != 2026 for row in report.rows)
    assert report.invalid_rows == 0
    assert report.skipped_invalid_odds == 0
    assert report.duplicate_rows_skipped == 0
    assert report.valid_odds_count > 60

    # BRA.csv padrao contem apenas closing odds e NENHUM observed_at verificavel
    for row in report.rows:
        assert len(row.odds) >= 3
        for odd in row.odds:
            assert odd.source == FOOTBALL_DATA_SOURCE_ID
            assert odd.tipo is OddsType.CLOSING
            assert odd.observed_at is None
            assert odd.home > 1.0 and odd.draw > 1.0 and odd.away > 1.0
            assert odd.fetched_at == FETCHED_AT


def test_parse_handles_missing_invalid_duplicate_and_opening_timestamps() -> None:
    csv_text = "\ufeff" + "\n".join(
        [
            "Country,League,Season,Date,Time,Home,Away,HG,AG,Res,PSCH,PSCD,PSCA,PSH,PSD,PSA,OpeningObservedAt",
            # Valida: closing sem observed_at + opening com observed_at verificavel
            "Brazil,Serie A,2024,13/04/2024,22:30,Flamengo RJ,Palmeiras,2,1,H,1.95,3.40,4.10,2.05,3.30,3.80,2024-04-12T18:00:00Z",
            # Linha duplicada -> ignorada
            "Brazil,Serie A,2024,13/04/2024,22:30,Flamengo RJ,Palmeiras,2,1,H,1.95,3.40,4.10,2.05,3.30,3.80,2024-04-12T18:00:00Z",
            # Odd invalida (<= 1.0) no closing, ausente no opening
            "Brazil,Serie A,2024,14/04/2024,20:00,Santos,Corinthians,1,1,D,1.00,3.20,4.00,,,,",
            # Odd nao-numerica no closing, opening sem timestamp verificavel -> observed_at=None
            "Brazil,Serie A,2024,15/04/2024,20:00,Botafogo RJ,Vasco,2,0,H,abc,3.20,4.00,1.80,3.50,4.50,",
            # Odd incompleta no closing, opening com timestamp naive (sem tz) -> observed_at=None
            "Brazil,Serie A,2024,16/04/2024,20:00,Bahia,Fortaleza,0,0,D,2.10,,3.50,2.20,3.20,3.30,2024-04-15T12:00:00",
        ]
    )

    report = parse_bra_csv(csv_text, fetched_at=FETCHED_AT)
    assert report.total_rows_read == 5
    assert report.duplicate_rows_skipped == 1
    assert len(report.rows) == 4
    assert report.skipped_invalid_odds == 3
    assert report.skipped_missing_odds == 1

    # Linha 1: closing sem observed_at, opening COM observed_at UTC
    r0 = report.rows[0]
    by_tipo = {o.tipo: o for o in r0.odds}
    assert set(by_tipo) == {OddsType.CLOSING, OddsType.OPENING}
    assert by_tipo[OddsType.CLOSING].observed_at is None
    assert by_tipo[OddsType.OPENING].observed_at == datetime(2024, 4, 12, 18, 0, tzinfo=timezone.utc)

    # Linha 3 (Botafogo vs Vasco): opening sem coluna preenchida -> observed_at permanece None
    r2 = report.rows[2]
    assert len(r2.odds) == 1
    assert r2.odds[0].tipo is OddsType.OPENING
    assert r2.odds[0].observed_at is None

    # Linha 4 (Bahia vs Fortaleza): timestamp naive rejeitado -> observed_at permanece None
    r3 = report.rows[3]
    assert len(r3.odds) == 1
    assert r3.odds[0].tipo is OddsType.OPENING
    assert r3.odds[0].observed_at is None


def test_ingest_links_via_aliases_persists_idempotently_and_reports_coverage(tmp_path: Path) -> None:
    repo = _seed_store(tmp_path)
    ingestor = FootballDataIngestor(repo)

    report1 = ingestor.ingest_csv_file(FIXTURE_PATH, fetched_at=FETCHED_AT, seasons=(2022, 2023))

    # 4 partidas existentes casam (incluindo aliases Flamengo RJ, Bragantino, America MG);
    # m_2022_no_odds (Santos x Fluminense, invertido de Fluminense x Santos!) NAO casa!
    assert report1.matched_rows == 4
    assert report1.unmatched_rows == 6
    assert report1.persisted_odds == 12  # 4 jogos * 3 bookmakers (PSCH, MaxCH, AvgCH)

    # Verifica que o store NAO criou partidas novas a partir do CSV
    assert len(repo.list_matches()) == 5

    # Verifica persistencia de tipo, fonte, fetched_at e observed_at=None
    cea_fla_odds = repo.list_market_odds("m_2022_cea_fla")
    assert len(cea_fla_odds) == 3
    assert {o.bookmaker for o in cea_fla_odds} == {"pinnacle", "market_max", "market_avg"}
    assert all(o.tipo is OddsType.CLOSING for o in cea_fla_odds)
    assert all(o.observed_at is None for o in cea_fla_odds)
    assert all(o.source == FOOTBALL_DATA_SOURCE_ID for o in cea_fla_odds)

    # Confronto invertido Santos x Fluminense nao recebeu odds de Fluminense x Santos
    assert repo.list_market_odds("m_2022_no_odds") == []

    # Cobertura parcial reportada corretamente (4/5 = 80%)
    assert report1.coverage.total_matches_in_scope == 5
    assert report1.coverage.matches_with_odds == 4
    assert report1.coverage.matches_without_odds == 1
    assert report1.coverage.coverage_rate == pytest.approx(0.8)
    assert report1.coverage.with_verified_observed_at == 0
    assert report1.coverage.retrospective_only_count == 12

    # Idempotencia: re-ingerir o mesmo CSV nao duplica odds no SQLite
    report2 = ingestor.ingest_csv_file(FIXTURE_PATH, fetched_at=FETCHED_AT, seasons=(2022, 2023))
    assert report2.matched_rows == 4
    assert len(repo.list_market_odds("m_2022_cea_fla")) == 3


def test_ingest_zero_coverage_does_not_fail(tmp_path: Path) -> None:
    repo = _seed_store(tmp_path)
    ingestor = FootballDataIngestor(repo)

    # Apenas temporada 2025 do CSV, enquanto o store so tem 2022 e 2023
    report = ingestor.ingest_csv_file(FIXTURE_PATH, fetched_at=FETCHED_AT, seasons=(2025,))
    assert report.matched_rows == 0
    assert report.persisted_odds == 0
    assert report.coverage.total_matches_in_scope == 0
    assert report.coverage.coverage_rate == 0.0

    cov_all = compute_odds_coverage(repo)
    assert cov_all.total_matches_in_scope == 5
    assert cov_all.matches_with_odds == 0
    assert cov_all.coverage_rate == 0.0
