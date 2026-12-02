"""Testes do parser de chutes, correlacao VAR, reconciliacao por lado e quarentena (R08)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from cbp.composition.source_policy import build_default_source_policy
from cbp.domain import (
    BodyKind,
    MatchSide,
    ShotResult,
    ShotZone,
    SourceId,
    ValidityStatus,
)
from cbp.ingest import IngestOrchestrator
from cbp.mapping.team_alias import TeamAliasResolver
from cbp.sources.base import SourceRegistry
from cbp.sources.dtos import CommentaryEntryDTO
from cbp.sources.espn.mapper import EspnMapper
from cbp.store.db import SQLiteDatabase
from cbp.store.repository import StoreRepository
from cbp.xg import (
    PARSER_VERSION,
    CommentaryShotParser,
    parse_and_persist_match,
)

FIXTURES_ESPN = Path(__file__).resolve().parents[1] / "fixtures" / "espn"
UTC_NOW = datetime(2025, 8, 24, 12, 0, tzinfo=timezone.utc)


def _comm(
    ordem: int,
    text: str,
    *,
    minuto: int | None = None,
    event_id: str | None = None,
    play_type: str | None = None,
) -> CommentaryEntryDTO:
    return CommentaryEntryDTO(
        source=SourceId("espn"),
        external_match_id="m_test",
        source_event_id=event_id or f"ev_{ordem}",
        ordem=ordem,
        minuto=minuto,
        text=text,
        fetched_at=UTC_NOW,
        play_type=play_type,
    )


def test_real_pre_2026_commentary_fixture_reconciles_per_side_and_preserves_order() -> None:
    """Fixture real pre-2026 reconcilia gols e chutes por lado e preserva ordem no mesmo minuto."""
    raw = json.loads((FIXTURES_ESPN / "commentary_exemplo.json").read_text(encoding="utf-8"))
    summary_raw = json.loads((FIXTURES_ESPN / "summary_exemplo.json").read_text(encoding="utf-8"))
    detail = EspnMapper().map_summary(summary_raw, fetched_at=UTC_NOW)

    parser = CommentaryShotParser()
    report = parser.parse_match(
        match_id="match_732792",
        source="espn",
        commentary=detail.commentary,
        home_team_id="team_cruzeiro",
        away_team_id="team_internacional",
        home_team_names=(raw["home_team"]["name"],),
        away_team_names=(raw["away_team"]["name"],),
        expected_home_goals=raw["home_team"]["score"],
        expected_away_goals=raw["away_team"]["score"],
        expected_home_shots=raw["home_team"]["total_shots"],
        expected_away_shots=raw["away_team"]["total_shots"],
    )

    assert report.status == "ok"
    assert report.quarantine_reasons == ()
    assert report.home_reconciliation.parsed_goals == 2
    assert report.away_reconciliation.parsed_goals == 1
    assert report.home_reconciliation.parsed_conventional_shots == 15
    assert report.away_reconciliation.parsed_conventional_shots == 4
    assert len(report.offensive_shots) == 19

    # Dois eventos no minuto 4 preservam ordem distinta (ordem 5 e 6)
    min4 = [s for s in report.offensive_shots if s.minuto == 4]
    assert len(min4) == 2
    assert [s.ordem for s in min4] == [5, 6]
    assert min4[0].shot_id != min4[1].shot_id

    # Fallback de distancia (>35 yards -> fora_area com distance_hint)
    first_shot = report.offensive_shots[0]
    assert first_shot.zone is ShotZone.OUTSIDE_BOX
    assert first_shot.distance_hint == "more than 35 yards"

    # Free kick detectado via play_type
    fk_shots = [s for s in report.offensive_shots if s.body_kind is BodyKind.FREE_KICK]
    assert len(fk_shots) >= 1


def test_var_overturned_sequence_invalidates_original_goal_and_ambiguous_var_quarantines() -> None:
    """Sequencia Goal! -> GOAL OVERTURNED BY VAR invalida o gol original; VAR ambiguo quarentena."""
    parser = CommentaryShotParser()

    # 1. Sequencia completa com vinculo claro (jogador + time + ordem)
    entries_clear = [
        _comm(10, "Goal! Atletico Mineiro 1, Palmeiras 0. Hulk (Atletico Mineiro) left footed shot from the centre of the box to the bottom left corner. Assisted by Scarpa.", minuto=30, event_id="ev_goal_30"),
        _comm(11, "GOAL OVERTURNED BY VAR: Hulk (Atletico Mineiro) scores but the goal is ruled out after a VAR review.", minuto=32, event_id="ev_var_32"),
        _comm(20, "Attempt saved. Rony (Palmeiras) header from the six yard box is saved in the centre of the goal.", minuto=55, event_id="ev_shot_55"),
    ]
    report = parser.parse_match(
        match_id="match_var_ok",
        source="espn",
        commentary=entries_clear,
        home_team_id="team_atletico_mg",
        away_team_id="team_palmeiras",
        home_team_names=("Atlético-MG",),
        away_team_names=("Palmeiras",),
        expected_home_goals=0,
        expected_away_goals=0,
        expected_home_shots=0,
        expected_away_shots=1,
    )
    assert report.status == "ok"
    assert len(report.var_correlations) == 1
    assert report.var_correlations[0].status == "correlated"
    assert report.var_correlations[0].target_source_event_id == "ev_goal_30"

    annulled = [s for s in report.parsed_shots if s.source_event_id == "ev_goal_30"][0]
    assert annulled.var_overturned is True
    assert annulled.validade is ValidityStatus.ANNULLED
    assert annulled.annulled_by_event_id == "ev_var_32"
    assert len(report.offensive_shots) == 1  # apenas o cabeceio valido do Palmeiras

    # 2. VAR sem vinculo seguro (sem gol anterior) -> quarentena obrigatoria, bloqueia domain_shots
    entries_unlinked = [
        _comm(5, "Attempt missed. Hulk (Atletico Mineiro) right footed shot from outside the box misses to the left.", minuto=12),
        _comm(8, "GOAL OVERTURNED BY VAR: Hulk (Atletico Mineiro) scores but the goal is ruled out after a VAR review.", minuto=14),
    ]
    unlinked_report = parser.parse_match(
        match_id="match_var_unlinked",
        source="espn",
        commentary=entries_unlinked,
        home_team_id="team_atletico_mg",
        away_team_id="team_palmeiras",
        home_team_names=("Atlético-MG",),
        away_team_names=("Palmeiras",),
        expected_home_goals=0,
        expected_away_goals=0,
    )
    assert unlinked_report.is_quarantined is True
    assert "var_overturned_without_target_event" in unlinked_report.quarantine_reasons
    assert unlinked_report.domain_shots == ()

    # 3. VAR ambiguo (dois gols seguidos sem identificar jogador/time) -> quarentena obrigatoria
    entries_ambig = [
        _comm(10, "Goal! Atletico Mineiro 1, Palmeiras 0. Hulk (Atletico Mineiro) left footed shot from the centre of the box.", minuto=40),
        _comm(12, "Goal! Atletico Mineiro 2, Palmeiras 0. Paulinho (Atletico Mineiro) right footed shot from the centre of the box.", minuto=42),
        _comm(13, "VAR Decision: No Goal.", minuto=43),
    ]
    ambig_report = parser.parse_match(
        match_id="match_var_ambig",
        source="espn",
        commentary=entries_ambig,
        home_team_id="team_atletico_mg",
        away_team_id="team_palmeiras",
        home_team_names=("Atlético-MG",),
        away_team_names=("Palmeiras",),
        expected_home_goals=1,
        expected_away_goals=0,
    )
    assert ambig_report.is_quarantined is True
    assert any("ambiguous" in r for r in ambig_report.quarantine_reasons)
    assert ambig_report.domain_shots == ()


def test_own_goal_credited_to_beneficiary_excluded_from_offensive_shots_and_shootout_excluded() -> None:
    """Gol contra e placar do beneficiario (nao chute ofensivo); penalti normal entra; shootout sai; zona ausente e None."""
    parser = CommentaryShotParser()
    entries = [
        # Gol contra de defensor do Palmeiras -> beneficiario e Atletico-MG (1x0)
        _comm(10, "Own Goal by Gustavo Gómez, Palmeiras. Atletico Mineiro 1, Palmeiras 0.", minuto=20),
        # Penalti no tempo normal -> entra como chute ofensivo com is_penalty=True
        _comm(20, "Goal! Atletico Mineiro 1, Palmeiras 1. Raphael Veiga (Palmeiras) converts the penalty with a left footed shot.", minuto=45),
        # Chute sem zona identificavel -> zone permanece None
        _comm(30, "Attempt missed. Hulk (Atletico Mineiro) right footed shot is too high.", minuto=60),
        # Disputa de penaltis apos o jogo -> excluida dos chutes e do placar regular
        _comm(90, "Penalty Shootout begins.", minuto=120),
        _comm(91, "Goal! Atletico Mineiro 1, Palmeiras 1. Hulk (Atletico Mineiro) converts the penalty.", minuto=120),
        _comm(92, "Penalty saved! Raphael Veiga (Palmeiras) fails to capitalise.", minuto=120),
        _comm(95, "Penalty Shootout ends.", minuto=120),
    ]
    report = parser.parse_match(
        match_id="match_og_pen",
        source="espn",
        commentary=entries,
        home_team_id="team_atletico_mg",
        away_team_id="team_palmeiras",
        home_team_names=("Atlético-MG",),
        away_team_names=("Palmeiras",),
        expected_home_goals=1,
        expected_away_goals=1,
        expected_home_shots=1,  # apenas o chute sem zona do Hulk (gol contra NAO entra!)
        expected_away_shots=1,  # apenas o penalti do Veiga no tempo normal
    )

    assert report.status == "ok"
    assert report.home_reconciliation.parsed_goals == 1
    assert report.home_reconciliation.own_goals_for == 1
    assert report.home_reconciliation.parsed_conventional_shots == 1
    assert report.away_reconciliation.parsed_goals == 1
    assert report.away_reconciliation.own_goals_against == 1
    assert report.away_reconciliation.parsed_conventional_shots == 1
    assert report.shootout_excluded_count == 2

    # Gol contra fora de offensive_shots
    assert len(report.offensive_shots) == 2
    assert all(not s.is_own_goal for s in report.offensive_shots)
    pen_shots = [s for s in report.offensive_shots if s.is_penalty]
    assert len(pen_shots) == 1
    assert pen_shots[0].body_kind is BodyKind.PENALTY

    # Zona ausente permanece None em ParsedShot e vira ShotZone.UNKNOWN em Shot
    no_zone = [s for s in report.offensive_shots if s.raw_player_name == "Hulk"][0]
    assert no_zone.zone is None
    assert no_zone.to_domain_shot().zone is ShotZone.UNKNOWN
    assert report.missing_zone_count == 1


def test_per_side_shot_mismatch_quarantines_even_when_global_total_matches() -> None:
    """Erro por lado gera quarentena mesmo quando a soma global (13+7 == 10+10 == 20) coincide."""
    parser = CommentaryShotParser(shot_tolerance=2)
    entries = [
        _comm(i, f"Attempt missed. PlayerH (RB Bragantino) right footed shot from outside the box.", minuto=i)
        for i in range(1, 14)  # 13 chutes mandante
    ] + [
        _comm(20 + i, f"Attempt missed. PlayerA (Vasco da Gama) right footed shot from outside the box.", minuto=20 + i)
        for i in range(1, 8)  # 7 chutes visitante
    ]

    report = parser.parse_match(
        match_id="match_side_err",
        source="espn",
        commentary=entries,
        home_team_id="team_red_bull_bragantino",
        away_team_id="team_vasco",
        home_team_names=("Red Bull Bragantino",),
        away_team_names=("Vasco",),
        expected_home_goals=0,
        expected_away_goals=0,
        expected_home_shots=10,  # diff = 3 > 2
        expected_away_shots=10,  # diff = 3 > 2 (total global = 20 == 20!)
    )

    assert report.is_quarantined is True
    assert report.home_reconciliation.parsed_conventional_shots == 13
    assert report.away_reconciliation.parsed_conventional_shots == 7
    assert report.home_reconciliation.shots_ok is False
    assert report.away_reconciliation.shots_ok is False
    assert any("shot_mismatch_home" in r for r in report.quarantine_reasons)
    assert any("shot_mismatch_away" in r for r in report.quarantine_reasons)
    assert report.domain_shots == ()


def test_sqlite_persistence_quarantine_preserves_scores_and_reprocessing_is_idempotent(
    tmp_path: Path,
) -> None:
    """Integracao com StoreRepository + IngestOrchestrator: reprocessamento idempotente e quarentena preserva placar."""
    from tests.ingest.test_orchestrator import FixtureEspnAdapter

    db = SQLiteDatabase(tmp_path / "parser_store.sqlite")
    policy = build_default_source_policy()
    repo = StoreRepository(db, source_policy=policy)
    try:
        adapter = FixtureEspnAdapter()
        parser = CommentaryShotParser(team_resolver=TeamAliasResolver(repo))
        orchestrator = IngestOrchestrator(
            registry=SourceRegistry([adapter]),
            repository=repo,
            source_policy=policy,
            shot_parser=parser,
        )

        # 1. Ingestao integrada com parser persiste os 19 chutes sem quarentena
        ingest_report = orchestrator.ingest_season("espn", 2025)
        assert ingest_report.shots_persisted == 19
        assert ingest_report.quarantined_matches == ()
        match = repo.list_matches()[0]
        assert len(repo.list_shots(match_id=match.id)) == 19

        # 2. Reprocessamento idempotente nao duplica chutes
        summary_raw = json.loads((FIXTURES_ESPN / "summary_exemplo.json").read_text(encoding="utf-8"))
        detail = EspnMapper().map_summary(summary_raw, fetched_at=UTC_NOW)
        reprocess_report = parse_and_persist_match(
            repo,
            parser=parser,
            match_id=match.id,
            source="espn",
            commentary=detail.commentary,
        )
        assert reprocess_report.status == "ok"
        assert len(repo.list_shots(match_id=match.id)) == 19
        assert repo.get_parser_version(PARSER_VERSION) is not None

        # 3. Quarentena (commentary vazio) remove/bloqueia chutes mas PRESERVA o placar valido da partida!
        quarantine_report = parse_and_persist_match(
            repo,
            parser=parser,
            match_id=match.id,
            source="espn",
            commentary=(),
        )
        assert quarantine_report.is_quarantined is True
        assert repo.list_shots(match_id=match.id) == []
        preserved_match = repo.get_match(match.id)
        assert preserved_match is not None
        assert (preserved_match.placar_m, preserved_match.placar_v) == (2, 1)
    finally:
        db.close()


def test_cli_check_sample_passes_on_pre_2026_and_blocks_2026(tmp_path: Path) -> None:
    """CLI `python -m cbp.xg --check --sample` passa em pre-2026 e bloqueia 2026."""
    ok = subprocess.run(
        [sys.executable, "-m", "cbp.xg", "--check", "--sample"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    assert "OK" in ok.stdout
    assert "19" in ok.stdout

    # Fixture adulterada para season 2026 deve ser bloqueada com exit code 2
    raw_2026 = json.loads((FIXTURES_ESPN / "summary_exemplo.json").read_text(encoding="utf-8"))
    raw_2026["header"]["season"]["year"] = 2026
    f_2026 = tmp_path / "summary_2026.json"
    f_2026.write_text(json.dumps(raw_2026), encoding="utf-8")

    blocked = subprocess.run(
        [sys.executable, "-m", "cbp.xg", "--check", "--fixture", str(f_2026)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode == 2
    assert "2026" in blocked.stdout
