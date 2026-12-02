"""Testes da camada de persistencia SQLite idempotente e exportacao Parquet (R06)."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cbp.composition.source_policy import (
    FamilyPolicy,
    MetricFamily,
    build_default_source_policy,
)
from cbp.domain import (
    BodyKind,
    Competition,
    CompetitionStatus,
    CompetitionType,
    EntityType,
    ExternalRef,
    FieldProvenance,
    IdentityMethod,
    Lineup,
    MarketOdds,
    Match,
    MatchEvent,
    MatchEventType,
    MatchSide,
    MatchStatus,
    MatchVenueMode,
    MetricScope,
    OddsType,
    Player,
    PlayerAppearance,
    PlayerMatchStat,
    PlayerRole,
    Shot,
    ShotResult,
    ShotZone,
    SourceId,
    Team,
    TeamAlias,
    TeamMatchStat,
    ValidityStatus,
    build_default_registry,
)
from cbp.store import (
    SCHEMA_VERSION,
    ParserVersionRecord,
    RawSnapshotRecord,
    SQLiteDatabase,
    StoreIntegrityError,
    StoreRepository,
    UnresolvedEntityError,
    XGModelVersionRecord,
    XGPredictionRecord,
    make_deterministic_event_id,
    make_deterministic_shot_id,
    make_deterministic_source_event_id,
)

T0 = datetime(2025, 5, 10, 19, 0, tzinfo=timezone.utc)
T1 = datetime(2025, 5, 10, 21, 30, tzinfo=timezone.utc)
T2 = datetime(2025, 5, 11, 10, 0, tzinfo=timezone.utc)


@pytest.fixture()
def db(tmp_path: Path) -> SQLiteDatabase:
    database = SQLiteDatabase(tmp_path / "cbp_test.sqlite")
    yield database
    database.close()


@pytest.fixture()
def repo(db: SQLiteDatabase) -> StoreRepository:
    return StoreRepository(
        db,
        source_policy=build_default_source_policy(),
        metric_registry=build_default_registry(),
    )


def _seed_base_entities(repo: StoreRepository) -> tuple[Competition, Team, Team, Match, Player, Player]:
    comp = Competition(
        id="comp_bra_2025",
        nome="Campeonato Brasileiro Serie A",
        temporada=2025,
        tipo=CompetitionType.PONTOS_CORRIDOS,
        status=CompetitionStatus.EM_ANDAMENTO,
    )
    home = Team(id="team_cam", nome="Clube Atletico Mineiro", nome_popular="Atletico-MG", sigla="CAM")
    away = Team(id="team_pal", nome="Sociedade Esportiva Palmeiras", nome_popular="Palmeiras", sigla="PAL")
    match = Match(
        id="match_2025_r01_cam_pal",
        competition_id=comp.id,
        season=2025,
        rodada=1,
        data_hora=T0,
        mandante_id=home.id,
        visitante_id=away.id,
        placar_m=2,
        placar_v=1,
        status=MatchStatus.FINALIZADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=T1,
        stat_provenance={
            "placar_m": FieldProvenance("placar_m", SourceId("dadosfutebol"), T1),
            "placar_v": FieldProvenance("placar_v", SourceId("dadosfutebol"), T1),
            "data_hora": FieldProvenance("data_hora", SourceId("espn"), T1, observed_at=T0),
        },
    )
    p1 = Player(
        id="player_hulk",
        nome="Givanildo Vieira de Sousa",
        nome_popular="Hulk",
        data_nascimento=date(1986, 7, 25),
        altura=1.80,
        peso=85.0,
        nacionalidade="BRA",
        posicao="FW",
    )
    p2 = Player(
        id="player_veiga",
        nome="Raphael Cavalcante Veiga",
        nome_popular="Raphael Veiga",
        data_nascimento=date(1995, 6, 19),
        altura=1.78,
        peso=74.0,
        nacionalidade="BRA",
        posicao="MF",
    )
    repo.upsert_competition(comp)
    repo.upsert_team(home)
    repo.upsert_team(away)
    repo.upsert_match(match)
    repo.upsert_player(p1)
    repo.upsert_player(p2)
    return comp, home, away, match, p1, p2


def test_pragmas_wal_fk_and_recreate(tmp_path: Path) -> None:
    db_path = tmp_path / "store.sqlite"
    raw_file = tmp_path / "raw_snapshot.json.gz"
    raw_file.write_bytes(b"raw-payload")

    db = SQLiteDatabase(db_path)
    status = db.pragma_status()
    assert status["foreign_keys"] is True
    assert status["journal_mode"] == "wal"
    assert status["schema_version"] == SCHEMA_VERSION

    # Idempotent re-initialization
    db.initialize_schema()
    assert db.pragma_status()["schema_version"] == SCHEMA_VERSION

    # Recreate rebuilds empty DB without deleting raw snapshots on disk
    repo = StoreRepository(db)
    repo.upsert_team(Team(id="team_x", nome="Time X"))
    assert len(repo.list_teams()) == 1

    db.recreate()
    assert repo.list_teams() == []
    assert db.pragma_status()["foreign_keys"] is True
    assert db.pragma_status()["journal_mode"] == "wal"
    assert raw_file.exists()
    db.close()


def test_all_domain_entities_roundtrip_and_preserve_nulls(repo: StoreRepository) -> None:
    comp, home, away, match, p1, p2 = _seed_base_entities(repo)

    assert repo.get_competition(comp.id) == comp
    assert repo.get_team(home.id) == home
    assert repo.get_match(match.id) == match
    assert repo.get_player(p1.id) == p1

    # Match with nullable score/rodada preserves None
    future_match = Match(
        id="match_future",
        competition_id=comp.id,
        season=2025,
        rodada=None,
        data_hora=None,
        mandante_id=away.id,
        visitante_id=home.id,
        placar_m=None,
        placar_v=None,
        status=MatchStatus.AGENDADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=T1,
    )
    repo.upsert_match(future_match)
    loaded_future = repo.get_match(future_match.id)
    assert loaded_future == future_match
    assert loaded_future is not None and loaded_future.placar_m is None and loaded_future.placar_v is None

    # TeamAlias
    alias = TeamAlias(source=SourceId("espn"), alias_normalizado="Atletico Mineiro", team_id=home.id)
    repo.upsert_team_alias(alias)
    assert repo.resolve_team_alias("espn", "atletico mineiro") == home.id
    assert repo.list_team_aliases(source="espn") == [alias]

    # Lineup (preserves starters/substitutes ordering)
    lineup = Lineup(
        match_id=match.id,
        team_id=home.id,
        source=SourceId("espn"),
        fetched_at=T1,
        formacao="4-3-3",
        tecnico="Tecnico Teste",
        titulares=(p1.id,),
        reservas=(p2.id,),
        observed_at=T0,
    )
    repo.upsert_lineup(lineup)
    assert repo.get_lineup(match.id, home.id, "espn") == lineup

    # PlayerAppearance preserving None minutes/role (never turned into 0)
    app_known = PlayerAppearance(
        match_id=match.id,
        player_id=p1.id,
        team_id=home.id,
        source=SourceId("espn"),
        fetched_at=T1,
        minutos=90,
        papel=PlayerRole.STARTER,
    )
    app_missing = PlayerAppearance(
        match_id=match.id,
        player_id=p2.id,
        team_id=away.id,
        source=SourceId("espn"),
        fetched_at=T1,
        minutos=None,
        papel=None,
    )
    repo.upsert_player_appearance(app_known)
    repo.upsert_player_appearance(app_missing)
    appearances = repo.list_player_appearances(match_id=match.id)
    assert appearances == [app_known, app_missing]
    assert appearances[1].minutos is None
    assert appearances[1].papel is None

    # MarketOdds preserving observed_at=None vs observed_at present
    odds_open = MarketOdds(
        match_id=match.id,
        bookmaker="B365",
        home=2.10,
        draw=3.20,
        away=3.50,
        tipo=OddsType.OPENING,
        source=SourceId("football_data"),
        fetched_at=T1,
        observed_at=None,
    )
    odds_close = MarketOdds(
        match_id=match.id,
        bookmaker="B365",
        home=2.05,
        draw=3.25,
        away=3.60,
        tipo=OddsType.CLOSING,
        source=SourceId("football_data"),
        fetched_at=T1,
        observed_at=T0,
    )
    repo.upsert_market_odds(odds_open)
    repo.upsert_market_odds(odds_close)
    assert repo.list_market_odds(match.id, tipo=OddsType.OPENING) == [odds_open]
    assert repo.list_market_odds(match.id, tipo=OddsType.CLOSING) == [odds_close]


def test_stats_reingestion_updates_in_place_and_coexists_across_sources_and_scopes(
    repo: StoreRepository,
    db: SQLiteDatabase,
) -> None:
    _, home, _, match, p1, _ = _seed_base_entities(repo)

    # First ingestion
    stat_v1 = TeamMatchStat(
        match_id=match.id,
        team_id=home.id,
        side=MatchSide.HOME,
        metric_key="shots_total",
        value=14.0,
        source=SourceId("espn"),
        fetched_at=T1,
    )
    repo.upsert_team_stat(stat_v1, unit="count", definition_id="shots_including_blocked")

    # Re-ingestion with newer fetched_at and corrected value -> updates current record in place
    stat_v2 = TeamMatchStat(
        match_id=match.id,
        team_id=home.id,
        side=MatchSide.HOME,
        metric_key="shots_total",
        value=15.0,
        source=SourceId("espn"),
        fetched_at=T2,
    )
    repo.upsert_team_stat(stat_v2)

    espn_rows = repo.list_team_stats(match_id=match.id, team_id=home.id, metric_key="shots_total")
    assert len(espn_rows) == 1
    assert espn_rows[0].value == 15.0
    assert espn_rows[0].fetched_at == T2

    # Different source coexists cleanly
    stat_other_src = TeamMatchStat(
        match_id=match.id,
        team_id=home.id,
        side=MatchSide.HOME,
        metric_key="shots_total",
        value=13.0,
        source=SourceId("dadosfutebol"),
        fetched_at=T2,
    )
    repo.upsert_team_stat(stat_other_src, unit="count", definition_id="shots_excluding_blocked")

    all_team_shots = repo.list_team_stats(match_id=match.id, team_id=home.id, metric_key="shots_total")
    assert len(all_team_shots) == 2
    assert {r.source: r.value for r in all_team_shots} == {
        SourceId("espn"): 15.0,
        SourceId("dadosfutebol"): 13.0,
    }

    # Same metric_key in player scope does NOT collide with team scope
    p_stat_v1 = PlayerMatchStat(
        match_id=match.id,
        player_id=p1.id,
        metric_key="shots_total",
        value=4.0,
        source=SourceId("espn"),
        fetched_at=T1,
    )
    p_stat_v2 = PlayerMatchStat(
        match_id=match.id,
        player_id=p1.id,
        metric_key="shots_total",
        value=5.0,
        source=SourceId("espn"),
        fetched_at=T2,
    )
    repo.upsert_player_stat(p_stat_v1)
    repo.upsert_player_stat(p_stat_v2)
    player_rows = repo.list_player_stats(match_id=match.id, player_id=p1.id)
    assert len(player_rows) == 1
    assert player_rows[0].value == 5.0
    assert player_rows[0].fetched_at == T2

    # Direct SQL INSERT violating UNIQUE(match_id, entity_id, scope, metric_key, source)
    # even with different value and fetched_at MUST fail at DB level
    conn = db.connect()
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO match_stats (
                match_id, entity_id, team_id, player_id, scope, side,
                metric_key, value, source, fetched_at
            )
            VALUES (?, ?, ?, NULL, 'team', 'home', 'shots_total', 99.0, 'espn', '2025-05-12T00:00:00+00:00')
            """,
            (match.id, home.id, home.id),
        )


def test_raw_snapshots_preserve_revisions_and_deduplicate_same_hash(repo: StoreRepository) -> None:
    _, _, _, match, _, _ = _seed_base_entities(repo)

    snap_v1 = repo.record_raw_snapshot(
        RawSnapshotRecord(
            source=SourceId("espn"),
            endpoint="summary",
            resource_key="event_401",
            content_hash="sha256_aaa",
            storage_path="cache/espn/summary/event_401_aaa.json.gz",
            fetched_at=T1,
            http_status=200,
            match_id=match.id,
            payload_bytes=1024,
        )
    )
    assert snap_v1.revision == 1

    # Same content_hash again -> idempotent, no revision 2, updates last_checked_at
    snap_v1_recheck = repo.record_raw_snapshot(
        RawSnapshotRecord(
            source=SourceId("espn"),
            endpoint="summary",
            resource_key="event_401",
            content_hash="sha256_aaa",
            storage_path="cache/espn/summary/event_401_aaa.json.gz",
            fetched_at=T2,
            last_checked_at=T2,
            http_status=200,
            match_id=match.id,
            payload_bytes=1024,
        )
    )
    assert snap_v1_recheck.snapshot_id == snap_v1.snapshot_id
    assert snap_v1_recheck.revision == 1
    assert snap_v1_recheck.last_checked_at == T2

    # Changed payload -> appends revision 2 while preserving revision 1
    snap_v2 = repo.record_raw_snapshot(
        RawSnapshotRecord(
            source=SourceId("espn"),
            endpoint="summary",
            resource_key="event_401",
            content_hash="sha256_bbb",
            storage_path="cache/espn/summary/event_401_bbb.json.gz",
            fetched_at=T2,
            http_status=200,
            match_id=match.id,
            payload_bytes=1080,
        )
    )
    assert snap_v2.revision == 2

    history = repo.list_raw_snapshots(source="espn", endpoint="summary", resource_key="event_401")
    assert [s.revision for s in history] == [1, 2]
    assert [s.content_hash for s in history] == ["sha256_aaa", "sha256_bbb"]
    latest = repo.get_latest_raw_snapshot("espn", "summary", "event_401")
    assert latest is not None and latest.revision == 2


def test_external_ref_uniqueness_resolution_and_auditable_overrides(repo: StoreRepository) -> None:
    _, _, _, _, p1, p2 = _seed_base_entities(repo)

    # Unresolved internal ID MUST be rejected before writing
    with pytest.raises(UnresolvedEntityError):
        repo.upsert_external_ref(
            ExternalRef(
                entity_type=EntityType.PLAYER,
                entity_id="player_nao_existe",
                source=SourceId("api_futebol"),
                external_id="af_999",
                metodo=IdentityMethod.EXACT_NAME_TEAM,
                confianca=1.0,
            )
        )

    ref = ExternalRef(
        entity_type=EntityType.PLAYER,
        entity_id=p1.id,
        source=SourceId("api_futebol"),
        external_id="af_10",
        metodo=IdentityMethod.SURNAME_TEAM,
        confianca=0.85,
    )
    repo.upsert_external_ref(ref, updated_at=T1)
    assert repo.get_external_ref(EntityType.PLAYER, "api_futebol", "af_10") == ref

    # Apply auditable override to p2
    override = repo.apply_external_ref_override(
        EntityType.PLAYER,
        "api_futebol",
        "af_10",
        p2.id,
        author="analista_qa",
        reason="Desambiguacao confirmada por data de nascimento",
        created_at=T2,
    )
    assert override.previous_entity_id == p1.id
    assert override.new_entity_id == p2.id
    assert override.author == "analista_qa"
    assert override.reason == "Desambiguacao confirmada por data de nascimento"
    assert override.created_at == T2

    updated = repo.get_external_ref(EntityType.PLAYER, "api_futebol", "af_10")
    assert updated is not None
    assert updated.entity_id == p2.id
    assert updated.metodo is IdentityMethod.MANUAL_OVERRIDE
    assert updated.confianca == 1.0

    audit_log = repo.list_external_ref_overrides(entity_type=EntityType.PLAYER, source="api_futebol")
    assert len(audit_log) == 1
    assert audit_log[0] == override

    # Override targeting non-existent internal entity fails atomically
    with pytest.raises(UnresolvedEntityError):
        repo.apply_external_ref_override(
            EntityType.PLAYER,
            "api_futebol",
            "af_10",
            "player_inexistente",
            author="analista_qa",
            reason="Teste erro",
            created_at=T2,
        )
    assert len(repo.list_external_ref_overrides()) == 1
    assert repo.get_external_ref(EntityType.PLAYER, "api_futebol", "af_10").entity_id == p2.id  # type: ignore[union-attr]


def test_two_shots_and_events_same_minute_stay_distinct_and_replay_is_idempotent(
    repo: StoreRepository,
) -> None:
    _, home, _, match, p1, _ = _seed_base_entities(repo)

    # Deterministic source_event_id with ordem stays distinct in the same minute
    sev_1 = make_deterministic_source_event_id("espn", match.id, ordem=41, discriminator="rebote_1")
    sev_2 = make_deterministic_source_event_id("espn", match.id, ordem=42, discriminator="rebote_2")
    assert sev_1 != sev_2
    assert sev_1 == make_deterministic_source_event_id("espn", match.id, ordem=41, discriminator="rebote_1")

    ev_1 = MatchEvent(
        id=make_deterministic_event_id("espn", match.id, sev_1, 41),
        match_id=match.id,
        source_event_id=sev_1,
        source=SourceId("espn"),
        fetched_at=T1,
        ordem=41,
        minuto=45,
        tipo=MatchEventType.GOAL,
        player_id=p1.id,
        team_id=home.id,
        descricao="Primeiro gol no minuto 45",
    )
    ev_2 = MatchEvent(
        id=make_deterministic_event_id("espn", match.id, sev_2, 42),
        match_id=match.id,
        source_event_id=sev_2,
        source=SourceId("espn"),
        fetched_at=T1,
        ordem=42,
        minuto=45,
        tipo=MatchEventType.GOAL,
        player_id=p1.id,
        team_id=home.id,
        descricao="Segundo gol no mesmo minuto 45",
    )
    repo.upsert_match_event(ev_1)
    repo.upsert_match_event(ev_2)
    events = repo.list_match_events(match.id)
    assert len(events) == 2
    assert [e.id for e in events] == [ev_1.id, ev_2.id]
    assert [e.minuto for e in events] == [45, 45]

    shot_1 = Shot(
        shot_id=make_deterministic_shot_id("espn", match.id, sev_1, 41),
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id=sev_1,
        ordem=41,
        fetched_at=T1,
        team_id=home.id,
        player_id=p1.id,
        minuto=45,
        result=ShotResult.SAVED,
        zone=ShotZone.CENTRE_OF_BOX,
        body_kind=BodyKind.LEFT_FOOT,
    )
    shot_2 = Shot(
        shot_id=make_deterministic_shot_id("espn", match.id, sev_2, 42),
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id=sev_2,
        ordem=42,
        fetched_at=T1,
        team_id=home.id,
        player_id=p1.id,
        minuto=45,
        result=ShotResult.GOAL,
        zone=ShotZone.SIX_YARD_BOX,
        body_kind=BodyKind.RIGHT_FOOT,
    )
    repo.upsert_shot(shot_1)
    repo.upsert_shot(shot_2)

    shots = repo.list_shots(match_id=match.id)
    assert len(shots) == 2
    assert shots[0].shot_id != shots[1].shot_id
    assert [s.ordem for s in shots] == [41, 42]

    # Idempotent replay with updated fetched_at and zone preserves shot_id without duplicating
    shot_1_updated = Shot(
        shot_id="different_temp_id_ignored_on_conflict",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id=sev_1,
        ordem=41,
        fetched_at=T2,
        team_id=home.id,
        player_id=p1.id,
        minuto=45,
        result=ShotResult.SAVED,
        zone=ShotZone.SIX_YARD_BOX,
        body_kind=BodyKind.LEFT_FOOT,
    )
    repo.upsert_shot(shot_1_updated)
    replayed = repo.list_shots(match_id=match.id)
    assert len(replayed) == 2
    assert replayed[0].shot_id == shot_1.shot_id  # Stable internal shot_id preserved!
    assert replayed[0].zone is ShotZone.SIX_YARD_BOX
    assert replayed[0].fetched_at == T2


def test_reprocess_parser_removes_obsolete_derivations_atomically_and_rolls_back_on_error(
    repo: StoreRepository,
) -> None:
    _, home, away, match, p1, p2 = _seed_base_entities(repo)

    repo.register_parser_version(
        ParserVersionRecord(version="parser-v1.0", created_at=T1, description="Inicial")
    )
    repo.register_parser_version(
        ParserVersionRecord(version="parser-v2.0", created_at=T2, description="Corrige falso positivo")
    )
    repo.register_xg_model_version(
        XGModelVersionRecord(
            model_version="xg-v1",
            parser_version="parser-v1.0",
            training_cutoff="2024-12-31",
            created_at=T1,
        )
    )

    # Non-derived boxscore stat that MUST survive parser reprocessing untouched
    boxscore_poss = TeamMatchStat(
        match_id=match.id,
        team_id=home.id,
        side=MatchSide.HOME,
        metric_key="possession_pct",
        value=54.0,
        source=SourceId("espn"),
        fetched_at=T1,
    )
    repo.upsert_team_stat(boxscore_poss, unit="percent", definition_id="possession_pct_espn_method")

    s_keep = Shot(
        shot_id="shot_keep",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="comm_10",
        ordem=10,
        fetched_at=T1,
        team_id=home.id,
        player_id=p1.id,
        minuto=12,
        result=ShotResult.GOAL,
        zone=ShotZone.CENTRE_OF_BOX,
        body_kind=BodyKind.RIGHT_FOOT,
    )
    s_obsolete = Shot(
        shot_id="shot_false_pos",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="comm_20",
        ordem=20,
        fetched_at=T1,
        team_id=away.id,
        player_id=p2.id,
        minuto=33,
        result=ShotResult.MISSED,
        zone=ShotZone.OUTSIDE_BOX,
        body_kind=BodyKind.LEFT_FOOT,
    )
    derived_keep = TeamMatchStat(
        match_id=match.id,
        team_id=home.id,
        side=MatchSide.HOME,
        metric_key="xg_team",
        value=0.45,
        source=SourceId("espn"),
        fetched_at=T1,
    )
    derived_obsolete = TeamMatchStat(
        match_id=match.id,
        team_id=away.id,
        side=MatchSide.AWAY,
        metric_key="xg_team",
        value=0.12,
        source=SourceId("espn"),
        fetched_at=T1,
    )

    summary_v1 = repo.reprocess_match_parser(
        match.id,
        "espn",
        "parser-v1.0",
        shots=[s_keep, s_obsolete],
        derived_team_stats=[derived_keep, derived_obsolete],
        processed_at=T1,
    )
    assert summary_v1["upserted_shots"] == 2
    assert summary_v1["removed_shots"] == 0

    # Attach an xG prediction to the obsolete shot to verify cascading cleanup
    repo.upsert_xg_prediction(
        XGPredictionRecord(
            shot_id=s_obsolete.shot_id,
            match_id=match.id,
            model_version="xg-v1",
            cutoff="2024-12-31",
            is_oof=True,
            fold_id="fold_1",
            xg_prob=0.12,
            predicted_at=T1,
        )
    )
    assert len(repo.list_xg_predictions(match_id=match.id)) == 1

    # Reprocess with parser-v2.0: removes s_obsolete & derived_obsolete, adds s_new, updates s_keep
    s_keep_v2 = Shot(
        shot_id=s_keep.shot_id,
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="comm_10",
        ordem=10,
        fetched_at=T2,
        team_id=home.id,
        player_id=p1.id,
        minuto=12,
        result=ShotResult.GOAL,
        zone=ShotZone.SIX_YARD_BOX,
        body_kind=BodyKind.RIGHT_FOOT,
    )
    s_new = Shot(
        shot_id="shot_new_v2",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="comm_30",
        ordem=30,
        fetched_at=T2,
        team_id=home.id,
        player_id=p1.id,
        minuto=78,
        result=ShotResult.SAVED,
        zone=ShotZone.PENALTY_AREA,
        body_kind=BodyKind.HEADER,
    )
    derived_keep_v2 = TeamMatchStat(
        match_id=match.id,
        team_id=home.id,
        side=MatchSide.HOME,
        metric_key="xg_team",
        value=0.72,
        source=SourceId("espn"),
        fetched_at=T2,
    )

    summary_v2 = repo.reprocess_match_parser(
        match.id,
        "espn",
        "parser-v2.0",
        shots=[s_keep_v2, s_new],
        derived_team_stats=[derived_keep_v2],
        processed_at=T2,
    )
    assert summary_v2["upserted_shots"] == 2
    assert summary_v2["removed_shots"] == 1
    assert summary_v2["removed_derived_stats"] == 1

    current_shots = repo.list_shots(match_id=match.id)
    assert [s.shot_id for s in current_shots] == [s_keep.shot_id, s_new.shot_id]
    assert current_shots[0].zone is ShotZone.SIX_YARD_BOX
    # Stale prediction on removed shot was cleaned up via FK cascade
    assert repo.list_xg_predictions(match_id=match.id) == []
    # Obsolete derived stat removed, updated derived stat kept, boxscore stat untouched
    team_stats = repo.list_team_stats(match_id=match.id)
    assert {(s.team_id, s.metric_key): s.value for s in team_stats} == {
        (home.id, "possession_pct"): 54.0,
        (home.id, "xg_team"): 0.72,
    }

    # Replay v2.0 is completely idempotent
    replay_v2 = repo.reprocess_match_parser(
        match.id,
        "espn",
        "parser-v2.0",
        shots=[s_keep_v2, s_new],
        derived_team_stats=[derived_keep_v2],
        processed_at=T2,
    )
    assert replay_v2["removed_shots"] == 0
    assert replay_v2["removed_derived_stats"] == 0
    assert len(repo.list_shots(match_id=match.id)) == 2

    # Error mid-reprocess (bad player_id FK) rolls back completely — state stays at v2.0
    bad_shot = Shot(
        shot_id="shot_bad_fk",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="comm_99",
        ordem=99,
        fetched_at=T2,
        team_id=home.id,
        player_id="player_nao_existe",
        minuto=89,
        result=ShotResult.MISSED,
        zone=ShotZone.OUTSIDE_BOX,
        body_kind=BodyKind.RIGHT_FOOT,
    )
    with pytest.raises(StoreIntegrityError):
        repo.reprocess_match_parser(
            match.id,
            "espn",
            "parser-v2.0",
            shots=[s_keep_v2, bad_shot],
            derived_team_stats=[],
            processed_at=T2,
        )
    # Previous v2.0 shots & derived stats are 100% preserved
    assert [s.shot_id for s in repo.list_shots(match_id=match.id)] == [s_keep.shot_id, s_new.shot_id]
    assert len(repo.list_team_stats(match_id=match.id, metric_key="xg_team")) == 1


def test_versioned_xg_predictions_never_overwrite_oof_with_final_fit(
    repo: StoreRepository,
) -> None:
    _, home, away, match, p1, p2 = _seed_base_entities(repo)

    repo.register_parser_version(ParserVersionRecord(version="parser-v1.0", created_at=T1))
    repo.register_xg_model_version(
        XGModelVersionRecord(
            model_version="xgb-xg-2025.1",
            parser_version="parser-v1.0",
            training_cutoff="2025-05-01T00:00:00+00:00",
            calibration_method="isotonic",
            created_at=T1,
        )
    )

    shot_valid = Shot(
        shot_id="shot_v_1",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="ev_1",
        ordem=1,
        fetched_at=T1,
        team_id=home.id,
        player_id=p1.id,
        minuto=15,
        result=ShotResult.GOAL,
        zone=ShotZone.SIX_YARD_BOX,
        body_kind=BodyKind.HEADER,
    )
    shot_var_annulled = Shot(
        shot_id="shot_var_2",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="ev_2",
        ordem=2,
        fetched_at=T1,
        team_id=away.id,
        player_id=p2.id,
        minuto=60,
        result=ShotResult.GOAL,
        zone=ShotZone.CENTRE_OF_BOX,
        body_kind=BodyKind.RIGHT_FOOT,
        var_overturned=True,
        validade=ValidityStatus.ANNULLED,
        annulled_by_event_id="ev_var_61",
    )
    repo.upsert_shot(shot_valid, parser_version="parser-v1.0")
    repo.upsert_shot(shot_var_annulled, parser_version="parser-v1.0")

    # Store OOF prediction
    oof_pred = repo.upsert_xg_prediction(
        XGPredictionRecord(
            shot_id=shot_valid.shot_id,
            match_id=match.id,
            model_version="xgb-xg-2025.1",
            cutoff="2025-05-01",
            is_oof=True,
            fold_id="fold_2025_r01",
            xg_prob=0.41,
            raw_score=0.39,
            predicted_at=T1,
        )
    )
    # Store final-fit prediction with SAME (shot_id, model_version, cutoff) and even same fold_id
    final_pred = repo.upsert_xg_prediction(
        XGPredictionRecord(
            shot_id=shot_valid.shot_id,
            match_id=match.id,
            model_version="xgb-xg-2025.1",
            cutoff="2025-05-01",
            is_oof=False,
            fold_id="fold_2025_r01",
            xg_prob=0.48,
            raw_score=0.47,
            predicted_at=T2,
        )
    )
    # Prediction for VAR-annulled shot
    repo.upsert_xg_prediction(
        XGPredictionRecord(
            shot_id=shot_var_annulled.shot_id,
            match_id=match.id,
            model_version="xgb-xg-2025.1",
            cutoff="2025-05-01",
            is_oof=True,
            fold_id="fold_2025_r01",
            xg_prob=0.25,
            predicted_at=T1,
        )
    )

    assert oof_pred.prediction_id != final_pred.prediction_id
    oof_rows = repo.list_xg_predictions(shot_id=shot_valid.shot_id, is_oof=True)
    final_rows = repo.list_xg_predictions(shot_id=shot_valid.shot_id, is_oof=False)
    assert len(oof_rows) == 1 and oof_rows[0].xg_prob == pytest.approx(0.41)
    assert len(final_rows) == 1 and final_rows[0].xg_prob == pytest.approx(0.48)

    # Team xG totals keep OOF vs final-fit separate and exclude VAR-annulled shots by default
    oof_totals = repo.get_match_xg_totals(
        match.id, model_version="xgb-xg-2025.1", cutoff="2025-05-01", is_oof=True
    )
    final_totals = repo.get_match_xg_totals(
        match.id, model_version="xgb-xg-2025.1", cutoff="2025-05-01", is_oof=False
    )
    assert oof_totals == {home.id: pytest.approx(0.41)}
    assert final_totals == {home.id: pytest.approx(0.48)}

    # Unregistered model_version or unknown shot_id is rejected
    with pytest.raises(StoreIntegrityError):
        repo.upsert_xg_prediction(
            XGPredictionRecord(
                shot_id=shot_valid.shot_id,
                match_id=match.id,
                model_version="modelo_inexistente",
                cutoff="2025-05-01",
                is_oof=True,
                xg_prob=0.2,
                predicted_at=T1,
            )
        )
    with pytest.raises(UnresolvedEntityError):
        repo.upsert_xg_prediction(
            XGPredictionRecord(
                shot_id="shot_inexistente",
                match_id=match.id,
                model_version="xgb-xg-2025.1",
                cutoff="2025-05-01",
                is_oof=True,
                xg_prob=0.2,
                predicted_at=T1,
            )
        )


def test_fk_constraints_provenance_and_transaction_rollback(
    repo: StoreRepository,
    db: SQLiteDatabase,
) -> None:
    comp, home, away, match, _, _ = _seed_base_entities(repo)

    # FK violation: unknown team on TeamMatchStat
    with pytest.raises(StoreIntegrityError):
        repo.upsert_team_stat(
            TeamMatchStat(
                match_id=match.id,
                team_id="team_inexistente",
                side=MatchSide.HOME,
                metric_key="corners",
                value=5.0,
                source=SourceId("espn"),
                fetched_at=T1,
            )
        )

    # FK violation: unknown match on Shot
    with pytest.raises(StoreIntegrityError):
        repo.upsert_shot(
            Shot(
                shot_id="shot_orphan",
                match_id="match_inexistente",
                source=SourceId("espn"),
                source_event_id="ev_orphan",
                ordem=1,
                fetched_at=T1,
                team_id=home.id,
                player_id=None,
                minuto=10,
                result=ShotResult.MISSED,
                zone=ShotZone.OUTSIDE_BOX,
                body_kind=BodyKind.RIGHT_FOOT,
            )
        )

    # Raw SQL provenance NOT NULL / CHECK enforcement (empty source or fetched_at)
    conn = db.connect()
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO match_stats (
                match_id, entity_id, team_id, player_id, scope, side,
                metric_key, value, source, fetched_at
            )
            VALUES (?, ?, ?, NULL, 'team', 'home', 'corners', 4.0, '', ?)
            """,
            (match.id, home.id, home.id, T1.isoformat()),
        )

    # Per-match atomic transaction rollback on mid-flight error
    new_match = Match(
        id="match_atomic_rollback",
        competition_id=comp.id,
        season=2025,
        rodada=2,
        data_hora=T2,
        mandante_id=away.id,
        visitante_id=home.id,
        placar_m=1,
        placar_v=1,
        status=MatchStatus.FINALIZADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=T2,
    )
    with pytest.raises(RuntimeError, match="falha simulada"):
        with repo.match_transaction(new_match.id):
            repo.upsert_match(new_match)
            repo.upsert_team_stat(
                TeamMatchStat(
                    match_id=new_match.id,
                    team_id=away.id,
                    side=MatchSide.HOME,
                    metric_key="corners",
                    value=6.0,
                    source=SourceId("espn"),
                    fetched_at=T2,
                )
            )
            raise RuntimeError("falha simulada no meio da gravacao")

    assert repo.get_match(new_match.id) is None
    assert repo.list_team_stats(match_id=new_match.id) == []


def test_queries_require_injected_source_policy_and_apply_priority_and_semantic_rules(
    db: SQLiteDatabase,
) -> None:
    repo_no_policy = StoreRepository(db, source_policy=None)
    _, home, _, match, _, _ = _seed_base_entities(repo_no_policy)

    # Without injected policy, policy-aware queries fail explicitly (no hidden hardcoded policy)
    with pytest.raises(ValueError, match="SourcePolicy obrigatoria"):
        repo_no_policy.query_resolved_stats(match.id, MetricScope.TEAM)

    # Seed goals from both espn and dadosfutebol (with divergent value for audit)
    repo_no_policy.upsert_team_stat(
        TeamMatchStat(
            match_id=match.id,
            team_id=home.id,
            side=MatchSide.HOME,
            metric_key="goals",
            value=2.0,
            source=SourceId("espn"),
            fetched_at=T1,
        ),
        unit="count",
        definition_id="official_match_goals",
    )
    repo_no_policy.upsert_team_stat(
        TeamMatchStat(
            match_id=match.id,
            team_id=home.id,
            side=MatchSide.HOME,
            metric_key="goals",
            value=3.0,
            source=SourceId("dadosfutebol"),
            fetched_at=T1,
        ),
        unit="count",
        definition_id="official_match_goals",
    )
    # Seed semantically incompatible shots_total from a secondary source only
    repo_no_policy.upsert_team_stat(
        TeamMatchStat(
            match_id=match.id,
            team_id=home.id,
            side=MatchSide.HOME,
            metric_key="shots_total",
            value=11.0,
            source=SourceId("alt_provider"),
            fetched_at=T1,
        ),
        unit="count",
        definition_id="shots_excluding_blocked",
    )

    # Inject default policy directly into query
    default_policy = build_default_source_policy()
    resolved = repo_no_policy.query_resolved_stats(
        match.id, MetricScope.TEAM, source_policy=default_policy
    )

    goals_res = resolved[(home.id, MetricScope.TEAM, "goals")]
    assert goals_res.selected is not None
    assert goals_res.selected.source == SourceId("dadosfutebol")
    assert goals_res.selected.value == 3.0
    assert goals_res.status == "canonical"
    assert goals_res.divergence is not None
    assert goals_res.divergence.reason == "value_mismatch"
    assert len(goals_res.raw_observations) == 2

    # Semantically incompatible source MUST NOT silently become canonical fallback
    shots_res = resolved[(home.id, MetricScope.TEAM, "shots_total")]
    assert shots_res.selected is None
    assert shots_res.is_missing is True
    assert shots_res.status == "missing_incompatible"
    assert "shots_total__alt_provider__shots_excluding_blocked" in shots_res.incompatible_by_key

    # Injecting a custom policy with flipped priority changes resolution immediately
    custom_policy = default_policy.with_family_policy(
        FamilyPolicy(
            family=MetricFamily.MATCH_SCHEDULE_SCORE,
            priority=(SourceId("espn"), SourceId("dadosfutebol")),
            allow_fallback=True,
        )
    )
    resolved_custom = repo_no_policy.query_resolved_stats(
        match.id, MetricScope.TEAM, source_policy=custom_policy
    )
    assert resolved_custom[(home.id, MetricScope.TEAM, "goals")].selected.source == SourceId("espn")  # type: ignore[union-attr]


def test_reproducible_parquet_export_preserves_types_provenance_versions_and_counts(
    repo: StoreRepository,
    tmp_path: Path,
) -> None:
    _, home, away, match, p1, p2 = _seed_base_entities(repo)

    # Add nullable match row to prove nullable int64 stays int64 (never upcast to float)
    repo.upsert_match(
        Match(
            id="match_null_score",
            competition_id="comp_bra_2025",
            season=2025,
            rodada=None,
            data_hora=None,
            mandante_id=away.id,
            visitante_id=home.id,
            placar_m=None,
            placar_v=None,
            status=MatchStatus.AGENDADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=T1,
        )
    )
    repo.register_parser_version(ParserVersionRecord(version="parser-v1.2", created_at=T1))
    repo.register_xg_model_version(
        XGModelVersionRecord(
            model_version="xg-v2.0",
            parser_version="parser-v1.2",
            training_cutoff="2025-05-01",
            created_at=T1,
        )
    )
    repo.upsert_team_stat(
        TeamMatchStat(
            match_id=match.id,
            team_id=home.id,
            side=MatchSide.HOME,
            metric_key="shots_total",
            value=16.0,
            source=SourceId("espn"),
            fetched_at=T1,
        ),
        unit="count",
        definition_id="shots_including_blocked",
    )
    shot = Shot(
        shot_id="shot_export_1",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="ev_exp_1",
        ordem=7,
        fetched_at=T1,
        team_id=home.id,
        player_id=p1.id,
        minuto=23,
        result=ShotResult.GOAL,
        zone=ShotZone.CENTRE_OF_BOX,
        body_kind=BodyKind.RIGHT_FOOT,
        assisted=True,
        xg_shot=0.34,
    )
    repo.upsert_shot(shot, parser_version="parser-v1.2")
    repo.upsert_xg_prediction(
        XGPredictionRecord(
            shot_id=shot.shot_id,
            match_id=match.id,
            model_version="xg-v2.0",
            cutoff="2025-05-01",
            is_oof=True,
            fold_id="fold_01",
            xg_prob=0.34,
            predicted_at=T2,
        )
    )
    repo.upsert_lineup(
        Lineup(
            match_id=match.id,
            team_id=home.id,
            source=SourceId("espn"),
            fetched_at=T1,
            titulares=(p1.id,),
            reservas=(p2.id,),
        )
    )

    dir_a = tmp_path / "export_a"
    dir_b = tmp_path / "export_b"
    manifests_a = repo.export_all_parquet(dir_a, exported_at=T2)
    manifests_b = repo.export_all_parquet(dir_b, exported_at=T2)

    # Byte-for-byte reproducibility across repeated exports
    for table_name in manifests_a:
        assert manifests_a[table_name].sha256 == manifests_b[table_name].sha256
        assert manifests_a[table_name].row_count == manifests_b[table_name].row_count

    # Verify strict Arrow column types on matches (nullable int64 & timestamp[us, tz=UTC])
    matches_tbl = pq.read_table(dir_a / "matches.parquet")
    assert matches_tbl.num_rows == 2
    assert matches_tbl.schema.field("placar_m").type == pa.int64()
    assert matches_tbl.schema.field("rodada").type == pa.int64()
    assert matches_tbl.schema.field("fetched_at").type == pa.timestamp("us", tz="UTC")
    assert matches_tbl.schema.metadata[b"cbp.schema_version"].decode() == SCHEMA_VERSION
    assert matches_tbl.schema.metadata[b"cbp.row_count"].decode() == "2"

    # Verify shots metadata preserves source + parser_version + bool/int64/float64 types
    shots_tbl = pq.read_table(dir_a / "shots.parquet")
    assert shots_tbl.num_rows == 1
    assert shots_tbl.schema.field("assisted").type == pa.bool_()
    assert shots_tbl.schema.field("ordem").type == pa.int64()
    assert shots_tbl.schema.field("xg_shot").type == pa.float64()
    assert json.loads(shots_tbl.schema.metadata[b"cbp.sources"].decode()) == ["espn"]
    assert json.loads(shots_tbl.schema.metadata[b"cbp.parser_versions"].decode()) == ["parser-v1.2"]

    # Verify xg_predictions metadata preserves model_version and is_oof bool
    xg_tbl = pq.read_table(dir_a / "xg_predictions.parquet")
    assert xg_tbl.num_rows == 1
    assert xg_tbl.schema.field("is_oof").type == pa.bool_()
    assert xg_tbl.schema.field("xg_prob").type == pa.float64()
    assert json.loads(xg_tbl.schema.metadata[b"cbp.model_versions"].decode()) == ["xg-v2.0"]

    # Verify lineups list<string> column types
    lineups_tbl = pq.read_table(dir_a / "lineups.parquet")
    assert lineups_tbl.schema.field("titulares").type == pa.list_(pa.string())
    assert lineups_tbl.to_pydict()["titulares"] == [[p1.id]]

    # Verify manifest.json structure
    manifest_json = json.loads((dir_a / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_json["schema_version"] == SCHEMA_VERSION
    assert manifest_json["tables"]["shots"]["row_count"] == 1
    assert manifest_json["tables"]["shots"]["sha256"] == manifests_a["shots"].sha256

    # Verify resolved stats Parquet export using injected SourcePolicy
    resolved_path = tmp_path / "resolved_team_stats.parquet"
    resolved_manifest = repo.export_resolved_stats_to_parquet(
        resolved_path, MetricScope.TEAM, season=2025, exported_at=T2
    )
    assert resolved_manifest.row_count == 1
    resolved_tbl = pq.read_table(resolved_path)
    assert resolved_tbl.num_rows == 1
    assert resolved_tbl.to_pydict()["source"] == ["espn"]
    assert resolved_tbl.to_pydict()["status"] == ["canonical"]
    assert resolved_tbl.to_pydict()["value"] == [16.0]

    # Empty table export still preserves strict Arrow schema and row_count=0
    empty_odds_tbl = pq.read_table(dir_a / "market_odds.parquet")
    assert empty_odds_tbl.num_rows == 0
    assert empty_odds_tbl.schema.field("home").type == pa.float64()
    assert empty_odds_tbl.schema.field("fetched_at").type == pa.timestamp("us", tz="UTC")
    assert empty_odds_tbl.schema.metadata[b"cbp.row_count"].decode() == "0"


def test_policy_queries_for_lineup_odds_events_shots_and_nested_savepoint(
    db: SQLiteDatabase,
) -> None:
    policy = build_default_source_policy()
    repo = StoreRepository(db, source_policy=policy)
    _, home, _, match, p1, p2 = _seed_base_entities(repo)

    # Lineup from two sources: default policy prefers espn
    l_alt = Lineup(
        match_id=match.id,
        team_id=home.id,
        source=SourceId("api_futebol"),
        fetched_at=T1,
        formacao="4-4-2",
        titulares=(p2.id,),
    )
    l_espn = Lineup(
        match_id=match.id,
        team_id=home.id,
        source=SourceId("espn"),
        fetched_at=T1,
        formacao="4-3-3",
        titulares=(p1.id,),
    )
    repo.upsert_lineup(l_alt)
    repo.upsert_lineup(l_espn)
    assert repo.query_resolved_lineup(match.id, home.id) == l_espn

    # Odds from two sources: default policy selects football_data
    o_fd = MarketOdds(
        match_id=match.id,
        bookmaker="Pinnacle",
        home=2.0,
        draw=3.4,
        away=3.8,
        tipo=OddsType.OPENING,
        source=SourceId("football_data"),
        fetched_at=T1,
        observed_at=T0,
    )
    o_other = MarketOdds(
        match_id=match.id,
        bookmaker="Other",
        home=1.9,
        draw=3.5,
        away=4.0,
        tipo=OddsType.OPENING,
        source=SourceId("alt_odds"),
        fetched_at=T1,
    )
    repo.upsert_market_odds(o_other)
    repo.upsert_market_odds(o_fd)
    assert repo.query_resolved_odds(match.id, tipo=OddsType.OPENING) == [o_fd]

    # Events and shots policy selection
    ev_espn = MatchEvent(
        id="ev_espn_1",
        match_id=match.id,
        source_event_id="e1",
        source=SourceId("espn"),
        fetched_at=T1,
        ordem=1,
        minuto=10,
        tipo=MatchEventType.GOAL,
        player_id=p1.id,
        team_id=home.id,
    )
    ev_alt = MatchEvent(
        id="ev_alt_1",
        match_id=match.id,
        source_event_id="a1",
        source=SourceId("alt_src"),
        fetched_at=T1,
        ordem=1,
        minuto=10,
        tipo=MatchEventType.GOAL,
        player_id=p1.id,
        team_id=home.id,
    )
    repo.upsert_match_event(ev_alt)
    repo.upsert_match_event(ev_espn)
    assert repo.query_resolved_events(match.id) == [ev_espn]

    shot_espn = Shot(
        shot_id="sh_espn_1",
        match_id=match.id,
        source=SourceId("espn"),
        source_event_id="e1",
        ordem=1,
        fetched_at=T1,
        team_id=home.id,
        player_id=p1.id,
        minuto=10,
        result=ShotResult.GOAL,
        zone=ShotZone.CENTRE_OF_BOX,
        body_kind=BodyKind.RIGHT_FOOT,
    )
    repo.upsert_shot(shot_espn)
    assert repo.query_resolved_shots(match.id, valid_only=True) == [shot_espn]

    # Nested SAVEPOINT rollback preserves outer transaction writes
    with repo.transaction():
        repo.upsert_team(Team(id="team_outer", nome="Time Outer"))
        with pytest.raises(RuntimeError, match="inner fail"):
            with repo.transaction():
                repo.upsert_team(Team(id="team_inner_rolled_back", nome="Time Inner"))
                raise RuntimeError("inner fail")
    assert repo.get_team("team_outer") is not None
    assert repo.get_team("team_inner_rolled_back") is None


def test_reprocess_parser_handles_derived_events_and_player_stats_without_touching_raw_events(
    repo: StoreRepository,
) -> None:
    _, home, _, match, p1, p2 = _seed_base_entities(repo)
    repo.register_parser_version(ParserVersionRecord(version="p-v1", created_at=T1))
    repo.register_parser_version(ParserVersionRecord(version="p-v2", created_at=T2))

    # Non-derived event & player stat MUST remain untouched across parser reprocessing
    raw_ev = MatchEvent(
        id="ev_raw_box",
        match_id=match.id,
        source_event_id="box_1",
        source=SourceId("espn"),
        fetched_at=T1,
        ordem=1,
        minuto=5,
        tipo=MatchEventType.YELLOW_CARD,
        player_id=p1.id,
        team_id=home.id,
    )
    repo.upsert_match_event(raw_ev)
    repo.upsert_player_stat(
        PlayerMatchStat(
            match_id=match.id,
            player_id=p1.id,
            metric_key="saves",
            value=3.0,
            source=SourceId("espn"),
            fetched_at=T1,
        )
    )

    derived_ev_old = MatchEvent(
        id="ev_par_old",
        match_id=match.id,
        source_event_id="par_10",
        source=SourceId("espn"),
        fetched_at=T1,
        ordem=10,
        minuto=20,
        tipo=MatchEventType.VAR_DECISION,
        team_id=home.id,
    )
    derived_pstat_old = PlayerMatchStat(
        match_id=match.id,
        player_id=p2.id,
        metric_key="xg_player",
        value=0.15,
        source=SourceId("espn"),
        fetched_at=T1,
    )
    repo.reprocess_match_parser(
        match.id,
        "espn",
        "p-v1",
        shots=[],
        derived_player_stats=[derived_pstat_old],
        derived_events=[derived_ev_old],
        processed_at=T1,
    )

    # Reprocess with p-v2 dropping derived_ev_old and derived_pstat_old
    derived_pstat_new = PlayerMatchStat(
        match_id=match.id,
        player_id=p1.id,
        metric_key="xg_player",
        value=0.40,
        source=SourceId("espn"),
        fetched_at=T2,
    )
    summary = repo.reprocess_match_parser(
        match.id,
        "espn",
        "p-v2",
        shots=[],
        derived_player_stats=[derived_pstat_new],
        derived_events=[],
        processed_at=T2,
    )
    assert summary["removed_derived_events"] == 1
    assert summary["removed_derived_stats"] == 1

    # Raw event & raw player stat survived; obsolete derived ones were removed
    assert repo.list_match_events(match.id) == [raw_ev]
    pstats = repo.list_player_stats(match_id=match.id)
    assert {(s.player_id, s.metric_key): s.value for s in pstats} == {
        (p1.id, "saves"): 3.0,
        (p1.id, "xg_player"): 0.40,
    }

