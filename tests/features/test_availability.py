"""Testes offline de disponibilidade (T-24h, escalacoes, odds) e FeatureStore SQLite (R10)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from cbp.domain import (
    BodyKind,
    Competition,
    CompetitionStatus,
    CompetitionType,
    Lineup,
    MarketOdds,
    Match,
    MatchSide,
    MatchStatus,
    MatchVenueMode,
    OddsType,
    Player,
    Shot,
    ShotResult,
    ShotZone,
    Team,
    TeamMatchStat,
    ValidityStatus,
)
from cbp.features.elo import AvailabilityPolicy, EloMatchInput
from cbp.features.store import FeatureStore, FeatureStoreConfig
from cbp.features.tabular import (
    MarketOddsSnapshot,
    OfficialLineupSnapshot,
    TargetMatchSpec,
    build_tabular_features,
)
from cbp.store import (
    SQLiteDatabase,
    StoreRepository,
    XGModelVersionRecord,
    XGPredictionRecord,
)

UTC = timezone.utc


def test_late_lineup_and_unverified_or_closing_odds_are_excluded() -> None:
    """Escalacao tardia (> cutoff), odds sem timestamp e odds de fechamento ficam fora da entrada."""
    ko = datetime(2024, 5, 10, 20, 0, tzinfo=UTC)
    cutoff = ko - timedelta(hours=24)  # 2024-05-09 20:00 UTC

    target_late = TargetMatchSpec("m_late", 2024, ko, "fla", "pal")
    target_ok = TargetMatchSpec("m_ok", 2024, ko, "bot", "cor")

    lineups = [
        # Tardio (1h antes do jogo -> 23h APOS cutoff T-24h!) -> EXCLUIDO
        OfficialLineupSnapshot("m_late", "fla", ko - timedelta(hours=1), n_starters=11),
        # Sem timestamp -> EXCLUIDO (nao ganha data presumida!)
        OfficialLineupSnapshot("m_late", "pal", None, n_starters=11),
        # Verificavel antes do cutoff -> INCLUIDO
        OfficialLineupSnapshot("m_ok", "bot", cutoff - timedelta(hours=2), n_starters=11),
    ]
    odds = [
        # Odds de fechamento mesmo com timestamp anterior ao cutoff -> SEMPRE EXCLUIDA
        MarketOddsSnapshot("m_late", OddsType.CLOSING, 2.0, 3.2, 3.8, cutoff - timedelta(hours=1)),
        # Odds de abertura SEM timestamp -> EXCLUIDA
        MarketOddsSnapshot("m_late", OddsType.OPENING, 2.1, 3.1, 3.6, None),
        # Odds de abertura APOS cutoff -> EXCLUIDA
        MarketOddsSnapshot("m_late", OddsType.OPENING, 2.1, 3.1, 3.6, cutoff + timedelta(minutes=1)),
        # Odds de abertura com timestamp verificavel <= cutoff -> INCLUIDA e normalizada
        MarketOddsSnapshot("m_ok", OddsType.OPENING, 2.0, 3.2, 4.0, cutoff - timedelta(hours=5)),
        # Fechamento em m_ok tambem e ignorada (nao sobrescreve abertura)
        MarketOddsSnapshot("m_ok", OddsType.CLOSING, 1.5, 4.0, 6.0, cutoff - timedelta(hours=1)),
    ]

    df = build_tabular_features(
        [target_late, target_ok],
        history_matches=[],
        observations=[],
        lineups=lineups,
        odds=odds,
        windows=(5,),
    )

    # m_late: escalacao e odds excluidas
    assert df.loc["m_late", "official_lineup_available_home"] == 0.0
    assert df.loc["m_late", "official_lineup_available_away"] == 0.0
    assert np.isnan(df.loc["m_late", "official_lineup_starters_home"])
    assert df.loc["m_late", "opening_odds_available"] == 0.0
    assert np.isnan(df.loc["m_late", "opening_prob_h"])
    assert np.isnan(df.loc["m_late", "opening_prob_d"])
    assert np.isnan(df.loc["m_late", "opening_prob_a"])

    # m_ok: escalacao verificada e odds de abertura verificadas incluidas (normalizadas somando 1)
    assert df.loc["m_ok", "official_lineup_available_home"] == 1.0
    assert df.loc["m_ok", "official_lineup_starters_home"] == 11.0
    assert df.loc["m_ok", "official_lineup_available_away"] == 0.0
    assert df.loc["m_ok", "opening_odds_available"] == 1.0
    prob_sum = (
        df.loc["m_ok", "opening_prob_h"]
        + df.loc["m_ok", "opening_prob_d"]
        + df.loc["m_ok", "opening_prob_a"]
    )
    assert prob_sum == pytest.approx(1.0)
    # Verifica que usou abertura (2.0 -> raw 0.5), nao fechamento (1.5 -> raw 0.667)
    assert df.loc["m_ok", "opening_prob_h"] < 0.50


def test_naive_datetime_rejected_by_availability_policy() -> None:
    pol = AvailabilityPolicy()
    with pytest.raises(ValueError, match="timezone-aware"):
        pol.cutoff_for(datetime(2024, 5, 10, 20, 0))


def test_feature_store_from_repository_serves_historical_and_future_matches_without_xg_leakage(
    tmp_path: Path,
) -> None:
    """FeatureStore SQLite atende jogo historico e jogo futuro sem rotulo com mesmo contrato e hash."""
    db = SQLiteDatabase(tmp_path / "features_test.db", auto_initialize=True)
    repo = StoreRepository(db)

    repo.upsert_competition(
        Competition(
            id="br_2025",
            nome="Brasileirao 2025",
            temporada=2025,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=CompetitionStatus.EM_ANDAMENTO,
        )
    )
    for tid in ("fla", "pal"):
        repo.upsert_team(Team(id=tid, nome=f"Time {tid}"))
    for pid in ("p1", "p2"):
        repo.upsert_player(Player(id=pid, nome=f"Jogador {pid}"))

    t1 = datetime(2025, 4, 10, 19, 0, tzinfo=UTC)
    t2 = datetime(2025, 4, 20, 19, 0, tzinfo=UTC)
    t3_future = datetime(2025, 4, 28, 19, 0, tzinfo=UTC)

    # m1 e m2 finalizados, m3 futuro sem placar
    for mid, ko, pm, pv, st in (
        ("m1", t1, 2, 1, MatchStatus.FINALIZADO),
        ("m2", t2, 0, 1, MatchStatus.FINALIZADO),
        ("m3_future", t3_future, None, None, MatchStatus.AGENDADO),
    ):
        repo.upsert_match(
            Match(
                id=mid,
                competition_id="br_2025",
                season=2025,
                rodada=1,
                data_hora=ko,
                mandante_id="fla",
                visitante_id="pal",
                placar_m=pm,
                placar_v=pv,
                status=st,
                mando=MatchVenueMode.MANDANTE_NORMAL,
                fetched_at=datetime(2025, 4, 25, 12, 0, tzinfo=UTC),
            )
        )

    # Stats de m1 e m2
    for mid, ko, shots_h, shots_a in (("m1", t1, 14.0, 8.0), ("m2", t2, 9.0, 11.0)):
        repo.upsert_team_stat(
            TeamMatchStat(
                match_id=mid,
                team_id="fla",
                side=MatchSide.HOME,
                source="espn",
                metric_key="shots_total",
                value=shots_h,
                fetched_at=ko + timedelta(hours=3),
            )
        )
        repo.upsert_team_stat(
            TeamMatchStat(
                match_id=mid,
                team_id="pal",
                side=MatchSide.AWAY,
                source="espn",
                metric_key="shots_total",
                value=shots_a,
                fetched_at=ko + timedelta(hours=3),
            )
        )

    # Chutes e previsoes xG OOF para m1 (1.6 vs 0.7) e m2 (0.4 vs 1.9)
    repo.register_xg_model_version(
        XGModelVersionRecord(
            model_version="xg_oof_v1",
            training_cutoff="2025-04-01T00:00:00+00:00",
            created_at=t1,
            calibration_method="isotonic",
        )
    )
    for sid, mid, tid, prob in (
        ("s1_h", "m1", "fla", 0.8),
        ("s2_h", "m1", "fla", 0.8),
        ("s3_a", "m1", "pal", 0.7),
        ("s4_h", "m2", "fla", 0.4),
        ("s5_a", "m2", "pal", 0.95),
        ("s6_a", "m2", "pal", 0.95),
    ):
        repo.upsert_shot(
            Shot(
                shot_id=sid,
                match_id=mid,
                source="espn",
                source_event_id=f"ev_{sid}",
                ordem=1 if sid.endswith("_h") else 2,
                fetched_at=t2,
                team_id=tid,
                player_id=None,
                minuto=30,
                result=ShotResult.MISSED,
                zone=ShotZone.CENTRE_OF_BOX,
                body_kind=BodyKind.RIGHT_FOOT,
                validade=ValidityStatus.VALID,
            )
        )
        repo.upsert_xg_prediction(
            XGPredictionRecord(
                shot_id=sid,
                match_id=mid,
                model_version="xg_oof_v1",
                cutoff="2025-04-01T00:00:00+00:00",
                is_oof=True,
                fold_id="outer_01",
                xg_prob=prob,
                predicted_at=t2,
            )
        )

    # Escalacao tardia (pos-cutoff) e odd de fechamento no banco -> devem ser ignoradas!
    repo.upsert_lineup(
        Lineup(
            match_id="m2",
            team_id="fla",
            source="espn",
            fetched_at=t2,
            observed_at=t2 - timedelta(hours=1),  # 1h antes do jogo -> apos T-24h!
            formacao="4-3-3",
            titulares=("p1", "p2"),
        )
    )
    repo.upsert_market_odds(
        MarketOdds(
            match_id="m2",
            bookmaker="B365",
            tipo=OddsType.CLOSING,
            source="football_data",
            home=1.9,
            draw=3.3,
            away=4.2,
            fetched_at=t2,
            observed_at=None,
        )
    )

    cfg = FeatureStoreConfig(windows=(5, 10), sequence_length=5, xg_model_version="xg_oof_v1", xg_is_oof=True)
    store = FeatureStore.from_repository(repo, config=cfg)

    targets = [
        TargetMatchSpec("m2", 2025, t2, "fla", "pal", rodada=2),
        TargetMatchSpec("m3_future", 2025, t3_future, "fla", "pal", rodada=3),
    ]
    snap = store.build_all(targets)

    # m2 ve apenas m1 (xG fla = 1.6, NUNCA o proprio xG de m2 = 0.4!)
    assert snap.tabular.loc["m2", "home_w5_xg_for"] == pytest.approx(1.6)
    assert snap.tabular.loc["m2", "away_w5_xg_for"] == pytest.approx(0.7)
    assert snap.tabular.loc["m2", "official_lineup_available_home"] == 0.0
    assert snap.tabular.loc["m2", "opening_odds_available"] == 0.0

    # m3_future (sem placar/chutes/resultado) ve m1 + m2 (media xG fla = (1.6 + 0.4) / 2 = 1.0)
    assert snap.tabular.loc["m3_future", "home_w5_xg_for"] == pytest.approx(1.0)
    assert snap.tabular.loc["m3_future", "away_w5_xg_for"] == pytest.approx(1.3)
    assert snap.tabular.loc["m3_future", "home_table_games"] == 2.0
    assert snap.sequential.home_lengths[0] == 1  # m2 tem 1 jogo anterior
    assert snap.sequential.home_lengths[1] == 2  # m3_future tem 2 jogos anteriores

    # Schema hash deterministico e sensivel a mudanca de versao de xG
    snap2 = store.build_all(targets)
    assert snap.metadata.schema_hash == snap2.metadata.schema_hash
    assert snap.metadata.xg_model_version == "xg_oof_v1"

    store_diff_xg = FeatureStore.from_repository(
        repo,
        config=FeatureStoreConfig(windows=(5, 10), sequence_length=5, xg_model_version="xg_oof_v2"),
    )
    snap_diff = store_diff_xg.build_all(targets)
    assert snap_diff.metadata.schema_hash != snap.metadata.schema_hash
