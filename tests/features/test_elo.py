"""Testes offline de Elo pre-jogo incremental e disponibilidade temporal (R10)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from cbp.domain import MatchStatus
from cbp.features.elo import (
    AvailabilityPolicy,
    EloConfig,
    EloMatchInput,
    compute_pre_match_elo,
)

UTC = timezone.utc


def test_elo_first_match_starts_at_initial_rating_and_updates_strictly_after_availability() -> None:
    t1 = datetime(2024, 4, 14, 19, 0, tzinfo=UTC)
    t2 = datetime(2024, 4, 21, 19, 0, tzinfo=UTC)

    m1 = EloMatchInput("m1", 2024, t1, "fla", "pal", 3, 0, MatchStatus.FINALIZADO)
    m2 = EloMatchInput("m2", 2024, t2, "pal", "fla", 1, 1, MatchStatus.FINALIZADO)

    res = compute_pre_match_elo([m1, m2], [m1, m2])

    # Antes de m1: ambos 1500.0, 0 jogos
    assert res["m1"].home_elo == pytest.approx(1500.0)
    assert res["m1"].away_elo == pytest.approx(1500.0)
    assert res["m1"].home_games_played == 0
    assert res["m1"].away_games_played == 0

    # Antes de m2 (7 dias depois): m1 ja estava disponivel (t1 + 27h <= t2 - 24h)
    assert res["m2"].away_elo > 1500.0  # fla venceu m1
    assert res["m2"].home_elo < 1500.0  # pal perdeu m1
    assert res["m2"].home_games_played == 1
    assert res["m2"].away_games_played == 1


def test_elo_mutating_current_and_future_results_does_not_alter_target_elo() -> None:
    t1 = datetime(2024, 4, 14, 19, 0, tzinfo=UTC)
    t2 = datetime(2024, 4, 21, 19, 0, tzinfo=UTC)
    t3 = datetime(2024, 4, 28, 19, 0, tzinfo=UTC)

    hist_a = [
        EloMatchInput("m1", 2024, t1, "fla", "pal", 2, 0),
        EloMatchInput("m2", 2024, t2, "fla", "bot", 1, 0),
        EloMatchInput("m3", 2024, t3, "bot", "fla", 0, 5),
    ]
    hist_b = [
        EloMatchInput("m1", 2024, t1, "fla", "pal", 2, 0),
        # Altera placar do proprio jogo alvo m2 e do jogo futuro m3
        EloMatchInput("m2", 2024, t2, "fla", "bot", 0, 9),
        EloMatchInput("m3", 2024, t3, "bot", "fla", 8, 0),
    ]

    elo_a = compute_pre_match_elo(hist_a, [hist_a[1]])["m2"]
    elo_b = compute_pre_match_elo(hist_b, [hist_b[1]])["m2"]

    assert elo_a.home_elo == pytest.approx(elo_b.home_elo)
    assert elo_a.away_elo == pytest.approx(elo_b.away_elo)
    assert elo_a.elo_diff == pytest.approx(elo_b.elo_diff)


def test_elo_simultaneous_matches_never_contaminate_each_other() -> None:
    ko = datetime(2024, 5, 5, 19, 0, tzinfo=UTC)
    m_a = EloMatchInput("m_a", 2024, ko, "fla", "pal", 5, 0)
    m_b = EloMatchInput("m_b", 2024, ko, "bot", "cor", 0, 4)

    res = compute_pre_match_elo([m_a, m_b], [m_a, m_b])
    assert res["m_a"].home_elo == pytest.approx(1500.0)
    assert res["m_b"].home_elo == pytest.approx(1500.0)
    assert res["m_a"].n_assumed_history_used == 0
    assert res["m_b"].n_assumed_history_used == 0


def test_elo_season_regression_and_future_unplayed_match() -> None:
    t_2024 = datetime(2024, 11, 20, 19, 0, tzinfo=UTC)
    t_2025 = datetime(2025, 4, 10, 19, 0, tzinfo=UTC)

    hist = [EloMatchInput("m_2024", 2024, t_2024, "fla", "pal", 3, 0)]
    future = EloMatchInput(
        "m_2025_future",
        2025,
        t_2025,
        "fla",
        "pal",
        placar_m=None,
        placar_v=None,
        status=MatchStatus.AGENDADO,
    )

    cfg_reg = EloConfig(season_regression_weight=0.25)
    cfg_no_reg = EloConfig(season_regression_weight=0.0)

    e_reg = compute_pre_match_elo(hist, [future], config=cfg_reg)["m_2025_future"]
    e_no_reg = compute_pre_match_elo(hist, [future], config=cfg_no_reg)["m_2025_future"]

    assert e_no_reg.home_elo > e_reg.home_elo > 1500.0
    assert e_reg.home_elo == pytest.approx(0.75 * e_no_reg.home_elo + 0.25 * 1500.0)


def test_elo_assumed_margin_sensitivity_delays_availability() -> None:
    # m1 em t0, m2 48h depois -> cutoff de m2 = t0 + 24h
    # Com margem 12h (3+12=15h <= 24h), m1 ja esta disponivel.
    # Com margem 24h padrao (3+24=27h > 24h), m1 ainda NAO esta disponivel em t0+24h.
    t0 = datetime(2024, 5, 1, 19, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=48)
    m1 = EloMatchInput("m1", 2024, t0, "fla", "pal", 2, 0)
    m2 = EloMatchInput("m2", 2024, t1, "fla", "bot", 1, 1)

    res_conservative = compute_pre_match_elo(
        [m1], [m2], availability_policy=AvailabilityPolicy(assumed_post_match_margin_hours=24)
    )
    res_tight = compute_pre_match_elo(
        [m1], [m2], availability_policy=AvailabilityPolicy(assumed_post_match_margin_hours=12)
    )

    assert res_conservative["m2"].home_elo == pytest.approx(1500.0)
    assert res_tight["m2"].home_elo > 1500.0
