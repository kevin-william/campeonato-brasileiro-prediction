"""Testes offline de rolling defasado, adiamentos, tabela, tabular e sequencial (R10)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cbp.domain import MatchStatus
from cbp.features.elo import AvailabilityPolicy, EloMatchInput
from cbp.features.rolling import (
    TeamMatchObservation,
    compute_point_in_time_standings_pressure,
    compute_team_rolling_features,
)
from cbp.features.sequential import (
    SequentialFeatureScaler,
    build_sequential_features,
)
from cbp.features.tabular import (
    TabularFeaturePreprocessor,
    TargetMatchSpec,
    build_tabular_features,
)

UTC = timezone.utc


def _obs(
    match_id: str,
    team_id: str,
    opp_id: str,
    kickoff: datetime,
    *,
    is_home: bool = True,
    gf: float = 1.0,
    ga: float = 0.0,
    xg_for: float | None = 1.2,
    xg_against: float | None = 0.8,
    shots_total: float | None = 12.0,
    policy: AvailabilityPolicy | None = None,
) -> TeamMatchObservation:
    pol = policy or AvailabilityPolicy()
    avail_at, mode = pol.resolve_match_available_at(kickoff, observed_at=None)
    pts = 3.0 if gf > ga else (1.0 if gf == ga else 0.0)
    return TeamMatchObservation(
        match_id=match_id,
        season=kickoff.year,
        kickoff_utc=kickoff,
        available_at=avail_at,
        availability_mode=mode,
        team_id=team_id,
        opponent_id=opp_id,
        is_home=is_home,
        goals_for=gf,
        goals_against=ga,
        points=pts,
        stats={
            "shots_total": shots_total,
            "shots_on_target": 5.0,
            "xg_for": xg_for,
            "xg_against": xg_against,
            "possession_pct": 55.0,
            "corners_for": 6.0,
            "corners_against": 3.0,
        },
        starter_player_ids=(f"{team_id}_p1", f"{team_id}_p2"),
        player_minutes={f"{team_id}_p1": 90.0, f"{team_id}_p2": 80.0},
        player_goals={f"{team_id}_p1": gf},
        player_assists={f"{team_id}_p2": 1.0},
        xg_model_version="xg_oof_v1",
    )


def test_first_match_has_nan_rolling_and_never_fabricates_zero() -> None:
    t1 = datetime(2024, 4, 14, 19, 0, tzinfo=UTC)
    obs1 = _obs("m1", "fla", "pal", t1, gf=3.0, ga=0.0, xg_for=2.5)
    feats = compute_team_rolling_features(
        [obs1],
        target_match_id="m1",
        target_kickoff_utc=t1,
        cutoff_utc=t1 - timedelta(hours=24),
        windows=(5, 10),
    )

    assert feats["n_prior_matches"] == 0.0
    assert feats["has_prior_history"] == 0.0
    assert np.isnan(feats["w5_goals_for"])
    assert np.isnan(feats["w5_xg_for"])
    assert np.isnan(feats["rest_days"])
    assert np.isnan(feats["squad_avg_player_minutes_w5"])


def test_mutating_current_and_future_match_does_not_alter_rolling_or_standings() -> None:
    t1 = datetime(2024, 4, 14, 19, 0, tzinfo=UTC)
    t2 = datetime(2024, 4, 21, 19, 0, tzinfo=UTC)
    t3 = datetime(2024, 4, 28, 19, 0, tzinfo=UTC)

    obs_a = [
        _obs("m1", "fla", "pal", t1, gf=2.0, ga=1.0, xg_for=1.8, shots_total=10.0),
        _obs("m2", "fla", "bot", t2, gf=1.0, ga=0.0, xg_for=1.1, shots_total=8.0),
        _obs("m3", "fla", "cor", t3, gf=4.0, ga=0.0, xg_for=3.2, shots_total=20.0),
    ]
    obs_b = [
        _obs("m1", "fla", "pal", t1, gf=2.0, ga=1.0, xg_for=1.8, shots_total=10.0),
        # Mutacao no proprio m2 e no futuro m3
        _obs("m2", "fla", "bot", t2, gf=9.0, ga=0.0, xg_for=7.7, shots_total=40.0),
        _obs("m3", "fla", "cor", t3, gf=0.0, ga=9.0, xg_for=0.0, shots_total=1.0),
    ]

    cut2 = t2 - timedelta(hours=24)
    f_a = compute_team_rolling_features(obs_a, target_match_id="m2", target_kickoff_utc=t2, cutoff_utc=cut2, windows=(5, 10))
    f_b = compute_team_rolling_features(obs_b, target_match_id="m2", target_kickoff_utc=t2, cutoff_utc=cut2, windows=(5, 10))

    assert f_a["w5_goals_for"] == pytest.approx(2.0)
    assert f_a["w5_xg_for"] == pytest.approx(1.8)
    assert f_a["w5_xg_per_shot"] == pytest.approx(0.18)
    assert f_a["w5_xg_conversion_gap"] == pytest.approx(0.2)
    assert f_a["rest_days"] == pytest.approx(7.0)
    for k in f_a:
        va, vb = f_a[k], f_b[k]
        if np.isnan(va):
            assert np.isnan(vb)
        else:
            assert va == pytest.approx(vb)

    # Tabela reconstruida ate cutoff de m2 tambem e invariante a m2/m3
    hist_a = [
        EloMatchInput("m1", 2024, t1, "fla", "pal", 2, 1),
        EloMatchInput("m2", 2024, t2, "fla", "bot", 1, 0),
        EloMatchInput("m3", 2024, t3, "fla", "cor", 4, 0),
    ]
    hist_b = [
        EloMatchInput("m1", 2024, t1, "fla", "pal", 2, 1),
        EloMatchInput("m2", 2024, t2, "fla", "bot", 0, 9),
        EloMatchInput("m3", 2024, t3, "fla", "cor", 0, 9),
    ]
    st_a = compute_point_in_time_standings_pressure(hist_a, [hist_a[1]])["m2"]
    st_b = compute_point_in_time_standings_pressure(hist_b, [hist_b[1]])["m2"]
    assert st_a[0] == st_b[0]
    assert st_a[0].points == 3  # fla tem 3 pts de m1
    assert st_a[0].games_played == 1
    assert st_a[1].games_played == 0 and st_b[1].games_played == 0
    assert np.isnan(st_a[1].rank) and np.isnan(st_b[1].rank)


def test_postponed_match_ordered_by_real_kickoff_not_round_and_simultaneous_isolated() -> None:
    """Jogo adiado da rodada 2 disputado apos rodada 4 nao vaza para rodada 3/4."""
    t_r1 = datetime(2024, 4, 14, 19, 0, tzinfo=UTC)
    t_r3 = datetime(2024, 4, 28, 19, 0, tzinfo=UTC)
    t_r2_postponed = datetime(2024, 5, 15, 19, 0, tzinfo=UTC)  # rodada 2 adiada para maio!

    obs_r1 = _obs("m_r1", "fla", "pal", t_r1, gf=1.0, ga=0.0)
    obs_r2_post = _obs("m_r2_post", "fla", "bot", t_r2_postponed, gf=8.0, ga=0.0)
    obs_r3 = _obs("m_r3", "fla", "cor", t_r3, gf=0.0, ga=0.0)

    # Em t_r3 (abril), o jogo adiado da rodada 2 (maio) NAO pode entrar!
    f_r3 = compute_team_rolling_features(
        [obs_r1, obs_r2_post, obs_r3],
        target_match_id="m_r3",
        target_kickoff_utc=t_r3,
        cutoff_utc=t_r3 - timedelta(hours=24),
        windows=(5,),
    )
    assert f_r3["n_prior_matches"] == 1.0
    assert f_r3["w5_goals_for"] == pytest.approx(1.0)  # apenas m_r1, nunca m_r2_post!

    # Jogos simultaneos no mesmo kickoff nao se contaminam
    t_sim = datetime(2024, 5, 22, 19, 0, tzinfo=UTC)
    m_sim1 = EloMatchInput("sim1", 2024, t_sim, "fla", "pal", 5, 0)
    m_sim2 = EloMatchInput("sim2", 2024, t_sim, "bot", "cor", 0, 5)
    st = compute_point_in_time_standings_pressure([m_sim1, m_sim2], [m_sim1, m_sim2])
    assert st["sim1"][0].games_played == 0
    assert st["sim2"][0].games_played == 0


def test_tabular_preprocessor_fits_only_on_train_preserves_missing_masks_and_serializes() -> None:
    t1 = datetime(2024, 4, 14, 19, 0, tzinfo=UTC)
    t2 = datetime(2024, 4, 21, 19, 0, tzinfo=UTC)
    t3 = datetime(2024, 4, 28, 19, 0, tzinfo=UTC)

    hist = [
        EloMatchInput("m1", 2024, t1, "fla", "pal", 2, 0),
        EloMatchInput("m2", 2024, t2, "pal", "fla", 1, 1),
    ]
    obs = [
        _obs("m1", "fla", "pal", t1, gf=2.0, ga=0.0, xg_for=1.9),
        _obs("m1", "pal", "fla", t1, is_home=False, gf=0.0, ga=2.0, xg_for=0.5),
        _obs("m2", "pal", "fla", t2, gf=1.0, ga=1.0, xg_for=1.1),
        _obs("m2", "fla", "pal", t2, is_home=False, gf=1.0, ga=1.0, xg_for=1.0),
    ]
    targets = [
        TargetMatchSpec("m1", 2024, t1, "fla", "pal", rodada=1),
        TargetMatchSpec("m2", 2024, t2, "pal", "fla", rodada=2),
        TargetMatchSpec("m3", 2024, t3, "fla", "pal", rodada=3),
    ]

    df = build_tabular_features(targets, history_matches=hist, observations=obs, windows=(5,))
    # m1 tem NaN nas medias moveis
    assert np.isnan(df.loc["m1", "home_w5_goals_for"])
    assert not np.isnan(df.loc["m3", "home_w5_goals_for"])

    train_df = df.loc[["m1", "m2"]]
    test_df = df.loc[["m3"]]

    prep = TabularFeaturePreprocessor(standardize=True, add_missing_indicators=True).fit(train_df)
    train_t = prep.transform(train_df)
    test_t = prep.transform(test_df)

    # Indicador de ausencia preservado para m1
    assert train_t.loc["m1", "home_w5_goals_for__is_missing"] == 1.0
    assert train_t.loc["m2", "home_w5_goals_for__is_missing"] == 0.0
    assert np.all(np.isfinite(train_t.to_numpy()))
    assert np.all(np.isfinite(test_t.to_numpy()))

    # Round-trip JSON identico
    reloaded = TabularFeaturePreprocessor.from_dict(prep.to_dict())
    assert reloaded.transform(test_df).equals(test_t)


def test_sequential_padding_is_strictly_ignored_by_scaler_fit() -> None:
    """Ajustar SequentialFeatureScaler com k=3 vs k=10 produz estatisticas IDENTICAS (padding ignorado)."""
    t1 = datetime(2024, 4, 14, 19, 0, tzinfo=UTC)
    t2 = datetime(2024, 4, 21, 19, 0, tzinfo=UTC)
    t3 = datetime(2024, 4, 28, 19, 0, tzinfo=UTC)

    obs = [
        _obs("m1", "fla", "pal", t1, gf=2.0, ga=0.0, xg_for=1.5),
        _obs("m1", "pal", "fla", t1, is_home=False, gf=0.0, ga=2.0, xg_for=0.4),
        _obs("m2", "fla", "pal", t2, gf=4.0, ga=1.0, xg_for=2.5),
        _obs("m2", "pal", "fla", t2, is_home=False, gf=1.0, ga=4.0, xg_for=0.9),
    ]
    targets = [
        TargetMatchSpec("m1", 2024, t1, "fla", "pal"),
        TargetMatchSpec("m2", 2024, t2, "fla", "pal"),
        TargetMatchSpec("m3", 2024, t3, "fla", "pal"),
    ]

    seq_k3 = build_sequential_features(targets, observations=obs, sequence_length=3)
    seq_k10 = build_sequential_features(targets, observations=obs, sequence_length=10)

    assert seq_k3.shape[0] == 3 and seq_k3.shape[1] == 3
    assert seq_k10.shape[0] == 3 and seq_k10.shape[1] == 10
    # m1 tem comprimento 0, m2 tem 1, m3 tem 2
    assert list(seq_k10.home_lengths) == [0, 1, 2]
    assert seq_k10.padding_mask[0].all()
    assert not seq_k10.padding_mask[2, 0]
    assert not seq_k10.padding_mask[2, 1]
    assert seq_k10.padding_mask[2, 2:].all()

    scaler_k3 = SequentialFeatureScaler(standardize=True).fit(seq_k3)
    scaler_k10 = SequentialFeatureScaler(standardize=True).fit(seq_k10)

    # Estatisticas de treino devem ser IDENTICAS independente do numero de posicoes de padding
    assert np.allclose(scaler_k3.to_dict()["means"], scaler_k10.to_dict()["means"], atol=1e-12)
    assert np.allclose(scaler_k3.to_dict()["stds"], scaler_k10.to_dict()["stds"], atol=1e-12)
    assert np.allclose(scaler_k3.to_dict()["medians"], scaler_k10.to_dict()["medians"], atol=1e-12)

    transformed = scaler_k10.transform(seq_k10)
    # Posicoes de padding permanecem estritamente 0.0
    assert np.all(transformed.values[transformed.padding_mask] == 0.0)

    # Round-trip JSON identico
    reloaded = SequentialFeatureScaler.from_dict(scaler_k10.to_dict())
    assert np.allclose(reloaded.transform(seq_k10).values, transformed.values, atol=1e-12)
