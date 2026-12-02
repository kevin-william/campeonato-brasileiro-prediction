"""Testes numericos offline de metricas probabilisticas, odds normalizadas e baselines (R11)."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from cbp.domain import MarketOdds, OddsType, SourceId
from cbp.eval.metrics import (
    PoissonGoalAverageBaseline,
    TOP_LABEL_ECE_DEFINITION,
    TrainFrequencyBaseline,
    evaluate_classification,
    evaluate_score_predictions,
    evaluate_with_market_benchmark,
    implied_probabilities_from_odds,
    multiclass_brier_score,
    multiclass_log_loss,
    per_class_recall,
    top_label_ece,
)

FETCHED_AT = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)


def test_brier_perfect_zero_and_uniform_two_thirds() -> None:
    y_true = ["H", "D", "A", "H", "D", "A"]

    perfect = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert multiclass_brier_score(y_true, perfect) == pytest.approx(0.0, abs=1e-12)

    uniform = np.full((len(y_true), 3), 1.0 / 3.0)
    # Brier multiclasse = sum_c (p_c - y_c)^2 = (2/3)^2 + (1/3)^2 + (1/3)^2 = 6/9 = 2/3
    assert multiclass_brier_score(y_true, uniform) == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert multiclass_log_loss(y_true, uniform) == pytest.approx(math.log(3.0), abs=1e-12)


def test_odds_normalization_and_raw_overround_rejected_by_log_loss() -> None:
    implied = implied_probabilities_from_odds(2.0, 3.5, 4.0)
    assert sum(implied.probs) == pytest.approx(1.0, abs=1e-12)
    assert implied.raw_implied == pytest.approx((0.5, 1.0 / 3.5, 0.25))
    assert implied.implied_sum == pytest.approx(0.5 + 1.0 / 3.5 + 0.25)
    assert implied.overround > 0.0

    # Vetor bruto 1/odds (soma > 1) DEVE ser rejeitado por Log-Loss, Brier e ECE
    with pytest.raises(ValueError, match="overround|somar 1.0"):
        multiclass_log_loss(["H"], [implied.raw_implied])
    with pytest.raises(ValueError, match="overround|somar 1.0"):
        multiclass_brier_score(["H"], [implied.raw_implied])
    with pytest.raises(ValueError, match="overround|somar 1.0"):
        top_label_ece(["H"], [implied.raw_implied])

    # Odds <= 1.0 rejeitadas
    with pytest.raises(ValueError):
        implied_probabilities_from_odds(1.0, 3.0, 4.0)


def test_top_label_ece_fixed_bins_exact_numeric_definition() -> None:
    # 4 amostras:
    # - 2 amostras no bin [0.8, 0.9): conf=0.80, 1 acerto e 1 erro -> acc=0.50, |0.50 - 0.80| = 0.30
    # - 2 amostras no ultimo bin [0.9, 1.0]: conf=1.00, 2 acertos -> acc=1.00, |1.00 - 1.00| = 0.00
    # ECE = (2/4)*0.30 + (2/4)*0.00 = 0.15
    y_true = ["H", "D", "A", "H"]
    probs = np.array(
        [
            [0.80, 0.10, 0.10],  # pred H == H (acerto)
            [0.80, 0.10, 0.10],  # pred H != D (erro)
            [0.00, 0.00, 1.00],  # pred A == A (acerto, conf=1.0 no ultimo bin fechado)
            [1.00, 0.00, 0.00],  # pred H == H (acerto, conf=1.0 no ultimo bin fechado)
        ]
    )

    ece_res = top_label_ece(y_true, probs, n_bins=10)
    assert ece_res.n_bins == 10
    assert len(ece_res.bin_edges) == 11
    assert ece_res.definition == TOP_LABEL_ECE_DEFINITION
    assert ece_res.bin_counts[8] == 2
    assert ece_res.bin_counts[9] == 2
    assert sum(ece_res.bin_counts) == 4
    assert ece_res.ece == pytest.approx(0.15, abs=1e-12)


def test_per_class_recall_including_draw_and_missing_class() -> None:
    y_true = ["H", "H", "D", "D", "A"]
    probs = np.array(
        [
            [0.7, 0.2, 0.1],  # H ok
            [0.3, 0.5, 0.2],  # pred D, true H
            [0.2, 0.6, 0.2],  # D ok
            [0.6, 0.2, 0.2],  # pred H, true D
            [0.1, 0.2, 0.7],  # A ok
        ]
    )
    rec = per_class_recall(y_true, probs)
    assert rec["H"] == pytest.approx(0.5)
    assert rec["D"] == pytest.approx(0.5)
    assert rec["A"] == pytest.approx(1.0)

    # Sem nenhum empate real -> recall['D'] e None (nao 0 silencioso)
    rec_no_draw = per_class_recall(["H", "A"], [[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    assert rec_no_draw["D"] is None


def test_train_frequency_baseline_and_market_comparison_global_vs_paired() -> None:
    baseline = TrainFrequencyBaseline().fit(["H", "H", "H", "D", "A"])
    assert baseline.priors == pytest.approx((0.6, 0.2, 0.2))
    assert sum(baseline.priors) == pytest.approx(1.0)

    match_ids = ["m1", "m2", "m3", "m4"]
    y_true = ["H", "D", "A", "H"]
    model_probs = baseline.predict_proba(len(match_ids))

    # Apenas 2 de 4 partidas tem odds de fechamento (cobertura = 50%)
    odds_map = {
        "m1": MarketOdds(
            match_id="m1",
            bookmaker="pinnacle",
            home=1.80,
            draw=3.60,
            away=4.80,
            tipo=OddsType.CLOSING,
            source=SourceId("football_data"),
            fetched_at=FETCHED_AT,
            observed_at=None,
        ),
        "m3": MarketOdds(
            match_id="m3",
            bookmaker="pinnacle",
            home=3.40,
            draw=3.20,
            away=2.20,
            tipo=OddsType.CLOSING,
            source=SourceId("football_data"),
            fetched_at=FETCHED_AT,
            observed_at=None,
        ),
    }

    report = evaluate_with_market_benchmark(
        y_true=y_true,
        model_probs=model_probs,
        match_ids=match_ids,
        market_odds_by_match=odds_map,
        model_horizon="T-24h",
    )

    assert report.n_global == 4
    assert report.n_paired_with_odds == 2
    assert report.n_missing_odds == 2
    assert report.coverage_rate == pytest.approx(0.5)
    assert report.market_benchmark_available is True
    assert report.model_global.n_samples == 4
    assert report.model_paired is not None and report.model_paired.n_samples == 2
    assert report.market_paired is not None and report.market_paired.n_samples == 2
    assert report.mean_overround is not None and report.mean_overround > 0.0
    # Fechamento NUNCA e confundido com horizonte T-24h
    assert report.same_horizon_verified is False
    assert "retrospectivo" in report.horizon_note.lower()
    assert "T-24h" in report.horizon_note


def test_market_comparison_unavailable_when_zero_odds_and_verified_when_opening_before_cutoff() -> None:
    match_ids = ["m1", "m2"]
    y_true = ["H", "A"]
    probs = np.array([[0.6, 0.2, 0.2], [0.2, 0.3, 0.5]])

    empty_report = evaluate_with_market_benchmark(
        y_true=y_true,
        model_probs=probs,
        match_ids=match_ids,
        market_odds_by_match={},
    )
    assert empty_report.market_benchmark_available is False
    assert empty_report.coverage_rate == 0.0
    assert empty_report.model_global.n_samples == 2
    assert empty_report.model_paired is None
    assert empty_report.market_paired is None

    # Opening odds com observed_at verificavel <= cutoff -> same_horizon_verified=True
    cutoff_m1 = datetime(2025, 5, 1, 18, 0, tzinfo=timezone.utc)
    opening_odds = {
        "m1": MarketOdds(
            match_id="m1",
            bookmaker="pinnacle",
            home=1.90,
            draw=3.50,
            away=4.20,
            tipo=OddsType.OPENING,
            source=SourceId("football_data"),
            fetched_at=FETCHED_AT,
            observed_at=datetime(2025, 5, 1, 12, 0, tzinfo=timezone.utc),
        )
    }
    verified_report = evaluate_with_market_benchmark(
        y_true=y_true,
        model_probs=probs,
        match_ids=match_ids,
        market_odds_by_match=opening_odds,
        cutoffs_by_match={"m1": cutoff_m1},
    )
    assert verified_report.same_horizon_verified is True


def test_poisson_goal_average_baseline_and_score_metric_conventions() -> None:
    baseline = PoissonGoalAverageBaseline(max_goals=10).fit(
        home_goals_train=[2, 1, 3, 0, 1],
        away_goals_train=[1, 1, 0, 2, 1],
    )
    assert baseline.lambdas == pytest.approx((1.4, 1.0))

    dist = baseline.predict_distribution()
    assert dist.matrix.shape == (11, 11)
    assert np.all(dist.matrix >= 0.0)
    assert dist.tail_prob >= 0.0
    assert dist.total_mass == pytest.approx(1.0, abs=1e-12)
    assert sum(dist.hda_probs) == pytest.approx(1.0, abs=1e-12)
    assert 0.0 <= dist.over_2_5_prob <= 1.0
    assert 0.0 <= dist.btts_prob <= 1.0

    score_metrics = evaluate_score_predictions(
        home_goals_true=[2, 1, 0],
        away_goals_true=[1, 1, 2],
        distributions=[dist, dist, dist],
    )
    assert score_metrics.n_samples == 3
    assert score_metrics.exact_score_log_loss > 0.0
    assert score_metrics.home_goal_mae >= 0.0
    assert score_metrics.away_goal_rmse >= score_metrics.away_goal_mae
    assert 0.0 <= score_metrics.over_2_5_brier <= 1.0
    assert 0.0 <= score_metrics.btts_brier <= 1.0
    assert score_metrics.derived_hda_metrics.n_samples == 3

    # Sanity check em evaluate_classification
    cls_metrics = evaluate_classification(["H", "D", "A"], [dist.hda_probs] * 3)
    assert cls_metrics.log_loss > 0.0
