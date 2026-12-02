"""Metricas em GPU, incerteza por blocos e portoes do teste reservado."""

from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pandas as pd
import pytest

from cbp.domain import MarketOdds, OddsType
from cbp.eval.walk_forward import TemporalSplitError
from cbp.models.evaluation import evaluate_ensemble, reliability_bins, temporal_block_bootstrap
from cbp.models.xgboost_model import XGBoostMatchModel
from cbp.gpu import assert_xgb_cuda


@pytest.fixture
def evaluation_inputs():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(36, 3)), columns=["a", "b", "c"])
    y = np.arange(36) % 3
    model = XGBoostMatchModel(hyperparameters={"n_estimators": 3, "max_depth": 2})
    model.fit(X.iloc[:24], y[:24])
    assert_xgb_cuda(model._clf)
    return dict(y_true=y[24:], model_probs=model.predict_proba(X.iloc[24:]),
        match_ids=[f"m{i}" for i in range(12)], seasons=[2025] * 12,
        kickoffs_utc=[datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i * 8) for i in range(12)],
        n_bootstrap=30)


def test_gpu_report_preserves_global_and_paired_coverage_without_fit(evaluation_inputs, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Avaliacao nao pode chamar fit")
    monkeypatch.setattr(XGBoostMatchModel, "fit", forbidden)
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    odds = {"m0": MarketOdds(match_id="m0", bookmaker="synthetic", home=2., draw=3., away=4.,
        tipo=OddsType.CLOSING, source="football_data", fetched_at=now)}
    report = evaluate_ensemble(**evaluation_inputs, market_odds_by_match=odds)
    assert report["n_global"] == report["global"]["n_samples"] == 12
    assert report["market"]["n_paired_with_odds"] == 1
    assert report["market"]["n_missing_odds"] == 11
    assert not report["market"]["same_horizon_verified"]
    assert "retrospectivo" in report["market"]["horizon_note"]
    assert report["uncertainty"]["n_blocks"] > 1
    assert "log_loss_model_minus_market" in report["paired_difference_uncertainty"]["intervals"]
    json.dumps(report, allow_nan=False)


def test_reserved_test_requires_all_frozen_and_development_rejects_2026(evaluation_inputs):
    values = {**evaluation_inputs, "seasons": [2026] * 12,
        "kickoffs_utc": [d.replace(year=2026) for d in evaluation_inputs["kickoffs_utc"]]}
    with pytest.raises(TemporalSplitError, match="2026"):
        evaluate_ensemble(**values)
    with pytest.raises(TemporalSplitError, match="congelados"):
        evaluate_ensemble(**values, mode="final_test_2026")
    bundles = {name: {"frozen": True} for name in ("p1", "p2", "p3")}
    bundles["p2"]["frozen"] = False
    with pytest.raises(TemporalSplitError, match="p2"):
        evaluate_ensemble(**values, mode="final_test_2026", bundles=bundles)
    bundles["p2"]["frozen"] = True
    assert evaluate_ensemble(**values, mode="final_test_2026", bundles=bundles)["mode"] == "final_test_2026"


def test_reliability_includes_edges_empty_bins_and_all_classes():
    bins = reliability_bins([0, 1, 2], np.eye(3), n_bins=5)
    assert bins["top_label"][-1]["count"] == 3
    assert bins["top_label"][-1]["observed_frequency"] == 1
    assert bins["top_label"][0]["mean_probability"] is None
    assert bins["by_class"]["H"][0]["count"] == 2
    assert bins["by_class"]["H"][-1]["count"] == 1


def test_bootstrap_resamples_whole_blocks_and_is_reproducible():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    # Dez jogos identicos por bloco: bootstrap por jogo seria artificialmente estreito.
    dates = [start] * 10 + [start + timedelta(days=20)] * 10
    values = [0.] * 10 + [10.] * 10
    a = temporal_block_bootstrap(values, dates, n_bootstrap=100, seed=8, metric_names=["mean"])
    assert a == temporal_block_bootstrap(values, dates, n_bootstrap=100, seed=8, metric_names=["mean"])
    assert a["n_blocks"] == 2
    assert a["intervals"]["mean"] == {"lower": 0., "upper": 10.}
    with pytest.raises(ValueError, match="timezone"):
        temporal_block_bootstrap([1.], [datetime(2025, 1, 1)], n_bootstrap=10)


def test_alignment_duplicate_ids_and_unknown_mode_are_rejected(evaluation_inputs):
    with pytest.raises(ValueError, match="unicos"):
        evaluate_ensemble(**{**evaluation_inputs, "match_ids": ["same"] * 12})
    with pytest.raises(ValueError, match="mode"):
        evaluate_ensemble(**evaluation_inputs, mode="tuning_2026")


def test_season_and_kickoff_must_agree_so_2026_cannot_pass_as_development(evaluation_inputs):
    """`season` e `kickoff_utc` sao canais independentes: os dois precisam concordar."""
    base = evaluation_inputs
    # 2026 rotulado como 2025 seria aceito se so `season` fosse conferido.
    spoofed = {
        **base,
        "seasons": [2025] * 12,
        "kickoffs_utc": [d.replace(year=2026) for d in base["kickoffs_utc"]],
    }
    with pytest.raises(TemporalSplitError, match="incoerente"):
        evaluate_ensemble(**spoofed)
    # Incoerencia dentro do periodo de desenvolvimento tambem e rejeitada.
    mismatched = {
        **base,
        "seasons": [2024] * 12,
        "kickoffs_utc": base["kickoffs_utc"],
    }
    with pytest.raises(TemporalSplitError, match="incoerente"):
        evaluate_ensemble(**mismatched)


def test_empty_evaluation_is_rejected(evaluation_inputs):
    empty = {
        **evaluation_inputs,
        "y_true": [],
        "model_probs": np.empty((0, 3)),
        "match_ids": [],
        "seasons": [],
        "kickoffs_utc": [],
    }
    with pytest.raises(ValueError, match="nao pode ser vazio"):
        evaluate_ensemble(**empty)
