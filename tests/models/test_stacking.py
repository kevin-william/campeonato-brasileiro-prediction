"""Testes offline de stacking, baselines, benchmark de mercado e P1EnsembleBundle (R16)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cbp.domain import MarketOdds, MatchStatus, OddsType
from cbp.eval.walk_forward import TemporalSplitError
from cbp.features.elo import AvailabilityPolicy, EloMatchInput
from cbp.features.rolling import TeamMatchObservation
from cbp.features.store import FeatureStore, FeatureStoreConfig
from cbp.features.tabular import TargetMatchSpec
from cbp.models.base import CANONICAL_CLASSES
from cbp.models.bundle import BundleCompatibilityError, P1EnsembleBundle
from cbp.models.dnn_model import TabularDNNModel
from cbp.models.lstm_model import SequenceLSTMModel
from cbp.models.oof import hash_match_ids
from cbp.models.stacking import (
    NON_CAUSAL_COEFFICIENTS_NOTE,
    StackedEnsemble,
    WeightedAverageEnsemble,
    compare_stacking_baselines_oof,
    extract_oof_probability_matrix,
)
from cbp.models.xgboost_model import XGBoostMatchModel

UTC = timezone.utc


def test_stacking_optimizer_and_prediction_require_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """O otimizador recebe parametros CUDA e indisponibilidade nunca cai para CPU."""
    observed_devices: list[str] = []
    original_step = torch.optim.LBFGS.step

    def checked_step(optimizer: torch.optim.LBFGS, closure: object) -> object:
        observed_devices.extend(p.device.type for group in optimizer.param_groups for p in group["params"])
        assert set(observed_devices) == {"cuda"}
        return original_step(optimizer, closure)

    monkeypatch.setattr(torch.optim.LBFGS, "step", checked_step)
    oof = _synthetic_oof_df(40)
    ensemble = StackedEnsemble(
        model_names=("xgboost", "dnn", "lstm"), c_grid=(1.0,), n_temporal_splits=1,
    ).fit(oof)
    assert observed_devices
    assert ensemble.to_dict()["device"] == "cuda"
    assert np.all(np.isfinite(ensemble.predict_proba(oof)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA indisponivel"):
        ensemble.predict_proba(oof)
    with pytest.raises(ValueError, match="CUDA indisponivel"):
        StackedEnsemble(model_names=("xgboost", "dnn", "lstm"), c_grid=(1.0,)).fit(oof)


def _synthetic_oof_df(n_rows: int = 90, *, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_dt = datetime(2024, 4, 10, 19, 0, tzinfo=UTC)
    rows: list[dict[str, object]] = []
    for i in range(n_rows):
        ko = base_dt + timedelta(days=i * 3)
        # Gera probabilidades H/D/A sinteticas coerentes para 3 modelos
        true_logits = rng.normal(0.0, 0.8, size=3)
        true_p = np.exp(true_logits - true_logits.max())
        true_p /= true_p.sum()
        y = str(rng.choice(["H", "D", "A"], p=true_p))

        def _noisy_p(noise: float) -> np.ndarray:
            logits = true_logits + rng.normal(0.0, noise, size=3)
            p = np.exp(logits - logits.max())
            return p / p.sum()

        px = _noisy_p(0.25)
        pdnn = _noisy_p(0.35)
        plstm = _noisy_p(0.45)

        rows.append(
            {
                "match_id": f"m_{i:03d}",
                "season": 2024 if i < 60 else 2025,
                "kickoff_utc": ko.isoformat(),
                "fold_id": f"outer_{i // 30 + 1:02d}",
                "cutoff_utc": (ko - timedelta(days=7)).isoformat(),
                "auxiliary_xg_cutoff_utc": (ko - timedelta(days=7)).isoformat(),
                "y_true": y,
                "xgboost_p_H": float(px[0]),
                "xgboost_p_D": float(px[1]),
                "xgboost_p_A": float(px[2]),
                "dnn_p_H": float(pdnn[0]),
                "dnn_p_D": float(pdnn[1]),
                "dnn_p_A": float(pdnn[2]),
                "lstm_p_H": float(plstm[0]),
                "lstm_p_D": float(plstm[1]),
                "lstm_p_A": float(plstm[2]),
            }
        )
    return pd.DataFrame(rows)


def test_stacking_rejects_raw_features_and_validates_coef_shape_and_probs() -> None:
    """Meta-aprendiz rejeita features brutas, produz probs somando 1 e coef (3, 3 * n_models)."""
    oof_df = _synthetic_oof_df(80)
    leaky_df = oof_df.copy()
    leaky_df["home_elo"] = 1520.0

    with pytest.raises(ValueError, match="features brutas"):
        extract_oof_probability_matrix(leaky_df, ("xgboost", "dnn", "lstm"))

    ens = StackedEnsemble(model_names=("xgboost", "dnn", "lstm"), c_grid=(0.1, 1.0, 5.0), seed=42)
    with pytest.raises(ValueError, match="features brutas"):
        ens.fit(leaky_df)

    ens.fit(oof_df)
    assert ens.coefficients.shape == (3, 9)
    assert ens.intercept.shape == (3,)
    assert ens.classes == CANONICAL_CLASSES

    table = ens.coefficients_table()
    assert table["non_causal_note"] == NON_CAUSAL_COEFFICIENTS_NOTE

    probs = ens.predict_proba(oof_df)
    assert probs.shape == (len(oof_df), 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    # Round-trip JSON identico
    reloaded = StackedEnsemble.from_dict(ens.to_dict())
    assert np.allclose(reloaded.predict_proba(oof_df), probs, atol=1e-12)
    assert np.allclose(reloaded.coefficients, ens.coefficients, atol=1e-12)


def test_stacking_and_weighted_average_block_calibration_and_2026_and_compare_baselines() -> None:
    """Bloqueia calibracao P1 / 2026 e compara fora da amostra com baselines e odds pareadas."""
    oof_df = _synthetic_oof_df(90, seed=11)

    # Bloqueia IDs de calibracao P1
    with pytest.raises(TemporalSplitError):
        StackedEnsemble(model_names=("xgboost", "dnn", "lstm")).fit(
            oof_df, forbidden_match_ids=["m_089"]
        )

    # Bloqueia temporada 2026
    oof_2026 = oof_df.copy()
    oof_2026.loc[oof_2026.index[-1], "season"] = 2026
    with pytest.raises(TemporalSplitError):
        WeightedAverageEnsemble(model_names=("xgboost", "dnn", "lstm")).fit(oof_2026)

    # Round-trip WeightedAverageEnsemble
    w_ens = WeightedAverageEnsemble(model_names=("xgboost", "dnn", "lstm")).fit(oof_df)
    assert np.all(w_ens.weights >= 0.0)
    assert np.sum(w_ens.weights) == pytest.approx(1.0)
    w_reloaded = WeightedAverageEnsemble.from_dict(w_ens.to_dict())
    assert np.allclose(w_reloaded.predict_proba(oof_df), w_ens.predict_proba(oof_df), atol=1e-12)

    # Comparacao fora da amostra com odds parciais (metade dos jogos)
    odds_map: dict[str, MarketOdds] = {}
    for i in range(0, len(oof_df), 2):
        mid = str(oof_df.loc[i, "match_id"])
        odds_map[mid] = MarketOdds(
            match_id=mid,
            bookmaker="B365",
            tipo=OddsType.CLOSING,
            source="football_data",
            home=2.1,
            draw=3.3,
            away=3.6,
            fetched_at=datetime(2025, 12, 1, 0, 0, tzinfo=UTC),
            observed_at=None,
        )

    report = compare_stacking_baselines_oof(
        oof_df,
        model_names=("xgboost", "dnn", "lstm"),
        n_splits=3,
        min_train_rows=30,
        c_grid=(0.1, 1.0),
        market_odds_by_match=odds_map,
    )
    assert report.n_eval_matches > 0
    for key in (
        "train_frequency_baseline",
        "xgboost",
        "dnn",
        "lstm",
        "simple_average",
        "weighted_average",
        "stacked_logistic",
    ):
        assert key in report.metrics_by_model
        assert report.metrics_by_model[key].log_loss > 0.0
        mr = report.market_reports_by_model[key]
        assert mr.n_global == report.n_eval_matches
        assert 0 < mr.n_paired_with_odds < mr.n_global
        assert mr.same_horizon_verified is False  # closing odds retrospectivas


def test_p1_ensemble_bundle_save_load_future_prediction_and_schema_guard(tmp_path: Path) -> None:
    """Bundle completo (XGBoost+DNN+LSTM+Stacking) persiste sem pickle, prediz jogo futuro e bloqueia drift."""
    rng = np.random.default_rng(77)
    teams = ["fla", "pal", "bot", "cor"]
    policy = AvailabilityPolicy()

    history: list[EloMatchInput] = []
    observations: list[TeamMatchObservation] = []
    train_targets: list[TargetMatchSpec] = []
    y_train: list[str] = []

    base_dt = datetime(2024, 4, 10, 19, 0, tzinfo=UTC)
    for r_idx in range(25):
        ko = base_dt + timedelta(days=r_idx * 7)
        avail_at, mode = policy.resolve_match_available_at(ko, observed_at=None)
        pairs = [(teams[0], teams[1]), (teams[2], teams[3])] if r_idx % 2 == 0 else [
            (teams[1], teams[2]),
            (teams[3], teams[0]),
        ]
        for p_idx, (h, a) in enumerate(pairs):
            mid = f"m_{r_idx:02d}_{p_idx}"
            pm = int(rng.integers(0, 4))
            pv = int(rng.integers(0, 4))
            history.append(EloMatchInput(mid, 2024, ko, h, a, pm, pv, MatchStatus.FINALIZADO))
            for tid, opp, is_h, gf, ga in ((h, a, True, pm, pv), (a, h, False, pv, pm)):
                pts = 3.0 if gf > ga else (1.0 if gf == ga else 0.0)
                observations.append(
                    TeamMatchObservation(
                        match_id=mid,
                        season=2024,
                        kickoff_utc=ko,
                        available_at=avail_at,
                        availability_mode=mode,
                        team_id=tid,
                        opponent_id=opp,
                        is_home=is_h,
                        goals_for=float(gf),
                        goals_against=float(ga),
                        points=pts,
                        stats={"shots_total": 10.0, "xg_for": 1.1, "xg_against": 0.9},
                        xg_model_version="xg_pre_p1_v1",
                    )
                )
            train_targets.append(TargetMatchSpec(mid, 2024, ko, h, a, rodada=r_idx + 1))
            y_train.append("H" if pm > pv else ("D" if pm == pv else "A"))

    cfg = FeatureStoreConfig(windows=(5,), sequence_length=4, xg_model_version="xg_pre_p1_v1", xg_is_oof=True)
    store = FeatureStore(history_matches=history, observations=observations, config=cfg)
    train_snap = store.build_all(train_targets)

    # Treina os 3 modelos base finais
    xgb = XGBoostMatchModel(hyperparameters={"n_estimators": 10, "max_depth": 2}).fit(
        train_snap.tabular, y_train, schema_hash=train_snap.metadata.schema_hash
    )
    dnn = TabularDNNModel(
        hyperparameters={"n_layers": 2, "hidden_dim": 16, "max_epochs": 4, "patience": 2},
        device="cuda",
    ).fit(train_snap.tabular, y_train, schema_hash=train_snap.metadata.schema_hash)
    lstm = SequenceLSTMModel(
        hyperparameters={"sequence_length": 4, "hidden_size": 16, "num_layers": 1, "max_epochs": 4, "patience": 2},
        device="cuda",
    ).fit(train_snap.sequential, y_train, schema_hash=train_snap.metadata.schema_hash)

    # Ajusta meta-aprendiz em OOF sintetico compativel
    oof_df = _synthetic_oof_df(60, seed=5)
    meta = StackedEnsemble(model_names=("xgboost", "dnn", "lstm"), c_grid=(0.5, 1.0)).fit(oof_df)

    bundle = P1EnsembleBundle.create(
        base_models={"xgboost": xgb, "dnn": dnn, "lstm": lstm},
        meta_learner=meta,
        bundle_version="p1_bundle_v1",
        tabular_feature_schema=train_snap.metadata.tabular_columns,
        sequence_feature_names=train_snap.metadata.sequence_feature_names,
        sequence_length=4,
        feature_schema_hash=train_snap.metadata.schema_hash,
        cutoff_utc="2024-11-01T00:00:00+00:00",
        cutoff_hours=24,
        pre_calibration_train_ids_sha256=hash_match_ids([t.match_id for t in train_targets]),
        meta_oof_ids_sha256=hash_match_ids(oof_df["match_id"].tolist()),
        xg_model_version="xg_pre_p1_v1",
        frozen=True,
    )

    # Partidas futuras sem placar/resultado
    future_ko = base_dt + timedelta(days=26 * 7)
    future_targets = [
        TargetMatchSpec("m_future_1", 2024, future_ko, "fla", "pal", rodada=26),
        TargetMatchSpec("m_future_2", 2024, future_ko, "bot", "cor", rodada=26),
    ]
    preds_before = bundle.predict_future_matches(store, future_targets)
    assert len(preds_before) == 2
    assert np.allclose(preds_before[["p_H", "p_D", "p_A"]].sum(axis=1), 1.0, atol=1e-6)

    # Save / load sem pickle preserva predicoes identicas sem retreinar
    out_dir = tmp_path / "p1_bundle"
    bundle.save(out_dir)
    assert not list(out_dir.rglob("*.pkl")) and not list(out_dir.rglob("*.pickle"))
    reloaded = P1EnsembleBundle.load(out_dir, device="cuda")
    preds_after = reloaded.predict_future_matches(store, future_targets)
    pd.testing.assert_frame_equal(preds_before, preds_after, atol=1e-6)

    # Rejeita incompatibilidade de cutoff_hours e xg_model_version
    bad_cutoff_store = FeatureStore(
        history_matches=history,
        observations=observations,
        config=FeatureStoreConfig(
            windows=(5,),
            sequence_length=4,
            xg_model_version="xg_pre_p1_v1",
            availability_policy=AvailabilityPolicy(cutoff_hours=12),
        ),
    )
    with pytest.raises(BundleCompatibilityError, match="cutoff_hours"):
        reloaded.predict_future_matches(bad_cutoff_store, future_targets)

    bad_xg_store = FeatureStore(
        history_matches=history,
        observations=observations,
        config=FeatureStoreConfig(windows=(5,), sequence_length=4, xg_model_version="xg_other_v2"),
    )
    with pytest.raises(BundleCompatibilityError, match="xg_model_version"):
        reloaded.predict_future_matches(bad_xg_store, future_targets)
