"""Testes offline rapidos (CUDA) da DNN tabular PyTorch, scaler e tuning temporal (R13)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest
import torch
from torch import nn

from cbp.eval.leakage import FitCutoffAuditor
from cbp.eval.walk_forward import (
    CalibrationP1Config,
    InnerTuningConfig,
    TemporalMatchRecord,
    TemporalSplitConfig,
    WalkForwardHarness,
)
from cbp.models.base import CANONICAL_CLASSES
from cbp.models.dnn_model import (
    DNN_REPRODUCIBILITY_ATOL,
    TabularDNNModel,
    TabularMLPNet,
)
from cbp.models.tuning import TuningBudget, run_nested_temporal_oof

UTC = timezone.utc


def _synthetic_tabular_data(
    n_samples: int = 90, *, seed: int = 42
) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    elo_diff = rng.normal(0.0, 100.0, size=n_samples)
    xg_diff = rng.normal(0.0, 0.7, size=n_samples)
    rest_diff = rng.integers(-3, 4, size=n_samples).astype(np.float64)
    form = rng.normal(1.2, 0.5, size=n_samples)
    form[0] = np.nan
    form[10] = np.nan

    labels: list[str] = []
    for i in range(n_samples):
        logits = np.array([0.3 + 0.008 * elo_diff[i] + 0.6 * xg_diff[i], -0.1, -0.2 - 0.008 * elo_diff[i] - 0.6 * xg_diff[i]])
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        labels.append(str(rng.choice(["H", "D", "A"], p=probs)))

    df = pd.DataFrame(
        {
            "elo_diff": elo_diff,
            "xg_diff": xg_diff,
            "rest_diff": rest_diff,
            "form": form,
        },
        index=pd.Index([f"m_{i:03d}" for i in range(n_samples)], name="match_id"),
        dtype=np.float64,
    )
    return df, labels


def test_mlp_architecture_validation_and_raw_logits_for_crossentropy() -> None:
    """MLP aceita 2-4 camadas, rejeita fora da faixa e emite logits brutos para CrossEntropyLoss."""
    with pytest.raises(ValueError, match="2 e 4"):
        TabularMLPNet(input_dim=8, hidden_dims=(32,))
    with pytest.raises(ValueError, match="2 e 4"):
        TabularMLPNet(input_dim=8, hidden_dims=(64, 32, 32, 16, 16))

    net = TabularMLPNet(input_dim=8, hidden_dims=(32, 16), dropout=0.2).to("cuda")
    net.train()
    x = torch.randn(6, 8, device="cuda")
    y = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long, device="cuda")
    logits = net(x)
    assert logits.device.type == "cuda"
    assert logits.shape == (6, 3)
    # Logits brutos nao tem restricao de soma == 1
    assert not torch.allclose(logits.sum(dim=1), torch.ones(6, device="cuda"), atol=1e-3)
    loss = nn.CrossEntropyLoss()(logits, y)
    assert torch.isfinite(loss)


def test_dnn_train_predict_single_row_and_roundtrip_preserves_predictions_and_scaler(
    tmp_path: Path,
) -> None:
    """Treino CUDA, inferencia de 1 partida futura (eval/no_grad) e round-trip identico."""
    df, labels = _synthetic_tabular_data(90, seed=11)
    X_train, y_train = df.iloc[:70], labels[:70]
    X_test = df.iloc[70:]

    model = TabularDNNModel(
        hyperparameters={
            "n_layers": 3,
            "hidden_dim": 32,
            "dropout": 0.2,
            "max_epochs": 12,
            "patience": 4,
            "batch_size": 16,
            "random_state": 42,
        },
        device="cuda",
        model_version="dnn_test_v1",
    )
    model.fit(
        X_train,
        y_train,
        cutoff_utc="2025-05-01T00:00:00+00:00",
        cutoff_hours=24,
        xg_model_version="xg_oof_v1",
    )

    assert model.device.type == "cuda"
    assert model._net is not None
    assert next(model._net.parameters()).device.type == "cuda"
    assert model.best_epoch >= 1
    assert model.epochs_trained <= 12

    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 3)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    # Batch size 1 (inferencia de 1 jogo futuro) funciona sob eval() + no_grad()
    single_prob = model.predict_proba(X_test.iloc[[0]])
    assert single_prob.shape == (1, 3)
    assert np.allclose(single_prob[0], probs[0], atol=1e-6)

    # Save / load sem pickle preserva pesos, imputador, scaler e metadados
    out_dir = tmp_path / "dnn_artifact"
    model.save(out_dir)
    assert (out_dir / "dnn_weights.pt").exists()
    assert (out_dir / "model_manifest.json").exists()
    assert not list(out_dir.glob("*.pkl"))

    reloaded = TabularDNNModel.load(out_dir, device="cuda")
    probs_reloaded = reloaded.predict_proba(X_test)
    assert np.allclose(probs, probs_reloaded, atol=1e-6)
    assert reloaded.metadata.classes == CANONICAL_CLASSES
    assert reloaded.metadata.feature_schema == tuple(X_train.columns)
    assert reloaded.metadata.schema_hash == model.metadata.schema_hash
    assert reloaded.metadata.cutoff_utc == "2025-05-01T00:00:00+00:00"
    assert reloaded.preprocessor.to_dict() == model.preprocessor.to_dict()


def test_extreme_outlier_in_test_never_alters_train_imputer_or_scaler() -> None:
    """Outlier extremo no teste (1e9) jamais altera mediana/media/desvio do preprocessador."""
    df, labels = _synthetic_tabular_data(80, seed=7)
    X_train, y_train = df.iloc[:60], labels[:60]
    X_test_clean = df.iloc[60:].copy()
    X_test_outlier = X_test_clean.copy()
    X_test_outlier.iloc[0, 0] = 1e9
    X_test_outlier.iloc[1, 1] = np.nan

    model = TabularDNNModel(
        hyperparameters={"n_layers": 2, "hidden_dim": 32, "max_epochs": 8, "random_state": 42}
    )
    model.fit(X_train, y_train)
    prep_before = model.preprocessor.to_dict()

    probs_outlier = model.predict_proba(X_test_outlier)
    prep_after = model.preprocessor.to_dict()

    assert prep_before == prep_after
    assert np.all(np.isfinite(probs_outlier))
    assert np.allclose(probs_outlier.sum(axis=1), 1.0, atol=1e-6)
    # Linhas nao alteradas no teste produzem exatamente a mesma predicao
    probs_clean = model.predict_proba(X_test_clean)
    assert np.allclose(probs_outlier[2:], probs_clean[2:], atol=1e-6)


def test_seeded_cuda_reproducibility_within_documented_tolerance() -> None:
    """Duas execucoes independentes em CUDA com mesma seed concordam dentro de `DNN_REPRODUCIBILITY_ATOL`."""
    df, labels = _synthetic_tabular_data(80, seed=19)
    X_train, y_train = df.iloc[:60], labels[:60]
    X_test = df.iloc[60:]

    params: dict[str, Any] = {
        "n_layers": 2,
        "hidden_dim": 32,
        "dropout": 0.15,
        "max_epochs": 10,
        "patience": 4,
        "batch_size": 16,
        "random_state": 77,
    }
    m1 = TabularDNNModel(hyperparameters=params, device="cuda").fit(X_train, y_train)
    m2 = TabularDNNModel(hyperparameters=params, device="cuda").fit(X_train, y_train)

    p1 = m1.predict_proba(X_test)
    p2 = m2.predict_proba(X_test)
    assert np.allclose(p1, p2, atol=DNN_REPRODUCIBILITY_ATOL)


def test_dnn_integrates_with_nested_temporal_tuning_and_auditor() -> None:
    """DNN usa o harness comum `run_nested_temporal_oof` sem vazamento de OOF, calibracao P1 ou 2026."""
    rng = np.random.default_rng(55)
    records: list[TemporalMatchRecord] = []
    rows: list[dict[str, float]] = []
    idx: list[str] = []
    labels: dict[str, str] = {}

    for season in (2022, 2023, 2024, 2025, 2026):
        base_dt = datetime(season, 4, 10, 19, 0, tzinfo=UTC)
        for r_idx in range(18):
            ko = base_dt + timedelta(days=r_idx * 9)
            for p_idx in range(2):
                mid = f"m_{season}_{r_idx:02d}_{p_idx}"
                elo_diff = float(rng.normal(0.0, 90.0))
                xg_diff = float(rng.normal(0.0, 0.6))
                lbl = str(rng.choice(["H", "D", "A"], p=[0.45, 0.27, 0.28]))
                records.append(TemporalMatchRecord(match_id=mid, season=season, kickoff_utc=ko))
                rows.append({"elo_diff": elo_diff, "xg_diff": xg_diff})
                idx.append(mid)
                labels[mid] = lbl

    df = pd.DataFrame(rows, index=pd.Index(idx, name="match_id"), dtype=np.float64)
    split_cfg = TemporalSplitConfig(
        schema_version="1.0.0",
        config_version="test_dnn_v1",
        auxiliary_xg_warmup_seasons=(),
        development_seasons=(2022, 2023, 2024, 2025),
        final_test_seasons=(2026,),
        gap_days=7,
        min_train_matches=40,
        outer_block_matches=36,
        outer_block_days=None,
        calibration_p1=CalibrationP1Config(season=2025, tail_fraction=0.25),
        inner_tuning=InnerTuningConfig(n_splits=2, min_train_matches=18, val_block_matches=10, gap_days=7),
    )
    harness = WalkForwardHarness(split_cfg)
    part = harness.partition(records)
    cal_p1_ids = {r.match_id for r in part.calibration_p1_matches}
    auditor = FitCutoffAuditor.from_records(
        records, frozen_test_seasons=(2026,), global_forbidden_ids=cal_p1_ids
    )

    def builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        return (
            df.loc[list(train_ids)],
            [labels[m] for m in train_ids],
            df.loc[list(val_ids)],
            [labels[m] for m in val_ids],
        )

    def fast_dnn_space(trial: optuna.Trial) -> dict[str, Any]:
        return {
            "n_layers": trial.suggest_int("n_layers", 2, 3),
            "hidden_dim": trial.suggest_categorical("hidden_dim", [16, 32]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.3),
            "max_epochs": 6,
            "patience": 3,
            "batch_size": 16,
        }

    res = run_nested_temporal_oof(
        records=records,
        harness=harness,
        fold_data_builder=builder,
        model_factory=lambda p: TabularDNNModel(hyperparameters=p, device="cuda"),
        search_space=fast_dnn_space,
        default_params={"n_layers": 2, "hidden_dim": 16, "max_epochs": 6, "patience": 3},
        model_name="dnn",
        budget=TuningBudget(n_trials=2, seed=42),
        fit_auditor=auditor,
    )

    assert res.model_name == "dnn"
    assert len(res.fold_results) >= 2
    assert res.overall_metrics.log_loss > 0.0
    assert np.allclose(res.oof_probs.sum(axis=1), 1.0, atol=1e-6)
    report = auditor.assert_clean()
    assert report.total_fits_audited > 0
