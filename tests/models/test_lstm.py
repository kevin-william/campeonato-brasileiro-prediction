"""Testes offline rapidos (CUDA) da LSTM sequencial, padding, serializacao e ablacao (R14)."""

from __future__ import annotations

import warnings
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
from cbp.features.sequential import SequentialDataset, sequence_feature_names
from cbp.models.base import CANONICAL_CLASSES
from cbp.models.lstm_model import (
    LSTM_REPRODUCIBILITY_ATOL,
    SequenceLSTMModel,
    SequenceLSTMNet,
    ablate_sequence_order,
    run_lstm_order_ablation,
    slice_sequential_dataset,
    subset_sequential_dataset,
)
from cbp.models.tuning import TuningBudget, run_nested_temporal_oof

UTC = timezone.utc


def _synthetic_sequential_dataset(
    n_matches: int = 80,
    seq_len: int = 6,
    *,
    seed: int = 42,
    include_zero_length: bool = True,
) -> tuple[SequentialDataset, pd.DataFrame, list[str]]:
    """Cria `SequentialDataset` e `DataFrame` tabular sinteticos com comprimentos variaveis."""
    rng = np.random.default_rng(seed)
    feat_names = sequence_feature_names()
    n_feat = len(feat_names)
    n_step = n_feat // 2

    values = np.full((n_matches, seq_len, n_feat), np.nan, dtype=np.float64)
    home_valid = np.zeros((n_matches, seq_len), dtype=bool)
    away_valid = np.zeros((n_matches, seq_len), dtype=bool)
    missing_mask = np.zeros((n_matches, seq_len, n_feat), dtype=bool)
    home_lengths = np.zeros(n_matches, dtype=np.int64)
    away_lengths = np.zeros(n_matches, dtype=np.int64)

    tab_rows: list[dict[str, float]] = []
    match_ids = tuple(f"m_{i:03d}" for i in range(n_matches))
    labels: list[str] = []

    for i in range(n_matches):
        if include_zero_length and i in (0, 1):
            hl, al = 0, 0
        elif i == 2:
            hl, al = 0, 2
        else:
            hl = int(rng.integers(1, seq_len + 1))
            al = int(rng.integers(1, seq_len + 1))

        home_lengths[i] = hl
        away_lengths[i] = al

        h_strength = float(rng.normal(0.0, 1.0))
        a_strength = float(rng.normal(0.0, 1.0))

        if hl > 0:
            home_valid[i, :hl] = True
            values[i, :hl, :n_step] = rng.normal(h_strength, 0.5, size=(hl, n_step))
            # Introduz um NaN ocasional em posicao valida
            if i % 7 == 0:
                values[i, 0, 1] = np.nan
                missing_mask[i, 0, 1] = True

        if al > 0:
            away_valid[i, :al] = True
            values[i, :al, n_step:] = rng.normal(a_strength, 0.5, size=(al, n_step))

        diff = h_strength - a_strength
        logits = np.array([0.3 + 0.8 * diff, -0.1, -0.2 - 0.8 * diff])
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        labels.append(str(rng.choice(["H", "D", "A"], p=probs)))
        tab_rows.append({"h_strength": h_strength, "a_strength": a_strength, "diff": diff})

    padding_mask = ~(home_valid | away_valid)
    ds = SequentialDataset(
        match_ids=match_ids,
        values=values,
        home_valid_mask=home_valid,
        away_valid_mask=away_valid,
        padding_mask=padding_mask,
        missing_mask=missing_mask,
        home_lengths=home_lengths,
        away_lengths=away_lengths,
        feature_names=feat_names,
    )
    tab_df = pd.DataFrame(tab_rows, index=pd.Index(match_ids, name="match_id"), dtype=np.float64)
    return ds, tab_df, labels


def test_lstm_architecture_validation_raw_logits_and_no_single_layer_warning() -> None:
    """Valida num_layers em {1, 2}, logits brutos para CrossEntropyLoss e zero warnings com 1 camada."""
    with pytest.raises(ValueError, match="num_layers"):
        SequenceLSTMNet(input_size=10, hidden_size=16, num_layers=0)
    with pytest.raises(ValueError, match="num_layers"):
        SequenceLSTMNet(input_size=10, hidden_size=16, num_layers=3)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        net = SequenceLSTMNet(input_size=10, hidden_size=16, num_layers=1, dropout=0.3, head_dropout=0.2).to("cuda")
    assert not any("dropout" in str(w.message).lower() for w in caught)

    x = torch.randn(4, 5, 10, device="cuda")
    lengths = torch.tensor([5, 3, 0, 1], dtype=torch.long, device="cuda")  # inclui length == 0!
    coverage = torch.tensor([[1.0, 0.8], [0.6, 0.4], [0.0, 0.0], [0.2, 0.0]], dtype=torch.float32, device="cuda")
    y = torch.tensor([0, 1, 2, 0], dtype=torch.long, device="cuda")

    logits = net(x, lengths, coverage)
    assert logits.device.type == "cuda"
    assert logits.shape == (4, 3)
    assert torch.all(torch.isfinite(logits))
    loss = nn.CrossEntropyLoss()(logits, y)
    assert torch.isfinite(loss)


def test_lstm_padding_invariance_and_variable_lengths_including_zero() -> None:
    """Corromper posicoes de padding com 1e9/NaN NAO altera scaler nem predict_proba()."""
    ds, _, labels = _synthetic_sequential_dataset(70, seq_len=6, seed=11, include_zero_length=True)
    train_ds = subset_sequential_dataset(ds, ds.match_ids[:55])
    y_train = labels[:55]
    test_ds_clean = subset_sequential_dataset(ds, ds.match_ids[55:])

    # Corrompe todas as posicoes de padding em train e test com 1e9 e NaN
    n_step = ds.shape[2] // 2
    corrupt_train_vals = train_ds.values.copy()
    corrupt_train_vals[:, :, :n_step] = np.where(
        train_ds.home_valid_mask[:, :, None], corrupt_train_vals[:, :, :n_step], 1e9
    )
    corrupt_train_vals[:, :, n_step:] = np.where(
        train_ds.away_valid_mask[:, :, None], corrupt_train_vals[:, :, n_step:], np.nan
    )
    train_ds_corrupt = SequentialDataset(
        match_ids=train_ds.match_ids,
        values=corrupt_train_vals,
        home_valid_mask=train_ds.home_valid_mask.copy(),
        away_valid_mask=train_ds.away_valid_mask.copy(),
        padding_mask=train_ds.padding_mask.copy(),
        missing_mask=train_ds.missing_mask.copy(),
        home_lengths=train_ds.home_lengths.copy(),
        away_lengths=train_ds.away_lengths.copy(),
        feature_names=train_ds.feature_names,
    )

    corrupt_test_vals = test_ds_clean.values.copy()
    corrupt_test_vals[:, :, :n_step] = np.where(
        test_ds_clean.home_valid_mask[:, :, None], corrupt_test_vals[:, :, :n_step], 1e9
    )
    test_ds_corrupt = SequentialDataset(
        match_ids=test_ds_clean.match_ids,
        values=corrupt_test_vals,
        home_valid_mask=test_ds_clean.home_valid_mask.copy(),
        away_valid_mask=test_ds_clean.away_valid_mask.copy(),
        padding_mask=test_ds_clean.padding_mask.copy(),
        missing_mask=test_ds_clean.missing_mask.copy(),
        home_lengths=test_ds_clean.home_lengths.copy(),
        away_lengths=test_ds_clean.away_lengths.copy(),
        feature_names=test_ds_clean.feature_names,
    )

    params: dict[str, Any] = {
        "sequence_length": 5,
        "hidden_size": 16,
        "num_layers": 1,
        "max_epochs": 6,
        "patience": 3,
        "batch_size": 16,
        "random_state": 42,
    }
    m_clean = SequenceLSTMModel(hyperparameters=params, device="cuda").fit(train_ds, y_train)
    m_corrupt = SequenceLSTMModel(hyperparameters=params, device="cuda").fit(train_ds_corrupt, y_train)

    assert m_clean.scaler.to_dict() == m_corrupt.scaler.to_dict()
    p_clean = m_clean.predict_proba(test_ds_clean)
    p_corrupt = m_corrupt.predict_proba(test_ds_corrupt)
    assert np.allclose(p_clean, p_corrupt, atol=LSTM_REPRODUCIBILITY_ATOL)
    assert np.allclose(p_clean.sum(axis=1), 1.0, atol=1e-6)

    # Inferencia em linha com length == 0 funciona sem erro
    zero_row = subset_sequential_dataset(ds, [ds.match_ids[0]])
    p_zero = m_clean.predict_proba(zero_row)
    assert p_zero.shape == (1, 3)
    assert np.allclose(p_zero.sum(axis=1), 1.0, atol=1e-6)


def test_lstm_save_load_roundtrip_preserves_predictions_scaler_and_metadata(tmp_path: Path) -> None:
    """Round-trip sem pickle preserva predicoes, scaler sequencial e metadados."""
    ds, _, labels = _synthetic_sequential_dataset(65, seq_len=6, seed=17)
    train_ds = subset_sequential_dataset(ds, ds.match_ids[:50])
    test_ds = subset_sequential_dataset(ds, ds.match_ids[50:])

    model = SequenceLSTMModel(
        hyperparameters={
            "sequence_length": 5,
            "hidden_size": 24,
            "num_layers": 2,
            "dropout": 0.2,
            "head_dropout": 0.2,
            "max_epochs": 6,
            "patience": 3,
            "batch_size": 16,
            "random_state": 42,
        },
        device="cuda",
        model_version="lstm_test_v1",
    ).fit(
        train_ds,
        labels[:50],
        cutoff_utc="2025-05-01T00:00:00+00:00",
        cutoff_hours=24,
        xg_model_version="xg_oof_v1",
    )

    assert model.device.type == "cuda"
    assert model._net is not None
    assert next(model._net.parameters()).device.type == "cuda"
    probs = model.predict_proba(test_ds)
    out_dir = tmp_path / "lstm_artifact"
    model.save(out_dir)
    assert (out_dir / "lstm_weights.pt").exists()
    assert (out_dir / "model_manifest.json").exists()
    assert not list(out_dir.glob("*.pkl"))

    reloaded = SequenceLSTMModel.load(out_dir, device="cuda")
    probs_reloaded = reloaded.predict_proba(test_ds)
    assert np.allclose(probs, probs_reloaded, atol=1e-6)
    assert reloaded.metadata.model_name == "lstm"
    assert reloaded.metadata.classes == CANONICAL_CLASSES
    assert reloaded.metadata.schema_hash == model.metadata.schema_hash
    assert reloaded.metadata.cutoff_utc == "2025-05-01T00:00:00+00:00"
    assert reloaded.scaler.to_dict() == model.scaler.to_dict()


def test_lstm_seeded_cuda_reproducibility_within_documented_tolerance() -> None:
    ds, _, labels = _synthetic_sequential_dataset(60, seq_len=5, seed=23)
    train_ds = subset_sequential_dataset(ds, ds.match_ids[:45])
    test_ds = subset_sequential_dataset(ds, ds.match_ids[45:])

    params: dict[str, Any] = {
        "sequence_length": 5,
        "hidden_size": 16,
        "num_layers": 1,
        "max_epochs": 6,
        "patience": 3,
        "batch_size": 16,
        "random_state": 99,
    }
    m1 = SequenceLSTMModel(hyperparameters=params, device="cuda").fit(train_ds, labels[:45])
    m2 = SequenceLSTMModel(hyperparameters=params, device="cuda").fit(train_ds, labels[:45])
    assert np.allclose(m1.predict_proba(test_ds), m2.predict_proba(test_ds), atol=LSTM_REPRODUCIBILITY_ATOL)


def test_lstm_nested_temporal_tuning_auditor_and_order_ablation() -> None:
    """Tuning aninhado com FitCutoffAuditor (zero OOF/P1/2026) + ablacao de ordem nas mesmas dobras."""
    n_seasons = 5  # 2022..2026
    per_season = 36
    total = n_seasons * per_season
    ds, tab_df, labels_list = _synthetic_sequential_dataset(total, seq_len=5, seed=31)

    records: list[TemporalMatchRecord] = []
    labels_by_id: dict[str, str] = {}
    idx_ptr = 0
    for season in (2022, 2023, 2024, 2025, 2026):
        base_dt = datetime(season, 4, 10, 19, 0, tzinfo=UTC)
        for r_idx in range(per_season // 2):
            ko = base_dt + timedelta(days=r_idx * 9)
            for _ in range(2):
                mid = ds.match_ids[idx_ptr]
                records.append(TemporalMatchRecord(match_id=mid, season=season, kickoff_utc=ko))
                labels_by_id[mid] = labels_list[idx_ptr]
                idx_ptr += 1

    split_cfg = TemporalSplitConfig(
        schema_version="1.0.0",
        config_version="test_lstm_v1",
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

    # 1. Tuning aninhado
    def builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[SequentialDataset, list[str], SequentialDataset, list[str]]:
        return (
            subset_sequential_dataset(ds, train_ids),
            [labels_by_id[m] for m in train_ids],
            subset_sequential_dataset(ds, val_ids),
            [labels_by_id[m] for m in val_ids],
        )

    def fast_lstm_space(trial: optuna.Trial) -> dict[str, Any]:
        return {
            "sequence_length": trial.suggest_categorical("sequence_length", [3, 5]),
            "hidden_size": trial.suggest_categorical("hidden_size", [16]),
            "num_layers": 1,
            "max_epochs": 4,
            "patience": 2,
            "batch_size": 16,
        }

    oof_res = run_nested_temporal_oof(
        records=records,
        harness=harness,
        fold_data_builder=builder,
        model_factory=lambda p: SequenceLSTMModel(hyperparameters=p, device="cuda"),
        search_space=fast_lstm_space,
        default_params={"sequence_length": 5, "hidden_size": 16, "max_epochs": 4, "patience": 2},
        model_name="lstm",
        budget=TuningBudget(n_trials=2, seed=42),
        fit_auditor=auditor,
    )
    assert oof_res.model_name == "lstm"
    assert oof_res.overall_metrics.log_loss > 0.0
    assert auditor.assert_clean().total_fits_audited > 0

    # 2. Ablacao de ordem preserva mascaras e compara ordenada vs sem ordem vs XGBoost
    for mode in ("shuffle", "reverse", "mean_pool"):
        ab = ablate_sequence_order(ds, mode=mode, seed=42)  # type: ignore[arg-type]
        assert np.array_equal(ab.home_valid_mask, ds.home_valid_mask)
        assert np.array_equal(ab.away_valid_mask, ds.away_valid_mask)
        assert np.array_equal(ab.padding_mask, ds.padding_mask)

    ablation_res = run_lstm_order_ablation(
        records=records,
        harness=harness,
        sequential_dataset=ds,
        tabular_df=tab_df,
        labels_by_id=labels_by_id,
        ablation_mode="shuffle",
        lstm_params={"sequence_length": 5, "hidden_size": 16, "max_epochs": 4, "patience": 2},
        xgb_params={"n_estimators": 10, "max_depth": 3},
        device="cuda",
        seed=42,
        fit_auditor=auditor,
    )
    assert ablation_res.n_oof_matches == len(oof_res.oof_match_ids)
    assert ablation_res.ordered_log_loss > 0.0
    assert ablation_res.unordered_log_loss > 0.0
    assert ablation_res.xgboost_log_loss > 0.0
    assert auditor.assert_clean().total_fits_audited > 0
