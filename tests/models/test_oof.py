"""Testes offline de geracao OOF temporal aninhada, anti-vazamento e Parquet/manifesto (R15)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest

from cbp.eval.leakage import FitCutoffAuditor
from cbp.eval.walk_forward import (
    CalibrationP1Config,
    InnerTuningConfig,
    TemporalMatchRecord,
    TemporalSplitConfig,
    WalkForwardHarness,
)
from cbp.features.sequential import SequentialDataset, sequence_feature_names
from cbp.models.base import CANONICAL_CLASSES, BaseMatchModel, ModelArtifactMetadata, utc_now_iso
from cbp.models.dnn_model import TabularDNNModel
from cbp.models.lstm_model import SequenceLSTMModel, subset_sequential_dataset
from cbp.models.oof import (
    BaseModelOOFSpec,
    OOFBundle,
    generate_oof,
    hash_match_ids,
    prob_columns_for_model,
    validate_oof_dataframe,
)
from cbp.models.tuning import TuningBudget
from cbp.models.xgboost_model import XGBoostMatchModel

UTC = timezone.utc


def _synthetic_multi_season_universe(
    *,
    include_warmup_2021: bool = True,
    include_2026: bool = True,
    seed: int = 42,
) -> tuple[
    list[TemporalMatchRecord],
    pd.DataFrame,
    SequentialDataset,
    dict[str, str],
    TemporalSplitConfig,
]:
    """Cria universo sintetico (2021 warmup, 2022–2025 dev, 2026 teste) tabular + sequencial."""
    rng = np.random.default_rng(seed)
    seasons: list[int] = []
    if include_warmup_2021:
        seasons.append(2021)
    seasons.extend([2022, 2023, 2024, 2025])
    if include_2026:
        seasons.append(2026)

    records: list[TemporalMatchRecord] = []
    tab_rows: list[dict[str, float]] = []
    match_ids: list[str] = []
    labels: dict[str, str] = {}

    for season in seasons:
        base_dt = datetime(season, 4, 10, 19, 0, tzinfo=UTC)
        # 18 datas * 2 jogos = 36 jogos/temporada
        for r_idx in range(18):
            ko = base_dt + timedelta(days=r_idx * 9)
            for p_idx in range(2):
                mid = f"m_{season}_{r_idx:02d}_{p_idx}"
                elo_diff = float(rng.normal(0.0, 100.0))
                xg_diff = float(rng.normal(0.0, 0.7))
                logits = np.array(
                    [0.35 + 0.007 * elo_diff + 0.5 * xg_diff, -0.1, -0.25 - 0.007 * elo_diff - 0.5 * xg_diff]
                )
                probs = np.exp(logits - logits.max())
                probs /= probs.sum()
                lbl = str(rng.choice(["H", "D", "A"], p=probs))

                records.append(TemporalMatchRecord(match_id=mid, season=season, kickoff_utc=ko))
                tab_rows.append({"elo_diff": elo_diff, "xg_diff": xg_diff})
                match_ids.append(mid)
                labels[mid] = lbl

    n_total = len(match_ids)
    tab_df = pd.DataFrame(tab_rows, index=pd.Index(match_ids, name="match_id"), dtype=np.float64)

    seq_len = 4
    feat_names = sequence_feature_names()
    n_feat = len(feat_names)
    values = rng.normal(0.0, 1.0, size=(n_total, seq_len, n_feat)).astype(np.float64)
    home_valid = np.ones((n_total, seq_len), dtype=bool)
    away_valid = np.ones((n_total, seq_len), dtype=bool)
    padding_mask = np.zeros((n_total, seq_len), dtype=bool)
    missing_mask = np.zeros((n_total, seq_len, n_feat), dtype=bool)
    lengths = np.full(n_total, seq_len, dtype=np.int64)

    seq_ds = SequentialDataset(
        match_ids=tuple(match_ids),
        values=values,
        home_valid_mask=home_valid,
        away_valid_mask=away_valid,
        padding_mask=padding_mask,
        missing_mask=missing_mask,
        home_lengths=lengths,
        away_lengths=lengths.copy(),
        feature_names=feat_names,
    )

    split_cfg = TemporalSplitConfig(
        schema_version="1.0.0",
        config_version="test_oof_v1",
        auxiliary_xg_warmup_seasons=(2021,) if include_warmup_2021 else (),
        development_seasons=(2022, 2023, 2024, 2025),
        final_test_seasons=(2026,),
        gap_days=7,
        min_train_matches=36,
        outer_block_matches=36,
        outer_block_days=None,
        calibration_p1=CalibrationP1Config(season=2025, tail_fraction=0.25),
        inner_tuning=InnerTuningConfig(n_splits=2, min_train_matches=16, val_block_matches=10, gap_days=7),
    )
    return records, tab_df, seq_ds, labels, split_cfg


def test_oof_fake_models_prove_fresh_instances_and_zero_leakage() -> None:
    """Fakes provam instancia fresca por dobra/trial e zero vazamento de val, calibracao P1 e 2026."""
    records, tab_df, _, labels, split_cfg = _synthetic_multi_season_universe()
    harness = WalkForwardHarness(split_cfg)
    part = harness.partition(records)

    warmup_ids = {r.match_id for r in part.warmup_matches}
    cal_p1_ids = {r.match_id for r in part.calibration_p1_matches}
    test_2026_ids = {r.match_id for r in part.final_test_matches}
    kickoffs = {r.match_id: r.kickoff_utc for r in records}

    seen_instance_ids: list[int] = []
    fit_calls: list[dict[str, Any]] = []
    instance_counter = 0

    class TrackingFakeModel(BaseMatchModel):
        def __init__(self, params: Mapping[str, Any]) -> None:
            nonlocal instance_counter
            instance_counter += 1
            self._instance_seq = instance_counter
            self._params = dict(params)
            self._fit_count = 0
            self._priors = np.array([0.4, 0.3, 0.3], dtype=np.float64)
            self._meta: ModelArtifactMetadata | None = None
            seen_instance_ids.append(self._instance_seq)

        @property
        def metadata(self) -> ModelArtifactMetadata:
            assert self._meta is not None
            return self._meta

        def fit(
            self,
            X: pd.DataFrame,
            y: Sequence[str | int] | np.ndarray,
            *,
            cutoff_utc: str | None = None,
            cutoff_hours: int = 24,
            model_version: str | None = None,
            schema_hash: str | None = None,
            auxiliary_xg_cutoff_utc: str | None = None,
            xg_model_version: str | None = None,
        ) -> TrackingFakeModel:
            # Cada instancia fresca so pode receber fit() uma unica vez!
            assert self._fit_count == 0
            self._fit_count += 1
            train_ids = set(X.index)
            assert train_ids.isdisjoint(cal_p1_ids)
            assert train_ids.isdisjoint(test_2026_ids)
            fit_calls.append({"instance_id": self._instance_seq, "train_ids": train_ids, "cutoff": cutoff_utc})
            alpha = float(self._params.get("alpha", 1.0))
            counts = np.array([sum(1 for v in y if v == c) for c in CANONICAL_CLASSES], dtype=np.float64) + alpha
            self._priors = counts / counts.sum()
            self._meta = ModelArtifactMetadata(
                model_name="fake",
                model_version=model_version or "fake_v1",
                classes=CANONICAL_CLASSES,
                feature_schema=tuple(X.columns),
                schema_hash=schema_hash or "h",
                cutoff_utc=cutoff_utc or utc_now_iso(),
                cutoff_hours=cutoff_hours,
                created_at=utc_now_iso(),
                hyperparameters=dict(self._params),
            )
            return self

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            return np.tile(self._priors, (len(X), 1))

        def save(self, artifact_dir: Path | str) -> Path:
            return Path(artifact_dir)

        @classmethod
        def load(cls, artifact_dir: Path | str) -> TrackingFakeModel:
            return cls({})

    def builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], cutoff_utc: datetime
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        for mid in train_ids:
            assert kickoffs[mid] <= cutoff_utc
        for mid in val_ids:
            assert kickoffs[mid] > cutoff_utc
        return (
            tab_df.loc[list(train_ids)],
            [labels[m] for m in train_ids],
            tab_df.loc[list(val_ids)],
            [labels[m] for m in val_ids],
        )

    auditor = FitCutoffAuditor.from_records(
        records, frozen_test_seasons=(2026,), global_forbidden_ids=cal_p1_ids
    )
    specs = (
        BaseModelOOFSpec(
            name="m_alpha",
            model_factory=TrackingFakeModel,
            fold_data_builder=builder,
            search_space=lambda t: {"alpha": t.suggest_float("alpha", 0.1, 3.0)},
            default_params={"alpha": 1.0},
            model_version="m_alpha_v1",
            feature_schema_hash="hash_a",
        ),
        BaseModelOOFSpec(
            name="m_beta",
            model_factory=TrackingFakeModel,
            fold_data_builder=builder,
            search_space=lambda t: {"alpha": t.suggest_float("alpha", 0.5, 5.0)},
            default_params={"alpha": 2.0},
            model_version="m_beta_v1",
            feature_schema_hash="hash_b",
        ),
    )

    bundle = generate_oof(
        records=records,
        labels_by_id=labels,
        harness=harness,
        model_specs=specs,
        budget=TuningBudget(n_trials=2, seed=42),
        xg_model_version="xg_xgb_v1_oof",
        fit_auditor=auditor,
    )

    # Todas as instancias foram unicas (frescas por dobra e por trial)
    assert len(seen_instance_ids) == len(set(seen_instance_ids)) == len(fit_calls)
    assert auditor.assert_clean().total_fits_audited > 0

    oof_ids = set(bundle.predictions["match_id"].tolist())
    assert oof_ids.isdisjoint(warmup_ids)
    assert oof_ids.isdisjoint(cal_p1_ids)
    assert oof_ids.isdisjoint(test_2026_ids)

    # Manifesto registra contagens e hashes exatos das exclusoes
    assert bundle.manifest.n_oof_rows == len(oof_ids)
    assert bundle.manifest.n_calibration_excluded == len(cal_p1_ids)
    assert bundle.manifest.n_final_test_excluded == len(test_2026_ids)
    assert bundle.manifest.n_warmup_excluded >= len(warmup_ids) + 36
    assert bundle.manifest.excluded_calibration_p1_ids_sha256 == hash_match_ids(cal_p1_ids)
    assert bundle.manifest.excluded_final_test_ids_sha256 == hash_match_ids(test_2026_ids)
    assert bundle.manifest.oof_match_ids_sha256 == hash_match_ids(oof_ids)


def test_oof_parquet_manifest_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    """Round-trip Parquet + JSON preserva probabilidades/hashes e detecta adulteracao."""
    records, tab_df, _, labels, split_cfg = _synthetic_multi_season_universe(
        include_warmup_2021=False, include_2026=True, seed=7
    )
    harness = WalkForwardHarness(split_cfg)

    def builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        return (
            tab_df.loc[list(train_ids)],
            [labels[m] for m in train_ids],
            tab_df.loc[list(val_ids)],
            [labels[m] for m in val_ids],
        )

    spec = BaseModelOOFSpec(
        name="xgboost",
        model_factory=lambda p: XGBoostMatchModel(hyperparameters={**p, "n_estimators": 10, "max_depth": 2}),
        fold_data_builder=builder,
        search_space=lambda t: {"learning_rate": t.suggest_float("learning_rate", 0.05, 0.2)},
        default_params={"learning_rate": 0.1},
        model_version="xgb_v1",
        feature_schema_hash="sha_tab",
    )

    bundle = generate_oof(
        records=records,
        labels_by_id=labels,
        harness=harness,
        model_specs=[spec],
        budget=TuningBudget(n_trials=1, seed=42),
        xg_model_version="xg_v1_oof",
    )

    out_dir = tmp_path / "oof_bundle"
    bundle.save(out_dir)
    assert (out_dir / "oof_predictions.parquet").exists()
    assert (out_dir / "oof_manifest.json").exists()
    assert not list(out_dir.glob("*.pkl"))

    loaded = OOFBundle.load(out_dir)
    assert loaded.manifest == bundle.manifest
    pd.testing.assert_frame_equal(loaded.predictions, bundle.predictions)

    # Adulterar hash no manifesto deve falhar no load()
    manifest_path = out_dir / "oof_manifest.json"
    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["oof_match_ids_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Integridade OOF violada"):
        OOFBundle.load(out_dir)


def test_oof_skips_infeasible_fold_missing_class_gracefully() -> None:
    """Dobra externa sem todas as 3 classes no treino e registrada em `skipped_folds` sem quebrar."""
    records, tab_df, _, labels, split_cfg = _synthetic_multi_season_universe(
        include_warmup_2021=False, include_2026=False, seed=13
    )
    harness = WalkForwardHarness(split_cfg)
    outer = harness.outer_folds(records, include_warmup_in_train=False)
    assert len(outer) >= 2

    # Remove classe 'D' de todo o treino da primeira dobra externa
    labels_mod = dict(labels)
    for mid in outer[0].train_match_ids:
        if labels_mod[mid] == "D":
            labels_mod[mid] = "H"

    def builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        return (
            tab_df.loc[list(train_ids)],
            [labels_mod[m] for m in train_ids],
            tab_df.loc[list(val_ids)],
            [labels_mod[m] for m in val_ids],
        )

    spec = BaseModelOOFSpec(
        name="xgboost",
        model_factory=lambda p: XGBoostMatchModel(hyperparameters={"n_estimators": 8, "max_depth": 2}),
        fold_data_builder=builder,
        search_space=lambda _t: {},
        default_params={},
        model_version="xgb_v1",
    )
    bundle = generate_oof(
        records=records,
        labels_by_id=labels_mod,
        harness=harness,
        model_specs=[spec],
        budget=TuningBudget(n_trials=1, seed=42),
    )
    assert any(sf["fold_id"] == outer[0].fold_id for sf in bundle.manifest.skipped_folds)
    assert bundle.manifest.n_oof_rows > 0


def test_oof_integration_smoke_with_real_xgboost_dnn_and_lstm() -> None:
    """Smoke test integrando XGBoost + DNN + LSTM reais em CPU no mesmo `generate_oof`."""
    records, tab_df, seq_ds, labels, split_cfg = _synthetic_multi_season_universe(
        include_warmup_2021=False, include_2026=True, seed=29
    )
    harness = WalkForwardHarness(split_cfg)

    def tab_builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        return (
            tab_df.loc[list(train_ids)],
            [labels[m] for m in train_ids],
            tab_df.loc[list(val_ids)],
            [labels[m] for m in val_ids],
        )

    def seq_builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[SequentialDataset, list[str], SequentialDataset, list[str]]:
        return (
            subset_sequential_dataset(seq_ds, train_ids),
            [labels[m] for m in train_ids],
            subset_sequential_dataset(seq_ds, val_ids),
            [labels[m] for m in val_ids],
        )

    specs = (
        BaseModelOOFSpec(
            name="xgboost",
            model_factory=lambda p: XGBoostMatchModel(hyperparameters={"n_estimators": 10, "max_depth": 2}),
            fold_data_builder=tab_builder,
            search_space=lambda _t: {},
            default_params={},
            model_version="xgb_v1",
        ),
        BaseModelOOFSpec(
            name="dnn",
            model_factory=lambda p: TabularDNNModel(
                hyperparameters={"n_layers": 2, "hidden_dim": 16, "max_epochs": 4, "patience": 2},
                device="cuda",
            ),
            fold_data_builder=tab_builder,
            search_space=lambda _t: {},
            default_params={},
            model_version="dnn_v1",
        ),
        BaseModelOOFSpec(
            name="lstm",
            model_factory=lambda p: SequenceLSTMModel(
                hyperparameters={"sequence_length": 4, "hidden_size": 16, "num_layers": 1, "max_epochs": 4, "patience": 2},
                device="cuda",
            ),
            fold_data_builder=seq_builder,
            search_space=lambda _t: {},
            default_params={},
            model_version="lstm_v1",
        ),
    )

    bundle = generate_oof(
        records=records,
        labels_by_id=labels,
        harness=harness,
        model_specs=specs,
        budget=TuningBudget(n_trials=1, seed=42),
    )

    validate_oof_dataframe(bundle.predictions, ("xgboost", "dnn", "lstm"))
    assert set(bundle.manifest.model_metrics.keys()) == {
        "xgboost",
        "dnn",
        "lstm",
        "train_frequency_baseline",
    }
    for m_name in ("xgboost", "dnn", "lstm"):
        cols = list(prob_columns_for_model(m_name))
        probs = bundle.predictions[cols].to_numpy(dtype=np.float64)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
