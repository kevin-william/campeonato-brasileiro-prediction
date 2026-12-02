"""Testes offline do XGBoostMatchModel, serializacao e tuning temporal aninhado (R12)."""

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
from typer.testing import CliRunner

from cbp.domain import (
    Competition,
    CompetitionStatus,
    CompetitionType,
    Match,
    MatchStatus,
    MatchVenueMode,
    Team,
)
from cbp.eval.leakage import FitCutoffAuditor
from cbp.eval.walk_forward import (
    CalibrationP1Config,
    InnerTuningConfig,
    TemporalMatchRecord,
    TemporalSplitConfig,
    WalkForwardHarness,
)
from cbp.models.base import CANONICAL_CLASSES, BaseMatchModel, ModelArtifactMetadata, utc_now_iso
from cbp.models.tuning import TuningBudget, app, run_nested_temporal_oof
from cbp.models.xgboost_model import XGBoostMatchModel, xgboost_search_space
from cbp.store import SQLiteDatabase, StoreRepository

UTC = timezone.utc


def _synthetic_match_dataset(
    *, include_2026: bool = True
) -> tuple[list[TemporalMatchRecord], pd.DataFrame, dict[str, str], TemporalSplitConfig]:
    """Cria dataset tabular sintetico deterministico (2022–2025 + opcional 2026)."""
    rng = np.random.default_rng(123)
    seasons = [2022, 2023, 2024, 2025] + ([2026] if include_2026 else [])

    records: list[TemporalMatchRecord] = []
    rows: list[dict[str, float]] = []
    idx: list[str] = []
    labels: dict[str, str] = {}

    for season in seasons:
        base_dt = datetime(season, 4, 10, 19, 0, tzinfo=UTC)
        # 20 datas espacadas de 8 dias, 2 jogos por data = 40 jogos/temporada
        for r_idx in range(20):
            ko = base_dt + timedelta(days=r_idx * 8)
            for p_idx in range(2):
                mid = f"m_{season}_{r_idx:02d}_{p_idx}"
                elo_diff = float(rng.normal(0.0, 120.0))
                xg_diff = float(rng.normal(0.0, 0.8))
                rest_diff = float(rng.integers(-3, 4))
                # Introduz NaN ocasional para exercitar imputacao no treino
                maybe_nan = float("nan") if (r_idx == 0 and p_idx == 0) else float(rng.normal(1.2, 0.4))

                logits = np.array([0.4 + 0.008 * elo_diff + 0.5 * xg_diff, -0.1, -0.3 - 0.008 * elo_diff - 0.5 * xg_diff])
                probs = np.exp(logits - logits.max())
                probs = probs / probs.sum()
                lbl = str(rng.choice(["H", "D", "A"], p=probs))

                records.append(TemporalMatchRecord(match_id=mid, season=season, kickoff_utc=ko))
                rows.append(
                    {
                        "elo_diff": elo_diff,
                        "xg_diff": xg_diff,
                        "rest_diff": rest_diff,
                        "home_w5_goals": maybe_nan,
                    }
                )
                idx.append(mid)
                labels[mid] = lbl

    df = pd.DataFrame(rows, index=pd.Index(idx, name="match_id"), dtype=np.float64)
    split_cfg = TemporalSplitConfig(
        schema_version="1.0.0",
        config_version="test_xgb_v1",
        auxiliary_xg_warmup_seasons=(),
        development_seasons=(2022, 2023, 2024, 2025),
        final_test_seasons=(2026,),
        gap_days=7,
        min_train_matches=40,
        outer_block_matches=24,
        outer_block_days=None,
        calibration_p1=CalibrationP1Config(season=2025, tail_fraction=0.25),
        inner_tuning=InnerTuningConfig(n_splits=2, min_train_matches=16, val_block_matches=10, gap_days=7),
    )
    return records, df, labels, split_cfg


def test_xgboost_model_proba_sums_to_one_and_roundtrip_preserves_predictions_and_schema(
    tmp_path: Path,
) -> None:
    """Probabilidades H/D/A somam 1; save/load sem pickle preserva predicoes e schema exatos."""
    _, df, labels, _ = _synthetic_match_dataset(include_2026=False)
    train_ids = list(df.index[:80])
    test_ids = list(df.index[80:110])

    X_train = df.loc[train_ids]
    y_train = [labels[m] for m in train_ids]
    X_test = df.loc[test_ids]

    model = XGBoostMatchModel(
        hyperparameters={"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1},
        model_version="xgb_test_v1",
    )
    model.fit(
        X_train,
        y_train,
        cutoff_utc="2024-06-01T00:00:00+00:00",
        cutoff_hours=24,
        xg_model_version="xg_oof_v1",
    )

    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 3)
    assert model.classes == CANONICAL_CLASSES
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    out_dir = tmp_path / "xgb_artifact"
    model.save(out_dir)
    assert (out_dir / "xgb_booster.ubj").exists()
    assert (out_dir / "model_manifest.json").exists()
    # Sem pickle
    assert not list(out_dir.glob("*.pkl")) and not list(out_dir.glob("*.pickle"))

    reloaded = XGBoostMatchModel.load(out_dir)
    probs_reloaded = reloaded.predict_proba(X_test)
    assert np.allclose(probs, probs_reloaded, atol=1e-7)
    assert reloaded.metadata.classes == CANONICAL_CLASSES
    assert reloaded.metadata.feature_schema == tuple(X_train.columns)
    assert reloaded.metadata.schema_hash == model.metadata.schema_hash
    assert reloaded.metadata.cutoff_utc == "2024-06-01T00:00:00+00:00"
    assert reloaded.metadata.xg_model_version == "xg_oof_v1"


def test_xgboost_rejects_missing_class_in_training() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}, index=["m1", "m2", "m3", "m4"])
    model = XGBoostMatchModel(hyperparameters={"n_estimators": 5})
    with pytest.raises(ValueError, match="3 classes"):
        model.fit(df, ["H", "H", "A", "A"])


def test_nested_tuning_fake_tracker_proves_zero_oof_calibration_and_2026_leakage() -> None:
    """Fake rastreia cada fit interno/externo e prova isolamento total de OOF, calibracao P1 e 2026."""
    records, df, labels, split_cfg = _synthetic_match_dataset(include_2026=True)
    harness = WalkForwardHarness(split_cfg)
    partition = harness.partition(records)

    cal_p1_ids = {r.match_id for r in partition.calibration_p1_matches}
    test_2026_ids = {r.match_id for r in partition.final_test_matches}
    assert len(cal_p1_ids) > 0
    assert len(test_2026_ids) > 0

    kickoffs = {r.match_id: r.kickoff_utc for r in records}
    auditor = FitCutoffAuditor.from_records(
        records,
        frozen_test_seasons=(2026,),
        global_forbidden_ids=cal_p1_ids,
    )

    tracked_calls: list[dict[str, Any]] = []

    class TrackingFakeModel(BaseMatchModel):
        def __init__(self, params: Mapping[str, Any]) -> None:
            self._params = dict(params)
            self._priors = np.array([0.4, 0.3, 0.3], dtype=np.float64)
            self._meta: ModelArtifactMetadata | None = None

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
            train_ids = set(X.index)
            tracked_calls.append(
                {
                    "train_ids": train_ids,
                    "cutoff_utc": cutoff_utc,
                    "params": dict(self._params),
                }
            )
            # Nunca pode ver calibracao P1 ou 2026!
            assert train_ids.isdisjoint(cal_p1_ids)
            assert train_ids.isdisjoint(test_2026_ids)

            alpha = float(self._params.get("alpha", 1.0))
            counts = np.array([sum(1 for v in y if v == c) for c in CANONICAL_CLASSES], dtype=np.float64) + alpha
            self._priors = counts / counts.sum()
            self._meta = ModelArtifactMetadata(
                model_name="fake",
                model_version="fake_v1",
                classes=CANONICAL_CLASSES,
                feature_schema=tuple(X.columns),
                schema_hash="fake_hash",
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
        train_ids: tuple[str, ...],
        val_ids: tuple[str, ...],
        cutoff_utc: datetime,
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        # Valida que todos os train_ids precedem estritamente cutoff_utc
        for mid in train_ids:
            assert kickoffs[mid] <= cutoff_utc
        for mid in val_ids:
            assert kickoffs[mid] > cutoff_utc
        return (
            df.loc[list(train_ids)],
            [labels[m] for m in train_ids],
            df.loc[list(val_ids)],
            [labels[m] for m in val_ids],
        )

    def generic_search_space(trial: optuna.Trial) -> dict[str, Any]:
        return {"alpha": trial.suggest_float("alpha", 0.1, 5.0)}

    res = run_nested_temporal_oof(
        records=records,
        harness=harness,
        fold_data_builder=builder,
        model_factory=TrackingFakeModel,
        search_space=generic_search_space,
        default_params={"alpha": 1.0},
        model_name="fake_generic",
        budget=TuningBudget(n_trials=3, seed=7),
        fit_auditor=auditor,
    )

    assert len(res.fold_results) >= 3
    assert len(tracked_calls) > len(res.fold_results)  # inner + outer fits executados
    assert set(res.oof_match_ids).isdisjoint(cal_p1_ids)
    assert set(res.oof_match_ids).isdisjoint(test_2026_ids)
    assert res.final_test_excluded == (2026,)

    # Auditoria formal de cutoff (nenhum fit violou cutoff nem viu 2026 ou calibracao P1)
    report = auditor.assert_clean()
    assert report.total_fits_audited == len(tracked_calls)


def test_real_xgboost_nested_oof_with_optuna_budget() -> None:
    """Executa XGBoostMatchModel real com Optuna no protocolo walk-forward aninhado."""
    records, df, labels, split_cfg = _synthetic_match_dataset(include_2026=True)
    harness = WalkForwardHarness(split_cfg)

    def builder(
        train_ids: tuple[str, ...],
        val_ids: tuple[str, ...],
        _cutoff: datetime,
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        return (
            df.loc[list(train_ids)],
            [labels[m] for m in train_ids],
            df.loc[list(val_ids)],
            [labels[m] for m in val_ids],
        )

    def fast_xgb_space(trial: optuna.Trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 10, 20, step=5),
            "max_depth": trial.suggest_int("max_depth", 2, 4),
            "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2),
        }

    res = run_nested_temporal_oof(
        records=records,
        harness=harness,
        fold_data_builder=builder,
        model_factory=lambda p: XGBoostMatchModel(hyperparameters=p),
        search_space=fast_xgb_space,
        default_params={"n_estimators": 15, "max_depth": 3},
        model_name="xgboost",
        budget=TuningBudget(n_trials=2, seed=42),
    )

    assert res.overall_metrics.n_samples == len(res.oof_match_ids)
    assert res.overall_metrics.log_loss > 0.0
    assert res.overall_baseline_metrics.log_loss > 0.0
    assert res.total_elapsed_seconds > 0.0
    assert all(f.tuning.n_trials_completed == 2 for f in res.fold_results)
    assert np.allclose(res.oof_probs.sum(axis=1), 1.0, atol=1e-6)


def test_cli_develop_runs_offline_blocks_2026_and_rejects_no_develop(tmp_path: Path) -> None:
    """CLI `--develop --trials 2` executa offline, bloqueia 2026 e rejeita `--no-develop`."""
    runner = CliRunner()
    bad_res = runner.invoke(app, ["--no-develop"])
    assert bad_res.exit_code != 0

    db_path = tmp_path / "tuning_cli.db"
    db = SQLiteDatabase(db_path, auto_initialize=True)
    repo = StoreRepository(db)

    rng = np.random.default_rng(99)
    for season in (2022, 2023, 2024, 2025, 2026):
        repo.upsert_competition(
            Competition(
                id=f"br_{season}",
                nome=f"Brasileirao {season}",
                temporada=season,
                tipo=CompetitionType.PONTOS_CORRIDOS,
                status=CompetitionStatus.ENCERRADO,
            )
        )
    teams = ["t1", "t2", "t3", "t4"]
    for tid in teams:
        repo.upsert_team(Team(id=tid, nome=f"Time {tid}"))

    for season in (2022, 2023, 2024, 2025, 2026):
        base_dt = datetime(season, 4, 10, 19, 0, tzinfo=UTC)
        for r_idx in range(18):
            ko = base_dt + timedelta(days=r_idx * 9)
            pairs = [(teams[0], teams[1]), (teams[2], teams[3])] if r_idx % 2 == 0 else [
                (teams[1], teams[2]),
                (teams[3], teams[0]),
            ]
            for p_idx, (h, a) in enumerate(pairs):
                pm = int(rng.integers(0, 4))
                pv = int(rng.integers(0, 4))
                repo.upsert_match(
                    Match(
                        id=f"m_{season}_{r_idx:02d}_{p_idx}",
                        competition_id=f"br_{season}",
                        season=season,
                        rodada=r_idx + 1,
                        data_hora=ko,
                        mandante_id=h,
                        visitante_id=a,
                        placar_m=pm,
                        placar_v=pv,
                        status=MatchStatus.FINALIZADO,
                        mando=MatchVenueMode.MANDANTE_NORMAL,
                        fetched_at=ko + timedelta(hours=3),
                    )
                )

    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "config_version": "cli_test_v1",
                "periods": {
                    "auxiliary_xg_warmup_seasons": [],
                    "development_seasons": [2022, 2023, 2024, 2025],
                    "calibration_p1": {
                        "season": 2025,
                        "tail_fraction": 0.25,
                        "never_split_equal_kickoff": True,
                        "reserved_from_oof_and_tuning": True,
                    },
                    "final_test_seasons": [2026],
                    "final_test_frozen": True,
                },
                "walk_forward": {
                    "mode": "expanding_window",
                    "gap_days": 7,
                    "min_train_matches": 40,
                    "outer_block_matches": 30,
                    "outer_block_days": None,
                    "inner_tuning": {
                        "n_splits": 2,
                        "gap_days": 7,
                        "min_train_matches": 18,
                        "val_block_matches": 10,
                    },
                },
                "forecast_horizon": {
                    "default_cutoff_hours_before_kickoff": 24,
                    "market_closing_is_retrospective_benchmark": True,
                },
            }
        ),
        encoding="utf-8",
    )

    model_dir = tmp_path / "saved_xgb"
    ok_res = runner.invoke(
        app,
        [
            "--develop",
            "--trials",
            "1",
            "--db-path",
            str(db_path),
            "--splits-config",
            str(splits_file),
            "--save-model-dir",
            str(model_dir),
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    payload = json.loads(ok_res.output)
    assert payload["model_name"] == "xgboost"
    assert payload["final_test_excluded"] == [2026]
    assert payload["n_oof_matches"] > 0
    assert payload["overall_metrics"]["log_loss"] > 0.0
    assert (model_dir / "xgb_booster.ubj").exists()
    assert (model_dir / "model_manifest.json").exists()
    loaded = XGBoostMatchModel.load(model_dir)
    assert loaded.metadata.classes == CANONICAL_CLASSES
