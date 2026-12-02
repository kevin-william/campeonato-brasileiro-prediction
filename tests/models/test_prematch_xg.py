"""Testes da Tarefa 18 — P3: xG pre-jogo (R18)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from cbp.domain import (
    BodyKind,
    Competition,
    CompetitionStatus,
    CompetitionType,
    Match,
    MatchStatus,
    MatchVenueMode,
    Shot,
    ShotResult,
    ShotZone,
    Team,
    ValidityStatus,
)
from cbp.eval.walk_forward import (
    CalibrationP1Config,
    InnerTuningConfig,
    TemporalSplitConfig,
)
from cbp.features.elo import AvailabilityPolicy, EloMatchInput
from cbp.features.rolling import TeamMatchObservation
from cbp.features.store import FeatureStore, FeatureStoreConfig
from cbp.features.tabular import TargetMatchSpec
from cbp.models.prematch_xg import (
    PreMatchXGRegressor,
    PreMatchXGSchemaError,
    PreMatchXGTarget,
    TrainHistoricalXGBaseline,
    build_p3_bundle_metadata,
    compute_chance_creation_diagnostics,
    compute_conversion_diagnostics,
    evaluate_prematch_xg,
    load_prematch_xg_bundle,
    predict_with_p3_bundle,
    save_prematch_xg_bundle,
)
from cbp.models.train_prematch_xg import (
    FinalTestLeakageError,
    PreMatchXGFeasibilityConfig,
    PreMatchXGFeasibilityError,
    app as train_p3_cli_app,
    load_oof_xg_targets_from_repository,
    run_prematch_xg_walk_forward,
    train_frozen_prematch_xg_bundle,
)
from cbp.store import (
    ParserVersionRecord,
    SQLiteDatabase,
    StoreRepository,
    XGModelVersionRecord,
    XGPredictionRecord,
)


def _utc(year: int, month: int, day: int, hour: int = 19) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def _make_small_split_config(
    *,
    min_train_matches: int = 12,
    outer_block_matches: int = 6,
    inner_min_train: int = 6,
    inner_val_block: int = 3,
    gap_days: int = 7,
) -> TemporalSplitConfig:
    return TemporalSplitConfig(
        schema_version="1.0.0",
        config_version="test-p3-v1",
        auxiliary_xg_warmup_seasons=(2018,),
        development_seasons=(2022, 2023, 2024, 2025),
        calibration_p1=CalibrationP1Config(season=2025, tail_fraction=0.2),
        final_test_seasons=(2026,),
        final_test_frozen=True,
        gap_days=gap_days,
        min_train_matches=min_train_matches,
        outer_block_matches=outer_block_matches,
        outer_block_days=None,
        inner_tuning=InnerTuningConfig(
            n_splits=2,
            gap_days=gap_days,
            min_train_matches=inner_min_train,
            val_block_matches=inner_val_block,
        ),
        default_cutoff_hours_before_kickoff=24,
    )


def _build_synthetic_dev_dataset(
    n_matches: int = 36,
    *,
    xg_model_version: str = "xg_v1_oof",
    missing_oof_indices: set[int] | None = None,
) -> tuple[FeatureStore, list[TargetMatchSpec], list[PreMatchXGTarget]]:
    """Constroi historico deterministico (2024-2025) com FeatureStore e alvos OOF."""
    missing = missing_oof_indices or set()
    teams = ["t_alpha", "t_beta", "t_gamma", "t_delta", "t_epsilon", "t_zeta"]
    strength = {
        "t_alpha": 1.85,
        "t_beta": 1.55,
        "t_gamma": 1.30,
        "t_delta": 1.10,
        "t_epsilon": 0.90,
        "t_zeta": 0.70,
    }
    policy = AvailabilityPolicy(cutoff_hours=24)
    base_dt = _utc(2024, 4, 1, 19)

    history_matches: list[EloMatchInput] = []
    observations: list[TeamMatchObservation] = []
    specs: list[TargetMatchSpec] = []
    targets: list[PreMatchXGTarget] = []

    for i in range(n_matches):
        mid = f"m_{i:03d}"
        ko = base_dt + timedelta(days=i * 7)
        season = 2024 if i < n_matches // 2 else 2025
        h_id = teams[i % len(teams)]
        a_id = teams[(i + 1 + (i // len(teams))) % len(teams)]
        if a_id == h_id:
            a_id = teams[(i + 2) % len(teams)]

        # xG realizado deterministico ligado a forca dos times + mando
        xg_h = round(max(0.15, strength[h_id] * 0.95 - 0.12 * strength[a_id] + 0.25), 3)
        xg_a = round(max(0.10, strength[a_id] * 0.80 - 0.10 * strength[h_id] + 0.10), 3)
        gf_h = int(round(xg_h + (0.4 if i % 3 == 0 else -0.2)))
        gf_a = int(round(xg_a + (0.3 if i % 4 == 0 else -0.1)))
        gf_h = max(0, gf_h)
        gf_a = max(0, gf_a)

        history_matches.append(
            EloMatchInput(
                match_id=mid,
                season=season,
                kickoff_utc=ko,
                mandante_id=h_id,
                visitante_id=a_id,
                placar_m=gf_h,
                placar_v=gf_a,
                status=MatchStatus.FINALIZADO,
            )
        )
        avail_at, avail_mode = policy.resolve_match_available_at(ko, observed_at=None)
        pts_h = 3.0 if gf_h > gf_a else (1.0 if gf_h == gf_a else 0.0)
        pts_a = 3.0 if gf_a > gf_h else (1.0 if gf_a == gf_h else 0.0)

        observations.append(
            TeamMatchObservation(
                match_id=mid,
                season=season,
                kickoff_utc=ko,
                available_at=avail_at,
                availability_mode=avail_mode,
                team_id=h_id,
                opponent_id=a_id,
                is_home=True,
                goals_for=float(gf_h),
                goals_against=float(gf_a),
                points=pts_h,
                stats={
                    "shots_total": float(8 + int(round(xg_h * 5))),
                    "shots_on_target": float(3 + int(round(xg_h * 2))),
                    "xg_for": xg_h,
                    "xg_against": xg_a,
                    "possession_pct": 52.0 + (strength[h_id] - strength[a_id]) * 5.0,
                },
                xg_model_version=xg_model_version,
            )
        )
        observations.append(
            TeamMatchObservation(
                match_id=mid,
                season=season,
                kickoff_utc=ko,
                available_at=avail_at,
                availability_mode=avail_mode,
                team_id=a_id,
                opponent_id=h_id,
                is_home=False,
                goals_for=float(gf_a),
                goals_against=float(gf_h),
                points=pts_a,
                stats={
                    "shots_total": float(6 + int(round(xg_a * 5))),
                    "shots_on_target": float(2 + int(round(xg_a * 2))),
                    "xg_for": xg_a,
                    "xg_against": xg_h,
                    "possession_pct": 48.0 - (strength[h_id] - strength[a_id]) * 5.0,
                },
                xg_model_version=xg_model_version,
            )
        )

        spec = TargetMatchSpec(
            match_id=mid,
            season=season,
            kickoff_utc=ko,
            mandante_id=h_id,
            visitante_id=a_id,
            rodada=(i % 19) + 1,
        )
        specs.append(spec)

        if i not in missing:
            n_shots_h = 0 if i % 11 == 0 else max(1, int(round(xg_h * 6)))
            n_shots_a = max(1, int(round(xg_a * 6)))
            targets.append(
                PreMatchXGTarget(
                    match_id=mid,
                    season=season,
                    kickoff_utc=ko,
                    mandante_id=h_id,
                    visitante_id=a_id,
                    xg_home_realized=0.0 if n_shots_h == 0 else xg_h,
                    xg_away_realized=xg_a,
                    xg_model_version=xg_model_version,
                    xg_cutoff=(ko - timedelta(days=7)).isoformat(),
                    is_oof=True,
                    fold_id=f"xg_outer_{(i // 10) + 1:02d}",
                    n_valid_shots_home=n_shots_h,
                    n_valid_shots_away=n_shots_a,
                    goals_home=gf_h,
                    goals_away=gf_a,
                    rodada=(i % 19) + 1,
                )
            )

    fs = FeatureStore(
        history_matches=history_matches,
        observations=observations,
        config=FeatureStoreConfig(
            windows=(5, 10),
            xg_model_version=xg_model_version,
            xg_is_oof=True,
            availability_policy=policy,
        ),
    )
    return fs, specs, targets


# ---------------------------------------------------------------------------
# 1. Jogo futuro sem chutes/resultado + invariancia a mutacao do proprio jogo
# ---------------------------------------------------------------------------


def test_future_unplayed_match_produces_two_non_negative_xg_and_is_invariant_to_own_shots() -> None:
    fs, specs, targets = _build_synthetic_dev_dataset(n_matches=28)
    X_dev, meta = fs.build_tabular(specs)
    yh = np.asarray([t.xg_home_realized for t in targets], dtype=np.float64)
    ya = np.asarray([t.xg_away_realized for t in targets], dtype=np.float64)

    model = PreMatchXGRegressor(xgb_params={"n_estimators": 25, "max_depth": 3})
    model.fit(X_dev, yh, ya)

    # Partida futura em 2026 sem chutes, sem escalacao oficial e sem placar/resultado
    future_spec = TargetMatchSpec(
        match_id="m_future_2026_001",
        season=2026,
        kickoff_utc=_utc(2026, 4, 15, 20),
        mandante_id="t_alpha",
        visitante_id="t_zeta",
        rodada=1,
    )
    preds = model.predict_for_matches(
        fs,
        [future_spec],
        model_version="p3_test",
        expected_schema_hash=meta.schema_hash,
        expected_cutoff_hours=24,
        xg_target_model_version="xg_v1_oof",
    )
    assert len(preds) == 1
    p = preds[0]
    assert p.match_id == "m_future_2026_001"
    assert np.isfinite(p.xg_home_pred) and p.xg_home_pred >= 0.0
    assert np.isfinite(p.xg_away_pred) and p.xg_away_pred >= 0.0

    # Agora injetamos chutes, xG realizado e placar extremo NO PROPRIO jogo alvo
    # (como se o jogo tivesse acontecido depois do cutoff) -> predicao P3 DEVE ser identica!
    ko_future = future_spec.kickoff_utc
    policy = fs.config.availability_policy
    avail_after, avail_mode = policy.resolve_match_available_at(ko_future, observed_at=None)
    mutated_history = list(fs._history_matches) + [
        EloMatchInput(
            match_id=future_spec.match_id,
            season=2026,
            kickoff_utc=ko_future,
            mandante_id=future_spec.mandante_id,
            visitante_id=future_spec.visitante_id,
            placar_m=7,
            placar_v=0,
            status=MatchStatus.FINALIZADO,
        )
    ]
    mutated_obs = list(fs._observations) + [
        TeamMatchObservation(
            match_id=future_spec.match_id,
            season=2026,
            kickoff_utc=ko_future,
            available_at=avail_after,
            availability_mode=avail_mode,
            team_id=future_spec.mandante_id,
            opponent_id=future_spec.visitante_id,
            is_home=True,
            goals_for=7.0,
            goals_against=0.0,
            points=3.0,
            stats={"shots_total": 35.0, "shots_on_target": 18.0, "xg_for": 5.8, "xg_against": 0.1},
        ),
        TeamMatchObservation(
            match_id=future_spec.match_id,
            season=2026,
            kickoff_utc=ko_future,
            available_at=avail_after,
            availability_mode=avail_mode,
            team_id=future_spec.visitante_id,
            opponent_id=future_spec.mandante_id,
            is_home=False,
            goals_for=0.0,
            goals_against=7.0,
            points=0.0,
            stats={"shots_total": 1.0, "shots_on_target": 0.0, "xg_for": 0.1, "xg_against": 5.8},
        ),
    ]
    fs_mutated = FeatureStore(
        history_matches=mutated_history,
        observations=mutated_obs,
        config=fs.config,
    )
    preds_mutated = model.predict_for_matches(
        fs_mutated,
        [future_spec],
        model_version="p3_test",
        expected_schema_hash=meta.schema_hash,
        expected_cutoff_hours=24,
        xg_target_model_version="xg_v1_oof",
    )
    assert preds_mutated[0].xg_home_pred == pytest.approx(p.xg_home_pred, abs=1e-12)
    assert preds_mutated[0].xg_away_pred == pytest.approx(p.xg_away_pred, abs=1e-12)


def test_forbidden_post_match_columns_are_rejected() -> None:
    df = pd.DataFrame(
        {"home_elo": [1500.0, 1520.0], "xg_home_realized": [1.2, 1.5]},
        index=["m1", "m2"],
    )
    reg = PreMatchXGRegressor()
    with pytest.raises(PreMatchXGSchemaError, match="xg_home_realized"):
        reg.fit(df, [1.2, 1.5], [0.8, 0.9])

    df_closing = pd.DataFrame(
        {"home_elo": [1500.0, 1520.0], "closing_prob_h": [0.5, 0.6]},
        index=["m1", "m2"],
    )
    with pytest.raises(PreMatchXGSchemaError, match="closing_prob_h"):
        reg.fit(df_closing, [1.2, 1.5], [0.8, 0.9])


# ---------------------------------------------------------------------------
# 2. Fake temporal comprova passado, tuning interno, exclusao de alvos ausentes
# ---------------------------------------------------------------------------


def test_fake_proves_supervised_targets_and_inner_tuning_respect_past_and_missing_targets_excluded() -> None:
    missing_indices = {2, 15, 29}
    fs, specs, targets = _build_synthetic_dev_dataset(
        n_matches=36, missing_oof_indices=missing_indices
    )
    kickoff_by_id = {s.match_id: s.kickoff_utc for s in specs}
    split_cfg = _make_small_split_config(
        min_train_matches=14,
        outer_block_matches=6,
        inner_min_train=6,
        inner_val_block=3,
        gap_days=7,
    )

    fit_audit_log: list[dict[str, Any]] = []

    class SpyBiasEstimator:
        """Fake deterministico que registra IDs de fit/predict e aplica vies controlado."""

        def __init__(self, params: dict[str, Any]) -> None:
            self.bias = float(params["bias"])
            self.mean_h = 0.0
            self.mean_a = 0.0
            self.train_ids: tuple[str, ...] = ()

        def fit(
            self,
            X_train: pd.DataFrame,
            y_home: np.ndarray,
            y_away: np.ndarray,
        ) -> SpyBiasEstimator:
            self.train_ids = tuple(str(i) for i in X_train.index)
            self.mean_h = float(np.mean(y_home))
            self.mean_a = float(np.mean(y_away))
            return self

        def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            val_ids = tuple(str(i) for i in X.index)
            fit_audit_log.append(
                {
                    "bias": self.bias,
                    "train_ids": self.train_ids,
                    "val_ids": val_ids,
                    "max_train_ko": max(kickoff_by_id[m] for m in self.train_ids),
                    "min_val_ko": min(kickoff_by_id[m] for m in val_ids),
                }
            )
            n = len(X)
            return (
                np.full(n, max(0.0, self.mean_h + self.bias), dtype=np.float64),
                np.full(n, max(0.0, self.mean_a + self.bias), dtype=np.float64),
            )

    # Candidato 1 (bias=0.0) deve vencer candidato 0 (bias=2.5) no tuning interno
    candidate_grid = ({"bias": 2.5}, {"bias": 0.0})

    result = run_prematch_xg_walk_forward(
        feature_store=fs,
        dev_match_specs=specs,
        oof_targets=targets,
        xg_target_model_version="xg_v1_oof",
        split_config=split_cfg,
        candidate_grid=candidate_grid,
        estimator_factory=lambda p: SpyBiasEstimator(dict(p)),
    )

    # Exclusao explicita e contagem de partidas sem alvo OOF
    cov = result.coverage_report
    assert cov.n_total_dev_matches == 36
    assert cov.n_valid_oof_targets == 33
    assert cov.n_excluded_missing_oof == 3
    assert set(cov.excluded_missing_oof_match_ids) == {"m_002", "m_015", "m_029"}
    assert cov.coverage_rate == pytest.approx(33 / 36)

    # Nenhuma partida excluida entrou em treino ou validacao
    excluded_set = set(cov.excluded_missing_oof_match_ids)
    assert len(fit_audit_log) > 0
    for entry in fit_audit_log:
        assert not (set(entry["train_ids"]) & excluded_set)
        assert not (set(entry["val_ids"]) & excluded_set)
        assert not (set(entry["train_ids"]) & set(entry["val_ids"]))
        # Todo treino (interno ou externo) respeitou estritamente o passado com gap >= 7 dias
        assert entry["min_val_ko"] - entry["max_train_ko"] >= timedelta(days=7)

    # Tuning interno selecionou o melhor candidato (bias=0.0) em todas as dobras
    assert len(result.fold_reports) >= 2
    for fold_rep in result.fold_reports:
        assert fold_rep.tuning_mode == "inner_walk_forward"
        assert fold_rep.n_inner_folds >= 1
        assert fold_rep.selected_candidate_index == 1
        assert fold_rep.selected_params == {"bias": 0.0}

    # Metricas estratificadas por cobertura do alvo e por temporada presentes
    assert "both_sides_with_shots" in (result.overall_metrics.by_coverage_stratum or {})
    assert result.overall_metrics.baseline_home is not None
    assert result.overall_metrics.baseline_away is not None


def test_non_oof_target_rejected_and_2026_blocked_and_feasibility_gate_blocks() -> None:
    # 1. Alvo in-sample (is_oof=False) e bloqueado na raiz
    with pytest.raises(ValueError, match="is_oof=True"):
        PreMatchXGTarget(
            match_id="m_insample",
            season=2025,
            kickoff_utc=_utc(2025, 5, 1),
            mandante_id="t_alpha",
            visitante_id="t_beta",
            xg_home_realized=1.4,
            xg_away_realized=0.9,
            xg_model_version="xg_v1",
            xg_cutoff=_utc(2025, 4, 24).isoformat(),
            is_oof=False,
            fold_id="",
        )

    # 2. 2026 bloqueado em modo de desenvolvimento
    fs, specs, targets = _build_synthetic_dev_dataset(n_matches=24)
    split_cfg = _make_small_split_config()
    spec_2026 = TargetMatchSpec(
        match_id="m_2026_leak",
        season=2026,
        kickoff_utc=_utc(2026, 4, 20),
        mandante_id="t_alpha",
        visitante_id="t_beta",
    )
    with pytest.raises(FinalTestLeakageError, match="2026"):
        run_prematch_xg_walk_forward(
            feature_store=fs,
            dev_match_specs=[*specs, spec_2026],
            oof_targets=targets,
            xg_target_model_version="xg_v1_oof",
            split_config=split_cfg,
        )

    # 3. Portao de viabilidade: sem alvos OOF -> bloqueia treino P3
    with pytest.raises(PreMatchXGFeasibilityError, match="in-sample"):
        run_prematch_xg_walk_forward(
            feature_store=fs,
            dev_match_specs=specs,
            oof_targets=[],
            xg_target_model_version="xg_v1_oof",
            split_config=split_cfg,
        )

    # 4. Portao de viabilidade: sem splits viaveis -> bloqueia treino P3
    impossible_cfg = _make_small_split_config(min_train_matches=500, outer_block_matches=50)
    with pytest.raises(PreMatchXGFeasibilityError, match="Splits walk-forward viaveis"):
        run_prematch_xg_walk_forward(
            feature_store=fs,
            dev_match_specs=specs,
            oof_targets=targets,
            xg_target_model_version="xg_v1_oof",
            split_config=impossible_cfg,
        )


# ---------------------------------------------------------------------------
# 3. Round-trip do bundle (sem pickle) + baseline estritamente de treino
# ---------------------------------------------------------------------------


def test_bundle_round_trip_preserves_predictions_and_schema_without_pickle(
    tmp_path: Path,
) -> None:
    fs, specs, targets = _build_synthetic_dev_dataset(n_matches=28)
    X_dev, feat_meta = fs.build_tabular(specs)
    yh = np.asarray([t.xg_home_realized for t in targets], dtype=np.float64)
    ya = np.asarray([t.xg_away_realized for t in targets], dtype=np.float64)

    model = PreMatchXGRegressor(xgb_params={"n_estimators": 30, "max_depth": 3})
    model.fit(X_dev, yh, ya)

    bundle_meta = build_p3_bundle_metadata(
        model_version="p3_roundtrip_v1",
        feature_meta=feat_meta,
        xg_target_model_version="xg_v1_oof",
        training_cutoff_utc=max(t.kickoff_utc for t in targets),
        dev_seasons=[2024, 2025],
        n_train_matches=len(targets),
        n_excluded_no_target=0,
        target_coverage_rate=1.0,
        split_config_version="test-p3-v1",
        selected_hyperparams=model.xgb_params,
        frozen=True,
    )
    bundle_dir = tmp_path / "p3_bundle"
    save_prematch_xg_bundle(bundle_dir, model, bundle_meta)

    # Sem pickle: apenas .ubj e .json
    files = {p.name for p in bundle_dir.iterdir()}
    assert files == {
        "home_booster.ubj",
        "away_booster.ubj",
        "preprocessor_state.json",
        "model_state.json",
        "bundle_manifest.json",
    }
    assert not any(p.suffix in {".pkl", ".pickle", ".joblib"} for p in bundle_dir.iterdir())

    loaded_model, loaded_meta = load_prematch_xg_bundle(bundle_dir)
    with pytest.raises(RuntimeError, match="congelado"):
        model.fit(X_dev, yh, ya)
    with pytest.raises(RuntimeError, match="congelado"):
        loaded_model.fit(X_dev, yh, ya)
    assert loaded_meta.frozen is True
    assert loaded_meta.cutoff_hours == 24
    assert loaded_meta.feature_schema_hash == feat_meta.schema_hash
    assert loaded_meta.xg_target_model_version == "xg_v1_oof"
    assert loaded_meta.xg_target_is_oof_only is True

    future_specs = [
        TargetMatchSpec(
            match_id="m_fut_1",
            season=2026,
            kickoff_utc=_utc(2026, 4, 18),
            mandante_id="t_alpha",
            visitante_id="t_delta",
        ),
        TargetMatchSpec(
            match_id="m_fut_2",
            season=2026,
            kickoff_utc=_utc(2026, 4, 25),
            mandante_id="t_zeta",
            visitante_id="t_beta",
        ),
    ]
    preds_orig = predict_with_p3_bundle((model, bundle_meta), fs, future_specs)
    preds_loaded = predict_with_p3_bundle(bundle_dir, fs, future_specs)
    assert len(preds_orig) == len(preds_loaded) == 2
    for po, pl in zip(preds_orig, preds_loaded, strict=True):
        assert po.match_id == pl.match_id
        assert pl.xg_home_pred == pytest.approx(po.xg_home_pred, abs=1e-7)
        assert pl.xg_away_pred == pytest.approx(po.xg_away_pred, abs=1e-7)

    # Drift de schema ou cutoff deve ser rejeitado explicitamente
    fs_wrong_cutoff = FeatureStore(
        history_matches=fs._history_matches,
        observations=fs._observations,
        config=FeatureStoreConfig(
            windows=(5, 10),
            xg_model_version="xg_v1_oof",
            xg_is_oof=True,
            availability_policy=AvailabilityPolicy(cutoff_hours=12),
        ),
    )
    with pytest.raises(PreMatchXGSchemaError, match="Cutoff"):
        predict_with_p3_bundle(bundle_dir, fs_wrong_cutoff, future_specs)


def test_train_only_baseline_uses_only_train_and_metrics_are_exact() -> None:
    baseline = TrainHistoricalXGBaseline(prior_strength=0.0)
    baseline.fit(
        home_team_ids=["A", "A", "B"],
        away_team_ids=["B", "C", "A"],
        y_home=[2.0, 1.0, 0.5],
        y_away=[0.8, 0.4, 1.2],
        match_ids=["tr_1", "tr_2", "tr_3"],
    )
    assert baseline.fit_match_ids == frozenset({"tr_1", "tr_2", "tr_3"})
    assert baseline.league_home_mean == pytest.approx((2.0 + 1.0 + 0.5) / 3.0)
    assert baseline.league_away_mean == pytest.approx((0.8 + 0.4 + 1.2) / 3.0)

    # Time "D" nao visto no treino cai na media da liga do treino
    bh, ba = baseline.predict(["A", "D"], ["B", "D"])
    assert bh[0] == pytest.approx(1.5)
    assert bh[1] == pytest.approx(baseline.league_home_mean)
    assert ba[0] == pytest.approx(0.8)
    assert ba[1] == pytest.approx(baseline.league_away_mean)

    # Avaliacao exata de MAE/RMSE por lado + estratificacao por cobertura
    metrics = evaluate_prematch_xg(
        y_home_true=[1.0, 2.0],
        y_away_true=[0.5, 1.5],
        y_home_pred=[1.2, 1.6],
        y_away_pred=[0.5, 1.1],
        baseline_home_pred=[1.5, 1.5],
        baseline_away_pred=[1.0, 1.0],
        coverage_strata=["both_sides_with_shots", "single_side_with_shots"],
    )
    assert metrics.home.mae == pytest.approx((0.2 + 0.4) / 2.0)
    assert metrics.home.rmse == pytest.approx(np.sqrt((0.04 + 0.16) / 2.0))
    assert metrics.away.mae == pytest.approx((0.0 + 0.4) / 2.0)
    assert metrics.baseline_home is not None
    assert metrics.baseline_home.mae == pytest.approx(0.5)
    assert metrics.by_coverage_stratum is not None
    assert set(metrics.by_coverage_stratum.keys()) == {
        "both_sides_with_shots",
        "single_side_with_shots",
    }


# ---------------------------------------------------------------------------
# 4. Diagnosticos separados: criacao de chances vs conversao (R18)
# ---------------------------------------------------------------------------


def test_chance_creation_and_conversion_diagnostics_are_separate_and_exact() -> None:
    creation = compute_chance_creation_diagnostics(
        match_ids=["m1", "m2"],
        xg_home_pred=[1.6, 1.0],
        xg_away_pred=[0.8, 1.2],
        xg_home_realized=[1.2, 1.5],
        xg_away_realized=[1.0, 0.9],
    )
    conversion = compute_conversion_diagnostics(
        match_ids=["m1", "m2"],
        goals_home=[2, 1],
        goals_away=[0, 2],
        xg_home_realized=[1.2, 1.5],
        xg_away_realized=[1.0, 0.9],
    )

    assert creation.diagnostic_type == "chance_creation"
    assert creation.formula == "xg_pred - xg_realized"
    assert creation.rows[0].creation_deviation_home == pytest.approx(0.4)
    assert creation.rows[1].creation_deviation_home == pytest.approx(-0.5)
    assert creation.mean_deviation_home == pytest.approx(-0.05)
    assert "causalidade" in creation.note.lower()

    assert conversion.diagnostic_type == "conversion"
    assert conversion.formula == "goals - xg_realized"
    assert conversion.rows[0].conversion_gap_home == pytest.approx(0.8)
    assert conversion.rows[0].conversion_gap_away == pytest.approx(-1.0)
    assert conversion.rows[1].conversion_gap_home == pytest.approx(-0.5)
    assert conversion.rows[1].conversion_gap_away == pytest.approx(1.1)
    assert "causalidade" in conversion.note.lower()
    assert creation.diagnostic_type != conversion.diagnostic_type


# ---------------------------------------------------------------------------
# 5. Integracao SQLite + exclusao de in-sample/quarentena + CLI
# ---------------------------------------------------------------------------


def _populate_sqlite_for_p3(db_path: Path, *, xg_model_version: str = "xg_aux_v1") -> StoreRepository:
    db = SQLiteDatabase(db_path)
    db.initialize_schema()
    repo = StoreRepository(db)
    fetched = _utc(2025, 12, 1, 12)

    repo.upsert_competition(
        Competition(
            id="bra1_2024",
            nome="Brasileirao 2024",
            temporada=2024,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=CompetitionStatus.ENCERRADO,
        )
    )
    repo.upsert_competition(
        Competition(
            id="bra1_2025",
            nome="Brasileirao 2025",
            temporada=2025,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=CompetitionStatus.ENCERRADO,
        )
    )
    repo.upsert_competition(
        Competition(
            id="bra1_2026",
            nome="Brasileirao 2026",
            temporada=2026,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=CompetitionStatus.AGENDADO,
        )
    )

    teams = ["t1", "t2", "t3", "t4"]
    for idx, tid in enumerate(teams):
        repo.upsert_team(
            Team(id=tid, nome=f"Time {idx}", nome_popular=f"T{idx}", sigla=f"T{idx}A")
        )

    repo.register_parser_version(
        ParserVersionRecord(
            version="parser_v1",
            created_at=fetched,
        )
    )
    repo.register_xg_model_version(
        XGModelVersionRecord(
            model_version=xg_model_version,
            calibration_method="isotonic",
            training_cutoff=_utc(2025, 11, 1).isoformat(),
            created_at=fetched,
        )
    )

    base_dt = _utc(2024, 4, 1, 19)
    for i in range(28):
        mid = f"db_m_{i:03d}"
        season = 2024 if i < 14 else 2025
        comp_id = f"bra1_{season}"
        ko = base_dt + timedelta(days=i * 7)
        h_id = teams[i % 4]
        a_id = teams[(i + 1) % 4]

        repo.upsert_match(
            Match(
                id=mid,
                competition_id=comp_id,
                season=season,
                rodada=(i % 14) + 1,
                data_hora=ko,
                mandante_id=h_id,
                visitante_id=a_id,
                placar_m=2 if i % 2 == 0 else 1,
                placar_v=1 if i % 3 == 0 else 0,
                status=MatchStatus.FINALIZADO,
                mando=MatchVenueMode.MANDANTE_NORMAL,
                fetched_at=fetched,
            )
        )

        # Partida 26: quarentenada no parser; partida 27: apenas in-sample (is_oof=False)
        status = "quarantined" if i == 26 else "ok"
        shot_h = Shot(
            shot_id=f"sh_{mid}_h",
            match_id=mid,
            source_event_id=f"ev_{mid}_h",
            source="espn",
            ordem=1,
            player_id=None,
            team_id=h_id,
            minuto=25,
            result=ShotResult.GOAL,
            zone=ShotZone.CENTRE_OF_BOX,
            body_kind=BodyKind.RIGHT_FOOT,
            validade=ValidityStatus.VALID,
            fetched_at=fetched,
        )
        shot_a = Shot(
            shot_id=f"sh_{mid}_a",
            match_id=mid,
            source_event_id=f"ev_{mid}_a",
            source="espn",
            ordem=2,
            player_id=None,
            team_id=a_id,
            minuto=60,
            result=ShotResult.SAVED,
            zone=ShotZone.OUTSIDE_BOX,
            body_kind=BodyKind.LEFT_FOOT,
            validade=ValidityStatus.VALID,
            fetched_at=fetched,
        )
        repo.reprocess_match_parser(
            match_id=mid,
            source="espn",
            parser_version="parser_v1",
            shots=[shot_h, shot_a],
            status=status,
            processed_at=fetched,
        )

        # Partida 27 so tem previsao is_oof=False (in-sample) -> DEVE ser excluida!
        is_oof = i != 27
        fold_id = f"outer_{(i // 8) + 1:02d}" if is_oof else ""
        for pred_rec in (
            XGPredictionRecord(
                shot_id=shot_h.shot_id,
                match_id=mid,
                model_version=xg_model_version,
                cutoff=(ko - timedelta(days=7)).isoformat(),
                is_oof=is_oof,
                fold_id=fold_id,
                xg_prob=0.35 + 0.05 * (i % 4),
                predicted_at=fetched,
            ),
            XGPredictionRecord(
                shot_id=shot_a.shot_id,
                match_id=mid,
                model_version=xg_model_version,
                cutoff=(ko - timedelta(days=7)).isoformat(),
                is_oof=is_oof,
                fold_id=fold_id,
                xg_prob=0.12 + 0.03 * (i % 3),
                predicted_at=fetched,
            ),
        ):
            repo.upsert_xg_prediction(pred_rec)

    # Partida futura em 2026 (nao pode entrar no dev, mas pode ser prevista pelo bundle)
    repo.upsert_match(
        Match(
            id="db_m_2026_001",
            competition_id="bra1_2026",
            season=2026,
            rodada=1,
            data_hora=_utc(2026, 4, 15, 20),
            mandante_id="t1",
            visitante_id="t2",
            placar_m=None,
            placar_v=None,
            status=MatchStatus.AGENDADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=fetched,
        )
    )
    return repo


def test_sqlite_end_to_end_excludes_insample_and_quarantined_and_cli_exports_frozen_bundle(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "p3_test.sqlite"
    repo = _populate_sqlite_for_p3(db_path, xg_model_version="xg_aux_v1")
    split_cfg = _make_small_split_config(
        min_train_matches=12,
        outer_block_matches=6,
        inner_min_train=6,
        inner_val_block=3,
        gap_days=7,
    )

    try:
        dev_specs, valid_targets, coverage = load_oof_xg_targets_from_repository(
            repo,
            xg_model_version="xg_aux_v1",
            split_config=split_cfg,
        )
        assert len(dev_specs) == 28
        assert len(valid_targets) == 26
        assert coverage.n_excluded_quarantined == 1
        assert coverage.excluded_quarantined_match_ids == ("db_m_026",)
        # Partida 27 tinha apenas is_oof=0 -> excluida como sem alvo OOF
        assert coverage.n_excluded_missing_oof == 1
        assert coverage.excluded_missing_oof_match_ids == ("db_m_027",)
        assert all(t.season <= 2025 for t in valid_targets)
        assert all(t.is_oof for t in valid_targets)

        fs = FeatureStore.from_repository(
            repo,
            config=FeatureStoreConfig(
                windows=(5, 10),
                xg_model_version="xg_aux_v1",
                xg_is_oof=True,
                availability_policy=AvailabilityPolicy(cutoff_hours=24),
            ),
            allowed_seasons=(2024, 2025),
        )
        out_dir = tmp_path / "artifacts_p3"
        model, bundle_meta, wf_result = train_frozen_prematch_xg_bundle(
            feature_store=fs,
            dev_match_specs=dev_specs,
            oof_targets=valid_targets,
            xg_target_model_version="xg_aux_v1",
            artifacts_dir=out_dir,
            model_version="p3_e2e_v1",
            split_config=split_cfg,
            quarantined_match_ids=coverage.excluded_quarantined_match_ids,
            candidate_grid=({"n_estimators": 20, "max_depth": 3},),
        )
        assert bundle_meta.frozen is True
        assert bundle_meta.n_train_matches == 26
        assert bundle_meta.n_excluded_no_target == 2
        assert (out_dir / "dev_manifest.json").exists()
        assert (out_dir / "bundle" / "bundle_manifest.json").exists()
        assert wf_result.conversion_diagnostics is not None
        assert wf_result.chance_creation_diagnostics.n_matches == len(wf_result.evaluated_match_ids)

        # Predicao da partida futura 2026 sem placar/chutes/escalacao
        future_2026 = TargetMatchSpec(
            match_id="db_m_2026_001",
            season=2026,
            kickoff_utc=_utc(2026, 4, 15, 20),
            mandante_id="t1",
            visitante_id="t2",
            rodada=1,
        )
        preds = predict_with_p3_bundle(out_dir / "bundle", fs, [future_2026])
        assert len(preds) == 1
        assert preds[0].xg_home_pred >= 0.0
        assert preds[0].xg_away_pred >= 0.0
    finally:
        repo.db.close()

    # CLI: --dry-run e execucao real
    runner = CliRunner()
    res_dry = runner.invoke(
        train_p3_cli_app,
        [
            "--db-path",
            str(db_path),
            "--xg-model-version",
            "xg_aux_v1",
            "--dry-run",
        ],
    )
    assert res_dry.exit_code == 0, res_dry.output
    payload_dry = json.loads(res_dry.output)
    assert payload_dry["mode"] == "dry_run"
    assert payload_dry["blocked_final_test_seasons"] == [2026]
    assert payload_dry["coverage_report"]["n_valid_oof_targets"] == 26

    cli_out = tmp_path / "cli_artifacts"
    res_run = runner.invoke(
        train_p3_cli_app,
        [
            "--db-path",
            str(db_path),
            "--artifacts-dir",
            str(cli_out),
            "--xg-model-version",
            "xg_aux_v1",
            "--model-version",
            "p3_cli_v1",
            "--min-train-matches",
            "12",
            "--outer-block-matches",
            "6",
            "--inner-min-train",
            "6",
            "--inner-val-block",
            "3",
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    payload_run = json.loads(res_run.output)
    assert payload_run["status"] == "ok"
    assert payload_run["frozen"] is True
    assert (cli_out / "bundle" / "home_booster.ubj").exists()
    assert (cli_out / "dev_manifest.json").exists()
