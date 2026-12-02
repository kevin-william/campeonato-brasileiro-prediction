"""Testes offline de modelo xG, calibracao, agregacao, OOF temporal e SQLite (R09)."""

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
    WalkForwardHarness,
)
from cbp.store import SQLiteDatabase, StoreRepository
from cbp.xg.model import (
    MatchMetadataForXG,
    ShotXGModel,
    TrainGoalRateBaseline,
    TrainTeamGoalAverageBaseline,
    aggregate_match_xg,
    evaluate_shot_predictions,
    evaluate_team_match_aggregation,
    load_xg_bundle,
    save_xg_bundle,
)
from cbp.xg.train import (
    FeasibilityGateConfig,
    XGFeasibilityError,
    app,
    generate_temporal_oof_xg,
    persist_final_fit_xg_to_store,
    persist_oof_xg_to_store,
    train_frozen_xg_bundle,
)

UTC = timezone.utc


def _synthetic_league_dataset(
    *,
    include_2026: bool = True,
    quarantine_match_id: str | None = None,
) -> tuple[list[MatchMetadataForXG], list[Shot], TemporalSplitConfig]:
    """Cria dataset sintetico deterministico (2022, 2023, 2024, 2025 e opcional 2026)."""
    rng = np.random.default_rng(42)
    matches: list[MatchMetadataForXG] = []
    shots: list[Shot] = []

    seasons = [2022, 2023, 2024, 2025]
    if include_2026:
        seasons.append(2026)

    teams = ["t_a", "t_b", "t_c", "t_d"]
    shot_counter = 0

    for season in seasons:
        base_dt = datetime(season, 4, 10, 19, 0, tzinfo=UTC)
        # 12 datas espacadas de 10 dias por temporada (2 partidas por data = 24 jogos/temporada)
        for round_idx in range(12):
            ko = base_dt + timedelta(days=round_idx * 10)
            pairs = [(teams[0], teams[1]), (teams[2], teams[3])] if round_idx % 2 == 0 else [
                (teams[1], teams[2]),
                (teams[3], teams[0]),
            ]
            for pair_idx, (home, away) in enumerate(pairs):
                mid = f"m_{season}_{round_idx:02d}_{pair_idx}"
                matches.append(
                    MatchMetadataForXG(
                        match_id=mid,
                        season=season,
                        kickoff_utc=ko,
                        mandante_id=home,
                        visitante_id=away,
                        placar_m=1,
                        placar_v=0,
                    )
                )
                # 6 chutes por partida (3 por time) com padrao real de xG por zona/penalti
                for order_idx in range(6):
                    shot_counter += 1
                    tid = home if order_idx < 3 else away
                    is_pen = order_idx == 0 and (round_idx % 4 == 0)
                    if is_pen:
                        zone = ShotZone.PENALTY_AREA
                        body = BodyKind.PENALTY
                        p_true = 0.78
                    elif order_idx in (0, 3):
                        zone = ShotZone.SIX_YARD_BOX
                        body = BodyKind.RIGHT_FOOT
                        p_true = 0.35
                    elif order_idx in (1, 4):
                        zone = ShotZone.CENTRE_OF_BOX
                        body = BodyKind.HEADER
                        p_true = 0.14
                    else:
                        zone = ShotZone.OUTSIDE_BOX
                        body = BodyKind.LEFT_FOOT
                        p_true = 0.04

                    is_goal = bool(rng.random() < p_true)
                    shots.append(
                        Shot(
                            shot_id=f"s_{shot_counter:05d}",
                            match_id=mid,
                            source="espn",
                            source_event_id=f"ev_{shot_counter:05d}",
                            ordem=order_idx + 1,
                            fetched_at=ko + timedelta(hours=3),
                            team_id=tid,
                            player_id=None,
                            minuto=10 + order_idx * 13,
                            result=ShotResult.GOAL if is_goal else ShotResult.MISSED,
                            zone=zone,
                            body_kind=body,
                            assisted=bool(order_idx % 2 == 0),
                            is_penalty=is_pen,
                            var_overturned=False,
                            validade=ValidityStatus.VALID,
                        )
                    )

    # Garante pelo menos 1 gol e 1 nao-gol no caso de quarentena opcional
    if quarantine_match_id is not None:
        assert any(m.match_id == quarantine_match_id for m in matches)

    split_cfg = TemporalSplitConfig(
        schema_version="1.0",
        config_version="test_xg_v1",
        auxiliary_xg_warmup_seasons=(),
        development_seasons=(2022, 2023, 2024, 2025),
        final_test_seasons=(2026,),
        gap_days=7,
        min_train_matches=20,
        outer_block_matches=12,
        outer_block_days=None,
        calibration_p1=CalibrationP1Config(season=2025, tail_fraction=0.25),
        inner_tuning=InnerTuningConfig(n_splits=2, min_train_matches=8, val_block_matches=4, gap_days=7),
    )
    return matches, shots, split_cfg


def test_aggregate_match_xg_exact_sum_bounds_and_chain() -> None:
    """Probabilidades [0.2, 0.7] agregam em 0.9, ficam em [0, n_shots] e acumulam xg_chain."""
    t1 = datetime(2024, 5, 1, 19, 0, tzinfo=UTC)
    t2 = datetime(2024, 5, 8, 19, 0, tzinfo=UTC)
    t3 = datetime(2025, 4, 15, 19, 0, tzinfo=UTC)

    matches = [
        MatchMetadataForXG("m1", 2024, t1, "h", "a"),
        MatchMetadataForXG("m2", 2024, t2, "h", "a"),
        MatchMetadataForXG("m3", 2025, t3, "h", "a"),
    ]
    shots = [
        Shot("s1", "m1", "espn", "e1", 1, t1, "h", None, 10, ShotResult.MISSED, ShotZone.CENTRE_OF_BOX, BodyKind.RIGHT_FOOT),
        Shot("s2", "m1", "espn", "e2", 2, t1, "h", None, 20, ShotResult.GOAL, ShotZone.SIX_YARD_BOX, BodyKind.RIGHT_FOOT),
        Shot("s3", "m1", "espn", "e3", 3, t1, "a", None, 30, ShotResult.SAVED, ShotZone.OUTSIDE_BOX, BodyKind.LEFT_FOOT),
        # Gol contra nao entra no xG ofensivo
        Shot("s4_og", "m1", "espn", "e4", 4, t1, "h", None, 40, ShotResult.OWN_GOAL, ShotZone.UNKNOWN, BodyKind.OTHER),
        Shot("s5", "m2", "espn", "e5", 1, t2, "h", None, 15, ShotResult.MISSED, ShotZone.CENTRE_OF_BOX, BodyKind.HEADER),
        Shot("s6", "m3", "espn", "e6", 1, t3, "h", None, 25, ShotResult.GOAL, ShotZone.PENALTY_AREA, BodyKind.PENALTY, is_penalty=True),
    ]
    probs = {"s1": 0.2, "s2": 0.7, "s3": 0.3, "s5": 0.4, "s6": 0.8}

    agg = aggregate_match_xg(
        matches, shots, probs, model_version="v1", cutoff="2024-04-01T00:00:00+00:00", is_oof=True
    )
    assert len(agg) == 3

    m1, m2, m3 = agg
    assert m1.xg_home == pytest.approx(0.9)
    assert m1.xg_away == pytest.approx(0.3)
    assert m1.xg_diff == pytest.approx(0.6)
    assert m1.n_valid_shots_home == 2
    assert m1.n_valid_shots_away == 1
    assert 0.0 <= m1.xg_home <= m1.n_valid_shots_home
    assert m1.xg_chain_before_home == pytest.approx(0.0)
    assert m1.xg_chain_home == pytest.approx(0.9)

    # m2 acumula na mesma temporada 2024
    assert m2.xg_home == pytest.approx(0.4)
    assert m2.xg_away == pytest.approx(0.0)
    assert m2.xg_chain_before_home == pytest.approx(0.9)
    assert m2.xg_chain_home == pytest.approx(1.3)

    # m3 reinicia acumulador em nova temporada 2025
    assert m3.xg_chain_before_home == pytest.approx(0.0)
    assert m3.xg_chain_home == pytest.approx(0.8)


def test_aggregate_match_xg_rejects_out_of_range_probability() -> None:
    t1 = datetime(2024, 5, 1, 19, 0, tzinfo=UTC)
    m = [MatchMetadataForXG("m1", 2024, t1, "h", "a")]
    s = [Shot("s1", "m1", "espn", "e1", 1, t1, "h", None, 10, ShotResult.MISSED, ShotZone.CENTRE_OF_BOX, BodyKind.RIGHT_FOOT)]
    with pytest.raises(ValueError, match="Probabilidade invalida"):
        aggregate_match_xg(m, s, {"s1": 1.2}, model_version="v1", cutoff="c1", is_oof=True)


def test_temporal_oof_strict_separation_no_2026_no_insample_warmup() -> None:
    """Fake tracker prova: base_train < cal < eval, zero 2026, zero quarentena, zero warmup in-sample."""
    quar_id = "m_2023_03_0"
    matches, shots, split_cfg = _synthetic_league_dataset(
        include_2026=True, quarantine_match_id=quar_id
    )
    harness = WalkForwardHarness(split_cfg)
    shot_to_match = {s.shot_id: s.match_id for s in shots}
    match_by_id = {m.match_id: m for m in matches}

    recorded_folds: list[dict[str, set[str]]] = []

    class TrackingFakeEstimator:
        def __init__(self) -> None:
            self.base_mids: set[str] = set()
            self.cal_mids: set[str] = set()
            self.eval_mids: set[str] = set()
            self.prior: float = 0.1

        def fit_base(self, X_train: pd.DataFrame, y_train: np.ndarray) -> TrackingFakeEstimator:
            self.base_mids = {shot_to_match[sid] for sid in X_train.index}
            self.prior = float(np.clip(np.mean(y_train), 0.05, 0.95))
            return self

        def fit_calibrator(self, X_cal: pd.DataFrame, y_cal: np.ndarray) -> TrackingFakeEstimator:
            self.cal_mids = {shot_to_match[sid] for sid in X_cal.index}
            return self

        def predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray:
            return np.full(len(X), self.prior, dtype=np.float64)

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            self.eval_mids = {shot_to_match[sid] for sid in X.index}
            recorded_folds.append(
                {
                    "base": set(self.base_mids),
                    "cal": set(self.cal_mids),
                    "eval": set(self.eval_mids),
                }
            )
            return np.full(len(X), self.prior, dtype=np.float64)

    result = generate_temporal_oof_xg(
        matches,
        shots,
        harness=harness,
        quarantined_match_ids={quar_id},
        model_version="xg_fake_oof",
        gates=FeasibilityGateConfig(min_train_shots=10, min_cal_shots=4, min_eval_shots=1),
        model_factory=TrackingFakeEstimator,
        dev_mode=True,
    )

    assert len(recorded_folds) >= 4
    assert result.n_covered_oof_matches > 0
    # Warmup inicial (primeiras partidas de 2022) foi explicitamente excluido e nunca previsto in-sample
    assert result.n_excluded_warmup_matches >= 20
    assert quar_id in result.excluded_quarantined_match_ids

    predicted_match_ids = {p.match_id for p in result.oof_shot_predictions}
    assert predicted_match_ids.isdisjoint(set(result.excluded_warmup_match_ids))
    assert quar_id not in predicted_match_ids

    for fold_sets in recorded_folds:
        base_ids = fold_sets["base"]
        cal_ids = fold_sets["cal"]
        eval_ids = fold_sets["eval"]

        # Disjuncao estrita
        assert base_ids.isdisjoint(cal_ids)
        assert base_ids.isdisjoint(eval_ids)
        assert cal_ids.isdisjoint(eval_ids)

        # Ordem temporal estrita: max(base) < min(cal) < min(eval)
        max_base = max(match_by_id[m].kickoff_utc for m in base_ids)
        min_cal = min(match_by_id[m].kickoff_utc for m in cal_ids)
        max_cal = max(match_by_id[m].kickoff_utc for m in cal_ids)
        min_eval = min(match_by_id[m].kickoff_utc for m in eval_ids)
        assert max_base < min_cal
        assert max_cal < min_eval
        assert (min_eval - max_cal) >= timedelta(days=split_cfg.gap_days)

        # Zero 2026 e zero quarentena em qualquer conjunto
        for mid in base_ids | cal_ids | eval_ids:
            assert match_by_id[mid].season != 2026
            assert mid != quar_id


@pytest.mark.parametrize("cal_method", ["isotonic", "temperature"])
def test_real_shot_xg_model_train_calibrate_and_bundle_roundtrip(
    tmp_path: Path, cal_method: str
) -> None:
    """Treina XGBoost real + calibracao (isotonic/temperature), avalia vs baselines e recarrega bundle."""
    matches, shots, split_cfg = _synthetic_league_dataset(include_2026=True)
    harness = WalkForwardHarness(split_cfg)

    fast_xgb: dict[str, Any] = {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1}
    gates = FeasibilityGateConfig(min_train_shots=10, min_cal_shots=6, min_eval_shots=1)

    bundle_dir = tmp_path / f"bundle_{cal_method}"
    model, meta = train_frozen_xg_bundle(
        matches,
        shots,
        regime="pre_p1_calibration",
        harness=harness,
        calibration_method=cal_method,  # type: ignore[arg-type]
        xgb_params=fast_xgb,
        gates=gates,
        bundle_dir=bundle_dir,
    )

    assert meta.regime == "pre_p1_calibration"
    assert meta.calibration_method == cal_method
    assert (bundle_dir / "xgb_booster.ubj").exists()
    assert (bundle_dir / "bundle_manifest.json").exists()

    # Verifica corte estritamente anterior ao bloco de calibracao P1
    part = harness.partition(
        [
            type("R", (), {"match_id": m.match_id, "season": m.season, "kickoff_utc": m.kickoff_utc})()
            for m in matches
            if m.season != 2026
        ]
    )
    assert part.calibration_cutoff_utc is not None
    assert datetime.fromisoformat(meta.calibration_cutoff) < part.calibration_cutoff_utc

    # Round-trip sem pickle produz probabilidades identicas
    reloaded, reloaded_meta = load_xg_bundle(bundle_dir)
    assert reloaded_meta == meta

    # Avalia no bloco de calibracao P1 (nao visto pelo bundle pre_p1_calibration)
    from cbp.xg.features import build_shot_features, extract_shot_target

    cal_p1_ids = {r.match_id for r in part.calibration_p1_matches}
    eval_shots = [s for s in shots if s.match_id in cal_p1_ids]
    X_eval = build_shot_features(eval_shots, include_assisted=meta.include_assisted)
    y_eval = np.asarray([extract_shot_target(s) for s in eval_shots], dtype=np.int64)

    p1 = model.predict_proba(X_eval)
    p2 = reloaded.predict_proba(X_eval)
    assert np.allclose(p1, p2, atol=1e-7)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))

    # Metricas por chute e agregadas vs baselines
    shot_base = TrainGoalRateBaseline().fit(y_eval)
    sm = evaluate_shot_predictions(y_eval, p1, train_baseline=shot_base)
    assert sm.log_loss >= 0.0
    assert 0.0 <= sm.brier_score <= 1.0
    assert 0.0 <= sm.ece <= 1.0

    team_base = TrainTeamGoalAverageBaseline().fit([1.0, 0.0, 2.0, 1.0])
    am = evaluate_team_match_aggregation([0.8, 0.4], [1.0, 0.0], train_goal_avg_baseline=team_base)
    assert am.mae_xg_vs_goals == pytest.approx(0.3)


def test_two_frozen_bundle_regimes_respect_cutoffs_and_exclude_2026(tmp_path: Path) -> None:
    """Bundle `full_dev_2025` avanca ate fim de 2025 (apos `pre_p1_calibration`) sem tocar 2026."""
    matches, shots, split_cfg = _synthetic_league_dataset(include_2026=True)
    harness = WalkForwardHarness(split_cfg)
    fast_xgb: dict[str, Any] = {"n_estimators": 15, "max_depth": 3}
    gates = FeasibilityGateConfig(min_train_shots=10, min_cal_shots=6, min_eval_shots=1)

    _, meta_pre = train_frozen_xg_bundle(
        matches,
        shots,
        regime="pre_p1_calibration",
        harness=harness,
        xgb_params=fast_xgb,
        gates=gates,
        bundle_dir=tmp_path / "pre_p1",
    )
    _, meta_full = train_frozen_xg_bundle(
        matches,
        shots,
        regime="full_dev_2025",
        harness=harness,
        xgb_params=fast_xgb,
        gates=gates,
        bundle_dir=tmp_path / "full_2025",
    )

    cut_pre = datetime.fromisoformat(meta_pre.calibration_cutoff)
    cut_full = datetime.fromisoformat(meta_full.calibration_cutoff)
    assert cut_pre < cut_full
    assert cut_full.year == 2025
    assert meta_full.n_train_shots + meta_full.n_cal_shots > meta_pre.n_train_shots + meta_pre.n_cal_shots


def test_sqlite_preserves_oof_and_final_fit_versions_separately(tmp_path: Path) -> None:
    """Persistir ajuste final (`is_oof=False`) no SQLite NUNCA sobrescreve OOF (`is_oof=True`)."""
    matches, shots, split_cfg = _synthetic_league_dataset(include_2026=False)
    harness = WalkForwardHarness(split_cfg)
    fast_xgb: dict[str, Any] = {"n_estimators": 15, "max_depth": 3}
    gates = FeasibilityGateConfig(min_train_shots=10, min_cal_shots=6, min_eval_shots=1)

    db = SQLiteDatabase(tmp_path / "xg_test.db", auto_initialize=True)
    repo = StoreRepository(db)

    # Popula competitions, teams, matches e shots no SQLite temporario
    for season in (2022, 2023, 2024, 2025):
        repo.upsert_competition(
            Competition(
                id=f"br_{season}",
                nome=f"Brasileirao {season}",
                temporada=season,
                tipo=CompetitionType.PONTOS_CORRIDOS,
                status=CompetitionStatus.ENCERRADO,
            )
        )
    for tid in ("t_a", "t_b", "t_c", "t_d"):
        repo.upsert_team(Team(id=tid, nome=f"Time {tid}"))
    for m in matches:
        repo.upsert_match(
            Match(
                id=m.match_id,
                competition_id=f"br_{m.season}",
                season=m.season,
                rodada=1,
                data_hora=m.kickoff_utc,
                mandante_id=m.mandante_id,
                visitante_id=m.visitante_id,
                placar_m=m.placar_m,
                placar_v=m.placar_v,
                status=MatchStatus.FINALIZADO,
                mando=MatchVenueMode.MANDANTE_NORMAL,
                fetched_at=m.kickoff_utc + timedelta(hours=3),
            )
        )
    for s in shots:
        repo.upsert_shot(s)

    # 1. Gera e persiste OOF historico
    oof_res = generate_temporal_oof_xg(
        matches,
        shots,
        harness=harness,
        model_version="xg_oof_v1",
        xgb_params=fast_xgb,
        gates=gates,
    )
    n_oof = persist_oof_xg_to_store(repo, oof_res)
    assert n_oof == len(oof_res.oof_shot_predictions)
    assert n_oof > 0

    sample_pred = oof_res.oof_shot_predictions[0]
    oof_before = repo.list_xg_predictions(match_id=sample_pred.match_id, is_oof=True)
    assert len(oof_before) > 0

    # 2. Treina bundle congelado full_dev_2025 e persiste previsoes is_oof=False nas mesmas partidas
    model_final, meta_final = train_frozen_xg_bundle(
        matches,
        shots,
        regime="full_dev_2025",
        harness=harness,
        model_version="xg_final_v1",
        xgb_params=fast_xgb,
        gates=gates,
    )
    target_match = [m for m in matches if m.match_id == sample_pred.match_id]
    n_final = persist_final_fit_xg_to_store(repo, model_final, meta_final, target_match, shots)
    assert n_final > 0

    # 3. OOF permanece intacto e coexiste com final-fit
    oof_after = repo.list_xg_predictions(match_id=sample_pred.match_id, is_oof=True)
    final_after = repo.list_xg_predictions(match_id=sample_pred.match_id, is_oof=False)
    assert len(oof_after) == len(oof_before)
    assert [p.xg_prob for p in oof_after] == [p.xg_prob for p in oof_before]
    assert len(final_after) == n_final

    totals_oof = repo.get_match_xg_totals(
        sample_pred.match_id,
        model_version="xg_oof_v1",
        cutoff=sample_pred.cutoff,
        is_oof=True,
    )
    totals_final = repo.get_match_xg_totals(
        sample_pred.match_id,
        model_version="xg_final_v1",
        cutoff=meta_final.calibration_cutoff,
        is_oof=False,
    )
    assert sum(totals_oof.values()) > 0.0
    assert sum(totals_final.values()) > 0.0


def test_feasibility_gate_excludes_single_class_splits_and_enforces_coverage() -> None:
    """Splits com classe unica sao excluidos explicitamente sem preenchimento in-sample."""
    matches, shots, split_cfg = _synthetic_league_dataset(include_2026=False)
    # Transforma todos os chutes em MISSED (zero gols -> classe unica)
    zero_goal_shots = [
        Shot(
            shot_id=s.shot_id,
            match_id=s.match_id,
            source=s.source,
            source_event_id=s.source_event_id,
            ordem=s.ordem,
            fetched_at=s.fetched_at,
            team_id=s.team_id,
            player_id=s.player_id,
            minuto=s.minuto,
            result=ShotResult.MISSED,
            zone=s.zone,
            body_kind=s.body_kind,
            assisted=s.assisted,
            is_penalty=s.is_penalty,
            var_overturned=False,
            validade=ValidityStatus.VALID,
        )
        for s in shots
    ]
    harness = WalkForwardHarness(split_cfg)

    res = generate_temporal_oof_xg(
        matches,
        zero_goal_shots,
        harness=harness,
        gates=FeasibilityGateConfig(min_overall_coverage_rate=0.0),
    )
    assert res.n_covered_oof_matches == 0
    assert res.oof_coverage_rate == 0.0
    assert all(f.status == "excluded" for f in res.fold_reports)
    assert any("classe_unica" in (f.reason or "") for f in res.fold_reports)

    with pytest.raises(XGFeasibilityError):
        generate_temporal_oof_xg(
            matches,
            zero_goal_shots,
            harness=harness,
            gates=FeasibilityGateConfig(min_overall_coverage_rate=0.5),
        )


def test_cli_train_dev_mode_offline_smoke(tmp_path: Path) -> None:
    """CLI `python -m cbp.xg.train` executa offline em DB temporario e gera bundles."""
    matches, shots, split_cfg = _synthetic_league_dataset(include_2026=True)

    db_path = tmp_path / "cli_test.db"
    db = SQLiteDatabase(db_path, auto_initialize=True)
    repo = StoreRepository(db)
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
    for tid in ("t_a", "t_b", "t_c", "t_d"):
        repo.upsert_team(Team(id=tid, nome=f"Time {tid}"))
    for m in matches:
        repo.upsert_match(
            Match(
                id=m.match_id,
                competition_id=f"br_{m.season}",
                season=m.season,
                rodada=1,
                data_hora=m.kickoff_utc,
                mandante_id=m.mandante_id,
                visitante_id=m.visitante_id,
                placar_m=m.placar_m,
                placar_v=m.placar_v,
                status=MatchStatus.FINALIZADO,
                mando=MatchVenueMode.MANDANTE_NORMAL,
                fetched_at=m.kickoff_utc + timedelta(hours=3),
            )
        )
    for s in shots:
        repo.upsert_shot(s)

    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "config_version": split_cfg.config_version,
                "periods": {
                    "auxiliary_xg_warmup_seasons": list(split_cfg.auxiliary_xg_warmup_seasons),
                    "development_seasons": list(split_cfg.development_seasons),
                    "calibration_p1": {
                        "season": split_cfg.calibration_p1.season,
                        "tail_fraction": split_cfg.calibration_p1.tail_fraction,
                        "never_split_equal_kickoff": True,
                        "reserved_from_oof_and_tuning": True,
                    },
                    "final_test_seasons": list(split_cfg.final_test_seasons),
                    "final_test_frozen": True,
                },
                "walk_forward": {
                    "mode": "expanding_window",
                    "gap_days": split_cfg.gap_days,
                    "min_train_matches": split_cfg.min_train_matches,
                    "outer_block_matches": split_cfg.outer_block_matches,
                    "outer_block_days": split_cfg.outer_block_days,
                    "inner_tuning": {
                        "n_splits": split_cfg.inner_tuning.n_splits,
                        "min_train_matches": split_cfg.inner_tuning.min_train_matches,
                        "val_block_matches": split_cfg.inner_tuning.val_block_matches,
                        "gap_days": split_cfg.inner_tuning.gap_days,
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

    artifacts_dir = tmp_path / "artifacts_xg"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--db-path",
            str(db_path),
            "--artifacts-dir",
            str(artifacts_dir),
            "--splits-config",
            str(splits_file),
            "--calibration-method",
            "temperature",
            "--persist",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["oof"]["n_covered_oof_matches"] > 0
    assert payload["persisted_oof_predictions"] > 0
    assert "pre_p1_calibration" in payload["bundles"]
    assert "full_dev_2025" in payload["bundles"]
    assert (artifacts_dir / "xg_xgb_v1_pre_p1_calibration" / "bundle_manifest.json").exists()
    assert (artifacts_dir / "xg_xgb_v1_full_dev_2025" / "bundle_manifest.json").exists()
