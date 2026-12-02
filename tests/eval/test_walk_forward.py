"""Testes offline do harness walk-forward temporal e auditoria de vazamento (R11, §6, §13)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cbp.eval.leakage import (
    FitCutoffAuditor,
    LeakageDetectedError,
    check_current_outcome_invariance,
    check_future_mutation_invariance,
    check_target_permutation_control,
)
from cbp.eval.walk_forward import (
    CalibrationP1Config,
    InnerTuningConfig,
    TemporalMatchRecord,
    TemporalSplitConfig,
    WalkForwardHarness,
    load_temporal_split_config,
)


def _make_synthetic_records() -> list[TemporalMatchRecord]:
    """Cria historico sintetico 2021 (warmup), 2022-2025 (dev + cal P1) e 2026 (teste congelado).

    Inclui:
    - Grupos com horarios simultaneos (ex.: 4 partidas no mesmo kickoff UTC).
    - Partida adiada: rodada 2 de 2024 jogada 40 dias depois da rodada 6.
    """
    records: list[TemporalMatchRecord] = []
    labels = ("H", "D", "A")
    idx = 0

    def add_season(season: int, n_matchdays: int, matches_per_day: int = 4) -> None:
        nonlocal idx
        base = datetime(season, 4, 1, 19, 0, tzinfo=timezone.utc)
        for day_i in range(n_matchdays):
            kickoff = base + timedelta(days=day_i * 5)
            for slot in range(matches_per_day):
                label = labels[(idx + slot) % 3]
                hg, ag = (2, 0) if label == "H" else ((1, 1) if label == "D" else (0, 2))
                records.append(
                    TemporalMatchRecord(
                        match_id=f"m_{season}_{day_i:02d}_{slot}",
                        season=season,
                        kickoff_utc=kickoff,
                        rodada=day_i + 1,
                        home_team_id=f"team_{(slot * 2) % 10}",
                        away_team_id=f"team_{(slot * 2 + 1) % 10}",
                        label=label,
                        home_goals=hg,
                        away_goals=ag,
                    )
                )
                idx += 1

    add_season(2021, 5, matches_per_day=2)  # warmup (10 jogos)
    add_season(2022, 12, matches_per_day=4)  # 48 jogos
    add_season(2023, 12, matches_per_day=4)  # 48 jogos
    add_season(2024, 12, matches_per_day=4)  # 48 jogos
    add_season(2025, 10, matches_per_day=4)  # 40 jogos (ultimos 20% = 8 jogos = 2 grupos simultaneos)
    add_season(2026, 6, matches_per_day=4)  # 24 jogos (teste final congelado)

    # Partida adiada: rodada=2 de 2024, mas kickoff real em agosto de 2024 (apos rodada 12!)
    records.append(
        TemporalMatchRecord(
            match_id="m_2024_postponed_r2",
            season=2024,
            kickoff_utc=datetime(2024, 8, 20, 22, 0, tzinfo=timezone.utc),
            rodada=2,
            home_team_id="team_0",
            away_team_id="team_1",
            label="D",
            home_goals=1,
            away_goals=1,
        )
    )
    return records


def _compact_config() -> TemporalSplitConfig:
    return TemporalSplitConfig(
        schema_version="1.0.0",
        config_version="test-compact-v1",
        auxiliary_xg_warmup_seasons=(2021,),
        development_seasons=(2022, 2023, 2024, 2025),
        calibration_p1=CalibrationP1Config(season=2025, tail_fraction=0.2),
        final_test_seasons=(2026,),
        final_test_frozen=True,
        gap_days=7,
        min_train_matches=40,
        outer_block_matches=24,
        inner_tuning=InnerTuningConfig(
            n_splits=3,
            gap_days=7,
            min_train_matches=20,
            val_block_matches=12,
        ),
    )


def test_load_versioned_temporal_splits_json() -> None:
    cfg = load_temporal_split_config("config/temporal_splits.json")
    assert cfg.development_seasons == (2022, 2023, 2024, 2025)
    assert cfg.calibration_p1.season == 2025
    assert cfg.calibration_p1.tail_fraction == pytest.approx(0.2)
    assert cfg.final_test_seasons == (2026,)
    assert cfg.final_test_frozen is True
    assert cfg.gap_days == 7
    assert 2012 in cfg.auxiliary_xg_warmup_seasons
    assert 2021 in cfg.auxiliary_xg_warmup_seasons


def test_partition_reserves_calibration_p1_without_splitting_simultaneous_kickoffs_and_excludes_2026() -> None:
    records = _make_synthetic_records()
    # Adiciona 2 jogos extras no penultimo horario de 2025 para testar fronteira atomica
    penultimate_ts = datetime(2025, 4, 1, 19, 0, tzinfo=timezone.utc) + timedelta(days=8 * 5)
    records.append(
        TemporalMatchRecord(
            match_id="m_2025_extra_sim_1",
            season=2025,
            kickoff_utc=penultimate_ts,
            rodada=9,
            label="H",
            home_goals=1,
            away_goals=0,
        )
    )

    harness = WalkForwardHarness(_compact_config())
    part = harness.partition(records)

    assert len(part.warmup_matches) == 10
    assert len(part.final_test_matches) == 24
    assert all(m.season == 2026 for m in part.final_test_matches)

    # Nenhum jogo de 2026 ou calibracao P1 entra no pool de OOF
    assert part.development_oof_ids.isdisjoint(part.final_test_ids)
    assert part.development_oof_ids.isdisjoint(part.calibration_p1_ids)
    assert part.calibration_p1_ids.isdisjoint(part.final_test_ids)

    # Calibracao P1 tem pelo menos 20% dos jogos de 2025 e NAO divide horarios simultaneos
    cal_times = {m.kickoff_utc for m in part.calibration_p1_matches}
    dev_times = {m.kickoff_utc for m in part.development_oof_pool}
    assert cal_times.isdisjoint(dev_times)
    total_2025 = sum(1 for r in records if r.season == 2025)
    assert len(part.calibration_p1_matches) >= int(np.ceil(total_2025 * 0.2))


def test_outer_and_inner_folds_respect_gap_simultaneous_kickoffs_and_postponed_date() -> None:
    records = _make_synthetic_records()
    harness = WalkForwardHarness(_compact_config())
    part = harness.partition(records)
    by_id = {r.match_id: r for r in records}
    kickoffs = {r.match_id: r.kickoff_utc for r in records}

    outer = harness.outer_folds(records)
    assert len(outer) >= 3

    # Auditor prova isolamento para preprocessador fake + xG auxiliar fake + tuning interno
    auditor = FitCutoffAuditor.from_records(
        records,
        frozen_test_seasons=(2026,),
        global_forbidden_ids=part.calibration_p1_ids | part.final_test_ids,
    )

    all_oof_ids: set[str] = set()
    postponed_val_fold = None

    for fold in outer:
        fold.assert_invariants(kickoffs)
        assert fold.val_start_utc - fold.train_cutoff_utc == timedelta(days=7)
        assert set(fold.train_match_ids).isdisjoint(part.calibration_p1_ids)
        assert set(fold.train_match_ids).isdisjoint(part.final_test_ids)
        assert set(fold.val_match_ids).isdisjoint(part.calibration_p1_ids)
        assert set(fold.val_match_ids).isdisjoint(part.final_test_ids)

        # Nenhum horario simultaneo dividido
        train_ts = {kickoffs[m] for m in fold.train_match_ids}
        val_ts = {kickoffs[m] for m in fold.val_match_ids}
        assert train_ts.isdisjoint(val_ts)

        # Preprocessador fake e xG auxiliar fake consomem SOMENTE train_match_ids / auxiliary_xg_cutoff_utc
        auditor.record_fit(
            component_name="fake_preprocessor",
            fold_id=fold.fold_id,
            cutoff_utc=fold.train_cutoff_utc,
            train_match_ids=fold.preprocessor_train_ids,
            forbidden_match_ids=set(fold.val_match_ids) | set(fold.gap_excluded_match_ids),
        )
        auditor.record_fit(
            component_name="fake_aux_xg",
            fold_id=fold.fold_id,
            cutoff_utc=fold.auxiliary_xg_cutoff_utc,
            train_match_ids=fold.train_match_ids,
            forbidden_match_ids=fold.val_match_ids,
        )

        # Dobras internas de tuning estritamente contidas no treino externo
        inner = harness.inner_folds(fold, records)
        for ifold in inner:
            ifold.assert_invariants(kickoffs)
            assert set(ifold.train_match_ids).issubset(set(fold.train_match_ids))
            assert set(ifold.val_match_ids).issubset(set(fold.train_match_ids))
            assert ifold.val_end_utc <= fold.train_cutoff_utc
            auditor.record_fit(
                component_name="inner_tuner",
                fold_id=ifold.fold_id,
                cutoff_utc=ifold.train_cutoff_utc,
                train_match_ids=ifold.train_match_ids,
                forbidden_match_ids=set(ifold.val_match_ids) | set(fold.val_match_ids),
            )

        if "m_2024_postponed_r2" in fold.val_match_ids:
            postponed_val_fold = fold
        all_oof_ids.update(fold.val_match_ids)

    # Partida adiada (rodada 2 jogada em agosto/2024) cai no fold da data real de agosto,
    # tendo partidas de maio/2024 (rodadas 8+) no treino!
    assert postponed_val_fold is not None
    train_2024_rounds = [
        by_id[m].rodada
        for m in postponed_val_fold.train_match_ids
        if by_id[m].season == 2024 and by_id[m].rodada is not None
    ]
    assert max(train_2024_rounds) > 2

    # Auditoria deve estar 100% limpa
    audit_report = auditor.assert_clean()
    assert audit_report.is_clean
    assert audit_report.total_fits_audited >= len(outer) * 2


def test_fit_cutoff_auditor_detects_future_calibration_and_2026_leakage() -> None:
    records = _make_synthetic_records()
    harness = WalkForwardHarness(_compact_config())
    part = harness.partition(records)
    fold = harness.outer_folds(records)[0]

    auditor = FitCutoffAuditor.from_records(
        records,
        frozen_test_seasons=(2026,),
        global_forbidden_ids=part.calibration_p1_ids | part.final_test_ids,
    )

    # Injeta propositalmente 1 jogo de validacao, 1 de calibracao P1 e 1 de 2026
    leaky_ids = (
        set(fold.train_match_ids)
        | {fold.val_match_ids[0]}
        | {part.calibration_p1_matches[0].match_id}
        | {part.final_test_matches[0].match_id}
    )
    auditor.record_fit(
        component_name="leaky_scaler",
        fold_id=fold.fold_id,
        cutoff_utc=fold.train_cutoff_utc,
        train_match_ids=leaky_ids,
        forbidden_match_ids=fold.val_match_ids,
    )

    report = auditor.audit()
    assert not report.is_clean
    reasons = {v.reason for v in report.violations}
    assert "match_after_cutoff_in_fit" in reasons
    assert "forbidden_or_reserved_match_in_fit" in reasons
    assert "frozen_final_test_season_in_fit" in reasons

    with pytest.raises(LeakageDetectedError):
        auditor.assert_clean()


def test_temporal_invariance_passes_for_causal_and_fails_for_leaky_pipeline() -> None:
    records = _make_synthetic_records()[:40]
    cutoff = records[20].kickoff_utc
    target_id = records[15].match_id

    def causal_compute(recs: list[TemporalMatchRecord], ids: list[str]) -> dict[str, np.ndarray]:
        by_id = {r.match_id: r for r in recs}
        out: dict[str, np.ndarray] = {}
        for mid in ids:
            ko = by_id[mid].kickoff_utc
            # Usa ESTRITAMENTE partidas anteriores (kickoff < ko)
            past_goals = [
                r.home_goals
                for r in recs
                if r.kickoff_utc < ko and r.home_goals is not None
            ]
            mean_g = float(np.mean(past_goals)) if past_goals else 0.0
            out[mid] = np.array([mean_g], dtype=np.float64)
        return out

    def leaky_future_compute(recs: list[TemporalMatchRecord], ids: list[str]) -> dict[str, np.ndarray]:
        # Vazamento: usa media global incluindo futuro!
        global_mean = float(np.mean([r.home_goals or 0 for r in recs]))
        return {mid: np.array([global_mean], dtype=np.float64) for mid in ids}

    def leaky_current_compute(recs: list[TemporalMatchRecord], ids: list[str]) -> dict[str, np.ndarray]:
        # Vazamento: usa o proprio placar da partida alvo!
        by_id = {r.match_id: r for r in recs}
        return {mid: np.array([float(by_id[mid].home_goals or 0)], dtype=np.float64) for mid in ids}

    res_fut_ok = check_future_mutation_invariance(
        records=records, target_cutoff_utc=cutoff, compute_fn=causal_compute
    )
    assert res_fut_ok.passed
    assert res_fut_ok.max_abs_diff == 0.0

    res_cur_ok = check_current_outcome_invariance(
        records=records, target_match_id=target_id, compute_fn=causal_compute
    )
    assert res_cur_ok.passed
    assert res_cur_ok.max_abs_diff == 0.0

    res_fut_leak = check_future_mutation_invariance(
        records=records, target_cutoff_utc=cutoff, compute_fn=leaky_future_compute
    )
    assert not res_fut_leak.passed

    res_cur_leak = check_current_outcome_invariance(
        records=records, target_match_id=target_id, compute_fn=leaky_current_compute
    )
    assert not res_cur_leak.passed


def test_target_permutation_auxiliary_control() -> None:
    y_train = ["H"] * 45 + ["D"] * 25 + ["A"] * 30
    y_val = ["H"] * 18 + ["D"] * 10 + ["A"] * 12

    # Modelo honesto que aprende apenas a distribuicao do y_train permutado
    def honest_model(perm_y: np.ndarray) -> np.ndarray:
        counts = np.bincount(perm_y, minlength=3).astype(np.float64)
        priors = counts / counts.sum()
        return np.tile(priors, (len(y_val), 1))

    ok_res = check_target_permutation_control(
        y_train=y_train,
        y_val=y_val,
        fit_and_predict_fn=honest_model,
        n_permutations=10,
        tolerance=0.02,
        seed=7,
    )
    assert ok_res.is_auxiliary_control is True
    assert ok_res.passed

    # Modelo vazado que ignora perm_y e espiona y_val diretamente
    label_map = {"H": [0.95, 0.025, 0.025], "D": [0.025, 0.95, 0.025], "A": [0.025, 0.025, 0.95]}
    cheating_probs = np.array([label_map[y] for y in y_val], dtype=np.float64)

    leak_res = check_target_permutation_control(
        y_train=y_train,
        y_val=y_val,
        fit_and_predict_fn=lambda _perm: cheating_probs,
        n_permutations=5,
        tolerance=0.05,
        seed=7,
    )
    assert not leak_res.passed
