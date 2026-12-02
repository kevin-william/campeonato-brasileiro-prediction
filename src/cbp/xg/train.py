"""Treino temporal OOF, calibracao separada, bundles congelados e CLI de xG (R09, §14).

Politica temporal obrigatoria:
- Todo bloco historico de desenvolvimento recebe previsoes OOF exclusivamente de um
  modelo de chute ajustado E calibrado estritamente ANTES desse bloco (respeitando
  o `gap_days` configurado em `config/temporal_splits.json`).
- A calibracao pos-hoc usa um bloco temporal estritamente posterior ao treino do
  modelo base e estritamente anterior ao bloco avaliado (sem dividir `kickoff_utc`
  simultaneos).
- Periodos sem warmup suficiente sao excluidos com relatorio explicito de cobertura
  e exclusao; NUNCA sao preenchidos com previsoes in-sample.
- A temporada 2026 (`final_test_seasons`) e estritamente bloqueada no fluxo de
  desenvolvimento para treino, calibracao, selecao ou auditoria de features.
- Dois regimes de bundle auxiliar congelado (§14):
  1. `pre_p1_calibration`: ajustado e calibrado estritamente antes do corte do bloco
     reservado de calibracao de P1 (final de 2025).
  2. `full_dev_2025`: ajustado e calibrado ate o fim de 2025 (sem tocar 2026),
     preservando intactos os alvos OOF historicos no SQLite.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import typer

from cbp.config import load_config
from cbp.domain import Match, MatchStatus, Shot, ShotResult
from cbp.eval.walk_forward import (
    DEFAULT_SPLITS_CONFIG_PATH,
    TemporalFold,
    TemporalMatchRecord,
    TemporalSplitConfig,
    TemporalSplitError,
    WalkForwardHarness,
    load_temporal_split_config,
)
from cbp.store import (
    SQLiteDatabase,
    StoreRepository,
    XGModelVersionRecord,
    XGPredictionRecord,
)
from cbp.xg.features import (
    ShotFeatureAuditReport,
    audit_optional_shot_descriptors,
    build_shot_features,
    extract_shot_target,
    filter_valid_offensive_shots,
)
from cbp.xg.model import (
    AggregateEvaluationMetrics,
    BundleRegime,
    CalibrationMethod,
    MatchMetadataForXG,
    MatchXGRealized,
    ShotEstimatorProtocol,
    ShotEvaluationMetrics,
    ShotXGModel,
    TrainGoalRateBaseline,
    TrainTeamGoalAverageBaseline,
    XGModelBundleMetadata,
    aggregate_match_xg,
    evaluate_shot_predictions,
    evaluate_team_match_aggregation,
    save_xg_bundle,
)


class XGFeasibilityError(RuntimeError):
    """Erro levantado quando nenhum split ou bundle atende aos gates operacionais."""


@dataclass(frozen=True, slots=True)
class FeasibilityGateConfig:
    """Gates operacionais minimos para ajustar, calibrar e avaliar cada split de xG."""

    min_train_shots: int = 20
    min_train_positives: int = 1
    min_train_negatives: int = 1
    min_cal_shots: int = 10
    min_cal_positives: int = 1
    min_cal_negatives: int = 1
    min_eval_shots: int = 1
    calibration_tail_fraction: float = 0.20
    min_overall_coverage_rate: float = 0.0


@dataclass(frozen=True, slots=True)
class FoldExecutionReport:
    """Resultado de um fold temporal OOF (executado ou excluido por gate)."""

    fold_id: str
    status: str  # "ok" | "excluded"
    reason: str | None
    train_cutoff_utc: str
    calibration_cutoff_utc: str | None
    eval_start_utc: str
    eval_end_utc: str
    n_base_train_matches: int
    n_cal_matches: int
    n_eval_matches: int
    n_base_train_shots: int
    n_cal_shots: int
    n_eval_shots: int
    audit_report: ShotFeatureAuditReport | None
    shot_metrics: ShotEvaluationMetrics | None
    aggregate_metrics: AggregateEvaluationMetrics | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "status": self.status,
            "reason": self.reason,
            "train_cutoff_utc": self.train_cutoff_utc,
            "calibration_cutoff_utc": self.calibration_cutoff_utc,
            "eval_start_utc": self.eval_start_utc,
            "eval_end_utc": self.eval_end_utc,
            "n_base_train_matches": self.n_base_train_matches,
            "n_cal_matches": self.n_cal_matches,
            "n_eval_matches": self.n_eval_matches,
            "n_base_train_shots": self.n_base_train_shots,
            "n_cal_shots": self.n_cal_shots,
            "n_eval_shots": self.n_eval_shots,
            "audit_report": self.audit_report.to_dict() if self.audit_report else None,
            "shot_metrics": self.shot_metrics.to_dict() if self.shot_metrics else None,
            "aggregate_metrics": self.aggregate_metrics.to_dict() if self.aggregate_metrics else None,
        }


@dataclass(frozen=True, slots=True)
class OOFShotPrediction:
    """Previsao OOF individual por chute com metadados temporais completos."""

    shot_id: str
    match_id: str
    fold_id: str
    cutoff: str
    xg_prob: float
    raw_score: float
    predicted_at: datetime


@dataclass(frozen=True, slots=True)
class TemporalOOFXGResult:
    """Resultado completo da geracao de xG historico OOF no periodo de desenvolvimento."""

    model_version: str
    calibration_method: CalibrationMethod
    n_total_dev_matches: int
    n_quarantined_matches: int
    n_covered_oof_matches: int
    n_excluded_warmup_matches: int
    n_excluded_gate_matches: int
    oof_coverage_rate: float
    excluded_warmup_match_ids: tuple[str, ...]
    excluded_quarantined_match_ids: tuple[str, ...]
    excluded_gate_match_ids: tuple[str, ...]
    fold_reports: tuple[FoldExecutionReport, ...]
    oof_shot_predictions: tuple[OOFShotPrediction, ...]
    match_xg_realized: tuple[MatchXGRealized, ...]
    overall_shot_metrics: ShotEvaluationMetrics | None
    overall_aggregate_metrics: AggregateEvaluationMetrics | None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "calibration_method": self.calibration_method,
            "n_total_dev_matches": self.n_total_dev_matches,
            "n_quarantined_matches": self.n_quarantined_matches,
            "n_covered_oof_matches": self.n_covered_oof_matches,
            "n_excluded_warmup_matches": self.n_excluded_warmup_matches,
            "n_excluded_gate_matches": self.n_excluded_gate_matches,
            "oof_coverage_rate": self.oof_coverage_rate,
            "excluded_warmup_match_ids": list(self.excluded_warmup_match_ids),
            "excluded_quarantined_match_ids": list(self.excluded_quarantined_match_ids),
            "excluded_gate_match_ids": list(self.excluded_gate_match_ids),
            "n_folds_total": len(self.fold_reports),
            "n_folds_ok": sum(1 for f in self.fold_reports if f.status == "ok"),
            "overall_shot_metrics": (
                self.overall_shot_metrics.to_dict() if self.overall_shot_metrics else None
            ),
            "overall_aggregate_metrics": (
                self.overall_aggregate_metrics.to_dict() if self.overall_aggregate_metrics else None
            ),
            "folds": [f.to_dict() for f in self.fold_reports],
        }


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _split_train_into_base_and_cal(
    ordered_train_matches: Sequence[MatchMetadataForXG],
    *,
    cal_tail_fraction: float,
) -> tuple[list[MatchMetadataForXG], list[MatchMetadataForXG]]:
    """Divide partidas de treino em (base_train, cal_block) sem dividir `kickoff_utc` iguais.

    Garante `max(kickoff[base_train]) < min(kickoff[cal_block])`.
    """
    if not ordered_train_matches:
        return [], []
    if not (0.0 < cal_tail_fraction < 1.0):
        raise ValueError("cal_tail_fraction deve estar no intervalo (0, 1).")

    groups_map: dict[datetime, list[MatchMetadataForXG]] = defaultdict(list)
    for m in ordered_train_matches:
        groups_map[m.kickoff_utc].append(m)
    groups = [(ts, groups_map[ts]) for ts in sorted(groups_map)]
    if len(groups) < 2:
        return list(ordered_train_matches), []

    target_cal = max(1, math.ceil(len(ordered_train_matches) * cal_tail_fraction))
    selected_cal_indices: set[int] = set()
    acc = 0
    for idx in range(len(groups) - 1, 0, -1):  # deixa ao menos grupo 0 para base_train
        selected_cal_indices.add(idx)
        acc += len(groups[idx][1])
        if acc >= target_cal:
            break

    base_train: list[MatchMetadataForXG] = []
    cal_block: list[MatchMetadataForXG] = []
    for idx, (_, grp) in enumerate(groups):
        if idx in selected_cal_indices:
            cal_block.extend(grp)
        else:
            base_train.extend(grp)

    if base_train and cal_block:
        if max(m.kickoff_utc for m in base_train) >= min(m.kickoff_utc for m in cal_block):
            raise TemporalSplitError(
                "Violacao de ordem temporal entre base_train e bloco de calibracao."
            )
    return base_train, cal_block


def _collect_match_shots(
    match_ids: Iterable[str],
    shots_by_match: Mapping[str, list[Shot]],
    *,
    quarantined_match_ids: frozenset[str],
) -> tuple[list[Shot], list[Shot]]:
    """Retorna `(context_shots, valid_offensive_shots)` ordenados por `(match_id, ordem, shot_id)`."""
    context: list[Shot] = []
    for mid in match_ids:
        if mid in quarantined_match_ids:
            continue
        context.extend(sorted(shots_by_match.get(mid, ()), key=lambda s: (s.ordem, s.shot_id)))
    valid = filter_valid_offensive_shots(context, quarantined_match_ids=quarantined_match_ids)
    return context, valid


def _team_match_goal_counts(
    matches: Sequence[MatchMetadataForXG],
    valid_shots: Sequence[Shot],
) -> list[float]:
    """Conta gols ofensivos validos por (match_id, team_id) para cada lado da partida."""
    goals_map: dict[tuple[str, str], int] = defaultdict(int)
    for shot in valid_shots:
        if shot.result is ShotResult.GOAL:
            goals_map[(shot.match_id, shot.team_id)] += 1

    counts: list[float] = []
    for m in matches:
        counts.append(float(goals_map[(m.match_id, m.mandante_id)]))
        counts.append(float(goals_map[(m.match_id, m.visitante_id)]))
    return counts


def _check_split_feasibility(
    y_base: np.ndarray,
    y_cal: np.ndarray,
    n_eval_shots: int,
    gates: FeasibilityGateConfig,
) -> tuple[bool, str | None]:
    n_base = int(len(y_base))
    pos_base = int(np.sum(y_base == 1))
    neg_base = int(np.sum(y_base == 0))
    if n_base < gates.min_train_shots:
        return False, f"train_shots_insuficientes:{n_base}<{gates.min_train_shots}"
    if pos_base < gates.min_train_positives or neg_base < gates.min_train_negatives:
        return False, f"train_classe_unica:pos={pos_base},neg={neg_base}"

    n_cal = int(len(y_cal))
    pos_cal = int(np.sum(y_cal == 1))
    neg_cal = int(np.sum(y_cal == 0))
    if n_cal < gates.min_cal_shots:
        return False, f"cal_shots_insuficientes:{n_cal}<{gates.min_cal_shots}"
    if pos_cal < gates.min_cal_positives or neg_cal < gates.min_cal_negatives:
        return False, f"cal_classe_unica:pos={pos_cal},neg={neg_cal}"

    if n_eval_shots < gates.min_eval_shots:
        return False, f"eval_shots_insuficientes:{n_eval_shots}<{gates.min_eval_shots}"
    return True, None


def _default_model_factory(
    calibration_method: CalibrationMethod,
    xgb_params: Mapping[str, Any] | None,
) -> ShotEstimatorProtocol:
    return ShotXGModel(calibration_method=calibration_method, xgb_params=xgb_params)


def generate_temporal_oof_xg(
    matches: Sequence[MatchMetadataForXG],
    shots: Sequence[Shot],
    *,
    harness: WalkForwardHarness | None = None,
    quarantined_match_ids: frozenset[str] | set[str] = frozenset(),
    model_version: str = "xg_xgb_oof_v1",
    calibration_method: CalibrationMethod = "isotonic",
    xgb_params: Mapping[str, Any] | None = None,
    include_assisted_if_audited: bool = True,
    gates: FeasibilityGateConfig | None = None,
    include_warmup_in_train: bool = True,
    model_factory: Callable[[], ShotEstimatorProtocol] | None = None,
    dev_mode: bool = True,
) -> TemporalOOFXGResult:
    """Gera previsoes historicas OOF de xG com separacao temporal estrita por bloco.

    Regras aplicadas:
    - Exclui partidas em quarentena do treino, calibracao e avaliacao.
    - Bloqueia uso da temporada de teste final (2026) no desenvolvimento.
    - Para cada fold externo do `WalkForwardHarness`:
      1. Divide `fold.train_match_ids` cronologicamente em `base_train` e `cal_block`
         sem dividir horarios iguais, garantindo `base_train < cal_block <= cutoff < eval`.
      2. Audita `assisted` exclusivamente em `base_train`.
      3. Verifica gates de viabilidade (ambas as classes em base_train e cal_block).
      4. Ajusta modelo base em `base_train`, calibrador em `cal_block` e prediz `eval`.
    - Partidas anteriores ao primeiro fold viavel ficam em `excluded_warmup_match_ids`
      e NUNCA recebem previsoes in-sample.
    """
    wf = harness or WalkForwardHarness()
    gate_cfg = gates or FeasibilityGateConfig()
    quarantined = frozenset(quarantined_match_ids)
    test_seasons = set(wf.config.final_test_seasons)

    # Filtra partidas nao quarentenadas para construcao dos splits
    eligible_matches = [m for m in matches if m.match_id not in quarantined]
    if dev_mode:
        # Remove 2026 silenciosamente se presente no dump, mas NUNCA permite entrar no dev pool
        dev_and_warmup_matches = [m for m in eligible_matches if m.season not in test_seasons]
    else:
        dev_and_warmup_matches = eligible_matches

    by_match_id = {m.match_id: m for m in dev_and_warmup_matches}
    match_teams = {m.match_id: (m.mandante_id, m.visitante_id) for m in dev_and_warmup_matches}

    temporal_records = [
        TemporalMatchRecord(
            match_id=m.match_id,
            season=m.season,
            kickoff_utc=m.kickoff_utc,
        )
        for m in dev_and_warmup_matches
    ]
    partition = wf.partition(temporal_records)
    outer_folds = wf.outer_folds(
        temporal_records, include_warmup_in_train=include_warmup_in_train
    )

    # Mapeia chutes por partida
    shots_by_match: dict[str, list[Shot]] = defaultdict(list)
    for shot in shots:
        shots_by_match[shot.match_id].append(shot)

    # Identifica todas as partidas de desenvolvimento (dev_oof_pool + calibration_p1)
    # Note: outer_folds cobre o dev_oof_pool; tambem podemos avaliar calibration_p1 via
    # calibration_fit_split como um bloco OOF adicional estritamente posterior!
    all_eval_folds: list[TemporalFold] = list(outer_folds)
    cal_p1_split = wf.calibration_fit_split(
        temporal_records, include_warmup_in_train=include_warmup_in_train
    )
    if cal_p1_split is not None:
        all_eval_folds.append(cal_p1_split)

    dev_target_ids = {m.match_id for m in partition.development_oof_pool} | {
        m.match_id for m in partition.calibration_p1_matches
    }
    quarantined_dev_ids = sorted(
        m.match_id
        for m in matches
        if m.match_id in quarantined and m.season in set(wf.config.development_seasons)
    )

    fold_reports: list[FoldExecutionReport] = []
    oof_shot_preds: list[OOFShotPrediction] = []
    covered_match_ids: set[str] = set()
    excluded_gate_match_ids: set[str] = set()
    oof_eval_y_all: list[int] = []
    oof_eval_p_all: list[float] = []
    oof_eval_base_p_all: list[float] = []
    oof_agg_xg_all: list[float] = []
    oof_agg_goals_all: list[float] = []
    oof_agg_base_all: list[float] = []
    all_realized_matches: list[MatchXGRealized] = []

    now = _utc_now()

    for fold in all_eval_folds:
        # Invariante defensiva: nenhuma partida de 2026 pode entrar em treino ou validacao
        for mid in (*fold.train_match_ids, *fold.val_match_ids):
            if by_match_id[mid].season in test_seasons:
                raise TemporalSplitError(
                    f"Vazamento de teste final detectado no fold {fold.fold_id}: partida {mid} "
                    f"(temporada {by_match_id[mid].season})."
                )

        train_meta = sorted(
            (by_match_id[mid] for mid in fold.train_match_ids),
            key=lambda m: (m.kickoff_utc, m.match_id),
        )
        eval_meta = sorted(
            (by_match_id[mid] for mid in fold.val_match_ids),
            key=lambda m: (m.kickoff_utc, m.match_id),
        )

        base_meta, cal_meta = _split_train_into_base_and_cal(
            train_meta, cal_tail_fraction=gate_cfg.calibration_tail_fraction
        )

        base_ctx, base_valid = _collect_match_shots(
            [m.match_id for m in base_meta], shots_by_match, quarantined_match_ids=quarantined
        )
        cal_ctx, cal_valid = _collect_match_shots(
            [m.match_id for m in cal_meta], shots_by_match, quarantined_match_ids=quarantined
        )
        eval_ctx, eval_valid = _collect_match_shots(
            [m.match_id for m in eval_meta], shots_by_match, quarantined_match_ids=quarantined
        )

        y_base = np.asarray([extract_shot_target(s) for s in base_valid], dtype=np.int64)
        y_cal = np.asarray([extract_shot_target(s) for s in cal_valid], dtype=np.int64)
        y_eval = np.asarray([extract_shot_target(s) for s in eval_valid], dtype=np.int64)

        ok, fail_reason = _check_split_feasibility(y_base, y_cal, len(eval_valid), gate_cfg)
        if not ok:
            excluded_gate_match_ids.update(m.match_id for m in eval_meta)
            fold_reports.append(
                FoldExecutionReport(
                    fold_id=fold.fold_id,
                    status="excluded",
                    reason=fail_reason,
                    train_cutoff_utc=fold.train_cutoff_utc.isoformat(),
                    calibration_cutoff_utc=(
                        max(m.kickoff_utc for m in cal_meta).isoformat() if cal_meta else None
                    ),
                    eval_start_utc=fold.val_start_utc.isoformat(),
                    eval_end_utc=fold.val_end_utc.isoformat(),
                    n_base_train_matches=len(base_meta),
                    n_cal_matches=len(cal_meta),
                    n_eval_matches=len(eval_meta),
                    n_base_train_shots=len(base_valid),
                    n_cal_shots=len(cal_valid),
                    n_eval_shots=len(eval_valid),
                    audit_report=None,
                    shot_metrics=None,
                    aggregate_metrics=None,
                )
            )
            continue

        # Auditoria de descritores opcionais exclusivamente em base_train
        audit = audit_optional_shot_descriptors(
            base_valid, quarantined_match_ids=quarantined
        )
        use_assisted = bool(include_assisted_if_audited and audit.assisted_allowed)

        X_base = build_shot_features(
            base_valid,
            context_shots=base_ctx,
            match_teams=match_teams,
            include_assisted=use_assisted,
            audit_report=audit,
        )
        X_cal = build_shot_features(
            cal_valid,
            context_shots=cal_ctx,
            match_teams=match_teams,
            include_assisted=use_assisted,
            audit_report=audit,
        )
        X_eval = build_shot_features(
            eval_valid,
            context_shots=eval_ctx,
            match_teams=match_teams,
            include_assisted=use_assisted,
            audit_report=audit,
        )

        # Baselines ajustados exclusivamente no treino anterior ao bloco avaliado
        train_all_y = np.concatenate([y_base, y_cal])
        shot_baseline = TrainGoalRateBaseline().fit(train_all_y)
        team_goal_baseline = TrainTeamGoalAverageBaseline().fit(
            _team_match_goal_counts([*base_meta, *cal_meta], [*base_valid, *cal_valid])
        )

        estimator = (
            model_factory()
            if model_factory is not None
            else _default_model_factory(calibration_method, xgb_params)
        )
        estimator.fit_base(X_base, y_base)
        estimator.fit_calibrator(X_cal, y_cal)

        raw_eval = estimator.predict_raw_proba(X_eval)
        cal_eval = estimator.predict_proba(X_eval)

        cutoff_iso = fold.train_cutoff_utc.isoformat()
        cal_cutoff_iso = max(m.kickoff_utc for m in cal_meta).isoformat()

        fold_shot_prob_map: dict[str, float] = {}
        for shot, p_cal, p_raw in zip(eval_valid, cal_eval, raw_eval, strict=True):
            p_f = float(p_cal)
            r_f = float(p_raw)
            fold_shot_prob_map[shot.shot_id] = p_f
            oof_shot_preds.append(
                OOFShotPrediction(
                    shot_id=shot.shot_id,
                    match_id=shot.match_id,
                    fold_id=fold.fold_id,
                    cutoff=cutoff_iso,
                    xg_prob=p_f,
                    raw_score=r_f,
                    predicted_at=now,
                )
            )

        shot_metrics = evaluate_shot_predictions(
            y_eval, cal_eval, train_baseline=shot_baseline
        )

        fold_realized = aggregate_match_xg(
            eval_meta,
            eval_valid,
            fold_shot_prob_map,
            model_version=model_version,
            cutoff=cutoff_iso,
            is_oof=True,
            fold_id=fold.fold_id,
            quarantined_match_ids=quarantined,
        )

        fold_xg_vec: list[float] = []
        fold_goals_vec: list[float] = []
        for rm in fold_realized:
            fold_xg_vec.extend([rm.xg_home, rm.xg_away])
            fold_goals_vec.extend([float(rm.goals_home_offensive), float(rm.goals_away_offensive)])

        agg_metrics = evaluate_team_match_aggregation(
            fold_xg_vec, fold_goals_vec, train_goal_avg_baseline=team_goal_baseline
        )

        covered_match_ids.update(m.match_id for m in eval_meta)
        oof_eval_y_all.extend(int(v) for v in y_eval)
        oof_eval_p_all.extend(float(v) for v in cal_eval)
        oof_eval_base_p_all.extend(float(v) for v in shot_baseline.predict_proba(len(y_eval)))
        oof_agg_xg_all.extend(fold_xg_vec)
        oof_agg_goals_all.extend(fold_goals_vec)
        oof_agg_base_all.extend(float(v) for v in team_goal_baseline.predict(len(fold_goals_vec)))
        all_realized_matches.extend(fold_realized)

        fold_reports.append(
            FoldExecutionReport(
                fold_id=fold.fold_id,
                status="ok",
                reason=None,
                train_cutoff_utc=cutoff_iso,
                calibration_cutoff_utc=cal_cutoff_iso,
                eval_start_utc=fold.val_start_utc.isoformat(),
                eval_end_utc=fold.val_end_utc.isoformat(),
                n_base_train_matches=len(base_meta),
                n_cal_matches=len(cal_meta),
                n_eval_matches=len(eval_meta),
                n_base_train_shots=len(base_valid),
                n_cal_shots=len(cal_valid),
                n_eval_shots=len(eval_valid),
                audit_report=audit,
                shot_metrics=shot_metrics,
                aggregate_metrics=agg_metrics,
            )
        )

    # Recalcula xg_chain acumulado sobre todas as partidas OOF cobertas em ordem cronologica
    if covered_match_ids:
        covered_matches_ordered = sorted(
            (by_match_id[mid] for mid in covered_match_ids),
            key=lambda m: (m.kickoff_utc, m.match_id),
        )
        oof_prob_by_shot = {p.shot_id: p.xg_prob for p in oof_shot_preds}
        fold_by_match = {rm.match_id: (rm.fold_id, rm.cutoff) for rm in all_realized_matches}
        covered_valid_shots = filter_valid_offensive_shots(
            [s for mid in covered_match_ids for s in shots_by_match.get(mid, ())],
            quarantined_match_ids=quarantined,
        )
        # Re-agrega com cadeia por temporada preservando fold_id/cutoff de cada partida
        chained = aggregate_match_xg(
            covered_matches_ordered,
            covered_valid_shots,
            oof_prob_by_shot,
            model_version=model_version,
            cutoff="oof_per_fold",
            is_oof=True,
            fold_id="oof",
            quarantined_match_ids=quarantined,
        )
        all_realized_matches = [
            MatchXGRealized(
                match_id=rm.match_id,
                season=rm.season,
                kickoff_utc=rm.kickoff_utc,
                mandante_id=rm.mandante_id,
                visitante_id=rm.visitante_id,
                xg_home=rm.xg_home,
                xg_away=rm.xg_away,
                xg_diff=rm.xg_diff,
                n_valid_shots_home=rm.n_valid_shots_home,
                n_valid_shots_away=rm.n_valid_shots_away,
                goals_home_offensive=rm.goals_home_offensive,
                goals_away_offensive=rm.goals_away_offensive,
                xg_chain_home=rm.xg_chain_home,
                xg_chain_away=rm.xg_chain_away,
                xg_chain_before_home=rm.xg_chain_before_home,
                xg_chain_before_away=rm.xg_chain_before_away,
                model_version=model_version,
                cutoff=fold_by_match[rm.match_id][1],
                is_oof=True,
                fold_id=fold_by_match[rm.match_id][0],
            )
            for rm in chained
        ]

    # Partidas de desenvolvimento sem cobertura OOF:
    # - warmup insuficiente (nao estavam em nenhum fold de avaliacao)
    # - excluidas por gate de viabilidade
    excluded_warmup_ids = sorted(
        dev_target_ids - covered_match_ids - excluded_gate_match_ids
    )
    excluded_gate_ids = sorted(excluded_gate_match_ids)

    n_total_dev = len(dev_target_ids) + len(quarantined_dev_ids)
    coverage_rate = (len(covered_match_ids) / len(dev_target_ids)) if dev_target_ids else 0.0

    overall_shot_metrics: ShotEvaluationMetrics | None = None
    overall_agg_metrics: AggregateEvaluationMetrics | None = None
    if oof_eval_y_all:
        # Para o agregado global OOF, usa a media das predicoes do baseline por fold
        # (cada fold teve seu proprio baseline treinado apenas no passado)
        from cbp.xg.model import binary_brier_score, binary_ece, binary_log_loss

        y_arr = np.asarray(oof_eval_y_all, dtype=np.int64)
        p_arr = np.asarray(oof_eval_p_all, dtype=np.float64)
        bp_arr = np.asarray(oof_eval_base_p_all, dtype=np.float64)
        ece_det = binary_ece(y_arr, p_arr)
        base_ece = binary_ece(y_arr, bp_arr)
        overall_shot_metrics = ShotEvaluationMetrics(
            n_shots=int(len(y_arr)),
            n_goals=int(np.sum(y_arr)),
            observed_goal_rate=float(np.mean(y_arr)),
            log_loss=binary_log_loss(y_arr, p_arr),
            brier_score=binary_brier_score(y_arr, p_arr),
            ece=ece_det.ece,
            ece_detail=ece_det,
            baseline_goal_rate=float(np.mean(bp_arr)),
            baseline_log_loss=binary_log_loss(y_arr, bp_arr),
            baseline_brier_score=binary_brier_score(y_arr, bp_arr),
            baseline_ece=base_ece.ece,
        )

        xg_arr = np.asarray(oof_agg_xg_all, dtype=np.float64)
        g_arr = np.asarray(oof_agg_goals_all, dtype=np.float64)
        bg_arr = np.asarray(oof_agg_base_all, dtype=np.float64)
        overall_agg_metrics = AggregateEvaluationMetrics(
            n_team_matches=int(len(g_arr)),
            mae_xg_vs_goals=float(np.mean(np.abs(xg_arr - g_arr))),
            baseline_mean_goals=float(np.mean(bg_arr)),
            baseline_mae_goals=float(np.mean(np.abs(bg_arr - g_arr))),
            total_xg=float(np.sum(xg_arr)),
            total_goals=float(np.sum(g_arr)),
            bias_xg_minus_goals=float(np.mean(xg_arr - g_arr)),
        )

    if coverage_rate < gate_cfg.min_overall_coverage_rate:
        raise XGFeasibilityError(
            f"Cobertura OOF ({coverage_rate:.3f}) abaixo do minimo exigido "
            f"({gate_cfg.min_overall_coverage_rate:.3f})."
        )

    return TemporalOOFXGResult(
        model_version=model_version,
        calibration_method=calibration_method,
        n_total_dev_matches=n_total_dev,
        n_quarantined_matches=len(quarantined_dev_ids),
        n_covered_oof_matches=len(covered_match_ids),
        n_excluded_warmup_matches=len(excluded_warmup_ids),
        n_excluded_gate_matches=len(excluded_gate_ids),
        oof_coverage_rate=coverage_rate,
        excluded_warmup_match_ids=tuple(excluded_warmup_ids),
        excluded_quarantined_match_ids=tuple(quarantined_dev_ids),
        excluded_gate_match_ids=tuple(excluded_gate_ids),
        fold_reports=tuple(fold_reports),
        oof_shot_predictions=tuple(oof_shot_preds),
        match_xg_realized=tuple(all_realized_matches),
        overall_shot_metrics=overall_shot_metrics,
        overall_aggregate_metrics=overall_agg_metrics,
    )


def train_frozen_xg_bundle(
    matches: Sequence[MatchMetadataForXG],
    shots: Sequence[Shot],
    *,
    regime: BundleRegime,
    harness: WalkForwardHarness | None = None,
    quarantined_match_ids: frozenset[str] | set[str] = frozenset(),
    model_version: str | None = None,
    calibration_method: CalibrationMethod = "isotonic",
    xgb_params: Mapping[str, Any] | None = None,
    include_assisted_if_audited: bool = True,
    gates: FeasibilityGateConfig | None = None,
    parser_version: str | None = None,
    bundle_dir: Path | str | None = None,
) -> tuple[ShotXGModel, XGModelBundleMetadata]:
    """Treina e calibra um bundle congelado de xG seguindo um dos dois regimes da §14.

    - `pre_p1_calibration`: usa apenas partidas estritamente anteriores ao bloco reservado
      de calibracao de P1 (respeitando `gap_days`). Nunca ve calibracao P1 nem 2026.
    - `full_dev_2025`: usa todo o periodo de desenvolvimento ate o fim de 2025
      (warmup + dev_oof_pool + calibration_p1). Nunca ve 2026.
    """
    if regime not in ("pre_p1_calibration", "full_dev_2025"):
        raise ValueError(f"Regime invalido: {regime!r}.")

    wf = harness or WalkForwardHarness()
    gate_cfg = gates or FeasibilityGateConfig()
    quarantined = frozenset(quarantined_match_ids)
    test_seasons = set(wf.config.final_test_seasons)

    eligible = [
        m for m in matches if m.match_id not in quarantined and m.season not in test_seasons
    ]
    by_id = {m.match_id: m for m in eligible}
    match_teams = {m.match_id: (m.mandante_id, m.visitante_id) for m in eligible}
    records = [
        TemporalMatchRecord(match_id=m.match_id, season=m.season, kickoff_utc=m.kickoff_utc)
        for m in eligible
    ]
    partition = wf.partition(records)

    if regime == "pre_p1_calibration":
        cal_split = wf.calibration_fit_split(records, include_warmup_in_train=True)
        if cal_split is not None:
            pool_meta = sorted(
                (by_id[mid] for mid in cal_split.train_match_ids),
                key=lambda m: (m.kickoff_utc, m.match_id),
            )
        else:
            pool_meta = sorted(
                (by_id[r.match_id] for r in (*partition.warmup_matches, *partition.development_oof_pool)),
                key=lambda m: (m.kickoff_utc, m.match_id),
            )
    else:
        pool_records = (
            *partition.warmup_matches,
            *partition.development_oof_pool,
            *partition.calibration_p1_matches,
        )
        pool_meta = sorted(
            (by_id[r.match_id] for r in pool_records),
            key=lambda m: (m.kickoff_utc, m.match_id),
        )

    if not pool_meta:
        raise XGFeasibilityError(f"Sem partidas elegiveis para treinar bundle '{regime}'.")

    for m in pool_meta:
        if m.season in test_seasons:
            raise TemporalSplitError(
                f"Temporada de teste final {m.season} proibida no bundle '{regime}'."
            )

    shots_by_match: dict[str, list[Shot]] = defaultdict(list)
    for shot in shots:
        shots_by_match[shot.match_id].append(shot)

    base_meta, cal_meta = _split_train_into_base_and_cal(
        pool_meta, cal_tail_fraction=gate_cfg.calibration_tail_fraction
    )
    base_ctx, base_valid = _collect_match_shots(
        [m.match_id for m in base_meta], shots_by_match, quarantined_match_ids=quarantined
    )
    cal_ctx, cal_valid = _collect_match_shots(
        [m.match_id for m in cal_meta], shots_by_match, quarantined_match_ids=quarantined
    )

    y_base = np.asarray([extract_shot_target(s) for s in base_valid], dtype=np.int64)
    y_cal = np.asarray([extract_shot_target(s) for s in cal_valid], dtype=np.int64)
    ok, fail_reason = _check_split_feasibility(y_base, y_cal, 1, gate_cfg)
    if not ok:
        raise XGFeasibilityError(
            f"Bundle '{regime}' reprovado nos gates de viabilidade: {fail_reason}."
        )

    audit = audit_optional_shot_descriptors(base_valid, quarantined_match_ids=quarantined)
    use_assisted = bool(include_assisted_if_audited and audit.assisted_allowed)

    X_base = build_shot_features(
        base_valid,
        context_shots=base_ctx,
        match_teams=match_teams,
        include_assisted=use_assisted,
        audit_report=audit,
    )
    X_cal = build_shot_features(
        cal_valid,
        context_shots=cal_ctx,
        match_teams=match_teams,
        include_assisted=use_assisted,
        audit_report=audit,
    )

    model = ShotXGModel(calibration_method=calibration_method, xgb_params=xgb_params)
    model.fit_base(X_base, y_base)
    model.fit_calibrator(X_cal, y_cal)

    resolved_version = model_version or f"xg_xgb_{regime}_v1"
    training_cutoff = max(m.kickoff_utc for m in base_meta).isoformat()
    calibration_cutoff = max(m.kickoff_utc for m in cal_meta).isoformat()
    metadata = XGModelBundleMetadata(
        model_version=resolved_version,
        regime=regime,
        training_cutoff=training_cutoff,
        calibration_cutoff=calibration_cutoff,
        calibration_method=calibration_method,
        include_assisted=use_assisted,
        feature_columns=model.feature_columns,
        parser_version=parser_version,
        created_at=_utc_now().isoformat(),
        n_train_shots=len(base_valid),
        n_cal_shots=len(cal_valid),
        audit_report=audit.to_dict(),
    )

    if bundle_dir is not None:
        save_xg_bundle(bundle_dir, model, metadata)

    return model, metadata


def persist_oof_xg_to_store(
    repo: StoreRepository,
    result: TemporalOOFXGResult,
    *,
    parser_version: str | None = None,
    artifact_path: str | None = None,
) -> int:
    """Registra versao OOF e persiste previsoes OOF por chute no SQLite."""
    now = _utc_now()
    max_cutoff = (
        max(p.cutoff for p in result.oof_shot_predictions)
        if result.oof_shot_predictions
        else now.isoformat()
    )
    repo.register_xg_model_version(
        XGModelVersionRecord(
            model_version=result.model_version,
            training_cutoff=max_cutoff,
            created_at=now,
            parser_version=parser_version,
            calibration_method=result.calibration_method,
            artifact_path=artifact_path,
            metadata={
                "regime": "temporal_oof",
                "oof_coverage_rate": result.oof_coverage_rate,
                "n_covered_oof_matches": result.n_covered_oof_matches,
                "n_excluded_warmup_matches": result.n_excluded_warmup_matches,
                "n_quarantined_matches": result.n_quarantined_matches,
            },
        )
    )
    for pred in result.oof_shot_predictions:
        repo.upsert_xg_prediction(
            XGPredictionRecord(
                shot_id=pred.shot_id,
                match_id=pred.match_id,
                model_version=result.model_version,
                cutoff=pred.cutoff,
                is_oof=True,
                fold_id=pred.fold_id,
                xg_prob=pred.xg_prob,
                raw_score=pred.raw_score,
                predicted_at=pred.predicted_at,
            )
        )
    return len(result.oof_shot_predictions)


def persist_final_fit_xg_to_store(
    repo: StoreRepository,
    model: ShotXGModel,
    metadata: XGModelBundleMetadata,
    target_matches: Sequence[MatchMetadataForXG],
    shots: Sequence[Shot],
    *,
    quarantined_match_ids: frozenset[str] | set[str] = frozenset(),
    artifact_path: str | None = None,
) -> int:
    """Registra bundle congelado e persiste previsoes `is_oof=False` sem sobrescrever OOF."""
    now = _utc_now()
    repo.register_xg_model_version(
        XGModelVersionRecord(
            model_version=metadata.model_version,
            training_cutoff=metadata.calibration_cutoff,
            created_at=now,
            parser_version=metadata.parser_version,
            calibration_method=metadata.calibration_method,
            artifact_path=artifact_path,
            metadata=metadata.to_dict(),
        )
    )

    quarantined = frozenset(quarantined_match_ids)
    shots_by_match: dict[str, list[Shot]] = defaultdict(list)
    for shot in shots:
        shots_by_match[shot.match_id].append(shot)

    match_teams = {m.match_id: (m.mandante_id, m.visitante_id) for m in target_matches}
    ctx_shots, valid_shots = _collect_match_shots(
        [m.match_id for m in target_matches], shots_by_match, quarantined_match_ids=quarantined
    )
    if not valid_shots:
        return 0

    X = build_shot_features(
        valid_shots,
        context_shots=ctx_shots,
        match_teams=match_teams,
        include_assisted=metadata.include_assisted,
    )
    raw_probs = model.predict_raw_proba(X)
    cal_probs = model.predict_proba(X)

    for shot, p_cal, p_raw in zip(valid_shots, cal_probs, raw_probs, strict=True):
        repo.upsert_xg_prediction(
            XGPredictionRecord(
                shot_id=shot.shot_id,
                match_id=shot.match_id,
                model_version=metadata.model_version,
                cutoff=metadata.calibration_cutoff,
                is_oof=False,
                fold_id=metadata.regime,
                xg_prob=float(p_cal),
                raw_score=float(p_raw),
                predicted_at=now,
            )
        )
    return len(valid_shots)


def load_dataset_from_store(
    repo: StoreRepository,
    *,
    source: str | None = None,
    allowed_seasons: Sequence[int] | None = None,
    exclude_seasons: Sequence[int] = (2026,),
) -> tuple[list[MatchMetadataForXG], list[Shot], frozenset[str]]:
    """Carrega partidas, chutes e IDs em quarentena diretamente do SQLite."""
    conn = repo.db.connect()
    excl = set(exclude_seasons)
    allowed = {int(v) for v in allowed_seasons} if allowed_seasons is not None else None
    season_sql = "1=1" if allowed is None else "season IN (" + (",".join(str(v) for v in sorted(allowed)) or "NULL") + ")"
    if excl:
        season_sql += " AND season NOT IN (" + ",".join(str(int(v)) for v in sorted(excl)) + ")"
    allowed_ids_sql = f"SELECT id FROM matches WHERE {season_sql}"

    match_rows = conn.execute(
        f"""
        SELECT id, season, data_hora, mandante_id, visitante_id, placar_m, placar_v, status
        FROM matches
        WHERE data_hora IS NOT NULL AND {season_sql}
        ORDER BY data_hora, id
        """
    ).fetchall()

    matches: list[MatchMetadataForXG] = []
    match_ids: list[str] = []
    for row in match_rows:
        season = int(row["season"])
        if season in excl:
            continue
        if allowed is not None and season not in allowed:
            continue
        if row["status"] != MatchStatus.FINALIZADO.value:
            continue
        kickoff = datetime.fromisoformat(str(row["data_hora"]))
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        matches.append(
            MatchMetadataForXG(
                match_id=str(row["id"]),
                season=season,
                kickoff_utc=kickoff.astimezone(timezone.utc),
                mandante_id=str(row["mandante_id"]),
                visitante_id=str(row["visitante_id"]),
                placar_m=int(row["placar_m"]) if row["placar_m"] is not None else None,
                placar_v=int(row["placar_v"]) if row["placar_v"] is not None else None,
            )
        )
        match_ids.append(str(row["id"]))

    # Determina partidas em quarentena pelo ultimo parser_run por partida (e fonte se informada)
    if source is not None:
        pr_rows = conn.execute(
            f"""
            SELECT match_id, status
            FROM parser_runs
            WHERE source = ? AND match_id IN ({allowed_ids_sql})
            ORDER BY processed_at ASC, run_id ASC
            """,
            (source,),
        ).fetchall()
    else:
        pr_rows = conn.execute(
            f"""
            SELECT match_id, status
            FROM parser_runs
            WHERE match_id IN ({allowed_ids_sql})
            ORDER BY processed_at ASC, run_id ASC
            """
        ).fetchall()

    latest_status: dict[str, str] = {}
    for row in pr_rows:
        latest_status[str(row["match_id"])] = str(row["status"])
    quarantined = frozenset(mid for mid, st in latest_status.items() if st != "ok")

    shots: list[Shot] = []
    for mid in match_ids:
        shots.extend(repo.list_shots(match_id=mid, source=source, valid_only=False))

    return matches, shots, quarantined


# ---------------------------------------------------------------------------
# CLI de desenvolvimento (`python -m cbp.xg.train`)
# ---------------------------------------------------------------------------

app = typer.Typer(
    help="Treino temporal OOF e bundles congelados do modelo de xG por chute (R09)."
)


@app.command()
def main(
    db_path: Path | None = typer.Option(None, help="Caminho do SQLite (padrao: CBP_DB_PATH)."),
    artifacts_dir: Path | None = typer.Option(
        None, help="Diretorio de saida para bundles congelados (padrao: CBP_ARTIFACTS_DIR/xg)."
    ),
    splits_config: Path = typer.Option(
        DEFAULT_SPLITS_CONFIG_PATH, help="Arquivo JSON de configuracao temporal."
    ),
    calibration_method: str = typer.Option(
        "isotonic", help="Metodo de calibracao pos-hoc: 'isotonic' ou 'temperature'."
    ),
    model_version_prefix: str = typer.Option(
        "xg_xgb_v1", help="Prefixo de versao para OOF e bundles congelados."
    ),
    source: str | None = typer.Option(None, help="Filtrar chutes por fonte (ex: espn)."),
    persist: bool = typer.Option(
        False, help="Persistir previsoes OOF e registros de versao no SQLite."
    ),
    train_bundles: bool = typer.Option(
        True, help="Treinar e salvar bundles congelados (pre_p1_calibration e full_dev_2025)."
    ),
) -> None:
    """Executa treino OOF temporal de xG e (opcionalmente) bundles congelados em modo dev.

    A temporada de teste final (2026) e estritamente excluida em modo de desenvolvimento.
    """
    if calibration_method not in ("isotonic", "temperature"):
        raise typer.BadParameter("calibration_method deve ser 'isotonic' ou 'temperature'.")

    cfg = load_config()
    resolved_db = db_path or cfg.db_path
    resolved_artifacts = artifacts_dir or (cfg.artifacts_dir / "xg")

    split_cfg = load_temporal_split_config(splits_config)
    harness = WalkForwardHarness(split_cfg)

    db = SQLiteDatabase(resolved_db, auto_initialize=True)
    repo = StoreRepository(db)

    matches, shots, quarantined = load_dataset_from_store(
        repo,
        source=source,
        exclude_seasons=split_cfg.final_test_seasons,
    )

    oof_version = f"{model_version_prefix}_oof"
    result = generate_temporal_oof_xg(
        matches,
        shots,
        harness=harness,
        quarantined_match_ids=quarantined,
        model_version=oof_version,
        calibration_method=calibration_method,  # type: ignore[arg-type]
        dev_mode=True,
    )

    output: dict[str, Any] = {"oof": result.to_summary_dict(), "bundles": {}}

    if persist:
        n_saved = persist_oof_xg_to_store(repo, result)
        output["persisted_oof_predictions"] = n_saved

    if train_bundles:
        for regime in ("pre_p1_calibration", "full_dev_2025"):
            b_version = f"{model_version_prefix}_{regime}"
            b_dir = resolved_artifacts / b_version
            _, b_meta = train_frozen_xg_bundle(
                matches,
                shots,
                regime=regime,  # type: ignore[arg-type]
                harness=harness,
                quarantined_match_ids=quarantined,
                model_version=b_version,
                calibration_method=calibration_method,  # type: ignore[arg-type]
                bundle_dir=b_dir,
            )
            output["bundles"][regime] = {
                "path": str(b_dir),
                "metadata": b_meta.to_dict(),
            }

    typer.echo(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    app()


__all__ = [
    "FeasibilityGateConfig",
    "FoldExecutionReport",
    "OOFShotPrediction",
    "TemporalOOFXGResult",
    "XGFeasibilityError",
    "app",
    "generate_temporal_oof_xg",
    "load_dataset_from_store",
    "persist_final_fit_xg_to_store",
    "persist_oof_xg_to_store",
    "train_frozen_xg_bundle",
]
