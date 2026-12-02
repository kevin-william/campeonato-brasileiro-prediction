"""Treino walk-forward, tuning interno, bundle congelado e CLI de P3 (xG pre-jogo) (R18, §13).

Politica temporal obrigatoria:
- Desenvolvimento estritamente ate 2025 (`development_seasons`); 2026 (`final_test_seasons`)
  e bloqueado em modo de desenvolvimento (`FinalTestLeakageError`).
- Alvo supervisionado e exclusivamente xG realizado temporalmente fora da amostra
  (`is_oof=True`) produzido pelo modelo auxiliar de chutes (etapa 09), com versao e cutoff
  verificados (`xg_cutoff <= kickoff_utc`).
- Partidas sem alvo OOF valido (ou quarentenadas pelo parser) sao explicitamente excluidas
  e contabilizadas em `TargetCoverageReport`; NUNCA sao preenchidas com xG in-sample.
- Sem alvos OOF suficientes ou sem splits walk-forward viaveis, o treino P3 e bloqueado
  (`PreMatchXGFeasibilityError`).
- Tuning interno escolhe hiperparametros apenas em dobras temporais anteriores ao bloco
  avaliado; baselines historicos sao ajustados estritamente no treino de cada dobra.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer

from cbp.config import load_config
from cbp.domain import MatchStatus
from cbp.eval.walk_forward import (
    DEFAULT_SPLITS_CONFIG_PATH,
    InnerTuningConfig,
    TemporalFold,
    TemporalMatchRecord,
    TemporalSplitConfig,
    WalkForwardHarness,
    _build_expanding_folds,
    load_temporal_split_config,
)
from cbp.features.elo import AvailabilityPolicy, ensure_utc
from cbp.features.store import FeatureStore, FeatureStoreConfig
from cbp.features.tabular import TargetMatchSpec
from cbp.models.prematch_xg import (
    DEFAULT_P3_XGB_PARAMS,
    ChanceCreationDiagnosticReport,
    ConversionDiagnosticReport,
    DualSideEvaluationMetrics,
    PreMatchEstimatorProtocol,
    PreMatchXGBundleMetadata,
    PreMatchXGRegressor,
    PreMatchXGTarget,
    TrainHistoricalXGBaseline,
    build_p3_bundle_metadata,
    compute_chance_creation_diagnostics,
    compute_conversion_diagnostics,
    evaluate_prematch_xg,
    save_prematch_xg_bundle,
)
from cbp.store import SQLiteDatabase, StoreRepository


class PreMatchXGFeasibilityError(RuntimeError):
    """Erro levantado quando faltam alvos xG OOF validos ou splits walk-forward viaveis."""


class FinalTestLeakageError(ValueError):
    """Erro levantado ao tentar incluir temporadas de teste final (2026) no desenvolvimento."""


DEFAULT_P3_CANDIDATE_GRID: tuple[dict[str, Any], ...] = (
    {
        "objective": "reg:squarederror",
        "n_estimators": 80,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 5.0,
        "reg_lambda": 2.0,
    },
    {
        "objective": "reg:squarederror",
        "n_estimators": 120,
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 5.0,
        "reg_lambda": 2.0,
    },
    {
        "objective": "count:poisson",
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 5.0,
        "reg_lambda": 3.0,
    },
)


@dataclass(frozen=True, slots=True)
class PreMatchXGFeasibilityConfig:
    """Gates operacionais minimos para autorizar treino e avaliacao walk-forward de P3."""

    min_valid_oof_targets: int = 10
    min_target_coverage_rate: float = 0.0
    min_outer_folds: int = 1
    baseline_prior_strength: float = 0.0


@dataclass(frozen=True, slots=True)
class TargetCoverageReport:
    """Relatorio explicito de cobertura e exclusoes de alvos OOF xG no desenvolvimento."""

    xg_target_model_version: str
    n_total_dev_matches: int
    n_valid_oof_targets: int
    n_excluded_missing_oof: int
    n_excluded_quarantined: int
    n_excluded_invalid_provenance: int
    coverage_rate: float
    excluded_missing_oof_match_ids: tuple[str, ...]
    excluded_quarantined_match_ids: tuple[str, ...]
    excluded_invalid_provenance_match_ids: tuple[str, ...]
    by_season: dict[int, dict[str, Any]]
    by_target_stratum: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "xg_target_model_version": self.xg_target_model_version,
            "n_total_dev_matches": self.n_total_dev_matches,
            "n_valid_oof_targets": self.n_valid_oof_targets,
            "n_excluded_missing_oof": self.n_excluded_missing_oof,
            "n_excluded_quarantined": self.n_excluded_quarantined,
            "n_excluded_invalid_provenance": self.n_excluded_invalid_provenance,
            "coverage_rate": self.coverage_rate,
            "excluded_missing_oof_match_ids": list(self.excluded_missing_oof_match_ids),
            "excluded_quarantined_match_ids": list(self.excluded_quarantined_match_ids),
            "excluded_invalid_provenance_match_ids": list(
                self.excluded_invalid_provenance_match_ids
            ),
            "by_season": {str(k): v for k, v in sorted(self.by_season.items())},
            "by_target_stratum": dict(sorted(self.by_target_stratum.items())),
        }


@dataclass(frozen=True, slots=True)
class InnerTuningCandidateScore:
    """Resultado de um candidato na validacao temporal interna de uma dobra externa."""

    candidate_index: int
    params: dict[str, Any]
    n_inner_folds: int
    n_inner_eval_matches: int
    combined_mae: float
    combined_rmse: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_index": self.candidate_index,
            "params": self.params,
            "n_inner_folds": self.n_inner_folds,
            "n_inner_eval_matches": self.n_inner_eval_matches,
            "combined_mae": self.combined_mae,
            "combined_rmse": self.combined_rmse,
        }


@dataclass(frozen=True, slots=True)
class PreMatchXGFoldReport:
    """Resultado de uma dobra externa walk-forward de P3."""

    fold_id: str
    train_cutoff_utc: str
    val_start_utc: str
    val_end_utc: str
    n_train_matches: int
    n_val_matches: int
    train_match_ids: tuple[str, ...]
    val_match_ids: tuple[str, ...]
    tuning_mode: str
    n_inner_folds: int
    selected_candidate_index: int
    selected_params: dict[str, Any]
    inner_candidate_scores: tuple[InnerTuningCandidateScore, ...]
    metrics: DualSideEvaluationMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "train_cutoff_utc": self.train_cutoff_utc,
            "val_start_utc": self.val_start_utc,
            "val_end_utc": self.val_end_utc,
            "n_train_matches": self.n_train_matches,
            "n_val_matches": self.n_val_matches,
            "tuning_mode": self.tuning_mode,
            "n_inner_folds": self.n_inner_folds,
            "selected_candidate_index": self.selected_candidate_index,
            "selected_params": self.selected_params,
            "inner_candidate_scores": [s.to_dict() for s in self.inner_candidate_scores],
            "metrics": self.metrics.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PreMatchXGWalkForwardResult:
    """Resultado consolidado da avaliacao walk-forward de desenvolvimento de P3 (<= 2025)."""

    model_version: str
    xg_target_model_version: str
    split_config_version: str
    cutoff_hours: int
    feature_schema_hash: str
    coverage_report: TargetCoverageReport
    fold_reports: tuple[PreMatchXGFoldReport, ...]
    overall_metrics: DualSideEvaluationMetrics
    overall_metrics_by_season: dict[int, dict[str, Any]]
    chance_creation_diagnostics: ChanceCreationDiagnosticReport
    conversion_diagnostics: ConversionDiagnosticReport | None
    selected_final_params: dict[str, Any]
    evaluated_match_ids: tuple[str, ...]
    oof_xg_home_pred: tuple[float, ...]
    oof_xg_away_pred: tuple[float, ...]

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "xg_target_model_version": self.xg_target_model_version,
            "split_config_version": self.split_config_version,
            "cutoff_hours": self.cutoff_hours,
            "feature_schema_hash": self.feature_schema_hash,
            "n_outer_folds": len(self.fold_reports),
            "n_evaluated_matches": len(self.evaluated_match_ids),
            "selected_final_params": self.selected_final_params,
            "coverage_report": self.coverage_report.to_dict(),
            "overall_metrics": self.overall_metrics.to_dict(),
            "overall_metrics_by_season": {
                str(k): v for k, v in sorted(self.overall_metrics_by_season.items())
            },
            "chance_creation_diagnostics_summary": {
                "diagnostic_type": self.chance_creation_diagnostics.diagnostic_type,
                "formula": self.chance_creation_diagnostics.formula,
                "n_matches": self.chance_creation_diagnostics.n_matches,
                "mean_deviation_home": self.chance_creation_diagnostics.mean_deviation_home,
                "mean_deviation_away": self.chance_creation_diagnostics.mean_deviation_away,
                "mae_home": self.chance_creation_diagnostics.mae_home,
                "mae_away": self.chance_creation_diagnostics.mae_away,
                "note": self.chance_creation_diagnostics.note,
            },
            "conversion_diagnostics_summary": (
                {
                    "diagnostic_type": self.conversion_diagnostics.diagnostic_type,
                    "formula": self.conversion_diagnostics.formula,
                    "n_matches": self.conversion_diagnostics.n_matches,
                    "mean_conversion_gap_home": self.conversion_diagnostics.mean_conversion_gap_home,
                    "mean_conversion_gap_away": self.conversion_diagnostics.mean_conversion_gap_away,
                    "mae_home": self.conversion_diagnostics.mae_home,
                    "mae_away": self.conversion_diagnostics.mae_away,
                    "note": self.conversion_diagnostics.note,
                }
                if self.conversion_diagnostics is not None
                else None
            ),
            "folds": [f.to_dict() for f in self.fold_reports],
        }


def _parse_iso_utc_optional(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _check_no_final_test_seasons(
    seasons: Sequence[int],
    split_config: TemporalSplitConfig,
    *,
    context: str,
) -> None:
    forbidden = sorted(set(int(s) for s in seasons) & set(split_config.final_test_seasons))
    if forbidden:
        raise FinalTestLeakageError(
            f"Temporada(s) de teste final bloqueada(s) em modo de desenvolvimento ({context}): "
            f"{forbidden}. 2026 nao pode ajustar, selecionar ou calibrar nenhum componente P3."
        )


def _validate_target_provenance(target: PreMatchXGTarget) -> bool:
    """Valida que `is_oof=True` e que `xg_cutoff` (quando ISO timestamp) <= `kickoff_utc`."""
    if not target.is_oof:
        return False
    cutoff_dt = _parse_iso_utc_optional(target.xg_cutoff)
    if cutoff_dt is not None and cutoff_dt > target.kickoff_utc:
        return False
    return True


def build_target_coverage_report(
    *,
    dev_match_specs: Sequence[TargetMatchSpec],
    targets_by_match_id: Mapping[str, PreMatchXGTarget],
    xg_target_model_version: str,
    quarantined_match_ids: Sequence[str] = (),
) -> tuple[list[PreMatchXGTarget], TargetCoverageReport]:
    """Filtra alvos OOF validos e gera relatorio explicito de cobertura e exclusoes."""
    quarantined_set = set(str(m) for m in quarantined_match_ids)
    valid_targets: list[PreMatchXGTarget] = []
    missing_ids: list[str] = []
    quar_ids: list[str] = []
    invalid_prov_ids: list[str] = []

    season_stats: dict[int, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "valid_oof": 0,
            "excluded_missing_oof": 0,
            "excluded_quarantined": 0,
            "excluded_invalid_provenance": 0,
        }
    )
    strata_counts: dict[str, int] = defaultdict(int)

    ordered_specs = sorted(dev_match_specs, key=lambda s: (s.kickoff_utc, s.match_id))
    for spec in ordered_specs:
        st = season_stats[spec.season]
        st["total"] += 1
        if spec.match_id in quarantined_set:
            quar_ids.append(spec.match_id)
            st["excluded_quarantined"] += 1
            continue
        tgt = targets_by_match_id.get(spec.match_id)
        if tgt is None:
            missing_ids.append(spec.match_id)
            st["excluded_missing_oof"] += 1
            continue
        if (
            tgt.xg_model_version != xg_target_model_version
            or not _validate_target_provenance(tgt)
        ):
            invalid_prov_ids.append(spec.match_id)
            st["excluded_invalid_provenance"] += 1
            continue
        valid_targets.append(tgt)
        st["valid_oof"] += 1
        strata_counts[tgt.target_coverage_stratum] += 1

    total = len(ordered_specs)
    n_valid = len(valid_targets)
    cov_rate = float(n_valid / total) if total > 0 else 0.0

    by_season: dict[int, dict[str, Any]] = {}
    for season, counts in sorted(season_stats.items()):
        s_tot = counts["total"]
        by_season[season] = {
            **counts,
            "coverage_rate": float(counts["valid_oof"] / s_tot) if s_tot > 0 else 0.0,
        }

    report = TargetCoverageReport(
        xg_target_model_version=xg_target_model_version,
        n_total_dev_matches=total,
        n_valid_oof_targets=n_valid,
        n_excluded_missing_oof=len(missing_ids),
        n_excluded_quarantined=len(quar_ids),
        n_excluded_invalid_provenance=len(invalid_prov_ids),
        coverage_rate=cov_rate,
        excluded_missing_oof_match_ids=tuple(missing_ids),
        excluded_quarantined_match_ids=tuple(quar_ids),
        excluded_invalid_provenance_match_ids=tuple(invalid_prov_ids),
        by_season=by_season,
        by_target_stratum=dict(sorted(strata_counts.items())),
    )
    return valid_targets, report


def load_oof_xg_targets_from_repository(
    repo: StoreRepository,
    *,
    xg_model_version: str,
    split_config: TemporalSplitConfig | None = None,
    allowed_seasons: Sequence[int] | None = None,
) -> tuple[list[TargetMatchSpec], list[PreMatchXGTarget], TargetCoverageReport]:
    """Carrega partidas de desenvolvimento e alvos xG realizados estritamente OOF (`is_oof=1`).

    Regras:
    - Bloqueia qualquer temporada em `split_config.final_test_seasons` (2026).
    - NUNCA usa linhas `is_oof=0` (in-sample / ajuste final) como substituto de alvo OOF.
    - Exclui partidas quarentenadas ou sem previsoes OOF e registra contagens explicitas.
    """
    cfg = split_config or load_temporal_split_config()
    dev_seasons = (
        tuple(int(s) for s in allowed_seasons)
        if allowed_seasons is not None
        else cfg.development_seasons
    )
    _check_no_final_test_seasons(dev_seasons, cfg, context="load_oof_xg_targets_from_repository")
    dev_season_set = set(dev_seasons)
    season_sql = ",".join(str(int(v)) for v in sorted(dev_season_set)) or "NULL"
    allowed_ids_sql = f"SELECT id FROM matches WHERE season IN ({season_sql})"

    conn = repo.db.connect()
    match_rows = conn.execute(
        f"""
        SELECT id, season, rodada, data_hora, mandante_id, visitante_id, placar_m, placar_v, status
        FROM matches
        WHERE data_hora IS NOT NULL AND season IN ({season_sql})
        ORDER BY data_hora, id
        """
    ).fetchall()

    dev_specs: list[TargetMatchSpec] = []
    match_meta: dict[str, dict[str, Any]] = {}
    for row in match_rows:
        season = int(row["season"])
        if season not in dev_season_set:
            continue
        if row["status"] != MatchStatus.FINALIZADO.value:
            continue
        ko = _parse_iso_utc_optional(str(row["data_hora"]))
        if ko is None:
            continue
        mid = str(row["id"])
        spec = TargetMatchSpec(
            match_id=mid,
            season=season,
            kickoff_utc=ko,
            mandante_id=str(row["mandante_id"]),
            visitante_id=str(row["visitante_id"]),
            rodada=int(row["rodada"]) if row["rodada"] is not None else None,
        )
        dev_specs.append(spec)
        match_meta[mid] = {
            "spec": spec,
            "goals_home": int(row["placar_m"]) if row["placar_m"] is not None else None,
            "goals_away": int(row["placar_v"]) if row["placar_v"] is not None else None,
        }

    # Identifica partidas cujo ultimo parser_run nao esta 'ok' (quarentena/falha)
    quarantined_ids: set[str] = set()
    if match_meta:
        pr_rows = conn.execute(
            f"""
            SELECT match_id, status, run_id
            FROM parser_runs
            WHERE match_id IN ({allowed_ids_sql})
            ORDER BY match_id, run_id ASC
            """
        ).fetchall()
        latest_status: dict[str, str] = {}
        for r in pr_rows:
            mid = str(r["match_id"])
            if mid in match_meta:
                latest_status[mid] = str(r["status"])
        for mid, status in latest_status.items():
            if status != "ok":
                quarantined_ids.add(mid)

    # Agrega estritamente previsoes OOF (p.is_oof = 1) de chutes ofensivos validos
    targets_by_match_id: dict[str, PreMatchXGTarget] = {}
    if match_meta:
        oof_rows = conn.execute(
            f"""
            SELECT
                p.match_id,
                s.team_id,
                SUM(p.xg_prob) AS xg_total,
                COUNT(*) AS n_valid_shots,
                MAX(p.cutoff) AS cutoff,
                MAX(p.fold_id) AS fold_id
            FROM xg_predictions p
            JOIN shots s ON s.shot_id = p.shot_id
            WHERE p.model_version = ? AND p.match_id IN ({allowed_ids_sql})
              AND p.is_oof = 1
              AND s.validade = 'valido'
              AND s.var_overturned = 0
              AND s.result != 'contra'
            GROUP BY p.match_id, s.team_id
            """,
            (xg_model_version,),
        ).fetchall()

        per_match_side: dict[str, dict[str, tuple[float, int, str, str]]] = defaultdict(dict)
        for r in oof_rows:
            mid = str(r["match_id"])
            if mid not in match_meta or mid in quarantined_ids:
                continue
            per_match_side[mid][str(r["team_id"])] = (
                float(r["xg_total"]),
                int(r["n_valid_shots"]),
                str(r["cutoff"]),
                str(r["fold_id"]),
            )

        for mid, team_map in per_match_side.items():
            info = match_meta[mid]
            spec = info["spec"]
            h_entry = team_map.get(spec.mandante_id)
            a_entry = team_map.get(spec.visitante_id)
            if h_entry is None and a_entry is None:
                continue
            xg_h = h_entry[0] if h_entry is not None else 0.0
            n_h = h_entry[1] if h_entry is not None else 0
            xg_a = a_entry[0] if a_entry is not None else 0.0
            n_a = a_entry[1] if a_entry is not None else 0
            cutoff = (h_entry or a_entry)[2]
            fold_id = (h_entry or a_entry)[3]

            targets_by_match_id[mid] = PreMatchXGTarget(
                match_id=mid,
                season=spec.season,
                kickoff_utc=spec.kickoff_utc,
                mandante_id=spec.mandante_id,
                visitante_id=spec.visitante_id,
                xg_home_realized=xg_h,
                xg_away_realized=xg_a,
                xg_model_version=xg_model_version,
                xg_cutoff=cutoff,
                is_oof=True,
                fold_id=fold_id,
                n_valid_shots_home=n_h,
                n_valid_shots_away=n_a,
                goals_home=info["goals_home"],
                goals_away=info["goals_away"],
                rodada=spec.rodada,
            )

    valid_targets, coverage = build_target_coverage_report(
        dev_match_specs=dev_specs,
        targets_by_match_id=targets_by_match_id,
        xg_target_model_version=xg_model_version,
        quarantined_match_ids=sorted(quarantined_ids),
    )
    return dev_specs, valid_targets, coverage


def _default_estimator_factory(params: Mapping[str, Any]) -> PreMatchXGRegressor:
    merged = dict(DEFAULT_P3_XGB_PARAMS)
    merged.update(dict(params))
    return PreMatchXGRegressor(xgb_params=merged)


def _select_hyperparams_inner_temporal(
    *,
    outer_fold: TemporalFold,
    inner_folds: Sequence[TemporalFold],
    X_all: pd.DataFrame,
    targets_by_id: Mapping[str, PreMatchXGTarget],
    candidate_grid: Sequence[Mapping[str, Any]],
    estimator_factory: Callable[[Mapping[str, Any]], PreMatchEstimatorProtocol],
) -> tuple[int, dict[str, Any], tuple[InnerTuningCandidateScore, ...], str]:
    """Seleciona hiperparametros usando estritamente dobras internas anteriores ao bloco OOF."""
    if not candidate_grid:
        raise ValueError("candidate_grid nao pode ser vazio.")

    outer_val_set = set(outer_fold.val_match_ids)
    outer_train_set = set(outer_fold.train_match_ids)

    if not inner_folds:
        chosen = dict(candidate_grid[0])
        return 0, chosen, (), "default_no_inner_folds"

    scores: list[InnerTuningCandidateScore] = []
    for cand_idx, raw_params in enumerate(candidate_grid):
        params = dict(raw_params)
        all_yh_t: list[float] = []
        all_ya_t: list[float] = []
        all_yh_p: list[float] = []
        all_ya_p: list[float] = []

        for infold in inner_folds:
            # Garantia defensiva: nenhuma partida do bloco externo entra no tuning interno
            in_train = list(infold.train_match_ids)
            in_val = list(infold.val_match_ids)
            if (set(in_train) | set(in_val)) & outer_val_set:
                raise RuntimeError(
                    f"Vazamento detectado no tuning interno de {outer_fold.fold_id}: "
                    "partida da validacao externa presente em dobra interna."
                )
            if not (set(in_train) <= outer_train_set and set(in_val) <= outer_train_set):
                raise RuntimeError(
                    f"Dobra interna {infold.fold_id} contem IDs fora do treino de {outer_fold.fold_id}."
                )

            X_tr = X_all.loc[in_train]
            yh_tr = np.asarray([targets_by_id[m].xg_home_realized for m in in_train], dtype=np.float64)
            ya_tr = np.asarray([targets_by_id[m].xg_away_realized for m in in_train], dtype=np.float64)

            X_va = X_all.loc[in_val]
            yh_va = np.asarray([targets_by_id[m].xg_home_realized for m in in_val], dtype=np.float64)
            ya_va = np.asarray([targets_by_id[m].xg_away_realized for m in in_val], dtype=np.float64)

            est = estimator_factory(params)
            est.fit(X_tr, yh_tr, ya_tr)
            ph, pa = est.predict(X_va)

            all_yh_t.extend(yh_va.tolist())
            all_ya_t.extend(ya_va.tolist())
            all_yh_p.extend(np.asarray(ph, dtype=np.float64).tolist())
            all_ya_p.extend(np.asarray(pa, dtype=np.float64).tolist())

        metrics = evaluate_prematch_xg(
            y_home_true=all_yh_t,
            y_away_true=all_ya_t,
            y_home_pred=all_yh_p,
            y_away_pred=all_ya_p,
        )
        scores.append(
            InnerTuningCandidateScore(
                candidate_index=cand_idx,
                params=params,
                n_inner_folds=len(inner_folds),
                n_inner_eval_matches=len(all_yh_t),
                combined_mae=metrics.combined_mae,
                combined_rmse=metrics.combined_rmse,
            )
        )

    best = min(scores, key=lambda s: (s.combined_mae, s.combined_rmse, s.candidate_index))
    return best.candidate_index, dict(best.params), tuple(scores), "inner_walk_forward"


def run_prematch_xg_walk_forward(
    *,
    feature_store: FeatureStore,
    dev_match_specs: Sequence[TargetMatchSpec],
    oof_targets: Sequence[PreMatchXGTarget],
    xg_target_model_version: str,
    model_version: str = "p3_prematch_xg_v1",
    split_config: TemporalSplitConfig | None = None,
    feasibility: PreMatchXGFeasibilityConfig | None = None,
    candidate_grid: Sequence[Mapping[str, Any]] = DEFAULT_P3_CANDIDATE_GRID,
    quarantined_match_ids: Sequence[str] = (),
    estimator_factory: Callable[[Mapping[str, Any]], PreMatchEstimatorProtocol] | None = None,
) -> PreMatchXGWalkForwardResult:
    """Executa avaliacao walk-forward com tuning interno estritamente em dev (<= 2025).

    Garante:
    - 2026 (`final_test_seasons`) bloqueado (`FinalTestLeakageError`).
    - Apenas alvos `is_oof=True` com proveniencia valida; ausencias sao excluidas e contadas.
    - Gate de viabilidade bloqueia execucao sem alvos OOF ou splits viaveis.
    - Tuning interno e baseline historico usam exclusivamente o passado de cada dobra.
    """
    cfg = split_config or load_temporal_split_config()
    gate = feasibility or PreMatchXGFeasibilityConfig()
    factory = estimator_factory or _default_estimator_factory

    _check_no_final_test_seasons(
        [m.season for m in dev_match_specs], cfg, context="dev_match_specs"
    )
    _check_no_final_test_seasons(
        [t.season for t in oof_targets], cfg, context="oof_targets"
    )

    targets_by_id: dict[str, PreMatchXGTarget] = {}
    for tgt in oof_targets:
        if tgt.match_id in targets_by_id:
            raise ValueError(f"Alvo OOF duplicado para match_id={tgt.match_id!r}.")
        targets_by_id[tgt.match_id] = tgt

    valid_targets, coverage_report = build_target_coverage_report(
        dev_match_specs=dev_match_specs,
        targets_by_match_id=targets_by_id,
        xg_target_model_version=xg_target_model_version,
        quarantined_match_ids=quarantined_match_ids,
    )

    if len(valid_targets) < gate.min_valid_oof_targets:
        raise PreMatchXGFeasibilityError(
            f"Alvos xG OOF validos insuficientes para P3: {len(valid_targets)} "
            f"< minimo {gate.min_valid_oof_targets} "
            f"(excluidos sem OOF={coverage_report.n_excluded_missing_oof}, "
            f"quarentena={coverage_report.n_excluded_quarantined}). "
            "Nao substituir por previsoes in-sample."
        )
    if coverage_report.coverage_rate < gate.min_target_coverage_rate:
        raise PreMatchXGFeasibilityError(
            f"Cobertura de alvos OOF ({coverage_report.coverage_rate:.3f}) abaixo do minimo "
            f"exigido ({gate.min_target_coverage_rate:.3f})."
        )

    valid_by_id = {t.match_id: t for t in valid_targets}
    valid_specs = [t.to_target_match_spec() for t in valid_targets]
    X_all, feat_meta = feature_store.build_tabular(valid_specs)

    temporal_records = [
        TemporalMatchRecord(
            match_id=t.match_id,
            season=t.season,
            kickoff_utc=t.kickoff_utc,
            rodada=t.rodada,
            home_team_id=t.mandante_id,
            away_team_id=t.visitante_id,
            home_goals=t.goals_home,
            away_goals=t.goals_away,
        )
        for t in valid_targets
    ]

    # P3 usa desenvolvimento completo ate 2025 (§13), nunca tocando 2026
    outer_folds = _build_expanding_folds(
        temporal_records,
        extra_train_prefix=(),
        level="outer",
        parent_fold_id=None,
        gap_days=cfg.gap_days,
        min_train_matches=cfg.min_train_matches,
        block_matches=cfg.outer_block_matches,
        block_days=cfg.outer_block_days,
        max_splits=None,
    )
    if len(outer_folds) < gate.min_outer_folds:
        raise PreMatchXGFeasibilityError(
            f"Splits walk-forward viaveis insuficientes para P3: {len(outer_folds)} "
            f"< minimo {gate.min_outer_folds} (alvos validos={len(valid_targets)}, "
            f"min_train_matches={cfg.min_train_matches}, gap_days={cfg.gap_days})."
        )

    harness = WalkForwardHarness(cfg)
    fold_reports: list[PreMatchXGFoldReport] = []

    eval_ids: list[str] = []
    eval_yh_true: list[float] = []
    eval_ya_true: list[float] = []
    eval_yh_pred: list[float] = []
    eval_ya_pred: list[float] = []
    eval_bh_pred: list[float] = []
    eval_ba_pred: list[float] = []
    eval_strata: list[str] = []
    eval_seasons: list[int] = []
    eval_goals_h: list[int] = []
    eval_goals_a: list[int] = []
    has_all_goals = True

    for fold in outer_folds:
        inner_folds = harness.inner_folds(fold, temporal_records)
        cand_idx, best_params, inner_scores, tuning_mode = _select_hyperparams_inner_temporal(
            outer_fold=fold,
            inner_folds=inner_folds,
            X_all=X_all,
            targets_by_id=valid_by_id,
            candidate_grid=candidate_grid,
            estimator_factory=factory,
        )

        train_ids = list(fold.train_match_ids)
        val_ids = list(fold.val_match_ids)

        X_tr = X_all.loc[train_ids]
        yh_tr = np.asarray([valid_by_id[m].xg_home_realized for m in train_ids], dtype=np.float64)
        ya_tr = np.asarray([valid_by_id[m].xg_away_realized for m in train_ids], dtype=np.float64)

        X_va = X_all.loc[val_ids]
        yh_va = np.asarray([valid_by_id[m].xg_home_realized for m in val_ids], dtype=np.float64)
        ya_va = np.asarray([valid_by_id[m].xg_away_realized for m in val_ids], dtype=np.float64)

        # Modelo ajustado exclusivamente no treino desta dobra
        est = factory(best_params)
        est.fit(X_tr, yh_tr, ya_tr)
        ph_va, pa_va = est.predict(X_va)
        ph_va = np.maximum(np.asarray(ph_va, dtype=np.float64), 0.0)
        pa_va = np.maximum(np.asarray(pa_va, dtype=np.float64), 0.0)

        # Baseline historico ajustado exclusivamente no treino desta dobra
        baseline = TrainHistoricalXGBaseline(prior_strength=gate.baseline_prior_strength)
        baseline.fit(
            home_team_ids=[valid_by_id[m].mandante_id for m in train_ids],
            away_team_ids=[valid_by_id[m].visitante_id for m in train_ids],
            y_home=yh_tr,
            y_away=ya_tr,
            match_ids=train_ids,
        )
        bh_va, ba_va = baseline.predict(
            home_team_ids=[valid_by_id[m].mandante_id for m in val_ids],
            away_team_ids=[valid_by_id[m].visitante_id for m in val_ids],
        )

        fold_strata = [valid_by_id[m].target_coverage_stratum for m in val_ids]
        fold_metrics = evaluate_prematch_xg(
            y_home_true=yh_va,
            y_away_true=ya_va,
            y_home_pred=ph_va,
            y_away_pred=pa_va,
            baseline_home_pred=bh_va,
            baseline_away_pred=ba_va,
            coverage_strata=fold_strata,
        )

        fold_reports.append(
            PreMatchXGFoldReport(
                fold_id=fold.fold_id,
                train_cutoff_utc=fold.train_cutoff_utc.isoformat(),
                val_start_utc=fold.val_start_utc.isoformat(),
                val_end_utc=fold.val_end_utc.isoformat(),
                n_train_matches=len(train_ids),
                n_val_matches=len(val_ids),
                train_match_ids=tuple(train_ids),
                val_match_ids=tuple(val_ids),
                tuning_mode=tuning_mode,
                n_inner_folds=len(inner_folds),
                selected_candidate_index=cand_idx,
                selected_params=best_params,
                inner_candidate_scores=inner_scores,
                metrics=fold_metrics,
            )
        )

        for i, mid in enumerate(val_ids):
            tgt = valid_by_id[mid]
            eval_ids.append(mid)
            eval_yh_true.append(float(yh_va[i]))
            eval_ya_true.append(float(ya_va[i]))
            eval_yh_pred.append(float(ph_va[i]))
            eval_ya_pred.append(float(pa_va[i]))
            eval_bh_pred.append(float(bh_va[i]))
            eval_ba_pred.append(float(ba_va[i]))
            eval_strata.append(tgt.target_coverage_stratum)
            eval_seasons.append(tgt.season)
            if tgt.goals_home is not None and tgt.goals_away is not None:
                eval_goals_h.append(tgt.goals_home)
                eval_goals_a.append(tgt.goals_away)
            else:
                has_all_goals = False

    overall_metrics = evaluate_prematch_xg(
        y_home_true=eval_yh_true,
        y_away_true=eval_ya_true,
        y_home_pred=eval_yh_pred,
        y_away_pred=eval_ya_pred,
        baseline_home_pred=eval_bh_pred,
        baseline_away_pred=eval_ba_pred,
        coverage_strata=eval_strata,
    )

    # Estratificacao adicional por temporada (dev <= 2025)
    by_season_metrics: dict[int, dict[str, Any]] = {}
    idx_by_season: dict[int, list[int]] = defaultdict(list)
    for idx, season in enumerate(eval_seasons):
        idx_by_season[season].append(idx)
    for season, idxs in sorted(idx_by_season.items()):
        sub = evaluate_prematch_xg(
            y_home_true=[eval_yh_true[i] for i in idxs],
            y_away_true=[eval_ya_true[i] for i in idxs],
            y_home_pred=[eval_yh_pred[i] for i in idxs],
            y_away_pred=[eval_ya_pred[i] for i in idxs],
            baseline_home_pred=[eval_bh_pred[i] for i in idxs],
            baseline_away_pred=[eval_ba_pred[i] for i in idxs],
        )
        by_season_metrics[season] = sub.to_dict()

    # Diagnosticos separados (R18): criacao de chances vs conversao
    creation_diag = compute_chance_creation_diagnostics(
        match_ids=eval_ids,
        xg_home_pred=eval_yh_pred,
        xg_away_pred=eval_ya_pred,
        xg_home_realized=eval_yh_true,
        xg_away_realized=eval_ya_true,
    )
    conversion_diag: ConversionDiagnosticReport | None = None
    if has_all_goals and len(eval_goals_h) == len(eval_ids):
        conversion_diag = compute_conversion_diagnostics(
            match_ids=eval_ids,
            goals_home=eval_goals_h,
            goals_away=eval_goals_a,
            xg_home_realized=eval_yh_true,
            xg_away_realized=eval_ya_true,
        )

    # Seleciona hiperparametros finais a partir do ultimo fold externo (mais recente ate 2025)
    selected_final_params = dict(fold_reports[-1].selected_params)

    return PreMatchXGWalkForwardResult(
        model_version=model_version,
        xg_target_model_version=xg_target_model_version,
        split_config_version=cfg.config_version,
        cutoff_hours=feat_meta.cutoff_hours,
        feature_schema_hash=feat_meta.schema_hash,
        coverage_report=coverage_report,
        fold_reports=tuple(fold_reports),
        overall_metrics=overall_metrics,
        overall_metrics_by_season=by_season_metrics,
        chance_creation_diagnostics=creation_diag,
        conversion_diagnostics=conversion_diag,
        selected_final_params=selected_final_params,
        evaluated_match_ids=tuple(eval_ids),
        oof_xg_home_pred=tuple(eval_yh_pred),
        oof_xg_away_pred=tuple(eval_ya_pred),
    )


def train_frozen_prematch_xg_bundle(
    *,
    feature_store: FeatureStore,
    dev_match_specs: Sequence[TargetMatchSpec],
    oof_targets: Sequence[PreMatchXGTarget],
    xg_target_model_version: str,
    artifacts_dir: Path | str,
    model_version: str = "p3_prematch_xg_v1",
    split_config: TemporalSplitConfig | None = None,
    feasibility: PreMatchXGFeasibilityConfig | None = None,
    candidate_grid: Sequence[Mapping[str, Any]] = DEFAULT_P3_CANDIDATE_GRID,
    quarantined_match_ids: Sequence[str] = (),
) -> tuple[PreMatchXGRegressor, PreMatchXGBundleMetadata, PreMatchXGWalkForwardResult]:
    """Executa walk-forward em dev (<= 2025), ajusta bundle congelado P3 e exporta artefatos."""
    cfg = split_config or load_temporal_split_config()
    wf_result = run_prematch_xg_walk_forward(
        feature_store=feature_store,
        dev_match_specs=dev_match_specs,
        oof_targets=oof_targets,
        xg_target_model_version=xg_target_model_version,
        model_version=model_version,
        split_config=cfg,
        feasibility=feasibility,
        candidate_grid=candidate_grid,
        quarantined_match_ids=quarantined_match_ids,
    )

    targets_by_id = {t.match_id: t for t in oof_targets}
    valid_targets, _ = build_target_coverage_report(
        dev_match_specs=dev_match_specs,
        targets_by_match_id=targets_by_id,
        xg_target_model_version=xg_target_model_version,
        quarantined_match_ids=quarantined_match_ids,
    )
    valid_specs = [t.to_target_match_spec() for t in valid_targets]
    X_dev, feat_meta = feature_store.build_tabular(valid_specs)
    ordered_ids = [str(idx) for idx in X_dev.index]
    valid_by_id = {t.match_id: t for t in valid_targets}
    yh_dev = np.asarray([valid_by_id[m].xg_home_realized for m in ordered_ids], dtype=np.float64)
    ya_dev = np.asarray([valid_by_id[m].xg_away_realized for m in ordered_ids], dtype=np.float64)

    final_params = dict(DEFAULT_P3_XGB_PARAMS)
    final_params.update(wf_result.selected_final_params)
    final_model = PreMatchXGRegressor(xgb_params=final_params)
    final_model.fit(X_dev, yh_dev, ya_dev)

    max_ko = max(t.kickoff_utc for t in valid_targets)
    dev_seasons = sorted({t.season for t in valid_targets})
    cov = wf_result.coverage_report
    n_excluded = (
        cov.n_excluded_missing_oof
        + cov.n_excluded_quarantined
        + cov.n_excluded_invalid_provenance
    )

    bundle_meta = build_p3_bundle_metadata(
        model_version=model_version,
        feature_meta=feat_meta,
        xg_target_model_version=xg_target_model_version,
        training_cutoff_utc=max_ko,
        dev_seasons=dev_seasons,
        n_train_matches=len(valid_targets),
        n_excluded_no_target=n_excluded,
        target_coverage_rate=cov.coverage_rate,
        split_config_version=cfg.config_version,
        selected_hyperparams=final_params,
        frozen=True,
    )

    out_root = Path(artifacts_dir)
    bundle_dir = out_root / "bundle"
    save_prematch_xg_bundle(bundle_dir, final_model, bundle_meta)

    out_root.mkdir(parents=True, exist_ok=True)
    dev_manifest = {
        "bundle_dir": str(bundle_dir),
        "bundle_manifest": bundle_meta.to_dict(),
        "walk_forward": wf_result.to_manifest_dict(),
    }
    (out_root / "dev_manifest.json").write_text(
        json.dumps(dev_manifest, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return final_model, bundle_meta, wf_result


# ---------------------------------------------------------------------------
# CLI (`python -m cbp.models.train_prematch_xg`)
# ---------------------------------------------------------------------------

app = typer.Typer(
    name="train-prematch-xg",
    help="Treino walk-forward e exportacao do bundle congelado P3 (xG pre-jogo, dev <= 2025).",
    add_completion=False,
)


@app.command()
def main(
    db_path: Path | None = typer.Option(
        None, "--db-path", help="Caminho do banco SQLite (padrao: config.paths.db_path)."
    ),
    artifacts_dir: Path | None = typer.Option(
        None,
        "--artifacts-dir",
        help="Diretorio de saida para bundle P3 e dev_manifest.json.",
    ),
    splits_config: Path = typer.Option(
        DEFAULT_SPLITS_CONFIG_PATH,
        "--splits-config",
        help="Caminho do config/temporal_splits.json.",
    ),
    xg_model_version: str = typer.Option(
        ...,
        "--xg-model-version",
        help="Versao do modelo auxiliar de xG (etapa 09) cujos alvos OOF serao usados.",
    ),
    model_version: str = typer.Option(
        "p3_prematch_xg_v1",
        "--model-version",
        help="Versao do bundle P3 a exportar.",
    ),
    cutoff_hours: int = typer.Option(
        24,
        "--cutoff-hours",
        help="Horizonte de corte pre-jogo em horas antes do kickoff (padrao: 24h).",
    ),
    min_train_matches: int | None = typer.Option(
        None, "--min-train-matches", help="Override opcional de min_train_matches no walk-forward."
    ),
    outer_block_matches: int | None = typer.Option(
        None, "--outer-block-matches", help="Override opcional de outer_block_matches."
    ),
    inner_min_train: int | None = typer.Option(
        None, "--inner-min-train", help="Override opcional de inner_tuning.min_train_matches."
    ),
    inner_val_block: int | None = typer.Option(
        None, "--inner-val-block", help="Override opcional de inner_tuning.val_block_matches."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Valida cobertura de alvos OOF e configuracao sem treinar ou gravar artefatos.",
    ),
) -> None:
    """Executa treino walk-forward P3 em dev (<= 2025, bloqueando 2026) e exporta bundle congelado."""
    app_cfg = load_config()
    resolved_db = db_path or app_cfg.paths.db_path
    resolved_out = artifacts_dir or (app_cfg.paths.artifacts_dir / "p3_prematch_xg")

    split_cfg = load_temporal_split_config(splits_config)
    if (
        min_train_matches is not None
        or outer_block_matches is not None
        or inner_min_train is not None
        or inner_val_block is not None
    ):
        split_cfg = TemporalSplitConfig(
            schema_version=split_cfg.schema_version,
            config_version=split_cfg.config_version,
            auxiliary_xg_warmup_seasons=split_cfg.auxiliary_xg_warmup_seasons,
            development_seasons=split_cfg.development_seasons,
            calibration_p1=split_cfg.calibration_p1,
            final_test_seasons=split_cfg.final_test_seasons,
            final_test_frozen=split_cfg.final_test_frozen,
            gap_days=split_cfg.gap_days,
            min_train_matches=min_train_matches or split_cfg.min_train_matches,
            outer_block_matches=outer_block_matches or split_cfg.outer_block_matches,
            outer_block_days=split_cfg.outer_block_days,
            inner_tuning=InnerTuningConfig(
                n_splits=split_cfg.inner_tuning.n_splits,
                gap_days=split_cfg.inner_tuning.gap_days,
                min_train_matches=inner_min_train or split_cfg.inner_tuning.min_train_matches,
                val_block_matches=inner_val_block or split_cfg.inner_tuning.val_block_matches,
            ),
            default_cutoff_hours_before_kickoff=cutoff_hours,
            market_closing_is_retrospective_benchmark=split_cfg.market_closing_is_retrospective_benchmark,
        )

    db = SQLiteDatabase(resolved_db)
    repo = StoreRepository(db)
    try:
        dev_specs, valid_targets, coverage = load_oof_xg_targets_from_repository(
            repo,
            xg_model_version=xg_model_version,
            split_config=split_cfg,
        )
        if dry_run:
            typer.echo(
                json.dumps(
                    {
                        "mode": "dry_run",
                        "db_path": str(resolved_db),
                        "development_seasons": list(split_cfg.development_seasons),
                        "blocked_final_test_seasons": list(split_cfg.final_test_seasons),
                        "coverage_report": coverage.to_dict(),
                    },
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
            return

        allowed_history_seasons = tuple(
            sorted(set(split_cfg.auxiliary_xg_warmup_seasons) | set(split_cfg.development_seasons))
        )
        _check_no_final_test_seasons(
            allowed_history_seasons, split_cfg, context="FeatureStore.from_repository"
        )
        fs_cfg = FeatureStoreConfig(
            xg_model_version=xg_model_version,
            xg_is_oof=True,
            availability_policy=AvailabilityPolicy(cutoff_hours=cutoff_hours),
        )
        feature_store = FeatureStore.from_repository(
            repo,
            config=fs_cfg,
            allowed_seasons=allowed_history_seasons,
        )
        _, bundle_meta, wf_result = train_frozen_prematch_xg_bundle(
            feature_store=feature_store,
            dev_match_specs=dev_specs,
            oof_targets=valid_targets,
            xg_target_model_version=xg_model_version,
            artifacts_dir=resolved_out,
            model_version=model_version,
            split_config=split_cfg,
            quarantined_match_ids=coverage.excluded_quarantined_match_ids,
        )
        typer.echo(
            json.dumps(
                {
                    "status": "ok",
                    "bundle_dir": str(resolved_out / "bundle"),
                    "dev_manifest_path": str(resolved_out / "dev_manifest.json"),
                    "model_version": bundle_meta.model_version,
                    "frozen": bundle_meta.frozen,
                    "n_train_matches": bundle_meta.n_train_matches,
                    "target_coverage_rate": bundle_meta.target_coverage_rate,
                    "overall_combined_mae": wf_result.overall_metrics.combined_mae,
                    "overall_combined_rmse": wf_result.overall_metrics.combined_rmse,
                    "baseline_combined_mae": wf_result.overall_metrics.baseline_combined_mae,
                    "baseline_combined_rmse": wf_result.overall_metrics.baseline_combined_rmse,
                },
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
        )
    finally:
        db.close()


if __name__ == "__main__":
    app()


__all__ = [
    "DEFAULT_P3_CANDIDATE_GRID",
    "FinalTestLeakageError",
    "InnerTuningCandidateScore",
    "PreMatchXGFeasibilityConfig",
    "PreMatchXGFeasibilityError",
    "PreMatchXGFoldReport",
    "PreMatchXGWalkForwardResult",
    "TargetCoverageReport",
    "app",
    "build_target_coverage_report",
    "load_oof_xg_targets_from_repository",
    "run_prematch_xg_walk_forward",
    "train_frozen_prematch_xg_bundle",
]
