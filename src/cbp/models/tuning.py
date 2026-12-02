"""Framework comum de tuning Bayesiano (Optuna) e OOF walk-forward aninhado (R12).

Reutilizavel por XGBoost (etapa 12), DNN (etapa 13) e LSTM (etapa 14):
- Tuning executa exclusivamente nas dobras temporais INTERNAS estritamente anteriores
  ao bloco OOF externo (`harness.inner_folds(outer_fold, records)`).
- Nunca consulta rotulos do bloco OOF externo, do bloco reservado de calibracao P1
  ou da temporada de teste final (2026).
- Todo preprocessamento/imputacao/escala e ajustado do zero dentro de cada corte de treino.
- Registra orcamento de trials (padrao 20), tempo decorrido e metricas OOF vs baseline
  de frequencias do treino (`TrainFrequencyBaseline`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import typer

from cbp.config import load_config
from cbp.domain import MatchStatus
from cbp.eval.leakage import FitCutoffAuditor
from cbp.eval.metrics import (
    ClassificationMetrics,
    TrainFrequencyBaseline,
    encode_labels,
    evaluate_classification,
    multiclass_log_loss,
)
from cbp.eval.walk_forward import (
    DEFAULT_SPLITS_CONFIG_PATH,
    TemporalFold,
    TemporalMatchRecord,
    TemporalSplitError,
    WalkForwardHarness,
    load_temporal_split_config,
)
from cbp.features.store import FeatureStore, FeatureStoreConfig
from cbp.features.tabular import TargetMatchSpec
from cbp.models.base import BaseMatchModel, match_result_label
from cbp.models.dnn_model import TabularDNNModel, dnn_search_space
from cbp.models.lstm_model import (
    SequenceLSTMModel,
    lstm_search_space,
    subset_sequential_dataset,
)
from cbp.models.xgboost_model import XGBoostMatchModel, xgboost_search_space
from cbp.store import SQLiteDatabase, StoreRepository

DEFAULT_OPTUNA_TRIALS: int = 20

# Silencia logs verbosos do Optuna por padrao
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True, slots=True)
class TuningBudget:
    """Orcamento explícito de busca Bayesiana com seed deterministica."""

    n_trials: int = DEFAULT_OPTUNA_TRIALS
    timeout_seconds: float | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.n_trials, bool) or not isinstance(self.n_trials, int) or self.n_trials < 1:
            raise ValueError("n_trials deve ser inteiro >= 1.")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds deve ser > 0 ou None.")


@dataclass(frozen=True, slots=True)
class InnerTuningResult:
    """Resultado do tuning Optuna sobre dobras internas de um fold externo."""

    outer_fold_id: str
    best_params: dict[str, Any]
    best_inner_log_loss: float | None
    n_trials_requested: int
    n_trials_completed: int
    elapsed_seconds: float
    inner_fold_ids: tuple[str, ...]
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outer_fold_id": self.outer_fold_id,
            "best_params": dict(self.best_params),
            "best_inner_log_loss": self.best_inner_log_loss,
            "n_trials_requested": self.n_trials_requested,
            "n_trials_completed": self.n_trials_completed,
            "elapsed_seconds": self.elapsed_seconds,
            "inner_fold_ids": list(self.inner_fold_ids),
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class NestedFoldResult:
    """Resultado de um fold externo OOF com tuning interno isolado."""

    fold_id: str
    train_cutoff_utc: str
    auxiliary_xg_cutoff_utc: str
    val_start_utc: str
    val_end_utc: str
    n_train: int
    n_val: int
    tuning: InnerTuningResult
    val_metrics: ClassificationMetrics
    baseline_metrics: ClassificationMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "train_cutoff_utc": self.train_cutoff_utc,
            "auxiliary_xg_cutoff_utc": self.auxiliary_xg_cutoff_utc,
            "val_start_utc": self.val_start_utc,
            "val_end_utc": self.val_end_utc,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "tuning": self.tuning.to_dict(),
            "val_metrics": {
                "n_samples": self.val_metrics.n_samples,
                "log_loss": self.val_metrics.log_loss,
                "brier_score": self.val_metrics.brier_score,
                "ece": self.val_metrics.ece,
                "accuracy": self.val_metrics.accuracy,
                "recall_by_class": dict(self.val_metrics.recall_by_class),
            },
            "baseline_metrics": {
                "log_loss": self.baseline_metrics.log_loss,
                "brier_score": self.baseline_metrics.brier_score,
                "ece": self.baseline_metrics.ece,
                "accuracy": self.baseline_metrics.accuracy,
            },
        }


@dataclass(frozen=True, slots=True)
class NestedOOFResult:
    """Resultado completo do protocolo OOF walk-forward aninhado em desenvolvimento."""

    model_name: str
    oof_match_ids: tuple[str, ...]
    oof_y_true: tuple[str, ...]
    oof_probs: np.ndarray
    oof_baseline_probs: np.ndarray
    overall_metrics: ClassificationMetrics
    overall_baseline_metrics: ClassificationMetrics
    fold_results: tuple[NestedFoldResult, ...]
    total_elapsed_seconds: float
    n_trials_per_fold: int
    dev_seasons: tuple[int, ...]
    final_test_excluded: tuple[int, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "n_oof_matches": len(self.oof_match_ids),
            "n_outer_folds": len(self.fold_results),
            "n_trials_per_fold": self.n_trials_per_fold,
            "total_elapsed_seconds": self.total_elapsed_seconds,
            "dev_seasons": list(self.dev_seasons),
            "final_test_excluded": list(self.final_test_excluded),
            "overall_metrics": {
                "n_samples": self.overall_metrics.n_samples,
                "log_loss": self.overall_metrics.log_loss,
                "brier_score": self.overall_metrics.brier_score,
                "ece": self.overall_metrics.ece,
                "accuracy": self.overall_metrics.accuracy,
                "recall_by_class": dict(self.overall_metrics.recall_by_class),
            },
            "overall_baseline_metrics": {
                "n_samples": self.overall_baseline_metrics.n_samples,
                "log_loss": self.overall_baseline_metrics.log_loss,
                "brier_score": self.overall_baseline_metrics.brier_score,
                "ece": self.overall_baseline_metrics.ece,
                "accuracy": self.overall_baseline_metrics.accuracy,
            },
            "folds": [f.to_dict() for f in self.fold_results],
        }


# Callback generico para construir `(X_train, y_train, X_val, y_val)` dentro de cada corte
FoldDataBuilder = Callable[[tuple[str, ...], tuple[str, ...], datetime], tuple[Any, Sequence[str], Any, Sequence[str]]]
ModelFactory = Callable[[Mapping[str, Any]], BaseMatchModel]
SearchSpaceFn = Callable[[optuna.Trial], dict[str, Any]]


def _has_all_three_classes(y: Sequence[str | int]) -> bool:
    idx = encode_labels(list(y))
    return set(int(v) for v in np.unique(idx)) == {0, 1, 2}


def tune_on_inner_folds(
    *,
    outer_fold: TemporalFold,
    records: Sequence[TemporalMatchRecord],
    harness: WalkForwardHarness,
    fold_data_builder: FoldDataBuilder,
    model_factory: ModelFactory,
    search_space: SearchSpaceFn,
    default_params: Mapping[str, Any],
    budget: TuningBudget | None = None,
    forbidden_ids: frozenset[str] = frozenset(),
    fit_auditor: FitCutoffAuditor | None = None,
) -> InnerTuningResult:
    """Executa busca Bayesiana Optuna exclusivamente nas dobras internas de `outer_fold`.

    Garantias anti-vazamento:
    - Rejeita qualquer presenca de `outer_fold.val_match_ids` ou `forbidden_ids`
      (calibracao P1 / teste 2026) nas dobras internas.
    - Cada trial constroi modelo e preprocessador do zero dentro de cada dobra interna.
    """
    cfg = budget or TuningBudget()
    t0 = time.perf_counter()

    inner_folds = harness.inner_folds(outer_fold, records)
    blocked = set(outer_fold.val_match_ids) | set(forbidden_ids)

    # Verifica invariantes e viabilidade de classes de cada dobra interna
    feasible_inner: list[tuple[TemporalFold, Any, Sequence[str], Any, Sequence[str]]] = []
    for inf in inner_folds:
        inf_ids = set(inf.train_match_ids) | set(inf.val_match_ids)
        overlap = inf_ids & blocked
        if overlap:
            raise TemporalSplitError(
                f"Vazamento detectado na dobra interna {inf.fold_id}: "
                f"IDs proibidos presentes ({sorted(overlap)[:5]})."
            )
        X_tr, y_tr, X_va, y_va = fold_data_builder(
            inf.train_match_ids, inf.val_match_ids, inf.train_cutoff_utc
        )
        if not _has_all_three_classes(y_tr) or len(y_va) == 0:
            continue
        feasible_inner.append((inf, X_tr, y_tr, X_va, y_va))

    if not feasible_inner:
        return InnerTuningResult(
            outer_fold_id=outer_fold.fold_id,
            best_params=dict(default_params),
            best_inner_log_loss=None,
            n_trials_requested=cfg.n_trials,
            n_trials_completed=0,
            elapsed_seconds=time.perf_counter() - t0,
            inner_fold_ids=tuple(f.fold_id for f in inner_folds),
            note="Sem dobra interna viavel com as 3 classes H/D/A; usando hiperparametros padrao.",
        )

    def objective(trial: optuna.Trial) -> float:
        params = search_space(trial)
        losses: list[float] = []
        for inf, X_tr, y_tr, X_va, y_va in feasible_inner:
            if fit_auditor is not None:
                fit_auditor.record_fit(
                    component_name=f"inner_tuning:{inf.fold_id}",
                    fold_id=inf.fold_id,
                    cutoff_utc=inf.train_cutoff_utc,
                    train_match_ids=inf.train_match_ids,
                    forbidden_match_ids=blocked | set(inf.val_match_ids),
                )
            model = model_factory(params)
            model.fit(
                X_tr,
                y_tr,
                cutoff_utc=inf.train_cutoff_utc.isoformat(),
                auxiliary_xg_cutoff_utc=inf.auxiliary_xg_cutoff_utc.isoformat(),
            )
            probs = model.predict_proba(X_va)
            losses.append(multiclass_log_loss(y_va, probs))
        return float(np.mean(losses))

    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout_seconds)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return InnerTuningResult(
            outer_fold_id=outer_fold.fold_id,
            best_params=dict(default_params),
            best_inner_log_loss=None,
            n_trials_requested=cfg.n_trials,
            n_trials_completed=0,
            elapsed_seconds=time.perf_counter() - t0,
            inner_fold_ids=tuple(f.fold_id for f, *_ in feasible_inner),
            note="Nenhum trial completo dentro do orcamento; usando hiperparametros padrao.",
        )

    best_params = dict(default_params)
    best_params.update(dict(study.best_params))
    return InnerTuningResult(
        outer_fold_id=outer_fold.fold_id,
        best_params=best_params,
        best_inner_log_loss=float(study.best_value),
        n_trials_requested=cfg.n_trials,
        n_trials_completed=len(completed),
        elapsed_seconds=time.perf_counter() - t0,
        inner_fold_ids=tuple(f.fold_id for f, *_ in feasible_inner),
    )


def run_nested_temporal_oof(
    *,
    records: Sequence[TemporalMatchRecord],
    harness: WalkForwardHarness,
    fold_data_builder: FoldDataBuilder,
    model_factory: ModelFactory,
    search_space: SearchSpaceFn,
    default_params: Mapping[str, Any],
    model_name: str = "xgboost",
    budget: TuningBudget | None = None,
    fit_auditor: FitCutoffAuditor | None = None,
) -> NestedOOFResult:
    """Executa walk-forward externo com tuning interno Optuna isolado por dobra.

    Bloqueia estritamente o bloco de calibracao P1 e a temporada de teste final (2026).
    """
    t_start = time.perf_counter()
    cfg = budget or TuningBudget()
    partition = harness.partition(records)
    outer_folds = harness.outer_folds(records, include_warmup_in_train=False)
    if not outer_folds:
        raise TemporalSplitError("Nenhuma dobra externa OOF gerada pelo WalkForwardHarness.")

    forbidden_ids = frozenset(
        r.match_id for r in (*partition.calibration_p1_matches, *partition.final_test_matches)
    )
    by_id = {r.match_id: r for r in records}
    test_seasons = set(harness.config.final_test_seasons)

    fold_results: list[NestedFoldResult] = []
    oof_ids: list[str] = []
    oof_y: list[str] = []
    oof_probs_list: list[np.ndarray] = []
    oof_base_list: list[np.ndarray] = []

    for fold in outer_folds:
        for mid in (*fold.train_match_ids, *fold.val_match_ids):
            if mid in forbidden_ids or by_id[mid].season in test_seasons:
                raise TemporalSplitError(
                    f"Vazamento de calibracao/teste detectado na dobra externa {fold.fold_id}: {mid}."
                )

        tuning_res = tune_on_inner_folds(
            outer_fold=fold,
            records=records,
            harness=harness,
            fold_data_builder=fold_data_builder,
            model_factory=model_factory,
            search_space=search_space,
            default_params=default_params,
            budget=cfg,
            forbidden_ids=forbidden_ids,
            fit_auditor=fit_auditor,
        )

        X_tr, y_tr, X_va, y_va = fold_data_builder(
            fold.train_match_ids, fold.val_match_ids, fold.train_cutoff_utc
        )
        if not _has_all_three_classes(y_tr):
            continue

        if fit_auditor is not None:
            fit_auditor.record_fit(
                component_name=f"outer_fit:{fold.fold_id}",
                fold_id=fold.fold_id,
                cutoff_utc=fold.train_cutoff_utc,
                train_match_ids=fold.train_match_ids,
                forbidden_match_ids=forbidden_ids | set(fold.val_match_ids),
            )

        model = model_factory(tuning_res.best_params)
        model.fit(
            X_tr,
            y_tr,
            cutoff_utc=fold.train_cutoff_utc.isoformat(),
            auxiliary_xg_cutoff_utc=fold.auxiliary_xg_cutoff_utc.isoformat(),
        )
        val_probs = model.predict_proba(X_va)

        baseline = TrainFrequencyBaseline().fit(list(y_tr))
        base_probs = baseline.predict_proba(len(y_va))

        val_metrics = evaluate_classification(list(y_va), val_probs)
        base_metrics = evaluate_classification(list(y_va), base_probs)

        fold_results.append(
            NestedFoldResult(
                fold_id=fold.fold_id,
                train_cutoff_utc=fold.train_cutoff_utc.isoformat(),
                auxiliary_xg_cutoff_utc=fold.auxiliary_xg_cutoff_utc.isoformat(),
                val_start_utc=fold.val_start_utc.isoformat(),
                val_end_utc=fold.val_end_utc.isoformat(),
                n_train=len(y_tr),
                n_val=len(y_va),
                tuning=tuning_res,
                val_metrics=val_metrics,
                baseline_metrics=base_metrics,
            )
        )
        oof_ids.extend(fold.val_match_ids)
        oof_y.extend(str(lbl) for lbl in y_va)
        oof_probs_list.append(val_probs)
        oof_base_list.append(base_probs)

    if not fold_results:
        raise RuntimeError("Nenhuma dobra externa OOF viavel com as 3 classes H/D/A.")

    all_probs = np.vstack(oof_probs_list)
    all_base = np.vstack(oof_base_list)
    return NestedOOFResult(
        model_name=model_name,
        oof_match_ids=tuple(oof_ids),
        oof_y_true=tuple(oof_y),
        oof_probs=all_probs,
        oof_baseline_probs=all_base,
        overall_metrics=evaluate_classification(oof_y, all_probs),
        overall_baseline_metrics=evaluate_classification(oof_y, all_base),
        fold_results=tuple(fold_results),
        total_elapsed_seconds=time.perf_counter() - t_start,
        n_trials_per_fold=cfg.n_trials,
        dev_seasons=harness.config.development_seasons,
        final_test_excluded=harness.config.final_test_seasons,
    )


# ---------------------------------------------------------------------------
# CLI de desenvolvimento (`python -m cbp.models.tuning --develop --trials 20`)
# ---------------------------------------------------------------------------

app = typer.Typer(
    help="Treino OOF aninhado e tuning Optuna em desenvolvimento (bloqueia teste final 2026)."
)


@app.command()
def main(
    model_type: str = typer.Option(
        "xgboost",
        "--model",
        help="Modelo base a otimizar em desenvolvimento: 'xgboost', 'dnn' ou 'lstm'.",
    ),
    develop: bool = typer.Option(
        True,
        "--develop/--no-develop",
        help="Modo de desenvolvimento (obrigatoriamente exclui 2026).",
    ),
    trials: int = typer.Option(
        DEFAULT_OPTUNA_TRIALS,
        "--trials",
        min=1,
        help="Orcamento de trials Optuna por dobra externa (padrao: 20).",
    ),
    device: str = typer.Option(
        "cuda",
        "--device",
        help="Dispositivo PyTorch CUDA obrigatorio para DNN/LSTM ('cuda'; 'auto' exige CUDA).",
    ),
    db_path: Path | None = typer.Option(None, help="Caminho do SQLite (padrao: CBP_DB_PATH)."),
    splits_config: Path = typer.Option(
        DEFAULT_SPLITS_CONFIG_PATH, help="Arquivo JSON de splits temporais."
    ),
    xg_model_version: str | None = typer.Option(
        None, help="Versao de xG OOF no SQLite (ex: xg_xgb_v1_oof)."
    ),
    save_model_dir: Path | None = typer.Option(
        None, help="Diretorio opcional para salvar modelo ajustado no pool de desenvolvimento."
    ),
    seed: int = typer.Option(42, help="Seed deterministica para Optuna, XGBoost e PyTorch."),
) -> None:
    """Executa tuning interno Optuna + OOF walk-forward no periodo de desenvolvimento (<= 2025)."""
    if not develop:
        raise typer.BadParameter(
            "Avaliacao final (2026) e bloqueada nesta CLI; use --develop (avaliacao final ocorre na etapa 19)."
        )
    norm_model = model_type.strip().lower()
    if norm_model not in ("xgboost", "dnn", "lstm"):
        raise typer.BadParameter("model deve ser 'xgboost', 'dnn' ou 'lstm'.")

    cfg = load_config()
    resolved_db = db_path or cfg.db_path
    split_cfg = load_temporal_split_config(splits_config)
    harness = WalkForwardHarness(split_cfg)

    db = SQLiteDatabase(resolved_db, auto_initialize=True)
    repo = StoreRepository(db)

    # Carrega partidas exclusivamente de desenvolvimento (bloqueando 2026)
    dev_seasons = set(split_cfg.development_seasons)
    test_seasons = set(split_cfg.final_test_seasons)
    allowed_seasons = sorted(dev_seasons - test_seasons)

    store = FeatureStore.from_repository(
        repo,
        config=FeatureStoreConfig(xg_model_version=xg_model_version, xg_is_oof=True),
        allowed_seasons=allowed_seasons,
    )

    conn = db.connect()
    season_placeholders = ",".join("?" for _ in allowed_seasons)
    rows = conn.execute(
        f"""
        SELECT id, season, rodada, data_hora, mandante_id, visitante_id, placar_m, placar_v, status
        FROM matches
        WHERE season IN ({season_placeholders})
          AND data_hora IS NOT NULL AND status = ? AND placar_m IS NOT NULL AND placar_v IS NOT NULL
        ORDER BY data_hora, id
        """,
        (*allowed_seasons, MatchStatus.FINALIZADO.value),
    ).fetchall()

    targets: list[TargetMatchSpec] = []
    records: list[TemporalMatchRecord] = []
    labels_by_id: dict[str, str] = {}

    for r in rows:
        season = int(r["season"])
        if season not in allowed_seasons:
            continue
        ko = datetime.fromisoformat(str(r["data_hora"]))
        if ko.tzinfo is None:
            ko = ko.replace(tzinfo=timezone.utc)
        ko_utc = ko.astimezone(timezone.utc)
        mid = str(r["id"])
        targets.append(
            TargetMatchSpec(
                match_id=mid,
                season=season,
                kickoff_utc=ko_utc,
                mandante_id=str(r["mandante_id"]),
                visitante_id=str(r["visitante_id"]),
                rodada=int(r["rodada"]) if r["rodada"] is not None else None,
            )
        )
        records.append(TemporalMatchRecord(match_id=mid, season=season, kickoff_utc=ko_utc))
        labels_by_id[mid] = match_result_label(int(r["placar_m"]), int(r["placar_v"]))

    if norm_model == "lstm":
        seq_dataset, meta = store.build_sequences(targets)

        def fold_data_builder(
            train_ids: tuple[str, ...],
            val_ids: tuple[str, ...],
            _cutoff: datetime,
        ) -> tuple[Any, list[str], Any, list[str]]:
            return (
                subset_sequential_dataset(seq_dataset, train_ids),
                [labels_by_id[mid] for mid in train_ids],
                subset_sequential_dataset(seq_dataset, val_ids),
                [labels_by_id[mid] for mid in val_ids],
            )

        factory: ModelFactory = lambda params: SequenceLSTMModel(
            hyperparameters={**params, "random_state": seed},
            device=device,
        )
        space: SearchSpaceFn = lambda trial: lstm_search_space(
            trial, max_sequence_length=seq_dataset.shape[1]
        )
        defaults: dict[str, Any] = {"random_state": seed}
        tabular_df = None
    else:
        tabular_df, meta = store.build_tabular(targets)

        def fold_data_builder(
            train_ids: tuple[str, ...],
            val_ids: tuple[str, ...],
            _cutoff: datetime,
        ) -> tuple[Any, list[str], Any, list[str]]:
            assert tabular_df is not None
            X_tr = tabular_df.loc[list(train_ids)]
            y_tr = [labels_by_id[mid] for mid in train_ids]
            X_va = tabular_df.loc[list(val_ids)]
            y_va = [labels_by_id[mid] for mid in val_ids]
            return X_tr, y_tr, X_va, y_va

        if norm_model == "xgboost":
            factory = lambda params: XGBoostMatchModel(
                hyperparameters={**params, "random_state": seed}
            )
            space = xgboost_search_space
            defaults = {"random_state": seed}
        else:
            factory = lambda params: TabularDNNModel(
                hyperparameters={**params, "random_state": seed},
                device=device,
            )
            space = dnn_search_space
            defaults = {"random_state": seed}
        seq_dataset = None

    oof_res = run_nested_temporal_oof(
        records=records,
        harness=harness,
        fold_data_builder=fold_data_builder,
        model_factory=factory,
        search_space=space,
        default_params=defaults,
        model_name=norm_model,
        budget=TuningBudget(n_trials=trials, seed=seed),
    )

    output = oof_res.to_summary_dict()
    output["feature_schema_hash"] = meta.schema_hash

    if save_model_dir is not None:
        part = harness.partition(records)
        dev_pool_ids = [r.match_id for r in part.development_oof_pool]
        last_best = oof_res.fold_results[-1].tuning.best_params
        final_dev_model = factory(last_best)
        fit_X: Any = (
            subset_sequential_dataset(seq_dataset, dev_pool_ids)
            if seq_dataset is not None
            else tabular_df.loc[dev_pool_ids]  # type: ignore[union-attr]
        )
        final_dev_model.fit(
            fit_X,
            [labels_by_id[mid] for mid in dev_pool_ids],
            cutoff_utc=max(r.kickoff_utc for r in part.development_oof_pool).isoformat(),
            schema_hash=meta.schema_hash,
            xg_model_version=xg_model_version,
        )
        final_dev_model.save(save_model_dir)
        output["saved_dev_model_dir"] = str(save_model_dir)

    typer.echo(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    app()


__all__ = [
    "DEFAULT_OPTUNA_TRIALS",
    "FoldDataBuilder",
    "InnerTuningResult",
    "ModelFactory",
    "NestedFoldResult",
    "NestedOOFResult",
    "SearchSpaceFn",
    "TuningBudget",
    "app",
    "run_nested_temporal_oof",
    "tune_on_inner_folds",
]
