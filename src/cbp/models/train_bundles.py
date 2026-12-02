"""Treino real reproduzivel P1/P3/P2 em CUDA, exclusivamente em 2022--2025.

O teste final e outro comando: este modulo recusa qualquer execucao depois de
iniciado o portao final e nunca consulta resultados de 2026. OOF de treino e
auxiliares congelados de inferencia sao regimes explicitamente distintos.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import typer

from cbp.eval.metrics import TrainFrequencyBaseline, evaluate_classification
from cbp.eval.walk_forward import TemporalMatchRecord, TemporalSplitError, WalkForwardHarness, load_temporal_split_config
from cbp.features.store import FeatureStore, FeatureStoreConfig, FeatureStoreSnapshot
from cbp.features.tabular import TargetMatchSpec
from cbp.gpu import require_cuda
from cbp.models.bundle import P1EnsembleBundle, collect_runtime_versions, hash_auxiliary_files
from cbp.models.calibration import fit_and_freeze_calibrated_bundle, select_calibration_method_internal
from cbp.models.dnn_model import TabularDNNModel, dnn_search_space
from cbp.models.evaluation import evaluate_ensemble, jsonable
from cbp.models.lstm_model import SequenceLSTMModel, lstm_search_space, subset_sequential_dataset
from cbp.models.oof import BaseModelOOFSpec, OOFBundle, generate_oof, hash_match_ids
from cbp.models.pipeline import DEVELOPMENT_SEASONS, HISTORY_SEASONS, build_auxiliary_feature_store, load_development_matches
from cbp.models.prematch_xg import (
    DEFAULT_P3_XGB_PARAMS, PreMatchXGRegressor, TrainHistoricalXGBaseline,
    build_p3_bundle_metadata, load_prematch_xg_bundle, save_prematch_xg_bundle,
)
from cbp.models.score_distribution import (
    P2_RATE_FLOOR, ScoreDistributionBundle, ScoreFitSample, compare_against_poisson_baseline,
    fit_dixon_coles_params, load_score_distribution_bundle, save_score_distribution_bundle,
)
from cbp.models.stacking import (
    SimpleAverageEnsemble, StackedEnsemble, WeightedAverageEnsemble, build_meta_temporal_splits,
)
from cbp.models.train_prematch_xg import (
    build_target_coverage_report, load_oof_xg_targets_from_repository, run_prematch_xg_walk_forward,
)
from cbp.models.tuning import TuningBudget
from cbp.models.xgboost_model import XGBoostMatchModel, xgboost_search_space
from cbp.store import SQLiteDatabase, StoreRepository

OOF_XG_VERSION = "xg_xgb_v1_oof"
MODEL_NAMES = ("xgboost", "dnn", "lstm")
P1_VERSION, P3_VERSION, P2_VERSION = "p1_cuda_v1", "p3_cuda_v1", "p2_cuda_v1"


def _utc(value: Any) -> datetime:
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if result.tzinfo is None:
        raise TemporalSplitError("Kickoff sem timezone.")
    return result.astimezone(timezone.utc)


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assert_development_open(artifacts_dir: Path | str) -> None:
    """Depois da primeira exposicao final nenhum treino/tuning volta a executar."""
    final = Path(artifacts_dir) / "final_eval_2026"
    if final.exists() and any(final.iterdir()):
        raise TemporalSplitError("Avaliacao final 2026 iniciada: treino/refit/tuning bloqueados.")


def records_and_targets(frame: pd.DataFrame) -> tuple[list[TemporalMatchRecord], list[TargetMatchSpec], dict[str, str]]:
    if frame.empty or set(frame["season"].astype(int)) - set(DEVELOPMENT_SEASONS):
        raise TemporalSplitError("Treino exige exclusivamente desenvolvimento 2022--2025 nao vazio.")
    records, targets, labels = [], [], {}
    for row in frame.to_dict("records"):
        mid, season, ko = str(row["match_id"]), int(row["season"]), _utc(row["kickoff_utc"])
        if ko.year != season or mid in labels:
            raise TemporalSplitError("Temporada/data divergente ou ID duplicado no desenvolvimento.")
        home, away = int(row["goals_home"]), int(row["goals_away"])
        round_number = None if pd.isna(row["rodada"]) else int(row["rodada"])
        records.append(TemporalMatchRecord(mid, season, ko, rodada=round_number))
        targets.append(TargetMatchSpec(mid, season, ko, str(row["mandante_id"]), str(row["visitante_id"]), rodada=round_number))
        labels[mid] = "H" if home > away else "D" if home == away else "A"
    return records, targets, labels


def validate_reused_oof(bundle: OOFBundle, *, records: Sequence[TemporalMatchRecord], labels: Mapping[str, str],
                        snapshot: FeatureStoreSnapshot, harness: WalkForwardHarness) -> None:
    """Confere dados/rotulos, schemas, particoes, IDs e cortes de cada dobra reutilizada."""
    manifest, frame = bundle.manifest, bundle.predictions
    partition = harness.partition(records)
    if (manifest.model_names != MODEL_NAMES or manifest.xg_model_version != OOF_XG_VERSION
            or manifest.split_config_version != harness.config.config_version
            or manifest.n_total_records != len(records)
            or tuple(manifest.dev_seasons) != tuple(harness.config.development_seasons)
            or manifest.excluded_calibration_p1_ids_sha256 != hash_match_ids(partition.calibration_p1_ids)):
        raise TemporalSplitError("OOF reutilizado diverge de modelos, registros, versao ou particao temporal.")
    if (set(manifest.feature_schema_hashes) != set(MODEL_NAMES)
            or any(value != snapshot.metadata.schema_hash for value in manifest.feature_schema_hashes.values())):
        raise TemporalSplitError("Schema do OOF reutilizado diverge das features de treino.")
    by_id = {r.match_id: r for r in records}
    for row in frame.to_dict("records"):
        mid = str(row["match_id"])
        if (mid not in by_id or row["y_true"] != labels[mid]
                or int(row["season"]) != by_id[mid].season
                or _utc(row["kickoff_utc"]) != by_id[mid].kickoff_utc
                or mid in partition.calibration_p1_ids):
            raise TemporalSplitError("OOF reutilizado tem rotulo/registro ou periodo divergente.")
    expected = {fold.fold_id: fold for fold in harness.outer_folds(records)}
    observed_ids: set[str] = set()
    for provenance in manifest.folds:
        fold = expected.get(provenance.fold_id)
        if (fold is None or provenance.train_ids_sha256 != hash_match_ids(fold.train_match_ids)
                or provenance.val_ids_sha256 != hash_match_ids(fold.val_match_ids)
                or _utc(provenance.cutoff_utc) != fold.train_cutoff_utc):
            raise TemporalSplitError("Proveniencia de dobra OOF reutilizada divergente.")
        observed_ids.update(fold.val_match_ids)
    if observed_ids != set(frame["match_id"].astype(str)):
        raise TemporalSplitError("IDs OOF divergem dos blocos previstos declarados.")


def crossfit_meta(oof: pd.DataFrame, *, forbidden_ids: Sequence[str], calibration_start: datetime,
                  gap_days: int = 7, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Preve cada bloco com meta-aprendiz e pesos ajustados apenas no prefixo anterior."""
    rows, chunks = [], []
    baseline_chunks: dict[str, list[np.ndarray]] = {name: [] for name in ("train_frequency", "xgboost", "simple_average", "weighted_average")}
    dates = [_utc(value) for value in oof["kickoff_utc"]]
    for tr, va in build_meta_temporal_splits(oof, n_splits=4, min_train_rows=120):
        cutoff = min(dates[i] for i in va) - timedelta(days=gap_days)
        tr = np.asarray([i for i in tr if dates[i] <= cutoff], dtype=int)
        if len(tr) < 30 or set(oof.iloc[tr]["y_true"]) != {"H", "D", "A"}:
            continue
        train, valid = oof.iloc[tr], oof.iloc[va]
        meta = StackedEnsemble(model_names=MODEL_NAMES, seed=seed).fit(
            train, forbidden_match_ids=forbidden_ids, calibration_cutoff_utc=calibration_start,
        )
        rows.append(valid)
        chunks.append(meta.predict_proba(valid))
        baseline_chunks["train_frequency"].append(TrainFrequencyBaseline().fit(train["y_true"].tolist()).predict_proba(len(valid)))
        baseline_chunks["xgboost"].append(valid[["xgboost_p_H", "xgboost_p_D", "xgboost_p_A"]].to_numpy())
        baseline_chunks["simple_average"].append(SimpleAverageEnsemble(model_names=MODEL_NAMES).predict_proba(valid))
        baseline_chunks["weighted_average"].append(WeightedAverageEnsemble(model_names=MODEL_NAMES).fit(
            train, forbidden_match_ids=forbidden_ids, calibration_cutoff_utc=calibration_start,
        ).predict_proba(valid))
    if not rows:
        raise TemporalSplitError("Sem splits viaveis para crossfit temporal do meta-aprendiz.")
    return pd.concat(rows, ignore_index=True), np.vstack(chunks), {key: np.vstack(parts) for key, parts in baseline_chunks.items()}


def _generate_oof(snapshot: FeatureStoreSnapshot, records, labels, harness, trials: int, seed: int) -> OOFBundle:
    def tabular(train, valid, cutoff):
        return snapshot.tabular.loc[list(train)], [labels[m] for m in train], snapshot.tabular.loc[list(valid)], [labels[m] for m in valid]

    def sequential(train, valid, cutoff):
        return subset_sequential_dataset(snapshot.sequential, train), [labels[m] for m in train], subset_sequential_dataset(snapshot.sequential, valid), [labels[m] for m in valid]

    specs = (
        BaseModelOOFSpec("xgboost", lambda p: XGBoostMatchModel(hyperparameters=p), tabular, xgboost_search_space,
                         {"random_state": seed}, "xgb_p1_v1", snapshot.metadata.schema_hash),
        BaseModelOOFSpec("dnn", lambda p: TabularDNNModel(hyperparameters=p, device="cuda"), tabular, dnn_search_space,
                         {"random_state": seed}, "dnn_p1_v1", snapshot.metadata.schema_hash),
        BaseModelOOFSpec("lstm", lambda p: SequenceLSTMModel(hyperparameters=p, device="cuda"), sequential,
                         lambda trial: lstm_search_space(trial, max_sequence_length=snapshot.metadata.sequence_length),
                         {"random_state": seed}, "lstm_p1_v1", snapshot.metadata.schema_hash),
    )
    return generate_oof(records=records, labels_by_id=labels, harness=harness, model_specs=specs,
                        budget=TuningBudget(n_trials=trials, seed=seed), xg_model_version=OOF_XG_VERSION)


def train_p1(repo: StoreRepository, root: Path, frame: pd.DataFrame, records, targets, labels,
             harness: WalkForwardHarness, *, reuse_oof: Path | None, trials: int, seed: int, fingerprint: str) -> dict:
    started = time.perf_counter()
    # A CLI que gerou o OOF reutilizado usa exclusivamente historico dev (sem 2021).
    train_store = FeatureStore.from_repository(repo, config=FeatureStoreConfig(xg_model_version=OOF_XG_VERSION),
                                               allowed_seasons=DEVELOPMENT_SEASONS)
    snapshot = train_store.build_all(targets)
    if reuse_oof is None:
        oof = _generate_oof(snapshot, records, labels, harness, trials, seed)
        oof_path = root / "p1" / "oof"
        oof.save(oof_path)
    else:
        oof_path = reuse_oof
        oof = OOFBundle.load(oof_path)
    validate_reused_oof(oof, records=records, labels=labels, snapshot=snapshot, harness=harness)
    split = harness.calibration_fit_split(records)
    if split is None:
        raise TemporalSplitError("Sem bloco reservado P1 viavel.")
    train_ids = list(split.train_match_ids)
    meta_oof = oof.predictions[oof.predictions["match_id"].isin(train_ids)].reset_index(drop=True)
    calibration_start = split.val_start_utc
    selection_rows, selection_probs, baseline_probs = crossfit_meta(
        meta_oof, forbidden_ids=split.val_match_ids, calibration_start=calibration_start,
        gap_days=harness.config.gap_days, seed=seed,
    )
    selection = select_calibration_method_internal(
        selection_rows, selection_rows["y_true"].tolist(), selection_probs,
        forbidden_match_ids=split.val_match_ids, calibration_cutoff_utc=calibration_start,
    )
    meta = StackedEnsemble(model_names=MODEL_NAMES, seed=seed).fit(
        meta_oof, forbidden_match_ids=split.val_match_ids, calibration_cutoff_utc=calibration_start,
    )
    final_params = oof.manifest.folds[-1].best_params_by_model
    factories = {
        "xgboost": lambda p: XGBoostMatchModel(hyperparameters=p),
        "dnn": lambda p: TabularDNNModel(hyperparameters=p, device="cuda"),
        "lstm": lambda p: SequenceLSTMModel(hyperparameters=p, device="cuda"),
    }
    models = {}
    for name in MODEL_NAMES:
        X = subset_sequential_dataset(snapshot.sequential, train_ids) if name == "lstm" else snapshot.tabular.loc[train_ids]
        models[name] = factories[name](final_params[name]).fit(
            X, [labels[m] for m in train_ids], cutoff_utc=split.train_cutoff_utc.isoformat(),
            auxiliary_xg_cutoff_utc=split.train_cutoff_utc.isoformat(),
            schema_hash=snapshot.metadata.schema_hash, xg_model_version=OOF_XG_VERSION,
        )
    aux_dir = root / "xg" / "pre_p1_calibration"
    auxiliary_store = build_auxiliary_feature_store(repo, aux_dir, persist=True)
    by_id = {target.match_id: target for target in targets}
    cal_ids = list(split.val_match_ids)
    calibration_snapshot = auxiliary_store.build_all([by_id[m] for m in cal_ids])
    aux_meta = json.loads((aux_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    bundle = P1EnsembleBundle.create(
        base_models=models, meta_learner=meta, bundle_version=P1_VERSION,
        tabular_feature_schema=calibration_snapshot.metadata.tabular_columns,
        sequence_feature_names=calibration_snapshot.metadata.sequence_feature_names,
        sequence_length=calibration_snapshot.metadata.sequence_length,
        feature_schema_hash=calibration_snapshot.metadata.schema_hash,
        cutoff_utc=split.train_cutoff_utc.isoformat(), cutoff_hours=24,
        pre_calibration_train_ids_sha256=hash_match_ids(train_ids), meta_oof_ids_sha256=hash_match_ids(meta_oof["match_id"]),
        auxiliary_xg_cutoff_utc=aux_meta["calibration_cutoff"], xg_model_version=aux_meta["model_version"],
        auxiliary_xg_bundle_dir=aux_dir,
    )
    raw_calibration = bundle.predict_proba_from_snapshot(calibration_snapshot)
    frozen = fit_and_freeze_calibrated_bundle(
        bundle=bundle, pre_calibration_train_ids=train_ids, calibration_match_ids=cal_ids,
        calibration_seasons=[by_id[m].season for m in cal_ids],
        calibration_probs=raw_calibration[["p_H", "p_D", "p_A"]].to_numpy(),
        calibration_y_true=[labels[m] for m in cal_ids], selected_method=selection.selected_method,
        expected_aux_xg_version=aux_meta["model_version"], calibration_kickoffs_utc=[by_id[m].kickoff_utc for m in cal_ids],
        reserved_calibration_match_ids=cal_ids, development_records=records, selection_result=selection, seed=seed,
    ).bundle
    output = root / "p1"
    frozen.save(output / "bundle")
    selection_report = evaluate_ensemble(
        y_true=selection_rows["y_true"].tolist(), model_probs=selection_probs,
        match_ids=selection_rows["match_id"].tolist(), seasons=selection_rows["season"].tolist(),
        kickoffs_utc=[_utc(v) for v in selection_rows["kickoff_utc"]], seed=seed,
    )
    # Este relatorio e anterior ao ajuste do calibrador; o bloco reservado nao
    # seleciona modelos. Nao apresentar o fit do calibrador como generalizacao.
    dev = {
        "model_version": P1_VERSION, "frozen": True, "device": "cuda", "seed": seed,
        "development_fingerprint": fingerprint, "runtime_versions": collect_runtime_versions(),
        "n_final_train": len(train_ids), "n_meta_oof": len(meta_oof), "n_calibration": len(cal_ids),
        "train_features": snapshot.metadata.to_dict(), "inference_features": calibration_snapshot.metadata.to_dict(),
        "train_history_seasons": list(DEVELOPMENT_SEASONS), "inference_history_seasons": list(HISTORY_SEASONS),
        "feature_regime_change_note": "Treino/validacao usam xG OOF; inferencia/calibracao usam auxiliar congelado pre_p1_calibration. Mudanca de regime identificada, sem refit do auxiliar.",
        "selected_final_params": final_params, "calibration_selection": selection.to_dict(),
        "meta_crossfit_uncalibrated": selection_report,
        "meta_crossfit_baselines": {name: jsonable(evaluate_classification(selection_rows["y_true"].tolist(), probs))
                                    for name, probs in baseline_probs.items()},
        "baseline_class_priors": list(TrainFrequencyBaseline().fit([labels[m] for m in train_ids]).priors),
        "baseline_weighted_state": WeightedAverageEnsemble(model_names=MODEL_NAMES).fit(meta_oof).to_dict(),
        "oof_source": str(oof_path), "oof_manifest_sha256": _file_hash(oof_path / "oof_manifest.json"),
        "oof_predictions_sha256": _file_hash(oof_path / "oof_predictions.parquet"),
        "oof_manifest": oof.manifest.to_dict(),
        "xg_oof_manifest_sha256": _file_hash(root / "xg" / "dev_manifest.json"),
        "oof_audit_limitation": "O campo aux_xg_ids_sha256 do gerador OOF legado usa por padrao os IDs do treino externo de P1; nao enumera todos os jogos de treino/calibracao dos modelos auxiliares, incluindo o aquecimento 2021. A proveniencia real do xG permanece em xg_xgb_v1_oof/is_oof=1 no SQLite e no dev_manifest xG (cortes, contagens e versoes por dobra). Nao se reconstruiu uma lista de IDs ausente do manifesto original.",
        "xg_oof_provenance_source": {"manifest": "artifacts/xg/dev_manifest.json", "sqlite_model_version": OOF_XG_VERSION,
                                     "is_oof": True, "available_per_fold": "train_cutoff_utc, calibration_cutoff_utc, eval_start_utc, eval_end_utc, contagens"},
        "oof_budget": {"regeneration_trials_requested": trials if reuse_oof is None else None,
                       "reused": reuse_oof is not None,
                       "reused_probe_trials_reported": 1 if reuse_oof is not None and reuse_oof.name == "oof_probe" else None,
                       "note": "OOF anterior medido reutilizado; manifesto original nao registra numero de trials. Orcamento1 do probe foi registrado na execucao anterior." if reuse_oof is not None else "Tuning aninhado regenerado."},
        "elapsed_seconds": time.perf_counter() - started,
    }
    selection_rows.assign(p_H=selection_probs[:, 0], p_D=selection_probs[:, 1], p_A=selection_probs[:, 2]).to_parquet(output / "meta_crossfit.parquet", index=False)
    _write(output / "dev_manifest.json", dev)
    return dev


def train_p3(repo: StoreRepository, root: Path, harness: WalkForwardHarness, *, seed: int, fingerprint: str) -> dict:
    started = time.perf_counter()
    specs, valid_targets, loaded_coverage = load_oof_xg_targets_from_repository(
        repo, xg_model_version=OOF_XG_VERSION, split_config=harness.config,
    )
    train_store = FeatureStore.from_repository(repo, config=FeatureStoreConfig(xg_model_version=OOF_XG_VERSION),
                                               allowed_seasons=HISTORY_SEASONS)
    result = run_prematch_xg_walk_forward(
        feature_store=train_store, dev_match_specs=specs, oof_targets=valid_targets,
        xg_target_model_version=OOF_XG_VERSION, model_version=P3_VERSION, split_config=harness.config,
        quarantined_match_ids=loaded_coverage.excluded_quarantined_match_ids,
    )
    targets_by_id = {target.match_id: target for target in valid_targets}
    valid, coverage = build_target_coverage_report(
        dev_match_specs=specs, targets_by_match_id=targets_by_id, xg_target_model_version=OOF_XG_VERSION,
        quarantined_match_ids=loaded_coverage.excluded_quarantined_match_ids,
    )
    X, train_meta = train_store.build_tabular([t.to_target_match_spec() for t in valid])
    ordered_ids = list(X.index.astype(str))
    yh, ya = [targets_by_id[m].xg_home_realized for m in ordered_ids], [targets_by_id[m].xg_away_realized for m in ordered_ids]
    params = {**DEFAULT_P3_XGB_PARAMS, **result.selected_final_params, "random_state": seed, "device": "cuda"}
    model = PreMatchXGRegressor(xgb_params=params).fit(X, yh, ya)
    aux_dir = root / "xg" / "full_dev_2025"
    inference_store = build_auxiliary_feature_store(repo, aux_dir, persist=True)
    _, inference_meta = inference_store.build_tabular([valid[-1].to_target_match_spec()])
    metadata = build_p3_bundle_metadata(
        model_version=P3_VERSION, feature_meta=inference_meta, xg_target_model_version=OOF_XG_VERSION,
        training_cutoff_utc=max(t.kickoff_utc for t in valid), dev_seasons=DEVELOPMENT_SEASONS,
        n_train_matches=len(valid), n_excluded_no_target=len(specs) - len(valid), target_coverage_rate=coverage.coverage_rate,
        split_config_version=harness.config.config_version, selected_hyperparams=params,
    )
    output = root / "p3"
    save_prematch_xg_bundle(output / "bundle", model, metadata)
    shutil.copytree(aux_dir, output / "bundle" / "auxiliary_xg", dirs_exist_ok=True)
    baseline = TrainHistoricalXGBaseline().fit(
        home_team_ids=[targets_by_id[m].mandante_id for m in ordered_ids],
        away_team_ids=[targets_by_id[m].visitante_id for m in ordered_ids], y_home=yh, y_away=ya, match_ids=ordered_ids,
    )
    oof_rows = []
    for mid, ph, pa in zip(result.evaluated_match_ids, result.oof_xg_home_pred, result.oof_xg_away_pred, strict=True):
        target = targets_by_id[mid]
        oof_rows.append({"match_id": mid, "season": target.season, "kickoff_utc": target.kickoff_utc.isoformat(),
                         "p3_home": ph, "p3_away": pa, "goals_home": target.goals_home, "goals_away": target.goals_away,
                         "xg_home_realized": target.xg_home_realized, "xg_away_realized": target.xg_away_realized})
    pd.DataFrame(oof_rows).to_parquet(output / "oof_predictions.parquet", index=False)
    dev = {"model_version": P3_VERSION, "frozen": True, "device": "cuda", "seed": seed,
           "development_fingerprint": fingerprint, "runtime_versions": collect_runtime_versions(),
           "bundle_manifest": metadata.to_dict(), "walk_forward": result.to_manifest_dict(),
           "train_features": train_meta.to_dict(), "inference_features": inference_meta.to_dict(),
           "train_history_seasons": list(HISTORY_SEASONS), "feature_regime_change_note":
               "Treino/validacao features e alvos OOF; inferencia features full_dev_2025 congelado. Alvos historicos OOF preservados.",
           "auxiliary_xg_files_sha256": hash_auxiliary_files(aux_dir),
           "baseline_xg_means": [baseline.league_home_mean, baseline.league_away_mean],
           "baseline_team_xg_means": {"home": baseline._home_team_means, "away": baseline._away_team_means},
           "elapsed_seconds": time.perf_counter() - started}
    _write(output / "dev_manifest.json", dev)
    return dev


def train_p2(root: Path, frame: pd.DataFrame, *, seed: int, fingerprint: str) -> dict:
    started = time.perf_counter()
    oof = pd.read_parquet(root / "p3" / "oof_predictions.parquet").sort_values(["kickoff_utc", "match_id"])
    if oof.empty or set(oof["season"].astype(int)) - set(DEVELOPMENT_SEASONS):
        raise TemporalSplitError("P2 exige previsoes OOF de desenvolvimento.")
    # Prefixo para estimacao/baseline e bloco posterior para selecao; horarios
    # iguais permanecem juntos e a separacao temporal respeita sete dias.
    unique_dates = sorted({_utc(t) for t in oof["kickoff_utc"]})
    validation_start = unique_dates[min(len(unique_dates) - 1, int(len(unique_dates) * 0.8))]
    train_rows = oof[oof["kickoff_utc"].map(_utc) <= validation_start - timedelta(days=7)]
    valid_rows = oof[oof["kickoff_utc"].map(_utc) >= validation_start]

    def samples(rows):
        return [ScoreFitSample(str(r.match_id), _utc(r.kickoff_utc), max(P2_RATE_FLOOR, float(r.p3_home)), max(P2_RATE_FLOOR, float(r.p3_away)),
                               int(r.goals_home), int(r.goals_away)) for r in rows.itertuples(index=False)]

    train, valid = samples(train_rows), samples(valid_rows)
    fit = fit_dixon_coles_params(train=train, valid=valid)
    distributions = [ScoreDistributionBundle(
        "1.0.0", P2_VERSION, datetime.now(timezone.utc).isoformat(), True, fit["scale"], fit["rho"],
        10, 1e-4, max(t.kickoff_utc for t in (*train, *valid)).isoformat(), DEVELOPMENT_SEASONS,
        len(train) + len(valid), OOF_XG_VERSION, None, {}, {},
    ).predict(t.xg_home, t.xg_away) for t in valid]
    comparison = compare_against_poisson_baseline(
        home_goals_true=[s.home_goals for s in valid], away_goals_true=[s.away_goals for s in valid],
        model_distributions=distributions, home_goals_train=[s.home_goals for s in train], away_goals_train=[s.away_goals for s in train],
    )
    baseline_means = [float(torch.as_tensor(frame[column].to_numpy(copy=True), dtype=torch.float64, device="cuda").mean().item())
                      for column in ("goals_home", "goals_away")]
    bundle = ScoreDistributionBundle(
        schema_version="1.0.0", bundle_version=P2_VERSION, created_at=datetime.now(timezone.utc).isoformat(), frozen=True,
        scale=fit["scale"], rho=fit["rho"], max_goals=10, tail_tolerance=1e-4,
        training_cutoff_utc=max(_utc(t) for t in frame["kickoff_utc"]).isoformat(), dev_seasons=DEVELOPMENT_SEASONS,
        n_train_matches=len(train) + len(valid), xg_target_model_version=OOF_XG_VERSION,
        feature_schema_hash=json.loads((root / "p3" / "bundle" / "bundle_manifest.json").read_text())["feature_schema_hash"],
        metrics={"temporal_selection": fit, "selected_validation_comparison": comparison, "baseline_goal_means": baseline_means},
        notes={"p3_bundle_version": P3_VERSION, "p3_input": "Predicoes P3 temporalmente OOF; alvos xG de treino tambem OOF.",
               "selection_bias": "Comparacao no bloco de selecao de escala/rho e descritiva; nao e teste independente.",
               "baseline": "Medias congeladas de gols de todo desenvolvimento 2022--2025; nenhum fit no teste.",
               "rho_constraint": "rho global selecionado viavel para taxas de treino/validacao; inferencia rejeita violacao por jogo."},
    )
    output = root / "p2"
    save_score_distribution_bundle(bundle, output)
    dev = {"model_version": P2_VERSION, "frozen": True, "device": "cuda", "seed": seed,
           "development_fingerprint": fingerprint, "runtime_versions": collect_runtime_versions(),
           "baseline_goal_means": baseline_means, "temporal_selection": fit,
           "n_baseline_train_matches": len(frame),
           "selected_validation_comparison": comparison, "n_train": len(train), "n_valid": len(valid),
           "train_ids_sha256": hash_match_ids(s.match_id for s in train), "valid_ids_sha256": hash_match_ids(s.match_id for s in valid),
           "p3_oof_sha256": _file_hash(root / "p3" / "oof_predictions.parquet"),
           "rate_floor": P2_RATE_FLOOR,
           "n_rates_floored_home": int((oof["p3_home"] < P2_RATE_FLOOR).sum()),
           "n_rates_floored_away": int((oof["p3_away"] < P2_RATE_FLOOR).sum()),
           "elapsed_seconds": time.perf_counter() - started}
    _write(output / "dev_manifest.json", dev)
    return dev


def train_bundles(*, db_path: Path | str = Path("data/cbp.db"), artifacts_dir: Path | str = Path("artifacts"),
                  reuse_oof: Path | None = None, trials: int = 20, seed: int = 42) -> dict[str, Any]:
    root = Path(artifacts_dir)
    assert_development_open(root)
    require_cuda()
    if trials < 1:
        raise ValueError("trials deve ser positivo.")
    started = time.perf_counter()
    db = SQLiteDatabase(db_path)
    repo = StoreRepository(db)
    try:
        frame = load_development_matches(repo)
        records, targets, labels = records_and_targets(frame)
        fingerprint = hashlib.sha256(frame.to_json(orient="records").encode()).hexdigest()
        harness = WalkForwardHarness(load_temporal_split_config())
        result = {}
        for stage in ("p1", "p3", "p2"):
            assert_development_open(root)
            typer.echo(f"[{datetime.now(timezone.utc).isoformat()}] Preparando {stage} em CUDA", err=True)
            dev_path = root / stage / "dev_manifest.json"
            if dev_path.exists():
                saved = json.loads(dev_path.read_text(encoding="utf-8"))
                if saved.get("development_fingerprint") != fingerprint or not saved.get("frozen"):
                    raise TemporalSplitError(f"Checkpoint {stage} incompativel; nao sobrescrever bundle existente.")
                if stage == "p1":
                    frozen = P1EnsembleBundle.load(root / "p1" / "bundle")
                    if not frozen.manifest.frozen:
                        raise TemporalSplitError("Checkpoint P1 nao congelado.")
                elif stage == "p3":
                    _, metadata = load_prematch_xg_bundle(root / "p3" / "bundle")
                    if not metadata.frozen:
                        raise TemporalSplitError("Checkpoint P3 nao congelado.")
                elif not load_score_distribution_bundle(root / "p2").frozen:
                    raise TemporalSplitError("Checkpoint P2 nao congelado.")
                result[stage] = saved
                continue
            if (root / stage / "bundle_manifest.json").exists() or (root / stage / "bundle" / "bundle_manifest.json").exists():
                raise TemporalSplitError(f"Bundle {stage} existe sem checkpoint completo; nao sobrescrever.")
            if stage == "p1":
                result[stage] = train_p1(repo, root, frame, records, targets, labels, harness,
                                        reuse_oof=reuse_oof, trials=trials, seed=seed, fingerprint=fingerprint)
            elif stage == "p3":
                result[stage] = train_p3(repo, root, harness, seed=seed, fingerprint=fingerprint)
            else:
                result[stage] = train_p2(root, frame, seed=seed, fingerprint=fingerprint)
            typer.echo(f"[{datetime.now(timezone.utc).isoformat()}] {stage} congelado", err=True)
        summary = {"created_at": datetime.now(timezone.utc).isoformat(), "device": "cuda", "seed": seed,
                   "development_fingerprint": fingerprint, "stages": {k: {"model_version": v["model_version"], "frozen": v["frozen"],
                      "elapsed_seconds": v["elapsed_seconds"]} for k, v in result.items()},
                   "elapsed_seconds_this_invocation": time.perf_counter() - started,
                   "final_evaluation": "Nao executada por este comando; 2026 permanece reservado."}
        _write(root / "training_manifest.json", summary)
        return summary
    finally:
        db.close()


app = typer.Typer(help="Treinar e congelar P1/P3/P2 em CUDA, sem consultar teste final 2026.")


@app.command()
def main(db_path: Path = typer.Option(Path("data/cbp.db")), artifacts_dir: Path = typer.Option(Path("artifacts")),
         reuse_oof: Path | None = typer.Option(None, help="OOF anterior validado; evita regenerar tuning aninhado."),
         trials: int = typer.Option(20, min=1), seed: int = typer.Option(42)) -> None:
    typer.echo(json.dumps(train_bundles(db_path=db_path, artifacts_dir=artifacts_dir, reuse_oof=reuse_oof,
                                      trials=trials, seed=seed), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
