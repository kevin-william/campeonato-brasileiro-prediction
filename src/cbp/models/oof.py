"""Geracao de predicoes out-of-fold (OOF) temporais aninhadas para stacking (R15).

Garantias anti-vazamento:
- Instancia FRESCA de cada modelo base (`XGBoost`, `DNN`, `LSTM`) por dobra externa e
  por trial interno (nunca reutiliza pesos ou preprocessadores entre dobras).
- Tuning Bayesiano executa estritamente nas dobras internas anteriores ao bloco previsto.
- Exclui estritamente:
  1. Periodos de aquecimento (`auxiliary_xg_warmup_seasons` + inicio do dev antes de `min_train_matches`).
  2. Bloco reservado de calibracao P1 (`calibration_p1`, ultimos 20% ordenados de 2025).
  3. Temporada de teste final congelada (`2026`).
- Registra auditoria formal via `FitCutoffAuditor` para tuning interno, ajuste externo e
  corte de xG auxiliar (`auxiliary_xg_cutoff_utc`).
- Persiste matriz alinhada em Parquet (`oof_predictions.parquet`) + manifesto JSON
  (`oof_manifest.json`, zero pickle) com hashes SHA-256 de proveniencia e validacao de integridade.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer

from cbp.config import load_config
from cbp.domain import MatchStatus
from cbp.eval.leakage import FitCutoffAuditor
from cbp.eval.metrics import (
    CLASSES,
    TrainFrequencyBaseline,
    encode_labels,
    evaluate_classification,
    validate_probabilities,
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
from cbp.models.base import CANONICAL_CLASSES, match_result_label, utc_now_iso
from cbp.models.dnn_model import TabularDNNModel, dnn_search_space
from cbp.models.lstm_model import (
    SequenceLSTMModel,
    lstm_search_space,
    subset_sequential_dataset,
)
from cbp.models.tuning import (
    DEFAULT_OPTUNA_TRIALS,
    FoldDataBuilder,
    ModelFactory,
    SearchSpaceFn,
    TuningBudget,
    tune_on_inner_folds,
)
from cbp.models.xgboost_model import XGBoostMatchModel, xgboost_search_space
from cbp.store import SQLiteDatabase, StoreRepository

OOF_SCHEMA_VERSION: str = "1.0.0"


def hash_match_ids(match_ids: Iterable[str]) -> str:
    """Calcula SHA-256 deterministico de lista ordenada de IDs unicos."""
    unique_sorted = sorted({str(mid) for mid in match_ids})
    raw = json.dumps(unique_sorted, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def prob_columns_for_model(model_name: str) -> tuple[str, str, str]:
    """Retorna os 3 nomes canonicos de colunas de probabilidade na ordem ('H', 'D', 'A')."""
    norm = model_name.strip()
    if not norm:
        raise ValueError("model_name nao pode ser vazio.")
    return (f"{norm}_p_H", f"{norm}_p_D", f"{norm}_p_A")


@dataclass(frozen=True, slots=True)
class BaseModelOOFSpec:
    """Especificacao de um modelo base participante da matriz OOF de stacking."""

    name: str
    model_factory: ModelFactory
    fold_data_builder: FoldDataBuilder
    search_space: SearchSpaceFn
    default_params: Mapping[str, Any]
    model_version: str
    feature_schema_hash: str | None = None
    aux_xg_ids_fn: Callable[[TemporalFold], Sequence[str]] | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("BaseModelOOFSpec.name nao pode ser vazio.")


@dataclass(frozen=True, slots=True)
class OOFFoldProvenance:
    """Proveniência completa de uma dobra externa OOF."""

    fold_id: str
    cutoff_utc: str
    auxiliary_xg_cutoff_utc: str
    val_start_utc: str
    val_end_utc: str
    n_train: int
    n_val: int
    train_ids_sha256: str
    val_ids_sha256: str
    tuning_ids_sha256: str
    aux_xg_ids_sha256: str
    inner_fold_ids: tuple[str, ...]
    best_params_by_model: dict[str, dict[str, Any]]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "cutoff_utc": self.cutoff_utc,
            "auxiliary_xg_cutoff_utc": self.auxiliary_xg_cutoff_utc,
            "val_start_utc": self.val_start_utc,
            "val_end_utc": self.val_end_utc,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "train_ids_sha256": self.train_ids_sha256,
            "val_ids_sha256": self.val_ids_sha256,
            "tuning_ids_sha256": self.tuning_ids_sha256,
            "aux_xg_ids_sha256": self.aux_xg_ids_sha256,
            "inner_fold_ids": list(self.inner_fold_ids),
            "best_params_by_model": {
                k: dict(v) for k, v in self.best_params_by_model.items()
            },
            "elapsed_seconds": self.elapsed_seconds,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> OOFFoldProvenance:
        return cls(
            fold_id=str(payload["fold_id"]),
            cutoff_utc=str(payload["cutoff_utc"]),
            auxiliary_xg_cutoff_utc=str(payload["auxiliary_xg_cutoff_utc"]),
            val_start_utc=str(payload["val_start_utc"]),
            val_end_utc=str(payload["val_end_utc"]),
            n_train=int(payload["n_train"]),
            n_val=int(payload["n_val"]),
            train_ids_sha256=str(payload["train_ids_sha256"]),
            val_ids_sha256=str(payload["val_ids_sha256"]),
            tuning_ids_sha256=str(payload["tuning_ids_sha256"]),
            aux_xg_ids_sha256=str(payload["aux_xg_ids_sha256"]),
            inner_fold_ids=tuple(str(x) for x in payload["inner_fold_ids"]),
            best_params_by_model={
                str(k): dict(v) for k, v in payload["best_params_by_model"].items()
            },
            elapsed_seconds=float(payload["elapsed_seconds"]),
        )


@dataclass(frozen=True, slots=True)
class OOFManifest:
    """Manifesto imutavel da matriz OOF para treino do meta-aprendiz (stacking)."""

    schema_version: str
    created_at: str
    classes: tuple[str, str, str]
    model_names: tuple[str, ...]
    model_versions: dict[str, str]
    feature_schema_hashes: dict[str, str | None]
    xg_model_version: str | None
    split_config_version: str
    dev_seasons: tuple[int, ...]
    calibration_p1_season: int
    final_test_excluded: tuple[int, ...]
    n_total_records: int
    n_oof_rows: int
    n_warmup_excluded: int
    n_calibration_excluded: int
    n_final_test_excluded: int
    excluded_warmup_ids_sha256: str
    excluded_calibration_p1_ids_sha256: str
    excluded_final_test_ids_sha256: str
    oof_match_ids_sha256: str
    model_metrics: dict[str, dict[str, Any]]
    skipped_folds: tuple[dict[str, str], ...]
    folds: tuple[OOFFoldProvenance, ...]
    total_elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "classes": list(self.classes),
            "model_names": list(self.model_names),
            "model_versions": dict(self.model_versions),
            "feature_schema_hashes": dict(self.feature_schema_hashes),
            "xg_model_version": self.xg_model_version,
            "split_config_version": self.split_config_version,
            "dev_seasons": list(self.dev_seasons),
            "calibration_p1_season": self.calibration_p1_season,
            "final_test_excluded": list(self.final_test_excluded),
            "n_total_records": self.n_total_records,
            "n_oof_rows": self.n_oof_rows,
            "n_warmup_excluded": self.n_warmup_excluded,
            "n_calibration_excluded": self.n_calibration_excluded,
            "n_final_test_excluded": self.n_final_test_excluded,
            "excluded_warmup_ids_sha256": self.excluded_warmup_ids_sha256,
            "excluded_calibration_p1_ids_sha256": self.excluded_calibration_p1_ids_sha256,
            "excluded_final_test_ids_sha256": self.excluded_final_test_ids_sha256,
            "oof_match_ids_sha256": self.oof_match_ids_sha256,
            "model_metrics": dict(self.model_metrics),
            "skipped_folds": [dict(sf) for sf in self.skipped_folds],
            "folds": [f.to_dict() for f in self.folds],
            "total_elapsed_seconds": self.total_elapsed_seconds,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> OOFManifest:
        classes = tuple(str(c) for c in payload["classes"])
        if classes != CANONICAL_CLASSES:
            raise ValueError(f"Classes invalidas no manifesto OOF: {classes!r}.")
        return cls(
            schema_version=str(payload["schema_version"]),
            created_at=str(payload["created_at"]),
            classes=(classes[0], classes[1], classes[2]),
            model_names=tuple(str(m) for m in payload["model_names"]),
            model_versions={str(k): str(v) for k, v in payload["model_versions"].items()},
            feature_schema_hashes={
                str(k): (str(v) if v is not None else None)
                for k, v in payload["feature_schema_hashes"].items()
            },
            xg_model_version=(
                str(payload["xg_model_version"])
                if payload.get("xg_model_version") is not None
                else None
            ),
            split_config_version=str(payload["split_config_version"]),
            dev_seasons=tuple(int(s) for s in payload["dev_seasons"]),
            calibration_p1_season=int(payload["calibration_p1_season"]),
            final_test_excluded=tuple(int(s) for s in payload["final_test_excluded"]),
            n_total_records=int(payload["n_total_records"]),
            n_oof_rows=int(payload["n_oof_rows"]),
            n_warmup_excluded=int(payload["n_warmup_excluded"]),
            n_calibration_excluded=int(payload["n_calibration_excluded"]),
            n_final_test_excluded=int(payload["n_final_test_excluded"]),
            excluded_warmup_ids_sha256=str(payload["excluded_warmup_ids_sha256"]),
            excluded_calibration_p1_ids_sha256=str(payload["excluded_calibration_p1_ids_sha256"]),
            excluded_final_test_ids_sha256=str(payload["excluded_final_test_ids_sha256"]),
            oof_match_ids_sha256=str(payload["oof_match_ids_sha256"]),
            model_metrics={str(k): dict(v) for k, v in payload["model_metrics"].items()},
            skipped_folds=tuple(dict(sf) for sf in payload.get("skipped_folds", ())),
            folds=tuple(OOFFoldProvenance.from_dict(f) for f in payload["folds"]),
            total_elapsed_seconds=float(payload["total_elapsed_seconds"]),
        )


def validate_oof_dataframe(df: pd.DataFrame, model_names: Sequence[str]) -> None:
    """Valida unicidade, ordenacao cronologica, rotulos H/D/A e probabilidades somando 1."""
    required_meta = (
        "match_id",
        "season",
        "kickoff_utc",
        "fold_id",
        "cutoff_utc",
        "auxiliary_xg_cutoff_utc",
        "y_true",
    )
    missing_meta = [c for c in required_meta if c not in df.columns]
    if missing_meta:
        raise ValueError(f"Colunas obrigatorias ausentes no OOF DataFrame: {missing_meta}.")
    if len(df) == 0:
        raise ValueError("OOF DataFrame nao pode ser vazio.")

    if df["match_id"].isna().any():
        raise ValueError("OOF DataFrame contem match_id nulo.")
    if not df["match_id"].is_unique:
        raise ValueError("OOF DataFrame contem match_id duplicado.")

    # Verifica ordenacao cronologica nao decrescente por (kickoff_utc, match_id)
    keys = list(zip(df["kickoff_utc"].astype(str), df["match_id"].astype(str), strict=True))
    if keys != sorted(keys):
        raise ValueError("OOF DataFrame deve estar ordenado por (kickoff_utc, match_id).")

    valid_labels = set(CLASSES)
    bad_labels = set(df["y_true"].astype(str)) - valid_labels
    if bad_labels:
        raise ValueError(f"Rotulos y_true invalidos no OOF DataFrame: {sorted(bad_labels)}.")

    for model_name in model_names:
        cols = list(prob_columns_for_model(model_name))
        missing_p = [c for c in cols if c not in df.columns]
        if missing_p:
            raise ValueError(f"Colunas de probabilidade ausentes para '{model_name}': {missing_p}.")
        probs = df[cols].to_numpy(dtype=np.float64, copy=False)
        if np.isnan(probs).any():
            raise ValueError(f"Probabilidades OOF de '{model_name}' contem NaN.")
        validate_probabilities(probs, n_expected=len(df), atol=1e-6)


@dataclass(frozen=True, slots=True)
class OOFBundle:
    """Pacote completo de predicoes OOF alinhadas + manifesto de proveniencia."""

    predictions: pd.DataFrame
    manifest: OOFManifest

    def save(self, artifact_dir: Path | str) -> Path:
        """Persiste `oof_predictions.parquet` e `oof_manifest.json` (sem pickle)."""
        validate_oof_dataframe(self.predictions, self.manifest.model_names)
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.predictions.to_parquet(out_dir / "oof_predictions.parquet", index=False)
        (out_dir / "oof_manifest.json").write_text(
            json.dumps(self.manifest.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load(cls, artifact_dir: Path | str) -> OOFBundle:
        """Carrega e valida integridade SHA-256 e invariantes probabilisticos do OOFBundle."""
        in_dir = Path(artifact_dir)
        manifest_raw = json.loads((in_dir / "oof_manifest.json").read_text(encoding="utf-8"))
        manifest = OOFManifest.from_dict(manifest_raw)
        df = pd.read_parquet(in_dir / "oof_predictions.parquet")
        validate_oof_dataframe(df, manifest.model_names)

        actual_hash = hash_match_ids(df["match_id"].astype(str).tolist())
        if actual_hash != manifest.oof_match_ids_sha256:
            raise ValueError(
                f"Integridade OOF violada: oof_match_ids_sha256 esperado "
                f"{manifest.oof_match_ids_sha256}, obtido {actual_hash}."
            )
        if len(df) != manifest.n_oof_rows:
            raise ValueError(
                f"Contagem de linhas OOF divergente: manifesto={manifest.n_oof_rows}, parquet={len(df)}."
            )
        return cls(predictions=df, manifest=manifest)


def _has_all_three_classes(y: Sequence[str | int]) -> bool:
    idx = encode_labels(list(y))
    return set(int(v) for v in np.unique(idx)) == {0, 1, 2}


def generate_oof(
    *,
    records: Sequence[TemporalMatchRecord],
    labels_by_id: Mapping[str, str],
    harness: WalkForwardHarness,
    model_specs: Sequence[BaseModelOOFSpec],
    budget: TuningBudget | None = None,
    xg_model_version: str | None = None,
    fit_auditor: FitCutoffAuditor | None = None,
) -> OOFBundle:
    """Gera matriz OOF alinhada para todos os `model_specs` com tuning interno isolado por dobra.

    Regras aplicadas:
    - Instancia fresca por dobra externa e por trial interno.
    - Bloco reservado de calibracao P1 e temporada 2026 sao estritamente excluidos.
    - Warmup (temporadas de warmup + inicio do dev antes de `min_train_matches`) e excluido.
    - `FitCutoffAuditor` audita tuning interno, ajuste externo e corte de xG auxiliar.
    """
    if not model_specs:
        raise ValueError("model_specs nao pode ser vazio.")
    names = [s.name for s in model_specs]
    if len(set(names)) != len(names):
        raise ValueError(f"Nomes de modelos duplicados em model_specs: {names}.")

    t_start = time.perf_counter()
    cfg = budget or TuningBudget()
    partition = harness.partition(records)
    outer_folds = harness.outer_folds(records, include_warmup_in_train=False)
    if not outer_folds:
        raise TemporalSplitError("Nenhuma dobra externa OOF gerada pelo WalkForwardHarness.")

    cal_p1_ids = frozenset(r.match_id for r in partition.calibration_p1_matches)
    final_test_ids = frozenset(r.match_id for r in partition.final_test_matches)
    forbidden_ids = cal_p1_ids | final_test_ids
    test_seasons = set(harness.config.final_test_seasons)
    by_id = {r.match_id: r for r in records}

    auditor = fit_auditor or FitCutoffAuditor.from_records(
        records,
        frozen_test_seasons=harness.config.final_test_seasons,
        global_forbidden_ids=cal_p1_ids,
    )

    fold_provenances: list[OOFFoldProvenance] = []
    skipped_folds: list[dict[str, str]] = []
    rows: list[dict[str, Any]] = []
    baseline_probs_all: list[np.ndarray] = []

    for fold in outer_folds:
        fold_t0 = time.perf_counter()
        train_set = set(fold.train_match_ids)
        val_set = set(fold.val_match_ids)
        if train_set & val_set:
            raise TemporalSplitError(f"Sobreposicao train/val na dobra {fold.fold_id}.")
        for mid in train_set | val_set:
            if mid in forbidden_ids or by_id[mid].season in test_seasons:
                raise TemporalSplitError(
                    f"Vazamento de calibracao P1 / 2026 na dobra externa {fold.fold_id}: {mid}."
                )

        # Verifica cobertura das 3 classes H/D/A no treino antes de ajustar os modelos
        y_train_check = [labels_by_id[mid] for mid in fold.train_match_ids]
        if not _has_all_three_classes(y_train_check):
            skipped_folds.append(
                {"fold_id": fold.fold_id, "reason": "missing_class_in_outer_train"}
            )
            continue

        # Coleta IDs de tuning interno para hash de proveniencia
        inner_folds = harness.inner_folds(fold, records)
        inner_fold_ids = tuple(inf.fold_id for inf in inner_folds)
        tuning_ids_union: set[str] = set()
        for inf in inner_folds:
            tuning_ids_union.update(inf.train_match_ids)
            tuning_ids_union.update(inf.val_match_ids)

        train_hash = hash_match_ids(fold.train_match_ids)
        val_hash = hash_match_ids(fold.val_match_ids)
        tuning_hash = hash_match_ids(tuning_ids_union)

        aux_xg_ids_union: set[str] = set()
        best_params_by_model: dict[str, dict[str, Any]] = {}
        fold_probs_by_model: dict[str, np.ndarray] = {}

        for spec in model_specs:
            # Audita corte do xG auxiliar
            aux_ids = (
                tuple(spec.aux_xg_ids_fn(fold))
                if spec.aux_xg_ids_fn is not None
                else fold.train_match_ids
            )
            aux_xg_ids_union.update(aux_ids)
            auditor.record_fit(
                component_name=f"aux_xg:{spec.name}",
                fold_id=fold.fold_id,
                cutoff_utc=fold.auxiliary_xg_cutoff_utc,
                train_match_ids=aux_ids,
                forbidden_match_ids=forbidden_ids | val_set,
            )

            # Tuning interno estritamente anterior ao bloco previsto
            tuning_res = tune_on_inner_folds(
                outer_fold=fold,
                records=records,
                harness=harness,
                fold_data_builder=spec.fold_data_builder,
                model_factory=spec.model_factory,
                search_space=spec.search_space,
                default_params=spec.default_params,
                budget=cfg,
                forbidden_ids=forbidden_ids,
                fit_auditor=auditor,
            )
            best_params_by_model[spec.name] = dict(tuning_res.best_params)

            # Instancia FRESCA do modelo base para o fit externo da dobra
            X_tr, y_tr, X_va, _y_va = spec.fold_data_builder(
                fold.train_match_ids, fold.val_match_ids, fold.train_cutoff_utc
            )
            auditor.record_fit(
                component_name=f"outer_fit:{spec.name}",
                fold_id=fold.fold_id,
                cutoff_utc=fold.train_cutoff_utc,
                train_match_ids=fold.train_match_ids,
                forbidden_match_ids=forbidden_ids | val_set,
            )
            fresh_model = spec.model_factory(tuning_res.best_params)
            fresh_model.fit(
                X_tr,
                y_tr,
                cutoff_utc=fold.train_cutoff_utc.isoformat(),
                auxiliary_xg_cutoff_utc=fold.auxiliary_xg_cutoff_utc.isoformat(),
                model_version=spec.model_version,
                schema_hash=spec.feature_schema_hash,
                xg_model_version=xg_model_version,
            )
            val_probs = validate_probabilities(
                fresh_model.predict_proba(X_va), n_expected=len(fold.val_match_ids), atol=1e-6
            )
            fold_probs_by_model[spec.name] = val_probs

        aux_xg_hash = hash_match_ids(aux_xg_ids_union)

        # Baseline de frequencias ajustado exclusivamente no treino da dobra
        base_model = TrainFrequencyBaseline().fit(y_train_check)
        baseline_probs_all.append(base_model.predict_proba(len(fold.val_match_ids)))

        for row_idx, mid in enumerate(fold.val_match_ids):
            rec = by_id[mid]
            row: dict[str, Any] = {
                "match_id": mid,
                "season": int(rec.season),
                "kickoff_utc": rec.kickoff_utc.isoformat(),
                "fold_id": fold.fold_id,
                "cutoff_utc": fold.train_cutoff_utc.isoformat(),
                "auxiliary_xg_cutoff_utc": fold.auxiliary_xg_cutoff_utc.isoformat(),
                "y_true": str(labels_by_id[mid]),
                "train_ids_sha256": train_hash,
                "tuning_ids_sha256": tuning_hash,
                "aux_xg_ids_sha256": aux_xg_hash,
            }
            for spec in model_specs:
                c_h, c_d, c_a = prob_columns_for_model(spec.name)
                p = fold_probs_by_model[spec.name][row_idx]
                row[c_h] = float(p[0])
                row[c_d] = float(p[1])
                row[c_a] = float(p[2])
            rows.append(row)

        fold_provenances.append(
            OOFFoldProvenance(
                fold_id=fold.fold_id,
                cutoff_utc=fold.train_cutoff_utc.isoformat(),
                auxiliary_xg_cutoff_utc=fold.auxiliary_xg_cutoff_utc.isoformat(),
                val_start_utc=fold.val_start_utc.isoformat(),
                val_end_utc=fold.val_end_utc.isoformat(),
                n_train=len(fold.train_match_ids),
                n_val=len(fold.val_match_ids),
                train_ids_sha256=train_hash,
                val_ids_sha256=val_hash,
                tuning_ids_sha256=tuning_hash,
                aux_xg_ids_sha256=aux_xg_hash,
                inner_fold_ids=inner_fold_ids,
                best_params_by_model=best_params_by_model,
                elapsed_seconds=time.perf_counter() - fold_t0,
            )
        )

    # Auditoria formal obrigatoria antes de emitir a matriz OOF
    auditor.assert_clean()

    if not rows:
        raise RuntimeError("Nenhuma dobra externa OOF viavel produziu predicoes.")

    oof_df = pd.DataFrame(rows)
    oof_df = oof_df.sort_values(by=["kickoff_utc", "match_id"], kind="mergesort").reset_index(
        drop=True
    )
    model_names_tuple = tuple(names)
    validate_oof_dataframe(oof_df, model_names_tuple)

    # Exclusoes explicitas (warmup + calibracao P1 + teste final 2026)
    oof_id_set = set(oof_df["match_id"].astype(str).tolist())
    dev_pool_ids = {r.match_id for r in partition.development_oof_pool}
    warmup_excluded_ids = {r.match_id for r in partition.warmup_matches} | (dev_pool_ids - oof_id_set)

    # Invariante defensiva: nenhuma linha OOF pertence a warmup, calibracao P1 ou 2026
    assert oof_id_set.isdisjoint(cal_p1_ids)
    assert oof_id_set.isdisjoint(final_test_ids)
    assert oof_id_set.isdisjoint(warmup_excluded_ids)

    # Metricas fora da amostra por modelo base + baseline de frequencias
    y_true_all = oof_df["y_true"].astype(str).tolist()
    coverage_ratio = len(oof_df) / len(dev_pool_ids) if dev_pool_ids else 0.0
    model_metrics: dict[str, dict[str, Any]] = {}
    for m_name in model_names_tuple:
        cols = list(prob_columns_for_model(m_name))
        m_probs = oof_df[cols].to_numpy(dtype=np.float64, copy=False)
        met = evaluate_classification(y_true_all, m_probs)
        model_metrics[m_name] = {
            "n_samples": met.n_samples,
            "coverage_ratio": coverage_ratio,
            "log_loss": met.log_loss,
            "brier_score": met.brier_score,
            "ece": met.ece,
            "accuracy": met.accuracy,
            "recall_by_class": dict(met.recall_by_class),
        }

    base_probs_concat = np.vstack(baseline_probs_all)
    base_met = evaluate_classification(y_true_all, base_probs_concat)
    model_metrics["train_frequency_baseline"] = {
        "n_samples": base_met.n_samples,
        "coverage_ratio": coverage_ratio,
        "log_loss": base_met.log_loss,
        "brier_score": base_met.brier_score,
        "ece": base_met.ece,
        "accuracy": base_met.accuracy,
        "recall_by_class": dict(base_met.recall_by_class),
    }

    manifest = OOFManifest(
        schema_version=OOF_SCHEMA_VERSION,
        created_at=utc_now_iso(),
        classes=CANONICAL_CLASSES,
        model_names=model_names_tuple,
        model_versions={s.name: s.model_version for s in model_specs},
        feature_schema_hashes={s.name: s.feature_schema_hash for s in model_specs},
        xg_model_version=xg_model_version,
        split_config_version=harness.config.config_version,
        dev_seasons=harness.config.development_seasons,
        calibration_p1_season=harness.config.calibration_p1.season,
        final_test_excluded=harness.config.final_test_seasons,
        n_total_records=len(records),
        n_oof_rows=len(oof_df),
        n_warmup_excluded=len(warmup_excluded_ids),
        n_calibration_excluded=len(cal_p1_ids),
        n_final_test_excluded=len(final_test_ids),
        excluded_warmup_ids_sha256=hash_match_ids(warmup_excluded_ids),
        excluded_calibration_p1_ids_sha256=hash_match_ids(cal_p1_ids),
        excluded_final_test_ids_sha256=hash_match_ids(final_test_ids),
        oof_match_ids_sha256=hash_match_ids(oof_id_set),
        model_metrics=model_metrics,
        skipped_folds=tuple(skipped_folds),
        folds=tuple(fold_provenances),
        total_elapsed_seconds=time.perf_counter() - t_start,
    )

    return OOFBundle(predictions=oof_df, manifest=manifest)


# ---------------------------------------------------------------------------
# CLI de desenvolvimento (`python -m cbp.models.oof --develop --trials 20 ...`)
# ---------------------------------------------------------------------------

app = typer.Typer(
    help="Geracao de predicoes OOF alinhadas (XGBoost + DNN + LSTM) em desenvolvimento (R15)."
)


@app.command()
def main(
    develop: bool = typer.Option(
        True,
        "--develop/--no-develop",
        help="Modo de desenvolvimento (obrigatoriamente exclui 2026).",
    ),
    trials: int = typer.Option(
        DEFAULT_OPTUNA_TRIALS,
        "--trials",
        min=1,
        help="Orcamento de trials Optuna por modelo/dobra (padrao: 20).",
    ),
    output_dir: Path = typer.Option(
        Path("artifacts/oof"),
        "--output-dir",
        help="Diretorio de saida para oof_predictions.parquet e oof_manifest.json.",
    ),
    db_path: Path | None = typer.Option(None, help="Caminho do SQLite (padrao: CBP_DB_PATH)."),
    splits_config: Path = typer.Option(
        DEFAULT_SPLITS_CONFIG_PATH, help="Arquivo JSON de splits temporais."
    ),
    xg_model_version: str | None = typer.Option(
        None, help="Versao de xG OOF no SQLite (ex: xg_xgb_v1_oof)."
    ),
    device: str = typer.Option("cuda", "--device", help="Dispositivo PyTorch CUDA obrigatorio ('cuda'; 'auto' exige CUDA)."),
    seed: int = typer.Option(42, help="Seed deterministica."),
) -> None:
    """Gera matriz OOF temporal aninhada de XGBoost, DNN e LSTM (bloqueia 2026)."""
    if not develop:
        raise typer.BadParameter(
            "Avaliacao final (2026) e bloqueada nesta CLI; use --develop."
        )

    cfg = load_config()
    resolved_db = db_path or cfg.db_path
    split_cfg = load_temporal_split_config(splits_config)
    harness = WalkForwardHarness(split_cfg)

    db = SQLiteDatabase(resolved_db, auto_initialize=True)
    repo = StoreRepository(db)

    dev_seasons = sorted(set(split_cfg.development_seasons) - set(split_cfg.final_test_seasons))
    store = FeatureStore.from_repository(
        repo,
        config=FeatureStoreConfig(xg_model_version=xg_model_version, xg_is_oof=True),
        allowed_seasons=dev_seasons,
    )

    conn = db.connect()
    season_placeholders = ",".join("?" for _ in dev_seasons)
    rows = conn.execute(
        f"""
        SELECT id, season, rodada, data_hora, mandante_id, visitante_id, placar_m, placar_v, status
        FROM matches
        WHERE season IN ({season_placeholders})
          AND data_hora IS NOT NULL AND status = ? AND placar_m IS NOT NULL AND placar_v IS NOT NULL
        ORDER BY data_hora, id
        """,
        (*dev_seasons, MatchStatus.FINALIZADO.value),
    ).fetchall()

    targets: list[TargetMatchSpec] = []
    records: list[TemporalMatchRecord] = []
    labels_by_id: dict[str, str] = {}
    for r in rows:
        season = int(r["season"])
        if season not in dev_seasons:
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

    snap = store.build_all(targets)

    def _tab_builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[str]]:
        return (
            snap.tabular.loc[list(train_ids)],
            [labels_by_id[m] for m in train_ids],
            snap.tabular.loc[list(val_ids)],
            [labels_by_id[m] for m in val_ids],
        )

    def _seq_builder(
        train_ids: tuple[str, ...], val_ids: tuple[str, ...], _cutoff: datetime
    ) -> tuple[Any, list[str], Any, list[str]]:
        return (
            subset_sequential_dataset(snap.sequential, train_ids),
            [labels_by_id[m] for m in train_ids],
            subset_sequential_dataset(snap.sequential, val_ids),
            [labels_by_id[m] for m in val_ids],
        )

    specs = (
        BaseModelOOFSpec(
            name="xgboost",
            model_factory=lambda p: XGBoostMatchModel(hyperparameters={**p, "random_state": seed}),
            fold_data_builder=_tab_builder,
            search_space=xgboost_search_space,
            default_params={"random_state": seed},
            model_version="xgb_p1_v1",
            feature_schema_hash=snap.metadata.schema_hash,
        ),
        BaseModelOOFSpec(
            name="dnn",
            model_factory=lambda p: TabularDNNModel(
                hyperparameters={**p, "random_state": seed}, device=device
            ),
            fold_data_builder=_tab_builder,
            search_space=dnn_search_space,
            default_params={"random_state": seed},
            model_version="dnn_p1_v1",
            feature_schema_hash=snap.metadata.schema_hash,
        ),
        BaseModelOOFSpec(
            name="lstm",
            model_factory=lambda p: SequenceLSTMModel(
                hyperparameters={**p, "random_state": seed}, device=device
            ),
            fold_data_builder=_seq_builder,
            search_space=lambda t: lstm_search_space(
                t, max_sequence_length=snap.sequential.shape[1]
            ),
            default_params={"random_state": seed},
            model_version="lstm_p1_v1",
            feature_schema_hash=snap.metadata.schema_hash,
        ),
    )

    bundle = generate_oof(
        records=records,
        labels_by_id=labels_by_id,
        harness=harness,
        model_specs=specs,
        budget=TuningBudget(n_trials=trials, seed=seed),
        xg_model_version=xg_model_version,
    )
    bundle.save(output_dir)
    typer.echo(json.dumps(bundle.manifest.to_dict(), indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    app()


__all__ = [
    "BaseModelOOFSpec",
    "OOFBundle",
    "OOFFoldProvenance",
    "OOFManifest",
    "OOF_SCHEMA_VERSION",
    "app",
    "generate_oof",
    "hash_match_ids",
    "prob_columns_for_model",
    "validate_oof_dataframe",
]
