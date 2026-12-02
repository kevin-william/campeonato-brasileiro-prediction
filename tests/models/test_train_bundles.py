"""Guardas de treino real, reuso OOF e composicao auxiliar sem mutacoes."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cbp.eval.walk_forward import TemporalMatchRecord, TemporalSplitError, WalkForwardHarness
from cbp.features.rolling import TeamMatchObservation
from cbp.features.store import FeatureStore, FeatureStoreConfig
from cbp.models.oof import OOFBundle, hash_match_ids
from cbp.models.pipeline import AuxiliaryHistory, build_auxiliary_feature_store, load_development_matches
from cbp.models.train_bundles import MODEL_NAMES, OOF_XG_VERSION, assert_development_open, crossfit_meta, records_and_targets, validate_reused_oof
from cbp.models.stacking import StackedEnsemble


def test_final_started_blocks_training_before_database_access(tmp_path) -> None:
    assert_development_open(tmp_path)
    final = tmp_path / "final_eval_2026"
    final.mkdir()
    (final / ".started.json").write_text("{}")
    with pytest.raises(TemporalSplitError, match="treino/refit/tuning bloqueados"):
        assert_development_open(tmp_path)


def test_development_loader_filters_seasons_in_sql() -> None:
    queried = []

    def execute(sql, params):
        queried.append(sql)
        assert "WHERE season IN (2022,2023,2024,2025)" in sql
        return SimpleNamespace(fetchall=lambda: [])

    repo = SimpleNamespace(db=SimpleNamespace(connect=lambda: SimpleNamespace(execute=execute)))
    assert load_development_matches(repo).empty
    assert len(queried) == 1


def test_training_records_reject_2026_even_with_mislabeled_season() -> None:
    row = {"match_id": "m", "season": 2025, "kickoff_utc": "2026-01-01T12:00:00+00:00",
           "rodada": 1, "mandante_id": "h", "visitante_id": "a", "goals_home": 0, "goals_away": 1}
    with pytest.raises(TemporalSplitError, match="Temporada/data"):
        records_and_targets(pd.DataFrame([row]))
    row["season"] = 2026
    with pytest.raises(TemporalSplitError, match="2022--2025"):
        records_and_targets(pd.DataFrame([row]))


def _valid_reuse_fixture():
    records = [TemporalMatchRecord(f"m{i}", 2022, datetime(2022, 1, 1, tzinfo=timezone.utc) + timedelta(days=i))
               for i in range(180)]
    records += [TemporalMatchRecord(f"cal{i}", 2025, datetime(2025, 10, 1, tzinfo=timezone.utc) + timedelta(days=i))
                for i in range(20)]
    harness = WalkForwardHarness()
    labels = {record.match_id: ("H", "D", "A")[i % 3] for i, record in enumerate(records)}
    by_id = {record.match_id: record for record in records}
    folds = harness.outer_folds(records)
    rows, provenance = [], []
    for fold in folds:
        provenance.append(SimpleNamespace(fold_id=fold.fold_id, train_ids_sha256=hash_match_ids(fold.train_match_ids),
                         val_ids_sha256=hash_match_ids(fold.val_match_ids), cutoff_utc=fold.train_cutoff_utc.isoformat()))
        for mid in fold.val_match_ids:
            record = by_id[mid]
            rows.append({"match_id": mid, "season": record.season, "kickoff_utc": record.kickoff_utc.isoformat(), "y_true": labels[mid]})
    manifest = SimpleNamespace(model_names=MODEL_NAMES, xg_model_version=OOF_XG_VERSION,
        split_config_version=harness.config.config_version, n_total_records=len(records),
        dev_seasons=harness.config.development_seasons,
        excluded_calibration_p1_ids_sha256=hash_match_ids(harness.partition(records).calibration_p1_ids),
        feature_schema_hashes={name: "schema" for name in MODEL_NAMES}, folds=provenance)
    return OOFBundle(pd.DataFrame(rows), manifest), records, labels, SimpleNamespace(metadata=SimpleNamespace(schema_hash="schema")), harness


def test_reused_oof_checks_labels_folds_cutoffs_and_feature_schema() -> None:
    bundle, records, labels, snapshot, harness = _valid_reuse_fixture()
    arguments = dict(records=records, labels=labels, snapshot=snapshot, harness=harness)
    validate_reused_oof(bundle, **arguments)
    changed = bundle.predictions.copy()
    changed.loc[0, "y_true"] = "D" if changed.loc[0, "y_true"] != "D" else "A"
    with pytest.raises(TemporalSplitError, match="rotulo/registro"):
        validate_reused_oof(OOFBundle(changed, bundle.manifest), **arguments)
    bundle.manifest.folds[0].cutoff_utc = "2025-12-31T00:00:00+00:00"
    with pytest.raises(TemporalSplitError, match="Proveniencia"):
        validate_reused_oof(bundle, **arguments)


def test_auxiliary_store_readonly_injects_exact_version_and_rejects_season_mismatch(monkeypatch) -> None:
    time = datetime(2025, 1, 1, tzinfo=timezone.utc)
    observation = TeamMatchObservation("m", 2025, time, time + timedelta(days=1), "assumed", "h", "a", True,
                                      1.0, 0.0, 3.0, {"xg_for": 99.0, "shots_total": 7.0}, xg_model_version="old")
    base = FeatureStore(history_matches=[], observations=[observation], config=FeatureStoreConfig())
    monkeypatch.setattr(FeatureStore, "from_repository", lambda *args, **kwargs: base)
    history = AuxiliaryHistory(SimpleNamespace(model_version="xg_frozen"), (2025,), {("m", "h"): 1.2, ("m", "a"): 0.7},
                               (), np.empty(0), np.empty(0), frozenset())
    result = build_auxiliary_feature_store(object(), "unused", allowed_seasons=(2025,), history=history)
    assert result.config.xg_model_version == "xg_frozen" and not result.config.xg_is_oof
    assert result._observations[0].stats["xg_for"] == 1.2
    assert result._observations[0].stats["xg_against"] == 0.7
    assert base._observations[0].stats["xg_for"] == 99.0
    with pytest.raises(ValueError, match="Temporadas"):
        build_auxiliary_feature_store(object(), "unused", allowed_seasons=(2024, 2025), history=history)


def test_meta_method_selection_receives_temporally_crossfitted_predictions(monkeypatch) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(130):
        when = datetime(2022, 5, 1, tzinfo=timezone.utc) + timedelta(days=i * 8)
        row = {"match_id": f"m{i}", "season": when.year, "kickoff_utc": when.isoformat(), "y_true": ("H", "D", "A")[i % 3]}
        for model in MODEL_NAMES:
            probabilities = rng.dirichlet([2, 2, 2])
            row.update({f"{model}_p_{label}": value for label, value in zip(("H", "D", "A"), probabilities, strict=True)})
        rows.append(row)
    original_fit, original_predict = StackedEnsemble.fit, StackedEnsemble.predict_proba
    verified = []

    def fit(model, data, *args, **kwargs):
        model._test_fit_ids = set(data["match_id"])
        model._test_fit_last = max(datetime.fromisoformat(t) for t in data["kickoff_utc"])
        return original_fit(model, data, *args, **kwargs)

    def predict(model, data):
        assert model._test_fit_ids.isdisjoint(data["match_id"])
        assert model._test_fit_last <= min(datetime.fromisoformat(t) for t in data["kickoff_utc"]) - timedelta(days=7)
        verified.append(True)
        return original_predict(model, data)

    monkeypatch.setattr(StackedEnsemble, "fit", fit)
    monkeypatch.setattr(StackedEnsemble, "predict_proba", predict)
    evaluated, probabilities, baselines = crossfit_meta(pd.DataFrame(rows), forbidden_ids=("reserved",),
        calibration_start=datetime(2025, 10, 1, tzinfo=timezone.utc))
    assert verified and len(evaluated) == len(probabilities) > 0
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert {"xgboost", "train_frequency", "simple_average", "weighted_average"} == set(baselines)
