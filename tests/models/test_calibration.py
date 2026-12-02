"""Calibracao pos-hoc real em CUDA; fixtures sinteticas nao sao metricas reais."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cbp.eval.walk_forward import TemporalSplitError
from cbp.features.store import FeatureStore, FeatureStoreConfig
from cbp.features.tabular import TargetMatchSpec
from cbp.gpu import assert_xgb_cuda
from cbp.models.bundle import BundleCompatibilityError, P1EnsembleBundle
from cbp.models.calibration import (
    TemperatureScaling, MulticlassIsotonicCalibrator, calibrator_from_dict,
    fit_and_freeze_calibrated_bundle, select_calibration_method_internal,
)
from cbp.models.oof import hash_match_ids
from cbp.models.stacking import StackedEnsemble
from cbp.models.xgboost_model import XGBoostMatchModel

UTC = timezone.utc


def test_temperature_identity_degenerate_probabilities_and_cuda_fit(monkeypatch):
    p = np.array([[1., 0., 0.], [0., 1., 0.], [.15, .35, .5], [.45, .25, .3]])
    np.testing.assert_array_equal(TemperatureScaling().transform(p), p)
    observed = []
    step = torch.optim.LBFGS.step
    def checked(optimizer, closure):
        observed.extend(v.device.type for group in optimizer.param_groups for v in group['params'])
        return step(optimizer, closure)
    monkeypatch.setattr(torch.optim.LBFGS, 'step', checked)
    cal = TemperatureScaling().fit(p, ['D', 'A', 'A', 'H'])
    assert observed and set(observed) == {'cuda'}
    assert cal.temperature > 0 and np.isfinite(cal.temperature)
    out = cal.transform(p)
    assert np.isfinite(out).all() and np.allclose(out.sum(axis=1), 1.)
    assert np.array_equal(out.argmax(axis=1), p.argmax(axis=1))
    state = json.loads(json.dumps(cal.to_dict()))
    np.testing.assert_array_equal(calibrator_from_dict(state).transform(p), out)
    cal.freeze()
    with pytest.raises(RuntimeError, match='congelado'):
        cal.fit(p, ['D', 'A', 'A', 'H'])
    reloaded = calibrator_from_dict(cal.to_dict())
    with pytest.raises(RuntimeError, match='congelado'):
        reloaded.fit(p, ['D', 'A', 'A', 'H'])
    for invalid in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            TemperatureScaling(temperature=invalid)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        TemperatureScaling().transform(p)


def test_isotonic_cuda_normalization_fallback_and_ranking_note(monkeypatch):
    rng = np.random.default_rng(5)
    p = rng.dirichlet([2, 2, 2], size=36)
    y = ['H', 'D', 'A'] * 12
    original = torch.argsort
    devices = []
    def checked(tensor, *args, **kwargs):
        devices.append(tensor.device.type)
        return original(tensor, *args, **kwargs)
    monkeypatch.setattr(torch, 'argsort', checked)
    cal = MulticlassIsotonicCalibrator().fit(p, y)
    assert devices and set(devices) == {'cuda'}
    out = cal.transform(p)
    assert np.isfinite(out).all() and np.allclose(out.sum(axis=1), 1.)
    assert 'NAO garante' in cal.to_dict()['non_rank_preserving_note']
    np.testing.assert_array_equal(calibrator_from_dict(cal.to_dict()).transform(p), out)
    zero = MulticlassIsotonicCalibrator(x_thresholds_by_class=[[0, 1]]*3, y_thresholds_by_class=[[0, 0]]*3)
    np.testing.assert_allclose(zero.transform(p), p, atol=1e-15)
    cal.freeze()
    with pytest.raises(RuntimeError, match='congelado'):
        cal.fit(p, y)


def _selection_data(n=36):
    times = [datetime(2024, 4, 1, tzinfo=UTC) + timedelta(days=i*3) for i in range(n)]
    frame = pd.DataFrame({'match_id': [f's_{i}' for i in range(n)], 'season': [2024]*n,
                          'kickoff_utc': [t.isoformat() for t in times]})
    p = np.tile([[.6, .25, .15], [.25, .5, .25], [.2, .25, .55]], (n//3, 1))
    return frame, ['H', 'D', 'A']*(n//3), p


def test_selection_only_internal_pre_reserved_validation_and_temporal_guards():
    frame, y, p = _selection_data()
    cutoff = datetime(2025, 11, 1, tzinfo=UTC)
    result = select_calibration_method_internal(frame, y, p, calibration_cutoff_utc=cutoff,
                                                min_train_rows=9, n_splits=2)
    assert result.n_splits_evaluated == 2
    assert result.selection_ids_sha256 == hash_match_ids(frame.match_id)
    assert result.selection_end_utc < result.calibration_cutoff_utc
    with pytest.raises(TemporalSplitError):
        select_calibration_method_internal(frame, y, p)
    for column, value in [('season', 2026), ('match_id', 'reserved'), ('kickoff_utc', cutoff.isoformat())]:
        bad = frame.copy()
        bad.loc[len(bad)-1, column] = value
        with pytest.raises(TemporalSplitError):
            select_calibration_method_internal(bad, y, p, calibration_cutoff_utc=cutoff,
                                               forbidden_match_ids=['reserved'])
    with pytest.raises(TemporalSplitError):
        select_calibration_method_internal(frame.iloc[::-1], y, p, calibration_cutoff_utc=cutoff)


@pytest.fixture
def small_bundle(tmp_path):
    """Pequeno XGB+stacking realmente treinado em GPU; auxiliar de teste explicitamente sintetico."""
    version = 'synthetic_xg_pre_p1_calibration'
    store = FeatureStore(history_matches=[], observations=[], config=FeatureStoreConfig(windows=(5,), sequence_length=3,
                         xg_model_version=version, xg_is_oof=False))
    train = [TargetMatchSpec(f't_{i}', 2024, datetime(2024, 5, 1, tzinfo=UTC)+timedelta(days=i*3), 'h', 'a') for i in range(30)]
    snap = store.build_all(train)
    y = ['H', 'D', 'A']*10
    model = XGBoostMatchModel(hyperparameters={'n_estimators': 3, 'max_depth': 2}).fit(
        snap.tabular, y, cutoff_utc='2025-08-01T00:00:00+00:00', xg_model_version=version)
    assert_xgb_cuda(model._clf)
    oof = pd.DataFrame({'match_id': [t.match_id for t in train[:18]], 'season': [2024]*18,
                        'kickoff_utc': [t.kickoff_utc.isoformat() for t in train[:18]], 'y_true': y[:18]})
    oof[['xgboost_p_H', 'xgboost_p_D', 'xgboost_p_A']] = np.tile([[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]], (6,1))
    meta = StackedEnsemble(model_names=('xgboost',), c_grid=(1.,), min_train_rows=6, n_temporal_splits=1).fit(oof)
    aux = tmp_path/'synthetic_aux'
    aux.mkdir()
    (aux/'bundle_manifest.json').write_text(json.dumps({'model_version':version, 'regime':'pre_p1_calibration',
                'calibration_cutoff':'2025-09-01T00:00:00+00:00'}), encoding='utf-8')
    (aux/'synthetic_booster_fixture.txt').write_text('Synthetic auxiliary fixture; not a real shot model.', encoding='utf-8')
    bundle = P1EnsembleBundle.create(base_models={'xgboost':model}, meta_learner=meta, bundle_version='synthetic_p1',
             tabular_feature_schema=snap.metadata.tabular_columns, sequence_feature_names=snap.metadata.sequence_feature_names,
             sequence_length=3, feature_schema_hash=snap.metadata.schema_hash,
             cutoff_utc='2025-08-01T00:00:00+00:00', cutoff_hours=24,
             auxiliary_xg_cutoff_utc='2025-09-01T00:00:00+00:00', xg_model_version=version,
             pre_calibration_train_ids_sha256=hash_match_ids(t.match_id for t in train),
             meta_oof_ids_sha256=hash_match_ids(oof.match_id), auxiliary_xg_bundle_dir=aux)
    calibration = [TargetMatchSpec(f'cal_{i}', 2025, datetime(2025,11,1,tzinfo=UTC)+timedelta(days=i*3),'h','a') for i in range(6)]
    probs = bundle.predict_future_matches(store, calibration)[['p_H','p_D','p_A']].to_numpy()
    kwargs = dict(bundle=bundle, pre_calibration_train_ids=[t.match_id for t in train],
                  calibration_match_ids=[t.match_id for t in calibration], calibration_seasons=[2025]*6,
                  calibration_probs=probs, calibration_y_true=['H','D','A']*2,
                  calibration_kickoffs_utc=[t.kickoff_utc for t in calibration],
                  reserved_calibration_match_ids=[t.match_id for t in calibration], expected_aux_xg_version=version)
    return bundle, store, train, calibration, oof, kwargs


def test_calibrated_bundle_roundtrip_freezes_entire_pipeline_and_auxiliary_hash(small_bundle,tmp_path):
    original, store, train, calibration, oof, kwargs = small_bundle
    fit = fit_and_freeze_calibrated_bundle(**kwargs)
    bundle = fit.bundle
    assert bundle.manifest.frozen and bundle.manifest.calibration_status == 'calibrated'
    assert bundle.manifest.calibration_ids_sha256 == hash_match_ids(t.match_id for t in calibration)
    assert bundle.manifest.calibration_start_utc == calibration[0].kickoff_utc.isoformat()
    probs = bundle.predict_future_matches(store,calibration)
    out = tmp_path/'p1'
    bundle.save(out)
    reloaded = P1EnsembleBundle.load(out,device='cuda')
    pd.testing.assert_frame_equal(reloaded.predict_future_matches(store,calibration),probs)
    assert not list(out.rglob('*.pkl')) and not list(out.rglob('*.pickle'))
    with pytest.raises(RuntimeError,match='congelado'):
        bundle.base_models['xgboost'].fit(store.build_all(train).tabular,['H','D','A']*10)
    with pytest.raises(RuntimeError,match='congelado'):
        reloaded.base_models['xgboost'].fit(store.build_all(train).tabular,['H','D','A']*10)
    with pytest.raises(RuntimeError,match='congelado'):
        reloaded.meta_learner.fit(oof)
    with pytest.raises(TemporalSplitError,match='congelado'):
        fit_and_freeze_calibrated_bundle(**kwargs)
    with pytest.raises(TypeError):
        bundle.base_models['xgboost']=None
    (out/'auxiliary_xg'/'synthetic_booster_fixture.txt').write_text('tampered',encoding='utf-8')
    with pytest.raises(BundleCompatibilityError,match='Hash'):
        P1EnsembleBundle.load(out)


@pytest.mark.parametrize('change', ['season','length','duplicate','overlap','train_hash','reserved','time','aux','method'])
def test_calibration_rejects_invalid_temporal_provenance(small_bundle, change):
    bundle, store, train, calibration, oof, kwargs = small_bundle
    if change=='season': kwargs['calibration_seasons']=[2024]*6
    elif change=='length': kwargs['calibration_seasons']=[2025]
    elif change=='duplicate': kwargs['calibration_match_ids']=['cal_0']*6
    elif change=='overlap': kwargs['pre_calibration_train_ids']+=['cal_0']
    elif change=='train_hash': kwargs['pre_calibration_train_ids']=[]
    elif change=='reserved': kwargs['reserved_calibration_match_ids']=[]
    elif change=='time': kwargs['calibration_kickoffs_utc']=[datetime(2025,8,1,tzinfo=UTC)]*6
    elif change=='aux': kwargs['expected_aux_xg_version']='full_dev_2025'
    elif change=='method': kwargs['selected_method']='isotonic'
    with pytest.raises((TemporalSplitError,BundleCompatibilityError)):
        fit_and_freeze_calibrated_bundle(**kwargs)
    assert not bundle.manifest.frozen


def test_missing_class_gate_is_explicit_and_never_silently_calibrates(small_bundle):
    bundle, _, _, _, _, kwargs=small_bundle
    kwargs['calibration_y_true']=['H']*6
    with pytest.raises(ValueError,match='3 classes'):
        fit_and_freeze_calibrated_bundle(**kwargs,block_on_missing_class=True)
    result=fit_and_freeze_calibrated_bundle(**kwargs)
    assert result.bundle.manifest.frozen
    assert result.calibration_status=='uncalibrated_missing_class'
    assert result.bundle.manifest.calibration_state is None
