"""Verifica otimizacao CUDA dos calibradores de chute e compatibilidade JSON."""

import numpy as np
import pytest
import torch

from cbp.xg.model import IsotonicCalibrator, TemperatureCalibrator


def test_cuda_pava_pools_violators_and_tied_probabilities() -> None:
    p = np.array([0.1, 0.2, 0.2, 0.3, 0.4, 0.5])
    y = np.array([0, 1, 0, 0, 1, 1])
    cal = IsotonicCalibrator().fit(p, y)
    payload = cal.to_dict()
    assert np.allclose(payload["x_thresholds"], [0.1, 0.2, 0.3, 0.4, 0.5])
    assert np.allclose(payload["y_thresholds"], [0, 1 / 3, 1 / 3, 1, 1])
    probe = np.array([0.0, 0.25, 0.35, 1.0])
    assert np.allclose(cal.transform(probe), [0, 1 / 3, 2 / 3, 1])
    assert np.array_equal(IsotonicCalibrator.from_dict(payload).transform(probe), cal.transform(probe))


def test_cuda_pava_constant_input_and_frozen_legacy_thresholds() -> None:
    cal = IsotonicCalibrator().fit(np.full(4, 0.2), np.array([0, 0, 0, 1]))
    assert np.array_equal(cal.transform(np.array([0.0, 0.2, 1.0])), [0.25, 0.25, 0.25])
    payload = {"type": "isotonic", "x_thresholds": [0.1, 0.2, 0.4, 0.9],
               "y_thresholds": [0.0, 0.3, 0.3, 0.8]}
    frozen = IsotonicCalibrator.from_dict(payload)
    probe = np.linspace(0, 1, 101)
    expected = np.interp(probe, payload["x_thresholds"], payload["y_thresholds"])
    assert np.allclose(frozen.transform(probe), expected, atol=1e-15)
    assert frozen.to_dict() == payload


def test_binary_temperature_optimizer_uses_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    devices = []
    original_step = torch.optim.LBFGS.step

    def checked_step(optimizer, closure):
        devices.extend(p.device.type for group in optimizer.param_groups for p in group["params"])
        return original_step(optimizer, closure)

    monkeypatch.setattr(torch.optim.LBFGS, "step", checked_step)
    p = np.array([0.05, 0.1, 0.2, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 0, 1, 1, 1])
    cal = TemperatureCalibrator().fit(p, y)
    assert devices and set(devices) == {"cuda"}
    assert cal.temperature > 0
    predicted = cal.transform(p)
    loss = lambda q: -np.mean(y * np.log(np.clip(q, 1e-15, 1 - 1e-15)) + (1-y) * np.log(np.clip(1-q, 1e-15, 1)))
    assert loss(predicted) <= loss(p) + 1e-8
    assert np.array_equal(TemperatureCalibrator.from_dict(cal.to_dict()).transform(p), predicted)


def test_shot_calibrators_never_fallback_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    p = np.array([0.1, 0.9])
    y = np.array([0, 1])
    for cal in (TemperatureCalibrator(), IsotonicCalibrator()):
        with pytest.raises(RuntimeError, match="CUDA indisponivel"):
            cal.fit(p, y)
    frozen = IsotonicCalibrator(x_thresholds=[0, 1], y_thresholds=[0, 1])
    with pytest.raises(RuntimeError, match="CUDA indisponivel"):
        frozen.transform(p)
