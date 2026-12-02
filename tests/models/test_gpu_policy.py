"""Politica explicita: CUDA obrigatoria e ausencia nunca vira fallback CPU."""

import subprocess
import sys

import pytest
import torch

from cbp.gpu import cuda_xgb_params, require_cuda
from cbp.models.dnn_model import resolve_torch_device


def test_cuda_policy_uses_real_gpu() -> None:
    require_cuda()
    device = resolve_torch_device()
    value = torch.ones(4, device=device, requires_grad=True)
    value.square().sum().backward()
    torch.cuda.synchronize()
    assert value.device.type == "cuda"
    assert value.grad is not None and value.grad.device.type == "cuda"
    assert cuda_xgb_params({})["device"] == "cuda"


def test_cuda_policy_rejects_cpu_and_unavailable_cuda(monkeypatch) -> None:
    with pytest.raises(ValueError, match="CUDA"):
        resolve_torch_device("cpu")
    with pytest.raises(ValueError, match="CPU"):
        cuda_xgb_params({"device": "cpu"})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA indisponivel"):
        require_cuda()
    with pytest.raises(ValueError, match="CUDA indisponivel"):
        resolve_torch_device("auto")


def test_multilayer_lstm_cuda_backward_exits_cleanly() -> None:
    """A saida do processo detecta a falha cuDNN Windows apos testes passarem."""
    script = '''
import torch
from cbp.models.lstm_model import SequenceLSTMNet
assert torch.cuda.is_available()
net = SequenceLSTMNet(input_size=8, hidden_size=16, num_layers=2, dropout=.2).cuda()
x = torch.randn(4, 5, 8, device="cuda")
lengths = torch.tensor([5, 3, 0, 1], device="cuda")
coverage = torch.ones(4, 2, device="cuda")
logits = net(x, lengths, coverage)
assert logits.device.type == "cuda"
logits.square().mean().backward()
assert all(p.grad is None or p.grad.device.type == "cuda" for p in net.parameters())
torch.cuda.synchronize()
print("CUDA backward concluido")
'''
    result = subprocess.run([sys.executable, "-X", "faulthandler", "-c", script],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert "CUDA backward concluido" in result.stdout
