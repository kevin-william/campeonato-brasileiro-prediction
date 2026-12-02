"""Smoke CUDA reproduzivel, sem acessar dados ou artefatos de treinamento."""

import json
import time

import numpy as np
import torch
import xgboost

from cbp.gpu import assert_xgb_cuda, require_cuda


def main():
    start = time.perf_counter()
    require_cuda()
    torch.manual_seed(42)
    # Treino/inferencia CUDA das primitivas de rede, incluindo backward.
    for name, net, x in (
        ("dnn", torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(),
                                    torch.nn.Linear(8, 3)).cuda(),
         torch.randn(8, 4, device="cuda")),
        ("lstm", torch.nn.LSTM(4, 8, batch_first=True).cuda(),
         torch.randn(8, 5, 4, device="cuda")),
    ):
        out = net(x)
        value = out[0] if isinstance(out, tuple) else out
        value.square().mean().backward()
        if value.device.type != "cuda" or any(p.grad is None or p.grad.device.type != "cuda"
                                               for p in net.parameters()):
            raise RuntimeError(f"{name}: treino fora de CUDA")
        with torch.no_grad():
            net(x)
    booster = xgboost.XGBClassifier(device="cuda", tree_method="hist", n_estimators=3,
                                    random_state=42)
    X = np.arange(96, dtype=np.float32).reshape(32, 3)
    booster.fit(X, np.arange(32) % 2)
    assert_xgb_cuda(booster)
    booster.predict_proba(X[:2])
    torch.cuda.synchronize()
    print(json.dumps({"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                      "gpu": torch.cuda.get_device_name(0), "xgboost": xgboost.__version__,
                      "devices": {"dnn": "cuda:0", "lstm": "cuda:0", "xgboost": "cuda:0"},
                      "elapsed_seconds": time.perf_counter() - start}, indent=2))


if __name__ == "__main__":
    main()
