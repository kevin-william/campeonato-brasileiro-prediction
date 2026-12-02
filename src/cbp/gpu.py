"""Guardas de execucao CUDA compartilhadas, sem fallback para CPU."""

from __future__ import annotations

import json
from typing import Any


def require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel: modelos/pipeline exigem GPU, sem fallback CPU.")


def cuda_xgb_params(params: dict[str, Any]) -> dict[str, Any]:
    """Resolve parametros de execucao sem mudar os parametros estatisticos."""
    device = str(params.get("device", "cuda"))
    if device != "cuda" and not device.startswith("cuda:"):
        raise ValueError("XGBoost exige device='cuda'; execucao CPU proibida.")
    return {**params, "device": device, "tree_method": "hist"}


def assert_xgb_cuda(estimator: Any) -> None:
    """Confere o dispositivo efetivo do booster apos fit ou reload."""
    require_cuda()
    config = json.loads(estimator.get_booster().save_config())
    device = config["learner"]["generic_param"]["device"]
    if not device.startswith("cuda:"):
        raise RuntimeError(f"XGBoost executou fora da GPU: device={device!r}.")
