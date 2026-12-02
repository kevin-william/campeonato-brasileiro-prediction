"""Avaliacao sem fit: desenvolvimento e portao do teste coordenado (R17/R19)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch

from cbp.domain import MarketOdds
from cbp.eval.metrics import (
    encode_labels, evaluate_classification, evaluate_with_market_benchmark,
    implied_probabilities_from_odds, validate_probabilities,
)
from cbp.eval.walk_forward import TemporalSplitError
from cbp.gpu import require_cuda


def jsonable(value: Any) -> Any:
    """Converte inclusive dataclasses com MappingProxyType sem pickle/deepcopy."""
    if is_dataclass(value):
        return {f.name: jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _utc(value: datetime | str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("kickoff deve possuir timezone UTC verificavel")
    return dt.astimezone(timezone.utc)


def assert_frozen_bundles(bundles: Mapping[str, Any] | None) -> None:
    if not isinstance(bundles, Mapping) or not {"p1", "p2", "p3"}.issubset(bundles):
        raise TemporalSplitError("final_test_2026 exige todos os bundles p1/p2/p3 congelados")
    for name in ("p1", "p2", "p3"):
        value = bundles[name]
        meta = getattr(value, "manifest", getattr(value, "metadata", value))
        frozen = meta.get("frozen", False) if isinstance(meta, Mapping) else getattr(meta, "frozen", False)
        if frozen is not True:
            raise TemporalSplitError(f"Bundle {name} nao congelado: avaliacao final bloqueada")


def reliability_bins(y_true, model_probs, *, n_bins: int = 10) -> dict[str, Any]:
    """Bins fixos de top-label e um-contra-resto, extremos superiores inclusivos so no ultimo."""
    require_cuda()
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins deve ser positivo")
    y = torch.as_tensor(encode_labels(y_true), dtype=torch.long, device="cuda")
    p = torch.as_tensor(validate_probabilities(model_probs, n_expected=len(y)),
                        dtype=torch.float64, device="cuda")

    def bins(confidence, correct):
        result = []
        for i in range(n_bins):
            lo, hi = i / n_bins, (i + 1) / n_bins
            mask = (confidence >= lo) & ((confidence <= hi) if i == n_bins - 1 else (confidence < hi))
            n = int(mask.sum().item())
            result.append({"lower": lo, "upper": hi, "count": n,
                           "mean_probability": float(confidence[mask].mean().item()) if n else None,
                           "observed_frequency": float(correct[mask].double().mean().item()) if n else None})
        return result

    confidence, predicted = p.max(dim=1)
    return {"definition": "Bins uniformes [lo,hi), ultimo [lo,1]; top-label e por classe H/D/A",
            "top_label": bins(confidence, predicted == y),
            "by_class": {name: bins(p[:, j], y == j) for j, name in enumerate(("H", "D", "A"))}}


def temporal_block_bootstrap(values, kickoffs_utc, *, n_bootstrap: int = 500,
                             block_days: int = 14, seed: int = 42,
                             metric_names: Sequence[str] | None = None) -> dict[str, Any]:
    """IC percentil 95% da media, reamostrando blocos calendario inteiros e nao partidas iid.

    Valores podem ser contribuicoes por partida (LL/Brier/erro absoluto etc.). Blocos
    vazios nao sao amostrados. Comprimentos variaveis mantem sua ponderacao por jogo.
    """
    require_cuda()
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError("values deve ser matriz finita nao vazia")
    if len(kickoffs_utc) != len(arr) or block_days < 1 or n_bootstrap < 2:
        raise ValueError("Bootstrap exige datas alinhadas, block_days>=1 e n_bootstrap>=2")
    times = [_utc(t) for t in kickoffs_utc]
    origin = min(t.date() for t in times)
    groups: dict[int, list[int]] = {}
    for i, t in enumerate(times):
        groups.setdefault((t.date() - origin).days // block_days, []).append(i)
    blocks = [np.asarray(groups[k], dtype=np.int64) for k in sorted(groups)]
    names = list(metric_names or [f"value_{i}" for i in range(arr.shape[1])])
    if len(names) != arr.shape[1]:
        raise ValueError("metric_names divergente")
    x = torch.as_tensor(arr, dtype=torch.float64, device="cuda")
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_bootstrap):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), size=len(blocks))])
        indices = torch.as_tensor(idx, dtype=torch.long, device="cuda")
        samples.append(x.index_select(0, indices).mean(dim=0))
    quantiles = torch.quantile(torch.stack(samples),
                              torch.tensor([.025, .975], dtype=torch.float64, device="cuda"), dim=0).cpu().numpy()
    return {"method": "calendar temporal block percentile bootstrap", "confidence_level": .95,
            "seed": seed, "n_bootstrap": n_bootstrap, "block_days": block_days,
            "n_blocks": len(blocks), "n_samples": len(arr),
            "limitation": "Poucos blocos: intervalo pouco informativo" if len(blocks) < 5 else
                          "Incerteza condicional ao snapshot/modelo; nao inclui selecao ou exposicao previa",
            "intervals": {name: {"lower": float(quantiles[0, i]), "upper": float(quantiles[1, i])}
                          for i, name in enumerate(names)}}


def _contributions(y, probs):
    p = torch.as_tensor(probs, dtype=torch.float64, device="cuda")
    labels = torch.as_tensor(y, dtype=torch.long, device="cuda")
    truth = torch.nn.functional.one_hot(labels, 3).double()
    ll = -p[torch.arange(len(p), device="cuda"), labels].clamp(1e-15, 1).log()
    return torch.stack((ll, (p - truth).square().sum(1), (p.argmax(1) == labels).double()), 1).cpu().numpy()


def evaluate_ensemble(*, y_true, model_probs, match_ids, seasons, kickoffs_utc,
                      mode: str = "development", bundles: Mapping[str, Any] | None = None,
                      market_odds_by_match: Mapping[str, MarketOdds] | None = None,
                      cutoffs_by_match: Mapping[str, datetime] | None = None,
                      n_bootstrap: int = 500, block_days: int = 14, seed: int = 42,
                      n_bins: int = 10) -> dict[str, Any]:
    """Mede sem treinar; final so pode ser invocado pelo coordenador apos congelar tudo."""
    if mode not in ("development", "final_test_2026"):
        raise ValueError("mode deve ser development ou final_test_2026")
    require_cuda()
    y = encode_labels(y_true)
    p = validate_probabilities(model_probs, n_expected=len(y))
    n = len(y)
    if any(len(v) != n for v in (match_ids, seasons, kickoffs_utc)) or len(set(match_ids)) != n:
        raise ValueError("IDs unicos e comprimentos alinhados obrigatorios")
    dates = [_utc(t) for t in kickoffs_utc]
    # `season` e `kickoff_utc` sao canais independentes de prova do periodo: ambos
    # precisam ser coerentes entre si e com o modo, senao uma data de 2026 poderia
    # passar como "development" com season incorreta.
    for idx, (season, when) in enumerate(zip(seasons, dates, strict=True)):
        if int(season) != when.year:
            raise TemporalSplitError(
                f"season={season} incoerente com kickoff_utc={when.isoformat()} "
                f"na partida {match_ids[idx]!r}."
            )
    if mode == "development":
        if any(int(s) >= 2026 for s in seasons) or any(t.year >= 2026 for t in dates):
            raise TemporalSplitError("2026 reservado: proibido na avaliacao de desenvolvimento")
    else:
        assert_frozen_bundles(bundles)
        if any(int(s) != 2026 for s in seasons) or any(t.year != 2026 for t in dates):
            raise TemporalSplitError("final_test_2026 aceita exclusivamente temporada 2026")
    if cutoffs_by_match is not None:
        cutoffs_by_match = {mid: _utc(t) for mid, t in cutoffs_by_match.items()}
    odds = market_odds_by_match or {}
    market = evaluate_with_market_benchmark(y_true=y, model_probs=p, match_ids=match_ids,
        market_odds_by_match=odds, model_horizon="T-24h", cutoffs_by_match=cutoffs_by_match,
        n_bins=n_bins)
    # O helper historico nao comprova horizonte sem cutoffs; este portao exige ambos.
    market_json = jsonable(market)
    if cutoffs_by_match is None and market.n_paired_with_odds:
        market_json["same_horizon_verified"] = False
        market_json["horizon_note"] += " Cutoffs por partida nao fornecidos: equivalencia nao verificada."
    paired = [i for i, mid in enumerate(match_ids) if mid in odds]
    paired_ci = None
    if paired:
        mp = np.asarray([implied_probabilities_from_odds(odds[match_ids[i]].home,
             odds[match_ids[i]].draw, odds[match_ids[i]].away).probs for i in paired])
        difference = _contributions(y[paired], p[paired]) - _contributions(y[paired], mp)
        paired_ci = temporal_block_bootstrap(difference, [dates[i] for i in paired],
            n_bootstrap=n_bootstrap, block_days=block_days, seed=seed,
            metric_names=("log_loss_model_minus_market", "brier_model_minus_market", "accuracy_model_minus_market"))
    return {"mode": mode, "classes": ["H", "D", "A"], "device": "cuda",
            "n_global": n, "global": jsonable(evaluate_classification(y, p, n_bins=n_bins)),
            "reliability": reliability_bins(y, p, n_bins=n_bins),
            "uncertainty": temporal_block_bootstrap(_contributions(y, p), dates,
                n_bootstrap=n_bootstrap, block_days=block_days, seed=seed,
                metric_names=("log_loss", "brier_score", "accuracy")),
            "market": market_json, "paired_difference_uncertainty": paired_ci,
            "note": "fechamento != T-24h; ganhos e calibracao futura nao sao garantidos"}
