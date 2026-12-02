"""Etapa 19b: avaliacao final coordenada de P1/P2/P3 (PLANO R19, §13).

Infraestrutura para a avaliacao unica de 2026. O consumidor deste modulo:

1. Exige os tres bundles (P1 classificador, P2 distribuicao de placares,
   P3 xG pre-jogo) **congelados**; qualquer bundle nao congelado bloqueia a
   avaliacao.
2. Nao treina, nao ajusta e nao faz tuning: toda a inferencia usa parametros
   ja congelados. `assert_frozen_bundles` e a barreira; este modulo apenas a
   invoca e nunca chama `fit`.
3. Avalia P1 (H/D/A do classificador) e P2 (H/D/A derivado da distribuicao de
   placares) como **saidas distintas**, sem multiplica-las e sem prometer
   consistencia entre elas.
4. Persiste `report.json` e `manifest.json` com a proveniencia completa:
   hashes dos bundles, versoes, contagens, exposicao a 2026 e limitacoes.

A aquisicao do portao persistente antes de ler os desfechos pertence ao runner.
Este modulo mede probabilidades fornecidas e protege a persistencia contra
sobrescrita. O resultado nao pode selecionar modelos ou hiperparametros.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cbp.eval.metrics import (
    encode_labels,
    evaluate_classification,
    evaluate_with_market_benchmark,
    implied_probabilities_from_odds,
    validate_probabilities,
)
from cbp.eval.walk_forward import TemporalSplitError
from cbp.gpu import require_cuda
from cbp.models.evaluation import (
    assert_frozen_bundles,
    jsonable,
    reliability_bins,
    temporal_block_bootstrap,
)
from cbp.models.score_distribution import (
    ScoreDistributionBundle,
    ScoreDistributionError,
    build_adaptive_score_distribution,
)


class FinalEvaluationError(RuntimeError):
    """Erro de contrato da avaliacao final coordenada (etapa 19b)."""


@dataclass(frozen=True, slots=True)
class FinalEvaluationInput:
    """Partidas e resultados do teste final, com o horizonte de mercado."""

    match_ids: tuple[str, ...]
    seasons: tuple[int, ...]
    kickoffs_utc: tuple[datetime, ...]
    home_goals: tuple[int, ...]
    away_goals: tuple[int, ...]
    y_true: tuple[str, ...]
    cutoffs_by_match: Mapping[str, datetime]
    market_odds_by_match: Mapping[str, Any]

    def __post_init__(self) -> None:
        n = len(self.match_ids)
        if n == 0:
            raise FinalEvaluationError("Avaliacao final exige pelo menos uma partida.")
        for name, seq in (
            ("seasons", self.seasons),
            ("kickoffs_utc", self.kickoffs_utc),
            ("home_goals", self.home_goals),
            ("away_goals", self.away_goals),
            ("y_true", self.y_true),
        ):
            if len(seq) != n:
                raise FinalEvaluationError(
                    f"Campo {name!r} tem {len(seq)} itens; esperado {n}."
                )
        if len(set(self.match_ids)) != n:
            raise FinalEvaluationError("match_ids devem ser unicos.")
        if set(self.y_true) - {"H", "D", "A"}:
            raise FinalEvaluationError(
                f"y_true contem classes invalidas: {sorted(set(self.y_true) - {'H', 'D', 'A'})}."
            )


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise FinalEvaluationError("Datas da avaliacao exigem timezone verificavel.")
    return value.astimezone(timezone.utc)


def _assert_final_window(data: FinalEvaluationInput) -> None:
    """Confere que toda partida pertence a 2026 e que o resultado e coerente."""
    for idx, (mid, season, kickoff, hg, ag, label) in enumerate(
        zip(
            data.match_ids, data.seasons, data.kickoffs_utc,
            data.home_goals, data.away_goals, data.y_true, strict=True,
        )
    ):
        when = _utc(kickoff)
        if when.year != 2026 or int(season) != 2026:
            raise TemporalSplitError(
                f"Avaliacao final aceita apenas 2026; partida {mid!r} tem "
                f"season={season} e kickoff={when.isoformat()}."
            )
        if hg < 0 or ag < 0:
            raise FinalEvaluationError(f"Gols invalidos na partida {mid!r}.")
        expected = "H" if hg > ag else ("A" if ag > hg else "D")
        if expected != label:
            raise FinalEvaluationError(
                f"Rotulo incoerente na partida {mid!r}: placar {hg}x{ag} implica "
                f"{expected}, recebido {label!r}."
            )


def _p2_hda_distributions(
    *,
    data: FinalEvaluationInput,
    xg_predictions: Mapping[str, tuple[float, float]],
    p2_bundle: ScoreDistributionBundle,
) -> list[tuple[float, float, float]]:
    """H/D/A derivados da distribuicao de placares de P2 (saida distinta de P1)."""
    distributions = []
    for mid, (xg_home, xg_away) in ((m, xg_predictions[m]) for m in data.match_ids):
        try:
            dist = p2_bundle.predict(xg_home, xg_away)
        except ScoreDistributionError as exc:
            raise FinalEvaluationError(
                f"P2 nao pode produzir a distribuicao da partida {mid!r}: {exc}"
            ) from exc
        distributions.append(dist.hda_probs)
    return distributions


def _bundle_fingerprint(bundle: Any) -> dict[str, Any]:
    """Proveniencia minima e estavel de um bundle congelado."""
    meta = getattr(bundle, "manifest", getattr(bundle, "metadata", bundle))
    if isinstance(meta, Mapping):
        frozen = meta.get("frozen", False)
        version = meta.get("bundle_version") or meta.get("model_version")
        schema_hash = meta.get("feature_schema_hash")
        cutoff = meta.get("cutoff_utc") or meta.get("training_cutoff_utc")
    else:
        frozen = getattr(meta, "frozen", False)
        version = getattr(meta, "bundle_version", None) or getattr(meta, "model_version", None)
        schema_hash = getattr(meta, "feature_schema_hash", None)
        cutoff = getattr(meta, "cutoff_utc", None) or getattr(meta, "training_cutoff_utc", None)
    return {
        "frozen": bool(frozen),
        "version": version,
        "feature_schema_hash": schema_hash,
        "cutoff_utc": cutoff,
    }


def run_final_evaluation(
    *,
    data: FinalEvaluationInput,
    p1_probs: Sequence[Sequence[float]],
    p2_hda_probs: Sequence[Sequence[float]],
    bundles: Mapping[str, Any],
    n_bootstrap: int = 500,
    block_days: int = 14,
    seed: int = 42,
    n_bins: int = 10,
    p2_baseline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Executa a avaliacao final coordenada de 2026.

    Nao treina nem ajusta nada: apenas mede as saidas ja congeladas de P1, P2
    e P3 e persiste o relatorio. `p1_probs` e `p2_hda_probs` sao as saidas dos
    bundles congelados (H/D/A do classificador e H/D/A derivado de P2),
    reportadas separadamente.
    """
    require_cuda()
    assert_frozen_bundles(bundles)
    _assert_final_window(data)

    y = encode_labels(list(data.y_true))
    n = len(y)
    p1 = validate_probabilities(np.asarray(p1_probs, dtype=np.float64), n_expected=n)
    p2 = validate_probabilities(np.asarray(p2_hda_probs, dtype=np.float64), n_expected=n)
    dates = [_utc(t) for t in data.kickoffs_utc]

    market = evaluate_with_market_benchmark(
        y_true=y, model_probs=p1, match_ids=list(data.match_ids),
        market_odds_by_match=dict(data.market_odds_by_match),
        model_horizon="T-24h",
        cutoffs_by_match={k: _utc(v) for k, v in data.cutoffs_by_match.items()},
        n_bins=n_bins,
    )
    market_json = jsonable(market)
    if market.n_paired_with_odds and not data.cutoffs_by_match:
        market_json["same_horizon_verified"] = False
        market_json["horizon_note"] += (
            " Cutoffs por partida nao fornecidos: equivalencia nao verificada."
        )

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "evaluation": "final_test_2026",
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "device": "cuda",
        "n_matches": n,
        "classes": ["H", "D", "A"],
        "bundle_fingerprints": {name: _bundle_fingerprint(bundles[name]) for name in ("p1", "p2", "p3")},
        "p1_classifier": {
            "global": jsonable(evaluate_classification(y, p1, n_bins=n_bins)),
            "reliability": reliability_bins(y, p1, n_bins=n_bins),
            "uncertainty": temporal_block_bootstrap(
                _contributions(y, p1), dates, n_bootstrap=n_bootstrap,
                block_days=block_days, seed=seed,
                metric_names=("log_loss", "brier_score", "accuracy"),
            ),
        },
        "p2_score_distribution": {
            "global": jsonable(evaluate_classification(y, p2, n_bins=n_bins)),
            "reliability": reliability_bins(y, p2, n_bins=n_bins),
            "uncertainty": temporal_block_bootstrap(
                _contributions(y, p2), dates, n_bootstrap=n_bootstrap,
                block_days=block_days, seed=seed,
                metric_names=("log_loss", "brier_score", "accuracy"),
            ),
        },
        "market": market_json,
        "separation_note": (
            "P1 (classificador) e H/D/A derivado de P2 (distribuicao de placares) "
            "sao saidas distintas: nao foram multiplicadas nem harmonizadas, e "
            "nenhuma consistencia entre elas e prometida."
        ),
        "limitations": [
            "Resultados de 2026 ja foram inspecionados durante a investigacao "
            "inicial do projeto; essa exposicao limita a independencia do teste "
            "e e registrada aqui, sem ajuste de modelo.",
            "Odds de fechamento tem horizonte distinto de T-24h; a comparacao "
            "retrospectiva e descritiva, sem promessa de lucro.",
            "A avaliacao final e unica: nao pode ser reutilizada para escolher "
            "modelos, features ou hiperparametros.",
        ],
    }
    if p2_baseline is not None:
        report["p2_score_distribution"]["baseline_comparison"] = dict(p2_baseline)
    return report


def _contributions(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Contribuicoes por partida para Log-Loss, Brier e acuracia."""
    clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    log_loss = -np.log(clipped[np.arange(len(y)), y])
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    brier = np.sum((probs - onehot) ** 2, axis=1)
    accuracy = (probs.argmax(axis=1) == y).astype(np.float64)
    return np.column_stack([log_loss, brier, accuracy])


def save_final_evaluation(
    report: Mapping[str, Any],
    artifact_dir: Path | str,
    *,
    manifest_extra: Mapping[str, Any] | None = None,
) -> Path:
    """Persiste relatorio sem sobrescrever uma avaliacao ja registrada."""
    out = Path(artifact_dir)
    if manifest_extra and set(manifest_extra) & {
        "schema_version", "artifact", "created_at", "report_sha256", "n_matches",
        "bundle_fingerprints", "final_evaluation_is_unique",
    }:
        raise FinalEvaluationError("manifest_extra nao pode sobrescrever campos de integridade.")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FinalEvaluationError("Avaliacao final ja registrada; sobrescrita proibida.")
    serialized = json.dumps(jsonable(dict(report)), indent=2, sort_keys=True,
                            ensure_ascii=False, allow_nan=False)
    try:
        with (out / "report.json").open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    except FileExistsError as exc:
        raise FinalEvaluationError("Relatorio existente; sobrescrita proibida.") from exc
    manifest = {
        "schema_version": "1.0.0",
        "artifact": "final_eval_2026",
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "report_sha256": _sha256_file(out / "report.json"),
        "n_matches": report.get("n_matches"),
        "bundle_fingerprints": report.get("bundle_fingerprints", {}),
        "final_evaluation_is_unique": True,
    }
    if manifest_extra:
        manifest.update(dict(manifest_extra))
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return out


def load_final_evaluation(artifact_dir: Path | str) -> dict[str, Any]:
    """Recarrega o relatorio somente se o SHA-256 conferir com o manifesto."""
    root = Path(artifact_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("report_sha256") != _sha256_file(root / "report.json"):
        raise FinalEvaluationError("SHA-256 do relatorio diverge do manifesto.")
    return json.loads((root / "report.json").read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "FinalEvaluationError",
    "FinalEvaluationInput",
    "load_final_evaluation",
    "run_final_evaluation",
    "save_final_evaluation",
]
