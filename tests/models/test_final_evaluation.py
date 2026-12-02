"""Etapa 19b: avaliacao final coordenada de 2026.

Os testes usam fixtures sinteticos e validam o CONTRATO da avaliacao final:
bundles congelados obrigatorios, recusa de dado fora de 2026, ausencia de
qualquer `fit`/`tuning` no caminho de inferencia, e persistencia do relatorio.
Nao apresentam metricas sinteticas como resultado real.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from cbp.domain.entities import MarketOdds, OddsType, SourceId
from cbp.eval.walk_forward import TemporalSplitError
from cbp.models.final_evaluation import (
    FinalEvaluationError,
    FinalEvaluationInput,
    load_final_evaluation,
    run_final_evaluation,
    save_final_evaluation,
)


def _odds(match_id: str) -> MarketOdds:
    return MarketOdds(
        match_id=match_id,
        bookmaker="test_book",
        home=2.10,
        draw=3.40,
        away=3.60,
        tipo=OddsType.OPENING,
        source=SourceId("football_data"),
        fetched_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
    )


def _frozen_bundle(version: str = "v1"):
    class _Meta:
        frozen = True
        bundle_version = version
        feature_schema_hash = "hash123"
        cutoff_utc = "2026-01-01T00:00:00+00:00"

    class _Bundle:
        manifest = _Meta()

    return _Bundle()


def _not_frozen_bundle():
    class _Meta:
        frozen = False
        bundle_version = "v0"
        feature_schema_hash = "hash0"
        cutoff_utc = "2026-01-01T00:00:00+00:00"

    class _Bundle:
        manifest = _Meta()

    return _Bundle()


def _final_input(n: int = 8) -> FinalEvaluationInput:
    mids = [f"m{i}" for i in range(n)]
    kickoffs = tuple(
        datetime(2026, 3, 1 + i, 20, 0, tzinfo=timezone.utc) for i in range(n)
    )
    home = tuple(i % 3 for i in range(n))
    away = tuple((i + 1) % 3 for i in range(n))
    labels = tuple(
        "H" if h > a else ("A" if a > h else "D") for h, a in zip(home, away, strict=True)
    )
    return FinalEvaluationInput(
        match_ids=tuple(mids),
        seasons=tuple(2026 for _ in range(n)),
        kickoffs_utc=kickoffs,
        home_goals=home,
        away_goals=away,
        y_true=labels,
        cutoffs_by_match={m: k - _hours(24) for m, k in zip(mids, kickoffs, strict=True)},
        market_odds_by_match={m: _odds(m) for m in mids},
    )


def _hours(h: int):
    from datetime import timedelta

    return timedelta(hours=h)


def _probs(n: int) -> list[list[float]]:
    base = np.array([[0.4, 0.3, 0.3]] * n, dtype=np.float64)
    return base.tolist()


def test_final_evaluation_requires_all_bundles_frozen():
    data = _final_input()
    p = _probs(len(data.match_ids))
    with pytest.raises(TemporalSplitError, match="p1/p2/p3"):
        run_final_evaluation(data=data, p1_probs=p, p2_hda_probs=p, bundles={})
    with pytest.raises(TemporalSplitError, match="nao congelado"):
        run_final_evaluation(
            data=data, p1_probs=p, p2_hda_probs=p,
            bundles={"p1": _not_frozen_bundle(), "p2": _frozen_bundle(), "p3": _frozen_bundle()},
        )
    # Todos congelados: passa.
    report = run_final_evaluation(
        data=data, p1_probs=p, p2_hda_probs=p,
        bundles={"p1": _frozen_bundle(), "p2": _frozen_bundle("v2"), "p3": _frozen_bundle("v3")},
    )
    assert report["evaluation"] == "final_test_2026"
    assert report["n_matches"] == len(data.match_ids)
    assert report["bundle_fingerprints"]["p2"]["version"] == "v2"


def test_final_evaluation_rejects_non_2026_window():
    data = _final_input()
    # Troca o primeiro kickoff para 2025 mantendo season=2026.
    kickoffs = list(data.kickoffs_utc)
    kickoffs[0] = datetime(2025, 12, 1, 20, 0, tzinfo=timezone.utc)
    bad = FinalEvaluationInput(
        match_ids=data.match_ids, seasons=data.seasons, kickoffs_utc=tuple(kickoffs),
        home_goals=data.home_goals, away_goals=data.away_goals, y_true=data.y_true,
        cutoffs_by_match=data.cutoffs_by_match, market_odds_by_match=data.market_odds_by_match,
    )
    p = _probs(len(bad.match_ids))
    with pytest.raises(TemporalSplitError, match="apenas 2026"):
        run_final_evaluation(
            data=bad, p1_probs=p, p2_hda_probs=p,
            bundles={"p1": _frozen_bundle(), "p2": _frozen_bundle(), "p3": _frozen_bundle()},
        )


def test_final_evaluation_rejects_inconsistent_labels():
    data = _final_input()
    labels = list(data.y_true)
    labels[0] = "H" if labels[0] != "H" else "A"
    bad = FinalEvaluationInput(
        match_ids=data.match_ids, seasons=data.seasons, kickoffs_utc=data.kickoffs_utc,
        home_goals=data.home_goals, away_goals=data.away_goals, y_true=tuple(labels),
        cutoffs_by_match=data.cutoffs_by_match, market_odds_by_match=data.market_odds_by_match,
    )
    p = _probs(len(bad.match_ids))
    with pytest.raises(FinalEvaluationError, match="incoerente"):
        run_final_evaluation(
            data=bad, p1_probs=p, p2_hda_probs=p,
            bundles={"p1": _frozen_bundle(), "p2": _frozen_bundle(), "p3": _frozen_bundle()},
        )


def test_final_evaluation_input_validates_shape():
    with pytest.raises(FinalEvaluationError, match="pelo menos uma partida"):
        FinalEvaluationInput(
            match_ids=(), seasons=(), kickoffs_utc=(), home_goals=(), away_goals=(),
            y_true=(), cutoffs_by_match={}, market_odds_by_match={},
        )
    with pytest.raises(FinalEvaluationError, match="match_ids"):
        FinalEvaluationInput(
            match_ids=("a", "a"), seasons=(2026, 2026),
            kickoffs_utc=(datetime(2026, 1, 1, tzinfo=timezone.utc),) * 2,
            home_goals=(1, 0), away_goals=(0, 0), y_true=("H", "D"),
            cutoffs_by_match={}, market_odds_by_match={},
        )


def test_final_evaluation_never_calls_fit(monkeypatch):
    """A avaliacao final nao pode treinar: `fit` e `tuning` sao proibidos."""
    import cbp.models.base as base_mod
    import cbp.models.evaluation as eval_mod

    def _boom(*_args, **_kwargs):
        raise AssertionError("avaliacao final nao pode chamar fit/tuning")

    monkeypatch.setattr(base_mod.BaseMatchModel, "fit", _boom, raising=True)
    monkeypatch.setattr(eval_mod, "assert_frozen_bundles", eval_mod.assert_frozen_bundles)

    data = _final_input()
    p = _probs(len(data.match_ids))
    report = run_final_evaluation(
        data=data, p1_probs=p, p2_hda_probs=p,
        bundles={"p1": _frozen_bundle(), "p2": _frozen_bundle(), "p3": _frozen_bundle()},
    )
    assert report["n_matches"] == len(data.match_ids)


def test_report_separates_p1_and_p2_outputs():
    data = _final_input()
    p1 = _probs(len(data.match_ids))
    # P2 deliberadamente diferente: as duas saidas nao podem ser misturadas.
    p2 = (np.array([[0.2, 0.5, 0.3]] * len(data.match_ids))).tolist()
    report = run_final_evaluation(
        data=data, p1_probs=p1, p2_hda_probs=p2,
        bundles={"p1": _frozen_bundle(), "p2": _frozen_bundle(), "p3": _frozen_bundle()},
    )
    assert report["p1_classifier"]["global"] != report["p2_score_distribution"]["global"]
    assert "nao foram multiplicadas" in report["separation_note"]
    # As limitacoes exigem registrar a exposicao a 2026.
    joined = " ".join(report["limitations"])
    assert "2026" in joined


def test_save_and_load_final_evaluation(tmp_path):
    data = _final_input()
    p = _probs(len(data.match_ids))
    report = run_final_evaluation(
        data=data, p1_probs=p, p2_hda_probs=p,
        bundles={"p1": _frozen_bundle(), "p2": _frozen_bundle(), "p3": _frozen_bundle()},
    )
    out = save_final_evaluation(report, tmp_path / "final_eval_2026")
    assert (out / "report.json").exists()
    assert (out / "manifest.json").exists()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["final_evaluation_is_unique"] is True
    assert manifest["n_matches"] == len(data.match_ids)
    assert len(manifest["report_sha256"]) == 64
    # O hash do manifesto bate com o arquivo gravado.
    import hashlib

    digest = hashlib.sha256((out / "report.json").read_bytes()).hexdigest()
    assert manifest["report_sha256"] == digest
    reloaded = load_final_evaluation(out)
    assert reloaded["evaluation"] == "final_test_2026"


def test_market_comparison_preserves_global_universe():
    """Ausencia de odds nao pode excluir partidas da avaliacao global."""
    data = _final_input(n=6)
    # Remove as odds de metade das partidas.
    partial = {m: o for m, o in data.market_odds_by_match.items() if m in ("m0", "m1", "m2")}
    reduced = FinalEvaluationInput(
        match_ids=data.match_ids, seasons=data.seasons, kickoffs_utc=data.kickoffs_utc,
        home_goals=data.home_goals, away_goals=data.away_goals, y_true=data.y_true,
        cutoffs_by_match=data.cutoffs_by_match, market_odds_by_match=partial,
    )
    p = _probs(len(reduced.match_ids))
    report = run_final_evaluation(
        data=reduced, p1_probs=p, p2_hda_probs=p,
        bundles={"p1": _frozen_bundle(), "p2": _frozen_bundle(), "p3": _frozen_bundle()},
    )
    assert report["n_matches"] == 6
    market = report["market"]
    assert market["n_global"] == 6
    assert market["n_paired_with_odds"] == 3
    assert market["coverage_rate"] == pytest.approx(0.5, abs=1e-9)


def test_load_rejects_tampered_report(tmp_path):
    out = save_final_evaluation({"n_matches": 1, "synthetic_test": True}, tmp_path / "report")
    (out / "report.json").write_text('{"n_matches": 999}', encoding="utf-8")
    with pytest.raises(FinalEvaluationError, match="SHA-256"):
        load_final_evaluation(out)


def test_save_refuses_overwrite_and_reserved_manifest_fields(tmp_path):
    out = save_final_evaluation({"n_matches": 1, "synthetic_test": True}, tmp_path / "report")
    original = (out / "report.json").read_bytes()
    with pytest.raises(FinalEvaluationError, match="sobrescrita"):
        save_final_evaluation({"n_matches": 2}, out)
    assert (out / "report.json").read_bytes() == original
    with pytest.raises(FinalEvaluationError, match="integridade"):
        save_final_evaluation({"n_matches": 1}, tmp_path / "new",
            manifest_extra={"report_sha256": "forged"})


def test_final_window_rejects_naive_timezone():
    from dataclasses import replace

    data = _final_input()
    bad = replace(data, kickoffs_utc=tuple(t.replace(tzinfo=None) for t in data.kickoffs_utc))
    with pytest.raises(FinalEvaluationError, match="timezone"):
        run_final_evaluation(data=bad, p1_probs=_probs(8), p2_hda_probs=_probs(8),
            bundles={name: _frozen_bundle() for name in ("p1", "p2", "p3")})
