"""Portao persistente antes do teste; somente fixtures sinteticas, sem ler SQLite real."""

import json
from pathlib import Path

import pandas as pd
import pytest

from cbp.eval.walk_forward import TemporalSplitError
from cbp.models.run_final import claim_final_evaluation, file_sha256, forbid_fitting
from cbp.models.prematch_xg import PreMatchXGRegressor


def seed(tmp_path, *, frozen=True):
    for name,sub in (("p1","p1/bundle"),("p2","p2"),("p3","p3/bundle")):
        folder=tmp_path/sub
        folder.mkdir(parents=True)
        (folder/"bundle_manifest.json").write_text(json.dumps({"frozen":frozen,
            "bundle_version":"synthetic_"+name,"training_cutoff_utc":"2025-10-01T00:00:00+00:00"}),encoding="utf-8")
        (folder/"weights.txt").write_text("synthetic fixture, not a real model",encoding="utf-8")
        (tmp_path/name/"dev_manifest.json").write_text("{}",encoding="utf-8")
    db=tmp_path/"synthetic.db"
    db.write_bytes(b"synthetic opaque input; not a real SQLite database")
    return db


def test_final_claim_records_input_and_model_hashes_and_refuses_retry(tmp_path):
    db=seed(tmp_path)
    out,claim=claim_final_evaluation(tmp_path,db)
    assert claim["db_sha256"]==file_sha256(db)
    assert set(claim["bundle_hashes"])=={"p1","p2","p3"}
    assert (out/".started.json").exists()
    with pytest.raises(RuntimeError,match="ja iniciado"):
        claim_final_evaluation(tmp_path,db)
    # Falha antes de produzir relatorio nao remove o marcador de exposicao.
    assert not (out/"report.json").exists()


def test_non_frozen_bundle_blocked_before_claim(tmp_path):
    db=seed(tmp_path,frozen=False)
    with pytest.raises(TemporalSplitError,match="congelado"):
        claim_final_evaluation(tmp_path,db)
    assert not (tmp_path/"final_eval_2026/.started.json").exists()


def test_training_on_2026_and_existing_report_blocked(tmp_path):
    db=seed(tmp_path)
    p=tmp_path/"p2/bundle_manifest.json"
    data=json.loads(p.read_text())
    data["training_cutoff_utc"]="2026-01-01T00:00:00+00:00"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="cutoff"):
        claim_final_evaluation(tmp_path,db)
    data["training_cutoff_utc"]="2025-10-01T00:00:00+00:00"
    p.write_text(json.dumps(data))
    out=tmp_path/"final_eval_2026"
    out.mkdir()
    (out/"report.json").write_text("{}")
    with pytest.raises(RuntimeError,match="ja registrada"):
        claim_final_evaluation(tmp_path,db)


def test_final_context_blocks_p3_fit_without_executing_training():
    with forbid_fitting():
        with pytest.raises(RuntimeError,match="Fit/tuning proibido"):
            PreMatchXGRegressor().fit(pd.DataFrame({"x":[1.]}),[1.],[1.])


def test_execute_final_synthetic_sqlite_integration_is_offline_and_unique(tmp_path):
    """Isola CUDA em um processo novo; qualquer falha nativa reprova o teste."""
    import subprocess
    import sys

    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120)
    assert result.returncode == 0, f'exit={result.returncode}\n{result.stdout}\n{result.stderr}'
    assert 'FINAL_SYNTHETIC_GPU_PASS' in result.stdout
    assert (tmp_path/'final_eval_2026/.completed.json').is_file()


def _exercise_final_synthetic(tmp_path, monkeypatch):
    """Fixtures inteiramente sinteticas; nunca abre data/cbp.db nem treina modelos.

    O runner real adquire o marcador, abre snapshot SQLite somente leitura e
    mede P1/P2/P3. Apenas o carregador/preditor de pesos e substituido por
    pequenas previsoes fixas; P2, metricas, bootstrap e persistencia sao reais
    e a construcao das distribuicoes e comprovada em CUDA.
    """
    from datetime import datetime, timedelta, timezone
    import socket
    import sqlite3
    from types import SimpleNamespace

    import numpy as np
    import torch

    from cbp.models import run_final
    from cbp.models.inference import PredictionBatch
    from cbp.models.prematch_xg import PreMatchXGPrediction
    from cbp.models.score_distribution import build_adaptive_score_distribution

    db = seed(tmp_path)
    # Substitui somente o placeholder de seed() por um SQLite sintetico local.
    db.write_bytes(b"")
    base_time = datetime(2026, 4, 1, 19, tzinfo=timezone.utc)
    goals = [(2, 1), (1, 1), (0, 1), (3, 0), (0, 0), (1, 2), (2, 0), (2, 2)]
    with sqlite3.connect(db) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript("""
            CREATE TABLE matches (
                id TEXT PRIMARY KEY, season INTEGER, data_hora TEXT,
                mandante_id TEXT, visitante_id TEXT, rodada INTEGER,
                placar_m INTEGER, placar_v INTEGER, status TEXT
            );
            CREATE TABLE market_odds (
                match_id TEXT, bookmaker TEXT, home REAL, draw REAL, away REAL,
                tipo TEXT, source TEXT, fetched_at TEXT, observed_at TEXT
            );
        """)
        for index, (home_goals, away_goals) in enumerate(goals):
            kickoff = base_time + timedelta(days=8 * index)
            connection.execute("INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?)", (
                f"synthetic_2026_{index}", 2026, kickoff.isoformat(),
                f"synthetic_home_{index % 2}", f"synthetic_away_{index % 2}", index + 1,
                home_goals, away_goals, "finalizado",
            ))
            if index % 2 == 0:
                connection.execute("INSERT INTO market_odds VALUES (?,?,?,?,?,?,?,?,?)", (
                    f"synthetic_2026_{index}", "market_avg", 2.1, 3.2, 3.8,
                    "fechamento", "synthetic_fixture", kickoff.isoformat(), None,
                ))
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    connection.close()

    names = ["xgboost", "dnn", "lstm"]
    dev_manifests = {
        "p1": {"baseline_class_priors": [0.45, 0.30, 0.25],
               "baseline_weighted_state": {"type": "weighted_average_simplex", "model_names": names,
                                           "weights": {"xgboost": 0.5, "dnn": 0.25, "lstm": 0.25}}},
        "p2": {"baseline_goal_means": [1.4, 1.1]},
        "p3": {"baseline_xg_means": [1.25, 1.0],
               "baseline_team_xg_means": {"home": {"synthetic_home_0": 1.35}, "away": {}}},
    }
    for name, payload in dev_manifests.items():
        (tmp_path / name / "dev_manifest.json").write_text(json.dumps(payload), encoding="utf-8")

    network_attempts = []
    def forbidden_network(*args, **kwargs):
        network_attempts.append((args, kwargs))
        raise AssertionError("Rede proibida nesta integracao sintetica offline")
    monkeypatch.setattr(socket, "create_connection", forbidden_network)
    monkeypatch.setattr(socket.socket, "connect", forbidden_network)

    cuda_devices = []
    original_outer = torch.outer
    def checked_outer(left, right, *args, **kwargs):
        cuda_devices.extend((left.device.type, right.device.type))
        assert left.device.type == right.device.type == "cuda"
        return original_outer(left, right, *args, **kwargs)
    monkeypatch.setattr(torch, "outer", checked_outer)

    calls = []
    captured = {}
    class SyntheticFrozenPredictor:
        def __init__(self, artifacts_dir):
            assert Path(artifacts_dir) == tmp_path
            frozen_meta = {"frozen": True, "training_cutoff_utc": "2025-10-01T00:00:00+00:00"}
            self.p1 = SimpleNamespace(manifest=SimpleNamespace(
                **frozen_meta, bundle_version="synthetic_p1", base_model_names=tuple(names)))
            self.p2 = SimpleNamespace(**frozen_meta, bundle_version="synthetic_p2")
            self.p3_meta = SimpleNamespace(**frozen_meta, model_version="synthetic_p3",
                                           feature_xg_model_version="synthetic_full_dev_2025")

        def predict(self, repo, targets):
            output = tmp_path / "final_eval_2026"
            assert (output / ".started.json").is_file()
            read_connection = repo.db.connect()
            assert read_connection.execute("PRAGMA query_only").fetchone()[0] == 1
            assert read_connection.in_transaction
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                read_connection.execute("UPDATE matches SET placar_m=99")
            assert len(targets) == 8 and all(t.season == 2026 for t in targets)
            calls.append([t.match_id for t in targets])
            captured["connection"] = read_connection
            p1 = pd.DataFrame({"match_id": [t.match_id for t in targets]})
            p1[["p_H", "p_D", "p_A"]] = np.tile([0.48, 0.29, 0.23], (len(targets), 1))
            for model_name, probability in (("xgboost", [0.50, 0.27, 0.23]),
                                            ("dnn", [0.43, 0.34, 0.23]),
                                            ("lstm", [0.39, 0.33, 0.28])):
                p1[[f"{model_name}_p_{c}" for c in ("H", "D", "A")]] = np.tile(
                    probability, (len(targets), 1))
            p3 = [PreMatchXGPrediction(t.match_id, 1.2 + index * 0.03, 0.9 + index * 0.02,
                    "synthetic_p3", 24, "synthetic_schema", "synthetic_oof_targets")
                  for index, t in enumerate(targets)]
            p2 = [build_adaptive_score_distribution(xg_home=p.xg_home_pred, xg_away=p.xg_away_pred)
                  for p in p3]
            realized = {}
            for index, target in enumerate(targets[:5]):
                realized[(target.match_id, target.mandante_id)] = 1.1 + index * 0.05
                # A fixture inclui uma partida coberta so de um lado; o runner
                # conta a cobertura por partida e usa zero para o lado ausente.
                if index < 4:
                    realized[(target.match_id, target.visitante_id)] = 0.8 + index * 0.04
            captured["realized"] = realized
            tabular = pd.DataFrame({"synthetic_pre_match_feature": np.arange(len(targets), dtype=float)},
                                   index=[t.match_id for t in targets])
            snapshot = SimpleNamespace(tabular=tabular)
            return PredictionBatch(p1, p3, p2, snapshot, snapshot,
                                   SimpleNamespace(xg_by_match_team=realized))

    monkeypatch.setattr(run_final, "FrozenPredictor", SyntheticFrozenPredictor)
    input_hash = file_sha256(db)
    report = run_final.execute_final(db_path=db, artifacts_dir=tmp_path, n_bootstrap=12)
    assert len(calls) == 1 and len(calls[0]) == 8
    assert network_attempts == []
    assert cuda_devices and set(cuda_devices) == {"cuda"}
    assert report["evaluation"] == "final_test_2026" and report["device"] == "cuda"
    assert report["n_matches"] == 8
    assert {"p1_classifier", "p2_score_distribution", "p3_prematch_xg"}.issubset(report)
    assert set(report["baselines_p1"]) == {"train_frequency", "simple_average", "weighted_average", "xgboost"}
    assert report["p1_classifier"]["global"]["n_samples"] == 8
    assert report["p2_score_distribution"]["score_metrics"]
    assert report["p2_score_distribution"]["baseline_score_metrics"]
    assert report["p1_classifier"]["global"]["log_loss"] != pytest.approx(
        report["p2_score_distribution"]["global"]["log_loss"])
    assert report["coverage"] == {"snapshot_matches": 8, "evaluated_matches": 8,
        "excluded_unfinished_or_missing_label": 0, "market_paired_matches": 4, "p3_realized_targets": 5}
    assert report["p3_prematch_xg"]["n_global_predictions"] == 8
    assert report["p3_prematch_xg"]["n_realized_targets"] == 5
    assert report["p3_prematch_xg"]["target_coverage"] == pytest.approx(5 / 8)
    assert report["p3_prematch_xg"]["metrics"]["n_matches"] == 5
    assert set(report["p2_score_distribution"]["event_calibration"])=={"over_2_5","btts_within_grid"}
    assert report["p2_score_distribution"]["market_comparison"]["market"]["n_paired_with_odds"]==4
    assert "conversion_mean_goals_minus_realized" in report["p3_prematch_xg"]["diagnostics"]
    assert report["p3_prematch_xg"]["metrics"]["baseline_home"] is not None
    assert report["p3_prematch_xg"]["metrics"]["baseline_away"] is not None
    market = report["p1_classifier"]["market_comparison"]["market"]
    assert market["n_global"] == 8 and market["n_paired_with_odds"] == 4
    assert market["same_horizon_verified"] is False
    assert "fechamento" in market["horizon_note"]
    assert any("investigacao" in note for note in report["limitations"])
    assert not captured["connection"].in_transaction
    assert file_sha256(db) == input_hash

    output = tmp_path / "final_eval_2026"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    started = json.loads((output / ".started.json").read_text(encoding="utf-8"))
    completed = json.loads((output / ".completed.json").read_text(encoding="utf-8"))
    assert started["db_sha256"] == input_hash
    assert manifest["input_snapshot"]["db_sha256"] == input_hash
    assert set(manifest["input_snapshot"]["bundle_hashes"]) == {"p1", "p2", "p3"}
    assert set(manifest["input_snapshot"]["development_manifests_sha256"]) == {"p1", "p2", "p3"}
    assert manifest["parameters_unchanged"] is True
    assert manifest["final_evaluation_is_unique"] is True
    assert completed["report_sha256"] == manifest["report_sha256"] == file_sha256(output / "report.json")
    assert set(manifest["inference_files_sha256"]) == {
        "p1_features.parquet", "p3_features.parquet", "predictions.parquet"}
    for name, checksum in manifest["inference_files_sha256"].items():
        assert checksum == file_sha256(output / name)
    saved = pd.read_parquet(output / "predictions.parquet")
    assert len(saved) == 8 and saved["match_id"].tolist() == calls[0]
    with pytest.raises(RuntimeError, match="ja registrada|ja iniciado"):
        run_final.execute_final(db_path=db, artifacts_dir=tmp_path, n_bootstrap=12)
    assert len(calls) == 1


if __name__ == '__main__':
    import sys

    with pytest.MonkeyPatch.context() as isolated_patch:
        _exercise_final_synthetic(Path(sys.argv[1]), isolated_patch)
    print('FINAL_SYNTHETIC_GPU_PASS')
