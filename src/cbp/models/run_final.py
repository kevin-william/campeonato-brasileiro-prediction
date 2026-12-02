"""Portao persistente e avaliacao unica de 2026, sem qualquer ajuste de modelo."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

from cbp.domain import MarketOdds, OddsType
from cbp.eval.metrics import evaluate_classification, evaluate_score_predictions, encode_labels
from cbp.features.tabular import TargetMatchSpec
from cbp.gpu import require_cuda
from cbp.models.evaluation import assert_frozen_bundles, evaluate_ensemble, jsonable, temporal_block_bootstrap
from cbp.models.final_evaluation import FinalEvaluationInput, run_final_evaluation, save_final_evaluation
from cbp.models.inference import FrozenPredictor
from cbp.models.prematch_xg import evaluate_prematch_xg
from cbp.models.score_distribution import build_adaptive_score_distribution
from cbp.store import SQLiteDatabase, StoreRepository


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tree_hashes(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): file_sha256(p)
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def snapshot_hashes(db_path):
    wal=Path(str(db_path)+"-wal")
    return {"db_sha256":file_sha256(db_path),
            "db_wal_sha256":file_sha256(wal) if wal.exists() and wal.stat().st_size else None}


def claim_final_evaluation(artifacts_dir, db_path):
    """Nao le desfechos; valida freezes e adquire marcador exclusivo antes do teste."""
    root = Path(artifacts_dir)
    folders = {"p1": root / "p1/bundle", "p2": root / "p2", "p3": root / "p3/bundle"}
    manifests = {name: json.loads((folder / "bundle_manifest.json").read_text(encoding="utf-8"))
                 for name, folder in folders.items()}
    assert_frozen_bundles(manifests)
    for name, manifest in manifests.items():
        cutoff = manifest.get("training_cutoff_utc", manifest.get("cutoff_utc"))
        date=datetime.fromisoformat(cutoff) if cutoff else None
        if date is None or date.tzinfo is None or date.astimezone(timezone.utc).year >= 2026:
            raise ValueError(f"{name}: cutoff de desenvolvimento invalido")
    bundle_hashes = {name: tree_hashes(folder) for name, folder in folders.items()}
    source_hashes = tree_hashes(Path(__file__).parent)
    output = root / "final_eval_2026"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "report.json").exists() or (output / "manifest.json").exists():
        raise RuntimeError("Avaliacao final ja registrada; 2026 nao pode ser reavaliado.")
    if (output / ".started.json").exists():
        raise RuntimeError("Teste final ja iniciado; marcador preservado inclusive em caso de falha.")
    claim = {"started_at": datetime.now(timezone.utc).isoformat(), "bundle_hashes": bundle_hashes,
             "development_manifests_sha256": {name:file_sha256(root/name/"dev_manifest.json")
                 for name in ("p1","p2","p3")},
             "source_hashes": source_hashes, **snapshot_hashes(db_path),
             "provided_snapshot_meta_sha256": "693ab010696404db2813a3c99af55161965dfbe44c249b5723dd78f5bf26a920",
             "note": "Checksum metadata fornecido na investigacao inicial; snapshot atual identificado tambem por SHA do SQLite."}
    try:
        with (output / ".started.json").open("x", encoding="utf-8") as handle:
            json.dump(claim, handle, indent=2)
    except FileExistsError as exc:
        raise RuntimeError("Teste final ja iniciado; marcador preservado inclusive em caso de falha.") from exc
    return output, claim


@contextmanager
def forbid_fitting():
    from cbp.models.dnn_model import TabularDNNModel
    from cbp.models.lstm_model import SequenceLSTMModel
    from cbp.models.xgboost_model import XGBoostMatchModel
    from cbp.models.prematch_xg import PreMatchXGRegressor
    from cbp.models.stacking import StackedEnsemble
    from cbp.xg.model import ShotXGModel

    def blocked(*args, **kwargs):
        raise RuntimeError("Fit/tuning proibido durante o teste final congelado.")
    with ExitStack() as stack:
        for cls, method in ((TabularDNNModel, "fit"), (SequenceLSTMModel, "fit"),
            (XGBoostMatchModel, "fit"), (PreMatchXGRegressor, "fit"), (StackedEnsemble, "fit"),
            (ShotXGModel, "fit_base"), (ShotXGModel, "fit_calibrator")):
            stack.enter_context(patch.object(cls, method, blocked))
        stack.enter_context(patch("cbp.models.score_distribution.fit_dixon_coles_params", blocked))
        yield


def _load_odds(conn, ids):
    rows = conn.execute("SELECT match_id,bookmaker,home,draw,away,tipo,source,fetched_at,observed_at "
        "FROM market_odds WHERE match_id IN (SELECT id FROM matches WHERE season=2026) "
        "ORDER BY CASE WHEN bookmaker='market_avg' THEN 0 ELSE 1 END,bookmaker").fetchall()
    result = {}
    for row in rows:
        if row["match_id"] in ids and row["match_id"] not in result:
            result[row["match_id"]] = MarketOdds(**{**dict(row), "tipo": OddsType(row["tipo"]),
                "fetched_at": datetime.fromisoformat(row["fetched_at"]),
                "observed_at": datetime.fromisoformat(row["observed_at"]) if row["observed_at"] else None})
    return result


def execute_final(*, db_path, artifacts_dir, n_bootstrap=500):
    require_cuda()
    root = Path(artifacts_dir)
    # Carrega e valida artefatos antes de adquirir o portao e antes de ler desfechos.
    predictor = FrozenPredictor(root)
    dev = {name: json.loads((root / name / "dev_manifest.json").read_text(encoding="utf-8"))
           for name in ("p1", "p2", "p3")}
    priors = np.asarray(dev["p1"]["baseline_class_priors"], dtype=float)
    baseline_xg = np.asarray(dev["p3"]["baseline_xg_means"], dtype=float)
    baseline_goals = np.asarray(dev["p2"]["baseline_goal_means"], dtype=float)
    if priors.shape != (3,) or not np.isclose(priors.sum(), 1) or baseline_xg.shape != (2,) or baseline_goals.shape != (2,):
        raise ValueError("Baselines congelados invalidos")
    if not (np.isfinite(priors).all() and np.isfinite(baseline_xg).all() and np.isfinite(baseline_goals).all()
            and (priors>=0).all() and (baseline_xg>=0).all() and (baseline_goals>0).all()):
        raise ValueError("Baselines congelados devem ser finitos e nao negativos")
    from cbp.models.stacking import WeightedAverageEnsemble
    weighted=WeightedAverageEnsemble.from_dict(dev["p1"]["baseline_weighted_state"])
    if tuple(weighted.to_dict()["model_names"])!=predictor.p1.manifest.base_model_names:
        raise ValueError("Ordem do baseline ponderado diverge dos modelos congelados")
    output, claim = claim_final_evaluation(root, db_path)
    start = time.perf_counter()
    repo = StoreRepository(SQLiteDatabase(db_path, auto_initialize=False))
    conn = repo.db.connect()
    conn.execute("PRAGMA query_only=ON")
    conn.execute("BEGIN")
    expected_snapshot={key:claim[key] for key in ("db_sha256","db_wal_sha256")}
    if snapshot_hashes(db_path)!=expected_snapshot:
        raise RuntimeError("SQLite mudou entre congelamento e inicio da leitura")
    # Nenhuma leitura de desfechos 2026 ocorre antes do marcador acima.
    rows = conn.execute("SELECT id,season,data_hora,mandante_id,visitante_id,rodada,placar_m,placar_v,status "
                        "FROM matches WHERE season=2026 ORDER BY data_hora,id").fetchall()
    eligible = [r for r in rows if r["status"] == "finalizado" and r["placar_m"] is not None
                and r["placar_v"] is not None and r["data_hora"] is not None]
    if not eligible:
        raise ValueError("Snapshot nao possui jogos finalizados elegiveis")
    targets = [TargetMatchSpec(r["id"], 2026, datetime.fromisoformat(r["data_hora"]),
                r["mandante_id"], r["visitante_id"], rodada=r["rodada"]) for r in eligible]
    ids = [t.match_id for t in targets]
    dates = [t.kickoff_utc for t in targets]
    hg = np.asarray([r["placar_m"] for r in eligible])
    ag = np.asarray([r["placar_v"] for r in eligible])
    labels = ["H" if h > a else "D" if h == a else "A" for h, a in zip(hg, ag)]
    cutoffs = {t.match_id: t.kickoff_utc - timedelta(hours=24) for t in targets}
    odds = _load_odds(conn, set(ids))
    data = FinalEvaluationInput(tuple(ids), (2026,) * len(ids), tuple(dates), tuple(map(int,hg)),
        tuple(map(int,ag)), tuple(labels), cutoffs, odds)
    with forbid_fitting():
        batch = predictor.predict(repo, targets)
        batch.p1_snapshot.tabular.to_parquet(output / "p1_features.parquet")
        batch.p3_snapshot.tabular.to_parquet(output / "p3_features.parquet")
        p1 = batch.p1[["p_H", "p_D", "p_A"]].to_numpy()
        p2 = np.asarray([d.hda_probs for d in batch.p2])
        bundles = {"p1": predictor.p1, "p2": predictor.p2, "p3": predictor.p3_meta}
        report = run_final_evaluation(data=data, p1_probs=p1, p2_hda_probs=p2,
            bundles=bundles, n_bootstrap=n_bootstrap)
        # O wrapper acrescenta as comparacoes pareadas com IC e os baselines congelados.
        report["p1_classifier"]["market_comparison"] = evaluate_ensemble(y_true=labels, model_probs=p1,
            match_ids=ids, seasons=[2026]*len(ids), kickoffs_utc=dates, mode="final_test_2026",
            bundles=bundles, market_odds_by_match=odds, cutoffs_by_match=cutoffs, n_bootstrap=n_bootstrap)
        report["p2_score_distribution"]["market_comparison"] = evaluate_ensemble(y_true=labels, model_probs=p2,
            match_ids=ids,seasons=[2026]*len(ids),kickoffs_utc=dates,mode="final_test_2026",
            bundles=bundles,market_odds_by_match=odds,cutoffs_by_match=cutoffs,n_bootstrap=n_bootstrap)
        base_dis = build_adaptive_score_distribution(xg_home=float(baseline_goals[0]),
                    xg_away=float(baseline_goals[1]))
        report["p2_score_distribution"]["score_metrics"] = jsonable(evaluate_score_predictions(hg, ag, batch.p2))
        report["p2_score_distribution"]["baseline_score_metrics"] = jsonable(
            evaluate_score_predictions(hg, ag, [base_dis]*len(ids)))
        score_values = np.asarray([[-np.log(max(1e-15,d.prob_exact_score(int(h),int(a)))),
            abs(d.lambda_home-h), abs(d.lambda_away-a),
            (d.over_2_5_prob-float(h+a>=3))**2,(d.btts_prob-float(h>=1 and a>=1))**2]
            for d,h,a in zip(batch.p2,hg,ag)])
        report["p2_score_distribution"]["score_uncertainty"] = temporal_block_bootstrap(
            score_values,dates,n_bootstrap=n_bootstrap,
            metric_names=["score_log_loss","home_goal_mae","away_goal_mae","over_2_5_brier","btts_brier"])
        from cbp.xg.model import binary_ece
        report["p2_score_distribution"]["event_calibration"]={
            "over_2_5":jsonable(binary_ece((hg+ag>=3).astype(int),[d.over_2_5_prob for d in batch.p2])),
            "btts_within_grid":jsonable(binary_ece(((hg>=1)&(ag>=1)).astype(int),[d.btts_prob for d in batch.p2]))}
        report["p2_score_distribution"]["tail"] = {"mean": float(np.mean([d.tail_prob for d in batch.p2])),
            "max": float(max(d.tail_prob for d in batch.p2)), "hda": "conditional_on_grid",
            "exact_score": "grid_cells_plus_single_tail_category", "btts": "within_grid"}
        from cbp.models.score_distribution import P2_RATE_FLOOR
        report["p2_score_distribution"]["rate_floor"] = {"value":P2_RATE_FLOOR,
            "n_sides_applied":sum(p.xg_home_pred<P2_RATE_FLOOR for p in batch.p3)+
                              sum(p.xg_away_pred<P2_RATE_FLOOR for p in batch.p3)}
        report["baselines_p1"] = {"train_frequency": jsonable(evaluate_classification(labels,
            np.tile(priors, (len(ids),1))))}
        base_blocks = [batch.p1[[f"{name}_p_{c}" for c in ("H","D","A")]].to_numpy()
                       for name in predictor.p1.manifest.base_model_names]
        report["baselines_p1"]["simple_average"] = jsonable(evaluate_classification(labels,np.mean(base_blocks,axis=0)))
        report["baselines_p1"]["weighted_average"] = jsonable(evaluate_classification(labels,
            weighted.predict_proba(np.hstack(base_blocks))))
        report["baselines_p1"]["xgboost"] = jsonable(evaluate_classification(labels,
            batch.p1[["xgboost_p_H","xgboost_p_D","xgboost_p_A"]].to_numpy()))
        predicted = np.asarray([[p.xg_home_pred,p.xg_away_pred] for p in batch.p3])
        realized_map = batch.auxiliary_history.xg_by_match_team
        covered = [i for i,t in enumerate(targets) if (t.match_id,t.mandante_id) in realized_map
                   or (t.match_id,t.visitante_id) in realized_map]
        report["p3_prematch_xg"] = {"n_global_predictions": len(ids), "n_realized_targets": len(covered),
            "target_coverage": len(covered)/len(ids), "target_version": predictor.p3_meta.feature_xg_model_version,
            "target_note": "xG estimado pelo auxiliar congelado, nao verdade observada"}
        if covered:
            truth = np.asarray([[realized_map.get((targets[i].match_id,targets[i].mandante_id),0.),
                                 realized_map.get((targets[i].match_id,targets[i].visitante_id),0.)] for i in covered])
            team_means=dev["p3"]["baseline_team_xg_means"]
            baseline_h=[team_means["home"].get(targets[i].mandante_id,float(baseline_xg[0])) for i in covered]
            baseline_a=[team_means["away"].get(targets[i].visitante_id,float(baseline_xg[1])) for i in covered]
            report["p3_prematch_xg"]["baseline_note"]="Medias por equipe/lado do treino; fallback media da liga do treino"
            report["p3_prematch_xg"]["metrics"] = evaluate_prematch_xg(y_home_true=truth[:,0],
                y_away_true=truth[:,1],y_home_pred=predicted[covered,0],y_away_pred=predicted[covered,1],
                baseline_home_pred=baseline_h,baseline_away_pred=baseline_a).to_dict()
            report["p3_prematch_xg"]["uncertainty"] = temporal_block_bootstrap(
                np.abs(predicted[covered]-truth),[dates[i] for i in covered], n_bootstrap=n_bootstrap,
                metric_names=["home_mae","away_mae"])
            report["p3_prematch_xg"]["diagnostics"]={
                "chance_creation_mean_pred_minus_realized":(predicted[covered]-truth).mean(axis=0).tolist(),
                "conversion_mean_goals_minus_realized":(np.column_stack([hg[covered],ag[covered]])-truth).mean(axis=0).tolist(),
                "note":"Diagnosticos distintos, sem interpretacao causal; ordem mandante/visitante"}
        report["coverage"] = {"snapshot_matches":len(rows),"evaluated_matches":len(ids),
            "excluded_unfinished_or_missing_label":len(rows)-len(ids),
            "market_paired_matches":len(odds),"p3_realized_targets":len(covered)}
        reference_time=datetime.fromisoformat(claim["started_at"])
        report["snapshot_quality"]={"latest_kickoff_utc":max(dates).isoformat(),
            "finalized_kickoffs_after_evaluation_start":sum(d>reference_time for d in dates),
            "policy":"Snapshot fornecido; finalizado e rotulo presentes definem elegibilidade, sem atualizacao de fonte."}
        prediction_rows = pd.DataFrame({"match_id":ids,"kickoff_utc":[d.isoformat() for d in dates],
            "home_goals":hg,"away_goals":ag,"xg_home_pred":predicted[:,0],"xg_away_pred":predicted[:,1],
            "p1_H":p1[:,0],"p1_D":p1[:,1],"p1_A":p1[:,2],
            "p2_H":p2[:,0],"p2_D":p2[:,1],"p2_A":p2[:,2]})
        prediction_rows.to_parquet(output / "predictions.parquet",index=False)
    # Prova que a inferencia nao alterou os parametros congelados.
    current = {name:tree_hashes(root/sub) for name,sub in
               (("p1","p1/bundle"),("p2","p2"),("p3","p3/bundle"))}
    if current != claim["bundle_hashes"]:
        raise RuntimeError("Bundle alterado durante avaliacao final")
    if {name:file_sha256(root/name/"dev_manifest.json") for name in ("p1","p2","p3")} != claim["development_manifests_sha256"]:
        raise RuntimeError("Baselines/manifests de desenvolvimento alterados durante avaliacao")
    if snapshot_hashes(db_path)!=expected_snapshot:
        raise RuntimeError("Snapshot SQLite/WAL alterado durante avaliacao")
    conn.execute("ROLLBACK")
    report["elapsed_seconds"] = time.perf_counter()-start
    save_final_evaluation(report,output,manifest_extra={"input_snapshot":claim,
        "inference_files_sha256":{name:file_sha256(output/name) for name in
            ("p1_features.parquet","p3_features.parquet","predictions.parquet")},
        "parameters_unchanged":True,"n_bootstrap":n_bootstrap,"seed":42})
    (output/".completed.json").write_text(json.dumps({"completed_at":datetime.now(timezone.utc).isoformat(),
        "report_sha256":file_sha256(output/"report.json")},indent=2),encoding="utf-8")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path",type=Path,default=Path("data/cbp.db"))
    parser.add_argument("--artifacts-dir",type=Path,default=Path("artifacts"))
    parser.add_argument("--bootstrap",type=int,default=500)
    args=parser.parse_args()
    report=execute_final(db_path=args.db_path,artifacts_dir=args.artifacts_dir,n_bootstrap=args.bootstrap)
    print(json.dumps({"n_matches":report["n_matches"],"coverage":report["coverage"],
        "report":str(args.artifacts_dir/"final_eval_2026/report.json")},indent=2))


if __name__=="__main__":
    main()
