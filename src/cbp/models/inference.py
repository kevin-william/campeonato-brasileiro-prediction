"""Inferencia local dos tres produtos com auxiliares de xG distintos e congelados."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cbp.features.store import FeatureStoreConfig, FeatureStoreSnapshot
from cbp.models.bundle import P1EnsembleBundle
from cbp.models.prematch_xg import load_prematch_xg_bundle, predict_with_p3_bundle
from cbp.models.score_distribution import load_score_distribution_bundle, P2_RATE_FLOOR


@dataclass
class PredictionBatch:
    p1: pd.DataFrame
    p3: list
    p2: list
    p1_snapshot: FeatureStoreSnapshot
    p3_snapshot: FeatureStoreSnapshot
    auxiliary_history: object


class FrozenPredictor:
    def __init__(self, artifacts_dir):
        root = Path(artifacts_dir)
        self.p1 = P1EnsembleBundle.load(root / "p1/bundle", device="cuda")
        self.p3_model, self.p3_meta = load_prematch_xg_bundle(root / "p3/bundle")
        self.p2 = load_score_distribution_bundle(root / "p2")
        if not (self.p1.manifest.frozen and self.p3_meta.frozen and self.p2.frozen):
            raise ValueError("Inferencia exige todos os bundles congelados.")
        self.root = root

    def predict(self, repo, targets, *, allowed_seasons=tuple(range(2021, 2027))):
        from cbp.models.pipeline import build_auxiliary_feature_store, infer_auxiliary_history

        config1 = FeatureStoreConfig(sequence_length=self.p1.manifest.sequence_length,
            xg_model_version=self.p1.manifest.xg_model_version, xg_is_oof=False)
        store1 = build_auxiliary_feature_store(repo, self.root / "p1/bundle/auxiliary_xg",
            allowed_seasons=allowed_seasons, config=config1, persist=False)
        config3 = FeatureStoreConfig(windows=self.p3_meta.rolling_windows,
            xg_model_version=self.p3_meta.feature_xg_model_version, xg_is_oof=False)
        history3 = infer_auxiliary_history(repo, self.root / "p3/bundle/auxiliary_xg",
                                           allowed_seasons=allowed_seasons)
        store3 = build_auxiliary_feature_store(repo, self.root / "p3/bundle/auxiliary_xg",
            allowed_seasons=allowed_seasons, config=config3, persist=False, history=history3)
        snapshot1 = store1.build_all(targets)
        p1 = self.p1.predict_proba_from_snapshot(snapshot1)
        p3 = predict_with_p3_bundle((self.p3_model, self.p3_meta), store3, targets)
        snapshot3 = store3.build_all(targets)
        if p1.match_id.tolist() != [t.match_id for t in targets] or [p.match_id for p in p3] != p1.match_id.tolist():
            raise ValueError("Ordem das partidas diverge entre produtos.")
        p2 = [self.p2.predict(max(P2_RATE_FLOOR,p.xg_home_pred),
                             max(P2_RATE_FLOOR,p.xg_away_pred)) for p in p3]
        return PredictionBatch(p1, p3, p2, snapshot1, snapshot3, history3)
