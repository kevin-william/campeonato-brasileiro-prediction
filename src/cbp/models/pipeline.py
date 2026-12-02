"""Composicao local de features com auxiliares de xG congelados, sem fit/rede."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from cbp.domain import MatchStatus, Shot
from cbp.features.store import FeatureStore, FeatureStoreConfig
from cbp.gpu import require_cuda
from cbp.store import StoreRepository, XGModelVersionRecord
from cbp.xg.features import build_shot_features, filter_valid_offensive_shots
from cbp.xg.model import XGModelBundleMetadata, load_xg_bundle
from cbp.xg.train import load_dataset_from_store

DEVELOPMENT_SEASONS = (2022, 2023, 2024, 2025)
HISTORY_SEASONS = (2021, *DEVELOPMENT_SEASONS)


def load_development_matches(repo: StoreRepository) -> pd.DataFrame:
    """Consulta SQL limitada ao desenvolvimento; nenhum desfecho de 2026 e lido."""
    rows = repo.db.connect().execute(
        """SELECT id AS match_id, season, rodada, data_hora AS kickoff_utc,
                  mandante_id, visitante_id, placar_m AS goals_home, placar_v AS goals_away
           FROM matches WHERE season IN (2022,2023,2024,2025)
             AND status=? AND data_hora IS NOT NULL
             AND placar_m IS NOT NULL AND placar_v IS NOT NULL
           ORDER BY data_hora,id""", (MatchStatus.FINALIZADO.value,),
    ).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


@dataclass(frozen=True)
class AuxiliaryHistory:
    metadata: XGModelBundleMetadata
    allowed_seasons: tuple[int, ...]
    xg_by_match_team: dict[tuple[str, str], float]
    valid_shots: tuple[Shot, ...]
    probabilities: np.ndarray
    raw_probabilities: np.ndarray
    quarantined_match_ids: frozenset[str]

    @property
    def n_predictions(self) -> int:
        return len(self.valid_shots)


def infer_auxiliary_history(
    repo: StoreRepository, auxiliary_dir: Path | str, *,
    allowed_seasons: Sequence[int] = HISTORY_SEASONS,
) -> AuxiliaryHistory:
    """Aplica exatamente o auxiliar salvo; nao ajusta ou substitui alvos OOF.

    O chamador de inferencia final deve adquirir seu portao persistente ANTES de
    autorizar 2026 nesta lista. Este helper nao e um comando de desenvolvimento.
    """
    seasons = tuple(sorted({int(value) for value in allowed_seasons}))
    if not seasons:
        raise ValueError("Historico auxiliar exige temporadas explicitas.")
    require_cuda()
    model, metadata = load_xg_bundle(auxiliary_dir)
    matches, shots, quarantined = load_dataset_from_store(
        repo, allowed_seasons=seasons, exclude_seasons=(),
    )
    valid = filter_valid_offensive_shots(shots, quarantined_match_ids=quarantined)
    if valid:
        teams = {m.match_id: (m.mandante_id, m.visitante_id) for m in matches}
        features = build_shot_features(
            valid, context_shots=shots, match_teams=teams, include_assisted=metadata.include_assisted,
        )
        raw, probabilities = model.predict_raw_proba(features), model.predict_proba(features)
    else:
        raw = probabilities = np.empty(0, dtype=np.float64)
    totals: dict[tuple[str, str], float] = defaultdict(float)
    for shot, probability in zip(valid, probabilities, strict=True):
        totals[(shot.match_id, shot.team_id)] += float(probability)
    return AuxiliaryHistory(metadata, seasons, dict(totals), tuple(valid), probabilities,
                            raw, frozenset(quarantined))


def persist_auxiliary_history(repo: StoreRepository, history: AuxiliaryHistory, auxiliary_dir: Path | str) -> None:
    """Uma transacao para as previsoes finais; is_oof=0 nunca sobrescreve OOF."""
    now = datetime.now(timezone.utc)
    meta = history.metadata
    with repo.transaction() as conn:
        repo.register_xg_model_version(XGModelVersionRecord(
            model_version=meta.model_version, training_cutoff=meta.calibration_cutoff,
            created_at=now, parser_version=meta.parser_version,
            calibration_method=meta.calibration_method, artifact_path=str(auxiliary_dir),
            metadata=meta.to_dict(),
        ))
        conn.executemany(
            """INSERT INTO xg_predictions
                 (shot_id,match_id,model_version,cutoff,is_oof,fold_id,xg_prob,raw_score,predicted_at)
               VALUES (?,?,?,?,0,?,?,?,?)
               ON CONFLICT(shot_id,model_version,cutoff,is_oof,fold_id) DO UPDATE SET
                 xg_prob=excluded.xg_prob,raw_score=excluded.raw_score,predicted_at=excluded.predicted_at""",
            ((s.shot_id, s.match_id, meta.model_version, meta.calibration_cutoff, meta.regime,
              float(p), float(raw), now.isoformat())
             for s, p, raw in zip(history.valid_shots, history.probabilities, history.raw_probabilities, strict=True)),
        )


def build_auxiliary_feature_store(
    repo: StoreRepository, auxiliary_dir: Path | str, *,
    allowed_seasons: Sequence[int] = HISTORY_SEASONS, persist: bool = False,
    config: FeatureStoreConfig | None = None, history: AuxiliaryHistory | None = None,
) -> FeatureStore:
    """FeatureStore em memoria com xG do auxiliar congelado; nenhuma rede ou fit.

    ``persist=False`` preserva integralmente o SQLite, inclusive no teste final.
    ``history`` permite reutilizar as mesmas inferencias nos alvos de avaliacao.
    """
    seasons = tuple(sorted({int(value) for value in allowed_seasons}))
    inferred = history or infer_auxiliary_history(repo, auxiliary_dir, allowed_seasons=seasons)
    if inferred.allowed_seasons != seasons:
        raise ValueError("Temporadas do historico auxiliar divergem das solicitadas.")
    cfg = replace(config or FeatureStoreConfig(), xg_model_version=inferred.metadata.model_version, xg_is_oof=False)
    if persist:
        persist_auxiliary_history(repo, inferred, auxiliary_dir)
    base = FeatureStore.from_repository(repo, config=cfg, allowed_seasons=seasons)
    observations = []
    for obs in base._observations:
        stats = {key: value for key, value in obs.stats.items() if key not in ("xg_for", "xg_against")}
        for key, team in (("xg_for", obs.team_id), ("xg_against", obs.opponent_id)):
            total = inferred.xg_by_match_team.get((obs.match_id, team))
            if total is not None:
                stats[key] = total
        observations.append(replace(obs, stats=stats, xg_model_version=inferred.metadata.model_version))
    return FeatureStore(history_matches=base._history_matches, observations=observations,
                        lineups=base._lineups, odds=base._odds, config=cfg)
