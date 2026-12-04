"""Consultas locais somente leitura; nenhum modelo e ajustado ou fonte consultada."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from cbp.domain import MatchVenueMode, OddsType
from cbp.eval.metrics import implied_probabilities_from_odds
from cbp.features.elo import AvailabilityPolicy, ensure_utc
from cbp.features.store import FeatureStoreConfig
from cbp.features.tabular import TargetMatchSpec
from cbp.models.inference import FrozenPredictor, PredictionBatch
from cbp.models.prematch_xg import predict_with_p3_bundle
from cbp.models.score_distribution import P2_RATE_FLOOR
from cbp.store import SQLiteDatabase, StoreRepository

# Politica de apresentacao provisoria; nao foi ajustada usando o teste reservado.
LOW_CONFIDENCE_THRESHOLD = 0.50
MARKET_DIFFERENCE_THRESHOLD = 0.10

# Ano inicial do historico suportado pelo pipeline (R10).
FIRST_SUPPORTED_SEASON = 2021


def parse_utc(value: str | datetime) -> datetime:
    date = datetime.fromisoformat(value.replace('Z', '+00:00')) if isinstance(value, str) else value
    return ensure_utc(date)


def market_comparison(rows, cutoff_utc: datetime, p1) -> dict[str, Any]:
    """So compara odds de abertura verificadas no mesmo cutoff; nunca sugere lucro."""
    eligible = []
    for row in rows:
        if row['tipo'] != OddsType.OPENING.value or row['observed_at'] is None:
            continue
        try:
            observed = parse_utc(row['observed_at'])
            implied = implied_probabilities_from_odds(row['home'], row['draw'], row['away'])
        except (ValueError, TypeError):
            continue
        if observed <= cutoff_utc:
            eligible.append((observed, str(row['bookmaker']), implied))
    if not eligible:
        reason = 'Odds ausentes no snapshot local.' if not rows else (
            'fechamento != T-24h; abertura ausente, tardia ou sem timestamp verificável.'
        )
        return {'comparable': False, 'reason': reason, 'probabilities': None,
                'differences': None, 'highlight_classes': (), 'threshold': MARKET_DIFFERENCE_THRESHOLD}
    observed, bookmaker, implied = sorted(eligible, key=lambda item: (item[0], item[1]))[-1]
    differences = tuple(float(p) - q for p, q in zip(p1, implied.probs, strict=True))
    return {'comparable': True, 'reason': 'Abertura com observed_at verificável <= cutoff T-24h.',
            'bookmaker': bookmaker, 'observed_at': observed.isoformat(), 'probabilities': implied.probs,
            'differences': differences,
            'highlight_classes': tuple(c for c, d in zip(('H', 'D', 'A'), differences, strict=True)
                                       if abs(d) >= MARKET_DIFFERENCE_THRESHOLD),
            'threshold': MARKET_DIFFERENCE_THRESHOLD}


class OfflineApp:
    """Compoe P1/P2/P3 preservando os auxiliares distintos e as mascaras pre-jogo."""
    def __init__(self, *, db_path: Path | str, artifacts_dir: Path | str):
        self.db_path = Path(db_path)
        self.artifacts_dir = Path(artifacts_dir)
        if not self.db_path.is_file():
            raise FileNotFoundError(f'Banco local ausente: {self.db_path}. A TUI não coleta dados.')
        self.db = SQLiteDatabase(self.db_path, auto_initialize=False)
        self.conn = self.db.connect()
        self.conn.execute('PRAGMA query_only=ON')
        self.repo = StoreRepository(self.db)
        self._predictor = None
        self.policy = AvailabilityPolicy()
        # Stores e historico auxiliar dependem apenas do banco e dos bundles
        # congelados; sao memorizados por sessao para nao reconstruir ~13s a
        # cada selecao na TUI interativa. Nenhum fit e retreino e feito aqui.
        self._store_cache: dict[tuple[str | int, ...], Any] = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.db.close()

    @property
    def predictor(self) -> FrozenPredictor:
        if self._predictor is None:
            try:
                predictor = FrozenPredictor(self.artifacts_dir)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f'Bundles locais P1/P2/P3 ausentes ou incompletos em {self.artifacts_dir}. '
                    'A TUI exige bundles congelados; nao executa treino.'
                ) from exc
            if predictor.p1.manifest.cutoff_hours != 24 or predictor.p3_meta.cutoff_hours != 24:
                raise ValueError('Bundles P1/P3 incompatíveis: a TUI exige o mesmo cutoff T-24h.')
            auxiliary = json.loads((self.artifacts_dir/'p3/bundle/auxiliary_xg/bundle_manifest.json').read_text(encoding='utf-8'))
            if (auxiliary.get('regime') != 'full_dev_2025' or
                    auxiliary.get('model_version') != predictor.p3_meta.feature_xg_model_version):
                raise ValueError('Auxiliar P3/P2 incompatível com o pipeline congelado.')
            self._p3_auxiliary_cutoff = parse_utc(auxiliary['calibration_cutoff']).isoformat()
            self._predictor = predictor
        return self._predictor

    def _names(self) -> dict[str, str]:
        return {r['id']: r['nome_popular'] or r['nome'] for r in
                self.conn.execute('SELECT id,nome,nome_popular FROM teams').fetchall()}

    def _auxiliary(self, allowed: tuple[int, ...]):
        """Historico auxiliar congelado, memoizado por conjunto de temporadas."""
        key = ('aux',) + allowed
        if key not in self._store_cache:
            from cbp.models.pipeline import infer_auxiliary_history
            self._store_cache[key] = infer_auxiliary_history(
                self.repo, self.artifacts_dir/'p3/bundle/auxiliary_xg',
                allowed_seasons=allowed)
        return self._store_cache[key]

    def _store(self, kind: str, allowed: tuple[int, ...], config: FeatureStoreConfig):
        """Feature store memoizado; P1 e P3 usam auxiliares distintos."""
        key = (kind,) + allowed
        if key not in self._store_cache:
            from cbp.models.pipeline import build_auxiliary_feature_store
            if kind == 'p1':
                store = build_auxiliary_feature_store(
                    self.repo, self.artifacts_dir/'p1/bundle/auxiliary_xg',
                    allowed_seasons=allowed, config=config, persist=False)
            else:
                store = build_auxiliary_feature_store(
                    self.repo, self.artifacts_dir/'p3/bundle/auxiliary_xg',
                    allowed_seasons=allowed, config=config, persist=False,
                    history=self._auxiliary(allowed))
            self._store_cache[key] = store
        return self._store_cache[key]

    def _batch(self, targets, allowed: tuple[int, ...]) -> PredictionBatch:
        """Executa P1/P2/P3 sobre stores memoizados, sem refit nem retreino."""
        predictor = self.predictor
        config1 = FeatureStoreConfig(sequence_length=predictor.p1.manifest.sequence_length,
            xg_model_version=predictor.p1.manifest.xg_model_version, xg_is_oof=False)
        store1 = self._store('p1', allowed, config1)
        config3 = FeatureStoreConfig(windows=predictor.p3_meta.rolling_windows,
            xg_model_version=predictor.p3_meta.feature_xg_model_version, xg_is_oof=False)
        store3 = self._store('p3', allowed, config3)
        snapshot1 = store1.build_all(targets)
        p1 = predictor.p1.predict_proba_from_snapshot(snapshot1)
        p3 = predict_with_p3_bundle((predictor.p3_model, predictor.p3_meta), store3, targets)
        snapshot3 = store3.build_all(targets)
        if p1.match_id.tolist() != [t.match_id for t in targets] or \
                [p.match_id for p in p3] != p1.match_id.tolist():
            raise ValueError('Ordem das partidas diverge entre produtos.')
        p2 = [predictor.p2.predict(max(P2_RATE_FLOOR, p.xg_home_pred),
                                  max(P2_RATE_FLOOR, p.xg_away_pred)) for p in p3]
        return PredictionBatch(p1, p3, p2, snapshot1, snapshot3, self._auxiliary(allowed))

    def match(self, match_id: str) -> dict[str, Any]:
        row = self.conn.execute('SELECT * FROM matches WHERE id=?', (match_id,)).fetchone()
        if row is None:
            raise ValueError(f'Partida não encontrada no banco local: {match_id}')
        return self._predict([row])[0]

    def upcoming(self, *, after: datetime | None = None, limit: int = 5) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError('limit deve estar entre 1 e 100.')
        after = parse_utc(after or datetime.now(timezone.utc))
        candidates = self.conn.execute("SELECT * FROM matches WHERE data_hora IS NOT NULL "
            "AND status IN ('agendado','adiado','desconhecido') ORDER BY data_hora,id").fetchall()
        rows = [r for r in candidates if parse_utc(r['data_hora']) >= after][:limit]
        return self._predict(rows) if rows else []

    def _predict(self, rows) -> list[dict[str, Any]]:
        predictor = self.predictor
        targets = []
        for row in rows:
            if row['data_hora'] is None:
                raise ValueError(f"Partida {row['id']} sem horário verificável; previsão bloqueada.")
            targets.append(TargetMatchSpec(row['id'], int(row['season']), parse_utc(row['data_hora']),
                row['mandante_id'], row['visitante_id'], rodada=row['rodada'],
                mando=MatchVenueMode(row['mando'])))
        allowed = tuple(range(FIRST_SUPPORTED_SEASON, max(t.season for t in targets) + 1))
        if not allowed:
            raise ValueError('Histórico suportado inicia em 2021.')
        training_cutoffs = tuple(value for value in (
            predictor.p1.manifest.cutoff_utc, predictor.p1.manifest.calibration_end_utc,
            predictor.p1.manifest.auxiliary_xg_cutoff_utc,
            predictor.p2.training_cutoff_utc, predictor.p3_meta.training_cutoff_utc,
            self._p3_auxiliary_cutoff,
        ) if value is not None)
        for target in targets:
            if any(parse_utc(value) >= self.policy.cutoff_for(target.kickoff_utc) for value in training_cutoffs):
                raise ValueError('Partida anterior ao congelamento do pipeline: não existe previsão pré-jogo válida com estes bundles.')
        names = self._names()
        self.conn.execute('BEGIN')
        try:
            batch = self._batch(targets, allowed)
            output = []
            for index, (row, target, xg, distribution) in enumerate(zip(rows, targets, batch.p3, batch.p2, strict=True)):
                cutoff = self.policy.cutoff_for(target.kickoff_utc)
                p1 = tuple(float(v) for v in batch.p1.iloc[index][['p_H','p_D','p_A']])
                if xg.cutoff_hours != 24:
                    raise ValueError('P3 retornou cutoff diferente de T-24h.')
                odds = self.conn.execute('SELECT tipo,bookmaker,home,draw,away,observed_at '
                                         'FROM market_odds WHERE match_id=?', (target.match_id,)).fetchall()
                raw_features = batch.p1_snapshot.tabular.loc[target.match_id]
                finite = np.isfinite(raw_features.to_numpy(dtype=float))
                realized_map = batch.auxiliary_history.xg_by_match_team
                realized = (realized_map.get((target.match_id, target.mandante_id)),
                            realized_map.get((target.match_id, target.visitante_id)))
                if any(value is not None for value in realized):
                    # Partida reconciliada com chutes em um lado: nenhum chute
                    # ofensivo valido do outro lado corresponde a soma xG zero.
                    realized = tuple(0.0 if value is None else value for value in realized)
                predicted = (float(xg.xg_home_pred), float(xg.xg_away_pred))
                goals = (row['placar_m'], row['placar_v']) if row['status'] == 'finalizado' else (None, None)
                # xG posterior serve apenas ao diagnostico separado, nunca a entrada do modelo.
                creation = tuple(p - r if r is not None else None for p,r in zip(predicted,realized,strict=True))
                conversion = tuple(g - r if g is not None and r is not None else None
                                   for g,r in zip(goals,realized,strict=True))
                scores = sorted(((h,a,float(p)) for (h,a),p in np.ndenumerate(distribution.matrix)),
                                key=lambda item: (-item[2], item[0], item[1]))[:5]
                output.append({'match_id':target.match_id, 'season':target.season,
                    'home':names.get(target.mandante_id,target.mandante_id),
                    'away':names.get(target.visitante_id,target.visitante_id),
                    'kickoff_utc':target.kickoff_utc.isoformat(), 'cutoff_utc':cutoff.isoformat(),
                    'p1':p1, 'p2_hda':distribution.hda_probs,
                    'p2_scores':scores, 'tail_prob':distribution.tail_prob,
                    'over_2_5':distribution.over_2_5_prob, 'btts':distribution.btts_prob,
                    'xg_pred':predicted, 'xg_realized':realized, 'goals':goals,
                    'creation_deviation':creation, 'conversion_deviation':conversion,
                    'low_confidence':max(p1)<LOW_CONFIDENCE_THRESHOLD,
                    'calibration_status':predictor.p1.manifest.calibration_status,
                    'versions':{'P1':predictor.p1.manifest.bundle_version,
                        'P2':predictor.p2.bundle_version, 'P3':predictor.p3_meta.model_version,
                        'xG auxiliar P1':predictor.p1.manifest.xg_model_version,
                        'xG auxiliar P3/P2':predictor.p3_meta.feature_xg_model_version},
                    'coverage':{'feature_finite_fraction':float(finite.mean()),
                        'history_home':int(raw_features.get('home_elo_games_played',0)),
                        'history_away':int(raw_features.get('away_elo_games_played',0)),
                        'lineup_home':bool(raw_features.get('official_lineup_available_home',0)),
                        'lineup_away':bool(raw_features.get('official_lineup_available_away',0)),
                        'realized_sides':sum(value is not None for value in realized),
                        'auxiliary_quarantined_matches':len(batch.auxiliary_history.quarantined_match_ids)},
                    'market':market_comparison(odds,cutoff,p1)})
            return output
        finally:
            self.conn.execute('ROLLBACK')

    def standings(self, *, season: int, cutoff: datetime | None = None) -> list[dict[str, Any]]:
        cutoff = parse_utc(cutoff or datetime.now(timezone.utc))
        names = self._names()
        rows = self.conn.execute('SELECT mandante_id,visitante_id,data_hora,placar_m,placar_v,status '
                                 'FROM matches WHERE season=?', (int(season),)).fetchall()
        # Inclui os clubes que constam do calendario local da temporada, com zero
        # pontos quando nenhum de seus jogos estava disponivel no cutoff.
        table = {tid:{'team_id':tid,'team':names.get(tid,tid),'played':0,'points':0,
                       'wins':0,'draws':0,'losses':0,'goals_for':0,'goals_against':0}
                 for row in rows for tid in (row['mandante_id'],row['visitante_id'])}
        for row in rows:
            if row['status']!='finalizado' or row['data_hora'] is None or row['placar_m'] is None or row['placar_v'] is None:
                continue
            available,_ = self.policy.resolve_match_available_at(parse_utc(row['data_hora']))
            if available>cutoff:
                continue
            h,a = row['placar_m'],row['placar_v']
            for tid,gf,ga in ((row['mandante_id'],h,a),(row['visitante_id'],a,h)):
                team=table[tid]
                team['played']+=1
                team['goals_for']+=gf
                team['goals_against']+=ga
                result='wins' if gf>ga else 'draws' if gf==ga else 'losses'
                team[result]+=1
                team['points']+=3 if gf>ga else 1 if gf==ga else 0
        ordered=sorted(table.values(),key=lambda row:(-row['points'],-row['wins'],
                -(row['goals_for']-row['goals_against']),-row['goals_for'],row['team']))
        return [dict(row,rank=i+1,goal_difference=row['goals_for']-row['goals_against'],cutoff_utc=cutoff.isoformat())
                for i,row in enumerate(ordered)]
