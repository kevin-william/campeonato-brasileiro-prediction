"""Feature store unificado as-of para snapshots historicos e partidas futuras sem rotulo (R10).

Garantias:
- Mesma API (`build_tabular`, `build_sequences`, `build_all`) para partidas historicas
  e partidas futuras agendadas sem placar/chutes/resultado.
- Preserva proveniencia completa de `cutoff_hours`, `xg_model_version`, `xg_is_oof`,
  `availability_policy`, `schema_version` e `schema_hash` (SHA-256 deterministico) para
  evitar incompatibilidade entre bundles/modelos/TUI.
- Nunca usa `fetched_at` como prova de disponibilidade passada e nunca usa o xG realizado
  da propria partida alvo.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from cbp.composition.source_policy import SourcePolicy
from cbp.domain import MatchStatus, OddsType, PlayerRole, ValidityStatus
from cbp.features.elo import AvailabilityPolicy, EloConfig, EloMatchInput
from cbp.features.rolling import (
    DEFAULT_ROLLING_WINDOWS,
    TeamMatchObservation,
    validate_windows,
)
from cbp.features.sequential import (
    SequentialDataset,
    build_sequential_features,
    sequence_feature_names,
)
from cbp.features.tabular import (
    MarketOddsSnapshot,
    OfficialLineupSnapshot,
    TargetMatchSpec,
    build_tabular_features,
)
from cbp.store import StoreRepository

FEATURE_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class FeatureStoreConfig:
    """Configuracao versionada do FeatureStore."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS
    sequence_length: int = 10
    xg_model_version: str | None = None
    xg_is_oof: bool = True
    availability_policy: AvailabilityPolicy = field(default_factory=AvailabilityPolicy)
    elo_config: EloConfig = field(default_factory=EloConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "windows", validate_windows(self.windows))
        if (
            isinstance(self.sequence_length, bool)
            or not isinstance(self.sequence_length, int)
            or self.sequence_length < 1
        ):
            raise ValueError("sequence_length deve ser inteiro >= 1.")

    @property
    def cutoff_hours(self) -> int:
        return self.availability_policy.cutoff_hours


@dataclass(frozen=True, slots=True)
class FeatureBundleMetadata:
    """Metadados e hash de esquema imutaveis de um snapshot gerado pelo FeatureStore."""

    schema_version: str
    schema_hash: str
    cutoff_hours: int
    windows: tuple[int, ...]
    sequence_length: int
    xg_model_version: str | None
    xg_is_oof: bool
    availability_policy: dict[str, Any]
    elo_config: dict[str, Any]
    tabular_columns: tuple[str, ...]
    sequence_feature_names: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "schema_hash": self.schema_hash,
            "cutoff_hours": self.cutoff_hours,
            "windows": list(self.windows),
            "sequence_length": self.sequence_length,
            "xg_model_version": self.xg_model_version,
            "xg_is_oof": self.xg_is_oof,
            "availability_policy": self.availability_policy,
            "elo_config": self.elo_config,
            "tabular_columns": list(self.tabular_columns),
            "sequence_feature_names": list(self.sequence_feature_names),
        }


@dataclass(frozen=True, slots=True)
class FeatureStoreSnapshot:
    """Saida conjunta tabular + sequencial + metadados/hash do FeatureStore."""

    tabular: pd.DataFrame
    sequential: SequentialDataset
    metadata: FeatureBundleMetadata


def compute_feature_schema_hash(
    *,
    schema_version: str,
    cutoff_hours: int,
    windows: Sequence[int],
    sequence_length: int,
    xg_model_version: str | None,
    xg_is_oof: bool,
    tabular_columns: Sequence[str],
    seq_feature_names: Sequence[str],
) -> str:
    """Calcula SHA-256 deterministico do contrato de features para detectar drift de schema."""
    payload = {
        "schema_version": schema_version,
        "cutoff_hours": cutoff_hours,
        "windows": list(windows),
        "sequence_length": sequence_length,
        "xg_model_version": xg_model_version,
        "xg_is_oof": xg_is_oof,
        "tabular_columns": list(tabular_columns),
        "sequence_feature_names": list(seq_feature_names),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class FeatureStore:
    """API unica as-of para gerar features tabulares e sequenciais sem vazamento temporal."""

    def __init__(
        self,
        *,
        history_matches: Sequence[EloMatchInput],
        observations: Sequence[TeamMatchObservation],
        lineups: Sequence[OfficialLineupSnapshot] = (),
        odds: Sequence[MarketOddsSnapshot] = (),
        config: FeatureStoreConfig | None = None,
    ) -> None:
        self.config = config or FeatureStoreConfig()
        self._history_matches = tuple(history_matches)
        self._observations = tuple(observations)
        self._lineups = tuple(lineups)
        self._odds = tuple(odds)

    @classmethod
    def from_repository(
        cls,
        repo: StoreRepository,
        *,
        config: FeatureStoreConfig | None = None,
        source_policy: SourcePolicy | None = None,
        allowed_seasons: Sequence[int] | None = None,
    ) -> FeatureStore:
        """Carrega historico, stats, xG versionado, escalacoes e odds diretamente do SQLite.

        Observacao critica (§14): `fetched_at` NUNCA e usado como `observed_at`.
        """
        cfg = config or FeatureStoreConfig()
        policy = cfg.availability_policy
        conn = repo.db.connect()
        allowed = {int(v) for v in allowed_seasons} if allowed_seasons is not None else None
        season_clause = "1=1" if allowed is None else "season IN (" + (",".join(str(v) for v in sorted(allowed)) or "NULL") + ")"
        allowed_ids_sql = f"SELECT id FROM matches WHERE {season_clause}"

        # 1. Partidas finalizadas com data_hora valida
        match_rows = conn.execute(
            f"""
            SELECT id, season, data_hora, mandante_id, visitante_id, placar_m, placar_v, status
            FROM matches
            WHERE data_hora IS NOT NULL AND {season_clause}
            ORDER BY data_hora, id
            """
        ).fetchall()

        history_matches: list[EloMatchInput] = []
        match_info: dict[str, tuple[int, datetime, str, str, int, int]] = {}
        for row in match_rows:
            season = int(row["season"])
            if allowed is not None and season not in allowed:
                continue
            if row["status"] != MatchStatus.FINALIZADO.value:
                continue
            if row["placar_m"] is None or row["placar_v"] is None:
                continue
            ko = _parse_iso_utc(str(row["data_hora"]))
            if ko is None:
                continue
            mid = str(row["id"])
            h_id = str(row["mandante_id"])
            a_id = str(row["visitante_id"])
            pm = int(row["placar_m"])
            pv = int(row["placar_v"])
            history_matches.append(
                EloMatchInput(
                    match_id=mid,
                    season=season,
                    kickoff_utc=ko,
                    mandante_id=h_id,
                    visitante_id=a_id,
                    placar_m=pm,
                    placar_v=pv,
                    status=MatchStatus.FINALIZADO,
                    observed_at=None,  # resultado historico sem timestamp verificavel -> assumed
                )
            )
            match_info[mid] = (season, ko, h_id, a_id, pm, pv)

        # 2. Estatisticas por time (match_stats com scope='team')
        team_stats_by_match_team: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        if match_info:
            stat_rows = conn.execute(
                f"""
                SELECT match_id, entity_id, metric_key, value
                FROM match_stats
                WHERE scope = 'team' AND value IS NOT NULL AND match_id IN ({allowed_ids_sql})
                ORDER BY match_id, entity_id, metric_key, fetched_at ASC
                """
            ).fetchall()
            for r in stat_rows:
                mid = str(r["match_id"])
                if mid not in match_info:
                    continue
                team_stats_by_match_team[(mid, str(r["entity_id"]))][str(r["metric_key"])] = float(
                    r["value"]
                )

        # 3. xG realizado versionado (somente para a versao e regime OOF/final configurados)
        xg_by_match_team: dict[tuple[str, str], float] = {}
        if cfg.xg_model_version is not None and match_info:
            xg_rows = conn.execute(
                f"""
                SELECT p.match_id, s.team_id, SUM(p.xg_prob) AS xg_total
                FROM xg_predictions p
                JOIN shots s ON s.shot_id = p.shot_id
                WHERE p.model_version = ? AND p.is_oof = ? AND p.match_id IN ({allowed_ids_sql})
                  AND s.validade = 'valido' AND s.var_overturned = 0
                  AND s.result != 'contra'
                GROUP BY p.match_id, s.team_id
                """,
                (cfg.xg_model_version, int(cfg.xg_is_oof)),
            ).fetchall()
            for r in xg_rows:
                mid = str(r["match_id"])
                if mid in match_info:
                    xg_by_match_team[(mid, str(r["team_id"]))] = float(r["xg_total"])

        # 4. Participacoes de atletas (minutos/titulares) e stats de gols/assistencias
        starters_by_mt: dict[tuple[str, str], list[str]] = defaultdict(list)
        minutes_by_mt: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        if match_info:
            app_rows = conn.execute(
                f"""
                SELECT match_id, team_id, player_id, minutos, papel, validade
                FROM player_appearances
                WHERE validade = 'valido' AND match_id IN ({allowed_ids_sql})
                """
            ).fetchall()
            for r in app_rows:
                mid = str(r["match_id"])
                if mid not in match_info:
                    continue
                key = (mid, str(r["team_id"]))
                pid = str(r["player_id"])
                if r["papel"] == PlayerRole.STARTER.value:
                    starters_by_mt[key].append(pid)
                if r["minutos"] is not None:
                    minutes_by_mt[key][pid] = float(r["minutos"])

        p_goals_by_mt: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        p_assists_by_mt: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        if match_info:
            pstat_rows = conn.execute(
                f"""
                SELECT ms.match_id, pa.team_id, ms.entity_id AS player_id, ms.metric_key, ms.value
                FROM match_stats ms
                JOIN player_appearances pa
                  ON pa.match_id = ms.match_id AND pa.player_id = ms.entity_id
                WHERE ms.scope = 'player' AND ms.match_id IN ({allowed_ids_sql})
                  AND ms.metric_key IN ('goals', 'assists')
                  AND ms.value IS NOT NULL
                """
            ).fetchall()
            for r in pstat_rows:
                mid = str(r["match_id"])
                if mid not in match_info:
                    continue
                key = (mid, str(r["team_id"]))
                pid = str(r["player_id"])
                if r["metric_key"] == "goals":
                    p_goals_by_mt[key][pid] = float(r["value"])
                elif r["metric_key"] == "assists":
                    p_assists_by_mt[key][pid] = float(r["value"])

        # Monta TeamMatchObservation (2 por partida: mandante e visitante)
        observations: list[TeamMatchObservation] = []
        for mid, (season, ko, h_id, a_id, pm, pv) in match_info.items():
            avail_at, avail_mode = policy.resolve_match_available_at(ko, observed_at=None)
            h_raw = team_stats_by_match_team.get((mid, h_id), {})
            a_raw = team_stats_by_match_team.get((mid, a_id), {})

            for tid, opp_id, is_home, gf, ga, own_raw, opp_raw in (
                (h_id, a_id, True, pm, pv, h_raw, a_raw),
                (a_id, h_id, False, pv, pm, a_raw, h_raw),
            ):
                pts = 3.0 if gf > ga else (1.0 if gf == ga else 0.0)
                stats: dict[str, float | None] = {
                    "shots_total": own_raw.get("shots_total"),
                    "shots_on_target": own_raw.get("shots_on_target"),
                    "shots_blocked": own_raw.get("shots_blocked"),
                    "possession_pct": own_raw.get("possession_pct"),
                    "shots_against": opp_raw.get("shots_total"),
                    "saves": own_raw.get("saves"),
                    "tackles": own_raw.get("tackles"),
                    "interceptions": own_raw.get("interceptions"),
                    "corners_for": own_raw.get("corners"),
                    "corners_against": opp_raw.get("corners"),
                    "fouls_committed": own_raw.get("fouls_committed"),
                    "yellow_cards": own_raw.get("yellow_cards"),
                    "red_cards": own_raw.get("red_cards"),
                    "pass_accuracy_pct": own_raw.get("pass_accuracy_pct"),
                    "long_balls_inaccurate": own_raw.get("long_balls_inaccurate"),
                }
                if (mid, tid) in xg_by_match_team:
                    stats["xg_for"] = xg_by_match_team[(mid, tid)]
                if (mid, opp_id) in xg_by_match_team:
                    stats["xg_against"] = xg_by_match_team[(mid, opp_id)]

                observations.append(
                    TeamMatchObservation(
                        match_id=mid,
                        season=season,
                        kickoff_utc=ko,
                        available_at=avail_at,
                        availability_mode=avail_mode,
                        team_id=tid,
                        opponent_id=opp_id,
                        is_home=is_home,
                        goals_for=float(gf),
                        goals_against=float(ga),
                        points=pts,
                        stats=stats,
                        starter_player_ids=tuple(sorted(set(starters_by_mt.get((mid, tid), ())))),
                        player_minutes=dict(minutes_by_mt.get((mid, tid), {})),
                        player_goals=dict(p_goals_by_mt.get((mid, tid), {})),
                        player_assists=dict(p_assists_by_mt.get((mid, tid), {})),
                        xg_model_version=cfg.xg_model_version,
                    )
                )

        # 5. Escalacoes oficiais (preserva observed_at verificavel; nunca usa fetched_at)
        lineups: list[OfficialLineupSnapshot] = []
        lu_rows = conn.execute(
            f"""
            SELECT l.match_id, l.team_id, l.observed_at, l.formacao,
                   SUM(CASE WHEN lp.slot_role = 'starter' THEN 1 ELSE 0 END) AS n_starters
            FROM lineups l
            LEFT JOIN lineup_players lp ON lp.lineup_id = l.id
            WHERE l.match_id IN ({allowed_ids_sql})
            GROUP BY l.id, l.match_id, l.team_id, l.observed_at, l.formacao
            """
        ).fetchall()
        for r in lu_rows:
            n_st = int(r["n_starters"]) if r["n_starters"] and int(r["n_starters"]) > 0 else None
            lineups.append(
                OfficialLineupSnapshot(
                    match_id=str(r["match_id"]),
                    team_id=str(r["team_id"]),
                    observed_at=_parse_iso_utc(r["observed_at"]),
                    n_starters=n_st,
                    formation=r["formacao"],
                )
            )

        # 6. Odds de mercado (preserva tipo e observed_at verificavel; fechamento sera bloqueado)
        odds: list[MarketOddsSnapshot] = []
        odds_rows = conn.execute(
            f"SELECT match_id, tipo, home, draw, away, observed_at FROM market_odds WHERE match_id IN ({allowed_ids_sql})"
        ).fetchall()
        for r in odds_rows:
            odds.append(
                MarketOddsSnapshot(
                    match_id=str(r["match_id"]),
                    tipo=OddsType(str(r["tipo"])),
                    home=float(r["home"]),
                    draw=float(r["draw"]),
                    away=float(r["away"]),
                    observed_at=_parse_iso_utc(r["observed_at"]),
                )
            )

        return cls(
            history_matches=history_matches,
            observations=observations,
            lineups=lineups,
            odds=odds,
            config=cfg,
        )

    def _build_metadata(self, tabular_columns: Sequence[str]) -> FeatureBundleMetadata:
        seq_names = sequence_feature_names()
        schema_hash = compute_feature_schema_hash(
            schema_version=self.config.schema_version,
            cutoff_hours=self.config.cutoff_hours,
            windows=self.config.windows,
            sequence_length=self.config.sequence_length,
            xg_model_version=self.config.xg_model_version,
            xg_is_oof=self.config.xg_is_oof,
            tabular_columns=tabular_columns,
            seq_feature_names=seq_names,
        )
        return FeatureBundleMetadata(
            schema_version=self.config.schema_version,
            schema_hash=schema_hash,
            cutoff_hours=self.config.cutoff_hours,
            windows=self.config.windows,
            sequence_length=self.config.sequence_length,
            xg_model_version=self.config.xg_model_version,
            xg_is_oof=self.config.xg_is_oof,
            availability_policy=self.config.availability_policy.to_dict(),
            elo_config=self.config.elo_config.to_dict(),
            tabular_columns=tuple(tabular_columns),
            sequence_feature_names=seq_names,
        )

    def build_tabular(
        self, target_matches: Sequence[TargetMatchSpec]
    ) -> tuple[pd.DataFrame, FeatureBundleMetadata]:
        """Gera matriz tabular as-of (funciona para historico e jogos futuros sem rotulo)."""
        df = build_tabular_features(
            target_matches,
            history_matches=self._history_matches,
            observations=self._observations,
            lineups=self._lineups,
            odds=self._odds,
            windows=self.config.windows,
            availability_policy=self.config.availability_policy,
            elo_config=self.config.elo_config,
        )
        meta = self._build_metadata(list(df.columns))
        return df, meta

    def build_sequences(
        self, target_matches: Sequence[TargetMatchSpec]
    ) -> tuple[SequentialDataset, FeatureBundleMetadata]:
        """Gera tensores sequenciais `(n_matches, k, 2 * F)` com mascaras de padding/ausencia."""
        seq = build_sequential_features(
            target_matches,
            observations=self._observations,
            sequence_length=self.config.sequence_length,
            availability_policy=self.config.availability_policy,
        )
        meta = self._build_metadata(())
        return seq, meta

    def build_all(self, target_matches: Sequence[TargetMatchSpec]) -> FeatureStoreSnapshot:
        """Gera representacao tabular + sequencial + metadados/hash consistentes."""
        df, meta = self.build_tabular(target_matches)
        seq = build_sequential_features(
            target_matches,
            observations=self._observations,
            sequence_length=self.config.sequence_length,
            availability_policy=self.config.availability_policy,
        )
        return FeatureStoreSnapshot(tabular=df, sequential=seq, metadata=meta)


__all__ = [
    "FEATURE_SCHEMA_VERSION",
    "FeatureBundleMetadata",
    "FeatureStore",
    "FeatureStoreConfig",
    "FeatureStoreSnapshot",
    "compute_feature_schema_hash",
]
