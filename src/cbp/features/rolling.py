"""Janelas moveis defasadas (`shift(1)` + `available_at <= cutoff_utc`), descanso e tabela (R10).

Garantias anti-vazamento:
- Nenhuma observacao da propria partida alvo, de partidas futuras ou de partidas simultaneas
  (`available_at > cutoff_utc`) entra nas agregacoes moveis, no descanso, nos agregados de
  elenco ou na classificacao reconstruida.
- Ordenacao estrita por horario real (`kickoff_utc`, desempate `match_id`), nunca por rodada.
- Valores ausentes sao preservados como `NaN` (nunca substituidos por 0 na extracao bruta).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from cbp.domain import MatchStatus
from cbp.features.elo import (
    AvailabilityMode,
    AvailabilityPolicy,
    EloMatchInput,
    ensure_utc,
)

DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (5, 10, 20, 40)

ROLLING_STAT_KEYS: tuple[str, ...] = (
    # Ataque & resultado
    "goals_for",
    "goals_against",
    "points",
    "shots_total",
    "shots_on_target",
    "shots_blocked",
    "possession_pct",
    "xg_for",
    "xg_against",
    "xg_diff",
    "xg_per_shot",
    "xg_conversion_gap",
    # Defesa
    "shots_against",
    "saves",
    "tackles",
    "interceptions",
    "corners_against",
    # Estrutura
    "corners_for",
    "fouls_committed",
    "yellow_cards",
    "red_cards",
    "pass_accuracy_pct",
    "long_balls_inaccurate",
)


@dataclass(frozen=True, slots=True)
class TeamMatchObservation:
    """Observacao realizada pos-jogo de um time em uma partida finalizada."""

    match_id: str
    season: int
    kickoff_utc: datetime
    available_at: datetime
    availability_mode: AvailabilityMode
    team_id: str
    opponent_id: str
    is_home: bool
    goals_for: float
    goals_against: float
    points: float
    stats: Mapping[str, float | None] = field(default_factory=dict)
    starter_player_ids: tuple[str, ...] = ()
    player_minutes: Mapping[str, float] = field(default_factory=dict)
    player_goals: Mapping[str, float] = field(default_factory=dict)
    player_assists: Mapping[str, float] = field(default_factory=dict)
    xg_model_version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kickoff_utc", ensure_utc(self.kickoff_utc, field_name="kickoff_utc"))
        object.__setattr__(self, "available_at", ensure_utc(self.available_at, field_name="available_at"))

    def stat_value(self, key: str) -> float | None:
        """Retorna valor numerico da metrica ou None se ausente."""
        if key == "goals_for":
            return float(self.goals_for)
        if key == "goals_against":
            return float(self.goals_against)
        if key == "points":
            return float(self.points)
        if key == "xg_diff":
            xg_f = self.stats.get("xg_for")
            xg_a = self.stats.get("xg_against")
            if xg_f is not None and xg_a is not None:
                return float(xg_f) - float(xg_a)
            return None
        if key == "xg_per_shot":
            xg_f = self.stats.get("xg_for")
            shots = self.stats.get("shots_total")
            if xg_f is not None and shots is not None and float(shots) > 0.0:
                return float(xg_f) / float(shots)
            return None
        if key == "xg_conversion_gap":
            xg_f = self.stats.get("xg_for")
            if xg_f is not None:
                return float(self.goals_for) - float(xg_f)
            return None
        raw = self.stats.get(key)
        if raw is None:
            return None
        val = float(raw)
        return val if math.isfinite(val) else None


def validate_windows(windows: Sequence[int]) -> tuple[int, ...]:
    if not windows:
        raise ValueError("windows nao pode ser vazio.")
    out: list[int] = []
    for w in windows:
        if isinstance(w, bool) or not isinstance(w, int) or w < 1:
            raise ValueError(f"Tamanho de janela invalido: {w!r}. Esperado inteiro >= 1.")
        if w not in out:
            out.append(w)
    return tuple(sorted(out))


def filter_prior_team_observations(
    team_observations: Sequence[TeamMatchObservation],
    *,
    cutoff_utc: datetime,
    exclude_match_id: str | None = None,
) -> list[TeamMatchObservation]:
    """Filtra observacoes estritamente disponiveis em `cutoff_utc` (ordem cronologica real)."""
    cut = ensure_utc(cutoff_utc, field_name="cutoff_utc")
    prior = [
        obs
        for obs in team_observations
        if obs.available_at <= cut and (exclude_match_id is None or obs.match_id != exclude_match_id)
    ]
    prior.sort(key=lambda o: (o.kickoff_utc, o.match_id))
    return prior


def _nanmean_or_nan(values: Sequence[float | None]) -> float:
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not valid:
        return float("nan")
    return float(np.mean(valid))


def compute_team_rolling_features(
    team_observations: Sequence[TeamMatchObservation],
    *,
    target_match_id: str,
    target_kickoff_utc: datetime,
    cutoff_utc: datetime,
    windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
) -> dict[str, float]:
    """Calcula features moveis defasadas, descanso e agregados de elenco para um time em `cutoff_utc`.

    Em sua primeira partida (0 jogos disponiveis <= cutoff), todas as medias moveis,
    descanso e agregados de elenco retornam `NaN` com `n_prior_matches = 0.0`.
    """
    win_tuple = validate_windows(windows)
    ko = ensure_utc(target_kickoff_utc, field_name="target_kickoff_utc")
    cut = ensure_utc(cutoff_utc, field_name="cutoff_utc")

    prior = filter_prior_team_observations(
        team_observations, cutoff_utc=cut, exclude_match_id=target_match_id
    )
    n_prior = len(prior)

    feats: dict[str, float] = {
        "n_prior_matches": float(n_prior),
        "has_prior_history": 1.0 if n_prior > 0 else 0.0,
    }

    if n_prior > 0:
        n_assumed = sum(1 for o in prior if o.availability_mode == "assumed")
        feats["assumed_availability_ratio"] = n_assumed / n_prior
        last_ko = prior[-1].kickoff_utc
        feats["rest_days"] = (ko - last_ko).total_seconds() / 86400.0
        seven_days_ago = cut - timedelta(days=7)
        feats["matches_last_7d"] = float(
            sum(1 for o in prior if o.kickoff_utc >= seven_days_ago)
        )
    else:
        feats["assumed_availability_ratio"] = float("nan")
        feats["rest_days"] = float("nan")
        feats["matches_last_7d"] = 0.0

    # Janelas moveis estritamente defasadas (shift(1) + available_at <= cutoff)
    for w in win_tuple:
        slice_obs = prior[-w:] if n_prior > 0 else []
        for key in ROLLING_STAT_KEYS:
            vals = [o.stat_value(key) for o in slice_obs]
            feats[f"w{w}_{key}"] = _nanmean_or_nan(vals)

    # Indicador de cobertura historica de xG realizado
    has_xg = any(o.stat_value("xg_for") is not None for o in prior)
    feats["has_xg_history"] = 1.0 if has_xg else 0.0

    # Agregados defasados de elenco/jogadores (sem usar escalacao oficial pos-cutoff!)
    recent_5 = prior[-5:] if n_prior > 0 else []
    recent_10 = prior[-10:] if n_prior > 0 else []

    minutes_vals = [
        float(m)
        for o in recent_5
        for m in o.player_minutes.values()
        if math.isfinite(float(m))
    ]
    feats["squad_avg_player_minutes_w5"] = (
        float(np.mean(minutes_vals)) if minutes_vals else float("nan")
    )

    goals_by_player: dict[str, float] = defaultdict(float)
    assists_total = 0.0
    has_player_goal_data = False
    has_player_assist_data = False
    for o in recent_10:
        if o.player_goals:
            has_player_goal_data = True
            for pid, g in o.player_goals.items():
                goals_by_player[pid] += float(g)
        if o.player_assists:
            has_player_assist_data = True
            assists_total += sum(float(a) for a in o.player_assists.values())

    total_p_goals = sum(goals_by_player.values())
    if has_player_goal_data and total_p_goals > 0.0:
        feats["squad_goal_concentration_w10"] = max(goals_by_player.values()) / total_p_goals
    else:
        feats["squad_goal_concentration_w10"] = float("nan")

    feats["squad_assists_per_match_w10"] = (
        assists_total / len(recent_10) if (has_player_assist_data and recent_10) else float("nan")
    )

    # Mudancas de titulares entre os dois jogos ANTERIORES mais recentes (nunca o jogo atual!)
    if n_prior >= 2 and prior[-1].starter_player_ids and prior[-2].starter_player_ids:
        s_last = set(prior[-1].starter_player_ids)
        s_prev = set(prior[-2].starter_player_ids)
        feats["lineup_changes_prev_match"] = float(len(s_last - s_prev))
    else:
        feats["lineup_changes_prev_match"] = float("nan")

    return feats


@dataclass(frozen=True, slots=True)
class TeamStandingsSnapshot:
    """Posicao e pressao de tabela reconstruidas estritamente ate `cutoff_utc`."""

    games_played: int
    points: int
    wins: int
    goal_diff: int
    goals_for: int
    rank: float  # NaN se nenhum jogo na temporada ate cutoff
    points_to_leader: float
    points_to_g4: float
    points_above_z4: float


def compute_point_in_time_standings_pressure(
    history_matches: Sequence[EloMatchInput],
    target_matches: Sequence[EloMatchInput],
    *,
    availability_policy: AvailabilityPolicy | None = None,
    g4_rank: int = 4,
    z4_rank_from_bottom: int = 4,
) -> dict[str, tuple[TeamStandingsSnapshot, TeamStandingsSnapshot]]:
    """Reconstroi classificacao por temporada ate `cutoff_utc` para cada partida alvo.

    Retorna `{match_id: (home_snapshot, away_snapshot)}` usando apenas partidas da mesma
    temporada com `status == FINALIZADO`, placar completo e `available_at <= cutoff_utc`.
    """
    policy = availability_policy or AvailabilityPolicy()

    by_season_hist: dict[int, list[tuple[datetime, EloMatchInput]]] = defaultdict(list)
    for m in history_matches:
        if m.status is not MatchStatus.FINALIZADO:
            continue
        if m.placar_m is None or m.placar_v is None:
            continue
        avail_at, _ = policy.resolve_match_available_at(
            m.kickoff_utc, observed_at=m.observed_at
        )
        by_season_hist[m.season].append((avail_at, m))

    for season_list in by_season_hist.values():
        season_list.sort(key=lambda item: (item[0], item[1].kickoff_utc, item[1].match_id))

    targets_by_season: dict[int, list[tuple[datetime, EloMatchInput]]] = defaultdict(list)
    for t in target_matches:
        targets_by_season[t.season].append((policy.cutoff_for(t.kickoff_utc), t))

    results: dict[str, tuple[TeamStandingsSnapshot, TeamStandingsSnapshot]] = {}

    for season, season_targets in targets_by_season.items():
        season_targets.sort(key=lambda item: (item[0], item[1].kickoff_utc, item[1].match_id))
        season_hist = by_season_hist.get(season, [])

        # Estado incremental da tabela na temporada
        table: dict[str, list[int]] = {}  # team_id -> [points, wins, gd, gf, gp]
        hist_idx = 0

        def _ensure_team(tid: str) -> list[int]:
            if tid not in table:
                table[tid] = [0, 0, 0, 0, 0]
            return table[tid]

        def _apply(m: EloMatchInput) -> None:
            assert m.placar_m is not None and m.placar_v is not None
            h = _ensure_team(m.mandante_id)
            a = _ensure_team(m.visitante_id)
            h[4] += 1
            a[4] += 1
            h[3] += m.placar_m
            a[3] += m.placar_v
            h[2] += m.placar_m - m.placar_v
            a[2] += m.placar_v - m.placar_m
            if m.placar_m > m.placar_v:
                h[0] += 3
                h[1] += 1
            elif m.placar_m == m.placar_v:
                h[0] += 1
                a[0] += 1
            else:
                a[0] += 3
                a[1] += 1

        for cutoff_utc, target in season_targets:
            while hist_idx < len(season_hist) and season_hist[hist_idx][0] <= cutoff_utc:
                _, hm = season_hist[hist_idx]
                if hm.match_id != target.match_id:
                    _apply(hm)
                hist_idx += 1

            # Garante presenca dos times do alvo na ordenacao se tabela ja tem partidas
            active_teams = sorted(
                table.items(),
                key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][2], -kv[1][3], kv[0]),
            )
            rank_map = {tid: idx + 1 for idx, (tid, _) in enumerate(active_teams)}
            if active_teams:
                leader_pts = active_teams[0][1][0]
                g4_idx = min(g4_rank - 1, len(active_teams) - 1)
                g4_pts = active_teams[g4_idx][1][0]
                z4_idx = max(0, len(active_teams) - z4_rank_from_bottom)
                z4_pts = active_teams[z4_idx][1][0]
            else:
                leader_pts = 0
                g4_pts = 0
                z4_pts = 0

            def _snapshot(tid: str) -> TeamStandingsSnapshot:
                if tid not in table or table[tid][4] == 0:
                    return TeamStandingsSnapshot(
                        games_played=0,
                        points=0,
                        wins=0,
                        goal_diff=0,
                        goals_for=0,
                        rank=float("nan"),
                        points_to_leader=float("nan"),
                        points_to_g4=float("nan"),
                        points_above_z4=float("nan"),
                    )
                pts, wins, gd, gf, gp = table[tid]
                return TeamStandingsSnapshot(
                    games_played=gp,
                    points=pts,
                    wins=wins,
                    goal_diff=gd,
                    goals_for=gf,
                    rank=float(rank_map[tid]),
                    points_to_leader=float(leader_pts - pts),
                    points_to_g4=float(g4_pts - pts),
                    points_above_z4=float(pts - z4_pts),
                )

            results[target.match_id] = (
                _snapshot(target.mandante_id),
                _snapshot(target.visitante_id),
            )

    return results


__all__ = [
    "DEFAULT_ROLLING_WINDOWS",
    "ROLLING_STAT_KEYS",
    "TeamMatchObservation",
    "TeamStandingsSnapshot",
    "compute_point_in_time_standings_pressure",
    "compute_team_rolling_features",
    "filter_prior_team_observations",
    "validate_windows",
]
