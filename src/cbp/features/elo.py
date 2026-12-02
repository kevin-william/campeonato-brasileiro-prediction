"""Regras de disponibilidade temporal (T-24h, §14) e rating Elo pre-jogo incremental (R10).

Politica temporal obrigatoria:
- Cutoff padrao de previsao: `cutoff_utc = kickoff_utc - 24h` (sempre timezone-aware UTC).
- Partidas sao ordenadas estritamente por horario real (`kickoff_utc`, desempate `match_id`),
  nunca por numero da rodada (`rodada`), evitando vazamento em jogos adiados/remarcados.
- `available_at` explicito (§14):
  - Quando existe timestamp verificavel de publicacao/observacao (`observed_at`), usa-se
    `availability_mode = "verified"` com `available_at = observed_at`.
  - Quando o historico nao traz timestamp de publicacao do resultado/boxscore, aplica-se a
    hipotese conservadora declarada `available_at = kickoff_utc + max_match_duration + margin`
    (padrao `3h + 24h = 27h`) com `availability_mode = "assumed"` e margem configuravel para
    analise de sensibilidade. `fetched_at` NUNCA prova disponibilidade passada.
- Jogos simultaneos tem `available_at > kickoff_utc > cutoff_utc`, logo NUNCA se contaminam.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from cbp.domain import MatchStatus

AvailabilityMode = Literal["verified", "assumed"]

DEFAULT_CUTOFF_HOURS: int = 24
DEFAULT_MAX_MATCH_DURATION_HOURS: int = 3
DEFAULT_ASSUMED_POST_MATCH_MARGIN_HOURS: int = 24


def ensure_utc(dt: datetime, *, field_name: str = "datetime") -> datetime:
    """Valida e normaliza datetime timezone-aware para UTC."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Campo '{field_name}' deve ser datetime timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class AvailabilityPolicy:
    """Politica explicita de cutoff e disponibilidade de dados historicos (§14, R10)."""

    cutoff_hours: int = DEFAULT_CUTOFF_HOURS
    max_match_duration_hours: int = DEFAULT_MAX_MATCH_DURATION_HOURS
    assumed_post_match_margin_hours: int = DEFAULT_ASSUMED_POST_MATCH_MARGIN_HOURS

    def __post_init__(self) -> None:
        if self.cutoff_hours < 0:
            raise ValueError("cutoff_hours deve ser >= 0.")
        if self.max_match_duration_hours < 1:
            raise ValueError("max_match_duration_hours deve ser >= 1.")
        if self.assumed_post_match_margin_hours < 0:
            raise ValueError("assumed_post_match_margin_hours deve ser >= 0.")

    def cutoff_for(self, kickoff_utc: datetime) -> datetime:
        """Retorna cutoff UTC padrao (`kickoff_utc - cutoff_hours`)."""
        ko = ensure_utc(kickoff_utc, field_name="kickoff_utc")
        return ko - timedelta(hours=self.cutoff_hours)

    def resolve_match_available_at(
        self,
        kickoff_utc: datetime,
        *,
        observed_at: datetime | None = None,
    ) -> tuple[datetime, AvailabilityMode]:
        """Resolve `(available_at, availability_mode)` para resultado/boxscore de partida.

        `fetched_at` NUNCA deve ser passado como `observed_at`.
        """
        ko = ensure_utc(kickoff_utc, field_name="kickoff_utc")
        if observed_at is not None:
            obs = ensure_utc(observed_at, field_name="observed_at")
            return obs, "verified"
        assumed = ko + timedelta(
            hours=self.max_match_duration_hours + self.assumed_post_match_margin_hours
        )
        return assumed, "assumed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cutoff_hours": self.cutoff_hours,
            "max_match_duration_hours": self.max_match_duration_hours,
            "assumed_post_match_margin_hours": self.assumed_post_match_margin_hours,
        }


def compute_prediction_cutoff(
    kickoff_utc: datetime,
    *,
    cutoff_hours: int = DEFAULT_CUTOFF_HOURS,
) -> datetime:
    """Atalho para calcular `kickoff_utc - cutoff_hours` em UTC."""
    return AvailabilityPolicy(cutoff_hours=cutoff_hours).cutoff_for(kickoff_utc)


@dataclass(frozen=True, slots=True)
class EloConfig:
    """Parametros do rating Elo pre-jogo incremental."""

    initial_rating: float = 1500.0
    k_factor: float = 20.0
    home_advantage: float = 60.0
    season_regression_weight: float = 0.25
    goal_diff_multiplier: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_rating):
            raise ValueError("initial_rating deve ser finito.")
        if not math.isfinite(self.k_factor) or self.k_factor <= 0.0:
            raise ValueError("k_factor deve ser > 0.")
        if not math.isfinite(self.home_advantage):
            raise ValueError("home_advantage deve ser finito.")
        if not (0.0 <= self.season_regression_weight <= 1.0):
            raise ValueError("season_regression_weight deve estar em [0, 1].")

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_rating": self.initial_rating,
            "k_factor": self.k_factor,
            "home_advantage": self.home_advantage,
            "season_regression_weight": self.season_regression_weight,
            "goal_diff_multiplier": self.goal_diff_multiplier,
        }


@dataclass(frozen=True, slots=True)
class EloMatchInput:
    """Entrada minima de partida (historica ou futura sem placar) para calculo de Elo."""

    match_id: str
    season: int
    kickoff_utc: datetime
    mandante_id: str
    visitante_id: str
    placar_m: int | None = None
    placar_v: int | None = None
    status: MatchStatus = MatchStatus.FINALIZADO
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kickoff_utc", ensure_utc(self.kickoff_utc, field_name="kickoff_utc"))
        if self.observed_at is not None:
            object.__setattr__(
                self, "observed_at", ensure_utc(self.observed_at, field_name="observed_at")
            )


@dataclass(frozen=True, slots=True)
class PreMatchElo:
    """Estado de Elo estritamente pre-jogo disponivel em `cutoff_utc`."""

    match_id: str
    cutoff_utc: datetime
    home_elo: float
    away_elo: float
    elo_diff: float
    home_expected_score: float
    away_expected_score: float
    home_games_played: int
    away_games_played: int
    n_verified_history_used: int
    n_assumed_history_used: int


def expected_elo_score(rating_a: float, rating_b: float, *, home_advantage: float = 0.0) -> float:
    """Probabilidade esperada de pontuacao Elo para o lado A."""
    exponent = (rating_b - (rating_a + home_advantage)) / 400.0
    return 1.0 / (1.0 + 10.0 ** exponent)


def _goal_diff_factor(goal_diff: int) -> float:
    abs_gd = abs(goal_diff)
    if abs_gd <= 1:
        return 1.0
    if abs_gd == 2:
        return 1.5
    return (11.0 + abs_gd) / 8.0


def compute_pre_match_elo(
    history_matches: Sequence[EloMatchInput],
    target_matches: Sequence[EloMatchInput],
    *,
    config: EloConfig | None = None,
    availability_policy: AvailabilityPolicy | None = None,
) -> dict[str, PreMatchElo]:
    """Calcula Elo pre-jogo incremental para `target_matches` usando apenas passado disponivel.

    Garantias anti-vazamento:
    - Apenas partidas finalizadas (`status == FINALIZADO`) com placar completo e
      `available_at <= target.cutoff_utc` entram na atualizacao de Elo antes do alvo.
    - Partidas futuras sem placar (`status == AGENDADO`, `placar_m=None`) funcionam com
      exatamente a mesma API.
    - Jogos simultaneos ou adiados sao ordenados por horario real (`kickoff_utc`) e
      `available_at`, nunca por rodada.
    """
    cfg = config or EloConfig()
    policy = availability_policy or AvailabilityPolicy()

    # Prepara historico elegivel ordenado por (available_at, kickoff_utc, match_id)
    resolved_history: list[tuple[datetime, AvailabilityMode, EloMatchInput]] = []
    for m in history_matches:
        if m.status is not MatchStatus.FINALIZADO:
            continue
        if m.placar_m is None or m.placar_v is None:
            continue
        avail_at, mode = policy.resolve_match_available_at(
            m.kickoff_utc, observed_at=m.observed_at
        )
        resolved_history.append((avail_at, mode, m))
    resolved_history.sort(key=lambda item: (item[0], item[2].kickoff_utc, item[2].match_id))

    # Ordena alvos por cutoff_utc para varredura linear monotona O(H + T)
    ordered_targets = sorted(
        [(policy.cutoff_for(t.kickoff_utc), t) for t in target_matches],
        key=lambda item: (item[0], item[1].kickoff_utc, item[1].match_id),
    )

    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    games_played: dict[str, int] = {}

    def _get_rating_for_season(team_id: str, season: int) -> float:
        r = ratings.get(team_id, cfg.initial_rating)
        prev_s = last_season.get(team_id)
        if prev_s is not None and season > prev_s and cfg.season_regression_weight > 0.0:
            r = (1.0 - cfg.season_regression_weight) * r + cfg.season_regression_weight * cfg.initial_rating
        return r

    def _apply_history_match(m: EloMatchInput) -> None:
        assert m.placar_m is not None and m.placar_v is not None
        r_home = _get_rating_for_season(m.mandante_id, m.season)
        r_away = _get_rating_for_season(m.visitante_id, m.season)

        exp_home = expected_elo_score(r_home, r_away, home_advantage=cfg.home_advantage)
        if m.placar_m > m.placar_v:
            actual_home = 1.0
        elif m.placar_m == m.placar_v:
            actual_home = 0.5
        else:
            actual_home = 0.0

        mult = _goal_diff_factor(m.placar_m - m.placar_v) if cfg.goal_diff_multiplier else 1.0
        delta = cfg.k_factor * mult * (actual_home - exp_home)

        ratings[m.mandante_id] = r_home + delta
        ratings[m.visitante_id] = r_away - delta
        last_season[m.mandante_id] = m.season
        last_season[m.visitante_id] = m.season
        games_played[m.mandante_id] = games_played.get(m.mandante_id, 0) + 1
        games_played[m.visitante_id] = games_played.get(m.visitante_id, 0) + 1

    results: dict[str, PreMatchElo] = {}
    hist_idx = 0
    n_verified = 0
    n_assumed = 0

    for cutoff_utc, target in ordered_targets:
        while hist_idx < len(resolved_history) and resolved_history[hist_idx][0] <= cutoff_utc:
            avail_at, mode, hm = resolved_history[hist_idx]
            if hm.match_id != target.match_id:
                _apply_history_match(hm)
                if mode == "verified":
                    n_verified += 1
                else:
                    n_assumed += 1
            hist_idx += 1

        home_elo = _get_rating_for_season(target.mandante_id, target.season)
        away_elo = _get_rating_for_season(target.visitante_id, target.season)
        exp_home = expected_elo_score(home_elo, away_elo, home_advantage=cfg.home_advantage)

        results[target.match_id] = PreMatchElo(
            match_id=target.match_id,
            cutoff_utc=cutoff_utc,
            home_elo=home_elo,
            away_elo=away_elo,
            elo_diff=home_elo - away_elo,
            home_expected_score=exp_home,
            away_expected_score=1.0 - exp_home,
            home_games_played=games_played.get(target.mandante_id, 0),
            away_games_played=games_played.get(target.visitante_id, 0),
            n_verified_history_used=n_verified,
            n_assumed_history_used=n_assumed,
        )

    return results


__all__ = [
    "AvailabilityMode",
    "AvailabilityPolicy",
    "DEFAULT_ASSUMED_POST_MATCH_MARGIN_HOURS",
    "DEFAULT_CUTOFF_HOURS",
    "DEFAULT_MAX_MATCH_DURATION_HOURS",
    "EloConfig",
    "EloMatchInput",
    "PreMatchElo",
    "compute_pre_match_elo",
    "compute_prediction_cutoff",
    "ensure_utc",
    "expected_elo_score",
]
