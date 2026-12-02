"""Construcao da representacao tabular (1 linha/partida) e pre-processador ajustado no treino (R10).

Regras de disponibilidade aplicadas:
- `TargetMatchSpec` nao recebe placar/resultado, garantindo interface identica para
  snapshots historicos e partidas futuras sem rotulo.
- Escalacao oficial so entra se `observed_at` verificavel for `<= cutoff_utc`; sem isso,
  e excluida e `official_lineup_available_{home,away} = 0.0`.
- Odds de fechamento (`OddsType.CLOSING`) NUNCA entram como feature. Odds de abertura
  (`OddsType.OPENING`) so entram se `observed_at` verificavel for `<= cutoff_utc`; sem isso,
  ficam fora com `opening_odds_available = 0.0`.
- `TabularFeaturePreprocessor` ajusta imputacao (mediana) e padronizacao opcional
  estritamente no conjunto de treino, preservando indicadores de ausencia e serializacao JSON.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from cbp.domain import MatchVenueMode, OddsType
from cbp.eval.metrics import implied_probabilities_from_odds
from cbp.features.elo import (
    AvailabilityPolicy,
    EloConfig,
    EloMatchInput,
    compute_pre_match_elo,
    ensure_utc,
)
from cbp.features.rolling import (
    DEFAULT_ROLLING_WINDOWS,
    TeamMatchObservation,
    compute_point_in_time_standings_pressure,
    compute_team_rolling_features,
    validate_windows,
)


@dataclass(frozen=True, slots=True)
class TargetMatchSpec:
    """Especificacao de partida-alvo (historica ou futura) sem qualquer campo pos-jogo."""

    match_id: str
    season: int
    kickoff_utc: datetime
    mandante_id: str
    visitante_id: str
    rodada: int | None = None
    mando: MatchVenueMode = MatchVenueMode.MANDANTE_NORMAL

    def __post_init__(self) -> None:
        object.__setattr__(self, "kickoff_utc", ensure_utc(self.kickoff_utc, field_name="kickoff_utc"))


@dataclass(frozen=True, slots=True)
class OfficialLineupSnapshot:
    """Snapshot de escalacao oficial com timestamp de observacao verificavel (ou None)."""

    match_id: str
    team_id: str
    observed_at: datetime | None
    n_starters: int | None = None
    formation: str | None = None

    def __post_init__(self) -> None:
        if self.observed_at is not None:
            object.__setattr__(
                self, "observed_at", ensure_utc(self.observed_at, field_name="observed_at")
            )


@dataclass(frozen=True, slots=True)
class MarketOddsSnapshot:
    """Snapshot de odds de mercado com tipo (abertura/fechamento) e `observed_at`."""

    match_id: str
    tipo: OddsType
    home: float
    draw: float
    away: float
    observed_at: datetime | None

    def __post_init__(self) -> None:
        if self.observed_at is not None:
            object.__setattr__(
                self, "observed_at", ensure_utc(self.observed_at, field_name="observed_at")
            )


def _select_verified_opening_odds(
    odds_list: Sequence[MarketOddsSnapshot],
    *,
    cutoff_utc: datetime,
) -> tuple[float, float, float, float]:
    """Retorna `(available_flag, prob_h, prob_d, prob_a)` apenas para OPENING com `observed_at <= cutoff`.

    Odds `CLOSING` sao sempre rejeitadas; odds sem `observed_at` ou com `observed_at > cutoff`
    sao omitidas com `available_flag = 0.0` e probabilidades `NaN`.
    """
    eligible = [
        o
        for o in odds_list
        if o.tipo is OddsType.OPENING
        and o.observed_at is not None
        and o.observed_at <= cutoff_utc
    ]
    if not eligible:
        return 0.0, float("nan"), float("nan"), float("nan")

    # Seleciona o snapshot mais recente disponivel antes ou no cutoff
    eligible.sort(key=lambda o: o.observed_at or cutoff_utc)
    chosen = eligible[-1]
    implied = implied_probabilities_from_odds(chosen.home, chosen.draw, chosen.away)
    return 1.0, implied.probs[0], implied.probs[1], implied.probs[2]


def _select_verified_lineup(
    lineup_list: Sequence[OfficialLineupSnapshot],
    *,
    cutoff_utc: datetime,
) -> tuple[float, float]:
    """Retorna `(official_lineup_available, n_starters)` apenas se `observed_at <= cutoff`."""
    eligible = [
        lu
        for lu in lineup_list
        if lu.observed_at is not None and lu.observed_at <= cutoff_utc
    ]
    if not eligible:
        return 0.0, float("nan")
    eligible.sort(key=lambda lu: lu.observed_at or cutoff_utc)
    chosen = eligible[-1]
    n_st = float(chosen.n_starters) if chosen.n_starters is not None else float("nan")
    return 1.0, n_st


def build_tabular_features(
    target_matches: Sequence[TargetMatchSpec],
    *,
    history_matches: Sequence[EloMatchInput],
    observations: Sequence[TeamMatchObservation],
    lineups: Sequence[OfficialLineupSnapshot] = (),
    odds: Sequence[MarketOddsSnapshot] = (),
    windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    availability_policy: AvailabilityPolicy | None = None,
    elo_config: EloConfig | None = None,
) -> pd.DataFrame:
    """Constroi matriz tabular (1 linha por partida) estritamente disponivel em `cutoff_utc`.

    Funciona identicamente para partidas historicas e futuras sem placar/resultado.
    """
    policy = availability_policy or AvailabilityPolicy()
    win_tuple = validate_windows(windows)

    if not target_matches:
        return pd.DataFrame(index=pd.Index([], name="match_id"), dtype=np.float64)

    ordered_targets = sorted(target_matches, key=lambda t: (t.kickoff_utc, t.match_id))
    elo_targets = [
        EloMatchInput(
            match_id=t.match_id,
            season=t.season,
            kickoff_utc=t.kickoff_utc,
            mandante_id=t.mandante_id,
            visitante_id=t.visitante_id,
        )
        for t in ordered_targets
    ]

    elo_map = compute_pre_match_elo(
        history_matches,
        elo_targets,
        config=elo_config,
        availability_policy=policy,
    )
    standings_map = compute_point_in_time_standings_pressure(
        history_matches,
        elo_targets,
        availability_policy=policy,
    )

    obs_by_team: dict[str, list[TeamMatchObservation]] = defaultdict(list)
    for obs in observations:
        obs_by_team[obs.team_id].append(obs)

    lineups_by_match_team: dict[tuple[str, str], list[OfficialLineupSnapshot]] = defaultdict(list)
    for lu in lineups:
        lineups_by_match_team[(lu.match_id, lu.team_id)].append(lu)

    odds_by_match: dict[str, list[MarketOddsSnapshot]] = defaultdict(list)
    for o in odds:
        odds_by_match[o.match_id].append(o)

    rows: list[dict[str, float]] = []
    index: list[str] = []

    for target in ordered_targets:
        cutoff = policy.cutoff_for(target.kickoff_utc)
        elo = elo_map[target.match_id]
        st_home, st_away = standings_map[target.match_id]

        home_roll = compute_team_rolling_features(
            obs_by_team.get(target.mandante_id, ()),
            target_match_id=target.match_id,
            target_kickoff_utc=target.kickoff_utc,
            cutoff_utc=cutoff,
            windows=win_tuple,
        )
        away_roll = compute_team_rolling_features(
            obs_by_team.get(target.visitante_id, ()),
            target_match_id=target.match_id,
            target_kickoff_utc=target.kickoff_utc,
            cutoff_utc=cutoff,
            windows=win_tuple,
        )

        lu_avail_h, lu_starters_h = _select_verified_lineup(
            lineups_by_match_team.get((target.match_id, target.mandante_id), ()),
            cutoff_utc=cutoff,
        )
        lu_avail_a, lu_starters_a = _select_verified_lineup(
            lineups_by_match_team.get((target.match_id, target.visitante_id), ()),
            cutoff_utc=cutoff,
        )

        odds_avail, odds_p_h, odds_p_d, odds_p_a = _select_verified_opening_odds(
            odds_by_match.get(target.match_id, ()),
            cutoff_utc=cutoff,
        )

        row: dict[str, float] = {
            # Contexto pre-jogo
            "is_neutral_venue": 1.0 if target.mando is MatchVenueMode.NEUTRO else 0.0,
            "is_inverted_venue": 1.0 if target.mando is MatchVenueMode.INVERTIDO else 0.0,
            "rodada": float(target.rodada) if target.rodada is not None else float("nan"),
            # Elo pre-jogo
            "home_elo": elo.home_elo,
            "away_elo": elo.away_elo,
            "elo_diff": elo.elo_diff,
            "elo_home_expected_score": elo.home_expected_score,
            "home_elo_games_played": float(elo.home_games_played),
            "away_elo_games_played": float(elo.away_games_played),
            # Classificacao e pressao da tabela ate cutoff
            "home_table_games": float(st_home.games_played),
            "away_table_games": float(st_away.games_played),
            "home_table_points": float(st_home.points),
            "away_table_points": float(st_away.points),
            "table_points_diff": float(st_home.points - st_away.points),
            "home_table_gd": float(st_home.goal_diff),
            "away_table_gd": float(st_away.goal_diff),
            "home_table_rank": st_home.rank,
            "away_table_rank": st_away.rank,
            "home_points_to_leader": st_home.points_to_leader,
            "away_points_to_leader": st_away.points_to_leader,
            "home_points_to_g4": st_home.points_to_g4,
            "away_points_to_g4": st_away.points_to_g4,
            "home_points_above_z4": st_home.points_above_z4,
            "away_points_above_z4": st_away.points_above_z4,
            # Escalacao oficial verificada <= cutoff (nunca tardia)
            "official_lineup_available_home": lu_avail_h,
            "official_lineup_starters_home": lu_starters_h,
            "official_lineup_available_away": lu_avail_a,
            "official_lineup_starters_away": lu_starters_a,
            # Odds de abertura verificadas <= cutoff (fechamento nunca entra)
            "opening_odds_available": odds_avail,
            "opening_prob_h": odds_p_h,
            "opening_prob_d": odds_p_d,
            "opening_prob_a": odds_p_a,
        }

        for k, v in home_roll.items():
            row[f"home_{k}"] = v
        for k, v in away_roll.items():
            row[f"away_{k}"] = v

        # Diferencas chave mandante - visitante (propaga NaN se algum lado ausente)
        row["rest_days_diff"] = home_roll["rest_days"] - away_roll["rest_days"]
        for w in win_tuple:
            for stat in ("goals_for", "goals_against", "points", "xg_for", "xg_against", "xg_diff"):
                row[f"diff_w{w}_{stat}"] = home_roll[f"w{w}_{stat}"] - away_roll[f"w{w}_{stat}"]

        rows.append(row)
        index.append(target.match_id)

    df = pd.DataFrame(rows, index=pd.Index(index, name="match_id"), dtype=np.float64)
    # Ordem deterministica de colunas
    df = df.reindex(sorted(df.columns), axis=1)
    return df


class TabularFeaturePreprocessor:
    """Imputador (mediana) e padronizador opcional ajustado estritamente no treino.

    - Nunca ajusta em validacao, teste ou partidas futuras.
    - Preserva mascaras explicitas de ausencia (`<col>__is_missing`) antes da imputacao.
    - Serializavel em JSON puro (`to_dict` / `from_dict`) para viajar junto ao modelo.
    """

    def __init__(
        self,
        *,
        standardize: bool = False,
        add_missing_indicators: bool = True,
    ) -> None:
        self.standardize = bool(standardize)
        self.add_missing_indicators = bool(add_missing_indicators)
        self._input_columns: tuple[str, ...] = ()
        self._medians: dict[str, float] = {}
        self._means: dict[str, float] = {}
        self._stds: dict[str, float] = {}
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def input_columns(self) -> tuple[str, ...]:
        return self._input_columns

    def fit(self, X_train: pd.DataFrame) -> TabularFeaturePreprocessor:
        if len(X_train) == 0:
            raise ValueError("X_train nao pode ser vazio para ajustar TabularFeaturePreprocessor.")
        cols = tuple(str(c) for c in X_train.columns)
        medians: dict[str, float] = {}
        means: dict[str, float] = {}
        stds: dict[str, float] = {}

        for col in cols:
            arr = X_train[col].to_numpy(dtype=np.float64, copy=False)
            valid = arr[np.isfinite(arr)]
            med = float(np.median(valid)) if valid.size > 0 else 0.0
            medians[col] = med

            imputed = np.where(np.isfinite(arr), arr, med)
            mean = float(np.mean(imputed))
            std = float(np.std(imputed))
            if not math.isfinite(std) or std < 1e-12:
                std = 1.0
            means[col] = mean
            stds[col] = std

        self._input_columns = cols
        self._medians = medians
        self._means = means
        self._stds = stds
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("TabularFeaturePreprocessor precisa ser ajustado com fit() antes.")
        missing_cols = [c for c in self._input_columns if c not in X.columns]
        if missing_cols:
            raise ValueError(f"Colunas ausentes em X na transformacao tabular: {missing_cols}.")

        out_cols: dict[str, np.ndarray] = {}
        for col in self._input_columns:
            arr = X[col].to_numpy(dtype=np.float64, copy=False)
            is_missing = (~np.isfinite(arr)).astype(np.float64)
            imputed = np.where(np.isfinite(arr), arr, self._medians[col])
            if self.standardize:
                imputed = (imputed - self._means[col]) / self._stds[col]
            out_cols[col] = imputed
            if self.add_missing_indicators:
                out_cols[f"{col}__is_missing"] = is_missing

        return pd.DataFrame(out_cols, index=X.index, dtype=np.float64)

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)

    def to_dict(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("TabularFeaturePreprocessor nao ajustado.")
        return {
            "standardize": self.standardize,
            "add_missing_indicators": self.add_missing_indicators,
            "input_columns": list(self._input_columns),
            "medians": dict(self._medians),
            "means": dict(self._means),
            "stds": dict(self._stds),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TabularFeaturePreprocessor:
        prep = cls(
            standardize=bool(payload["standardize"]),
            add_missing_indicators=bool(payload["add_missing_indicators"]),
        )
        prep._input_columns = tuple(payload["input_columns"])
        prep._medians = {k: float(v) for k, v in payload["medians"].items()}
        prep._means = {k: float(v) for k, v in payload["means"].items()}
        prep._stds = {k: float(v) for k, v in payload["stds"].items()}
        prep._fitted = True
        return prep


__all__ = [
    "MarketOddsSnapshot",
    "OfficialLineupSnapshot",
    "TabularFeaturePreprocessor",
    "TargetMatchSpec",
    "build_tabular_features",
]
