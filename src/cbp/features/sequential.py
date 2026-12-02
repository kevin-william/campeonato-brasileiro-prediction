"""Construcao da representacao sequencial `(n_matches, k, n_features)` para LSTM (R10).

Alinhamento explicito e documentado:
- Para cada partida alvo `i` em `cutoff_utc = kickoff_utc - cutoff_hours`:
  - Selecionamos ate `k` partidas anteriores do mandante (`available_at <= cutoff_utc`) em
    ordem cronologica crescente (mais antiga no indice `0`, mais recente no indice `L_h - 1`).
  - Selecionamos ate `k` partidas anteriores do visitante (`available_at <= cutoff_utc`) em
    ordem cronologica crescente (`0 .. L_a - 1`).
  - As duas sequencias sao concatenadas por passo temporal no eixo de features:
    `[home_step_features || away_step_features]`, gerando tensor de formato
    `(n_matches, k, 2 * len(SEQUENCE_STEP_FEATURES))`.
- Padding a direita (padrao PyTorch para `pack_padded_sequence` / selecao por comprimento):
  - Posicoes `t >= L_h` no bloco mandante e `t >= L_a` no bloco visitante sao marcadas como
    invalidas em `home_valid_mask[i, t] = False` / `away_valid_mask[i, t] = False`.
  - `padding_mask[i, t] = True` quando ambos os lados estao em padding no passo `t`.
- `SequentialFeatureScaler`:
  - Ajusta mediana/media/desvio EXCLUSIVAMENTE sobre posicoes validas (nao-padding e nao-NaN)
    do conjunto de treino. Posicoes de padding NUNCA entram no `fit()` e permanecem `0.0`
    apos `transform()`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cbp.features.elo import AvailabilityPolicy
from cbp.features.rolling import TeamMatchObservation, filter_prior_team_observations
from cbp.features.tabular import TargetMatchSpec

SEQUENCE_STEP_FEATURES: tuple[str, ...] = (
    "is_home",
    "goals_for",
    "goals_against",
    "points",
    "shots_total",
    "shots_on_target",
    "shots_blocked",
    "xg_for",
    "xg_against",
    "xg_diff",
    "possession_pct",
    "corners_for",
    "corners_against",
    "saves",
    "tackles",
    "interceptions",
    "yellow_cards",
    "red_cards",
    "pass_accuracy_pct",
)


def sequence_feature_names() -> tuple[str, ...]:
    """Retorna os nomes canonicos das features concatenadas `[home_* || away_*]` por passo."""
    return tuple(f"home_{k}" for k in SEQUENCE_STEP_FEATURES) + tuple(
        f"away_{k}" for k in SEQUENCE_STEP_FEATURES
    )


@dataclass(frozen=True, slots=True)
class SequentialDataset:
    """Tensor sequencial alinhado com mascaras explicitas de padding e ausencia."""

    match_ids: tuple[str, ...]
    values: np.ndarray  # (n_matches, k, 2 * n_step_features), float64
    home_valid_mask: np.ndarray  # (n_matches, k), bool (True = passo valido)
    away_valid_mask: np.ndarray  # (n_matches, k), bool (True = passo valido)
    padding_mask: np.ndarray  # (n_matches, k), bool (True = ambos em padding)
    missing_mask: np.ndarray  # (n_matches, k, 2 * n_step_features), bool (True = NaN em passo valido)
    home_lengths: np.ndarray  # (n_matches,), int64 em [0, k]
    away_lengths: np.ndarray  # (n_matches,), int64 em [0, k]
    feature_names: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]), int(self.values.shape[2]))


def _extract_step_vector(obs: TeamMatchObservation) -> np.ndarray:
    vec = np.empty(len(SEQUENCE_STEP_FEATURES), dtype=np.float64)
    for idx, key in enumerate(SEQUENCE_STEP_FEATURES):
        if key == "is_home":
            vec[idx] = 1.0 if obs.is_home else 0.0
        else:
            val = obs.stat_value(key)
            vec[idx] = float(val) if val is not None else float("nan")
    return vec


def build_sequential_features(
    target_matches: Sequence[TargetMatchSpec],
    *,
    observations: Sequence[TeamMatchObservation],
    sequence_length: int = 10,
    availability_policy: AvailabilityPolicy | None = None,
) -> SequentialDataset:
    """Constroi tensor `(n_matches, k, 2 * F)` com mascaras de padding e ausencia."""
    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 1:
        raise ValueError("sequence_length deve ser inteiro >= 1.")

    policy = availability_policy or AvailabilityPolicy()
    ordered_targets = sorted(target_matches, key=lambda t: (t.kickoff_utc, t.match_id))

    obs_by_team: dict[str, list[TeamMatchObservation]] = defaultdict(list)
    for obs in observations:
        obs_by_team[obs.team_id].append(obs)

    n_matches = len(ordered_targets)
    n_step = len(SEQUENCE_STEP_FEATURES)
    n_feat = 2 * n_step

    values = np.full((n_matches, sequence_length, n_feat), np.nan, dtype=np.float64)
    home_valid = np.zeros((n_matches, sequence_length), dtype=bool)
    away_valid = np.zeros((n_matches, sequence_length), dtype=bool)
    missing_mask = np.zeros((n_matches, sequence_length, n_feat), dtype=bool)
    home_lengths = np.zeros(n_matches, dtype=np.int64)
    away_lengths = np.zeros(n_matches, dtype=np.int64)

    for i, target in enumerate(ordered_targets):
        cutoff = policy.cutoff_for(target.kickoff_utc)

        prior_home = filter_prior_team_observations(
            obs_by_team.get(target.mandante_id, ()),
            cutoff_utc=cutoff,
            exclude_match_id=target.match_id,
        )[-sequence_length:]

        prior_away = filter_prior_team_observations(
            obs_by_team.get(target.visitante_id, ()),
            cutoff_utc=cutoff,
            exclude_match_id=target.match_id,
        )[-sequence_length:]

        home_lengths[i] = len(prior_home)
        away_lengths[i] = len(prior_away)

        for t_idx, obs in enumerate(prior_home):
            vec = _extract_step_vector(obs)
            values[i, t_idx, :n_step] = vec
            home_valid[i, t_idx] = True
            missing_mask[i, t_idx, :n_step] = ~np.isfinite(vec)

        for t_idx, obs in enumerate(prior_away):
            vec = _extract_step_vector(obs)
            values[i, t_idx, n_step:] = vec
            away_valid[i, t_idx] = True
            missing_mask[i, t_idx, n_step:] = ~np.isfinite(vec)

    padding_mask = ~(home_valid | away_valid)

    return SequentialDataset(
        match_ids=tuple(t.match_id for t in ordered_targets),
        values=values,
        home_valid_mask=home_valid,
        away_valid_mask=away_valid,
        padding_mask=padding_mask,
        missing_mask=missing_mask,
        home_lengths=home_lengths,
        away_lengths=away_lengths,
        feature_names=sequence_feature_names(),
    )


class SequentialFeatureScaler:
    """Imputador e padronizador sequencial que IGNORA estritamente posicoes de padding no `fit()`.

    - Ajusta mediana, media e desvio apenas sobre posicoes validas (`home_valid_mask` para
      metade mandante e `away_valid_mask` para metade visitante) do conjunto de treino.
    - Na transformacao, posicoes de padding sao forcadas para `0.0` exato, preservando as
      mascaras originais.
    """

    def __init__(self, *, standardize: bool = True) -> None:
        self.standardize = bool(standardize)
        self._feature_names: tuple[str, ...] = ()
        self._medians: np.ndarray | None = None
        self._means: np.ndarray | None = None
        self._stds: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._medians is not None and self._means is not None and self._stds is not None

    def fit(self, dataset: SequentialDataset) -> SequentialFeatureScaler:
        n_matches, _, n_feat = dataset.shape
        if n_matches == 0:
            raise ValueError("SequentialDataset vazio nao pode ajustar SequentialFeatureScaler.")
        n_step = n_feat // 2

        medians = np.zeros(n_feat, dtype=np.float64)
        means = np.zeros(n_feat, dtype=np.float64)
        stds = np.ones(n_feat, dtype=np.float64)

        for f_idx in range(n_feat):
            side_mask = dataset.home_valid_mask if f_idx < n_step else dataset.away_valid_mask
            col_vals = dataset.values[:, :, f_idx][side_mask]
            finite_vals = col_vals[np.isfinite(col_vals)]
            med = float(np.median(finite_vals)) if finite_vals.size > 0 else 0.0
            medians[f_idx] = med

            if col_vals.size > 0:
                imputed = np.where(np.isfinite(col_vals), col_vals, med)
                mean = float(np.mean(imputed))
                std = float(np.std(imputed))
                if not math.isfinite(std) or std < 1e-12:
                    std = 1.0
                means[f_idx] = mean
                stds[f_idx] = std
            else:
                means[f_idx] = 0.0
                stds[f_idx] = 1.0

        self._feature_names = dataset.feature_names
        self._medians = medians
        self._means = means
        self._stds = stds
        return self

    def transform(self, dataset: SequentialDataset) -> SequentialDataset:
        if not self.is_fitted:
            raise RuntimeError("SequentialFeatureScaler precisa ser ajustado com fit() antes.")
        assert self._medians is not None and self._means is not None and self._stds is not None
        if dataset.feature_names != self._feature_names:
            raise ValueError("feature_names do dataset divergente do SequentialFeatureScaler ajustado.")

        n_matches, seq_len, n_feat = dataset.shape
        n_step = n_feat // 2
        out = np.zeros((n_matches, seq_len, n_feat), dtype=np.float64)

        for f_idx in range(n_feat):
            side_mask = dataset.home_valid_mask if f_idx < n_step else dataset.away_valid_mask
            if not np.any(side_mask):
                continue
            raw = dataset.values[:, :, f_idx][side_mask]
            imputed = np.where(np.isfinite(raw), raw, self._medians[f_idx])
            if self.standardize:
                imputed = (imputed - self._means[f_idx]) / self._stds[f_idx]
            out[:, :, f_idx][side_mask] = imputed

        # Posicoes de padding permanecem estritamente 0.0
        return SequentialDataset(
            match_ids=dataset.match_ids,
            values=out,
            home_valid_mask=dataset.home_valid_mask.copy(),
            away_valid_mask=dataset.away_valid_mask.copy(),
            padding_mask=dataset.padding_mask.copy(),
            missing_mask=dataset.missing_mask.copy(),
            home_lengths=dataset.home_lengths.copy(),
            away_lengths=dataset.away_lengths.copy(),
            feature_names=dataset.feature_names,
        )

    def fit_transform(self, dataset: SequentialDataset) -> SequentialDataset:
        return self.fit(dataset).transform(dataset)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("SequentialFeatureScaler nao ajustado.")
        assert self._medians is not None and self._means is not None and self._stds is not None
        return {
            "standardize": self.standardize,
            "feature_names": list(self._feature_names),
            "medians": [float(v) for v in self._medians],
            "means": [float(v) for v in self._means],
            "stds": [float(v) for v in self._stds],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SequentialFeatureScaler:
        scaler = cls(standardize=bool(payload["standardize"]))
        scaler._feature_names = tuple(payload["feature_names"])
        scaler._medians = np.asarray(payload["medians"], dtype=np.float64)
        scaler._means = np.asarray(payload["means"], dtype=np.float64)
        scaler._stds = np.asarray(payload["stds"], dtype=np.float64)
        return scaler


__all__ = [
    "SEQUENCE_STEP_FEATURES",
    "SequentialDataset",
    "SequentialFeatureScaler",
    "build_sequential_features",
    "sequence_feature_names",
]
