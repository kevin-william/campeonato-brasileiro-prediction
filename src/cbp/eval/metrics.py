"""Metricas probabilisticas, normalizacao de odds e baselines (PLANO §6, §12 R11, Etapa 7).

Definicoes matematicas explicitas (R11):
- Ordem canonica de classes: `CLASSES = ("H", "D", "A")` (indices 0, 1, 2).
- Probabilidades devem somar 1 por partida (dentro de `atol=1e-6`). O vetor bruto
  `1/odds` (com soma > 1 devido ao overround/margem) serve APENAS para auditoria de
  margem e e explicitamente rejeitado por Log-Loss, Brier e ECE.
- **Multiclass Log-Loss**: `-mean_i log(clip(p_{i, y_i}, eps, 1-eps))` (com renormalizacao
  apos clipping para manter soma 1).
- **Multiclass Brier Score**: media sobre partidas de `sum_{c in {H,D,A}} (p_{i,c} - y_{i,c})^2`.
  - Predicao perfeita => `0.0`.
  - Predicao uniforme `[1/3, 1/3, 1/3]` => `(2/3)^2 + (1/3)^2 + (1/3)^2 = 2/3`.
- **Top-label ECE**: bins fixos uniformes em `[0.0, 1.0]` (padrao `n_bins=10`:
  `[0.0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]`). Para cada partida `i`,
  `conf_i = max_c p_{i,c}`, `pred_i = argmax_c p_{i,c}`, `acc_i = 1[pred_i == y_i]`.
  `ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|`.
- **Avaliacao com benchmark de mercado**: ausencia de odds NUNCA exclui partidas da
  avaliacao global. Relata simultaneamente universo global, intersecao pareada com odds,
  taxa de cobertura, overround medio e aviso explicito quando odds de fechamento
  (`OddsType.CLOSING`) representam horizonte retrospectivo distinto de `T-24h`.
- **Baseline neutro de medias de gols (Poisson)** e convencoes de metricas de placar
  compartilhadas com P2 (sem treinar P2 nesta tarefa).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType

import numpy as np

from cbp.domain import MarketOdds, OddsType
from cbp.gpu import require_cuda

CLASSES: tuple[str, str, str] = ("H", "D", "A")
CLASS_TO_INDEX: Mapping[str, int] = MappingProxyType({"H": 0, "D": 1, "A": 2})

TOP_LABEL_ECE_DEFINITION = (
    "Top-label ECE with B uniform bins on [0, 1] ([0, 1/B), ..., [(B-1)/B, 1.0]): "
    "sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|, where conf_i = max_c p_{i,c} and "
    "acc_i = 1[argmax_c p_{i,c} == y_i]."
)

SCORE_GRID_MAX_GOALS = 10


def encode_labels(y_true: Sequence[str | int]) -> np.ndarray:
    """Converte sequencia de rotulos ('H'/'D'/'A' ou 0/1/2) em array int64 de indices."""
    if len(y_true) == 0:
        raise ValueError("y_true nao pode ser vazio.")
    encoded = np.empty(len(y_true), dtype=np.int64)
    for i, item in enumerate(y_true):
        if isinstance(item, str):
            key = item.strip().upper()
            if key not in CLASS_TO_INDEX:
                raise ValueError(f"Rotulo invalido na posicao {i}: {item!r}. Esperado H, D ou A.")
            encoded[i] = CLASS_TO_INDEX[key]
        elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            val = int(item)
            if val not in (0, 1, 2):
                raise ValueError(f"Indice de classe invalido na posicao {i}: {val}.")
            encoded[i] = val
        else:
            raise ValueError(f"Tipo de rotulo invalido na posicao {i}: {type(item).__name__}.")
    return encoded


def validate_probabilities(
    y_prob: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_expected: int | None = None,
    atol: float = 1e-6,
) -> np.ndarray:
    """Valida matriz de probabilidades (N, 3) finitas, nao negativas e somando 1 por linha."""
    arr = np.asarray(y_prob, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(CLASSES):
        raise ValueError(
            f"Matriz de probabilidades deve ter formato (N, 3) na ordem H/D/A; recebido {arr.shape}."
        )
    if arr.shape[0] == 0:
        raise ValueError("Matriz de probabilidades nao pode ser vazia.")
    if n_expected is not None and arr.shape[0] != n_expected:
        raise ValueError(
            f"Quantidade de predicoes ({arr.shape[0]}) diverge de y_true ({n_expected})."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probabilidades contem NaN ou infinito.")
    if np.any(arr < -atol):
        raise ValueError("Probabilidades nao podem ser negativas.")
    row_sums = arr.sum(axis=1)
    max_dev = float(np.max(np.abs(row_sums - 1.0)))
    if max_dev > atol:
        raise ValueError(
            f"Probabilidades devem somar 1.0 por partida (desvio maximo observado: {max_dev:.6g}). "
            "Vetor bruto 1/odds com overround nao pode ser passado para metricas probabilisticas."
        )
    return arr


@dataclass(frozen=True, slots=True)
class ImpliedOddsResult:
    """Conversao de odds decimais para probabilidades implicitas normalizadas e auditoria de margem."""

    probs: tuple[float, float, float]
    raw_implied: tuple[float, float, float]
    implied_sum: float
    overround: float


def implied_probabilities_from_odds(
    home_odd: float,
    draw_odd: float,
    away_odd: float,
) -> ImpliedOddsResult:
    """Normaliza `1/odds` removendo o overround para que probabilidades somem exatamente 1.

    `raw_implied` e preservado apenas para auditoria de margem (`overround = sum(1/odds) - 1`).
    """
    odds = (float(home_odd), float(draw_odd), float(away_odd))
    for name, val in zip(("home", "draw", "away"), odds, strict=True):
        if not math.isfinite(val) or val <= 1.0:
            raise ValueError(f"Odd decimal '{name}' deve ser finita e > 1.0; recebido {val!r}.")

    raw = (1.0 / odds[0], 1.0 / odds[1], 1.0 / odds[2])
    implied_sum = raw[0] + raw[1] + raw[2]
    probs = (raw[0] / implied_sum, raw[1] / implied_sum, raw[2] / implied_sum)
    return ImpliedOddsResult(
        probs=probs,
        raw_implied=raw,
        implied_sum=implied_sum,
        overround=implied_sum - 1.0,
    )


def multiclass_log_loss(
    y_true: Sequence[str | int],
    y_prob: Sequence[Sequence[float]] | np.ndarray,
    *,
    eps: float = 1e-15,
) -> float:
    """Log-Loss multiclasse sobre probabilidades normalizadas na ordem H/D/A."""
    y_idx = encode_labels(y_true)
    probs = validate_probabilities(y_prob, n_expected=len(y_idx))
    clipped = np.clip(probs, eps, 1.0 - eps)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    chosen = clipped[np.arange(len(y_idx)), y_idx]
    return float(-np.mean(np.log(chosen)))


def multiclass_brier_score(
    y_true: Sequence[str | int],
    y_prob: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    """Brier score multiclasse: media sobre jogos de `sum_c (p_c - y_c)^2`.

    - Predicao perfeita => 0.0
    - Predicao uniforme [1/3, 1/3, 1/3] => 2/3 (~0.6666667)
    """
    y_idx = encode_labels(y_true)
    probs = validate_probabilities(y_prob, n_expected=len(y_idx))
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


@dataclass(frozen=True, slots=True)
class EceResult:
    """Resultado detalhado de Top-label ECE com bins fixos uniformes."""

    ece: float
    n_bins: int
    bin_edges: tuple[float, ...]
    bin_counts: tuple[int, ...]
    bin_accuracies: tuple[float | None, ...]
    bin_confidences: tuple[float | None, ...]
    definition: str = TOP_LABEL_ECE_DEFINITION


def top_label_ece(
    y_true: Sequence[str | int],
    y_prob: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_bins: int = 10,
) -> EceResult:
    """Calcula Top-label Expected Calibration Error com `n_bins` fixos uniformes em [0, 1]."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins deve ser inteiro >= 1.")
    y_idx = encode_labels(y_true)
    probs = validate_probabilities(y_prob, n_expected=len(y_idx))

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = (predictions == y_idx).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = len(y_idx)

    counts: list[int] = []
    accs: list[float | None] = []
    confs: list[float | None] = []
    ece_val = 0.0

    for b in range(n_bins):
        low = edges[b]
        high = edges[b + 1]
        if b < n_bins - 1:
            mask = (confidences >= low) & (confidences < high)
        else:
            mask = (confidences >= low) & (confidences <= high)

        count = int(np.sum(mask))
        counts.append(count)
        if count == 0:
            accs.append(None)
            confs.append(None)
            continue

        bin_acc = float(np.mean(correct[mask]))
        bin_conf = float(np.mean(confidences[mask]))
        accs.append(bin_acc)
        confs.append(bin_conf)
        ece_val += (count / n_total) * abs(bin_acc - bin_conf)

    return EceResult(
        ece=float(ece_val),
        n_bins=n_bins,
        bin_edges=tuple(float(e) for e in edges),
        bin_counts=tuple(counts),
        bin_accuracies=tuple(accs),
        bin_confidences=tuple(confs),
    )


def accuracy_score(
    y_true: Sequence[str | int],
    y_prob: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    """Acuracia top-1 na ordem canonica H/D/A."""
    y_idx = encode_labels(y_true)
    probs = validate_probabilities(y_prob, n_expected=len(y_idx))
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == y_idx))


def per_class_recall(
    y_true: Sequence[str | int],
    y_prob: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, float | None]:
    """Recall por classe (H, D, A); retorna None se a classe tiver 0 exemplos reais."""
    y_idx = encode_labels(y_true)
    probs = validate_probabilities(y_prob, n_expected=len(y_idx))
    preds = np.argmax(probs, axis=1)

    recalls: dict[str, float | None] = {}
    for cls_idx, cls_name in enumerate(CLASSES):
        true_mask = y_idx == cls_idx
        support = int(np.sum(true_mask))
        if support == 0:
            recalls[cls_name] = None
        else:
            tp = int(np.sum(true_mask & (preds == cls_idx)))
            recalls[cls_name] = tp / support
    return recalls


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Pacote completo de metricas probabilisticas e por classe (P1)."""

    n_samples: int
    log_loss: float
    brier_score: float
    ece: float
    ece_detail: EceResult
    accuracy: float
    recall_by_class: Mapping[str, float | None]


def evaluate_classification(
    y_true: Sequence[str | int],
    y_prob: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_bins: int = 10,
) -> ClassificationMetrics:
    """Calcula Log-Loss, Brier multiclasse, Top-label ECE, acuracia e recall por classe."""
    y_idx = encode_labels(y_true)
    probs = validate_probabilities(y_prob, n_expected=len(y_idx))
    ece_detail = top_label_ece(y_idx, probs, n_bins=n_bins)
    return ClassificationMetrics(
        n_samples=len(y_idx),
        log_loss=multiclass_log_loss(y_idx, probs),
        brier_score=multiclass_brier_score(y_idx, probs),
        ece=ece_detail.ece,
        ece_detail=ece_detail,
        accuracy=accuracy_score(y_idx, probs),
        recall_by_class=MappingProxyType(per_class_recall(y_idx, probs)),
    )


class TrainFrequencyBaseline:
    """Baseline de frequencias empiricas ajustado exclusivamente nos rotulos de treino."""

    def __init__(self, *, smoothing: float = 0.0) -> None:
        if smoothing < 0.0:
            raise ValueError("smoothing deve ser >= 0.")
        self._smoothing = float(smoothing)
        self._priors: np.ndarray | None = None

    @property
    def priors(self) -> tuple[float, float, float]:
        if self._priors is None:
            raise RuntimeError("TrainFrequencyBaseline precisa ser ajustado com fit() antes.")
        return (float(self._priors[0]), float(self._priors[1]), float(self._priors[2]))

    def fit(self, y_train: Sequence[str | int]) -> TrainFrequencyBaseline:
        import torch

        y_idx = encode_labels(y_train)
        require_cuda()
        y_t = torch.as_tensor(y_idx, dtype=torch.long, device="cuda")
        counts = torch.bincount(y_t, minlength=len(CLASSES)).to(torch.float64) + self._smoothing
        self._priors = (counts / counts.sum()).cpu().numpy()
        return self

    def predict_proba(self, n_samples: int) -> np.ndarray:
        if self._priors is None:
            raise RuntimeError("TrainFrequencyBaseline precisa ser ajustado com fit() antes.")
        if n_samples < 1:
            raise ValueError("n_samples deve ser >= 1.")
        return np.tile(self._priors, (n_samples, 1))


@dataclass(frozen=True, slots=True)
class MarketComparisonReport:
    """Relatorio pareado e global comparando modelo contra benchmark de mercado (R11)."""

    n_global: int
    n_paired_with_odds: int
    n_missing_odds: int
    coverage_rate: float
    market_benchmark_available: bool
    model_horizon: str
    odds_tipos_present: tuple[str, ...]
    same_horizon_verified: bool
    horizon_note: str
    mean_overround: float | None
    model_global: ClassificationMetrics
    model_paired: ClassificationMetrics | None
    market_paired: ClassificationMetrics | None


def evaluate_with_market_benchmark(
    *,
    y_true: Sequence[str | int],
    model_probs: Sequence[Sequence[float]] | np.ndarray,
    match_ids: Sequence[str],
    market_odds_by_match: Mapping[str, MarketOdds],
    model_horizon: str = "T-24h",
    cutoffs_by_match: Mapping[str, datetime] | None = None,
    n_bins: int = 10,
) -> MarketComparisonReport:
    """Avalia modelo no universo global e na intersecao pareada com odds de mercado.

    Regras (R11):
    - Partidas sem odds NAO sao excluidas de `model_global`.
    - Se nao houver odds pareadas, `market_benchmark_available=False` e `coverage_rate=0.0`,
      sem falhar.
    - Odds de fechamento (`OddsType.CLOSING`) sao explicitamente marcadas como benchmark
      retrospectivo de horizonte distinto de `T-24h`.
    - `same_horizon_verified=True` exige que TODAS as odds pareadas sejam `OddsType.OPENING`
      com `observed_at` verificavel e `<= cutoff` (quando `cutoffs_by_match` fornecido).
    """
    y_idx = encode_labels(y_true)
    probs = validate_probabilities(model_probs, n_expected=len(y_idx))
    if len(match_ids) != len(y_idx):
        raise ValueError("match_ids deve ter o mesmo tamanho de y_true.")

    model_global = evaluate_classification(y_idx, probs, n_bins=n_bins)

    paired_indices: list[int] = []
    market_prob_rows: list[tuple[float, float, float]] = []
    overrounds: list[float] = []
    tipos_seen: set[OddsType] = set()
    all_verified_same_horizon = True

    for idx, mid in enumerate(match_ids):
        odd = market_odds_by_match.get(mid)
        if odd is None:
            continue
        implied = implied_probabilities_from_odds(odd.home, odd.draw, odd.away)
        paired_indices.append(idx)
        market_prob_rows.append(implied.probs)
        overrounds.append(implied.overround)
        tipos_seen.add(odd.tipo)

        if odd.tipo is not OddsType.OPENING or odd.observed_at is None:
            all_verified_same_horizon = False
        elif cutoffs_by_match is not None:
            cutoff = cutoffs_by_match.get(mid)
            if cutoff is None or odd.observed_at > cutoff:
                all_verified_same_horizon = False

    n_global = len(y_idx)
    n_paired = len(paired_indices)
    n_missing = n_global - n_paired
    coverage = n_paired / n_global if n_global > 0 else 0.0

    if n_paired == 0:
        return MarketComparisonReport(
            n_global=n_global,
            n_paired_with_odds=0,
            n_missing_odds=n_missing,
            coverage_rate=0.0,
            market_benchmark_available=False,
            model_horizon=model_horizon,
            odds_tipos_present=(),
            same_horizon_verified=False,
            horizon_note="Benchmark de mercado indisponivel: 0 partidas pareadas com odds.",
            mean_overround=None,
            model_global=model_global,
            model_paired=None,
            market_paired=None,
        )

    paired_y = y_idx[paired_indices]
    paired_model_probs = probs[paired_indices]
    paired_market_probs = np.asarray(market_prob_rows, dtype=np.float64)

    model_paired = evaluate_classification(paired_y, paired_model_probs, n_bins=n_bins)
    market_paired = evaluate_classification(paired_y, paired_market_probs, n_bins=n_bins)
    tipos_sorted = tuple(sorted(t.value for t in tipos_seen))

    if OddsType.CLOSING in tipos_seen:
        horizon_note = (
            f"Benchmark retrospectivo: contem odds de fechamento ({', '.join(tipos_sorted)}), "
            f"horizonte distinto de {model_horizon}. Nao interpretar como comparacao no mesmo cutoff."
        )
    elif all_verified_same_horizon:
        horizon_note = (
            f"Comparacao no mesmo horizonte ({model_horizon}): todas as odds pareadas sao "
            "abertura com observed_at verificavel <= cutoff."
        )
    else:
        horizon_note = (
            f"Odds de abertura sem observed_at verificavel <= {model_horizon}; "
            "horizonte nao comprovadamente equivalente."
        )

    return MarketComparisonReport(
        n_global=n_global,
        n_paired_with_odds=n_paired,
        n_missing_odds=n_missing,
        coverage_rate=coverage,
        market_benchmark_available=True,
        model_horizon=model_horizon,
        odds_tipos_present=tipos_sorted,
        same_horizon_verified=all_verified_same_horizon,
        horizon_note=horizon_note,
        mean_overround=float(np.mean(overrounds)),
        model_global=model_global,
        model_paired=model_paired,
        market_paired=market_paired,
    )


# ---------------------------------------------------------------------------
# Baseline neutro de medias de gols (Poisson) e convencoes de placar (P2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScoreDistribution:
    """Distribuicao de placar exato compartilhada com P2 (grid [0..max_goals]^2 + cauda)."""

    matrix: np.ndarray
    tail_prob: float
    max_goals: int
    lambda_home: float
    lambda_away: float

    @property
    def total_mass(self) -> float:
        return float(np.sum(self.matrix) + self.tail_prob)

    @property
    def hda_probs(self) -> tuple[float, float, float]:
        """Probabilidades H/D/A derivadas da matriz (distintas de P1), normalizadas no grid."""
        grid_sum = float(np.sum(self.matrix))
        if grid_sum <= 0.0:
            raise ValueError("Soma da matriz de placar deve ser > 0.")
        p_home = float(np.sum(np.tril(self.matrix, k=-1))) / grid_sum
        p_draw = float(np.sum(np.diag(self.matrix))) / grid_sum
        p_away = float(np.sum(np.triu(self.matrix, k=1))) / grid_sum
        return (p_home, p_draw, p_away)

    @property
    def over_2_5_prob(self) -> float:
        """P(gols_mandante + gols_visitante >= 3), incluindo massa da cauda (> max_goals)."""
        total = self.tail_prob
        for h in range(self.max_goals + 1):
            for a in range(self.max_goals + 1):
                if h + a >= 3:
                    total += float(self.matrix[h, a])
        return min(1.0, max(0.0, total))

    @property
    def btts_prob(self) -> float:
        """P(gols_mandante >= 1 e gols_visitante >= 1) sobre o grid."""
        prob = float(np.sum(self.matrix[1:, 1:]))
        return min(1.0, max(0.0, prob))

    def prob_exact_score(self, home_goals: int, away_goals: int) -> float:
        if home_goals < 0 or away_goals < 0:
            raise ValueError("Gols devem ser >= 0.")
        if home_goals <= self.max_goals and away_goals <= self.max_goals:
            return float(self.matrix[home_goals, away_goals])
        return self.tail_prob


def poisson_pmf_vector(lam: float, max_goals: int) -> np.ndarray:
    """Vetor de probabilidades Poisson(lam) para k = 0..max_goals."""
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError(f"Lambda Poisson deve ser finito e > 0; recebido {lam!r}.")
    k = np.arange(max_goals + 1, dtype=np.float64)
    log_fact = np.array([math.lgamma(int(i) + 1) for i in range(max_goals + 1)], dtype=np.float64)
    log_p = -lam + k * math.log(lam) - log_fact
    return np.exp(log_p)


class PoissonGoalAverageBaseline:
    """Baseline neutro de medias de gols do treino para validar metricas de placar (sem P2)."""

    def __init__(self, *, max_goals: int = SCORE_GRID_MAX_GOALS) -> None:
        if max_goals < 1:
            raise ValueError("max_goals deve ser >= 1.")
        self._max_goals = max_goals
        self._lambda_home: float | None = None
        self._lambda_away: float | None = None

    @property
    def lambdas(self) -> tuple[float, float]:
        if self._lambda_home is None or self._lambda_away is None:
            raise RuntimeError("PoissonGoalAverageBaseline precisa ser ajustado com fit() antes.")
        return (self._lambda_home, self._lambda_away)

    def fit(
        self,
        home_goals_train: Sequence[int],
        away_goals_train: Sequence[int],
    ) -> PoissonGoalAverageBaseline:
        if len(home_goals_train) == 0 or len(home_goals_train) != len(away_goals_train):
            raise ValueError("home_goals_train e away_goals_train devem ser nao vazios e de mesmo tamanho.")
        h = np.asarray(home_goals_train, dtype=np.float64)
        a = np.asarray(away_goals_train, dtype=np.float64)
        if np.any(h < 0) or np.any(a < 0):
            raise ValueError("Gols de treino nao podem ser negativos.")
        self._lambda_home = max(1e-6, float(np.mean(h)))
        self._lambda_away = max(1e-6, float(np.mean(a)))
        return self

    def predict_distribution(self) -> ScoreDistribution:
        lh, la = self.lambdas
        pmf_h = poisson_pmf_vector(lh, self._max_goals)
        pmf_a = poisson_pmf_vector(la, self._max_goals)
        matrix = np.outer(pmf_h, pmf_a)
        tail = max(0.0, 1.0 - float(np.sum(matrix)))
        return ScoreDistribution(
            matrix=matrix,
            tail_prob=tail,
            max_goals=self._max_goals,
            lambda_home=lh,
            lambda_away=la,
        )


@dataclass(frozen=True, slots=True)
class ScoreMetrics:
    """Metricas padronizadas de placar e mercados derivados (convencao compartilhada com P2)."""

    n_samples: int
    exact_score_log_loss: float
    home_goal_mae: float
    away_goal_mae: float
    home_goal_rmse: float
    away_goal_rmse: float
    over_2_5_brier: float
    btts_brier: float
    derived_hda_metrics: ClassificationMetrics


def evaluate_score_predictions(
    home_goals_true: Sequence[int],
    away_goals_true: Sequence[int],
    distributions: Sequence[ScoreDistribution],
    *,
    eps: float = 1e-15,
    n_bins: int = 10,
) -> ScoreMetrics:
    """Avalia distribuicoes de placar (log-loss exato, MAE/RMSE gols, Brier over 2.5/BTTS e H/D/A derivado)."""
    n = len(home_goals_true)
    if n == 0 or len(away_goals_true) != n or len(distributions) != n:
        raise ValueError("home_goals_true, away_goals_true e distributions devem ser nao vazios e de mesmo tamanho.")

    exact_nll: list[float] = []
    err_h: list[float] = []
    err_a: list[float] = []
    over_brier: list[float] = []
    btts_brier: list[float] = []
    hda_true: list[str] = []
    hda_probs: list[tuple[float, float, float]] = []

    for hg, ag, dist in zip(home_goals_true, away_goals_true, distributions, strict=True):
        if hg < 0 or ag < 0:
            raise ValueError("Gols reais nao podem ser negativos.")
        p_exact = max(eps, min(1.0, dist.prob_exact_score(int(hg), int(ag))))
        exact_nll.append(-math.log(p_exact))
        err_h.append(dist.lambda_home - float(hg))
        err_a.append(dist.lambda_away - float(ag))

        y_over = 1.0 if (hg + ag) >= 3 else 0.0
        over_brier.append((dist.over_2_5_prob - y_over) ** 2)

        y_btts = 1.0 if (hg >= 1 and ag >= 1) else 0.0
        btts_brier.append((dist.btts_prob - y_btts) ** 2)

        hda_true.append("H" if hg > ag else ("A" if hg < ag else "D"))
        hda_probs.append(dist.hda_probs)

    err_h_arr = np.asarray(err_h, dtype=np.float64)
    err_a_arr = np.asarray(err_a, dtype=np.float64)

    return ScoreMetrics(
        n_samples=n,
        exact_score_log_loss=float(np.mean(exact_nll)),
        home_goal_mae=float(np.mean(np.abs(err_h_arr))),
        away_goal_mae=float(np.mean(np.abs(err_a_arr))),
        home_goal_rmse=float(np.sqrt(np.mean(err_h_arr ** 2))),
        away_goal_rmse=float(np.sqrt(np.mean(err_a_arr ** 2))),
        over_2_5_brier=float(np.mean(over_brier)),
        btts_brier=float(np.mean(btts_brier)),
        derived_hda_metrics=evaluate_classification(hda_true, hda_probs, n_bins=n_bins),
    )


__all__ = [
    "CLASSES",
    "CLASS_TO_INDEX",
    "ClassificationMetrics",
    "EceResult",
    "ImpliedOddsResult",
    "MarketComparisonReport",
    "PoissonGoalAverageBaseline",
    "SCORE_GRID_MAX_GOALS",
    "ScoreDistribution",
    "ScoreMetrics",
    "TOP_LABEL_ECE_DEFINITION",
    "TrainFrequencyBaseline",
    "accuracy_score",
    "encode_labels",
    "evaluate_classification",
    "evaluate_score_predictions",
    "evaluate_with_market_benchmark",
    "implied_probabilities_from_odds",
    "multiclass_brier_score",
    "multiclass_log_loss",
    "per_class_recall",
    "poisson_pmf_vector",
    "top_label_ece",
    "validate_probabilities",
]
