"""P2: distribuicao de placares Dixon-Coles sobre as taxas previstas por P3 (R19).

Contrato (PLANO R19):
- As taxas de xG previstas por P3 (`xg_home`, `xg_away`) sao convertidas em
  lambdas positivos. A conversao e deterministica e nunca produz lambda <= 0.
- Escala e `rho` (Dixon-Coles) sao ajustados EXCLUSIVAMENTE em treino/validacao
  temporal anterior ao teste; o bundle congelado carrega os valores ja
  ajustados e recusa qualquer refit.
- A distribuicao conjunta por placar usa grid adaptativo, com a massa de cauda
  (placares fora do grid) **contabilizada explicitamente**: a massa total
  (grid + cauda) e sempre 1, e nada e truncado em silencio.
- A tabela canonica de correcao de Dixon-Coles (1997) corrige apenas as quatro
  celulas de baixa pontuacao (0-0, 0-1, 1-0, 1-1) e **preserva a massa total
  em 1**: as marginais permanecem Poisson e nao ha necessidade de renormalizar
  nem de aplicar um fator `gamma` extra.
- O grid e adaptativo: cresce ate que a massa da cauda caia abaixo de um
  limiar explicito; a cauda remanescente e reportada, nunca escondida.
- `ScoreDistribution` (em `cbp.eval.metrics`) e a estrutura compartilhada de
  metricas; este modulo produz a distribuicao Dixon-Coles e o seu ajuste.

O que este modulo NAO faz (por contrato, R19):
- Nao multiplica P1 (classificador) com as probabilidades H/D/A derivadas de P2:
  sao saidas distintas e identificadas separadamente.
- Nao promete que P2 e P1 sejam consistentes entre si.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cbp.eval.metrics import SCORE_GRID_MAX_GOALS, ScoreDistribution
from cbp.gpu import require_cuda

# Faixa default de `rho`. O limite efetivo e recalculado por partida a partir
# da restricao de positividade das celulas (ver `dixon_coles_factors`).
DEFAULT_RHO_BOUNDS: tuple[float, float] = (-0.2, 0.2)
DEFAULT_SCALE_BOUNDS: tuple[float, float] = (0.5, 2.0)

# Limiar default de massa da cauda: o grid cresce ate que a probabilidade de
# placares fora do grid caia abaixo deste valor.
DEFAULT_TAIL_TOLERANCE: float = 1e-4

# Grid minimo para P2. Com `max_goals >= 2`, todas as celulas em que o fator de
# correcao de Dixon-Coles difere de 1 estao dentro do grid, o que permite
# tratar a cauda com o fator 1 (sem correcao) sem perder massa.
MIN_MAX_GOALS: int = 2
P2_RATE_FLOOR: float = 1e-6


class ScoreDistributionError(ValueError):
    """Erro de contrato da distribuicao de placares (P2)."""


def _validate_positive_rate(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ScoreDistributionError(f"{name} deve ser finito e > 0; recebido {value!r}.")
    return float(value)


def lambdas_from_xg_rates(xg_home: float, xg_away: float, *, scale: float = 1.0) -> tuple[float, float]:
    """Converte taxas de xG previstas por P3 em lambdas positivos.

    A conversao e linear e deterministica: `lambda = taxa * scale`. Taxas
    negativas ou nulas sao rejeitadas (nao existe modelo de Poisson com
    lambda <= 0), e o resultado e sempre estritamente positivo.
    """
    h = _validate_positive_rate(xg_home, "xg_home")
    a = _validate_positive_rate(xg_away, "xg_away")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ScoreDistributionError(f"scale deve ser finito e > 0; recebido {scale!r}.")
    return (_validate_positive_rate(h * float(scale), "lambda_home"),
            _validate_positive_rate(a * float(scale), "lambda_away"))


def _poisson_pmf_torch(lam: float, max_goals: int):
    """PMF Poisson(lam) truncada em 0..max_goals, calculada em CUDA float64.

    O PMF truncado **nao e renormalizado**: `sum < 1` e a massa restante e a
    cauda de gols acima do grid.
    """
    import torch

    k = torch.arange(max_goals + 1, dtype=torch.float64, device="cuda")
    log_fact = torch.special.gammaln(k + 1.0)
    log_p = -lam + k * math.log(lam) - log_fact
    return torch.exp(log_p)


def poisson_score_matrix(lambda_home: float, lambda_away: float, max_goals: int) -> np.ndarray:
    """Matriz de placares Poisson independente (sem correcao de Dixon-Coles).

    As celulas **nao sao truncadas nem renormalizadas**: `matrix[h, a]` e a
    probabilidade exata `P(X=h) * P(Y=a)` sob Poisson independente, com X, Y
    de suporte infinito. Portanto `sum(matrix) < 1` e a massa restante
    (`1 - sum`) e a cauda de placares fora do grid -- e exatamente essa massa
    que `ScoreDistribution.tail_prob` representa.
    """
    lh = _validate_positive_rate(lambda_home, "lambda_home")
    la = _validate_positive_rate(lambda_away, "lambda_away")
    if max_goals < 1:
        raise ScoreDistributionError("max_goals deve ser >= 1.")
    import torch

    pmf_h = _poisson_pmf_torch(lh, max_goals)
    pmf_a = _poisson_pmf_torch(la, max_goals)
    matrix = torch.outer(pmf_h, pmf_a)
    return matrix.detach().cpu().numpy()


def dixon_coles_factor(
    home_goals: int,
    away_goals: int,
    lambda_home: float,
    lambda_away: float,
    rho: float,
) -> float:
    """Fator de correcao de Dixon-Coles (1997) para uma celula (mandante, visitante).

    Tabela canonica do artigo (Dixon & Coles 1997, JRSS-C 46(2):265-280), que
    corrige APENAS as quatro celulas de baixa pontuacao:

        tau(0, 0) = 1 - lh*la*rho
        tau(0, 1) = 1 + lh*rho
        tau(1, 0) = 1 + la*rho
        tau(1, 1) = 1 - rho
        tau(x, y) = 1  (caso contrario)

    Com esta tabela a massa total do modelo e EXATAMENTE 1 (as marginais
    permanecem Poisson), porque o desvio de massa introduzido pelos quatro
    fatores se cancela termo a termo. Por isso nenhuma renormalizacao extra e
    aplicada aqui: `gamma` seria um artefato de uma tabela incorreta.

    O fator e sempre >= 0: `rho` e rejeitado quando violaria a restricao
    canonica `max(-1/lh, -1/la) <= rho <= min(1/(lh*la), 1)`
    (ver `dixon_coles_factors`).
    """
    if home_goals < 0 or away_goals < 0:
        raise ScoreDistributionError("Gols devem ser >= 0.")
    lh = _validate_positive_rate(lambda_home, "lambda_home")
    la = _validate_positive_rate(lambda_away, "lambda_away")
    if not math.isfinite(rho):
        raise ScoreDistributionError(f"rho deve ser finito; recebido {rho!r}.")
    if home_goals == 0 and away_goals == 0:
        return 1.0 - lh * la * rho
    if home_goals == 0 and away_goals == 1:
        return 1.0 + lh * rho
    if home_goals == 1 and away_goals == 0:
        return 1.0 + la * rho
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


def dixon_coles_factors(
    lambda_home: float,
    lambda_away: float,
    rho: float,
    max_goals: int,
) -> np.ndarray:
    """Matriz de fatores de correcao, com restricao de positividade verificada.

    A restricao canonica de Dixon-Coles e
    `max(-1/lh, -1/la) <= rho <= min(1/(lh*la), 1)`, imposta para que os quatro
    fatores de baixa pontuacao sejam nao negativos. A verificacao e
    feita sobre os quatro fatores, em CUDA.
    """
    lh = _validate_positive_rate(lambda_home, "lambda_home")
    la = _validate_positive_rate(lambda_away, "lambda_away")
    if not math.isfinite(rho):
        raise ScoreDistributionError(f"rho deve ser finito; recebido {rho!r}.")
    if max_goals < 1:
        raise ScoreDistributionError("max_goals deve ser >= 1.")
    import torch

    factors = torch.ones((max_goals + 1, max_goals + 1), dtype=torch.float64, device="cuda")
    factors[0, 0] = 1.0 - lh * la * rho
    factors[0, 1] = 1.0 + lh * rho
    factors[1, 0] = 1.0 + la * rho
    factors[1, 1] = 1.0 - rho
    if bool((factors < 0.0).any()):
        lo = max(-1.0 / lh, -1.0 / la)
        hi = min(1.0 / (lh * la), 1.0)
        raise ScoreDistributionError(
            f"rho={rho!r} fora da restricao canonica de Dixon-Coles "
            f"[{lo!r}, {hi!r}] para lambda_home={lh!r} e lambda_away={la!r}; "
            "um fator de baixa pontuacao seria negativo."
        )
    return factors.detach().cpu().numpy()


def build_score_distribution(
    *,
    xg_home: float,
    xg_away: float,
    scale: float = 1.0,
    rho: float = 0.0,
    max_goals: int = SCORE_GRID_MAX_GOALS,
    tail_tolerance: float = DEFAULT_TAIL_TOLERANCE,
) -> ScoreDistribution:
    """Constroi a distribuicao de placares Dixon-Coles com cauda contabilizada.

    A tabela canonica preserva a massa total (`grid + cauda`) em 1 sem
    renormalizacao. A cauda (placares fora do grid) e reportada em
    `tail_prob` e nunca descartada nem redistribuida em silencio.
    """
    require_cuda()
    lh, la = lambdas_from_xg_rates(xg_home, xg_away, scale=scale)
    if max_goals < MIN_MAX_GOALS:
        raise ScoreDistributionError(
            f"max_goals deve ser >= {MIN_MAX_GOALS} para P2 (as celulas corrigidas "
            f"precisam caber no grid); recebido {max_goals}."
        )
    if not math.isfinite(tail_tolerance) or not (0.0 < tail_tolerance < 1.0):
        raise ScoreDistributionError(
            f"tail_tolerance deve estar em (0, 1); recebido {tail_tolerance!r}."
        )

    import torch

    pmf_h = _poisson_pmf_torch(lh, max_goals)
    pmf_a = _poisson_pmf_torch(la, max_goals)
    base = torch.outer(pmf_h, pmf_a)
    factors = torch.as_tensor(
        dixon_coles_factors(lh, la, rho, max_goals), dtype=torch.float64, device="cuda"
    )
    matrix_corrected = base * factors

    # Massa do grid (ja corrigida) e massa da cauda (fora do grid, fator 1).
    # Com a tabela canonica de Dixon-Coles o modelo preserva a massa total em
    # 1: nao ha renormalizacao (ela zeraria a cauda e viraria truncamento
    # silencioso, que R19 proibe) nem fator gamma (seria artefato de uma tabela
    # de correcao incorreta).
    grid_mass = float(matrix_corrected.sum().item())
    tail = max(0.0, 1.0 - grid_mass)
    if grid_mass <= 0.0:
        raise ScoreDistributionError("Massa do grid de placares deve ser > 0.")
    matrix = matrix_corrected.detach().cpu().numpy()

    if np.any(matrix < 0.0):
        raise ScoreDistributionError("Celulas negativas apos a correcao de Dixon-Coles.")
    total = float(matrix.sum()) + tail
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ScoreDistributionError(
            f"Massa total da distribuicao de placares deve ser 1; obtido {total!r}."
        )
    return ScoreDistribution(
        matrix=matrix,
        tail_prob=tail,
        max_goals=max_goals,
        lambda_home=lh,
        lambda_away=la,
    )


def build_adaptive_score_distribution(
    *,
    xg_home: float,
    xg_away: float,
    scale: float = 1.0,
    rho: float = 0.0,
    min_max_goals: int = SCORE_GRID_MAX_GOALS,
    max_max_goals: int = 20,
    tail_tolerance: float = DEFAULT_TAIL_TOLERANCE,
) -> ScoreDistribution:
    """Distribuicao com grid adaptativo: cresce ate a cauda ficar abaixo do limiar.

    O grid comeca em `min_max_goals` e cresce (ate `max_max_goals`) enquanto a
    massa da cauda exceder `tail_tolerance`. Se o limite for atingido, a cauda
    remanescente e reportada explicitamente em `tail_prob` — nunca truncada em
    silencio.
    """
    require_cuda()
    if min_max_goals < MIN_MAX_GOALS or max_max_goals < min_max_goals:
        raise ScoreDistributionError(
            f"Faixa de grid invalida: exige min_max_goals >= {MIN_MAX_GOALS}."
        )
    last: ScoreDistribution | None = None
    for max_goals in range(min_max_goals, max_max_goals + 1):
        dist = build_score_distribution(
            xg_home=xg_home, xg_away=xg_away, scale=scale, rho=rho,
            max_goals=max_goals, tail_tolerance=tail_tolerance,
        )
        last = dist
        if dist.tail_prob <= tail_tolerance:
            return dist
    assert last is not None
    return last


@dataclass(frozen=True, slots=True)
class ScoreDistributionBundle:
    """Artefato congelado de P2 (parametros ajustados + proveniencia)."""

    schema_version: str
    bundle_version: str
    created_at: str
    frozen: bool
    scale: float
    rho: float
    max_goals: int
    tail_tolerance: float
    training_cutoff_utc: str
    dev_seasons: tuple[int, ...]
    n_train_matches: int
    xg_target_model_version: str | None
    feature_schema_hash: str | None
    metrics: dict[str, Any]
    notes: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_version": self.bundle_version,
            "created_at": self.created_at,
            "frozen": self.frozen,
            "scale": self.scale,
            "rho": self.rho,
            "max_goals": self.max_goals,
            "tail_tolerance": self.tail_tolerance,
            "training_cutoff_utc": self.training_cutoff_utc,
            "dev_seasons": list(self.dev_seasons),
            "n_train_matches": self.n_train_matches,
            "xg_target_model_version": self.xg_target_model_version,
            "feature_schema_hash": self.feature_schema_hash,
            "metrics": dict(self.metrics),
            "notes": dict(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ScoreDistributionBundle:
        return cls(
            schema_version=str(payload["schema_version"]),
            bundle_version=str(payload["bundle_version"]),
            created_at=str(payload["created_at"]),
            frozen=bool(payload["frozen"]),
            scale=float(payload["scale"]),
            rho=float(payload["rho"]),
            max_goals=int(payload["max_goals"]),
            tail_tolerance=float(payload["tail_tolerance"]),
            training_cutoff_utc=str(payload["training_cutoff_utc"]),
            dev_seasons=tuple(int(s) for s in payload["dev_seasons"]),
            n_train_matches=int(payload["n_train_matches"]),
            xg_target_model_version=payload.get("xg_target_model_version"),
            feature_schema_hash=payload.get("feature_schema_hash"),
            metrics=dict(payload.get("metrics", {})),
            notes=dict(payload.get("notes", {})),
        )

    def predict(self, xg_home: float, xg_away: float) -> ScoreDistribution:
        """Aplica os parametros congelados a uma partida (sem refit)."""
        return build_adaptive_score_distribution(
            xg_home=xg_home, xg_away=xg_away, scale=self.scale, rho=self.rho,
            min_max_goals=self.max_goals, max_max_goals=max(self.max_goals, 20),
            tail_tolerance=self.tail_tolerance,
        )


@dataclass(frozen=True, slots=True)
class ScoreFitSample:
    """Amostra de treino/validacao para o ajuste de escala e `rho` de P2."""

    match_id: str
    kickoff_utc: datetime
    xg_home: float
    xg_away: float
    home_goals: int
    away_goals: int

    def __post_init__(self) -> None:
        if not self.match_id.strip():
            raise ScoreDistributionError("match_id nao pode ser vazio.")
        if self.home_goals < 0 or self.away_goals < 0:
            raise ScoreDistributionError("Gols nao podem ser negativos.")
        if self.kickoff_utc.tzinfo is None or self.kickoff_utc.utcoffset() is None:
            raise ScoreDistributionError("kickoff_utc exige timezone verificavel.")
        object.__setattr__(self, "kickoff_utc", self.kickoff_utc.astimezone(timezone.utc))


def _candidate_score_log_losses(
    samples: Sequence[ScoreFitSample], scales, rhos, *, max_goals: int, eps: float = 1e-15,
):
    """LL CUDA vetorizada [candidato, partida], com a mesma categoria grid+cauda.

    Fora do grid o rotulo e a categoria unica ``tail``, nao uma celula exata
    de suporte infinito. A soma dos quatro ajustes DC cancela; portanto a
    massa do grid e o produto das CDFs Poisson ate ``max_goals``.
    """
    import torch

    if not samples or max_goals < MIN_MAX_GOALS:
        raise ScoreDistributionError("Amostras nao vazias e max_goals >= 2 obrigatorios.")
    home = torch.tensor([s.xg_home for s in samples], dtype=torch.float64, device="cuda")
    away = torch.tensor([s.xg_away for s in samples], dtype=torch.float64, device="cuda")
    goals_h = torch.tensor([s.home_goals for s in samples], dtype=torch.float64, device="cuda")
    goals_a = torch.tensor([s.away_goals for s in samples], dtype=torch.float64, device="cuda")
    lh, la = scales[:, None] * home[None, :], scales[:, None] * away[None, :]
    rho = rhos[:, None]
    log_lh, log_la = lh.log(), la.log()
    log_p = (-lh - la + goals_h * log_lh + goals_a * log_la
             - torch.special.gammaln(goals_h + 1) - torch.special.gammaln(goals_a + 1))
    tau = torch.ones_like(log_p)
    tau = torch.where((goals_h == 0) & (goals_a == 0), 1 - lh * la * rho, tau)
    tau = torch.where((goals_h == 0) & (goals_a == 1), 1 + lh * rho, tau)
    tau = torch.where((goals_h == 1) & (goals_a == 0), 1 + la * rho, tau)
    tau = torch.where((goals_h == 1) & (goals_a == 1), 1 - rho, tau)
    log_p = log_p + tau.clamp_min(0).log()
    k = torch.arange(max_goals + 1, dtype=torch.float64, device="cuda")
    log_fact = torch.special.gammaln(k + 1)
    cdf_h = (-lh[..., None] + k * log_lh[..., None] - log_fact).exp().sum(-1)
    cdf_a = (-la[..., None] + k * log_la[..., None] - log_fact).exp().sum(-1)
    log_tail = (1 - cdf_h * cdf_a).clamp(0, 1).log()
    outside = (goals_h > max_goals) | (goals_a > max_goals)
    log_p = torch.where(outside[None, :], log_tail, log_p)
    return -log_p.clamp(min=math.log(eps), max=0).mean(dim=1)


def _exact_score_log_loss(
    samples: Sequence[ScoreFitSample], *, scale: float, rho: float,
    max_goals: int, eps: float = 1e-15,
) -> float:
    """LL da categoria placar-no-grid/cauda, calculada em lote CUDA."""
    require_cuda()
    import torch

    scales = torch.tensor([scale], dtype=torch.float64, device="cuda")
    rhos = torch.tensor([rho], dtype=torch.float64, device="cuda")
    return float(_candidate_score_log_losses(samples, scales, rhos,
                                             max_goals=max_goals, eps=eps)[0].item())


def fit_dixon_coles_params(
    *,
    train: Sequence[ScoreFitSample],
    valid: Sequence[ScoreFitSample],
    scale_grid: Sequence[float] = tuple(np.round(np.arange(0.6, 1.61, 0.1), 3)),
    rho_grid: Sequence[float] = tuple(np.round(np.arange(-0.15, 0.151, 0.01), 4)),
    max_goals: int = SCORE_GRID_MAX_GOALS,
    require_temporal_separation: bool = True,
) -> dict[str, Any]:
    """Ajusta escala e `rho` de P2 em treino + validacao temporal.

    Restricoes de contrato:
    - As amostras de **validacao** sao estritamente posteriores as de treino
      (quando `require_temporal_separation`); caso contrario, `ValueError`.
    - O ajuste nao ve 2026: os dados sao apenas de desenvolvimento; a garantia de
      "sem 2026" fica a cargo do chamador (que passa o bloco temporal), mas
      esta funcao recusa amostras com ano >= 2026.
    - A selecao final e por Log-Loss do placar exato na **validacao**, nunca no
      treino (evita overfitting do par (escala, rho)).
    """
    if not train or not valid:
        raise ScoreDistributionError("Treino e validacao devem ser nao vazios.")
    if not require_temporal_separation:
        raise ScoreDistributionError("A separacao temporal de treino e validacao e obrigatoria.")
    for sample in (*train, *valid):
        if sample.kickoff_utc.year >= 2026:
            raise ScoreDistributionError(
                f"Amostra {sample.match_id!r} pertence a {sample.kickoff_utc.year}; "
                "o ajuste de P2 nao pode usar 2026."
            )
    train_max = max(s.kickoff_utc for s in train)
    valid_min = min(s.kickoff_utc for s in valid)
    if require_temporal_separation and valid_min <= train_max:
        raise ScoreDistributionError(
            "Validacao de P2 deve ser estritamente posterior ao treino "
            f"(treino ate {train_max.isoformat()}, validacao desde {valid_min.isoformat()})."
        )
    if len({s.match_id for s in (*train, *valid)}) != len(train) + len(valid):
        raise ScoreDistributionError("IDs de treino e validacao devem ser unicos e disjuntos.")

    require_cuda()
    import torch

    all_home = torch.tensor([_validate_positive_rate(s.xg_home, "xg_home")
                             for s in (*train, *valid)], dtype=torch.float64, device="cuda")
    all_away = torch.tensor([_validate_positive_rate(s.xg_away, "xg_away")
                             for s in (*train, *valid)], dtype=torch.float64, device="cuda")
    scales_list = [float(scale) for scale in scale_grid]
    if any(not math.isfinite(scale) or scale <= 0 for scale in scales_list):
        raise ScoreDistributionError("Escalas candidatas devem ser finitas e positivas.")
    # Candidatos nao finitos de rho eram descartados no loop original.
    rhos_list = [float(rho) for rho in rho_grid if math.isfinite(rho)]
    if not scales_list or not rhos_list:
        raise ScoreDistributionError("Nenhum par (escala, rho) do grid respeitou a restricao de positividade.")
    scales = torch.tensor(scales_list, dtype=torch.float64, device="cuda")
    rhos = torch.tensor(rhos_list, dtype=torch.float64, device="cuda")
    home = scales[:, None] * all_home[None, :]
    away = scales[:, None] * all_away[None, :]
    if not bool(torch.isfinite(home).all() & torch.isfinite(away).all()):
        raise ScoreDistributionError("Lambdas candidatos devem ser finitos.")
    lower = torch.maximum(-1 / home, -1 / away).amax(dim=1)
    upper = torch.minimum(1 / (home * away), torch.ones_like(home)).amin(dim=1)
    feasible = (rhos[None, :] >= lower[:, None]) & (rhos[None, :] <= upper[:, None])
    # flatten preserva a ordem original scale-major/rho-minor e o primeiro
    # candidato no desempate. Viabilidade consulta taxas de ambos os blocos;
    # a selecao por desfechos consulta exclusivamente a validacao.
    candidate_scales = scales.repeat_interleave(len(rhos))[feasible.flatten()]
    candidate_rhos = rhos.repeat(len(scales))[feasible.flatten()]
    if candidate_scales.numel() == 0:
        raise ScoreDistributionError(
            "Nenhum par (escala, rho) do grid respeitou a restricao de positividade."
        )
    losses = _candidate_score_log_losses(valid, candidate_scales, candidate_rhos,
                                         max_goals=max_goals)
    best_index = int(losses.argmin().item())
    best = {
        "scale": float(candidate_scales[best_index].item()),
        "rho": float(candidate_rhos[best_index].item()),
        "valid_exact_score_log_loss": float(losses[best_index].item()),
    }
    train_loss = _exact_score_log_loss(
        train, scale=best["scale"], rho=best["rho"], max_goals=max_goals
    )
    return {
        **best,
        "train_exact_score_log_loss": train_loss,
        "n_train": len(train),
        "n_valid": len(valid),
        "train_cutoff_utc": train_max.isoformat(),
        "valid_start_utc": valid_min.isoformat(),
        "max_goals": max_goals,
        "selection": "min Log-Loss do placar exato na validacao temporal",
    }


def compare_against_poisson_baseline(
    *,
    home_goals_true: Sequence[int],
    away_goals_true: Sequence[int],
    model_distributions: Sequence[ScoreDistribution],
    home_goals_train: Sequence[int],
    away_goals_train: Sequence[int],
    baseline_max_goals: int = SCORE_GRID_MAX_GOALS,
) -> dict[str, Any]:
    """Compara P2 com o Poisson de medias do treino em uma janela de avaliacao.

    O baseline usa **apenas** os gols de treino; a janela avaliada pode ser
    posterior e jamais alimenta o baseline.
    """
    n = len(home_goals_true)
    if n == 0 or len(away_goals_true) != n or len(model_distributions) != n:
        raise ScoreDistributionError("Entradas devem ser nao vazias e de mesmo tamanho.")
    if len(home_goals_train) == 0 or len(home_goals_train) != len(away_goals_train):
        raise ScoreDistributionError("Gols de treino devem ser nao vazios e de mesmo tamanho.")
    require_cuda()
    import torch

    train_h = torch.as_tensor(home_goals_train, dtype=torch.float64, device="cuda")
    train_a = torch.as_tensor(away_goals_train, dtype=torch.float64, device="cuda")
    if not bool(torch.isfinite(train_h).all() & torch.isfinite(train_a).all()) or bool(
        (train_h < 0).any() | (train_a < 0).any()
    ):
        raise ScoreDistributionError("Gols de treino devem ser finitos e nao negativos.")
    lh = max(1e-6, float(train_h.mean().item()))
    la = max(1e-6, float(train_a.mean().item()))
    base = poisson_score_matrix(lh, la, baseline_max_goals)
    base_mass = float(base.sum())
    baseline_tail = max(0.0, 1.0 - base_mass)
    baseline = ScoreDistribution(
        matrix=base, tail_prob=baseline_tail,
        max_goals=baseline_max_goals, lambda_home=lh, lambda_away=la,
    )
    baseline_dists = [baseline] * n

    def _side_mae(dists: Sequence[ScoreDistribution], side: str) -> float:
        errs: list[float] = []
        for hg, ag, dist in zip(home_goals_true, away_goals_true, dists, strict=True):
            actual = float(hg if side == "home" else ag)
            lam = dist.lambda_home if side == "home" else dist.lambda_away
            errs.append(lam - actual)
        return float(np.mean(np.abs(np.asarray(errs, dtype=np.float64))))

    def _brier(dists: Sequence[ScoreDistribution], kind: str) -> float:
        errs: list[float] = []
        for hg, ag, dist in zip(home_goals_true, away_goals_true, dists, strict=True):
            if kind == "over":
                target = 1.0 if (int(hg) + int(ag)) >= 3 else 0.0
                pred = dist.over_2_5_prob
            else:
                target = 1.0 if (int(hg) >= 1 and int(ag) >= 1) else 0.0
                pred = dist.btts_prob
            errs.append((pred - target) ** 2)
        return float(np.mean(errs))

    def _log_loss(dists: Sequence[ScoreDistribution]) -> float:
        total = 0.0
        for hg, ag, dist in zip(home_goals_true, away_goals_true, dists, strict=True):
            p = float(dist.prob_exact_score(int(hg), int(ag)))
            total += -math.log(max(1e-15, min(1.0, p)))
        return total / len(dists)

    return {
        "n_samples": n,
        "model_exact_score_log_loss": _log_loss(model_distributions),
        "baseline_exact_score_log_loss": _log_loss(baseline_dists),
        "model_home_goal_mae": _side_mae(model_distributions, "home"),
        "model_away_goal_mae": _side_mae(model_distributions, "away"),
        "baseline_home_goal_mae": _side_mae(baseline_dists, "home"),
        "baseline_away_goal_mae": _side_mae(baseline_dists, "away"),
        "model_over_2_5_brier": _brier(model_distributions, "over"),
        "baseline_over_2_5_brier": _brier(baseline_dists, "over"),
        "model_btts_brier": _brier(model_distributions, "btts"),
        "baseline_btts_brier": _brier(baseline_dists, "btts"),
        "model_mean_tail_prob": float(np.mean([d.tail_prob for d in model_distributions])),
        "baseline_mean_tail_prob": float(np.mean([d.tail_prob for d in baseline_dists])),
        "note": (
            "Baseline Poisson usa somente medias de gols do treino; a janela avaliada "
            "nao alimenta o baseline. P1 (classificador) e o H/D/A derivado de P2 sao "
            "saidas distintas e nao sao multiplicadas."
        ),
    }


def save_score_distribution_bundle(bundle: ScoreDistributionBundle, artifact_dir: Path | str) -> Path:
    """Persiste o bundle P2 em JSON puro (sem pickle)."""
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bundle_manifest.json").write_text(
        json.dumps(bundle.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return out


def load_score_distribution_bundle(artifact_dir: Path | str) -> ScoreDistributionBundle:
    """Recarrega o bundle P2 a partir do JSON."""
    in_dir = Path(artifact_dir)
    payload = json.loads((in_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    return ScoreDistributionBundle.from_dict(payload)


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


__all__ = [
    "DEFAULT_RHO_BOUNDS",
    "DEFAULT_SCALE_BOUNDS",
    "DEFAULT_TAIL_TOLERANCE",
    "MIN_MAX_GOALS",
    "ScoreDistributionBundle",
    "ScoreDistributionError",
    "ScoreFitSample",
    "build_adaptive_score_distribution",
    "build_score_distribution",
    "compare_against_poisson_baseline",
    "dixon_coles_factor",
    "dixon_coles_factors",
    "fit_dixon_coles_params",
    "lambdas_from_xg_rates",
    "load_score_distribution_bundle",
    "poisson_score_matrix",
    "save_score_distribution_bundle",
]
