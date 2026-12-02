"""Auditoria de vazamento temporal, invariancia e controle de permutacao (PLANO §6, §10 #4, R11).

Tres camadas complementares de verificacao:
1. **FitCutoffAuditor (rastreio de IDs e cutoffs)**: prova que nenhum fit (imputador,
   escalador, xG auxiliar, tuning interno, modelo base ou calibrador) recebeu IDs
   posteriores ao `cutoff_utc`, IDs do bloco OOF/validacao, IDs do bloco reservado de
   calibracao P1 ou IDs da temporada de teste final congelada (2026).
2. **Testes de invariancia temporal**:
   - Mutar resultados/gols de partidas futuras (apos o cutoff) NAO altera features nem
     predicoes de partidas passadas/atuais.
   - Mutar o resultado/gols da propria partida atual M NAO altera a predicao de M.
3. **Controle auxiliar de permutacao do alvo**: embaralha os rotulos de treino em `n`
   sementes deterministicas e compara o Log-Loss resultante com o baseline empirico de
   frequencias do treino dentro de uma tolerancia estatistica documentada. Conforme
   PLANO §6 e §10 #4, e controle auxiliar, nunca prova isolada.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np

from cbp.eval.metrics import (
    TrainFrequencyBaseline,
    encode_labels,
    multiclass_log_loss,
    validate_probabilities,
)
from cbp.eval.walk_forward import TemporalMatchRecord


class LeakageDetectedError(AssertionError):
    """Violacao de isolamento temporal / vazamento detectada."""


@dataclass(frozen=True, slots=True)
class FitAuditRecord:
    """Registro imutavel de um fit auditado (modelo, preprocessador, xG auxiliar ou calibrador)."""

    component_name: str
    fold_id: str
    cutoff_utc: datetime
    train_match_ids: frozenset[str]
    forbidden_match_ids: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class LeakageViolation:
    """Detalhe de uma violacao temporal encontrada na auditoria."""

    component_name: str
    fold_id: str
    reason: str
    offending_match_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LeakageAuditReport:
    """Relatorio consolidado do `FitCutoffAuditor`."""

    total_fits_audited: int
    violations: tuple[LeakageViolation, ...]

    @property
    def is_clean(self) -> bool:
        return len(self.violations) == 0


class FitCutoffAuditor:
    """Rastreia todos os IDs e cutoffs consumidos em cada fit para provar zero vazamento."""

    def __init__(
        self,
        *,
        kickoffs_by_id: Mapping[str, datetime],
        seasons_by_id: Mapping[str, int] | None = None,
        frozen_test_seasons: Iterable[int] = (2026,),
        global_forbidden_ids: Iterable[str] = (),
    ) -> None:
        self._kickoffs: dict[str, datetime] = {
            mid: dt.astimezone(timezone.utc) for mid, dt in kickoffs_by_id.items()
        }
        self._seasons: dict[str, int] = dict(seasons_by_id or {})
        self._frozen_test_seasons = frozenset(int(s) for s in frozen_test_seasons)
        self._global_forbidden = frozenset(global_forbidden_ids)
        self._records: list[FitAuditRecord] = []

    @classmethod
    def from_records(
        cls,
        records: Iterable[TemporalMatchRecord],
        *,
        frozen_test_seasons: Iterable[int] = (2026,),
        global_forbidden_ids: Iterable[str] = (),
    ) -> FitCutoffAuditor:
        recs = list(records)
        return cls(
            kickoffs_by_id={r.match_id: r.kickoff_utc for r in recs},
            seasons_by_id={r.match_id: r.season for r in recs},
            frozen_test_seasons=frozen_test_seasons,
            global_forbidden_ids=global_forbidden_ids,
        )

    def record_fit(
        self,
        *,
        component_name: str,
        fold_id: str,
        cutoff_utc: datetime,
        train_match_ids: Iterable[str],
        forbidden_match_ids: Iterable[str] = (),
    ) -> FitAuditRecord:
        """Registra os IDs efetivamente usados no fit de um componente."""
        if cutoff_utc.tzinfo is None:
            raise ValueError("cutoff_utc deve ser timezone-aware (UTC).")
        rec = FitAuditRecord(
            component_name=component_name,
            fold_id=fold_id,
            cutoff_utc=cutoff_utc.astimezone(timezone.utc),
            train_match_ids=frozenset(train_match_ids),
            forbidden_match_ids=frozenset(forbidden_match_ids),
        )
        self._records.append(rec)
        return rec

    def audit(self) -> LeakageAuditReport:
        """Verifica todos os fits registrados contra cutoffs, IDs proibidos e teste 2026."""
        violations: list[LeakageViolation] = []

        for rec in self._records:
            unknown = sorted(mid for mid in rec.train_match_ids if mid not in self._kickoffs)
            if unknown:
                violations.append(
                    LeakageViolation(
                        component_name=rec.component_name,
                        fold_id=rec.fold_id,
                        reason="unknown_match_ids_in_fit",
                        offending_match_ids=tuple(unknown),
                    )
                )

            after_cutoff = sorted(
                mid
                for mid in rec.train_match_ids
                if mid in self._kickoffs and self._kickoffs[mid] > rec.cutoff_utc
            )
            if after_cutoff:
                violations.append(
                    LeakageViolation(
                        component_name=rec.component_name,
                        fold_id=rec.fold_id,
                        reason="match_after_cutoff_in_fit",
                        offending_match_ids=tuple(after_cutoff),
                    )
                )

            forbidden_overlap = sorted(
                rec.train_match_ids & (rec.forbidden_match_ids | self._global_forbidden)
            )
            if forbidden_overlap:
                violations.append(
                    LeakageViolation(
                        component_name=rec.component_name,
                        fold_id=rec.fold_id,
                        reason="forbidden_or_reserved_match_in_fit",
                        offending_match_ids=tuple(forbidden_overlap),
                    )
                )

            frozen_season_ids = sorted(
                mid
                for mid in rec.train_match_ids
                if self._seasons.get(mid) in self._frozen_test_seasons
            )
            if frozen_season_ids:
                violations.append(
                    LeakageViolation(
                        component_name=rec.component_name,
                        fold_id=rec.fold_id,
                        reason="frozen_final_test_season_in_fit",
                        offending_match_ids=tuple(frozen_season_ids),
                    )
                )

        return LeakageAuditReport(
            total_fits_audited=len(self._records),
            violations=tuple(violations),
        )

    def assert_clean(self) -> LeakageAuditReport:
        """Executa auditoria e lanca `LeakageDetectedError` se houver qualquer violacao."""
        report = self.audit()
        if not report.is_clean:
            details = "; ".join(
                f"{v.component_name}[{v.fold_id}] {v.reason}: {v.offending_match_ids[:5]}"
                for v in report.violations
            )
            raise LeakageDetectedError(f"Vazamento detectado na auditoria de fit: {details}")
        return report


@dataclass(frozen=True, slots=True)
class InvarianceCheckResult:
    """Resultado do teste de invariancia temporal (mutacao do futuro e do resultado atual)."""

    passed: bool
    max_abs_diff: float
    checked_match_ids: tuple[str, ...]
    mutated_match_ids: tuple[str, ...]
    check_kind: str


def _mutate_record_outcome(rec: TemporalMatchRecord) -> TemporalMatchRecord:
    """Altera de forma deterministica o placar e o rotulo de uma partida."""
    if rec.label == "H":
        new_label, new_h, new_a = "A", 0, 5
    elif rec.label == "A":
        new_label, new_h, new_a = "D", 3, 3
    else:
        new_label, new_h, new_a = "H", 4, 0
    return replace(rec, label=new_label, home_goals=new_h, away_goals=new_a)


def check_future_mutation_invariance(
    *,
    records: Sequence[TemporalMatchRecord],
    target_cutoff_utc: datetime,
    compute_fn: Callable[[Sequence[TemporalMatchRecord], Sequence[str]], Mapping[str, np.ndarray]],
    atol: float = 1e-12,
) -> InvarianceCheckResult:
    """Prova que alterar resultados futuros (`kickoff_utc > target_cutoff_utc`) nao altera
    features/predicoes das partidas em `kickoff_utc <= target_cutoff_utc`.
    """
    cutoff = target_cutoff_utc.astimezone(timezone.utc)
    checked_ids = [r.match_id for r in records if r.kickoff_utc <= cutoff]
    mutated_records: list[TemporalMatchRecord] = []
    mutated_ids: list[str] = []

    for rec in records:
        if rec.kickoff_utc > cutoff:
            mutated_records.append(_mutate_record_outcome(rec))
            mutated_ids.append(rec.match_id)
        else:
            mutated_records.append(rec)

    if not checked_ids or not mutated_ids:
        raise ValueError(
            "check_future_mutation_invariance requer ao menos 1 partida <= cutoff e 1 partida > cutoff."
        )

    base_out = compute_fn(records, checked_ids)
    mut_out = compute_fn(mutated_records, checked_ids)

    max_diff = 0.0
    for mid in checked_ids:
        diff = float(np.max(np.abs(np.asarray(base_out[mid], dtype=np.float64) - np.asarray(mut_out[mid], dtype=np.float64))))
        if diff > max_diff:
            max_diff = diff

    return InvarianceCheckResult(
        passed=max_diff <= atol,
        max_abs_diff=max_diff,
        checked_match_ids=tuple(checked_ids),
        mutated_match_ids=tuple(mutated_ids),
        check_kind="future_mutation",
    )


def check_current_outcome_invariance(
    *,
    records: Sequence[TemporalMatchRecord],
    target_match_id: str,
    compute_fn: Callable[[Sequence[TemporalMatchRecord], Sequence[str]], Mapping[str, np.ndarray]],
    atol: float = 1e-12,
) -> InvarianceCheckResult:
    """Prova que alterar o resultado da propria partida `target_match_id` nao altera sua predicao."""
    found = False
    mutated_records: list[TemporalMatchRecord] = []
    for rec in records:
        if rec.match_id == target_match_id:
            found = True
            mutated_records.append(_mutate_record_outcome(rec))
        else:
            mutated_records.append(rec)
    if not found:
        raise ValueError(f"target_match_id {target_match_id!r} nao encontrado nos registros.")

    base_out = compute_fn(records, [target_match_id])
    mut_out = compute_fn(mutated_records, [target_match_id])
    diff = float(
        np.max(
            np.abs(
                np.asarray(base_out[target_match_id], dtype=np.float64)
                - np.asarray(mut_out[target_match_id], dtype=np.float64)
            )
        )
    )
    return InvarianceCheckResult(
        passed=diff <= atol,
        max_abs_diff=diff,
        checked_match_ids=(target_match_id,),
        mutated_match_ids=(target_match_id,),
        check_kind="current_outcome_mutation",
    )


@dataclass(frozen=True, slots=True)
class PermutationControlResult:
    """Resultado do controle auxiliar de permutacao do alvo contra baseline empirico."""

    passed: bool
    empirical_baseline_log_loss: float
    mean_permuted_log_loss: float
    std_permuted_log_loss: float
    permuted_log_losses: tuple[float, ...]
    tolerance: float
    n_permutations: int
    is_auxiliary_control: bool = True


def check_target_permutation_control(
    *,
    y_train: Sequence[str | int],
    y_val: Sequence[str | int],
    fit_and_predict_fn: Callable[[np.ndarray], np.ndarray],
    n_permutations: int = 10,
    tolerance: float = 0.05,
    seed: int = 42,
) -> PermutationControlResult:
    """Controle auxiliar de permutacao do alvo (PLANO §6 e §10 #4).

    Permuta aleatoriamente `y_train` em `n_permutations` sementes e avalia o Log-Loss
    em `y_val`. Um pipeline sem vazamento de rotulo nao deve obter Log-Loss
    sistematicamente muito melhor (menor) que o baseline de frequencias do treino
    quando os rotulos de treino sao aleatorios.

    Criterio de passagem:
    `mean_permuted_log_loss >= empirical_baseline_log_loss - (tolerance + 2 * se)`
    (ou seja, nao bate o baseline empirico alem da tolerancia estatistica).
    """
    if n_permutations < 1:
        raise ValueError("n_permutations deve ser >= 1.")
    if tolerance < 0.0:
        raise ValueError("tolerance deve ser >= 0.")

    y_tr = encode_labels(y_train)
    y_va = encode_labels(y_val)

    baseline = TrainFrequencyBaseline().fit(y_tr)
    baseline_probs = baseline.predict_proba(len(y_va))
    baseline_ll = multiclass_log_loss(y_va, baseline_probs)

    rng = np.random.default_rng(seed)
    losses: list[float] = []
    for _ in range(n_permutations):
        perm_y = rng.permutation(y_tr)
        pred_probs = validate_probabilities(fit_and_predict_fn(perm_y), n_expected=len(y_va))
        losses.append(multiclass_log_loss(y_va, pred_probs))

    mean_ll = float(np.mean(losses))
    std_ll = float(np.std(losses, ddof=1)) if n_permutations > 1 else 0.0
    se_ll = std_ll / (n_permutations ** 0.5) if n_permutations > 1 else 0.0
    lower_bound = baseline_ll - (tolerance + 2.0 * se_ll)

    return PermutationControlResult(
        passed=mean_ll >= lower_bound,
        empirical_baseline_log_loss=baseline_ll,
        mean_permuted_log_loss=mean_ll,
        std_permuted_log_loss=std_ll,
        permuted_log_losses=tuple(losses),
        tolerance=tolerance,
        n_permutations=n_permutations,
    )


__all__ = [
    "FitAuditRecord",
    "FitCutoffAuditor",
    "InvarianceCheckResult",
    "LeakageAuditReport",
    "LeakageDetectedError",
    "LeakageViolation",
    "PermutationControlResult",
    "check_current_outcome_invariance",
    "check_future_mutation_invariance",
    "check_target_permutation_control",
]
