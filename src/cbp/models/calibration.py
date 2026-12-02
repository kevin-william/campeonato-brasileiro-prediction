"""Calibracao pos-hoc multiclasse (Temperature Scaling / Isotonica) e congelamento (R17, §14).

Regras obrigatorias:
- `TemperatureScaling` (padrao): opera sobre log-probabilidades clipadas com `T > 0`,
  garante identidade exata para `T == 1.0`, trata probabilidades degeneradas (`[1, 0, 0]`)
  sem `NaN`/`inf` e serializa em JSON puro.
- `MulticlassIsotonicCalibrator` (opcional): regressao isotonica por classe com
  renormalizacao segura, fallback para `probs[i]` quando soma `<= 1e-12`, serializacao
  JSON sem pickle e nota explicita de que NAO preserva argmax/ranking.
- Selecao do metodo de calibracao ocorre estritamente em validacao temporal interna
  ANTERIOR ao bloco reservado de calibracao P1 (nunca no bloco reservado nem em 2026).
- Ajuste do calibrador ocorre EXCLUSIVAMENTE no bloco reservado de calibracao P1
  (sem sobreposicao com treino/OOF e sem 2026), com verificacao de presenca das 3
  classes `{H, D, A}` e consistencia do modelo auxiliar de xG (§14: `pre_p1_calibration`,
  nunca trocado por `full_dev_2025` apos calibracao).
- Apos congelar (`frozen=True`), qualquer tentativa de refit/recalibracao e recusada.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from cbp.gpu import require_cuda
from cbp.xg.model import fit_isotonic_cuda, interpolate_isotonic_cuda

from cbp.eval.metrics import encode_labels, multiclass_log_loss, validate_probabilities
from cbp.eval.walk_forward import TemporalMatchRecord, TemporalSplitError, WalkForwardHarness
from cbp.models.base import CANONICAL_CLASSES, BaseMatchModel
from cbp.models.bundle import BundleCompatibilityError, P1EnsembleBundle
from cbp.models.oof import hash_match_ids
from cbp.models.stacking import assert_pre_calibration_oof, build_meta_temporal_splits

DEFAULT_PROB_CLIP_EPS: float = 1e-6

ISOTONIC_NON_RANK_PRESERVING_NOTE = (
    "Calibracao isotonica multiclasse por classe com renormalizacao NAO garante "
    "preservacao de argmax nem de ranking entre classes."
)

CALIBRATION_NO_GUARANTEE_NOTE = (
    "Efeito da calibracao pos-hoc em dados futuros (2026) deve ser medido no protocolo "
    "local; nao se presume melhoria automatica em Log-Loss ou ECE fora da amostra."
)

CalibrationCandidate = Literal["temperature", "isotonic", "none"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class BaseProbabilityCalibrator(ABC):
    """Interface comum para calibradores pos-hoc multiclasse H/D/A."""

    def freeze(self) -> None:
        self._frozen = True

    def _check_fit_allowed(self) -> None:
        require_cuda()
        if getattr(self, "_frozen", False):
            raise RuntimeError("Calibrador congelado: refit proibido.")

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Identificador canonico do metodo ('temperature' ou 'isotonic')."""

    @abstractmethod
    def fit(self, probs: Sequence[Sequence[float]] | np.ndarray, y_true: Sequence[str | int]) -> BaseProbabilityCalibrator:
        """Ajusta parametros do calibrador exclusivamente no bloco de calibracao."""

    @abstractmethod
    def transform(self, probs: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Aplica calibracao retornando matriz (N, 3) valida somando 1.0."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serializa parametros em JSON puro (sem pickle)."""

    @classmethod
    @abstractmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BaseProbabilityCalibrator:
        """Recarrega calibrador a partir de dicionario JSON."""


class TemperatureScaling(BaseProbabilityCalibrator):
    """Temperature Scaling multiclasse sobre log-probabilidades clipadas (`T > 0`)."""

    def __init__(
        self,
        *,
        temperature: float = 1.0,
        eps: float = DEFAULT_PROB_CLIP_EPS,
    ) -> None:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature deve ser finito e > 0; recebido {temperature!r}.")
        if not math.isfinite(eps) or not (0.0 < eps < 0.1):
            raise ValueError(f"eps deve estar em (0, 0.1); recebido {eps!r}.")
        self._temperature: float = float(temperature)
        self._eps: float = float(eps)

    @property
    def method_name(self) -> str:
        return "temperature"

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def eps(self) -> float:
        return self._eps

    def fit(
        self,
        probs: Sequence[Sequence[float]] | np.ndarray,
        y_true: Sequence[str | int],
    ) -> TemperatureScaling:
        p = validate_probabilities(probs, atol=1e-6)
        y_idx = encode_labels(list(y_true))
        if len(p) != len(y_idx):
            raise ValueError("Tamanho de probs diverge de y_true.")

        self._check_fit_allowed()
        log_p = torch.tensor(p, dtype=torch.float64, device="cuda").clamp(self._eps, 1.0-self._eps).log()
        targets = torch.as_tensor(y_idx, dtype=torch.long, device="cuda")
        raw_log_t = torch.zeros((), dtype=torch.float64, device="cuda", requires_grad=True)
        optimizer = torch.optim.LBFGS([raw_log_t], max_iter=100, tolerance_grad=1e-10,
                                     tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temperature = (2.5 * raw_log_t.tanh()).exp()
            loss = F.cross_entropy(log_p / temperature, targets)
            if not torch.isfinite(loss):
                raise ValueError("Otimizacao da temperatura produziu perda nao finita.")
            loss.backward()
            return loss

        optimizer.step(closure)
        self._temperature = float((2.5 * raw_log_t.detach().tanh()).exp().item())
        return self

    def transform(self, probs: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        require_cuda()
        p = validate_probabilities(probs, atol=1e-6)
        if self._temperature == 1.0:
            return p.copy()
        log_p = torch.tensor(p, dtype=torch.float64, device="cuda").clamp(self._eps, 1.0-self._eps).log()
        return BaseMatchModel.normalize_and_validate_proba(torch.softmax(log_p / self._temperature, dim=1).cpu().numpy())

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "temperature",
            "device": "cuda",
            "frozen": getattr(self, "_frozen", False),
            "classes": list(CANONICAL_CLASSES),
            "temperature": self._temperature,
            "eps": self._eps,
            "note": CALIBRATION_NO_GUARANTEE_NOTE,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TemperatureScaling:
        if tuple(payload.get("classes", CANONICAL_CLASSES)) != CANONICAL_CLASSES:
            raise ValueError("Classes do calibrador devem ser H/D/A.")
        cal = cls(temperature=float(payload["temperature"]), eps=float(payload.get("eps", DEFAULT_PROB_CLIP_EPS)))
        cal._frozen = bool(payload.get("frozen", False))
        return cal


class MulticlassIsotonicCalibrator(BaseProbabilityCalibrator):
    """Calibracao isotonica por classe com renormalizacao segura e fallback degenerado."""

    def __init__(
        self,
        *,
        x_thresholds_by_class: Sequence[Sequence[float]] | None = None,
        y_thresholds_by_class: Sequence[Sequence[float]] | None = None,
    ) -> None:
        if x_thresholds_by_class is not None and y_thresholds_by_class is not None:
            if len(x_thresholds_by_class) != 3 or len(y_thresholds_by_class) != 3:
                raise ValueError("Esperados 3 conjuntos de limiares (H, D, A).")
            self._x_thresholds: tuple[np.ndarray, ...] | None = tuple(
                np.asarray(x, dtype=np.float64) for x in x_thresholds_by_class
            )
            self._y_thresholds: tuple[np.ndarray, ...] | None = tuple(
                np.asarray(y, dtype=np.float64) for y in y_thresholds_by_class
            )
        else:
            if (x_thresholds_by_class is None) != (y_thresholds_by_class is None):
                raise ValueError("Ambos os conjuntos de limiares devem ser fornecidos.")
            self._x_thresholds = None
            self._y_thresholds = None
        if self._x_thresholds is not None:
            for x, y in zip(self._x_thresholds, self._y_thresholds, strict=True):
                if (x.ndim != 1 or y.ndim != 1 or len(x) == 0 or x.shape != y.shape
                        or not np.isfinite(x).all() or not np.isfinite(y).all()
                        or np.any(np.diff(x) <= 0) or np.any(np.diff(y) < 0)
                        or np.any(x < 0) or np.any(x > 1) or np.any(y < 0) or np.any(y > 1)):
                    raise ValueError("Limiares isotonicos invalidos.")

    @property
    def method_name(self) -> str:
        return "isotonic"

    @property
    def is_fitted(self) -> bool:
        return self._x_thresholds is not None and self._y_thresholds is not None

    def fit(
        self,
        probs: Sequence[Sequence[float]] | np.ndarray,
        y_true: Sequence[str | int],
    ) -> MulticlassIsotonicCalibrator:
        p = validate_probabilities(probs, atol=1e-6)
        y_idx = encode_labels(list(y_true))
        if len(p) != len(y_idx):
            raise ValueError("Tamanho de probs diverge de y_true.")

        self._check_fit_allowed()
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for cls_idx in range(3):
            y_bin = (y_idx == cls_idx).astype(np.float64)
            x, y = fit_isotonic_cuda(p[:, cls_idx], y_bin)
            xs.append(x)
            ys.append(y)

        self._x_thresholds = tuple(xs)
        self._y_thresholds = tuple(ys)
        return self

    def transform(self, probs: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._x_thresholds is None or self._y_thresholds is None:
            raise RuntimeError("MulticlassIsotonicCalibrator precisa ser ajustado com fit() antes.")
        require_cuda()
        p = validate_probabilities(probs, atol=1e-6)
        columns = [interpolate_isotonic_cuda(p[:, c], self._x_thresholds[c], self._y_thresholds[c]) for c in range(3)]
        out = torch.as_tensor(np.column_stack(columns), dtype=torch.float64, device="cuda")
        original = torch.tensor(p, dtype=torch.float64, device="cuda")
        sums = out.sum(dim=1, keepdim=True)
        normalized = torch.where(sums > 1e-12, out / sums.clamp_min(1e-12), original)
        return BaseMatchModel.normalize_and_validate_proba(normalized.cpu().numpy())

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted or self._x_thresholds is None or self._y_thresholds is None:
            raise RuntimeError("MulticlassIsotonicCalibrator nao ajustado.")
        return {
            "method": "isotonic",
            "device": "cuda",
            "frozen": getattr(self, "_frozen", False),
            "classes": list(CANONICAL_CLASSES),
            "x_thresholds_by_class": [x.tolist() for x in self._x_thresholds],
            "y_thresholds_by_class": [y.tolist() for y in self._y_thresholds],
            "non_rank_preserving_note": ISOTONIC_NON_RANK_PRESERVING_NOTE,
            "note": CALIBRATION_NO_GUARANTEE_NOTE,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MulticlassIsotonicCalibrator:
        if tuple(payload.get("classes", CANONICAL_CLASSES)) != CANONICAL_CLASSES:
            raise ValueError("Classes do calibrador devem ser H/D/A.")
        cal = cls(x_thresholds_by_class=payload["x_thresholds_by_class"], y_thresholds_by_class=payload["y_thresholds_by_class"])
        cal._frozen = bool(payload.get("frozen", False))
        return cal


def calibrator_from_dict(payload: Mapping[str, Any]) -> BaseProbabilityCalibrator:
    """Reconstroi calibrador a partir do estado JSON serializado."""
    method = str(payload.get("method", "")).strip().lower()
    if method == "temperature":
        return TemperatureScaling.from_dict(payload)
    if method == "isotonic":
        return MulticlassIsotonicCalibrator.from_dict(payload)
    raise ValueError(f"Metodo de calibracao desconhecido no manifesto: {method!r}.")


@dataclass(frozen=True, slots=True)
class CalibrationMethodSelectionResult:
    """Resultado da selecao do metodo de calibracao em validacao interna pre-calibracao."""

    selected_method: CalibrationCandidate
    mean_log_loss_by_method: dict[str, float]
    n_splits_evaluated: int
    note: str
    selection_ids_sha256: str | None = None
    selection_end_utc: str | None = None
    calibration_cutoff_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_method": self.selected_method,
            "mean_log_loss_by_method": dict(self.mean_log_loss_by_method),
            "n_splits_evaluated": self.n_splits_evaluated,
            "note": self.note,
            "selection_ids_sha256": self.selection_ids_sha256,
            "selection_end_utc": self.selection_end_utc,
            "calibration_cutoff_utc": self.calibration_cutoff_utc,
        }


def select_calibration_method_internal(
    oof_df: pd.DataFrame,
    y_true: Sequence[str | int],
    probs: Sequence[Sequence[float]] | np.ndarray,
    *,
    candidates: Sequence[CalibrationCandidate] = ("temperature", "isotonic", "none"),
    forbidden_match_ids: Iterable[str] = (),
    forbidden_seasons: Iterable[int] = (2026,),
    calibration_cutoff_utc: datetime | None = None,
    n_splits: int = 3,
    min_train_rows: int = 20,
) -> CalibrationMethodSelectionResult:
    """Seleciona metodo de calibracao estritamente ANTES do bloco reservado de calibracao P1."""
    require_cuda()
    if calibration_cutoff_utc is None or not {"match_id", "season", "kickoff_utc"}.issubset(oof_df.columns):
        raise TemporalSplitError("Selecao exige IDs, temporadas, kickoffs e inicio do bloco reservado.")
    times = [datetime.fromisoformat(str(v)) for v in oof_df["kickoff_utc"]]
    if not times or any(t.tzinfo is None for t in times) or times != sorted(times):
        raise TemporalSplitError("Selecao exige kickoffs UTC ordenados.")
    if any(int(v) not in (2022, 2023, 2024, 2025) for v in oof_df["season"]):
        raise TemporalSplitError("Selecao limitada ao desenvolvimento 2022-2025.")
    if oof_df["match_id"].astype(str).duplicated().any():
        raise TemporalSplitError("IDs duplicados na selecao.")
    if not candidates or any(c not in ("temperature", "isotonic", "none") for c in candidates):
        raise ValueError("Candidatos de calibracao invalidos.")
    assert_pre_calibration_oof(
        oof_df,
        forbidden_match_ids=forbidden_match_ids,
        forbidden_seasons=forbidden_seasons,
        calibration_cutoff_utc=calibration_cutoff_utc,
    )
    provenance = {
        "selection_ids_sha256": hash_match_ids(oof_df["match_id"].astype(str)),
        "selection_end_utc": max(times).isoformat(),
        "calibration_cutoff_utc": calibration_cutoff_utc.isoformat(),
    }
    p = validate_probabilities(probs, n_expected=len(oof_df), atol=1e-6)
    y_idx = encode_labels(list(y_true))
    if len(y_idx) != len(oof_df):
        raise ValueError("Tamanho de y_true diverge de oof_df.")

    splits = build_meta_temporal_splits(
        oof_df, n_splits=n_splits, min_train_rows=min_train_rows
    )
    if not splits:
        return CalibrationMethodSelectionResult(
            selected_method="temperature",
            mean_log_loss_by_method={},
            n_splits_evaluated=0,
            **provenance,
            note="Splits internos insuficientes; usando padrao 'temperature'.",
        )

    losses_by_cand: dict[str, list[float]] = {c: [] for c in candidates}
    n_used = 0
    for tr_idx, va_idx in splits:
        if set(int(v) for v in np.unique(y_idx[tr_idx])) != {0, 1, 2}:
            continue
        n_used += 1
        for cand in candidates:
            if cand == "none":
                val_p = p[va_idx]
            elif cand == "temperature":
                cal = TemperatureScaling().fit(p[tr_idx], y_idx[tr_idx])
                val_p = cal.transform(p[va_idx])
            elif cand == "isotonic":
                cal = MulticlassIsotonicCalibrator().fit(p[tr_idx], y_idx[tr_idx])
                val_p = cal.transform(p[va_idx])
            else:
                raise ValueError(f"Candidato de calibracao invalido: {cand!r}.")
            losses_by_cand[cand].append(multiclass_log_loss(y_idx[va_idx], val_p))

    if n_used == 0:
        return CalibrationMethodSelectionResult(
            selected_method="temperature",
            mean_log_loss_by_method={},
            n_splits_evaluated=0,
            **provenance,
            note="Nenhum split interno conteve as 3 classes H/D/A; usando padrao 'temperature'.",
        )

    mean_scores = {c: float(np.mean(v)) for c, v in losses_by_cand.items() if v}
    # Desempate favorece 'temperature' (padrao)
    best_method: CalibrationCandidate = "temperature" if "temperature" in mean_scores else candidates[0]
    best_score = mean_scores[best_method]
    for cand in candidates:
        if cand in mean_scores and mean_scores[cand] < best_score - 1e-12:
            best_score = mean_scores[cand]
            best_method = cand

    return CalibrationMethodSelectionResult(
        selected_method=best_method,
        mean_log_loss_by_method=mean_scores,
        n_splits_evaluated=n_used,
        **provenance,
        note=CALIBRATION_NO_GUARANTEE_NOTE,
    )


@dataclass(frozen=True, slots=True)
class CalibrationFitResult:
    """Resultado do ajuste de calibracao no bloco reservado P1 e congelamento do bundle."""

    bundle: P1EnsembleBundle
    calibration_status: str
    calibration_method: str | None
    calibration_ids_sha256: str
    n_calibration_matches: int
    note: str


def fit_and_freeze_calibrated_bundle(
    *,
    bundle: P1EnsembleBundle,
    pre_calibration_train_ids: Iterable[str],
    calibration_match_ids: Sequence[str],
    calibration_seasons: Sequence[int],
    calibration_probs: Sequence[Sequence[float]] | np.ndarray,
    calibration_y_true: Sequence[str | int],
    selected_method: CalibrationCandidate = "temperature",
    expected_aux_xg_version: str | None = None,
    calibration_kickoffs_utc: Sequence[datetime | str],
    reserved_calibration_match_ids: Iterable[str],
    development_records: Sequence[TemporalMatchRecord] | None = None,
    selection_result: CalibrationMethodSelectionResult | None = None,
    block_on_missing_class: bool = False,
    seed: int = 42,
) -> CalibrationFitResult:
    """Ajusta calibrador EXCLUSIVAMENTE no bloco reservado P1 e congela o bundle (§14, R17)."""
    if bundle.manifest.frozen or getattr(bundle, "_calibration_locked", False):
        raise TemporalSplitError(
            "Bundle ja esta congelado (frozen=True). Recalibracao ou retreinamento apos "
            "congelamento exige novo bloco independente de calibracao."
        )

    require_cuda()
    train_ids = [str(m) for m in pre_calibration_train_ids]
    train_set = set(train_ids)
    cal_ids = [str(m) for m in calibration_match_ids]
    cal_set = set(cal_ids)
    if not cal_ids or len(cal_set) != len(cal_ids) or len(train_set) != len(train_ids):
        raise TemporalSplitError("Bloco de calibracao vazio ou IDs duplicados.")
    if len(calibration_seasons) != len(cal_ids) or any(int(v) != 2025 for v in calibration_seasons):
        raise TemporalSplitError("Calibracao exclusiva do bloco reservado final de 2025.")
    if set(str(v) for v in reserved_calibration_match_ids) != cal_set:
        raise TemporalSplitError("IDs de calibracao divergem do bloco reservado.")
    if hash_match_ids(train_ids) != bundle.manifest.pre_calibration_train_ids_sha256:
        raise TemporalSplitError("Hash dos IDs de treino diverge do manifesto P1.")
    if train_set & cal_set:
        raise TemporalSplitError("Sobreposicao proibida entre treino/OOF e calibracao.")
    times = [datetime.fromisoformat(v) if isinstance(v, str) else v for v in calibration_kickoffs_utc]
    if len(times) != len(cal_ids) or any(t.tzinfo is None or t.year != 2025 for t in times):
        raise TemporalSplitError("Calibracao exige kickoff UTC de cada partida reservada de 2025.")
    times = [t.astimezone(timezone.utc) for t in times]
    start_utc, end_utc = min(times), max(times)
    forecast_start = start_utc - timedelta(hours=bundle.manifest.cutoff_hours)
    if development_records is not None:
        if any(r.season >= 2026 for r in development_records):
            raise TemporalSplitError("2026 proibido nos registros de calibracao/desenvolvimento.")
        partition = WalkForwardHarness().partition(development_records)
        if partition.calibration_p1_ids != cal_set:
            raise TemporalSplitError("Calibracao diverge da particao final 20% de 2025.")
        records_by_id = {r.match_id: r for r in development_records}
        if any(records_by_id[mid].kickoff_utc != t for mid, t in zip(cal_ids, times, strict=True)):
            raise TemporalSplitError("Kickoffs de calibracao divergem dos registros de desenvolvimento.")
    aux = bundle.manifest.auxiliary_xg_manifest
    if aux is None or bundle.manifest.auxiliary_xg_files_sha256 is None:
        raise BundleCompatibilityError("§14 exige o bundle auxiliar real com hashes congelados.")
    if aux.get("regime") != "pre_p1_calibration" or aux.get("model_version") != bundle.manifest.xg_model_version:
        raise BundleCompatibilityError("§14 exige auxiliar pre_p1_calibration consistente.")
    if aux.get("calibration_cutoff") != bundle.manifest.auxiliary_xg_cutoff_utc:
        raise BundleCompatibilityError("Cutoff auxiliar diverge do artefato efetivo de xG.")
    if expected_aux_xg_version is not None and bundle.manifest.xg_model_version != expected_aux_xg_version:
        raise BundleCompatibilityError("Versao do xG auxiliar diverge da versao esperada.")
    from cbp.models.bundle import _validate_auxiliary
    if bundle._auxiliary_xg_bundle_dir is None:
        raise BundleCompatibilityError("Arquivos do auxiliar xG ausentes.")
    _validate_auxiliary(bundle._auxiliary_xg_bundle_dir, bundle.manifest)
    cutoffs = [bundle.manifest.cutoff_utc, bundle.manifest.auxiliary_xg_cutoff_utc, aux.get("calibration_cutoff")]
    cutoffs.extend(model.metadata.cutoff_utc for model in bundle.base_models.values())
    for value in cutoffs:
        if value is None:
            raise TemporalSplitError("Cutoff de treino/auxiliar ausente.")
        ts = datetime.fromisoformat(str(value))
        if ts.tzinfo is None or ts.astimezone(timezone.utc) >= forecast_start:
            raise TemporalSplitError("Treino/auxiliar deve anteceder o cutoff T-24h da calibracao.")
    if bundle.meta_learner.to_dict().get("train_oof_ids_sha256") != bundle.manifest.meta_oof_ids_sha256:
        raise TemporalSplitError("Hash dos IDs OOF do meta-aprendiz diverge do manifesto.")
    if selection_result is not None:
        if selection_result.selected_method != selected_method:
            raise TemporalSplitError("Metodo diverge da selecao interna congelada.")
        if (not selection_result.selection_ids_sha256 or not selection_result.selection_end_utc
                or datetime.fromisoformat(selection_result.selection_end_utc) >= forecast_start
                or selection_result.calibration_cutoff_utc != start_utc.isoformat()):
            raise TemporalSplitError("Selecao interna sem proveniencia anterior ao bloco reservado.")
    calibration_metadata = {
        "calibration_start_utc": start_utc.isoformat(),
        "calibration_end_utc": end_utc.isoformat(),
        "calibration_selection": selection_result.to_dict() if selection_result is not None else {
            "selected_method": selected_method, "note": "Padrao temperature predefinido; sem selecao no bloco reservado."
        },
    }
    if selection_result is None and selected_method != "temperature":
        raise TemporalSplitError("Metodo nao padrao exige resultado de selecao interna anterior.")

    p_cal = validate_probabilities(calibration_probs, n_expected=len(cal_ids), atol=1e-6)
    y_cal = encode_labels(list(calibration_y_true))
    if len(y_cal) != len(cal_ids):
        raise ValueError("Tamanho de calibration_y_true diverge de calibration_match_ids.")

    cal_hash = hash_match_ids(cal_ids)
    present_classes = set(int(v) for v in np.unique(y_cal))

    if present_classes != {0, 1, 2}:
        if block_on_missing_class:
            raise ValueError(
                f"Bloco de calibracao P1 nao contem todas as 3 classes H/D/A (presentes={sorted(present_classes)})."
            )
        frozen_bundle = bundle.with_calibration(
            calibrator=None,
            calibration_status="uncalibrated_missing_class",
            calibration_method=None,
            calibration_ids_sha256=cal_hash,
            calibration_seed=seed,
            freeze=True,
            **calibration_metadata,
        )
        return CalibrationFitResult(
            bundle=frozen_bundle,
            calibration_status="uncalibrated_missing_class",
            calibration_method=None,
            calibration_ids_sha256=cal_hash,
            n_calibration_matches=len(cal_ids),
            note="Bloco de calibracao sem todas as 3 classes H/D/A; bundle congelado sem calibrador.",
        )

    if selected_method == "none":
        frozen_bundle = bundle.with_calibration(
            calibrator=None,
            calibration_status="uncalibrated_selected_none",
            calibration_method="none",
            calibration_ids_sha256=cal_hash,
            calibration_seed=seed,
            freeze=True,
            **calibration_metadata,
        )
        return CalibrationFitResult(
            bundle=frozen_bundle,
            calibration_status="uncalibrated_selected_none",
            calibration_method="none",
            calibration_ids_sha256=cal_hash,
            n_calibration_matches=len(cal_ids),
            note="Metodo 'none' selecionado em validacao interna; bundle congelado sem calibrador.",
        )

    if selected_method == "temperature":
        calibrator: BaseProbabilityCalibrator = TemperatureScaling().fit(p_cal, y_cal)
    elif selected_method == "isotonic":
        calibrator = MulticlassIsotonicCalibrator().fit(p_cal, y_cal)
    else:
        raise ValueError(f"selected_method invalido: {selected_method!r}.")

    frozen_bundle = bundle.with_calibration(
        calibrator=calibrator,
        calibration_status="calibrated",
        calibration_method=calibrator.method_name,
        calibration_ids_sha256=cal_hash,
        calibration_seed=seed,
        freeze=True,
        **calibration_metadata,
    )
    return CalibrationFitResult(
        bundle=frozen_bundle,
        calibration_status="calibrated",
        calibration_method=calibrator.method_name,
        calibration_ids_sha256=cal_hash,
        n_calibration_matches=len(cal_ids),
        note=CALIBRATION_NO_GUARANTEE_NOTE,
    )


__all__ = [
    "BaseProbabilityCalibrator",
    "CALIBRATION_NO_GUARANTEE_NOTE",
    "CalibrationCandidate",
    "CalibrationFitResult",
    "CalibrationMethodSelectionResult",
    "DEFAULT_PROB_CLIP_EPS",
    "ISOTONIC_NON_RANK_PRESERVING_NOTE",
    "MulticlassIsotonicCalibrator",
    "TemperatureScaling",
    "calibrator_from_dict",
    "fit_and_freeze_calibrated_bundle",
    "select_calibration_method_internal",
]
