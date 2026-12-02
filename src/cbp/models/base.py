"""Contrato base de modelos preditivos (H/D/A) com schema, versao e cutoff persistidos (R12)."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from functools import wraps
from typing import Any

import numpy as np

from cbp.eval.metrics import CLASSES, validate_probabilities

CANONICAL_CLASSES: tuple[str, str, str] = CLASSES


def match_result_label(placar_m: int | None, placar_v: int | None) -> str:
    """Converte placar finalizado em rotulo canonico 'H', 'D' ou 'A'."""
    if placar_m is None or placar_v is None:
        raise ValueError("Placar incompleto (None) nao possui rotulo H/D/A.")
    if placar_m > placar_v:
        return "H"
    if placar_m == placar_v:
        return "D"
    return "A"


def compute_model_schema_hash(
    *,
    classes: Sequence[str],
    feature_schema: Sequence[str],
    cutoff_hours: int,
    xg_model_version: str | None = None,
) -> str:
    """Calcula SHA-256 deterministico do contrato de entrada/saida do modelo."""
    payload = {
        "classes": list(classes),
        "feature_schema": list(feature_schema),
        "cutoff_hours": int(cutoff_hours),
        "xg_model_version": xg_model_version,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class ModelArtifactMetadata:
    """Metadados persistidos com todo artefato de modelo para auditoria e compatibilidade."""

    model_name: str
    model_version: str
    classes: tuple[str, str, str]
    feature_schema: tuple[str, ...]
    schema_hash: str
    cutoff_utc: str
    cutoff_hours: int
    created_at: str
    hyperparameters: dict[str, Any]
    preprocessor_state: dict[str, Any] | None = None
    auxiliary_xg_cutoff_utc: str | None = None
    xg_model_version: str | None = None
    frozen: bool = False

    def __post_init__(self) -> None:
        if tuple(self.classes) != CANONICAL_CLASSES:
            raise ValueError(
                f"Ordem de classes deve ser {CANONICAL_CLASSES}; recebido {self.classes!r}."
            )
        if self.cutoff_hours < 0:
            raise ValueError("cutoff_hours deve ser >= 0.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "classes": list(self.classes),
            "feature_schema": list(self.feature_schema),
            "schema_hash": self.schema_hash,
            "cutoff_utc": self.cutoff_utc,
            "cutoff_hours": self.cutoff_hours,
            "created_at": self.created_at,
            "hyperparameters": dict(self.hyperparameters),
            "preprocessor_state": self.preprocessor_state,
            "auxiliary_xg_cutoff_utc": self.auxiliary_xg_cutoff_utc,
            "xg_model_version": self.xg_model_version,
            "frozen": self.frozen,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ModelArtifactMetadata:
        classes = tuple(str(c) for c in payload["classes"])
        if len(classes) != 3:
            raise ValueError(f"Esperadas 3 classes H/D/A; recebido {classes!r}.")
        return cls(
            model_name=str(payload["model_name"]),
            model_version=str(payload["model_version"]),
            classes=(classes[0], classes[1], classes[2]),
            feature_schema=tuple(str(c) for c in payload["feature_schema"]),
            schema_hash=str(payload["schema_hash"]),
            cutoff_utc=str(payload["cutoff_utc"]),
            cutoff_hours=int(payload["cutoff_hours"]),
            created_at=str(payload["created_at"]),
            hyperparameters=dict(payload.get("hyperparameters", {})),
            preprocessor_state=(
                dict(payload["preprocessor_state"])
                if payload.get("preprocessor_state") is not None
                else None
            ),
            auxiliary_xg_cutoff_utc=payload.get("auxiliary_xg_cutoff_utc"),
            xg_model_version=payload.get("xg_model_version"),
            frozen=bool(payload.get("frozen", False)),
        )


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class BaseMatchModel(ABC):
    """Interface comum de modelos de resultado de partida (P1: H/D/A)."""

    classes: tuple[str, str, str] = CANONICAL_CLASSES

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        fit = cls.__dict__.get("fit")
        if fit is not None and not getattr(fit, "__isabstractmethod__", False):
            @wraps(fit)
            def guarded_fit(self: BaseMatchModel, *args: Any, **fit_kwargs: Any) -> Any:
                meta = getattr(self, "_metadata", None)
                if getattr(self, "_fit_locked", False) or (meta is not None and meta.frozen):
                    raise RuntimeError("Modelo congelado: refit proibido; exige novo bundle e calibracao independente.")
                return fit(self, *args, **fit_kwargs)
            cls.fit = guarded_fit

    def freeze(self) -> None:
        """Bloqueia refit inclusive nas referencias expostas pelo bundle."""
        self._fit_locked = True
        if getattr(self, "_metadata", None) is not None:
            self._metadata = replace(self._metadata, frozen=True)


    @property
    @abstractmethod
    def metadata(self) -> ModelArtifactMetadata:
        """Retorna metadados imutaveis do modelo ajustado."""

    @abstractmethod
    def fit(
        self,
        X: Any,
        y: Sequence[str | int] | np.ndarray,
        *,
        cutoff_utc: str | None = None,
        cutoff_hours: int = 24,
        model_version: str | None = None,
        schema_hash: str | None = None,
        auxiliary_xg_cutoff_utc: str | None = None,
        xg_model_version: str | None = None,
    ) -> BaseMatchModel:
        """Ajusta modelo e preprocessador interno exclusivamente nos dados fornecidos."""

    @abstractmethod
    def predict_proba(self, X: Any) -> np.ndarray:
        """Retorna matriz (N, 3) de probabilidades na ordem canonica ('H', 'D', 'A')."""

    @abstractmethod
    def save(self, artifact_dir: Path | str) -> Path:
        """Persiste artefato do modelo, preprocessador e metadados sem pickle."""

    @classmethod
    @abstractmethod
    def load(cls, artifact_dir: Path | str) -> BaseMatchModel:
        """Recarrega modelo e preprocessador a partir de `artifact_dir`."""

    @staticmethod
    def normalize_and_validate_proba(probs: np.ndarray) -> np.ndarray:
        """Garante probabilidades finitas, nao negativas e somando 1.0 na ordem H/D/A."""
        arr = np.asarray(probs, dtype=np.float64)
        arr = np.clip(arr, 0.0, 1.0)
        row_sums = arr.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0.0):
            raise ValueError("Soma de probabilidades por linha deve ser > 0.")
        arr = arr / row_sums
        return validate_probabilities(arr)


__all__ = [
    "BaseMatchModel",
    "CANONICAL_CLASSES",
    "ModelArtifactMetadata",
    "compute_model_schema_hash",
    "match_result_label",
    "utc_now_iso",
]
