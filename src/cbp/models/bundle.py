"""Artefato completo de inferencia do ensemble P1 (`P1EnsembleBundle`, R16, §14).

Persiste sem pickle:
- Modelos base finais (`xgboost`, `dnn`, `lstm` ajustados estritamente ANTES do bloco
  reservado de calibracao P1) e seus respectivos preprocessadores/scalers.
- Meta-aprendiz (`StackedEnsemble` em JSON puro).
- Manifesto (`bundle_manifest.json`) com `classes=("H", "D", "A")`, `tabular_feature_schema`,
  `sequence_feature_names`, `sequence_length`, `feature_schema_hash`, `cutoff_utc`,
  `cutoff_hours`, `auxiliary_xg_cutoff_utc`, `xg_model_version`, `frozen`, e versoes de runtime.
- `predict_future_matches(feature_store, target_matches)` valida compatibilidade estrita
  (`BundleCompatibilityError`) e gera probabilidades H/D/A sem retreinar nenhum modelo.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import xgboost

from cbp.eval.metrics import validate_probabilities
from cbp.features.store import FeatureStore, FeatureStoreSnapshot
from cbp.features.tabular import TargetMatchSpec
from cbp.models.base import CANONICAL_CLASSES, BaseMatchModel, utc_now_iso
from cbp.models.dnn_model import TabularDNNModel
from cbp.models.lstm_model import SequenceLSTMModel
from cbp.models.oof import prob_columns_for_model
from cbp.models.stacking import StackedEnsemble
from cbp.models.xgboost_model import XGBoostMatchModel

BUNDLE_SCHEMA_VERSION: str = "1.0.0"


class BundleCompatibilityError(ValueError):
    """Erro levantado quando o FeatureStoreSnapshot diverge do contrato do bundle."""


def collect_runtime_versions() -> dict[str, str]:
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "scikit_learn": str(sklearn.__version__),
        "xgboost": str(xgboost.__version__),
        "torch": str(torch.__version__),
    }


@dataclass(frozen=True, slots=True)
class P1BundleManifest:
    """Manifesto imutavel do bundle de inferencia do ensemble P1 (H/D/A)."""

    schema_version: str
    bundle_version: str
    created_at: str
    classes: tuple[str, str, str]
    base_model_names: tuple[str, ...]
    base_model_types: dict[str, str]
    base_model_versions: dict[str, str]
    tabular_feature_schema: tuple[str, ...]
    sequence_feature_names: tuple[str, ...]
    sequence_length: int
    feature_schema_hash: str
    cutoff_utc: str
    cutoff_hours: int
    auxiliary_xg_cutoff_utc: str | None
    xg_model_version: str | None
    pre_calibration_train_ids_sha256: str
    meta_oof_ids_sha256: str
    frozen: bool
    runtime_versions: dict[str, str]
    meta_learner_state: dict[str, Any]

    def __post_init__(self) -> None:
        if tuple(self.classes) != CANONICAL_CLASSES:
            raise ValueError(f"Classes do bundle devem ser {CANONICAL_CLASSES}; recebido {self.classes!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_version": self.bundle_version,
            "created_at": self.created_at,
            "classes": list(self.classes),
            "base_model_names": list(self.base_model_names),
            "base_model_types": dict(self.base_model_types),
            "base_model_versions": dict(self.base_model_versions),
            "tabular_feature_schema": list(self.tabular_feature_schema),
            "sequence_feature_names": list(self.sequence_feature_names),
            "sequence_length": self.sequence_length,
            "feature_schema_hash": self.feature_schema_hash,
            "cutoff_utc": self.cutoff_utc,
            "cutoff_hours": self.cutoff_hours,
            "auxiliary_xg_cutoff_utc": self.auxiliary_xg_cutoff_utc,
            "xg_model_version": self.xg_model_version,
            "pre_calibration_train_ids_sha256": self.pre_calibration_train_ids_sha256,
            "meta_oof_ids_sha256": self.meta_oof_ids_sha256,
            "frozen": self.frozen,
            "runtime_versions": dict(self.runtime_versions),
            "meta_learner_state": dict(self.meta_learner_state),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> P1BundleManifest:
        classes = tuple(str(c) for c in payload["classes"])
        if classes != CANONICAL_CLASSES:
            raise ValueError(f"Classes invalidas no bundle: {classes!r}.")
        return cls(
            schema_version=str(payload["schema_version"]),
            bundle_version=str(payload["bundle_version"]),
            created_at=str(payload["created_at"]),
            classes=(classes[0], classes[1], classes[2]),
            base_model_names=tuple(str(m) for m in payload["base_model_names"]),
            base_model_types={str(k): str(v) for k, v in payload["base_model_types"].items()},
            base_model_versions={str(k): str(v) for k, v in payload["base_model_versions"].items()},
            tabular_feature_schema=tuple(str(c) for c in payload["tabular_feature_schema"]),
            sequence_feature_names=tuple(str(c) for c in payload["sequence_feature_names"]),
            sequence_length=int(payload["sequence_length"]),
            feature_schema_hash=str(payload["feature_schema_hash"]),
            cutoff_utc=str(payload["cutoff_utc"]),
            cutoff_hours=int(payload["cutoff_hours"]),
            auxiliary_xg_cutoff_utc=payload.get("auxiliary_xg_cutoff_utc"),
            xg_model_version=payload.get("xg_model_version"),
            pre_calibration_train_ids_sha256=str(payload["pre_calibration_train_ids_sha256"]),
            meta_oof_ids_sha256=str(payload["meta_oof_ids_sha256"]),
            frozen=bool(payload.get("frozen", False)),
            runtime_versions={str(k): str(v) for k, v in payload["runtime_versions"].items()},
            meta_learner_state=dict(payload["meta_learner_state"]),
        )


def _infer_model_type(model: BaseMatchModel) -> str:
    if isinstance(model, XGBoostMatchModel):
        return "xgboost"
    if isinstance(model, TabularDNNModel):
        return "dnn"
    if isinstance(model, SequenceLSTMModel):
        return "lstm"
    return model.metadata.model_name


def _load_base_model(model_type: str, model_dir: Path, *, device: str = "cuda") -> BaseMatchModel:
    if model_type == "xgboost":
        return XGBoostMatchModel.load(model_dir)
    if model_type == "dnn":
        return TabularDNNModel.load(model_dir, device=device)
    if model_type == "lstm":
        return SequenceLSTMModel.load(model_dir, device=device)
    raise ValueError(f"Tipo de modelo base nao suportado no bundle: {model_type!r}.")


class P1EnsembleBundle:
    """Bundle completo de inferencia P1 (modelos base + preprocessadores + meta-aprendiz)."""

    def __init__(
        self,
        *,
        base_models: Mapping[str, BaseMatchModel],
        meta_learner: StackedEnsemble,
        manifest: P1BundleManifest,
    ) -> None:
        if tuple(base_models.keys()) != manifest.base_model_names:
            raise ValueError(
                f"Nomes de modelos base {tuple(base_models.keys())} divergem do manifesto "
                f"{manifest.base_model_names}."
            )
        if tuple(meta_learner.model_names) != manifest.base_model_names:
            raise ValueError(
                f"Ordem de modelos no meta_learner {meta_learner.model_names} diverge do manifesto "
                f"{manifest.base_model_names}."
            )
        self._base_models: dict[str, BaseMatchModel] = dict(base_models)
        self._meta_learner: StackedEnsemble = meta_learner
        self._manifest: P1BundleManifest = manifest

    @property
    def manifest(self) -> P1BundleManifest:
        return self._manifest

    @property
    def base_models(self) -> Mapping[str, BaseMatchModel]:
        return self._base_models

    @property
    def meta_learner(self) -> StackedEnsemble:
        return self._meta_learner

    @classmethod
    def create(
        cls,
        *,
        base_models: Mapping[str, BaseMatchModel],
        meta_learner: StackedEnsemble,
        bundle_version: str,
        tabular_feature_schema: Sequence[str],
        sequence_feature_names: Sequence[str],
        sequence_length: int,
        feature_schema_hash: str,
        cutoff_utc: str,
        cutoff_hours: int,
        pre_calibration_train_ids_sha256: str,
        meta_oof_ids_sha256: str,
        auxiliary_xg_cutoff_utc: str | None = None,
        xg_model_version: str | None = None,
        frozen: bool = False,
    ) -> P1EnsembleBundle:
        names = tuple(str(k) for k in base_models.keys())
        manifest = P1BundleManifest(
            schema_version=BUNDLE_SCHEMA_VERSION,
            bundle_version=bundle_version,
            created_at=utc_now_iso(),
            classes=CANONICAL_CLASSES,
            base_model_names=names,
            base_model_types={n: _infer_model_type(base_models[n]) for n in names},
            base_model_versions={n: base_models[n].metadata.model_version for n in names},
            tabular_feature_schema=tuple(str(c) for c in tabular_feature_schema),
            sequence_feature_names=tuple(str(c) for c in sequence_feature_names),
            sequence_length=int(sequence_length),
            feature_schema_hash=str(feature_schema_hash),
            cutoff_utc=str(cutoff_utc),
            cutoff_hours=int(cutoff_hours),
            auxiliary_xg_cutoff_utc=auxiliary_xg_cutoff_utc,
            xg_model_version=xg_model_version,
            pre_calibration_train_ids_sha256=pre_calibration_train_ids_sha256,
            meta_oof_ids_sha256=meta_oof_ids_sha256,
            frozen=bool(frozen),
            runtime_versions=collect_runtime_versions(),
            meta_learner_state=meta_learner.to_dict(),
        )
        return cls(base_models=base_models, meta_learner=meta_learner, manifest=manifest)

    def save(self, artifact_dir: Path | str) -> Path:
        """Persiste todos os modelos base + meta-aprendiz + manifesto sem pickle."""
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_root = out_dir / "base_models"
        base_root.mkdir(parents=True, exist_ok=True)

        for name in self._manifest.base_model_names:
            self._base_models[name].save(base_root / name)

        (out_dir / "bundle_manifest.json").write_text(
            json.dumps(self._manifest.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load(cls, artifact_dir: Path | str, *, device: str = "cuda") -> P1EnsembleBundle:
        """Recarrega bundle completo sem pickle e sem retreinamento."""
        in_dir = Path(artifact_dir)
        manifest_raw = json.loads((in_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
        manifest = P1BundleManifest.from_dict(manifest_raw)

        base_models: dict[str, BaseMatchModel] = {}
        for name in manifest.base_model_names:
            m_type = manifest.base_model_types[name]
            base_models[name] = _load_base_model(m_type, in_dir / "base_models" / name, device=device)

        meta_learner = StackedEnsemble.from_dict(manifest.meta_learner_state)
        return cls(base_models=base_models, meta_learner=meta_learner, manifest=manifest)

    def validate_snapshot_compatibility(self, snapshot: FeatureStoreSnapshot) -> None:
        """Valida contrato completo do FeatureStoreSnapshot contra o manifesto do bundle."""
        sm = snapshot.metadata
        bm = self._manifest

        if sm.cutoff_hours != bm.cutoff_hours:
            raise BundleCompatibilityError(
                f"cutoff_hours incompativel: bundle={bm.cutoff_hours}, snapshot={sm.cutoff_hours}."
            )
        if sm.xg_model_version != bm.xg_model_version:
            raise BundleCompatibilityError(
                f"xg_model_version incompativel: bundle={bm.xg_model_version!r}, "
                f"snapshot={sm.xg_model_version!r}."
            )
        if tuple(sm.tabular_columns) != bm.tabular_feature_schema:
            raise BundleCompatibilityError(
                "tabular_feature_schema do snapshot diverge do schema congelado do bundle."
            )
        if tuple(sm.sequence_feature_names) != bm.sequence_feature_names:
            raise BundleCompatibilityError(
                "sequence_feature_names do snapshot diverge do schema congelado do bundle."
            )
        if sm.schema_hash != bm.feature_schema_hash:
            raise BundleCompatibilityError(
                f"feature_schema_hash incompativel: bundle={bm.feature_schema_hash}, "
                f"snapshot={sm.schema_hash}."
            )

    def predict_proba_from_snapshot(self, snapshot: FeatureStoreSnapshot) -> pd.DataFrame:
        """Executa inferencia de todos os modelos base + meta-aprendiz sobre `snapshot`."""
        self.validate_snapshot_compatibility(snapshot)
        match_ids = list(snapshot.tabular.index.astype(str))
        if list(snapshot.sequential.match_ids) != match_ids:
            raise BundleCompatibilityError(
                "Ordem de match_ids entre tabular e sequential no snapshot diverge."
            )

        base_prob_blocks: list[np.ndarray] = []
        base_prob_by_name: dict[str, np.ndarray] = {}
        for name in self._manifest.base_model_names:
            model = self._base_models[name]
            m_type = self._manifest.base_model_types[name]
            if m_type == "lstm":
                probs = model.predict_proba(snapshot.sequential)
            else:
                probs = model.predict_proba(snapshot.tabular)
            probs = validate_probabilities(probs, n_expected=len(match_ids), atol=1e-6)
            base_prob_by_name[name] = probs
            base_prob_blocks.append(probs)

        meta_X = np.hstack(base_prob_blocks)
        ensemble_probs = self._meta_learner.predict_proba(meta_X)

        out: dict[str, Any] = {
            "match_id": match_ids,
            "p_H": ensemble_probs[:, 0],
            "p_D": ensemble_probs[:, 1],
            "p_A": ensemble_probs[:, 2],
        }
        for name in self._manifest.base_model_names:
            c_h, c_d, c_a = prob_columns_for_model(name)
            p = base_prob_by_name[name]
            out[c_h] = p[:, 0]
            out[c_d] = p[:, 1]
            out[c_a] = p[:, 2]

        return pd.DataFrame(out)

    def predict_future_matches(
        self,
        feature_store: FeatureStore,
        target_matches: Sequence[TargetMatchSpec],
    ) -> pd.DataFrame:
        """Gera previsoes para partidas futuras sem placar/resultado usando `FeatureStore`."""
        snapshot = feature_store.build_all(target_matches)
        return self.predict_proba_from_snapshot(snapshot)


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "BundleCompatibilityError",
    "P1BundleManifest",
    "P1EnsembleBundle",
    "collect_runtime_versions",
]
