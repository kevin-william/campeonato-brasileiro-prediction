"""Overrides manuais versionados e auditaveis para resolucao de identidade (R07)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from cbp.domain import DomainValidationError, EntityType, SourceId, validate_source_id
from cbp.store.repository import ExternalRefOverrideRecord, StoreRepository

OVERRIDES_SCHEMA_VERSION = "1.0.0"


def _require_utc(dt: datetime) -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise DomainValidationError("OverrideEntry.created_at exige datetime timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class OverrideEntry:
    """Entrada versionada de override manual (autor, motivo, timestamp UTC)."""

    entity_type: EntityType
    source: SourceId
    external_id: str
    target_entity_id: str
    author: str
    reason: str
    created_at: datetime
    version: str = OVERRIDES_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.entity_type, EntityType):
            raise DomainValidationError("entity_type deve ser EntityType.")
        object.__setattr__(self, "source", validate_source_id(self.source))
        for attr in ("external_id", "target_entity_id", "author", "reason", "version"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise DomainValidationError(f"Campo OverrideEntry.{attr} deve ser string nao vazia.")
            object.__setattr__(self, attr, val.strip())
        object.__setattr__(self, "created_at", _require_utc(self.created_at))

    @property
    def lookup_key(self) -> tuple[EntityType, SourceId, str]:
        return (self.entity_type, self.source, self.external_id)

    def to_dict(self) -> dict[str, str]:
        return {
            "version": self.version,
            "entity_type": self.entity_type.value,
            "source": str(self.source),
            "external_id": self.external_id,
            "target_entity_id": self.target_entity_id,
            "author": self.author,
            "reason": self.reason,
            "created_at": self.created_at.astimezone(timezone.utc).isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> OverrideEntry:
        raw_dt = data["created_at"]
        if raw_dt.endswith("Z"):
            raw_dt = raw_dt[:-1] + "+00:00"
        return cls(
            version=str(data.get("version", OVERRIDES_SCHEMA_VERSION)),
            entity_type=EntityType(data["entity_type"]),
            source=SourceId(data["source"]),
            external_id=str(data["external_id"]),
            target_entity_id=str(data["target_entity_id"]),
            author=str(data["author"]),
            reason=str(data["reason"]),
            created_at=datetime.fromisoformat(raw_dt),
        )


class OverrideRegistry:
    """Registro versionado de overrides manuais com persistencia JSON e replay no SQLite."""

    def __init__(
        self,
        entries: Iterable[OverrideEntry] = (),
        *,
        schema_version: str = OVERRIDES_SCHEMA_VERSION,
    ) -> None:
        self._schema_version = schema_version
        self._entries: list[OverrideEntry] = []
        self._latest_by_key: dict[tuple[EntityType, SourceId, str], OverrideEntry] = {}
        for entry in entries:
            self.add(entry)

    @property
    def schema_version(self) -> str:
        return self._schema_version

    def add(self, entry: OverrideEntry) -> None:
        if not isinstance(entry, OverrideEntry):
            raise DomainValidationError("OverrideRegistry exige OverrideEntry.")
        self._entries.append(entry)
        prev = self._latest_by_key.get(entry.lookup_key)
        if prev is None or entry.created_at >= prev.created_at:
            self._latest_by_key[entry.lookup_key] = entry

    def lookup(
        self,
        entity_type: EntityType,
        source: str | SourceId,
        external_id: str,
    ) -> OverrideEntry | None:
        return self._latest_by_key.get((entity_type, validate_source_id(source), external_id.strip()))

    def all_entries(self) -> tuple[OverrideEntry, ...]:
        return tuple(
            sorted(
                self._entries,
                key=lambda e: (e.created_at, e.entity_type.value, str(e.source), e.external_id),
            )
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self._schema_version,
            "overrides": [entry.to_dict() for entry in self.all_entries()],
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> OverrideRegistry:
        source_path = Path(path).expanduser().resolve()
        if not source_path.exists():
            return cls()
        raw = json.loads(source_path.read_text(encoding="utf-8"))
        schema_version = str(raw.get("schema_version", OVERRIDES_SCHEMA_VERSION))
        entries = [OverrideEntry.from_dict(item) for item in raw.get("overrides", [])]
        return cls(entries, schema_version=schema_version)

    def replay_to_repository(self, repository: StoreRepository) -> tuple[ExternalRefOverrideRecord, ...]:
        """Reaplica todos os overrides registrados de forma idempotente no StoreRepository."""
        applied: list[ExternalRefOverrideRecord] = []
        existing_records = repository.list_external_ref_overrides()
        existing_fingerprints = {
            (
                rec.entity_type,
                rec.source,
                rec.external_id,
                rec.new_entity_id,
                rec.author,
                rec.reason,
                rec.created_at,
            )
            for rec in existing_records
        }
        for entry in self.all_entries():
            fingerprint = (
                entry.entity_type,
                entry.source,
                entry.external_id,
                entry.target_entity_id,
                entry.author,
                entry.reason,
                entry.created_at,
            )
            if fingerprint in existing_fingerprints:
                continue
            record = repository.apply_external_ref_override(
                entity_type=entry.entity_type,
                source=entry.source,
                external_id=entry.external_id,
                new_entity_id=entry.target_entity_id,
                author=entry.author,
                reason=entry.reason,
                created_at=entry.created_at,
            )
            applied.append(record)
            existing_fingerprints.add(fingerprint)
        return tuple(applied)

    def __len__(self) -> int:
        return len(self._entries)


__all__ = [
    "OVERRIDES_SCHEMA_VERSION",
    "OverrideEntry",
    "OverrideRegistry",
]
