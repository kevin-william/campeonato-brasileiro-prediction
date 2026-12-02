"""Cache bruto local-first em gzip com snapshots imutaveis por hash e TTL (R03).

Arquitetura de armazenamento sob `cache_dir/<source>/`:
- `blobs/<sha256[:2]>/<sha256>.bin.gz`: payload bruto comprimido em gzip,
  enderecado por conteudo (SHA-256). Uma vez gravado, nunca e reescrito;
  reingestao com payload identico preserva bytes e mtime originais.
- `snapshots/<request_key>/<sha256>.meta.json`: metadados imutaveis do snapshot
  (hash, status HTTP, content_type, fetched_at, params sanitizados).
- `pointers/<request_key>.json`: ponteiro mutavel para a revisao corrente
  (content_hash atual, lista de revisoes, flag `finalized`).
- `checks/<request_key>.jsonl`: registro append-only das consultas de refresh
  (preserva historico de checagens mesmo quando o payload nao muda).

Seguranca e recuperacao:
- Parametros e cabecalhos sensiveis (Authorization, API keys, tokens) sao
  rejeitados/sanitizados e nunca entram em chaves, metadados ou arquivos em disco.
- Escritas de blobs, snapshots e ponteiros usam arquivo temporario + os.replace()
  atomico, permitindo retomada segura apos falha ou interrupcao.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cbp.domain import DomainValidationError, SourceId, validate_source_id

_SECRET_KEY_MARKERS = (
    "authorization",
    "api_key",
    "apikey",
    "api-key",
    "x-api-key",
    "token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "auth",
    "key",
)


class CacheError(RuntimeError):
    """Erro base do cache bruto."""


class SecretInCacheKeyError(CacheError):
    """Tentativa de incluir parametro ou cabecalho sensivel na chave do cache."""


def _is_secret_key(key: str) -> bool:
    normalized = key.strip().lower()
    if normalized in _SECRET_KEY_MARKERS:
        return True
    return any(
        marker in normalized
        for marker in ("authorization", "api_key", "apikey", "api-key", "token", "secret", "password", "cookie")
    )


def sanitize_cache_params(
    params: Mapping[str, Any] | None,
    *,
    reject_secrets: bool = True,
) -> dict[str, str]:
    """Normaliza parametros de consulta removendo ou rejeitando chaves sensiveis."""
    if not params:
        return {}
    clean: dict[str, str] = {}
    for raw_k, raw_v in sorted(params.items(), key=lambda item: str(item[0])):
        key = str(raw_k).strip()
        if not key:
            continue
        if _is_secret_key(key):
            if reject_secrets:
                raise SecretInCacheKeyError(
                    f"Parametro sensivel '{key}' nao pode ser persistido na chave de cache."
                )
            continue
        if raw_v is None:
            continue
        clean[key] = str(raw_v)
    return clean


def sanitize_endpoint(endpoint: str) -> str:
    """Normaliza endpoint removendo query string (evita vazar segredos em URLs)."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise DomainValidationError("Endpoint de cache deve ser string nao vazia.")
    parsed = urlsplit(endpoint.strip())
    if parsed.query:
        raise SecretInCacheKeyError(
            "Endpoint de cache nao deve conter query string embutida; passe params nao secretos separadamente."
        )
    path = parsed.path if parsed.scheme else endpoint.strip()
    return "/" + path.lstrip("/")


def _ensure_utc(value: datetime | None, now_fn: Callable[[], datetime]) -> datetime:
    dt = now_fn() if value is None else value
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise DomainValidationError("Timestamp de cache exige datetime timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _parse_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(target, encoded)


def compute_request_key(
    source: str | SourceId,
    endpoint: str,
    params: Mapping[str, Any] | None = None,
) -> tuple[SourceId, str, dict[str, str], str]:
    """Calcula chave deterministica (SHA-256) a partir de source, endpoint e params nao secretos."""
    source_id = validate_source_id(source)
    clean_endpoint = sanitize_endpoint(endpoint)
    clean_params = sanitize_cache_params(params, reject_secrets=True)
    canonical = json.dumps(
        {
            "source": str(source_id),
            "endpoint": clean_endpoint,
            "params": clean_params,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    request_key = hashlib.sha256(canonical).hexdigest()
    return source_id, clean_endpoint, clean_params, request_key


@dataclass(frozen=True, slots=True)
class SnapshotRecord:
    """Metadados imutaveis de um snapshot bruto enderecado por hash."""

    source: SourceId
    endpoint: str
    params: Mapping[str, str]
    request_key: str
    content_hash: str
    status_code: int
    fetched_at: datetime
    content_type: str | None
    byte_length: int
    blob_path: Path
    meta_path: Path


@dataclass(frozen=True, slots=True)
class RefreshCheckRecord:
    """Registro separado de consulta/checagem de atualizacao de um recurso."""

    checked_at: datetime
    content_hash: str
    status_code: int
    changed: bool
    finalized: bool


@dataclass(frozen=True, slots=True)
class CachedSnapshot:
    """Snapshot carregado do cache com payload descomprimido e metadados."""

    source: SourceId
    endpoint: str
    params: Mapping[str, str]
    request_key: str
    content_hash: str
    status_code: int
    fetched_at: datetime
    last_checked_at: datetime
    content_type: str | None
    finalized: bool
    body: bytes
    blob_path: Path
    meta_path: Path
    pointer_path: Path
    changed: bool = False
    revisions: tuple[str, ...] = ()


class RawCache:
    """Cache bruto local-first em gzip com snapshots imutaveis por hash e TTL."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._root = Path(cache_dir).expanduser().resolve()
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    @property
    def root(self) -> Path:
        return self._root

    def _blob_path(self, source: SourceId, content_hash: str) -> Path:
        return self._root / str(source) / "blobs" / content_hash[:2] / f"{content_hash}.bin.gz"

    def _meta_path(self, source: SourceId, request_key: str, content_hash: str) -> Path:
        return self._root / str(source) / "snapshots" / request_key / f"{content_hash}.meta.json"

    def _pointer_path(self, source: SourceId, request_key: str) -> Path:
        return self._root / str(source) / "pointers" / f"{request_key}.json"

    def _checks_path(self, source: SourceId, request_key: str) -> Path:
        return self._root / str(source) / "checks" / f"{request_key}.jsonl"

    def put(
        self,
        source: str | SourceId,
        endpoint: str,
        body: bytes,
        status_code: int,
        *,
        params: Mapping[str, Any] | None = None,
        content_type: str | None = None,
        finalized: bool = False,
        fetched_at: datetime | None = None,
        force_update_finalized: bool = False,
    ) -> CachedSnapshot:
        """Persiste payload bruto em gzip por hash, preservando bytes/mtime se igual.

        Se o payload for identico ao snapshot existente, o arquivo `.bin.gz` e o
        `.meta.json` nao sao reescritos (preservando bytes e mtime); a checagem de
        refresh e registrada separadamente em `checks/<request_key>.jsonl`.
        """
        if not isinstance(body, (bytes, bytearray)):
            raise TypeError("body deve ser bytes.")
        raw_bytes = bytes(body)
        source_id, clean_endpoint, clean_params, request_key = compute_request_key(
            source, endpoint, params
        )
        ts = _ensure_utc(fetched_at, self._now_fn)
        content_hash = hashlib.sha256(raw_bytes).hexdigest()

        blob_path = self._blob_path(source_id, content_hash)
        meta_path = self._meta_path(source_id, request_key, content_hash)
        pointer_path = self._pointer_path(source_id, request_key)

        existing_pointer: dict[str, Any] | None = None
        if pointer_path.exists():
            existing_pointer = json.loads(pointer_path.read_text(encoding="utf-8"))

        # Protege snapshots finalizados contra sobrescrita acidental de ponteiro
        if (
            existing_pointer is not None
            and existing_pointer.get("finalized") is True
            and existing_pointer.get("content_hash") != content_hash
            and not force_update_finalized
        ):
            raise CacheError(
                f"Snapshot finalizado '{source_id}:{clean_endpoint}' ({request_key[:12]}) "
                "e imutavel; passe force_update_finalized=True apenas para revisao explicita."
            )

        # 1. Blob gzip enderecado por conteudo: nunca reescreve se ja existir
        if not blob_path.exists():
            compressed = gzip.compress(raw_bytes, mtime=0)
            _atomic_write_bytes(blob_path, compressed)

        # 2. Metadados imutaveis do snapshot: nunca reescreve se ja existir
        if not meta_path.exists():
            meta_payload = {
                "source": str(source_id),
                "endpoint": clean_endpoint,
                "params": clean_params,
                "request_key": request_key,
                "content_hash": content_hash,
                "status_code": int(status_code),
                "content_type": content_type,
                "byte_length": len(raw_bytes),
                "fetched_at": _format_utc(ts),
            }
            _atomic_write_json(meta_path, meta_payload)
        else:
            meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))

        # 3. Ponteiro corrente: so reescreve quando ha novo hash ou transicao de finalized
        changed = existing_pointer is None or existing_pointer.get("content_hash") != content_hash
        revisions: list[str] = list(existing_pointer.get("revisions", [])) if existing_pointer else []
        if content_hash not in revisions:
            revisions.append(content_hash)

        effective_finalized = bool(
            finalized or (existing_pointer is not None and existing_pointer.get("finalized") is True)
        )
        pointer_needs_write = (
            existing_pointer is None
            or changed
            or bool(existing_pointer.get("finalized")) != effective_finalized
        )
        if pointer_needs_write:
            pointer_payload = {
                "source": str(source_id),
                "endpoint": clean_endpoint,
                "params": clean_params,
                "request_key": request_key,
                "content_hash": content_hash,
                "status_code": int(status_code),
                "content_type": content_type,
                "finalized": effective_finalized,
                "fetched_at": meta_payload["fetched_at"],
                "revisions": revisions,
            }
            _atomic_write_json(pointer_path, pointer_payload)

        # 4. Registro separado da consulta de atualizacao (sempre preservando mtime do blob)
        self._append_refresh_check(
            source_id,
            request_key,
            RefreshCheckRecord(
                checked_at=ts,
                content_hash=content_hash,
                status_code=int(status_code),
                changed=changed,
                finalized=effective_finalized,
            ),
        )

        return CachedSnapshot(
            source=source_id,
            endpoint=clean_endpoint,
            params=clean_params,
            request_key=request_key,
            content_hash=content_hash,
            status_code=int(status_code),
            fetched_at=_parse_utc(meta_payload["fetched_at"]),
            last_checked_at=ts,
            content_type=meta_payload.get("content_type"),
            finalized=effective_finalized,
            body=raw_bytes,
            blob_path=blob_path,
            meta_path=meta_path,
            pointer_path=pointer_path,
            changed=changed,
            revisions=tuple(revisions),
        )

    def _append_refresh_check(
        self,
        source: SourceId,
        request_key: str,
        record: RefreshCheckRecord,
    ) -> None:
        checks_path = self._checks_path(source, request_key)
        checks_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            {
                "checked_at": _format_utc(record.checked_at),
                "content_hash": record.content_hash,
                "status_code": record.status_code,
                "changed": record.changed,
                "finalized": record.finalized,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        with checks_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def list_refresh_checks(
        self,
        source: str | SourceId,
        endpoint: str,
        params: Mapping[str, Any] | None = None,
    ) -> tuple[RefreshCheckRecord, ...]:
        """Retorna todas as consultas de atualizacao registradas para a chave."""
        source_id, _, _, request_key = compute_request_key(source, endpoint, params)
        checks_path = self._checks_path(source_id, request_key)
        if not checks_path.exists():
            return ()
        records: list[RefreshCheckRecord] = []
        for raw_line in checks_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            records.append(
                RefreshCheckRecord(
                    checked_at=_parse_utc(item["checked_at"]),
                    content_hash=item["content_hash"],
                    status_code=int(item["status_code"]),
                    changed=bool(item["changed"]),
                    finalized=bool(item["finalized"]),
                )
            )
        return tuple(records)

    def get(
        self,
        source: str | SourceId,
        endpoint: str,
        params: Mapping[str, Any] | None = None,
    ) -> CachedSnapshot | None:
        """Retorna o snapshot apontado pelo ponteiro corrente, independente de TTL."""
        source_id, clean_endpoint, clean_params, request_key = compute_request_key(
            source, endpoint, params
        )
        pointer_path = self._pointer_path(source_id, request_key)
        if not pointer_path.exists():
            return None

        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        content_hash = pointer["content_hash"]
        blob_path = self._blob_path(source_id, content_hash)
        meta_path = self._meta_path(source_id, request_key, content_hash)
        if not blob_path.exists():
            raise CacheError(
                f"Blob ausente para ponteiro '{source_id}:{clean_endpoint}' (hash={content_hash})."
            )

        body = gzip.decompress(blob_path.read_bytes())
        actual_hash = hashlib.sha256(body).hexdigest()
        if actual_hash != content_hash:
            raise CacheError(
                f"Corrupcao detectada no blob {blob_path}: esperado {content_hash}, obtido {actual_hash}."
            )

        fetched_at = _parse_utc(pointer["fetched_at"])
        checks = self.list_refresh_checks(source_id, clean_endpoint, clean_params)
        last_checked_at = checks[-1].checked_at if checks else fetched_at

        return CachedSnapshot(
            source=source_id,
            endpoint=clean_endpoint,
            params=clean_params,
            request_key=request_key,
            content_hash=content_hash,
            status_code=int(pointer["status_code"]),
            fetched_at=fetched_at,
            last_checked_at=last_checked_at,
            content_type=pointer.get("content_type"),
            finalized=bool(pointer.get("finalized", False)),
            body=body,
            blob_path=blob_path,
            meta_path=meta_path,
            pointer_path=pointer_path,
            changed=False,
            revisions=tuple(pointer.get("revisions", (content_hash,))),
        )

    def get_if_fresh(
        self,
        source: str | SourceId,
        endpoint: str,
        params: Mapping[str, Any] | None = None,
        *,
        ttl_seconds: float | None = None,
        force_refresh: bool = False,
        now: datetime | None = None,
    ) -> CachedSnapshot | None:
        """Retorna snapshot se ainda valido sob TTL; snapshots finalizados nao expiram."""
        if force_refresh:
            return None
        snapshot = self.get(source, endpoint, params)
        if snapshot is None:
            return None
        if snapshot.finalized:
            return snapshot
        if ttl_seconds is None:
            return snapshot
        current = _ensure_utc(now, self._now_fn)
        age = (current - snapshot.last_checked_at).total_seconds()
        if age >= ttl_seconds:
            return None
        return snapshot

    def get_by_hash(self, source: str | SourceId, content_hash: str) -> bytes:
        """Le e valida um snapshot historico imutavel diretamente pelo seu SHA-256."""
        source_id = validate_source_id(source)
        blob_path = self._blob_path(source_id, content_hash)
        if not blob_path.exists():
            raise CacheError(f"Snapshot '{source_id}:{content_hash}' nao encontrado no cache.")
        body = gzip.decompress(blob_path.read_bytes())
        actual_hash = hashlib.sha256(body).hexdigest()
        if actual_hash != content_hash:
            raise CacheError(
                f"Integridade violada para '{source_id}:{content_hash}': obtido {actual_hash}."
            )
        return body

    def list_revisions(
        self,
        source: str | SourceId,
        endpoint: str,
        params: Mapping[str, Any] | None = None,
    ) -> tuple[SnapshotRecord, ...]:
        """Lista todas as revisoes imutaveis preservadas para uma mesma requisicao."""
        source_id, clean_endpoint, clean_params, request_key = compute_request_key(
            source, endpoint, params
        )
        pointer_path = self._pointer_path(source_id, request_key)
        if not pointer_path.exists():
            return ()
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        records: list[SnapshotRecord] = []
        for content_hash in pointer.get("revisions", ()):
            meta_path = self._meta_path(source_id, request_key, content_hash)
            blob_path = self._blob_path(source_id, content_hash)
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            records.append(
                SnapshotRecord(
                    source=source_id,
                    endpoint=clean_endpoint,
                    params=clean_params,
                    request_key=request_key,
                    content_hash=content_hash,
                    status_code=int(meta["status_code"]),
                    fetched_at=_parse_utc(meta["fetched_at"]),
                    content_type=meta.get("content_type"),
                    byte_length=int(meta["byte_length"]),
                    blob_path=blob_path,
                    meta_path=meta_path,
                )
            )
        return tuple(records)

    def cleanup_orphans(self) -> int:
        """Remove arquivos `.tmp` orfaos de execucoes interrompidas para retomada limpa."""
        if not self._root.exists():
            return 0
        removed = 0
        for tmp_file in self._root.rglob("*.tmp"):
            if tmp_file.is_file():
                tmp_file.unlink()
                removed += 1
        return removed


__all__ = [
    "CacheError",
    "CachedSnapshot",
    "RawCache",
    "RefreshCheckRecord",
    "SecretInCacheKeyError",
    "SnapshotRecord",
    "compute_request_key",
    "sanitize_cache_params",
    "sanitize_endpoint",
]
