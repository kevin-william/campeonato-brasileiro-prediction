"""Gerenciador de conexao SQLite, PRAGMAs (FK/WAL) e transacoes atomicas (R06).

Contratos:
- `PRAGMA foreign_keys = ON` obrigatorio em toda conexao.
- `PRAGMA journal_mode = WAL` para bancos em disco (em `:memory:`, SQLite usa `memory`).
- Controle transacional explicito (`isolation_level=None`) com `BEGIN IMMEDIATE`
  no nivel raiz e `SAVEPOINT` para transacoes aninhadas.
- `match_transaction(match_id)` garante atomicidade por partida, revertendo
  completamente qualquer falha parcial.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cbp.store.schema import (
    DDL_STATEMENTS,
    INDEX_STATEMENTS,
    SCHEMA_VERSION,
    VIEW_STATEMENTS,
)


class StoreError(Exception):
    """Erro base da camada de persistencia."""


class StoreIntegrityError(StoreError):
    """Violacao de constraint, FK ou invariante de persistencia."""


class UnresolvedEntityError(StoreIntegrityError):
    """Tentativa de gravar referencia a entidade interna inexistente/nao resolvida."""


class TransactionError(StoreError):
    """Erro no ciclo de vida transacional."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteDatabase:
    """Conexao SQLite configurada com FK, WAL e transacoes atomicas por partida."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        busy_timeout_ms: int = 5000,
        auto_initialize: bool = True,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self._db_path: Path | None = None if self._is_memory else Path(db_path).resolve()
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._conn: sqlite3.Connection | None = None
        self._tx_depth = 0
        self._savepoint_seq = 0
        self._active_match_tx: str | None = None

        if auto_initialize:
            self.initialize_schema()

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    @property
    def is_memory(self) -> bool:
        return self._is_memory

    @property
    def in_transaction(self) -> bool:
        return self._tx_depth > 0

    @property
    def active_match_id(self) -> str | None:
        return self._active_match_tx

    def connect(self) -> sqlite3.Connection:
        """Retorna a conexao ativa, abrindo e configurando PRAGMAs sob demanda."""
        if self._conn is not None:
            return self._conn

        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            target: str | Path = self._db_path
        else:
            target = ":memory:"

        conn = sqlite3.connect(
            target,
            isolation_level=None,
            detect_types=0,
        )
        conn.row_factory = sqlite3.Row

        conn.execute("PRAGMA foreign_keys = ON;")
        fk_enabled = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
        if fk_enabled != 1:
            conn.close()
            raise StoreError("Nao foi possivel ativar PRAGMA foreign_keys = ON no SQLite.")

        conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms};")
        if not self._is_memory:
            journal_mode = str(conn.execute("PRAGMA journal_mode = WAL;").fetchone()[0]).lower()
            if journal_mode != "wal":
                conn.close()
                raise StoreError(
                    f"Esperado PRAGMA journal_mode = wal, obtido {journal_mode!r}."
                )
            conn.execute("PRAGMA synchronous = NORMAL;")

        self._conn = conn
        return conn

    def close(self) -> None:
        """Fecha a conexao SQLite ativa."""
        if self._conn is not None:
            if self._tx_depth > 0:
                try:
                    self._conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                self._tx_depth = 0
                self._active_match_tx = None
            self._conn.close()
            self._conn = None

    def __enter__(self) -> SQLiteDatabase:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def initialize_schema(self) -> None:
        """Aplica DDL, indices e views idempotentemente e registra versao do schema."""
        conn = self.connect()
        with self.transaction():
            for stmt in DDL_STATEMENTS:
                conn.execute(stmt)
            for stmt in INDEX_STATEMENTS:
                conn.execute(stmt)
            for stmt in VIEW_STATEMENTS:
                conn.execute(stmt)
            now = _utc_now_iso()
            conn.execute(
                """
                INSERT INTO schema_metadata (key, value, updated_at)
                VALUES ('schema_version', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (SCHEMA_VERSION, now),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO schema_metadata (key, value, updated_at)
                VALUES ('created_at', ?, ?)
                """,
                (now, now),
            )

    def recreate(self) -> None:
        """Recria o banco SQLite do zero (dev/rebuild a partir de snapshots brutos).

        Remove apenas os arquivos do banco SQLite (`.sqlite`, `-wal`, `-shm`) e
        reaplica o schema limpo. Nunca apaga snapshots brutos em disco.
        """
        self.close()
        if self._db_path is not None:
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(f"{self._db_path}{suffix}")
                if candidate.exists():
                    candidate.unlink()
        self.initialize_schema()

    def pragma_status(self) -> dict[str, Any]:
        """Inspeciona o estado real dos PRAGMAs e da versao de schema na conexao."""
        conn = self.connect()
        fk = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
        jm = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        row = conn.execute(
            "SELECT value FROM schema_metadata WHERE key = 'schema_version'"
        ).fetchone()
        version = str(row["value"]) if row is not None else None
        return {
            "foreign_keys": bool(fk),
            "journal_mode": jm,
            "schema_version": version,
        }

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Context manager transacional atomico com suporte a SAVEPOINT aninhado."""
        conn = self.connect()
        if self._tx_depth == 0:
            conn.execute("BEGIN IMMEDIATE;")
            self._tx_depth = 1
            try:
                yield conn
            except BaseException:
                try:
                    conn.execute("ROLLBACK;")
                finally:
                    self._tx_depth = 0
                raise
            else:
                conn.execute("COMMIT;")
                self._tx_depth = 0
        else:
            self._savepoint_seq += 1
            sp_name = f"cbp_sp_{self._savepoint_seq}"
            conn.execute(f"SAVEPOINT {sp_name};")
            self._tx_depth += 1
            try:
                yield conn
            except BaseException:
                try:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name};")
                    conn.execute(f"RELEASE SAVEPOINT {sp_name};")
                finally:
                    self._tx_depth -= 1
                raise
            else:
                conn.execute(f"RELEASE SAVEPOINT {sp_name};")
                self._tx_depth -= 1

    @contextmanager
    def match_transaction(self, match_id: str) -> Iterator[sqlite3.Connection]:
        """Context manager de transacao atomica escopada a uma partida especifica.

        Qualquer erro durante a gravacao de entidades, estatisticas, eventos, chutes
        ou derivacoes da partida reverte integralmente o bloco.
        """
        if not isinstance(match_id, str) or not match_id.strip():
            raise TransactionError("match_id obrigatorio para match_transaction.")
        norm_match_id = match_id.strip()
        prev_match_id = self._active_match_tx
        self._active_match_tx = norm_match_id
        try:
            with self.transaction() as conn:
                yield conn
        finally:
            self._active_match_tx = prev_match_id


__all__ = [
    "SQLiteDatabase",
    "StoreError",
    "StoreIntegrityError",
    "TransactionError",
    "UnresolvedEntityError",
]
