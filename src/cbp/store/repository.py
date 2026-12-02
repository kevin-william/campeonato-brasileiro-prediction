"""Repositorio SQLite idempotente, consultas com politica injetada e export Parquet (R06).

Responsabilidades:
- Persistencia idempotente (upsert) das 12 entidades fechadas do dominio + PlayerAppearance.
- Historico de snapshots brutos por revisoes (`raw_snapshots`), sem perder revisoes antigas.
- Overrides auditaveis de `ExternalRef` (`external_ref_overrides`) com autor/motivo/timestamp.
- Reprocessamento atomico de parser por partida invalidando/removendo derivacoes obsoletas.
- Versionamento de parser, modelos de xG e previsoes xG (`xg_predictions`) sem nunca
  sobrescrever previsoes OOF (`is_oof=True`) com previsoes de ajuste final (`is_oof=False`).
- Consultas resolvidas recebendo `SourcePolicy` unica por injecao (zero politica embutida).
- Exportacao reproduzivel para Parquet (PyArrow) preservando tipos, proveniencia, versoes e contagens.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from cbp.composition.source_policy import (
    MergedMetricResult,
    MetricFamily,
    MetricObservation,
    SourcePolicy,
)
from cbp.domain import (
    BodyKind,
    Competition,
    CompetitionStatus,
    CompetitionType,
    DomainValidationError,
    EntityType,
    ExternalRef,
    FieldProvenance,
    IdentityMethod,
    Lineup,
    MarketOdds,
    Match,
    MatchEvent,
    MatchEventType,
    MatchSide,
    MatchStatus,
    MatchVenueMode,
    MetricRegistry,
    MetricScope,
    OddsType,
    Player,
    PlayerAppearance,
    PlayerMatchStat,
    PlayerRole,
    Shot,
    ShotResult,
    ShotZone,
    SourceId,
    Team,
    TeamAlias,
    TeamMatchStat,
    ValidityStatus,
    validate_source_id,
)
from cbp.store.db import (
    SQLiteDatabase,
    StoreIntegrityError,
    UnresolvedEntityError,
)
from cbp.store.schema import ENTITY_TYPE_TABLES, SCHEMA_VERSION


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DomainValidationError(f"Campo '{field_name}' deve ser string nao vazia.")
    return value.strip()


def _optional_non_empty(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty(value, field_name)


def _require_utc(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise DomainValidationError(
            f"Campo '{field_name}' exige datetime timezone-aware (UTC)."
        )
    return value.astimezone(timezone.utc)


def _optional_utc(value: datetime | None, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _require_utc(value, field_name)


def _dt_to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat()


def _iso_to_dt(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def _date_to_iso(value: date | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def _iso_to_date(value: str | None) -> date | None:
    if value is None:
        return None
    return date.fromisoformat(value)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class RawSnapshotRecord:
    """Metadados de revisao de snapshot bruto (preserva revisoes imutaveis por hash)."""

    source: SourceId
    endpoint: str
    resource_key: str
    content_hash: str
    storage_path: str
    fetched_at: datetime
    http_status: int | None = None
    match_id: str | None = None
    payload_bytes: int | None = None
    metadata: Mapping[str, Any] | None = None
    revision: int | None = None
    snapshot_id: int | None = None
    last_checked_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "endpoint", _require_non_empty(self.endpoint, "endpoint"))
        object.__setattr__(self, "resource_key", _require_non_empty(self.resource_key, "resource_key"))
        object.__setattr__(self, "content_hash", _require_non_empty(self.content_hash, "content_hash"))
        object.__setattr__(self, "storage_path", _require_non_empty(self.storage_path, "storage_path"))
        fetched = _require_utc(self.fetched_at, "fetched_at")
        object.__setattr__(self, "fetched_at", fetched)
        checked = _optional_utc(self.last_checked_at, "last_checked_at") or fetched
        object.__setattr__(self, "last_checked_at", checked)
        object.__setattr__(self, "match_id", _optional_non_empty(self.match_id, "match_id"))
        if self.http_status is not None:
            if isinstance(self.http_status, bool) or not isinstance(self.http_status, int) or not (100 <= self.http_status <= 599):
                raise DomainValidationError("http_status deve ser inteiro HTTP valido (100..599).")
        if self.payload_bytes is not None:
            if isinstance(self.payload_bytes, bool) or not isinstance(self.payload_bytes, int) or self.payload_bytes < 0:
                raise DomainValidationError("payload_bytes deve ser inteiro >= 0.")


@dataclass(frozen=True, slots=True)
class ExternalRefOverrideRecord:
    """Registro auditavel de override manual de ExternalRef."""

    entity_type: EntityType
    source: SourceId
    external_id: str
    new_entity_id: str
    author: str
    reason: str
    created_at: datetime
    previous_entity_id: str | None = None
    override_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.entity_type, EntityType):
            raise DomainValidationError("entity_type deve ser EntityType.")
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_id", _require_non_empty(self.external_id, "external_id"))
        object.__setattr__(self, "new_entity_id", _require_non_empty(self.new_entity_id, "new_entity_id"))
        object.__setattr__(self, "author", _require_non_empty(self.author, "author"))
        object.__setattr__(self, "reason", _require_non_empty(self.reason, "reason"))
        object.__setattr__(self, "created_at", _require_utc(self.created_at, "created_at"))
        object.__setattr__(
            self,
            "previous_entity_id",
            _optional_non_empty(self.previous_entity_id, "previous_entity_id"),
        )


@dataclass(frozen=True, slots=True)
class ParserVersionRecord:
    """Versao persistida do parser de commentary/chutes."""

    version: str
    created_at: datetime
    description: str | None = None
    code_hash: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "version", _require_non_empty(self.version, "version"))
        object.__setattr__(self, "created_at", _require_utc(self.created_at, "created_at"))
        object.__setattr__(self, "description", _optional_non_empty(self.description, "description"))
        object.__setattr__(self, "code_hash", _optional_non_empty(self.code_hash, "code_hash"))


@dataclass(frozen=True, slots=True)
class XGModelVersionRecord:
    """Versao persistida do modelo de xG por chute."""

    model_version: str
    training_cutoff: str
    created_at: datetime
    parser_version: str | None = None
    calibration_method: str | None = None
    artifact_path: str | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_version", _require_non_empty(self.model_version, "model_version"))
        object.__setattr__(self, "training_cutoff", _require_non_empty(self.training_cutoff, "training_cutoff"))
        object.__setattr__(self, "created_at", _require_utc(self.created_at, "created_at"))
        object.__setattr__(self, "parser_version", _optional_non_empty(self.parser_version, "parser_version"))
        object.__setattr__(
            self,
            "calibration_method",
            _optional_non_empty(self.calibration_method, "calibration_method"),
        )
        object.__setattr__(self, "artifact_path", _optional_non_empty(self.artifact_path, "artifact_path"))


@dataclass(frozen=True, slots=True)
class XGPredictionRecord:
    """Previsao versionada de xG por chute (separa OOF de ajuste final)."""

    shot_id: str
    match_id: str
    model_version: str
    cutoff: str
    is_oof: bool
    xg_prob: float
    predicted_at: datetime
    fold_id: str = ""
    raw_score: float | None = None
    prediction_id: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shot_id", _require_non_empty(self.shot_id, "shot_id"))
        object.__setattr__(self, "match_id", _require_non_empty(self.match_id, "match_id"))
        object.__setattr__(self, "model_version", _require_non_empty(self.model_version, "model_version"))
        object.__setattr__(self, "cutoff", _require_non_empty(self.cutoff, "cutoff"))
        if not isinstance(self.is_oof, bool):
            raise DomainValidationError("is_oof deve ser bool.")
        if isinstance(self.xg_prob, bool) or not isinstance(self.xg_prob, (int, float)):
            raise DomainValidationError("xg_prob deve ser numerico.")
        prob = float(self.xg_prob)
        if math.isnan(prob) or math.isinf(prob) or not (0.0 <= prob <= 1.0):
            raise DomainValidationError("xg_prob deve estar em [0.0, 1.0].")
        object.__setattr__(self, "xg_prob", prob)
        if self.raw_score is not None:
            if isinstance(self.raw_score, bool) or not isinstance(self.raw_score, (int, float)):
                raise DomainValidationError("raw_score deve ser numerico ou None.")
            raw = float(self.raw_score)
            if math.isnan(raw) or math.isinf(raw):
                raise DomainValidationError("raw_score deve ser finito.")
            object.__setattr__(self, "raw_score", raw)
        object.__setattr__(self, "predicted_at", _require_utc(self.predicted_at, "predicted_at"))
        if not isinstance(self.fold_id, str):
            raise DomainValidationError("fold_id deve ser str.")
        object.__setattr__(self, "fold_id", self.fold_id.strip())


@dataclass(frozen=True, slots=True)
class ParquetExportManifest:
    """Manifesto de exportacao Parquet reproduzivel com tipos, proveniencia e contagem."""

    table_name: str
    output_path: Path
    row_count: int
    schema_version: str
    columns: tuple[tuple[str, str], ...]
    sources: tuple[str, ...]
    parser_versions: tuple[str, ...]
    model_versions: tuple[str, ...]
    exported_at: datetime
    sha256: str


_TS_UTC = pa.timestamp("us", tz="UTC")

_PARQUET_SCHEMAS: dict[str, pa.Schema] = {
    "competitions": pa.schema([
        ("id", pa.string()),
        ("nome", pa.string()),
        ("temporada", pa.int64()),
        ("tipo", pa.string()),
        ("status", pa.string()),
    ]),
    "teams": pa.schema([
        ("id", pa.string()),
        ("nome", pa.string()),
        ("nome_popular", pa.string()),
        ("sigla", pa.string()),
        ("escudo", pa.string()),
    ]),
    "matches": pa.schema([
        ("id", pa.string()),
        ("competition_id", pa.string()),
        ("season", pa.int64()),
        ("rodada", pa.int64()),
        ("data_hora", _TS_UTC),
        ("mandante_id", pa.string()),
        ("visitante_id", pa.string()),
        ("placar_m", pa.int64()),
        ("placar_v", pa.int64()),
        ("status", pa.string()),
        ("mando", pa.string()),
        ("fetched_at", _TS_UTC),
        ("stat_provenance_json", pa.string()),
    ]),
    "players": pa.schema([
        ("id", pa.string()),
        ("nome", pa.string()),
        ("nome_popular", pa.string()),
        ("data_nascimento", pa.date32()),
        ("altura", pa.float64()),
        ("peso", pa.float64()),
        ("nacionalidade", pa.string()),
        ("posicao", pa.string()),
    ]),
    "match_stats": pa.schema([
        ("match_id", pa.string()),
        ("entity_id", pa.string()),
        ("team_id", pa.string()),
        ("player_id", pa.string()),
        ("scope", pa.string()),
        ("side", pa.string()),
        ("metric_key", pa.string()),
        ("value", pa.float64()),
        ("source", pa.string()),
        ("fetched_at", _TS_UTC),
        ("observed_at", _TS_UTC),
        ("unit", pa.string()),
        ("definition_id", pa.string()),
        ("derivation_kind", pa.string()),
        ("parser_version", pa.string()),
    ]),
    "match_events": pa.schema([
        ("id", pa.string()),
        ("match_id", pa.string()),
        ("source_event_id", pa.string()),
        ("source", pa.string()),
        ("fetched_at", _TS_UTC),
        ("ordem", pa.int64()),
        ("minuto", pa.int64()),
        ("acrescimo", pa.int64()),
        ("tipo", pa.string()),
        ("player_id", pa.string()),
        ("team_id", pa.string()),
        ("descricao", pa.string()),
        ("validade", pa.string()),
        ("annulled_by_event_id", pa.string()),
        ("derivation_kind", pa.string()),
        ("parser_version", pa.string()),
    ]),
    "shots": pa.schema([
        ("shot_id", pa.string()),
        ("match_id", pa.string()),
        ("source", pa.string()),
        ("source_event_id", pa.string()),
        ("ordem", pa.int64()),
        ("fetched_at", _TS_UTC),
        ("team_id", pa.string()),
        ("player_id", pa.string()),
        ("minuto", pa.int64()),
        ("acrescimo", pa.int64()),
        ("result", pa.string()),
        ("zone", pa.string()),
        ("body_kind", pa.string()),
        ("assisted", pa.bool_()),
        ("is_penalty", pa.bool_()),
        ("var_overturned", pa.bool_()),
        ("xg_shot", pa.float64()),
        ("validade", pa.string()),
        ("annulled_by_event_id", pa.string()),
        ("distance_hint", pa.string()),
        ("parser_version", pa.string()),
    ]),
    "team_aliases": pa.schema([
        ("source", pa.string()),
        ("alias_normalizado", pa.string()),
        ("team_id", pa.string()),
    ]),
    "lineups": pa.schema([
        ("match_id", pa.string()),
        ("team_id", pa.string()),
        ("source", pa.string()),
        ("formacao", pa.string()),
        ("tecnico", pa.string()),
        ("titulares", pa.list_(pa.string())),
        ("reservas", pa.list_(pa.string())),
        ("observed_at", _TS_UTC),
        ("fetched_at", _TS_UTC),
    ]),
    "player_appearances": pa.schema([
        ("match_id", pa.string()),
        ("player_id", pa.string()),
        ("team_id", pa.string()),
        ("source", pa.string()),
        ("minutos", pa.int64()),
        ("papel", pa.string()),
        ("observed_at", _TS_UTC),
        ("fetched_at", _TS_UTC),
        ("validade", pa.string()),
    ]),
    "market_odds": pa.schema([
        ("match_id", pa.string()),
        ("bookmaker", pa.string()),
        ("tipo", pa.string()),
        ("source", pa.string()),
        ("home", pa.float64()),
        ("draw", pa.float64()),
        ("away", pa.float64()),
        ("observed_at", _TS_UTC),
        ("fetched_at", _TS_UTC),
    ]),
    "external_refs": pa.schema([
        ("entity_type", pa.string()),
        ("entity_id", pa.string()),
        ("source", pa.string()),
        ("external_id", pa.string()),
        ("metodo", pa.string()),
        ("confianca", pa.float64()),
        ("updated_at", _TS_UTC),
    ]),
    "external_ref_overrides": pa.schema([
        ("override_id", pa.int64()),
        ("entity_type", pa.string()),
        ("source", pa.string()),
        ("external_id", pa.string()),
        ("previous_entity_id", pa.string()),
        ("new_entity_id", pa.string()),
        ("author", pa.string()),
        ("reason", pa.string()),
        ("created_at", _TS_UTC),
    ]),
    "raw_snapshots": pa.schema([
        ("snapshot_id", pa.int64()),
        ("source", pa.string()),
        ("endpoint", pa.string()),
        ("resource_key", pa.string()),
        ("revision", pa.int64()),
        ("content_hash", pa.string()),
        ("storage_path", pa.string()),
        ("http_status", pa.int64()),
        ("match_id", pa.string()),
        ("fetched_at", _TS_UTC),
        ("last_checked_at", _TS_UTC),
        ("payload_bytes", pa.int64()),
        ("metadata_json", pa.string()),
    ]),
    "parser_versions": pa.schema([
        ("version", pa.string()),
        ("description", pa.string()),
        ("code_hash", pa.string()),
        ("created_at", _TS_UTC),
    ]),
    "xg_model_versions": pa.schema([
        ("model_version", pa.string()),
        ("parser_version", pa.string()),
        ("training_cutoff", pa.string()),
        ("calibration_method", pa.string()),
        ("artifact_path", pa.string()),
        ("metadata_json", pa.string()),
        ("created_at", _TS_UTC),
    ]),
    "xg_predictions": pa.schema([
        ("prediction_id", pa.int64()),
        ("shot_id", pa.string()),
        ("match_id", pa.string()),
        ("model_version", pa.string()),
        ("cutoff", pa.string()),
        ("is_oof", pa.bool_()),
        ("fold_id", pa.string()),
        ("xg_prob", pa.float64()),
        ("raw_score", pa.float64()),
        ("predicted_at", _TS_UTC),
    ]),
}

_RESOLVED_STATS_SCHEMA = pa.schema([
    ("match_id", pa.string()),
    ("entity_id", pa.string()),
    ("scope", pa.string()),
    ("metric_key", pa.string()),
    ("status", pa.string()),
    ("value", pa.float64()),
    ("source", pa.string()),
    ("unit", pa.string()),
    ("definition_id", pa.string()),
    ("fetched_at", _TS_UTC),
    ("observed_at", _TS_UTC),
    ("has_divergence", pa.bool_()),
    ("divergence_reason", pa.string()),
    ("raw_observation_count", pa.int64()),
])

EXPORTABLE_TABLES: tuple[str, ...] = tuple(_PARQUET_SCHEMAS.keys())


class StoreRepository:
    """Repositorio SQLite idempotente para o dominio, snapshots e previsoes xG."""

    def __init__(
        self,
        db: SQLiteDatabase,
        *,
        source_policy: SourcePolicy | None = None,
        metric_registry: MetricRegistry | None = None,
    ) -> None:
        self._db = db
        self._source_policy = source_policy
        self._metric_registry = metric_registry

    @property
    def db(self) -> SQLiteDatabase:
        return self._db

    @property
    def source_policy(self) -> SourcePolicy | None:
        return self._source_policy

    def transaction(self) -> AbstractContextManager[sqlite3.Connection]:
        return self._db.transaction()

    def match_transaction(self, match_id: str) -> AbstractContextManager[sqlite3.Connection]:
        return self._db.match_transaction(match_id)

    def _resolve_policy(self, source_policy: SourcePolicy | None) -> SourcePolicy:
        policy = source_policy if source_policy is not None else self._source_policy
        if policy is None:
            raise ValueError(
                "SourcePolicy obrigatoria: injete via StoreRepository(..., source_policy=...) "
                "ou passe explicitamente na consulta."
            )
        return policy

    @staticmethod
    def _execute_write(
        conn: sqlite3.Connection,
        sql: str,
        params: tuple[Any, ...] = (),
    ) -> sqlite3.Cursor:
        try:
            return conn.execute(sql, params)
        except sqlite3.IntegrityError as exc:
            raise StoreIntegrityError(str(exc)) from exc

    def _assert_entity_exists(
        self,
        conn: sqlite3.Connection,
        entity_type: EntityType,
        entity_id: str,
    ) -> None:
        table, pk_col = ENTITY_TYPE_TABLES[entity_type]
        row = conn.execute(
            f"SELECT 1 FROM {table} WHERE {pk_col} = ?",
            (entity_id,),
        ).fetchone()
        if row is None:
            raise UnresolvedEntityError(
                f"ID interno nao resolvido: {entity_type.value}='{entity_id}' "
                f"nao existe na tabela '{table}'."
            )

    # ------------------------------------------------------------------
    # Competition
    # ------------------------------------------------------------------

    def upsert_competition(self, competition: Competition) -> None:
        with self._db.transaction() as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO competitions (id, nome, temporada, tipo, status)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    nome = excluded.nome,
                    temporada = excluded.temporada,
                    tipo = excluded.tipo,
                    status = excluded.status
                """,
                (
                    competition.id,
                    competition.nome,
                    competition.temporada,
                    competition.tipo.value,
                    competition.status.value,
                ),
            )

    def get_competition(self, competition_id: str) -> Competition | None:
        conn = self._db.connect()
        row = conn.execute(
            "SELECT id, nome, temporada, tipo, status FROM competitions WHERE id = ?",
            (competition_id,),
        ).fetchone()
        if row is None:
            return None
        return Competition(
            id=row["id"],
            nome=row["nome"],
            temporada=int(row["temporada"]),
            tipo=CompetitionType(row["tipo"]),
            status=CompetitionStatus(row["status"]),
        )

    def list_competitions(self, season: int | None = None) -> list[Competition]:
        conn = self._db.connect()
        if season is None:
            rows = conn.execute(
                "SELECT id, nome, temporada, tipo, status FROM competitions ORDER BY temporada, id"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, nome, temporada, tipo, status FROM competitions WHERE temporada = ? ORDER BY id",
                (season,),
            ).fetchall()
        return [
            Competition(
                id=row["id"],
                nome=row["nome"],
                temporada=int(row["temporada"]),
                tipo=CompetitionType(row["tipo"]),
                status=CompetitionStatus(row["status"]),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Team
    # ------------------------------------------------------------------

    def upsert_team(self, team: Team) -> None:
        with self._db.transaction() as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO teams (id, nome, nome_popular, sigla, escudo)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    nome = excluded.nome,
                    nome_popular = excluded.nome_popular,
                    sigla = excluded.sigla,
                    escudo = excluded.escudo
                """,
                (team.id, team.nome, team.nome_popular, team.sigla, team.escudo),
            )

    def get_team(self, team_id: str) -> Team | None:
        conn = self._db.connect()
        row = conn.execute(
            "SELECT id, nome, nome_popular, sigla, escudo FROM teams WHERE id = ?",
            (team_id,),
        ).fetchone()
        if row is None:
            return None
        return Team(
            id=row["id"],
            nome=row["nome"],
            nome_popular=row["nome_popular"],
            sigla=row["sigla"],
            escudo=row["escudo"],
        )

    def list_teams(self) -> list[Team]:
        conn = self._db.connect()
        rows = conn.execute(
            "SELECT id, nome, nome_popular, sigla, escudo FROM teams ORDER BY id"
        ).fetchall()
        return [
            Team(
                id=row["id"],
                nome=row["nome"],
                nome_popular=row["nome_popular"],
                sigla=row["sigla"],
                escudo=row["escudo"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Match (+ field provenance)
    # ------------------------------------------------------------------

    def upsert_match(self, match: Match) -> None:
        with self._db.match_transaction(match.id) as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO matches (
                    id, competition_id, season, rodada, data_hora,
                    mandante_id, visitante_id, placar_m, placar_v,
                    status, mando, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    competition_id = excluded.competition_id,
                    season = excluded.season,
                    rodada = excluded.rodada,
                    data_hora = excluded.data_hora,
                    mandante_id = excluded.mandante_id,
                    visitante_id = excluded.visitante_id,
                    placar_m = excluded.placar_m,
                    placar_v = excluded.placar_v,
                    status = excluded.status,
                    mando = excluded.mando,
                    fetched_at = excluded.fetched_at
                """,
                (
                    match.id,
                    match.competition_id,
                    match.season,
                    match.rodada,
                    _dt_to_iso(match.data_hora),
                    match.mandante_id,
                    match.visitante_id,
                    match.placar_m,
                    match.placar_v,
                    match.status.value,
                    match.mando.value,
                    _dt_to_iso(match.fetched_at),
                ),
            )
            conn.execute(
                "DELETE FROM match_field_provenance WHERE match_id = ?",
                (match.id,),
            )
            for field_name, prov in sorted(match.stat_provenance.items()):
                self._execute_write(
                    conn,
                    """
                    INSERT INTO match_field_provenance (
                        match_id, field_name, source, fetched_at, observed_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        match.id,
                        field_name,
                        str(prov.source),
                        _dt_to_iso(prov.fetched_at),
                        _dt_to_iso(prov.observed_at),
                    ),
                )

    def _load_match_provenance(
        self,
        conn: sqlite3.Connection,
        match_id: str,
    ) -> dict[str, FieldProvenance]:
        rows = conn.execute(
            """
            SELECT field_name, source, fetched_at, observed_at
            FROM match_field_provenance
            WHERE match_id = ?
            ORDER BY field_name
            """,
            (match_id,),
        ).fetchall()
        result: dict[str, FieldProvenance] = {}
        for row in rows:
            fetched = _iso_to_dt(row["fetched_at"])
            assert fetched is not None
            result[row["field_name"]] = FieldProvenance(
                field_name=row["field_name"],
                source=SourceId(row["source"]),
                fetched_at=fetched,
                observed_at=_iso_to_dt(row["observed_at"]),
            )
        return result

    def _row_to_match(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Match:
        fetched = _iso_to_dt(row["fetched_at"])
        assert fetched is not None
        return Match(
            id=row["id"],
            competition_id=row["competition_id"],
            season=int(row["season"]),
            rodada=row["rodada"],
            data_hora=_iso_to_dt(row["data_hora"]),
            mandante_id=row["mandante_id"],
            visitante_id=row["visitante_id"],
            placar_m=row["placar_m"],
            placar_v=row["placar_v"],
            status=MatchStatus(row["status"]),
            mando=MatchVenueMode(row["mando"]),
            fetched_at=fetched,
            stat_provenance=self._load_match_provenance(conn, row["id"]),
        )

    def get_match(self, match_id: str) -> Match | None:
        conn = self._db.connect()
        row = conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_match(conn, row)

    def list_matches(
        self,
        *,
        season: int | None = None,
        competition_id: str | None = None,
    ) -> list[Match]:
        conn = self._db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if season is not None:
            clauses.append("season = ?")
            params.append(season)
        if competition_id is not None:
            clauses.append("competition_id = ?")
            params.append(competition_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM matches {where} ORDER BY season, COALESCE(data_hora, ''), id",
            tuple(params),
        ).fetchall()
        return [self._row_to_match(conn, row) for row in rows]

    # ------------------------------------------------------------------
    # Player
    # ------------------------------------------------------------------

    def upsert_player(self, player: Player) -> None:
        with self._db.transaction() as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO players (
                    id, nome, nome_popular, data_nascimento,
                    altura, peso, nacionalidade, posicao
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    nome = excluded.nome,
                    nome_popular = excluded.nome_popular,
                    data_nascimento = excluded.data_nascimento,
                    altura = excluded.altura,
                    peso = excluded.peso,
                    nacionalidade = excluded.nacionalidade,
                    posicao = excluded.posicao
                """,
                (
                    player.id,
                    player.nome,
                    player.nome_popular,
                    _date_to_iso(player.data_nascimento),
                    player.altura,
                    player.peso,
                    player.nacionalidade,
                    player.posicao,
                ),
            )

    def get_player(self, player_id: str) -> Player | None:
        conn = self._db.connect()
        row = conn.execute("SELECT * FROM players WHERE id = ?", (player_id,)).fetchone()
        if row is None:
            return None
        return Player(
            id=row["id"],
            nome=row["nome"],
            nome_popular=row["nome_popular"],
            data_nascimento=_iso_to_date(row["data_nascimento"]),
            altura=row["altura"],
            peso=row["peso"],
            nacionalidade=row["nacionalidade"],
            posicao=row["posicao"],
        )

    def list_players(self) -> list[Player]:
        conn = self._db.connect()
        rows = conn.execute("SELECT * FROM players ORDER BY id").fetchall()
        return [
            Player(
                id=row["id"],
                nome=row["nome"],
                nome_popular=row["nome_popular"],
                data_nascimento=_iso_to_date(row["data_nascimento"]),
                altura=row["altura"],
                peso=row["peso"],
                nacionalidade=row["nacionalidade"],
                posicao=row["posicao"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # EAV Match Stats (TeamMatchStat & PlayerMatchStat)
    # ------------------------------------------------------------------

    def upsert_team_stat(
        self,
        stat: TeamMatchStat,
        *,
        unit: str | None = None,
        definition_id: str | None = None,
        observed_at: datetime | None = None,
        derivation_kind: str | None = None,
        parser_version: str | None = None,
    ) -> None:
        norm_unit = _optional_non_empty(unit, "unit")
        norm_def = _optional_non_empty(definition_id, "definition_id")
        norm_obs = _optional_utc(observed_at, "observed_at")
        norm_deriv = _optional_non_empty(derivation_kind, "derivation_kind")
        norm_pv = _optional_non_empty(parser_version, "parser_version")
        with self._db.match_transaction(stat.match_id) as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO match_stats (
                    match_id, entity_id, team_id, player_id, scope, side,
                    metric_key, value, source, fetched_at, observed_at,
                    unit, definition_id, derivation_kind, parser_version
                )
                VALUES (?, ?, ?, NULL, 'team', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id, entity_id, scope, metric_key, source) DO UPDATE SET
                    side = excluded.side,
                    value = excluded.value,
                    fetched_at = excluded.fetched_at,
                    observed_at = COALESCE(excluded.observed_at, match_stats.observed_at),
                    unit = COALESCE(excluded.unit, match_stats.unit),
                    definition_id = COALESCE(excluded.definition_id, match_stats.definition_id),
                    derivation_kind = excluded.derivation_kind,
                    parser_version = excluded.parser_version
                """,
                (
                    stat.match_id,
                    stat.team_id,
                    stat.team_id,
                    stat.side.value,
                    stat.metric_key,
                    stat.value,
                    str(stat.source),
                    _dt_to_iso(stat.fetched_at),
                    _dt_to_iso(norm_obs),
                    norm_unit.lower() if norm_unit else None,
                    norm_def.lower() if norm_def else None,
                    norm_deriv,
                    norm_pv,
                ),
            )

    def upsert_team_stats(
        self,
        stats: Iterable[TeamMatchStat],
        *,
        unit: str | None = None,
        definition_id: str | None = None,
        observed_at: datetime | None = None,
        derivation_kind: str | None = None,
        parser_version: str | None = None,
    ) -> int:
        count = 0
        with self._db.transaction():
            for stat in stats:
                self.upsert_team_stat(
                    stat,
                    unit=unit,
                    definition_id=definition_id,
                    observed_at=observed_at,
                    derivation_kind=derivation_kind,
                    parser_version=parser_version,
                )
                count += 1
        return count

    def list_team_stats(
        self,
        *,
        match_id: str | None = None,
        team_id: str | None = None,
        metric_key: str | None = None,
        source: str | SourceId | None = None,
    ) -> list[TeamMatchStat]:
        conn = self._db.connect()
        clauses = ["scope = 'team'"]
        params: list[Any] = []
        if match_id is not None:
            clauses.append("match_id = ?")
            params.append(match_id)
        if team_id is not None:
            clauses.append("team_id = ?")
            params.append(team_id)
        if metric_key is not None:
            clauses.append("metric_key = ?")
            params.append(metric_key)
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        rows = conn.execute(
            f"""
            SELECT match_id, team_id, side, metric_key, value, source, fetched_at
            FROM match_stats
            WHERE {' AND '.join(clauses)}
            ORDER BY match_id, team_id, metric_key, source
            """,
            tuple(params),
        ).fetchall()
        results: list[TeamMatchStat] = []
        for row in rows:
            fetched = _iso_to_dt(row["fetched_at"])
            assert fetched is not None
            results.append(
                TeamMatchStat(
                    match_id=row["match_id"],
                    team_id=row["team_id"],
                    side=MatchSide(row["side"]),
                    metric_key=row["metric_key"],
                    value=float(row["value"]),
                    source=SourceId(row["source"]),
                    fetched_at=fetched,
                )
            )
        return results

    def upsert_player_stat(
        self,
        stat: PlayerMatchStat,
        *,
        unit: str | None = None,
        definition_id: str | None = None,
        observed_at: datetime | None = None,
        derivation_kind: str | None = None,
        parser_version: str | None = None,
    ) -> None:
        norm_unit = _optional_non_empty(unit, "unit")
        norm_def = _optional_non_empty(definition_id, "definition_id")
        norm_obs = _optional_utc(observed_at, "observed_at")
        norm_deriv = _optional_non_empty(derivation_kind, "derivation_kind")
        norm_pv = _optional_non_empty(parser_version, "parser_version")
        with self._db.match_transaction(stat.match_id) as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO match_stats (
                    match_id, entity_id, team_id, player_id, scope, side,
                    metric_key, value, source, fetched_at, observed_at,
                    unit, definition_id, derivation_kind, parser_version
                )
                VALUES (?, ?, NULL, ?, 'player', NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id, entity_id, scope, metric_key, source) DO UPDATE SET
                    value = excluded.value,
                    fetched_at = excluded.fetched_at,
                    observed_at = COALESCE(excluded.observed_at, match_stats.observed_at),
                    unit = COALESCE(excluded.unit, match_stats.unit),
                    definition_id = COALESCE(excluded.definition_id, match_stats.definition_id),
                    derivation_kind = excluded.derivation_kind,
                    parser_version = excluded.parser_version
                """,
                (
                    stat.match_id,
                    stat.player_id,
                    stat.player_id,
                    stat.metric_key,
                    stat.value,
                    str(stat.source),
                    _dt_to_iso(stat.fetched_at),
                    _dt_to_iso(norm_obs),
                    norm_unit.lower() if norm_unit else None,
                    norm_def.lower() if norm_def else None,
                    norm_deriv,
                    norm_pv,
                ),
            )

    def upsert_player_stats(
        self,
        stats: Iterable[PlayerMatchStat],
        *,
        unit: str | None = None,
        definition_id: str | None = None,
        observed_at: datetime | None = None,
        derivation_kind: str | None = None,
        parser_version: str | None = None,
    ) -> int:
        count = 0
        with self._db.transaction():
            for stat in stats:
                self.upsert_player_stat(
                    stat,
                    unit=unit,
                    definition_id=definition_id,
                    observed_at=observed_at,
                    derivation_kind=derivation_kind,
                    parser_version=parser_version,
                )
                count += 1
        return count

    def list_player_stats(
        self,
        *,
        match_id: str | None = None,
        player_id: str | None = None,
        metric_key: str | None = None,
        source: str | SourceId | None = None,
    ) -> list[PlayerMatchStat]:
        conn = self._db.connect()
        clauses = ["scope = 'player'"]
        params: list[Any] = []
        if match_id is not None:
            clauses.append("match_id = ?")
            params.append(match_id)
        if player_id is not None:
            clauses.append("player_id = ?")
            params.append(player_id)
        if metric_key is not None:
            clauses.append("metric_key = ?")
            params.append(metric_key)
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        rows = conn.execute(
            f"""
            SELECT match_id, player_id, metric_key, value, source, fetched_at
            FROM match_stats
            WHERE {' AND '.join(clauses)}
            ORDER BY match_id, player_id, metric_key, source
            """,
            tuple(params),
        ).fetchall()
        results: list[PlayerMatchStat] = []
        for row in rows:
            fetched = _iso_to_dt(row["fetched_at"])
            assert fetched is not None
            results.append(
                PlayerMatchStat(
                    match_id=row["match_id"],
                    player_id=row["player_id"],
                    metric_key=row["metric_key"],
                    value=float(row["value"]),
                    source=SourceId(row["source"]),
                    fetched_at=fetched,
                )
            )
        return results

    def _row_to_observation(
        self,
        row: sqlite3.Row,
        policy: SourcePolicy,
    ) -> MetricObservation:
        scope = MetricScope(row["scope"])
        metric_key = str(row["metric_key"]).strip().lower()
        canonical_def = policy.canonical_definitions.get((scope, metric_key))
        registry_metric = (
            self._metric_registry.get(scope, metric_key)
            if self._metric_registry is not None and self._metric_registry.is_registered(scope, metric_key)
            else None
        )
        unit = (
            row["unit"]
            or (canonical_def.unit if canonical_def is not None else None)
            or (registry_metric.unit if registry_metric is not None else None)
            or "unspecified"
        )
        definition_id = (
            row["definition_id"]
            or (canonical_def.definition_id if canonical_def is not None else None)
            or f"{scope.value}:{metric_key}:default"
        )
        fetched = _iso_to_dt(row["fetched_at"])
        assert fetched is not None
        return MetricObservation(
            entity_id=row["entity_id"],
            scope=scope,
            metric_key=metric_key,
            value=float(row["value"]),
            source=SourceId(row["source"]),
            fetched_at=fetched,
            unit=unit,
            definition_id=definition_id,
            observed_at=_iso_to_dt(row["observed_at"]),
        )

    def query_resolved_stats(
        self,
        match_id: str,
        scope: MetricScope,
        *,
        source_policy: SourcePolicy | None = None,
        entity_id: str | None = None,
        metric_keys: Iterable[str] | None = None,
    ) -> dict[tuple[str, MetricScope, str], MergedMetricResult]:
        """Consulta estatisticas resolvendo prioridade/fallback via SourcePolicy injetada."""
        policy = self._resolve_policy(source_policy)
        conn = self._db.connect()
        clauses = ["match_id = ?", "scope = ?"]
        params: list[Any] = [match_id, scope.value]
        if entity_id is not None:
            clauses.append("entity_id = ?")
            params.append(entity_id)
        if metric_keys is not None:
            keys_list = [k.strip().lower() for k in metric_keys]
            if not keys_list:
                return {}
            placeholders = ", ".join("?" for _ in keys_list)
            clauses.append(f"metric_key IN ({placeholders})")
            params.extend(keys_list)
        rows = conn.execute(
            f"""
            SELECT entity_id, scope, metric_key, value, source, fetched_at,
                   observed_at, unit, definition_id
            FROM match_stats
            WHERE {' AND '.join(clauses)}
            ORDER BY entity_id, metric_key, source
            """,
            tuple(params),
        ).fetchall()
        observations = [self._row_to_observation(row, policy) for row in rows]
        return policy.merge_metrics(observations)

    # ------------------------------------------------------------------
    # MatchEvent
    # ------------------------------------------------------------------

    def upsert_match_event(
        self,
        event: MatchEvent,
        *,
        derivation_kind: str | None = None,
        parser_version: str | None = None,
    ) -> None:
        norm_deriv = _optional_non_empty(derivation_kind, "derivation_kind")
        norm_pv = _optional_non_empty(parser_version, "parser_version")
        with self._db.match_transaction(event.match_id) as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO match_events (
                    id, match_id, source_event_id, source, fetched_at, ordem,
                    minuto, acrescimo, tipo, player_id, team_id, descricao,
                    validade, annulled_by_event_id, derivation_kind, parser_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, match_id, source_event_id) DO UPDATE SET
                    fetched_at = excluded.fetched_at,
                    ordem = excluded.ordem,
                    minuto = excluded.minuto,
                    acrescimo = excluded.acrescimo,
                    tipo = excluded.tipo,
                    player_id = excluded.player_id,
                    team_id = excluded.team_id,
                    descricao = excluded.descricao,
                    validade = excluded.validade,
                    annulled_by_event_id = excluded.annulled_by_event_id,
                    derivation_kind = excluded.derivation_kind,
                    parser_version = excluded.parser_version
                """,
                (
                    event.id,
                    event.match_id,
                    event.source_event_id,
                    str(event.source),
                    _dt_to_iso(event.fetched_at),
                    event.ordem,
                    event.minuto,
                    event.acrescimo,
                    event.tipo.value,
                    event.player_id,
                    event.team_id,
                    event.descricao,
                    event.validade.value,
                    event.annulled_by_event_id,
                    norm_deriv,
                    norm_pv,
                ),
            )

    def _row_to_event(self, row: sqlite3.Row) -> MatchEvent:
        fetched = _iso_to_dt(row["fetched_at"])
        assert fetched is not None
        return MatchEvent(
            id=row["id"],
            match_id=row["match_id"],
            source_event_id=row["source_event_id"],
            source=SourceId(row["source"]),
            fetched_at=fetched,
            ordem=int(row["ordem"]),
            minuto=row["minuto"],
            tipo=MatchEventType(row["tipo"]),
            player_id=row["player_id"],
            team_id=row["team_id"],
            descricao=row["descricao"],
            validade=ValidityStatus(row["validade"]),
            acrescimo=row["acrescimo"],
            annulled_by_event_id=row["annulled_by_event_id"],
        )

    def list_match_events(
        self,
        match_id: str,
        *,
        source: str | SourceId | None = None,
    ) -> list[MatchEvent]:
        conn = self._db.connect()
        clauses = ["match_id = ?"]
        params: list[Any] = [match_id]
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        rows = conn.execute(
            f"""
            SELECT * FROM match_events
            WHERE {' AND '.join(clauses)}
            ORDER BY ordem, source, source_event_id, id
            """,
            tuple(params),
        ).fetchall()
        return [self._row_to_event(row) for row in rows]

    def query_resolved_events(
        self,
        match_id: str,
        *,
        source_policy: SourcePolicy | None = None,
    ) -> list[MatchEvent]:
        policy = self._resolve_policy(source_policy)
        all_events = self.list_match_events(match_id)
        if not all_events:
            return []
        chosen = policy.select_source(MetricFamily.EVENTS, {ev.source for ev in all_events})
        if chosen is None:
            return []
        return [ev for ev in all_events if ev.source == chosen]

    # ------------------------------------------------------------------
    # Shot
    # ------------------------------------------------------------------

    def upsert_shot(
        self,
        shot: Shot,
        *,
        parser_version: str | None = None,
    ) -> None:
        norm_pv = _optional_non_empty(parser_version, "parser_version")
        with self._db.match_transaction(shot.match_id) as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO shots (
                    shot_id, match_id, source, source_event_id, ordem, fetched_at,
                    team_id, player_id, minuto, acrescimo, result, zone, body_kind,
                    assisted, is_penalty, var_overturned, xg_shot, validade,
                    annulled_by_event_id, distance_hint, parser_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, match_id, source_event_id) DO UPDATE SET
                    ordem = excluded.ordem,
                    fetched_at = excluded.fetched_at,
                    team_id = excluded.team_id,
                    player_id = excluded.player_id,
                    minuto = excluded.minuto,
                    acrescimo = excluded.acrescimo,
                    result = excluded.result,
                    zone = excluded.zone,
                    body_kind = excluded.body_kind,
                    assisted = excluded.assisted,
                    is_penalty = excluded.is_penalty,
                    var_overturned = excluded.var_overturned,
                    xg_shot = excluded.xg_shot,
                    validade = excluded.validade,
                    annulled_by_event_id = excluded.annulled_by_event_id,
                    distance_hint = excluded.distance_hint,
                    parser_version = excluded.parser_version
                """,
                (
                    shot.shot_id,
                    shot.match_id,
                    str(shot.source),
                    shot.source_event_id,
                    shot.ordem,
                    _dt_to_iso(shot.fetched_at),
                    shot.team_id,
                    shot.player_id,
                    shot.minuto,
                    shot.acrescimo,
                    shot.result.value,
                    shot.zone.value,
                    shot.body_kind.value,
                    None if shot.assisted is None else int(shot.assisted),
                    int(shot.is_penalty),
                    int(shot.var_overturned),
                    shot.xg_shot,
                    shot.validade.value,
                    shot.annulled_by_event_id,
                    shot.distance_hint,
                    norm_pv,
                ),
            )

    def _row_to_shot(self, row: sqlite3.Row) -> Shot:
        fetched = _iso_to_dt(row["fetched_at"])
        assert fetched is not None
        return Shot(
            shot_id=row["shot_id"],
            match_id=row["match_id"],
            source=SourceId(row["source"]),
            source_event_id=row["source_event_id"],
            ordem=int(row["ordem"]),
            fetched_at=fetched,
            team_id=row["team_id"],
            player_id=row["player_id"],
            minuto=row["minuto"],
            result=ShotResult(row["result"]),
            zone=ShotZone(row["zone"]),
            body_kind=BodyKind(row["body_kind"]),
            assisted=None if row["assisted"] is None else bool(row["assisted"]),
            is_penalty=bool(row["is_penalty"]),
            var_overturned=bool(row["var_overturned"]),
            xg_shot=row["xg_shot"],
            validade=ValidityStatus(row["validade"]),
            acrescimo=row["acrescimo"],
            annulled_by_event_id=row["annulled_by_event_id"],
            distance_hint=row["distance_hint"],
        )

    def list_shots(
        self,
        *,
        match_id: str | None = None,
        source: str | SourceId | None = None,
        valid_only: bool = False,
    ) -> list[Shot]:
        conn = self._db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if match_id is not None:
            clauses.append("match_id = ?")
            params.append(match_id)
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        if valid_only:
            clauses.append("validade = 'valido' AND var_overturned = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM shots {where} ORDER BY match_id, ordem, source, source_event_id, shot_id",
            tuple(params),
        ).fetchall()
        return [self._row_to_shot(row) for row in rows]

    def query_resolved_shots(
        self,
        match_id: str,
        *,
        source_policy: SourcePolicy | None = None,
        valid_only: bool = False,
    ) -> list[Shot]:
        policy = self._resolve_policy(source_policy)
        all_shots = self.list_shots(match_id=match_id, valid_only=valid_only)
        if not all_shots:
            return []
        chosen = policy.select_source(
            MetricFamily.SHOTS_COMMENTARY, {s.source for s in all_shots}
        )
        if chosen is None:
            return []
        return [s for s in all_shots if s.source == chosen]

    # ------------------------------------------------------------------
    # TeamAlias
    # ------------------------------------------------------------------

    def upsert_team_alias(self, alias: TeamAlias) -> None:
        with self._db.transaction() as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO team_aliases (source, alias_normalizado, team_id)
                VALUES (?, ?, ?)
                ON CONFLICT(source, alias_normalizado) DO UPDATE SET
                    team_id = excluded.team_id
                """,
                (str(alias.source), alias.alias_normalizado, alias.team_id),
            )

    def resolve_team_alias(self, source: str | SourceId, alias_normalizado: str) -> str | None:
        src = str(validate_source_id(source))
        norm = alias_normalizado.strip().lower()
        conn = self._db.connect()
        row = conn.execute(
            "SELECT team_id FROM team_aliases WHERE source = ? AND alias_normalizado = ?",
            (src, norm),
        ).fetchone()
        return str(row["team_id"]) if row is not None else None

    def list_team_aliases(
        self,
        *,
        source: str | SourceId | None = None,
        team_id: str | None = None,
    ) -> list[TeamAlias]:
        conn = self._db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        if team_id is not None:
            clauses.append("team_id = ?")
            params.append(team_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT source, alias_normalizado, team_id FROM team_aliases {where} ORDER BY source, alias_normalizado",
            tuple(params),
        ).fetchall()
        return [
            TeamAlias(
                source=SourceId(row["source"]),
                alias_normalizado=row["alias_normalizado"],
                team_id=row["team_id"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Lineup
    # ------------------------------------------------------------------

    def upsert_lineup(self, lineup: Lineup) -> None:
        with self._db.match_transaction(lineup.match_id) as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO lineups (
                    match_id, team_id, source, formacao, tecnico, observed_at, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id, team_id, source) DO UPDATE SET
                    formacao = excluded.formacao,
                    tecnico = excluded.tecnico,
                    observed_at = excluded.observed_at,
                    fetched_at = excluded.fetched_at
                """,
                (
                    lineup.match_id,
                    lineup.team_id,
                    str(lineup.source),
                    lineup.formacao,
                    lineup.tecnico,
                    _dt_to_iso(lineup.observed_at),
                    _dt_to_iso(lineup.fetched_at),
                ),
            )
            lineup_id = int(
                conn.execute(
                    "SELECT id FROM lineups WHERE match_id = ? AND team_id = ? AND source = ?",
                    (lineup.match_id, lineup.team_id, str(lineup.source)),
                ).fetchone()["id"]
            )
            conn.execute("DELETE FROM lineup_players WHERE lineup_id = ?", (lineup_id,))
            for pos, player_id in enumerate(lineup.titulares):
                self._execute_write(
                    conn,
                    """
                    INSERT INTO lineup_players (lineup_id, player_id, slot_role, position_order)
                    VALUES (?, ?, 'starter', ?)
                    """,
                    (lineup_id, player_id, pos),
                )
            for pos, player_id in enumerate(lineup.reservas):
                self._execute_write(
                    conn,
                    """
                    INSERT INTO lineup_players (lineup_id, player_id, slot_role, position_order)
                    VALUES (?, ?, 'substitute', ?)
                    """,
                    (lineup_id, player_id, pos),
                )

    def _row_to_lineup(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Lineup:
        players = conn.execute(
            """
            SELECT player_id, slot_role
            FROM lineup_players
            WHERE lineup_id = ?
            ORDER BY slot_role, position_order
            """,
            (row["id"],),
        ).fetchall()
        titulares = tuple(p["player_id"] for p in players if p["slot_role"] == "starter")
        reservas = tuple(p["player_id"] for p in players if p["slot_role"] == "substitute")
        fetched = _iso_to_dt(row["fetched_at"])
        assert fetched is not None
        return Lineup(
            match_id=row["match_id"],
            team_id=row["team_id"],
            source=SourceId(row["source"]),
            fetched_at=fetched,
            formacao=row["formacao"],
            tecnico=row["tecnico"],
            titulares=titulares,
            reservas=reservas,
            observed_at=_iso_to_dt(row["observed_at"]),
        )

    def get_lineup(
        self,
        match_id: str,
        team_id: str,
        source: str | SourceId,
    ) -> Lineup | None:
        conn = self._db.connect()
        row = conn.execute(
            "SELECT * FROM lineups WHERE match_id = ? AND team_id = ? AND source = ?",
            (match_id, team_id, str(validate_source_id(source))),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_lineup(conn, row)

    def list_lineups(
        self,
        match_id: str,
        *,
        team_id: str | None = None,
        source: str | SourceId | None = None,
    ) -> list[Lineup]:
        conn = self._db.connect()
        clauses = ["match_id = ?"]
        params: list[Any] = [match_id]
        if team_id is not None:
            clauses.append("team_id = ?")
            params.append(team_id)
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        rows = conn.execute(
            f"SELECT * FROM lineups WHERE {' AND '.join(clauses)} ORDER BY team_id, source",
            tuple(params),
        ).fetchall()
        return [self._row_to_lineup(conn, row) for row in rows]

    def query_resolved_lineup(
        self,
        match_id: str,
        team_id: str,
        *,
        source_policy: SourcePolicy | None = None,
    ) -> Lineup | None:
        policy = self._resolve_policy(source_policy)
        candidates = self.list_lineups(match_id, team_id=team_id)
        if not candidates:
            return None
        by_source = {lineup.source: lineup for lineup in candidates}
        _, chosen = policy.resolve_family_value(MetricFamily.LINEUPS, by_source)
        return chosen

    # ------------------------------------------------------------------
    # PlayerAppearance
    # ------------------------------------------------------------------

    def upsert_player_appearance(self, appearance: PlayerAppearance) -> None:
        with self._db.match_transaction(appearance.match_id) as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO player_appearances (
                    match_id, player_id, team_id, source, minutos, papel,
                    observed_at, fetched_at, validade
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id, player_id, source) DO UPDATE SET
                    team_id = excluded.team_id,
                    minutos = excluded.minutos,
                    papel = excluded.papel,
                    observed_at = excluded.observed_at,
                    fetched_at = excluded.fetched_at,
                    validade = excluded.validade
                """,
                (
                    appearance.match_id,
                    appearance.player_id,
                    appearance.team_id,
                    str(appearance.source),
                    appearance.minutos,
                    None if appearance.papel is None else appearance.papel.value,
                    _dt_to_iso(appearance.observed_at),
                    _dt_to_iso(appearance.fetched_at),
                    appearance.validade.value,
                ),
            )

    def list_player_appearances(
        self,
        *,
        match_id: str | None = None,
        player_id: str | None = None,
        team_id: str | None = None,
        source: str | SourceId | None = None,
    ) -> list[PlayerAppearance]:
        conn = self._db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if match_id is not None:
            clauses.append("match_id = ?")
            params.append(match_id)
        if player_id is not None:
            clauses.append("player_id = ?")
            params.append(player_id)
        if team_id is not None:
            clauses.append("team_id = ?")
            params.append(team_id)
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM player_appearances {where} ORDER BY match_id, player_id, source",
            tuple(params),
        ).fetchall()
        results: list[PlayerAppearance] = []
        for row in rows:
            fetched = _iso_to_dt(row["fetched_at"])
            assert fetched is not None
            results.append(
                PlayerAppearance(
                    match_id=row["match_id"],
                    player_id=row["player_id"],
                    team_id=row["team_id"],
                    source=SourceId(row["source"]),
                    fetched_at=fetched,
                    minutos=row["minutos"],
                    papel=None if row["papel"] is None else PlayerRole(row["papel"]),
                    observed_at=_iso_to_dt(row["observed_at"]),
                    validade=ValidityStatus(row["validade"]),
                )
            )
        return results

    # ------------------------------------------------------------------
    # MarketOdds
    # ------------------------------------------------------------------

    def upsert_market_odds(self, odds: MarketOdds) -> None:
        with self._db.match_transaction(odds.match_id) as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO market_odds (
                    match_id, bookmaker, tipo, source, home, draw, away,
                    observed_at, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id, bookmaker, tipo, source) DO UPDATE SET
                    home = excluded.home,
                    draw = excluded.draw,
                    away = excluded.away,
                    observed_at = excluded.observed_at,
                    fetched_at = excluded.fetched_at
                """,
                (
                    odds.match_id,
                    odds.bookmaker,
                    odds.tipo.value,
                    str(odds.source),
                    odds.home,
                    odds.draw,
                    odds.away,
                    _dt_to_iso(odds.observed_at),
                    _dt_to_iso(odds.fetched_at),
                ),
            )

    def list_market_odds(
        self,
        match_id: str,
        *,
        tipo: OddsType | None = None,
        source: str | SourceId | None = None,
    ) -> list[MarketOdds]:
        conn = self._db.connect()
        clauses = ["match_id = ?"]
        params: list[Any] = [match_id]
        if tipo is not None:
            clauses.append("tipo = ?")
            params.append(tipo.value)
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        rows = conn.execute(
            f"SELECT * FROM market_odds WHERE {' AND '.join(clauses)} ORDER BY tipo, source, bookmaker",
            tuple(params),
        ).fetchall()
        results: list[MarketOdds] = []
        for row in rows:
            fetched = _iso_to_dt(row["fetched_at"])
            assert fetched is not None
            results.append(
                MarketOdds(
                    match_id=row["match_id"],
                    bookmaker=row["bookmaker"],
                    home=float(row["home"]),
                    draw=float(row["draw"]),
                    away=float(row["away"]),
                    tipo=OddsType(row["tipo"]),
                    source=SourceId(row["source"]),
                    fetched_at=fetched,
                    observed_at=_iso_to_dt(row["observed_at"]),
                )
            )
        return results

    def query_resolved_odds(
        self,
        match_id: str,
        *,
        tipo: OddsType | None = None,
        source_policy: SourcePolicy | None = None,
    ) -> list[MarketOdds]:
        policy = self._resolve_policy(source_policy)
        all_odds = self.list_market_odds(match_id, tipo=tipo)
        if not all_odds:
            return []
        chosen = policy.select_source(MetricFamily.MARKET_ODDS, {o.source for o in all_odds})
        if chosen is None:
            return []
        return [o for o in all_odds if o.source == chosen]

    # ------------------------------------------------------------------
    # ExternalRef & Auditable Overrides
    # ------------------------------------------------------------------

    def upsert_external_ref(
        self,
        ref: ExternalRef,
        *,
        updated_at: datetime | None = None,
    ) -> None:
        ts = _require_utc(updated_at, "updated_at") if updated_at is not None else _utc_now()
        with self._db.transaction() as conn:
            self._assert_entity_exists(conn, ref.entity_type, ref.entity_id)
            self._execute_write(
                conn,
                """
                INSERT INTO external_refs (
                    entity_type, entity_id, source, external_id, metodo, confianca, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_type, source, external_id) DO UPDATE SET
                    entity_id = excluded.entity_id,
                    metodo = excluded.metodo,
                    confianca = excluded.confianca,
                    updated_at = excluded.updated_at
                """,
                (
                    ref.entity_type.value,
                    ref.entity_id,
                    str(ref.source),
                    ref.external_id,
                    ref.metodo.value,
                    ref.confianca,
                    _dt_to_iso(ts),
                ),
            )

    def get_external_ref(
        self,
        entity_type: EntityType,
        source: str | SourceId,
        external_id: str,
    ) -> ExternalRef | None:
        conn = self._db.connect()
        row = conn.execute(
            """
            SELECT entity_type, entity_id, source, external_id, metodo, confianca
            FROM external_refs
            WHERE entity_type = ? AND source = ? AND external_id = ?
            """,
            (entity_type.value, str(validate_source_id(source)), external_id.strip()),
        ).fetchone()
        if row is None:
            return None
        return ExternalRef(
            entity_type=EntityType(row["entity_type"]),
            entity_id=row["entity_id"],
            source=SourceId(row["source"]),
            external_id=row["external_id"],
            metodo=IdentityMethod(row["metodo"]),
            confianca=float(row["confianca"]),
        )

    def list_external_refs(
        self,
        *,
        entity_type: EntityType | None = None,
        entity_id: str | None = None,
        source: str | SourceId | None = None,
    ) -> list[ExternalRef]:
        conn = self._db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if entity_type is not None:
            clauses.append("entity_type = ?")
            params.append(entity_type.value)
        if entity_id is not None:
            clauses.append("entity_id = ?")
            params.append(entity_id)
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"""
            SELECT entity_type, entity_id, source, external_id, metodo, confianca
            FROM external_refs
            {where}
            ORDER BY entity_type, source, external_id
            """,
            tuple(params),
        ).fetchall()
        return [
            ExternalRef(
                entity_type=EntityType(row["entity_type"]),
                entity_id=row["entity_id"],
                source=SourceId(row["source"]),
                external_id=row["external_id"],
                metodo=IdentityMethod(row["metodo"]),
                confianca=float(row["confianca"]),
            )
            for row in rows
        ]

    def apply_external_ref_override(
        self,
        entity_type: EntityType,
        source: str | SourceId,
        external_id: str,
        new_entity_id: str,
        *,
        author: str,
        reason: str,
        created_at: datetime | None = None,
    ) -> ExternalRefOverrideRecord:
        """Aplica override manual auditavel de ExternalRef em transacao atomica."""
        ts = _require_utc(created_at, "created_at") if created_at is not None else _utc_now()
        src = validate_source_id(source)
        norm_ext = _require_non_empty(external_id, "external_id")
        norm_new = _require_non_empty(new_entity_id, "new_entity_id")
        norm_author = _require_non_empty(author, "author")
        norm_reason = _require_non_empty(reason, "reason")

        with self._db.transaction() as conn:
            self._assert_entity_exists(conn, entity_type, norm_new)
            existing = conn.execute(
                """
                SELECT entity_id FROM external_refs
                WHERE entity_type = ? AND source = ? AND external_id = ?
                """,
                (entity_type.value, str(src), norm_ext),
            ).fetchone()
            prev_id = str(existing["entity_id"]) if existing is not None else None

            cur = self._execute_write(
                conn,
                """
                INSERT INTO external_ref_overrides (
                    entity_type, source, external_id, previous_entity_id,
                    new_entity_id, author, reason, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entity_type.value,
                    str(src),
                    norm_ext,
                    prev_id,
                    norm_new,
                    norm_author,
                    norm_reason,
                    _dt_to_iso(ts),
                ),
            )
            override_id = int(cur.lastrowid) if cur.lastrowid is not None else None

            self._execute_write(
                conn,
                """
                INSERT INTO external_refs (
                    entity_type, entity_id, source, external_id, metodo, confianca, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 1.0, ?)
                ON CONFLICT(entity_type, source, external_id) DO UPDATE SET
                    entity_id = excluded.entity_id,
                    metodo = excluded.metodo,
                    confianca = excluded.confianca,
                    updated_at = excluded.updated_at
                """,
                (
                    entity_type.value,
                    norm_new,
                    str(src),
                    norm_ext,
                    IdentityMethod.MANUAL_OVERRIDE.value,
                    _dt_to_iso(ts),
                ),
            )

        return ExternalRefOverrideRecord(
            entity_type=entity_type,
            source=src,
            external_id=norm_ext,
            previous_entity_id=prev_id,
            new_entity_id=norm_new,
            author=norm_author,
            reason=norm_reason,
            created_at=ts,
            override_id=override_id,
        )

    def list_external_ref_overrides(
        self,
        *,
        entity_type: EntityType | None = None,
        source: str | SourceId | None = None,
        external_id: str | None = None,
    ) -> list[ExternalRefOverrideRecord]:
        conn = self._db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if entity_type is not None:
            clauses.append("entity_type = ?")
            params.append(entity_type.value)
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        if external_id is not None:
            clauses.append("external_id = ?")
            params.append(external_id.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM external_ref_overrides {where} ORDER BY override_id",
            tuple(params),
        ).fetchall()
        results: list[ExternalRefOverrideRecord] = []
        for row in rows:
            created = _iso_to_dt(row["created_at"])
            assert created is not None
            results.append(
                ExternalRefOverrideRecord(
                    override_id=int(row["override_id"]),
                    entity_type=EntityType(row["entity_type"]),
                    source=SourceId(row["source"]),
                    external_id=row["external_id"],
                    previous_entity_id=row["previous_entity_id"],
                    new_entity_id=row["new_entity_id"],
                    author=row["author"],
                    reason=row["reason"],
                    created_at=created,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Raw Snapshots (revisoes imutaveis preservadas)
    # ------------------------------------------------------------------

    def record_raw_snapshot(self, snapshot: RawSnapshotRecord) -> RawSnapshotRecord:
        """Registra snapshot bruto preservando revisoes por hash de conteudo.

        - Mesmo `(source, endpoint, resource_key, content_hash)` e idempotente:
          preserva revisao existente e atualiza `last_checked_at`.
        - Novo `content_hash` cria nova revisao (`max(revision) + 1`), preservando
          todas as revisoes anteriores intactas para auditoria e reconstrucao do banco.
        """
        meta_json = (
            json.dumps(dict(snapshot.metadata), sort_keys=True, ensure_ascii=False)
            if snapshot.metadata is not None
            else None
        )
        with self._db.transaction() as conn:
            existing = conn.execute(
                """
                SELECT * FROM raw_snapshots
                WHERE source = ? AND endpoint = ? AND resource_key = ? AND content_hash = ?
                """,
                (
                    str(snapshot.source),
                    snapshot.endpoint,
                    snapshot.resource_key,
                    snapshot.content_hash,
                ),
            ).fetchone()
            if existing is not None:
                self._execute_write(
                    conn,
                    """
                    UPDATE raw_snapshots
                    SET last_checked_at = ?,
                        match_id = COALESCE(?, match_id)
                    WHERE snapshot_id = ?
                    """,
                    (
                        _dt_to_iso(snapshot.last_checked_at or snapshot.fetched_at),
                        snapshot.match_id,
                        existing["snapshot_id"],
                    ),
                )
                refreshed = conn.execute(
                    "SELECT * FROM raw_snapshots WHERE snapshot_id = ?",
                    (existing["snapshot_id"],),
                ).fetchone()
                return self._row_to_raw_snapshot(refreshed)

            max_rev_row = conn.execute(
                """
                SELECT COALESCE(MAX(revision), 0) AS max_rev
                FROM raw_snapshots
                WHERE source = ? AND endpoint = ? AND resource_key = ?
                """,
                (str(snapshot.source), snapshot.endpoint, snapshot.resource_key),
            ).fetchone()
            next_revision = int(max_rev_row["max_rev"]) + 1
            cur = self._execute_write(
                conn,
                """
                INSERT INTO raw_snapshots (
                    source, endpoint, resource_key, revision, content_hash,
                    storage_path, http_status, match_id, fetched_at,
                    last_checked_at, payload_bytes, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(snapshot.source),
                    snapshot.endpoint,
                    snapshot.resource_key,
                    next_revision,
                    snapshot.content_hash,
                    snapshot.storage_path,
                    snapshot.http_status,
                    snapshot.match_id,
                    _dt_to_iso(snapshot.fetched_at),
                    _dt_to_iso(snapshot.last_checked_at or snapshot.fetched_at),
                    snapshot.payload_bytes,
                    meta_json,
                ),
            )
            row = conn.execute(
                "SELECT * FROM raw_snapshots WHERE snapshot_id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return self._row_to_raw_snapshot(row)

    def _row_to_raw_snapshot(self, row: sqlite3.Row) -> RawSnapshotRecord:
        fetched = _iso_to_dt(row["fetched_at"])
        checked = _iso_to_dt(row["last_checked_at"])
        assert fetched is not None and checked is not None
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else None
        return RawSnapshotRecord(
            snapshot_id=int(row["snapshot_id"]),
            source=SourceId(row["source"]),
            endpoint=row["endpoint"],
            resource_key=row["resource_key"],
            revision=int(row["revision"]),
            content_hash=row["content_hash"],
            storage_path=row["storage_path"],
            http_status=row["http_status"],
            match_id=row["match_id"],
            fetched_at=fetched,
            last_checked_at=checked,
            payload_bytes=row["payload_bytes"],
            metadata=meta,
        )

    def list_raw_snapshots(
        self,
        *,
        source: str | SourceId | None = None,
        endpoint: str | None = None,
        resource_key: str | None = None,
        match_id: str | None = None,
    ) -> list[RawSnapshotRecord]:
        conn = self._db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if source is not None:
            clauses.append("source = ?")
            params.append(str(validate_source_id(source)))
        if endpoint is not None:
            clauses.append("endpoint = ?")
            params.append(endpoint)
        if resource_key is not None:
            clauses.append("resource_key = ?")
            params.append(resource_key)
        if match_id is not None:
            clauses.append("match_id = ?")
            params.append(match_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"""
            SELECT * FROM raw_snapshots {where}
            ORDER BY source, endpoint, resource_key, revision
            """,
            tuple(params),
        ).fetchall()
        return [self._row_to_raw_snapshot(row) for row in rows]

    def get_latest_raw_snapshot(
        self,
        source: str | SourceId,
        endpoint: str,
        resource_key: str,
    ) -> RawSnapshotRecord | None:
        conn = self._db.connect()
        row = conn.execute(
            """
            SELECT * FROM raw_snapshots
            WHERE source = ? AND endpoint = ? AND resource_key = ?
            ORDER BY revision DESC
            LIMIT 1
            """,
            (str(validate_source_id(source)), endpoint, resource_key),
        ).fetchone()
        return self._row_to_raw_snapshot(row) if row is not None else None

    # ------------------------------------------------------------------
    # Parser Versions & Atomic Reprocessing
    # ------------------------------------------------------------------

    def register_parser_version(self, record: ParserVersionRecord) -> None:
        with self._db.transaction() as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO parser_versions (version, description, code_hash, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    description = COALESCE(excluded.description, parser_versions.description),
                    code_hash = COALESCE(excluded.code_hash, parser_versions.code_hash)
                """,
                (
                    record.version,
                    record.description,
                    record.code_hash,
                    _dt_to_iso(record.created_at),
                ),
            )

    def get_parser_version(self, version: str) -> ParserVersionRecord | None:
        conn = self._db.connect()
        row = conn.execute(
            "SELECT * FROM parser_versions WHERE version = ?",
            (version,),
        ).fetchone()
        if row is None:
            return None
        created = _iso_to_dt(row["created_at"])
        assert created is not None
        return ParserVersionRecord(
            version=row["version"],
            description=row["description"],
            code_hash=row["code_hash"],
            created_at=created,
        )

    def reprocess_match_parser(
        self,
        match_id: str,
        source: str | SourceId,
        parser_version: str,
        *,
        shots: Iterable[Shot],
        derived_team_stats: Iterable[TeamMatchStat] = (),
        derived_player_stats: Iterable[PlayerMatchStat] = (),
        derived_events: Iterable[MatchEvent] | None = None,
        raw_snapshot_id: int | None = None,
        status: str = "ok",
        notes: str | None = None,
        processed_at: datetime | None = None,
    ) -> dict[str, int]:
        """Reprocessa derivacoes do parser em uma unica transacao atomica da partida.

        - Atualiza ou insere os chutes correntes sem duplicar `(source, match_id, source_event_id)`.
        - Remove chutes obsoletos do mesmo `(match_id, source)` que nao existem mais na nova rodada
          do parser (e em cascata eventuais previsoes xG ligadas a esses chutes obsoletos).
        - Remove observacoes derivadas obsoletas (`derivation_kind = 'parser'`) em `match_stats`
          e opcionalmente `match_events` sem tocar em observacoes brutas/boxscore nem de outras fontes.
        - Registra auditoria em `parser_runs`.
        """
        src = validate_source_id(source)
        norm_pv = _require_non_empty(parser_version, "parser_version")
        ts = _require_utc(processed_at, "processed_at") if processed_at is not None else _utc_now()
        shots_list = list(shots)
        team_stats_list = list(derived_team_stats)
        player_stats_list = list(derived_player_stats)
        events_list = list(derived_events) if derived_events is not None else None

        for shot in shots_list:
            if shot.match_id != match_id or shot.source != src:
                raise StoreIntegrityError(
                    f"Shot '{shot.shot_id}' pertence a ({shot.match_id}, {shot.source}), "
                    f"esperado ({match_id}, {src})."
                )
        for stat in team_stats_list:
            if stat.match_id != match_id or stat.source != src:
                raise StoreIntegrityError(
                    f"TeamMatchStat '{stat.metric_key}' pertence a ({stat.match_id}, {stat.source}), "
                    f"esperado ({match_id}, {src})."
                )
        for stat in player_stats_list:
            if stat.match_id != match_id or stat.source != src:
                raise StoreIntegrityError(
                    f"PlayerMatchStat '{stat.metric_key}' pertence a ({stat.match_id}, {stat.source}), "
                    f"esperado ({match_id}, {src})."
                )
        if events_list is not None:
            for ev in events_list:
                if ev.match_id != match_id or ev.source != src:
                    raise StoreIntegrityError(
                        f"MatchEvent '{ev.id}' pertence a ({ev.match_id}, {ev.source}), "
                        f"esperado ({match_id}, {src})."
                    )

        with self._db.match_transaction(match_id) as conn:
            self._assert_entity_exists(conn, EntityType.MATCH, match_id)
            pv_row = conn.execute(
                "SELECT 1 FROM parser_versions WHERE version = ?", (norm_pv,)
            ).fetchone()
            if pv_row is None:
                raise UnresolvedEntityError(
                    f"parser_version '{norm_pv}' nao registrada em parser_versions."
                )

            # 1. Upsert current shots & prune obsolete shots for (match_id, source)
            for shot in shots_list:
                self.upsert_shot(shot, parser_version=norm_pv)
            keep_shot_keys = {s.source_event_id for s in shots_list}
            existing_shots = conn.execute(
                "SELECT shot_id, source_event_id FROM shots WHERE match_id = ? AND source = ?",
                (match_id, str(src)),
            ).fetchall()
            obsolete_shot_ids = [
                row["shot_id"]
                for row in existing_shots
                if row["source_event_id"] not in keep_shot_keys
            ]
            for obsolete_id in obsolete_shot_ids:
                conn.execute("DELETE FROM shots WHERE shot_id = ?", (obsolete_id,))

            # 2. Optional parser-derived events
            removed_events = 0
            upserted_events = 0
            if events_list is not None:
                for ev in events_list:
                    self.upsert_match_event(
                        ev, derivation_kind="parser", parser_version=norm_pv
                    )
                    upserted_events += 1
                keep_ev_keys = {ev.source_event_id for ev in events_list}
                existing_events = conn.execute(
                    """
                    SELECT id, source_event_id FROM match_events
                    WHERE match_id = ? AND source = ? AND derivation_kind = 'parser'
                    """,
                    (match_id, str(src)),
                ).fetchall()
                for row in existing_events:
                    if row["source_event_id"] not in keep_ev_keys:
                        conn.execute("DELETE FROM match_events WHERE id = ?", (row["id"],))
                        removed_events += 1

            # 3. Parser-derived EAV stats (never touch non-derived boxscore stats)
            keep_stat_keys: set[tuple[str, str, str]] = set()
            for tstat in team_stats_list:
                self.upsert_team_stat(
                    tstat, derivation_kind="parser", parser_version=norm_pv
                )
                keep_stat_keys.add((tstat.team_id, MetricScope.TEAM.value, tstat.metric_key))
            for pstat in player_stats_list:
                self.upsert_player_stat(
                    pstat, derivation_kind="parser", parser_version=norm_pv
                )
                keep_stat_keys.add((pstat.player_id, MetricScope.PLAYER.value, pstat.metric_key))

            existing_derived = conn.execute(
                """
                SELECT id, entity_id, scope, metric_key
                FROM match_stats
                WHERE match_id = ? AND source = ? AND derivation_kind = 'parser'
                """,
                (match_id, str(src)),
            ).fetchall()
            removed_stats = 0
            for row in existing_derived:
                key = (row["entity_id"], row["scope"], row["metric_key"])
                if key not in keep_stat_keys:
                    conn.execute("DELETE FROM match_stats WHERE id = ?", (row["id"],))
                    removed_stats += 1

            # 4. Audit parser run
            self._execute_write(
                conn,
                """
                INSERT INTO parser_runs (
                    match_id, source, parser_version, raw_snapshot_id,
                    shots_count, derived_stats_count, status, notes, processed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    match_id,
                    str(src),
                    norm_pv,
                    raw_snapshot_id,
                    len(shots_list),
                    len(team_stats_list) + len(player_stats_list),
                    status,
                    notes,
                    _dt_to_iso(ts),
                ),
            )

        return {
            "upserted_shots": len(shots_list),
            "removed_shots": len(obsolete_shot_ids),
            "upserted_derived_stats": len(team_stats_list) + len(player_stats_list),
            "removed_derived_stats": removed_stats,
            "upserted_derived_events": upserted_events,
            "removed_derived_events": removed_events,
        }

    # ------------------------------------------------------------------
    # xG Model Versions & Versioned xG Predictions (OOF vs Final-Fit)
    # ------------------------------------------------------------------

    def register_xg_model_version(self, record: XGModelVersionRecord) -> None:
        meta_json = (
            json.dumps(dict(record.metadata), sort_keys=True, ensure_ascii=False)
            if record.metadata is not None
            else None
        )
        with self._db.transaction() as conn:
            self._execute_write(
                conn,
                """
                INSERT INTO xg_model_versions (
                    model_version, parser_version, training_cutoff,
                    calibration_method, artifact_path, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_version) DO UPDATE SET
                    parser_version = excluded.parser_version,
                    training_cutoff = excluded.training_cutoff,
                    calibration_method = excluded.calibration_method,
                    artifact_path = excluded.artifact_path,
                    metadata_json = excluded.metadata_json
                """,
                (
                    record.model_version,
                    record.parser_version,
                    record.training_cutoff,
                    record.calibration_method,
                    record.artifact_path,
                    meta_json,
                    _dt_to_iso(record.created_at),
                ),
            )

    def get_xg_model_version(self, model_version: str) -> XGModelVersionRecord | None:
        conn = self._db.connect()
        row = conn.execute(
            "SELECT * FROM xg_model_versions WHERE model_version = ?",
            (model_version,),
        ).fetchone()
        if row is None:
            return None
        created = _iso_to_dt(row["created_at"])
        assert created is not None
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else None
        return XGModelVersionRecord(
            model_version=row["model_version"],
            parser_version=row["parser_version"],
            training_cutoff=row["training_cutoff"],
            calibration_method=row["calibration_method"],
            artifact_path=row["artifact_path"],
            metadata=meta,
            created_at=created,
        )

    def upsert_xg_prediction(self, prediction: XGPredictionRecord) -> XGPredictionRecord:
        """Persiste previsao xG versionada por (shot_id, model_version, cutoff, is_oof, fold_id).

        OOF (`is_oof=True`) e ajuste final (`is_oof=False`) coexistem em linhas distintas;
        gravar um ajuste final nunca sobrescreve previsoes historicas OOF.
        """
        with self._db.match_transaction(prediction.match_id) as conn:
            shot_row = conn.execute(
                "SELECT match_id FROM shots WHERE shot_id = ?",
                (prediction.shot_id,),
            ).fetchone()
            if shot_row is None:
                raise UnresolvedEntityError(
                    f"shot_id '{prediction.shot_id}' nao existe na tabela 'shots'."
                )
            if shot_row["match_id"] != prediction.match_id:
                raise StoreIntegrityError(
                    f"shot_id '{prediction.shot_id}' pertence a partida '{shot_row['match_id']}', "
                    f"nao a '{prediction.match_id}'."
                )

            self._execute_write(
                conn,
                """
                INSERT INTO xg_predictions (
                    shot_id, match_id, model_version, cutoff, is_oof,
                    fold_id, xg_prob, raw_score, predicted_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(shot_id, model_version, cutoff, is_oof, fold_id) DO UPDATE SET
                    xg_prob = excluded.xg_prob,
                    raw_score = excluded.raw_score,
                    predicted_at = excluded.predicted_at
                """,
                (
                    prediction.shot_id,
                    prediction.match_id,
                    prediction.model_version,
                    prediction.cutoff,
                    int(prediction.is_oof),
                    prediction.fold_id,
                    prediction.xg_prob,
                    prediction.raw_score,
                    _dt_to_iso(prediction.predicted_at),
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM xg_predictions
                WHERE shot_id = ? AND model_version = ? AND cutoff = ?
                  AND is_oof = ? AND fold_id = ?
                """,
                (
                    prediction.shot_id,
                    prediction.model_version,
                    prediction.cutoff,
                    int(prediction.is_oof),
                    prediction.fold_id,
                ),
            ).fetchone()
            return self._row_to_xg_prediction(row)

    def _row_to_xg_prediction(self, row: sqlite3.Row) -> XGPredictionRecord:
        predicted = _iso_to_dt(row["predicted_at"])
        assert predicted is not None
        return XGPredictionRecord(
            prediction_id=int(row["prediction_id"]),
            shot_id=row["shot_id"],
            match_id=row["match_id"],
            model_version=row["model_version"],
            cutoff=row["cutoff"],
            is_oof=bool(row["is_oof"]),
            fold_id=row["fold_id"],
            xg_prob=float(row["xg_prob"]),
            raw_score=row["raw_score"],
            predicted_at=predicted,
        )

    def list_xg_predictions(
        self,
        *,
        match_id: str | None = None,
        shot_id: str | None = None,
        model_version: str | None = None,
        cutoff: str | None = None,
        is_oof: bool | None = None,
    ) -> list[XGPredictionRecord]:
        conn = self._db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if match_id is not None:
            clauses.append("match_id = ?")
            params.append(match_id)
        if shot_id is not None:
            clauses.append("shot_id = ?")
            params.append(shot_id)
        if model_version is not None:
            clauses.append("model_version = ?")
            params.append(model_version)
        if cutoff is not None:
            clauses.append("cutoff = ?")
            params.append(cutoff)
        if is_oof is not None:
            clauses.append("is_oof = ?")
            params.append(int(is_oof))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"""
            SELECT * FROM xg_predictions {where}
            ORDER BY match_id, shot_id, model_version, cutoff, is_oof, fold_id
            """,
            tuple(params),
        ).fetchall()
        return [self._row_to_xg_prediction(row) for row in rows]

    def get_match_xg_totals(
        self,
        match_id: str,
        *,
        model_version: str,
        cutoff: str,
        is_oof: bool,
        valid_shots_only: bool = True,
    ) -> dict[str, float]:
        """Soma xg_prob por time para uma versao/cutoff/regime (OOF vs final-fit)."""
        conn = self._db.connect()
        valid_clause = "AND s.validade = 'valido' AND s.var_overturned = 0" if valid_shots_only else ""
        rows = conn.execute(
            f"""
            SELECT s.team_id, SUM(p.xg_prob) AS xg_total
            FROM xg_predictions p
            JOIN shots s ON s.shot_id = p.shot_id
            WHERE p.match_id = ? AND p.model_version = ? AND p.cutoff = ? AND p.is_oof = ?
            {valid_clause}
            GROUP BY s.team_id
            ORDER BY s.team_id
            """,
            (match_id, model_version, cutoff, int(is_oof)),
        ).fetchall()
        return {str(row["team_id"]): float(row["xg_total"]) for row in rows}

    # ------------------------------------------------------------------
    # Reproducible Parquet Export
    # ------------------------------------------------------------------

    def _collect_table_rows(self, table_name: str) -> list[dict[str, Any]]:
        conn = self._db.connect()
        if table_name == "competitions":
            rows = conn.execute(
                "SELECT id, nome, temporada, tipo, status FROM competitions ORDER BY temporada, id"
            ).fetchall()
            return [dict(r) for r in rows]

        if table_name == "teams":
            rows = conn.execute(
                "SELECT id, nome, nome_popular, sigla, escudo FROM teams ORDER BY id"
            ).fetchall()
            return [dict(r) for r in rows]

        if table_name == "matches":
            rows = conn.execute(
                "SELECT * FROM matches ORDER BY season, COALESCE(data_hora, ''), id"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                prov_map = self._load_match_provenance(conn, r["id"])
                prov_payload = {
                    k: {
                        "source": str(v.source),
                        "fetched_at": _dt_to_iso(v.fetched_at),
                        "observed_at": _dt_to_iso(v.observed_at),
                    }
                    for k, v in sorted(prov_map.items())
                }
                out.append({
                    "id": r["id"],
                    "competition_id": r["competition_id"],
                    "season": r["season"],
                    "rodada": r["rodada"],
                    "data_hora": _iso_to_dt(r["data_hora"]),
                    "mandante_id": r["mandante_id"],
                    "visitante_id": r["visitante_id"],
                    "placar_m": r["placar_m"],
                    "placar_v": r["placar_v"],
                    "status": r["status"],
                    "mando": r["mando"],
                    "fetched_at": _iso_to_dt(r["fetched_at"]),
                    "stat_provenance_json": json.dumps(prov_payload, sort_keys=True, ensure_ascii=False),
                })
            return out

        if table_name == "players":
            rows = conn.execute("SELECT * FROM players ORDER BY id").fetchall()
            return [
                {
                    "id": r["id"],
                    "nome": r["nome"],
                    "nome_popular": r["nome_popular"],
                    "data_nascimento": _iso_to_date(r["data_nascimento"]),
                    "altura": r["altura"],
                    "peso": r["peso"],
                    "nacionalidade": r["nacionalidade"],
                    "posicao": r["posicao"],
                }
                for r in rows
            ]

        if table_name == "match_stats":
            rows = conn.execute(
                """
                SELECT match_id, entity_id, team_id, player_id, scope, side,
                       metric_key, value, source, fetched_at, observed_at,
                       unit, definition_id, derivation_kind, parser_version
                FROM match_stats
                ORDER BY match_id, scope, entity_id, metric_key, source
                """
            ).fetchall()
            return [
                {
                    "match_id": r["match_id"],
                    "entity_id": r["entity_id"],
                    "team_id": r["team_id"],
                    "player_id": r["player_id"],
                    "scope": r["scope"],
                    "side": r["side"],
                    "metric_key": r["metric_key"],
                    "value": float(r["value"]),
                    "source": r["source"],
                    "fetched_at": _iso_to_dt(r["fetched_at"]),
                    "observed_at": _iso_to_dt(r["observed_at"]),
                    "unit": r["unit"],
                    "definition_id": r["definition_id"],
                    "derivation_kind": r["derivation_kind"],
                    "parser_version": r["parser_version"],
                }
                for r in rows
            ]

        if table_name == "match_events":
            rows = conn.execute(
                """
                SELECT * FROM match_events
                ORDER BY match_id, ordem, source, source_event_id, id
                """
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "match_id": r["match_id"],
                    "source_event_id": r["source_event_id"],
                    "source": r["source"],
                    "fetched_at": _iso_to_dt(r["fetched_at"]),
                    "ordem": r["ordem"],
                    "minuto": r["minuto"],
                    "acrescimo": r["acrescimo"],
                    "tipo": r["tipo"],
                    "player_id": r["player_id"],
                    "team_id": r["team_id"],
                    "descricao": r["descricao"],
                    "validade": r["validade"],
                    "annulled_by_event_id": r["annulled_by_event_id"],
                    "derivation_kind": r["derivation_kind"],
                    "parser_version": r["parser_version"],
                }
                for r in rows
            ]

        if table_name == "shots":
            rows = conn.execute(
                """
                SELECT * FROM shots
                ORDER BY match_id, ordem, source, source_event_id, shot_id
                """
            ).fetchall()
            return [
                {
                    "shot_id": r["shot_id"],
                    "match_id": r["match_id"],
                    "source": r["source"],
                    "source_event_id": r["source_event_id"],
                    "ordem": r["ordem"],
                    "fetched_at": _iso_to_dt(r["fetched_at"]),
                    "team_id": r["team_id"],
                    "player_id": r["player_id"],
                    "minuto": r["minuto"],
                    "acrescimo": r["acrescimo"],
                    "result": r["result"],
                    "zone": r["zone"],
                    "body_kind": r["body_kind"],
                    "assisted": None if r["assisted"] is None else bool(r["assisted"]),
                    "is_penalty": bool(r["is_penalty"]),
                    "var_overturned": bool(r["var_overturned"]),
                    "xg_shot": r["xg_shot"],
                    "validade": r["validade"],
                    "annulled_by_event_id": r["annulled_by_event_id"],
                    "distance_hint": r["distance_hint"],
                    "parser_version": r["parser_version"],
                }
                for r in rows
            ]

        if table_name == "team_aliases":
            rows = conn.execute(
                "SELECT source, alias_normalizado, team_id FROM team_aliases ORDER BY source, alias_normalizado"
            ).fetchall()
            return [dict(r) for r in rows]

        if table_name == "lineups":
            rows = conn.execute(
                "SELECT * FROM lineups ORDER BY match_id, team_id, source"
            ).fetchall()
            out_lineups: list[dict[str, Any]] = []
            for r in rows:
                lineup = self._row_to_lineup(conn, r)
                out_lineups.append({
                    "match_id": lineup.match_id,
                    "team_id": lineup.team_id,
                    "source": str(lineup.source),
                    "formacao": lineup.formacao,
                    "tecnico": lineup.tecnico,
                    "titulares": list(lineup.titulares),
                    "reservas": list(lineup.reservas),
                    "observed_at": lineup.observed_at,
                    "fetched_at": lineup.fetched_at,
                })
            return out_lineups

        if table_name == "player_appearances":
            rows = conn.execute(
                "SELECT * FROM player_appearances ORDER BY match_id, player_id, source"
            ).fetchall()
            return [
                {
                    "match_id": r["match_id"],
                    "player_id": r["player_id"],
                    "team_id": r["team_id"],
                    "source": r["source"],
                    "minutos": r["minutos"],
                    "papel": r["papel"],
                    "observed_at": _iso_to_dt(r["observed_at"]),
                    "fetched_at": _iso_to_dt(r["fetched_at"]),
                    "validade": r["validade"],
                }
                for r in rows
            ]

        if table_name == "market_odds":
            rows = conn.execute(
                "SELECT * FROM market_odds ORDER BY match_id, tipo, source, bookmaker"
            ).fetchall()
            return [
                {
                    "match_id": r["match_id"],
                    "bookmaker": r["bookmaker"],
                    "tipo": r["tipo"],
                    "source": r["source"],
                    "home": float(r["home"]),
                    "draw": float(r["draw"]),
                    "away": float(r["away"]),
                    "observed_at": _iso_to_dt(r["observed_at"]),
                    "fetched_at": _iso_to_dt(r["fetched_at"]),
                }
                for r in rows
            ]

        if table_name == "external_refs":
            rows = conn.execute(
                "SELECT * FROM external_refs ORDER BY entity_type, source, external_id"
            ).fetchall()
            return [
                {
                    "entity_type": r["entity_type"],
                    "entity_id": r["entity_id"],
                    "source": r["source"],
                    "external_id": r["external_id"],
                    "metodo": r["metodo"],
                    "confianca": float(r["confianca"]),
                    "updated_at": _iso_to_dt(r["updated_at"]),
                }
                for r in rows
            ]

        if table_name == "external_ref_overrides":
            rows = conn.execute(
                "SELECT * FROM external_ref_overrides ORDER BY override_id"
            ).fetchall()
            return [
                {
                    "override_id": r["override_id"],
                    "entity_type": r["entity_type"],
                    "source": r["source"],
                    "external_id": r["external_id"],
                    "previous_entity_id": r["previous_entity_id"],
                    "new_entity_id": r["new_entity_id"],
                    "author": r["author"],
                    "reason": r["reason"],
                    "created_at": _iso_to_dt(r["created_at"]),
                }
                for r in rows
            ]

        if table_name == "raw_snapshots":
            rows = conn.execute(
                "SELECT * FROM raw_snapshots ORDER BY source, endpoint, resource_key, revision"
            ).fetchall()
            return [
                {
                    "snapshot_id": r["snapshot_id"],
                    "source": r["source"],
                    "endpoint": r["endpoint"],
                    "resource_key": r["resource_key"],
                    "revision": r["revision"],
                    "content_hash": r["content_hash"],
                    "storage_path": r["storage_path"],
                    "http_status": r["http_status"],
                    "match_id": r["match_id"],
                    "fetched_at": _iso_to_dt(r["fetched_at"]),
                    "last_checked_at": _iso_to_dt(r["last_checked_at"]),
                    "payload_bytes": r["payload_bytes"],
                    "metadata_json": r["metadata_json"],
                }
                for r in rows
            ]

        if table_name == "parser_versions":
            rows = conn.execute(
                "SELECT * FROM parser_versions ORDER BY version"
            ).fetchall()
            return [
                {
                    "version": r["version"],
                    "description": r["description"],
                    "code_hash": r["code_hash"],
                    "created_at": _iso_to_dt(r["created_at"]),
                }
                for r in rows
            ]

        if table_name == "xg_model_versions":
            rows = conn.execute(
                "SELECT * FROM xg_model_versions ORDER BY model_version"
            ).fetchall()
            return [
                {
                    "model_version": r["model_version"],
                    "parser_version": r["parser_version"],
                    "training_cutoff": r["training_cutoff"],
                    "calibration_method": r["calibration_method"],
                    "artifact_path": r["artifact_path"],
                    "metadata_json": r["metadata_json"],
                    "created_at": _iso_to_dt(r["created_at"]),
                }
                for r in rows
            ]

        if table_name == "xg_predictions":
            rows = conn.execute(
                """
                SELECT * FROM xg_predictions
                ORDER BY match_id, shot_id, model_version, cutoff, is_oof, fold_id
                """
            ).fetchall()
            return [
                {
                    "prediction_id": r["prediction_id"],
                    "shot_id": r["shot_id"],
                    "match_id": r["match_id"],
                    "model_version": r["model_version"],
                    "cutoff": r["cutoff"],
                    "is_oof": bool(r["is_oof"]),
                    "fold_id": r["fold_id"],
                    "xg_prob": float(r["xg_prob"]),
                    "raw_score": r["raw_score"],
                    "predicted_at": _iso_to_dt(r["predicted_at"]),
                }
                for r in rows
            ]

        raise ValueError(
            f"Tabela nao suportada para exportacao Parquet: {table_name!r}. "
            f"Opcoes validas: {', '.join(EXPORTABLE_TABLES)}."
        )

    def _write_arrow_parquet(
        self,
        *,
        table_name: str,
        schema: pa.Schema,
        rows: list[dict[str, Any]],
        output_path: Path,
        exported_at: datetime,
    ) -> ParquetExportManifest:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        columns_data = {
            field.name: pa.array([row[field.name] for row in rows], type=field.type)
            for field in schema
        }

        sources = tuple(
            sorted({str(r["source"]) for r in rows if "source" in r and r["source"] is not None})
        )
        parser_versions = tuple(
            sorted(
                {
                    str(r["parser_version"])
                    for r in rows
                    if "parser_version" in r and r["parser_version"] is not None
                }
                | (
                    {str(r["version"]) for r in rows if r["version"] is not None}
                    if table_name == "parser_versions"
                    else set()
                )
            )
        )
        model_versions = tuple(
            sorted(
                {
                    str(r["model_version"])
                    for r in rows
                    if "model_version" in r and r["model_version"] is not None
                }
            )
        )

        meta: dict[bytes, bytes] = {
            b"cbp.table_name": table_name.encode("utf-8"),
            b"cbp.schema_version": SCHEMA_VERSION.encode("utf-8"),
            b"cbp.row_count": str(len(rows)).encode("utf-8"),
            b"cbp.sources": json.dumps(list(sources), ensure_ascii=False).encode("utf-8"),
            b"cbp.parser_versions": json.dumps(list(parser_versions), ensure_ascii=False).encode("utf-8"),
            b"cbp.model_versions": json.dumps(list(model_versions), ensure_ascii=False).encode("utf-8"),
            b"cbp.exported_at": exported_at.astimezone(timezone.utc).isoformat().encode("utf-8"),
        }
        enriched_schema = schema.with_metadata(meta)
        arrow_table = pa.table(columns_data, schema=enriched_schema)
        pq.write_table(
            arrow_table,
            output_path,
            compression="snappy",
            use_dictionary=True,
            write_statistics=True,
        )

        return ParquetExportManifest(
            table_name=table_name,
            output_path=output_path.resolve(),
            row_count=len(rows),
            schema_version=SCHEMA_VERSION,
            columns=tuple((field.name, str(field.type)) for field in schema),
            sources=sources,
            parser_versions=parser_versions,
            model_versions=model_versions,
            exported_at=exported_at.astimezone(timezone.utc),
            sha256=_sha256_file(output_path),
        )

    def export_table_to_parquet(
        self,
        table_name: str,
        output_path: Path | str,
        *,
        exported_at: datetime | None = None,
    ) -> ParquetExportManifest:
        """Exporta tabela do banco para Parquet reproduzivel com schema explicito e proveniencia."""
        if table_name not in _PARQUET_SCHEMAS:
            raise ValueError(
                f"Tabela nao suportada para exportacao Parquet: {table_name!r}."
            )
        ts = _require_utc(exported_at, "exported_at") if exported_at is not None else _utc_now()
        rows = self._collect_table_rows(table_name)
        return self._write_arrow_parquet(
            table_name=table_name,
            schema=_PARQUET_SCHEMAS[table_name],
            rows=rows,
            output_path=Path(output_path),
            exported_at=ts,
        )

    def export_resolved_stats_to_parquet(
        self,
        output_path: Path | str,
        scope: MetricScope,
        *,
        source_policy: SourcePolicy | None = None,
        season: int | None = None,
        exported_at: datetime | None = None,
    ) -> ParquetExportManifest:
        """Exporta estatisticas resolvidas pela SourcePolicy injetada preservando proveniencia."""
        policy = self._resolve_policy(source_policy)
        ts = _require_utc(exported_at, "exported_at") if exported_at is not None else _utc_now()
        matches = self.list_matches(season=season)
        rows: list[dict[str, Any]] = []
        for match in matches:
            merged = self.query_resolved_stats(match.id, scope, source_policy=policy)
            for (_, _, _), res in sorted(merged.items(), key=lambda kv: (kv[0][0], kv[0][2])):
                sel = res.selected
                rows.append({
                    "match_id": match.id,
                    "entity_id": res.entity_id,
                    "scope": res.scope.value,
                    "metric_key": res.metric_key,
                    "status": res.status,
                    "value": sel.value if sel is not None else None,
                    "source": str(sel.source) if sel is not None else None,
                    "unit": sel.unit if sel is not None else None,
                    "definition_id": sel.definition_id if sel is not None else None,
                    "fetched_at": sel.fetched_at if sel is not None else None,
                    "observed_at": sel.observed_at if sel is not None else None,
                    "has_divergence": res.divergence is not None,
                    "divergence_reason": res.divergence.reason if res.divergence is not None else None,
                    "raw_observation_count": len(res.raw_observations),
                })
        return self._write_arrow_parquet(
            table_name=f"resolved_{scope.value}_stats",
            schema=_RESOLVED_STATS_SCHEMA,
            rows=rows,
            output_path=Path(output_path),
            exported_at=ts,
        )

    def export_all_parquet(
        self,
        output_dir: Path | str,
        *,
        tables: Iterable[str] | None = None,
        exported_at: datetime | None = None,
    ) -> dict[str, ParquetExportManifest]:
        """Exporta todas (ou um subconjunto de) tabelas e grava `manifest.json` reproduzivel."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = _require_utc(exported_at, "exported_at") if exported_at is not None else _utc_now()
        selected = tuple(tables) if tables is not None else EXPORTABLE_TABLES

        manifests: dict[str, ParquetExportManifest] = {}
        for name in selected:
            manifests[name] = self.export_table_to_parquet(
                name,
                out_dir / f"{name}.parquet",
                exported_at=ts,
            )

        manifest_payload = {
            "schema_version": SCHEMA_VERSION,
            "exported_at": ts.isoformat(),
            "tables": {
                name: {
                    "file": m.output_path.name,
                    "row_count": m.row_count,
                    "columns": [[c, t] for c, t in m.columns],
                    "sources": list(m.sources),
                    "parser_versions": list(m.parser_versions),
                    "model_versions": list(m.model_versions),
                    "sha256": m.sha256,
                }
                for name, m in sorted(manifests.items())
            },
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return manifests


__all__ = [
    "EXPORTABLE_TABLES",
    "ExternalRefOverrideRecord",
    "ParquetExportManifest",
    "ParserVersionRecord",
    "RawSnapshotRecord",
    "StoreRepository",
    "XGModelVersionRecord",
    "XGPredictionRecord",
]
