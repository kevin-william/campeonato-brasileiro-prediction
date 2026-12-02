"""Entidades fechadas e value objects do dominio (independentes de fontes).

Contratos (PLANO §2.2 e R01):
- Zero dependencia de fontes, persistencia, HTTP ou bibliotecas de ML.
- SourceId e uma string validada e extensivel (sem enum fechado de provedores).
- Timestamps obrigatorios (fetched_at) exigem datetime timezone-aware em UTC.
- Valores ausentes permanecem None (nunca sao convertidos silenciosamente em zero).
- Entidades sao imutaveis (frozen dataclasses) com colecoes imutaveis.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import StrEnum
from types import MappingProxyType

_SOURCE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")


class DomainValidationError(ValueError):
    """Erro de violacao de invariante do dominio."""


class SourceId(str):
    """Identificador validado e extensivel de fonte de dados.

    Aceita qualquer fonte futura sem exigir alteracao no dominio.
    """

    def __new__(cls, value: str) -> SourceId:
        if not isinstance(value, str):
            raise DomainValidationError(
                f"SourceId deve ser str, recebido {type(value).__name__}."
            )
        normalized = value.strip().lower()
        if not _SOURCE_ID_PATTERN.fullmatch(normalized):
            raise DomainValidationError(
                f"SourceId invalido: {value!r}. Use [a-z][a-z0-9_-]{{1,63}}."
            )
        return super().__new__(cls, normalized)


def validate_source_id(value: str | SourceId) -> SourceId:
    """Valida e normaliza um SourceId."""
    return value if isinstance(value, SourceId) else SourceId(value)


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DomainValidationError(f"Campo '{field_name}' deve ser string nao vazia.")
    return value.strip()


def _optional_non_empty(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty(value, field_name)


def _require_utc(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise DomainValidationError(
            f"Campo '{field_name}' deve ser datetime, recebido {type(value).__name__}."
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise DomainValidationError(
            f"Campo '{field_name}' exige datetime timezone-aware (UTC)."
        )
    return value.astimezone(timezone.utc)


def _optional_utc(value: datetime | None, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _require_utc(value, field_name)


def _require_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainValidationError(
            f"Campo '{field_name}' deve ser numerico, recebido {type(value).__name__}."
        )
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric):
        raise DomainValidationError(f"Campo '{field_name}' deve ser finito.")
    return numeric


class CompetitionType(StrEnum):
    PONTOS_CORRIDOS = "pontos_corridos"
    MATA_MATA = "mata_mata"
    MISTO = "misto"
    DESCONHECIDO = "desconhecido"


class CompetitionStatus(StrEnum):
    AGENDADO = "agendado"
    EM_ANDAMENTO = "em_andamento"
    ENCERRADO = "encerrado"
    CANCELADO = "cancelado"
    DESCONHECIDO = "desconhecido"


class MatchStatus(StrEnum):
    AGENDADO = "agendado"
    EM_ANDAMENTO = "em_andamento"
    FINALIZADO = "finalizado"
    ADIADO = "adiado"
    CANCELADO = "cancelado"
    SUSPENSO = "suspenso"
    DESCONHECIDO = "desconhecido"


class MatchSide(StrEnum):
    HOME = "home"
    AWAY = "away"


class MatchVenueMode(StrEnum):
    MANDANTE_NORMAL = "mandante_normal"
    NEUTRO = "neutro"
    INVERTIDO = "invertido"
    DESCONHECIDO = "desconhecido"


class MatchEventType(StrEnum):
    GOAL = "gol"
    OWN_GOAL = "gol_contra"
    PENALTY_GOAL = "gol_penalti"
    YELLOW_CARD = "cartao_amarelo"
    RED_CARD = "cartao_vermelho"
    SECOND_YELLOW = "segundo_amarelo"
    SUBSTITUTION = "substituicao"
    VAR_DECISION = "decisao_var"
    OTHER = "outro"


class ValidityStatus(StrEnum):
    VALID = "valido"
    ANNULLED = "anulado"
    QUARANTINED = "quarentena"
    UNKNOWN = "desconhecido"


class ShotResult(StrEnum):
    GOAL = "gol"
    MISSED = "errado"
    SAVED = "defendido"
    BLOCKED = "bloqueado"
    OWN_GOAL = "contra"


class ShotZone(StrEnum):
    VERY_CLOSE = "muito_perto"
    SIX_YARD_BOX = "pequena_area"
    CENTRE_OF_BOX = "centro_area"
    SIDE_OF_BOX = "lateral_area"
    PENALTY_AREA = "area_penalti"
    TOP_OF_BOX = "entrada_area"
    OUTSIDE_BOX = "fora_area"
    UNKNOWN = "desconhecida"


class BodyKind(StrEnum):
    RIGHT_FOOT = "pe_direito"
    LEFT_FOOT = "pe_esquerdo"
    HEADER = "cabeceio"
    FREE_KICK = "falta"
    PENALTY = "penalti"
    VOLLEY = "voleio"
    OTHER = "outro"
    UNKNOWN = "desconhecido"


class PlayerRole(StrEnum):
    STARTER = "titular"
    SUBSTITUTE = "reserva"
    BENCH_UNUSED = "banco_nao_utilizado"
    UNKNOWN = "desconhecido"


class OddsType(StrEnum):
    OPENING = "abertura"
    CLOSING = "fechamento"


class EntityType(StrEnum):
    COMPETITION = "competition"
    TEAM = "team"
    MATCH = "match"
    PLAYER = "player"
    EVENT = "event"
    SHOT = "shot"


class IdentityMethod(StrEnum):
    EXACT_ID = "id_externo"
    EXACT_NAME_TEAM = "nome_exato_time"
    SURNAME_TEAM_ATTRS = "sobrenome_time_atributos"
    SURNAME_TEAM = "sobrenome_time"
    COMPOSITE_KEY = "chave_composta"
    MANUAL_OVERRIDE = "override_manual"


@dataclass(frozen=True, slots=True)
class FieldProvenance:
    """Proveniência auditavel de um campo especifico de uma entidade."""

    field_name: str
    source: SourceId
    fetched_at: datetime
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "field_name", _require_non_empty(self.field_name, "field_name"))
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "observed_at", _optional_utc(self.observed_at, "observed_at"))


@dataclass(frozen=True, slots=True)
class Competition:
    id: str
    nome: str
    temporada: int
    tipo: CompetitionType
    status: CompetitionStatus

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_non_empty(self.id, "id"))
        object.__setattr__(self, "nome", _require_non_empty(self.nome, "nome"))
        if isinstance(self.temporada, bool) or not isinstance(self.temporada, int) or self.temporada < 1900:
            raise DomainValidationError(f"Temporada invalida: {self.temporada!r}.")
        if not isinstance(self.tipo, CompetitionType):
            raise DomainValidationError("Campo 'tipo' deve ser CompetitionType.")
        if not isinstance(self.status, CompetitionStatus):
            raise DomainValidationError("Campo 'status' deve ser CompetitionStatus.")


@dataclass(frozen=True, slots=True)
class Team:
    id: str
    nome: str
    nome_popular: str | None = None
    sigla: str | None = None
    escudo: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_non_empty(self.id, "id"))
        object.__setattr__(self, "nome", _require_non_empty(self.nome, "nome"))
        object.__setattr__(self, "nome_popular", _optional_non_empty(self.nome_popular, "nome_popular"))
        object.__setattr__(self, "sigla", _optional_non_empty(self.sigla, "sigla"))
        object.__setattr__(self, "escudo", _optional_non_empty(self.escudo, "escudo"))


@dataclass(frozen=True, slots=True)
class Match:
    id: str
    competition_id: str
    season: int
    rodada: int | None
    data_hora: datetime | None
    mandante_id: str
    visitante_id: str
    placar_m: int | None
    placar_v: int | None
    status: MatchStatus
    mando: MatchVenueMode
    fetched_at: datetime
    stat_provenance: Mapping[str, FieldProvenance] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_non_empty(self.id, "id"))
        object.__setattr__(self, "competition_id", _require_non_empty(self.competition_id, "competition_id"))
        if isinstance(self.season, bool) or not isinstance(self.season, int) or self.season < 1900:
            raise DomainValidationError(f"Temporada invalida: {self.season!r}.")
        if self.rodada is not None:
            if isinstance(self.rodada, bool) or not isinstance(self.rodada, int) or self.rodada < 1:
                raise DomainValidationError(f"Rodada invalida: {self.rodada!r}.")
        object.__setattr__(self, "data_hora", _optional_utc(self.data_hora, "data_hora"))
        mandante = _require_non_empty(self.mandante_id, "mandante_id")
        visitante = _require_non_empty(self.visitante_id, "visitante_id")
        if mandante == visitante:
            raise DomainValidationError("mandante_id e visitante_id nao podem ser iguais.")
        object.__setattr__(self, "mandante_id", mandante)
        object.__setattr__(self, "visitante_id", visitante)
        for score_field, score_val in (("placar_m", self.placar_m), ("placar_v", self.placar_v)):
            if score_val is not None:
                if isinstance(score_val, bool) or not isinstance(score_val, int) or score_val < 0:
                    raise DomainValidationError(f"Campo '{score_field}' deve ser inteiro >= 0 ou None.")
        if not isinstance(self.status, MatchStatus):
            raise DomainValidationError("Campo 'status' deve ser MatchStatus.")
        if not isinstance(self.mando, MatchVenueMode):
            raise DomainValidationError("Campo 'mando' deve ser MatchVenueMode.")
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))

        prov_copy: dict[str, FieldProvenance] = {}
        for key, prov in self.stat_provenance.items():
            norm_key = _require_non_empty(key, "stat_provenance key")
            if not isinstance(prov, FieldProvenance):
                raise DomainValidationError(
                    f"stat_provenance['{norm_key}'] deve ser FieldProvenance."
                )
            if prov.field_name != norm_key:
                raise DomainValidationError(
                    f"Chave stat_provenance '{norm_key}' diverge de prov.field_name '{prov.field_name}'."
                )
            prov_copy[norm_key] = prov
        object.__setattr__(self, "stat_provenance", MappingProxyType(prov_copy))


@dataclass(frozen=True, slots=True)
class TeamMatchStat:
    match_id: str
    team_id: str
    side: MatchSide
    metric_key: str
    value: float
    source: SourceId
    fetched_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "match_id", _require_non_empty(self.match_id, "match_id"))
        object.__setattr__(self, "team_id", _require_non_empty(self.team_id, "team_id"))
        if not isinstance(self.side, MatchSide):
            raise DomainValidationError("Campo 'side' deve ser MatchSide.")
        object.__setattr__(self, "metric_key", _require_non_empty(self.metric_key, "metric_key"))
        object.__setattr__(self, "value", _require_finite(self.value, "value"))
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))


@dataclass(frozen=True, slots=True)
class Player:
    id: str
    nome: str
    nome_popular: str | None = None
    data_nascimento: date | None = None
    altura: float | None = None
    peso: float | None = None
    nacionalidade: str | None = None
    posicao: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_non_empty(self.id, "id"))
        object.__setattr__(self, "nome", _require_non_empty(self.nome, "nome"))
        object.__setattr__(self, "nome_popular", _optional_non_empty(self.nome_popular, "nome_popular"))
        if self.data_nascimento is not None and not isinstance(self.data_nascimento, date):
            raise DomainValidationError("Campo 'data_nascimento' deve ser date ou None.")
        if self.altura is not None:
            altura = _require_finite(self.altura, "altura")
            if altura <= 0:
                raise DomainValidationError("Campo 'altura' deve ser positivo.")
            object.__setattr__(self, "altura", altura)
        if self.peso is not None:
            peso = _require_finite(self.peso, "peso")
            if peso <= 0:
                raise DomainValidationError("Campo 'peso' deve ser positivo.")
            object.__setattr__(self, "peso", peso)
        object.__setattr__(self, "nacionalidade", _optional_non_empty(self.nacionalidade, "nacionalidade"))
        object.__setattr__(self, "posicao", _optional_non_empty(self.posicao, "posicao"))


@dataclass(frozen=True, slots=True)
class PlayerMatchStat:
    match_id: str
    player_id: str
    metric_key: str
    value: float
    source: SourceId
    fetched_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "match_id", _require_non_empty(self.match_id, "match_id"))
        object.__setattr__(self, "player_id", _require_non_empty(self.player_id, "player_id"))
        object.__setattr__(self, "metric_key", _require_non_empty(self.metric_key, "metric_key"))
        object.__setattr__(self, "value", _require_finite(self.value, "value"))
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))


@dataclass(frozen=True, slots=True)
class MatchEvent:
    id: str
    match_id: str
    source_event_id: str
    source: SourceId
    fetched_at: datetime
    ordem: int
    minuto: int | None
    tipo: MatchEventType
    player_id: str | None = None
    team_id: str | None = None
    descricao: str | None = None
    validade: ValidityStatus = ValidityStatus.VALID
    acrescimo: int | None = None
    annulled_by_event_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_non_empty(self.id, "id"))
        object.__setattr__(self, "match_id", _require_non_empty(self.match_id, "match_id"))
        object.__setattr__(self, "source_event_id", _require_non_empty(self.source_event_id, "source_event_id"))
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))
        if isinstance(self.ordem, bool) or not isinstance(self.ordem, int) or self.ordem < 0:
            raise DomainValidationError(f"Campo 'ordem' deve ser inteiro >= 0, recebido {self.ordem!r}.")
        if self.minuto is not None:
            if isinstance(self.minuto, bool) or not isinstance(self.minuto, int) or self.minuto < 0:
                raise DomainValidationError(f"Campo 'minuto' deve ser inteiro >= 0 ou None.")
        if self.acrescimo is not None:
            if isinstance(self.acrescimo, bool) or not isinstance(self.acrescimo, int) or self.acrescimo < 0:
                raise DomainValidationError("Campo 'acrescimo' deve ser inteiro >= 0 ou None.")
        if not isinstance(self.tipo, MatchEventType):
            raise DomainValidationError("Campo 'tipo' deve ser MatchEventType.")
        if not isinstance(self.validade, ValidityStatus):
            raise DomainValidationError("Campo 'validade' deve ser ValidityStatus.")
        object.__setattr__(self, "player_id", _optional_non_empty(self.player_id, "player_id"))
        object.__setattr__(self, "team_id", _optional_non_empty(self.team_id, "team_id"))
        object.__setattr__(self, "descricao", _optional_non_empty(self.descricao, "descricao"))
        object.__setattr__(
            self,
            "annulled_by_event_id",
            _optional_non_empty(self.annulled_by_event_id, "annulled_by_event_id"),
        )


@dataclass(frozen=True, slots=True)
class Shot:
    shot_id: str
    match_id: str
    source: SourceId
    source_event_id: str
    ordem: int
    fetched_at: datetime
    team_id: str
    player_id: str | None
    minuto: int | None
    result: ShotResult
    zone: ShotZone
    body_kind: BodyKind
    assisted: bool | None = None
    is_penalty: bool = False
    var_overturned: bool = False
    xg_shot: float | None = None
    validade: ValidityStatus = ValidityStatus.VALID
    acrescimo: int | None = None
    annulled_by_event_id: str | None = None
    distance_hint: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shot_id", _require_non_empty(self.shot_id, "shot_id"))
        object.__setattr__(self, "match_id", _require_non_empty(self.match_id, "match_id"))
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "source_event_id", _require_non_empty(self.source_event_id, "source_event_id"))
        if isinstance(self.ordem, bool) or not isinstance(self.ordem, int) or self.ordem < 0:
            raise DomainValidationError("Campo 'ordem' deve ser inteiro >= 0.")
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "team_id", _require_non_empty(self.team_id, "team_id"))
        object.__setattr__(self, "player_id", _optional_non_empty(self.player_id, "player_id"))
        if self.minuto is not None:
            if isinstance(self.minuto, bool) or not isinstance(self.minuto, int) or self.minuto < 0:
                raise DomainValidationError("Campo 'minuto' deve ser inteiro >= 0 ou None.")
        if self.acrescimo is not None:
            if isinstance(self.acrescimo, bool) or not isinstance(self.acrescimo, int) or self.acrescimo < 0:
                raise DomainValidationError("Campo 'acrescimo' deve ser inteiro >= 0 ou None.")
        if not isinstance(self.result, ShotResult):
            raise DomainValidationError("Campo 'result' deve ser ShotResult.")
        if not isinstance(self.zone, ShotZone):
            raise DomainValidationError("Campo 'zone' deve ser ShotZone.")
        if not isinstance(self.body_kind, BodyKind):
            raise DomainValidationError("Campo 'body_kind' deve ser BodyKind.")
        if not isinstance(self.validade, ValidityStatus):
            raise DomainValidationError("Campo 'validade' deve ser ValidityStatus.")
        if self.var_overturned and self.validade == ValidityStatus.VALID:
            raise DomainValidationError(
                "Chute com var_overturned=True nao pode ter validade=ValidityStatus.VALID."
            )
        if self.xg_shot is not None:
            xg = _require_finite(self.xg_shot, "xg_shot")
            if not (0.0 <= xg <= 1.0):
                raise DomainValidationError("Campo 'xg_shot' deve estar no intervalo [0.0, 1.0].")
            object.__setattr__(self, "xg_shot", xg)
        object.__setattr__(
            self,
            "annulled_by_event_id",
            _optional_non_empty(self.annulled_by_event_id, "annulled_by_event_id"),
        )
        object.__setattr__(
            self,
            "distance_hint",
            _optional_non_empty(self.distance_hint, "distance_hint"),
        )


@dataclass(frozen=True, slots=True)
class TeamAlias:
    source: SourceId
    alias_normalizado: str
    team_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(
            self,
            "alias_normalizado",
            _require_non_empty(self.alias_normalizado, "alias_normalizado").lower(),
        )
        object.__setattr__(self, "team_id", _require_non_empty(self.team_id, "team_id"))


@dataclass(frozen=True, slots=True)
class Lineup:
    match_id: str
    team_id: str
    source: SourceId
    fetched_at: datetime
    formacao: str | None = None
    tecnico: str | None = None
    titulares: tuple[str, ...] = ()
    reservas: tuple[str, ...] = ()
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "match_id", _require_non_empty(self.match_id, "match_id"))
        object.__setattr__(self, "team_id", _require_non_empty(self.team_id, "team_id"))
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "observed_at", _optional_utc(self.observed_at, "observed_at"))
        object.__setattr__(self, "formacao", _optional_non_empty(self.formacao, "formacao"))
        object.__setattr__(self, "tecnico", _optional_non_empty(self.tecnico, "tecnico"))

        titulares = tuple(_require_non_empty(pid, "titulares[]") for pid in self._as_seq(self.titulares, "titulares"))
        reservas = tuple(_require_non_empty(pid, "reservas[]") for pid in self._as_seq(self.reservas, "reservas"))
        if len(set(titulares)) != len(titulares):
            raise DomainValidationError("Lista 'titulares' contem player_id duplicado.")
        if len(set(reservas)) != len(reservas):
            raise DomainValidationError("Lista 'reservas' contem player_id duplicado.")
        overlap = set(titulares) & set(reservas)
        if overlap:
            raise DomainValidationError(
                f"Jogador nao pode estar simultaneamente em titulares e reservas: {sorted(overlap)}."
            )
        object.__setattr__(self, "titulares", titulares)
        object.__setattr__(self, "reservas", reservas)

    @staticmethod
    def _as_seq(value: Sequence[str], field_name: str) -> Sequence[str]:
        if isinstance(value, (str, bytes)):
            raise DomainValidationError(f"Campo '{field_name}' deve ser sequencia de IDs, nao string.")
        return value


@dataclass(frozen=True, slots=True)
class PlayerAppearance:
    """Participacao temporal de um atleta em uma partida especifica.

    A unidade real de dado e o par (player_id, match_id), com vinculo temporal
    a team_id. Ausencia de minutos ou papel permanece None (nunca 0).
    """

    match_id: str
    player_id: str
    team_id: str
    source: SourceId
    fetched_at: datetime
    minutos: int | None = None
    papel: PlayerRole | None = None
    observed_at: datetime | None = None
    validade: ValidityStatus = ValidityStatus.VALID

    def __post_init__(self) -> None:
        object.__setattr__(self, "match_id", _require_non_empty(self.match_id, "match_id"))
        object.__setattr__(self, "player_id", _require_non_empty(self.player_id, "player_id"))
        object.__setattr__(self, "team_id", _require_non_empty(self.team_id, "team_id"))
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "observed_at", _optional_utc(self.observed_at, "observed_at"))
        if self.minutos is not None:
            if isinstance(self.minutos, bool) or not isinstance(self.minutos, int) or not (0 <= self.minutos <= 150):
                raise DomainValidationError("Campo 'minutos' deve ser inteiro entre 0 e 150 ou None.")
        if self.papel is not None and not isinstance(self.papel, PlayerRole):
            raise DomainValidationError("Campo 'papel' deve ser PlayerRole ou None.")
        if not isinstance(self.validade, ValidityStatus):
            raise DomainValidationError("Campo 'validade' deve ser ValidityStatus.")


@dataclass(frozen=True, slots=True)
class MarketOdds:
    match_id: str
    bookmaker: str
    home: float
    draw: float
    away: float
    tipo: OddsType
    source: SourceId
    fetched_at: datetime
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "match_id", _require_non_empty(self.match_id, "match_id"))
        object.__setattr__(self, "bookmaker", _require_non_empty(self.bookmaker, "bookmaker"))
        for odd_field, odd_val in (("home", self.home), ("draw", self.draw), ("away", self.away)):
            numeric = _require_finite(odd_val, odd_field)
            if numeric <= 1.0:
                raise DomainValidationError(f"Odd decimal '{odd_field}' deve ser > 1.0.")
            object.__setattr__(self, odd_field, numeric)
        if not isinstance(self.tipo, OddsType):
            raise DomainValidationError("Campo 'tipo' deve ser OddsType.")
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "fetched_at", _require_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "observed_at", _optional_utc(self.observed_at, "observed_at"))


@dataclass(frozen=True, slots=True)
class ExternalRef:
    entity_type: EntityType
    entity_id: str
    source: SourceId
    external_id: str
    metodo: IdentityMethod
    confianca: float

    def __post_init__(self) -> None:
        if not isinstance(self.entity_type, EntityType):
            raise DomainValidationError("Campo 'entity_type' deve ser EntityType.")
        object.__setattr__(self, "entity_id", _require_non_empty(self.entity_id, "entity_id"))
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_id", _require_non_empty(self.external_id, "external_id"))
        if not isinstance(self.metodo, IdentityMethod):
            raise DomainValidationError("Campo 'metodo' deve ser IdentityMethod.")
        conf = _require_finite(self.confianca, "confianca")
        if not (0.0 <= conf <= 1.0):
            raise DomainValidationError("Campo 'confianca' deve estar no intervalo [0.0, 1.0].")
        object.__setattr__(self, "confianca", conf)


__all__ = [
    "BodyKind",
    "Competition",
    "CompetitionStatus",
    "CompetitionType",
    "DomainValidationError",
    "EntityType",
    "ExternalRef",
    "FieldProvenance",
    "IdentityMethod",
    "Lineup",
    "MarketOdds",
    "Match",
    "MatchEvent",
    "MatchEventType",
    "MatchSide",
    "MatchStatus",
    "MatchVenueMode",
    "OddsType",
    "Player",
    "PlayerAppearance",
    "PlayerMatchStat",
    "PlayerRole",
    "Shot",
    "ShotResult",
    "ShotZone",
    "SourceId",
    "Team",
    "TeamAlias",
    "TeamMatchStat",
    "ValidityStatus",
    "validate_source_id",
]
