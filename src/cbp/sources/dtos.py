"""DTOs com identificadores externos produzidos pelos SourceAdapters (R02).

Regras:
- Adapters produzem DTOs carregando apenas IDs externos, source e fetched_at (UTC).
- Adapters nunca alocam IDs internos do dominio; a resolucao de identidade ocorre
  no orquestrador/mapping antes da persistencia.
- Valores ausentes permanecem None.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timezone

from cbp.domain import (
    CompetitionStatus,
    CompetitionType,
    DomainValidationError,
    MatchEventType,
    MatchSide,
    MatchStatus,
    MatchVenueMode,
    OddsType,
    PlayerRole,
    SourceId,
    ValidityStatus,
    validate_source_id,
)


def _req_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DomainValidationError(f"Campo DTO '{field_name}' deve ser string nao vazia.")
    return value.strip()


def _opt_str(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    return _req_str(value, field_name)


def _req_utc(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise DomainValidationError(f"Campo DTO '{field_name}' exige datetime timezone-aware (UTC).")
    return value.astimezone(timezone.utc)


def _opt_utc(value: datetime | None, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _req_utc(value, field_name)


def _req_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainValidationError(f"Campo DTO '{field_name}' deve ser numerico.")
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric):
        raise DomainValidationError(f"Campo DTO '{field_name}' deve ser finito.")
    return numeric


@dataclass(frozen=True, slots=True)
class SourceMatchKey:
    """Chave externa de partida usada para consultar match_detail em um adapter."""

    source: SourceId
    external_match_id: str
    external_competition_id: str | None = None
    season: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_match_id", _req_str(self.external_match_id, "external_match_id"))
        object.__setattr__(
            self,
            "external_competition_id",
            _opt_str(self.external_competition_id, "external_competition_id"),
        )
        if self.season is not None:
            if isinstance(self.season, bool) or not isinstance(self.season, int) or self.season < 1900:
                raise DomainValidationError(f"Temporada invalida em SourceMatchKey: {self.season!r}.")


@dataclass(frozen=True, slots=True)
class CompetitionDTO:
    source: SourceId
    external_id: str
    nome: str
    temporada: int
    tipo: CompetitionType
    status: CompetitionStatus
    fetched_at: datetime
    nome_popular: str | None = None
    slug: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_id", _req_str(self.external_id, "external_id"))
        object.__setattr__(self, "nome", _req_str(self.nome, "nome"))
        if isinstance(self.temporada, bool) or not isinstance(self.temporada, int) or self.temporada < 1900:
            raise DomainValidationError(f"Temporada invalida: {self.temporada!r}.")
        if not isinstance(self.tipo, CompetitionType):
            raise DomainValidationError("Campo 'tipo' deve ser CompetitionType.")
        if not isinstance(self.status, CompetitionStatus):
            raise DomainValidationError("Campo 'status' deve ser CompetitionStatus.")
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "nome_popular", _opt_str(self.nome_popular, "nome_popular"))
        object.__setattr__(self, "slug", _opt_str(self.slug, "slug"))


@dataclass(frozen=True, slots=True)
class TeamDTO:
    source: SourceId
    external_id: str
    nome: str
    fetched_at: datetime
    nome_popular: str | None = None
    sigla: str | None = None
    escudo: str | None = None
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_id", _req_str(self.external_id, "external_id"))
        object.__setattr__(self, "nome", _req_str(self.nome, "nome"))
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "nome_popular", _opt_str(self.nome_popular, "nome_popular"))
        object.__setattr__(self, "sigla", _opt_str(self.sigla, "sigla"))
        object.__setattr__(self, "escudo", _opt_str(self.escudo, "escudo"))
        object.__setattr__(self, "aliases", tuple(_req_str(a, "aliases[]") for a in self.aliases))


@dataclass(frozen=True, slots=True)
class MatchDTO:
    source: SourceId
    external_id: str
    external_competition_id: str
    season: int
    rodada: int | None
    data_hora: datetime | None
    home_team_external_id: str
    away_team_external_id: str
    placar_m: int | None
    placar_v: int | None
    status: MatchStatus
    mando: MatchVenueMode
    fetched_at: datetime
    home_team_name: str | None = None
    away_team_name: str | None = None
    estadio: str | None = None
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_id", _req_str(self.external_id, "external_id"))
        object.__setattr__(
            self,
            "external_competition_id",
            _req_str(self.external_competition_id, "external_competition_id"),
        )
        if isinstance(self.season, bool) or not isinstance(self.season, int) or self.season < 1900:
            raise DomainValidationError(f"Temporada invalida: {self.season!r}.")
        if self.rodada is not None and (isinstance(self.rodada, bool) or not isinstance(self.rodada, int) or self.rodada < 1):
            raise DomainValidationError(f"Rodada invalida: {self.rodada!r}.")
        object.__setattr__(self, "data_hora", _opt_utc(self.data_hora, "data_hora"))
        home_id = _req_str(self.home_team_external_id, "home_team_external_id")
        away_id = _req_str(self.away_team_external_id, "away_team_external_id")
        if home_id == away_id:
            raise DomainValidationError("home_team_external_id e away_team_external_id nao podem ser iguais.")
        object.__setattr__(self, "home_team_external_id", home_id)
        object.__setattr__(self, "away_team_external_id", away_id)
        for name, val in (("placar_m", self.placar_m), ("placar_v", self.placar_v)):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
                raise DomainValidationError(f"Campo '{name}' deve ser inteiro >= 0 ou None.")
        if not isinstance(self.status, MatchStatus):
            raise DomainValidationError("Campo 'status' deve ser MatchStatus.")
        if not isinstance(self.mando, MatchVenueMode):
            raise DomainValidationError("Campo 'mando' deve ser MatchVenueMode.")
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "home_team_name", _opt_str(self.home_team_name, "home_team_name"))
        object.__setattr__(self, "away_team_name", _opt_str(self.away_team_name, "away_team_name"))
        object.__setattr__(self, "estadio", _opt_str(self.estadio, "estadio"))
        object.__setattr__(self, "observed_at", _opt_utc(self.observed_at, "observed_at"))


@dataclass(frozen=True, slots=True)
class PlayerDTO:
    source: SourceId
    external_id: str
    nome: str
    fetched_at: datetime
    team_external_id: str | None = None
    nome_popular: str | None = None
    data_nascimento: date | None = None
    altura: float | None = None
    peso: float | None = None
    nacionalidade: str | None = None
    posicao: str | None = None
    numero_camisa: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_id", _req_str(self.external_id, "external_id"))
        object.__setattr__(self, "nome", _req_str(self.nome, "nome"))
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "team_external_id", _opt_str(self.team_external_id, "team_external_id"))
        object.__setattr__(self, "nome_popular", _opt_str(self.nome_popular, "nome_popular"))
        if self.data_nascimento is not None and not isinstance(self.data_nascimento, date):
            raise DomainValidationError("Campo 'data_nascimento' deve ser date ou None.")
        if self.altura is not None:
            altura = _req_finite(self.altura, "altura")
            if altura <= 0:
                raise DomainValidationError("Campo 'altura' deve ser positivo.")
            object.__setattr__(self, "altura", altura)
        if self.peso is not None:
            peso = _req_finite(self.peso, "peso")
            if peso <= 0:
                raise DomainValidationError("Campo 'peso' deve ser positivo.")
            object.__setattr__(self, "peso", peso)
        object.__setattr__(self, "nacionalidade", _opt_str(self.nacionalidade, "nacionalidade"))
        object.__setattr__(self, "posicao", _opt_str(self.posicao, "posicao"))


@dataclass(frozen=True, slots=True)
class TeamStatDTO:
    source: SourceId
    external_match_id: str
    team_external_id: str
    side: MatchSide
    metric_key: str
    value: float
    fetched_at: datetime
    unit: str | None = None
    definition_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_match_id", _req_str(self.external_match_id, "external_match_id"))
        object.__setattr__(self, "team_external_id", _req_str(self.team_external_id, "team_external_id"))
        if not isinstance(self.side, MatchSide):
            raise DomainValidationError("Campo 'side' deve ser MatchSide.")
        object.__setattr__(self, "metric_key", _req_str(self.metric_key, "metric_key"))
        object.__setattr__(self, "value", _req_finite(self.value, "value"))
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "unit", _opt_str(self.unit, "unit"))
        object.__setattr__(self, "definition_id", _opt_str(self.definition_id, "definition_id"))


@dataclass(frozen=True, slots=True)
class PlayerStatDTO:
    source: SourceId
    external_match_id: str
    player_external_id: str
    metric_key: str
    value: float
    fetched_at: datetime
    team_external_id: str | None = None
    unit: str | None = None
    definition_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_match_id", _req_str(self.external_match_id, "external_match_id"))
        object.__setattr__(self, "player_external_id", _req_str(self.player_external_id, "player_external_id"))
        object.__setattr__(self, "team_external_id", _opt_str(self.team_external_id, "team_external_id"))
        object.__setattr__(self, "metric_key", _req_str(self.metric_key, "metric_key"))
        object.__setattr__(self, "value", _req_finite(self.value, "value"))
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "unit", _opt_str(self.unit, "unit"))
        object.__setattr__(self, "definition_id", _opt_str(self.definition_id, "definition_id"))


@dataclass(frozen=True, slots=True)
class LineupDTO:
    source: SourceId
    external_match_id: str
    team_external_id: str
    fetched_at: datetime
    formacao: str | None = None
    tecnico: str | None = None
    titulares_external_ids: tuple[str, ...] = ()
    reservas_external_ids: tuple[str, ...] = ()
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_match_id", _req_str(self.external_match_id, "external_match_id"))
        object.__setattr__(self, "team_external_id", _req_str(self.team_external_id, "team_external_id"))
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "observed_at", _opt_utc(self.observed_at, "observed_at"))
        object.__setattr__(self, "formacao", _opt_str(self.formacao, "formacao"))
        object.__setattr__(self, "tecnico", _opt_str(self.tecnico, "tecnico"))
        titulares = tuple(_req_str(p, "titulares_external_ids[]") for p in self.titulares_external_ids)
        reservas = tuple(_req_str(p, "reservas_external_ids[]") for p in self.reservas_external_ids)
        object.__setattr__(self, "titulares_external_ids", titulares)
        object.__setattr__(self, "reservas_external_ids", reservas)


@dataclass(frozen=True, slots=True)
class PlayerAppearanceDTO:
    source: SourceId
    external_match_id: str
    player_external_id: str
    team_external_id: str
    fetched_at: datetime
    minutos: int | None = None
    papel: PlayerRole | None = None
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_match_id", _req_str(self.external_match_id, "external_match_id"))
        object.__setattr__(self, "player_external_id", _req_str(self.player_external_id, "player_external_id"))
        object.__setattr__(self, "team_external_id", _req_str(self.team_external_id, "team_external_id"))
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "observed_at", _opt_utc(self.observed_at, "observed_at"))
        if self.minutos is not None and (isinstance(self.minutos, bool) or not isinstance(self.minutos, int) or not (0 <= self.minutos <= 150)):
            raise DomainValidationError("Campo 'minutos' deve ser inteiro entre 0 e 150 ou None.")
        if self.papel is not None and not isinstance(self.papel, PlayerRole):
            raise DomainValidationError("Campo 'papel' deve ser PlayerRole ou None.")


@dataclass(frozen=True, slots=True)
class MatchEventDTO:
    source: SourceId
    external_match_id: str
    source_event_id: str
    ordem: int
    minuto: int | None
    tipo: MatchEventType
    fetched_at: datetime
    player_external_id: str | None = None
    team_external_id: str | None = None
    descricao: str | None = None
    validade: ValidityStatus = ValidityStatus.VALID
    acrescimo: int | None = None
    annulled_by_source_event_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_match_id", _req_str(self.external_match_id, "external_match_id"))
        object.__setattr__(self, "source_event_id", _req_str(self.source_event_id, "source_event_id"))
        if isinstance(self.ordem, bool) or not isinstance(self.ordem, int) or self.ordem < 0:
            raise DomainValidationError("Campo 'ordem' deve ser inteiro >= 0.")
        if self.minuto is not None and (isinstance(self.minuto, bool) or not isinstance(self.minuto, int) or self.minuto < 0):
            raise DomainValidationError("Campo 'minuto' deve ser inteiro >= 0 ou None.")
        if not isinstance(self.tipo, MatchEventType):
            raise DomainValidationError("Campo 'tipo' deve ser MatchEventType.")
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "player_external_id", _opt_str(self.player_external_id, "player_external_id"))
        object.__setattr__(self, "team_external_id", _opt_str(self.team_external_id, "team_external_id"))
        object.__setattr__(self, "descricao", _opt_str(self.descricao, "descricao"))
        if not isinstance(self.validade, ValidityStatus):
            raise DomainValidationError("Campo 'validade' deve ser ValidityStatus.")
        object.__setattr__(
            self,
            "annulled_by_source_event_id",
            _opt_str(self.annulled_by_source_event_id, "annulled_by_source_event_id"),
        )


@dataclass(frozen=True, slots=True)
class CommentaryEntryDTO:
    """Entrada textual crua de commentary para consumo posterior pelo parser de chutes."""

    source: SourceId
    external_match_id: str
    source_event_id: str
    ordem: int
    minuto: int | None
    text: str
    fetched_at: datetime
    acrescimo: int | None = None
    team_external_id: str | None = None
    player_external_id: str | None = None
    play_type: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_match_id", _req_str(self.external_match_id, "external_match_id"))
        object.__setattr__(self, "source_event_id", _req_str(self.source_event_id, "source_event_id"))
        if isinstance(self.ordem, bool) or not isinstance(self.ordem, int) or self.ordem < 0:
            raise DomainValidationError("Campo 'ordem' deve ser inteiro >= 0.")
        if self.minuto is not None and (isinstance(self.minuto, bool) or not isinstance(self.minuto, int) or self.minuto < 0):
            raise DomainValidationError("Campo 'minuto' deve ser inteiro >= 0 ou None.")
        object.__setattr__(self, "text", _req_str(self.text, "text"))
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "team_external_id", _opt_str(self.team_external_id, "team_external_id"))
        object.__setattr__(self, "player_external_id", _opt_str(self.player_external_id, "player_external_id"))
        object.__setattr__(self, "play_type", _opt_str(self.play_type, "play_type"))


@dataclass(frozen=True, slots=True)
class MarketOddsDTO:
    source: SourceId
    external_match_id: str
    bookmaker: str
    home: float
    draw: float
    away: float
    tipo: OddsType
    fetched_at: datetime
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        object.__setattr__(self, "external_match_id", _req_str(self.external_match_id, "external_match_id"))
        object.__setattr__(self, "bookmaker", _req_str(self.bookmaker, "bookmaker"))
        for odd_name, odd_val in (("home", self.home), ("draw", self.draw), ("away", self.away)):
            numeric = _req_finite(odd_val, odd_name)
            if numeric <= 1.0:
                raise DomainValidationError(f"Odd decimal '{odd_name}' deve ser > 1.0.")
            object.__setattr__(self, odd_name, numeric)
        if not isinstance(self.tipo, OddsType):
            raise DomainValidationError("Campo 'tipo' deve ser OddsType.")
        object.__setattr__(self, "fetched_at", _req_utc(self.fetched_at, "fetched_at"))
        object.__setattr__(self, "observed_at", _opt_utc(self.observed_at, "observed_at"))


@dataclass(frozen=True, slots=True)
class MatchDetailDTO:
    """Detalhe completo retornado por SourceAdapter.match_detail (sempre com IDs externos)."""

    match: MatchDTO
    team_stats: tuple[TeamStatDTO, ...] = ()
    player_stats: tuple[PlayerStatDTO, ...] = ()
    players: tuple[PlayerDTO, ...] = ()
    lineups: tuple[LineupDTO, ...] = ()
    appearances: tuple[PlayerAppearanceDTO, ...] = ()
    events: tuple[MatchEventDTO, ...] = ()
    commentary: tuple[CommentaryEntryDTO, ...] = ()
    odds: tuple[MarketOddsDTO, ...] = ()


__all__ = [
    "CommentaryEntryDTO",
    "CompetitionDTO",
    "LineupDTO",
    "MarketOddsDTO",
    "MatchDTO",
    "MatchDetailDTO",
    "MatchEventDTO",
    "PlayerAppearanceDTO",
    "PlayerDTO",
    "PlayerStatDTO",
    "SourceMatchKey",
    "TeamDTO",
    "TeamStatDTO",
]
