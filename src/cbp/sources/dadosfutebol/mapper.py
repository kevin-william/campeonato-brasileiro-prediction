"""Mapper de payloads da API dadosfutebol para DTOs externos (R04).

Regras:
- Mapeia apenas payloads dos endpoints comprovados no plano free (`/v1/campeonatos`
  e `/v1/campeonatos/{id}/rodadas`), produzindo DTOs com IDs externos e `fetched_at` UTC.
- Nunca aloca IDs internos do dominio.
- Preserva placares ausentes como `None` e registra diagnostico explicito para
  qualquer status desconhecido.
- Valida rigorosamente a temporada retornada contra `requested_season`: se a API
  devolver dados de outra temporada (ex.: 2026 ao pedir 2024), lanca
  `SeasonMismatchError` explicitamente em vez de rotular a temporada atual como passada.
- Classificacao historica e reconstruida exclusivamente a partir de partidas
  finalizadas anteriores a um `cutoff` UTC (nunca via tabela final atual).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from cbp.domain import (
    CompetitionStatus,
    CompetitionType,
    DomainValidationError,
    MatchStatus,
    MatchVenueMode,
    SourceId,
)
from cbp.sources.base import SourceError
from cbp.sources.dtos import CompetitionDTO, MatchDTO, TeamDTO

DADOSFUTEBOL_SOURCE_ID = SourceId("dadosfutebol")

_COMPETITION_TYPE_MAP: dict[str, CompetitionType] = {
    "pontos-corridos": CompetitionType.PONTOS_CORRIDOS,
    "pontos_corridos": CompetitionType.PONTOS_CORRIDOS,
    "mata-mata": CompetitionType.MATA_MATA,
    "mata_mata": CompetitionType.MATA_MATA,
    "misto": CompetitionType.MISTO,
}

_COMPETITION_STATUS_MAP: dict[str, CompetitionStatus] = {
    "agendado": CompetitionStatus.AGENDADO,
    "aguardando": CompetitionStatus.AGENDADO,
    "em_andamento": CompetitionStatus.EM_ANDAMENTO,
    "em-andamento": CompetitionStatus.EM_ANDAMENTO,
    "andamento": CompetitionStatus.EM_ANDAMENTO,
    "encerrado": CompetitionStatus.ENCERRADO,
    "finalizado": CompetitionStatus.ENCERRADO,
    "cancelado": CompetitionStatus.CANCELADO,
}

_MATCH_STATUS_MAP: dict[str, MatchStatus] = {
    "encerrado": MatchStatus.FINALIZADO,
    "encerrada": MatchStatus.FINALIZADO,
    "finalizado": MatchStatus.FINALIZADO,
    "finalizada": MatchStatus.FINALIZADO,
    "aguardando": MatchStatus.AGENDADO,
    "agendado": MatchStatus.AGENDADO,
    "agendada": MatchStatus.AGENDADO,
    "nao_iniciado": MatchStatus.AGENDADO,
    "andamento": MatchStatus.EM_ANDAMENTO,
    "em_andamento": MatchStatus.EM_ANDAMENTO,
    "em-andamento": MatchStatus.EM_ANDAMENTO,
    "ao_vivo": MatchStatus.EM_ANDAMENTO,
    "intervalo": MatchStatus.EM_ANDAMENTO,
    "adiado": MatchStatus.ADIADO,
    "adiada": MatchStatus.ADIADO,
    "cancelado": MatchStatus.CANCELADO,
    "cancelada": MatchStatus.CANCELADO,
    "suspenso": MatchStatus.SUSPENSO,
    "suspensa": MatchStatus.SUSPENSO,
}


class DadosFutebolMappingError(SourceError):
    """Payload invalido ou inesperado da API dadosfutebol."""


class SeasonCoverageUnavailableError(SourceError):
    """Temporada solicitada sem cobertura historica disponivel no dadosfutebol."""


class SeasonMismatchError(SeasonCoverageUnavailableError):
    """Payload retornado pertence a outra temporada que nao a solicitada."""

    def __init__(self, requested_season: int, observed_seasons: tuple[int, ...]) -> None:
        self.requested_season = requested_season
        self.observed_seasons = observed_seasons
        super().__init__(
            f"Cobertura indisponivel no dadosfutebol para temporada {requested_season}: "
            f"payload retornou temporada(s) {list(observed_seasons)}. "
            "Use fallback explicito ESPN na ingestao; nunca rotular temporada atual como passada."
        )


@dataclass(frozen=True, slots=True)
class StatusDiagnostic:
    """Diagnostico de status desconhecido encontrado em uma partida."""

    external_match_id: str
    raw_status: str | None
    rodada: int | None


@dataclass(frozen=True, slots=True)
class MappedRoundsResult:
    """Resultado completo do mapeamento de `/v1/campeonatos/{id}/rodadas`."""

    competition_external_id: str
    season: int
    rounds_count: int
    matches: tuple[MatchDTO, ...]
    teams: tuple[TeamDTO, ...]
    diagnostics: tuple[StatusDiagnostic, ...]
    observed_years: tuple[int, ...]
    null_score_count: int
    status_counts: Mapping[str, int]

    @property
    def all_finalized(self) -> bool:
        return bool(self.matches) and all(m.status is MatchStatus.FINALIZADO for m in self.matches)


@dataclass(frozen=True, slots=True)
class StandingsRow:
    """Linha de classificacao reconstruida ponto no tempo a partir de partidas."""

    position: int
    team_external_id: str
    team_name: str | None
    points: int
    played: int
    wins: int
    draws: int
    losses: int
    goals_for: int
    goals_against: int
    goal_diff: int


def _ensure_utc(dt: datetime) -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise DomainValidationError("fetched_at exige datetime timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


def _parse_iso_datetime(raw: str | None) -> tuple[datetime | None, int | None]:
    """Faz parse de ISO-8601 preservando o ano local original e normalizando para UTC."""
    if not raw or not isinstance(raw, str) or not raw.strip():
        return None, None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    local_year = dt.year
    if dt.tzinfo is None:
        raise DadosFutebolMappingError(
            f"Timestamp sem timezone em dadosfutebol: {raw!r}."
        )
    return dt.astimezone(timezone.utc), local_year


def _optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise DadosFutebolMappingError(f"Campo '{field_name}' nao pode ser bool.")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise DadosFutebolMappingError(f"Campo '{field_name}' invalido: {value!r}.") from exc


def map_competitions(
    payload: Mapping[str, Any],
    *,
    fetched_at: datetime,
    requested_season: int | None = None,
) -> tuple[CompetitionDTO, ...]:
    """Mapeia resposta de `GET /v1/campeonatos` para CompetitionDTOs externos.

    Quando `requested_season` e informado, devolve apenas competicoes cuja temporada
    coincide exatamente com o ano solicitado (nunca rotula outra temporada).
    """
    ts = _ensure_utc(fetched_at)
    data = payload.get("data")
    if not isinstance(data, list):
        raise DadosFutebolMappingError("Payload de /v1/campeonatos sem lista 'data'.")

    items: list[CompetitionDTO] = []
    for raw in data:
        if not isinstance(raw, Mapping):
            continue
        ext_id = raw.get("id")
        nome = raw.get("nome")
        temporada_raw = raw.get("temporada")
        if ext_id is None or not nome or temporada_raw is None:
            raise DadosFutebolMappingError(f"Campeonato incompleto no payload: {raw!r}.")
        temporada = int(str(temporada_raw).strip())
        if requested_season is not None and temporada != requested_season:
            continue

        raw_tipo = str(raw.get("tipo") or "").strip().lower()
        raw_status = str(raw.get("status") or "").strip().lower()
        items.append(
            CompetitionDTO(
                source=DADOSFUTEBOL_SOURCE_ID,
                external_id=str(ext_id),
                nome=str(nome).strip(),
                temporada=temporada,
                tipo=_COMPETITION_TYPE_MAP.get(raw_tipo, CompetitionType.DESCONHECIDO),
                status=_COMPETITION_STATUS_MAP.get(raw_status, CompetitionStatus.DESCONHECIDO),
                fetched_at=ts,
                nome_popular=str(raw["nome_popular"]).strip() if raw.get("nome_popular") else None,
                slug=str(raw["slug"]).strip() if raw.get("slug") else None,
            )
        )
    return tuple(items)


def map_rounds(
    payload: Mapping[str, Any],
    *,
    requested_season: int,
    fetched_at: datetime,
    competition_external_id: str | None = None,
) -> MappedRoundsResult:
    """Mapeia `GET /v1/campeonatos/{id}/rodadas` para MatchDTOs e TeamDTOs externos.

    Valida que as datas das partidas correspondem a `requested_season`. Se o payload
    pertencer a outra temporada (ex.: dados 2026 retornados ao pedir 2024), lanca
    `SeasonMismatchError`.
    """
    ts = _ensure_utc(fetched_at)
    if isinstance(requested_season, bool) or not isinstance(requested_season, int) or requested_season < 1900:
        raise DomainValidationError(f"Temporada solicitada invalida: {requested_season!r}.")

    data = payload.get("data")
    if not isinstance(data, list):
        raise DadosFutebolMappingError("Payload de /rodadas sem lista 'data'.")

    meta = payload.get("meta") if isinstance(payload.get("meta"), Mapping) else {}
    raw_comp_id = competition_external_id or meta.get("campeonato_id")
    if raw_comp_id is None and data:
        raw_comp_id = data[0].get("campeonato_id")
    if raw_comp_id is None:
        raise DadosFutebolMappingError("Nao foi possivel identificar campeonato_id no payload de rodadas.")
    comp_id = str(raw_comp_id)

    matches: list[MatchDTO] = []
    teams_by_id: dict[str, TeamDTO] = {}
    diagnostics: list[StatusDiagnostic] = []
    year_counts: Counter[int] = Counter()
    status_counts: Counter[str] = Counter()
    null_score_count = 0

    for round_obj in data:
        if not isinstance(round_obj, Mapping):
            continue
        rodada_num = _optional_int(round_obj.get("numero"), "rodada.numero")
        partidas = round_obj.get("partidas") or []
        if not isinstance(partidas, list):
            raise DadosFutebolMappingError(f"Rodada {rodada_num} com campo 'partidas' invalido.")

        for p in partidas:
            if not isinstance(p, Mapping):
                continue
            ext_match_id = p.get("id")
            home_obj = p.get("time_mandante")
            away_obj = p.get("time_visitante")
            if ext_match_id is None or not isinstance(home_obj, Mapping) or not isinstance(away_obj, Mapping):
                raise DadosFutebolMappingError(f"Partida incompleta no payload: {p!r}.")

            home_ext_id = str(home_obj["id"])
            away_ext_id = str(away_obj["id"])
            for team_obj, team_ext_id in ((home_obj, home_ext_id), (away_obj, away_ext_id)):
                if team_ext_id not in teams_by_id:
                    teams_by_id[team_ext_id] = TeamDTO(
                        source=DADOSFUTEBOL_SOURCE_ID,
                        external_id=team_ext_id,
                        nome=str(team_obj["nome"]).strip(),
                        sigla=str(team_obj["sigla"]).strip() if team_obj.get("sigla") else None,
                        escudo=str(team_obj["escudo_url"]).strip() if team_obj.get("escudo_url") else None,
                        fetched_at=ts,
                    )

            data_hora_utc, local_year = _parse_iso_datetime(p.get("data_hora_realizacao"))
            if local_year is not None:
                year_counts[local_year] += 1

            placar_m = _optional_int(p.get("placar_mandante"), "placar_mandante")
            placar_v = _optional_int(p.get("placar_visitante"), "placar_visitante")
            if placar_m is None or placar_v is None:
                null_score_count += 1

            raw_status = p.get("status")
            norm_status = str(raw_status).strip().lower() if raw_status is not None else ""
            if norm_status in _MATCH_STATUS_MAP:
                mapped_status = _MATCH_STATUS_MAP[norm_status]
            else:
                mapped_status = MatchStatus.DESCONHECIDO
                diagnostics.append(
                    StatusDiagnostic(
                        external_match_id=str(ext_match_id),
                        raw_status=None if raw_status is None else str(raw_status),
                        rodada=rodada_num,
                    )
                )
            status_counts[mapped_status.value] += 1

            estadio = p.get("estadio")
            estadio_str = str(estadio).strip() if isinstance(estadio, str) and estadio.strip() else None

            matches.append(
                MatchDTO(
                    source=DADOSFUTEBOL_SOURCE_ID,
                    external_id=str(ext_match_id),
                    external_competition_id=comp_id,
                    season=requested_season,
                    rodada=rodada_num,
                    data_hora=data_hora_utc,
                    home_team_external_id=home_ext_id,
                    away_team_external_id=away_ext_id,
                    placar_m=placar_m,
                    placar_v=placar_v,
                    status=mapped_status,
                    mando=MatchVenueMode.MANDANTE_NORMAL,
                    fetched_at=ts,
                    home_team_name=str(home_obj["nome"]).strip(),
                    away_team_name=str(away_obj["nome"]).strip(),
                    estadio=estadio_str,
                )
            )

    observed_years = tuple(sorted(year_counts.keys()))
    if observed_years:
        total_dated = sum(year_counts.values())
        requested_count = year_counts.get(requested_season, 0)
        allowed_years = {requested_season, requested_season + 1}
        if (
            requested_count == 0
            or not set(observed_years).issubset(allowed_years)
            or (requested_count / total_dated) < 0.5
        ):
            raise SeasonMismatchError(requested_season, observed_years)

    ordered_teams = tuple(teams_by_id[k] for k in sorted(teams_by_id, key=lambda s: (int(s) if s.isdigit() else 0, s)))

    return MappedRoundsResult(
        competition_external_id=comp_id,
        season=requested_season,
        rounds_count=len(data),
        matches=tuple(matches),
        teams=ordered_teams,
        diagnostics=tuple(diagnostics),
        observed_years=observed_years,
        null_score_count=null_score_count,
        status_counts=dict(sorted(status_counts.items())),
    )


def build_standings_table(
    matches: Iterable[MatchDTO],
    *,
    cutoff: datetime | None = None,
) -> tuple[StandingsRow, ...]:
    """Reconstroi tabela de classificacao ponto no tempo a partir de partidas finalizadas.

    Respeita R04: nunca usa classificacao final baixada da API como feature historica;
    considera apenas partidas com status FINALIZADO, placar preenchido e (quando
    `cutoff` e fornecido) `data_hora < cutoff` em UTC.
    """
    cutoff_utc = _ensure_utc(cutoff) if cutoff is not None else None
    acc: dict[str, dict[str, Any]] = {}

    def _entry(team_id: str, team_name: str | None) -> dict[str, Any]:
        if team_id not in acc:
            acc[team_id] = {
                "team_external_id": team_id,
                "team_name": team_name,
                "points": 0,
                "played": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "goals_for": 0,
                "goals_against": 0,
            }
        elif acc[team_id]["team_name"] is None and team_name is not None:
            acc[team_id]["team_name"] = team_name
        return acc[team_id]

    for m in matches:
        # Registra times participantes mesmo antes de jogos concluidos
        _entry(m.home_team_external_id, m.home_team_name)
        _entry(m.away_team_external_id, m.away_team_name)

        if m.status is not MatchStatus.FINALIZADO:
            continue
        if m.placar_m is None or m.placar_v is None:
            continue
        if cutoff_utc is not None:
            if m.data_hora is None or m.data_hora >= cutoff_utc:
                continue

        home = _entry(m.home_team_external_id, m.home_team_name)
        away = _entry(m.away_team_external_id, m.away_team_name)

        home["played"] += 1
        away["played"] += 1
        home["goals_for"] += m.placar_m
        home["goals_against"] += m.placar_v
        away["goals_for"] += m.placar_v
        away["goals_against"] += m.placar_m

        if m.placar_m > m.placar_v:
            home["wins"] += 1
            home["points"] += 3
            away["losses"] += 1
        elif m.placar_m < m.placar_v:
            away["wins"] += 1
            away["points"] += 3
            home["losses"] += 1
        else:
            home["draws"] += 1
            away["draws"] += 1
            home["points"] += 1
            away["points"] += 1

    # Criterio Serie A: pontos, vitorias, saldo de gols, gols pro, id deterministico
    ordered = sorted(
        acc.values(),
        key=lambda row: (
            -row["points"],
            -row["wins"],
            -(row["goals_for"] - row["goals_against"]),
            -row["goals_for"],
            row["team_name"] or row["team_external_id"],
            row["team_external_id"],
        ),
    )
    return tuple(
        StandingsRow(
            position=idx,
            team_external_id=row["team_external_id"],
            team_name=row["team_name"],
            points=row["points"],
            played=row["played"],
            wins=row["wins"],
            draws=row["draws"],
            losses=row["losses"],
            goals_for=row["goals_for"],
            goals_against=row["goals_against"],
            goal_diff=row["goals_for"] - row["goals_against"],
        )
        for idx, row in enumerate(ordered, start=1)
    )


__all__ = [
    "DADOSFUTEBOL_SOURCE_ID",
    "DadosFutebolMappingError",
    "MappedRoundsResult",
    "SeasonCoverageUnavailableError",
    "SeasonMismatchError",
    "StandingsRow",
    "StatusDiagnostic",
    "build_standings_table",
    "map_competitions",
    "map_rounds",
]
