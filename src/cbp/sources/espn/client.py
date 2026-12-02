"""Client e adapter ESPN (`bra.1`) local-first com cache bruto e paginacao (PLANO §1, §3, R05).

Caracteristicas:
- Fonte aberta: nao exige credenciais de API.
- Usa `HttpClient` + `RawCache` com rate limit operacional conservador configuravel.
- Expoe `scoreboard(dates, limit)`, `summary(event_id)` e `team_roster(team_id)`, alem de
  satisfazer integralmente o Protocol `SourceAdapter`.
- Paginacao/janelas de data: suporta paginacao por `page` quando a resposta atinge `limit`,
  alem de expansao automatica de janelas `YYYYMMDD-YYYYMMDD` em blocos `YYYYMM` quando
  o endpoint `/scoreboard` da ESPN rejeita intervalos longos com HTTP 400.
- Nunca assume contagem fixa de eventos por temporada (ex.: 380).
- `SourceCapabilities` nao anuncia `Shot` (produzido apenas pelo parser da etapa 08) nem
  `MARKET_ODDS`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from cbp.config import AppConfig, DEFAULT_ESPN_BASE_URL, load_config
from cbp.domain import DomainValidationError, SourceId
from cbp.sources.base import Capability, SourceCapabilities, ensure_capability
from cbp.sources.cache import RawCache
from cbp.sources.dtos import (
    CompetitionDTO,
    MatchDetailDTO,
    MatchDTO,
    PlayerDTO,
    SourceMatchKey,
    TeamDTO,
)
from cbp.sources.espn.mapper import (
    ESPN_DEFAULT_COMPETITION_ID,
    ESPN_PLAYER_METRIC_KEYS,
    ESPN_SOURCE_ID,
    ESPN_TEAM_METRIC_KEYS,
    EspnMapper,
    EspnSummaryMappingReport,
    parse_espn_datetime,
)
from cbp.sources.http import HttpClient, HttpFetchResult, HttpStatusError

_DATE_RANGE_RE = re.compile(r"^(\d{8})-(\d{8})$")
_DEFAULT_SCOREBOARD_TTL_SECONDS = 300.0
_DEFAULT_TEAMS_TTL_SECONDS = 86400.0
_DEFAULT_ROSTER_TTL_SECONDS = 86400.0

# Capabilities reais entregues na etapa 05 (sem Shot antes da etapa 08, sem MARKET_ODDS)
ESPN_CAPABILITIES = SourceCapabilities(
    operations=frozenset(
        {
            Capability.COMPETITIONS,
            Capability.TEAMS,
            Capability.MATCHES,
            Capability.MATCH_DETAIL,
            Capability.TEAM_STATS,
            Capability.PLAYER_STATS,
            Capability.LINEUPS,
            Capability.PLAYER_APPEARANCES,
            Capability.EVENTS,
            Capability.COMMENTARY,
            Capability.ROSTER,
        }
    ),
    team_metrics=ESPN_TEAM_METRIC_KEYS,
    player_metrics=ESPN_PLAYER_METRIC_KEYS,
    seasons=frozenset(),
)


@dataclass(frozen=True, slots=True)
class EspnEndpointResponse:
    """Resposta crua auditable de uma chamada a endpoint ESPN."""

    endpoint: str
    params: Mapping[str, str]
    payload: dict[str, Any]
    content_hash: str
    fetched_at: datetime
    from_cache: bool
    status_code: int


@dataclass(frozen=True, slots=True)
class EspnScoreboardResponse:
    """Resposta consolidada de scoreboard (suporta multiplas paginas ou janelas mensais)."""

    dates: str | None
    limit: int
    payload: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    snapshot_hashes: tuple[str, ...]
    pages_fetched: int
    fetched_at: datetime
    from_cache: bool
    season_filter: int | None = None
    truncated: bool = False


def _month_windows(start: date, end: date) -> tuple[str, ...]:
    windows: list[str] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        windows.append(f"{year:04d}{month:02d}")
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return tuple(windows)


def _event_matches_date_bounds(
    event_obj: Mapping[str, Any],
    start: date,
    end: date,
) -> bool:
    dt = parse_espn_datetime(event_obj.get("date"))
    if dt is None:
        comps = event_obj.get("competitions")
        if isinstance(comps, list) and comps and isinstance(comps[0], Mapping):
            dt = parse_espn_datetime(comps[0].get("date"))
    if dt is None:
        return True
    ev_date = dt.date()
    return start <= ev_date <= end


def _event_matches_season(event_obj: Mapping[str, Any], season: int) -> bool:
    season_obj = event_obj.get("season")
    if isinstance(season_obj, Mapping):
        yr = season_obj.get("year")
        if isinstance(yr, int) and not isinstance(yr, bool):
            return yr == season
        if isinstance(yr, str) and yr.isdigit():
            return int(yr) == season
    dt = parse_espn_datetime(event_obj.get("date"))
    if dt is not None:
        return dt.year == season
    return False


def _response_hash(result: HttpFetchResult) -> str:
    if result.content_hash:
        return result.content_hash
    return hashlib.sha256(result.body).hexdigest()


class EspnClient:
    """Adapter e cliente HTTP local-first para a API publica ESPN `bra.1`."""

    name: str = str(ESPN_SOURCE_ID)
    capabilities: SourceCapabilities = ESPN_CAPABILITIES

    def __init__(
        self,
        *,
        http_client: HttpClient | None = None,
        cache: RawCache | None = None,
        cache_dir: str | Path | None = None,
        config: AppConfig | None = None,
        base_url: str | None = None,
        mapper: EspnMapper | None = None,
        competition_id: str = ESPN_DEFAULT_COMPETITION_ID,
    ) -> None:
        self._owns_http = http_client is None
        resolved_config = config or (
            load_config(cache_dir=cache_dir) if cache_dir is not None else None
        )
        if base_url is not None:
            self._base_url = base_url.rstrip("/")
        elif resolved_config is not None:
            self._base_url = resolved_config.get_source("espn").base_url.rstrip("/")
        else:
            self._base_url = DEFAULT_ESPN_BASE_URL.rstrip("/")

        if http_client is not None:
            self._http = http_client
        else:
            resolved_cache = cache
            if resolved_cache is None and cache_dir is not None:
                resolved_cache = RawCache(cache_dir)
            elif resolved_cache is None and resolved_config is not None:
                resolved_cache = RawCache(resolved_config.paths.cache_dir)
            self._http = HttpClient(
                user_agent=(
                    resolved_config.user_agent
                    if resolved_config is not None
                    else load_config().user_agent
                ),
                cache=resolved_cache,
            )

        self._competition_id = competition_id
        self._mapper = mapper or EspnMapper(competition_external_id=competition_id)

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def mapper(self) -> EspnMapper:
        return self._mapper

    @property
    def http_client(self) -> HttpClient:
        return self._http

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> EspnClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_json(
        self,
        endpoint: str,
        *,
        params: Mapping[str, Any] | None = None,
        ttl_seconds: float | None = None,
        finalized: bool = False,
        force_refresh: bool = False,
        use_cache: bool = True,
    ) -> EspnEndpointResponse:
        fetch = self._http.get(
            source=ESPN_SOURCE_ID,
            base_url=self._base_url,
            endpoint=endpoint,
            params=params,
            api_key=None,
            ttl_seconds=ttl_seconds,
            finalized=finalized,
            force_refresh=force_refresh,
            use_cache=use_cache,
        )
        payload = fetch.json()
        if not isinstance(payload, dict):
            raise ValueError(
                f"Resposta inesperada da ESPN em '{endpoint}': esperado JSON object."
            )
        clean_params = {str(k): str(v) for k, v in (params or {}).items() if v is not None}
        return EspnEndpointResponse(
            endpoint=fetch.endpoint,
            params=clean_params,
            payload=payload,
            content_hash=_response_hash(fetch),
            fetched_at=fetch.fetched_at,
            from_cache=fetch.from_cache,
            status_code=fetch.status_code,
        )

    def _fetch_scoreboard_paginated(
        self,
        *,
        dates: str | None,
        limit: int,
        paginate: bool,
        max_pages: int,
        ttl_seconds: float | None,
        finalized: bool,
        force_refresh: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], int, datetime, bool, bool]:
        if limit < 1:
            raise DomainValidationError(f"Parametro 'limit' deve ser >= 1, recebido {limit}.")
        if max_pages < 1:
            raise DomainValidationError(f"Parametro 'max_pages' deve ser >= 1, recebido {max_pages}.")

        merged_events: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        hashes: list[str] = []
        base_payload: dict[str, Any] | None = None
        latest_fetched_at = datetime.now(timezone.utc)
        all_from_cache = True
        pages_fetched = 0
        truncated = False

        page = 1
        while page <= max_pages:
            params: dict[str, Any] = {"limit": str(limit)}
            if dates is not None:
                params["dates"] = dates
            if page > 1:
                params["page"] = str(page)

            resp = self._get_json(
                "/scoreboard",
                params=params,
                ttl_seconds=ttl_seconds,
                finalized=finalized,
                force_refresh=force_refresh,
            )
            pages_fetched += 1
            hashes.append(resp.content_hash)
            latest_fetched_at = resp.fetched_at
            all_from_cache = all_from_cache and resp.from_cache

            if base_payload is None:
                base_payload = dict(resp.payload)

            page_events = resp.payload.get("events")
            if not isinstance(page_events, list):
                break

            added_in_page = 0
            for ev in page_events:
                if not isinstance(ev, dict):
                    continue
                ev_id = str(ev.get("id") or "").strip()
                if ev_id and ev_id in seen_ids:
                    continue
                if ev_id:
                    seen_ids.add(ev_id)
                merged_events.append(ev)
                added_in_page += 1

            if not paginate or len(page_events) < limit or added_in_page == 0:
                break
            if page == max_pages:
                truncated = True
                break
            page += 1

        if base_payload is None:
            base_payload = {"events": []}
        base_payload["events"] = merged_events
        return (
            base_payload,
            merged_events,
            hashes,
            pages_fetched,
            latest_fetched_at,
            all_from_cache,
            truncated,
        )

    def scoreboard(
        self,
        dates: str | None = None,
        limit: int = 500,
        *,
        season: int | None = None,
        paginate: bool = True,
        max_pages: int = 20,
        ttl_seconds: float | None = _DEFAULT_SCOREBOARD_TTL_SECONDS,
        finalized: bool = False,
        force_refresh: bool = False,
    ) -> EspnScoreboardResponse:
        """Consulta `/scoreboard` com paginacao, fallback de janela mensal e filtro de temporada.

        Se `dates` for um intervalo `YYYYMMDD-YYYYMMDD` e o servidor retornar HTTP 400
        (comportamento observado na ESPN `bra.1`), divide automaticamente em janelas `YYYYMM`
        e filtra os eventos pelo intervalo solicitado.
        """
        effective_dates = dates if dates is not None else (str(season) if season is not None else None)
        range_match = _DATE_RANGE_RE.match(effective_dates) if effective_dates else None

        try:
            (
                base_payload,
                events,
                hashes,
                pages_fetched,
                fetched_at,
                all_from_cache,
                truncated,
            ) = self._fetch_scoreboard_paginated(
                dates=effective_dates,
                limit=limit,
                paginate=paginate,
                max_pages=max_pages,
                ttl_seconds=ttl_seconds,
                finalized=finalized,
                force_refresh=force_refresh,
            )
        except HttpStatusError as exc:
            if exc.status_code != 400 or range_match is None:
                raise
            start_d = datetime.strptime(range_match.group(1), "%Y%m%d").date()
            end_d = datetime.strptime(range_match.group(2), "%Y%m%d").date()
            if start_d > end_d:
                raise DomainValidationError(
                    f"Intervalo de datas invalido: '{effective_dates}'."
                ) from exc

            merged_events: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            hashes = []
            base_payload = None
            pages_fetched = 0
            fetched_at = datetime.now(timezone.utc)
            all_from_cache = True
            truncated = False

            for month_window in _month_windows(start_d, end_d):
                (
                    win_payload,
                    win_events,
                    win_hashes,
                    win_pages,
                    win_ts,
                    win_cached,
                    win_trunc,
                ) = self._fetch_scoreboard_paginated(
                    dates=month_window,
                    limit=limit,
                    paginate=paginate,
                    max_pages=max_pages,
                    ttl_seconds=ttl_seconds,
                    finalized=finalized,
                    force_refresh=force_refresh,
                )
                if base_payload is None:
                    base_payload = dict(win_payload)
                hashes.extend(win_hashes)
                pages_fetched += win_pages
                fetched_at = win_ts
                all_from_cache = all_from_cache and win_cached
                truncated = truncated or win_trunc
                for ev in win_events:
                    if not _event_matches_date_bounds(ev, start_d, end_d):
                        continue
                    ev_id = str(ev.get("id") or "").strip()
                    if ev_id and ev_id in seen_ids:
                        continue
                    if ev_id:
                        seen_ids.add(ev_id)
                    merged_events.append(ev)

            if base_payload is None:
                base_payload = {"events": []}
            events = merged_events

        if season is not None:
            events = [ev for ev in events if _event_matches_season(ev, season)]
        base_payload["events"] = events

        return EspnScoreboardResponse(
            dates=effective_dates,
            limit=limit,
            payload=base_payload,
            events=tuple(events),
            snapshot_hashes=tuple(hashes),
            pages_fetched=pages_fetched,
            fetched_at=fetched_at,
            from_cache=all_from_cache,
            season_filter=season,
            truncated=truncated,
        )

    def summary(
        self,
        event_id: str,
        *,
        ttl_seconds: float | None = None,
        finalized: bool = False,
        force_refresh: bool = False,
    ) -> EspnEndpointResponse:
        """Consulta `/summary?event={event_id}` local-first com cache bruto."""
        clean_id = str(event_id).strip()
        if not clean_id:
            raise DomainValidationError("event_id deve ser string nao vazia.")
        return self._get_json(
            "/summary",
            params={"event": clean_id},
            ttl_seconds=ttl_seconds,
            finalized=finalized,
            force_refresh=force_refresh,
        )

    def team_roster(
        self,
        team_id: str,
        *,
        ttl_seconds: float | None = _DEFAULT_ROSTER_TTL_SECONDS,
        force_refresh: bool = False,
    ) -> EspnEndpointResponse:
        """Consulta `/teams/{team_id}/roster` (elenco atual para enriquecimento de identidade)."""
        clean_id = str(team_id).strip()
        if not clean_id:
            raise DomainValidationError("team_id deve ser string nao vazia.")
        return self._get_json(
            f"/teams/{clean_id}/roster",
            params=None,
            ttl_seconds=ttl_seconds,
            finalized=False,
            force_refresh=force_refresh,
        )

    def teams_payload(
        self,
        *,
        limit: int = 100,
        ttl_seconds: float | None = _DEFAULT_TEAMS_TTL_SECONDS,
        force_refresh: bool = False,
    ) -> EspnEndpointResponse:
        """Consulta `/teams` da competicao atual."""
        return self._get_json(
            "/teams",
            params={"limit": str(limit)},
            ttl_seconds=ttl_seconds,
            finalized=False,
            force_refresh=force_refresh,
        )

    def roster_players(
        self,
        team_id: str,
        *,
        ttl_seconds: float | None = _DEFAULT_ROSTER_TTL_SECONDS,
        force_refresh: bool = False,
    ) -> tuple[PlayerDTO, ...]:
        """Retorna atletas do elenco atual do time apenas para enriquecimento de identidade."""
        ensure_capability(self, Capability.ROSTER)
        resp = self.team_roster(team_id, ttl_seconds=ttl_seconds, force_refresh=force_refresh)
        return self._mapper.map_team_roster(
            resp.payload,
            fetched_at=resp.fetched_at,
            team_external_id=str(team_id).strip(),
        )

    # --- Interface SourceAdapter (PLANO §2.1) ---

    def competitions(self, season: int) -> Iterable[CompetitionDTO]:
        ensure_capability(self, Capability.COMPETITIONS)
        sb = self.scoreboard(dates=str(season), limit=500, season=season)
        return (self._mapper.map_competition(sb.payload, season=season, fetched_at=sb.fetched_at),)

    def teams(self, competition_id: str) -> Iterable[TeamDTO]:
        ensure_capability(self, Capability.TEAMS)
        resp = self.teams_payload()
        return self._mapper.map_teams(resp.payload, fetched_at=resp.fetched_at)

    def matches(self, competition_id: str, season: int) -> Iterable[MatchDTO]:
        ensure_capability(self, Capability.MATCHES)
        sb = self.scoreboard(dates=str(season), limit=500, season=season)
        return self._mapper.map_scoreboard(
            sb.payload,
            fetched_at=sb.fetched_at,
            season_filter=season,
            competition_id=competition_id or self._competition_id,
        )

    def match_detail(self, match_key: SourceMatchKey) -> MatchDetailDTO:
        ensure_capability(self, Capability.MATCH_DETAIL)
        return self.match_detail_with_diagnostics(match_key).detail

    def match_detail_with_diagnostics(
        self,
        match_key: SourceMatchKey,
        *,
        finalized: bool = False,
        force_refresh: bool = False,
    ) -> EspnSummaryMappingReport:
        ensure_capability(self, Capability.MATCH_DETAIL)
        if match_key.source != ESPN_SOURCE_ID:
            raise DomainValidationError(
                f"EspnClient recebeu SourceMatchKey de outra fonte: '{match_key.source}'."
            )
        resp = self.summary(
            match_key.external_match_id,
            finalized=finalized,
            force_refresh=force_refresh,
        )
        return self._mapper.map_summary_with_diagnostics(
            resp.payload,
            fetched_at=resp.fetched_at,
            competition_id=match_key.external_competition_id or self._competition_id,
            season=match_key.season,
        )


__all__ = [
    "ESPN_CAPABILITIES",
    "EspnClient",
    "EspnEndpointResponse",
    "EspnScoreboardResponse",
]
