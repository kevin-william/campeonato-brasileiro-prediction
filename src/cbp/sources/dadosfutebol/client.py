"""Adapter da fonte dadosfutebol (apenas endpoints comprovados no plano free, R04).

Endpoints implementados (verificados em `df_openapi.json` e `raw/df_*.json`):
- `GET /v1/me` (diagnostico de plano/cotas, sanitizado sem PII)
- `GET /v1/campeonatos` (query `temporada`)
- `GET /v1/campeonatos/{campeonatoId}/rodadas` (rodadas, partidas e times embutidos)

Endpoints bloqueados no plano free (HTTP 403) NAO sao implementados nem anunciados
em `capabilities`: `/estatisticas`, `/finalizacoes`, `/times`, `/partidas` individual.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pydantic import SecretStr

from cbp.config import AppConfig, DEFAULT_DADOSFUTEBOL_BASE_URL
from cbp.sources.base import (
    Capability,
    SourceCapabilities,
    SourceRegistry,
    ensure_capability,
)
from cbp.sources.dadosfutebol.mapper import (
    DADOSFUTEBOL_SOURCE_ID,
    MappedRoundsResult,
    map_competitions,
    map_rounds,
)
from cbp.sources.dtos import (
    CompetitionDTO,
    MatchDetailDTO,
    MatchDTO,
    SourceMatchKey,
    TeamDTO,
)
from cbp.sources.http import HttpClient

DADOSFUTEBOL_CAPABILITIES = SourceCapabilities(
    operations=frozenset(
        {
            Capability.COMPETITIONS,
            Capability.TEAMS,
            Capability.MATCHES,
        }
    ),
)


@dataclass(frozen=True, slots=True)
class AccountQuotaStatus:
    """Status de plano e cotas retornado por `/v1/me` (sem campos pessoais)."""

    plano: str
    limite_diario: int | None
    limite_mensal: int | None
    consumido_diario: int | None
    consumido_mensal: int | None


class DadosFutebolClient:
    """SourceAdapter para a API dadosfutebol (plano free, autenticacao sob demanda)."""

    name: str = str(DADOSFUTEBOL_SOURCE_ID)
    capabilities: SourceCapabilities = DADOSFUTEBOL_CAPABILITIES

    def __init__(
        self,
        *,
        http_client: HttpClient | None = None,
        config: AppConfig | None = None,
        api_key: SecretStr | None = None,
        base_url: str | None = None,
        default_season: int | None = None,
        rounds_ttl_seconds: float = 3600.0,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._owns_http = http_client is None
        self._http = http_client or HttpClient()
        self._config = config
        self._explicit_api_key = api_key
        if base_url is not None:
            self._base_url = base_url.rstrip("/")
        elif config is not None:
            self._base_url = config.get_source("dadosfutebol").base_url.rstrip("/")
        else:
            self._base_url = DEFAULT_DADOSFUTEBOL_BASE_URL
        self._default_season = default_season
        self._rounds_ttl_seconds = float(rounds_ttl_seconds)
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._last_rounds_by_comp: dict[str, MappedRoundsResult] = {}

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> DadosFutebolClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _resolve_api_key(self) -> SecretStr:
        """Valida credencial somente ao executar uma requisicao real (R00/R04)."""
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        if self._config is not None:
            return self._config.require_api_key("dadosfutebol")
        from cbp.config import load_config

        return load_config().require_api_key("dadosfutebol")

    def account_status(self) -> AccountQuotaStatus:
        """Consulta `GET /v1/me` (1 request) retornando apenas plano e cotas (sem PII)."""
        res = self._http.get(
            source=DADOSFUTEBOL_SOURCE_ID,
            base_url=self._base_url,
            endpoint="/v1/me",
            api_key=self._resolve_api_key(),
            use_cache=False,
        )
        data = res.json().get("data") or {}
        return AccountQuotaStatus(
            plano=str(data.get("plano", "desconhecido")),
            limite_diario=int(data["limite_diario"]) if data.get("limite_diario") is not None else None,
            limite_mensal=int(data["limite_mensal"]) if data.get("limite_mensal") is not None else None,
            consumido_diario=int(data["consumido_diario"]) if data.get("consumido_diario") is not None else None,
            consumido_mensal=int(data["consumido_mensal"]) if data.get("consumido_mensal") is not None else None,
        )

    def competitions(self, season: int) -> Iterable[CompetitionDTO]:
        """Lista campeonatos de `GET /v1/campeonatos?temporada=<season>` validando o ano."""
        ensure_capability(self, Capability.COMPETITIONS)
        res = self._http.get(
            source=DADOSFUTEBOL_SOURCE_ID,
            base_url=self._base_url,
            endpoint="/v1/campeonatos",
            params={"temporada": season},
            api_key=self._resolve_api_key(),
            ttl_seconds=self._rounds_ttl_seconds,
        )
        return map_competitions(
            res.json(),
            fetched_at=res.fetched_at,
            requested_season=season,
        )

    def fetch_rounds(
        self,
        competition_id: str,
        season: int,
        *,
        force_refresh: bool = False,
    ) -> MappedRoundsResult:
        """Coleta e mapeia `GET /v1/campeonatos/{id}/rodadas` validando a temporada."""
        ensure_capability(self, Capability.MATCHES)
        comp_id = str(competition_id).strip()
        res = self._http.get(
            source=DADOSFUTEBOL_SOURCE_ID,
            base_url=self._base_url,
            endpoint=f"/v1/campeonatos/{comp_id}/rodadas",
            api_key=self._resolve_api_key(),
            ttl_seconds=self._rounds_ttl_seconds,
            finalized=False,
            force_refresh=force_refresh,
        )
        mapped = map_rounds(
            res.json(),
            requested_season=season,
            fetched_at=res.fetched_at,
            competition_external_id=comp_id,
        )
        self._last_rounds_by_comp[comp_id] = mapped
        return mapped

    def matches(self, competition_id: str, season: int) -> Iterable[MatchDTO]:
        """Retorna todas as partidas da temporada com validacao rigorosa do ano."""
        return self.fetch_rounds(competition_id, season).matches

    def teams(self, competition_id: str, *, season: int | None = None) -> Iterable[TeamDTO]:
        """Retorna times embutidos nas rodadas (nunca chama `/v1/times`, bloqueado no free)."""
        ensure_capability(self, Capability.TEAMS)
        comp_id = str(competition_id).strip()
        if season is not None:
            return self.fetch_rounds(comp_id, season).teams
        if comp_id in self._last_rounds_by_comp:
            return self._last_rounds_by_comp[comp_id].teams
        target_season = self._default_season or self._now_fn().astimezone(timezone.utc).year
        return self.fetch_rounds(comp_id, target_season).teams

    def match_detail(self, match_key: SourceMatchKey) -> MatchDetailDTO:
        """Nao suportado no plano free (`/estatisticas`, `/finalizacoes`, `/partidas/{id}` -> 403)."""
        ensure_capability(self, Capability.MATCH_DETAIL)
        raise AssertionError("unreachable")


def register_dadosfutebol(registry: SourceRegistry, client: DadosFutebolClient) -> None:
    """Registra o adapter dadosfutebol no SourceRegistry com suas capacidades reais."""
    registry.register(client)


__all__ = [
    "AccountQuotaStatus",
    "DADOSFUTEBOL_CAPABILITIES",
    "DadosFutebolClient",
    "register_dadosfutebol",
]
