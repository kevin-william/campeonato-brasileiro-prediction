"""Adapter minimo da fonte api-futebol restrito a identidade/esquema (R07).

Regras:
- Envia User-Agent obrigatorio (sem User-Agent a API devolve 403, PLANO §1.1).
- Chave (`API_FUTEBOL_API_KEY`) validada somente em requisicoes live.
- Rejeita explicitamente detalhe de partida fixo do sandbox `test_` (ID 27650 ou
  divergencia entre ID solicitado e retornado).
- Nao anuncia capacidades nao suportadas/nao confiaveis no sandbox (MATCH_DETAIL,
  TEAM_STATS, PLAYER_STATS, EVENTS, COMMENTARY, Shot).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone

from pydantic import SecretStr

from cbp.config import AppConfig, DEFAULT_API_FUTEBOL_BASE_URL, MissingCredentialError
from cbp.sources.api_futebol.mapper import (
    API_FUTEBOL_SOURCE_ID,
    ApiFutebolCatalogUnavailableError,
    SandboxFixedDetailError,
    map_athlete,
    validate_match_detail_payload,
)
from cbp.sources.base import (
    Capability,
    SourceCapabilities,
    ensure_capability,
)
from cbp.sources.dtos import (
    CompetitionDTO,
    MatchDetailDTO,
    MatchDTO,
    PlayerDTO,
    SourceMatchKey,
    TeamDTO,
)
from cbp.sources.http import HttpClient

API_FUTEBOL_CAPABILITIES = SourceCapabilities(
    operations=frozenset({Capability.ROSTER}),
)


class ApiFutebolIdentityClient:
    """Adapter minimo api-futebol para consulta de identidade de atletas e validacao de schema."""

    name: str = str(API_FUTEBOL_SOURCE_ID)
    capabilities: SourceCapabilities = API_FUTEBOL_CAPABILITIES

    def __init__(
        self,
        *,
        http_client: HttpClient | None = None,
        config: AppConfig | None = None,
        api_key: SecretStr | None = None,
        base_url: str | None = None,
    ) -> None:
        self._owns_http = http_client is None
        self._http = http_client or HttpClient()
        self._config = config
        self._explicit_api_key = api_key
        if base_url is not None:
            self._base_url = base_url.rstrip("/")
        elif config is not None:
            self._base_url = config.get_source("api_futebol").base_url.rstrip("/")
        else:
            self._base_url = DEFAULT_API_FUTEBOL_BASE_URL.rstrip("/")

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> ApiFutebolIdentityClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _resolve_api_key(self) -> SecretStr:
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        if self._config is not None:
            try:
                return self._config.require_api_key("api_futebol")
            except MissingCredentialError as exc:
                raise ApiFutebolCatalogUnavailableError(
                    f"Catalogo api-futebol indisponivel: {exc}"
                ) from exc
        from cbp.config import load_config

        try:
            return load_config().require_api_key("api_futebol")
        except MissingCredentialError as exc:
            raise ApiFutebolCatalogUnavailableError(
                f"Catalogo api-futebol indisponivel: {exc}"
            ) from exc

    def _is_sandbox_key(self, key: SecretStr) -> bool:
        return key.get_secret_value().strip().lower().startswith("test_")

    def has_valid_credentials(self) -> bool:
        try:
            self._resolve_api_key()
            return True
        except ApiFutebolCatalogUnavailableError:
            return False

    def fetch_athlete(
        self,
        athlete_external_id: str,
        *,
        team_external_id: str | None = None,
    ) -> PlayerDTO:
        """Consulta `GET /atletas/{id}` apenas para identidade (nome completo + posicao)."""
        ensure_capability(self, Capability.ROSTER)
        key = self._resolve_api_key()
        res = self._http.get(
            source=API_FUTEBOL_SOURCE_ID,
            base_url=self._base_url,
            endpoint=f"/atletas/{str(athlete_external_id).strip()}",
            api_key=key,
            ttl_seconds=86400.0,
        )
        return map_athlete(
            res.json(),
            fetched_at=res.fetched_at,
            team_external_id=team_external_id,
        )

    def probe_match_detail_rejecting_sandbox(self, match_external_id: str) -> dict:
        """Consulta `/partidas/{id}` somente para validar e rejeitar defeito fixo de sandbox."""
        key = self._resolve_api_key()
        req_id = str(match_external_id).strip()
        res = self._http.get(
            source=API_FUTEBOL_SOURCE_ID,
            base_url=self._base_url,
            endpoint=f"/partidas/{req_id}",
            api_key=key,
            use_cache=False,
        )
        payload = res.json()
        validate_match_detail_payload(
            payload,
            requested_match_id=req_id,
            is_sandbox_key=self._is_sandbox_key(key),
        )
        return payload

    # Metodos do Protocol SourceAdapter nao suportados/bloqueados no MVP (R07)
    def competitions(self, season: int) -> Iterable[CompetitionDTO]:
        ensure_capability(self, Capability.COMPETITIONS)
        raise AssertionError("unreachable")

    def teams(self, competition_id: str) -> Iterable[TeamDTO]:
        ensure_capability(self, Capability.TEAMS)
        raise AssertionError("unreachable")

    def matches(self, competition_id: str, season: int) -> Iterable[MatchDTO]:
        ensure_capability(self, Capability.MATCHES)
        raise AssertionError("unreachable")

    def match_detail(self, match_key: SourceMatchKey) -> MatchDetailDTO:
        """Rejeita detalhe sandbox fixo ou capacidade nao suportada."""
        if self._explicit_api_key is not None and self._is_sandbox_key(self._explicit_api_key):
            raise SandboxFixedDetailError(match_key.external_match_id, "27650")
        ensure_capability(self, Capability.MATCH_DETAIL)
        raise AssertionError("unreachable")


__all__ = [
    "API_FUTEBOL_CAPABILITIES",
    "ApiFutebolIdentityClient",
]
