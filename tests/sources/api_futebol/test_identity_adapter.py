"""Testes do adapter minimo api-futebol (identidade e rejeicao de sandbox fixo, R07)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from cbp.config import load_config
from cbp.domain import SourceId
from cbp.sources import Capability, SourceAdapter, SourceMatchKey
from cbp.sources.api_futebol import (
    API_FUTEBOL_CAPABILITIES,
    ApiFutebolCatalogUnavailableError,
    ApiFutebolIdentityClient,
    SandboxFixedDetailError,
    map_athlete,
    map_team,
    map_teams_from_matches_probe,
    validate_match_detail_payload,
)
from cbp.sources.http import HttpClient, OriginLimitConfig, OriginRateAndQuotaManager

UTC_NOW = datetime(2026, 2, 1, 20, 0, tzinfo=timezone.utc)


def test_sandbox_fixed_match_detail_27650_is_explicitly_rejected() -> None:
    """Detalhe sandbox que devolve sempre partida_id=27650 e rejeitado com SandboxFixedDetailError."""
    # Caso 1: solicitado 99999, API devolveu 27650
    with pytest.raises(SandboxFixedDetailError) as exc1:
        validate_match_detail_payload({"partida_id": 27650}, requested_match_id="99999")
    assert exc1.value.requested_match_id == "99999"
    assert exc1.value.returned_match_id == "27650"

    # Caso 2: mesmo pedindo 27650 com chave test_ sandbox, rejeita por ser detalhe fixo
    with pytest.raises(SandboxFixedDetailError):
        validate_match_detail_payload(
            {"partida_id": 27650},
            requested_match_id="27650",
            is_sandbox_key=True,
        )


def test_client_capabilities_lazy_auth_and_sandbox_rejection(tmp_path: Path) -> None:
    """Capabilities limitadas a ROSTER; sem chave indica catalogo indisponivel; sandbox rejeitado."""
    assert API_FUTEBOL_CAPABILITIES.supports(Capability.ROSTER) is True
    for blocked in (
        Capability.MATCH_DETAIL,
        Capability.TEAM_STATS,
        Capability.PLAYER_STATS,
        Capability.EVENTS,
        Capability.COMMENTARY,
    ):
        assert API_FUTEBOL_CAPABILITIES.supports(blocked) is False

    cfg_no_key = load_config(root_dir=tmp_path, env={})
    with ApiFutebolIdentityClient(config=cfg_no_key) as client_no_key:
        assert isinstance(client_no_key, SourceAdapter)
        assert client_no_key.has_valid_credentials() is False
        with pytest.raises(ApiFutebolCatalogUnavailableError):
            client_no_key.fetch_athlete("101")

    seen_ua: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_ua.append(request.headers.get("User-Agent", ""))
        if request.url.path == "/v1/atletas/101":
            return httpx.Response(
                200,
                json={
                    "atleta_id": 101,
                    "nome_popular": "Hulk",
                    "nome": "Givanildo Vieira de Sousa",
                    "posicao": {"nome": "Atacante", "sigla": "ATA"},
                    "numero_camisa": 7,
                },
                request=request,
            )
        if request.url.path.startswith("/v1/partidas/"):
            return httpx.Response(200, json={"partida_id": 27650}, request=request)
        return httpx.Response(404, request=request)

    rate_mgr = OriginRateAndQuotaManager(
        limits={
            SourceId("api_futebol"): OriginLimitConfig(
                SourceId("api_futebol"),
                requests_per_minute=600.0,
                min_interval_seconds=0.0,
            )
        }
    )
    with HttpClient(
        user_agent="cbp-test-ua/1.0",
        rate_manager=rate_mgr,
        transport=httpx.MockTransport(handler),
    ) as http:
        client = ApiFutebolIdentityClient(
            http_client=http,
            api_key=SecretStr("test_sandbox_key"),
            base_url="https://api.api-futebol.com.br/v1",
        )
        dto = client.fetch_athlete("101", team_external_id="30")
        assert dto.external_id == "101"
        assert dto.nome == "Givanildo Vieira de Sousa"
        assert dto.nome_popular == "Hulk"
        assert dto.posicao == "ATA"
        assert dto.numero_camisa == 7
        assert seen_ua == ["cbp-test-ua/1.0"]

        with pytest.raises(SandboxFixedDetailError):
            client.probe_match_detail_rejecting_sandbox("647")

        with pytest.raises(SandboxFixedDetailError):
            client.match_detail(SourceMatchKey(source=SourceId("api_futebol"), external_match_id="647"))


def test_mappers_handle_probe_fixture_structure() -> None:
    """Mappers produzem DTOs externos limpos a partir da estrutura de raw_matches_probe."""
    sample_probe = {
        "647": {
            "partida_id": 647,
            "time_mandante": {
                "time_id": 18,
                "nome_popular": "Flamengo",
                "sigla": "FLA",
                "escudo": "https://cdn.example.test/fla.svg",
            },
            "time_visitante": {
                "time_id": 30,
                "nome_popular": "Atlético-MG",
                "sigla": "CAM",
                "escudo": "https://cdn.example.test/cam.svg",
            },
        }
    }
    teams = map_teams_from_matches_probe(sample_probe, fetched_at=UTC_NOW)
    assert [t.external_id for t in teams] == ["18", "30"]
    assert teams[0].nome == "Flamengo"
    assert teams[1].sigla == "CAM"

    athlete = map_athlete(
        {"atleta_id": 77, "nome": "Alan Franco", "posicao": "Meia"},
        fetched_at=UTC_NOW,
        team_external_id="30",
    )
    assert athlete.source == SourceId("api_futebol")
    assert athlete.external_id == "77"
    assert athlete.team_external_id == "30"
    assert map_team({"time_id": 30, "nome_popular": "Atlético-MG"}, fetched_at=UTC_NOW).external_id == "30"
