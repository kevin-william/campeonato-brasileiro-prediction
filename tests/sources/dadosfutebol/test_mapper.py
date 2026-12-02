"""Testes do mapper, client e CLI da fonte dadosfutebol (100% offline, R04)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from cbp.config import MissingCredentialError, load_config
from cbp.domain import (
    CompetitionStatus,
    CompetitionType,
    MatchStatus,
    SourceId,
)
from cbp.sources import (
    Capability,
    SourceAdapter,
    SourceMatchKey,
    SourceRegistry,
    UnsupportedCapabilityError,
)
from cbp.sources.cache import RawCache
from cbp.sources.dadosfutebol import (
    DADOSFUTEBOL_CAPABILITIES,
    DadosFutebolClient,
    SeasonCoverageUnavailableError,
    SeasonMismatchError,
    build_standings_table,
    map_competitions,
    map_rounds,
    register_dadosfutebol,
)
from cbp.sources.http import HttpClient, OriginLimitConfig, OriginRateAndQuotaManager

FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "dadosfutebol" / "rodadas_serieA.json"
FETCHED_AT = datetime(2026, 12, 1, 23, 0, tzinfo=timezone.utc)


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_map_rounds_from_sanitized_fixture_preserves_external_ids_utc_and_null_scores() -> None:
    """Fixture real mapeia temporada, times embutidos, status, UTC e placares None."""
    payload = _load_fixture()
    result = map_rounds(payload, requested_season=2026, fetched_at=FETCHED_AT)

    assert result.competition_external_id == "3"
    assert result.season == 2026
    assert result.rounds_count == len(payload["data"])
    assert len(result.matches) > 0
    assert len(result.teams) == 20
    assert result.observed_years == (2026,)
    assert result.diagnostics == ()
    assert result.null_score_count == 10
    assert result.all_finalized is False

    # Partida concluida (Atlético Mineiro 2x2 Palmeiras em 28/01/2026 19:00-03:00 -> 22:00 UTC)
    first = result.matches[0]
    assert first.external_id == "2706"
    assert first.source == SourceId("dadosfutebol")
    assert first.home_team_external_id == "3"
    assert first.away_team_external_id == "2"
    assert first.placar_m == 2
    assert first.placar_v == 2
    assert first.status is MatchStatus.FINALIZADO
    assert first.data_hora == datetime(2026, 1, 28, 22, 0, tzinfo=timezone.utc)
    assert first.fetched_at == FETCHED_AT
    assert not hasattr(first, "id")

    # Partidas futuras preservam placar None (nunca 0)
    upcoming = [m for m in result.matches if m.status is MatchStatus.AGENDADO]
    assert len(upcoming) == 10
    for m in upcoming:
        assert m.placar_m is None
        assert m.placar_v is None


def test_map_rounds_does_not_require_380_matches_and_diagnoses_unknown_status() -> None:
    """Respostas parciais sao aceitas sem exigir 380 jogos; status desconhecido gera diagnostico."""
    payload = _load_fixture()
    partial = {
        "meta": {"campeonato_id": 3, "total": 1},
        "data": [copy.deepcopy(payload["data"][0])],
    }
    partial["data"][0]["partidas"] = partial["data"][0]["partidas"][:2]
    partial["data"][0]["partidas"][1]["status"] = "interrompido_chuva"

    result = map_rounds(partial, requested_season=2026, fetched_at=FETCHED_AT)
    assert result.rounds_count == 1
    assert len(result.matches) == 2
    assert result.matches[1].status is MatchStatus.DESCONHECIDO
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0].external_match_id == str(partial["data"][0]["partidas"][1]["id"])
    assert result.diagnostics[0].raw_status == "interrompido_chuva"
    assert result.diagnostics[0].rodada == 1


@pytest.mark.parametrize("historical_year", [2022, 2024, 2025])
def test_historical_season_mismatch_is_rejected_and_never_relabeled(historical_year: int) -> None:
    """Pedir temporada passada quando payload e 2026 lanca SeasonMismatchError."""
    payload = _load_fixture()
    with pytest.raises(SeasonMismatchError) as exc_info:
        map_rounds(payload, requested_season=historical_year, fetched_at=FETCHED_AT)

    assert isinstance(exc_info.value, SeasonCoverageUnavailableError)
    assert exc_info.value.requested_season == historical_year
    assert exc_info.value.observed_seasons == (2026,)
    assert "ESPN" in str(exc_info.value)


def test_map_competitions_filters_strictly_by_requested_season() -> None:
    """Competicoes de outra temporada nunca sao rotuladas como temporada solicitada."""
    comp_payload = {
        "data": [
            {
                "id": 3,
                "nome": "Brasileirao Serie A",
                "nome_popular": None,
                "slug": "brasileirao-serie-a",
                "temporada": "2026",
                "tipo": "pontos-corridos",
                "status": "em_andamento",
            }
        ]
    }
    matched = map_competitions(comp_payload, fetched_at=FETCHED_AT, requested_season=2026)
    assert len(matched) == 1
    assert matched[0].external_id == "3"
    assert matched[0].temporada == 2026
    assert matched[0].tipo is CompetitionType.PONTOS_CORRIDOS
    assert matched[0].status is CompetitionStatus.EM_ANDAMENTO

    # Temporada historica ausente retorna vazio (cobertura ausente explicita)
    missing = map_competitions(comp_payload, fetched_at=FETCHED_AT, requested_season=2024)
    assert missing == ()


def test_capabilities_exclude_blocked_free_endpoints_and_client_auth_is_lazy(
    tmp_path: Path,
) -> None:
    """Capabilities nao anunciam rotas 403 do free; credencial e exigida apenas em chamada live."""
    assert DADOSFUTEBOL_CAPABILITIES.supports(Capability.COMPETITIONS) is True
    assert DADOSFUTEBOL_CAPABILITIES.supports(Capability.TEAMS) is True
    assert DADOSFUTEBOL_CAPABILITIES.supports(Capability.MATCHES) is True
    for blocked in (
        Capability.MATCH_DETAIL,
        Capability.TEAM_STATS,
        Capability.PLAYER_STATS,
        Capability.LINEUPS,
        Capability.EVENTS,
        Capability.COMMENTARY,
    ):
        assert DADOSFUTEBOL_CAPABILITIES.supports(blocked) is False

    cfg_no_key = load_config(root_dir=tmp_path, env={})
    client = DadosFutebolClient(config=cfg_no_key)
    try:
        assert isinstance(client, SourceAdapter)
        registry = SourceRegistry()
        register_dadosfutebol(registry, client)
        assert "dadosfutebol" in registry

        # Operacao nao suportada falha explicitamente sem tocar em rede nem exigir chave
        with pytest.raises(UnsupportedCapabilityError, match="match_detail"):
            client.match_detail(SourceMatchKey(source=SourceId("dadosfutebol"), external_match_id="2706"))

        # Chamada live sem DADOSFUTEBOL_API_KEY falha com MissingCredentialError
        with pytest.raises(MissingCredentialError, match="DADOSFUTEBOL_API_KEY"):
            client.fetch_rounds("3", 2026)
    finally:
        client.close()


def test_client_mock_transport_endpoints_and_sanitized_account_status(tmp_path: Path) -> None:
    """Client usa apenas rotas free comprovadas com MockTransport e sanitiza /v1/me."""
    fixture_payload = _load_fixture()
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        assert request.headers.get("Authorization") == "Bearer df_live_test_key"
        if request.url.path == "/v1/me":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "nome": "Usuario Privado",
                        "plano": "free",
                        "limite_diario": 100,
                        "limite_mensal": 3000,
                        "consumido_diario": 2,
                        "consumido_mensal": 5,
                    }
                },
                request=request,
            )
        if request.url.path == "/v1/campeonatos":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": 3,
                            "nome": "Brasileirao Serie A",
                            "temporada": "2026",
                            "tipo": "pontos-corridos",
                            "status": "em_andamento",
                        }
                    ]
                },
                request=request,
            )
        if request.url.path == "/v1/campeonatos/3/rodadas":
            return httpx.Response(200, json=fixture_payload, request=request)
        return httpx.Response(403, json={"erro": "Plano insuficiente"}, request=request)

    rate_mgr = OriginRateAndQuotaManager(
        limits={
            SourceId("dadosfutebol"): OriginLimitConfig(
                SourceId("dadosfutebol"),
                requests_per_minute=600.0,
                min_interval_seconds=0.0,
            )
        }
    )
    cache = RawCache(tmp_path / "cache")
    with HttpClient(rate_manager=rate_mgr, cache=cache, transport=httpx.MockTransport(handler)) as http:
        client = DadosFutebolClient(
            http_client=http,
            api_key=SecretStr("df_live_test_key"),
            base_url="https://api.dadosfutebol.com.br",
        )
        me = client.account_status()
        assert me.plano == "free"
        assert me.limite_diario == 100
        assert not hasattr(me, "nome")

        comps = list(client.competitions(2026))
        assert len(comps) == 1
        assert comps[0].external_id == "3"

        matches = list(client.matches("3", 2026))
        assert len(matches) == 380

        # teams() usa times embutidos nas rodadas e nunca chama /v1/times
        teams = list(client.teams("3"))
        assert len(teams) == 20
        assert "/v1/times" not in requested_paths

        # Pedir 2024 na mesma rota rejeita payload 2026 em vez de rotular como 2024
        with pytest.raises(SeasonMismatchError):
            list(client.matches("3", 2024))


def test_point_in_time_standings_reconstruction_excludes_future_matches() -> None:
    """Classificacao reconstruida respeita cutoff UTC e nunca inclui jogos futuros/posteriores."""
    result = map_rounds(_load_fixture(), requested_season=2026, fetched_at=FETCHED_AT)

    # Cutoff antes do primeiro jogo de 2026 -> 0 jogos disputados por todos os times
    before_season = build_standings_table(
        result.matches,
        cutoff=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
    )
    assert len(before_season) == 20
    assert all(row.played == 0 and row.points == 0 for row in before_season)

    # Cutoff apos apenas a 1a rodada (2026-02-01T00:00Z)
    after_r1 = build_standings_table(
        result.matches,
        cutoff=datetime(2026, 2, 1, 0, 0, tzinfo=timezone.utc),
    )
    assert all(row.played <= 1 for row in after_r1)
    assert sum(row.played for row in after_r1) > 0

    # Sem cutoff: apenas os 370 jogos finalizados entram (os 10 aguardando ficam fora)
    full_completed = build_standings_table(result.matches)
    assert sum(row.played for row in full_completed) == 370 * 2


def test_cli_offline_fixture_check_and_season_mismatch_exit_code() -> None:
    """CLI `python -m cbp.sources.dadosfutebol` funciona offline com --fixture e valida temporada."""
    ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "cbp.sources.dadosfutebol",
            "--season",
            "2026",
            "--check",
            "--fixture",
            str(FIXTURE_PATH),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    assert "380" in ok.stdout
    assert "20" in ok.stdout

    mismatch = subprocess.run(
        [
            sys.executable,
            "-m",
            "cbp.sources.dadosfutebol",
            "--season",
            "2024",
            "--check",
            "--fixture",
            str(FIXTURE_PATH),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mismatch.returncode == 2
    assert "Cobertura ausente" in mismatch.stdout or "2024" in mismatch.stdout
