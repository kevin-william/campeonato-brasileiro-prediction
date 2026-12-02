"""Testes 100% offline da fonte ESPN: mapper, client, paginacao, roster e CLI (R05)."""

from __future__ import annotations

import copy
import json
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest

from cbp.domain import (
    CompetitionStatus,
    CompetitionType,
    MatchEventType,
    MatchSide,
    MatchStatus,
    MatchVenueMode,
    PlayerRole,
    SourceId,
)
from cbp.sources import (
    Capability,
    SourceAdapter,
    SourceMatchKey,
    SourceRegistry,
)
from cbp.sources.cache import RawCache
from cbp.sources.espn import (
    ESPN_CAPABILITIES,
    ESPN_SOURCE_ID,
    EspnClient,
    EspnMapper,
    parse_espn_clock,
    parse_espn_number,
)
from cbp.sources.espn.__main__ import (
    main as espn_cli_main,
    parse_pilot_seasons,
    run_stratified_pilot,
    select_stratified_matches,
)
from cbp.sources.http import HttpClient, OriginLimitConfig, OriginRateAndQuotaManager

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "espn"
FETCHED_AT = datetime(2025, 9, 1, 12, 0, tzinfo=timezone.utc)


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _make_offline_client(
    handler,
    tmp_path: Path,
) -> tuple[EspnClient, HttpClient]:
    now_fn = lambda: FETCHED_AT
    rate_mgr = OriginRateAndQuotaManager(
        limits={
            SourceId("espn"): OriginLimitConfig(
                source=SourceId("espn"),
                requests_per_minute=6000.0,
                min_interval_seconds=0.0,
            )
        },
        now_fn=now_fn,
        sleep_fn=lambda _: None,
    )
    cache = RawCache(tmp_path / "cache", now_fn=now_fn)
    http_client = HttpClient(
        rate_manager=rate_mgr,
        cache=cache,
        now_fn=now_fn,
        sleep_fn=lambda _: None,
        transport=httpx.MockTransport(handler),
    )
    client = EspnClient(http_client=http_client)
    return client, http_client


def test_espn_adapter_contract_capabilities_and_no_credentials(tmp_path: Path) -> None:
    """EspnClient satisfaz SourceAdapter sem credenciais e nao anuncia Shot antes da etapa 08."""
    client, http_client = _make_offline_client(
        lambda req: httpx.Response(200, json={"events": []}),
        tmp_path,
    )
    try:
        assert isinstance(client, SourceAdapter)
        assert client.name == "espn"
        assert client.capabilities is ESPN_CAPABILITIES

        op_values = {op.value for op in client.capabilities.operations}
        assert "shot" not in op_values
        assert "shots" not in op_values
        assert Capability.MARKET_ODDS not in client.capabilities.operations
        assert Capability.COMMENTARY in client.capabilities.operations
        assert Capability.ROSTER in client.capabilities.operations
        assert Capability.PLAYER_APPEARANCES in client.capabilities.operations

        registry = SourceRegistry([client])
        assert registry.get("espn") is client
    finally:
        http_client.close()


def test_map_scoreboard_real_fixture_2025_and_season_filter() -> None:
    """Fixture real de scoreboard 2025 mapeia partidas, status, placares e filtro de temporada."""
    payload = _load_fixture("scoreboard_2025.json")
    mapper = EspnMapper()

    matches = mapper.map_scoreboard(payload, fetched_at=FETCHED_AT, season_filter=2025)
    assert len(matches) == len(payload["events"])
    assert len(matches) == 11  # Nao exige contagem fixa de 380

    by_id = {m.external_id: m for m in matches}
    assert "732792" in by_id
    cru_int = by_id["732792"]
    assert cru_int.source == ESPN_SOURCE_ID
    assert cru_int.season == 2025
    assert cru_int.home_team_external_id == "2022"
    assert cru_int.away_team_external_id == "1936"
    assert cru_int.home_team_name == "Cruzeiro"
    assert cru_int.away_team_name == "Internacional"
    assert cru_int.placar_m == 2
    assert cru_int.placar_v == 1
    assert cru_int.status is MatchStatus.FINALIZADO
    assert cru_int.mando is MatchVenueMode.MANDANTE_NORMAL
    assert cru_int.data_hora is not None and cru_int.data_hora.tzinfo == timezone.utc
    assert cru_int.fetched_at == FETCHED_AT

    # Filtro de outra temporada nao rotula eventos de 2025 sob outro ano
    assert mapper.map_scoreboard(payload, fetched_at=FETCHED_AT, season_filter=2024) == ()

    comp = mapper.map_competition(payload, season=2025, fetched_at=FETCHED_AT)
    assert comp.external_id == "bra.1"
    assert comp.temporada == 2025
    assert comp.tipo is CompetitionType.PONTOS_CORRIDOS
    assert comp.status is CompetitionStatus.ENCERRADO


def test_map_scoreboard_scheduled_match_preserves_none_scores() -> None:
    """Jogos agendados/adiados com score='0' na ESPN preservam placar None."""
    payload = _load_fixture("scoreboard_2025.json")
    sample = copy.deepcopy(payload)
    ev0 = sample["events"][0]
    ev0["competitions"][0]["status"] = {
        "type": {"name": "STATUS_SCHEDULED", "state": "pre", "completed": False}
    }
    ev0["competitions"][0]["competitors"][0]["score"] = "0"
    ev0["competitions"][0]["competitors"][1]["score"] = "0"
    ev0["competitions"][0]["neutralSite"] = True

    matches = EspnMapper().map_scoreboard(
        {"events": [ev0]},
        fetched_at=FETCHED_AT,
        season_filter=2025,
    )
    assert len(matches) == 1
    assert matches[0].status is MatchStatus.AGENDADO
    assert matches[0].placar_m is None
    assert matches[0].placar_v is None
    assert matches[0].mando is MatchVenueMode.NEUTRO


def test_map_summary_real_2025_fixture_metrics_minutes_roles_events_and_commentary() -> None:
    """Fixture real 2025 (732792) mapeia stats, percentuais, minutos/papel, eventos e commentary bruto."""
    payload = _load_fixture("summary_exemplo.json")
    mapper = EspnMapper()

    report = mapper.map_summary_with_diagnostics(payload, fetched_at=FETCHED_AT)
    detail = report.detail

    assert detail.match.external_id == "732792"
    assert detail.match.season == 2025
    assert detail.match.placar_m == 2
    assert detail.match.placar_v == 1
    assert detail.match.status is MatchStatus.FINALIZADO

    # Metricas por lado (28 observadas por lado na partida real 732792)
    assert report.has_boxscore is True
    assert len(report.observed_team_metrics) == 28
    assert len(detail.team_stats) == 56  # 28 home + 28 away

    home_stats = {
        s.metric_key: s for s in detail.team_stats if s.side is MatchSide.HOME
    }
    assert home_stats["possession_pct"].value == pytest.approx(44.8)
    assert home_stats["possession_pct"].unit == "percent"
    assert home_stats["possession_pct"].definition_id == "possession_pct_espn_method"

    # passPct '0.8' na ESPN e normalizado para 80.0%
    assert home_stats["pass_accuracy_pct"].value == pytest.approx(80.0)
    assert home_stats["pass_accuracy_pct"].unit == "percent"
    assert home_stats["shots_total"].value == pytest.approx(15.0)
    assert home_stats["shots_total"].definition_id == "shots_including_blocked"
    assert home_stats["shots_on_target"].value == pytest.approx(7.0)
    assert home_stats["shots_blocked"].value == pytest.approx(3.0)
    assert home_stats["interceptions"].value == pytest.approx(12.0)

    # Metricas canonicas nao expostas pela ESPN sao reportadas como ausentes (nao fabricadas)
    assert "shots_off_target" in report.missing_canonical_team_metrics
    assert "shots_woodwork" in report.missing_canonical_team_metrics

    # Escalacoes e formacoes
    assert report.has_rosters is True
    assert report.has_formation is True
    lineups_by_team = {lu.team_external_id: lu for lu in detail.lineups}
    assert lineups_by_team["2022"].formacao == "4-2-3-1"
    assert lineups_by_team["1936"].formacao == "4-4-1-1"
    assert len(lineups_by_team["2022"].titulares_external_ids) == 11
    assert len(lineups_by_team["1936"].titulares_external_ids) == 11

    # Participacoes, papel (titular/reserva/banco_nao_utilizado) e minutos
    assert len(detail.players) == 46
    assert len(detail.appearances) == 46
    app_by_player = {a.player_external_id: a for a in detail.appearances}

    # Matheus Pereira (216098): titular que saiu aos 77'
    assert app_by_player["216098"].papel is PlayerRole.STARTER
    assert app_by_player["216098"].minutos == 77

    # Gabriel Barbosa (188240): reserva que entrou aos 77' -> 13 minutos
    gabigol_ids = [p.external_id for p in detail.players if p.nome_popular == "Gabriel Barbosa"]
    assert len(gabigol_ids) == 1
    assert app_by_player[gabigol_ids[0]].papel is PlayerRole.SUBSTITUTE
    assert app_by_player[gabigol_ids[0]].minutos == 13

    # Rafael Borre (197052): reserva que entrou aos 64' e recebeu vermelho aos 90'+1' -> 26 min
    assert app_by_player["197052"].papel is PlayerRole.SUBSTITUTE
    assert app_by_player["197052"].minutos == 26

    # Goleiro titular que jogou a partida inteira -> 90 min
    cassio_id = lineups_by_team["2022"].titulares_external_ids[0]
    assert app_by_player[cassio_id].papel is PlayerRole.STARTER
    assert app_by_player[cassio_id].minutos == 90

    # Banco nao utilizado tem papel BENCH_UNUSED e 0 minutos
    unused = [a for a in detail.appearances if a.papel is PlayerRole.BENCH_UNUSED]
    assert len(unused) > 0
    assert all(a.minutos == 0 for a in unused)

    # Eventos com ID externo, ordem, acrescimo e UTC
    assert len(detail.events) == 23
    assert [e.ordem for e in detail.events] == list(range(23))
    red_events = [e for e in detail.events if e.tipo is MatchEventType.RED_CARD]
    assert len(red_events) == 1
    assert red_events[0].source_event_id == "45740440"
    assert red_events[0].minuto == 90
    assert red_events[0].acrescimo == 1
    assert red_events[0].player_external_id == "197052"
    assert red_events[0].fetched_at.tzinfo == timezone.utc

    # Commentary bruto exposto sem parsear chutes
    assert report.has_commentary is True
    assert report.commentary_count == 113
    assert report.commentary_language == "en"
    assert len(detail.commentary) == 113
    assert any("Attempt missed." in c.text for c in detail.commentary)
    assert detail.odds == ()

    # Reconciliacao basica header vs details vs eventos
    assert report.reconciliation.header_vs_details_ok is True
    assert report.reconciliation.header_vs_events_ok is True
    assert report.warnings == ()


def test_map_summary_historical_2012_format_missing_fields_and_percentages() -> None:
    """Formato historico distinto (estilo 2012): sem commentary, sem formacao, stats ausentes e percentuais variados."""
    legacy_payload = {
        "header": {
            "id": "341222",
            "season": {"year": 2012},
            "competitions": [
                {
                    "id": "341222",
                    "date": "2012-05-19T21:30Z",
                    "neutralSite": False,
                    "boxscoreSource": "none",
                    "playByPlaySource": "none",
                    "status": {"type": {"name": "STATUS_FULL_TIME", "state": "post", "completed": True}},
                    "competitors": [
                        {
                            "id": "2029",
                            "homeAway": "home",
                            "score": "1",
                            "team": {"id": "2029", "displayName": "Palmeiras"},
                        },
                        {
                            "id": "4773",
                            "homeAway": "away",
                            "score": "1",
                            "team": {"id": "4773", "displayName": "Portuguesa"},
                        },
                    ],
                    "details": [
                        {
                            "clock": {"value": 1200.0, "displayValue": "20'"},
                            "scoringPlay": True,
                            "team": {"id": "2029"},
                            "participants": [{"athlete": {"id": "130743", "displayName": "Mauricio"}}],
                        },
                        {
                            "clock": {"value": 3600.0, "displayValue": "60'"},
                            "scoringPlay": True,
                            "team": {"id": "4773"},
                            "participants": [{"athlete": {"id": "108283", "displayName": "Michael"}}],
                        },
                    ],
                }
            ],
        },
        "boxscore": {
            "teams": [
                {
                    "homeAway": "home",
                    "team": {"id": "2029", "displayName": "Palmeiras"},
                    "statistics": [
                        {"name": "possessionPct", "displayValue": "52,4%"},
                        {"name": "passPct", "displayValue": "79%"},
                        {"name": "shotPct", "displayValue": "0.4"},
                        {"name": "totalShots", "displayValue": "14"},
                        {"name": "shotsOnTarget", "displayValue": "--"},
                    ],
                },
                {
                    "homeAway": "away",
                    "team": {"id": "4773", "displayName": "Portuguesa"},
                    "statistics": [
                        {"name": "possessionPct", "displayValue": "47.6"},
                        {"name": "passPct", "displayValue": "81.5"},
                        {"name": "totalShots", "displayValue": "10"},
                    ],
                },
            ]
        },
        "rosters": [
            {
                "homeAway": "home",
                "team": {"id": "2029", "displayName": "Palmeiras"},
                # Sem 'formation' (como em 2012)
                "roster": [
                    {
                        "starter": True,
                        "subbedIn": False,
                        "subbedOut": True,
                        "jersey": "",
                        "athlete": {"id": "130743", "fullName": "Mauricio Ramos", "displayName": "Mauricio"},
                        "plays": [{"clock": {"displayValue": "70'"}, "substitution": True}],
                        "stats": [{"name": "totalGoals", "value": 1.0}],
                    },
                    # Entrada duplicada como observado na 2012 DATAFACTORY
                    {
                        "starter": False,
                        "subbedIn": True,
                        "subbedOut": False,
                        "athlete": {"id": "130743", "fullName": "Mauricio Ramos", "displayName": "Mauricio"},
                        "stats": [{"name": "totalGoals", "value": 1.0}],
                    },
                    {
                        # Reserva que entrou mas SEM relogio de substituicao -> minutos deve ser None
                        "starter": False,
                        "subbedIn": True,
                        "subbedOut": False,
                        "athlete": {"id": "999001", "fullName": "Reserva Sem Relogio"},
                        "stats": None,
                    },
                    {
                        # Banco nao utilizado sem bloco stats -> nao fabrica stats zeradas
                        "starter": False,
                        "subbedIn": False,
                        "subbedOut": False,
                        "athlete": {"id": "999002", "fullName": "Banco Sem Stats"},
                        "stats": None,
                    },
                ],
            },
            {
                "homeAway": "away",
                "team": {"id": "4773", "displayName": "Portuguesa"},
                "roster": [
                    {
                        "starter": True,
                        "subbedIn": False,
                        "subbedOut": False,
                        "athlete": {"id": "108283", "fullName": "Michael"},
                        "stats": [{"name": "totalGoals", "value": 1.0}],
                    }
                ],
            },
        ],
        "keyEvents": [],  # Fallback para header.details
        "commentary": [],  # Ausencia de commentary reportada explicitamente
    }

    report = EspnMapper().map_summary_with_diagnostics(legacy_payload, fetched_at=FETCHED_AT)
    detail = report.detail

    # Percentuais em formatos distintos ("52,4%", "79%", "0.4", "81.5")
    stats_map = {(s.team_external_id, s.metric_key): s.value for s in detail.team_stats}
    assert stats_map[("2029", "possession_pct")] == pytest.approx(52.4)
    assert stats_map[("2029", "pass_accuracy_pct")] == pytest.approx(79.0)
    assert stats_map[("2029", "shot_accuracy_pct")] == pytest.approx(40.0)
    assert stats_map[("4773", "pass_accuracy_pct")] == pytest.approx(81.5)
    # "--" nao vira zero
    assert ("2029", "shots_on_target") not in stats_map

    # Ausencia de commentary, formacao e stats ausentes reportadas
    assert report.has_commentary is False
    assert report.commentary_language is None
    assert report.has_formation is False
    assert any("Commentary ausente" in w for w in report.warnings)
    assert any("Formacao tatica ausente" in w for w in report.warnings)
    assert any("entrada(s) duplicada(s)" in w for w in report.warnings)
    assert any("sem bloco 'stats'" in w for w in report.warnings)
    assert "interceptions" in report.missing_canonical_team_metrics

    # Deduplicacao de atleta no roster + preservacao de minutos None quando sem relogio
    assert len(detail.players) == 4
    assert len(detail.appearances) == 4
    app_map = {a.player_external_id: a for a in detail.appearances}
    assert app_map["130743"].papel is PlayerRole.STARTER
    assert app_map["130743"].minutos == 70
    assert app_map["999001"].papel is PlayerRole.SUBSTITUTE
    assert app_map["999001"].minutos is None  # Nao fabrica minutos sem relogio
    assert app_map["999002"].papel is PlayerRole.BENCH_UNUSED
    assert app_map["999002"].minutos == 0

    # Atletas sem bloco 'stats' nao recebem PlayerStatDTO fabricado
    stat_players = {ps.player_external_id for ps in detail.player_stats}
    assert "999001" not in stat_players
    assert "999002" not in stat_players

    # Fallback para header.details manteve reconciliacao de gols
    assert len(detail.events) == 2
    assert report.reconciliation.header_vs_details_ok is True
    assert report.reconciliation.header_vs_events_ok is True


def test_duplicate_event_ids_and_same_minute_events_preserved() -> None:
    """Eventos duplicados mantem ID original e ordem distinta; ausencia de commentary e reportada."""
    payload = copy.deepcopy(_load_fixture("summary_exemplo.json"))
    payload["commentary"] = []
    # Duplica propositalmente um keyEvent com mesmo ID no mesmo minuto
    first_goal = next(e for e in payload["keyEvents"] if e.get("id") == "45739575")
    payload["keyEvents"].insert(2, copy.deepcopy(first_goal))

    report = EspnMapper().map_summary_with_diagnostics(payload, fetched_at=FETCHED_AT)
    matching = [e for e in report.detail.events if e.source_event_id == "45739575"]
    assert len(matching) == 2
    assert matching[0].ordem != matching[1].ordem
    assert matching[0].minuto == matching[1].minuto == 19
    assert "45739575" in report.duplicate_event_ids
    assert report.has_commentary is False
    assert any("source_event_id duplicado" in w for w in report.warnings)
    assert any("Commentary ausente" in w for w in report.warnings)


def test_current_roster_enriches_identity_only_without_mutating_historical_appearances() -> None:
    """Roster atual (fixture real) so enriquece identidade estavel e nunca reescreve elenco historico."""
    summary_payload = _load_fixture("summary_exemplo.json")
    roster_payload = _load_fixture("roster_exemplo.json")
    mapper = EspnMapper()

    detail_before = mapper.map_summary(summary_payload, fetched_at=FETCHED_AT)
    roster_players = mapper.map_team_roster(roster_payload, fetched_at=FETCHED_AT)

    # Verifica conversoes reais do fixture roster_exemplo.json (Athletico-PR, id 3458)
    assert len(roster_players) == 15
    santos = next(p for p in roster_players if p.external_id == "153754")
    assert santos.team_external_id == "3458"
    assert santos.data_nascimento == date(1990, 3, 17)
    assert santos.altura == pytest.approx(193.0)  # 76 in -> 193.0 cm
    assert santos.peso == pytest.approx(83.0)  # 183 lbs -> 83.0 kg
    assert santos.nacionalidade == "Brazil"
    # Atletas sem altura/peso no fixture preservam None
    assert any(p.altura is None for p in roster_players)
    assert any(p.peso is None for p in roster_players)

    # Simula um atleta da partida historica (216098 = Matheus Pereira, Cruzeiro 2022) que
    # hoje constaria no roster atual de OUTRO clube ("3458" = Athletico-PR)
    moved_player_in_current_roster = copy.deepcopy(roster_payload)
    moved_player_in_current_roster["athletes"][0]["id"] = "216098"
    moved_player_in_current_roster["athletes"][0]["dateOfBirth"] = "1996-05-05T00:00Z"
    moved_player_in_current_roster["athletes"][0]["height"] = 69.0
    moved_player_in_current_roster["athletes"][0]["displayHeight"] = "5' 9\""
    moved_player_in_current_roster["athletes"][0]["weight"] = 146.0
    moved_player_in_current_roster["athletes"][0]["displayWeight"] = "146 lbs"
    moved_player_in_current_roster["athletes"][0]["citizenship"] = "Brazil"

    current_roster_dtos = mapper.map_team_roster(
        moved_player_in_current_roster,
        fetched_at=FETCHED_AT,
    )
    detail_after = mapper.enrich_match_detail_players(detail_before, current_roster_dtos)

    # Nenhum atleta do roster atual foi adicionado a partida historica
    assert len(detail_after.players) == len(detail_before.players)
    assert {p.external_id for p in detail_after.players} == {
        p.external_id for p in detail_before.players
    }

    # Identidade estavel foi enriquecida, mas o clube historico da partida (2022) foi preservado
    mp_before = next(p for p in detail_before.players if p.external_id == "216098")
    mp_after = next(p for p in detail_after.players if p.external_id == "216098")
    assert mp_before.data_nascimento is None
    assert mp_after.data_nascimento == date(1996, 5, 5)
    assert mp_after.altura == pytest.approx(175.3)
    assert mp_after.peso == pytest.approx(66.2)
    assert mp_after.nacionalidade == "Brazil"
    assert mp_after.team_external_id == "2022"  # NAO virou "3458"

    # Participacoes, escalacoes, stats e eventos historicos permaneceram 100% intactos
    assert detail_after.lineups == detail_before.lineups
    assert detail_after.appearances == detail_before.appearances
    assert detail_after.player_stats == detail_before.player_stats
    assert detail_after.events == detail_before.events
    assert detail_after.commentary == detail_before.commentary


def test_client_scoreboard_pagination_and_date_range_fallback(tmp_path: Path) -> None:
    """EspnClient pagina por `page` e divide intervalo YYYYMMDD-YYYYMMDD em YYYYMM se ESPN der 400."""
    sb_fixture = _load_fixture("scoreboard_2025.json")
    ev_a = sb_fixture["events"][0]  # 2025-03-29
    ev_b = sb_fixture["events"][1]  # 2025-04-xx
    ev_c = sb_fixture["events"][2]
    calls: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append((request.url.path, params))
        dates = params.get("dates")
        if dates == "2025":
            page = params.get("page", "1")
            if page == "1":
                return httpx.Response(200, json={"leagues": sb_fixture["leagues"], "events": [ev_a, ev_b]})
            if page == "2":
                return httpx.Response(200, json={"leagues": sb_fixture["leagues"], "events": [ev_c]})
            return httpx.Response(200, json={"leagues": sb_fixture["leagues"], "events": []})
        if dates == "20250328-20250430":
            return httpx.Response(400, json={"code": 400, "message": "Failed to get events endpoint."})
        if dates == "202503":
            return httpx.Response(200, json={"leagues": sb_fixture["leagues"], "events": [ev_a]})
        if dates == "202504":
            return httpx.Response(200, json={"leagues": sb_fixture["leagues"], "events": [ev_b, ev_c]})
        return httpx.Response(404, json={"error": "unexpected"})

    client, http_client = _make_offline_client(handler, tmp_path)
    try:
        # 1. Paginacao automatica com limit=2
        res_pag = client.scoreboard(dates="2025", limit=2, season=2025)
        assert res_pag.pages_fetched == 2
        assert len(res_pag.events) == 3
        assert len(res_pag.snapshot_hashes) == 2

        # 2. Fallback YYYYMMDD-YYYYMMDD -> YYYYMM quando servidor retorna 400
        res_range = client.scoreboard(dates="20250328-20250430", limit=500, season=2025)
        assert res_range.pages_fetched == 2
        assert len(res_range.events) >= 1
        assert any(p.get("dates") == "202503" for _, p in calls)
        assert any(p.get("dates") == "202504" for _, p in calls)
    finally:
        http_client.close()


def test_cli_dry_run_and_2026_pilot_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --dry-run nao acessa rede/disco e --pilot bloqueia temporada reservada 2026."""
    rc = espn_cli_main(["--pilot", "--dry-run", "--cache-dir", str(tmp_path / "cache")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "dry_run"
    assert out["pilot_seasons"] == [2012, 2018, 2022, 2023, 2024, 2025]
    assert "shot" not in out["capabilities"]
    assert not (tmp_path / "cache").exists()

    # 2026 bloqueado no piloto (R05)
    rc_blocked = espn_cli_main(["--pilot", "--pilot-seasons", "2025,2026", "--dry-run"])
    assert rc_blocked == 2
    assert "2026" in capsys.readouterr().err

    with pytest.raises(ValueError, match="2026"):
        parse_pilot_seasons("2024,2026")


def test_offline_stratified_pilot_runner_and_parsers(tmp_path: Path) -> None:
    """run_stratified_pilot funciona 100% offline com MockTransport e registra hashes e cobertura."""
    sb_fixture = _load_fixture("scoreboard_2025.json")
    sum_fixture = _load_fixture("summary_exemplo.json")
    roster_fixture = _load_fixture("roster_exemplo.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/scoreboard"):
            return httpx.Response(200, json=sb_fixture)
        if request.url.path.endswith("/summary"):
            return httpx.Response(200, json=sum_fixture)
        if request.url.path.endswith("/teams"):
            return httpx.Response(
                200,
                json={"sports": [{"leagues": [{"teams": [{"team": roster_fixture["team"]}]}]}]},
            )
        if request.url.path.endswith("/roster"):
            return httpx.Response(200, json=roster_fixture)
        return httpx.Response(404)

    client, http_client = _make_offline_client(handler, tmp_path)
    try:
        report = run_stratified_pilot(
            client,
            seasons=(2025,),
            samples_per_season=2,
            limit=500,
        )
        assert report["total_summaries_ok"] == 2
        s25 = report["seasons"][0]
        assert s25["scoreboard_ok"] is True
        assert s25["scoreboard_events_count"] == 11
        assert len(s25["scoreboard_snapshot_hashes"]) == 1
        assert s25["commentary_available_count"] == 2
        assert s25["languages_observed"] == {"en": 2}
        assert report["roster_probe"]["ok"] is True
        assert report["roster_probe"]["athletes_count"] == 15

        # Verifica selecao estratificada e parsers auxiliares
        matches = EspnMapper().map_scoreboard(sb_fixture, fetched_at=FETCHED_AT)
        strat = select_stratified_matches(matches, 3)
        assert len(strat) == 3
        assert parse_espn_clock("45'+3'") == (45, 3)
        assert parse_espn_clock("90'+1'") == (90, 1)
        assert parse_espn_number("0.75", is_percentage=True, ratio_when_le_one=True) == 75.0
        assert parse_espn_number("--") is None
    finally:
        http_client.close()


def test_boxscore_zero_shot_anomaly_warning() -> None:
    """Boxscore com totalShots=0 apesar de gols no placar (anomalia observada no piloto 2022) gera aviso."""
    payload = copy.deepcopy(_load_fixture("summary_exemplo.json"))
    for team_entry in payload["boxscore"]["teams"]:
        for stat in team_entry["statistics"]:
            if stat.get("name") == "totalShots":
                stat["displayValue"] = "0"

    report = EspnMapper().map_summary_with_diagnostics(payload, fetched_at=FETCHED_AT)
    assert report.reconciliation.boxscore_shots_home == 0.0
    assert report.reconciliation.boxscore_shots_away == 0.0
    assert any("totalShots zerado" in w for w in report.warnings)

