"""CLI da fonte ESPN (`python -m cbp.sources.espn`) com suporte a piloto historico (R05).

Exemplos:
  python -m cbp.sources.espn --season 2025 --dry-run
  python -m cbp.sources.espn --season 2025 --limit 500
  python -m cbp.sources.espn --event-id 732792
  python -m cbp.sources.espn --team-id 3458
  python -m cbp.sources.espn --pilot --samples-per-season 5 --output-dir artifacts/espn_pilot

Nota (R05): O modo `--pilot` recusa explicitamente a temporada 2026 (conjunto de teste
reservado) para impedir vazamento no desenvolvimento de regras e diagnosticos.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cbp.config import load_config
from cbp.domain import MatchStatus, SourceId
from cbp.sources.cache import RawCache
from cbp.sources.dtos import MatchDTO, SourceMatchKey
from cbp.sources.espn.client import ESPN_CAPABILITIES, EspnClient
from cbp.sources.espn.mapper import ESPN_DEFAULT_COMPETITION_ID, ESPN_SOURCE_ID
from cbp.sources.http import HttpClient, OriginLimitConfig, OriginRateAndQuotaManager

DEFAULT_PILOT_SEASONS: tuple[int, ...] = (2012, 2018, 2022, 2023, 2024, 2025)
RESERVED_TEST_SEASON = 2026


def select_stratified_matches(matches: Sequence[MatchDTO], k: int) -> tuple[MatchDTO, ...]:
    """Seleciona ate `k` partidas estratificadas cronologicamente (inicio/meio/fim).

    Prioriza partidas finalizadas (quando disponiveis) ordenadas por data UTC e ID externo.
    """
    if k <= 0 or not matches:
        return ()
    finished = [m for m in matches if m.status is MatchStatus.FINALIZADO]
    pool = finished if finished else list(matches)
    ordered = sorted(
        pool,
        key=lambda m: (
            m.data_hora or datetime(1900, 1, 1, tzinfo=timezone.utc),
            m.external_id,
        ),
    )
    n = len(ordered)
    if k >= n:
        return tuple(ordered)
    if k == 1:
        return (ordered[n // 2],)

    selected: list[MatchDTO] = []
    used_indices: set[int] = set()
    for i in range(k):
        idx = round(i * (n - 1) / (k - 1))
        while idx in used_indices and idx + 1 < n:
            idx += 1
        used_indices.add(idx)
        selected.append(ordered[idx])
    return tuple(selected)


def parse_pilot_seasons(raw: str) -> tuple[int, ...]:
    seasons: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        year = int(token)
        if year >= RESERVED_TEST_SEASON:
            raise ValueError(
                f"Temporada {year} bloqueada no modo --pilot (R05: {RESERVED_TEST_SEASON} e teste reservado)."
            )
        if year < 1900:
            raise ValueError(f"Temporada invalida: {year}.")
        if year not in seasons:
            seasons.append(year)
    if not seasons:
        raise ValueError("Nenhuma temporada valida informada para --pilot.")
    return tuple(seasons)


def run_stratified_pilot(
    client: EspnClient,
    *,
    seasons: Sequence[int] = DEFAULT_PILOT_SEASONS,
    samples_per_season: int = 5,
    limit: int = 500,
    include_roster_check: bool = True,
) -> dict[str, Any]:
    """Executa piloto historico estratificado medindo cobertura, idioma, reconciliacao e hashes."""
    for yr in seasons:
        if yr >= RESERVED_TEST_SEASON:
            raise ValueError(
                f"Temporada {yr} bloqueada no piloto historico (R05: {RESERVED_TEST_SEASON} e teste reservado)."
            )

    executed_at = datetime.now(timezone.utc).isoformat()
    season_reports: list[dict[str, Any]] = []
    all_team_metrics: Counter[str] = Counter()
    all_player_metrics: Counter[str] = Counter()
    total_summaries_ok = 0

    for season in seasons:
        season_entry: dict[str, Any] = {
            "season": season,
            "scoreboard_ok": False,
            "scoreboard_events_count": 0,
            "scoreboard_pages_fetched": 0,
            "scoreboard_snapshot_hashes": [],
            "scoreboard_from_cache": False,
            "scoreboard_error": None,
            "samples_requested": samples_per_season,
            "summaries_ok": 0,
            "summaries_failed": 0,
            "commentary_available_count": 0,
            "boxscore_available_count": 0,
            "rosters_available_count": 0,
            "formation_available_count": 0,
            "player_stats_available_count": 0,
            "header_vs_details_ok_count": 0,
            "header_vs_events_ok_count": 0,
            "languages_observed": {},
            "boxscore_sources": {},
            "play_by_play_sources": {},
            "observed_team_metrics_counts": {},
            "observed_player_metrics_counts": {},
            "samples": [],
        }

        try:
            sb = client.scoreboard(
                dates=str(season),
                limit=limit,
                season=season,
                finalized=True,
                ttl_seconds=None,
            )
            season_entry["scoreboard_ok"] = True
            season_entry["scoreboard_events_count"] = len(sb.events)
            season_entry["scoreboard_pages_fetched"] = sb.pages_fetched
            season_entry["scoreboard_snapshot_hashes"] = list(sb.snapshot_hashes)
            season_entry["scoreboard_from_cache"] = sb.from_cache
            matches = client.mapper.map_scoreboard(
                sb.payload,
                fetched_at=sb.fetched_at,
                season_filter=season,
            )
        except Exception as exc:  # noqa: BLE001
            season_entry["scoreboard_error"] = f"{type(exc).__name__}: {exc}"
            season_reports.append(season_entry)
            continue

        sampled = select_stratified_matches(matches, samples_per_season)
        langs: Counter[str] = Counter()
        box_sources: Counter[str] = Counter()
        pbp_sources: Counter[str] = Counter()
        team_metric_counts: Counter[str] = Counter()
        player_metric_counts: Counter[str] = Counter()

        for match in sampled:
            sample_item: dict[str, Any] = {
                "event_id": match.external_id,
                "date_utc": match.data_hora.isoformat() if match.data_hora else None,
                "home": match.home_team_name,
                "away": match.away_team_name,
                "score": f"{match.placar_m}-{match.placar_v}",
                "status": match.status.value,
                "ok": False,
                "error": None,
            }
            try:
                resp = client.summary(
                    match.external_id,
                    finalized=(match.status is MatchStatus.FINALIZADO),
                    ttl_seconds=None,
                )
                report = client.mapper.map_summary_with_diagnostics(
                    resp.payload,
                    fetched_at=resp.fetched_at,
                    competition_id=ESPN_DEFAULT_COMPETITION_ID,
                    season=season,
                )
                season_entry["summaries_ok"] += 1
                total_summaries_ok += 1

                if report.has_commentary:
                    season_entry["commentary_available_count"] += 1
                if report.has_boxscore:
                    season_entry["boxscore_available_count"] += 1
                if report.has_rosters:
                    season_entry["rosters_available_count"] += 1
                if report.has_formation:
                    season_entry["formation_available_count"] += 1
                if len(report.detail.player_stats) > 0:
                    season_entry["player_stats_available_count"] += 1
                if report.reconciliation.header_vs_details_ok is True:
                    season_entry["header_vs_details_ok_count"] += 1
                if report.reconciliation.header_vs_events_ok is True:
                    season_entry["header_vs_events_ok_count"] += 1

                if report.commentary_language:
                    langs[report.commentary_language] += 1
                if report.reconciliation.boxscore_source:
                    box_sources[report.reconciliation.boxscore_source] += 1
                if report.reconciliation.play_by_play_source:
                    pbp_sources[report.reconciliation.play_by_play_source] += 1

                for mk in report.observed_team_metrics:
                    team_metric_counts[mk] += 1
                    all_team_metrics[mk] += 1
                for mk in report.observed_player_metrics:
                    player_metric_counts[mk] += 1
                    all_player_metrics[mk] += 1

                sample_item.update(
                    {
                        "ok": True,
                        "snapshot_hash": resp.content_hash,
                        "from_cache": resp.from_cache,
                        "has_boxscore": report.has_boxscore,
                        "team_metrics_count": len(report.observed_team_metrics),
                        "has_rosters": report.has_rosters,
                        "players_count": len(report.detail.players),
                        "appearances_count": len(report.detail.appearances),
                        "player_stats_count": len(report.detail.player_stats),
                        "player_metrics_count": len(report.observed_player_metrics),
                        "has_formation": report.has_formation,
                        "formations": [
                            lu.formacao for lu in report.detail.lineups if lu.formacao
                        ],
                        "events_count": len(report.detail.events),
                        "has_commentary": report.has_commentary,
                        "commentary_count": report.commentary_count,
                        "commentary_language": report.commentary_language,
                        "reconciliation": {
                            "header_goals": [
                                report.reconciliation.header_goals_home,
                                report.reconciliation.header_goals_away,
                            ],
                            "details_goals": [
                                report.reconciliation.details_goals_home,
                                report.reconciliation.details_goals_away,
                            ],
                            "events_goals": [
                                report.reconciliation.events_goals_home,
                                report.reconciliation.events_goals_away,
                            ],
                            "header_vs_details_ok": report.reconciliation.header_vs_details_ok,
                            "header_vs_events_ok": report.reconciliation.header_vs_events_ok,
                            "boxscore_shots": [
                                report.reconciliation.boxscore_shots_home,
                                report.reconciliation.boxscore_shots_away,
                            ],
                            "commentary_shot_like_count": report.reconciliation.commentary_shot_like_count,
                            "boxscore_source": report.reconciliation.boxscore_source,
                            "play_by_play_source": report.reconciliation.play_by_play_source,
                        },
                        "warnings": list(report.warnings),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                season_entry["summaries_failed"] += 1
                sample_item["error"] = f"{type(exc).__name__}: {exc}"

            season_entry["samples"].append(sample_item)

        season_entry["languages_observed"] = dict(sorted(langs.items()))
        season_entry["boxscore_sources"] = dict(sorted(box_sources.items()))
        season_entry["play_by_play_sources"] = dict(sorted(pbp_sources.items()))
        season_entry["observed_team_metrics_counts"] = dict(sorted(team_metric_counts.items()))
        season_entry["observed_player_metrics_counts"] = dict(sorted(player_metric_counts.items()))
        season_reports.append(season_entry)

    roster_probe: dict[str, Any] | None = None
    if include_roster_check:
        roster_probe = {"ok": False, "error": None}
        try:
            teams_resp = client.teams_payload()
            teams = client.mapper.map_teams(teams_resp.payload, fetched_at=teams_resp.fetched_at)
            roster_probe["teams_count"] = len(teams)
            roster_probe["teams_snapshot_hash"] = teams_resp.content_hash
            if teams:
                first_team = teams[0]
                r_resp = client.team_roster(first_team.external_id)
                players = client.mapper.map_team_roster(
                    r_resp.payload,
                    fetched_at=r_resp.fetched_at,
                    team_external_id=first_team.external_id,
                )
                roster_probe.update(
                    {
                        "ok": True,
                        "sample_team_id": first_team.external_id,
                        "sample_team_name": first_team.nome,
                        "roster_snapshot_hash": r_resp.content_hash,
                        "athletes_count": len(players),
                        "with_dob": sum(1 for p in players if p.data_nascimento is not None),
                        "with_height": sum(1 for p in players if p.altura is not None),
                        "with_weight": sum(1 for p in players if p.peso is not None),
                        "with_nationality": sum(1 for p in players if p.nacionalidade is not None),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            roster_probe["error"] = f"{type(exc).__name__}: {exc}"

    return {
        "source": str(ESPN_SOURCE_ID),
        "competition": ESPN_DEFAULT_COMPETITION_ID,
        "executed_at_utc": executed_at,
        "seasons_tested": list(seasons),
        "samples_per_season": samples_per_season,
        "total_summaries_ok": total_summaries_ok,
        "observed_team_metrics_total": dict(sorted(all_team_metrics.items())),
        "observed_player_metrics_total": dict(sorted(all_player_metrics.items())),
        "seasons": season_reports,
        "roster_probe": roster_probe,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cbp.sources.espn",
        description="CLI local-first da fonte ESPN (bra.1): scoreboard, summary, roster e piloto historico.",
    )
    parser.add_argument("--season", type=int, default=None, help="Temporada para consulta de scoreboard (ex.: 2025).")
    parser.add_argument("--dates", type=str, default=None, help="Parametro dates opcional (YYYY, YYYYMM ou YYYYMMDD).")
    parser.add_argument("--limit", type=int, default=500, help="Limite de eventos por pagina no scoreboard (padrao: 500).")
    parser.add_argument("--event-id", type=str, default=None, help="ID externo de evento para consultar /summary.")
    parser.add_argument("--team-id", type=str, default=None, help="ID externo de time para consultar /teams/{id}/roster.")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Executa piloto historico estratificado em 2012, 2018 e 2022-2025 (bloqueia 2026).",
    )
    parser.add_argument(
        "--pilot-seasons",
        type=str,
        default=",".join(str(y) for y in DEFAULT_PILOT_SEASONS),
        help="Temporadas separadas por virgula para --pilot (padrao: 2012,2018,2022,2023,2024,2025).",
    )
    parser.add_argument(
        "--samples-per-season",
        type=int,
        default=5,
        help="Numero de summaries estratificados por temporada no --pilot (padrao: 5).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida parametros e mostra o plano de execucao sem chamar rede ou gravar em disco.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Diretorio do cache bruto RawCache (padrao: config.paths.cache_dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Diretorio opcional para salvar relatorio JSON (ex.: pilot_report.json).",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=60.0,
        help="Limite operacional conservador em req/min para ESPN (padrao: 60.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Imprime resultado em formato JSON estruturado.",
    )
    return parser


def _print_result(data: Mapping[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(cache_dir=args.cache_dir)
    espn_cfg = cfg.get_source("espn")

    if args.pilot:
        try:
            pilot_seasons = parse_pilot_seasons(args.pilot_seasons)
        except ValueError as exc:
            print(f"Erro: {exc}", file=sys.stderr)
            return 2
    else:
        pilot_seasons = ()

    if args.dry_run:
        plan: dict[str, Any] = {
            "mode": "dry_run",
            "source": str(ESPN_SOURCE_ID),
            "base_url": espn_cfg.base_url,
            "requires_auth": espn_cfg.requires_auth,
            "cache_dir": str(cfg.paths.cache_dir),
            "output_dir": str(args.output_dir.resolve()) if args.output_dir else None,
            "rate_limit_rpm": args.rate_limit,
            "capabilities": sorted(op.value for op in ESPN_CAPABILITIES.operations),
            "planned_requests": [],
        }
        if args.pilot:
            plan["pilot_seasons"] = list(pilot_seasons)
            plan["samples_per_season"] = args.samples_per_season
            for yr in pilot_seasons:
                plan["planned_requests"].append(
                    f"GET /scoreboard?dates={yr}&limit={args.limit} (+ {args.samples_per_season}x GET /summary)"
                )
            plan["planned_requests"].append("GET /teams?limit=100 (+ 1x GET /teams/{id}/roster)")
        else:
            if args.season is not None or args.dates is not None:
                d_param = args.dates or str(args.season)
                plan["planned_requests"].append(
                    f"GET /scoreboard?dates={d_param}&limit={args.limit}"
                )
            if args.event_id:
                plan["planned_requests"].append(f"GET /summary?event={args.event_id}")
            if args.team_id:
                plan["planned_requests"].append(f"GET /teams/{args.team_id}/roster")
            if not plan["planned_requests"]:
                plan["note"] = "Nenhuma operacao solicitada; informe --season, --event-id, --team-id ou --pilot."
        _print_result(plan, as_json=args.as_json)
        return 0

    rate_mgr = OriginRateAndQuotaManager(
        limits={
            SourceId("espn"): OriginLimitConfig(
                source=SourceId("espn"),
                requests_per_minute=args.rate_limit,
            )
        }
    )
    raw_cache = RawCache(cfg.paths.cache_dir)
    with HttpClient(
        user_agent=cfg.user_agent,
        rate_manager=rate_mgr,
        cache=raw_cache,
    ) as http_client:
        with EspnClient(http_client=http_client, config=cfg) as client:
            if args.pilot:
                report = run_stratified_pilot(
                    client,
                    seasons=pilot_seasons,
                    samples_per_season=args.samples_per_season,
                    limit=args.limit,
                )
                if args.output_dir is not None:
                    out_dir = args.output_dir.expanduser().resolve()
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_file = out_dir / "pilot_report.json"
                    out_file.write_text(
                        json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    report["report_saved_to"] = str(out_file)
                _print_result(report, as_json=args.as_json)
                return 0

            output: dict[str, Any] = {
                "source": str(ESPN_SOURCE_ID),
                "base_url": client.base_url,
                "cache_dir": str(cfg.paths.cache_dir),
            }

            if args.season is not None or args.dates is not None:
                sb = client.scoreboard(
                    dates=args.dates or str(args.season),
                    limit=args.limit,
                    season=args.season,
                )
                matches = client.mapper.map_scoreboard(
                    sb.payload,
                    fetched_at=sb.fetched_at,
                    season_filter=args.season,
                )
                output["scoreboard"] = {
                    "dates": sb.dates,
                    "season_filter": args.season,
                    "events_raw": len(sb.events),
                    "matches_mapped": len(matches),
                    "pages_fetched": sb.pages_fetched,
                    "from_cache": sb.from_cache,
                    "truncated": sb.truncated,
                    "snapshot_hashes": list(sb.snapshot_hashes),
                }

            if args.event_id:
                key = SourceMatchKey(
                    source=ESPN_SOURCE_ID,
                    external_match_id=args.event_id,
                    external_competition_id=ESPN_DEFAULT_COMPETITION_ID,
                    season=args.season,
                )
                rep = client.match_detail_with_diagnostics(key)
                output["summary"] = {
                    "event_id": rep.detail.match.external_id,
                    "season": rep.detail.match.season,
                    "home": rep.detail.match.home_team_name,
                    "away": rep.detail.match.away_team_name,
                    "score": [rep.detail.match.placar_m, rep.detail.match.placar_v],
                    "status": rep.detail.match.status.value,
                    "team_stats_count": len(rep.detail.team_stats),
                    "observed_team_metrics": list(rep.observed_team_metrics),
                    "player_stats_count": len(rep.detail.player_stats),
                    "observed_player_metrics": list(rep.observed_player_metrics),
                    "players_count": len(rep.detail.players),
                    "appearances_count": len(rep.detail.appearances),
                    "formations": [lu.formacao for lu in rep.detail.lineups if lu.formacao],
                    "events_count": len(rep.detail.events),
                    "commentary_count": rep.commentary_count,
                    "commentary_language": rep.commentary_language,
                    "warnings": list(rep.warnings),
                }

            if args.team_id:
                resp = client.team_roster(args.team_id)
                players = client.mapper.map_team_roster(
                    resp.payload,
                    fetched_at=resp.fetched_at,
                    team_external_id=args.team_id,
                )
                output["roster"] = {
                    "team_id": args.team_id,
                    "athletes_count": len(players),
                    "from_cache": resp.from_cache,
                    "snapshot_hash": resp.content_hash,
                    "note": "Elenco atual da ESPN apenas para enriquecimento de identidade estavel.",
                }

            if len(output) == 3:
                output["capabilities"] = sorted(op.value for op in ESPN_CAPABILITIES.operations)
                output["note"] = "Informe --season, --dates, --event-id, --team-id ou --pilot."

            _print_result(output, as_json=args.as_json)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
