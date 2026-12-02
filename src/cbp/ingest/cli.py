"""CLI de ingestao orquestrada (`python -m cbp.ingest`, R07)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from cbp.composition.source_policy import build_default_source_policy
from cbp.config import MissingCredentialError, load_config
from cbp.ingest.orchestrator import IngestOrchestrator, IngestReport
from cbp.mapping.overrides import OverrideRegistry
from cbp.sources.api_futebol import ApiFutebolIdentityClient
from cbp.sources.base import SourceRegistry
from cbp.sources.cache import RawCache
from cbp.sources.dadosfutebol import DadosFutebolClient
from cbp.sources.espn import EspnClient
from cbp.sources.http import HttpClient
from cbp.store.db import SQLiteDatabase
from cbp.store.repository import StoreRepository

app = typer.Typer(
    name="cbp-ingest",
    help="Orquestracao local-first de coleta, resolucao de identidade e persistencia SQLite.",
    add_completion=False,
)


def _render_report(report: IngestReport, console: Console) -> None:
    mode = "DRY-RUN (sem escrita)" if report.dry_run else "PERSISTIDO"
    table = Table(title=f"Ingestao {report.source} — Temporada {report.season} [{mode}]")
    table.add_column("Indicador", style="cyan")
    table.add_column("Valor", style="white")
    table.add_row("Competicao externa", str(report.competition_external_id or "n/a"))
    table.add_row("Partidas observadas", str(report.matches_seen))
    table.add_row("Partidas persistidas", str(report.matches_persisted))
    table.add_row("Times persistidos", str(report.teams_persisted))
    table.add_row("Aliases de time", str(report.aliases_persisted))
    table.add_row("Jogadores persistidos", str(report.players_persisted))
    table.add_row("Participacoes (PlayerAppearance)", str(report.appearances_persisted))
    table.add_row("Lineups persistidos", str(report.lineups_persisted))
    table.add_row("Stats de time", str(report.team_stats_persisted))
    table.add_row("Stats de jogador", str(report.player_stats_persisted))
    table.add_row("Eventos de partida", str(report.events_persisted))
    table.add_row("ExternalRefs", str(report.external_refs_persisted))
    table.add_row("Conflitos de placar", str(len(report.score_conflicts)))
    table.add_row("Identidades ambiguas", str(len(report.ambiguous_identities)))
    table.add_row("Mapeamento cruzado AF (D6)", report.cross_source_af_status)
    console.print(table)
    for note in report.fallback_notes:
        console.print(f"[yellow]Nota:[/yellow] {note}")


@app.command()
def main(
    source: str = typer.Option("espn", "--source", help="Fonte alvo: espn ou dadosfutebol."),
    season: int = typer.Option(..., "--season", help="Temporada alvo (ex.: 2022, 2023, 2024, 2025)."),
    competition: Optional[str] = typer.Option(None, "--competition", help="ID externo opcional da competicao."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Simula ingestao sem escrever no SQLite."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Limite opcional de partidas para execucao incremental/piloto."),
    db_path: Optional[Path] = typer.Option(None, "--db-path", help="Caminho opcional do banco SQLite."),
    cache_dir: Optional[Path] = typer.Option(None, "--cache-dir", help="Diretorio opcional de cache bruto gzip."),
    overrides_path: Optional[Path] = typer.Option(None, "--overrides-path", help="Arquivo JSON opcional de overrides manuais."),
    no_details: bool = typer.Option(False, "--no-details", help="Ingere apenas calendario/placares sem chamar match_detail."),
) -> None:
    """Executa ingestao orquestrada com resolucao de identidade e politica unica de fontes."""
    console = Console()
    cfg = load_config(db_path=db_path, cache_dir=cache_dir)
    policy = build_default_source_policy()
    overrides = OverrideRegistry.load(overrides_path) if overrides_path is not None else OverrideRegistry()

    # Em --dry-run, se o arquivo SQLite nao existir ainda, usa :memory: para nunca criar arquivo em disco
    target_db = cfg.paths.db_path
    if dry_run and not target_db.exists():
        db = SQLiteDatabase(":memory:", auto_initialize=True)
    elif dry_run:
        db = SQLiteDatabase(target_db, auto_initialize=False)
    else:
        db = SQLiteDatabase(target_db, auto_initialize=True)

    repo = StoreRepository(db, source_policy=policy)
    cache = RawCache(cfg.paths.cache_dir)

    try:
        with HttpClient(user_agent=cfg.user_agent, cache=cache) as http_client:
            registry = SourceRegistry()
            registry.register(EspnClient(http_client=http_client, config=cfg))
            registry.register(DadosFutebolClient(http_client=http_client, config=cfg))
            af_client = ApiFutebolIdentityClient(http_client=http_client, config=cfg)

            orchestrator = IngestOrchestrator(
                registry=registry,
                repository=repo,
                source_policy=policy,
                overrides=overrides,
                api_futebol_client=af_client,
            )
            try:
                report = orchestrator.ingest_season(
                    source,
                    season,
                    competition_id=competition,
                    limit=limit,
                    dry_run=dry_run,
                    include_details=not no_details,
                )
            except MissingCredentialError as exc:
                console.print(f"[red]Credencial ausente:[/red] {exc}")
                raise typer.Exit(code=1) from exc
    finally:
        db.close()

    _render_report(report, console)


if __name__ == "__main__":
    app()
