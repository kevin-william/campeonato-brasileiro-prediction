"""CLI da fonte dadosfutebol (`python -m cbp.sources.dadosfutebol`).

Suporta verificacao offline a partir de fixture (`--fixture`) ou consulta ao vivo
(`--check` sem `--fixture`, exigindo `DADOSFUTEBOL_API_KEY` no ambiente).
Imprime contagens medidas sem assumir numero fixo de 380 partidas.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from cbp.config import MissingCredentialError, load_config
from cbp.sources.cache import RawCache
from cbp.sources.dadosfutebol.client import DadosFutebolClient
from cbp.sources.dadosfutebol.mapper import (
    MappedRoundsResult,
    SeasonCoverageUnavailableError,
    build_standings_table,
    map_rounds,
)
from cbp.sources.http import HttpClient

app = typer.Typer(
    name="dadosfutebol",
    help="Verificacao e diagnostico de cobertura da fonte dadosfutebol (plano free).",
    add_completion=False,
)


def _render_report(
    result: MappedRoundsResult,
    *,
    console: Console,
    standings_cutoff: datetime | None = None,
) -> None:
    table = Table(title=f"dadosfutebol — Temporada {result.season} (comp={result.competition_external_id})")
    table.add_column("Metrica", style="cyan")
    table.add_column("Valor", style="white")
    table.add_row("Rodadas medidas", str(result.rounds_count))
    table.add_row("Partidas medidas", str(len(result.matches)))
    table.add_row("Times embutidos", str(len(result.teams)))
    table.add_row("Placares nulos (None)", str(result.null_score_count))
    table.add_row("Anos observados", ", ".join(str(y) for y in result.observed_years) or "nenhum")
    table.add_row(
        "Status das partidas",
        ", ".join(f"{k}={v}" for k, v in result.status_counts.items()) or "nenhum",
    )
    table.add_row("Status desconhecidos", str(len(result.diagnostics)))
    console.print(table)

    if standings_cutoff is not None:
        rows = build_standings_table(result.matches, cutoff=standings_cutoff)
        st_table = Table(title=f"Classificacao reconstruida (< {standings_cutoff.isoformat()})")
        st_table.add_column("#", justify="right")
        st_table.add_column("Time")
        st_table.add_column("P", justify="right")
        st_table.add_column("J", justify="right")
        st_table.add_column("V", justify="right")
        st_table.add_column("SG", justify="right")
        for row in rows[:10]:
            st_table.add_row(
                str(row.position),
                row.team_name or row.team_external_id,
                str(row.points),
                str(row.played),
                str(row.wins),
                str(row.goal_diff),
            )
        console.print(st_table)


@app.command()
def main(
    season: int = typer.Option(..., "--season", help="Temporada alvo (validada contra o payload)."),
    competition_id: str = typer.Option("3", "--competition-id", help="ID externo do campeonato (Serie A = 3)."),
    check: bool = typer.Option(False, "--check", help="Executa diagnostico de cobertura e contagens medidas."),
    fixture: Optional[Path] = typer.Option(
        None,
        "--fixture",
        help="Caminho opcional de fixture JSON local para diagnostico 100% offline.",
    ),
    standings_cutoff: Optional[str] = typer.Option(
        None,
        "--standings-cutoff",
        help="Cutoff UTC ISO-8601 opcional para reconstruir classificacao ponto no tempo.",
    ),
) -> None:
    """Inspeciona rodadas da fonte dadosfutebol (offline via --fixture ou live via API)."""
    console = Console()
    cutoff_dt: datetime | None = None
    if standings_cutoff:
        raw_cut = standings_cutoff.strip()
        if raw_cut.endswith("Z"):
            raw_cut = raw_cut[:-1] + "+00:00"
        cutoff_dt = datetime.fromisoformat(raw_cut)
        if cutoff_dt.tzinfo is None:
            console.print("[red]Erro:[/red] --standings-cutoff exige timezone explicito (ex.: 2026-06-01T00:00:00Z).")
            raise typer.Exit(code=2)

    if not check and fixture is None:
        console.print(
            "[yellow]Aviso:[/yellow] informe --check para consultar a API (requer DADOSFUTEBOL_API_KEY) "
            "ou --check --fixture <arquivo.json> para validacao offline."
        )
        raise typer.Exit(code=0)

    try:
        if fixture is not None:
            payload = json.loads(fixture.read_text(encoding="utf-8"))
            result = map_rounds(
                payload,
                requested_season=season,
                fetched_at=datetime.now(timezone.utc),
                competition_external_id=competition_id,
            )
        else:
            cfg = load_config()
            cache = RawCache(cfg.paths.cache_dir)
            with HttpClient(user_agent=cfg.user_agent, cache=cache) as http_client:
                client = DadosFutebolClient(http_client=http_client, config=cfg)
                result = client.fetch_rounds(competition_id, season)
    except MissingCredentialError as exc:
        console.print(f"[red]Credencial ausente:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except SeasonCoverageUnavailableError as exc:
        console.print(f"[yellow]Cobertura ausente:[/yellow] {exc}")
        raise typer.Exit(code=2) from exc

    _render_report(result, console=console, standings_cutoff=cutoff_dt)


if __name__ == "__main__":
    app()
