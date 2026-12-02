"""CLI de verificacao do parser de chutes (`python -m cbp.xg --check --sample`, R08).

Opera estritamente sobre snapshots historicos de desenvolvimento (pre-2026);
a temporada 2026 (teste reservado) e bloqueada no modo --check/--sample.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from cbp.domain import SourceId
from cbp.sources.espn.mapper import EspnMapper
from cbp.xg.parser import CommentaryShotParser, MatchParseReport

app = typer.Typer(
    name="cbp-xg",
    help="Parser de chutes do commentary ESPN com reconciliacao por lado (pre-2026).",
    add_completion=False,
)

DEFAULT_SAMPLE_FIXTURE = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "espn" / "summary_exemplo.json"
)


def _render_parse_report(report: MatchParseReport, console: Console) -> None:
    table = Table(title=f"Parser de Chutes v{report.parser_version} — {report.match_id} [{report.status.upper()}]")
    table.add_column("Indicador", style="cyan")
    table.add_column("Valor", style="white")
    table.add_row("Entradas de commentary", str(report.commentary_count))
    table.add_row("Chutes ofensivos validos", str(len(report.offensive_shots)))
    table.add_row(
        "Mandante (gols / chutes vs boxscore)",
        f"{report.home_reconciliation.parsed_goals}/{report.home_reconciliation.expected_goals} gols | "
        f"{report.home_reconciliation.parsed_conventional_shots}/{report.home_reconciliation.expected_total_shots} chutes",
    )
    table.add_row(
        "Visitante (gols / chutes vs boxscore)",
        f"{report.away_reconciliation.parsed_goals}/{report.away_reconciliation.expected_goals} gols | "
        f"{report.away_reconciliation.parsed_conventional_shots}/{report.away_reconciliation.expected_total_shots} chutes",
    )
    table.add_row("Correlacoes VAR", str(len(report.var_correlations)))
    table.add_row("Chutes sem zona (zone=None)", str(report.missing_zone_count))
    table.add_row("Excluidos (disputa penaltis)", str(report.shootout_excluded_count))
    table.add_row("Motivos quarentena", ", ".join(report.quarantine_reasons) or "nenhum")
    console.print(table)


@app.command()
def main(
    check: bool = typer.Option(False, "--check", help="Executa reconciliacao do parser."),
    sample: bool = typer.Option(False, "--sample", help="Usa fixture historica de desenvolvimento (pre-2026)."),
    fixture: Optional[Path] = typer.Option(
        None,
        "--fixture",
        help="Caminho opcional de summary JSON ESPN pre-2026.",
    ),
) -> None:
    """Valida o parser de chutes e a reconciliacao por lado em snapshot pre-2026."""
    console = Console()
    if not check and not sample and fixture is None:
        console.print("[yellow]Uso:[/yellow] python -m cbp.xg --check --sample [--fixture <summary.json>]")
        raise typer.Exit(code=0)

    target_path = fixture or DEFAULT_SAMPLE_FIXTURE
    if not target_path.exists():
        console.print(f"[red]Erro:[/red] fixture nao encontrada em {target_path}")
        raise typer.Exit(code=1)

    raw = json.loads(target_path.read_text(encoding="utf-8"))
    mapper = EspnMapper()
    detail = mapper.map_summary(raw, fetched_at=datetime.now(timezone.utc))

    if detail.match.season >= 2026:
        console.print(
            "[red]Bloqueado (R08/D3):[/red] temporada 2026 e teste reservado e nao pode ser usada "
            "para validacao/ajuste do parser."
        )
        raise typer.Exit(code=2)

    home_shots: int | None = None
    away_shots: int | None = None
    for st in detail.team_stats:
        if st.metric_key == "shots_total":
            if st.side.value == "home":
                home_shots = int(round(st.value))
            elif st.side.value == "away":
                away_shots = int(round(st.value))

    parser = CommentaryShotParser()
    report = parser.parse_match(
        match_id=f"espn_{detail.match.external_id}",
        source=SourceId("espn"),
        commentary=detail.commentary,
        home_team_id=f"team_{detail.match.home_team_external_id}",
        away_team_id=f"team_{detail.match.away_team_external_id}",
        home_team_names=(detail.match.home_team_name or "",),
        away_team_names=(detail.match.away_team_name or "",),
        expected_home_goals=detail.match.placar_m,
        expected_away_goals=detail.match.placar_v,
        expected_home_shots=home_shots,
        expected_away_shots=away_shots,
    )
    _render_parse_report(report, console)
    if report.is_quarantined:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
