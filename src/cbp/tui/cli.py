"""CLI offline para proximas, partida, tabela e xgol."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from rich.console import Console

from cbp.tui.app import OfflineApp, parse_utc
from cbp.tui.views import render_predictions, render_standings, render_xg


def build_parser() -> argparse.ArgumentParser:
    parser=argparse.ArgumentParser(description='TUI offline: bundles P1/P2/P3 congelados, sem rede e sem retreino.')
    parser.add_argument('--db-path',type=Path,default=Path('data/cbp.db'),help='SQLite local existente')
    parser.add_argument('--artifacts-dir',type=Path,default=Path('artifacts'),help='Diretório dos bundles congelados')
    commands=parser.add_subparsers(dest='command')
    dashboard=commands.add_parser('dashboard',help='TUI interativa: dashboard, seleção de partida e de time')
    dashboard.add_argument('--db-path',type=Path,default=argparse.SUPPRESS,help='SQLite local existente')
    dashboard.add_argument('--artifacts-dir',type=Path,default=argparse.SUPPRESS,help='Diretório dos bundles congelados')
    upcoming=commands.add_parser('proximas',help='Próximas partidas agendadas no snapshot local')
    upcoming.add_argument('--limit',type=int,default=5)
    upcoming.add_argument('--apos',type=str,help='Data inicial ISO 8601 com timezone; padrão agora em UTC')
    match=commands.add_parser('partida',help='P1, P2, P3, cutoff, versões e cobertura')
    match.add_argument('match_id')
    table=commands.add_parser('tabela',help='Classificação reconstruída apenas com resultados disponíveis')
    table.add_argument('--temporada',type=int,default=datetime.now(timezone.utc).year)
    table.add_argument('--cutoff',type=str,help='Cutoff ISO 8601 com timezone; padrão agora em UTC')
    xg=commands.add_parser('xgol',help='xG previsto e diagnósticos de criação/conversão separados')
    xg.add_argument('match_id')
    return parser


def main(argv=None, *, console: Console | None = None) -> int:
    parser=build_parser()
    args=parser.parse_args(argv)
    console=console or Console()
    if args.command is None:
        parser.print_help()
        return 0
    if args.command=='dashboard':
        # A TUI interativa tem o proprio terminal; nao usa a Console da CLI.
        from cbp.tui.interactive import run as run_interactive
        try:
            return run_interactive(
                db_path=args.db_path or Path('data/cbp.db'),
                artifacts_dir=args.artifacts_dir or Path('artifacts'))
        except (OSError,ValueError,RuntimeError,KeyError,sqlite3.Error) as exc:
            console.print(f'Não foi possível abrir a previsão offline: {exc}',style='red',markup=False)
            return 2
    try:
        with OfflineApp(db_path=args.db_path,artifacts_dir=args.artifacts_dir) as app:
            if args.command=='proximas':
                render_predictions(app.upcoming(after=parse_utc(args.apos) if args.apos else None,
                                                limit=args.limit),console)
            elif args.command=='partida':
                render_predictions([app.match(args.match_id)],console)
            elif args.command=='xgol':
                render_xg(app.match(args.match_id),console)
            else:
                cutoff=parse_utc(args.cutoff) if args.cutoff else datetime.now(timezone.utc)
                rows=app.standings(season=args.temporada,cutoff=cutoff)
                render_standings(rows,season=args.temporada,cutoff_utc=cutoff.isoformat(),console=console)
        return 0
    except (OSError,ValueError,RuntimeError,KeyError,sqlite3.Error) as exc:
        console.print(f'Não foi possível abrir a previsão offline: {exc}',style='red',markup=False)
        return 2
