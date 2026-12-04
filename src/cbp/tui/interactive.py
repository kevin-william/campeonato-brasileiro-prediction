"""TUI interativa: dashboard como menu principal, selecao de partida e de time.

Regras (R20): a TUI consome bundles P1/P2/P3 congelados e o feature store local
no mesmo cutoff, sem rede e sem retreino. Cobertura, timestamp, ausencia de
odds/escalacao, versao e estado de baixa confianca sao exibidos. Confianca e
probabilidade/diagnostico de calibracao, nao intervalo garantido por jogo.
Discrepancia com mercado exige odds do mesmo horizonte e nao e promessa de lucro.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Input, Static, TabbedContent, TabPane

from rich.table import Table
from rich.text import Text

from cbp.tui import team_stats
from cbp.tui.app import OfflineApp
from cbp.tui.team_colors import team_label
from cbp.tui.panels import (
    dashboard_panel,
    local_kickoff,
    readable_date,
    team_leaders_panel,
    team_metrics_panel,
    team_overview_panel,
    team_xg_panel,
)

CSS = """
Screen { layers: base overlay; }
#corpo { height: 1fr; }
#painel { width: 1fr; padding: 0 1; }
#painel { width: 2fr; }
#lateral { width: 3fr; padding: 0 1; border-left: solid $primary; }
#rolagem-previa { height: 1fr; }
#previa { height: auto; }
#orientacao { height: auto; padding: 1; color: $text-muted; }
#status { height: auto; padding: 0 1; color: $text-muted; }
DataTable { height: 1fr; }
.estreita #corpo { layout: vertical; }
.estreita #painel { width: 100%; height: 2fr; }
.estreita #lateral { width: 100%; height: 3fr; border-left: none; border-top: solid $primary; }
#busca { display: none; }
#busca.visivel { display: block; }
"""


class DashboardScreen(Screen):
    """Menu principal: lista de partidas + previa do dashboard."""

    BINDINGS = [
        Binding('enter', 'abrir_partida', 'Abrir partida', show=True),
        Binding('t', 'abrir_times', 'Estatísticas do time', show=True),
        Binding('p', 'ler_previa', 'Ler prévia', show=True),
        Binding('/', 'buscar', 'Buscar', show=True),
        Binding('escape', 'limpar_busca', 'Limpar busca', show=False),
        Binding('r', 'recarregar', 'Recarregar', show=True),
        Binding('q', 'sair', 'Sair', show=True),
    ]

    def __init__(self, app_state: 'CbpApp') -> None:
        super().__init__()
        self.state = app_state

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id='corpo'):
            with Vertical(id='painel'):
                yield Static('ÚLTIMOS JOGOS AGENDADOS\nSelecione um jogo. Enter abre os detalhes; t abre os times.',
                             id='orientacao')
                yield Input(placeholder='Filtro por time (enter aplica, esc limpa)',
                            id='busca')
                yield DataTable(id='partidas', cursor_type='row')
            with Vertical(id='lateral'):
                with VerticalScroll(id='rolagem-previa'):
                    yield Static(id='previa')
                yield Static(id='status')
        yield Footer()

    def on_mount(self) -> None:
        self.set_class(self.size.width < 110, 'estreita')
        table = self.query_one('#partidas', DataTable)
        table.add_columns('Time da casa', 'Visitante', 'Data / hora Brasília')
        table.focus()
        self.reload()

    def on_resize(self, event: Resize) -> None:
        self.set_class(event.size.width < 110, 'estreita')

    # ---------------------------------------------------------------- dados

    def reload(self) -> None:
        """Recarrega a lista de partidas; avisos vao para a linha de status."""
        table = self.query_one('#partidas', DataTable)
        table.clear()
        self.state.error = None
        try:
            self.state.matches = self.state.load_matches()
        except Exception as exc:  # noqa: BLE001 - a TUI mostra o erro e segue viva
            self.state.matches = []
            self.state.error = str(exc)
        self.state.apply_filter(self.state.filter_text)
        self._update_status()

    def _update_status(self) -> None:
        status = self.query_one('#status')
        if self.state.error:
            status.update(error_text(self.state.error))
            return
        count = len(self.state.matches)
        shown = len(self.state.visible_matches)
        message = f'{shown} partida(s) nos dados salvos neste computador' if shown == count else \
            f'{shown} de {count} partida(s) após o filtro'
        message += '\n' + self.state.schedule_description
        status.update(message)

    # ---------------------------------------------------------------- filtro

    def apply_filter(self, text: str) -> None:
        """Filtra a lista de partidas por nome de time e atualiza a tabela."""
        self.state.filter_text = text.strip()
        self.state.apply_filter(self.state.filter_text)
        self._update_status()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.state.filter_text = event.value.strip()
        self.state.apply_filter(self.state.filter_text)
        self._update_status()
        self.query_one('#busca').display = False
        self.query_one('#partidas', DataTable).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        self.state.filter_text = event.value.strip()
        self.state.apply_filter(self.state.filter_text)
        self._update_status()

    # ------------------------------------------------------------- selecao

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        match = self.state.current_match()
        if match is None:
            return
        self.query_one('#previa', Static).update(
            dashboard_panel(self.state.match_view(match['match_id']), compact=True))
        self.query_one('#rolagem-previa', VerticalScroll).scroll_home(animate=False)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.action_abrir_partida()

    def action_abrir_partida(self) -> None:
        match = self.state.current_match()
        if match is None:
            self.notify('Selecione uma partida primeiro.', severity='warning')
            return
        self.app.push_screen(MatchScreen(self.state, match['match_id']))

    def action_abrir_times(self) -> None:
        self.app.push_screen(TeamListScreen(self.state))

    def action_ler_previa(self) -> None:
        self.query_one('#rolagem-previa', VerticalScroll).focus()

    def action_buscar(self) -> None:
        busca = self.query_one('#busca')
        busca.display = True
        busca.focus()

    def action_limpar_busca(self) -> None:
        busca = self.query_one('#busca', Input)
        busca.value = ''
        busca.display = False
        self.apply_filter('')
        self.query_one('#partidas', DataTable).focus()

    def action_recarregar(self) -> None:
        self.reload()

    def action_sair(self) -> None:
        self.app.exit()


class MatchScreen(Screen):
    """Detalhe de uma partida: P1, P2, P3, cobertura, odds e versoes."""

    BINDINGS = [
        Binding('escape', 'voltar', 'Voltar', show=True),
        Binding('t', 'abrir_times', 'Estatísticas do time', show=True),
    ]

    def __init__(self, state: 'CbpApp', match_id: str) -> None:
        super().__init__()
        self.state = state
        self.match_id = match_id

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id='painel'):
            yield Static(id='detalhe')
        yield Footer()

    def on_mount(self) -> None:
        view = self.state.match_view(self.match_id)
        self.query_one('#detalhe', Static).update(dashboard_panel(view))

    def action_voltar(self) -> None:
        self.app.pop_screen()

    def action_abrir_times(self) -> None:
        self.app.push_screen(TeamListScreen(self.state))


class TeamListScreen(Screen):
    """Selecao de time: lista filtravel com as Clausulas do dashboard."""

    BINDINGS = [
        Binding('escape', 'voltar', 'Voltar', show=True),
        Binding('enter', 'abrir_time', 'Abrir time', show=True),
        Binding('/', 'buscar', 'Buscar', show=True),
    ]

    def __init__(self, state: 'CbpApp') -> None:
        super().__init__()
        self.state = state

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield Input(placeholder='Filtro por nome do time', id='busca-time')
            yield DataTable(id='times', cursor_type='row')
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one('#times', DataTable)
        table.add_columns('Clube', 'Sigla', 'Temporadas no histórico', 'Temporada', 'Jogos', 'Pontos')
        self.state.team_filter = ''
        self._fill()
        table.focus()

    def _fill(self) -> None:
        self.state.load_team_index()
        table = self.query_one('#times', DataTable)
        table.clear()
        for team in self.state.teams:
            table.add_row(team_label(team['name']), team['sigla'] or '-',
                          str(team['seasons']), str(team['season']),
                          str(team['played']), str(team['points']),
                          key=team['team_id'])

    def on_input_changed(self, event: Input.Changed) -> None:
        self.state.team_filter = event.value.strip()
        self._fill()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.state.team_filter = event.value.strip()
        self._fill()
        self.query_one('#times', DataTable).focus()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.app.push_screen(TeamScreen(self.state, str(event.row_key.value)))

    def action_abrir_time(self) -> None:
        table = self.query_one('#times', DataTable)
        if table.cursor_row < 0:
            self.notify('Selecione um time primeiro.', severity='warning')
            return
        try:
            cell_key = table.coordinate_to_cell_key((table.cursor_row, 0))
        except Exception:  # noqa: BLE001 - cursor sem linha valida
            self.notify('Selecione um time primeiro.', severity='warning')
            return
        self.app.push_screen(TeamScreen(self.state, str(cell_key.row_key.value)))

    def action_buscar(self) -> None:
        self.query_one('#busca-time').focus()

    def action_voltar(self) -> None:
        self.app.pop_screen()


class TeamScreen(Screen):
    """Estatisticas de um time: campanha, forma, medias por lado, xG e lideres."""

    BINDINGS = [
        Binding('escape', 'voltar', 'Voltar', show=True),
        Binding('t', 'trocar_temporada', 'Trocar temporada', show=True),
    ]

    def __init__(self, state: 'CbpApp', team_id: str, season: int | None = None) -> None:
        super().__init__()
        self.state = state
        self.team_id = team_id
        self.season = season

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id='painel'):
            yield Static(id='cabecalho')
            with TabbedContent(id='abas'):
                with TabPane('Forma', id='tab-forma'):
                    yield Static(id='forma')
                with TabPane('Estatísticas', id='tab-stats'):
                    yield Static(id='stats')
                with TabPane('Gols esperados (xG)', id='tab-xg'):
                    yield Static(id='xg')
                with TabPane('Líderes', id='tab-lideres'):
                    yield Static(id='lideres')
        yield Footer()

    def on_mount(self) -> None:
        data = self.state.team_statistics(self.team_id, season=self.season)
        self.season = data['season']
        self.query_one('#cabecalho', Static).update(
            team_overview_panel(data['name'], data['season'],
                                data['summary'], data['form']))
        self.query_one('#forma', Static).update(self._form_panel(data))
        self.query_one('#stats', Static).update(team_metrics_panel(data['stats']))
        self.query_one('#xg', Static).update(team_xg_panel(data['xg']))
        self.query_one('#lideres', Static).update(team_leaders_panel(data['leaders']))

    def _form_panel(self, data: dict[str, Any]) -> Table:
        table = Table(expand=True)
        table.add_column('Data (Brasília)')
        table.add_column('Local')
        table.add_column('Placar')
        table.add_column('Resultado')
        for item in data['form']:
            table.add_row(readable_date(item['kickoff_utc']).split(' às ')[0], 'Casa' if item['home'] else 'Fora',
                          item['score'], {'V': 'Vitória', 'E': 'Empate', 'D': 'Derrota'}[item['result']])
        return table

    def action_trocar_temporada(self) -> None:
        data = self.state.team_statistics(self.team_id, season=self.season)
        seasons = data['available_seasons']
        if len(seasons) < 2:
            self.notify('Apenas uma temporada disponível para este time.', severity='information')
            return
        index = seasons.index(self.season) if self.season in seasons else len(seasons) - 1
        nxt = seasons[(index + 1) % len(seasons)]
        self.app.pop_screen()
        self.app.push_screen(TeamScreen(self.state, self.team_id, season=nxt))

    def action_voltar(self) -> None:
        self.app.pop_screen()


def error_text(message: str) -> Text:
    """Erro exibido na linha de status, sem quebrar o layout."""
    return Text(message, style='bold red')


class CbpApp(App):
    """Aplicacao Textual: dashboard offline com selecao de partida e de time."""

    CSS = CSS
    TITLE = 'Campeonato Brasileiro 2026 — previsões offline'
    SUB_TITLE = 'Escolha uma partida ou consulte seu time • dados locais'

    def __init__(self, *, db_path: Path | str, artifacts_dir: Path | str) -> None:
        super().__init__()
        self.db_path = Path(db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.offline = OfflineApp(db_path=self.db_path, artifacts_dir=self.artifacts_dir)
        self.matches: list[dict[str, Any]] = []
        self.visible_matches: list[dict[str, Any]] = []
        self.teams: list[dict[str, Any]] = []
        self.filter_text = ''
        self.team_filter = ''
        self.error: str | None = None
        self.schedule_description = 'A programação vem dos dados locais.'
        self._views: dict[str, dict[str, Any]] = {}
        self._team_index: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------- consultas

    def load_matches(self) -> list[dict[str, Any]]:
        """Ultima rodada agendada; sem numero, usa a ultima data local salva."""
        conn = self.offline.conn
        season = conn.execute(
            "SELECT MAX(season) FROM matches WHERE status='agendado' "
            "AND data_hora IS NOT NULL").fetchone()[0]
        if season is None:
            return []
        round_number = conn.execute(
            "SELECT MAX(rodada) FROM matches WHERE season=? AND status='agendado' "
            "AND data_hora IS NOT NULL", (season,)).fetchone()[0]
        if round_number is not None:
            condition, selection = 'rodada=?', round_number
            self.schedule_description = f'Rodada {round_number} • temporada {season} • programação local'
        else:
            selection = conn.execute(
                "SELECT MAX(substr(data_hora,1,10)) FROM matches "
                "WHERE season=? AND status='agendado' AND data_hora IS NOT NULL",
                (season,)).fetchone()[0]
            condition = 'substr(data_hora,1,10)=?'
            self.schedule_description = ('Rodada não informada no banco; exibindo a última data agendada salva.')
        rows = conn.execute(
            "SELECT * FROM matches WHERE season=? AND status='agendado' "
            f"AND data_hora IS NOT NULL AND {condition} ORDER BY data_hora, id",
            (season, selection)).fetchall()
        views = self.offline._predict(rows)
        for view in views:
            self._views[view['match_id']] = view
        return views

    def apply_filter(self, text: str) -> None:
        """Filtra a lista por nome de qualquer dos dois times."""
        needle = text.strip().lower()
        if not needle:
            self.visible_matches = list(self.matches)
        else:
            self.visible_matches = [
                match for match in self.matches
                if needle in match['home'].lower() or needle in match['away'].lower()]
        table = self.screen.query_one('#partidas', DataTable) if self.screen.query('#partidas') else None
        if table is None:
            return
        table.clear()
        if not self.visible_matches:
            self.screen.query_one('#previa', Static).update(
                'Nenhuma partida disponível para a seleção atual.')
        for match in self.visible_matches:
            table.add_row(team_label(match['home']), team_label(match['away']),
                          local_kickoff(match['kickoff_utc']),
                          key=match['match_id'])

    def current_match(self) -> dict[str, Any] | None:
        table = self.screen.query_one('#partidas', DataTable) if self.screen.query('#partidas') else None
        if table is None or not self.visible_matches:
            return None
        index = table.cursor_row
        if index < 0 or index >= len(self.visible_matches):
            return None
        return self.visible_matches[index]

    def match_view(self, match_id: str) -> dict[str, Any]:
        """Previsao de uma partida, calculada sob demanda e memoizada."""
        if match_id not in self._views:
            self._views[match_id] = self.offline.match(match_id)
        return self._views[match_id]

    def load_team_index(self) -> None:
        """Indice de times com a campanha da temporada mais recente."""
        if self._team_index is not None:
            self.teams = [team for team in self._team_index
                          if not self.team_filter
                          or self.team_filter.lower() in team['name'].lower()]
            return
        conn = self.offline.conn
        rows = conn.execute(
            "SELECT id, nome, nome_popular, sigla FROM teams ORDER BY nome_popular, nome").fetchall()
        index: list[dict[str, Any]] = []
        for row in rows:
            team_id = str(row['id'])
            name = row['nome_popular'] or row['nome']
            seasons = team_stats.team_seasons(conn, team_id)
            if not seasons:
                continue
            season = seasons[-1]
            summary = team_stats.team_summary(conn, team_id, season)
            index.append({'team_id': team_id, 'name': name, 'sigla': row['sigla'],
                          'seasons': len(seasons), 'season': season,
                          'played': summary['played'], 'points': summary['points']})
        self._team_index = index
        self.teams = [team for team in index
                      if not self.team_filter
                      or self.team_filter.lower() in team['name'].lower()]

    def team_statistics(self, team_id: str, *, season: int | None = None) -> dict[str, Any]:
        """Estatisticas locais do time; o xG usa o auxiliar congelado."""
        allowed = tuple(range(2021, 2027))
        auxiliary = self.offline._auxiliary(allowed)
        return team_stats.team_statistics(self.offline.conn, team_id, season=season,
                                          auxiliary=auxiliary)

    # ------------------------------------------------------------ ciclo de vida

    def on_mount(self) -> None:
        self.push_screen(DashboardScreen(self))

    def on_unmount(self) -> None:
        self.offline.close()


def run(*, db_path: Path | str = 'data/cbp.db',
        artifacts_dir: Path | str = 'artifacts') -> int:
    """Executa a TUI interativa; devolve o codigo de saida do processo."""
    app = CbpApp(db_path=db_path, artifacts_dir=artifacts_dir)
    app.run()
    return 0


__all__ = ['CbpApp', 'DashboardScreen', 'MatchScreen', 'TeamListScreen', 'TeamScreen', 'run']
