"""Painel textual reutilizavel para o dashboard interativo (Textual 8.2.8).

Os widgets sao construidos com renderables Rich, de modo que a mesma logica de
apresentacao serve para a TUI interativa e para a CLI nao interativa. Nenhum
texto aqui promete probabilidade por jogo, lucro ou equivalencia entre P1 e P2.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence
from zoneinfo import ZoneInfo

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cbp.tui.team_colors import team_label
from cbp.tui.views import probability, signed


def metric_pct(value: float | None, decimals: int = 1) -> str:
    return 'indisponível' if value is None else f'{value:.{decimals}f}'


def readable_date(value: str) -> str:
    """Data legivel no fuso de Brasilia; nao altera o instante armazenado."""
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(
        ZoneInfo('America/Sao_Paulo')).strftime('%d/%m/%Y às %H:%M (Brasília)')


def local_kickoff(value: str) -> str:
    """Horario do jogo em Brasilia, com data compacta para a lista."""
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(
        ZoneInfo('America/Sao_Paulo')).strftime('%d/%m %H:%M')


def _outcomes(view: dict[str, Any], values: Sequence[float]) -> Table:
    table = Table.grid(expand=True, padding=(0, 1))
    table.add_column(ratio=1)
    table.add_column(justify='right', style='bold')
    table.add_row(team_label(view['home']), probability(values[0]))
    table.add_row('Empate', probability(values[1]))
    table.add_row(team_label(view['away']), probability(values[2]))
    return table


def dashboard_panel(view: dict[str, Any], *, compact: bool = False) -> Panel:
    """Previsao em blocos legiveis, com produtos e limites separados."""
    title = team_label(view['home'])
    title.append(' × ')
    title.append_text(team_label(view['away']))
    introduction = Text(f"Início: {readable_date(view['kickoff_utc'])}\n"
                        f"Dados usados até: {readable_date(view['cutoff_utc'])}\n"
                        'O corte dos dados é 24 horas antes do jogo.', style='dim')
    result = Panel(_outcomes(view, view['p1']), title='Quem pode vencer? • Resultado (P1)',
                   subtitle='Casa / empate / visitante', border_style='cyan')
    scores = Table.grid(expand=True, padding=(0, 1))
    scores.add_column()
    scores.add_column(justify='right')
    for home, away, chance in view['p2_scores'][:3 if compact else 5]:
        scores.add_row(f'{home} a {away}', probability(chance))
    score_panel = Panel(Group(
        Text('Placar: gols da casa primeiro, visitante depois.', style='dim'), scores,
        Text(f"Mais de 2,5 gols: {probability(view['over_2_5'])} (3 gols ou mais)\n"
             f"Ambos marcam: {probability(view['btts'])} (placares calculados)\n"
             f"Chance fora da faixa de placares: {100 * view['tail_prob']:.3g}%")),
        title='Placares mais prováveis (P2)', border_style='blue')
    distribution = Panel(Group(
        _outcomes(view, view['p2_hda']),
        Text('Chances derivadas da faixa de placares calculada. P1 e P2 são '
             'estimativas separadas; não são combinadas.', style='dim')),
        title='Resultado pelo modelo de placares (P2)', border_style='blue')
    goals = Table.grid(expand=True, padding=(0, 1))
    goals.add_column(ratio=1)
    goals.add_column(justify='right', style='bold')
    for name, value in zip((view['home'], view['away']), view['xg_pred'], strict=True):
        goals.add_row(team_label(name), f'{value:.2f}')
    goals_content: list[Any] = [goals, Text(
        'xG significa gols esperados: uma estimativa, não um placar garantido.', style='dim')]
    if not compact:
        diagnostics = Table(expand=True)
        diagnostics.add_column('Após a partida')
        diagnostics.add_column(team_label(view['home']), justify='right')
        diagnostics.add_column(team_label(view['away']), justify='right')
        diagnostics.add_row('xG estimado a partir dos chutes', *(
            metric_pct(v, 2) for v in view['xg_realized']))
        diagnostics.add_row('Criação: previsto menos estimado pelos chutes', *(
            signed(v) for v in view['creation_deviation']))
        diagnostics.add_row('Conversão: gols marcados menos xG dos chutes', *(
            signed(v) for v in view['conversion_deviation']))
        goals_content.append(diagnostics)
    goals_panel = Panel(Group(*goals_content), title='Gols esperados antes do jogo (P3)',
                        border_style='green')
    coverage = view['coverage']
    confidence = ('Baixa confiança: nenhuma chance de P1 chega a 50% '
                  '(critério provisório).' if view['low_confidence'] else
                  'As probabilidades não garantem o resultado de uma partida.')
    calibration = {
        'calibrated': 'Calibração aplicada com o método salvo.',
        'uncalibrated_selected_none': 'Calibração não aplicada: opção escolhida na validação interna.',
        'uncalibrated_missing_class': 'Calibração não aplicada: faltaram resultados de todas as classes na validação.',
        'not_calibrated': 'Calibração não aplicada: modelo salvo sem esse ajuste.',
    }.get(view['calibration_status'], 'Estado da calibração indisponível.')
    quality = Panel(Group(
        Text(confidence, style='yellow' if view['low_confidence'] else 'dim'),
        Text(f"Dados disponíveis antes de preencher ausências: {probability(coverage['feature_finite_fraction'])}\n"
             f"Histórico: {coverage['history_home']} jogos da casa; {coverage['history_away']} do visitante\n"
             f"Escalação da casa: {'disponível' if coverage['lineup_home'] else 'ausente'}\n"
             f"Escalação do visitante: {'disponível' if coverage['lineup_away'] else 'ausente'}\n"
             f"xG dos chutes disponível: {coverage['realized_sides']} de 2 times\n"
             f"Partidas excluídas do cálculo auxiliar: {coverage['auxiliary_quarantined_matches']}"),
        Text(calibration + ' A calibração verifica o ajuste das probabilidades; '
             'o desempenho futuro não é garantido.', style='dim')),
        title='Confiança e qualidade dos dados', border_style='yellow')
    market = view['market']
    if market['comparable']:
        market_content = Group(
            Text(f"Casa de apostas: {market['bookmaker']}\n"
                 f"Cotação observada: {readable_date(market['observed_at'])}"),
            _outcomes(view, market['probabilities']),
            Text('Diferença P1 menos mercado (pontos percentuais):\n' + '\n'.join(
                f'{name}: {100 * value:+.1f}' for name, value in zip(
                    (view['home'], 'Empate', view['away']), market['differences'], strict=True))),
            Text('Comparação no mesmo corte de dados; diferenças a partir de '
                 '10 pontos percentuais são destaque provisório. Não há promessa de lucro.', style='dim'))
    else:
        market_content = Text('Sem comparação de cotações (odds).\n' + market['reason']
                              + '\nSem sinal de valor.')
    market_panel = Panel(market_content, title='Comparação com apostas', border_style='dim')
    versions = Panel(Text('\n'.join(f'{name}: {version}' for name, version in view['versions'].items())
                          + f"\nIdentificador da partida: {view['match_id']}"),
                     title='Versões dos modelos • rastreabilidade', border_style='dim')
    return Panel(Group(introduction, result, score_panel, goals_panel, distribution,
                       quality, market_panel, versions), title=title,
                 subtitle='Enter abre todos os detalhes' if compact else 'Previsão com dados locais',
                 border_style='cyan', padding=(1, 1))


def match_row(match: dict[str, Any]) -> tuple[str, str, str, str]:
    """Linha resumida de uma partida para a tabela de selecao."""
    p1 = match.get('p1')
    if p1:
        probabilities = '/'.join(f'{100*v:.0f}' for v in p1)
    else:
        probabilities = '-'
    kickoff = match.get('kickoff_utc', '')
    return (match.get('home', ''), match.get('away', ''),
            kickoff[:16].replace('T', ' '), probabilities)


def team_overview_panel(name: str, season: int, summary: dict[str, Any],
                        form: Sequence[dict[str, Any]]) -> Panel:
    """Cabecalho do time: campanha da temporada e forma recente."""
    campaign = Table.grid(padding=(0, 2))
    campaign.add_column(style='bold')
    campaign.add_column()
    campaign.add_row('Temporada', str(season))
    campaign.add_row('Jogos', str(summary['played']))
    campaign.add_row('Pontos', str(summary['points']))
    campaign.add_row('Vitórias / empates / derrotas', f"{summary['wins']} / {summary['draws']} / {summary['losses']}")
    campaign.add_row('Gols marcados / sofridos',
                     f"{summary['goals_for']} / {summary['goals_against']}")
    campaign.add_row('Saldo de gols', f"{summary['goal_difference']:+d}")
    campaign.add_row('Gols por jogo', metric_pct(summary['goals_per_game'], 2))
    results = {'V': 'Vitória', 'E': 'Empate', 'D': 'Derrota'}
    form_text = ' · '.join(f"{results[item['result']]} {item['score']}" for item in form) or 'sem jogos'
    return Panel(Group(campaign, Text(f'Forma recente: {form_text}')),
                 title=team_label(name), expand=True)


def team_metrics_panel(stats: dict[str, Any]) -> Panel:
    """Medias por jogo do time e do adversario, com cobertura declarada."""
    table = Table(title=f"Médias por jogo - {stats['matches_with_stats']} partidas com estatísticas",
                  expand=True)
    table.add_column('Métrica')
    table.add_column('Time', justify='right')
    table.add_column('Adversário', justify='right')
    table.add_column('Jogos', justify='right')
    for metric in stats['metrics']:
        table.add_row(metric['label'],
                      metric_pct(metric['average'], metric['decimals']),
                      metric_pct(metric['average_against'], metric['decimals']),
                      str(metric['matches']))
    return Panel(table, title='Médias do time e dos adversários', expand=True)


def team_xg_panel(xg: dict[str, Any]) -> Panel:
    """xG estimado do auxiliar congelado, com cobertura e conversao separadas."""
    table = Table(expand=True)
    table.add_column('Medida')
    table.add_column('Valor', justify='right')
    table.add_row('xG estimado (total dos jogos cobertos)', metric_pct(xg['xg_total'], 2))
    table.add_row('xG estimado por jogo', metric_pct(xg['xg_per_game'], 3))
    table.add_row('Gols por jogo', metric_pct(xg['goals_per_game'], 3))
    table.add_row('Conversão: gols - xG estimado', signed(xg['conversion_gap']))
    table.add_row('Conversão por jogo', signed(xg['conversion_per_game']))
    table.add_row('Partidas cobertas pelo auxiliar',
                   f"{xg['covered_matches']}/{xg['matches']}")
    coverage = metric_pct((xg['coverage_fraction'] or 0.0) * 100.0, 1)
    table.add_row('Cobertura', f'{coverage}%')
    table.add_row('Modelo do auxiliar', xg['model_version'] or 'indisponível')
    return Panel(Group(Text('xG significa gols esperados, estimados a partir dos chutes.\n'
                            'Conversão compara os gols marcados com essa estimativa nos jogos cobertos.'),
                       table), title='Gols esperados • xG estimado', expand=True)


def team_leaders_panel(leaders: Sequence[dict[str, Any]]) -> Panel:
    """Lideres por metrica de jogador."""
    table = Table(expand=True)
    table.add_column('Métrica')
    table.add_column('Jogador')
    table.add_column('Total', justify='right')
    table.add_column('Jogos', justify='right')
    table.add_column('Minutos', justify='right')
    for group in leaders:
        for position, entry in enumerate(group['entries']):
            table.add_row(group['label'] if position == 0 else '',
                          entry['nome'],
                          f"{entry['total']:.0f}",
                          str(entry['jogos']),
                          f"{entry['minutes']:.0f}")
    return Panel(table, title='Líderes da temporada', expand=True)


__all__ = [
    'dashboard_panel',
    'match_row',
    'metric_pct',
    'team_leaders_panel',
    'team_metrics_panel',
    'team_overview_panel',
    'team_xg_panel',
]
