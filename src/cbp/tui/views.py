"""Views Rich puras; probabilidades e diagnosticos sao exibidos sem promessa individual."""
from __future__ import annotations

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def probability(value: float) -> str:
    return f'{100*value:.1f}%'


def signed(value) -> str:
    return 'indisponível' if value is None else f'{value:+.3f}'


def xg_table(view) -> Table:
    table=Table(title='P3 — xG pré-jogo e diagnósticos distintos',expand=True)
    table.add_column('Medida')
    table.add_column(view['home'],justify='right')
    table.add_column(view['away'],justify='right')
    table.add_row('xG previsto (estimativa)',*(f'{v:.3f}' for v in view['xg_pred']))
    table.add_row('xG realizado do auxiliar (estimativa)',*(
        'indisponível' if v is None else f'{v:.3f}' for v in view['xg_realized']))
    table.add_row('Criação: xG previsto - xG realizado',*(signed(v) for v in view['creation_deviation']))
    table.add_row('Conversão: gols - xG realizado',*(signed(v) for v in view['conversion_deviation']))
    return table


def coverage_text(view) -> str:
    coverage=view['coverage']
    return (f"Cobertura: {probability(coverage['feature_finite_fraction'])} das células de features finitas antes da imputação; "
            f"histórico {coverage['history_home']}/{coverage['history_away']} jogos. "
            f"xG realizado: {coverage['realized_sides']}/2 lados; "
            f"quarentenas do auxiliar: {coverage['auxiliary_quarantined_matches']}.\n"
            f"Escalação no cutoff: mandante {'disponível' if coverage['lineup_home'] else 'ausente'}; "
            f"visitante {'disponível' if coverage['lineup_away'] else 'ausente'}.")


def prediction_panel(view) -> Panel:
    probabilities=Table(title='Probabilidades: produtos separados',expand=True)
    for name in ('Produto','H / mandante','D / empate','A / visitante'):
        probabilities.add_column(name,justify='left' if name=='Produto' else 'right')
    probabilities.add_row('P1 — classificador',*(probability(v) for v in view['p1']))
    probabilities.add_row('P2 — H/D/A condicional ao grid',*(probability(v) for v in view['p2_hda']))
    scores='; '.join(f'{h}–{a}: {probability(p)}' for h,a,p in view['p2_scores'])
    score_text=(f'P2 — placares no grid: {scores}\n'
                f"Cauda fora do grid: {view['tail_prob']:.3g}; over 2,5 (inclui cauda): {probability(view['over_2_5'])}; "
                f"BTTS (ambos marcam, no grid): {probability(view['btts'])}.\n"
                'P1 e H/D/A de P2 não foram multiplicados nem harmonizados.')
    low='Baixa confiança (máximo de P1 < 50%; política provisória).' if view['low_confidence'] else (
        'Confiança: probabilidades do classificador, sem garantia por jogo.')
    calibration_status={
        'calibrated':'aplicada com método congelado',
        'uncalibrated_selected_none':'não aplicada; opção escolhida na validação interna',
        'uncalibrated_missing_class':'não aplicada; bloco reservado sem todas as classes',
        'not_calibrated':'não aplicada; bundle sem calibrador',
    }.get(view['calibration_status'],'estado de calibração não identificado')
    calibration=f"Calibração P1: {calibration_status}. Calibração futura não é garantida."
    market=view['market']
    if market['comparable']:
        market_text=(f"Mercado comparável T-24h ({market['bookmaker']}, observado {market['observed_at']}): "
                     + ' / '.join(probability(v) for v in market['probabilities'])
                     + '. Diferenças P1 - mercado (H/D/A): '
                     + ' / '.join(f'{100*v:+.1f} pp' for v in market['differences']))
        if market['highlight_classes']:
            market_text+='; discrepância >= 10 pp: '+', '.join(market['highlight_classes'])+' (limiar provisório).'
        market_text+=' Comparação descritiva; nenhuma promessa de lucro.'
    else:
        market_text=f"Mercado sem comparação: {market['reason']} Sem sinal de valor."
    versions='\n'.join(f'{name}: {version}' for name,version in view['versions'].items())
    header=f"Partida {view['match_id']} · início UTC {view['kickoff_utc']}\nCutoff T-24h UTC: {view['cutoff_utc']}"
    return Panel(Group(Text(header),probabilities,Text(score_text),xg_table(view),
                       Text(low,style='yellow' if view['low_confidence'] else None),Text(calibration),
                       Text(coverage_text(view)),Text(market_text),Text(versions)),
                 title=f"{view['home']} × {view['away']}",expand=True)


def render_predictions(views, console: Console) -> None:
    if not views:
        console.print('Nenhuma próxima partida agendada no snapshot local para esse período. A TUI não consulta a rede.')
        return
    for view in views:
        console.print(prediction_panel(view))


def render_xg(view, console: Console) -> None:
    console.print(Panel(Group(Text(f"{view['home']} × {view['away']} · partida {view['match_id']}\n"
        f"Cutoff T-24h UTC: {view['cutoff_utc']}"),xg_table(view),Text(coverage_text(view)),
        Text(f"P3: {view['versions']['P3']} · auxiliar: {view['versions']['xG auxiliar P3/P2']}\n"
             'Criação e conversão são diagnósticos separados, não prova causal nem garantia individual.')),
        title='xGol offline'))


def render_standings(rows, *, season: int, cutoff_utc: str, console: Console) -> None:
    if not rows:
        console.print(f'Sem partidas locais para a temporada {season}.')
        return
    table=Table(title=f'Tabela {season} reconstruída · cutoff UTC {cutoff_utc}')
    for label in ('Pos.','Clube','J','P','V','E','D','GP','GC','SG'):
        table.add_column(label,justify='left' if label=='Clube' else 'right')
    for row in rows:
        table.add_row(*(str(row[key]) for key in ('rank','team','played','points','wins','draws','losses',
                                                'goals_for','goals_against','goal_difference')))
    console.print(table)
    console.print('Disponibilidade histórica presumida: início + 3 h de duração máxima + 24 h de margem. '
                  'Desempate local por pontos, vitórias, saldo, gols e nome; não resolve confrontos diretos oficiais.')
