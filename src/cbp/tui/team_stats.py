"""Estatisticas locais por time: forma, medias por jogo, xG estimado e lideres.

Somente leitura do SQLite local. Nenhum modelo e ajustado e nenhuma fonte e
consultada. O xG exibido vem do auxiliar congelado (mesmo modelo que P3/P2
consomem) e portanto e estimativa, nao verdade observada: a cobertura por
partida e declarada e o diagnostico de conversao (gols - xG) segue separado do
diagnostico de criacao (xG previsto - xG realizado).
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from cbp.features.elo import AvailabilityPolicy, ensure_utc

# Metricas de lado exibidas na tela de time (media por jogo).
# (chave no banco, rotulo, unidade, casas decimais)
DISPLAY_METRICS: tuple[tuple[str, str, str, int], ...] = (
    ('possession_pct', 'Posse de bola', '%', 1),
    ('shots_total', 'Finalizações', 'chutes', 1),
    ('shots_on_target', 'Finalizações no alvo', 'chutes', 1),
    ('corners', 'Escanteios', 'pontos', 1),
    ('fouls', 'Faltas cometidas', 'faltas', 1),
    ('pass_accuracy_pct', 'Precisão de passes', '%', 1),
    ('saves', 'Defesas do goleiro', 'defesas', 1),
    ('tackles', 'Desarmes', 'desarmes', 1),
    ('offsides', 'Impedidos', 'impedidos', 1),
    ('yellow_cards', 'Cartões amarelos', 'cartões', 1),
)

# Metricas de jogador exibidas como lideres.
LEADER_METRICS: tuple[tuple[str, str], ...] = (
    ('goals', 'Gols'),
    ('assists', 'Assistências'),
    ('yellow_cards', 'Cartões amarelos'),
    ('red_cards', 'Cartões vermelhos'),
)

def _team_matches(conn, team_id: str, season: int | None = None) -> list[Any]:
    """Partidas finalizadas do time, com horario real (nunca por rodada)."""
    clauses = ["(m.mandante_id = ? OR m.visitante_id = ?)",
               "m.status = 'finalizado'", "m.data_hora IS NOT NULL"]
    params: list[Any] = [team_id, team_id]
    if season is not None:
        clauses.append('m.season = ?')
        params.append(int(season))
    rows = conn.execute(
        f"SELECT m.id, m.season, m.data_hora, m.mandante_id, m.visitante_id, "
        f"m.placar_m, m.placar_v FROM matches m WHERE {' AND '.join(clauses)} "
        f"ORDER BY m.data_hora, m.id", tuple(params)).fetchall()
    return list(rows)


def _available(policy: AvailabilityPolicy, kickoff_utc: str) -> datetime:
    available, _ = policy.resolve_match_available_at(
        ensure_utc(datetime.fromisoformat(kickoff_utc)))
    return available


def team_seasons(conn, team_id: str) -> list[int]:
    """Temporadas com partidas finalizadas do time, em ordem crescente."""
    rows = conn.execute(
        "SELECT DISTINCT m.season FROM matches m "
        "WHERE (m.mandante_id = ? OR m.visitante_id = ?) AND m.status = 'finalizado' "
        "ORDER BY m.season", (team_id, team_id)).fetchall()
    return [int(row['season']) for row in rows]


def team_form(conn, team_id: str, *, limit: int = 10, season: int | None = None,
              policy: AvailabilityPolicy | None = None) -> list[dict[str, Any]]:
    """Ultimos resultados disponiveis no cutoff, do mais recente para o mais antigo.

    Com `season` informado, a forma e restrita a temporada exibida; sem ele,
    considera todos os jogos finalizados disponiveis.
    """
    policy = policy or AvailabilityPolicy()
    cutoff = datetime.now(timezone.utc)
    results: list[dict[str, Any]] = []
    for row in _team_matches(conn, team_id, season):
        available = _available(policy, row['data_hora'])
        if available > cutoff:
            continue
        home = row['mandante_id'] == team_id
        gf = int(row['placar_m']) if home else int(row['placar_v'])
        ga = int(row['placar_v']) if home else int(row['placar_m'])
        results.append({
            'match_id': row['id'], 'season': int(row['season']),
            'kickoff_utc': row['data_hora'], 'home': home,
            'goals_for': gf, 'goals_against': ga,
            'result': 'V' if gf > ga else ('E' if gf == ga else 'D'),
            'score': f'{gf}-{ga}'})
    results.sort(key=lambda item: (item['kickoff_utc'], item['match_id']), reverse=True)
    return results[:limit]


def team_summary(conn, team_id: str, season: int,
                 *, policy: AvailabilityPolicy | None = None) -> dict[str, Any]:
    """Campanha da temporada: jogos, pontos, vitorias, empates, derrotas e gols."""
    policy = policy or AvailabilityPolicy()
    cutoff = datetime.now(timezone.utc)
    played = wins = draws = losses = goals_for = goals_against = 0
    for row in _team_matches(conn, team_id, season):
        if _available(policy, row['data_hora']) > cutoff:
            continue
        home = row['mandante_id'] == team_id
        gf = int(row['placar_m']) if home else int(row['placar_v'])
        ga = int(row['placar_v']) if home else int(row['placar_m'])
        played += 1
        goals_for += gf
        goals_against += ga
        if gf > ga:
            wins += 1
        elif gf == ga:
            draws += 1
        else:
            losses += 1
    return {
        'season': int(season), 'played': played, 'points': wins * 3 + draws,
        'wins': wins, 'draws': draws, 'losses': losses,
        'goals_for': goals_for, 'goals_against': goals_against,
        'goal_difference': goals_for - goals_against,
        'goals_per_game': (goals_for / played) if played else None,
        'goals_against_per_game': (goals_against / played) if played else None}


def team_match_stats(conn, team_id: str, season: int,
                     *, policy: AvailabilityPolicy | None = None) -> dict[str, Any]:
    """Medias por jogo do time e do adversario nas partidas da temporada."""
    policy = policy or AvailabilityPolicy()
    cutoff = datetime.now(timezone.utc)
    rows = conn.execute(
        "SELECT m.id, m.data_hora, m.mandante_id, m.visitante_id, "
        "ms.entity_id, ms.metric_key, ms.value "
        "FROM matches m JOIN match_stats ms ON ms.match_id = m.id AND ms.scope = 'team' "
        "WHERE (m.mandante_id = ? OR m.visitante_id = ?) AND m.season = ? "
        "AND m.status = 'finalizado' AND m.data_hora IS NOT NULL",
        (team_id, team_id, int(season))).fetchall()
    available: dict[str, datetime] = {}
    own: dict[str, dict[str, float]] = defaultdict(dict)
    opponent: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        match_id = str(row['id'])
        if match_id not in available:
            available[match_id] = _available(policy, row['data_hora'])
        if available[match_id] > cutoff:
            continue
        target = own if row['entity_id'] == team_id else opponent
        target[match_id][str(row['metric_key'])] = float(row['value'])
    metrics: list[dict[str, Any]] = []
    for key, label, unit, decimals in DISPLAY_METRICS:
        values = [values.get(key) for values in own.values() if key in values]
        against = [values.get(key) for values in opponent.values() if key in values]
        metrics.append({
            'key': key, 'label': label, 'unit': unit, 'decimals': decimals,
            'average': (sum(values) / len(values)) if values else None,
            'average_against': (sum(against) / len(against)) if against else None,
            'matches': len(values)})
    return {
        'season': int(season), 'metrics': metrics,
        'matches_with_stats': len(own), 'matches_with_opponent_stats': len(opponent)}


def team_xg(conn, team_id: str, season: int, *, auxiliary: Any | None) -> dict[str, Any]:
    """xG estimado do auxiliar congelado, cobertura por partida e conversao.

    `auxiliary` e o `AuxiliaryHistory` do pipeline congelado. Sem ele o xG fica
    indisponivel: nenhuma estimativa fora da amostra e usada no lugar.
    """
    xg_by_match_team = getattr(auxiliary, 'xg_by_match_team', None) or {}
    rows = conn.execute(
        "SELECT m.id, m.placar_m, m.placar_v, m.mandante_id, m.visitante_id "
        "FROM matches m WHERE (m.mandante_id = ? OR m.visitante_id = ?) "
        "AND m.season = ? AND m.status = 'finalizado' AND m.data_hora IS NOT NULL "
        "ORDER BY m.data_hora, m.id", (team_id, team_id, int(season))).fetchall()
    total_xg = 0.0
    covered = 0
    goals = 0
    covered_goals = 0
    matches = 0
    for row in rows:
        matches += 1
        home = row['mandante_id'] == team_id
        goals += int(row['placar_m']) if home else int(row['placar_v'])
        value = xg_by_match_team.get((str(row['id']), team_id))
        if value is None:
            continue
        total_xg += float(value)
        covered += 1
        # Gols das partidas cobertas: a conversao compara os mesmos jogos.
        covered_goals += int(row['placar_m']) if home else int(row['placar_v'])
    model_version = getattr(getattr(auxiliary, 'metadata', None), 'model_version', None)
    return {
        'season': int(season), 'available': auxiliary is not None,
        'model_version': model_version,
        'matches': matches, 'covered_matches': covered,
        'coverage_fraction': (covered / matches) if matches else None,
        'xg_total': total_xg if covered else None,
        'xg_per_game': (total_xg / covered) if covered else None,
        'goals': goals,
        'goals_per_game': (goals / matches) if matches else None,
        # Conversao e diagnostico separado do desvio de criacao (xG previsto - xG real).
        # Compara apenas as partidas cobertas pelo auxiliar; sem cobertura, nao ha
        # conversao a afirmar.
        'conversion_gap': (covered_goals - total_xg) if covered else None,
        'conversion_per_game': ((covered_goals - total_xg) / covered) if covered else None}


def team_leaders(conn, team_id: str, season: int, *, limit: int = 8) -> list[dict[str, Any]]:
    """Lideres por metric de jogador na temporada, com jogos e minutos."""
    rows = conn.execute(
        "SELECT p.id AS player_id, p.nome AS nome, ms.metric_key AS metric_key, "
        "SUM(ms.value) AS total, COUNT(DISTINCT ms.match_id) AS jogos "
        "FROM match_stats ms "
        "JOIN player_appearances pa ON pa.match_id = ms.match_id AND pa.player_id = ms.entity_id "
        "JOIN players p ON p.id = ms.entity_id "
        "JOIN matches m ON m.id = ms.match_id "
        "WHERE ms.scope = 'player' AND ms.value IS NOT NULL "
        "AND pa.team_id = ? AND pa.validade = 'valido' AND m.season = ? "
        "GROUP BY p.id, p.nome, ms.metric_key", (team_id, int(season))).fetchall()
    minutes = {str(row['player_id']): float(row['minutos'] or 0.0) for row in conn.execute(
        "SELECT pa.player_id, SUM(pa.minutos) AS minutos FROM player_appearances pa "
        "JOIN matches m ON m.id = pa.match_id WHERE pa.team_id = ? AND pa.validade = 'valido' "
        "AND m.season = ? GROUP BY pa.player_id", (team_id, int(season))).fetchall()}
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row['player_id']), str(row['metric_key']))
        entry = grouped.setdefault(key, {
            'player_id': str(row['player_id']), 'nome': str(row['nome']),
            'metric_key': str(row['metric_key']), 'total': 0.0, 'jogos': 0})
        entry['total'] = float(row['total'])
        entry['jogos'] = int(row['jogos'])
    leaders: list[dict[str, Any]] = []
    for (player_id, metric_key), entry in grouped.items():
        if metric_key not in {key for key, _ in LEADER_METRICS}:
            continue
        entry['minutes'] = minutes.get(player_id, 0.0)
        leaders.append(entry)
    leaders.sort(key=lambda item: (-item['total'], item['nome']))
    per_metric: list[dict[str, Any]] = []
    for metric_key, label in LEADER_METRICS:
        entries = [entry for entry in leaders if entry['metric_key'] == metric_key]
        if not entries:
            continue
        per_metric.append({'metric_key': metric_key, 'label': label,
                           'entries': entries[:limit]})
    return per_metric


def team_statistics(conn, team_id: str, *, season: int | None = None,
                    auxiliary: Any | None = None,
                    policy: AvailabilityPolicy | None = None,
                    form_limit: int = 10) -> dict[str, Any]:
    """Pacote completo exibido na tela de time."""
    policy = policy or AvailabilityPolicy()
    seasons = team_seasons(conn, team_id)
    if not seasons:
        raise ValueError(f'Time {team_id} sem partidas finalizadas no banco local.')
    if season is None:
        season = seasons[-1]
    if season not in seasons:
        raise ValueError(f'Temporada {season} sem partidas finalizadas para o time {team_id}.')
    name_row = conn.execute(
        'SELECT nome, nome_popular, sigla FROM teams WHERE id = ?', (team_id,)).fetchone()
    name = (name_row['nome_popular'] or name_row['nome']) if name_row else team_id
    return {
        'team_id': team_id, 'name': name,
        'sigla': name_row['sigla'] if name_row else None,
        'season': int(season), 'available_seasons': seasons,
        'summary': team_summary(conn, team_id, season, policy=policy),
        'form': team_form(conn, team_id, limit=form_limit, season=season, policy=policy),
        'stats': team_match_stats(conn, team_id, season, policy=policy),
        'xg': team_xg(conn, team_id, season, auxiliary=auxiliary),
        'leaders': team_leaders(conn, team_id, season),
    }


__all__ = [
    'DISPLAY_METRICS',
    'LEADER_METRICS',
    'team_form',
    'team_leaders',
    'team_match_stats',
    'team_seasons',
    'team_statistics',
    'team_summary',
    'team_xg',
]
