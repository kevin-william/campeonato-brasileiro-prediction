"""Identidade visual local dos clubes; nao consulta fontes externas."""
from __future__ import annotations

import unicodedata

from rich.text import Text


def _key(name: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKD', name.casefold())
                   if not unicodedata.combining(c)).strip()


# Paleta de apresentacao: quatro amostras das cores de cada clube.
RED = '#ef4444'
BLACK = '#111111'
WHITE = '#ffffff'
BLUE = '#2563eb'
GREEN = '#15803d'
YELLOW = '#facc15'

TEAM_COLORS = {
    'america mineiro': (GREEN, WHITE, GREEN, WHITE),
    'athletico-pr': (RED, BLACK, RED, BLACK),
    'atletico goianiense': (RED, BLACK, RED, BLACK),
    'atletico-mg': (BLACK, WHITE, BLACK, WHITE),
    'avai': (BLUE, WHITE, BLUE, WHITE),
    'bahia': (BLUE, RED, WHITE, BLUE),
    'botafogo': (BLACK, WHITE, BLACK, WHITE),
    'ceara': (BLACK, WHITE, BLACK, WHITE),
    'chapecoense': (GREEN, WHITE, GREEN, WHITE),
    'corinthians': (BLACK, WHITE, BLACK, WHITE),
    'coritiba': (GREEN, WHITE, GREEN, WHITE),
    'criciuma': (YELLOW, BLACK, WHITE, YELLOW),
    'cruzeiro': (BLUE, WHITE, BLUE, WHITE),
    'cuiaba': (GREEN, YELLOW, GREEN, YELLOW),
    'flamengo': (RED, BLACK, RED, BLACK),
    'fluminense': ('#9f1239', GREEN, WHITE, '#9f1239'),
    'fortaleza': (BLUE, RED, WHITE, BLUE),
    'goias': (GREEN, WHITE, GREEN, WHITE),
    'gremio': ('#38bdf8', BLACK, WHITE, '#38bdf8'),
    'internacional': (RED, WHITE, RED, WHITE),
    'juventude': (GREEN, WHITE, GREEN, WHITE),
    'mirassol': (YELLOW, GREEN, YELLOW, GREEN),
    'palmeiras': (GREEN, WHITE, GREEN, WHITE),
    'bragantino': (WHITE, RED, BLACK, WHITE),
    'remo': ('#172554', WHITE, '#172554', WHITE),
    'santos': (WHITE, BLACK, WHITE, BLACK),
    'sport': (RED, BLACK, RED, BLACK),
    'sao paulo': (RED, WHITE, BLACK, WHITE),
    'vasco': (BLACK, WHITE, RED, BLACK),
    'vitoria': (RED, BLACK, RED, BLACK),
}
ALIASES = {'red bull bragantino': 'bragantino', 'vasco da gama': 'vasco',
           'america-mg': 'america mineiro', 'atletico mineiro': 'atletico-mg',
           'atletico paranaense': 'athletico-pr'}


def team_label(name: str) -> Text:
    """Nome legivel com quatro quadrados coloridos; desconhecidos usam cinza."""
    key = _key(name)
    colors = TEAM_COLORS.get(ALIASES.get(key, key), ('#94a3b8',) * 4)
    label = Text()
    for color in colors:
        label.append('■', style=f'{color} on #cbd5e1')
    label.append(f' {name}')
    return label
