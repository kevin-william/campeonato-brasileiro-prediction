"""Padroes regex e extratores puros para o commentary ESPN (PLANO §4.1.1, R08).

Suporta:
- Chutes convencionais (`Attempt missed`, `Attempt blocked`, `Attempt saved`,
  `Goal!`, `hits the bar/post`, penaltis).
- Gols contra (`Own Goal by X, Team.`).
- Decisoes VAR (`GOAL OVERTURNED BY VAR`, `VAR Decision: No Goal`, etc.).
- Marcadores de disputa de penaltis (excluidos dos chutes e placar regular).
- Zonas (preservando `None` quando ausente), `distance_hint`, `body_kind`,
  `assisted`, `is_penalty` e placar embutido no texto de `Goal!`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from cbp.domain import BodyKind, ShotResult, ShotZone

# --- Disputa de penaltis (excluir do jogo regular) ---
SHOOTOUT_START_RE = re.compile(
    r"\b(penalty\s+shootout\s+begins|shootout\s+begins|penalties\s+begin)\b",
    re.IGNORECASE,
)
SHOOTOUT_END_RE = re.compile(
    r"\b(penalty\s+shootout\s+ends|shootout\s+ends)\b",
    re.IGNORECASE,
)

# --- Decisoes VAR ---
VAR_OVERTURNED_RE = re.compile(
    r"(?:GOAL\s+OVERTURNED\s+BY\s+VAR|Goal\s+disallowed\s+by\s+VAR|"
    r"VAR\s+Decision\s*:\s*No\s+Goal)",
    re.IGNORECASE,
)
VAR_CONFIRMED_RE = re.compile(
    r"VAR\s+Decision\s*:\s*Goal\b",
    re.IGNORECASE,
)
VAR_PLAYER_TEAM_RE = re.compile(
    r":\s*(?P<player>[^():.,]+?)\s*\((?P<team>[^()]+?)\)",
    re.IGNORECASE,
)

# --- Gols contra ---
OWN_GOAL_RE = re.compile(
    r"Own\s+Goal\s+by\s+(?P<player>[^,().]+?)\s*,\s*(?P<team>[^.()]+?)\.",
    re.IGNORECASE,
)

# --- Placar embutido no texto de Goal! ---
GOAL_SCORE_RE = re.compile(
    r"Goal!\s+(?P<home>[^,]+?)\s+(?P<home_score>\d+)\s*,\s*(?P<away>[^.]+?)\s+(?P<away_score>\d+)\.",
    re.IGNORECASE,
)

# --- Chutes convencionais ---
GOAL_PREFIX_RE = re.compile(r"^Goal!", re.IGNORECASE)
ATTEMPT_MISSED_RE = re.compile(r"^Attempt\s+missed\.", re.IGNORECASE)
ATTEMPT_BLOCKED_RE = re.compile(r"^Attempt\s+blocked\.", re.IGNORECASE)
ATTEMPT_SAVED_RE = re.compile(r"^Attempt\s+saved\.", re.IGNORECASE)
PENALTY_SAVED_RE = re.compile(r"^Penalty\s+saved!", re.IGNORECASE)
PENALTY_MISSED_RE = re.compile(r"^Penalty\s+missed!", re.IGNORECASE)
WOODWORK_RE = re.compile(
    r"^(?P<player>[^()]+?)\s*\((?P<team>[^()]+?)\)\s+hits\s+the\s+(?:bar|crossbar|left\s+post|right\s+post|post)\b",
    re.IGNORECASE,
)

# Extrai "Nome do Jogador (Nome do Time)" logo apos o prefixo do evento
PLAYER_TEAM_AFTER_PREFIX_RE = re.compile(
    r"(?:^Attempt\s+(?:missed|blocked|saved)\.\s*|"
    r"^Penalty\s+(?:saved|missed)!\s*|"
    r"^Goal!\s+[^.]+\.\s*)"
    r"(?P<player>[^().]+?)\s*\((?P<team>[^()]+?)\)",
    re.IGNORECASE,
)

# --- Assistencia ---
ASSISTED_RE = re.compile(r"\bAssisted\s+by\s+", re.IGNORECASE)

# --- Penalti ---
PENALTY_TEXT_RE = re.compile(
    r"\b(?:converts\s+the\s+penalty|penalty\s+(?:saved|missed)|from\s+the\s+penalty\s+spot|"
    r"scores\s+a\s+penalty|penalty\s+kick)\b",
    re.IGNORECASE,
)

# --- Zonas (ordem de especificidade: mais especifica primeiro) ---
_ZONE_PATTERNS: tuple[tuple[re.Pattern[str], ShotZone], ...] = (
    (re.compile(r"\bvery\s+close\s+range\b", re.IGNORECASE), ShotZone.VERY_CLOSE),
    (re.compile(r"\bsix\s+yard\s+box\b", re.IGNORECASE), ShotZone.SIX_YARD_BOX),
    (re.compile(r"\bcent(?:re|er)\s+of\s+the\s+box\b", re.IGNORECASE), ShotZone.CENTRE_OF_BOX),
    (re.compile(r"\b(?:left|right)\s+side\s+of\s+the\s+box\b|\bside\s+of\s+the\s+box\b", re.IGNORECASE), ShotZone.SIDE_OF_BOX),
    (re.compile(r"\boutside\s+the\s+box\b", re.IGNORECASE), ShotZone.OUTSIDE_BOX),
    (re.compile(r"\btop\s+of\s+the\s+box\b", re.IGNORECASE), ShotZone.TOP_OF_BOX),
    (re.compile(r"\bpenalty\s+area\b|\bfrom\s+the\s+penalty\s+spot\b|\bconverts\s+the\s+penalty\b", re.IGNORECASE), ShotZone.PENALTY_AREA),
)

# Fallback de distancia -> fora_area
DISTANCE_HINT_RE = re.compile(
    r"\b(more\s+than\s+\d+\s+yards|long\s+range|from\s+the\s+halfway\s+line|from\s+own\s+half|"
    r"from\s+\d+\s+yards)\b",
    re.IGNORECASE,
)

# --- Tipo de finalizacao (body_kind) ---
_HEADER_RE = re.compile(r"\b(?:header|headed)\b", re.IGNORECASE)
_FREE_KICK_RE = re.compile(r"\bfree\s+kick\b", re.IGNORECASE)
_VOLLEY_RE = re.compile(r"\bvolley\b", re.IGNORECASE)
_LEFT_FOOT_RE = re.compile(r"\bleft\s+footed\b", re.IGNORECASE)
_RIGHT_FOOT_RE = re.compile(r"\bright\s+footed\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class VarDecisionMatch:
    kind: Literal["overturned", "confirmed"]
    player_name: str | None
    team_name: str | None
    raw_text: str


@dataclass(frozen=True, slots=True)
class ShotTextMatch:
    result: ShotResult
    player_name: str | None
    team_name: str | None
    zone: ShotZone | None
    distance_hint: str | None
    body_kind: BodyKind
    assisted: bool
    is_penalty: bool
    is_own_goal: bool
    embedded_score: tuple[str, int, str, int] | None


def is_shootout_start(text: str) -> bool:
    return bool(SHOOTOUT_START_RE.search(text))


def is_shootout_end(text: str) -> bool:
    return bool(SHOOTOUT_END_RE.search(text))


def is_shootout_play_type(play_type: str | None) -> bool:
    if not play_type:
        return False
    low = play_type.lower()
    return "shootout" in low


def match_var_decision(text: str) -> VarDecisionMatch | None:
    """Identifica decisao VAR de anulacao ou confirmacao de gol."""
    if VAR_OVERTURNED_RE.search(text):
        pt = VAR_PLAYER_TEAM_RE.search(text)
        return VarDecisionMatch(
            kind="overturned",
            player_name=pt.group("player").strip() if pt else None,
            team_name=pt.group("team").strip() if pt else None,
            raw_text=text,
        )
    if VAR_CONFIRMED_RE.search(text):
        pt = VAR_PLAYER_TEAM_RE.search(text)
        return VarDecisionMatch(
            kind="confirmed",
            player_name=pt.group("player").strip() if pt else None,
            team_name=pt.group("team").strip() if pt else None,
            raw_text=text,
        )
    return None


def extract_zone(text: str) -> tuple[ShotZone | None, str | None]:
    """Extrai zona do chute; se ausente, retorna (None, None)."""
    dist_match = DISTANCE_HINT_RE.search(text)
    distance_hint = dist_match.group(1).strip().lower() if dist_match else None

    for pattern, zone in _ZONE_PATTERNS:
        if pattern.search(text):
            return zone, distance_hint

    if distance_hint is not None:
        return ShotZone.OUTSIDE_BOX, distance_hint

    return None, None


def extract_body_kind(text: str, *, play_type: str | None = None) -> tuple[BodyKind, bool]:
    """Extrai body_kind e flag is_penalty."""
    pt_low = (play_type or "").lower()
    is_penalty = bool(PENALTY_TEXT_RE.search(text)) or (
        "penalty" in pt_low and "shootout" not in pt_low
    )
    if is_penalty:
        return BodyKind.PENALTY, True
    if _HEADER_RE.search(text):
        return BodyKind.HEADER, False
    if _FREE_KICK_RE.search(text) or pt_low == "free-kick":
        return BodyKind.FREE_KICK, False
    if _VOLLEY_RE.search(text):
        return BodyKind.VOLLEY, False
    if _LEFT_FOOT_RE.search(text):
        return BodyKind.LEFT_FOOT, False
    if _RIGHT_FOOT_RE.search(text):
        return BodyKind.RIGHT_FOOT, False
    return BodyKind.UNKNOWN, False


def parse_shot_text(text: str, *, play_type: str | None = None) -> ShotTextMatch | None:
    """Analisa uma linha de commentary e retorna ShotTextMatch se for chute ou gol contra."""
    stripped = text.strip()
    if not stripped:
        return None

    # Decisoes VAR nao sao chutes
    if match_var_decision(stripped) is not None:
        return None

    # 1. Gol contra ("Own Goal by Player, Team.")
    og_match = OWN_GOAL_RE.search(stripped)
    if og_match:
        score_match = GOAL_SCORE_RE.search(stripped)
        embedded_score = (
            (
                score_match.group("home").strip(),
                int(score_match.group("home_score")),
                score_match.group("away").strip(),
                int(score_match.group("away_score")),
            )
            if score_match
            else None
        )
        return ShotTextMatch(
            result=ShotResult.OWN_GOAL,
            player_name=og_match.group("player").strip(),
            team_name=og_match.group("team").strip(),
            zone=None,
            distance_hint=None,
            body_kind=BodyKind.UNKNOWN,
            assisted=False,
            is_penalty=False,
            is_own_goal=True,
            embedded_score=embedded_score,
        )

    # 2. Chutes convencionais e gols
    result: ShotResult | None = None
    embedded_score: tuple[str, int, str, int] | None = None
    player_name: str | None = None
    team_name: str | None = None

    if GOAL_PREFIX_RE.search(stripped):
        result = ShotResult.GOAL
        score_match = GOAL_SCORE_RE.search(stripped)
        if score_match:
            embedded_score = (
                score_match.group("home").strip(),
                int(score_match.group("home_score")),
                score_match.group("away").strip(),
                int(score_match.group("away_score")),
            )
    elif ATTEMPT_SAVED_RE.search(stripped) or PENALTY_SAVED_RE.search(stripped):
        result = ShotResult.SAVED
    elif ATTEMPT_BLOCKED_RE.search(stripped):
        result = ShotResult.BLOCKED
    elif ATTEMPT_MISSED_RE.search(stripped) or PENALTY_MISSED_RE.search(stripped):
        result = ShotResult.MISSED
    else:
        woodwork = WOODWORK_RE.search(stripped)
        if woodwork:
            result = ShotResult.MISSED
            player_name = woodwork.group("player").strip()
            team_name = woodwork.group("team").strip()

    if result is None:
        return None

    if player_name is None or team_name is None:
        pt_match = PLAYER_TEAM_AFTER_PREFIX_RE.search(stripped)
        if pt_match:
            player_name = pt_match.group("player").strip()
            team_name = pt_match.group("team").strip()

    zone, distance_hint = extract_zone(stripped)
    body_kind, is_penalty = extract_body_kind(stripped, play_type=play_type)
    assisted = bool(ASSISTED_RE.search(stripped))

    return ShotTextMatch(
        result=result,
        player_name=player_name,
        team_name=team_name,
        zone=zone,
        distance_hint=distance_hint,
        body_kind=body_kind,
        assisted=assisted,
        is_penalty=is_penalty,
        is_own_goal=False,
        embedded_score=embedded_score,
    )


__all__ = [
    "ShotTextMatch",
    "VarDecisionMatch",
    "extract_body_kind",
    "extract_zone",
    "is_shootout_end",
    "is_shootout_play_type",
    "is_shootout_start",
    "match_var_decision",
    "parse_shot_text",
]
