"""Mapper da fonte ESPN (bra.1) para DTOs externos com proveniencia (PLANO §1, §2.5, R05).

Regras:
- Produz exclusivamente DTOs com IDs externos, `source="espn"` e `fetched_at` UTC.
- Nunca aloca IDs internos do dominio.
- Inventaria metricas observadas por escopo preservando unidades e `definition_id`;
  ausencias permanecem ausentes e sao reportadas em diagnosticos (nunca fabricar zeros).
- Mapeia participacao (`PlayerAppearanceDTO`), minutos, papel (`titular`/`reserva`/
  `banco_nao_utilizado`) e formacao quando presentes.
- Roster atual (`/teams/{id}/roster`) enriquece apenas identidade biografica estavel
  de atletas ja presentes no detalhe historico; nunca reescreve elenco ou participacoes
  de partidas passadas.
- Expoe commentary bruto sem parsear (o parser de chutes entra somente na etapa 08).
- Expoe `MatchEventDTO` com `source_event_id`, `ordem` e timestamps UTC, preservando
  eventos duplicados ou no mesmo minuto.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from typing import Any

from cbp.domain import (
    CompetitionStatus,
    CompetitionType,
    MatchEventType,
    MatchSide,
    MatchStatus,
    MatchVenueMode,
    MetricScope,
    PlayerRole,
    SourceId,
    ValidityStatus,
    build_default_registry,
)
from cbp.sources.dtos import (
    CommentaryEntryDTO,
    CompetitionDTO,
    LineupDTO,
    MatchDetailDTO,
    MatchDTO,
    MatchEventDTO,
    PlayerAppearanceDTO,
    PlayerDTO,
    PlayerStatDTO,
    TeamDTO,
    TeamStatDTO,
)

ESPN_SOURCE_ID = SourceId("espn")
ESPN_DEFAULT_COMPETITION_ID = "bra.1"

_CLOCK_RE = re.compile(r"^\s*(\d+)\s*'?\s*(?:\+\s*(\d+)\s*'?)?\s*$")
_CAMEL_RE_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_RE_2 = re.compile(r"([a-z0-9])([A-Z])")
_MISSING_STRINGS = frozenset({"", "--", "-", "n/a", "na", "null", "none", "nan"})


@dataclass(frozen=True, slots=True)
class EspnMetricSpec:
    """Especificacao de mapeamento de uma metrica ESPN com unidade e definicao semantica."""

    espn_name: str
    metric_key: str
    unit: str
    definition_id: str
    is_percentage: bool = False
    ratio_when_le_one: bool = False


# Catalogo de metricas de time observadas no boxscore da ESPN (bra.1)
ESPN_TEAM_METRIC_SPECS: dict[str, EspnMetricSpec] = {
    "possessionPct": EspnMetricSpec(
        espn_name="possessionPct",
        metric_key="possession_pct",
        unit="percent",
        definition_id="possession_pct_espn_method",
        is_percentage=True,
        ratio_when_le_one=False,
    ),
    "totalShots": EspnMetricSpec(
        espn_name="totalShots",
        metric_key="shots_total",
        unit="count",
        definition_id="shots_including_blocked",
    ),
    "shotsOnTarget": EspnMetricSpec(
        espn_name="shotsOnTarget",
        metric_key="shots_on_target",
        unit="count",
        definition_id="shots_on_target_standard",
    ),
    "blockedShots": EspnMetricSpec(
        espn_name="blockedShots",
        metric_key="shots_blocked",
        unit="count",
        definition_id="espn_blocked_shots",
    ),
    "wonCorners": EspnMetricSpec(
        espn_name="wonCorners",
        metric_key="corners",
        unit="count",
        definition_id="espn_won_corners",
    ),
    "foulsCommitted": EspnMetricSpec(
        espn_name="foulsCommitted",
        metric_key="fouls",
        unit="count",
        definition_id="espn_fouls_committed",
    ),
    "offsides": EspnMetricSpec(
        espn_name="offsides",
        metric_key="offsides",
        unit="count",
        definition_id="espn_offsides",
    ),
    "yellowCards": EspnMetricSpec(
        espn_name="yellowCards",
        metric_key="yellow_cards",
        unit="count",
        definition_id="espn_yellow_cards",
    ),
    "redCards": EspnMetricSpec(
        espn_name="redCards",
        metric_key="red_cards",
        unit="count",
        definition_id="espn_red_cards",
    ),
    "saves": EspnMetricSpec(
        espn_name="saves",
        metric_key="saves",
        unit="count",
        definition_id="espn_saves",
    ),
    "totalTackles": EspnMetricSpec(
        espn_name="totalTackles",
        metric_key="tackles",
        unit="count",
        definition_id="espn_total_tackles",
    ),
    "interceptions": EspnMetricSpec(
        espn_name="interceptions",
        metric_key="interceptions",
        unit="count",
        definition_id="espn_interceptions",
    ),
    "totalPasses": EspnMetricSpec(
        espn_name="totalPasses",
        metric_key="passes_total",
        unit="count",
        definition_id="passes_attempted_total",
    ),
    "passPct": EspnMetricSpec(
        espn_name="passPct",
        metric_key="pass_accuracy_pct",
        unit="percent",
        definition_id="espn_pass_pct",
        is_percentage=True,
        ratio_when_le_one=True,
    ),
    # Metricas extras observadas no payload ESPN (nao canonicas no registry inicial)
    "accuratePasses": EspnMetricSpec(
        espn_name="accuratePasses",
        metric_key="passes_accurate",
        unit="count",
        definition_id="espn_accurate_passes",
    ),
    "shotPct": EspnMetricSpec(
        espn_name="shotPct",
        metric_key="shot_accuracy_pct",
        unit="percent",
        definition_id="espn_shot_pct",
        is_percentage=True,
        ratio_when_le_one=True,
    ),
    "penaltyKickGoals": EspnMetricSpec(
        espn_name="penaltyKickGoals",
        metric_key="penalty_goals",
        unit="count",
        definition_id="espn_penalty_kick_goals",
    ),
    "penaltyKickShots": EspnMetricSpec(
        espn_name="penaltyKickShots",
        metric_key="penalty_shots",
        unit="count",
        definition_id="espn_penalty_kick_shots",
    ),
    "accurateCrosses": EspnMetricSpec(
        espn_name="accurateCrosses",
        metric_key="crosses_accurate",
        unit="count",
        definition_id="espn_accurate_crosses",
    ),
    "totalCrosses": EspnMetricSpec(
        espn_name="totalCrosses",
        metric_key="crosses_total",
        unit="count",
        definition_id="espn_total_crosses",
    ),
    "crossPct": EspnMetricSpec(
        espn_name="crossPct",
        metric_key="cross_accuracy_pct",
        unit="percent",
        definition_id="espn_cross_pct",
        is_percentage=True,
        ratio_when_le_one=True,
    ),
    "accurateLongBalls": EspnMetricSpec(
        espn_name="accurateLongBalls",
        metric_key="long_balls_accurate",
        unit="count",
        definition_id="espn_accurate_long_balls",
    ),
    "totalLongBalls": EspnMetricSpec(
        espn_name="totalLongBalls",
        metric_key="long_balls_total",
        unit="count",
        definition_id="espn_total_long_balls",
    ),
    "longballPct": EspnMetricSpec(
        espn_name="longballPct",
        metric_key="long_ball_accuracy_pct",
        unit="percent",
        definition_id="espn_longball_pct",
        is_percentage=True,
        ratio_when_le_one=True,
    ),
    "effectiveTackles": EspnMetricSpec(
        espn_name="effectiveTackles",
        metric_key="tackles_effective",
        unit="count",
        definition_id="espn_effective_tackles",
    ),
    "tacklePct": EspnMetricSpec(
        espn_name="tacklePct",
        metric_key="tackle_success_pct",
        unit="percent",
        definition_id="espn_tackle_pct",
        is_percentage=True,
        ratio_when_le_one=True,
    ),
    "effectiveClearance": EspnMetricSpec(
        espn_name="effectiveClearance",
        metric_key="clearances_effective",
        unit="count",
        definition_id="espn_effective_clearance",
    ),
    "totalClearance": EspnMetricSpec(
        espn_name="totalClearance",
        metric_key="clearances_total",
        unit="count",
        definition_id="espn_total_clearance",
    ),
}

# Catalogo de metricas por jogador observadas em rosters[*].roster[*].stats da ESPN (bra.1)
ESPN_PLAYER_METRIC_SPECS: dict[str, EspnMetricSpec] = {
    "appearances": EspnMetricSpec(
        espn_name="appearances",
        metric_key="appearances",
        unit="count",
        definition_id="espn_player_appearances",
    ),
    "subIns": EspnMetricSpec(
        espn_name="subIns",
        metric_key="sub_ins",
        unit="count",
        definition_id="espn_player_sub_ins",
    ),
    "totalGoals": EspnMetricSpec(
        espn_name="totalGoals",
        metric_key="goals",
        unit="count",
        definition_id="espn_player_goals",
    ),
    "goalAssists": EspnMetricSpec(
        espn_name="goalAssists",
        metric_key="assists",
        unit="count",
        definition_id="espn_player_assists",
    ),
    "totalShots": EspnMetricSpec(
        espn_name="totalShots",
        metric_key="shots_total",
        unit="count",
        definition_id="espn_player_shots_total",
    ),
    "shotsOnTarget": EspnMetricSpec(
        espn_name="shotsOnTarget",
        metric_key="shots_on_target",
        unit="count",
        definition_id="espn_player_shots_on_target",
    ),
    "yellowCards": EspnMetricSpec(
        espn_name="yellowCards",
        metric_key="yellow_cards",
        unit="count",
        definition_id="espn_player_yellow_cards",
    ),
    "redCards": EspnMetricSpec(
        espn_name="redCards",
        metric_key="red_cards",
        unit="count",
        definition_id="espn_player_red_cards",
    ),
    "saves": EspnMetricSpec(
        espn_name="saves",
        metric_key="saves",
        unit="count",
        definition_id="espn_player_saves",
    ),
    "foulsCommitted": EspnMetricSpec(
        espn_name="foulsCommitted",
        metric_key="fouls",
        unit="count",
        definition_id="espn_player_fouls_committed",
    ),
    "foulsSuffered": EspnMetricSpec(
        espn_name="foulsSuffered",
        metric_key="fouls_suffered",
        unit="count",
        definition_id="espn_player_fouls_suffered",
    ),
    "ownGoals": EspnMetricSpec(
        espn_name="ownGoals",
        metric_key="own_goals",
        unit="count",
        definition_id="espn_player_own_goals",
    ),
    "goalsConceded": EspnMetricSpec(
        espn_name="goalsConceded",
        metric_key="goals_conceded",
        unit="count",
        definition_id="espn_player_goals_conceded",
    ),
    "shotsFaced": EspnMetricSpec(
        espn_name="shotsFaced",
        metric_key="shots_faced",
        unit="count",
        definition_id="espn_player_shots_faced",
    ),
    "offsides": EspnMetricSpec(
        espn_name="offsides",
        metric_key="offsides",
        unit="count",
        definition_id="espn_player_offsides",
    ),
    "minutesPlayed": EspnMetricSpec(
        espn_name="minutesPlayed",
        metric_key="minutes_played",
        unit="minutes",
        definition_id="espn_player_minutes_played",
    ),
}

ESPN_TEAM_METRIC_KEYS: frozenset[str] = frozenset(
    spec.metric_key for spec in ESPN_TEAM_METRIC_SPECS.values()
)
ESPN_PLAYER_METRIC_KEYS: frozenset[str] = frozenset(
    spec.metric_key for spec in ESPN_PLAYER_METRIC_SPECS.values()
)


@dataclass(frozen=True, slots=True)
class EspnReconciliationSummary:
    """Reconciliacao basica entre header, details, keyEvents, boxscore e commentary."""

    header_goals_home: int | None
    header_goals_away: int | None
    details_goals_home: int
    details_goals_away: int
    events_goals_home: int
    events_goals_away: int
    header_vs_details_ok: bool | None
    header_vs_events_ok: bool | None
    boxscore_shots_home: float | None
    boxscore_shots_away: float | None
    commentary_shot_like_count: int
    boxscore_source: str | None
    play_by_play_source: str | None


@dataclass(frozen=True, slots=True)
class EspnSummaryMappingReport:
    """Resultado do mapeamento de summary com inventario observado e diagnosticos."""

    detail: MatchDetailDTO
    observed_team_metrics: tuple[str, ...]
    missing_canonical_team_metrics: tuple[str, ...]
    observed_player_metrics: tuple[str, ...]
    missing_canonical_player_metrics: tuple[str, ...]
    has_boxscore: bool
    has_rosters: bool
    has_formation: bool
    has_commentary: bool
    commentary_count: int
    commentary_language: str | None
    duplicate_event_ids: tuple[str, ...]
    reconciliation: EspnReconciliationSummary
    warnings: tuple[str, ...]


def _camel_to_snake(name: str) -> str:
    s1 = _CAMEL_RE_1.sub(r"\1_\2", name.strip())
    s2 = _CAMEL_RE_2.sub(r"\1_\2", s1).lower()
    return re.sub(r"[^a-z0-9_]+", "_", s2).strip("_")


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("fetched_at deve ser datetime timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


def parse_espn_datetime(raw: str | None) -> datetime | None:
    """Converte timestamp ISO-8601 da ESPN (ex.: '2025-08-23T21:30Z') para UTC."""
    text = _clean_str(raw)
    if not text:
        return None
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_espn_date(raw: str | None) -> date | None:
    """Converte data de nascimento ISO da ESPN ('1990-03-17T08:00Z' ou '1990-03-17')."""
    text = _clean_str(raw)
    if not text:
        return None
    if len(text) >= 10:
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            pass
    dt = parse_espn_datetime(text)
    return dt.date() if dt is not None else None


def parse_espn_clock(
    display_value: str | None,
    seconds_value: float | int | None = None,
) -> tuple[int | None, int | None]:
    """Extrai (minuto, acrescimo) de relogios ESPN como \"45'+3'\", \"90'+1'\", \"19'\"."""
    text = _clean_str(display_value)
    if text:
        match = _CLOCK_RE.match(text)
        if match:
            minute = int(match.group(1))
            added = int(match.group(2)) if match.group(2) is not None else None
            return minute, added
    if (
        seconds_value is not None
        and not isinstance(seconds_value, bool)
        and isinstance(seconds_value, (int, float))
        and math.isfinite(float(seconds_value))
        and float(seconds_value) > 0
    ):
        minute = max(0, int(round(float(seconds_value) / 60.0)))
        return minute, None
    return None, None


def parse_espn_number(
    raw_value: Any,
    *,
    is_percentage: bool = False,
    ratio_when_le_one: bool = False,
) -> float | None:
    """Converte valor numerico ou percentual da ESPN para float finito (ou None se ausente)."""
    if raw_value is None or isinstance(raw_value, bool):
        return None

    has_percent_sign = False
    if isinstance(raw_value, (int, float)):
        numeric = float(raw_value)
    else:
        text = str(raw_value).strip()
        if text.lower() in _MISSING_STRINGS:
            return None
        if text.endswith("%"):
            has_percent_sign = True
            text = text[:-1].strip()
        # Trata decimal com virgula (ex.: "52,4") sem quebrar separador de milhar
        if "," in text and "." not in text:
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")
        try:
            numeric = float(text)
        except ValueError:
            return None

    if math.isnan(numeric) or math.isinf(numeric):
        return None

    if is_percentage:
        if not has_percent_sign and ratio_when_le_one and 0.0 <= numeric <= 1.0:
            numeric = numeric * 100.0
        numeric = round(numeric, 4)

    return numeric


def parse_espn_int(raw_value: Any) -> int | None:
    """Converte valor inteiro da ESPN para int (ou None se ausente/invalido)."""
    num = parse_espn_number(raw_value)
    if num is None or not num.is_integer():
        return None
    return int(num)


def map_espn_status(status_obj: Mapping[str, Any] | None) -> MatchStatus:
    """Traduz objeto `status` da ESPN para `MatchStatus` fechado do dominio."""
    if not isinstance(status_obj, Mapping):
        return MatchStatus.DESCONHECIDO
    status_type = status_obj.get("type")
    if not isinstance(status_type, Mapping):
        return MatchStatus.DESCONHECIDO

    name = str(status_type.get("name") or "").strip().upper()
    state = str(status_type.get("state") or "").strip().lower()
    completed = status_type.get("completed")

    if name in {
        "STATUS_FULL_TIME",
        "STATUS_FINAL",
        "STATUS_FINAL_AET",
        "STATUS_FINAL_PEN",
        "STATUS_FINAL_SHOOTOUT",
    }:
        return MatchStatus.FINALIZADO
    if name == "STATUS_POSTPONED":
        return MatchStatus.ADIADO
    if name in {"STATUS_CANCELED", "STATUS_CANCELLED", "STATUS_ABANDONED", "STATUS_FORFEIT"}:
        return MatchStatus.CANCELADO
    if name in {"STATUS_SUSPENDED", "STATUS_DELAYED", "STATUS_RAIN_DELAY", "STATUS_INTERRUPTED"}:
        return MatchStatus.SUSPENSO
    if name in {
        "STATUS_IN_PROGRESS",
        "STATUS_FIRST_HALF",
        "STATUS_SECOND_HALF",
        "STATUS_HALFTIME",
        "STATUS_END_PERIOD",
        "STATUS_OVERTIME",
        "STATUS_SHOOTOUT",
    }:
        return MatchStatus.EM_ANDAMENTO
    if name == "STATUS_SCHEDULED":
        return MatchStatus.AGENDADO

    if completed is True or state == "post":
        return MatchStatus.FINALIZADO
    if state == "in":
        return MatchStatus.EM_ANDAMENTO
    if state == "pre":
        return MatchStatus.AGENDADO
    return MatchStatus.DESCONHECIDO


def map_espn_event_type(event_obj: Mapping[str, Any]) -> MatchEventType:
    """Classifica um item de `keyEvents` ou `header.details` em `MatchEventType`."""
    type_obj = event_obj.get("type")
    type_slug = ""
    type_text = ""
    if isinstance(type_obj, Mapping):
        type_slug = str(type_obj.get("type") or "").strip().lower()
        type_text = str(type_obj.get("text") or "").strip().lower()
    combined = f"{type_slug} {type_text}"
    text = str(event_obj.get("text") or "").strip().lower()

    if event_obj.get("ownGoal") is True or "own-goal" in type_slug or "own goal" in combined:
        return MatchEventType.OWN_GOAL
    if (
        (event_obj.get("penaltyKick") is True and event_obj.get("scoringPlay") is True)
        or "penalty---scored" in type_slug
        or "penalty-scored" in type_slug
        or "penalty - scored" in type_text
    ):
        return MatchEventType.PENALTY_GOAL
    if "var" in type_slug or "video review" in combined or "overturned by var" in text:
        return MatchEventType.VAR_DECISION
    if (
        "second-yellow" in type_slug
        or "yellow-red" in type_slug
        or "second yellow" in combined
        or "2nd yellow" in combined
    ):
        return MatchEventType.SECOND_YELLOW
    if event_obj.get("redCard") is True or "red-card" in type_slug or "red card" in combined:
        return MatchEventType.RED_CARD
    if event_obj.get("yellowCard") is True or "yellow-card" in type_slug or "yellow card" in combined:
        return MatchEventType.YELLOW_CARD
    if "substitution" in combined:
        return MatchEventType.SUBSTITUTION
    if event_obj.get("scoringPlay") is True or type_slug.startswith("goal") or type_text.startswith("goal"):
        return MatchEventType.GOAL
    return MatchEventType.OTHER


def detect_commentary_language(entries: Iterable[CommentaryEntryDTO]) -> str | None:
    """Heuristica simples e auditavel para registrar o idioma observado no commentary."""
    texts = [entry.text.lower() for entry in entries if entry.text]
    if not texts:
        return None
    joined = " ".join(texts[:80])
    en_markers = (
        "attempt ",
        "first half",
        "second half",
        "yellow card",
        "substitution,",
        "corner,",
        "foul by",
        "offside,",
        "goal!",
        "assisted by",
    )
    pt_markers = (
        "finalização",
        "finalizacao",
        "primeiro tempo",
        "segundo tempo",
        "cartão amarelo",
        "cartao amarelo",
        "substituição",
        "escanteio",
        "falta cometida",
        "impedimento",
        "gol!",
    )
    es_markers = (
        "remate ",
        "primera parte",
        "segunda parte",
        "tarjeta amarilla",
        "cambio en",
        "saque de esquina",
        "fuera de juego",
        "¡gol!",
    )
    scores = {
        "en": sum(1 for m in en_markers if m in joined),
        "pt": sum(1 for m in pt_markers if m in joined),
        "es": sum(1 for m in es_markers if m in joined),
    }
    best_lang, best_score = max(scores.items(), key=lambda item: item[1])
    if best_score == 0:
        return "unknown"
    return best_lang


def _convert_height_to_cm(raw_height: Any, display_height: str | None) -> float | None:
    num = parse_espn_number(raw_height)
    if num is None or num <= 0:
        return None
    disp = (display_height or "").lower()
    if "'" in disp or '"' in disp or "in" in disp or (36.0 <= num <= 96.0):
        return round(num * 2.54, 1)
    if 1.0 <= num <= 2.6:
        return round(num * 100.0, 1)
    return round(num, 1)


def _convert_weight_to_kg(raw_weight: Any, display_weight: str | None) -> float | None:
    num = parse_espn_number(raw_weight)
    if num is None or num <= 0:
        return None
    disp = (display_weight or "").lower()
    if "kg" in disp:
        return round(num, 1)
    if "lb" in disp or num >= 105.0:
        return round(num * 0.45359237, 1)
    return round(num, 1)


def _extract_event_season(event_obj: Mapping[str, Any], data_hora: datetime | None) -> int | None:
    season_obj = event_obj.get("season")
    if isinstance(season_obj, Mapping):
        yr = parse_espn_int(season_obj.get("year"))
        if yr is not None and yr >= 1900:
            return yr
    if data_hora is not None:
        return data_hora.year
    return None


def _extract_home_away_competitors(
    competitors: Any,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    if not isinstance(competitors, list):
        return None, None
    home: Mapping[str, Any] | None = None
    away: Mapping[str, Any] | None = None
    for comp in competitors:
        if not isinstance(comp, Mapping):
            continue
        side = str(comp.get("homeAway") or "").strip().lower()
        if side == "home":
            home = comp
        elif side == "away":
            away = comp
    return home, away


def _extract_team_id_from_competitor(comp: Mapping[str, Any]) -> str | None:
    team_obj = comp.get("team")
    if isinstance(team_obj, Mapping):
        tid = _clean_str(team_obj.get("id"))
        if tid:
            return tid
    return _clean_str(comp.get("id"))


def _extract_team_name_from_competitor(comp: Mapping[str, Any]) -> str | None:
    team_obj = comp.get("team")
    if isinstance(team_obj, Mapping):
        return _clean_str(team_obj.get("displayName")) or _clean_str(team_obj.get("name"))
    return None


def _extract_score(comp: Mapping[str, Any], status: MatchStatus) -> int | None:
    # Partidas nao iniciadas/adiadas/canceladas nao possuem placar realizado
    if status in {MatchStatus.AGENDADO, MatchStatus.ADIADO, MatchStatus.CANCELADO}:
        return None
    raw = comp.get("score")
    if isinstance(raw, Mapping):
        raw = raw.get("value") if raw.get("value") is not None else raw.get("displayValue")
    val = parse_espn_int(raw)
    if val is not None and val >= 0:
        return val
    return None


class EspnMapper:
    """Tradutor de payloads crus da ESPN `bra.1` para DTOs externos e diagnosticos."""

    def __init__(self, *, competition_external_id: str = ESPN_DEFAULT_COMPETITION_ID) -> None:
        self._competition_id = competition_external_id
        self._registry = build_default_registry()
        self._canonical_team_keys = frozenset(
            m.key
            for m in self._registry.by_scope(MetricScope.TEAM)
            if m.key not in {"goals", "goals_conceded", "xg_team"}
        )
        self._canonical_player_keys = frozenset(
            m.key
            for m in self._registry.by_scope(MetricScope.PLAYER)
            if m.key not in {"xg_player"}
        )

    def map_competition(
        self,
        scoreboard_payload: Mapping[str, Any],
        season: int,
        fetched_at: datetime,
    ) -> CompetitionDTO:
        """Mapeia metadados da competicao a partir de um payload de scoreboard."""
        ts = _ensure_utc(fetched_at)
        leagues = scoreboard_payload.get("leagues")
        league = leagues[0] if isinstance(leagues, list) and leagues else {}
        if not isinstance(league, Mapping):
            league = {}

        ext_id = _clean_str(league.get("slug")) or self._competition_id
        nome = _clean_str(league.get("name")) or "Brazilian Serie A"
        nome_popular = _clean_str(league.get("abbreviation"))
        slug = _clean_str(league.get("slug")) or self._competition_id

        matches = self.map_scoreboard(
            scoreboard_payload,
            fetched_at=ts,
            season_filter=season,
            competition_id=ext_id,
        )
        comp_status = self._infer_competition_status(matches)
        return CompetitionDTO(
            source=ESPN_SOURCE_ID,
            external_id=ext_id,
            nome=nome,
            temporada=season,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=comp_status,
            fetched_at=ts,
            nome_popular=nome_popular,
            slug=slug,
        )

    @staticmethod
    def _infer_competition_status(matches: Iterable[MatchDTO]) -> CompetitionStatus:
        statuses = {m.status for m in matches}
        if not statuses:
            return CompetitionStatus.DESCONHECIDO
        if statuses == {MatchStatus.FINALIZADO}:
            return CompetitionStatus.ENCERRADO
        if statuses <= {MatchStatus.AGENDADO, MatchStatus.ADIADO}:
            return CompetitionStatus.AGENDADO
        if MatchStatus.EM_ANDAMENTO in statuses or (
            MatchStatus.FINALIZADO in statuses and MatchStatus.AGENDADO in statuses
        ):
            return CompetitionStatus.EM_ANDAMENTO
        if statuses == {MatchStatus.CANCELADO}:
            return CompetitionStatus.CANCELADO
        return CompetitionStatus.DESCONHECIDO

    def map_teams(
        self,
        teams_payload: Mapping[str, Any],
        fetched_at: datetime,
    ) -> tuple[TeamDTO, ...]:
        """Mapeia lista de times do endpoint `/teams` da ESPN."""
        ts = _ensure_utc(fetched_at)
        sports = teams_payload.get("sports")
        raw_teams: list[Mapping[str, Any]] = []
        if isinstance(sports, list):
            for sport in sports:
                if not isinstance(sport, Mapping):
                    continue
                for league in sport.get("leagues") or ():
                    if not isinstance(league, Mapping):
                        continue
                    for entry in league.get("teams") or ():
                        if isinstance(entry, Mapping):
                            team_obj = entry.get("team", entry)
                            if isinstance(team_obj, Mapping):
                                raw_teams.append(team_obj)

        seen: set[str] = set()
        result: list[TeamDTO] = []
        for team_obj in raw_teams:
            tid = _clean_str(team_obj.get("id"))
            nome = _clean_str(team_obj.get("displayName")) or _clean_str(team_obj.get("name"))
            if not tid or not nome or tid in seen:
                continue
            seen.add(tid)
            escudo = None
            logos = team_obj.get("logos")
            if isinstance(logos, list) and logos and isinstance(logos[0], Mapping):
                escudo = _clean_str(logos[0].get("href"))
            alias_candidates = (
                _clean_str(team_obj.get("name")),
                _clean_str(team_obj.get("displayName")),
                _clean_str(team_obj.get("shortDisplayName")),
                _clean_str(team_obj.get("location")),
            )
            aliases = tuple(dict.fromkeys(a for a in alias_candidates if a))
            result.append(
                TeamDTO(
                    source=ESPN_SOURCE_ID,
                    external_id=tid,
                    nome=nome,
                    fetched_at=ts,
                    nome_popular=_clean_str(team_obj.get("shortDisplayName"))
                    or _clean_str(team_obj.get("name")),
                    sigla=_clean_str(team_obj.get("abbreviation")),
                    escudo=escudo,
                    aliases=aliases,
                )
            )
        return tuple(result)

    def map_scoreboard(
        self,
        scoreboard_payload: Mapping[str, Any],
        fetched_at: datetime,
        *,
        season_filter: int | None = None,
        competition_id: str | None = None,
    ) -> tuple[MatchDTO, ...]:
        """Mapeia eventos do `/scoreboard` em `MatchDTO` com filtro opcional de temporada."""
        ts = _ensure_utc(fetched_at)
        comp_id = competition_id or self._competition_id
        events = scoreboard_payload.get("events")
        if not isinstance(events, list):
            return ()

        seen_ids: set[str] = set()
        matches: list[MatchDTO] = []
        for event_obj in events:
            if not isinstance(event_obj, Mapping):
                continue
            match_dto = self._map_scoreboard_event(
                event_obj,
                fetched_at=ts,
                competition_id=comp_id,
                season_filter=season_filter,
            )
            if match_dto is None or match_dto.external_id in seen_ids:
                continue
            seen_ids.add(match_dto.external_id)
            matches.append(match_dto)
        return tuple(matches)

    def _map_scoreboard_event(
        self,
        event_obj: Mapping[str, Any],
        *,
        fetched_at: datetime,
        competition_id: str,
        season_filter: int | None,
    ) -> MatchDTO | None:
        event_id = _clean_str(event_obj.get("id"))
        if not event_id:
            return None

        competitions = event_obj.get("competitions")
        comp = competitions[0] if isinstance(competitions, list) and competitions else {}
        if not isinstance(comp, Mapping):
            return None

        data_hora = parse_espn_datetime(comp.get("date") or event_obj.get("date"))
        season = _extract_event_season(event_obj, data_hora)
        if season is None:
            return None
        if season_filter is not None and season != season_filter:
            return None

        home_comp, away_comp = _extract_home_away_competitors(comp.get("competitors"))
        if home_comp is None or away_comp is None:
            return None
        home_id = _extract_team_id_from_competitor(home_comp)
        away_id = _extract_team_id_from_competitor(away_comp)
        if not home_id or not away_id or home_id == away_id:
            return None

        status = map_espn_status(comp.get("status") or event_obj.get("status"))
        placar_m = _extract_score(home_comp, status)
        placar_v = _extract_score(away_comp, status)

        mando = (
            MatchVenueMode.NEUTRO
            if comp.get("neutralSite") is True
            else MatchVenueMode.MANDANTE_NORMAL
        )
        venue_obj = comp.get("venue")
        estadio = (
            _clean_str(venue_obj.get("fullName"))
            if isinstance(venue_obj, Mapping)
            else None
        )

        rodada: int | None = None
        week_obj = event_obj.get("week")
        if isinstance(week_obj, Mapping):
            week_num = parse_espn_int(week_obj.get("number"))
            if week_num is not None and week_num >= 1:
                rodada = week_num

        return MatchDTO(
            source=ESPN_SOURCE_ID,
            external_id=event_id,
            external_competition_id=competition_id,
            season=season,
            rodada=rodada,
            data_hora=data_hora,
            home_team_external_id=home_id,
            away_team_external_id=away_id,
            placar_m=placar_m,
            placar_v=placar_v,
            status=status,
            mando=mando,
            fetched_at=fetched_at,
            home_team_name=_extract_team_name_from_competitor(home_comp),
            away_team_name=_extract_team_name_from_competitor(away_comp),
            estadio=estadio,
            observed_at=None,
        )

    def map_team_roster(
        self,
        roster_payload: Mapping[str, Any],
        fetched_at: datetime,
        *,
        team_external_id: str | None = None,
    ) -> tuple[PlayerDTO, ...]:
        """Mapeia elenco atual (`/teams/{id}/roster`) apenas para identidade estavel de atletas.

        Nota (R05): Este elenco representa o estado atual do clube na ESPN e NUNCA deve ser
        usado para reconstruir escalacoes ou participacoes de temporadas anteriores.
        """
        ts = _ensure_utc(fetched_at)
        team_obj = roster_payload.get("team")
        resolved_team_id = team_external_id
        if resolved_team_id is None and isinstance(team_obj, Mapping):
            resolved_team_id = _clean_str(team_obj.get("id"))

        athletes = roster_payload.get("athletes")
        if not isinstance(athletes, list):
            return ()

        seen: set[str] = set()
        players: list[PlayerDTO] = []
        for athlete in athletes:
            if not isinstance(athlete, Mapping):
                continue
            player_id = _clean_str(athlete.get("id"))
            nome = _clean_str(athlete.get("fullName")) or _clean_str(athlete.get("displayName"))
            if not player_id or not nome or player_id in seen:
                continue
            seen.add(player_id)

            nome_popular = _clean_str(athlete.get("displayName")) or _clean_str(athlete.get("shortName"))
            dob = parse_espn_date(athlete.get("dateOfBirth"))
            altura_cm = _convert_height_to_cm(
                athlete.get("height"),
                _clean_str(athlete.get("displayHeight")),
            )
            peso_kg = _convert_weight_to_kg(
                athlete.get("weight"),
                _clean_str(athlete.get("displayWeight")),
            )

            nacionalidade = _clean_str(athlete.get("citizenship"))
            if not nacionalidade:
                cc = athlete.get("citizenshipCountry")
                if isinstance(cc, Mapping):
                    nacionalidade = _clean_str(cc.get("abbreviation")) or _clean_str(
                        cc.get("alternateId")
                    )

            pos_obj = athlete.get("position")
            posicao = (
                _clean_str(pos_obj.get("name")) or _clean_str(pos_obj.get("displayName"))
                if isinstance(pos_obj, Mapping)
                else _clean_str(pos_obj)
            )

            jersey_val = parse_espn_int(athlete.get("jersey"))
            numero_camisa = jersey_val if jersey_val is not None and jersey_val >= 0 else None

            players.append(
                PlayerDTO(
                    source=ESPN_SOURCE_ID,
                    external_id=player_id,
                    nome=nome,
                    fetched_at=ts,
                    team_external_id=resolved_team_id,
                    nome_popular=nome_popular,
                    data_nascimento=dob,
                    altura=altura_cm,
                    peso=peso_kg,
                    nacionalidade=nacionalidade,
                    posicao=posicao,
                    numero_camisa=numero_camisa,
                )
            )
        return tuple(players)

    def enrich_match_detail_players(
        self,
        detail: MatchDetailDTO,
        roster_players: Iterable[PlayerDTO],
    ) -> MatchDetailDTO:
        """Enriquece identidade estavel de atletas JA presentes no `MatchDetailDTO`.

        Regras R05:
        - Nunca adiciona atletas do roster atual a partidas historicas.
        - Nunca altera `team_external_id` historico do atleta na partida.
        - Nunca altera `lineups`, `appearances`, `player_stats`, `events` ou `commentary`.
        """
        by_id: dict[str, PlayerDTO] = {p.external_id: p for p in roster_players}
        if not by_id or not detail.players:
            return detail

        enriched: list[PlayerDTO] = []
        for player in detail.players:
            ref = by_id.get(player.external_id)
            if ref is None:
                enriched.append(player)
                continue
            enriched.append(
                replace(
                    player,
                    nome_popular=player.nome_popular or ref.nome_popular,
                    data_nascimento=player.data_nascimento or ref.data_nascimento,
                    altura=player.altura or ref.altura,
                    peso=player.peso or ref.peso,
                    nacionalidade=player.nacionalidade or ref.nacionalidade,
                    posicao=player.posicao or ref.posicao,
                    # Preserva team_external_id e numero_camisa da partida historica
                )
            )
        return replace(detail, players=tuple(enriched))

    def map_summary(
        self,
        summary_payload: Mapping[str, Any],
        fetched_at: datetime,
        *,
        competition_id: str | None = None,
        season: int | None = None,
    ) -> MatchDetailDTO:
        """Mapeia `/summary?event={id}` para `MatchDetailDTO` com IDs externos."""
        return self.map_summary_with_diagnostics(
            summary_payload,
            fetched_at=fetched_at,
            competition_id=competition_id,
            season=season,
        ).detail

    def map_summary_with_diagnostics(
        self,
        summary_payload: Mapping[str, Any],
        fetched_at: datetime,
        *,
        competition_id: str | None = None,
        season: int | None = None,
    ) -> EspnSummaryMappingReport:
        """Mapeia `/summary` retornando DTO completo, inventario de metricas e diagnosticos."""
        ts = _ensure_utc(fetched_at)
        warnings: list[str] = []

        match_dto, hdr_comp = self._map_summary_match(
            summary_payload,
            fetched_at=ts,
            competition_id=competition_id or self._competition_id,
            season_override=season,
        )
        match_id = match_dto.external_id
        side_by_team: dict[str, MatchSide] = {
            match_dto.home_team_external_id: MatchSide.HOME,
            match_dto.away_team_external_id: MatchSide.AWAY,
        }

        # 1. Eventos da partida (keyEvents com fallback para header.details)
        events, duplicate_event_ids, sub_clocks = self._map_events(
            summary_payload,
            hdr_comp=hdr_comp,
            match_id=match_id,
            fetched_at=ts,
        )
        if duplicate_event_ids:
            warnings.append(
                f"Eventos com source_event_id duplicado preservados: {', '.join(duplicate_event_ids)}."
            )

        # 2. Estatisticas por lado (boxscore.teams)
        team_stats, observed_team_keys, has_boxscore = self._map_team_stats(
            summary_payload,
            match_id=match_id,
            side_by_team=side_by_team,
            fetched_at=ts,
        )
        if not has_boxscore:
            warnings.append("Boxscore de estatisticas por lado ausente no summary.")

        # 3. Escalacoes, participacoes (minutos/papel) e stats por jogador (rosters)
        (
            players,
            lineups,
            appearances,
            player_stats,
            observed_player_keys,
            has_rosters,
            has_formation,
            roster_warnings,
        ) = self._map_rosters_and_player_stats(
            summary_payload,
            match_dto=match_dto,
            sub_clocks=sub_clocks,
            fetched_at=ts,
        )
        warnings.extend(roster_warnings)

        # 4. Commentary bruto (sem parsear chutes - etapa 08)
        commentary = self._map_commentary(
            summary_payload,
            match_id=match_id,
            fetched_at=ts,
        )
        has_commentary = len(commentary) > 0
        commentary_lang = detect_commentary_language(commentary) if has_commentary else None
        if not has_commentary:
            warnings.append("Commentary ausente ou vazio no summary; xG bloqueado para esta partida.")

        # 5. Reconciliacao basica header vs details vs keyEvents vs boxscore
        reconciliation = self._build_reconciliation(
            match_dto=match_dto,
            hdr_comp=hdr_comp,
            events=events,
            team_stats=team_stats,
            commentary=commentary,
        )
        if reconciliation.header_vs_details_ok is False:
            warnings.append(
                f"Divergencia placar header ({reconciliation.header_goals_home}-{reconciliation.header_goals_away}) "
                f"vs header.details ({reconciliation.details_goals_home}-{reconciliation.details_goals_away})."
            )
        if reconciliation.header_vs_events_ok is False:
            warnings.append(
                f"Divergencia placar header ({reconciliation.header_goals_home}-{reconciliation.header_goals_away}) "
                f"vs eventos ({reconciliation.events_goals_home}-{reconciliation.events_goals_away})."
            )
        if (
            reconciliation.header_goals_home is not None
            and reconciliation.header_goals_away is not None
            and (reconciliation.header_goals_home + reconciliation.header_goals_away) > 0
            and reconciliation.boxscore_shots_home == 0.0
            and reconciliation.boxscore_shots_away == 0.0
        ):
            warnings.append(
                "Anomalia de boxscore: totalShots zerado para ambos os lados apesar de gols no placar."
            )

        missing_team = tuple(sorted(self._canonical_team_keys - observed_team_keys))
        missing_player = tuple(sorted(self._canonical_player_keys - observed_player_keys))

        detail = MatchDetailDTO(
            match=match_dto,
            team_stats=team_stats,
            player_stats=player_stats,
            players=players,
            lineups=lineups,
            appearances=appearances,
            events=events,
            commentary=commentary,
            odds=(),
        )
        return EspnSummaryMappingReport(
            detail=detail,
            observed_team_metrics=tuple(sorted(observed_team_keys)),
            missing_canonical_team_metrics=missing_team,
            observed_player_metrics=tuple(sorted(observed_player_keys)),
            missing_canonical_player_metrics=missing_player,
            has_boxscore=has_boxscore,
            has_rosters=has_rosters,
            has_formation=has_formation,
            has_commentary=has_commentary,
            commentary_count=len(commentary),
            commentary_language=commentary_lang,
            duplicate_event_ids=duplicate_event_ids,
            reconciliation=reconciliation,
            warnings=tuple(warnings),
        )

    def _map_summary_match(
        self,
        summary_payload: Mapping[str, Any],
        *,
        fetched_at: datetime,
        competition_id: str,
        season_override: int | None,
    ) -> tuple[MatchDTO, Mapping[str, Any]]:
        header = summary_payload.get("header")
        if not isinstance(header, Mapping):
            raise ValueError("Payload summary ESPN nao contem bloco 'header' valido.")

        competitions = header.get("competitions")
        hdr_comp = competitions[0] if isinstance(competitions, list) and competitions else None
        if not isinstance(hdr_comp, Mapping):
            raise ValueError("Payload summary ESPN nao contem 'header.competitions[0]'.")

        match_id = _clean_str(header.get("id")) or _clean_str(hdr_comp.get("id"))
        if not match_id:
            raise ValueError("Payload summary ESPN sem ID de evento.")

        data_hora = parse_espn_datetime(hdr_comp.get("date"))
        season = season_override
        if season is None:
            season = _extract_event_season(header, data_hora)
        if season is None:
            raise ValueError(f"Nao foi possivel determinar temporada no summary '{match_id}'.")

        home_comp, away_comp = _extract_home_away_competitors(hdr_comp.get("competitors"))
        if home_comp is None or away_comp is None:
            raise ValueError(f"Competidores home/away ausentes no summary '{match_id}'.")

        home_id = _extract_team_id_from_competitor(home_comp)
        away_id = _extract_team_id_from_competitor(away_comp)
        if not home_id or not away_id:
            raise ValueError(f"IDs de mandante/visitante ausentes no summary '{match_id}'.")

        status = map_espn_status(hdr_comp.get("status"))
        placar_m = _extract_score(home_comp, status)
        placar_v = _extract_score(away_comp, status)

        mando = (
            MatchVenueMode.NEUTRO
            if hdr_comp.get("neutralSite") is True
            else MatchVenueMode.MANDANTE_NORMAL
        )

        game_info = summary_payload.get("gameInfo")
        estadio: str | None = None
        if isinstance(game_info, Mapping):
            venue_obj = game_info.get("venue")
            if isinstance(venue_obj, Mapping):
                estadio = _clean_str(venue_obj.get("fullName"))

        league_obj = header.get("league")
        resolved_comp_id = competition_id
        if isinstance(league_obj, Mapping):
            slug = _clean_str(league_obj.get("slug"))
            if slug:
                resolved_comp_id = slug

        week_val = parse_espn_int(header.get("week"))
        rodada = week_val if week_val is not None and week_val >= 1 else None

        match_dto = MatchDTO(
            source=ESPN_SOURCE_ID,
            external_id=match_id,
            external_competition_id=resolved_comp_id,
            season=season,
            rodada=rodada,
            data_hora=data_hora,
            home_team_external_id=home_id,
            away_team_external_id=away_id,
            placar_m=placar_m,
            placar_v=placar_v,
            status=status,
            mando=mando,
            fetched_at=fetched_at,
            home_team_name=_extract_team_name_from_competitor(home_comp),
            away_team_name=_extract_team_name_from_competitor(away_comp),
            estadio=estadio,
            observed_at=None,
        )
        return match_dto, hdr_comp

    def _map_team_stats(
        self,
        summary_payload: Mapping[str, Any],
        *,
        match_id: str,
        side_by_team: Mapping[str, MatchSide],
        fetched_at: datetime,
    ) -> tuple[tuple[TeamStatDTO, ...], set[str], bool]:
        boxscore = summary_payload.get("boxscore")
        if not isinstance(boxscore, Mapping):
            return (), set(), False
        teams_list = boxscore.get("teams")
        if not isinstance(teams_list, list) or not teams_list:
            return (), set(), False

        dtos: list[TeamStatDTO] = []
        observed_keys: set[str] = set()
        seen_stat_pairs: set[tuple[str, str]] = set()

        for team_entry in teams_list:
            if not isinstance(team_entry, Mapping):
                continue
            team_obj = team_entry.get("team")
            team_id = _clean_str(team_obj.get("id")) if isinstance(team_obj, Mapping) else None
            if not team_id:
                continue

            side_raw = str(team_entry.get("homeAway") or "").strip().lower()
            if side_raw == "home":
                side = MatchSide.HOME
            elif side_raw == "away":
                side = MatchSide.AWAY
            elif team_id in side_by_team:
                side = side_by_team[team_id]
            else:
                continue

            stats = team_entry.get("statistics")
            if not isinstance(stats, list):
                continue
            for stat in stats:
                if not isinstance(stat, Mapping):
                    continue
                raw_name = _clean_str(stat.get("name"))
                if not raw_name:
                    continue

                spec = ESPN_TEAM_METRIC_SPECS.get(raw_name)
                raw_val = (
                    stat.get("displayValue")
                    if stat.get("displayValue") is not None
                    else stat.get("value")
                )
                if spec is not None:
                    metric_key = spec.metric_key
                    unit = spec.unit
                    definition_id = spec.definition_id
                    value = parse_espn_number(
                        raw_val,
                        is_percentage=spec.is_percentage,
                        ratio_when_le_one=spec.ratio_when_le_one,
                    )
                else:
                    snake = _camel_to_snake(raw_name)
                    if not snake:
                        continue
                    is_pct = raw_name.lower().endswith("pct") or (
                        isinstance(raw_val, str) and "%" in raw_val
                    )
                    metric_key = f"espn_{snake}"
                    unit = "percent" if is_pct else "count"
                    definition_id = f"espn_raw_{snake}"
                    value = parse_espn_number(
                        raw_val,
                        is_percentage=is_pct,
                        ratio_when_le_one=is_pct,
                    )

                if value is None:
                    continue
                pair = (team_id, metric_key)
                if pair in seen_stat_pairs:
                    continue
                seen_stat_pairs.add(pair)
                observed_keys.add(metric_key)
                dtos.append(
                    TeamStatDTO(
                        source=ESPN_SOURCE_ID,
                        external_match_id=match_id,
                        team_external_id=team_id,
                        side=side,
                        metric_key=metric_key,
                        value=value,
                        fetched_at=fetched_at,
                        unit=unit,
                        definition_id=definition_id,
                    )
                )

        return tuple(dtos), observed_keys, len(dtos) > 0

    def _map_events(
        self,
        summary_payload: Mapping[str, Any],
        *,
        hdr_comp: Mapping[str, Any],
        match_id: str,
        fetched_at: datetime,
    ) -> tuple[tuple[MatchEventDTO, ...], tuple[str, ...], dict[str, dict[str, int]]]:
        """Mapeia `keyEvents` (ou fallback `header.details`) preservando IDs e ordem.

        Tambem extrai tabela auxiliar `sub_clocks[player_id] = {"in": min, "out": min}`
        para auxiliar o calculo fiel de minutos jogados.
        """
        raw_events = summary_payload.get("keyEvents")
        using_header_fallback = False
        if not isinstance(raw_events, list) or not raw_events:
            raw_events = hdr_comp.get("details")
            using_header_fallback = True
        if not isinstance(raw_events, list):
            return (), (), {}

        events: list[MatchEventDTO] = []
        id_counts: Counter[str] = Counter()
        sub_clocks: dict[str, dict[str, int]] = {}

        for ordem, ev in enumerate(raw_events):
            if not isinstance(ev, Mapping):
                continue

            clock_obj = ev.get("clock") if isinstance(ev.get("clock"), Mapping) else {}
            minuto, acrescimo = parse_espn_clock(
                clock_obj.get("displayValue"),
                clock_obj.get("value"),
            )
            if acrescimo is None and isinstance(ev.get("addedClock"), Mapping):
                added_disp = _clean_str(ev["addedClock"].get("displayValue"))
                added_num = parse_espn_int(added_disp)
                if added_num is not None and added_num > 0:
                    acrescimo = added_num

            raw_id = _clean_str(ev.get("id"))
            if raw_id:
                source_event_id = raw_id
            else:
                prefix = "hdr_detail" if using_header_fallback else "key_event"
                clk = _clean_str(clock_obj.get("displayValue")) or "na"
                source_event_id = f"{prefix}_{match_id}_{ordem}_{clk}"

            id_counts[source_event_id] += 1

            tipo = map_espn_event_type(ev)
            team_obj = ev.get("team")
            team_id = _clean_str(team_obj.get("id")) if isinstance(team_obj, Mapping) else None

            participants = ev.get("participants")
            player_id: str | None = None
            participant_ids: list[str] = []
            if isinstance(participants, list):
                for part in participants:
                    if not isinstance(part, Mapping):
                        continue
                    ath = part.get("athlete")
                    if isinstance(ath, Mapping):
                        aid = _clean_str(ath.get("id"))
                        if aid:
                            participant_ids.append(aid)
                if participant_ids:
                    player_id = participant_ids[0]

            # Em substituicoes ESPN, participants[0] entra e participants[1] sai
            if tipo is MatchEventType.SUBSTITUTION and minuto is not None:
                if len(participant_ids) >= 1:
                    sub_clocks.setdefault(participant_ids[0], {})["in"] = minuto
                if len(participant_ids) >= 2:
                    sub_clocks.setdefault(participant_ids[1], {})["out"] = minuto
            elif tipo in {MatchEventType.RED_CARD, MatchEventType.SECOND_YELLOW} and minuto is not None:
                if player_id:
                    sub_clocks.setdefault(player_id, {})["red"] = minuto

            type_obj = ev.get("type")
            type_text = (
                _clean_str(type_obj.get("text")) if isinstance(type_obj, Mapping) else None
            )
            descricao = _clean_str(ev.get("text")) or type_text

            events.append(
                MatchEventDTO(
                    source=ESPN_SOURCE_ID,
                    external_match_id=match_id,
                    source_event_id=source_event_id,
                    ordem=ordem,
                    minuto=minuto,
                    tipo=tipo,
                    fetched_at=fetched_at,
                    player_external_id=player_id,
                    team_external_id=team_id,
                    descricao=descricao,
                    validade=ValidityStatus.VALID,
                    acrescimo=acrescimo,
                    annulled_by_source_event_id=None,
                )
            )

        duplicates = tuple(sorted(eid for eid, cnt in id_counts.items() if cnt > 1))
        return tuple(events), duplicates, sub_clocks

    def _map_rosters_and_player_stats(
        self,
        summary_payload: Mapping[str, Any],
        *,
        match_dto: MatchDTO,
        sub_clocks: Mapping[str, Mapping[str, int]],
        fetched_at: datetime,
    ) -> tuple[
        tuple[PlayerDTO, ...],
        tuple[LineupDTO, ...],
        tuple[PlayerAppearanceDTO, ...],
        tuple[PlayerStatDTO, ...],
        set[str],
        bool,
        bool,
        list[str],
    ]:
        raw_rosters = summary_payload.get("rosters")
        if not isinstance(raw_rosters, list) or not raw_rosters:
            return (), (), (), (), set(), False, False, ["Bloco 'rosters' ausente no summary."]

        players_by_id: dict[str, PlayerDTO] = {}
        lineups: list[LineupDTO] = []
        appearances: list[PlayerAppearanceDTO] = []
        player_stats: list[PlayerStatDTO] = []
        observed_player_keys: set[str] = set()
        has_any_formation = False
        roster_warnings: list[str] = []
        missing_player_stats_count = 0

        for roster_block in raw_rosters:
            if not isinstance(roster_block, Mapping):
                continue
            team_obj = roster_block.get("team")
            team_id = _clean_str(team_obj.get("id")) if isinstance(team_obj, Mapping) else None
            if not team_id:
                continue

            formation = _clean_str(roster_block.get("formation"))
            if formation:
                has_any_formation = True
            coach_obj = roster_block.get("coach") or roster_block.get("manager")
            tecnico = (
                _clean_str(coach_obj.get("displayName") or coach_obj.get("name"))
                if isinstance(coach_obj, Mapping)
                else _clean_str(coach_obj)
            )

            entries = roster_block.get("roster")
            if not isinstance(entries, list):
                entries = []

            titulares: list[str] = []
            reservas: list[str] = []
            seen_in_team: set[str] = set()
            duplicate_roster_ids: list[str] = []

            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                athlete = entry.get("athlete")
                if not isinstance(athlete, Mapping):
                    continue
                player_id = _clean_str(athlete.get("id"))
                nome = _clean_str(athlete.get("fullName")) or _clean_str(athlete.get("displayName"))
                if not player_id or not nome:
                    continue
                if player_id in seen_in_team:
                    duplicate_roster_ids.append(player_id)
                    continue
                seen_in_team.add(player_id)

                nome_popular = _clean_str(athlete.get("displayName")) or _clean_str(
                    athlete.get("shortName")
                )
                pos_obj = entry.get("position")
                posicao = (
                    _clean_str(pos_obj.get("name")) or _clean_str(pos_obj.get("displayName"))
                    if isinstance(pos_obj, Mapping)
                    else _clean_str(pos_obj)
                )
                jersey_val = parse_espn_int(entry.get("jersey"))
                numero_camisa = jersey_val if jersey_val is not None and jersey_val >= 0 else None

                if player_id not in players_by_id:
                    players_by_id[player_id] = PlayerDTO(
                        source=ESPN_SOURCE_ID,
                        external_id=player_id,
                        nome=nome,
                        fetched_at=fetched_at,
                        team_external_id=team_id,
                        nome_popular=nome_popular,
                        posicao=posicao,
                        numero_camisa=numero_camisa,
                    )

                starter_flag = entry.get("starter")
                subbed_in = entry.get("subbedIn")
                subbed_out = entry.get("subbedOut")

                if starter_flag is True:
                    titulares.append(player_id)
                elif starter_flag is False:
                    reservas.append(player_id)

                # Extrai estatisticas observadas do atleta (sem fabricar ausentes)
                raw_stats = entry.get("stats")
                explicit_minutes: int | None = None
                appearances_stat: float | None = None
                sub_ins_stat: float | None = None

                if not isinstance(raw_stats, list) or not raw_stats:
                    missing_player_stats_count += 1
                else:
                    seen_p_metrics: set[str] = set()
                    for st in raw_stats:
                        if not isinstance(st, Mapping):
                            continue
                        raw_name = _clean_str(st.get("name"))
                        if not raw_name:
                            continue
                        raw_val = (
                            st.get("value")
                            if st.get("value") is not None
                            else st.get("displayValue")
                        )
                        spec = ESPN_PLAYER_METRIC_SPECS.get(raw_name)
                        if spec is not None:
                            metric_key = spec.metric_key
                            unit = spec.unit
                            definition_id = spec.definition_id
                            val = parse_espn_number(
                                raw_val,
                                is_percentage=spec.is_percentage,
                                ratio_when_le_one=spec.ratio_when_le_one,
                            )
                        else:
                            snake = _camel_to_snake(raw_name)
                            if not snake:
                                continue
                            is_pct = raw_name.lower().endswith("pct")
                            metric_key = f"espn_{snake}"
                            unit = "percent" if is_pct else "count"
                            definition_id = f"espn_player_raw_{snake}"
                            val = parse_espn_number(
                                raw_val,
                                is_percentage=is_pct,
                                ratio_when_le_one=is_pct,
                            )

                        if val is None or metric_key in seen_p_metrics:
                            continue
                        seen_p_metrics.add(metric_key)
                        observed_player_keys.add(metric_key)

                        if metric_key == "minutes_played" and 0 <= val <= 150:
                            explicit_minutes = int(round(val))
                        elif metric_key == "appearances":
                            appearances_stat = val
                        elif metric_key == "sub_ins":
                            sub_ins_stat = val

                        player_stats.append(
                            PlayerStatDTO(
                                source=ESPN_SOURCE_ID,
                                external_match_id=match_dto.external_id,
                                player_external_id=player_id,
                                team_external_id=team_id,
                                metric_key=metric_key,
                                value=val,
                                fetched_at=fetched_at,
                                unit=unit,
                                definition_id=definition_id,
                            )
                        )

                # Papel e minutos de participacao (PlayerAppearanceDTO)
                papel = self._resolve_player_role(
                    starter=starter_flag,
                    subbed_in=subbed_in,
                    appearances_stat=appearances_stat,
                    sub_ins_stat=sub_ins_stat,
                )
                minutos = self._resolve_player_minutes(
                    entry=entry,
                    player_id=player_id,
                    papel=papel,
                    match_status=match_dto.status,
                    explicit_minutes=explicit_minutes,
                    sub_clocks=sub_clocks,
                )
                if minutos is not None:
                    observed_player_keys.add("minutes_played")

                appearances.append(
                    PlayerAppearanceDTO(
                        source=ESPN_SOURCE_ID,
                        external_match_id=match_dto.external_id,
                        player_external_id=player_id,
                        team_external_id=team_id,
                        fetched_at=fetched_at,
                        minutos=minutos,
                        papel=papel,
                        observed_at=None,
                    )
                )

            if duplicate_roster_ids:
                roster_warnings.append(
                    f"Time {team_id}: {len(duplicate_roster_ids)} entrada(s) duplicada(s) no roster ignorada(s) "
                    f"(IDs: {', '.join(sorted(set(duplicate_roster_ids)))})."
                )

            lineups.append(
                LineupDTO(
                    source=ESPN_SOURCE_ID,
                    external_match_id=match_dto.external_id,
                    team_external_id=team_id,
                    fetched_at=fetched_at,
                    formacao=formation,
                    tecnico=tecnico,
                    titulares_external_ids=tuple(titulares),
                    reservas_external_ids=tuple(reservas),
                    observed_at=None,
                )
            )

        if not has_any_formation:
            roster_warnings.append("Formacao tatica ausente nos blocos de roster.")
        if missing_player_stats_count > 0:
            roster_warnings.append(
                f"{missing_player_stats_count} atleta(s) no roster sem bloco 'stats' (ausencia preservada)."
            )

        return (
            tuple(players_by_id.values()),
            tuple(lineups),
            tuple(appearances),
            tuple(player_stats),
            observed_player_keys,
            len(lineups) > 0,
            has_any_formation,
            roster_warnings,
        )

    @staticmethod
    def _resolve_player_role(
        *,
        starter: Any,
        subbed_in: Any,
        appearances_stat: float | None,
        sub_ins_stat: float | None,
    ) -> PlayerRole | None:
        if starter is True:
            return PlayerRole.STARTER
        if subbed_in is True or (sub_ins_stat is not None and sub_ins_stat >= 1.0):
            return PlayerRole.SUBSTITUTE
        if starter is False:
            if appearances_stat is not None and appearances_stat >= 1.0:
                return PlayerRole.SUBSTITUTE
            if subbed_in is False or (appearances_stat is not None and appearances_stat == 0.0):
                return PlayerRole.BENCH_UNUSED
        return None

    @staticmethod
    def _resolve_player_minutes(
        *,
        entry: Mapping[str, Any],
        player_id: str,
        papel: PlayerRole | None,
        match_status: MatchStatus,
        explicit_minutes: int | None,
        sub_clocks: Mapping[str, Mapping[str, int]],
    ) -> int | None:
        if explicit_minutes is not None:
            return explicit_minutes
        if match_status is not MatchStatus.FINALIZADO:
            return None
        if papel is None:
            return None
        if papel is PlayerRole.BENCH_UNUSED:
            return 0

        subbed_in = entry.get("subbedIn") is True
        subbed_out = entry.get("subbedOut") is True

        # Extrai relogios dos plays do proprio atleta como fonte primaria/complementar
        play_sub_minutes: list[int] = []
        play_red_minutes: list[int] = []
        plays = entry.get("plays")
        if isinstance(plays, list):
            for play in plays:
                if not isinstance(play, Mapping):
                    continue
                clk = play.get("clock") if isinstance(play.get("clock"), Mapping) else {}
                minute, _ = parse_espn_clock(clk.get("displayValue"), clk.get("value"))
                if minute is None:
                    continue
                if play.get("substitution") is True:
                    play_sub_minutes.append(minute)
                if play.get("redCard") is True:
                    play_red_minutes.append(minute)

        event_clocks = sub_clocks.get(player_id, {})
        red_minute = event_clocks.get("red")
        if red_minute is None and play_red_minutes:
            red_minute = min(play_red_minutes)

        reg_end = 90
        if papel is PlayerRole.STARTER:
            if subbed_out:
                out_min = event_clocks.get("out")
                if out_min is None and play_sub_minutes:
                    out_min = play_sub_minutes[-1]
                if out_min is None:
                    return None
                end_min = min(out_min, red_minute) if red_minute is not None else out_min
                return max(0, min(150, end_min))
            if red_minute is not None:
                return max(0, min(150, red_minute))
            return reg_end

        if papel is PlayerRole.SUBSTITUTE:
            in_min = event_clocks.get("in")
            if in_min is None and play_sub_minutes:
                in_min = play_sub_minutes[0]
            if in_min is None:
                return None

            if subbed_out:
                out_min = event_clocks.get("out")
                if out_min is None and len(play_sub_minutes) >= 2:
                    out_min = play_sub_minutes[-1]
                if out_min is None:
                    return None
                end_min = min(out_min, red_minute) if red_minute is not None else out_min
                return max(1, min(150, end_min - in_min)) if end_min >= in_min else None

            end_min = min(reg_end, red_minute) if red_minute is not None else reg_end
            if in_min >= end_min:
                return 1
            return max(1, min(150, end_min - in_min))

        return None

    def _map_commentary(
        self,
        summary_payload: Mapping[str, Any],
        *,
        match_id: str,
        fetched_at: datetime,
    ) -> tuple[CommentaryEntryDTO, ...]:
        """Expoe commentary bruto sem parsear chutes (consumo futuro pela etapa 08)."""
        raw_comm = summary_payload.get("commentary")
        if not isinstance(raw_comm, list):
            return ()

        entries: list[CommentaryEntryDTO] = []
        for idx, item in enumerate(raw_comm):
            if not isinstance(item, Mapping):
                continue
            text = _clean_str(item.get("text"))
            if not text:
                continue

            seq = parse_espn_int(item.get("sequence"))
            ordem = seq if seq is not None and seq >= 0 else idx

            time_obj = item.get("time") if isinstance(item.get("time"), Mapping) else {}
            minuto, acrescimo = parse_espn_clock(
                time_obj.get("displayValue"),
                time_obj.get("value"),
            )

            play = item.get("play") if isinstance(item.get("play"), Mapping) else {}
            play_id = _clean_str(play.get("id"))
            source_event_id = play_id or f"comm_{match_id}_{ordem}_{idx}"

            play_type_obj = play.get("type") if isinstance(play.get("type"), Mapping) else {}
            play_type = _clean_str(play_type_obj.get("type")) or _clean_str(
                play_type_obj.get("text")
            )

            team_obj = play.get("team") if isinstance(play.get("team"), Mapping) else {}
            team_id = _clean_str(team_obj.get("id"))

            player_id: str | None = None
            participants = play.get("participants")
            if isinstance(participants, list) and participants:
                first_part = participants[0]
                if isinstance(first_part, Mapping):
                    ath = first_part.get("athlete")
                    if isinstance(ath, Mapping):
                        player_id = _clean_str(ath.get("id"))

            entries.append(
                CommentaryEntryDTO(
                    source=ESPN_SOURCE_ID,
                    external_match_id=match_id,
                    source_event_id=source_event_id,
                    ordem=ordem,
                    minuto=minuto,
                    text=text,
                    fetched_at=fetched_at,
                    acrescimo=acrescimo,
                    team_external_id=team_id,
                    player_external_id=player_id,
                    play_type=play_type,
                )
            )
        return tuple(entries)

    @staticmethod
    def _build_reconciliation(
        *,
        match_dto: MatchDTO,
        hdr_comp: Mapping[str, Any],
        events: tuple[MatchEventDTO, ...],
        team_stats: tuple[TeamStatDTO, ...],
        commentary: tuple[CommentaryEntryDTO, ...],
    ) -> EspnReconciliationSummary:
        home_id = match_dto.home_team_external_id
        away_id = match_dto.away_team_external_id

        details_home = 0
        details_away = 0
        raw_details = hdr_comp.get("details")
        if isinstance(raw_details, list):
            for det in raw_details:
                if not isinstance(det, Mapping) or det.get("scoringPlay") is not True:
                    continue
                team_obj = det.get("team")
                tid = _clean_str(team_obj.get("id")) if isinstance(team_obj, Mapping) else None
                if tid == home_id:
                    details_home += 1
                elif tid == away_id:
                    details_away += 1

        events_home = 0
        events_away = 0
        goal_types = {MatchEventType.GOAL, MatchEventType.PENALTY_GOAL, MatchEventType.OWN_GOAL}
        for ev in events:
            if ev.tipo not in goal_types or ev.validade is not ValidityStatus.VALID:
                continue
            if ev.team_external_id == home_id:
                events_home += 1
            elif ev.team_external_id == away_id:
                events_away += 1

        hdr_home = match_dto.placar_m
        hdr_away = match_dto.placar_v
        has_score = hdr_home is not None and hdr_away is not None
        header_vs_details_ok = (
            (hdr_home == details_home and hdr_away == details_away) if has_score else None
        )
        header_vs_events_ok = (
            (hdr_home == events_home and hdr_away == events_away) if has_score else None
        )

        shots_home: float | None = None
        shots_away: float | None = None
        for stat in team_stats:
            if stat.metric_key == "shots_total":
                if stat.side is MatchSide.HOME:
                    shots_home = stat.value
                elif stat.side is MatchSide.AWAY:
                    shots_away = stat.value

        shot_like = sum(
            1
            for entry in commentary
            if any(
                token in entry.text.lower()
                for token in ("attempt ", "goal!", "own goal", "hits the ", "penalty saved", "penalty missed")
            )
        )

        return EspnReconciliationSummary(
            header_goals_home=hdr_home,
            header_goals_away=hdr_away,
            details_goals_home=details_home,
            details_goals_away=details_away,
            events_goals_home=events_home,
            events_goals_away=events_away,
            header_vs_details_ok=header_vs_details_ok,
            header_vs_events_ok=header_vs_events_ok,
            boxscore_shots_home=shots_home,
            boxscore_shots_away=shots_away,
            commentary_shot_like_count=shot_like,
            boxscore_source=_clean_str(hdr_comp.get("boxscoreSource")),
            play_by_play_source=_clean_str(hdr_comp.get("playByPlaySource")),
        )


__all__ = [
    "ESPN_DEFAULT_COMPETITION_ID",
    "ESPN_PLAYER_METRIC_KEYS",
    "ESPN_PLAYER_METRIC_SPECS",
    "ESPN_SOURCE_ID",
    "ESPN_TEAM_METRIC_KEYS",
    "ESPN_TEAM_METRIC_SPECS",
    "EspnMapper",
    "EspnMetricSpec",
    "EspnReconciliationSummary",
    "EspnSummaryMappingReport",
    "detect_commentary_language",
    "map_espn_event_type",
    "map_espn_status",
    "parse_espn_clock",
    "parse_espn_date",
    "parse_espn_datetime",
    "parse_espn_int",
    "parse_espn_number",
]
