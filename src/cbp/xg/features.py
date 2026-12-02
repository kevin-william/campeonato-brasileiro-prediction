"""Extracao estritamente pre-desfecho de features por chute para o modelo xG (R09).

Garantias anti-vazamento:
- Nenhuma feature pode usar `result`, texto de desfecho (`Goal!`, `saved`), placar
  final (`placar_m`, `placar_v`), decisao VAR pos-chute ou flags derivadas do
  desfecho (`is_big_chance`).
- `score_state` e calculado estritamente a partir de eventos validos ANTERIORES
  na `ordem` real do commentary dentro da mesma partida (incluindo eventos no
  mesmo minuto com `ordem` menor).
- Descritores textuais opcionais como `assisted` passam por auditoria de presenca
  condicionada ao rotulo exclusivamente no conjunto de treino; se houver assimetria
  entre gols e nao-gols, o campo e descartado e registrado no relatorio de auditoria.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cbp.domain import BodyKind, Shot, ShotResult, ShotZone, ValidityStatus


class ShotFeatureLeakageError(ValueError):
    """Erro levantado quando colunas proibidas pos-desfecho aparecem na matriz de features."""


FORBIDDEN_OUTCOME_COLUMNS: frozenset[str] = frozenset(
    {
        "result",
        "is_goal",
        "goal",
        "xg_shot",
        "var_overturned",
        "annulled_by_event_id",
        "validade",
        "is_big_chance",
        "big_chance",
        "placar_m",
        "placar_v",
        "final_score",
        "final_score_diff",
        "raw_text",
        "commentary_text",
        "outcome",
    }
)

ZONE_ORDER: tuple[ShotZone, ...] = (
    ShotZone.VERY_CLOSE,
    ShotZone.SIX_YARD_BOX,
    ShotZone.CENTRE_OF_BOX,
    ShotZone.SIDE_OF_BOX,
    ShotZone.PENALTY_AREA,
    ShotZone.TOP_OF_BOX,
    ShotZone.OUTSIDE_BOX,
    ShotZone.UNKNOWN,
)

BODY_KIND_ORDER: tuple[BodyKind, ...] = (
    BodyKind.RIGHT_FOOT,
    BodyKind.LEFT_FOOT,
    BodyKind.HEADER,
    BodyKind.FREE_KICK,
    BodyKind.PENALTY,
    BodyKind.VOLLEY,
    BodyKind.OTHER,
    BodyKind.UNKNOWN,
)

DISTANCE_BUCKETS: tuple[str, ...] = (
    "very_close",
    "box_central",
    "box_wide",
    "edge_of_box",
    "outside_box",
    "unknown",
)

_DISTANCE_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:yards?|yds?|m|metros?|meters?)\b", re.IGNORECASE)


def is_valid_offensive_shot(
    shot: Shot,
    *,
    quarantined_match_ids: frozenset[str] | set[str] = frozenset(),
) -> bool:
    """Retorna True se o chute e ofensivo valido e elegivel para treino/predicao de xG.

    Exclui:
    - partidas em quarentena do parser;
    - chutes invalidados (`validade != VALID`) ou anulados por VAR (`var_overturned=True`);
    - gols contra (`ShotResult.OWN_GOAL`).
    """
    if shot.match_id in quarantined_match_ids:
        return False
    if shot.validade is not ValidityStatus.VALID:
        return False
    if shot.var_overturned:
        return False
    if shot.result is ShotResult.OWN_GOAL:
        return False
    return True


def filter_valid_offensive_shots(
    shots: Iterable[Shot],
    *,
    quarantined_match_ids: frozenset[str] | set[str] = frozenset(),
) -> list[Shot]:
    """Filtra apenas chutes ofensivos validos fora de partidas em quarentena."""
    return [
        shot
        for shot in shots
        if is_valid_offensive_shot(shot, quarantined_match_ids=quarantined_match_ids)
    ]


def extract_shot_target(shot: Shot) -> int:
    """Extrai alvo binario (1=gol ofensivo valido, 0=nao-gol) exigindo chute elegivel."""
    if not is_valid_offensive_shot(shot):
        raise ValueError(
            f"Chute '{shot.shot_id}' nao e elegivel para alvo de xG "
            f"(result={shot.result.value}, validade={shot.validade.value}, "
            f"var_overturned={shot.var_overturned})."
        )
    return 1 if shot.result is ShotResult.GOAL else 0


def derive_distance_bucket(
    zone: ShotZone,
    distance_hint: str | None = None,
    *,
    is_penalty: bool = False,
) -> str:
    """Mapeia zona e dica de distancia pre-desfecho em bucket discreto canonico."""
    if is_penalty:
        return "box_central"

    if zone in (ShotZone.VERY_CLOSE, ShotZone.SIX_YARD_BOX):
        return "very_close"
    if zone in (ShotZone.CENTRE_OF_BOX, ShotZone.PENALTY_AREA):
        return "box_central"
    if zone is ShotZone.SIDE_OF_BOX:
        return "box_wide"
    if zone is ShotZone.TOP_OF_BOX:
        return "edge_of_box"
    if zone is ShotZone.OUTSIDE_BOX:
        return "outside_box"

    # Fallback usando distance_hint apenas quando zone == UNKNOWN
    if distance_hint:
        match = _DISTANCE_NUM_RE.search(distance_hint)
        if match:
            dist_val = float(match.group(1))
            if dist_val <= 10.0:
                return "very_close"
            if dist_val <= 18.0:
                return "box_central"
            if dist_val <= 25.0:
                return "edge_of_box"
            return "outside_box"
    return "unknown"


def compute_prior_score_states(
    match_shots: Sequence[Shot],
    *,
    match_teams: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, int]:
    """Calcula `score_state` estritamente ANTERIOR a cada chute usando a `ordem` real.

    Para cada partida, os chutes sao ordenados por `(ordem, shot_id)` (nunca apenas
    por minuto). O placar acumulado considera somente gols validos anteriores
    (`validade == VALID` e `not var_overturned`):
    - `ShotResult.GOAL`: credita +1 ao `shot.team_id`.
    - `ShotResult.OWN_GOAL`: credita +1 ao adversario de `shot.team_id` na partida.

    O placar final da partida (`placar_m`, `placar_v`) NUNCA e consultado.
    """
    by_match: dict[str, list[Shot]] = defaultdict(list)
    for shot in match_shots:
        by_match[shot.match_id].append(shot)

    score_states: dict[str, int] = {}
    for match_id, shots_in_match in by_match.items():
        ordered = sorted(shots_in_match, key=lambda s: (s.ordem, s.shot_id))
        # Descobre os dois times da partida via match_teams ou observados nos chutes
        known_teams: tuple[str, str] | None = None
        if match_teams is not None and match_id in match_teams:
            known_teams = match_teams[match_id]
        else:
            distinct_teams = sorted({s.team_id for s in ordered})
            if len(distinct_teams) == 2:
                known_teams = (distinct_teams[0], distinct_teams[1])

        goals_by_team: dict[str, int] = defaultdict(int)

        for shot in ordered:
            team_goals = goals_by_team[shot.team_id]
            if known_teams is not None:
                if shot.team_id == known_teams[0]:
                    opp_id = known_teams[1]
                elif shot.team_id == known_teams[1]:
                    opp_id = known_teams[0]
                else:
                    opp_id = None
                opp_goals = goals_by_team[opp_id] if opp_id is not None else sum(
                    g for tid, g in goals_by_team.items() if tid != shot.team_id
                )
            else:
                opp_goals = sum(g for tid, g in goals_by_team.items() if tid != shot.team_id)

            # Registra score_state estritamente ANTES do chute atual
            score_states[shot.shot_id] = int(team_goals - opp_goals)

            # Atualiza placar corrente somente para gols validos nao anulados
            if shot.validade is ValidityStatus.VALID and not shot.var_overturned:
                if shot.result is ShotResult.GOAL:
                    goals_by_team[shot.team_id] += 1
                elif shot.result is ShotResult.OWN_GOAL and known_teams is not None:
                    if shot.team_id == known_teams[0]:
                        goals_by_team[known_teams[1]] += 1
                    elif shot.team_id == known_teams[1]:
                        goals_by_team[known_teams[0]] += 1

    return score_states


@dataclass(frozen=True, slots=True)
class ShotFeatureAuditReport:
    """Relatorio de auditoria de presenca condicionada ao rotulo para descritores opcionais."""

    n_shots_audited: int
    n_goals: int
    n_non_goals: int
    assisted_goal_non_null_rate: float
    assisted_non_goal_non_null_rate: float
    assisted_goal_true_rate: float
    assisted_non_goal_true_rate: float
    assisted_presence_gap: float
    assisted_allowed: bool
    dropped_features: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "n_shots_audited": self.n_shots_audited,
            "n_goals": self.n_goals,
            "n_non_goals": self.n_non_goals,
            "assisted_goal_non_null_rate": self.assisted_goal_non_null_rate,
            "assisted_non_goal_non_null_rate": self.assisted_non_goal_non_null_rate,
            "assisted_goal_true_rate": self.assisted_goal_true_rate,
            "assisted_non_goal_true_rate": self.assisted_non_goal_true_rate,
            "assisted_presence_gap": self.assisted_presence_gap,
            "assisted_allowed": self.assisted_allowed,
            "dropped_features": list(self.dropped_features),
            "reason": self.reason,
        }


def audit_optional_shot_descriptors(
    train_shots: Sequence[Shot],
    *,
    max_presence_gap: float = 0.25,
    min_group_size: int = 3,
    quarantined_match_ids: frozenset[str] | set[str] = frozenset(),
) -> ShotFeatureAuditReport:
    """Audita `assisted` no conjunto de treino contra vazamento por presenca condicionada ao rotulo.

    Se `assisted` so aparece preenchido em gols (ou so em nao-gols), ou se a diferenca
    de taxa de preenchimento entre gols e nao-gols excede `max_presence_gap`, o campo
    e marcado como descartado (`assisted_allowed=False`) para evitar vazamento textual.
    """
    valid = filter_valid_offensive_shots(
        train_shots, quarantined_match_ids=quarantined_match_ids
    )
    goals = [s for s in valid if s.result is ShotResult.GOAL]
    non_goals = [s for s in valid if s.result is not ShotResult.GOAL]

    n_goals = len(goals)
    n_non_goals = len(non_goals)
    n_total = len(valid)

    if n_goals < min_group_size or n_non_goals < min_group_size:
        return ShotFeatureAuditReport(
            n_shots_audited=n_total,
            n_goals=n_goals,
            n_non_goals=n_non_goals,
            assisted_goal_non_null_rate=0.0,
            assisted_non_goal_non_null_rate=0.0,
            assisted_goal_true_rate=0.0,
            assisted_non_goal_true_rate=0.0,
            assisted_presence_gap=0.0,
            assisted_allowed=False,
            dropped_features=("assisted",),
            reason=(
                f"Amostra insuficiente para auditar 'assisted' "
                f"(gols={n_goals}, nao_gols={n_non_goals}, min={min_group_size}); descartado por seguranca."
            ),
        )

    goal_non_null = sum(1 for s in goals if s.assisted is not None) / n_goals
    non_goal_non_null = sum(1 for s in non_goals if s.assisted is not None) / n_non_goals
    goal_true = sum(1 for s in goals if s.assisted is True) / n_goals
    non_goal_true = sum(1 for s in non_goals if s.assisted is True) / n_non_goals
    gap = abs(goal_non_null - non_goal_non_null)

    if goal_non_null == 0.0 and non_goal_non_null == 0.0:
        return ShotFeatureAuditReport(
            n_shots_audited=n_total,
            n_goals=n_goals,
            n_non_goals=n_non_goals,
            assisted_goal_non_null_rate=goal_non_null,
            assisted_non_goal_non_null_rate=non_goal_non_null,
            assisted_goal_true_rate=goal_true,
            assisted_non_goal_true_rate=non_goal_true,
            assisted_presence_gap=gap,
            assisted_allowed=False,
            dropped_features=("assisted",),
            reason="Campo 'assisted' ausente (100% nulo) no treino; descartado.",
        )

    one_sided_presence = (goal_non_null > 0.0 and non_goal_non_null == 0.0) or (
        non_goal_non_null > 0.0 and goal_non_null == 0.0
    )
    if one_sided_presence or gap > max_presence_gap:
        return ShotFeatureAuditReport(
            n_shots_audited=n_total,
            n_goals=n_goals,
            n_non_goals=n_non_goals,
            assisted_goal_non_null_rate=goal_non_null,
            assisted_non_goal_non_null_rate=non_goal_non_null,
            assisted_goal_true_rate=goal_true,
            assisted_non_goal_true_rate=non_goal_true,
            assisted_presence_gap=gap,
            assisted_allowed=False,
            dropped_features=("assisted",),
            reason=(
                f"Presenca de 'assisted' condicionada ao rotulo detectada "
                f"(gap={gap:.3f} > {max_presence_gap:.3f}, "
                f"gols={goal_non_null:.3f}, nao_gols={non_goal_non_null:.3f}); descartado."
            ),
        )

    return ShotFeatureAuditReport(
        n_shots_audited=n_total,
        n_goals=n_goals,
        n_non_goals=n_non_goals,
        assisted_goal_non_null_rate=goal_non_null,
        assisted_non_goal_non_null_rate=non_goal_non_null,
        assisted_goal_true_rate=goal_true,
        assisted_non_goal_true_rate=non_goal_true,
        assisted_presence_gap=gap,
        assisted_allowed=True,
        dropped_features=(),
        reason=(
            f"Campo 'assisted' aprovado na auditoria de treino "
            f"(gap={gap:.3f} <= {max_presence_gap:.3f})."
        ),
    )


def validate_no_forbidden_columns(columns: Iterable[str]) -> None:
    """Valida que nenhuma coluna proibida pos-desfecho existe no conjunto de features."""
    found = sorted(col for col in columns if col.strip().lower() in FORBIDDEN_OUTCOME_COLUMNS)
    if found:
        raise ShotFeatureLeakageError(
            f"Colunas pos-desfecho proibidas detectadas na matriz de features xG: {found}."
        )


def feature_column_names(*, include_assisted: bool = False) -> tuple[str, ...]:
    """Retorna a ordem canonica deterministica das colunas de features de chutes."""
    cols: list[str] = []
    for zone in ZONE_ORDER:
        cols.append(f"zone_{zone.value}")
    for body in BODY_KIND_ORDER:
        cols.append(f"body_{body.value}")
    for bucket in DISTANCE_BUCKETS:
        cols.append(f"dist_{bucket}")
    cols.extend(
        [
            "is_first_half",
            "minuto_missing",
            "score_state",
            "is_penalty",
            "is_header",
        ]
    )
    if include_assisted:
        cols.extend(["assisted_true", "assisted_missing"])
    validate_no_forbidden_columns(cols)
    return tuple(cols)


def build_shot_features(
    shots: Sequence[Shot],
    *,
    context_shots: Sequence[Shot] | None = None,
    match_teams: Mapping[str, tuple[str, str]] | None = None,
    include_assisted: bool = False,
    audit_report: ShotFeatureAuditReport | None = None,
) -> pd.DataFrame:
    """Constroi matriz de features estritamente pre-desfecho indexada por `shot_id`.

    Parametros:
    - `shots`: chutes-alvo para extracao de features (tipicamente chutes ofensivos validos).
    - `context_shots`: opcionalmente todos os chutes da(s) partida(s), incluindo gols contra
      e gols anulados por VAR, para reconstrucao exata do `score_state` anterior em `ordem`.
      Se omitido, usa `shots`.
    - `match_teams`: mapa opcional `{match_id: (mandante_id, visitante_id)}` para atribuir
      corretamente gols contra ao adversario no calculo de `score_state`.
    - `include_assisted`: inclui `assisted_true` / `assisted_missing` somente se True E
      (quando `audit_report` fornecido) `audit_report.assisted_allowed` for True.
    """
    use_assisted = bool(include_assisted)
    if audit_report is not None and not audit_report.assisted_allowed:
        use_assisted = False

    columns = feature_column_names(include_assisted=use_assisted)
    if not shots:
        return pd.DataFrame(columns=list(columns), index=pd.Index([], name="shot_id"), dtype=np.float64)

    all_context = context_shots if context_shots is not None else shots
    prior_score_states = compute_prior_score_states(all_context, match_teams=match_teams)

    rows: list[dict[str, float]] = []
    index: list[str] = []

    for shot in shots:
        is_pen = bool(shot.is_penalty or shot.body_kind is BodyKind.PENALTY)
        is_hdr = bool(shot.body_kind is BodyKind.HEADER)
        dist_bucket = derive_distance_bucket(
            shot.zone, shot.distance_hint, is_penalty=is_pen
        )
        is_first_half = 1.0 if (shot.minuto is not None and shot.minuto <= 45) else 0.0
        minuto_missing = 1.0 if shot.minuto is None else 0.0
        score_state = float(prior_score_states.get(shot.shot_id, 0))

        row: dict[str, float] = {}
        for zone in ZONE_ORDER:
            row[f"zone_{zone.value}"] = 1.0 if shot.zone is zone else 0.0
        for body in BODY_KIND_ORDER:
            row[f"body_{body.value}"] = 1.0 if shot.body_kind is body else 0.0
        for bucket in DISTANCE_BUCKETS:
            row[f"dist_{bucket}"] = 1.0 if dist_bucket == bucket else 0.0

        row["is_first_half"] = is_first_half
        row["minuto_missing"] = minuto_missing
        row["score_state"] = score_state
        row["is_penalty"] = 1.0 if is_pen else 0.0
        row["is_header"] = 1.0 if is_hdr else 0.0

        if use_assisted:
            row["assisted_true"] = 1.0 if shot.assisted is True else 0.0
            row["assisted_missing"] = 1.0 if shot.assisted is None else 0.0

        rows.append(row)
        index.append(shot.shot_id)

    df = pd.DataFrame(rows, index=pd.Index(index, name="shot_id"), columns=list(columns), dtype=np.float64)
    validate_no_forbidden_columns(df.columns)
    return df


__all__ = [
    "BODY_KIND_ORDER",
    "DISTANCE_BUCKETS",
    "FORBIDDEN_OUTCOME_COLUMNS",
    "ShotFeatureAuditReport",
    "ShotFeatureLeakageError",
    "ZONE_ORDER",
    "audit_optional_shot_descriptors",
    "build_shot_features",
    "compute_prior_score_states",
    "derive_distance_bucket",
    "extract_shot_target",
    "feature_column_names",
    "filter_valid_offensive_shots",
    "is_valid_offensive_shot",
    "validate_no_forbidden_columns",
]
