"""Testes offline de extracao de features de chutes e anti-vazamento (R09)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from cbp.domain import BodyKind, Shot, ShotResult, ShotZone, ValidityStatus
from cbp.xg.features import (
    ShotFeatureLeakageError,
    audit_optional_shot_descriptors,
    build_shot_features,
    compute_prior_score_states,
    derive_distance_bucket,
    extract_shot_target,
    filter_valid_offensive_shots,
    validate_no_forbidden_columns,
)

UTC = timezone.utc
T0 = datetime(2024, 5, 1, 20, 0, tzinfo=UTC)


def _make_shot(
    shot_id: str,
    *,
    match_id: str = "m1",
    ordem: int = 1,
    team_id: str = "team_h",
    minuto: int | None = 30,
    result: ShotResult = ShotResult.MISSED,
    zone: ShotZone = ShotZone.CENTRE_OF_BOX,
    body_kind: BodyKind = BodyKind.RIGHT_FOOT,
    assisted: bool | None = None,
    is_penalty: bool = False,
    var_overturned: bool = False,
    validade: ValidityStatus = ValidityStatus.VALID,
    xg_shot: float | None = None,
    distance_hint: str | None = None,
) -> Shot:
    return Shot(
        shot_id=shot_id,
        match_id=match_id,
        source="espn",
        source_event_id=f"ev_{shot_id}",
        ordem=ordem,
        fetched_at=T0,
        team_id=team_id,
        player_id="p1",
        minuto=minuto,
        result=result,
        zone=zone,
        body_kind=body_kind,
        assisted=assisted,
        is_penalty=is_penalty,
        var_overturned=var_overturned,
        xg_shot=xg_shot,
        validade=validade,
        distance_hint=distance_hint,
    )


def test_mutating_result_and_xg_shot_does_not_change_shot_features() -> None:
    """Alterar `result` (MISSED -> GOAL) ou `xg_shot` nao altera nenhuma feature do chute."""
    prior_goal = _make_shot("s1", ordem=1, team_id="team_h", minuto=10, result=ShotResult.GOAL)
    shot_missed = _make_shot(
        "s2",
        ordem=2,
        team_id="team_a",
        minuto=35,
        result=ShotResult.MISSED,
        zone=ShotZone.CENTRE_OF_BOX,
        body_kind=BodyKind.HEADER,
        xg_shot=0.05,
    )
    shot_goal = _make_shot(
        "s2",
        ordem=2,
        team_id="team_a",
        minuto=35,
        result=ShotResult.GOAL,
        zone=ShotZone.CENTRE_OF_BOX,
        body_kind=BodyKind.HEADER,
        xg_shot=0.95,
    )

    df_missed = build_shot_features(
        [shot_missed],
        context_shots=[prior_goal, shot_missed],
        match_teams={"m1": ("team_h", "team_a")},
    )
    df_goal = build_shot_features(
        [shot_goal],
        context_shots=[prior_goal, shot_goal],
        match_teams={"m1": ("team_h", "team_a")},
    )

    assert df_missed.equals(df_goal)
    assert df_missed.loc["s2", "score_state"] == -1.0
    assert df_missed.loc["s2", "is_header"] == 1.0
    assert df_missed.loc["s2", "is_first_half"] == 1.0


def test_score_state_respects_real_ordem_including_same_minute() -> None:
    """Dois eventos no mesmo minuto respeitam estritamente `ordem` real (sem olhar futuro)."""
    # Ambos no minuto 45: ordem 10 e gol do mandante, ordem 11 e chute do visitante
    # Ordem 12 e gol anulado por VAR (nao pode alterar placar de ordem 13)
    # Ordem 13 e gol contra do mandante (credita +1 ao visitante antes de ordem 14)
    shots = [
        _make_shot("s10", ordem=10, team_id="team_h", minuto=45, result=ShotResult.GOAL),
        _make_shot("s11", ordem=11, team_id="team_a", minuto=45, result=ShotResult.SAVED),
        _make_shot(
            "s12",
            ordem=12,
            team_id="team_h",
            minuto=50,
            result=ShotResult.GOAL,
            var_overturned=True,
            validade=ValidityStatus.ANNULLED,
        ),
        _make_shot("s13", ordem=13, team_id="team_h", minuto=55, result=ShotResult.OWN_GOAL),
        _make_shot("s14", ordem=14, team_id="team_h", minuto=60, result=ShotResult.MISSED),
    ]
    # Passa fora de ordem para garantir que a funcao ordena por `ordem`
    states = compute_prior_score_states(
        list(reversed(shots)), match_teams={"m1": ("team_h", "team_a")}
    )

    assert states["s10"] == 0  # antes do gol no min 45
    assert states["s11"] == -1  # mesmo minuto 45, ordem 11 ja ve 1x0 contra team_a
    assert states["s12"] == 1  # team_h vence 1x0
    assert states["s13"] == 1  # gol VAR de s12 foi anulado, placar segue 1x0
    assert states["s14"] == 0  # gol contra de s13 empatou 1x1 antes de s14


def test_filter_valid_offensive_shots_and_target_exclude_ineligible() -> None:
    """Exclui gol contra, chute anulado por VAR, chute invalido e partida em quarentena."""
    s_ok_goal = _make_shot("s1", match_id="m1", ordem=1, result=ShotResult.GOAL)
    s_ok_miss = _make_shot("s2", match_id="m1", ordem=2, result=ShotResult.SAVED)
    s_og = _make_shot("s3", match_id="m1", ordem=3, result=ShotResult.OWN_GOAL)
    s_var = _make_shot(
        "s4",
        match_id="m1",
        ordem=4,
        result=ShotResult.GOAL,
        var_overturned=True,
        validade=ValidityStatus.ANNULLED,
    )
    s_quar = _make_shot("s5", match_id="m_quar", ordem=1, result=ShotResult.GOAL)

    valid = filter_valid_offensive_shots(
        [s_ok_goal, s_ok_miss, s_og, s_var, s_quar],
        quarantined_match_ids={"m_quar"},
    )
    assert [s.shot_id for s in valid] == ["s1", "s2"]
    assert extract_shot_target(s_ok_goal) == 1
    assert extract_shot_target(s_ok_miss) == 0

    with pytest.raises(ValueError):
        extract_shot_target(s_og)
    with pytest.raises(ValueError):
        extract_shot_target(s_var)


def test_forbidden_columns_are_rejected() -> None:
    """Colunas pos-desfecho proibidas levantam ShotFeatureLeakageError."""
    for bad_col in ("result", "is_big_chance", "var_overturned", "placar_m", "raw_text", "xg_shot"):
        with pytest.raises(ShotFeatureLeakageError):
            validate_no_forbidden_columns(["is_first_half", bad_col])


def test_assisted_audit_drops_label_conditioned_descriptor() -> None:
    """Se `assisted` so existe preenchido em gols, auditoria descarta o campo."""
    leaky_shots = [
        *[_make_shot(f"g{i}", ordem=i, result=ShotResult.GOAL, assisted=True) for i in range(5)],
        *[_make_shot(f"n{i}", ordem=10 + i, result=ShotResult.MISSED, assisted=None) for i in range(10)],
    ]
    report = audit_optional_shot_descriptors(leaky_shots)
    assert report.assisted_allowed is False
    assert "assisted" in report.dropped_features
    assert report.assisted_presence_gap == pytest.approx(1.0)

    df = build_shot_features(leaky_shots, include_assisted=True, audit_report=report)
    assert "assisted_true" not in df.columns
    assert "assisted_missing" not in df.columns


def test_assisted_audit_allows_balanced_descriptor() -> None:
    """Se `assisted` tem presenca equilibrada entre gols e nao-gols, auditoria aprova."""
    balanced_shots = [
        *[_make_shot(f"g{i}", ordem=i, result=ShotResult.GOAL, assisted=(i % 2 == 0)) for i in range(6)],
        *[_make_shot(f"n{i}", ordem=10 + i, result=ShotResult.MISSED, assisted=(i % 2 == 0)) for i in range(10)],
    ]
    report = audit_optional_shot_descriptors(balanced_shots)
    assert report.assisted_allowed is True
    assert report.dropped_features == ()

    df = build_shot_features(balanced_shots, include_assisted=True, audit_report=report)
    assert "assisted_true" in df.columns
    assert "assisted_missing" in df.columns


def test_derive_distance_bucket_pre_outcome() -> None:
    assert derive_distance_bucket(ShotZone.SIX_YARD_BOX) == "very_close"
    assert derive_distance_bucket(ShotZone.OUTSIDE_BOX, is_penalty=True) == "box_central"
    assert derive_distance_bucket(ShotZone.UNKNOWN, distance_hint="30 yards") == "outside_box"
    assert derive_distance_bucket(ShotZone.UNKNOWN, distance_hint="8 meters") == "very_close"
    assert derive_distance_bucket(ShotZone.UNKNOWN) == "unknown"
