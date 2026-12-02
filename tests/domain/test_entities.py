"""Testes das entidades fechadas, value objects e invariantes do dominio (R01)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

import pytest

from cbp.domain import (
    BodyKind,
    Competition,
    CompetitionStatus,
    CompetitionType,
    DomainValidationError,
    EntityType,
    ExternalRef,
    FieldProvenance,
    IdentityMethod,
    Lineup,
    MarketOdds,
    Match,
    MatchEvent,
    MatchEventType,
    MatchSide,
    MatchStatus,
    MatchVenueMode,
    OddsType,
    Player,
    PlayerAppearance,
    PlayerMatchStat,
    PlayerRole,
    Shot,
    ShotResult,
    ShotZone,
    SourceId,
    Team,
    TeamAlias,
    TeamMatchStat,
    ValidityStatus,
)

BRT = timezone(timedelta(hours=-3))
UTC_NOW = datetime(2026, 5, 10, 22, 0, tzinfo=timezone.utc)


def test_source_id_is_extensible_and_validated() -> None:
    """Qualquer novo SourceId valido e aceito sem editar o dominio."""
    new_source = SourceId("Nova_Fonte-2027")
    assert new_source == "nova_fonte-2027"
    assert isinstance(new_source, str)

    for invalid in ("", "   ", "1fonte", "fonte com espaco", "fonte@api", "a"):
        with pytest.raises(DomainValidationError):
            SourceId(invalid)


def test_all_entities_instantiate_with_custom_source_and_are_frozen() -> None:
    """Todas as 12 entidades + PlayerAppearance sao frozen e independentes de provider."""
    custom_source = SourceId("custom_feed_v2")
    kickoff_brt = datetime(2026, 1, 28, 19, 0, tzinfo=BRT)

    comp = Competition(
        id="comp_bra_a_2026",
        nome="Campeonato Brasileiro Serie A",
        temporada=2026,
        tipo=CompetitionType.PONTOS_CORRIDOS,
        status=CompetitionStatus.EM_ANDAMENTO,
    )
    home = Team(id="team_cam", nome="Atletico Mineiro", nome_popular="Atletico-MG", sigla="CAM")
    away = Team(id="team_pal", nome="Palmeiras", nome_popular="Palmeiras", sigla="PAL")
    prov_score = FieldProvenance(
        field_name="placar_m",
        source=custom_source,
        fetched_at=UTC_NOW,
        observed_at=kickoff_brt,
    )
    match = Match(
        id="match_001",
        competition_id=comp.id,
        season=2026,
        rodada=1,
        data_hora=kickoff_brt,
        mandante_id=home.id,
        visitante_id=away.id,
        placar_m=2,
        placar_v=2,
        status=MatchStatus.FINALIZADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=UTC_NOW,
        stat_provenance={"placar_m": prov_score},
    )
    team_stat = TeamMatchStat(
        match_id=match.id,
        team_id=home.id,
        side=MatchSide.HOME,
        metric_key="shots_total",
        value=14,
        source=custom_source,
        fetched_at=UTC_NOW,
    )
    player = Player(
        id="player_001",
        nome="Hulk",
        data_nascimento=date(1986, 7, 25),
        altura=180.0,
        peso=85.0,
        nacionalidade="BRA",
        posicao="FW",
    )
    player_stat = PlayerMatchStat(
        match_id=match.id,
        player_id=player.id,
        metric_key="shots_total",
        value=4,
        source=custom_source,
        fetched_at=UTC_NOW,
    )
    event = MatchEvent(
        id="evt_001",
        match_id=match.id,
        source_event_id="src_evt_42",
        source=custom_source,
        fetched_at=UTC_NOW,
        ordem=10,
        minuto=37,
        tipo=MatchEventType.GOAL,
        player_id=player.id,
        team_id=home.id,
        descricao="Gol de pe esquerdo",
        validade=ValidityStatus.VALID,
    )
    shot = Shot(
        shot_id="shot_001",
        match_id=match.id,
        source=custom_source,
        source_event_id="src_evt_42",
        ordem=10,
        fetched_at=UTC_NOW,
        team_id=home.id,
        player_id=player.id,
        minuto=37,
        result=ShotResult.GOAL,
        zone=ShotZone.CENTRE_OF_BOX,
        body_kind=BodyKind.LEFT_FOOT,
        assisted=True,
        is_penalty=False,
        var_overturned=False,
        xg_shot=0.28,
        validade=ValidityStatus.VALID,
    )
    alias = TeamAlias(source=custom_source, alias_normalizado="Atletico Mineiro", team_id=home.id)
    lineup = Lineup(
        match_id=match.id,
        team_id=home.id,
        source=custom_source,
        fetched_at=UTC_NOW,
        formacao="4-3-3",
        tecnico="Tecnico X",
        titulares=("player_001", "player_002"),
        reservas=("player_003",),
        observed_at=None,
    )
    appearance = PlayerAppearance(
        match_id=match.id,
        player_id=player.id,
        team_id=home.id,
        source=custom_source,
        fetched_at=UTC_NOW,
        minutos=90,
        papel=PlayerRole.STARTER,
    )
    odds = MarketOdds(
        match_id=match.id,
        bookmaker="Pinnacle",
        home=2.35,
        draw=3.15,
        away=3.20,
        tipo=OddsType.OPENING,
        source=custom_source,
        fetched_at=UTC_NOW,
        observed_at=None,
    )
    ext_ref = ExternalRef(
        entity_type=EntityType.PLAYER,
        entity_id=player.id,
        source=custom_source,
        external_id="998877",
        metodo=IdentityMethod.EXACT_NAME_TEAM,
        confianca=1.0,
    )

    # Normalizacao de timezone para UTC
    assert match.data_hora == datetime(2026, 1, 28, 22, 0, tzinfo=timezone.utc)
    assert prov_score.observed_at == datetime(2026, 1, 28, 22, 0, tzinfo=timezone.utc)
    assert alias.alias_normalizado == "atletico mineiro"
    assert lineup.observed_at is None
    assert odds.observed_at is None
    assert appearance.minutos == 90
    assert team_stat.value == 14.0
    assert player_stat.value == 4.0
    assert event.validade is ValidityStatus.VALID
    assert shot.xg_shot == 0.28
    assert ext_ref.confianca == 1.0

    # Imutabilidade
    with pytest.raises(FrozenInstanceError):
        match.placar_m = 3  # type: ignore[misc]
    with pytest.raises(TypeError):
        match.stat_provenance["placar_v"] = prov_score  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        shot.xg_shot = 0.5  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        appearance.minutos = 45  # type: ignore[misc]


def test_missing_values_preserved_as_none_never_zero() -> None:
    """Participacao sem minutos/papel e partida futura preservam None."""
    future_match = Match(
        id="match_future",
        competition_id="comp_bra_a_2026",
        season=2026,
        rodada=20,
        data_hora=None,
        mandante_id="team_a",
        visitante_id="team_b",
        placar_m=None,
        placar_v=None,
        status=MatchStatus.AGENDADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=UTC_NOW,
    )
    assert future_match.placar_m is None
    assert future_match.placar_v is None
    assert future_match.data_hora is None

    appearance = PlayerAppearance(
        match_id="match_future",
        player_id="player_1",
        team_id="team_a",
        source=SourceId("feed_a"),
        fetched_at=UTC_NOW,
        minutos=None,
        papel=None,
    )
    assert appearance.minutos is None
    assert appearance.papel is None


def test_naive_timestamps_are_rejected() -> None:
    """Timestamps sem fuso horario (naive) sao rejeitados em fetched_at/data_hora/observed_at."""
    naive = datetime(2026, 1, 28, 19, 0)

    with pytest.raises(DomainValidationError, match="timezone-aware"):
        TeamMatchStat(
            match_id="m1",
            team_id="t1",
            side=MatchSide.HOME,
            metric_key="goals",
            value=1,
            source=SourceId("feed_a"),
            fetched_at=naive,
        )

    with pytest.raises(DomainValidationError, match="timezone-aware"):
        MarketOdds(
            match_id="m1",
            bookmaker="BookX",
            home=2.0,
            draw=3.0,
            away=4.0,
            tipo=OddsType.CLOSING,
            source=SourceId("feed_a"),
            fetched_at=UTC_NOW,
            observed_at=naive,
        )


def test_shot_and_event_var_annulment_and_invariants() -> None:
    """Chutes anulados por VAR exigem validade != VALID e suportam referencia de anulacao."""
    with pytest.raises(DomainValidationError, match="var_overturned"):
        Shot(
            shot_id="s1",
            match_id="m1",
            source=SourceId("feed_a"),
            source_event_id="e1",
            ordem=5,
            fetched_at=UTC_NOW,
            team_id="t1",
            player_id="p1",
            minuto=60,
            result=ShotResult.GOAL,
            zone=ShotZone.SIX_YARD_BOX,
            body_kind=BodyKind.HEADER,
            var_overturned=True,
            validade=ValidityStatus.VALID,
        )

    annulled_shot = Shot(
        shot_id="s1",
        match_id="m1",
        source=SourceId("feed_a"),
        source_event_id="e1",
        ordem=5,
        fetched_at=UTC_NOW,
        team_id="t1",
        player_id="p1",
        minuto=60,
        result=ShotResult.GOAL,
        zone=ShotZone.SIX_YARD_BOX,
        body_kind=BodyKind.HEADER,
        var_overturned=True,
        validade=ValidityStatus.ANNULLED,
        annulled_by_event_id="evt_var_61",
    )
    assert annulled_shot.validade is ValidityStatus.ANNULLED
    assert annulled_shot.annulled_by_event_id == "evt_var_61"

    with pytest.raises(DomainValidationError, match="xg_shot"):
        Shot(
            shot_id="s2",
            match_id="m1",
            source=SourceId("feed_a"),
            source_event_id="e2",
            ordem=6,
            fetched_at=UTC_NOW,
            team_id="t1",
            player_id=None,
            minuto=65,
            result=ShotResult.MISSED,
            zone=ShotZone.OUTSIDE_BOX,
            body_kind=BodyKind.RIGHT_FOOT,
            xg_shot=1.2,
        )


def test_match_lineup_odds_and_external_ref_invariants() -> None:
    """Rejeita times iguais na partida, sobreposicao em escalacao, odds <= 1 e confianca invalida."""
    with pytest.raises(DomainValidationError, match="iguais"):
        Match(
            id="m1",
            competition_id="c1",
            season=2026,
            rodada=1,
            data_hora=UTC_NOW,
            mandante_id="t1",
            visitante_id="t1",
            placar_m=None,
            placar_v=None,
            status=MatchStatus.AGENDADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=UTC_NOW,
        )

    with pytest.raises(DomainValidationError, match="simultaneamente"):
        Lineup(
            match_id="m1",
            team_id="t1",
            source=SourceId("feed_a"),
            fetched_at=UTC_NOW,
            titulares=("p1", "p2"),
            reservas=("p2", "p3"),
        )

    with pytest.raises(DomainValidationError, match="Odd decimal"):
        MarketOdds(
            match_id="m1",
            bookmaker="BookX",
            home=1.0,
            draw=3.2,
            away=4.0,
            tipo=OddsType.OPENING,
            source=SourceId("feed_a"),
            fetched_at=UTC_NOW,
        )

    with pytest.raises(DomainValidationError, match="confianca"):
        ExternalRef(
            entity_type=EntityType.PLAYER,
            entity_id="p1",
            source=SourceId("feed_a"),
            external_id="ext1",
            metodo=IdentityMethod.SURNAME_TEAM,
            confianca=1.5,
        )
