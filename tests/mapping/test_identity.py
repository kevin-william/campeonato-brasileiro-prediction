"""Testes de resolucao de identidade de atletas, aliases de time, partidas e overrides (R07)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from cbp.domain import (
    CompetitionStatus,
    CompetitionType,
    EntityType,
    IdentityMethod,
    Match,
    MatchStatus,
    MatchVenueMode,
    SourceId,
    Team,
)
from cbp.mapping import (
    MatchIdentityResolver,
    OverrideEntry,
    OverrideRegistry,
    PlayerIdentityResolver,
    PlayerProfile,
    TeamAliasResolver,
)
from cbp.sources.dtos import CompetitionDTO, MatchDTO, PlayerDTO, TeamDTO
from cbp.store.db import SQLiteDatabase
from cbp.store.repository import StoreRepository

UTC_NOW = datetime(2026, 2, 1, 20, 0, tzinfo=timezone.utc)


def _player_dto(
    external_id: str,
    nome: str,
    *,
    source: str = "api_futebol",
    team_external_id: str = "t_cam",
    data_nascimento: date | None = None,
    posicao: str | None = None,
    numero_camisa: int | None = None,
) -> PlayerDTO:
    return PlayerDTO(
        source=SourceId(source),
        external_id=external_id,
        nome=nome,
        team_external_id=team_external_id,
        data_nascimento=data_nascimento,
        posicao=posicao,
        numero_camisa=numero_camisa,
        fetched_at=UTC_NOW,
    )


def test_athlete_identity_order_100_095_085_and_plan_section_24_cases() -> None:
    """Avalia estritamente 1.00 -> 0.95 -> 0.85, incluindo casos reais da secao 2.4 do plano."""
    resolver = PlayerIdentityResolver()
    known_players = [
        PlayerProfile(
            entity_id="p_hulk",
            nome="Givanildo Vieira de Sousa",
            nome_popular="Hulk",
            team_ids=frozenset({"team_atletico_mg"}),
            posicao="FW",
            data_nascimento=date(1986, 7, 25),
        ),
        PlayerProfile(
            entity_id="p_alonso",
            nome="Júnior Alonso",
            team_ids=frozenset({"team_atletico_mg"}),
            posicao="DF",
            data_nascimento=date(1993, 2, 9),
        ),
        PlayerProfile(
            entity_id="p_franco",
            nome="Alan Franco",
            team_ids=frozenset({"team_atletico_mg"}),
            posicao="MF",
        ),
        PlayerProfile(
            entity_id="p_lopez",
            nome="José Manuel López",
            team_ids=frozenset({"team_palmeiras"}),
            posicao="FW",
        ),
        PlayerProfile(
            entity_id="p_cuello",
            nome="Tomás Cuello",
            team_ids=frozenset({"team_atletico_mg"}),
        ),
        PlayerProfile(
            entity_id="p_giay",
            nome="Agustín Giay",
            team_ids=frozenset({"team_palmeiras"}),
        ),
        PlayerProfile(
            entity_id="p_luighi",
            nome="Luighi Hanri",
            team_ids=frozenset({"team_palmeiras"}),
        ),
        PlayerProfile(
            entity_id="p_riquelme",
            nome="Riquelme Fillipi",
            team_ids=frozenset({"team_palmeiras"}),
        ),
    ]
    for prof in known_players:
        resolver.register_profile(prof)

    # 1.00: nome normalizado identico + mesmo time (sem acento/case)
    res_exact, _, ref_exact = resolver.resolve(
        _player_dto("af_1", "junior alonso"),
        team_id="team_atletico_mg",
    )
    assert res_exact.entity_id == "p_alonso"
    assert res_exact.confidence == 1.0
    assert res_exact.method is IdentityMethod.EXACT_NAME_TEAM
    assert ref_exact.confianca == 1.0

    # 0.95: sobrenome + mesmo time + atributo concordante presente NAS DUAS fontes (avaliado ANTES de 0.85)
    res_attrs, _, _ = resolver.resolve(
        _player_dto("af_2", "Franco", posicao="Meia"),
        team_id="team_atletico_mg",
    )
    assert res_attrs.entity_id == "p_franco"
    assert res_attrs.confidence == 0.95
    assert res_attrs.method is IdentityMethod.SURNAME_TEAM_ATTRS

    # 0.85: sobrenome/prefixo + mesmo time sem atributos concordantes (ausente NAO conta como concordancia!)
    for ext_id, incoming_name, tid, expected_id in [
        ("af_3", "José López", "team_palmeiras", "p_lopez"),
        ("af_4", "Cuello", "team_atletico_mg", "p_cuello"),
        ("af_5", "Giay", "team_palmeiras", "p_giay"),
        ("af_6", "Luighi", "team_palmeiras", "p_luighi"),
        ("af_7", "Riquelme", "team_palmeiras", "p_riquelme"),
    ]:
        res, _, _ = resolver.resolve(_player_dto(ext_id, incoming_name), team_id=tid)
        assert res.entity_id == expected_id, f"Falhou para {incoming_name}"
        assert res.confidence == 0.85
        assert res.method is IdentityMethod.SURNAME_TEAM

    # Sem par -> aloca ID interno estavel sem inventar equivalencia cruzada
    res_new, _, ref_new = resolver.resolve(
        _player_dto("af_999", "Jogador Desconhecido"),
        team_id="team_palmeiras",
    )
    assert res_new.matched_existing is False
    assert res_new.entity_id.startswith("player_")
    assert ref_new.metodo is IdentityMethod.EXACT_ID


def test_homonyms_in_same_team_never_auto_match_and_override_is_reproducible(
    tmp_path: Path,
) -> None:
    """Dois homonimos no mesmo time nao casam automaticamente; override versionado resolve e faz replay."""
    db = SQLiteDatabase(tmp_path / "identity.sqlite")
    repo = StoreRepository(db)
    try:
        resolver = PlayerIdentityResolver()
        p1 = PlayerProfile(
            entity_id="player_silva_1",
            nome="Lucas Silva",
            team_ids=frozenset({"team_cruzeiro"}),
            posicao="MF",
        )
        p2 = PlayerProfile(
            entity_id="player_silva_2",
            nome="Gabriel Silva",
            team_ids=frozenset({"team_cruzeiro"}),
            posicao="MF",
        )
        resolver.register_profile(p1)
        resolver.register_profile(p2)

        # Sobrenome ambiguo "Silva" no mesmo time -> NUNCA desempate arbitrario!
        ambig, _, _ = resolver.resolve(
            _player_dto("af_silva", "Silva", posicao="MF"),
            team_id="team_cruzeiro",
        )
        assert ambig.matched_existing is False
        assert ambig.is_ambiguous is True
        assert set(ambig.ambiguous_candidates) == {"player_silva_1", "player_silva_2"}
        assert ambig.entity_id not in {"player_silva_1", "player_silva_2"}

        # Salva e recarrega override versionado com autor, motivo e timestamp UTC
        overrides = OverrideRegistry(
            [
                OverrideEntry(
                    entity_type=EntityType.PLAYER,
                    source=SourceId("api_futebol"),
                    external_id="af_silva",
                    target_entity_id="player_silva_1",
                    author="analista_teste",
                    reason="Desambiguacao confirmada via sumula oficial",
                    created_at=UTC_NOW,
                )
            ]
        )
        override_file = overrides.save(tmp_path / "overrides.json")
        reloaded = OverrideRegistry.load(override_file)

        resolver_with_override = PlayerIdentityResolver(overrides=reloaded)
        resolver_with_override.register_profile(p1)
        resolver_with_override.register_profile(p2)
        resolved, player_ent, ext_ref = resolver_with_override.resolve(
            _player_dto("af_silva", "Silva", posicao="MF"),
            team_id="team_cruzeiro",
        )
        assert resolved.entity_id == "player_silva_1"
        assert resolved.override_applied is True
        assert resolved.method is IdentityMethod.MANUAL_OVERRIDE
        assert resolved.is_ambiguous is False

        # Replay idempotente dos overrides no StoreRepository
        with repo.transaction():
            repo.upsert_player(player_ent)
            repo.upsert_external_ref(ext_ref)
        applied_1 = reloaded.replay_to_repository(repo)
        applied_2 = reloaded.replay_to_repository(repo)
        assert len(applied_1) == 1
        assert len(applied_2) == 0  # idempotente
        assert len(repo.list_external_ref_overrides()) == 1
    finally:
        db.close()


def test_team_aliases_and_match_reconciliation_postponed_corrected_and_reversed() -> None:
    """Times e partidas reconciliam entre fontes; adiamento/horario corrigido casam e inversao nao."""
    team_resolver = TeamAliasResolver()

    cam_espn, _, cam_aliases = team_resolver.resolve_team_dto(
        TeamDTO(
            source=SourceId("espn"),
            external_id="7632",
            nome="Atlético-MG",
            sigla="CAM",
            fetched_at=UTC_NOW,
        )
    )
    pal_espn, _, _ = team_resolver.resolve_team_dto(
        TeamDTO(
            source=SourceId("espn"),
            external_id="2029",
            nome="Palmeiras",
            sigla="PAL",
            fetched_at=UTC_NOW,
        )
    )
    # dadosfutebol usa "Atlético Mineiro" -> reconcilia para o MESMO team_id interno!
    cam_df, cam_df_ref, _ = team_resolver.resolve_team_dto(
        TeamDTO(
            source=SourceId("dadosfutebol"),
            external_id="3",
            nome="Atlético Mineiro",
            sigla="CAM",
            fetched_at=UTC_NOW,
        )
    )
    assert cam_df.id == cam_espn.id
    assert cam_df_ref.entity_id == cam_espn.id
    assert team_resolver.resolve_alias("espn", "Atlético Mineiro") == cam_espn.id
    assert len(cam_aliases) >= 1

    match_resolver = MatchIdentityResolver()
    comp_espn, _ = match_resolver.resolve_competition(
        CompetitionDTO(
            source=SourceId("espn"),
            external_id="bra.1",
            nome="Brasileirão Série A",
            temporada=2025,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=CompetitionStatus.ENCERRADO,
            fetched_at=UTC_NOW,
        )
    )
    comp_df, _ = match_resolver.resolve_competition(
        CompetitionDTO(
            source=SourceId("dadosfutebol"),
            external_id="3",
            nome="Brasileirão Série A",
            temporada=2025,
            tipo=CompetitionType.PONTOS_CORRIDOS,
            status=CompetitionStatus.ENCERRADO,
            fetched_at=UTC_NOW,
        )
    )
    assert comp_df.id == comp_espn.id

    kickoff_orig = datetime(2025, 5, 10, 22, 0, tzinfo=timezone.utc)
    m_espn_dto = MatchDTO(
        source=SourceId("espn"),
        external_id="espn_7001",
        external_competition_id="bra.1",
        season=2025,
        rodada=None,
        data_hora=kickoff_orig,
        home_team_external_id="7632",
        away_team_external_id="2029",
        placar_m=2,
        placar_v=1,
        status=MatchStatus.FINALIZADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=UTC_NOW,
    )
    res_espn, _ = match_resolver.resolve_match(
        m_espn_dto,
        competition_id=comp_espn.id,
        home_team_id=cam_espn.id,
        away_team_id=pal_espn.id,
    )
    match_resolver.register_match(
        Match(
            id=res_espn.match_id,
            competition_id=comp_espn.id,
            season=2025,
            rodada=None,
            data_hora=kickoff_orig,
            mandante_id=cam_espn.id,
            visitante_id=pal_espn.id,
            placar_m=2,
            placar_v=1,
            status=MatchStatus.FINALIZADO,
            mando=MatchVenueMode.MANDANTE_NORMAL,
            fetched_at=UTC_NOW,
        )
    )

    # 1. Horario corrigido em 3 horas + rodada diferente -> reconcilia no MESMO match_id
    m_df_corrected = MatchDTO(
        source=SourceId("dadosfutebol"),
        external_id="df_2706",
        external_competition_id="3",
        season=2025,
        rodada=8,
        data_hora=kickoff_orig + timedelta(hours=3),
        home_team_external_id="3",
        away_team_external_id="2",
        placar_m=2,
        placar_v=1,
        status=MatchStatus.FINALIZADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=UTC_NOW,
    )
    res_corr, _ = match_resolver.resolve_match(
        m_df_corrected,
        competition_id=comp_df.id,
        home_team_id=cam_espn.id,
        away_team_id=pal_espn.id,
    )
    assert res_corr.matched_existing is True
    assert res_corr.match_id == res_espn.match_id

    # 2. Partida adiada por 20 dias (mesmos mandante/visitante, rodada 8 -> remarcada) -> reconcilia
    m_postponed = MatchDTO(
        source=SourceId("partner_feed"),
        external_id="pf_99",
        external_competition_id="bra.1",
        season=2025,
        rodada=15,
        data_hora=kickoff_orig + timedelta(days=20),
        home_team_external_id="cam",
        away_team_external_id="pal",
        placar_m=2,
        placar_v=1,
        status=MatchStatus.ADIADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=UTC_NOW,
    )
    res_post, _ = match_resolver.resolve_match(
        m_postponed,
        competition_id=comp_espn.id,
        home_team_id=cam_espn.id,
        away_team_id=pal_espn.id,
    )
    assert res_post.matched_existing is True
    assert res_post.match_id == res_espn.match_id

    # 3. Confronto invertido (Palmeiras x Atlético-MG) NUNCA confunde com Atlético-MG x Palmeiras!
    m_reversed = MatchDTO(
        source=SourceId("espn"),
        external_id="espn_7999",
        external_competition_id="bra.1",
        season=2025,
        rodada=27,
        data_hora=kickoff_orig + timedelta(days=1),
        home_team_external_id="2029",
        away_team_external_id="7632",
        placar_m=1,
        placar_v=0,
        status=MatchStatus.FINALIZADO,
        mando=MatchVenueMode.MANDANTE_NORMAL,
        fetched_at=UTC_NOW,
    )
    res_rev, _ = match_resolver.resolve_match(
        m_reversed,
        competition_id=comp_espn.id,
        home_team_id=pal_espn.id,
        away_team_id=cam_espn.id,
    )
    assert res_rev.matched_existing is False
    assert res_rev.match_id != res_espn.match_id
