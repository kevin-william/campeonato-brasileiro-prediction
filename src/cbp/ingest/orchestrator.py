"""Orquestrador de ingestao: coletar -> DTO -> identidade -> reconciliacao -> transacao (R07)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from cbp.composition.source_policy import MetricFamily, SourcePolicy
from cbp.domain import (
    Competition,
    CompetitionStatus,
    CompetitionType,
    EntityType,
    ExternalRef,
    FieldProvenance,
    Lineup,
    Match,
    MatchEvent,
    PlayerAppearance,
    PlayerMatchStat,
    SourceId,
    TeamMatchStat,
    validate_source_id,
)
from cbp.mapping.identity import (
    IdentityResolution,
    MatchIdentityResolver,
    PlayerIdentityResolver,
)
from cbp.mapping.overrides import OverrideRegistry
from cbp.mapping.team_alias import TeamAliasResolver
from cbp.sources.api_futebol import ApiFutebolIdentityClient
from cbp.sources.base import Capability, SourceAdapter, SourceRegistry
from cbp.sources.dadosfutebol import SeasonCoverageUnavailableError
from cbp.sources.dtos import (
    CompetitionDTO,
    MatchDetailDTO,
    MatchDTO,
    PlayerDTO,
    SourceMatchKey,
    TeamDTO,
)
from cbp.store.repository import StoreRepository
from cbp.store.schema import make_deterministic_event_id
from cbp.xg.parser import CommentaryShotParser, parse_and_persist_match


@dataclass(frozen=True, slots=True)
class ScoreConflict:
    """Divergencia de placar detectada entre fontes antes da projecao canonica."""

    match_id: str
    existing_source: SourceId
    existing_score: tuple[int | None, int | None]
    incoming_source: SourceId
    incoming_score: tuple[int | None, int | None]
    chosen_source: SourceId


@dataclass(frozen=True, slots=True)
class AmbiguousIdentityDiagnostic:
    """Registro de atleta ambiguo no mesmo time que exige override manual."""

    source: SourceId
    external_id: str
    nome: str
    team_id: str | None
    candidate_entity_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Relatorio medido de cobertura, proveniencia e diagnosticos da ingestao."""

    source: SourceId
    season: int
    competition_external_id: str | None
    dry_run: bool
    matches_seen: int
    matches_persisted: int
    teams_persisted: int
    aliases_persisted: int
    players_persisted: int
    appearances_persisted: int
    lineups_persisted: int
    team_stats_persisted: int
    player_stats_persisted: int
    events_persisted: int
    external_refs_persisted: int
    score_conflicts: tuple[ScoreConflict, ...] = ()
    ambiguous_identities: tuple[AmbiguousIdentityDiagnostic, ...] = ()
    cross_source_af_status: str = "unavailable_d6_partial"
    fallback_notes: tuple[str, ...] = ()
    provenance_coverage: Mapping[str, int] = ()  # type: ignore[assignment]
    shots_persisted: int = 0
    quarantined_matches: tuple[tuple[str, tuple[str, ...]], ...] = ()


class IngestOrchestrator:
    """Orquestra coleta, resolucao de identidade, reconciliacao de placar e persistencia atomica."""

    def __init__(
        self,
        *,
        registry: SourceRegistry,
        repository: StoreRepository,
        source_policy: SourcePolicy,
        team_resolver: TeamAliasResolver | None = None,
        player_resolver: PlayerIdentityResolver | None = None,
        match_resolver: MatchIdentityResolver | None = None,
        overrides: OverrideRegistry | None = None,
        api_futebol_client: ApiFutebolIdentityClient | None = None,
        shot_parser: CommentaryShotParser | None = None,
    ) -> None:
        self._registry = registry
        self._repo = repository
        self._policy = source_policy
        self._overrides = overrides or OverrideRegistry()
        self._team_resolver = team_resolver or TeamAliasResolver(repository)
        self._player_resolver = player_resolver or PlayerIdentityResolver(
            repository, overrides=self._overrides
        )
        self._match_resolver = match_resolver or MatchIdentityResolver(
            repository, overrides=self._overrides
        )
        self._af_client = api_futebol_client
        self._shot_parser = shot_parser

    def _af_status(self) -> str:
        if self._af_client is not None and self._af_client.has_valid_credentials():
            return "available"
        return "unavailable_d6_partial"

    def _resolve_existing_score_source(self, existing: Match) -> SourceId | None:
        for field_name in ("placar_m", "placar_v", "status"):
            prov = existing.stat_provenance.get(field_name)
            if prov is not None:
                return prov.source
        return None

    def _reconcile_match_record(
        self,
        *,
        match_id: str,
        competition_id: str,
        home_team_id: str,
        away_team_id: str,
        dto: MatchDTO,
        existing: Match | None,
    ) -> tuple[Match, ScoreConflict | None]:
        """Reconcilia placar/status/horario comparando fontes antes da projecao canonica."""
        incoming_source = validate_source_id(dto.source)
        conflict: ScoreConflict | None = None

        if existing is None:
            prov: dict[str, FieldProvenance] = {
                "status": FieldProvenance("status", incoming_source, dto.fetched_at, dto.observed_at),
            }
            if dto.placar_m is not None:
                prov["placar_m"] = FieldProvenance("placar_m", incoming_source, dto.fetched_at, dto.observed_at)
            if dto.placar_v is not None:
                prov["placar_v"] = FieldProvenance("placar_v", incoming_source, dto.fetched_at, dto.observed_at)
            if dto.data_hora is not None:
                prov["data_hora"] = FieldProvenance("data_hora", incoming_source, dto.fetched_at, dto.observed_at)
            if dto.rodada is not None:
                prov["rodada"] = FieldProvenance("rodada", incoming_source, dto.fetched_at, dto.observed_at)
            return (
                Match(
                    id=match_id,
                    competition_id=competition_id,
                    season=dto.season,
                    rodada=dto.rodada,
                    data_hora=dto.data_hora,
                    mandante_id=home_team_id,
                    visitante_id=away_team_id,
                    placar_m=dto.placar_m,
                    placar_v=dto.placar_v,
                    status=dto.status,
                    mando=dto.mando,
                    fetched_at=dto.fetched_at,
                    stat_provenance=prov,
                ),
                None,
            )

        existing_source = self._resolve_existing_score_source(existing) or incoming_source
        chosen_source = (
            self._policy.select_source(
                MetricFamily.MATCH_SCHEDULE_SCORE,
                [existing_source, incoming_source],
            )
            or incoming_source
        )

        # Compara placares quando ambos estao preenchidos
        if (
            existing.placar_m is not None
            and existing.placar_v is not None
            and dto.placar_m is not None
            and dto.placar_v is not None
            and (existing.placar_m, existing.placar_v) != (dto.placar_m, dto.placar_v)
        ):
            conflict = ScoreConflict(
                match_id=match_id,
                existing_source=existing_source,
                existing_score=(existing.placar_m, existing.placar_v),
                incoming_source=incoming_source,
                incoming_score=(dto.placar_m, dto.placar_v),
                chosen_source=chosen_source,
            )

        incoming_wins = chosen_source == incoming_source
        prov_map = dict(existing.stat_provenance)

        # Placar: mesma fonte atualiza; fonte com maior prioridade vence;
        # se existente era None e incoming trouxe placar, preenche.
        if (incoming_wins and dto.placar_m is not None) or (
            existing.placar_m is None and dto.placar_m is not None
        ):
            placar_m = dto.placar_m
            prov_map["placar_m"] = FieldProvenance("placar_m", incoming_source, dto.fetched_at, dto.observed_at)
        else:
            placar_m = existing.placar_m

        if (incoming_wins and dto.placar_v is not None) or (
            existing.placar_v is None and dto.placar_v is not None
        ):
            placar_v = dto.placar_v
            prov_map["placar_v"] = FieldProvenance("placar_v", incoming_source, dto.fetched_at, dto.observed_at)
        else:
            placar_v = existing.placar_v

        if incoming_wins:
            status = dto.status
            prov_map["status"] = FieldProvenance("status", incoming_source, dto.fetched_at, dto.observed_at)
        else:
            status = existing.status

        if (incoming_wins and dto.data_hora is not None) or (
            existing.data_hora is None and dto.data_hora is not None
        ):
            data_hora = dto.data_hora
            prov_map["data_hora"] = FieldProvenance("data_hora", incoming_source, dto.fetched_at, dto.observed_at)
        else:
            data_hora = existing.data_hora

        if (incoming_wins and dto.rodada is not None) or (
            existing.rodada is None and dto.rodada is not None
        ):
            rodada = dto.rodada
            prov_map["rodada"] = FieldProvenance("rodada", incoming_source, dto.fetched_at, dto.observed_at)
        else:
            rodada = existing.rodada

        merged = Match(
            id=match_id,
            competition_id=competition_id,
            season=existing.season,
            rodada=rodada,
            data_hora=data_hora,
            mandante_id=home_team_id,
            visitante_id=away_team_id,
            placar_m=placar_m,
            placar_v=placar_v,
            status=status,
            mando=existing.mando,
            fetched_at=max(existing.fetched_at, dto.fetched_at),
            stat_provenance=prov_map,
        )
        return merged, conflict

    def ingest_season(
        self,
        source_name: str | SourceId,
        season: int,
        *,
        competition_id: str | None = None,
        limit: int | None = None,
        dry_run: bool = False,
        include_details: bool = True,
    ) -> IngestReport:
        """Executa o pipeline completo para uma fonte e temporada."""
        source_id = validate_source_id(source_name)
        adapter: SourceAdapter = self._registry.get(source_id)
        fallback_notes: list[str] = []

        # 1. Competicoes
        comp_dtos: list[CompetitionDTO] = []
        if adapter.capabilities.supports(Capability.COMPETITIONS):
            try:
                comp_dtos = list(adapter.competitions(season))
            except SeasonCoverageUnavailableError as exc:
                fallback_notes.append(str(exc))
                return self._empty_report(source_id, season, competition_id, dry_run, fallback_notes)

        target_comp_dto: CompetitionDTO | None = None
        if competition_id is not None:
            for c in comp_dtos:
                if c.external_id == str(competition_id):
                    target_comp_dto = c
                    break
            target_comp_ext_id = str(competition_id)
        elif comp_dtos:
            target_comp_dto = comp_dtos[0]
            target_comp_ext_id = target_comp_dto.external_id
        else:
            fallback_notes.append(
                f"Fonte '{source_id}' nao retornou competicao para temporada {season}; "
                "registrar cobertura ausente e usar fallback explicito ESPN."
            )
            return self._empty_report(source_id, season, competition_id, dry_run, fallback_notes)

        if target_comp_dto is None:
            target_comp_dto = CompetitionDTO(
                source=source_id,
                external_id=target_comp_ext_id,
                nome=f"Campeonato Brasileiro Serie A ({target_comp_ext_id})",
                temporada=season,
                tipo=CompetitionType.PONTOS_CORRIDOS,
                status=CompetitionStatus.EM_ANDAMENTO,
                fetched_at=datetime.now(timezone.utc),
            )

        # 2. Times (quando suportado)
        team_dtos_by_ext: dict[str, TeamDTO] = {}
        if adapter.capabilities.supports(Capability.TEAMS):
            try:
                for t in adapter.teams(target_comp_ext_id):
                    team_dtos_by_ext[t.external_id] = t
            except SeasonCoverageUnavailableError as exc:
                fallback_notes.append(str(exc))

        # 3. Partidas
        try:
            all_match_dtos = list(adapter.matches(target_comp_ext_id, season))
        except SeasonCoverageUnavailableError as exc:
            fallback_notes.append(str(exc))
            return self._empty_report(source_id, season, target_comp_ext_id, dry_run, fallback_notes)

        if limit is not None:
            if limit < 0:
                raise ValueError("limit deve ser >= 0.")
            match_dtos = all_match_dtos[:limit]
        else:
            match_dtos = all_match_dtos

        # 4. Dry-run: simula resolucao e coleta contagens sem escrever no SQLite
        if dry_run:
            return self._simulate_dry_run(
                source_id=source_id,
                season=season,
                comp_dto=target_comp_dto,
                match_dtos=match_dtos,
                team_dtos_by_ext=team_dtos_by_ext,
                fallback_notes=fallback_notes,
            )

        # 5. Persistencia real transacional por partida
        comp_entity, comp_ref = self._match_resolver.resolve_competition(target_comp_dto)
        with self._repo.transaction():
            self._repo.upsert_competition(comp_entity)
            self._repo.upsert_external_ref(comp_ref)

        teams_seen_ids: set[str] = set()
        aliases_seen: set[tuple[SourceId, str, str]] = set()
        players_seen_ids: set[str] = set()
        ext_refs_count = 1  # comp_ref
        matches_persisted = 0
        appearances_persisted = 0
        lineups_persisted = 0
        team_stats_persisted = 0
        player_stats_persisted = 0
        events_persisted = 0
        score_conflicts: list[ScoreConflict] = []
        ambiguous_diags: list[AmbiguousIdentityDiagnostic] = []
        shots_persisted = 0
        quarantined_matches: list[tuple[str, tuple[str, ...]]] = []

        can_detail = include_details and adapter.capabilities.supports(Capability.MATCH_DETAIL)

        for match_dto in match_dtos:
            detail: MatchDetailDTO | None = None
            if can_detail:
                detail = adapter.match_detail(
                    SourceMatchKey(
                        source=source_id,
                        external_match_id=match_dto.external_id,
                        external_competition_id=target_comp_ext_id,
                        season=season,
                    )
                )
                effective_match_dto = detail.match
            else:
                effective_match_dto = match_dto

            home_dto = team_dtos_by_ext.get(effective_match_dto.home_team_external_id) or TeamDTO(
                source=source_id,
                external_id=effective_match_dto.home_team_external_id,
                nome=effective_match_dto.home_team_name
                or f"Team {effective_match_dto.home_team_external_id}",
                fetched_at=effective_match_dto.fetched_at,
            )
            away_dto = team_dtos_by_ext.get(effective_match_dto.away_team_external_id) or TeamDTO(
                source=source_id,
                external_id=effective_match_dto.away_team_external_id,
                nome=effective_match_dto.away_team_name
                or f"Team {effective_match_dto.away_team_external_id}",
                fetched_at=effective_match_dto.fetched_at,
            )

            home_override = self._overrides.lookup(EntityType.TEAM, source_id, home_dto.external_id)
            away_override = self._overrides.lookup(EntityType.TEAM, source_id, away_dto.external_id)
            home_team, home_ref, home_aliases = self._team_resolver.resolve_team_dto(
                home_dto,
                override_entity_id=home_override.target_entity_id if home_override else None,
            )
            away_team, away_ref, away_aliases = self._team_resolver.resolve_team_dto(
                away_dto,
                override_entity_id=away_override.target_entity_id if away_override else None,
            )

            match_res, match_ref = self._match_resolver.resolve_match(
                effective_match_dto,
                competition_id=comp_entity.id,
                home_team_id=home_team.id,
                away_team_id=away_team.id,
            )
            existing_match = self._repo.get_match(match_res.match_id) or match_res.existing_match
            match_entity, conflict = self._reconcile_match_record(
                match_id=match_res.match_id,
                competition_id=comp_entity.id,
                home_team_id=home_team.id,
                away_team_id=away_team.id,
                dto=effective_match_dto,
                existing=existing_match,
            )
            if conflict is not None:
                score_conflicts.append(conflict)

            ext_team_map = {
                home_dto.external_id: home_team.id,
                away_dto.external_id: away_team.id,
            }

            with self._repo.match_transaction(match_entity.id):
                # Times, aliases e ExternalRefs
                for team_ent, team_ref, team_aliases in (
                    (home_team, home_ref, home_aliases),
                    (away_team, away_ref, away_aliases),
                ):
                    self._repo.upsert_team(team_ent)
                    self._repo.upsert_external_ref(team_ref)
                    teams_seen_ids.add(team_ent.id)
                    ext_refs_count += 1
                    for alias in team_aliases:
                        self._repo.upsert_team_alias(alias)
                        aliases_seen.add((alias.source, alias.alias_normalizado, alias.team_id))

                # Partida e ExternalRef
                self._repo.upsert_match(match_entity)
                self._repo.upsert_external_ref(match_ref)
                self._match_resolver.register_match(match_entity)
                matches_persisted += 1
                ext_refs_count += 1

                if detail is not None:
                    # Resolve e persiste jogadores observados NA PARTIDA (nunca roster atual)
                    player_ext_to_internal: dict[str, str] = {}
                    player_dtos_by_ext: dict[str, PlayerDTO] = {
                        p.external_id: p for p in detail.players
                    }
                    # Garante que todo jogador referenciado em appearances/lineups/stats/events tenha PlayerDTO
                    for app_dto in detail.appearances:
                        if app_dto.player_external_id not in player_dtos_by_ext:
                            player_dtos_by_ext[app_dto.player_external_id] = PlayerDTO(
                                source=source_id,
                                external_id=app_dto.player_external_id,
                                nome=f"Player {app_dto.player_external_id}",
                                team_external_id=app_dto.team_external_id,
                                fetched_at=app_dto.fetched_at,
                            )
                    for ps_dto in detail.player_stats:
                        if ps_dto.player_external_id not in player_dtos_by_ext:
                            player_dtos_by_ext[ps_dto.player_external_id] = PlayerDTO(
                                source=source_id,
                                external_id=ps_dto.player_external_id,
                                nome=f"Player {ps_dto.player_external_id}",
                                team_external_id=ps_dto.team_external_id,
                                fetched_at=ps_dto.fetched_at,
                            )
                    for lu_dto in detail.lineups:
                        for pid_ext in (*lu_dto.titulares_external_ids, *lu_dto.reservas_external_ids):
                            if pid_ext not in player_dtos_by_ext:
                                player_dtos_by_ext[pid_ext] = PlayerDTO(
                                    source=source_id,
                                    external_id=pid_ext,
                                    nome=f"Player {pid_ext}",
                                    team_external_id=lu_dto.team_external_id,
                                    fetched_at=lu_dto.fetched_at,
                                )
                    for ev_dto in detail.events:
                        if ev_dto.player_external_id and ev_dto.player_external_id not in player_dtos_by_ext:
                            player_dtos_by_ext[ev_dto.player_external_id] = PlayerDTO(
                                source=source_id,
                                external_id=ev_dto.player_external_id,
                                nome=f"Player {ev_dto.player_external_id}",
                                team_external_id=ev_dto.team_external_id,
                                fetched_at=ev_dto.fetched_at,
                            )

                    for ext_pid in sorted(player_dtos_by_ext):
                        p_dto = player_dtos_by_ext[ext_pid]
                        resolved_tid = ext_team_map.get(p_dto.team_external_id or "")
                        res_p, player_ent, p_ref = self._player_resolver.resolve(
                            p_dto, team_id=resolved_tid
                        )
                        if res_p.is_ambiguous:
                            ambiguous_diags.append(
                                AmbiguousIdentityDiagnostic(
                                    source=source_id,
                                    external_id=p_dto.external_id,
                                    nome=p_dto.nome,
                                    team_id=resolved_tid,
                                    candidate_entity_ids=res_p.ambiguous_candidates,
                                    reason=res_p.reason,
                                )
                            )
                        self._repo.upsert_player(player_ent)
                        self._repo.upsert_external_ref(p_ref)
                        player_ext_to_internal[ext_pid] = player_ent.id
                        players_seen_ids.add(player_ent.id)
                        ext_refs_count += 1

                    # Lineups
                    for lu_dto in detail.lineups:
                        resolved_tid = ext_team_map.get(lu_dto.team_external_id)
                        if resolved_tid is None:
                            continue
                        titulares = tuple(
                            dict.fromkeys(
                                player_ext_to_internal[p]
                                for p in lu_dto.titulares_external_ids
                                if p in player_ext_to_internal
                            )
                        )
                        reservas = tuple(
                            dict.fromkeys(
                                player_ext_to_internal[p]
                                for p in lu_dto.reservas_external_ids
                                if p in player_ext_to_internal
                                and player_ext_to_internal[p] not in titulares
                            )
                        )
                        self._repo.upsert_lineup(
                            Lineup(
                                match_id=match_entity.id,
                                team_id=resolved_tid,
                                source=source_id,
                                fetched_at=lu_dto.fetched_at,
                                formacao=lu_dto.formacao,
                                tecnico=lu_dto.tecnico,
                                titulares=titulares,
                                reservas=reservas,
                                observed_at=lu_dto.observed_at,
                            )
                        )
                        lineups_persisted += 1

                    # PlayerAppearances (historico por partida, preservando minutos=None)
                    for app_dto in detail.appearances:
                        resolved_tid = ext_team_map.get(app_dto.team_external_id)
                        resolved_pid = player_ext_to_internal.get(app_dto.player_external_id)
                        if resolved_tid is None or resolved_pid is None:
                            continue
                        self._repo.upsert_player_appearance(
                            PlayerAppearance(
                                match_id=match_entity.id,
                                player_id=resolved_pid,
                                team_id=resolved_tid,
                                source=source_id,
                                fetched_at=app_dto.fetched_at,
                                minutos=app_dto.minutos,
                                papel=app_dto.papel,
                                observed_at=app_dto.observed_at,
                            )
                        )
                        appearances_persisted += 1

                    # TeamMatchStats
                    for ts_dto in detail.team_stats:
                        resolved_tid = ext_team_map.get(ts_dto.team_external_id)
                        if resolved_tid is None:
                            continue
                        self._repo.upsert_team_stat(
                            TeamMatchStat(
                                match_id=match_entity.id,
                                team_id=resolved_tid,
                                side=ts_dto.side,
                                metric_key=ts_dto.metric_key,
                                value=ts_dto.value,
                                source=source_id,
                                fetched_at=ts_dto.fetched_at,
                            ),
                            unit=ts_dto.unit,
                            definition_id=ts_dto.definition_id,
                        )
                        team_stats_persisted += 1

                    # PlayerMatchStats
                    for ps_dto in detail.player_stats:
                        resolved_pid = player_ext_to_internal.get(ps_dto.player_external_id)
                        if resolved_pid is None:
                            continue
                        self._repo.upsert_player_stat(
                            PlayerMatchStat(
                                match_id=match_entity.id,
                                player_id=resolved_pid,
                                metric_key=ps_dto.metric_key,
                                value=ps_dto.value,
                                source=source_id,
                                fetched_at=ps_dto.fetched_at,
                            ),
                            unit=ps_dto.unit,
                            definition_id=ps_dto.definition_id,
                        )
                        player_stats_persisted += 1

                    # MatchEvents (ID deterministico com source + match_id + source_event_id + ordem)
                    for ev_dto in detail.events:
                        ev_team_id = ext_team_map.get(ev_dto.team_external_id or "")
                        ev_player_id = player_ext_to_internal.get(ev_dto.player_external_id or "")
                        ev_id = make_deterministic_event_id(
                            source_id,
                            match_entity.id,
                            ev_dto.source_event_id,
                            ev_dto.ordem,
                        )
                        self._repo.upsert_match_event(
                            MatchEvent(
                                id=ev_id,
                                match_id=match_entity.id,
                                source_event_id=ev_dto.source_event_id,
                                source=source_id,
                                fetched_at=ev_dto.fetched_at,
                                ordem=ev_dto.ordem,
                                minuto=ev_dto.minuto,
                                tipo=ev_dto.tipo,
                                player_id=ev_player_id,
                                team_id=ev_team_id,
                                descricao=ev_dto.descricao,
                                validade=ev_dto.validade,
                                acrescimo=ev_dto.acrescimo,
                            )
                        )
                        events_persisted += 1

            # Parser de chutes integrado (quando injetado): falha/quarentena bloqueia xG sem apagar placar
            if self._shot_parser is not None and detail is not None and detail.commentary:
                parse_report = parse_and_persist_match(
                    self._repo,
                    parser=self._shot_parser,
                    match_id=match_entity.id,
                    source=source_id,
                    commentary=detail.commentary,
                )
                if parse_report.is_quarantined:
                    quarantined_matches.append((match_entity.id, parse_report.quarantine_reasons))
                else:
                    shots_persisted += len(parse_report.domain_shots)

        # Reaplica overrides versionados se houver
        if len(self._overrides) > 0:
            self._overrides.replay_to_repository(self._repo)

        return IngestReport(
            source=source_id,
            season=season,
            competition_external_id=target_comp_ext_id,
            dry_run=False,
            matches_seen=len(match_dtos),
            matches_persisted=matches_persisted,
            teams_persisted=len(teams_seen_ids),
            aliases_persisted=len(aliases_seen),
            players_persisted=len(players_seen_ids),
            appearances_persisted=appearances_persisted,
            lineups_persisted=lineups_persisted,
            team_stats_persisted=team_stats_persisted,
            player_stats_persisted=player_stats_persisted,
            events_persisted=events_persisted,
            external_refs_persisted=ext_refs_count,
            score_conflicts=tuple(score_conflicts),
            ambiguous_identities=tuple(ambiguous_diags),
            cross_source_af_status=self._af_status(),
            fallback_notes=tuple(fallback_notes),
            provenance_coverage={
                "matches_with_provenance": matches_persisted,
                "team_stats_with_provenance": team_stats_persisted,
                "player_stats_with_provenance": player_stats_persisted,
                "events_with_provenance": events_persisted,
            },
            shots_persisted=shots_persisted,
            quarantined_matches=tuple(quarantined_matches),
        )

    def reconcile_cross_source_athletes(
        self,
        athletes: Iterable[PlayerDTO],
        *,
        team_id_by_external: Mapping[str, str],
        dry_run: bool = False,
    ) -> tuple[IdentityResolution, ...]:
        """Reconcilia catalogo externo de atletas (ex.: api_futebol) contra jogadores ja ingeridos."""
        resolutions: list[IdentityResolution] = []
        for dto in athletes:
            resolved_team = team_id_by_external.get(dto.team_external_id or "")
            res, player_ent, ext_ref = self._player_resolver.resolve(dto, team_id=resolved_team)
            resolutions.append(res)
            if not dry_run:
                with self._repo.transaction():
                    self._repo.upsert_player(player_ent)
                    self._repo.upsert_external_ref(ext_ref)
        return tuple(resolutions)

    def _simulate_dry_run(
        self,
        *,
        source_id: SourceId,
        season: int,
        comp_dto: CompetitionDTO,
        match_dtos: list[MatchDTO],
        team_dtos_by_ext: Mapping[str, TeamDTO],
        fallback_notes: list[str],
    ) -> IngestReport:
        """Executa resolucao em memoria (sem qualquer escrita no SQLite)."""
        sim_teams = TeamAliasResolver(self._repo)
        sim_matches = MatchIdentityResolver(self._repo, overrides=self._overrides)
        comp_ent, _ = sim_matches.resolve_competition(comp_dto)
        conflicts: list[ScoreConflict] = []
        for dto in match_dtos:
            home_dto = team_dtos_by_ext.get(dto.home_team_external_id) or TeamDTO(
                source=source_id,
                external_id=dto.home_team_external_id,
                nome=dto.home_team_name or f"Team {dto.home_team_external_id}",
                fetched_at=dto.fetched_at,
            )
            away_dto = team_dtos_by_ext.get(dto.away_team_external_id) or TeamDTO(
                source=source_id,
                external_id=dto.away_team_external_id,
                nome=dto.away_team_name or f"Team {dto.away_team_external_id}",
                fetched_at=dto.fetched_at,
            )
            h_team, _, _ = sim_teams.resolve_team_dto(home_dto)
            a_team, _, _ = sim_teams.resolve_team_dto(away_dto)
            m_res, _ = sim_matches.resolve_match(
                dto,
                competition_id=comp_ent.id,
                home_team_id=h_team.id,
                away_team_id=a_team.id,
            )
            existing = self._repo.get_match(m_res.match_id) or m_res.existing_match
            _, conflict = self._reconcile_match_record(
                match_id=m_res.match_id,
                competition_id=comp_ent.id,
                home_team_id=h_team.id,
                away_team_id=a_team.id,
                dto=dto,
                existing=existing,
            )
            if conflict is not None:
                conflicts.append(conflict)

        return IngestReport(
            source=source_id,
            season=season,
            competition_external_id=comp_dto.external_id,
            dry_run=True,
            matches_seen=len(match_dtos),
            matches_persisted=0,
            teams_persisted=0,
            aliases_persisted=0,
            players_persisted=0,
            appearances_persisted=0,
            lineups_persisted=0,
            team_stats_persisted=0,
            player_stats_persisted=0,
            events_persisted=0,
            external_refs_persisted=0,
            score_conflicts=tuple(conflicts),
            ambiguous_identities=(),
            cross_source_af_status=self._af_status(),
            fallback_notes=tuple(fallback_notes),
            provenance_coverage={},
        )

    def _empty_report(
        self,
        source_id: SourceId,
        season: int,
        competition_id: str | None,
        dry_run: bool,
        fallback_notes: list[str],
    ) -> IngestReport:
        return IngestReport(
            source=source_id,
            season=season,
            competition_external_id=competition_id,
            dry_run=dry_run,
            matches_seen=0,
            matches_persisted=0,
            teams_persisted=0,
            aliases_persisted=0,
            players_persisted=0,
            appearances_persisted=0,
            lineups_persisted=0,
            team_stats_persisted=0,
            player_stats_persisted=0,
            events_persisted=0,
            external_refs_persisted=0,
            cross_source_af_status=self._af_status(),
            fallback_notes=tuple(fallback_notes),
            provenance_coverage={},
        )


__all__ = [
    "AmbiguousIdentityDiagnostic",
    "IngestOrchestrator",
    "IngestReport",
    "ScoreConflict",
]
