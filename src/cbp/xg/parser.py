"""Parser de chutes do commentary ESPN com correlacao VAR e reconciliacao por lado (R08).

Regras estritas (PLANO §4.1.1, §9, §10 portao 1 e R08):
- Extrai chutes preservando `source_event_id` e `ordem` (dois eventos no mesmo minuto
  permanecem distintos e ordenados).
- Resolve times via `TeamAliasResolver` e atletas via `PlayerIdentityResolver`.
- Correlaciona `GOAL OVERTURNED BY VAR` (e decisoes `No Goal`) ao evento original por
  ordem/jogador/time e invalida o chute original (`var_overturned=True`, `validade=ANNULLED`,
  `annulled_by_event_id=<var_id>`). Decisao VAR sem vinculo seguro ou ambigua entra em
  **quarentena** com motivo explicito (nunca descartar silenciosamente).
- Gol contra (`Own Goal by X, Team.`) credita gol de placar ao time **beneficiario**
  (adversario), e e EXCLUIDO da amostra de chutes ofensivos convencionais.
- Disputa de penaltis (shootout) e excluida dos chutes e do placar regular.
- Zona ausente permanece `None` em `ParsedShot` (e `ShotZone.UNKNOWN` ao materializar `Shot`).
- Reconciliacao **por lado** (mandante e visitante independentemente):
  1. Gols validos (incluindo gols contra a favor) == placar oficial da partida (e eventos de gol).
  2. Diferenca de chutes convencionais vs `boxscore.totalShots` <= `shot_tolerance` (padrao 2).
  Erro por lado gera quarentena mesmo quando o total global coincide!
- Quarentena bloqueia derivados xG (grava `parser_runs.status='quarantined'` com motivo e
  nao persiste chutes para treino de xG), preservando intactos placar e boxscore da partida.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal

from cbp.domain import (
    BodyKind,
    MatchEvent,
    MatchEventType,
    MatchSide,
    Player,
    Shot,
    ShotResult,
    ShotZone,
    SourceId,
    ValidityStatus,
    validate_source_id,
)
from cbp.mapping.identity import (
    names_exact_match,
    names_surname_or_prefix_match,
)
from cbp.mapping.team_alias import TeamAliasResolver, canonical_team_slug, normalize_text
from cbp.sources.dtos import CommentaryEntryDTO
from cbp.store.repository import ParserVersionRecord, StoreRepository
from cbp.store.schema import make_deterministic_shot_id
from cbp.xg.patterns import (
    is_shootout_end,
    is_shootout_play_type,
    is_shootout_start,
    match_var_decision,
    parse_shot_text,
)

PARSER_VERSION = "1.0.0"
DEFAULT_SHOT_TOLERANCE = 2
_VAR_MAX_MINUTE_GAP = 10
_VAR_MAX_ORDER_LOOKBACK = 20


@dataclass(frozen=True, slots=True)
class ParsedShot:
    """Chute ou gol contra extraido do commentary, preservando zone=None quando ausente."""

    shot_id: str
    match_id: str
    source: SourceId
    source_event_id: str
    ordem: int
    fetched_at: datetime
    team_id: str | None
    beneficiary_team_id: str | None
    player_id: str | None
    raw_player_name: str | None
    raw_team_name: str | None
    minuto: int | None
    acrescimo: int | None
    result: ShotResult
    zone: ShotZone | None
    body_kind: BodyKind
    assisted: bool
    is_penalty: bool
    is_own_goal: bool
    var_overturned: bool
    validade: ValidityStatus
    annulled_by_event_id: str | None
    distance_hint: str | None
    raw_text: str

    def to_domain_shot(self) -> Shot:
        """Materializa entidade de dominio Shot (requer team_id resolvido)."""
        if not self.team_id:
            raise ValueError(f"Shot '{self.shot_id}' sem team_id resolvido.")
        return Shot(
            shot_id=self.shot_id,
            match_id=self.match_id,
            source=self.source,
            source_event_id=self.source_event_id,
            ordem=self.ordem,
            fetched_at=self.fetched_at,
            team_id=self.team_id,
            player_id=self.player_id,
            minuto=self.minuto,
            result=self.result,
            zone=self.zone if self.zone is not None else ShotZone.UNKNOWN,
            body_kind=self.body_kind,
            assisted=self.assisted,
            is_penalty=self.is_penalty,
            var_overturned=self.var_overturned,
            xg_shot=None,
            validade=self.validade,
            acrescimo=self.acrescimo,
            annulled_by_event_id=self.annulled_by_event_id,
            distance_hint=self.distance_hint,
        )


@dataclass(frozen=True, slots=True)
class VarCorrelationRecord:
    """Registro auditavel da correlacao entre decisao VAR e o evento original."""

    var_source_event_id: str
    var_ordem: int
    var_minuto: int | None
    target_shot_id: str | None
    target_source_event_id: str | None
    status: Literal["correlated", "ambiguous", "unlinked"]
    reason: str


@dataclass(frozen=True, slots=True)
class SideReconciliation:
    """Reconciliacao independente por lado (mandante ou visitante)."""

    side: MatchSide
    team_id: str
    expected_goals: int | None
    parsed_goals: int
    expected_total_shots: int | None
    parsed_conventional_shots: int
    own_goals_for: int
    own_goals_against: int
    shot_diff: int | None
    goals_ok: bool
    shots_ok: bool


@dataclass(frozen=True, slots=True)
class MatchParseReport:
    """Relatorio completo de parsing, correlacao VAR e reconciliacao por partida."""

    match_id: str
    source: SourceId
    parser_version: str
    status: Literal["ok", "quarantined"]
    quarantine_reasons: tuple[str, ...]
    parsed_shots: tuple[ParsedShot, ...]
    offensive_shots: tuple[ParsedShot, ...]
    domain_shots: tuple[Shot, ...]
    var_correlations: tuple[VarCorrelationRecord, ...]
    home_reconciliation: SideReconciliation
    away_reconciliation: SideReconciliation
    header_goals_ok: bool
    shootout_excluded_count: int
    missing_zone_count: int
    unresolved_team_count: int
    commentary_count: int

    @property
    def is_quarantined(self) -> bool:
        return self.status == "quarantined"


class CommentaryShotParser:
    """Parser deterministico de chutes com reconciliacao obrigatoria por lado (R08)."""

    def __init__(
        self,
        *,
        team_resolver: TeamAliasResolver | None = None,
        shot_tolerance: int = DEFAULT_SHOT_TOLERANCE,
        parser_version: str = PARSER_VERSION,
    ) -> None:
        self._team_resolver = team_resolver or TeamAliasResolver()
        self._shot_tolerance = int(shot_tolerance)
        self._parser_version = parser_version

    @property
    def parser_version(self) -> str:
        return self._parser_version

    def _resolve_team_for_match(
        self,
        *,
        source: SourceId,
        raw_team_name: str | None,
        team_external_id: str | None,
        home_team_id: str,
        away_team_id: str,
        home_names: Iterable[str],
        away_names: Iterable[str],
        external_to_internal_team: Mapping[str, str] | None = None,
    ) -> str | None:
        """Resolve time do commentary para home_team_id ou away_team_id usando aliases."""
        if team_external_id and external_to_internal_team:
            mapped = external_to_internal_team.get(team_external_id)
            if mapped in {home_team_id, away_team_id}:
                return mapped

        if not raw_team_name:
            return None

        # 1. TeamAliasResolver (persisted + canonical aliases)
        via_resolver = self._team_resolver.resolve_alias(source, raw_team_name)
        if via_resolver in {home_team_id, away_team_id}:
            return via_resolver

        # 2. Match direto via canonical_team_slug / normalize_text contra nomes dos 2 times da partida
        raw_norm = normalize_text(raw_team_name)
        raw_slug = canonical_team_slug(raw_team_name)

        home_norms = {normalize_text(n) for n in home_names if n}
        away_norms = {normalize_text(n) for n in away_names if n}
        home_slugs = {canonical_team_slug(n) for n in home_names if n}
        away_slugs = {canonical_team_slug(n) for n in away_names if n}

        matches_home = raw_norm in home_norms or raw_slug in home_slugs
        matches_away = raw_norm in away_norms or raw_slug in away_slugs
        if matches_home and not matches_away:
            return home_team_id
        if matches_away and not matches_home:
            return away_team_id
        return None

    def _resolve_player_for_match(
        self,
        *,
        raw_player_name: str | None,
        player_external_id: str | None,
        team_id: str | None,
        players_by_team: Mapping[str, Iterable[Player]] | None,
        external_to_internal_player: Mapping[str, str] | None = None,
    ) -> str | None:
        """Resolve jogador do commentary para player_id interno (candidato unico no time)."""
        if player_external_id and external_to_internal_player:
            mapped = external_to_internal_player.get(player_external_id)
            if mapped:
                return mapped
        if not raw_player_name or not team_id or not players_by_team:
            return None

        team_players = list(players_by_team.get(team_id, ()))
        exact = [
            p
            for p in team_players
            if names_exact_match((raw_player_name,), (p.nome, p.nome_popular))
        ]
        if len(exact) == 1:
            return exact[0].id
        if len(exact) > 1:
            return None  # ambiguo no mesmo time

        surname = [
            p
            for p in team_players
            if names_surname_or_prefix_match((raw_player_name,), (p.nome, p.nome_popular))
        ]
        if len(surname) == 1:
            return surname[0].id
        return None

    def _correlate_var_overturn(
        self,
        *,
        shots: list[ParsedShot],
        var_source_event_id: str,
        var_ordem: int,
        var_minuto: int | None,
        var_player: str | None,
        var_team_id: str | None,
    ) -> tuple[VarCorrelationRecord, int | None]:
        """Correlaciona decisao VAR ao gol anterior por ordem, jogador, time e proximidade."""
        candidates: list[int] = []
        for idx, shot in enumerate(shots):
            if shot.validade is not ValidityStatus.VALID:
                continue
            if shot.result not in {ShotResult.GOAL, ShotResult.OWN_GOAL}:
                continue
            if shot.ordem >= var_ordem:
                continue
            if var_minuto is not None and shot.minuto is not None:
                gap = var_minuto - shot.minuto
                if gap < 0 or gap > _VAR_MAX_MINUTE_GAP:
                    continue
            if (var_ordem - shot.ordem) > _VAR_MAX_ORDER_LOOKBACK:
                continue
            candidates.append(idx)

        if not candidates:
            return (
                VarCorrelationRecord(
                    var_source_event_id=var_source_event_id,
                    var_ordem=var_ordem,
                    var_minuto=var_minuto,
                    target_shot_id=None,
                    target_source_event_id=None,
                    status="unlinked",
                    reason="var_overturned_without_target_event",
                ),
                None,
            )

        filtered = list(candidates)
        if var_team_id is not None:
            by_team = [
                i
                for i in filtered
                if (
                    shots[i].beneficiary_team_id == var_team_id
                    if shots[i].is_own_goal
                    else shots[i].team_id == var_team_id
                )
            ]
            if by_team:
                filtered = by_team
            else:
                return (
                    VarCorrelationRecord(
                        var_source_event_id=var_source_event_id,
                        var_ordem=var_ordem,
                        var_minuto=var_minuto,
                        target_shot_id=None,
                        target_source_event_id=None,
                        status="unlinked",
                        reason="var_overturned_team_mismatch",
                    ),
                    None,
                )

        if var_player is not None:
            by_player = [
                i
                for i in filtered
                if shots[i].raw_player_name
                and (
                    names_exact_match((var_player,), (shots[i].raw_player_name,))
                    or names_surname_or_prefix_match((var_player,), (shots[i].raw_player_name,))
                )
            ]
            if by_player:
                filtered = by_player
            else:
                return (
                    VarCorrelationRecord(
                        var_source_event_id=var_source_event_id,
                        var_ordem=var_ordem,
                        var_minuto=var_minuto,
                        target_shot_id=None,
                        target_source_event_id=None,
                        status="unlinked",
                        reason="var_overturned_player_mismatch",
                    ),
                    None,
                )

        if len(filtered) == 1:
            target_idx = filtered[0]
            target = shots[target_idx]
            return (
                VarCorrelationRecord(
                    var_source_event_id=var_source_event_id,
                    var_ordem=var_ordem,
                    var_minuto=var_minuto,
                    target_shot_id=target.shot_id,
                    target_source_event_id=target.source_event_id,
                    status="correlated",
                    reason="correlated_by_order_and_context",
                ),
                target_idx,
            )

        return (
            VarCorrelationRecord(
                var_source_event_id=var_source_event_id,
                var_ordem=var_ordem,
                var_minuto=var_minuto,
                target_shot_id=None,
                target_source_event_id=None,
                status="ambiguous",
                reason=f"var_overturned_ambiguous_target:{len(filtered)}_candidates",
            ),
            None,
        )

    def parse_match(
        self,
        *,
        match_id: str,
        source: str | SourceId,
        commentary: Iterable[CommentaryEntryDTO],
        home_team_id: str,
        away_team_id: str,
        home_team_names: Iterable[str],
        away_team_names: Iterable[str],
        expected_home_goals: int | None,
        expected_away_goals: int | None,
        expected_home_shots: int | None = None,
        expected_away_shots: int | None = None,
        header_events: Iterable[MatchEvent] | None = None,
        players_by_team: Mapping[str, Iterable[Player]] | None = None,
        external_to_internal_team: Mapping[str, str] | None = None,
        external_to_internal_player: Mapping[str, str] | None = None,
    ) -> MatchParseReport:
        """Executa parsing, correlacao VAR e reconciliacao por lado para uma partida."""
        source_id = validate_source_id(source)
        ordered_entries = sorted(
            commentary,
            key=lambda c: (c.ordem, c.minuto if c.minuto is not None else -1, c.source_event_id),
        )
        home_names_tuple = tuple(home_team_names)
        away_names_tuple = tuple(away_team_names)

        quarantine_reasons: list[str] = []
        parsed_shots: list[ParsedShot] = []
        var_correlations: list[VarCorrelationRecord] = []
        seen_source_event_ids: set[str] = set()
        in_shootout = False
        shootout_excluded = 0
        unresolved_team_count = 0

        if not ordered_entries:
            quarantine_reasons.append("no_commentary_available")

        for entry in ordered_entries:
            text = entry.text.strip()
            if is_shootout_start(text):
                in_shootout = True
                continue
            if is_shootout_end(text):
                in_shootout = False
                continue

            if in_shootout or is_shootout_play_type(entry.play_type):
                if parse_shot_text(text, play_type=entry.play_type) is not None:
                    shootout_excluded += 1
                continue

            # 1. Decisoes VAR
            var_match = match_var_decision(text)
            if var_match is not None:
                if var_match.kind == "overturned":
                    var_team_id = self._resolve_team_for_match(
                        source=source_id,
                        raw_team_name=var_match.team_name,
                        team_external_id=entry.team_external_id,
                        home_team_id=home_team_id,
                        away_team_id=away_team_id,
                        home_names=home_names_tuple,
                        away_names=away_names_tuple,
                        external_to_internal_team=external_to_internal_team,
                    )
                    corr, target_idx = self._correlate_var_overturn(
                        shots=parsed_shots,
                        var_source_event_id=entry.source_event_id,
                        var_ordem=entry.ordem,
                        var_minuto=entry.minuto,
                        var_player=var_match.player_name,
                        var_team_id=var_team_id,
                    )
                    var_correlations.append(corr)
                    if target_idx is not None:
                        orig = parsed_shots[target_idx]
                        parsed_shots[target_idx] = replace(
                            orig,
                            var_overturned=True,
                            validade=ValidityStatus.ANNULLED,
                            annulled_by_event_id=entry.source_event_id,
                        )
                    else:
                        quarantine_reasons.append(corr.reason)
                continue

            # 2. Chutes e gols contra
            shot_match = parse_shot_text(text, play_type=entry.play_type)
            if shot_match is None:
                continue

            # Impede duplicacao por comentario repetido com mesmo source_event_id
            if entry.source_event_id in seen_source_event_ids:
                continue
            seen_source_event_ids.add(entry.source_event_id)

            resolved_team_id = self._resolve_team_for_match(
                source=source_id,
                raw_team_name=shot_match.team_name,
                team_external_id=entry.team_external_id,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                home_names=home_names_tuple,
                away_names=away_names_tuple,
                external_to_internal_team=external_to_internal_team,
            )
            if resolved_team_id is None:
                unresolved_team_count += 1

            beneficiary_team_id: str | None = None
            if shot_match.is_own_goal and resolved_team_id is not None:
                beneficiary_team_id = (
                    away_team_id if resolved_team_id == home_team_id else home_team_id
                )

            resolved_player_id = self._resolve_player_for_match(
                raw_player_name=shot_match.player_name,
                player_external_id=entry.player_external_id,
                team_id=resolved_team_id,
                players_by_team=players_by_team,
                external_to_internal_player=external_to_internal_player,
            )

            shot_id = make_deterministic_shot_id(
                source_id, match_id, entry.source_event_id, entry.ordem
            )
            parsed_shots.append(
                ParsedShot(
                    shot_id=shot_id,
                    match_id=match_id,
                    source=source_id,
                    source_event_id=entry.source_event_id,
                    ordem=entry.ordem,
                    fetched_at=entry.fetched_at,
                    team_id=resolved_team_id,
                    beneficiary_team_id=beneficiary_team_id,
                    player_id=resolved_player_id,
                    raw_player_name=shot_match.player_name,
                    raw_team_name=shot_match.team_name,
                    minuto=entry.minuto,
                    acrescimo=entry.acrescimo,
                    result=shot_match.result,
                    zone=shot_match.zone,
                    body_kind=shot_match.body_kind,
                    assisted=shot_match.assisted,
                    is_penalty=shot_match.is_penalty,
                    is_own_goal=shot_match.is_own_goal,
                    var_overturned=False,
                    validade=ValidityStatus.VALID,
                    annulled_by_event_id=None,
                    distance_hint=shot_match.distance_hint,
                    raw_text=text,
                )
            )

        if unresolved_team_count > 0:
            quarantine_reasons.append(f"unresolved_team_alias:{unresolved_team_count}")

        # 3. Reconciliacao independente por lado (mandante e visitante)
        def _reconcile_side(
            side: MatchSide,
            team_id: str,
            exp_goals: int | None,
            exp_shots: int | None,
        ) -> SideReconciliation:
            valid_conv_goals = sum(
                1
                for s in parsed_shots
                if s.validade is ValidityStatus.VALID
                and not s.is_own_goal
                and s.result is ShotResult.GOAL
                and s.team_id == team_id
            )
            og_for = sum(
                1
                for s in parsed_shots
                if s.validade is ValidityStatus.VALID
                and s.is_own_goal
                and s.beneficiary_team_id == team_id
            )
            og_against = sum(
                1
                for s in parsed_shots
                if s.validade is ValidityStatus.VALID
                and s.is_own_goal
                and s.team_id == team_id
            )
            total_parsed_goals = valid_conv_goals + og_for
            conv_shots = sum(
                1
                for s in parsed_shots
                if s.validade is ValidityStatus.VALID
                and not s.is_own_goal
                and s.team_id == team_id
            )
            goals_ok = True if exp_goals is None else (total_parsed_goals == exp_goals)
            if not goals_ok:
                quarantine_reasons.append(
                    f"goal_mismatch_{side.value}:parsed={total_parsed_goals},expected={exp_goals}"
                )
            shot_diff = None if exp_shots is None else abs(conv_shots - exp_shots)
            shots_ok = True if shot_diff is None else (shot_diff <= self._shot_tolerance)
            if not shots_ok:
                quarantine_reasons.append(
                    f"shot_mismatch_{side.value}:parsed={conv_shots},expected={exp_shots},tol={self._shot_tolerance}"
                )
            return SideReconciliation(
                side=side,
                team_id=team_id,
                expected_goals=exp_goals,
                parsed_goals=total_parsed_goals,
                expected_total_shots=exp_shots,
                parsed_conventional_shots=conv_shots,
                own_goals_for=og_for,
                own_goals_against=og_against,
                shot_diff=shot_diff,
                goals_ok=goals_ok,
                shots_ok=shots_ok,
            )

        home_rec = _reconcile_side(
            MatchSide.HOME, home_team_id, expected_home_goals, expected_home_shots
        )
        away_rec = _reconcile_side(
            MatchSide.AWAY, away_team_id, expected_away_goals, expected_away_shots
        )

        # 4. Reconciliacao opcional contra eventos de gol do header
        header_goals_ok = True
        if header_events is not None:
            header_goal_types = {
                MatchEventType.GOAL,
                MatchEventType.OWN_GOAL,
                MatchEventType.PENALTY_GOAL,
            }
            valid_header_goals = sum(
                1
                for ev in header_events
                if ev.validade is ValidityStatus.VALID and ev.tipo in header_goal_types
            )
            parsed_total_goals = home_rec.parsed_goals + away_rec.parsed_goals
            if valid_header_goals != parsed_total_goals:
                header_goals_ok = False
                quarantine_reasons.append(
                    f"header_events_goal_mismatch:parsed={parsed_total_goals},header={valid_header_goals}"
                )

        offensive_shots = tuple(
            s
            for s in parsed_shots
            if s.validade is ValidityStatus.VALID and not s.is_own_goal
        )
        missing_zone_count = sum(1 for s in offensive_shots if s.zone is None)

        status: Literal["ok", "quarantined"] = "quarantined" if quarantine_reasons else "ok"
        domain_shots: tuple[Shot, ...] = (
            tuple(s.to_domain_shot() for s in parsed_shots if s.team_id is not None)
            if status == "ok"
            else ()
        )

        return MatchParseReport(
            match_id=match_id,
            source=source_id,
            parser_version=self._parser_version,
            status=status,
            quarantine_reasons=tuple(quarantine_reasons),
            parsed_shots=tuple(parsed_shots),
            offensive_shots=offensive_shots,
            domain_shots=domain_shots,
            var_correlations=tuple(var_correlations),
            home_reconciliation=home_rec,
            away_reconciliation=away_rec,
            header_goals_ok=header_goals_ok,
            shootout_excluded_count=shootout_excluded,
            missing_zone_count=missing_zone_count,
            unresolved_team_count=unresolved_team_count,
            commentary_count=len(ordered_entries),
        )


def parse_and_persist_match(
    repository: StoreRepository,
    *,
    parser: CommentaryShotParser,
    match_id: str,
    source: str | SourceId,
    commentary: Iterable[CommentaryEntryDTO],
    raw_snapshot_id: int | None = None,
    processed_at: datetime | None = None,
) -> MatchParseReport:
    """Executa parsing/reconciliacao e persiste via `StoreRepository.reprocess_match_parser`.

    - Se `status == 'ok'`, grava `shots` e registra `parser_runs.status = 'ok'`.
    - Se `status == 'quarantined'`, remove/bloqueia derivados de `shots` (`shots=()`) e
      registra `parser_runs.status = 'quarantined'` com os motivos em `notes`, mantendo
      intactos placar e estatisticas de boxscore na tabela `matches`/`match_stats`.
    - Reexecucao e 100% idempotente (nao duplica chutes).
    """
    source_id = validate_source_id(source)
    match = repository.get_match(match_id)
    if match is None:
        raise ValueError(f"Partida '{match_id}' nao encontrada no StoreRepository.")

    home_team = repository.get_team(match.mandante_id)
    away_team = repository.get_team(match.visitante_id)
    if home_team is None or away_team is None:
        raise ValueError(f"Times da partida '{match_id}' nao encontrados no StoreRepository.")

    home_aliases = [a.alias_normalizado for a in repository.list_team_aliases(team_id=home_team.id)]
    away_aliases = [a.alias_normalizado for a in repository.list_team_aliases(team_id=away_team.id)]
    home_names = [n for n in (home_team.nome, home_team.nome_popular, *home_aliases) if n]
    away_names = [n for n in (away_team.nome, away_team.nome_popular, *away_aliases) if n]

    # Boxscore totalShots por lado (para reconciliacao por lado)
    team_stats = repository.list_team_stats(match_id=match_id, metric_key="shots_total", source=source_id)
    expected_home_shots: int | None = None
    expected_away_shots: int | None = None
    for st in team_stats:
        if st.team_id == home_team.id:
            expected_home_shots = int(round(st.value))
        elif st.team_id == away_team.id:
            expected_away_shots = int(round(st.value))

    # Jogadores que participaram desta partida agrupados por time
    appearances = repository.list_player_appearances(match_id=match_id)
    players_by_team: dict[str, list[Player]] = {home_team.id: [], away_team.id: []}
    for app in appearances:
        player = repository.get_player(app.player_id)
        if player is not None:
            players_by_team.setdefault(app.team_id, []).append(player)

    report = parser.parse_match(
        match_id=match_id,
        source=source_id,
        commentary=commentary,
        home_team_id=home_team.id,
        away_team_id=away_team.id,
        home_team_names=home_names,
        away_team_names=away_names,
        expected_home_goals=match.placar_m,
        expected_away_goals=match.placar_v,
        expected_home_shots=expected_home_shots,
        expected_away_shots=expected_away_shots,
        players_by_team=players_by_team,
    )

    now = processed_at or datetime.now(timezone.utc)
    if repository.get_parser_version(parser.parser_version) is None:
        repository.register_parser_version(
            ParserVersionRecord(
                version=parser.parser_version,
                created_at=now,
                description="CommentaryShotParser com correlacao VAR e reconciliacao por lado (R08)",
            )
        )

    notes_payload = json.dumps(
        {
            "quarantine_reasons": list(report.quarantine_reasons),
            "home_shots": report.home_reconciliation.parsed_conventional_shots,
            "away_shots": report.away_reconciliation.parsed_conventional_shots,
            "home_goals": report.home_reconciliation.parsed_goals,
            "away_goals": report.away_reconciliation.parsed_goals,
            "missing_zones": report.missing_zone_count,
            "shootout_excluded": report.shootout_excluded_count,
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    repository.reprocess_match_parser(
        match_id=match_id,
        source=source_id,
        parser_version=parser.parser_version,
        shots=report.domain_shots,
        raw_snapshot_id=raw_snapshot_id,
        status=report.status,
        notes=notes_payload,
        processed_at=now,
    )
    return report


__all__ = [
    "CommentaryShotParser",
    "DEFAULT_SHOT_TOLERANCE",
    "MatchParseReport",
    "PARSER_VERSION",
    "ParsedShot",
    "SideReconciliation",
    "VarCorrelationRecord",
    "parse_and_persist_match",
]
