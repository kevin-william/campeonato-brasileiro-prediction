"""Resolvedores de identidade de atletas, competicoes e partidas entre fontes (PLANO §2.4, R07).

Regras estritas de resolucao de atletas (avaliadas na ordem 1.00 -> 0.95 -> 0.85):
0. Override manual versionado (OverrideRegistry) -> 1.00 (MANUAL_OVERRIDE).
1. ExternalRef ja persistida para (source, external_id) -> 1.00 (EXACT_ID).
2. Nome normalizado identico + mesmo time + candidato unico -> 1.00 (EXACT_NAME_TEAM).
   Homônimos no mesmo time sao ambiguos e NUNCA recebem desempate arbitrario.
3. Sobrenome/prefixo + mesmo time + atributos concordantes presentes NAS DUAS fontes
   (sem conflito de atributos) + candidato unico -> 0.95 (SURNAME_TEAM_ATTRS).
   Atributo ausente (None) NUNCA conta como concordancia.
4. Sobrenome/prefixo + mesmo time + candidato unico -> 0.85 (SURNAME_TEAM).
   Ambiguidade no mesmo time exige override manual, nunca escolha arbitraria.
5. Sem par -> aloca ID interno deterministico estavel para a entidade conhecida da fonte,
   sem inventar equivalencia cruzada entre fontes.

Regras estritas de resolucao de partidas (R07):
- Por ExternalRef ou chave composta verificada (competition_id, season, home_team_id,
  away_team_id, data_hora UTC com tolerancia explicita).
- Mandante e visitante sao ordenados: confrontos invertidos (A x B vs B x A) nunca colidem.
- Rodada isolada nunca identifica partida adiada; adiamentos exigem mesmos times na
  mesma competicao/temporada dentro da janela de adiamento explicita.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from cbp.domain import (
    Competition,
    CompetitionType,
    EntityType,
    ExternalRef,
    IdentityMethod,
    Match,
    MatchStatus,
    Player,
    SourceId,
    validate_source_id,
)
from cbp.mapping.overrides import OverrideRegistry
from cbp.mapping.team_alias import normalize_text
from cbp.sources.dtos import CompetitionDTO, MatchDTO, PlayerDTO
from cbp.store.repository import StoreRepository

_NAME_STOPWORDS = frozenset({"da", "de", "do", "dos", "das", "e", "del", "la"})

_POSITION_FAMILY: dict[str, str] = {
    "g": "GK",
    "gk": "GK",
    "goalkeeper": "GK",
    "goleiro": "GK",
    "d": "DF",
    "df": "DF",
    "def": "DF",
    "defender": "DF",
    "zagueiro": "DF",
    "lateral": "DF",
    "lateral direito": "DF",
    "lateral esquerdo": "DF",
    "m": "MF",
    "mf": "MF",
    "mid": "MF",
    "midfielder": "MF",
    "meia": "MF",
    "volante": "MF",
    "meio campo": "MF",
    "f": "FW",
    "fw": "FW",
    "fwd": "FW",
    "forward": "FW",
    "striker": "FW",
    "atacante": "FW",
    "ponta": "FW",
}


def normalize_position(raw: str | None) -> str | None:
    if not raw:
        return None
    norm = normalize_text(raw)
    if not norm:
        return None
    return _POSITION_FAMILY.get(norm, norm.upper())


def _significant_tokens(name: str) -> tuple[str, ...]:
    tokens = [tok for tok in normalize_text(name).split() if tok and tok not in _NAME_STOPWORDS]
    return tuple(tokens)


def names_exact_match(a_names: Iterable[str | None], b_names: Iterable[str | None]) -> bool:
    """True se qualquer nome normalizado nao vazio coincidir exatamente."""
    set_a = {normalize_text(n) for n in a_names if n and normalize_text(n)}
    set_b = {normalize_text(n) for n in b_names if n and normalize_text(n)}
    return bool(set_a & set_b)


def names_surname_or_prefix_match(
    a_names: Iterable[str | None],
    b_names: Iterable[str | None],
) -> bool:
    """Detecta casamento por sobrenome, prefixo ou primeiro+ultimo nome (PLANO §2.4).

    Cobre casos verificados:
    - `Junior Alonso` <-> `Alonso` (sufixo/sobrenome)
    - `Alan Franco` <-> `Franco` (sufixo/sobrenome)
    - `Jose Manuel Lopez` <-> `Jose Lopez` (subsequencia primeiro + ultimo)
    - `Tomas Cuello` <-> `Cuello` (sobrenome)
    - `Agustin Giay` <-> `Giay` (sobrenome)
    - `Luighi Hanri` <-> `Luighi` (prefixo)
    - `Riquelme` <-> `Riquelme Fillipi` (prefixo)
    """
    toks_a = [_significant_tokens(n) for n in a_names if n]
    toks_b = [_significant_tokens(n) for n in b_names if n]
    for ta in toks_a:
        if not ta:
            continue
        for tb in toks_b:
            if not tb or ta == tb:
                continue
            shorter, longer = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
            if len(shorter) == 1:
                tok = shorter[0]
                if len(tok) >= 3 and (tok == longer[0] or tok == longer[-1]):
                    return True
            else:
                # Subsequencia preservando ordem e ancorada no primeiro ou ultimo token
                it = iter(longer)
                if all(tok in it for tok in shorter) and (
                    shorter[0] == longer[0] or shorter[-1] == longer[-1]
                ):
                    return True
    return False


@dataclass(frozen=True, slots=True)
class PlayerProfile:
    """Perfil de atleta usado na resolucao de identidade dentro de um time."""

    entity_id: str
    nome: str
    team_ids: frozenset[str]
    nome_popular: str | None = None
    data_nascimento: date | None = None
    altura: float | None = None
    peso: float | None = None
    nacionalidade: str | None = None
    posicao: str | None = None
    numero_camisa: int | None = None


@dataclass(frozen=True, slots=True)
class IdentityResolution:
    """Resultado auditavel da resolucao de identidade de um atleta."""

    entity_id: str
    matched_existing: bool
    method: IdentityMethod
    confidence: float
    ambiguous_candidates: tuple[str, ...] = ()
    override_applied: bool = False
    reason: str = ""

    @property
    def is_ambiguous(self) -> bool:
        return bool(self.ambiguous_candidates)


def _compare_attributes(incoming: PlayerDTO, candidate: PlayerProfile) -> tuple[int, int]:
    """Compara apenas atributos presentes em AMBAS as fontes.

    Retorna `(concordant_count, hard_conflict_count)`.
    Atributo ausente (None) em qualquer lado NUNCA conta como concordancia.
    """
    concordant = 0
    conflicts = 0

    if incoming.data_nascimento is not None and candidate.data_nascimento is not None:
        if incoming.data_nascimento == candidate.data_nascimento:
            concordant += 1
        else:
            conflicts += 1

    in_pos = normalize_position(incoming.posicao)
    cand_pos = normalize_position(candidate.posicao)
    if in_pos is not None and cand_pos is not None:
        if in_pos == cand_pos:
            concordant += 1
        else:
            conflicts += 1

    in_nat = normalize_text(incoming.nacionalidade) if incoming.nacionalidade else None
    cand_nat = normalize_text(candidate.nacionalidade) if candidate.nacionalidade else None
    if in_nat and cand_nat:
        if in_nat == cand_nat:
            concordant += 1
        else:
            conflicts += 1

    if incoming.altura is not None and candidate.altura is not None:
        if abs(incoming.altura - candidate.altura) <= 2.0:
            concordant += 1
        else:
            conflicts += 1

    if incoming.peso is not None and candidate.peso is not None:
        if abs(incoming.peso - candidate.peso) <= 3.0:
            concordant += 1
        else:
            conflicts += 1

    if incoming.numero_camisa is not None and candidate.numero_camisa is not None:
        if incoming.numero_camisa == candidate.numero_camisa:
            concordant += 1
        else:
            conflicts += 1

    return concordant, conflicts


def make_stable_player_id(source: str | SourceId, external_id: str) -> str:
    """Aloca ID interno deterministico e estavel para atleta novo sem inventar equivalencia."""
    source_id = validate_source_id(source)
    digest = hashlib.sha256(f"player:{source_id}:{external_id.strip()}".encode("utf-8")).hexdigest()[:12]
    return f"player_{digest}"


def make_stable_competition_id(nome: str, season: int, source: str | SourceId, external_id: str) -> str:
    norm = normalize_text(nome)
    if "brasileir" in norm and ("serie a" in norm or "bra 1" in norm or "primeira" in norm):
        return f"comp_bra_serie_a_{season}"
    slug = norm.replace(" ", "_")[:32] if norm else str(validate_source_id(source))
    return f"comp_{slug}_{season}"


def make_stable_match_id(
    competition_id: str,
    season: int,
    home_team_id: str,
    away_team_id: str,
    data_hora: datetime | None,
    source: str | SourceId,
    external_id: str,
) -> str:
    date_part = data_hora.astimezone(timezone.utc).strftime("%Y%m%d") if data_hora else "tbd"
    key = f"{competition_id}|{season}|{home_team_id}|{away_team_id}|{date_part}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"match_{season}_{digest}"


class PlayerIdentityResolver:
    """Resolvedor de identidade de atletas seguindo estritamente 1.00 -> 0.95 -> 0.85 (R07)."""

    def __init__(
        self,
        repository: StoreRepository | None = None,
        overrides: OverrideRegistry | None = None,
    ) -> None:
        self._overrides = overrides or OverrideRegistry()
        self._refs: dict[tuple[SourceId, str], ExternalRef] = {}
        self._profiles: dict[str, PlayerProfile] = {}
        self._by_team: dict[str, set[str]] = {}
        if repository is not None:
            self.load_from_repository(repository)

    def load_from_repository(self, repository: StoreRepository) -> None:
        """Indexa jogadores, participacoes historicas (time por partida) e ExternalRefs do SQLite."""
        teams_by_player: dict[str, set[str]] = {}
        for app in repository.list_player_appearances():
            teams_by_player.setdefault(app.player_id, set()).add(app.team_id)

        for player in repository.list_players():
            tids = frozenset(teams_by_player.get(player.id, ()))
            self.register_profile(
                PlayerProfile(
                    entity_id=player.id,
                    nome=player.nome,
                    nome_popular=player.nome_popular,
                    team_ids=tids,
                    data_nascimento=player.data_nascimento,
                    altura=player.altura,
                    peso=player.peso,
                    nacionalidade=player.nacionalidade,
                    posicao=player.posicao,
                )
            )
        for ref in repository.list_external_refs(entity_type=EntityType.PLAYER):
            self._refs[(ref.source, ref.external_id)] = ref

    def register_profile(self, profile: PlayerProfile) -> None:
        existing = self._profiles.get(profile.entity_id)
        if existing is not None:
            merged_teams = existing.team_ids | profile.team_ids
            profile = PlayerProfile(
                entity_id=profile.entity_id,
                nome=existing.nome or profile.nome,
                nome_popular=existing.nome_popular or profile.nome_popular,
                team_ids=merged_teams,
                data_nascimento=existing.data_nascimento or profile.data_nascimento,
                altura=existing.altura or profile.altura,
                peso=existing.peso or profile.peso,
                nacionalidade=existing.nacionalidade or profile.nacionalidade,
                posicao=existing.posicao or profile.posicao,
                numero_camisa=existing.numero_camisa or profile.numero_camisa,
            )
        self._profiles[profile.entity_id] = profile
        for tid in profile.team_ids:
            self._by_team.setdefault(tid, set()).add(profile.entity_id)

    def _same_team_candidates(self, team_id: str | None) -> list[PlayerProfile]:
        if not team_id:
            return []
        ids = sorted(self._by_team.get(team_id, ()))
        return [self._profiles[pid] for pid in ids if pid in self._profiles]

    def resolve(
        self,
        dto: PlayerDTO,
        *,
        team_id: str | None,
    ) -> tuple[IdentityResolution, Player, ExternalRef]:
        """Resolve PlayerDTO externo para Player interno + ExternalRef com score operacional."""
        source_id = validate_source_id(dto.source)
        incoming_names = (dto.nome, dto.nome_popular)

        # 0. Override manual versionado tem precedencia absoluta
        override = self._overrides.lookup(EntityType.PLAYER, source_id, dto.external_id)
        if override is not None:
            resolution = IdentityResolution(
                entity_id=override.target_entity_id,
                matched_existing=override.target_entity_id in self._profiles,
                method=IdentityMethod.MANUAL_OVERRIDE,
                confidence=1.0,
                override_applied=True,
                reason=f"override:{override.author}:{override.reason}",
            )
            return self._finalize(dto, team_id, resolution)

        # 1. Referencia externa ja conhecida para a mesma fonte
        existing_ref = self._refs.get((source_id, dto.external_id))
        if existing_ref is not None:
            resolution = IdentityResolution(
                entity_id=existing_ref.entity_id,
                matched_existing=True,
                method=existing_ref.metodo,
                confidence=existing_ref.confianca,
                reason="existing_external_ref",
            )
            return self._finalize(dto, team_id, resolution)

        candidates = self._same_team_candidates(team_id)

        # 2. Regra 1.00: nome normalizado identico + mesmo time + candidato unico
        exact_matches = [
            c for c in candidates if names_exact_match(incoming_names, (c.nome, c.nome_popular))
        ]
        if len(exact_matches) == 1:
            cand = exact_matches[0]
            _, conflicts = _compare_attributes(dto, cand)
            # Conflito duro de data de nascimento impede casamento falso entre homonimos
            if not (
                dto.data_nascimento is not None
                and cand.data_nascimento is not None
                and dto.data_nascimento != cand.data_nascimento
            ):
                resolution = IdentityResolution(
                    entity_id=cand.entity_id,
                    matched_existing=True,
                    method=IdentityMethod.EXACT_NAME_TEAM,
                    confidence=1.0,
                    reason="exact_normalized_name_same_team",
                )
                return self._finalize(dto, team_id, resolution)
        elif len(exact_matches) > 1:
            # Ambiguidade no mesmo time: NUNCA desempate arbitrario!
            new_id = make_stable_player_id(source_id, dto.external_id)
            resolution = IdentityResolution(
                entity_id=new_id,
                matched_existing=False,
                method=IdentityMethod.EXACT_ID,
                confidence=1.0,
                ambiguous_candidates=tuple(c.entity_id for c in exact_matches),
                reason="ambiguous_exact_name_same_team_requires_override",
            )
            return self._finalize(dto, team_id, resolution)

        # 3. Candidatos por sobrenome/prefixo no mesmo time (avaliar 0.95 ANTES de 0.85)
        surname_candidates = [
            c
            for c in candidates
            if names_surname_or_prefix_match(incoming_names, (c.nome, c.nome_popular))
            and not (
                dto.data_nascimento is not None
                and c.data_nascimento is not None
                and dto.data_nascimento != c.data_nascimento
            )
        ]

        # 3a. Regra 0.95: sobrenome/prefixo + mesmo time + atributos concordantes presentes em AMBAS
        concordant_matches: list[PlayerProfile] = []
        for cand in surname_candidates:
            concordant, conflicts = _compare_attributes(dto, cand)
            if concordant > 0 and conflicts == 0:
                concordant_matches.append(cand)

        if len(concordant_matches) == 1 and len(surname_candidates) == 1:
            cand = concordant_matches[0]
            resolution = IdentityResolution(
                entity_id=cand.entity_id,
                matched_existing=True,
                method=IdentityMethod.SURNAME_TEAM_ATTRS,
                confidence=0.95,
                reason="surname_prefix_same_team_with_concordant_attrs",
            )
            return self._finalize(dto, team_id, resolution)
        if len(concordant_matches) == 1 and len(surname_candidates) > 1:
            # Somente desambigua se TODOS os outros candidatos tiverem conflito explicito
            other_non_conflicting = [
                c
                for c in surname_candidates
                if c.entity_id != concordant_matches[0].entity_id
                and _compare_attributes(dto, c)[1] == 0
            ]
            if not other_non_conflicting:
                cand = concordant_matches[0]
                resolution = IdentityResolution(
                    entity_id=cand.entity_id,
                    matched_existing=True,
                    method=IdentityMethod.SURNAME_TEAM_ATTRS,
                    confidence=0.95,
                    reason="surname_prefix_disambiguated_by_concordant_attrs",
                )
                return self._finalize(dto, team_id, resolution)

        # 3b. Regra 0.85: sobrenome/prefixo + mesmo time + candidato unico
        if len(surname_candidates) == 1:
            cand = surname_candidates[0]
            _, conflicts = _compare_attributes(dto, cand)
            if conflicts == 0:
                resolution = IdentityResolution(
                    entity_id=cand.entity_id,
                    matched_existing=True,
                    method=IdentityMethod.SURNAME_TEAM,
                    confidence=0.85,
                    reason="surname_prefix_same_team_unique",
                )
                return self._finalize(dto, team_id, resolution)
        elif len(surname_candidates) > 1:
            # Ambiguidade no mesmo time: exige override manual, nunca escolha arbitraria
            new_id = make_stable_player_id(source_id, dto.external_id)
            resolution = IdentityResolution(
                entity_id=new_id,
                matched_existing=False,
                method=IdentityMethod.EXACT_ID,
                confidence=1.0,
                ambiguous_candidates=tuple(c.entity_id for c in surname_candidates),
                reason="ambiguous_surname_same_team_requires_override",
            )
            return self._finalize(dto, team_id, resolution)

        # 4. Sem par: aloca ID interno estavel para entidade conhecida da fonte sem inventar par
        new_id = make_stable_player_id(source_id, dto.external_id)
        resolution = IdentityResolution(
            entity_id=new_id,
            matched_existing=False,
            method=IdentityMethod.EXACT_ID,
            confidence=1.0,
            reason="new_source_entity_no_cross_source_match",
        )
        return self._finalize(dto, team_id, resolution)

    def _finalize(
        self,
        dto: PlayerDTO,
        team_id: str | None,
        resolution: IdentityResolution,
    ) -> tuple[IdentityResolution, Player, ExternalRef]:
        source_id = validate_source_id(dto.source)
        existing = self._profiles.get(resolution.entity_id)
        player = Player(
            id=resolution.entity_id,
            nome=existing.nome if existing else dto.nome,
            nome_popular=(existing.nome_popular or dto.nome_popular) if existing else dto.nome_popular,
            data_nascimento=(existing.data_nascimento or dto.data_nascimento)
            if existing
            else dto.data_nascimento,
            altura=(existing.altura or dto.altura) if existing else dto.altura,
            peso=(existing.peso or dto.peso) if existing else dto.peso,
            nacionalidade=(existing.nacionalidade or dto.nacionalidade)
            if existing
            else dto.nacionalidade,
            posicao=(existing.posicao or dto.posicao) if existing else dto.posicao,
        )
        ext_ref = ExternalRef(
            entity_type=EntityType.PLAYER,
            entity_id=player.id,
            source=source_id,
            external_id=dto.external_id,
            metodo=resolution.method,
            confianca=resolution.confidence,
        )
        self._refs[(source_id, dto.external_id)] = ext_ref
        team_set = frozenset({team_id}) if team_id else frozenset()
        self.register_profile(
            PlayerProfile(
                entity_id=player.id,
                nome=player.nome,
                nome_popular=player.nome_popular,
                team_ids=team_set,
                data_nascimento=player.data_nascimento,
                altura=player.altura,
                peso=player.peso,
                nacionalidade=player.nacionalidade,
                posicao=player.posicao,
                numero_camisa=dto.numero_camisa,
            )
        )
        return resolution, player, ext_ref


@dataclass(frozen=True, slots=True)
class MatchResolution:
    """Resultado da resolucao de identidade de partida entre fontes."""

    match_id: str
    matched_existing: bool
    method: IdentityMethod
    confidence: float
    existing_match: Match | None = None
    reason: str = ""


class MatchIdentityResolver:
    """Resolve competicoes e partidas entre fontes por ExternalRef ou chave composta verificada."""

    def __init__(
        self,
        repository: StoreRepository | None = None,
        overrides: OverrideRegistry | None = None,
        *,
        kickoff_tolerance: timedelta = timedelta(hours=48),
        postponed_tolerance: timedelta = timedelta(days=45),
    ) -> None:
        self._overrides = overrides or OverrideRegistry()
        self._kickoff_tolerance = kickoff_tolerance
        self._postponed_tolerance = postponed_tolerance
        self._comp_refs: dict[tuple[SourceId, str], str] = {}
        self._competitions: dict[str, Competition] = {}
        self._match_refs: dict[tuple[SourceId, str], str] = {}
        self._matches: dict[str, Match] = {}
        if repository is not None:
            self.load_from_repository(repository)

    def load_from_repository(self, repository: StoreRepository) -> None:
        for comp in repository.list_competitions():
            self._competitions[comp.id] = comp
        for ref in repository.list_external_refs(entity_type=EntityType.COMPETITION):
            self._comp_refs[(ref.source, ref.external_id)] = ref.entity_id
        for match in repository.list_matches():
            self._matches[match.id] = match
        for ref in repository.list_external_refs(entity_type=EntityType.MATCH):
            self._match_refs[(ref.source, ref.external_id)] = ref.entity_id

    def resolve_competition(self, dto: CompetitionDTO) -> tuple[Competition, ExternalRef]:
        source_id = validate_source_id(dto.source)
        override = self._overrides.lookup(EntityType.COMPETITION, source_id, dto.external_id)
        if override is not None:
            comp_id = override.target_entity_id
            method = IdentityMethod.MANUAL_OVERRIDE
        elif (source_id, dto.external_id) in self._comp_refs:
            comp_id = self._comp_refs[(source_id, dto.external_id)]
            method = IdentityMethod.EXACT_ID
        else:
            comp_id = make_stable_competition_id(dto.nome, dto.temporada, source_id, dto.external_id)
            method = (
                IdentityMethod.COMPOSITE_KEY
                if comp_id in self._competitions
                else IdentityMethod.EXACT_ID
            )

        existing = self._competitions.get(comp_id)
        comp = Competition(
            id=comp_id,
            nome=existing.nome if existing else dto.nome,
            temporada=dto.temporada,
            tipo=dto.tipo if dto.tipo is not CompetitionType.DESCONHECIDO else (existing.tipo if existing else dto.tipo),
            status=dto.status,
        )
        self._competitions[comp_id] = comp
        self._comp_refs[(source_id, dto.external_id)] = comp_id
        ref = ExternalRef(
            entity_type=EntityType.COMPETITION,
            entity_id=comp_id,
            source=source_id,
            external_id=dto.external_id,
            metodo=method,
            confianca=1.0,
        )
        return comp, ref

    def resolve_match(
        self,
        dto: MatchDTO,
        *,
        competition_id: str,
        home_team_id: str,
        away_team_id: str,
    ) -> tuple[MatchResolution, ExternalRef]:
        """Resolve MatchDTO via override, ExternalRef ou chave composta verificada.

        - Mandante e visitante sao ordenados (confronto invertido nunca casa).
        - Rodada isolada nunca identifica partida adiada.
        """
        source_id = validate_source_id(dto.source)

        # 0. Override manual
        override = self._overrides.lookup(EntityType.MATCH, source_id, dto.external_id)
        if override is not None:
            mid = override.target_entity_id
            res = MatchResolution(
                match_id=mid,
                matched_existing=mid in self._matches,
                method=IdentityMethod.MANUAL_OVERRIDE,
                confidence=1.0,
                existing_match=self._matches.get(mid),
                reason=f"override:{override.author}:{override.reason}",
            )
            return self._record_match_ref(source_id, dto.external_id, res)

        # 1. ExternalRef existente da mesma fonte
        known_id = self._match_refs.get((source_id, dto.external_id))
        if known_id is not None:
            res = MatchResolution(
                match_id=known_id,
                matched_existing=known_id in self._matches,
                method=IdentityMethod.EXACT_ID,
                confidence=1.0,
                existing_match=self._matches.get(known_id),
                reason="existing_external_ref",
            )
            return self._record_match_ref(source_id, dto.external_id, res)

        # 2. Chave composta verificada: (competition_id, season, home_team_id, away_team_id, data_hora)
        same_fixture = [
            m
            for m in self._matches.values()
            if m.competition_id == competition_id
            and m.season == dto.season
            and m.mandante_id == home_team_id
            and m.visitante_id == away_team_id
        ]

        # 2a. Dentro da tolerancia normal de horario (ex.: correcao de fuso/horario)
        within_kickoff: list[tuple[float, Match]] = []
        for cand in same_fixture:
            if dto.data_hora is not None and cand.data_hora is not None:
                diff = abs(cand.data_hora - dto.data_hora)
                if diff <= self._kickoff_tolerance:
                    within_kickoff.append((diff.total_seconds(), cand))
        if len(within_kickoff) == 1:
            cand = within_kickoff[0][1]
            res = MatchResolution(
                match_id=cand.id,
                matched_existing=True,
                method=IdentityMethod.COMPOSITE_KEY,
                confidence=1.0,
                existing_match=cand,
                reason="composite_key_within_kickoff_tolerance",
            )
            return self._record_match_ref(source_id, dto.external_id, res)

        # 2b. Partida adiada / remarcada em campeonato pontos-corridos ou status ADIADO:
        #     exige candidato unico para (comp, season, home, away) dentro da janela explicita.
        comp_obj = self._competitions.get(competition_id)
        is_round_robin = comp_obj is not None and comp_obj.tipo is CompetitionType.PONTOS_CORRIDOS
        if len(same_fixture) == 1:
            cand = same_fixture[0]
            postponed_signal = (
                cand.status is MatchStatus.ADIADO
                or dto.status is MatchStatus.ADIADO
                or is_round_robin
            )
            if postponed_signal:
                if dto.data_hora is None or cand.data_hora is None:
                    res = MatchResolution(
                        match_id=cand.id,
                        matched_existing=True,
                        method=IdentityMethod.COMPOSITE_KEY,
                        confidence=0.95,
                        existing_match=cand,
                        reason="composite_key_unique_fixture_missing_kickoff",
                    )
                    return self._record_match_ref(source_id, dto.external_id, res)
                diff = abs(cand.data_hora - dto.data_hora)
                if diff <= self._postponed_tolerance:
                    res = MatchResolution(
                        match_id=cand.id,
                        matched_existing=True,
                        method=IdentityMethod.COMPOSITE_KEY,
                        confidence=0.95,
                        existing_match=cand,
                        reason="composite_key_postponed_within_window",
                    )
                    return self._record_match_ref(source_id, dto.external_id, res)

        # 3. Nova partida -> ID deterministico estavel
        new_id = make_stable_match_id(
            competition_id,
            dto.season,
            home_team_id,
            away_team_id,
            dto.data_hora,
            source_id,
            dto.external_id,
        )
        res = MatchResolution(
            match_id=new_id,
            matched_existing=False,
            method=IdentityMethod.EXACT_ID,
            confidence=1.0,
            existing_match=None,
            reason="new_match_allocated",
        )
        return self._record_match_ref(source_id, dto.external_id, res)

    def register_match(self, match: Match) -> None:
        self._matches[match.id] = match

    def _record_match_ref(
        self,
        source: SourceId,
        external_id: str,
        resolution: MatchResolution,
    ) -> tuple[MatchResolution, ExternalRef]:
        self._match_refs[(source, external_id)] = resolution.match_id
        ref = ExternalRef(
            entity_type=EntityType.MATCH,
            entity_id=resolution.match_id,
            source=source,
            external_id=external_id,
            metodo=resolution.method,
            confianca=resolution.confidence,
        )
        return resolution, ref


__all__ = [
    "IdentityResolution",
    "MatchIdentityResolver",
    "MatchResolution",
    "PlayerIdentityResolver",
    "PlayerProfile",
    "make_stable_competition_id",
    "make_stable_match_id",
    "make_stable_player_id",
    "names_exact_match",
    "names_surname_or_prefix_match",
    "normalize_position",
]
