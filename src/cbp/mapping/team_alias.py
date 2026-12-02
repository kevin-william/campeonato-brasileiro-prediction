"""Normalizacao e resolucao de aliases de times por fonte (PLANO §2.2, §4.1.1, R07)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping

from cbp.domain import (
    EntityType,
    ExternalRef,
    IdentityMethod,
    SourceId,
    Team,
    TeamAlias,
    validate_source_id,
)
from cbp.sources.dtos import TeamDTO
from cbp.store.repository import StoreRepository

_PUNCT_RE = re.compile(r"[^a-z0-9]+")

# Mapa canonico de variacoes conhecidas de clubes do Brasileirao entre ESPN,
# dadosfutebol, api-futebol e commentary (PLANO §4.1.1).
KNOWN_TEAM_ALIAS_GROUPS: Mapping[str, tuple[str, ...]] = {
    "america_mg": (
        "america mg",
        "america mineiro",
        "america futebol clube",
        "america fc",
    ),
    "athletico_pr": (
        "athletico pr",
        "athletico paranaense",
        "atletico paranaense",
        "atletico pr",
        "club athletico paranaense",
    ),
    "atletico_go": (
        "atletico go",
        "atletico goianiense",
        "atletico clube goianiense",
    ),
    "atletico_mg": (
        "atletico mg",
        "atletico mineiro",
        "clube atletico mineiro",
    ),
    "avai": ("avai", "avai fc", "avai futebol clube"),
    "bahia": ("bahia", "ec bahia", "esporte clube bahia", "bahia ba"),
    "botafogo": ("botafogo", "botafogo rj", "botafogo fr", "botafogo futebol e regatas"),
    "ceara": ("ceara", "ceara sc", "ceara sporting club"),
    "chapecoense": ("chapecoense", "chapecoense af", "associacao chapecoense de futebol"),
    "corinthians": ("corinthians", "sc corinthians paulista", "corinthians sp"),
    "coritiba": ("coritiba", "coritiba fc", "coritiba foot ball club"),
    "criciuma": ("criciuma", "criciuma ec", "criciuma esporte clube"),
    "cruzeiro": ("cruzeiro", "cruzeiro ec", "cruzeiro esporte clube", "cruzeiro mg"),
    "cuiaba": ("cuiaba", "cuiaba ec", "cuiaba esporte clube"),
    "flamengo": ("flamengo", "cr flamengo", "clube de regatas do flamengo", "flamengo rj"),
    "fluminense": ("fluminense", "fluminense fc", "fluminense football club", "fluminense rj"),
    "fortaleza": ("fortaleza", "fortaleza ec", "fortaleza esporte clube"),
    "goias": ("goias", "goias ec", "goias esporte clube"),
    "gremio": ("gremio", "gremio fbpa", "gremio foot ball porto alegrense"),
    "internacional": ("internacional", "sc internacional", "sport club internacional", "internacional rs"),
    "juventude": ("juventude", "ec juventude", "esporte clube juventude"),
    "mirassol": ("mirassol", "mirassol fc", "mirassol futebol clube"),
    "palmeiras": ("palmeiras", "se palmeiras", "sociedade esportiva palmeiras", "palmeiras sp"),
    "red_bull_bragantino": (
        "rb bragantino",
        "red bull bragantino",
        "bragantino",
        "bragantino sp",
    ),
    "remo": ("remo", "clube do remo", "remo pa"),
    "santos": ("santos", "santos fc", "santos futebol clube"),
    "sao_paulo": ("sao paulo", "sao paulo fc", "sao paulo futebol clube"),
    "sport": ("sport", "sport recife", "sport club do recife"),
    "vasco": ("vasco", "vasco da gama", "cr vasco da gama"),
    "vitoria": ("vitoria", "ec vitoria", "esporte clube vitoria", "vitoria ba"),
}

_ALIAS_TO_CANONICAL_SLUG: dict[str, str] = {}
for _slug, _aliases in KNOWN_TEAM_ALIAS_GROUPS.items():
    for _alias in _aliases:
        _ALIAS_TO_CANONICAL_SLUG[_alias] = _slug


def normalize_text(value: str) -> str:
    """Remove acentos, converte para minusculas e colapsa pontuacao/espacos."""
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = _PUNCT_RE.sub(" ", ascii_only.lower()).strip()
    return " ".join(cleaned.split())


def canonical_team_slug(raw_name: str) -> str:
    """Retorna slug canonico de time quando reconhecido ou forma normalizada estavel."""
    norm = normalize_text(raw_name)
    if norm in _ALIAS_TO_CANONICAL_SLUG:
        return _ALIAS_TO_CANONICAL_SLUG[norm]
    return norm.replace(" ", "_")


def make_stable_team_id(
    *,
    nome: str,
    source: str | SourceId,
    external_id: str,
    nome_popular: str | None = None,
) -> str:
    """Aloca ID interno deterministico e estavel para um time."""
    for candidate in (nome_popular, nome):
        if candidate:
            norm = normalize_text(candidate)
            if norm in _ALIAS_TO_CANONICAL_SLUG:
                return f"team_{_ALIAS_TO_CANONICAL_SLUG[norm]}"
    norm_name = normalize_text(nome_popular or nome)
    if norm_name:
        slug = norm_name.replace(" ", "_")[:40]
        return f"team_{slug}"
    digest = hashlib.sha256(f"{validate_source_id(source)}:{external_id}".encode("utf-8")).hexdigest()[:12]
    return f"team_{digest}"


class TeamAliasResolver:
    """Resolve e persiste identidade de times e aliases entre fontes."""

    def __init__(self, repository: StoreRepository | None = None) -> None:
        self._repo = repository
        self._ref_cache: dict[tuple[SourceId, str], str] = {}
        self._alias_cache: dict[tuple[SourceId, str], str] = {}
        self._canonical_cache: dict[str, str] = {}
        self._teams: dict[str, Team] = {}
        if repository is not None:
            self.load_from_repository(repository)

    def load_from_repository(self, repository: StoreRepository) -> None:
        """Carrega times, ExternalRefs e TeamAliases existentes do SQLite."""
        for team in repository.list_teams():
            self._index_team(team)
        for ref in repository.list_external_refs(entity_type=EntityType.TEAM):
            self._ref_cache[(ref.source, ref.external_id)] = ref.entity_id
        for alias in repository.list_team_aliases():
            self._alias_cache[(alias.source, alias.alias_normalizado)] = alias.team_id
            slug = canonical_team_slug(alias.alias_normalizado)
            self._canonical_cache.setdefault(slug, alias.team_id)

    def _index_team(self, team: Team) -> None:
        self._teams[team.id] = team
        for raw in (team.nome, team.nome_popular):
            if raw:
                slug = canonical_team_slug(raw)
                self._canonical_cache.setdefault(slug, team.id)

    def resolve_alias(self, source: str | SourceId, raw_alias: str) -> str | None:
        """Resolve um nome/alias de time (ex.: do commentary) para team_id interno."""
        source_id = validate_source_id(source)
        norm = normalize_text(raw_alias)
        if not norm:
            return None
        direct = self._alias_cache.get((source_id, norm))
        if direct is not None:
            return direct
        if self._repo is not None:
            from_db = self._repo.resolve_team_alias(source_id, norm)
            if from_db is not None:
                self._alias_cache[(source_id, norm)] = from_db
                return from_db
        slug = canonical_team_slug(raw_alias)
        return self._canonical_cache.get(slug)

    def resolve_team_dto(
        self,
        dto: TeamDTO,
        *,
        override_entity_id: str | None = None,
    ) -> tuple[Team, ExternalRef, tuple[TeamAlias, ...]]:
        """Resolve TeamDTO externo para Team interno, ExternalRef e TeamAliases."""
        source_id = validate_source_id(dto.source)
        method = IdentityMethod.EXACT_ID
        confidence = 1.0

        team_id: str | None = override_entity_id
        if team_id is not None:
            method = IdentityMethod.MANUAL_OVERRIDE
            confidence = 1.0
        else:
            team_id = self._ref_cache.get((source_id, dto.external_id))

        if team_id is None:
            # Tenta reconciliar por alias conhecido / slug canonico
            for candidate_name in (dto.nome, dto.nome_popular, *dto.aliases):
                if not candidate_name:
                    continue
                found = self.resolve_alias(source_id, candidate_name)
                if found is not None:
                    team_id = found
                    method = IdentityMethod.EXACT_NAME_TEAM
                    confidence = 1.0
                    break

        if team_id is None:
            team_id = make_stable_team_id(
                nome=dto.nome,
                nome_popular=dto.nome_popular,
                source=source_id,
                external_id=dto.external_id,
            )

        existing = self._teams.get(team_id)
        team = Team(
            id=team_id,
            nome=existing.nome if existing is not None else dto.nome,
            nome_popular=existing.nome_popular or dto.nome_popular if existing else dto.nome_popular,
            sigla=existing.sigla or dto.sigla if existing else dto.sigla,
            escudo=existing.escudo or dto.escudo if existing else dto.escudo,
        )
        self._index_team(team)
        self._ref_cache[(source_id, dto.external_id)] = team_id

        ext_ref = ExternalRef(
            entity_type=EntityType.TEAM,
            entity_id=team_id,
            source=source_id,
            external_id=dto.external_id,
            metodo=method,
            confianca=confidence,
        )

        alias_strings: set[str] = set()
        for raw_name in (dto.nome, dto.nome_popular, *dto.aliases):
            if raw_name:
                norm = normalize_text(raw_name)
                if norm:
                    alias_strings.add(norm)
        # Tambem registra sigla normalizada se tiver >= 2 chars
        if dto.sigla:
            norm_sigla = normalize_text(dto.sigla)
            if len(norm_sigla) >= 2:
                alias_strings.add(norm_sigla)

        aliases = tuple(
            TeamAlias(source=source_id, alias_normalizado=al, team_id=team_id)
            for al in sorted(alias_strings)
        )
        for alias in aliases:
            self._alias_cache[(source_id, alias.alias_normalizado)] = team_id

        return team, ext_ref, aliases


__all__ = [
    "KNOWN_TEAM_ALIAS_GROUPS",
    "TeamAliasResolver",
    "canonical_team_slug",
    "make_stable_team_id",
    "normalize_text",
]
