"""Modulo de resolucao de identidade, aliases de time e overrides versionados (R07)."""

from cbp.mapping.identity import (
    IdentityResolution,
    MatchIdentityResolver,
    MatchResolution,
    PlayerIdentityResolver,
    PlayerProfile,
    make_stable_competition_id,
    make_stable_match_id,
    make_stable_player_id,
    names_exact_match,
    names_surname_or_prefix_match,
    normalize_position,
)
from cbp.mapping.overrides import (
    OVERRIDES_SCHEMA_VERSION,
    OverrideEntry,
    OverrideRegistry,
)
from cbp.mapping.team_alias import (
    KNOWN_TEAM_ALIAS_GROUPS,
    TeamAliasResolver,
    canonical_team_slug,
    make_stable_team_id,
    normalize_text,
)

__all__ = [
    "IdentityResolution",
    "KNOWN_TEAM_ALIAS_GROUPS",
    "MatchIdentityResolver",
    "MatchResolution",
    "OVERRIDES_SCHEMA_VERSION",
    "OverrideEntry",
    "OverrideRegistry",
    "PlayerIdentityResolver",
    "PlayerProfile",
    "TeamAliasResolver",
    "canonical_team_slug",
    "make_stable_competition_id",
    "make_stable_match_id",
    "make_stable_player_id",
    "make_stable_team_id",
    "names_exact_match",
    "names_surname_or_prefix_match",
    "normalize_position",
    "normalize_text",
]
