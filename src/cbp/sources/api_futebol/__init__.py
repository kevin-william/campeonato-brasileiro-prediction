"""Adaptador minimo da fonte api-futebol para identidade e validacao de formato."""

from cbp.sources.api_futebol.client import (
    API_FUTEBOL_CAPABILITIES,
    ApiFutebolIdentityClient,
)
from cbp.sources.api_futebol.mapper import (
    API_FUTEBOL_SANDBOX_FIXED_MATCH_ID,
    API_FUTEBOL_SOURCE_ID,
    ApiFutebolCatalogUnavailableError,
    ApiFutebolMappingError,
    SandboxFixedDetailError,
    map_athlete,
    map_team,
    map_teams_from_matches_probe,
    validate_match_detail_payload,
)

__all__ = [
    "API_FUTEBOL_CAPABILITIES",
    "API_FUTEBOL_SANDBOX_FIXED_MATCH_ID",
    "API_FUTEBOL_SOURCE_ID",
    "ApiFutebolCatalogUnavailableError",
    "ApiFutebolIdentityClient",
    "ApiFutebolMappingError",
    "SandboxFixedDetailError",
    "map_athlete",
    "map_team",
    "map_teams_from_matches_probe",
    "validate_match_detail_payload",
]
