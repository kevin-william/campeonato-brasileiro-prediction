"""Mapper minimo da fonte api-futebol restrito a identidade e validacao de formato (R07).

Regras (PLANO §1.1, §2.4 e R07):
- Restrito a identidade/esquema de times e atletas a partir de endpoints verificados
  (`/atletas/{id}`, fixtures de times/partidas).
- Rejeita explicitamente o defeito do sandbox `test_` onde `/partidas/{id}` ignora o ID
  pedido e devolve sempre a partida fixa `27650` (`SandboxFixedDetailError`).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from cbp.domain import DomainValidationError, SourceId
from cbp.sources.base import SourceError
from cbp.sources.dtos import PlayerDTO, TeamDTO

API_FUTEBOL_SOURCE_ID = SourceId("api_futebol")
API_FUTEBOL_SANDBOX_FIXED_MATCH_ID = "27650"


class ApiFutebolMappingError(SourceError):
    """Erro de formato/payload inesperado na fonte api-futebol."""


class SandboxFixedDetailError(SourceError):
    """Detalhe retornado pelo sandbox `test_` e fixo/incompativel com o ID solicitado."""

    def __init__(self, requested_match_id: str, returned_match_id: str) -> None:
        self.requested_match_id = requested_match_id
        self.returned_match_id = returned_match_id
        super().__init__(
            f"Detalhe sandbox fixo da api-futebol rejeitado: solicitado partida_id='{requested_match_id}', "
            f"recebido partida_id='{returned_match_id}' (PLANO §1.1/R07)."
        )


class ApiFutebolCatalogUnavailableError(SourceError):
    """Catalogo valido de atletas api-futebol indisponivel (registrar D6 parcial)."""


def _ensure_utc(dt: datetime) -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise DomainValidationError("fetched_at exige datetime timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


def validate_match_detail_payload(
    payload: Mapping[str, Any],
    *,
    requested_match_id: str,
    is_sandbox_key: bool = False,
) -> None:
    """Valida que um payload de `/partidas/{id}` nao e o detalhe fixo do sandbox `test_`."""
    req_id = str(requested_match_id).strip()
    raw_id = payload.get("partida_id")
    if raw_id is None:
        raise ApiFutebolMappingError("Payload de partida api-futebol sem campo 'partida_id'.")
    ret_id = str(raw_id).strip()
    if ret_id != req_id:
        raise SandboxFixedDetailError(req_id, ret_id)
    if is_sandbox_key and ret_id == API_FUTEBOL_SANDBOX_FIXED_MATCH_ID:
        raise SandboxFixedDetailError(req_id, ret_id)


def map_team(payload: Mapping[str, Any], *, fetched_at: datetime) -> TeamDTO:
    """Mapeia objeto de time api-futebol (`time_id`, `nome_popular`, `sigla`, `escudo`)."""
    ts = _ensure_utc(fetched_at)
    ext_id = payload.get("time_id")
    nome = payload.get("nome") or payload.get("nome_popular")
    if ext_id is None or not nome:
        raise ApiFutebolMappingError(f"Payload de time api-futebol incompleto: {payload!r}.")
    nome_popular = payload.get("nome_popular")
    return TeamDTO(
        source=API_FUTEBOL_SOURCE_ID,
        external_id=str(ext_id).strip(),
        nome=str(nome).strip(),
        nome_popular=str(nome_popular).strip() if nome_popular else None,
        sigla=str(payload["sigla"]).strip() if payload.get("sigla") else None,
        escudo=str(payload["escudo"]).strip() if payload.get("escudo") else None,
        fetched_at=ts,
    )


def map_athlete(
    payload: Mapping[str, Any],
    *,
    fetched_at: datetime,
    team_external_id: str | None = None,
) -> PlayerDTO:
    """Mapeia payload de `/atletas/{id}` da api-futebol para PlayerDTO externo."""
    ts = _ensure_utc(fetched_at)
    ext_id = payload.get("atleta_id")
    nome = payload.get("nome") or payload.get("nome_popular")
    if ext_id is None or not nome:
        raise ApiFutebolMappingError(f"Payload de atleta api-futebol incompleto: {payload!r}.")

    pos_raw = payload.get("posicao")
    posicao: str | None = None
    if isinstance(pos_raw, Mapping):
        posicao = str(pos_raw.get("sigla") or pos_raw.get("nome") or "").strip() or None
    elif isinstance(pos_raw, str) and pos_raw.strip():
        posicao = pos_raw.strip()

    camisa_raw = payload.get("numero_camisa")
    numero_camisa: int | None = None
    if camisa_raw is not None and not isinstance(camisa_raw, bool):
        try:
            numero_camisa = int(camisa_raw)
        except (TypeError, ValueError):
            numero_camisa = None

    team_ext = team_external_id
    if team_ext is None and isinstance(payload.get("time"), Mapping):
        raw_tid = payload["time"].get("time_id")
        if raw_tid is not None:
            team_ext = str(raw_tid).strip()

    nome_popular = payload.get("nome_popular")
    return PlayerDTO(
        source=API_FUTEBOL_SOURCE_ID,
        external_id=str(ext_id).strip(),
        nome=str(nome).strip(),
        nome_popular=str(nome_popular).strip() if nome_popular else None,
        team_external_id=team_ext,
        posicao=posicao,
        numero_camisa=numero_camisa,
        fetched_at=ts,
    )


def map_teams_from_matches_probe(
    payload: Mapping[str, Any],
    *,
    fetched_at: datetime,
) -> tuple[TeamDTO, ...]:
    """Extrai TeamDTOs unicos de uma fixture de partidas api-futebol (ex.: raw_matches_probe.json)."""
    ts = _ensure_utc(fetched_at)
    by_id: dict[str, TeamDTO] = {}
    for entry in payload.values():
        if not isinstance(entry, Mapping):
            continue
        for key in ("time_mandante", "time_visitante"):
            team_obj = entry.get(key)
            if isinstance(team_obj, Mapping) and team_obj.get("time_id") is not None:
                dto = map_team(team_obj, fetched_at=ts)
                by_id.setdefault(dto.external_id, dto)
    return tuple(by_id[k] for k in sorted(by_id, key=lambda s: (int(s) if s.isdigit() else 0, s)))


__all__ = [
    "API_FUTEBOL_SANDBOX_FIXED_MATCH_ID",
    "API_FUTEBOL_SOURCE_ID",
    "ApiFutebolCatalogUnavailableError",
    "ApiFutebolMappingError",
    "SandboxFixedDetailError",
    "map_athlete",
    "map_team",
    "map_teams_from_matches_probe",
    "validate_match_detail_payload",
]
