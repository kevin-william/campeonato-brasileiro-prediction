"""Cliente local-first da fonte aberta football-data.co.uk (`BRA.csv`) (PLANO §1, R03, R11).

Caracteristicas:
- Fonte aberta: nao exige credenciais de API.
- Reutiliza `HttpClient` + `RawCache` (gzip + hash SHA-256 + TTL configuravel).
- Tambem suporta leitura 100% offline de arquivo CSV local para testes e replay.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from cbp.config import AppConfig, DEFAULT_FOOTBALL_DATA_URL, load_config
from cbp.sources.base import Capability, SourceCapabilities
from cbp.sources.cache import RawCache
from cbp.sources.football_data.mapper import (
    FOOTBALL_DATA_SOURCE_ID,
    FootballDataParseReport,
    parse_bra_csv,
)
from cbp.sources.http import HttpClient

_DEFAULT_CSV_TTL_SECONDS = 86400.0

FOOTBALL_DATA_CAPABILITIES = SourceCapabilities(
    operations=frozenset({Capability.MARKET_ODDS}),
    team_metrics=frozenset(),
    player_metrics=frozenset(),
    seasons=frozenset(),
)


@dataclass(frozen=True, slots=True)
class FootballDataFetchResult:
    """Resultado auditable da obtencao do CSV football-data (remoto ou local)."""

    csv_text: str
    content_hash: str
    fetched_at: datetime
    from_cache: bool
    status_code: int
    source_url: str


class FootballDataClient:
    """Cliente local-first para baixar ou carregar localmente `BRA.csv`."""

    name: str = str(FOOTBALL_DATA_SOURCE_ID)
    capabilities: SourceCapabilities = FOOTBALL_DATA_CAPABILITIES

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        http_client: HttpClient | None = None,
        cache: RawCache | None = None,
        csv_url: str | None = None,
    ) -> None:
        self._config = config or load_config()
        if csv_url is not None:
            self._csv_url = csv_url.strip()
        else:
            try:
                self._csv_url = self._config.get_source("football_data").base_url
            except Exception:
                self._csv_url = DEFAULT_FOOTBALL_DATA_URL
        self._cache = cache or RawCache(self._config.paths.cache_dir)
        self._http = http_client or HttpClient(
            user_agent=self._config.user_agent,
            cache=self._cache,
        )

    @property
    def csv_url(self) -> str:
        return self._csv_url

    def fetch_bra_csv(
        self,
        *,
        force_refresh: bool = False,
        ttl_seconds: float | None = _DEFAULT_CSV_TTL_SECONDS,
    ) -> FootballDataFetchResult:
        """Baixa `BRA.csv` via `HttpClient` com cache bruto local-first."""
        parsed = urlsplit(self._csv_url)
        result = self._http.get(
            source=FOOTBALL_DATA_SOURCE_ID,
            base_url=f"{parsed.scheme}://{parsed.netloc}",
            endpoint=parsed.path,
            ttl_seconds=ttl_seconds,
            force_refresh=force_refresh,
            finalized=False,
        )
        csv_text = result.body.decode("utf-8-sig", errors="replace")
        return FootballDataFetchResult(
            csv_text=csv_text,
            content_hash=result.content_hash,
            fetched_at=result.fetched_at,
            from_cache=result.from_cache,
            status_code=result.status_code,
            source_url=self._csv_url,
        )

    @staticmethod
    def load_csv_file(
        path: str | Path,
        *,
        fetched_at: datetime | None = None,
    ) -> FootballDataFetchResult:
        """Carrega CSV local para operacao 100% offline e testes."""
        file_path = Path(path).resolve()
        raw_bytes = file_path.read_bytes()
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        ts = fetched_at or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return FootballDataFetchResult(
            csv_text=raw_bytes.decode("utf-8-sig"),
            content_hash=content_hash,
            fetched_at=ts.astimezone(timezone.utc),
            from_cache=True,
            status_code=200,
            source_url=file_path.as_uri(),
        )

    def fetch_parsed(
        self,
        *,
        seasons: Iterable[int] | None = None,
        exclude_seasons: Iterable[int] | None = None,
        bookmakers: Iterable[str] | None = None,
        force_refresh: bool = False,
        ttl_seconds: float | None = _DEFAULT_CSV_TTL_SECONDS,
    ) -> tuple[FootballDataFetchResult, FootballDataParseReport]:
        """Baixa e faz parse do `BRA.csv` retornando resultado bruto e relatorio."""
        fetched = self.fetch_bra_csv(
            force_refresh=force_refresh,
            ttl_seconds=ttl_seconds,
        )
        report = parse_bra_csv(
            fetched.csv_text,
            fetched_at=fetched.fetched_at,
            seasons=seasons,
            exclude_seasons=exclude_seasons,
            bookmakers=bookmakers,
        )
        return fetched, report


__all__ = [
    "FOOTBALL_DATA_CAPABILITIES",
    "FOOTBALL_DATA_SOURCE_ID",
    "FootballDataClient",
    "FootballDataFetchResult",
]
