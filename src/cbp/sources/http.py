"""Cliente HTTP local-first com retry, backoff, Retry-After, rate limit e cotas (R03).

Regras:
- Timeout explicito e User-Agent obrigatorio em toda requisicao.
- Autenticacao opcional enviada apenas em cabecalho (nunca em URL, logs ou cache).
- Retry limitado cobre erros transitorios de transporte, HTTP 429 e HTTP 5xx,
  respeitando cabecalho Retry-After (segundos ou HTTP-date) e backoff exponencial.
  Erros 4xx permanentes (exceto 429) nunca sao retentados.
- Rate limit configuravel por origem (inclusive limite operacional conservador
  para ESPN) e cotas diarias/mensais para fontes autenticadas, testaveis com
  relogio e sleeper injetaveis.
- Integracao opcional com RawCache local-first.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from pydantic import SecretStr

from cbp.config import DEFAULT_USER_AGENT
from cbp.domain import DomainValidationError, SourceId, validate_source_id
from cbp.sources.base import SourceError
from cbp.sources.cache import RawCache, sanitize_cache_params

logger = logging.getLogger(__name__)

_SECRET_HEADER_NAMES = frozenset(
    {"authorization", "proxy-authorization", "x-api-key", "api-key", "cookie", "set-cookie"}
)
_SECRET_QUERY_MARKERS = (
    "api_key",
    "apikey",
    "api-key",
    "token",
    "secret",
    "authorization",
    "auth",
    "password",
    "key",
)


class HttpClientError(SourceError):
    """Erro base de comunicacao HTTP."""


class HttpStatusError(HttpClientError):
    """Resposta HTTP com status de erro nao recuperavel ou apos esgotar retries."""

    def __init__(self, source: str, status_code: int, url: str, attempts: int) -> None:
        self.source = source
        self.status_code = status_code
        self.url = url
        self.attempts = attempts
        super().__init__(
            f"HTTP {status_code} para fonte '{source}' em '{url}' apos {attempts} tentativa(s)."
        )


class HttpTransportExhaustedError(HttpClientError):
    """Erro transitorio de transporte apos esgotar todas as tentativas."""

    def __init__(self, source: str, url: str, attempts: int, cause: str) -> None:
        self.source = source
        self.url = url
        self.attempts = attempts
        self.cause = cause
        super().__init__(
            f"Erro de transporte para fonte '{source}' em '{url}' apos {attempts} tentativa(s): {cause}"
        )


class QuotaExceededError(HttpClientError):
    """Cota diaria ou mensal excedida para uma origem configurada."""

    def __init__(self, source: str, period: str, used: int, limit: int) -> None:
        self.source = source
        self.period = period
        self.used = used
        self.limit = limit
        super().__init__(
            f"Cota {period} excedida para fonte '{source}': {used}/{limit} requisicoes."
        )


def sanitize_url(url: str, secrets: tuple[str, ...] = ()) -> str:
    """Remove ou mascara parametros sensiveis de uma URL para logs e erros."""
    parsed = urlsplit(url)
    clean_query_items: list[tuple[str, str]] = []
    for key, val in parse_qsl(parsed.query, keep_blank_values=True):
        lower_key = key.strip().lower()
        if any(marker in lower_key for marker in _SECRET_QUERY_MARKERS):
            clean_query_items.append((key, "REDACTED"))
        else:
            clean_val = val
            for secret in secrets:
                if secret:
                    clean_val = clean_val.replace(secret, "REDACTED")
            clean_query_items.append((key, clean_val))
    sanitized = urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(clean_query_items), "")
    )
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "REDACTED")
    return sanitized


def sanitize_headers(headers: Mapping[str, str], secrets: tuple[str, ...] = ()) -> dict[str, str]:
    """Retorna copia dos cabecalhos com credenciais redigidas."""
    clean: dict[str, str] = {}
    for k, v in headers.items():
        if k.strip().lower() in _SECRET_HEADER_NAMES:
            clean[k] = "[REDACTED]"
        else:
            val = v
            for secret in secrets:
                if secret:
                    val = val.replace(secret, "[REDACTED]")
            clean[k] = val
    return clean


def redact_text(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Mascara quaisquer segredos conhecidos em textos de log ou excecoes."""
    result = text
    for secret in secrets:
        if secret:
            result = result.replace(secret, "[REDACTED]")
    return result


def parse_retry_after(header_value: str | None, *, now: datetime) -> float | None:
    """Interpreta Retry-After em delta-segundos ou HTTP-date."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(raw)
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        delta = (target.astimezone(timezone.utc) - now.astimezone(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class RetryConfig:
    """Configuracao de tentativas e backoff exponencial."""

    max_attempts: int = 4
    backoff_base_seconds: float = 1.0
    backoff_factor: float = 2.0
    max_backoff_seconds: float = 60.0
    max_retry_after_seconds: float = 300.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise DomainValidationError("RetryConfig.max_attempts deve ser >= 1.")
        if self.backoff_base_seconds < 0:
            raise DomainValidationError("RetryConfig.backoff_base_seconds deve ser >= 0.")
        if self.backoff_factor < 1.0:
            raise DomainValidationError("RetryConfig.backoff_factor deve ser >= 1.0.")

    def backoff_for_attempt(self, attempt_index: int) -> float:
        """Retorna atraso exponencial para a tentativa falhada (1-based)."""
        delay = self.backoff_base_seconds * (self.backoff_factor ** max(0, attempt_index - 1))
        return min(delay, self.max_backoff_seconds)


@dataclass(frozen=True, slots=True)
class OriginLimitConfig:
    """Limites operacionais de taxa e cotas diarias/mensais por origem."""

    source: SourceId
    requests_per_minute: float
    daily_quota: int | None = None
    monthly_quota: int | None = None
    min_interval_seconds: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", validate_source_id(self.source))
        if self.requests_per_minute <= 0:
            raise DomainValidationError("requests_per_minute deve ser > 0.")
        if self.daily_quota is not None and self.daily_quota <= 0:
            raise DomainValidationError("daily_quota deve ser > 0 ou None.")
        if self.monthly_quota is not None and self.monthly_quota <= 0:
            raise DomainValidationError("monthly_quota deve ser > 0 ou None.")
        if self.min_interval_seconds is not None and self.min_interval_seconds < 0:
            raise DomainValidationError("min_interval_seconds deve ser >= 0 ou None.")

    @property
    def effective_min_interval(self) -> float:
        if self.min_interval_seconds is not None:
            return self.min_interval_seconds
        return 60.0 / self.requests_per_minute


def default_origin_limits() -> dict[SourceId, OriginLimitConfig]:
    """Limites conservadores configuraveis por origem (PLANO §1 e §3).

    ESPN recebe limite operacional conservador configuravel (60 req/min = 1 req/s),
    sem presumir ausencia de rate limit.
    """
    return {
        SourceId("espn"): OriginLimitConfig(
            source=SourceId("espn"),
            requests_per_minute=60.0,
            daily_quota=None,
            monthly_quota=None,
        ),
        SourceId("football_data"): OriginLimitConfig(
            source=SourceId("football_data"),
            requests_per_minute=30.0,
            daily_quota=None,
            monthly_quota=None,
        ),
        SourceId("dadosfutebol"): OriginLimitConfig(
            source=SourceId("dadosfutebol"),
            requests_per_minute=10.0,
            daily_quota=100,
            monthly_quota=3000,
        ),
        SourceId("api_futebol"): OriginLimitConfig(
            source=SourceId("api_futebol"),
            requests_per_minute=30.0,
            daily_quota=None,
            monthly_quota=None,
        ),
    }


@dataclass(frozen=True, slots=True)
class QuotaUsage:
    source: SourceId
    day_key: str
    daily_used: int
    daily_limit: int | None
    month_key: str
    monthly_used: int
    monthly_limit: int | None


class OriginRateAndQuotaManager:
    """Controlador por origem de rate limit (espacamento + janela 60s) e cotas persistiveis."""

    def __init__(
        self,
        limits: Mapping[SourceId, OriginLimitConfig] | None = None,
        *,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        state_path: str | Path | None = None,
    ) -> None:
        self._limits: dict[SourceId, OriginLimitConfig] = dict(
            default_origin_limits() if limits is None else limits
        )
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._sleep_fn = sleep_fn or time.sleep
        self._state_path = Path(state_path).expanduser().resolve() if state_path else None

        self._recent_calls: dict[SourceId, deque[float]] = {}
        self._daily_counts: dict[tuple[str, str], int] = {}
        self._monthly_counts: dict[tuple[str, str], int] = {}

        if self._state_path and self._state_path.exists():
            self._load_state()

    def _load_state(self) -> None:
        assert self._state_path is not None
        raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        for key, count in raw.get("daily", {}).items():
            src, period = key.split("|", 1)
            self._daily_counts[(src, period)] = int(count)
        for key, count in raw.get("monthly", {}).items():
            src, period = key.split("|", 1)
            self._monthly_counts[(src, period)] = int(count)

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "daily": {f"{s}|{d}": c for (s, d), c in sorted(self._daily_counts.items())},
            "monthly": {f"{s}|{m}": c for (s, m), c in sorted(self._monthly_counts.items())},
        }
        tmp = self._state_path.with_name(f".{self._state_path.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._state_path)

    def configure(self, limit: OriginLimitConfig) -> None:
        self._limits[limit.source] = limit

    def get_limit(self, source: str | SourceId) -> OriginLimitConfig | None:
        return self._limits.get(validate_source_id(source))

    def usage(self, source: str | SourceId) -> QuotaUsage:
        source_id = validate_source_id(source)
        now = self._now_fn().astimezone(timezone.utc)
        day_key = now.strftime("%Y-%m-%d")
        month_key = now.strftime("%Y-%m")
        cfg = self._limits.get(source_id)
        return QuotaUsage(
            source=source_id,
            day_key=day_key,
            daily_used=self._daily_counts.get((str(source_id), day_key), 0),
            daily_limit=cfg.daily_quota if cfg else None,
            month_key=month_key,
            monthly_used=self._monthly_counts.get((str(source_id), month_key), 0),
            monthly_limit=cfg.monthly_quota if cfg else None,
        )

    def acquire(self, source: str | SourceId) -> None:
        """Valida cotas e aguarda rate limit antes de disparar uma tentativa HTTP."""
        source_id = validate_source_id(source)
        cfg = self._limits.get(source_id)
        now = self._now_fn().astimezone(timezone.utc)

        # 1. Verifica cotas diaria e mensal antes de esperar/enviar
        if cfg is not None:
            day_key = now.strftime("%Y-%m-%d")
            month_key = now.strftime("%Y-%m")
            daily_used = self._daily_counts.get((str(source_id), day_key), 0)
            if cfg.daily_quota is not None and daily_used >= cfg.daily_quota:
                raise QuotaExceededError(str(source_id), "diaria", daily_used, cfg.daily_quota)
            monthly_used = self._monthly_counts.get((str(source_id), month_key), 0)
            if cfg.monthly_quota is not None and monthly_used >= cfg.monthly_quota:
                raise QuotaExceededError(str(source_id), "mensal", monthly_used, cfg.monthly_quota)

            # 2. Aplica espacamento minimo e janela deslizante de 60s
            calls = self._recent_calls.setdefault(source_id, deque())
            now_ts = now.timestamp()
            while calls and (now_ts - calls[0]) >= 60.0:
                calls.popleft()

            wait_seconds = 0.0
            if calls:
                min_gap = cfg.effective_min_interval
                since_last = now_ts - calls[-1]
                if since_last < min_gap:
                    wait_seconds = max(wait_seconds, min_gap - since_last)

            max_in_minute = max(1, int(cfg.requests_per_minute))
            if len(calls) >= max_in_minute:
                window_wait = 60.0 - (now_ts - calls[0])
                wait_seconds = max(wait_seconds, window_wait)

            if wait_seconds > 0.0:
                self._sleep_fn(wait_seconds)
                now = self._now_fn().astimezone(timezone.utc)
                now_ts = now.timestamp()
                while calls and (now_ts - calls[0]) >= 60.0:
                    calls.popleft()

            # Re-check quotas in case sleep crossed UTC day/month boundary
            day_key = now.strftime("%Y-%m-%d")
            month_key = now.strftime("%Y-%m")
            daily_used = self._daily_counts.get((str(source_id), day_key), 0)
            if cfg.daily_quota is not None and daily_used >= cfg.daily_quota:
                raise QuotaExceededError(str(source_id), "diaria", daily_used, cfg.daily_quota)
            monthly_used = self._monthly_counts.get((str(source_id), month_key), 0)
            if cfg.monthly_quota is not None and monthly_used >= cfg.monthly_quota:
                raise QuotaExceededError(str(source_id), "mensal", monthly_used, cfg.monthly_quota)

            calls.append(now_ts)
            self._daily_counts[(str(source_id), day_key)] = daily_used + 1
            self._monthly_counts[(str(source_id), month_key)] = monthly_used + 1
            self._save_state()


@dataclass(frozen=True, slots=True)
class HttpFetchResult:
    """Resultado de uma operacao de coleta HTTP (via cache ou rede)."""

    source: SourceId
    endpoint: str
    status_code: int
    body: bytes
    content_hash: str | None
    fetched_at: datetime
    from_cache: bool
    changed: bool
    attempts: int
    content_type: str | None = None

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class HttpClient:
    """Cliente HTTP com User-Agent obrigatorio, retry limitado, rate limit, cotas e cache bruto."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 30.0,
        user_agent: str = DEFAULT_USER_AGENT,
        retry_config: RetryConfig | None = None,
        rate_manager: OriginRateAndQuotaManager | None = None,
        cache: RawCache | None = None,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(user_agent, str) or not user_agent.strip():
            raise DomainValidationError("User-Agent nao pode ser vazio.")
        self._timeout = float(timeout_seconds)
        self._user_agent = user_agent.strip()
        self._retry = retry_config or RetryConfig()
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._sleep_fn = sleep_fn or time.sleep
        self._rate_manager = rate_manager or OriginRateAndQuotaManager(
            now_fn=self._now_fn,
            sleep_fn=self._sleep_fn,
        )
        self._cache = cache
        self._client = httpx.Client(
            timeout=self._timeout,
            headers={"User-Agent": self._user_agent},
            transport=transport,
            follow_redirects=True,
        )

    @property
    def rate_manager(self) -> OriginRateAndQuotaManager:
        return self._rate_manager

    @property
    def cache(self) -> RawCache | None:
        return self._cache

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get(
        self,
        *,
        source: str | SourceId,
        base_url: str,
        endpoint: str,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        api_key: SecretStr | None = None,
        auth_header: str = "Authorization",
        auth_scheme: str | None = "Bearer",
        ttl_seconds: float | None = None,
        finalized: bool = False,
        force_refresh: bool = False,
        use_cache: bool = True,
    ) -> HttpFetchResult:
        """Executa GET local-first (cache -> rate/quota -> HTTP com retry)."""
        source_id = validate_source_id(source)
        clean_params = sanitize_cache_params(params, reject_secrets=True)
        clean_endpoint = "/" + endpoint.lstrip("/") if endpoint else ""
        full_url = base_url.rstrip("/") + clean_endpoint

        secret_values: list[str] = []
        req_headers: dict[str, str] = {"User-Agent": self._user_agent}
        if headers:
            for k, v in headers.items():
                if k.strip().lower() in _SECRET_HEADER_NAMES:
                    secret_values.append(v)
                req_headers[k] = v
        if api_key is not None:
            raw_secret = api_key.get_secret_value()
            secret_values.append(raw_secret)
            req_headers[auth_header] = f"{auth_scheme} {raw_secret}" if auth_scheme else raw_secret

        secrets_tuple = tuple(s for s in secret_values if s)

        # 1. Consulta cache local-first antes de gastar cota ou abrir rede
        if use_cache and self._cache is not None:
            cached = self._cache.get_if_fresh(
                source_id,
                clean_endpoint or "/",
                params=clean_params,
                ttl_seconds=ttl_seconds,
                force_refresh=force_refresh,
                now=self._now_fn(),
            )
            if cached is not None:
                logger.debug(
                    "Cache HIT source=%s endpoint=%s hash=%s finalized=%s",
                    source_id,
                    clean_endpoint or "/",
                    cached.content_hash[:12],
                    cached.finalized,
                )
                return HttpFetchResult(
                    source=source_id,
                    endpoint=clean_endpoint or "/",
                    status_code=cached.status_code,
                    body=cached.body,
                    content_hash=cached.content_hash,
                    fetched_at=cached.fetched_at,
                    from_cache=True,
                    changed=False,
                    attempts=0,
                    content_type=cached.content_type,
                )

        # 2. Loop de tentativas limitado (transporte, 429 e 5xx; 4xx permanente falha imediato)
        safe_url = sanitize_url(full_url, secrets_tuple)
        safe_headers = sanitize_headers(req_headers, secrets_tuple)
        attempts = 0
        last_transport_err: str | None = None
        last_status_code: int | None = None

        while attempts < self._retry.max_attempts:
            attempts += 1
            self._rate_manager.acquire(source_id)
            logger.debug(
                "HTTP GET attempt=%d/%d source=%s url=%s headers=%s",
                attempts,
                self._retry.max_attempts,
                source_id,
                safe_url,
                safe_headers,
            )
            try:
                response = self._client.get(
                    full_url,
                    params=clean_params or None,
                    headers=req_headers,
                )
            except httpx.TransportError as exc:
                last_transport_err = redact_text(f"{type(exc).__name__}: {exc}", secrets_tuple)
                logger.warning(
                    "Erro de transporte source=%s url=%s attempt=%d/%d err=%s",
                    source_id,
                    safe_url,
                    attempts,
                    self._retry.max_attempts,
                    last_transport_err,
                )
                if attempts >= self._retry.max_attempts:
                    raise HttpTransportExhaustedError(
                        str(source_id), safe_url, attempts, last_transport_err
                    ) from exc
                delay = self._retry.backoff_for_attempt(attempts)
                if delay > 0:
                    self._sleep_fn(delay)
                continue

            status_code = response.status_code
            last_status_code = status_code

            if 200 <= status_code < 300:
                now = self._now_fn().astimezone(timezone.utc)
                body = response.content
                content_type = response.headers.get("content-type")
                if use_cache and self._cache is not None:
                    stored = self._cache.put(
                        source_id,
                        clean_endpoint or "/",
                        body,
                        status_code,
                        params=clean_params,
                        content_type=content_type,
                        finalized=finalized,
                        fetched_at=now,
                        force_update_finalized=force_refresh,
                    )
                    return HttpFetchResult(
                        source=source_id,
                        endpoint=clean_endpoint or "/",
                        status_code=status_code,
                        body=stored.body,
                        content_hash=stored.content_hash,
                        fetched_at=stored.fetched_at,
                        from_cache=False,
                        changed=stored.changed,
                        attempts=attempts,
                        content_type=stored.content_type,
                    )
                return HttpFetchResult(
                    source=source_id,
                    endpoint=clean_endpoint or "/",
                    status_code=status_code,
                    body=body,
                    content_hash=None,
                    fetched_at=now,
                    from_cache=False,
                    changed=True,
                    attempts=attempts,
                    content_type=content_type,
                )

            # 4xx permanente (exceto 429) nunca retenta
            if 400 <= status_code < 500 and status_code != 429:
                logger.warning(
                    "HTTP %d permanente (sem retry) source=%s url=%s",
                    status_code,
                    source_id,
                    safe_url,
                )
                raise HttpStatusError(str(source_id), status_code, safe_url, attempts)

            # 429 ou 5xx: retry respeitando Retry-After ou backoff exponencial
            if status_code == 429 or 500 <= status_code < 600:
                if attempts >= self._retry.max_attempts:
                    raise HttpStatusError(str(source_id), status_code, safe_url, attempts)
                now = self._now_fn().astimezone(timezone.utc)
                retry_after = parse_retry_after(response.headers.get("Retry-After"), now=now)
                if retry_after is not None:
                    delay = min(retry_after, self._retry.max_retry_after_seconds)
                else:
                    delay = self._retry.backoff_for_attempt(attempts)
                logger.warning(
                    "HTTP %d transitorio source=%s url=%s attempt=%d/%d wait=%.2fs",
                    status_code,
                    source_id,
                    safe_url,
                    attempts,
                    self._retry.max_attempts,
                    delay,
                )
                if delay > 0:
                    self._sleep_fn(delay)
                continue

            raise HttpStatusError(str(source_id), status_code, safe_url, attempts)

        if last_status_code is not None:
            raise HttpStatusError(str(source_id), last_status_code, safe_url, attempts)
        raise HttpTransportExhaustedError(
            str(source_id), safe_url, attempts, last_transport_err or "erro desconhecido"
        )


__all__ = [
    "HttpClient",
    "HttpClientError",
    "HttpFetchResult",
    "HttpStatusError",
    "HttpTransportExhaustedError",
    "OriginLimitConfig",
    "OriginRateAndQuotaManager",
    "QuotaExceededError",
    "QuotaUsage",
    "RetryConfig",
    "default_origin_limits",
    "parse_retry_after",
    "redact_text",
    "sanitize_headers",
    "sanitize_url",
]
