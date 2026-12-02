"""Testes do HttpClient: retry, Retry-After, rate limit, cotas e sanitizacao (R03)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from cbp.domain import SourceId
from cbp.sources.cache import RawCache, SecretInCacheKeyError
from cbp.sources.http import (
    HttpClient,
    HttpStatusError,
    HttpTransportExhaustedError,
    OriginLimitConfig,
    OriginRateAndQuotaManager,
    QuotaExceededError,
    RetryConfig,
    default_origin_limits,
)


class FakeClockAndSleeper:
    """Relogio e sleeper deterministas para testar rate limit, backoff e cotas sem espera real."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)
        self.sleeps: list[float] = []

    def current_time(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now = self.now + timedelta(seconds=seconds)


def test_retry_on_transport_error_429_retry_after_and_5xx() -> None:
    """Retry cobre erro de transporte, 429 (Retry-After segundos e HTTP-date) e 5xx."""
    clock = FakeClockAndSleeper()
    seen_ua: list[str] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        seen_ua.append(request.headers.get("User-Agent", ""))
        if call_count == 1:
            raise httpx.ReadTimeout("timeout transitorio", request=request)
        if call_count == 2:
            return httpx.Response(429, headers={"Retry-After": "7"}, request=request)
        if call_count == 3:
            return httpx.Response(503, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    rate_mgr = OriginRateAndQuotaManager(
        limits={SourceId("espn"): OriginLimitConfig(SourceId("espn"), requests_per_minute=600.0, min_interval_seconds=0.0)},
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
    )
    with HttpClient(
        user_agent="cbp-test-agent/1.0",
        retry_config=RetryConfig(max_attempts=4, backoff_base_seconds=1.5, backoff_factor=2.0),
        rate_manager=rate_mgr,
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
        transport=httpx.MockTransport(handler),
    ) as client:
        res = client.get(source="espn", base_url="https://api.example.test", endpoint="/summary")

    assert res.status_code == 200
    assert res.json() == {"ok": True}
    assert res.attempts == 4
    assert seen_ua == ["cbp-test-agent/1.0"] * 4
    # Attempt 1 transport -> backoff 1.5s; Attempt 2 429 -> Retry-After 7.0s; Attempt 3 503 -> backoff 6.0s
    assert clock.sleeps == [pytest.approx(1.5), pytest.approx(7.0), pytest.approx(6.0)]


def test_retry_after_http_date_and_bounded_exhaustion() -> None:
    """Retry-After em HTTP-date e respeitado; tentativas sao limitadas."""
    clock = FakeClockAndSleeper(datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc))
    attempts_seen = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_seen
        attempts_seen += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "Wed, 01 Apr 2026 12:00:10 GMT"},
            request=request,
        )

    rate_mgr = OriginRateAndQuotaManager(
        limits={SourceId("espn"): OriginLimitConfig(SourceId("espn"), requests_per_minute=600.0, min_interval_seconds=0.0)},
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
    )
    with HttpClient(
        retry_config=RetryConfig(max_attempts=2),
        rate_manager=rate_mgr,
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(HttpStatusError) as exc_info:
            client.get(source="espn", base_url="https://api.example.test", endpoint="/summary")

    assert exc_info.value.status_code == 429
    assert exc_info.value.attempts == 2
    assert attempts_seen == 2
    assert clock.sleeps == [pytest.approx(10.0)]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_permanent_4xx_never_retries(status_code: int) -> None:
    """Erros 4xx permanentes (exceto 429) falham na primeira tentativa sem retry."""
    clock = FakeClockAndSleeper()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, request=request)

    rate_mgr = OriginRateAndQuotaManager(
        limits={SourceId("dadosfutebol"): OriginLimitConfig(SourceId("dadosfutebol"), requests_per_minute=600.0, min_interval_seconds=0.0)},
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
    )
    with HttpClient(
        retry_config=RetryConfig(max_attempts=4),
        rate_manager=rate_mgr,
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(HttpStatusError) as exc_info:
            client.get(
                source="dadosfutebol",
                base_url="https://api.example.test",
                endpoint="/estatisticas",
            )

    assert exc_info.value.status_code == status_code
    assert exc_info.value.attempts == 1
    assert calls == 1
    assert clock.sleeps == []


def test_transport_exhaustion_raises_sanitized_error() -> None:
    """Erro transitorio persistente esgota max_attempts e lanca HttpTransportExhaustedError."""
    clock = FakeClockAndSleeper()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("connection refused", request=request)

    rate_mgr = OriginRateAndQuotaManager(
        limits={SourceId("espn"): OriginLimitConfig(SourceId("espn"), requests_per_minute=600.0, min_interval_seconds=0.0)},
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
    )
    with HttpClient(
        retry_config=RetryConfig(max_attempts=3, backoff_base_seconds=0.5, backoff_factor=2.0),
        rate_manager=rate_mgr,
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(HttpTransportExhaustedError) as exc_info:
            client.get(source="espn", base_url="https://api.example.test", endpoint="/scoreboard")

    assert exc_info.value.attempts == 3
    assert calls == 3
    assert clock.sleeps == [pytest.approx(0.5), pytest.approx(1.0)]


def test_per_origin_rate_limits_and_daily_monthly_quotas_with_fake_clock(tmp_path: Path) -> None:
    """Relogio fake valida espacamento por origem (incl. ESPN conservador) e cotas diarias/mensais."""
    clock = FakeClockAndSleeper(datetime(2026, 4, 1, 23, 59, 0, tzinfo=timezone.utc))
    state_file = tmp_path / "quota_state.json"

    defaults = default_origin_limits()
    assert defaults[SourceId("espn")].requests_per_minute == 60.0
    assert defaults[SourceId("dadosfutebol")].requests_per_minute == 10.0
    assert defaults[SourceId("dadosfutebol")].daily_quota == 100
    assert defaults[SourceId("dadosfutebol")].monthly_quota == 3000

    limits = {
        SourceId("espn"): OriginLimitConfig(SourceId("espn"), requests_per_minute=60.0),
        SourceId("dadosfutebol"): OriginLimitConfig(
            SourceId("dadosfutebol"),
            requests_per_minute=10.0,
            daily_quota=2,
            monthly_quota=3,
        ),
    }
    mgr = OriginRateAndQuotaManager(
        limits=limits,
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
        state_path=state_file,
    )

    # ESPN: 2 chamadas seguidas -> espacamento de 1.0s
    mgr.acquire("espn")
    mgr.acquire("espn")
    assert clock.sleeps == [pytest.approx(1.0)]

    # dadosfutebol: 10 req/min -> espacamento de 6.0s; daily_quota=2
    mgr.acquire("dadosfutebol")
    mgr.acquire("dadosfutebol")
    assert clock.sleeps[-1] == pytest.approx(6.0)

    with pytest.raises(QuotaExceededError) as daily_err:
        mgr.acquire("dadosfutebol")
    assert daily_err.value.period == "diaria"
    assert daily_err.value.used == 2
    assert daily_err.value.limit == 2

    # Reinicio de processo carrega cotas persistidas em state_path
    restarted = OriginRateAndQuotaManager(
        limits=limits,
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
        state_path=state_file,
    )
    assert restarted.usage("dadosfutebol").daily_used == 2
    assert restarted.usage("dadosfutebol").monthly_used == 2

    # Virada de dia UTC libera cota diaria, mas cota mensal=3 bloqueia a 4a requisicao no mes
    clock.now = datetime(2026, 4, 2, 0, 5, 0, tzinfo=timezone.utc)
    restarted.acquire("dadosfutebol")
    with pytest.raises(QuotaExceededError) as monthly_err:
        restarted.acquire("dadosfutebol")
    assert monthly_err.value.period == "mensal"
    assert monthly_err.value.used == 3
    assert monthly_err.value.limit == 3


def test_http_cache_integration_and_zero_secret_leakage(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cache hit nao consome rede/cota; Authorization e chave nunca aparecem em logs ou cache."""
    clock = FakeClockAndSleeper()
    secret_token = "df_live_ultra_secret_value_4242"
    cache = RawCache(tmp_path / "cache", now_fn=clock.current_time)
    network_calls = 0
    received_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal network_calls
        network_calls += 1
        received_auth.append(request.headers.get("Authorization"))
        return httpx.Response(
            200,
            json={"rodada": 1, "partidas": 10},
            headers={"Content-Type": "application/json"},
            request=request,
        )

    rate_mgr = OriginRateAndQuotaManager(
        limits={
            SourceId("dadosfutebol"): OriginLimitConfig(
                SourceId("dadosfutebol"),
                requests_per_minute=10.0,
                daily_quota=5,
                monthly_quota=10,
            )
        },
        now_fn=clock.current_time,
        sleep_fn=clock.sleep,
    )

    with caplog.at_level(logging.DEBUG, logger="cbp.sources.http"):
        with HttpClient(
            rate_manager=rate_mgr,
            cache=cache,
            now_fn=clock.current_time,
            sleep_fn=clock.sleep,
            transport=httpx.MockTransport(handler),
        ) as client:
            # 1a chamada vai a rede e grava no cache
            r1 = client.get(
                source="dadosfutebol",
                base_url="https://api.dadosfutebol.com.br",
                endpoint="/campeonatos/3/rodadas",
                params={"temporada": 2026},
                api_key=SecretStr(secret_token),
                ttl_seconds=300,
            )
            assert r1.from_cache is False
            assert r1.attempts == 1
            assert network_calls == 1
            assert received_auth == [f"Bearer {secret_token}"]
            assert rate_mgr.usage("dadosfutebol").daily_used == 1

            # 2a chamada dentro do TTL vem do cache sem rede nem gasto de cota
            clock.now += timedelta(seconds=60)
            r2 = client.get(
                source="dadosfutebol",
                base_url="https://api.dadosfutebol.com.br",
                endpoint="/campeonatos/3/rodadas",
                params={"temporada": 2026},
                api_key=SecretStr(secret_token),
                ttl_seconds=300,
            )
            assert r2.from_cache is True
            assert r2.attempts == 0
            assert r2.body == r1.body
            assert network_calls == 1
            assert rate_mgr.usage("dadosfutebol").daily_used == 1

            # Passar chave em params e bloqueado antes de sair para URL ou cache
            with pytest.raises(SecretInCacheKeyError):
                client.get(
                    source="dadosfutebol",
                    base_url="https://api.dadosfutebol.com.br",
                    endpoint="/campeonatos/3/rodadas",
                    params={"api_key": secret_token},
                )

    # Nenhum segredo em logs
    assert secret_token not in caplog.text
    assert f"Bearer {secret_token}" not in caplog.text

    # Nenhum segredo em nenhum arquivo gravado no cache
    for path in (tmp_path / "cache").rglob("*"):
        if path.is_file():
            raw = path.read_bytes()
            assert secret_token.encode("utf-8") not in raw
            assert b"Authorization" not in raw
