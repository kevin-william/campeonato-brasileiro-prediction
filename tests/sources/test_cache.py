"""Testes do RawCache bruto gzip, snapshots imutaveis por hash, TTL e seguranca (R03)."""

from __future__ import annotations

import gzip
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cbp.sources.cache import (
    CacheError,
    RawCache,
    SecretInCacheKeyError,
)


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


def test_put_stores_gzip_content_addressed_and_identical_payload_preserves_mtime(
    tmp_path: Path,
) -> None:
    """Payload identico nao reescreve blob/meta (preserva bytes e mtime) e registra check separado."""
    clock = FakeClock(datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc))
    cache = RawCache(tmp_path / "cache", now_fn=clock)
    payload = b'{"partida": 2706, "placar": "2x2"}'

    first = cache.put(
        "dadosfutebol",
        "/campeonatos/3/rodadas",
        payload,
        200,
        params={"temporada": 2026},
        content_type="application/json",
        finalized=False,
    )
    assert first.changed is True
    assert first.blob_path.exists()
    assert gzip.decompress(first.blob_path.read_bytes()) == payload

    # Ajusta mtime para um valor antigo conhecido para provar que nao ha reescrita
    pinned_ns = 1_700_000_000_000_000_000
    os.utime(first.blob_path, ns=(pinned_ns, pinned_ns))
    os.utime(first.meta_path, ns=(pinned_ns, pinned_ns))
    orig_blob_bytes = first.blob_path.read_bytes()

    clock.advance(120)
    second = cache.put(
        "dadosfutebol",
        "/campeonatos/3/rodadas",
        payload,
        200,
        params={"temporada": 2026},
        content_type="application/json",
        finalized=False,
    )

    assert second.changed is False
    assert second.content_hash == first.content_hash
    assert second.blob_path.read_bytes() == orig_blob_bytes
    assert second.blob_path.stat().st_mtime_ns == pinned_ns
    assert second.meta_path.stat().st_mtime_ns == pinned_ns

    checks = cache.list_refresh_checks(
        "dadosfutebol", "/campeonatos/3/rodadas", params={"temporada": 2026}
    )
    assert len(checks) == 2
    assert checks[0].changed is True
    assert checks[1].changed is False
    assert checks[1].checked_at == clock.now


def test_ttl_refreshes_upcoming_and_preserves_immutable_revisions_and_finalized(
    tmp_path: Path,
) -> None:
    """TTL expira jogos futuros/em andamento; revisoes antigas e finalizados permanecem imutaveis."""
    clock = FakeClock(datetime(2026, 3, 1, 15, 0, tzinfo=timezone.utc))
    cache = RawCache(tmp_path / "cache", now_fn=clock)

    v1_body = b'{"status": "agendado", "placar": null}'
    v2_body = b'{"status": "em_andamento", "placar": "1x0"}'
    v3_body = b'{"status": "finalizado", "placar": "2x1"}'

    snap1 = cache.put("espn", "/summary", v1_body, 200, params={"event": "7001"}, finalized=False)
    clock.advance(30)
    assert cache.get_if_fresh("espn", "/summary", params={"event": "7001"}, ttl_seconds=60) is not None

    clock.advance(35)  # 65s >= 60s -> stale
    assert cache.get_if_fresh("espn", "/summary", params={"event": "7001"}, ttl_seconds=60) is None

    # Atualiza para v2 (em andamento)
    snap2 = cache.put("espn", "/summary", v2_body, 200, params={"event": "7001"}, finalized=False)
    assert snap2.changed is True
    assert snap2.content_hash != snap1.content_hash

    # Finaliza com v3
    clock.advance(3600)
    snap3 = cache.put("espn", "/summary", v3_body, 200, params={"event": "7001"}, finalized=True)
    assert snap3.finalized is True

    # Mesmo 30 dias depois, snapshot finalizado nunca expira por TTL
    clock.advance(30 * 86400)
    fresh_final = cache.get_if_fresh("espn", "/summary", params={"event": "7001"}, ttl_seconds=60)
    assert fresh_final is not None
    assert fresh_final.body == v3_body
    assert fresh_final.finalized is True

    # Todas as revisoes antigas permanecem acessiveis por hash para reprocessamento
    revisions = cache.list_revisions("espn", "/summary", params={"event": "7001"})
    assert [r.content_hash for r in revisions] == [
        snap1.content_hash,
        snap2.content_hash,
        snap3.content_hash,
    ]
    assert cache.get_by_hash("espn", snap1.content_hash) == v1_body
    assert cache.get_by_hash("espn", snap2.content_hash) == v2_body

    # Tentar sobrescrever snapshot finalizado sem force_update_finalized falha
    with pytest.raises(CacheError, match="finalizado"):
        cache.put("espn", "/summary", b'{"tampered": true}', 200, params={"event": "7001"})


def test_secret_params_and_query_strings_are_rejected_from_cache(tmp_path: Path) -> None:
    """Chaves de API, tokens ou query strings em endpoint nunca entram no cache."""
    cache = RawCache(tmp_path / "cache")

    for bad_params in (
        {"api_key": "df_live_secret"},
        {"token": "abc123"},
        {"Authorization": "Bearer xyz"},
    ):
        with pytest.raises(SecretInCacheKeyError):
            cache.put("dadosfutebol", "/rodadas", b"{}", 200, params=bad_params)

    with pytest.raises(SecretInCacheKeyError):
        cache.put("dadosfutebol", "/rodadas?api_key=secret", b"{}", 200)


def test_cleanup_orphans_recovers_interrupted_writes_without_touching_valid_snapshots(
    tmp_path: Path,
) -> None:
    """Arquivos .tmp orfaos de execucoes interrompidas sao limpos preservando snapshots validos."""
    cache = RawCache(tmp_path / "cache")
    snap = cache.put("espn", "/scoreboard", b'{"events": []}', 200, finalized=True)

    orphan = snap.blob_path.with_name(".orphan.1234.tmp")
    orphan.write_bytes(b"partial")
    assert orphan.exists()

    removed = cache.cleanup_orphans()
    assert removed == 1
    assert not orphan.exists()
    assert cache.get("espn", "/scoreboard") is not None
