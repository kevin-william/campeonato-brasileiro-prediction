"""Contrato real do HttpClient sem rede ou nova coleta."""

import httpx

from cbp.sources.cache import RawCache
from cbp.sources.football_data.client import FootballDataClient
from cbp.sources.http import HttpClient


def test_fetch_csv_uses_real_http_contract_and_local_cache(app_config, tmp_path):
    seen = []

    def respond(request):
        seen.append(str(request.url))
        return httpx.Response(200, content=b"Date,Home,Away\n", request=request)

    cache = RawCache(tmp_path / "raw")
    with HttpClient(cache=cache, transport=httpx.MockTransport(respond)) as http:
        client = FootballDataClient(config=app_config, http_client=http,
                                    csv_url="https://example.test/new/BRA.csv")
        first = client.fetch_bra_csv()
        second = client.fetch_bra_csv()
    assert seen == ["https://example.test/new/BRA.csv"]
    assert first.csv_text == second.csv_text == "Date,Home,Away\n"
    assert first.content_hash == second.content_hash
    assert not first.from_cache and second.from_cache
