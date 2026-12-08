"""
Checks the taxon lookup helpers in tools.util. The iNaturalist taxa API is replaced with fakes, so no network is needed.
"""
import httpx
import pytest

import tools.util as tutil


def fake_taxa(*taxa):
    calls = []

    async def _fetch_taxa(name):
        calls.append(name)
        return list(taxa)

    return _fetch_taxa, calls


@pytest.mark.asyncio
async def test_exact_match_replaces_taxon_name_with_taxon_id(monkeypatch):
    fetch, calls = fake_taxa({"id": 3, "name": "Aves", "rank": "class"})
    monkeypatch.setattr(tutil, "fetch_taxa", fetch)
    params = {"taxon_name": "Aves", "year": 2020}

    message = await tutil.resolve_taxon_name(params)

    assert params == {"taxon_id": 3, "year": 2020}
    assert "taxon_id 3" in message and "class Aves" in message
    assert calls == ["Aves"]


@pytest.mark.asyncio
async def test_match_ignores_capitals_and_surrounding_spaces(monkeypatch):
    fetch, _ = fake_taxa({"id": 3, "name": "Aves", "rank": "class"})
    monkeypatch.setattr(tutil, "fetch_taxa", fetch)
    params = {"taxon_name": " aVES "}

    await tutil.resolve_taxon_name(params)

    assert params == {"taxon_id": 3}


@pytest.mark.asyncio
async def test_fuzzy_results_without_an_exact_name_are_not_used(monkeypatch):
    fetch, _ = fake_taxa({"id": 41660, "name": "Procyonidae", "rank": "family"})
    monkeypatch.setattr(tutil, "fetch_taxa", fetch)
    params = {"taxon_name": "raccoon"}

    message = await tutil.resolve_taxon_name(params)

    assert params == {"taxon_name": "raccoon"}
    assert "plain taxon_name search" in message


@pytest.mark.asyncio
async def test_more_than_one_exact_match_keeps_taxon_name(monkeypatch):
    fetch, _ = fake_taxa(
        {"id": 1, "name": "Morus", "rank": "genus"},
        {"id": 2, "name": "Morus", "rank": "genus"},
    )
    monkeypatch.setattr(tutil, "fetch_taxa", fetch)
    params = {"taxon_name": "Morus"}

    message = await tutil.resolve_taxon_name(params)

    assert params == {"taxon_name": "Morus"}
    assert "More than one taxon" in message


@pytest.mark.asyncio
async def test_failed_lookup_keeps_taxon_name_and_does_not_raise(monkeypatch):
    async def failing(name):
        raise RuntimeError("down")

    monkeypatch.setattr(tutil, "fetch_taxa", failing)
    params = {"taxon_name": "Aves"}

    message = await tutil.resolve_taxon_name(params)

    assert params == {"taxon_name": "Aves"}
    assert "failed" in message


@pytest.mark.asyncio
async def test_nothing_is_looked_up_without_taxon_name_or_when_taxon_id_is_set(monkeypatch):
    fetch, calls = fake_taxa({"id": 3, "name": "Aves", "rank": "class"})
    monkeypatch.setattr(tutil, "fetch_taxa", fetch)

    assert await tutil.resolve_taxon_name({"year": 2020}) is None
    assert await tutil.resolve_taxon_name({"taxon_name": "Aves", "taxon_id": 7}) is None
    assert calls == []


@pytest.mark.asyncio
async def test_fetch_taxa_calls_the_v2_taxa_endpoint(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json={"results": [{"id": 3, "name": "Aves", "rank": "class"}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        tutil.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )

    taxa = await tutil.fetch_taxa("Rattus rattus")

    assert taxa == [{"id": 3, "name": "Aves", "rank": "class"}]
    assert str(seen[0]).startswith("https://api.inaturalist.org/v2/taxa?")
    assert seen[0].params["q"] == "Rattus rattus"
    assert seen[0].params["fields"] == "id,name,rank,preferred_common_name"