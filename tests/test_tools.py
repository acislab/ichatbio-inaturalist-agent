"""
Checks that the tools, schema, entrypoint helpers and util work together. No LLM key or network is needed: the LLM call
and the HTTP call are replaced with fakes.
"""
import json
from types import SimpleNamespace

import pytest
from ichatbio.agent_response import ArtifactResponse, DirectResponse, ResponseContext
from ichatbio.test_utils import InMemoryResponseChannel

from schema import ObservationsQueryParams
from tools import find_media_records as media_mod
from tools import find_occurrence_records as find_mod
from tools.context import current_context
import tools.util as tutil
from tools.util import upsize_photo_urls

RUNTIME = SimpleNamespace(state={"messages": []})


# Fake answers from the iNaturalist taxa API, so no test needs the network
TAXA = {
    "rattus rattus": [{"id": 12345, "name": "Rattus rattus", "rank": "species"}],
    "aves": [
        {"id": 3, "name": "Aves", "rank": "class"},
        {"id": 999, "name": "Avesta", "rank": "genus"},  # a fuzzy match that must not be picked
    ],
}


@pytest.fixture(autouse=True)
def fake_taxa(monkeypatch):
    lookups = []

    async def _fetch_taxa(name):
        lookups.append(name)
        return TAXA.get(name.strip().casefold(), [])

    monkeypatch.setattr(tutil, "fetch_taxa", _fetch_taxa)
    return lookups


@pytest.fixture
def messages():
    return []


@pytest.fixture
def context(messages):
    ctx = ResponseContext(InMemoryResponseChannel(messages))
    token = current_context.set(ctx)
    yield ctx
    current_context.reset(token)


def fake_generate(params, description="Test artifact", warnings=""):
    async def _generate(request, system_prompt, model, history):
        return "plan", params, description, warnings

    return _generate


def fake_query(results, total, seen):
    async def _query(url):
        seen.append(url)
        return "200 OK", True, {"total_results": total, "results": results}

    return _query


def kinds(messages):
    return [type(m).__name__ for m in messages]


@pytest.mark.parametrize("mod", [find_mod, media_mod])
def test_system_prompt_builds_and_contains_examples(mod):
    prompt = mod.get_system_prompt()
    assert "# Examples" in prompt
    assert "Example 0" in prompt


@pytest.mark.parametrize("mod", [find_mod, media_mod])
def test_tool_has_name_and_description(mod):
    tool = getattr(mod, mod.__name__.split(".")[-1])
    assert tool.name == mod.__name__.split(".")[-1]
    assert tool.description.strip()


@pytest.mark.asyncio
async def test_find_builds_url_from_schema_and_makes_artifact(context, messages, monkeypatch):
    seen = []
    params = ObservationsQueryParams(taxon_name="Rattus rattus", photos=True, quality_grade="research")
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(params))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 10, seen))

    result = await find_mod.find_occurrence_records.coroutine(request="rats", runtime=RUNTIME)

    assert "photos=true" in seen[0]
    assert "taxon_id=12345" in seen[0]
    assert "taxon_name" not in seen[0]
    assert seen[0].startswith("https://api.inaturalist.org/v2/observations?")
    assert "fields=all" in seen[0]
    assert "order_by=random" in seen[0]
    artifact = next(m for m in messages if isinstance(m, ArtifactResponse))
    assert artifact.metadata["total_matching_count"] == 10
    assert artifact.metadata["retrieved_record_count"] == 1
    # the LLM-facing messages never carry artifact content
    assert any(isinstance(m, ArtifactResponse) for m in result)


@pytest.mark.asyncio
async def test_generated_order_by_overrides_the_random_default(context, messages, monkeypatch):
    seen = []
    params = ObservationsQueryParams(taxon_name="Rattus rattus", order_by="created_at", order="desc")
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(params))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 10, seen))

    await find_mod.find_occurrence_records.coroutine(request="newest rats", runtime=RUNTIME)

    assert "order_by=created_at" in seen[0]
    assert "order_by=random" not in seen[0]


@pytest.mark.asyncio
async def test_find_aborts_without_params_and_never_calls_api(context, messages, monkeypatch):
    seen = []
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(None))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query([], 0, seen))

    await find_mod.find_occurrence_records.coroutine(request="blurry birds", runtime=RUNTIME)

    assert seen == []
    assert not any(isinstance(m, ArtifactResponse) for m in messages)


@pytest.mark.asyncio
async def test_find_makes_no_artifact_when_nothing_matches(context, messages, monkeypatch):
    seen = []
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(ObservationsQueryParams(q="zzzz")))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query([], 0, seen))

    await find_mod.find_occurrence_records.coroutine(request="zzzz", runtime=RUNTIME)

    assert not any(isinstance(m, ArtifactResponse) for m in messages)


@pytest.mark.asyncio
async def test_find_reports_http_failure(context, messages, monkeypatch):
    async def failing(url):
        return "500 Internal Server Error", False, {}

    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(ObservationsQueryParams(q="a")))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", failing)

    await find_mod.find_occurrence_records.coroutine(request="a", runtime=RUNTIME)

    assert not any(isinstance(m, ArtifactResponse) for m in messages)


@pytest.mark.asyncio
async def test_find_survives_network_exception(context, messages, monkeypatch):
    async def boom(url):
        raise RuntimeError("network down")

    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(ObservationsQueryParams(q="a")))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", boom)

    await find_mod.find_occurrence_records.coroutine(request="a", runtime=RUNTIME)  # must not raise


@pytest.mark.asyncio
async def test_media_forces_photos_true(context, messages, monkeypatch):
    seen = []
    monkeypatch.setattr(
        media_mod, "generate_search_parameters", fake_generate(ObservationsQueryParams(taxon_name="Rattus rattus"))
    )
    monkeypatch.setattr(media_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 1, seen))

    await media_mod.find_media_records.coroutine(request="photos of rats", runtime=RUNTIME)

    assert "photos=true" in seen[0]
    assert "fields=all" in seen[0]
    assert "order_by=random" in seen[0]


@pytest.mark.asyncio
async def test_media_does_not_force_photos_for_sounds(context, messages, monkeypatch):
    seen = []
    monkeypatch.setattr(
        media_mod, "generate_search_parameters", fake_generate(ObservationsQueryParams(taxon_name="Aves", sounds=True))
    )
    monkeypatch.setattr(media_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 1, seen))

    await media_mod.find_media_records.coroutine(request="bird recordings", runtime=RUNTIME)

    assert "sounds=true" in seen[0]
    assert "photos=true" not in seen[0]
    assert "taxon_id=3" in seen[0]


@pytest.mark.asyncio
async def test_find_searches_the_taxon_id_for_an_exact_name_match(context, messages, monkeypatch, fake_taxa):
    seen = []
    params = ObservationsQueryParams(taxon_name="aves", year=2020)
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(params))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 10, seen))

    await find_mod.find_occurrence_records.coroutine(request="birds in 2020", runtime=RUNTIME)

    assert fake_taxa == ["aves"]
    assert "taxon_id=3" in seen[0]  # the exact match, not the fuzzy "Avesta"
    assert "taxon_name" not in seen[0]
    assert "year=2020" in seen[0]


@pytest.mark.asyncio
async def test_find_falls_back_to_taxon_name_without_an_exact_match(context, messages, monkeypatch):
    seen = []
    params = ObservationsQueryParams(taxon_name="Zzzz zzzz")
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(params))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 10, seen))

    await find_mod.find_occurrence_records.coroutine(request="zzzz", runtime=RUNTIME)

    assert "taxon_name=Zzzz+zzzz" in seen[0]
    assert "taxon_id" not in seen[0]


@pytest.mark.asyncio
async def test_find_still_searches_when_the_taxon_lookup_fails(context, messages, monkeypatch):
    seen = []

    async def failing_lookup(name):
        raise RuntimeError("taxa API down")

    params = ObservationsQueryParams(taxon_name="Rattus rattus")
    monkeypatch.setattr(tutil, "fetch_taxa", failing_lookup)
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(params))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 10, seen))

    await find_mod.find_occurrence_records.coroutine(request="rats", runtime=RUNTIME)

    assert "taxon_name=Rattus+rattus" in seen[0]
    assert any(isinstance(m, ArtifactResponse) for m in messages)


@pytest.mark.asyncio
async def test_find_does_not_look_up_anything_without_a_taxon_name(context, messages, monkeypatch, fake_taxa):
    seen = []
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(ObservationsQueryParams(q="nest")))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 10, seen))

    await find_mod.find_occurrence_records.coroutine(request="nests", runtime=RUNTIME)

    assert fake_taxa == []


@pytest.mark.asyncio
async def test_media_searches_the_taxon_id_for_an_exact_name_match(context, messages, monkeypatch):
    seen = []
    params = ObservationsQueryParams(taxon_name="Rattus rattus")
    monkeypatch.setattr(media_mod, "generate_search_parameters", fake_generate(params))
    monkeypatch.setattr(media_mod, "query_inaturalist_observations", fake_query([{"id": 1}], 1, seen))

    await media_mod.find_media_records.coroutine(request="photos of rats", runtime=RUNTIME)

    assert "taxon_id=12345" in seen[0]
    assert "taxon_name" not in seen[0]


@pytest.mark.asyncio
async def test_capture_restores_channel_after_error(context, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("fail")

    monkeypatch.setattr(find_mod, "generate_search_parameters", boom)
    original = context._channel.submit

    with pytest.raises(RuntimeError):
        await find_mod.find_occurrence_records.coroutine(request="a", runtime=RUNTIME)

    assert context._channel.submit == original


def test_upsize_photo_urls_changes_square_to_original():
    data = {
        "results": [
            {
                "photos": [
                    {"url": "https://example.org/photos/1/square.jpg"},
                    {"url": "https://example.org/photos/2/square.png"},
                ]
            }
        ]
    }

    changed = upsize_photo_urls(data)

    assert changed == 2
    assert data["results"][0]["photos"][0]["url"] == "https://example.org/photos/1/original.jpg"
    assert data["results"][0]["photos"][1]["url"] == "https://example.org/photos/2/original.png"


def test_upsize_photo_urls_leaves_other_urls_alone():
    data = {
        "results": [
            {
                "url": "https://www.inaturalist.org/observations/1",
                "photos": [{"url": "https://example.org/photos/1/original.jpg"}],
                "sounds": [{"file_url": "https://example.org/sounds/1.mp3"}],
            }
        ]
    }
    before = json.dumps(data)

    assert upsize_photo_urls(data) == 0
    assert json.dumps(data) == before


def test_upsize_photo_urls_handles_data_without_photos():
    assert upsize_photo_urls({"total_results": 0, "results": []}) == 0


@pytest.mark.asyncio
async def test_find_artifact_has_full_size_photo_urls(context, messages, monkeypatch):
    seen = []
    results = [{"id": 1, "photos": [{"url": "https://example.org/photos/1/square.jpg"}]}]
    params = ObservationsQueryParams(taxon_name="Rattus rattus", photos=True)
    monkeypatch.setattr(find_mod, "generate_search_parameters", fake_generate(params))
    monkeypatch.setattr(find_mod, "query_inaturalist_observations", fake_query(results, 1, seen))

    await find_mod.find_occurrence_records.coroutine(request="rats", runtime=RUNTIME)

    artifact = next(m for m in messages if isinstance(m, ArtifactResponse))
    data = json.loads(artifact.content)
    assert data["results"][0]["photos"][0]["url"] == "https://example.org/photos/1/original.jpg"
    assert artifact.metadata["source_url"] == seen[0]


@pytest.mark.asyncio
async def test_media_artifact_has_full_size_photo_urls(context, messages, monkeypatch):
    seen = []
    results = [{"id": 1, "photos": [{"url": "https://example.org/photos/1/square.jpg"}]}]
    params = ObservationsQueryParams(taxon_name="Rattus rattus")
    monkeypatch.setattr(media_mod, "generate_search_parameters", fake_generate(params))
    monkeypatch.setattr(media_mod, "query_inaturalist_observations", fake_query(results, 1, seen))

    await media_mod.find_media_records.coroutine(request="photos of rats", runtime=RUNTIME)

    artifact = next(m for m in messages if isinstance(m, ArtifactResponse))
    data = json.loads(artifact.content)
    assert data["results"][0]["photos"][0]["url"] == "https://example.org/photos/1/original.jpg"


def test_llm_response_model_rejects_unknown_parameter():
    with pytest.raises(Exception):
        find_mod.LLMResponseModel(
            plan="x", search_parameters={"taxon_name": "a", "bogus": 1}, artifact_description="d", retry=False
        )


def test_llm_response_model_requires_description_with_params():
    with pytest.raises(Exception):
        find_mod.LLMResponseModel(plan="x", search_parameters={"taxon_name": "a"}, retry=False)