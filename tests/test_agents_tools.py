"""Tool schema validation, fixture lookups, and write-tool approval tests."""

from __future__ import annotations

import math

import pytest
from pydantic import BaseModel, ConfigDict

from job_engine.agents.models import CompanyQuery
from job_engine.agents.sources import FixtureResearchDataSource, LiveResearchDataSource
from job_engine.agents.tools import Tool, ToolRegistry, build_research_registry
from job_engine.agents.urls import is_public_http_url


class _NoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str


class _NoteOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stored: bool
    note: str


async def _store_note(payload: _NoteInput) -> _NoteOutput:
    return _NoteOutput(stored=True, note=payload.note)


def test_research_tools_export_json_schema_and_are_read_only() -> None:
    registry = build_research_registry(FixtureResearchDataSource())
    schemas = registry.schemas()
    names = {item["name"] for item in schemas}
    assert names == {
        "fetch_company_overview",
        "fetch_company_engineering_signals",
        "check_company_size_and_funding",
        "find_public_hiring_contacts",
    }
    for item in schemas:
        assert item["read_only"] is True
        assert item["input_schema"]["properties"]["company_name"]
        assert "source_urls" in item["output_schema"]["properties"]


async def test_fixture_tools_return_cited_data_or_not_found() -> None:
    registry = build_research_registry(FixtureResearchDataSource())
    overview = await registry.execute(
        "fetch_company_overview",
        {"company_name": "Andes Labs"},
    )
    assert overview.ok is True
    assert overview.output_payload is not None
    assert overview.output_payload["found"] is True
    assert overview.source_urls
    assert all(is_public_http_url(url) for url in overview.source_urls)
    assert overview.latency_ms >= 0
    assert math.isclose(overview.latency_ms, overview.latency_ms)

    missing = await registry.execute(
        "find_public_hiring_contacts",
        {"company_name": "Northstar Cloud"},
    )
    assert missing.ok is True
    assert missing.output_payload is not None
    assert missing.output_payload["found"] is False
    assert missing.output_payload["contacts"] == []

    unknown = await registry.execute(
        "fetch_company_overview",
        {"company_name": "Stealth Harbor LLC"},
    )
    assert unknown.output_payload is not None
    assert unknown.output_payload["found"] is False
    assert unknown.output_payload["summary"] is None


async def test_tool_rejects_invalid_input() -> None:
    registry = build_research_registry(FixtureResearchDataSource())
    result = await registry.execute("fetch_company_overview", {"company_name": ""})
    assert result.ok is False
    assert result.error is not None


async def test_write_tool_requires_human_approval() -> None:
    registry = ToolRegistry(
        [
            Tool(
                name="store_research_note",
                description="Side-effecting note store used only in tests.",
                input_model=_NoteInput,
                output_model=_NoteOutput,
                handler=_store_note,
                read_only=False,
            )
        ]
    )
    denied = await registry.execute("store_research_note", {"note": "do not write"})
    assert denied.ok is False
    assert denied.read_only is False
    assert denied.error is not None
    assert "approval" in denied.error

    allowed = await registry.execute(
        "store_research_note",
        {"note": "approved"},
        approved=True,
    )
    assert allowed.ok is True
    assert allowed.output_payload == {"stored": True, "note": "approved"}


def test_company_query_and_url_validation() -> None:
    query = CompanyQuery(company_name="  Andes   Labs ")
    assert query.company_name == "Andes Labs"
    assert is_public_http_url("https://andeslabs.example/careers") is True
    assert is_public_http_url("http://127.0.0.1/secret") is False
    assert is_public_http_url("javascript:alert(1)") is False
    with pytest.raises(ValueError):
        CompanyQuery(company_name="   ")


async def test_live_source_returns_not_found_without_inventing_contacts() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"title": "Not found"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    source = LiveResearchDataSource(client)
    try:
        overview = await source.fetch_overview("Definitely Missing Co")
        contacts = await source.find_hiring_contacts("Definitely Missing Co")
        size = await source.fetch_size_and_funding("Definitely Missing Co")
    finally:
        await client.aclose()
    assert overview.found is False
    assert contacts.found is False
    assert contacts.contacts == []
    assert size.found is False
    assert size.funding_stage is None
