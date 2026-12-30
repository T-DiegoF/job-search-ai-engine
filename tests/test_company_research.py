"""Guardrails, citations, missing-data reporting, API, CLI, and trajectory evals."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from job_engine.agents.company_research import CompanyResearchAgent
from job_engine.agents.factory import build_research_client
from job_engine.agents.models import CompanyResearchReport
from job_engine.agents.sources import FixtureResearchDataSource
from job_engine.agents.tools import Tool, build_research_registry
from job_engine.cli import main
from job_engine.config import Settings
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.evals.trajectories import run_trajectory_eval
from job_engine.llm.models import LLMCallRecord


class _NoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str


class _NoteOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stored: bool


async def _store_note(payload: _NoteInput) -> _NoteOutput:
    return _NoteOutput(stored=True)


async def _agent(
    settings: Settings,
    *,
    max_steps: int = 12,
    max_cost_usd: Decimal = Decimal("0.50"),
    extra_tools: list[Tool[Any, Any]] | None = None,
    approved_write_tools: set[str] | None = None,
) -> tuple[CompanyResearchAgent, InMemoryTelemetryRepository]:
    telemetry = InMemoryTelemetryRepository()
    client = build_research_client(settings, telemetry, mode="offline")
    registry = build_research_registry(FixtureResearchDataSource())
    for tool in extra_tools or []:
        registry.register(tool)
    agent = CompanyResearchAgent(
        client,
        registry,
        default_model=settings.llm_default_model,
        max_steps=max_steps,
        max_cost_usd=max_cost_usd,
        approved_write_tools=approved_write_tools,
    )
    return agent, telemetry


async def test_well_documented_company_cites_every_claim(settings: Settings) -> None:
    agent, telemetry = await _agent(settings)
    report = await agent.research("Andes Labs")
    assert report.stop_reason == "completed"
    assert report.steps_taken <= report.max_steps
    assert report.summary is not None
    assert report.funding_stage is not None
    assert report.public_hiring_contacts
    assert report.citations
    allowed = {url for step in report.trajectory for url in step.source_urls}
    assert all(item.source_url in allowed for item in report.citations)
    calls = await telemetry.list_all()
    assert calls
    assert all(isinstance(call, LLMCallRecord) for call in calls)
    assert all(call.task_name == "company_research" for call in calls)
    await agent._client.aclose()


async def test_partial_and_unknown_companies_report_missing_information(
    settings: Settings,
) -> None:
    agent, _telemetry = await _agent(settings)
    partial = await agent.research("Northstar Cloud")
    assert partial.funding_stage is None
    assert partial.public_hiring_contacts == []
    joined = " ".join(partial.missing_information).lower()
    assert "funding" in joined
    assert "hiring contact" in joined

    unknown = await agent.research("Stealth Harbor LLC")
    assert unknown.summary is None
    assert unknown.public_hiring_contacts == []
    unknown_missing = " ".join(unknown.missing_information).lower()
    assert "overview" in unknown_missing
    assert "hiring contact" in unknown_missing
    await agent._client.aclose()


async def test_max_steps_and_max_cost_stop_cleanly(settings: Settings) -> None:
    stepped, _ = await _agent(settings, max_steps=3)
    step_report = await stepped.research("Andes Labs")
    assert step_report.stop_reason == "max_steps_reached"
    assert step_report.steps_taken <= 3
    await stepped._client.aclose()

    costly, _ = await _agent(settings, max_cost_usd=Decimal("0.0000000001"))
    cost_report = await costly.research("Andes Labs")
    assert cost_report.stop_reason == "max_cost_reached"
    assert cost_report.steps_taken <= cost_report.max_steps
    await costly._client.aclose()


async def test_agent_refuses_unapproved_write_tool(settings: Settings) -> None:
    write_tool = Tool(
        name="store_research_note",
        description="Side-effecting note store used only in tests.",
        input_model=_NoteInput,
        output_model=_NoteOutput,
        handler=_store_note,
        read_only=False,
    )
    agent, _ = await _agent(settings, extra_tools=[write_tool])
    denied = await agent._registry.execute(
        "store_research_note",
        {"note": "secret"},
        approved=agent._is_approved("store_research_note"),
    )
    assert denied.ok is False
    assert denied.error is not None
    await agent._client.aclose()

    approved_agent, _ = await _agent(
        settings,
        extra_tools=[write_tool],
        approved_write_tools={"store_research_note"},
    )
    allowed = await approved_agent._registry.execute(
        "store_research_note",
        {"note": "secret"},
        approved=approved_agent._is_approved("store_research_note"),
    )
    assert allowed.ok is True
    await approved_agent._client.aclose()


async def test_trajectory_eval_gate_passes() -> None:
    result = await run_trajectory_eval()
    assert result.scenarios_checked >= 4
    assert result.gate_passed is True
    assert all(item.citations_grounded for item in result.results)
    assert all(item.steps_taken <= item.max_steps for item in result.results)


def test_research_api_round_trip(api_client: TestClient) -> None:
    missing = api_client.get("/research/Andes%20Labs")
    assert missing.status_code == 404
    created = api_client.post("/research/Andes%20Labs", json={"mode": "fixture"})
    assert created.status_code == 200
    report = CompanyResearchReport.model_validate(created.json())
    assert report.company_name == "Andes Labs"
    assert report.citations
    fetched = api_client.get("/research/Andes%20Labs")
    assert fetched.status_code == 200
    assert fetched.json()["company_name"] == "Andes Labs"


def test_cli_research_company_and_eval_trajectories(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as research_exit:
        main(["research-company", "Andes Labs", "--mode", "fixture", "--dry-run"])
    assert research_exit.value.code == 0
    research_out = capsys.readouterr().out
    assert '"company_name": "Andes Labs"' in research_out
    assert '"citations"' in research_out

    with pytest.raises(SystemExit) as eval_exit:
        main(["eval-trajectories", "--format", "json"])
    assert eval_exit.value.code == 0
    eval_out = capsys.readouterr().out
    assert '"gate_passed": true' in eval_out


def test_ui_research_panel_uses_safe_dom(api_client: TestClient) -> None:
    page = api_client.get("/ui")
    assert page.status_code == 200
    assert "Research company" in page.text
    script = api_client.get("/ui/app.js")
    assert "research-company" in script.text
    assert "textContent" in script.text
    assert "innerHTML" not in script.text
