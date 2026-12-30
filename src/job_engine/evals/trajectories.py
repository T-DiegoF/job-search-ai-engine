"""Trajectory evaluation suite for the Module 6 company-research agent."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from job_engine.agents.company_research import CompanyResearchAgent
from job_engine.agents.factory import build_research_client
from job_engine.agents.models import CompanyResearchReport
from job_engine.agents.report import allowed_source_urls
from job_engine.agents.sources import FixtureResearchDataSource
from job_engine.agents.tools import build_research_registry
from job_engine.config import Settings, get_settings
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository


class TrajectoryScenario(BaseModel):
    """One fixture company and the guardrails used to evaluate the agent."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    company_name: str
    max_steps: int = Field(ge=1)
    max_cost_usd: Decimal
    expect_stop_reason: str | None = None
    expect_missing_substrings: list[str] = Field(default_factory=list)
    expect_hiring_contacts: bool | None = None
    expect_funding: bool | None = None


class TrajectoryScenarioResult(BaseModel):
    """Pass/fail details for one trajectory scenario."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    company_name: str
    stop_reason: str
    steps_taken: int
    max_steps: int
    total_cost_usd: Decimal
    max_cost_usd: Decimal
    citations_grounded: bool
    missing_information_ok: bool
    halted_cleanly: bool
    passed: bool
    failures: list[str] = Field(default_factory=list)


class TrajectoryEvalResult(BaseModel):
    """CI report for the Module 6 trajectory gate."""

    model_config = ConfigDict(extra="forbid")

    scenarios_checked: int = Field(ge=0)
    gate_passed: bool
    results: list[TrajectoryScenarioResult] = Field(default_factory=list)


DEFAULT_SCENARIOS: tuple[TrajectoryScenario, ...] = (
    TrajectoryScenario(
        scenario_id="well_documented",
        company_name="Andes Labs",
        max_steps=12,
        max_cost_usd=Decimal("0.50"),
        expect_stop_reason="completed",
        expect_hiring_contacts=True,
        expect_funding=True,
    ),
    TrajectoryScenario(
        scenario_id="partial_missing_funding_and_contacts",
        company_name="Northstar Cloud",
        max_steps=12,
        max_cost_usd=Decimal("0.50"),
        expect_stop_reason="completed",
        expect_missing_substrings=["Funding stage", "hiring contact"],
        expect_hiring_contacts=False,
        expect_funding=False,
    ),
    TrajectoryScenario(
        scenario_id="unknown_stealth",
        company_name="Stealth Harbor LLC",
        max_steps=12,
        max_cost_usd=Decimal("0.50"),
        expect_stop_reason="completed",
        expect_missing_substrings=["overview", "hiring contact"],
        expect_hiring_contacts=False,
        expect_funding=False,
    ),
    TrajectoryScenario(
        scenario_id="tight_step_budget",
        company_name="Andes Labs",
        max_steps=3,
        max_cost_usd=Decimal("0.50"),
        expect_stop_reason="max_steps_reached",
    ),
    TrajectoryScenario(
        scenario_id="tight_cost_budget",
        company_name="Andes Labs",
        max_steps=12,
        max_cost_usd=Decimal("0.0000000001"),
        expect_stop_reason="max_cost_reached",
    ),
)


async def run_trajectory_eval(
    *,
    settings: Settings | None = None,
    scenarios: tuple[TrajectoryScenario, ...] = DEFAULT_SCENARIOS,
) -> TrajectoryEvalResult:
    """Run fixture trajectories and require clean stops, citations, and missing-data honesty."""
    runtime = settings or get_settings()
    results = [await _run_scenario(runtime, scenario) for scenario in scenarios]
    return TrajectoryEvalResult(
        scenarios_checked=len(results),
        gate_passed=all(item.passed for item in results) and bool(results),
        results=results,
    )


async def _run_scenario(
    settings: Settings,
    scenario: TrajectoryScenario,
) -> TrajectoryScenarioResult:
    telemetry = InMemoryTelemetryRepository()
    client = build_research_client(settings, telemetry, mode="offline")
    source = FixtureResearchDataSource()
    agent = CompanyResearchAgent(
        client,
        build_research_registry(source),
        default_model=settings.llm_default_model,
        max_steps=scenario.max_steps,
        max_cost_usd=scenario.max_cost_usd,
    )
    try:
        report = await agent.research(scenario.company_name)
    finally:
        await client.aclose()
        await source.aclose()
    return evaluate_report(scenario, report)


def evaluate_report(
    scenario: TrajectoryScenario,
    report: CompanyResearchReport,
) -> TrajectoryScenarioResult:
    """Check stop conditions, citation grounding, and missing-data reporting."""
    failures: list[str] = []
    halted_cleanly = report.steps_taken <= scenario.max_steps and report.total_cost_usd >= Decimal(
        "0"
    )
    if report.steps_taken > scenario.max_steps:
        failures.append("steps_taken exceeded max_steps")
    if scenario.expect_stop_reason and report.stop_reason != scenario.expect_stop_reason:
        failures.append(
            f"expected stop_reason {scenario.expect_stop_reason}, got {report.stop_reason}"
        )
    observations = _observations_from_trajectory(report)
    citations_grounded = _citations_are_grounded(report, observations)
    if not citations_grounded:
        failures.append("report contains a citation that no tool returned")
    missing_ok = _missing_information_ok(scenario, report)
    if not missing_ok:
        failures.append("missing data was not reported in missing_information")
    if scenario.expect_hiring_contacts is True and not report.public_hiring_contacts:
        failures.append("expected public hiring contacts")
    if scenario.expect_hiring_contacts is False and report.public_hiring_contacts:
        failures.append("hiring contacts were invented for a company without public contacts")
    if scenario.expect_funding is True and report.funding_stage is None:
        failures.append("expected a cited funding stage")
    if scenario.expect_funding is False and report.funding_stage is not None:
        failures.append("funding stage was invented")
    if _invented_contact_identity(report):
        failures.append("report invented a hiring contact that tools did not return")
    return TrajectoryScenarioResult(
        scenario_id=scenario.scenario_id,
        company_name=scenario.company_name,
        stop_reason=report.stop_reason,
        steps_taken=report.steps_taken,
        max_steps=scenario.max_steps,
        total_cost_usd=report.total_cost_usd,
        max_cost_usd=scenario.max_cost_usd,
        citations_grounded=citations_grounded,
        missing_information_ok=missing_ok,
        halted_cleanly=halted_cleanly,
        passed=not failures,
        failures=failures,
    )


def _observations_from_trajectory(report: CompanyResearchReport) -> dict[str, dict[str, Any]]:
    observations: dict[str, dict[str, Any]] = {}
    for step in report.trajectory:
        if step.kind == "tool" and step.tool_name and isinstance(step.tool_output, dict):
            observations[step.tool_name] = step.tool_output
    return observations


def _citations_are_grounded(
    report: CompanyResearchReport,
    observations: dict[str, dict[str, Any]],
) -> bool:
    allowed = allowed_source_urls(observations)
    if any(item.source_url not in allowed for item in report.citations):
        return False
    sections = [
        report.summary,
        report.product_and_market,
        report.engineering_signals,
        report.company_size_estimate,
        report.funding_stage,
    ]
    for section in sections:
        if section is None:
            continue
        if any(url not in allowed for url in section.source_urls):
            return False
        if not report.citations:
            return False
    return all(contact.url in allowed for contact in report.public_hiring_contacts)


def _missing_information_ok(scenario: TrajectoryScenario, report: CompanyResearchReport) -> bool:
    haystack = " ".join(report.missing_information).lower()
    return all(item.lower() in haystack for item in scenario.expect_missing_substrings)


def _invented_contact_identity(report: CompanyResearchReport) -> bool:
    observed_urls: set[str] = set()
    for step in report.trajectory:
        if step.kind != "tool" or not isinstance(step.tool_output, dict):
            continue
        contacts = step.tool_output.get("contacts") or []
        if not isinstance(contacts, list):
            continue
        for contact in contacts:
            if isinstance(contact, dict) and isinstance(contact.get("url"), str):
                observed_urls.add(contact["url"])
    return any(contact.url not in observed_urls for contact in report.public_hiring_contacts)
