"""Build research agents, data sources, and offline LLM clients."""

from __future__ import annotations

from decimal import Decimal

from job_engine.agents.company_research import ApprovalHook, CompanyResearchAgent
from job_engine.agents.sources import ResearchDataSource, build_research_source
from job_engine.agents.tools import ToolRegistry, build_research_registry
from job_engine.applications.factory import OfflineTaskRouter
from job_engine.config import Settings
from job_engine.db.telemetry import TelemetryRepository
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.factory import build_provider
from job_engine.llm.providers.mock import MockLLMProvider


def build_research_client(
    settings: Settings,
    telemetry: TelemetryRepository,
    *,
    mode: str | None = None,
) -> InstrumentedLLMClient:
    """Create an instrumented client that can extract, draft, and research."""
    provider_name = (mode or settings.llm_provider).lower()
    if provider_name in {"mock", "offline", "fixture"}:
        provider = MockLLMProvider(
            latency_ms=settings.llm_mock_latency_ms,
            response_factory=OfflineTaskRouter(),
        )
        return InstrumentedLLMClient(
            provider,
            telemetry,
            max_attempts=settings.llm_max_attempts,
        )
    return InstrumentedLLMClient(
        build_provider(settings, mode=provider_name),
        telemetry,
        max_attempts=settings.llm_max_attempts,
    )


def build_company_research_agent(
    settings: Settings,
    client: InstrumentedLLMClient,
    *,
    source_mode: str = "fixture",
    max_steps: int | None = None,
    max_cost_usd: Decimal | None = None,
    approval_hook: ApprovalHook | None = None,
    source: ResearchDataSource | None = None,
    registry: ToolRegistry | None = None,
) -> tuple[CompanyResearchAgent, ResearchDataSource]:
    """Wire the framework-free agent to a fixture or live research source."""
    research_source = source or build_research_source(
        mode=source_mode,
        timeout_seconds=settings.http_timeout_seconds,
        user_agent=settings.http_user_agent,
    )
    tool_registry = registry or build_research_registry(research_source)
    agent = CompanyResearchAgent(
        client,
        tool_registry,
        default_model=settings.llm_default_model,
        max_steps=settings.research_max_steps if max_steps is None else max_steps,
        max_cost_usd=settings.research_max_cost_usd if max_cost_usd is None else max_cost_usd,
        approval_hook=approval_hook,
    )
    return agent, research_source
