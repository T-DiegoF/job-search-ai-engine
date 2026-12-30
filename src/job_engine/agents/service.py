"""Run the research agent and persist the cited report."""

from __future__ import annotations

from decimal import Decimal

from job_engine.agents.factory import build_company_research_agent
from job_engine.agents.models import CompanyResearchReport
from job_engine.config import Settings
from job_engine.db.research import CompanyResearchRepository
from job_engine.llm.client import InstrumentedLLMClient


class CompanyResearchService:
    """Application service for company research runs and lookups."""

    def __init__(
        self,
        settings: Settings,
        client: InstrumentedLLMClient,
        repository: CompanyResearchRepository,
    ) -> None:
        self._settings = settings
        self._client = client
        self._repository = repository

    async def research(
        self,
        company_name: str,
        *,
        source_mode: str | None = None,
        max_steps: int | None = None,
        max_cost_usd: Decimal | None = None,
        model: str | None = None,
    ) -> CompanyResearchReport:
        """Run the agent, store the report, and return it."""
        agent, source = build_company_research_agent(
            self._settings,
            self._client,
            source_mode=source_mode or self._settings.research_source_mode,
            max_steps=max_steps,
            max_cost_usd=max_cost_usd,
        )
        try:
            report = await agent.research(company_name, model=model)
        finally:
            await source.aclose()
        return await self._repository.upsert(report)

    async def get(self, company_name: str) -> CompanyResearchReport | None:
        """Return a previously stored report."""
        return await self._repository.get(company_name)
