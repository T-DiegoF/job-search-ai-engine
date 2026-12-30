"""Company-research report repository protocol."""

from __future__ import annotations

from typing import Protocol

from job_engine.agents.models import CompanyResearchReport


class CompanyResearchRepository(Protocol):
    """Async persistence API for cited company-research reports."""

    async def upsert(self, report: CompanyResearchReport) -> CompanyResearchReport:
        """Insert or replace the latest report for a company."""

    async def get(self, company_name: str) -> CompanyResearchReport | None:
        """Return the latest report for a company name."""
