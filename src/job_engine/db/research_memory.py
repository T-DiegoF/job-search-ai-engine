"""In-memory company-research repository for tests and fixture runs."""

from __future__ import annotations

from job_engine.agents.models import CompanyResearchReport
from job_engine.agents.urls import normalize_company_name


class InMemoryCompanyResearchRepository:
    """Process-local store keyed by normalized company name."""

    def __init__(self) -> None:
        self._reports: dict[str, CompanyResearchReport] = {}

    async def upsert(self, report: CompanyResearchReport) -> CompanyResearchReport:
        self._reports[normalize_company_name(report.company_name)] = report
        return report

    async def get(self, company_name: str) -> CompanyResearchReport | None:
        return self._reports.get(normalize_company_name(company_name))

    async def list_all(self) -> list[CompanyResearchReport]:
        """Return every stored report. Used by CLI dry-run snapshots."""
        return list(self._reports.values())
