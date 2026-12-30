"""Postgres repository for cited company-research reports."""

from __future__ import annotations

import json

import asyncpg

from job_engine.agents.models import CompanyResearchReport
from job_engine.agents.urls import normalize_company_name

_UPSERT_SQL = """
INSERT INTO company_research_reports (
    company_key, company_name, stop_reason, steps_taken, total_cost_usd,
    payload, trajectory, citations, updated_at
) VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb, now())
ON CONFLICT (company_key) DO UPDATE SET
    company_name = EXCLUDED.company_name,
    stop_reason = EXCLUDED.stop_reason,
    steps_taken = EXCLUDED.steps_taken,
    total_cost_usd = EXCLUDED.total_cost_usd,
    payload = EXCLUDED.payload,
    trajectory = EXCLUDED.trajectory,
    citations = EXCLUDED.citations,
    updated_at = now()
"""


class PostgresCompanyResearchRepository:
    """Postgres-backed company research reports."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def upsert(self, report: CompanyResearchReport) -> CompanyResearchReport:
        payload = report.model_dump(mode="json")
        async with self._pool.acquire() as connection:
            await connection.execute(
                _UPSERT_SQL,
                normalize_company_name(report.company_name),
                report.company_name,
                report.stop_reason,
                report.steps_taken,
                report.total_cost_usd,
                json.dumps(payload),
                json.dumps(payload["trajectory"]),
                json.dumps(payload["citations"]),
            )
        return report

    async def get(self, company_name: str) -> CompanyResearchReport | None:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                "SELECT payload FROM company_research_reports WHERE company_key = $1",
                normalize_company_name(company_name),
            )
        if row is None:
            return None
        payload = row["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return CompanyResearchReport.model_validate(payload)
