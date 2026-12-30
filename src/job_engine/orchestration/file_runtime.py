"""Persist in-memory daily-pipeline stores so CLI dry-runs can resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from job_engine.agents.models import CompanyResearchReport
from job_engine.applications.models import ApplicationPackage
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.repository import JobListFilters
from job_engine.db.research_memory import InMemoryCompanyResearchRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.domain.job_card import JobCard
from job_engine.domain.models import JobPosting
from job_engine.llm.models import LLMCallRecord
from job_engine.orchestration.context import PipelineContext
from job_engine.orchestration.paths import confined_path, resolve_state_dir

RUNTIME_FILENAME = "runtime.json"


class DailyRuntimeSnapshot:
    """JSON snapshot of jobs, cards, applications, research, and telemetry."""

    def __init__(self, root: Path) -> None:
        self._root = resolve_state_dir(root)
        self._root.mkdir(parents=True, exist_ok=True)

    async def restore(self, ctx: PipelineContext) -> None:
        """Load a previous dry-run snapshot into memory repositories."""
        snapshot_path = confined_path(self._root, RUNTIME_FILENAME)
        if not snapshot_path.is_file():
            return
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return
        await _restore_jobs(ctx, payload.get("jobs") or [])
        await _restore_cards(ctx, payload.get("cards") or [])
        await _restore_applications(ctx, payload.get("applications") or [])
        await _restore_research(ctx, payload.get("research") or [])
        await _restore_telemetry(ctx, payload.get("telemetry") or [])

    async def persist(self, ctx: PipelineContext) -> None:
        """Write the current memory repositories to disk."""
        payload = {
            "jobs": await _dump_jobs(ctx),
            "cards": await _dump_cards(ctx),
            "applications": await _dump_applications(ctx),
            "research": await _dump_research(ctx),
            "telemetry": await _dump_telemetry(ctx),
        }
        snapshot_path = confined_path(self._root, RUNTIME_FILENAME)
        snapshot_path.write_text(json.dumps(payload, default=str), encoding="utf-8")


async def _dump_jobs(ctx: PipelineContext) -> list[dict[str, Any]]:
    jobs = await ctx.jobs.list_jobs(JobListFilters(limit=500, offset=0))
    return [job.model_dump(mode="json") for job in jobs]


async def _restore_jobs(ctx: PipelineContext, rows: list[Any]) -> None:
    jobs = [JobPosting.model_validate(row) for row in rows]
    if jobs:
        await ctx.jobs.upsert_many(jobs)


async def _dump_cards(ctx: PipelineContext) -> list[dict[str, Any]]:
    cards = ctx.cards
    if not isinstance(cards, InMemoryJobCardRepository):
        return []
    return [card.model_dump(mode="json") for card in await cards.list_all()]


async def _restore_cards(ctx: PipelineContext, rows: list[Any]) -> None:
    for row in rows:
        await ctx.cards.upsert(JobCard.model_validate(row))


async def _dump_applications(ctx: PipelineContext) -> list[dict[str, Any]]:
    packages = await ctx.applications.list_packages(limit=200)
    return [package.model_dump(mode="json") for package in packages]


async def _restore_applications(ctx: PipelineContext, rows: list[Any]) -> None:
    for row in rows:
        await ctx.applications.store(ApplicationPackage.model_validate(row))


async def _dump_research(ctx: PipelineContext) -> list[dict[str, Any]]:
    reports = ctx.research_reports
    if not isinstance(reports, InMemoryCompanyResearchRepository):
        return []
    return [report.model_dump(mode="json") for report in await reports.list_all()]


async def _restore_research(ctx: PipelineContext, rows: list[Any]) -> None:
    for row in rows:
        await ctx.research_reports.upsert(CompanyResearchReport.model_validate(row))


async def _dump_telemetry(ctx: PipelineContext) -> list[dict[str, Any]]:
    calls = await ctx.telemetry.list_all()
    return [call.model_dump(mode="json") for call in calls]


async def _restore_telemetry(ctx: PipelineContext, rows: list[Any]) -> None:
    repo = ctx.telemetry
    if not isinstance(repo, InMemoryTelemetryRepository):
        return
    if await repo.list_all():
        return
    for row in rows:
        await repo.record(LLMCallRecord.model_validate(row))


def memory_jobs(ctx: PipelineContext) -> bool:
    """Return True when the job store is the in-memory implementation."""
    return isinstance(ctx.jobs, InMemoryJobRepository)
