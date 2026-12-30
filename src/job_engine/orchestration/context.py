"""Runtime collaborators shared by daily pipeline nodes."""

from __future__ import annotations

from dataclasses import dataclass

from job_engine.agents.service import CompanyResearchService
from job_engine.applications.service import ApplicationService
from job_engine.config import Settings
from job_engine.db.cards import JobCardRepository
from job_engine.db.repository import JobRepository
from job_engine.db.research import CompanyResearchRepository
from job_engine.db.telemetry import TelemetryRepository
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.filters.engine import HardFilterEngine
from job_engine.orchestration.checkpointer import Checkpointer
from job_engine.orchestration.models import CrashPlan
from job_engine.orchestration.retry import StepRetryPolicy
from job_engine.search.service import SearchService


@dataclass
class PipelineContext:
    """Stores and services used by every daily-pipeline node."""

    settings: Settings
    jobs: JobRepository
    cards: JobCardRepository
    research_reports: CompanyResearchRepository
    telemetry: TelemetryRepository
    extractor: JobCardExtractor
    extraction_prompt_version: str
    extraction_model: str
    filters: HardFilterEngine
    search: SearchService
    research: CompanyResearchService
    applications: ApplicationService
    checkpointer: Checkpointer
    retry_policy: StepRetryPolicy
    crash_plan: CrashPlan
