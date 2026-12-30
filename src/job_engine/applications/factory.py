"""Build application-generation clients and offline task routers."""

from __future__ import annotations

from job_engine.agents.mock import CompanyResearchMockResponder
from job_engine.applications.mock import ApplicationMockResponder
from job_engine.config import Settings
from job_engine.db.telemetry import TelemetryRepository
from job_engine.extract.mock import ExtractionMockResponder
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.factory import build_provider
from job_engine.llm.models import LLMRequest
from job_engine.llm.providers.mock import MockLLMProvider
from job_engine.prompts.interview import FEEDBACK_TASK, TURN_TASK
from job_engine.voice.mock import InterviewMockResponder


class OfflineTaskRouter:
    """Dispatch offline mock completions by InstrumentedLLMClient task name."""

    def __init__(self) -> None:
        self._extraction = ExtractionMockResponder()
        self._applications = ApplicationMockResponder()
        self._research = CompanyResearchMockResponder()
        self._interview = InterviewMockResponder()

    def __call__(self, request: LLMRequest) -> str:
        if request.task_name == "company_research":
            return self._research(request)
        if request.task_name == "application_generation":
            return self._applications(request)
        if request.task_name in {TURN_TASK, FEEDBACK_TASK}:
            return self._interview(request)
        return self._extraction(request)


def build_generation_client(
    settings: Settings,
    telemetry: TelemetryRepository,
    *,
    mode: str | None = None,
) -> InstrumentedLLMClient:
    """Create an instrumented client that can extract cards and generate packages."""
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
