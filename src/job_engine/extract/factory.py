"""Build extraction clients and mock providers from settings."""

from __future__ import annotations

from job_engine.config import Settings
from job_engine.db.telemetry import TelemetryRepository
from job_engine.extract.mock import ExtractionMockResponder
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.factory import build_provider
from job_engine.llm.providers.mock import MockLLMProvider


def build_extraction_client(
    settings: Settings,
    telemetry: TelemetryRepository,
    *,
    mode: str | None = None,
    malformed_once_ids: set[str] | None = None,
) -> InstrumentedLLMClient:
    """Create an instrumented client. Offline modes use the extraction mock."""
    provider_name = (mode or settings.llm_provider).lower()
    if provider_name in {"mock", "offline", "fixture"}:
        provider = MockLLMProvider(
            latency_ms=settings.llm_mock_latency_ms,
            response_factory=ExtractionMockResponder(malformed_once_ids=malformed_once_ids),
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
