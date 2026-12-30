"""Build instrumented clients for offline or live eval runs."""

from __future__ import annotations

from job_engine.config import Settings
from job_engine.db.telemetry import TelemetryRepository
from job_engine.evals.offline import EvalMockResponder
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.factory import build_provider
from job_engine.llm.providers.mock import MockLLMProvider


def build_eval_client(
    settings: Settings,
    telemetry: TelemetryRepository,
    *,
    mode: str,
) -> InstrumentedLLMClient:
    """Create an eval client. Offline mode never requires API keys."""
    provider_name = mode.lower()
    if provider_name in {"mock", "offline", "fixture"}:
        provider = MockLLMProvider(
            latency_ms=settings.llm_mock_latency_ms,
            response_factory=EvalMockResponder(),
        )
        return InstrumentedLLMClient(
            provider,
            telemetry,
            max_attempts=settings.llm_max_attempts,
        )
    live_mode = provider_name if provider_name in {"openai", "anthropic"} else settings.llm_provider
    return InstrumentedLLMClient(
        build_provider(settings, mode=live_mode),
        telemetry,
        max_attempts=settings.llm_max_attempts,
    )
