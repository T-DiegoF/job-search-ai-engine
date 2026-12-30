"""Build providers and instrumented clients from application settings."""

from __future__ import annotations

from job_engine.config import Settings
from job_engine.db.telemetry import TelemetryRepository
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.protocol import LLMProvider
from job_engine.llm.providers.anthropic import AnthropicProvider
from job_engine.llm.providers.mock import MockLLMProvider
from job_engine.llm.providers.openai import OpenAIProvider


def build_provider(settings: Settings, *, mode: str | None = None) -> LLMProvider:
    """Create a provider adapter. Offline/mock mode never requires API keys."""
    provider_name = (mode or settings.llm_provider).lower()
    if provider_name in {"mock", "offline", "fixture"}:
        return MockLLMProvider(latency_ms=settings.llm_mock_latency_ms)
    if provider_name == "openai":
        if not settings.openai_api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "OPENAI_API_KEY is not set")
        return OpenAIProvider(
            settings.openai_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider_name == "anthropic":
        if not settings.anthropic_api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "ANTHROPIC_API_KEY is not set")
        return AnthropicProvider(
            settings.anthropic_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise LLMError(LLMErrorType.INVALID_REQUEST, f"Unknown LLM provider '{provider_name}'")


def build_llm_client(
    settings: Settings,
    telemetry: TelemetryRepository,
    *,
    mode: str | None = None,
    provider: LLMProvider | None = None,
) -> InstrumentedLLMClient:
    """Wrap the selected provider with instrumentation."""
    adapter = provider or build_provider(settings, mode=mode)
    return InstrumentedLLMClient(
        adapter,
        telemetry,
        max_attempts=settings.llm_max_attempts,
    )
