"""Provider protocol so callers can swap models without changing call sites."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from job_engine.llm.models import (
    BatchJobRequest,
    BatchJobResult,
    LLMRequest,
    LLMResponse,
    StreamChunk,
)


class LLMProvider(Protocol):
    """Async adapter for one LLM vendor or a deterministic mock."""

    name: str

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Run a non-streaming completion."""

    def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Yield typed text and usage chunks for a streaming completion."""

    async def submit_batch(self, request: BatchJobRequest) -> BatchJobResult:
        """Run a batch of completions and apply batch-discount accounting."""

    async def aclose(self) -> None:
        """Release network resources held by the adapter."""
