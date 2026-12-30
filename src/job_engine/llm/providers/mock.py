"""Deterministic mock provider for offline CI tests and reproducible benchmarks."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import AsyncIterator, Callable
from decimal import Decimal

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import (
    BatchJobRequest,
    BatchJobResult,
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
)
from job_engine.llm.pricing import estimate_cost_usd, get_model_pricing
from job_engine.llm.tokens import estimate_request_tokens, estimate_text_tokens

ResponseFactory = Callable[[LLMRequest], str]


def _default_content(request: LLMRequest) -> str:
    digest = hashlib.sha256(
        f"{request.model}|{request.task_name}|{request.messages[-1].content}".encode()
    ).hexdigest()[:12]
    return f"mock:{request.task_name}:{digest}"


class MockLLMProvider:
    """In-process provider with configurable latency, tokens, errors, and streaming."""

    name = "mock"

    def __init__(
        self,
        *,
        latency_ms: float = 12.0,
        ttft_ms: float = 4.0,
        completion_tokens: int | None = None,
        cached_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
        error_sequence: list[LLMErrorType] | None = None,
        response_factory: ResponseFactory | None = None,
        stream_chunk_size: int = 8,
    ) -> None:
        self.latency_ms = latency_ms
        self.ttft_ms = ttft_ms
        self.completion_tokens = completion_tokens
        self.cached_tokens = cached_tokens
        self.cache_write_tokens = cache_write_tokens
        self.reasoning_tokens = reasoning_tokens
        self._errors = list(error_sequence or [])
        self.response_factory = response_factory or _default_content
        self.stream_chunk_size = max(1, stream_chunk_size)
        self.calls: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        self._maybe_raise()
        started = time.perf_counter()
        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000)
        content = self.response_factory(request)
        usage = self._usage_for(request, content)
        latency_ms = max(self.latency_ms, (time.perf_counter() - started) * 1000)
        return LLMResponse(
            request_id=request.request_id or "mock-request",
            provider=self.name,
            model=request.model,
            content=content,
            usage=usage,
            finish_reason="stop",
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(request.model, usage, is_batch=request.is_batch),
            is_batch=request.is_batch,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        self.calls.append(request)
        self._maybe_raise()
        started = time.perf_counter()
        if self.ttft_ms > 0:
            await asyncio.sleep(self.ttft_ms / 1000)
        content = self.response_factory(request)
        first = True
        for index in range(0, len(content), self.stream_chunk_size):
            piece = content[index : index + self.stream_chunk_size]
            ttft = (time.perf_counter() - started) * 1000 if first else None
            first = False
            yield StreamChunk(type="text", text=piece, ttft_ms=ttft)
        remaining = max(0.0, self.latency_ms - self.ttft_ms)
        if remaining > 0:
            await asyncio.sleep(remaining / 1000)
        usage = self._usage_for(request, content)
        latency_ms = (time.perf_counter() - started) * 1000
        yield StreamChunk(type="usage", usage=usage, latency_ms=latency_ms)
        yield StreamChunk(type="done", latency_ms=latency_ms, finish_reason="stop")

    async def submit_batch(self, request: BatchJobRequest) -> BatchJobResult:
        results: list[LLMResponse] = []
        errors: list[str] = []
        for item in request.requests:
            batched = item.model_copy(update={"is_batch": True, "task_name": request.task_name})
            try:
                results.append(await self.complete(batched))
            except LLMError as exc:
                errors.append(exc.message)
        total = sum((item.estimated_cost_usd for item in results), Decimal("0"))
        return BatchJobResult(
            job_id=f"mock-batch-{len(self.calls)}",
            status="failed" if errors and not results else "completed",
            results=results,
            total_cost_usd=total,
            batch_discount_applied=True,
            errors=errors,
        )

    async def aclose(self) -> None:
        return None

    def _maybe_raise(self) -> None:
        if not self._errors:
            return
        error_type = self._errors.pop(0)
        raise LLMError(error_type, f"mock {error_type.value}")

    def _usage_for(self, request: LLMRequest, content: str) -> TokenUsage:
        prompt_tokens = estimate_request_tokens(request)
        completion = self.completion_tokens
        if completion is None:
            completion = max(1, estimate_text_tokens(content))
        reasoning = self.reasoning_tokens
        if reasoning == 0 and get_model_pricing(request.model).is_reasoning_model:
            reasoning = max(1, completion // 2)
            completion = completion + reasoning
        cached = min(self.cached_tokens, prompt_tokens)
        cache_write = min(self.cache_write_tokens, max(0, prompt_tokens - cached))
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion,
            cached_tokens=cached,
            cache_write_tokens=cache_write,
            reasoning_tokens=reasoning,
        )
