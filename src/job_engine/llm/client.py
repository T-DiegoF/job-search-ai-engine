"""Instrumented LLM client: guardrails, retries, cost, and telemetry for every call."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from decimal import Decimal
from uuid import uuid4

from job_engine.db.telemetry import TelemetryRepository
from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import (
    BatchJobRequest,
    BatchJobResult,
    LLMCallRecord,
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
)
from job_engine.llm.pricing import estimate_cost_usd, get_model_pricing
from job_engine.llm.protocol import LLMProvider
from job_engine.llm.retry import Sleeper, retry_async
from job_engine.llm.tokens import validate_context_window
from job_engine.logging import get_logger
from job_engine.security.pii import redact_pii

logger = get_logger(__name__)


class InstrumentedLLMClient:
    """Wrap any LLMProvider with context checks, retries, costing, and a ledger write."""

    def __init__(
        self,
        provider: LLMProvider,
        telemetry: TelemetryRepository,
        *,
        max_attempts: int = 3,
        sleeper: Sleeper | None = None,
    ) -> None:
        self._provider = provider
        self._telemetry = telemetry
        self._max_attempts = max_attempts
        self._sleeper = sleeper

    @property
    def provider_name(self) -> str:
        return self._provider.name

    async def complete(self, request: LLMRequest) -> LLMResponse:
        prepared = _prepare_request(request)
        started = time.perf_counter()
        try:
            validate_context_window(prepared)
            response = await self._complete_with_retries(prepared)
        except LLMError as exc:
            await self._record_failure(prepared, exc, started, is_streaming=False)
            raise
        except KeyError as exc:
            error = LLMError(LLMErrorType.INVALID_REQUEST, str(exc))
            await self._record_failure(prepared, error, started, is_streaming=False)
            raise error from exc
        latency_ms = (time.perf_counter() - started) * 1000
        priced = _with_cost(response, prepared, latency_ms=latency_ms, is_streaming=False)
        await self._record_success(prepared, priced)
        return priced

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        prepared = _prepare_request(request)
        started = time.perf_counter()
        assembled: list[str] = []
        usage = TokenUsage()
        ttft_ms: float | None = None
        finish_reason: str | None = None
        try:
            validate_context_window(prepared)
            async for chunk in self._provider.stream(prepared):
                if chunk.type == "text":
                    assembled.append(chunk.text)
                    if ttft_ms is None:
                        ttft_ms = chunk.ttft_ms
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - started) * 1000
                elif chunk.type == "usage" and chunk.usage is not None:
                    usage = chunk.usage
                elif chunk.type == "done":
                    finish_reason = chunk.finish_reason
                yield chunk
        except LLMError as exc:
            await self._record_failure(prepared, exc, started, is_streaming=True, ttft_ms=ttft_ms)
            raise
        except KeyError as exc:
            error = LLMError(LLMErrorType.INVALID_REQUEST, str(exc))
            await self._record_failure(prepared, error, started, is_streaming=True, ttft_ms=ttft_ms)
            raise error from exc
        latency_ms = (time.perf_counter() - started) * 1000
        response = LLMResponse(
            request_id=prepared.request_id or str(uuid4()),
            provider=self._provider.name,
            model=prepared.model,
            content="".join(assembled),
            usage=usage,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            estimated_cost_usd=estimate_cost_usd(prepared.model, usage, is_batch=prepared.is_batch),
            is_streaming=True,
            is_batch=prepared.is_batch,
        )
        await self._record_success(prepared, response)

    async def submit_batch(self, request: BatchJobRequest) -> BatchJobResult:
        prepared_requests = [
            _prepare_request(
                item.model_copy(update={"task_name": request.task_name, "is_batch": True})
            )
            for item in request.requests
        ]
        started = time.perf_counter()
        try:
            for item in prepared_requests:
                validate_context_window(item)
            result = await retry_async(
                lambda: self._provider.submit_batch(
                    BatchJobRequest(requests=prepared_requests, task_name=request.task_name)
                ),
                max_attempts=self._max_attempts,
                sleeper=self._sleeper,
            )
        except LLMError as exc:
            dummy = prepared_requests[0]
            await self._record_failure(dummy, exc, started, is_streaming=False)
            raise
        for response in result.results:
            matching = next(
                (item for item in prepared_requests if item.model == response.model),
                prepared_requests[0],
            )
            priced = _with_cost(
                response,
                matching.model_copy(update={"request_id": response.request_id, "is_batch": True}),
                latency_ms=response.latency_ms,
                is_streaming=False,
            )
            await self._record_success(
                matching.model_copy(update={"request_id": priced.request_id, "is_batch": True}),
                priced,
            )
        return result

    async def aclose(self) -> None:
        await self._provider.aclose()

    async def _complete_with_retries(self, request: LLMRequest) -> LLMResponse:
        async def _once() -> LLMResponse:
            return await self._provider.complete(request)

        return await retry_async(
            _once,
            max_attempts=self._max_attempts,
            sleeper=self._sleeper,
        )

    async def _record_success(self, request: LLMRequest, response: LLMResponse) -> None:
        record = LLMCallRecord(
            id=str(uuid4()),
            request_id=response.request_id,
            task_name=request.task_name,
            provider=response.provider,
            model=response.model,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            cached_tokens=response.usage.cached_tokens,
            reasoning_tokens=response.usage.reasoning_tokens,
            estimated_cost_usd=response.estimated_cost_usd,
            latency_ms=response.latency_ms,
            ttft_ms=response.ttft_ms,
            is_streaming=response.is_streaming,
            is_batch=response.is_batch,
            status="success",
        )
        await self._telemetry.record(record)
        logger.info(
            "llm_call_recorded",
            request_id=record.request_id,
            task_name=record.task_name,
            model=record.model,
            status=record.status,
            cost_usd=str(record.estimated_cost_usd),
        )

    async def _record_failure(
        self,
        request: LLMRequest,
        error: LLMError,
        started: float,
        *,
        is_streaming: bool,
        ttft_ms: float | None = None,
    ) -> None:
        record = LLMCallRecord(
            id=str(uuid4()),
            request_id=request.request_id or str(uuid4()),
            task_name=request.task_name,
            provider=self._provider.name,
            model=request.model,
            estimated_cost_usd=Decimal("0"),
            latency_ms=(time.perf_counter() - started) * 1000,
            ttft_ms=ttft_ms,
            is_streaming=is_streaming,
            is_batch=request.is_batch,
            status="error",
            error_type=error.error_type,
            error_message=redact_pii(error.message),
        )
        await self._telemetry.record(record)
        logger.warning(
            "llm_call_failed",
            request_id=record.request_id,
            task_name=record.task_name,
            model=record.model,
            error_type=error.error_type.value,
        )


def _prepare_request(request: LLMRequest) -> LLMRequest:
    request_id = request.request_id or str(uuid4())
    return request.model_copy(update={"request_id": request_id})


def _with_cost(
    response: LLMResponse,
    request: LLMRequest,
    *,
    latency_ms: float,
    is_streaming: bool,
) -> LLMResponse:
    get_model_pricing(request.model)
    cost = estimate_cost_usd(request.model, response.usage, is_batch=request.is_batch)
    return response.model_copy(
        update={
            "request_id": request.request_id or response.request_id,
            "estimated_cost_usd": cost,
            "latency_ms": latency_ms,
            "is_streaming": is_streaming,
            "is_batch": request.is_batch,
            "provider": response.provider,
        }
    )
