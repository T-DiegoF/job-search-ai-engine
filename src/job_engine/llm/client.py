"""Instrumented LLM client: guardrails, retries, cost, and telemetry for every call."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import TYPE_CHECKING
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

if TYPE_CHECKING:
    from job_engine.ops.runtime import OpsRuntime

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
        ops: OpsRuntime | None = None,
    ) -> None:
        self._provider = provider
        self._telemetry = telemetry
        self._max_attempts = max_attempts
        self._sleeper = sleeper
        self._ops = ops

    @property
    def provider_name(self) -> str:
        return self._provider.name

    async def complete(self, request: LLMRequest) -> LLMResponse:
        prepared = _prepare_request(request)
        started = time.perf_counter()
        from job_engine.ops.runtime import get_ops_runtime
        from job_engine.ops.tracing import get_tracer

        tracer = get_tracer()
        runtime = self._ops or get_ops_runtime()
        cache_hit = False
        fallback_used = False
        with tracer.start_span("llm.complete") as span:
            try:
                if runtime.guards_enabled:
                    priced, cache_hit, fallback_used = await self._complete_guarded(
                        prepared,
                        runtime,
                        started,
                    )
                else:
                    validate_context_window(prepared)
                    response = await self._complete_with_retries(prepared)
                    latency_ms = (time.perf_counter() - started) * 1000
                    priced = _with_cost(
                        response,
                        prepared,
                        latency_ms=latency_ms,
                        is_streaming=False,
                    )
                    await self._record_success(prepared, priced)
            except LLMError as exc:
                await self._record_failure(prepared, exc, started, is_streaming=False)
                raise
            except KeyError as exc:
                error = LLMError(LLMErrorType.INVALID_REQUEST, str(exc))
                await self._record_failure(prepared, error, started, is_streaming=False)
                raise error from exc
            tracer.set_llm_attributes(
                span,
                system=priced.provider,
                model=priced.model,
                input_tokens=priced.usage.prompt_tokens,
                output_tokens=priced.usage.completion_tokens,
                step=prepared.task_name,
                cost_usd=float(priced.estimated_cost_usd),
                cache_hit=cache_hit,
                fallback_used=fallback_used,
            )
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

    async def _complete_guarded(
        self,
        request: LLMRequest,
        runtime: OpsRuntime,
        started: float,
    ) -> tuple[LLMResponse, bool, bool]:
        from job_engine.ops.errors import BudgetExceededError
        from job_engine.ops.metrics import CallObservation

        routed, decision = runtime.router.route_request(request)
        if decision.retirement_migrated:
            await runtime.alerts.note_deprecated_model(decision.requested_model)
        cached = runtime.cache.lookup(routed)
        if cached is not None:
            priced = runtime.cache.response_from_entry(routed, cached)
            priced = priced.model_copy(
                update={
                    "request_id": request.request_id or priced.request_id,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                }
            )
            await self._record_success(routed, priced)
            runtime.record_call(
                CallObservation(
                    task_name=request.task_name,
                    cost_usd=priced.estimated_cost_usd,
                    latency_ms=priced.latency_ms,
                    cache_hit=True,
                    fallback_used=False,
                )
            )
            return priced, True, False
        validate_context_window(routed)
        estimated = estimate_cost_usd(
            routed.model,
            TokenUsage(prompt_tokens=1, completion_tokens=1),
        )
        essential = request.task_name not in {"interview", "interview_feedback"}
        try:
            runtime.limiter.acquire(estimated_cost_usd=estimated, essential=essential)
        except BudgetExceededError:
            await runtime.alerts.note_budget_stop(
                float(runtime.limiter.daily_spend_usd),
                float(runtime.limiter.daily_budget_usd),
            )
            raise
        fallback_used = False
        try:
            response = await self._complete_with_retries(routed)
        except LLMError as exc:
            if not exc.retryable:
                raise
            response = await runtime.fallback_provider.complete(routed)
            fallback_used = True
            runtime.router.fallback_count += 1
            runtime.router.primary_failures += 1
        latency_ms = (time.perf_counter() - started) * 1000
        priced = _with_cost(response, routed, latency_ms=latency_ms, is_streaming=False)
        runtime.limiter.record_spend(priced.estimated_cost_usd)
        runtime.cache.store(routed, priced)
        await self._record_success(routed, priced)
        runtime.record_call(
            CallObservation(
                task_name=request.task_name,
                cost_usd=priced.estimated_cost_usd,
                latency_ms=priced.latency_ms,
                cache_hit=False,
                fallback_used=fallback_used,
            )
        )
        return priced, False, fallback_used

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
