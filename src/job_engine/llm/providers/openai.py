"""OpenAI Chat Completions adapter using async httpx."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import (
    BatchJobRequest,
    BatchJobResult,
    LLMRequest,
    LLMResponse,
    StreamChunk,
)
from job_engine.llm.pricing import estimate_cost_usd, get_model_pricing
from job_engine.llm.providers.openai_compat import (
    content_from_openai,
    finish_reason_from_openai,
    iter_openai_compat_stream,
    openai_compat_headers,
    post_openai_compat_json,
    usage_from_openai,
)

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_INVALID_PAYLOAD = "OpenAI returned a non-object payload"


class OpenAIProvider:
    """Async OpenAI adapter with streaming, cache usage, and reasoning tokens."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
        base_url: str = OPENAI_CHAT_URL,
    ) -> None:
        if not api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "OPENAI_API_KEY is required for OpenAIProvider")
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = base_url

    async def complete(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        payload = self._build_payload(request, stream=False)
        data = await post_openai_compat_json(
            self._client,
            self._base_url,
            self._headers(),
            payload,
            provider=self.name,
            invalid_message=OPENAI_INVALID_PAYLOAD,
        )
        usage = usage_from_openai(data.get("usage") or {})
        latency_ms = (time.perf_counter() - started) * 1000
        return LLMResponse(
            request_id=request.request_id or str(data.get("id") or "openai-request"),
            provider=self.name,
            model=request.model,
            content=content_from_openai(data),
            usage=usage,
            finish_reason=finish_reason_from_openai(data),
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(request.model, usage, is_batch=request.is_batch),
            is_batch=request.is_batch,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        payload = self._build_payload(request, stream=True)
        async for chunk in iter_openai_compat_stream(
            self._client,
            self._base_url,
            self._headers(),
            payload,
            provider=self.name,
        ):
            yield chunk

    async def submit_batch(self, request: BatchJobRequest) -> BatchJobResult:
        results: list[LLMResponse] = []
        errors: list[str] = []
        for item in request.requests:
            batched = item.model_copy(update={"is_batch": True, "task_name": request.task_name})
            try:
                results.append(await self.complete(batched))
            except LLMError as exc:
                errors.append(exc.message)
        total = sum((row.estimated_cost_usd for row in results), Decimal("0"))
        return BatchJobResult(
            job_id=f"openai-batch-{request.task_name}",
            status="failed" if errors and not results else "completed",
            results=results,
            total_cost_usd=total,
            batch_discount_applied=True,
            errors=errors,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return openai_compat_headers(self._api_key)

    def _build_payload(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        pricing = get_model_pricing(request.model)
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": stream,
        }
        sampling = request.sampling
        if pricing.is_reasoning_model:
            if sampling.max_tokens is not None:
                payload["max_completion_tokens"] = sampling.max_tokens
            if sampling.reasoning_effort is not None:
                payload["reasoning_effort"] = sampling.reasoning_effort
        else:
            if sampling.temperature is not None:
                payload["temperature"] = sampling.temperature
            if sampling.top_p is not None:
                payload["top_p"] = sampling.top_p
            if sampling.max_tokens is not None:
                payload["max_tokens"] = sampling.max_tokens
        if sampling.stop:
            payload["stop"] = sampling.stop
        if sampling.seed is not None:
            payload["seed"] = sampling.seed
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload
