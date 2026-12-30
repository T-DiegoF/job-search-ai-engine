"""OpenAI Chat Completions adapter using async httpx."""

from __future__ import annotations

import json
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
    TokenUsage,
)
from job_engine.llm.pricing import estimate_cost_usd, get_model_pricing
from job_engine.llm.providers.http import map_httpx_error, raise_for_provider_status

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"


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
        data = await self._post_json(payload)
        usage = _usage_from_openai(data.get("usage") or {})
        content = _content_from_openai(data)
        latency_ms = (time.perf_counter() - started) * 1000
        return LLMResponse(
            request_id=request.request_id or str(data.get("id") or "openai-request"),
            provider=self.name,
            model=request.model,
            content=content,
            usage=usage,
            finish_reason=_finish_reason(data),
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(request.model, usage, is_batch=request.is_batch),
            is_batch=request.is_batch,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        started = time.perf_counter()
        payload = self._build_payload(request, stream=True)
        headers = self._headers()
        first_token = True
        usage = TokenUsage()
        finish_reason: str | None = None
        try:
            async with self._client.stream(
                "POST", self._base_url, headers=headers, json=payload
            ) as response:
                if not response.is_success:
                    await response.aread()
                    raise_for_provider_status(response, provider=self.name)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    event = json.loads(data_str)
                    delta = _delta_text(event)
                    if delta:
                        ttft = (time.perf_counter() - started) * 1000 if first_token else None
                        first_token = False
                        yield StreamChunk(type="text", text=delta, ttft_ms=ttft)
                    if event.get("usage"):
                        usage = _usage_from_openai(event["usage"])
                    finish_reason = _finish_reason(event) or finish_reason
        except LLMError:
            raise
        except Exception as exc:
            raise map_httpx_error(exc, provider=self.name) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        yield StreamChunk(type="usage", usage=usage, latency_ms=latency_ms)
        yield StreamChunk(type="done", latency_ms=latency_ms, finish_reason=finish_reason)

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
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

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

    async def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(
                self._base_url, headers=self._headers(), json=payload
            )
            raise_for_provider_status(response, provider=self.name)
            data = response.json()
        except LLMError:
            raise
        except Exception as exc:
            raise map_httpx_error(exc, provider=self.name) from exc
        if not isinstance(data, dict):
            raise LLMError(LLMErrorType.INVALID_REQUEST, "OpenAI returned a non-object payload")
        return data


def _usage_from_openai(raw: dict[str, Any]) -> TokenUsage:
    prompt_details = raw.get("prompt_tokens_details") or {}
    completion_details = raw.get("completion_tokens_details") or {}
    cached = int(prompt_details.get("cached_tokens") or 0)
    reasoning = int(completion_details.get("reasoning_tokens") or 0)
    return TokenUsage(
        prompt_tokens=int(raw.get("prompt_tokens") or 0),
        completion_tokens=int(raw.get("completion_tokens") or 0),
        cached_tokens=cached,
        reasoning_tokens=reasoning,
    )


def _content_from_openai(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _finish_reason(data: dict[str, Any]) -> str | None:
    choices = data.get("choices") or []
    if not choices:
        return None
    reason = choices[0].get("finish_reason")
    return reason if isinstance(reason, str) else None


def _delta_text(event: dict[str, Any]) -> str:
    choices = event.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if isinstance(content, str) else ""
