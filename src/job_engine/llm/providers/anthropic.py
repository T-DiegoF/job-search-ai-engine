"""Anthropic Messages API adapter, including prompt-caching usage fields."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import (
    BatchJobRequest,
    BatchJobResult,
    ChatMessage,
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
)
from job_engine.llm.pricing import estimate_cost_usd
from job_engine.llm.providers.http import map_httpx_error, raise_for_provider_status

ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider:
    """Async Anthropic adapter with cache-read and cache-write accounting."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
        base_url: str = ANTHROPIC_MESSAGES_URL,
    ) -> None:
        if not api_key:
            raise LLMError(
                LLMErrorType.AUTH_ERROR,
                "ANTHROPIC_API_KEY is required for AnthropicProvider",
            )
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = base_url

    async def complete(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        data = await self._post_json(self._build_payload(request, stream=False))
        usage = _usage_from_anthropic(data.get("usage") or {})
        latency_ms = (time.perf_counter() - started) * 1000
        return LLMResponse(
            request_id=request.request_id or str(data.get("id") or "anthropic-request"),
            provider=self.name,
            model=request.model,
            content=_content_from_anthropic(data),
            usage=usage,
            finish_reason=(
                data.get("stop_reason") if isinstance(data.get("stop_reason"), str) else None
            ),
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(request.model, usage, is_batch=request.is_batch),
            is_batch=request.is_batch,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        started = time.perf_counter()
        first_token = True
        usage = TokenUsage()
        finish_reason: str | None = None
        try:
            async with self._client.stream(
                "POST",
                self._base_url,
                headers=self._headers(),
                json=self._build_payload(request, stream=True),
            ) as response:
                if not response.is_success:
                    await response.aread()
                    raise_for_provider_status(response, provider=self.name)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:].strip() or "{}")
                    event_type = event.get("type")
                    if event_type == "content_block_delta":
                        text = ((event.get("delta") or {}).get("text")) or ""
                        if text:
                            ttft = (time.perf_counter() - started) * 1000 if first_token else None
                            first_token = False
                            yield StreamChunk(type="text", text=text, ttft_ms=ttft)
                    elif event_type == "message_start":
                        usage = _usage_from_anthropic(
                            ((event.get("message") or {}).get("usage")) or {}
                        )
                    elif event_type == "message_delta":
                        delta_usage = event.get("usage") or {}
                        if delta_usage:
                            usage = _merge_anthropic_usage(usage, delta_usage)
                        stop_reason = (event.get("delta") or {}).get("stop_reason")
                        if isinstance(stop_reason, str):
                            finish_reason = stop_reason
        except LLMError:
            raise
        except Exception as exc:
            raise map_httpx_error(exc, provider=self.name) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        yield StreamChunk(type="usage", usage=usage, latency_ms=latency_ms)
        yield StreamChunk(type="done", latency_ms=latency_ms, finish_reason=finish_reason)

    async def submit_batch(self, request: BatchJobRequest) -> BatchJobResult:
        from decimal import Decimal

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
            job_id=f"anthropic-batch-{request.task_name}",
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
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

    def _build_payload(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        system_text, messages = _split_system(request.messages)
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.sampling.max_tokens or 1024,
            "stream": stream,
        }
        if system_text:
            payload["system"] = _system_blocks(system_text, request.enable_prompt_cache)
        sampling = request.sampling
        if sampling.temperature is not None:
            payload["temperature"] = sampling.temperature
        if sampling.top_p is not None:
            payload["top_p"] = sampling.top_p
        if sampling.stop:
            payload["stop_sequences"] = sampling.stop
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
            raise LLMError(LLMErrorType.INVALID_REQUEST, "Anthropic returned a non-object payload")
        return data


def _split_system(messages: list[ChatMessage]) -> tuple[str, list[dict[str, str]]]:
    system_parts: list[str] = []
    converted: list[dict[str, str]] = []
    for message in messages:
        if message.role == "system":
            system_parts.append(message.content)
        else:
            converted.append({"role": message.role, "content": message.content})
    return "\n\n".join(system_parts), converted


def _system_blocks(system_text: str, enable_cache: bool) -> str | list[dict[str, Any]]:
    if not enable_cache:
        return system_text
    return [
        {
            "type": "text",
            "text": system_text,
            "cache_control": {"type": "ephemeral"},
        }
    ]


def _usage_from_anthropic(raw: dict[str, Any]) -> TokenUsage:
    input_tokens = int(raw.get("input_tokens") or 0)
    cache_read = int(raw.get("cache_read_input_tokens") or 0)
    cache_write = int(raw.get("cache_creation_input_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or 0)
    thinking = int(raw.get("thinking_tokens") or raw.get("reasoning_tokens") or 0)
    return TokenUsage(
        prompt_tokens=input_tokens + cache_read + cache_write,
        completion_tokens=output_tokens,
        cached_tokens=cache_read,
        cache_write_tokens=cache_write,
        reasoning_tokens=thinking,
    )


def _merge_anthropic_usage(current: TokenUsage, delta: dict[str, Any]) -> TokenUsage:
    output_tokens = int(delta.get("output_tokens") or current.completion_tokens)
    thinking = int(
        delta.get("thinking_tokens") or delta.get("reasoning_tokens") or current.reasoning_tokens
    )
    return current.model_copy(
        update={"completion_tokens": output_tokens, "reasoning_tokens": thinking}
    )


def _content_from_anthropic(data: dict[str, Any]) -> str:
    blocks = data.get("content") or []
    texts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str):
                texts.append(text)
    return "".join(texts)
