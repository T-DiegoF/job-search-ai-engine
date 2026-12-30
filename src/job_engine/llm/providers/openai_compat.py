"""Shared OpenAI-compatible Chat Completions helpers for live and local servers."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import StreamChunk, TokenUsage
from job_engine.llm.providers.http import map_httpx_error, raise_for_provider_status

JSON_CONTENT_TYPE = "application/json"
SSE_DONE = "[DONE]"


def openai_compat_headers(api_key: str) -> dict[str, str]:
    """Return bearer headers for an OpenAI-compatible Chat Completions server."""
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": JSON_CONTENT_TYPE,
    }


def usage_from_openai(raw: dict[str, Any]) -> TokenUsage:
    """Normalize OpenAI-style usage, including cache and reasoning details."""
    prompt_details = raw.get("prompt_tokens_details") or {}
    completion_details = raw.get("completion_tokens_details") or {}
    return TokenUsage(
        prompt_tokens=int(raw.get("prompt_tokens") or 0),
        completion_tokens=int(raw.get("completion_tokens") or 0),
        cached_tokens=int(prompt_details.get("cached_tokens") or 0),
        reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0),
    )


def content_from_openai(data: dict[str, Any]) -> str:
    """Return the first choice message content, or an empty string."""
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def finish_reason_from_openai(data: dict[str, Any]) -> str | None:
    """Return the first choice finish reason when present."""
    choices = data.get("choices") or []
    if not choices:
        return None
    reason = choices[0].get("finish_reason")
    return reason if isinstance(reason, str) else None


def delta_text_from_openai(event: dict[str, Any]) -> str:
    """Return the streamed text delta from one SSE event."""
    choices = event.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if isinstance(content, str) else ""


async def post_openai_compat_json(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    provider: str,
    invalid_message: str,
) -> dict[str, Any]:
    """POST a JSON payload and require an object response."""
    try:
        response = await client.post(url, headers=headers, json=payload)
        raise_for_provider_status(response, provider=provider)
        data = response.json()
    except LLMError:
        raise
    except Exception as exc:
        raise map_httpx_error(exc, provider=provider) from exc
    if not isinstance(data, dict):
        raise LLMError(LLMErrorType.INVALID_REQUEST, invalid_message)
    return data


async def iter_openai_compat_stream(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    provider: str,
) -> AsyncIterator[StreamChunk]:
    """Yield text, usage, and done chunks from an OpenAI-compatible SSE stream."""
    started = time.perf_counter()
    first_token = True
    usage = TokenUsage()
    finish_reason: str | None = None
    try:
        async with client.stream("POST", url, headers=headers, json=payload) as response:
            if not response.is_success:
                await response.aread()
                raise_for_provider_status(response, provider=provider)
            async for line in response.aiter_lines():
                event = _parse_sse_event(line)
                if event is None:
                    continue
                if event == SSE_DONE:
                    break
                if not isinstance(event, dict):
                    continue
                chunk, first_token, usage, finish_reason = _consume_stream_event(
                    event,
                    started=started,
                    first_token=first_token,
                    usage=usage,
                    finish_reason=finish_reason,
                )
                if chunk is not None:
                    yield chunk
    except LLMError:
        raise
    except Exception as exc:
        raise map_httpx_error(exc, provider=provider) from exc
    latency_ms = (time.perf_counter() - started) * 1000
    yield StreamChunk(type="usage", usage=usage, latency_ms=latency_ms)
    yield StreamChunk(type="done", latency_ms=latency_ms, finish_reason=finish_reason)


def _parse_sse_event(line: str) -> dict[str, Any] | str | None:
    if not line.startswith("data:"):
        return None
    data_str = line[5:].strip()
    if data_str == SSE_DONE:
        return SSE_DONE
    parsed = json.loads(data_str)
    return parsed if isinstance(parsed, dict) else None


def _consume_stream_event(
    event: dict[str, Any],
    *,
    started: float,
    first_token: bool,
    usage: TokenUsage,
    finish_reason: str | None,
) -> tuple[StreamChunk | None, bool, TokenUsage, str | None]:
    chunk: StreamChunk | None = None
    delta = delta_text_from_openai(event)
    next_first = first_token
    if delta:
        ttft = (time.perf_counter() - started) * 1000 if first_token else None
        next_first = False
        chunk = StreamChunk(type="text", text=delta, ttft_ms=ttft)
    next_usage = usage_from_openai(event["usage"]) if event.get("usage") else usage
    next_reason = finish_reason_from_openai(event) or finish_reason
    return chunk, next_first, next_usage, next_reason
