"""Live-provider adapters exercised with httpx.MockTransport (no network)."""

from __future__ import annotations

import json

import httpx
import pytest

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import ChatMessage, LLMRequest, SamplingConfig
from job_engine.llm.providers.anthropic import AnthropicProvider
from job_engine.llm.providers.openai import OpenAIProvider


def _request(model: str) -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=[
            ChatMessage(role="system", content="Stay factual."),
            ChatMessage(role="user", content="Extract the title."),
        ],
        sampling=SamplingConfig(max_tokens=32, reasoning_effort="low"),
        task_name="provider",
        request_id="req-1",
        enable_prompt_cache=True,
    )


@pytest.mark.asyncio
async def test_openai_complete_maps_cache_and_reasoning_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        assert payload["model"] == "gpt-6.3-astra"
        assert payload["reasoning_effort"] == "low"
        assert "max_completion_tokens" in payload
        body = {
            "id": "chatcmpl-1",
            "choices": [{"message": {"content": "Backend Engineer"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 40,
                "completion_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 10},
                "completion_tokens_details": {"reasoning_tokens": 4},
            },
        }
        return httpx.Response(200, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIProvider("test-key", client=client)
    response = await provider.complete(_request("gpt-6.3-astra"))
    await client.aclose()
    assert response.content == "Backend Engineer"
    assert response.usage.cached_tokens == 10
    assert response.usage.reasoning_tokens == 4
    assert response.estimated_cost_usd > 0


@pytest.mark.asyncio
async def test_openai_rate_limit_is_classified() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIProvider("test-key", client=client)
    with pytest.raises(LLMError) as exc_info:
        await provider.complete(_request("gpt-6-luna"))
    await client.aclose()
    assert exc_info.value.error_type == LLMErrorType.RATE_LIMIT
    assert exc_info.value.retryable is True


@pytest.mark.asyncio
async def test_openai_stream_emits_text_and_usage() -> None:
    sse = "\n".join(
        [
            'data: {"choices":[{"delta":{"content":"Back"}}]}',
            'data: {"choices":[{"delta":{"content":"end"},"finish_reason":"stop"}]}',
            (
                'data: {"choices":[],"usage":{"prompt_tokens":11,'
                '"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":3}}}'
            ),
            "data: [DONE]",
            "",
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIProvider("test-key", client=client)
    chunks = [chunk async for chunk in provider.stream(_request("gpt-6-luna"))]
    await client.aclose()
    text = "".join(chunk.text for chunk in chunks if chunk.type == "text")
    usage_chunks = [chunk for chunk in chunks if chunk.type == "usage"]
    assert text == "Backend"
    assert usage_chunks[0].usage is not None
    assert usage_chunks[0].usage.cached_tokens == 3
    assert chunks[0].ttft_ms is not None


@pytest.mark.asyncio
async def test_anthropic_complete_maps_prompt_cache_fields() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        assert payload["system"][0]["cache_control"]["type"] == "ephemeral"
        body = {
            "id": "msg_1",
            "content": [{"type": "text", "text": "Backend Engineer"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 12,
                "output_tokens": 5,
                "cache_read_input_tokens": 20,
                "cache_creation_input_tokens": 4,
            },
        }
        return httpx.Response(200, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider("test-key", client=client)
    response = await provider.complete(_request("claude-haiku-5-5"))
    await client.aclose()
    assert response.usage.cached_tokens == 20
    assert response.usage.cache_write_tokens == 4
    assert response.usage.prompt_tokens == 36
    assert response.content == "Backend Engineer"


@pytest.mark.asyncio
async def test_anthropic_auth_error_is_classified() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider("bad-key", client=client)
    with pytest.raises(LLMError) as exc_info:
        await provider.complete(_request("claude-sonnet-5-6"))
    await client.aclose()
    assert exc_info.value.error_type == LLMErrorType.AUTH_ERROR
    assert exc_info.value.retryable is False
