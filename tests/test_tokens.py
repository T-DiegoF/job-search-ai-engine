"""Token estimation and context-window guardrails."""

from __future__ import annotations

import pytest

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import ChatMessage, LLMRequest, SamplingConfig
from job_engine.llm.tokens import estimate_request_tokens, validate_context_window


def _request(model: str, content: str, max_tokens: int = 8) -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
        sampling=SamplingConfig(max_tokens=max_tokens),
        task_name="guardrail",
    )


def test_estimate_request_tokens_grows_with_prompt_length() -> None:
    short = estimate_request_tokens(_request("mock-economy", "hi"))
    long = estimate_request_tokens(_request("mock-economy", "hi" * 50))
    assert long > short


def test_context_window_guard_rejects_overflow_before_dispatch() -> None:
    request = _request("mock-tiny", "x" * 400, max_tokens=16)
    with pytest.raises(LLMError) as exc_info:
        validate_context_window(request)
    assert exc_info.value.error_type == LLMErrorType.CONTEXT_OVERFLOW


def test_context_window_guard_allows_small_prompts() -> None:
    estimated = validate_context_window(_request("mock-economy", "short prompt"))
    assert estimated > 0
