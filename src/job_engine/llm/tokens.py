"""Token estimation and context-window guardrails."""

from __future__ import annotations

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import ChatMessage, LLMRequest
from job_engine.llm.pricing import get_model_pricing

# Conservative English/Spanish mix: ~4 characters per token plus chat framing.
_CHARS_PER_TOKEN = 4
_MESSAGE_OVERHEAD_TOKENS = 4
_REPLY_PRIMER_TOKENS = 3


def estimate_text_tokens(text: str) -> int:
    """Estimate tokens from character length without a vendor tokenizer."""
    if not text:
        return 0
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def estimate_message_tokens(messages: list[ChatMessage]) -> int:
    """Estimate prompt tokens for a chat transcript, including role framing."""
    total = _REPLY_PRIMER_TOKENS
    for message in messages:
        total += _MESSAGE_OVERHEAD_TOKENS
        total += estimate_text_tokens(message.role)
        total += estimate_text_tokens(message.content)
    return total


def estimate_request_tokens(request: LLMRequest) -> int:
    """Estimate prompt tokens for a full request."""
    return estimate_message_tokens(request.messages)


def validate_context_window(request: LLMRequest, *, prompt_tokens: int | None = None) -> int:
    """Reject requests that cannot fit in the model context window.

    Returns the estimated prompt token count when the request is safe to dispatch.
    """
    estimated = prompt_tokens if prompt_tokens is not None else estimate_request_tokens(request)
    pricing = get_model_pricing(request.model)
    reserved_output = request.sampling.max_tokens or 0
    required = estimated + reserved_output
    if required > pricing.context_window:
        raise LLMError(
            LLMErrorType.CONTEXT_OVERFLOW,
            (
                f"Estimated {estimated} prompt tokens plus {reserved_output} max_tokens "
                f"exceeds the {pricing.context_window}-token context window of {request.model}"
            ),
        )
    return estimated
