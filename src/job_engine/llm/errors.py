"""Typed LLM error classification and retry policy."""

from __future__ import annotations

from enum import StrEnum


class LLMErrorType(StrEnum):
    """Stable error classes recorded in the telemetry ledger."""

    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    SERVER_ERROR = "server_error"
    AUTH_ERROR = "auth_error"
    CONTEXT_OVERFLOW = "context_overflow"
    INVALID_REQUEST = "invalid_request"


RETRYABLE_ERROR_TYPES: frozenset[LLMErrorType] = frozenset(
    {
        LLMErrorType.RATE_LIMIT,
        LLMErrorType.TIMEOUT,
        LLMErrorType.SERVER_ERROR,
    }
)


class LLMError(Exception):
    """Provider or client failure with a classified error type."""

    def __init__(
        self,
        error_type: LLMErrorType,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.status_code = status_code
        self.retryable = error_type in RETRYABLE_ERROR_TYPES if retryable is None else retryable


def classify_http_status(status_code: int, body: str = "") -> LLMErrorType:
    """Map an HTTP status and optional body to a typed LLM error."""
    lowered = body.lower()
    if status_code in {401, 403}:
        return LLMErrorType.AUTH_ERROR
    if status_code == 429:
        return LLMErrorType.RATE_LIMIT
    if status_code in {408, 504}:
        return LLMErrorType.TIMEOUT
    if status_code >= 500:
        return LLMErrorType.SERVER_ERROR
    if status_code == 400 and _looks_like_context_overflow(lowered):
        return LLMErrorType.CONTEXT_OVERFLOW
    if status_code == 413:
        return LLMErrorType.CONTEXT_OVERFLOW
    return LLMErrorType.INVALID_REQUEST


def _looks_like_context_overflow(body: str) -> bool:
    markers = (
        "context_length",
        "context window",
        "maximum context",
        "too many tokens",
        "prompt is too long",
        "max_tokens",
    )
    return any(marker in body for marker in markers)
