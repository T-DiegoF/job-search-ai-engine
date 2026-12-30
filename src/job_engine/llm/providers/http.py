"""Shared HTTP helpers for live LLM providers."""

from __future__ import annotations

import httpx

from job_engine.llm.errors import LLMError, LLMErrorType, classify_http_status


def raise_for_provider_status(response: httpx.Response, *, provider: str) -> None:
    """Raise a classified LLMError when the provider returns a non-success status."""
    if response.is_success:
        return
    body = response.text
    error_type = classify_http_status(response.status_code, body)
    raise LLMError(
        error_type,
        f"{provider} HTTP {response.status_code}: {body[:500]}",
        status_code=response.status_code,
    )


def map_httpx_error(exc: Exception, *, provider: str) -> LLMError:
    """Convert httpx transport failures into typed LLM errors."""
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return LLMError(LLMErrorType.TIMEOUT, f"{provider} request timed out")
    if isinstance(exc, httpx.HTTPError):
        return LLMError(LLMErrorType.SERVER_ERROR, f"{provider} transport error: {exc}")
    return LLMError(LLMErrorType.INVALID_REQUEST, f"{provider} request failed: {exc}")
