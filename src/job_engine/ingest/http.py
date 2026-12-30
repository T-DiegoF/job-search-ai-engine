"""Shared async HTTP helpers for public job-board APIs."""

from __future__ import annotations

from typing import Any

import httpx

from job_engine.ingest.protocol import ConnectorFetchError
from job_engine.logging import get_logger

logger = get_logger(__name__)


def build_async_client(*, timeout_seconds: float, user_agent: str) -> httpx.AsyncClient:
    """Create an HTTP client with timeouts and a descriptive User-Agent."""
    timeout = httpx.Timeout(timeout_seconds)
    return httpx.AsyncClient(
        timeout=timeout,
        headers={"User-Agent": user_agent, "Accept": "application/json"},
        follow_redirects=True,
    )


async def get_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    source: str,
    params: dict[str, str] | list[tuple[str, str]] | None = None,
) -> Any:
    """GET JSON with timeout and structured error handling."""
    try:
        response = await client.get(url, params=params)  # type: ignore[arg-type]
        response.raise_for_status()
        return response.json()
    except httpx.TimeoutException as exc:
        logger.warning("connector_timeout", source=source, url=url)
        raise ConnectorFetchError(source, f"Timeout fetching {url}") from exc
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "connector_http_error",
            source=source,
            url=url,
            status_code=exc.response.status_code,
        )
        raise ConnectorFetchError(
            source,
            f"HTTP {exc.response.status_code} fetching {url}",
        ) from exc
    except httpx.HTTPError as exc:
        logger.warning("connector_http_failure", source=source, url=url, error=str(exc))
        raise ConnectorFetchError(source, f"HTTP error fetching {url}: {exc}") from exc
    except ValueError as exc:
        raise ConnectorFetchError(source, f"Invalid JSON from {url}") from exc
