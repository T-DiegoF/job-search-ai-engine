"""Build live or fixture connector sets from settings."""

from __future__ import annotations

import httpx

from job_engine.config import Settings
from job_engine.ingest.ashby import AshbyConnector
from job_engine.ingest.email_alerts import EmailAlertConnector
from job_engine.ingest.fixtures import build_fixture_connectors
from job_engine.ingest.getonbrd import GetOnBoardConnector
from job_engine.ingest.greenhouse import GreenhouseConnector
from job_engine.ingest.http import build_async_client
from job_engine.ingest.lever import LeverConnector
from job_engine.ingest.protocol import JobConnector


def build_live_connectors(
    settings: Settings,
    client: httpx.AsyncClient,
) -> list[JobConnector]:
    """Create live public-API connectors plus the local email-alert parser."""
    connectors: list[JobConnector] = []
    for token in settings.greenhouse_board_tokens:
        connectors.append(GreenhouseConnector(token, client))
    for company in settings.lever_companies:
        connectors.append(LeverConnector(company, client))
    for board in settings.ashby_boards:
        connectors.append(AshbyConnector(board, client))
    connectors.append(
        GetOnBoardConnector(
            client,
            query=settings.getonbrd_query,
            remote_only=settings.getonbrd_remote,
            max_pages=settings.getonbrd_max_pages,
        )
    )
    connectors.append(EmailAlertConnector(settings.email_alerts_dir))
    return connectors


def build_connectors(
    settings: Settings,
    *,
    mode: str,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[JobConnector], httpx.AsyncClient | None]:
    """Return connectors for fixture or live mode."""
    if mode == "fixture":
        return build_fixture_connectors(settings.fixtures_dir), None
    owned_client = client or build_async_client(
        timeout_seconds=settings.http_timeout_seconds,
        user_agent=settings.http_user_agent,
    )
    return build_live_connectors(settings, owned_client), owned_client
