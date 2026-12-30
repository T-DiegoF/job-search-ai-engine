"""Greenhouse public Job Board API connector."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from job_engine.domain.models import JobPosting, JobSource
from job_engine.domain.text import ensure_utc, unescape_html
from job_engine.ingest.builder import build_job_posting
from job_engine.ingest.http import get_json
from job_engine.logging import get_logger

logger = get_logger(__name__)

GREENHOUSE_JOBS_URL = "https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs"


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    return ensure_utc(datetime.fromisoformat(normalized))


class GreenhouseConnector:
    """Fetch published jobs from the public Greenhouse Job Board API."""

    source = JobSource.GREENHOUSE.value

    def __init__(
        self,
        board_token: str,
        client: httpx.AsyncClient,
        *,
        company_name: str | None = None,
    ) -> None:
        self.board_token = board_token
        self.client = client
        self.company_name = company_name or board_token

    def parse_payload(self, payload: dict[str, Any]) -> list[JobPosting]:
        jobs: list[JobPosting] = []
        for item in payload.get("jobs", []):
            location = None
            location_obj = item.get("location") or {}
            if isinstance(location_obj, dict):
                location = location_obj.get("name")
            elif isinstance(location_obj, str):
                location = location_obj
            description = unescape_html(str(item.get("content") or ""))
            company_name = str(item.get("company_name") or self.company_name)
            posted_at = _parse_datetime(item.get("first_published") or item.get("updated_at"))
            jobs.append(
                build_job_posting(
                    source=self.source,
                    external_id=str(item["id"]),
                    canonical_url=str(item.get("absolute_url") or ""),
                    company_name=company_name,
                    title=str(item.get("title") or "Untitled"),
                    description_raw=description,
                    location=location,
                    posted_at=posted_at,
                    raw_metadata={
                        "board_token": self.board_token,
                        "internal_job_id": item.get("internal_job_id"),
                        "departments": item.get("departments"),
                        "offices": item.get("offices"),
                        "updated_at": item.get("updated_at"),
                        "language": item.get("language"),
                    },
                )
            )
        return jobs

    async def fetch(self) -> list[JobPosting]:
        url = GREENHOUSE_JOBS_URL.format(board_token=self.board_token)
        payload = await get_json(
            self.client,
            url,
            source=self.source,
            params={"content": "true"},
        )
        if not isinstance(payload, dict):
            logger.warning("greenhouse_unexpected_payload", board_token=self.board_token)
            return []
        jobs = self.parse_payload(payload)
        logger.info("greenhouse_fetched", board_token=self.board_token, count=len(jobs))
        return jobs
