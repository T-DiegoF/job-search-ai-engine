"""Ashby public Job Board API connector."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from job_engine.domain.models import JobPosting, JobSource
from job_engine.domain.text import ensure_utc
from job_engine.ingest.builder import build_job_posting
from job_engine.ingest.http import get_json
from job_engine.logging import get_logger

logger = get_logger(__name__)

ASHBY_JOBS_URL = "https://api.ashbyhq.com/posting-api/job-board/{board_name}"


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    return ensure_utc(datetime.fromisoformat(normalized))


class AshbyConnector:
    """Fetch published jobs from the public Ashby Job Board API."""

    source = JobSource.ASHBY.value

    def __init__(
        self,
        board_name: str,
        client: httpx.AsyncClient,
        *,
        company_name: str | None = None,
    ) -> None:
        self.board_name = board_name
        self.client = client
        self.company_name = company_name or board_name

    def parse_payload(self, payload: dict[str, Any]) -> list[JobPosting]:
        jobs: list[JobPosting] = []
        for item in payload.get("jobs", []):
            if item.get("isListed") is False:
                continue
            description = str(item.get("descriptionPlain") or item.get("descriptionHtml") or "")
            workplace = item.get("workplaceType")
            if workplace is None and item.get("isRemote") is True:
                workplace = "Remote"
            jobs.append(
                build_job_posting(
                    source=self.source,
                    external_id=str(item["id"]),
                    canonical_url=str(item.get("jobUrl") or item.get("applyUrl") or ""),
                    company_name=self.company_name,
                    title=str(item.get("title") or "Untitled"),
                    description_raw=description,
                    location=item.get("location"),
                    workplace_type=str(workplace) if workplace else None,
                    posted_at=_parse_datetime(item.get("publishedAt")),
                    raw_metadata={
                        "board_name": self.board_name,
                        "department": item.get("department"),
                        "team": item.get("team"),
                        "employmentType": item.get("employmentType"),
                        "isRemote": item.get("isRemote"),
                        "workplaceType": item.get("workplaceType"),
                        "secondaryLocations": item.get("secondaryLocations"),
                        "address": item.get("address"),
                    },
                )
            )
        return jobs

    async def fetch(self) -> list[JobPosting]:
        url = ASHBY_JOBS_URL.format(board_name=self.board_name)
        payload = await get_json(self.client, url, source=self.source)
        if not isinstance(payload, dict):
            logger.warning("ashby_unexpected_payload", board_name=self.board_name)
            return []
        jobs = self.parse_payload(payload)
        logger.info("ashby_fetched", board_name=self.board_name, count=len(jobs))
        return jobs
