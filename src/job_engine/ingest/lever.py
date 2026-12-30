"""Lever public Postings API connector."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx

from job_engine.domain.models import JobPosting, JobSource
from job_engine.ingest.builder import build_job_posting
from job_engine.ingest.http import get_json
from job_engine.logging import get_logger

logger = get_logger(__name__)

LEVER_POSTINGS_URL = "https://api.lever.co/v0/postings/{company}"


def _parse_created_at(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        millis = int(value)
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(millis / 1000, tz=UTC)


def _salary_raw(item: dict[str, Any]) -> str | None:
    salary = item.get("salaryRange")
    if not isinstance(salary, dict):
        return None
    minimum = salary.get("min")
    maximum = salary.get("max")
    currency = salary.get("currency") or ""
    interval = salary.get("interval") or ""
    if minimum is None and maximum is None:
        return None
    return f"{minimum}-{maximum} {currency} {interval}".strip()


class LeverConnector:
    """Fetch published jobs from the public Lever Postings API."""

    source = JobSource.LEVER.value

    def __init__(
        self,
        company: str,
        client: httpx.AsyncClient,
        *,
        company_name: str | None = None,
    ) -> None:
        self.company = company
        self.client = client
        self.company_name = company_name or company

    def parse_payload(self, payload: list[dict[str, Any]]) -> list[JobPosting]:
        jobs: list[JobPosting] = []
        for item in payload:
            categories = item.get("categories") or {}
            location = None
            if isinstance(categories, dict):
                location = categories.get("location")
            description = str(
                item.get("descriptionPlain")
                or item.get("description")
                or item.get("descriptionBodyPlain")
                or ""
            )
            additional = str(item.get("additionalPlain") or item.get("additional") or "")
            if additional:
                description = f"{description}\n{additional}".strip()
            jobs.append(
                build_job_posting(
                    source=self.source,
                    external_id=str(item["id"]),
                    canonical_url=str(item.get("hostedUrl") or item.get("applyUrl") or ""),
                    company_name=self.company_name,
                    title=str(item.get("text") or "Untitled"),
                    description_raw=description,
                    location=location,
                    workplace_type=item.get("workplaceType"),
                    salary_raw=_salary_raw(item),
                    posted_at=_parse_created_at(item.get("createdAt")),
                    raw_metadata={
                        "company_slug": self.company,
                        "categories": categories,
                        "country": item.get("country"),
                        "workplaceType": item.get("workplaceType"),
                        "applyUrl": item.get("applyUrl"),
                    },
                )
            )
        return jobs

    async def fetch(self) -> list[JobPosting]:
        url = LEVER_POSTINGS_URL.format(company=self.company)
        payload = await get_json(
            self.client,
            url,
            source=self.source,
            params={"mode": "json"},
        )
        if not isinstance(payload, list):
            logger.warning("lever_unexpected_payload", company=self.company)
            return []
        jobs = self.parse_payload(payload)
        logger.info("lever_fetched", company=self.company, count=len(jobs))
        return jobs
