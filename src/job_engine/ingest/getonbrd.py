"""Get on Board public search API connector."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx

from job_engine.domain.models import JobPosting, JobSource
from job_engine.ingest.builder import build_job_posting
from job_engine.ingest.http import get_json
from job_engine.logging import get_logger

logger = get_logger(__name__)

GETONBRD_SEARCH_URL = "https://www.getonbrd.com/api/v0/search/jobs"


def _parse_published_at(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(int(value), tz=UTC)
    except (TypeError, ValueError, OSError):
        return None


def _company_name(attributes: dict[str, Any]) -> str:
    company = attributes.get("company") or {}
    data = company.get("data") if isinstance(company, dict) else None
    if isinstance(data, dict):
        company_attrs = data.get("attributes") or {}
        if isinstance(company_attrs, dict) and company_attrs.get("name"):
            return str(company_attrs["name"])
        if data.get("id"):
            return str(data["id"])
    return "Unknown company"


def _location(attributes: dict[str, Any]) -> str | None:
    countries = attributes.get("countries") or []
    if isinstance(countries, list) and countries:
        return ", ".join(str(item) for item in countries)
    if attributes.get("remote"):
        return "Remote"
    return None


def _salary_raw(attributes: dict[str, Any]) -> str | None:
    minimum = attributes.get("min_salary")
    maximum = attributes.get("max_salary")
    if minimum is None and maximum is None:
        return None
    return f"{minimum}-{maximum}"


def _description(attributes: dict[str, Any]) -> str:
    parts = [
        attributes.get("description_headline"),
        attributes.get("description"),
        attributes.get("projects"),
        attributes.get("functions_headline"),
        attributes.get("functions"),
        attributes.get("benefits_headline"),
        attributes.get("benefits"),
        attributes.get("desirable_headline"),
        attributes.get("desirable"),
    ]
    return "\n".join(str(part).strip() for part in parts if part)


class GetOnBoardConnector:
    """Fetch LATAM / Spanish-speaking remote tech roles from Get on Board."""

    source = JobSource.GETONBRD.value

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        query: str = "python",
        remote_only: bool = True,
        max_pages: int = 2,
        per_page: int = 50,
    ) -> None:
        self.client = client
        self.query = query
        self.remote_only = remote_only
        self.max_pages = max_pages
        self.per_page = per_page

    def parse_payload(self, payload: dict[str, Any]) -> list[JobPosting]:
        jobs: list[JobPosting] = []
        for item in payload.get("data", []):
            attributes = item.get("attributes") or {}
            links = item.get("links") or {}
            remote_flag = bool(attributes.get("remote"))
            workplace = "remote" if remote_flag else None
            modality = str(attributes.get("remote_modality") or "")
            if modality in {"no_remote", "not_remote"}:
                workplace = "onsite"
            jobs.append(
                build_job_posting(
                    source=self.source,
                    external_id=str(item["id"]),
                    canonical_url=str(links.get("public_url") or ""),
                    company_name=_company_name(attributes),
                    title=str(attributes.get("title") or "Untitled"),
                    description_raw=_description(attributes),
                    location=_location(attributes),
                    workplace_type=workplace,
                    salary_raw=_salary_raw(attributes),
                    posted_at=_parse_published_at(attributes.get("published_at")),
                    raw_metadata={
                        "lang": attributes.get("lang"),
                        "remote": attributes.get("remote"),
                        "remote_modality": attributes.get("remote_modality"),
                        "remote_zone": attributes.get("remote_zone"),
                        "countries": attributes.get("countries"),
                        "category_name": attributes.get("category_name"),
                        "company": attributes.get("company"),
                    },
                )
            )
        return jobs

    async def fetch(self) -> list[JobPosting]:
        jobs: list[JobPosting] = []
        page = 1
        total_pages = 1
        while page <= min(self.max_pages, total_pages):
            params: list[tuple[str, str]] = [
                ("query", self.query),
                ("page", str(page)),
                ("per_page", str(self.per_page)),
                ("expand[]", "company"),
            ]
            if self.remote_only:
                params.append(("remote", "true"))
            payload = await get_json(
                self.client,
                GETONBRD_SEARCH_URL,
                source=self.source,
                params=params,
            )
            if not isinstance(payload, dict):
                logger.warning("getonbrd_unexpected_payload", page=page)
                break
            jobs.extend(self.parse_payload(payload))
            meta = payload.get("meta") or {}
            total_pages = int(meta.get("total_pages") or page)
            page += 1
        logger.info("getonbrd_fetched", query=self.query, count=len(jobs))
        return jobs
