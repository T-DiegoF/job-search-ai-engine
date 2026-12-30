"""Pluggable company-research data sources for offline fixtures and live HTTP."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from job_engine.agents.models import (
    CompanyOverview,
    EngineeringSignals,
    FixtureCatalog,
    FixtureCompanyRecord,
    HiringContacts,
    SizeAndFunding,
)
from job_engine.agents.urls import (
    is_public_http_url,
    normalize_company_name,
    unique_public_urls,
)
from job_engine.logging import get_logger

logger = get_logger(__name__)

DEFAULT_FIXTURE_RELATIVE = Path("data/research/company_fixtures.json")
WIKIPEDIA_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
GITHUB_ORG = "https://api.github.com/orgs/{org}"
GITHUB_REPOS = "https://api.github.com/orgs/{org}/repos"


class ResearchDataSource(Protocol):
    """Async lookup API used by the four read-only research tools."""

    async def fetch_overview(self, company_name: str) -> CompanyOverview:
        """Return a cited overview or a not-found result."""

    async def fetch_engineering_signals(self, company_name: str) -> EngineeringSignals:
        """Return public engineering signals or a not-found result."""

    async def fetch_size_and_funding(self, company_name: str) -> SizeAndFunding:
        """Return headcount and funding facts or a not-found result."""

    async def find_hiring_contacts(self, company_name: str) -> HiringContacts:
        """Return public hiring contacts or a not-found result."""

    async def aclose(self) -> None:
        """Release any HTTP resources."""


def default_fixture_path() -> Path:
    """Resolve the research fixture catalog from env, cwd, or the source checkout."""
    override = os.environ.get("RESEARCH_FIXTURES_PATH")
    if override:
        return Path(override)
    cwd_candidate = Path.cwd() / DEFAULT_FIXTURE_RELATIVE
    if cwd_candidate.is_file():
        return cwd_candidate
    return Path(__file__).resolve().parents[3] / DEFAULT_FIXTURE_RELATIVE


def load_fixture_catalog(path: Path | None = None) -> FixtureCatalog:
    """Load and validate the offline company-research catalog."""
    fixture_path = path or default_fixture_path()
    if not fixture_path.is_file():
        raise FileNotFoundError(f"Company research fixtures not found: {fixture_path}")
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    catalog = FixtureCatalog.model_validate(payload)
    if not catalog.companies:
        raise ValueError(f"Company research fixtures are empty: {fixture_path}")
    return catalog


class FixtureResearchDataSource:
    """Deterministic offline source used by CI, evals, and fixture CLI runs."""

    def __init__(self, catalog: FixtureCatalog | None = None) -> None:
        self._catalog = catalog or load_fixture_catalog()
        self._index = _index_records(self._catalog.companies)

    async def fetch_overview(self, company_name: str) -> CompanyOverview:
        record = self._lookup(company_name)
        if record is None or record.overview is None:
            return _missing_overview(company_name)
        payload = {"found": True, "company_name": record.company_name, **record.overview}
        return CompanyOverview.model_validate(payload)

    async def fetch_engineering_signals(self, company_name: str) -> EngineeringSignals:
        record = self._lookup(company_name)
        if record is None or record.engineering is None:
            return _missing_engineering(company_name)
        payload = {"found": True, "company_name": record.company_name, **record.engineering}
        return EngineeringSignals.model_validate(payload)

    async def fetch_size_and_funding(self, company_name: str) -> SizeAndFunding:
        record = self._lookup(company_name)
        if record is None or record.size_and_funding is None:
            return _missing_size(company_name)
        payload = {"found": True, "company_name": record.company_name, **record.size_and_funding}
        size = SizeAndFunding.model_validate(payload)
        if size.headcount_band is None and size.funding_stage is None and not size.recent_news:
            return _missing_size(company_name)
        return size

    async def find_hiring_contacts(self, company_name: str) -> HiringContacts:
        record = self._lookup(company_name)
        if record is None or record.hiring_contacts is None:
            return _missing_contacts(company_name)
        payload = {"found": True, "company_name": record.company_name, **record.hiring_contacts}
        contacts = HiringContacts.model_validate(payload)
        if not contacts.contacts:
            return _missing_contacts(company_name)
        return contacts

    async def aclose(self) -> None:
        return None

    def _lookup(self, company_name: str) -> FixtureCompanyRecord | None:
        return self._index.get(normalize_company_name(company_name))


class LiveResearchDataSource:
    """Best-effort public HTTP source. Missing pages stay not-found."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        owns_client: bool = False,
    ) -> None:
        self._client = client
        self._owns_client = owns_client

    async def fetch_overview(self, company_name: str) -> CompanyOverview:
        summary = await self._wikipedia_summary(company_name)
        if summary is None:
            return _missing_overview(company_name)
        extract = str(summary.get("extract") or "").strip()
        page_url = _wikipedia_page_url(summary)
        if not extract or page_url is None:
            return _missing_overview(company_name)
        description = str(summary.get("description") or "").strip() or None
        return CompanyOverview(
            found=True,
            company_name=company_name,
            product=description,
            business_model=None,
            headquarters=None,
            summary=extract,
            source_urls=[page_url],
        )

    async def fetch_engineering_signals(self, company_name: str) -> EngineeringSignals:
        org = _github_org_slug(company_name)
        org_payload = await self._get_json(GITHUB_ORG.format(org=org), source="github")
        if not isinstance(org_payload, dict) or not org_payload.get("html_url"):
            return _missing_engineering(company_name)
        html_url = str(org_payload["html_url"])
        if not is_public_http_url(html_url):
            return _missing_engineering(company_name)
        repos = await self._get_json(
            GITHUB_REPOS.format(org=org),
            source="github",
            params={"per_page": "5", "sort": "updated"},
        )
        signals, stack = _github_signals(repos)
        blog = org_payload.get("blog")
        blog_url = str(blog).strip() if isinstance(blog, str) and blog.strip() else None
        urls = unique_public_urls([html_url, blog_url or ""])
        return EngineeringSignals(
            found=True,
            company_name=company_name,
            tech_stack=stack,
            engineering_blog_url=blog_url if blog_url and is_public_http_url(blog_url) else None,
            github_org=str(org_payload.get("login") or org),
            github_signals=signals,
            source_urls=urls,
        )

    async def fetch_size_and_funding(self, company_name: str) -> SizeAndFunding:
        # Live public pages rarely expose a verified headcount or funding stage.
        # Returning not-found is safer than inferring either field.
        _ = company_name
        return _missing_size(company_name)

    async def find_hiring_contacts(self, company_name: str) -> HiringContacts:
        # Live mode never guesses a careers URL or invents a contact. A later
        # resolver can supply a verified public page; until then this stays empty.
        _ = company_name
        return _missing_contacts(company_name)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _wikipedia_summary(self, company_name: str) -> dict[str, Any] | None:
        title = quote(company_name.replace(" ", "_"), safe="")
        payload = await self._get_json(WIKIPEDIA_SUMMARY.format(title=title), source="wikipedia")
        if not isinstance(payload, dict):
            return None
        if payload.get("type") == "disambiguation":
            return None
        return payload

    async def _get_json(
        self,
        url: str,
        *,
        source: str,
        params: dict[str, str] | None = None,
    ) -> Any:
        if not is_public_http_url(url):
            return None
        try:
            response = await self._client.get(url, params=params)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("research_http_json_failed", source=source, url=url, error=str(exc))
            return None


def build_research_source(
    *,
    mode: str,
    timeout_seconds: float,
    user_agent: str,
    client: httpx.AsyncClient | None = None,
) -> ResearchDataSource:
    """Create the fixture or live research source."""
    if mode in {"fixture", "offline", "mock"}:
        return FixtureResearchDataSource()
    http_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        headers={"User-Agent": user_agent, "Accept": "application/json, text/html"},
        follow_redirects=True,
    )
    return LiveResearchDataSource(http_client, owns_client=client is None)


def _index_records(records: list[FixtureCompanyRecord]) -> dict[str, FixtureCompanyRecord]:
    index: dict[str, FixtureCompanyRecord] = {}
    for record in records:
        keys = [record.company_name, *record.aliases]
        for key in keys:
            index[normalize_company_name(key)] = record
    return index


def _missing_overview(company_name: str) -> CompanyOverview:
    return CompanyOverview(found=False, company_name=company_name)


def _missing_engineering(company_name: str) -> EngineeringSignals:
    return EngineeringSignals(found=False, company_name=company_name)


def _missing_size(company_name: str) -> SizeAndFunding:
    return SizeAndFunding(found=False, company_name=company_name)


def _missing_contacts(company_name: str) -> HiringContacts:
    return HiringContacts(found=False, company_name=company_name)


def _wikipedia_page_url(summary: dict[str, Any]) -> str | None:
    content_urls = summary.get("content_urls")
    if isinstance(content_urls, dict):
        desktop = content_urls.get("desktop")
        if isinstance(desktop, dict):
            page = desktop.get("page")
            if isinstance(page, str) and is_public_http_url(page):
                return page
    title = summary.get("title")
    if isinstance(title, str) and title.strip():
        candidate = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="")
        if is_public_http_url(candidate):
            return candidate
    return None


def _github_org_slug(company_name: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in company_name)
    return "-".join(part for part in cleaned.split("-") if part)


def _github_signals(repos: Any) -> tuple[list[str], list[str]]:
    if not isinstance(repos, list):
        return [], []
    signals: list[str] = []
    stack: list[str] = []
    for item in repos[:5]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        language = str(item.get("language") or "").strip()
        if name:
            signals.append(f"Public repository {name} is listed on the GitHub organization.")
        if language and language not in stack:
            stack.append(language)
    return signals, stack
