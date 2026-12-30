"""Deterministic cited-report assembly from tool observations."""

from __future__ import annotations

from typing import Any

from job_engine.agents.models import (
    Citation,
    CitedSection,
    CompanyOverview,
    CompanyResearchDraft,
    EngineeringSignals,
    HiringContacts,
    PublicHiringContact,
    SizeAndFunding,
)


def draft_from_observations(
    company_name: str,
    observations: dict[str, dict[str, Any]],
    *,
    extra_missing: list[str] | None = None,
) -> CompanyResearchDraft:
    """Build a cited draft using only tool outputs. Missing facets stay explicit."""
    overview = _parse_overview(observations.get("fetch_company_overview"), company_name)
    engineering = _parse_engineering(
        observations.get("fetch_company_engineering_signals"),
        company_name,
    )
    size = _parse_size(observations.get("check_company_size_and_funding"), company_name)
    contacts = _parse_contacts(observations.get("find_public_hiring_contacts"), company_name)

    missing = list(extra_missing or [])
    citations: list[Citation] = []
    summary = _overview_summary(overview, citations, missing)
    product = _product_section(overview, citations, missing)
    engineering_section = _engineering_section(engineering, citations, missing)
    size_section = _size_section(size, citations, missing)
    funding_section = _funding_section(size, citations, missing)
    hiring = _hiring_contacts(contacts, citations, missing)
    _record_unrun_tools(observations, missing)
    risks = _risks(missing)
    return CompanyResearchDraft(
        company_name=company_name,
        summary=summary,
        product_and_market=product,
        engineering_signals=engineering_section,
        company_size_estimate=size_section,
        funding_stage=funding_section,
        public_hiring_contacts=hiring,
        risks_and_questions=risks,
        citations=_unique_citations(citations),
        missing_information=_unique_strings(missing),
    )


def allowed_source_urls(observations: dict[str, dict[str, Any]]) -> set[str]:
    """Collect every source URL returned by successful tool observations."""
    urls: set[str] = set()
    for payload in observations.values():
        raw = payload.get("source_urls")
        if isinstance(raw, list):
            urls.update(str(item) for item in raw if isinstance(item, str))
        contacts = payload.get("contacts")
        if isinstance(contacts, list):
            for contact in contacts:
                if isinstance(contact, dict) and isinstance(contact.get("url"), str):
                    urls.add(contact["url"])
    return urls


def draft_citations_are_grounded(
    draft: CompanyResearchDraft,
    observations: dict[str, dict[str, Any]],
) -> bool:
    """Return True when every citation URL was produced by a tool observation."""
    allowed = allowed_source_urls(observations)
    if any(item.source_url not in allowed for item in draft.citations):
        return False
    sections = [
        draft.summary,
        draft.product_and_market,
        draft.engineering_signals,
        draft.company_size_estimate,
        draft.funding_stage,
    ]
    for section in sections:
        if section is None:
            continue
        if any(url not in allowed for url in section.source_urls):
            return False
    return all(contact.url in allowed for contact in draft.public_hiring_contacts)


def _parse_overview(payload: dict[str, Any] | None, company_name: str) -> CompanyOverview | None:
    if payload is None:
        return None
    return CompanyOverview.model_validate({**payload, "company_name": company_name})


def _parse_engineering(
    payload: dict[str, Any] | None,
    company_name: str,
) -> EngineeringSignals | None:
    if payload is None:
        return None
    return EngineeringSignals.model_validate({**payload, "company_name": company_name})


def _parse_size(payload: dict[str, Any] | None, company_name: str) -> SizeAndFunding | None:
    if payload is None:
        return None
    return SizeAndFunding.model_validate({**payload, "company_name": company_name})


def _parse_contacts(payload: dict[str, Any] | None, company_name: str) -> HiringContacts | None:
    if payload is None:
        return None
    return HiringContacts.model_validate({**payload, "company_name": company_name})


def _overview_summary(
    overview: CompanyOverview | None,
    citations: list[Citation],
    missing: list[str],
) -> CitedSection | None:
    if overview is None:
        missing.append("Company overview was not retrieved.")
        return None
    if not overview.found or not overview.summary:
        missing.append(f"No public company overview was found for {overview.company_name}.")
        return None
    _cite(citations, overview.summary, overview.source_urls)
    return CitedSection(text=overview.summary, source_urls=overview.source_urls)


def _product_section(
    overview: CompanyOverview | None,
    citations: list[Citation],
    missing: list[str],
) -> CitedSection | None:
    if overview is None or not overview.found:
        return None
    parts = [
        item for item in (overview.product, overview.business_model, overview.headquarters) if item
    ]
    if not parts:
        missing.append(f"Product and market details were not found for {overview.company_name}.")
        return None
    text = " ".join(parts)
    _cite(citations, text, overview.source_urls)
    return CitedSection(text=text, source_urls=overview.source_urls)


def _engineering_section(
    engineering: EngineeringSignals | None,
    citations: list[Citation],
    missing: list[str],
) -> CitedSection | None:
    if engineering is None:
        missing.append("Engineering signals were not retrieved.")
        return None
    if not engineering.found:
        missing.append(f"Public engineering signals were not found for {engineering.company_name}.")
        return None
    parts: list[str] = []
    if engineering.tech_stack:
        parts.append("Public stack: " + ", ".join(engineering.tech_stack) + ".")
    if engineering.engineering_blog_url:
        parts.append(f"Engineering blog: {engineering.engineering_blog_url}.")
    if engineering.github_org:
        parts.append(f"GitHub organization: {engineering.github_org}.")
    parts.extend(engineering.github_signals)
    if not parts:
        missing.append(f"Public engineering signals were not found for {engineering.company_name}.")
        return None
    text = " ".join(parts)
    _cite(citations, text, engineering.source_urls)
    return CitedSection(text=text, source_urls=engineering.source_urls)


def _size_section(
    size: SizeAndFunding | None,
    citations: list[Citation],
    missing: list[str],
) -> CitedSection | None:
    if size is None:
        missing.append("Company size was not retrieved.")
        return None
    if not size.found or not size.headcount_band:
        missing.append(f"Headcount band was not found for {size.company_name}.")
        return None
    text = f"Public headcount band: {size.headcount_band}."
    _cite(citations, text, size.source_urls)
    return CitedSection(text=text, source_urls=size.source_urls)


def _funding_section(
    size: SizeAndFunding | None,
    citations: list[Citation],
    missing: list[str],
) -> CitedSection | None:
    if size is None:
        missing.append("Funding stage was not retrieved.")
        return None
    if not size.found or not size.funding_stage:
        missing.append(f"Funding stage was not found for {size.company_name}.")
        return None
    text = f"Public funding stage: {size.funding_stage}."
    if size.recent_news:
        text = text + " " + " ".join(size.recent_news)
    _cite(citations, text, size.source_urls)
    return CitedSection(text=text, source_urls=size.source_urls)


def _hiring_contacts(
    contacts: HiringContacts | None,
    citations: list[Citation],
    missing: list[str],
) -> list[PublicHiringContact]:
    if contacts is None:
        missing.append("Public hiring contacts were not retrieved.")
        return []
    if not contacts.found or not contacts.contacts:
        missing.append(f"No public hiring contacts were found for {contacts.company_name}.")
        return []
    for contact in contacts.contacts:
        claim = f"Public hiring channel: {contact.label}."
        _cite(citations, claim, [contact.url, *contacts.source_urls])
    return list(contacts.contacts)


def _record_unrun_tools(observations: dict[str, dict[str, Any]], missing: list[str]) -> None:
    labels = {
        "fetch_company_overview": "Company overview tool did not run.",
        "fetch_company_engineering_signals": "Engineering signals tool did not run.",
        "check_company_size_and_funding": "Size and funding tool did not run.",
        "find_public_hiring_contacts": "Public hiring contacts tool did not run.",
    }
    for name, message in labels.items():
        if name not in observations:
            missing.append(message)


def _risks(missing: list[str]) -> list[str]:
    risks: list[str] = []
    joined = " ".join(missing).lower()
    if "funding" in joined:
        risks.append("Confirm funding stage from a primary source before applying.")
    if "hiring contact" in joined:
        risks.append("No verified public hiring contact is available; use the job posting URL.")
    if "overview" in joined:
        risks.append("Company identity is incomplete; verify the employer before investing time.")
    if not risks:
        risks.append("Re-check cited sources before outreach because public pages can change.")
    return risks


def _cite(citations: list[Citation], claim: str, urls: list[str]) -> None:
    for url in urls:
        citations.append(Citation(claim=claim, source_url=url))


def _unique_citations(citations: list[Citation]) -> list[Citation]:
    seen: set[tuple[str, str]] = set()
    unique: list[Citation] = []
    for item in citations:
        key = (item.claim, item.source_url)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _unique_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in values:
        cleaned = item.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        unique.append(cleaned)
    return unique
