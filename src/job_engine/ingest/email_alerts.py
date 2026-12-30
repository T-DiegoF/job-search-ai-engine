"""Deterministic parser for job-alert emails. LinkedIn is never scraped directly."""

from __future__ import annotations

import re
from email import message_from_string
from email.message import Message
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag

from job_engine.domain.models import JobPosting, JobSource
from job_engine.domain.text import collapse_whitespace
from job_engine.ingest.builder import build_job_posting
from job_engine.logging import get_logger

logger = get_logger(__name__)

LINKEDIN_JOB_RE = re.compile(
    r"https?://(?:[\w.-]+\.)?linkedin\.com/(?:comm/)?jobs/view/(?:[\w%-]*-)?(\d+)",
    re.IGNORECASE,
)
BUMERAN_JOB_RE = re.compile(
    r"https?://(?:www\.)?bumeran\.com\.ar/empleos/[^\s\"'<>]+-(\d+)\.html",
    re.IGNORECASE,
)
ZONAJOBS_JOB_RE = re.compile(
    r"https?://(?:www\.)?zonajobs\.com\.ar/empleos/[^\s\"'<>]+-(\d+)\.html",
    re.IGNORECASE,
)

SOURCE_PATTERNS: list[tuple[re.Pattern[str], JobSource]] = [
    (LINKEDIN_JOB_RE, JobSource.EMAIL_LINKEDIN),
    (BUMERAN_JOB_RE, JobSource.EMAIL_BUMERAN),
    (ZONAJOBS_JOB_RE, JobSource.EMAIL_ZONAJOBS),
]


def detect_alert_source(raw: str) -> JobSource:
    """Identify the alert provider from headers or body text."""
    lowered = raw.lower()
    if "linkedin.com" in lowered or "linkedin job" in lowered:
        return JobSource.EMAIL_LINKEDIN
    if "bumeran" in lowered:
        return JobSource.EMAIL_BUMERAN
    if "zonajobs" in lowered:
        return JobSource.EMAIL_ZONAJOBS
    return JobSource.EMAIL_UNKNOWN


def _extract_bodies(raw: str) -> tuple[str, str]:
    """Return (html, text) bodies from a raw email or a bare HTML/text fixture."""
    if "Content-Type:" in raw[:2000] or raw.lstrip().lower().startswith(
        ("from:", "subject:", "mime-version:")
    ):
        message: Message = message_from_string(raw)
        html_parts: list[str] = []
        text_parts: list[str] = []
        if message.is_multipart():
            for part in message.walk():
                content_type = part.get_content_type()
                payload = part.get_payload(decode=True)
                if not isinstance(payload, bytes):
                    continue
                charset = part.get_content_charset() or "utf-8"
                decoded = payload.decode(charset, errors="replace")
                if content_type == "text/html":
                    html_parts.append(decoded)
                elif content_type == "text/plain":
                    text_parts.append(decoded)
        else:
            payload = message.get_payload(decode=True)
            decoded = (
                payload.decode(message.get_content_charset() or "utf-8", errors="replace")
                if isinstance(payload, bytes)
                else str(message.get_payload())
            )
            if message.get_content_type() == "text/html":
                html_parts.append(decoded)
            else:
                text_parts.append(decoded)
        return "\n".join(html_parts), "\n".join(text_parts)
    if "<html" in raw.lower() or "<a " in raw.lower() or "<table" in raw.lower():
        return raw, ""
    return "", raw


def _nearby_text(anchor: Tag) -> str:
    parent = anchor.parent
    if parent is None:
        return collapse_whitespace(anchor.get_text(" ", strip=True))
    return collapse_whitespace(parent.get_text(" ", strip=True))


def _split_card_fields(card_text: str, title: str) -> tuple[str, str | None]:
    remainder = card_text
    if title and title in remainder:
        remainder = remainder.replace(title, " ", 1)
    remainder = collapse_whitespace(remainder)
    if not remainder:
        return "Unknown company", None
    parts = [part.strip() for part in re.split(r"\s+[·|•]\s+|\n+", remainder) if part.strip()]
    if len(parts) >= 2:
        return parts[0], parts[1]
    # Heuristic: last comma-separated chunk is often the location.
    if "," in remainder:
        company, location = remainder.rsplit(",", 1)
        if len(location.split()) <= 6:
            return company.strip() or "Unknown company", location.strip()
    return remainder, None


def _canonical_linkedin_url(job_id: str) -> str:
    return f"https://www.linkedin.com/jobs/view/{job_id}"


def _match_source(url: str) -> tuple[JobSource, str] | None:
    for pattern, source in SOURCE_PATTERNS:
        match = pattern.search(url)
        if match:
            return source, match.group(1)
    return None


class EmailAlertParser:
    """Parse LinkedIn, Bumeran, and ZonaJobs alert emails into JobPosting records."""

    source = "email_alerts"

    def parse(self, raw: str, *, default_source: JobSource | None = None) -> list[JobPosting]:
        html_body, text_body = _extract_bodies(raw)
        detected = default_source or detect_alert_source(raw)
        jobs: list[JobPosting] = []
        seen: set[tuple[str, str]] = set()

        if html_body:
            soup = BeautifulSoup(html_body, "html.parser")
            for anchor in soup.find_all("a", href=True):
                href = str(anchor.get("href") or "")
                matched = _match_source(href)
                if matched is None:
                    continue
                source, external_id = matched
                key = (source.value, external_id)
                if key in seen:
                    continue
                seen.add(key)
                title = collapse_whitespace(anchor.get_text(" ", strip=True)) or "Untitled"
                card_text = _nearby_text(anchor)
                company_name, location = _split_card_fields(card_text, title)
                canonical = (
                    _canonical_linkedin_url(external_id)
                    if source is JobSource.EMAIL_LINKEDIN
                    else href.split("?")[0]
                )
                jobs.append(
                    build_job_posting(
                        source=source.value,
                        external_id=external_id,
                        canonical_url=canonical,
                        company_name=company_name,
                        title=title,
                        description_raw=card_text,
                        location=location,
                        raw_metadata={
                            "alert_source": detected.value,
                            "original_url": href,
                            "parser": "html",
                        },
                    )
                )

        combined_text = "\n".join(part for part in (text_body, html_body) if part)
        for pattern, source in SOURCE_PATTERNS:
            for match in pattern.finditer(combined_text):
                external_id = match.group(1)
                key = (source.value, external_id)
                if key in seen:
                    continue
                seen.add(key)
                url = match.group(0)
                window_start = max(0, match.start() - 180)
                window = collapse_whitespace(combined_text[window_start : match.end() + 40])
                title = "Untitled"
                title_match = re.search(
                    r"(?:job|puesto|aviso|role)[:\s]+(.+?)(?:\s+empresa:|\s+ubicaci[oó]n:|$)",
                    window,
                    re.IGNORECASE,
                )
                if title_match:
                    title = collapse_whitespace(title_match.group(1))[:80]
                company_match = re.search(
                    r"empresa[:\s]+(.+?)(?:\s+ubicaci[oó]n:|$)",
                    window,
                    re.IGNORECASE,
                )
                location_match = re.search(
                    r"ubicaci[oó]n[:\s]+(.+?)(?:\s+https?://|$)",
                    window,
                    re.IGNORECASE,
                )
                if company_match or location_match:
                    company_name = (
                        collapse_whitespace(company_match.group(1))
                        if company_match
                        else "Unknown company"
                    )
                    location = (
                        collapse_whitespace(location_match.group(1)) if location_match else None
                    )
                else:
                    company_name, location = _split_card_fields(window, title)
                canonical = (
                    _canonical_linkedin_url(external_id)
                    if source is JobSource.EMAIL_LINKEDIN
                    else url.split("?")[0]
                )
                jobs.append(
                    build_job_posting(
                        source=source.value,
                        external_id=external_id,
                        canonical_url=canonical,
                        company_name=company_name,
                        title=title,
                        description_raw=window,
                        location=location,
                        raw_metadata={
                            "alert_source": detected.value,
                            "original_url": url,
                            "parser": "text",
                        },
                    )
                )

        logger.info("email_alert_parsed", source=detected.value, count=len(jobs))
        return jobs

    def parse_path(self, path: Path) -> list[JobPosting]:
        raw = path.read_text(encoding="utf-8")
        return self.parse(raw)

    async def fetch(self) -> list[JobPosting]:
        """Protocol-compatible no-op; directory loading is handled by EmailAlertConnector."""
        return []


class EmailAlertConnector:
    """Load job-alert emails from a local directory. Does not fetch LinkedIn pages."""

    source = "email_alerts"

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.parser = EmailAlertParser()

    async def fetch(self) -> list[JobPosting]:
        if not self.directory.exists():
            logger.info("email_alerts_dir_missing", directory=str(self.directory))
            return []
        jobs: list[JobPosting] = []
        patterns = ("*.html", "*.htm", "*.txt", "*.eml")
        paths: list[Path] = []
        for pattern in patterns:
            paths.extend(sorted(self.directory.glob(pattern)))
        for path in paths:
            jobs.extend(self.parser.parse_path(path))
        logger.info("email_alerts_loaded", directory=str(self.directory), count=len(jobs))
        return jobs


def is_linkedin_url(url: str) -> bool:
    """Return True when a URL points at LinkedIn. Used to assert we never fetch it."""
    host = urlparse(url).netloc.lower()
    return host.endswith("linkedin.com")
