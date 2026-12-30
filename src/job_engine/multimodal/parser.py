"""Turn extracted posting text into a normalized JobPosting."""

from __future__ import annotations

import re
from pathlib import Path

from job_engine.domain.models import JobPosting
from job_engine.ingest.builder import build_job_posting
from job_engine.multimodal.errors import EmptyDocumentError
from job_engine.multimodal.models import ParsedPostingFields
from job_engine.multimodal.paths import validate_safe_name

_FIELD_RE = re.compile(
    r"^(COMPANY|TITLE|LOCATION|SALARY|URL):\s*(.*)$",
    re.MULTILINE,
)
_DEFAULT_URL = "https://fixtures.job-engine.local/multimodal/{external_id}"


def parse_posting_fields(text: str, *, filename: str) -> ParsedPostingFields:
    """Parse labeled posting text. Missing labels fall back to conservative defaults."""
    cleaned = text.strip()
    if not cleaned:
        raise EmptyDocumentError("extracted posting text is empty")
    fields = {key: value.strip() for key, value in _FIELD_RE.findall(cleaned)}
    stem = Path(filename).stem
    external_id = validate_safe_name(_slug(stem), field_name="external_id")
    title = fields.get("TITLE") or _first_nonempty_line(cleaned) or "Untitled role"
    company = fields.get("COMPANY") or "Unknown company"
    url = fields.get("URL") or _DEFAULT_URL.format(external_id=external_id)
    return ParsedPostingFields(
        company_name=company,
        title=title,
        location=fields.get("LOCATION") or None,
        salary_raw=fields.get("SALARY") or None,
        canonical_url=url,
        description_raw=cleaned,
    )


def posting_from_text(
    text: str,
    *,
    filename: str,
    source: str,
    extraction_mode: str,
) -> JobPosting:
    """Build a JobPosting that can enter the Module 0/2 pipeline."""
    parsed = parse_posting_fields(text, filename=filename)
    external_id = validate_safe_name(_slug(Path(filename).stem), field_name="external_id")
    return build_job_posting(
        source=source,
        external_id=external_id,
        canonical_url=parsed.canonical_url,
        company_name=parsed.company_name,
        title=parsed.title,
        description_raw=parsed.description_raw,
        location=parsed.location,
        salary_raw=parsed.salary_raw,
        raw_metadata={
            "extraction_mode": extraction_mode,
            "filename": filename,
            "ingest_channel": "multimodal",
        },
    )


def _first_nonempty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return ""


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._")
    if not cleaned:
        return "posting"
    if not cleaned[0].isalnum():
        cleaned = f"p{cleaned}"
    return cleaned[:128]
