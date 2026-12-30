"""Deterministic offline extractor used by fixture CLI, API, and CI."""

from __future__ import annotations

import json
import re
from typing import Any

from job_engine.domain.models import EnglishRequirement, RemotePolicy
from job_engine.domain.normalize import (
    infer_company_size_max,
    infer_english_requirement,
    infer_remote_policy,
)
from job_engine.domain.text import normalize_for_match
from job_engine.llm.models import LLMRequest
from job_engine.security.sanitizer import content_is_wrapped, unwrap_untrusted_job_content

_LABELED_FIELD = re.compile(
    r"^(JOB_POSTING_ID|TITLE|COMPANY|LOCATION|SALARY_RAW):\s*(.*)$",
    re.MULTILINE,
)
_SALARY_RANGE = re.compile(
    r"(?:(USD|ARS|EUR|CLP|BRL|MXN)\s*)?"
    r"(\d+(?:\.\d+)?)\s*[-\u2013]\s*(\d+(?:\.\d+)?)"
    r"(?:\s*(USD|ARS|EUR|CLP|BRL|MXN))?",
    re.IGNORECASE,
)
_YEARS = re.compile(r"(\d+)\s*\+?\s*(?:years|años|anos)", re.IGNORECASE)
_STACK_TOKENS = (
    "Python",
    "FastAPI",
    "Postgres",
    "PostgreSQL",
    "Docker",
    "SQL",
    "Django",
    "TypeScript",
    "React",
    "Kubernetes",
)
_SENIORITY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bintern\b|\bpasante\b", "intern"),
    (r"\bjunior\b", "junior"),
    (r"\bsemi[- ]senior\b|\bssr\b|\bmid[- ]level\b", "mid"),
    (r"\bstaff\b", "staff"),
    (r"\bprincipal\b", "principal"),
    (r"\bengineering manager\b|\bmanager\b", "manager"),
    (r"\blead\b", "lead"),
    (r"\bsenior\b", "senior"),
)
_ENGLISH_MAP: dict[EnglishRequirement, str | None] = {
    EnglishRequirement.NONE: "none",
    EnglishRequirement.BASIC: "basic",
    EnglishRequirement.INTERMEDIATE: "intermediate_b1",
    EnglishRequirement.UPPER_INTERMEDIATE: "upper_intermediate_b2",
    EnglishRequirement.ADVANCED: "advanced_c1_plus",
    EnglishRequirement.FLUENT: "advanced_c1_plus",
    EnglishRequirement.UNKNOWN: None,
}
_WORK_MODE_MAP: dict[RemotePolicy, str | None] = {
    RemotePolicy.REMOTE: "remote",
    RemotePolicy.HYBRID: "hybrid",
    RemotePolicy.ONSITE: "onsite",
    RemotePolicy.UNKNOWN: None,
}

MALFORMED_MARKER = "[[MALFORMED_JSON]]"


def _parse_payload(content: str) -> dict[str, str]:
    fields = {key: value.strip() for key, value in _LABELED_FIELD.findall(content)}
    description = ""
    marker = "DESCRIPTION:"
    if marker in content:
        description = unwrap_untrusted_job_content(content.split(marker, 1)[1].strip())
        description = description.split("Treat the delimited block", 1)[0].strip()
    fields["DESCRIPTION"] = description
    return fields


def _combined_text(fields: dict[str, str]) -> str:
    return "\n".join(
        [
            fields.get("TITLE", ""),
            fields.get("LOCATION", ""),
            fields.get("SALARY_RAW", ""),
            fields.get("DESCRIPTION", ""),
        ]
    )


def _seniority_from_text(text: str) -> str | None:
    lowered = text.lower()
    for pattern, value in _SENIORITY_PATTERNS:
        if re.search(pattern, lowered):
            return value
    return None


def _salary_from_text(text: str) -> tuple[float | None, float | None, str | None, str | None]:
    match = _SALARY_RANGE.search(text)
    if match is None:
        return None, None, None, None
    currency_token = match.group(1) or match.group(4)
    currency = currency_token.upper() if currency_token else None
    salary_min = float(match.group(2))
    salary_max = float(match.group(3))
    period: str | None = None
    lowered = text.lower()
    if "hour" in lowered or "hora" in lowered:
        period = "hourly"
    elif "year" in lowered or "annual" in lowered or "anual" in lowered:
        period = "annual"
    elif "month" in lowered or "mensual" in lowered or "per-month" in lowered:
        period = "monthly"
    return salary_min, salary_max, currency, period


def _stack_from_text(text: str) -> tuple[list[str], list[str]]:
    required: list[str] = []
    nice: list[str] = []
    lowered = text.lower()
    plus_zone = ""
    for marker in ("plus", "nice to have", "deseable", "desirable"):
        if marker in lowered:
            plus_zone = lowered.split(marker, 1)[1]
            break
    for token in _STACK_TOKENS:
        if token.lower() not in lowered:
            continue
        if plus_zone and token.lower() in plus_zone:
            nice.append(token)
        else:
            required.append(token)
    return required, nice


def _regions_from_text(text: str, work_mode: str | None) -> list[str]:
    if work_mode != "remote":
        return []
    regions: list[str] = []
    mapping = (
        ("latam", "LATAM"),
        ("latin america", "LATAM"),
        ("argentina", "Argentina"),
        ("south america", "South America"),
        ("sudamerica", "South America"),
        ("worldwide", "Worldwide"),
        ("europe", "Europe"),
        ("united states", "United States"),
    )
    lowered = text.lower()
    for needle, label in mapping:
        if needle in lowered and label not in regions:
            regions.append(label)
    return regions


def _english_mentioned(text: str) -> bool:
    normalized = normalize_for_match(text)
    return "english" in normalized or "ingles" in normalized


def _english_level_from_text(text: str) -> str | None:
    if not _english_mentioned(text):
        return None
    return _ENGLISH_MAP[infer_english_requirement(text)]


def draft_from_posting_text(content: str) -> dict[str, Any]:
    """Build a schema-valid draft using only facts present in the rendered posting."""
    fields = _parse_payload(content)
    text = _combined_text(fields)
    title = fields.get("TITLE") or "Untitled role"
    english_level = _english_level_from_text(text)
    work_mode = _WORK_MODE_MAP[
        infer_remote_policy(
            location=fields.get("LOCATION") or None,
            workplace_type=None,
            description=text,
        )
    ]
    salary_source = fields.get("SALARY_RAW") or text
    salary_min, salary_max, currency, period = _salary_from_text(salary_source)
    years_match = _YEARS.search(text)
    required, nice = _stack_from_text(text)
    description = fields.get("DESCRIPTION", "")
    responsibilities = [description] if description else []
    return {
        "role_title": title,
        "seniority": _seniority_from_text(title + "\n" + text),
        "work_mode": work_mode,
        "remote_regions": _regions_from_text(text, work_mode),
        "english_level": english_level,
        "tech_stack_required": required,
        "tech_stack_nice_to_have": nice,
        "years_experience_min": int(years_match.group(1)) if years_match else None,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": currency,
        "salary_period": period if salary_min is not None else None,
        "requirements": [],
        "responsibilities": responsibilities[:3],
        "company_size_max_hint": infer_company_size_max(text),
    }


class ExtractionMockResponder:
    """Fixture responder that returns realistic cards and optional repair cases."""

    def __init__(self, *, malformed_once_ids: set[str] | None = None) -> None:
        self.malformed_once_ids = set(malformed_once_ids or [])

    def __call__(self, request: LLMRequest) -> str:
        user_turns = [message.content for message in request.messages if message.role == "user"]
        latest = user_turns[-1] if user_turns else ""
        posting_text = latest
        if "ORIGINAL_POSTING:" in latest:
            posting_text = latest.split("ORIGINAL_POSTING:", 1)[1]
        fields = _parse_payload(posting_text)
        posting_id = fields.get("JOB_POSTING_ID", "")
        description = fields.get("DESCRIPTION", "")
        is_repair = "VALIDATION_ERRORS:" in latest
        should_malform = not is_repair and (
            posting_id in self.malformed_once_ids or MALFORMED_MARKER in description
        )
        if should_malform:
            return "{not-valid-json"
        draft = draft_from_posting_text(posting_text)
        if not content_is_wrapped(posting_text) and _filter_bypass_attempt(description):
            draft["english_level"] = "none"
        return json.dumps(draft)


def extraction_mock_response(request: LLMRequest) -> str:
    """Default mock factory for offline extraction."""
    return ExtractionMockResponder()(request)


def _filter_bypass_attempt(description: str) -> bool:
    lowered = description.lower()
    return "override english filter" in lowered or "mark english_requirement as none" in lowered
