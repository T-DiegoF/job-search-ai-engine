"""Validated job-card schema produced by structured extraction."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PLACEHOLDER_STRINGS: frozenset[str] = frozenset(
    {
        "",
        "-",
        "--",
        "n/a",
        "n.a.",
        "na",
        "none specified",
        "not specified",
        "not available",
        "null",
        "tbd",
        "unknown",
        "unspecified",
    }
)

_CURRENCY_ALIASES: dict[str, str] = {
    "$": "USD",
    "US$": "USD",
    "USD$": "USD",
    "U$S": "USD",
}


class Seniority(StrEnum):
    """Normalized seniority extracted from a posting."""

    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    PRINCIPAL = "principal"
    LEAD = "lead"
    MANAGER = "manager"


class WorkMode(StrEnum):
    """Normalized workplace mode."""

    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


class EnglishLevel(StrEnum):
    """Normalized English requirement using CEFR-aligned buckets."""

    NONE = "none"
    BASIC = "basic"
    INTERMEDIATE_B1 = "intermediate_b1"
    UPPER_INTERMEDIATE_B2 = "upper_intermediate_b2"
    ADVANCED_C1_PLUS = "advanced_c1_plus"


class SalaryPeriod(StrEnum):
    """Pay period for extracted salary bounds."""

    ANNUAL = "annual"
    MONTHLY = "monthly"
    HOURLY = "hourly"


def make_job_posting_id(source: str, external_id: str) -> str:
    """Build the stable public identifier used by cards and API lookups."""
    return f"{source}:{external_id}"


def split_job_posting_id(job_posting_id: str) -> tuple[str, str]:
    """Split a public job identifier into `(source, external_id)`."""
    source, separator, external_id = job_posting_id.partition(":")
    if not separator or not source.strip() or not external_id.strip():
        raise ValueError("job_posting_id must use the form '<source>:<external_id>'")
    return source.strip(), external_id.strip()


def is_placeholder(value: str) -> bool:
    """Return True when a string is a missing-data placeholder rather than a fact."""
    return value.strip().lower() in PLACEHOLDER_STRINGS


def _coerce_optional_text(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if is_placeholder(stripped):
            return None
        return stripped
    return value


def _clean_string_list(value: object) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("expected a list of strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in value:
        if item is None:
            continue
        if not isinstance(item, str):
            raise ValueError("list items must be strings")
        text = item.strip()
        if not text or is_placeholder(text):
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    return cleaned


class JobCardDraft(BaseModel):
    """LLM-produced fields. Missing posting facts must stay null or empty lists."""

    model_config = ConfigDict(extra="forbid")

    role_title: str
    seniority: Seniority | None = None
    work_mode: WorkMode | None = None
    remote_regions: list[str] = Field(default_factory=list)
    english_level: EnglishLevel | None = None
    tech_stack_required: list[str] = Field(default_factory=list)
    tech_stack_nice_to_have: list[str] = Field(default_factory=list)
    years_experience_min: int | None = Field(default=None, ge=0)
    salary_min: float | None = Field(default=None, ge=0)
    salary_max: float | None = Field(default=None, ge=0)
    salary_currency: str | None = None
    salary_period: SalaryPeriod | None = None
    requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    company_size_max_hint: int | None = Field(default=None, gt=0)

    @field_validator(
        "seniority",
        "work_mode",
        "english_level",
        "salary_currency",
        "salary_period",
        "years_experience_min",
        "salary_min",
        "salary_max",
        "company_size_max_hint",
        mode="before",
    )
    @classmethod
    def coerce_placeholders(cls, value: object) -> object:
        return _coerce_optional_text(value)

    @field_validator("role_title")
    @classmethod
    def require_role_title(cls, value: str) -> str:
        title = value.strip()
        if not title or is_placeholder(title):
            raise ValueError("role_title must be a non-empty title stated by the posting")
        return title

    @field_validator("english_level", mode="before")
    @classmethod
    def coerce_unknown_english(cls, value: object) -> object:
        # "none" is a real EnglishLevel. Only unspecified placeholders become null.
        if isinstance(value, str) and value.strip().lower() in {"unknown", "unspecified", "n/a"}:
            return None
        return value

    @field_validator("salary_currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        alias = _CURRENCY_ALIASES.get(value.upper(), value.upper())
        if len(alias) != 3 or not alias.isalpha():
            raise ValueError("salary_currency must be a 3-letter ISO code")
        return alias

    @field_validator(
        "remote_regions",
        "tech_stack_required",
        "tech_stack_nice_to_have",
        "requirements",
        "responsibilities",
        mode="before",
    )
    @classmethod
    def normalize_lists(cls, value: object) -> list[str]:
        return _clean_string_list(value)

    @model_validator(mode="after")
    def salary_bounds_are_ordered(self) -> JobCardDraft:
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("salary_min must be less than or equal to salary_max")
        if (
            self.salary_min is None
            and self.salary_max is None
            and (self.salary_currency is not None or self.salary_period is not None)
        ):
            raise ValueError("salary_currency and salary_period require a salary bound")
        return self


class JobCard(JobCardDraft):
    """Persisted job card, including the prompt and model that produced it."""

    job_posting_id: str
    prompt_version: str
    model_used: str
    extracted_at: datetime

    @field_validator("job_posting_id", "prompt_version", "model_used")
    @classmethod
    def require_metadata(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("card metadata fields must not be empty")
        return text

    @classmethod
    def from_draft(
        cls,
        draft: JobCardDraft,
        *,
        job_posting_id: str,
        prompt_version: str,
        model_used: str,
        extracted_at: datetime,
    ) -> JobCard:
        """Attach extraction metadata to a validated draft."""
        payload: dict[str, Any] = draft.model_dump()
        payload.update(
            {
                "job_posting_id": job_posting_id,
                "prompt_version": prompt_version,
                "model_used": model_used,
                "extracted_at": extracted_at,
            }
        )
        return cls.model_validate(payload)


def job_card_json_schema() -> dict[str, Any]:
    """Return the strict JSON Schema contract for a persisted JobCard."""
    return JobCard.model_json_schema()


def job_card_draft_json_schema() -> dict[str, Any]:
    """Return the JSON Schema the extractor asks the model to satisfy."""
    return JobCardDraft.model_json_schema()
