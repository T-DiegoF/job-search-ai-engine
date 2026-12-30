"""Unified Pydantic v2 domain models for jobs, filters, and ingest reports."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class JobSource(StrEnum):
    """Canonical source identifiers for ingested postings."""

    GREENHOUSE = "greenhouse"
    LEVER = "lever"
    ASHBY = "ashby"
    GETONBRD = "getonbrd"
    EMAIL_LINKEDIN = "email_linkedin"
    EMAIL_BUMERAN = "email_bumeran"
    EMAIL_ZONAJOBS = "email_zonajobs"
    EMAIL_UNKNOWN = "email_unknown"
    MULTIMODAL_PDF = "multimodal_pdf"
    MULTIMODAL_IMAGE = "multimodal_image"


class RemotePolicy(StrEnum):
    """Normalized workplace policy."""

    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    UNKNOWN = "unknown"


class EnglishRequirement(StrEnum):
    """Normalized English requirement extracted from posting text."""

    NONE = "none"
    BASIC = "basic"
    INTERMEDIATE = "intermediate"
    UPPER_INTERMEDIATE = "upper_intermediate"
    ADVANCED = "advanced"
    FLUENT = "fluent"
    UNKNOWN = "unknown"


ENGLISH_RANK: dict[EnglishRequirement, int] = {
    EnglishRequirement.NONE: 0,
    EnglishRequirement.BASIC: 1,
    EnglishRequirement.INTERMEDIATE: 2,
    EnglishRequirement.UPPER_INTERMEDIATE: 3,
    EnglishRequirement.ADVANCED: 4,
    EnglishRequirement.FLUENT: 5,
    EnglishRequirement.UNKNOWN: -1,
}


class JobPosting(BaseModel):
    """Source-agnostic job posting used by ingest, storage, and filters."""

    model_config = ConfigDict(extra="forbid")

    source: str
    external_id: str
    canonical_url: str
    company_name: str
    title: str
    description_raw: str
    location: str | None = None
    remote_policy: RemotePolicy = RemotePolicy.UNKNOWN
    english_requirement: EnglishRequirement = EnglishRequirement.UNKNOWN
    company_size_max: int | None = None
    salary_raw: str | None = None
    posted_at: datetime | None = None
    ingested_at: datetime
    content_hash: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("canonical_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        # Accept plain strings while still rejecting empty URLs.
        if not value.strip():
            raise ValueError("canonical_url must not be empty")
        HttpUrl(value)
        return value.strip()

    @property
    def dedupe_key(self) -> tuple[str, str]:
        """Stable uniqueness key used by repositories."""
        return (self.source, self.external_id)


class CandidateFilterProfile(BaseModel):
    """Owner search criteria applied by the deterministic hard-filter engine."""

    model_config = ConfigDict(extra="forbid")

    max_english: EnglishRequirement = EnglishRequirement.INTERMEDIATE
    require_remote: bool = True
    allowed_remote_regions: list[str] = Field(
        default_factory=lambda: [
            "argentina",
            "latam",
            "latin america",
            "latinoamerica",
            "latinoamérica",
            "south america",
            "sudamerica",
            "sudamérica",
            "worldwide",
            "anywhere",
            "global",
            "americas",
        ]
    )
    max_company_size: int | None = 200
    max_posting_age_days: int | None = 45
    reject_unspecified_english: bool = False


class FilterResult(BaseModel):
    """Auditable outcome of deterministic hard filters."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    rejection_reasons: list[str] = Field(default_factory=list)


class UpsertResult(BaseModel):
    """Counts produced by an idempotent repository upsert."""

    model_config = ConfigDict(extra="forbid")

    inserted: int = 0
    updated: int = 0
    skipped: int = 0

    @property
    def total(self) -> int:
        return self.inserted + self.updated + self.skipped


class ConnectorError(BaseModel):
    """Non-fatal connector failure captured by the ingest pipeline."""

    model_config = ConfigDict(extra="forbid")

    source: str
    message: str


class IngestReport(BaseModel):
    """Summary of one ingestion run."""

    model_config = ConfigDict(extra="forbid")

    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    duplicates_in_batch: int = 0
    errors: list[ConnectorError] = Field(default_factory=list)
    sources: dict[str, int] = Field(default_factory=dict)
