"""Typed records for embeddings, hybrid retrieval, reranking, and duplicates."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from job_engine.domain.models import JobPosting

RetrievalMode = Literal["keyword", "vector", "hybrid"]
EvalMode = Literal["keyword", "vector", "hybrid", "hybrid_rerank"]


class CandidateProfile(BaseModel):
    """Owner profile used to retrieve, rerank, and explain job fit."""

    model_config = ConfigDict(extra="forbid")

    skills: list[str] = Field(
        default_factory=lambda: [
            "Node.js",
            "NestJS",
            "TypeScript",
            "Python",
            "Django",
            "PostgreSQL",
            "MongoDB",
            "Redis",
            "AWS",
        ]
    )
    domains: list[str] = Field(default_factory=lambda: ["fintech"])
    preferred_locations: list[str] = Field(default_factory=lambda: ["Argentina", "LATAM"])
    remote_only: bool = True
    max_english: str = "intermediate"
    seniority: str = "senior"
    query_text: str = (
        "NestJS Node.js TypeScript backend engineer Python Django PostgreSQL "
        "MongoDB Redis AWS fintech 100% remote Argentina LATAM intermediate English"
    )

    def profile_document(self) -> str:
        """Return the text embedded and used as the default retrieval query."""
        parts = [
            self.query_text,
            " ".join(self.skills),
            " ".join(self.domains),
            " ".join(self.preferred_locations),
            "remote" if self.remote_only else "",
            f"{self.max_english} English",
            self.seniority,
        ]
        return " ".join(part for part in parts if part)


def default_candidate_profile() -> CandidateProfile:
    """Return the configurable backend/AI search profile."""
    return CandidateProfile()


class SearchHit(BaseModel):
    """One retrieval hit before profile-fit reranking."""

    model_config = ConfigDict(extra="forbid")

    job: JobPosting
    keyword_score: float = 0.0
    vector_score: float = 0.0
    hybrid_score: float = 0.0
    rank: int = Field(ge=1)


class RankedJobResult(BaseModel):
    """Reranked posting with component scores and fit explanations."""

    model_config = ConfigDict(extra="forbid")

    job: JobPosting
    hybrid_score: float
    keyword_score: float
    vector_score: float
    rerank_score: float
    fit_reasons: list[str] = Field(default_factory=list)
    gap_reasons: list[str] = Field(default_factory=list)
    rank: int = Field(ge=1)
    passed_filters: bool | None = None


class DuplicateMember(BaseModel):
    """One posting that belongs to a near-duplicate group."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    source: str
    external_id: str
    canonical_url: str
    title: str
    company_name: str
    similarity_to_canonical: float


class DuplicateGroup(BaseModel):
    """Cross-source near-duplicate cluster that keeps every source URL."""

    model_config = ConfigDict(extra="forbid")

    group_id: str
    canonical_job_id: str
    members: list[DuplicateMember]


class RankedSearchResponse(BaseModel):
    """API payload for ranked retrieval."""

    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode
    query: str
    top_k: int
    apply_hard_filters: bool
    rerank: bool
    total_returned: int
    results: list[RankedJobResult]


class DuplicateSearchResponse(BaseModel):
    """API payload for semantic duplicate groups."""

    model_config = ConfigDict(extra="forbid")

    total_groups: int
    groups: list[DuplicateGroup]
