"""Typed records for the experience knowledge base and RAG context."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ExperienceKind = Literal["project", "role"]


class ExperienceEntry(BaseModel):
    """One structured experience item with a stable citation identifier."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    kind: ExperienceKind
    title: str
    organization: str
    role: str
    start: str
    end: str
    domain: str
    tech_stack: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    sections: dict[str, str] = Field(default_factory=dict)

    @field_validator("source_id")
    @classmethod
    def require_citation_id(cls, value: str) -> str:
        source_id = value.strip()
        if not source_id.startswith("exp:") or len(source_id) < 6:
            raise ValueError("source_id must use the form 'exp:<slug>'")
        return source_id

    @field_validator("title", "organization", "role", "start", "end", "domain")
    @classmethod
    def require_text(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("experience fields must not be empty")
        return text

    def document_text(self) -> str:
        """Return the concatenated text used for token estimates and fallbacks."""
        parts = [
            self.title,
            self.organization,
            self.role,
            self.domain,
            " ".join(self.tech_stack),
            " ".join(self.metrics),
            *self.sections.values(),
        ]
        return "\n".join(part.strip() for part in parts if part.strip())


class ExperienceKnowledgeBase(BaseModel):
    """Loaded candidate experience base with stable citation identifiers."""

    model_config = ConfigDict(extra="forbid")

    profile_label: str
    disclaimer: str
    entries: list[ExperienceEntry]

    def source_ids(self) -> set[str]:
        """Return every citation identifier in the knowledge base."""
        return {entry.source_id for entry in self.entries}

    def entry_by_id(self, source_id: str) -> ExperienceEntry | None:
        """Return one entry by citation identifier."""
        for entry in self.entries:
            if entry.source_id == source_id:
                return entry
        return None


class ExperienceChunk(BaseModel):
    """Structure-aware chunk that preserves citation and section metadata."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    source_id: str
    section: str
    text: str
    title: str
    organization: str
    tech_stack: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    domain: str
    token_count: int = Field(ge=0)


class RetrievedChunk(ExperienceChunk):
    """Chunk selected for generation, including the retrieval score."""

    score: float = 0.0
    query: str = ""


class ContextBundle(BaseModel):
    """Compacted experience context prepared for application generation."""

    model_config = ConfigDict(extra="forbid")

    used_rag: bool
    kb_tokens: int = Field(ge=0)
    budget_tokens: int = Field(ge=0)
    context_tokens: int = Field(ge=0)
    queries: list[str] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)

    def source_ids(self) -> set[str]:
        """Return citation identifiers present in the compacted context."""
        return {chunk.source_id for chunk in self.chunks}
