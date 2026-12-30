"""Deterministic, structure-aware chunking for experience entries."""

from __future__ import annotations

from job_engine.llm.tokens import estimate_text_tokens
from job_engine.rag.models import ExperienceChunk, ExperienceEntry, ExperienceKnowledgeBase

_SECTION_ORDER = ("summary", "responsibilities", "outcomes")


def chunk_entry(entry: ExperienceEntry) -> list[ExperienceChunk]:
    """Split one experience entry into section chunks that keep `source_id`."""
    chunks: list[ExperienceChunk] = []
    sections = _ordered_sections(entry)
    for section, body in sections:
        text = _chunk_text(entry, section, body)
        chunks.append(
            ExperienceChunk(
                chunk_id=f"{entry.source_id}:{section}",
                source_id=entry.source_id,
                section=section,
                text=text,
                title=entry.title,
                organization=entry.organization,
                tech_stack=list(entry.tech_stack),
                metrics=list(entry.metrics),
                domain=entry.domain,
                token_count=estimate_text_tokens(text),
            )
        )
    return chunks


def chunk_knowledge_base(kb: ExperienceKnowledgeBase) -> list[ExperienceChunk]:
    """Chunk every knowledge-base entry in stable source_id order."""
    chunks: list[ExperienceChunk] = []
    for entry in sorted(kb.entries, key=lambda item: item.source_id):
        chunks.extend(chunk_entry(entry))
    return chunks


def kb_token_count(chunks: list[ExperienceChunk]) -> int:
    """Return the token estimate for the full chunked knowledge base."""
    return sum(chunk.token_count for chunk in chunks)


def _ordered_sections(entry: ExperienceEntry) -> list[tuple[str, str]]:
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name in _SECTION_ORDER:
        body = entry.sections.get(name, "").strip()
        if body:
            ordered.append((name, body))
            seen.add(name)
    for name, body in entry.sections.items():
        cleaned = body.strip()
        if name in seen or not cleaned:
            continue
        ordered.append((name, cleaned))
    if not ordered:
        ordered.append(("summary", entry.document_text()))
    return ordered


def _chunk_text(entry: ExperienceEntry, section: str, body: str) -> str:
    stack = ", ".join(entry.tech_stack)
    metrics = ", ".join(entry.metrics)
    header = (
        f"{entry.title} at {entry.organization} ({entry.role}, {entry.start} to {entry.end}). "
        f"Domain: {entry.domain}. Stack: {stack}. Metrics: {metrics}."
    )
    return f"{header} {section}: {body}".strip()
