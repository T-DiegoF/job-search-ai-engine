"""Select, deduplicate, order, and compact retrieved experience chunks."""

from __future__ import annotations

from job_engine.rag.models import ExperienceChunk, RetrievedChunk


def deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Keep the highest-scoring copy of each chunk_id."""
    best: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        current = best.get(chunk.chunk_id)
        if current is None or chunk.score > current.score:
            best[chunk.chunk_id] = chunk
    return list(best.values())


def order_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Order chunks from most relevant to least, then by stable identifiers."""
    return sorted(
        chunks,
        key=lambda chunk: (-chunk.score, chunk.source_id, chunk.section, chunk.chunk_id),
    )


def compact_chunks(
    chunks: list[RetrievedChunk],
    budget_tokens: int,
) -> list[RetrievedChunk]:
    """Keep the highest-ranked chunks that fit inside the token budget."""
    selected: list[RetrievedChunk] = []
    used = 0
    for chunk in chunks:
        next_total = used + chunk.token_count
        if selected and next_total > budget_tokens:
            continue
        if not selected and chunk.token_count > budget_tokens:
            selected.append(chunk)
            break
        selected.append(chunk)
        used = next_total
        if used >= budget_tokens:
            break
    return selected


def as_retrieved(
    chunks: list[ExperienceChunk],
    *,
    score: float = 1.0,
    query: str = "full_knowledge_base",
) -> list[RetrievedChunk]:
    """Promote plain chunks to retrieved records with a uniform score."""
    return [
        RetrievedChunk(
            **chunk.model_dump(),
            score=score,
            query=query,
        )
        for chunk in chunks
    ]


def context_token_count(chunks: list[RetrievedChunk]) -> int:
    """Return the token estimate for a compacted context list."""
    return sum(chunk.token_count for chunk in chunks)
