"""Chunking, query rewriting, compaction, and RAG threshold tests."""

from __future__ import annotations

from datetime import UTC, datetime

from job_engine.applications.mock import parse_generation_payload
from job_engine.domain.job_card import JobCard
from job_engine.rag.chunking import chunk_entry, chunk_knowledge_base, kb_token_count
from job_engine.rag.context import compact_chunks, deduplicate_chunks, order_chunks
from job_engine.rag.kb import load_experience_kb
from job_engine.rag.models import RetrievedChunk
from job_engine.rag.pipeline import RagPipeline, estimate_kb_tokens, should_use_rag
from job_engine.rag.rewrite import rewrite_queries
from job_engine.search.embeddings import DeterministicSemanticEmbedder


def _card(**overrides: object) -> JobCard:
    payload: dict[str, object] = {
        "role_title": "Senior Backend Engineer",
        "seniority": "senior",
        "work_mode": "remote",
        "remote_regions": ["LATAM"],
        "english_level": "intermediate_b1",
        "tech_stack_required": ["NestJS", "PostgreSQL"],
        "tech_stack_nice_to_have": ["Redis"],
        "years_experience_min": 5,
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "salary_period": None,
        "requirements": ["fintech payments experience"],
        "responsibilities": ["Build wallet APIs"],
        "company_size_max_hint": 80,
        "job_posting_id": "greenhouse:wallet-1",
        "prompt_version": "job_extraction/v1",
        "model_used": "mock-economy",
        "extracted_at": datetime(2026, 12, 30, 12, 0, tzinfo=UTC),
    }
    payload.update(overrides)
    return JobCard.model_validate(payload)


def test_knowledge_base_has_stable_citation_ids() -> None:
    kb = load_experience_kb()
    source_ids = kb.source_ids()
    assert "exp:fintech-wallet-api" in source_ids
    assert "exp:event-driven-sqs" in source_ids
    assert "exp:python-django-payments" in source_ids
    assert "fictional" in kb.disclaimer.lower() or "sample" in kb.profile_label.lower()


def test_generation_payload_parser_keeps_chunk_boundaries() -> None:
    payload = "\n".join(
        [
            "BEGIN_CHUNKS",
            "SOURCE_ID: exp:fintech-wallet-api",
            "SECTION: outcomes",
            "TEXT: Sustained 12000 TPS on the wallet API.",
            "SOURCE_ID: exp:event-driven-sqs",
            "SECTION: summary",
            "TEXT: Built an event-driven settlement pipeline on AWS SQS.",
            "END_CHUNKS",
        ]
    )
    parsed = parse_generation_payload(payload)
    assert [chunk["source_id"] for chunk in parsed["chunks"]] == [
        "exp:fintech-wallet-api",
        "exp:event-driven-sqs",
    ]
    assert parsed["chunks"][0]["text"] == "Sustained 12000 TPS on the wallet API."


def test_chunking_preserves_source_id_and_section_metadata() -> None:
    kb = load_experience_kb()
    entry = kb.entry_by_id("exp:fintech-wallet-api")
    assert entry is not None
    chunks = chunk_entry(entry)
    assert chunks
    assert all(chunk.source_id == "exp:fintech-wallet-api" for chunk in chunks)
    sections = {chunk.section for chunk in chunks}
    assert {"summary", "responsibilities", "outcomes"} <= sections
    assert all(chunk.chunk_id.startswith("exp:fintech-wallet-api:") for chunk in chunks)
    assert all("NestJS" in chunk.text for chunk in chunks)


def test_query_rewriting_uses_role_stack_and_domain() -> None:
    queries = rewrite_queries(_card())
    joined = " ".join(queries).lower()
    assert "senior backend engineer" in joined
    assert "nestjs" in joined
    assert "postgresql" in joined
    assert "fintech" in joined


def test_should_use_rag_threshold_logic() -> None:
    kb_tokens = estimate_kb_tokens()
    assert should_use_rag(kb_tokens, kb_tokens) is False
    assert should_use_rag(kb_tokens, kb_tokens + 50) is False
    assert should_use_rag(kb_tokens, max(1, kb_tokens - 1)) is True
    assert should_use_rag(100, 0) is True


def test_dedup_order_and_compaction_respect_budget() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="exp:a:summary",
            source_id="exp:a",
            section="summary",
            text="alpha",
            title="A",
            organization="Org",
            tech_stack=["Python"],
            metrics=[],
            domain="fintech",
            token_count=10,
            score=0.2,
        ),
        RetrievedChunk(
            chunk_id="exp:a:summary",
            source_id="exp:a",
            section="summary",
            text="alpha",
            title="A",
            organization="Org",
            tech_stack=["Python"],
            metrics=[],
            domain="fintech",
            token_count=10,
            score=0.9,
        ),
        RetrievedChunk(
            chunk_id="exp:b:outcomes",
            source_id="exp:b",
            section="outcomes",
            text="beta",
            title="B",
            organization="Org",
            tech_stack=["Redis"],
            metrics=[],
            domain="fintech",
            token_count=10,
            score=0.5,
        ),
    ]
    ordered = order_chunks(deduplicate_chunks(chunks))
    assert [chunk.chunk_id for chunk in ordered] == ["exp:a:summary", "exp:b:outcomes"]
    compacted = compact_chunks(ordered, 10)
    assert len(compacted) == 1
    assert compacted[0].chunk_id == "exp:a:summary"


async def test_pipeline_skips_rag_when_kb_fits_and_retrieves_when_budget_is_tight() -> None:
    embedder = DeterministicSemanticEmbedder()
    kb = load_experience_kb()
    chunks = chunk_knowledge_base(kb)
    total = kb_token_count(chunks)
    pipeline = RagPipeline(embedder, kb=kb, budget_tokens=total + 25, top_k=4)
    full = await pipeline.build_context(_card())
    assert full.used_rag is False
    assert full.chunks
    tight = await pipeline.build_context(_card(), budget_tokens=max(20, total // 4))
    assert tight.used_rag is True
    assert tight.queries
    assert tight.context_tokens <= tight.budget_tokens or len(tight.chunks) == 1
    source_ids = {chunk.source_id for chunk in tight.chunks}
    assert source_ids
    await embedder.aclose()
