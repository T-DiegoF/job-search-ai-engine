"""Profile-fit reranking and structured fit/gap explanations."""

from __future__ import annotations

from job_engine.search.models import SearchHit, default_candidate_profile
from job_engine.search.reranker import rerank_hits
from tests.helpers import make_job


def test_reranker_explains_fit_and_gaps() -> None:
    profile = default_candidate_profile()
    fit_job = make_job(
        external_id="fit",
        title="Senior Backend Engineer NestJS Node.js TypeScript",
        description_raw=(
            "NestJS, Node.js, TypeScript, PostgreSQL, Redis and AWS. "
            "Fintech payments. Fully remote LATAM. Intermediate English."
        ),
        canonical_url="https://example.com/fit",
    )
    gap_job = make_job(
        external_id="gap",
        title="Technical writer TypeScript backend engineer",
        description_raw=(
            "Technical writer documenting TypeScript backend engineer guides. "
            "Remote LATAM. Advanced English C1 required."
        ),
        english_requirement="advanced",
        canonical_url="https://example.com/gap",
    )
    hits = [
        SearchHit(job=gap_job, keyword_score=4.0, vector_score=0.9, hybrid_score=0.03, rank=1),
        SearchHit(job=fit_job, keyword_score=3.0, vector_score=0.8, hybrid_score=0.02, rank=2),
    ]
    ranked = rerank_hits(hits, profile)
    assert ranked[0].job.external_id == "fit"
    assert ranked[0].fit_reasons
    assert any("NestJS" in reason or "Node.js" in reason for reason in ranked[0].fit_reasons)
    writer = next(item for item in ranked if item.job.external_id == "gap")
    assert writer.gap_reasons
    assert any("technical writer" in reason for reason in writer.gap_reasons)
    assert ranked[0].rerank_score > writer.rerank_score
