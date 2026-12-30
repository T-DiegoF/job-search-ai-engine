"""Retrieval metrics and the Module 4 hybrid-versus-keyword benchmark."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from job_engine.domain.models import JobPosting
from job_engine.search.embeddings import DeterministicSemanticEmbedder
from job_engine.search.memory import InMemoryHybridSearchIndex
from job_engine.search.models import CandidateProfile, RetrievalMode, default_candidate_profile
from job_engine.search.reranker import rerank_hits
from job_engine.search.tokenize import job_document_text

RelevanceGrade = Literal[0, 1, 2, 3]
DEFAULT_RETRIEVAL_RELATIVE = Path("data/evals/retrieval_benchmark.jsonl")
RELEVANT_GRADE_MIN = 2


class RetrievalJudgment(BaseModel):
    """One labeled posting in the retrieval benchmark."""

    model_config = ConfigDict(extra="forbid")

    id: str
    posting: JobPosting
    relevance: RelevanceGrade
    notes: str = ""
    tags: list[str] = Field(default_factory=list)


class RetrievalBenchmark(BaseModel):
    """Query plus graded postings used to compare retrieval modes."""

    model_config = ConfigDict(extra="forbid")

    query: str
    judgments: list[RetrievalJudgment]


class ModeMetrics(BaseModel):
    """recall@k, nDCG@k, and MRR for one retrieval mode."""

    model_config = ConfigDict(extra="forbid")

    mode: str
    recall_at_5: float
    recall_at_10: float
    ndcg_at_5: float
    ndcg_at_10: float
    mrr: float


class RetrievalEvalResult(BaseModel):
    """Comparison of keyword, vector, hybrid, and hybrid+rerank retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str
    dataset_size: int
    relevant_count: int
    modes: list[ModeMetrics]
    hybrid_beats_keyword: bool
    hybrid_rerank_beats_keyword: bool


def default_retrieval_path() -> Path:
    """Resolve the retrieval benchmark from env, cwd, or the source checkout."""
    override = os.environ.get("RETRIEVAL_DATASET_PATH")
    if override:
        return Path(override)
    cwd_candidate = Path.cwd() / DEFAULT_RETRIEVAL_RELATIVE
    if cwd_candidate.is_file():
        return cwd_candidate
    return Path(__file__).resolve().parents[3] / DEFAULT_RETRIEVAL_RELATIVE


def load_retrieval_benchmark(path: Path | None = None) -> RetrievalBenchmark:
    """Load the labeled retrieval JSONL benchmark."""
    dataset_path = path or default_retrieval_path()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Retrieval benchmark not found: {dataset_path}")
    query = ""
    judgments: list[RetrievalJudgment] = []
    with dataset_path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            payload = json.loads(line)
            if payload.get("type") == "query":
                query = str(payload["query"])
                continue
            try:
                judgments.append(RetrievalJudgment.model_validate(payload))
            except ValueError as exc:
                raise ValueError(f"Invalid retrieval judgment on line {line_number}") from exc
    if not query:
        raise ValueError("Retrieval benchmark is missing a query row")
    if not judgments:
        raise ValueError("Retrieval benchmark has no judgments")
    return RetrievalBenchmark(query=query, judgments=judgments)


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Return recall@k using a binary relevance cutoff."""
    if not relevant_ids or k <= 0:
        return 0.0
    retrieved = set(ranked_ids[:k])
    return len(retrieved & relevant_ids) / len(relevant_ids)


def mean_reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    """Return MRR for the first relevant hit."""
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: list[str], grades: dict[str, int], k: int) -> float:
    """Return nDCG@k with gain `2^rel - 1`."""
    if k <= 0:
        return 0.0
    dcg = _dcg(ranked_ids[:k], grades)
    ideal = sorted(grades.values(), reverse=True)[:k]
    ideal_ids = [f"ideal-{index}" for index, _grade in enumerate(ideal)]
    ideal_grades = {f"ideal-{index}": grade for index, grade in enumerate(ideal)}
    idcg = _dcg(ideal_ids, ideal_grades)
    if math.isclose(idcg, 0.0):
        return 0.0
    return dcg / idcg


def _dcg(ranked_ids: list[str], grades: dict[str, int]) -> float:
    score = 0.0
    for index, doc_id in enumerate(ranked_ids, start=1):
        grade = grades.get(doc_id, 0)
        gain = (2**grade) - 1
        score += gain / math.log2(index + 1)
    return score


def metrics_for_ranking(
    mode: str,
    ranked_ids: list[str],
    grades: dict[str, int],
) -> ModeMetrics:
    """Compute the Module 4 retrieval metrics for one ranking."""
    relevant = {doc_id for doc_id, grade in grades.items() if grade >= RELEVANT_GRADE_MIN}
    return ModeMetrics(
        mode=mode,
        recall_at_5=recall_at_k(ranked_ids, relevant, 5),
        recall_at_10=recall_at_k(ranked_ids, relevant, 10),
        ndcg_at_5=ndcg_at_k(ranked_ids, grades, 5),
        ndcg_at_10=ndcg_at_k(ranked_ids, grades, 10),
        mrr=mean_reciprocal_rank(ranked_ids, relevant),
    )


def hybrid_outperforms_keyword(hybrid: ModeMetrics, keyword: ModeMetrics) -> bool:
    """Return True when hybrid wins recall@k and nDCG@k against keyword search."""
    recall_better = _strictly_greater(hybrid.recall_at_5, keyword.recall_at_5) or _strictly_greater(
        hybrid.recall_at_10, keyword.recall_at_10
    )
    ndcg_better = _strictly_greater(hybrid.ndcg_at_5, keyword.ndcg_at_5) or _strictly_greater(
        hybrid.ndcg_at_10, keyword.ndcg_at_10
    )
    recall_not_worse = _greater_or_close(hybrid.recall_at_5, keyword.recall_at_5) and (
        _greater_or_close(hybrid.recall_at_10, keyword.recall_at_10)
    )
    ndcg_not_worse = _greater_or_close(hybrid.ndcg_at_5, keyword.ndcg_at_5) and (
        _greater_or_close(hybrid.ndcg_at_10, keyword.ndcg_at_10)
    )
    return recall_better and ndcg_better and recall_not_worse and ndcg_not_worse


def _strictly_greater(left: float, right: float) -> bool:
    return left > right and not math.isclose(left, right)


def _greater_or_close(left: float, right: float) -> bool:
    return left > right or math.isclose(left, right)


async def run_retrieval_eval(
    *,
    benchmark: RetrievalBenchmark | None = None,
    profile: CandidateProfile | None = None,
) -> RetrievalEvalResult:
    """Run keyword, vector, hybrid, and hybrid+rerank on the labeled benchmark."""
    data = benchmark or load_retrieval_benchmark()
    candidate = profile or default_candidate_profile()
    embedder = DeterministicSemanticEmbedder()
    index = InMemoryHybridSearchIndex()
    jobs = [item.posting for item in data.judgments]
    documents = [
        job_document_text(
            title=job.title,
            company_name=job.company_name,
            description_raw=job.description_raw,
            location=job.location,
        )
        for job in jobs
    ]
    embeddings = await embedder.embed(documents)
    await index.upsert(jobs, embeddings)
    query_embedding = (await embedder.embed([data.query]))[0]
    grades = {item.id: int(item.relevance) for item in data.judgments}
    # Public ids in this benchmark are the judgment ids stored as external_id.
    rankings: dict[str, list[str]] = {}
    modes_to_run: tuple[RetrievalMode, ...] = ("keyword", "vector", "hybrid")
    for mode in modes_to_run:
        hits = await index.search(
            data.query,
            query_embedding,
            mode=mode,
            top_k=len(jobs),
        )
        rankings[mode] = [hit.job.external_id for hit in hits]
    hybrid_hits = await index.search(
        data.query,
        query_embedding,
        mode="hybrid",
        top_k=len(jobs),
    )
    reranked = rerank_hits(hybrid_hits, candidate)
    rankings["hybrid_rerank"] = [item.job.external_id for item in reranked]
    modes = [metrics_for_ranking(mode, rankings[mode], grades) for mode in rankings]
    by_mode = {item.mode: item for item in modes}
    relevant_count = sum(1 for grade in grades.values() if grade >= RELEVANT_GRADE_MIN)
    return RetrievalEvalResult(
        query=data.query,
        dataset_size=len(data.judgments),
        relevant_count=relevant_count,
        modes=modes,
        hybrid_beats_keyword=hybrid_outperforms_keyword(by_mode["hybrid"], by_mode["keyword"]),
        hybrid_rerank_beats_keyword=hybrid_outperforms_keyword(
            by_mode["hybrid_rerank"],
            by_mode["keyword"],
        ),
    )
