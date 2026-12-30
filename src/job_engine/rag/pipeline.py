"""Context-engineering pipeline: rewrite, retrieve, compact, or skip RAG."""

from __future__ import annotations

from job_engine.domain.job_card import JobCard
from job_engine.llm.tokens import estimate_text_tokens
from job_engine.rag.chunking import chunk_knowledge_base, kb_token_count
from job_engine.rag.context import (
    as_retrieved,
    compact_chunks,
    context_token_count,
    deduplicate_chunks,
    order_chunks,
)
from job_engine.rag.kb import load_experience_kb
from job_engine.rag.models import (
    ContextBundle,
    ExperienceChunk,
    ExperienceKnowledgeBase,
    RetrievedChunk,
)
from job_engine.rag.rewrite import rewrite_queries
from job_engine.search.embeddings import EmbeddingProvider, cosine_similarity
from job_engine.search.tokenize import tokenize

DEFAULT_CONTEXT_BUDGET_TOKENS = 2400
DEFAULT_TOP_K = 8
_COMFORT_RATIO = 1.0


def should_use_rag(kb_tokens: int, budget_tokens: int) -> bool:
    """Return True when the full experience base does not fit the context budget.

    When the knowledge base fits comfortably inside `budget_tokens`, generation
    should pass the full experience text and skip selective RAG. Selective RAG
    is used only after the KB exceeds that budget. The comfort ratio is 1.0:
    fitting means `kb_tokens <= budget_tokens`.
    """
    if budget_tokens <= 0:
        return True
    comfort_limit = int(budget_tokens * _COMFORT_RATIO)
    return kb_tokens > comfort_limit


class RagPipeline:
    """Prepare grounded experience context for one job card."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        *,
        kb: ExperienceKnowledgeBase | None = None,
        budget_tokens: int = DEFAULT_CONTEXT_BUDGET_TOKENS,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._embedder = embedder
        self._kb = kb or load_experience_kb()
        self._budget_tokens = max(1, budget_tokens)
        self._top_k = max(1, top_k)
        self._chunks = chunk_knowledge_base(self._kb)
        self._embeddings: dict[str, list[float]] = {}

    @property
    def knowledge_base(self) -> ExperienceKnowledgeBase:
        return self._kb

    @property
    def chunks(self) -> list[ExperienceChunk]:
        return list(self._chunks)

    async def prepare(self) -> list[ExperienceChunk]:
        """Embed every experience chunk once for later retrieval."""
        if self._embeddings:
            return self.chunks
        vectors = await self._embedder.embed([chunk.text for chunk in self._chunks])
        self._embeddings = {
            chunk.chunk_id: vector for chunk, vector in zip(self._chunks, vectors, strict=True)
        }
        return self.chunks

    def embeddings_in_chunk_order(self) -> list[list[float]]:
        """Return prepared embeddings aligned with `chunks`."""
        return [list(self._embeddings[chunk.chunk_id]) for chunk in self._chunks]

    async def build_context(
        self,
        card: JobCard,
        *,
        budget_tokens: int | None = None,
    ) -> ContextBundle:
        """Return full-KB or selective RAG context for one job card."""
        await self.prepare()
        budget = self._budget_tokens if budget_tokens is None else max(1, budget_tokens)
        total_tokens = kb_token_count(self._chunks)
        if not should_use_rag(total_tokens, budget):
            selected = compact_chunks(as_retrieved(self._chunks), budget)
            return ContextBundle(
                used_rag=False,
                kb_tokens=total_tokens,
                budget_tokens=budget,
                context_tokens=context_token_count(selected),
                queries=["full_knowledge_base"],
                chunks=selected,
            )
        queries = rewrite_queries(card)
        retrieved = await self._retrieve(queries)
        selected = compact_chunks(order_chunks(deduplicate_chunks(retrieved)), budget)
        return ContextBundle(
            used_rag=True,
            kb_tokens=total_tokens,
            budget_tokens=budget,
            context_tokens=context_token_count(selected),
            queries=queries,
            chunks=selected,
        )

    async def _retrieve(self, queries: list[str]) -> list[RetrievedChunk]:
        retrieved: list[RetrievedChunk] = []
        for query in queries:
            retrieved.extend(await self._retrieve_query(query))
        return retrieved

    async def _retrieve_query(self, query: str) -> list[RetrievedChunk]:
        query_vector = (await self._embedder.embed([query]))[0]
        scored: list[RetrievedChunk] = []
        query_tokens = set(tokenize(query))
        for chunk in self._chunks:
            score = _hybrid_chunk_score(
                query_tokens,
                query_vector,
                chunk,
                self._embeddings[chunk.chunk_id],
            )
            scored.append(
                RetrievedChunk(
                    **chunk.model_dump(),
                    score=score,
                    query=query,
                )
            )
        scored.sort(key=lambda item: (-item.score, item.chunk_id))
        return scored[: self._top_k]


def _hybrid_chunk_score(
    query_tokens: set[str],
    query_vector: list[float],
    chunk: ExperienceChunk,
    chunk_vector: list[float],
) -> float:
    dense = cosine_similarity(query_vector, chunk_vector)
    lexical = _lexical_overlap(query_tokens, set(tokenize(chunk.text)))
    return (0.65 * dense) + (0.35 * lexical)


def _lexical_overlap(query_tokens: set[str], chunk_tokens: set[str]) -> float:
    if not query_tokens or not chunk_tokens:
        return 0.0
    overlap = len(query_tokens & chunk_tokens)
    return overlap / len(query_tokens)


def estimate_kb_tokens(kb: ExperienceKnowledgeBase | None = None) -> int:
    """Estimate tokens for the chunked knowledge base."""
    knowledge_base = kb or load_experience_kb()
    return kb_token_count(chunk_knowledge_base(knowledge_base))


def estimate_text_budget(text: str) -> int:
    """Expose the shared token estimator for tests and compaction."""
    return estimate_text_tokens(text)
