# ADR-004: Embeddings, Hybrid Search, Reranking, and Semantic Deduplication

- Status: Accepted
- Date: 2026-12-30
- Module: 4

## Context

Modules 0–3 ingest postings, extract validated cards, and fail CI when extraction regresses. The next syllabus step is ranking: order postings against the owner profile, explain fit, and collapse near-duplicate ads that arrive from Greenhouse, Get on Board, and email alerts with different URLs and wording.

Keyword search alone misses bilingual and synonymous postings. A Spanish role that says “APIs REST y microservicios para pagos digitales” can be a strong backend/fintech match even when it never mentions NestJS, Node.js, or TypeScript. The done-when criterion is quantitative: hybrid ranking must beat keyword-only search on the labeled retrieval set.

## Decision

### Provider-shaped embeddings with an offline semantic mock

`EmbeddingProvider` is an async protocol, matching Module 1’s LLM adapter style. `OpenAIEmbeddingProvider` calls the embeddings HTTP API through `httpx` (`text-embedding-3-small`, 1536 dimensions). CI never needs that key: `DeterministicSemanticEmbedder` projects bilingual concept synonyms, word n-grams, and character n-grams into the same 1536-d space and L2-normalizes every vector. Cosine similarity then places “NestJS / Node.js / TypeScript backend” near “API REST microservicios fintech” without exact token overlap.

### Postgres contract plus an in-memory twin

Migration `004_hybrid_search.sql` keeps the Module 0 `job_embeddings vector(1536)` table, adds an HNSW cosine index, and adds `tsvector` GIN indexes on `job_postings` and `job_cards`. Runtime Postgres search uses `ts_rank_cd` for lexical scoring and `<=>` for dense retrieval. CI and fixture runs use `InMemoryHybridSearchIndex`, which implements the same three modes:

- keyword: Okapi BM25
- vector: cosine similarity
- hybrid: Reciprocal Rank Fusion of the lexical and dense rankings

Hard filters from Module 0 run before retrieval when requested, so remote, English, company-size, and freshness rules stay deterministic.

### Rerank with explanations, then deduplicate with provenance

Hybrid top-K candidates are reranked against a typed `CandidateProfile` (Node.js, NestJS, TypeScript, Python/Django, PostgreSQL, MongoDB, Redis, AWS, fintech, remote AR/LATAM, no advanced English). Every `RankedJobResult` carries `hybrid_score`, `keyword_score`, `vector_score`, `rerank_score`, `fit_reasons`, and `gap_reasons`.

Near-duplicate detection combines embedding cosine similarity with company or title signals. Groups keep every source URL so a Greenhouse post, a Get on Board mirror, and an email alert remain auditable.

### Retrieval evals before later RAG work

`data/evals/retrieval_benchmark.jsonl` labels postings with graded relevance `0|1|2|3`. The set includes exact stack matches, Spanish translations, semantic API/microservices postings with no stack-token overlap, and keyword traps that repeat query terms in QA, writing, frontend, support, and recruiting roles. `eval-retrieval` reports recall@k, nDCG@k, and MRR for keyword, vector, hybrid, and hybrid+rerank, and fails when hybrid ranking does not beat keyword search.

## Consequences

- Module 5 can retrieve profile-ranked jobs instead of an unordered posting list.
- CI stays offline: deterministic embeddings, in-memory indexes, and a frozen retrieval benchmark.
- Live deployments can switch `EMBEDDING_PROVIDER=openai` without changing the search, rerank, or eval contracts.
- Ranking decisions are inspectable: every result explains why it fits or where it gaps.
