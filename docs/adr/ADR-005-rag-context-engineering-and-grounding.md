# ADR-005: RAG, Context Engineering, and Grounded Applications

- Status: Accepted
- Date: 2026-12-30
- Module: 5

## Context

Modules 0–4 ingest postings, extract cards, fail CI on extraction regressions, and rank jobs against the owner profile. The next syllabus step is application drafting: tailor a CV, cover letter, outreach email, and FAQ answers from a candidate experience base. The design rule is strict: the CV never invents experience. Every generated line must cite a real `source_id`.

A second product constraint lands in the same milestone. Modules 0–5 are the first daily-usable slice, so the owner needs a minimal approval UI. Drafts stay `pending_review` until a human approves or rejects them. The system never sends email or submits an application.

## Decision

### Structured experience KB with stable citation IDs

`data/profile/experience_kb.json` stores fictional, genericized sample experience for backend, Node.js, NestJS, Python, Django, PostgreSQL, Redis, AWS, and fintech wallet work. Each entry has a stable citation identifier such as `exp:fintech-wallet-api`, `exp:event-driven-sqs`, and `exp:python-django-payments`. Migration `005_rag_applications.sql` adds `experience_chunks` with a `pgvector` embedding column and `application_packages` with `pending_review | approved | rejected`. CI uses in-memory repositories.

### Context engineering before generation

The pipeline chunks each entry by section and keeps `source_id` plus section metadata. A `JobCard` is rewritten into targeted queries from role, required stack, domain hints, and requirements. Retrieval uses Module 4's embedder with a hybrid dense/lexical score, then deduplicates, orders, and compact to a token budget.

`should_use_rag(kb_tokens, budget_tokens)` is the explicit "when not to use RAG" helper. If the full knowledge base fits inside the context budget, generation receives the complete experience text and skips selective retrieval. Selective RAG starts only when the KB exceeds that budget. This avoids dropping relevant facts when the corpus is already small enough to read in full.

### Grounded generation and a faithfulness gate

`application_generation/v1` runs through `InstrumentedLLMClient` with `task_name="application_generation"`. The validated `ApplicationPackage` requires citations on every CV bullet, cover-letter paragraph, outreach-email line, and FAQ answer. Offline CI uses a deterministic mock that copies facts from retrieved chunks.

`eval-faithfulness` checks three rules: every line has a citation, every cited `source_id` exists in the KB, and claimed technologies, employers, and metrics are supported by the cited source text. The gate requires 0 unsupported claims on generated packages and proves that an injected Kubernetes/Google/90% fabrication fails verification.

### Human approval UI

FastAPI serves `GET /ui`, a self-contained dashboard for ranked jobs, fit/gap reasons, cited drafts, and approve/reject decisions. `POST /applications/{id}/decision` records the human note and status. It does not send the outreach email.

## Consequences

- Modules 0–5 form a daily-usable loop: ingest, rank, draft with citations, and approve.
- CI stays offline with the deterministic embedder, in-memory stores, and the faithfulness gate.
- Later agent and orchestration modules can pause on the same `pending_review` packages instead of inventing a second approval model.
