# ADR-000: Engineering Foundation, Idempotent Ingestion, and Deterministic Hard Filters

- Status: Accepted
- Date: 2026-12-30
- Module: 0

## Context

The Job Search AI Engine is a 14-module portfolio system. Module 0 must establish a typed, testable foundation that later modules can extend without rewriting ingestion or storage. The owner needs LATAM-friendly remote roles, cannot scrape LinkedIn, and should not spend LLM tokens on postings that fail obvious constraints.

## Decision

### Stack

- Python 3.12 with strict typing, Pydantic v2, FastAPI, async `httpx`, and Postgres.
- `pgvector/pgvector:pg16` is the Compose database image so Module 4 can add embeddings without a storage migration of engines.
- Ruff, mypy, pytest, Docker, and GitHub Actions form the quality gate.

### Idempotent ingestion

Every posting is normalized into `JobPosting` and stored under a unique `(source, external_id)` constraint. Repositories upsert with `ON CONFLICT`:

- insert when the key is new
- update when the content hash changed
- skip when the same payload is seen again

Running the pipeline twice on the same fixtures inserts every unique posting on the first run and creates zero duplicates on the second run.

Canonical URL and content hash are indexed for later cross-source duplicate detection in Module 4.

### Deterministic hard filters before LLMs

English level, remote eligibility, company size, and posting freshness are code, not prompts. The engine returns `FilterResult` with explicit rejection reasons. LLMs are reserved for later modules where the input is unstructured and the output must be judged.

Default owner criteria:

- Accept Spanish, no English requirement, or English up to B1 / intermediate / technical reading.
- Reject advanced, fluent, C1, C2, B2+, or upper-intermediate English.
- Require 100% remote eligibility for Argentina, LATAM, or worldwide.
- Reject on-site, hybrid, and US/EU residency-locked roles.
- Enforce optional max company size (default 200 when known) and configurable freshness.

### LinkedIn compliance

LinkedIn is never scraped. The system only parses job-alert emails that arrive in the owner's own mailbox (LinkedIn, Bumeran, ZonaJobs) and maps them into the same `JobPosting` schema. Public Greenhouse, Lever, Ashby, and Get on Board APIs are used for board ingestion.

## Consequences

- Module 1 can wrap LLM calls without changing connectors.
- Module 2 can extract structured job cards from `description_raw`.
- Module 4 can write vectors into `job_embeddings`.
- CI stays offline: fixture connectors and an in-memory repository cover idempotency and filters without network access.
