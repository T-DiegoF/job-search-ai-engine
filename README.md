# Job Search AI Engine

End-to-end AI engineering system that automates job discovery, structured extraction, hybrid ranking, grounded CV tailoring, and company research. The repository is built module by module so each pull request adds one production-quality capability.

**Current status:** Module 0 — engineering foundation, idempotent multi-source ingestion, and a deterministic hard-filter engine.

## Design rules

- LinkedIn is never scraped. Only job-alert emails from the owner's mailbox are parsed.
- Final applications stay human-approved.
- Generated CV lines must cite a real experience. Later modules enforce this; Module 0 only stores raw postings.
- Deterministic rules run in code before any LLM call.

## Architecture

```mermaid
flowchart LR
    subgraph M0["Module 0 — Foundation"]
        GH[Greenhouse API]
        LV[Lever API]
        AS[Ashby API]
        GO[Get on Board API]
        EM[Email alerts<br/>LinkedIn / Bumeran / ZonaJobs]
        ING[Ingest pipeline]
        NORM[JobPosting schema]
        DB[(Postgres + pgvector)]
        FIL[Hard-filter engine]
        API[FastAPI + CLI]
    end

    subgraph Later["Modules 1–13"]
        LLM[M1 LLM client]
        EXT[M2 Structured extraction]
        EVAL[M3 Evals]
        RANK[M4 Hybrid ranking]
        RAG[M5 RAG CV / letters]
        AGT[M6 Company research agent]
        MCP[M7 MCP server]
        ORC[M8 Orchestration]
        MM[M9 Multimodal / voice]
        SEC[M10 Security]
        PROD[M11 Production]
        FT[M12 Fine-tuning]
        UI[M13 Product UI]
    end

    GH --> ING
    LV --> ING
    AS --> ING
    GO --> ING
    EM --> ING
    ING --> NORM --> DB
    DB --> FIL --> API
    FIL -.-> LLM --> EXT --> EVAL --> RANK --> RAG --> AGT --> ORC
    MCP -.-> DB
    MM -.-> EXT
    SEC -.-> ORC
    PROD -.-> API
    FT -.-> RANK
    UI -.-> API
```

Module 0 is highlighted as the implemented slice. Later modules consume the same `JobPosting` records and Postgres store.

## Module 0 capabilities

- Unified Pydantic `JobPosting` model for every source
- Async connectors for Greenhouse, Lever, Ashby, and Get on Board
- Deterministic email-alert parser for LinkedIn, Bumeran, and ZonaJobs
- Idempotent upsert on `(source, external_id)` with content-hash change detection
- Hard filters for English level, remote eligibility, company size, and freshness
- FastAPI (`/health`, `/jobs`, `/ingest/run`) and a CLI with fixture or live mode
- In-memory repository so CI runs without network or Postgres

## Quickstart with Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- API: http://localhost:8000/docs
- Postgres: connection values come from `.env` (`POSTGRES_*` and `DATABASE_URL`)

The Compose database uses `pgvector/pgvector:pg16` so Module 4 can add embeddings later.

## Local development

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --only-binary :all: -r requirements.txt -r requirements-dev.txt
pip install --no-deps -e .
cp .env.example .env
```

### Fixture dry-run (no network)

```bash
python -m job_engine ingest --mode fixture --dry-run --twice --apply-filters
```

The first run inserts every unique fixture posting. The second run reports `inserted: 0`.

### Tests and quality gates

```bash
ruff check .
ruff format --check .
mypy src/job_engine tests
pytest -q
```

### Live board ingestion

Live mode calls public APIs. Run it yourself; CI stays on fixtures.

```bash
python -m job_engine ingest --mode live --dry-run --apply-filters
```

Configure board tokens in `.env`:

- `GREENHOUSE_BOARD_TOKENS`
- `LEVER_COMPANIES`
- `ASHBY_BOARDS`
- `GETONBRD_QUERY`

Get on Board asks consumers of its public API to credit the source and link each job to its `public_url`. This project stores those URLs on every Get on Board posting.

### API

```bash
python -m job_engine serve
```

- `GET /health`
- `GET /jobs?source=greenhouse&apply_filters=true&passed_only=true`
- `POST /ingest/run` with `{"mode":"fixture"}` or `{"mode":"live"}`

## PR roadmap

| PR | Module | Outcome |
| --- | --- | --- |
| **#0** | Engineering foundation | Repo, Docker, CI, multi-source ingest (Greenhouse, Lever, Ashby, Get on Board, email alerts), idempotent Postgres store, deterministic hard filters |
| #1 | How LLMs work | Instrumented LLM client recording tokens, cost, latency, and errors |
| #2 | Prompts and structured outputs | Extractor from free-text posting to a validated job card; missing fields stay empty |
| #3 | Evaluations | Hand-labeled set and CI evals so a worse prompt fails the build |
| #4 | Embeddings and search | pgvector ranking, hybrid search, near-duplicate detection |
| #5 | RAG and context engineering | Grounded CV and cover-letter generation with citations |
| #6 | Tools and agents | Company-research agent with step/cost limits and citations |
| #7 | MCP | MCP server exposing jobs, cards, and applications |
| #8 | Orchestration | Durable daily flow that pauses for human approval |
| #9 | Multimodal and voice | PDF/image posting reader and voice interview simulator |
| #10 | Security and privacy | Prompt-injection battery; no send/leak/CV tampering |
| #11 | Production | OpenTelemetry, dashboards, deploy, continuous evals |
| #12 | Open models and fine-tuning | Small classifier compared against the best prompt |
| #13 | Product and portfolio | Simple UI, architecture README, demo, decision write-up |

## Repository layout

```text
src/job_engine/
  domain/     unified models and normalization
  ingest/     connectors, email parser, pipeline
  filters/    deterministic hard-filter engine
  db/         migrations, memory + Postgres repositories
  api/        FastAPI app
tests/        fixtures and Module 0 suites
docs/adr/     architecture decisions
```

## License

Portfolio project. Job data remains subject to each source's terms of use.
