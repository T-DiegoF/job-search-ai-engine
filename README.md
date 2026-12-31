# Job Search AI Engine

End-to-end AI engineering system that automates a real backend job search under strict LATAM, English, and company-size rules. It discovers postings, extracts structured cards, ranks them against one owner profile, drafts cited applications, researches companies, and pauses for human approval. The repository is the 14-module portfolio: every capability is measured, gated in CI, and demoable offline with fictional data.

**Current status:** Modules 0–13 complete. Module 13 adds calibrated uncertainty, a human feedback loop, a polished `/ui` dashboard, a one-command fictional demo, and the portfolio write-up.

## Problem

A backend search from Argentina is easy to automate badly. LinkedIn scraping is off-limits. English ceilings, remote eligibility, and company size reject many otherwise attractive roles. LLM extraction invents missing salary or seniority unless the schema forces nulls. Generated CVs hallucinate unless every line cites a real experience. The product therefore keeps a human on the send path and shows confidence, provenance, and abstention instead of a single opaque score.

## Design rules

- LinkedIn is never scraped. Only job-alert emails from the owner's mailbox are parsed.
- Final applications stay human-approved. Approval records a decision and never sends.
- Generated CV lines must cite a real experience.
- Deterministic rules run in code before any LLM call.
- Uncertainty is explicit: confidence badges, citation coverage, and escalate/reject actions.
- Recruiter demos use clearly labeled **FICTIONAL DEMO DATA** and need zero API keys.

## 60-second fictional demo

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --only-binary :all: -r requirements.txt -r requirements-dev.txt
pip install --no-deps -e .
python -m job_engine demo --format markdown
python -m job_engine serve
```

Open http://127.0.0.1:8000/ui and click **Load Fictional Demo**. The seed path is also `POST /demo/seed`. Every company posting in that workspace is synthetic. Visiting `/` redirects to `/ui`.

## Deploy to Vercel (Free)

The FastAPI API and `/ui` dashboard deploy together as one Vercel Python function. The fictional demo needs no API keys.

1. Import this repository at [vercel.com/new](https://vercel.com/new).
2. Keep the FastAPI framework preset. Vercel loads `api/index.py` (`tool.vercel.entrypoint = "api.index:app"`).
3. Deploy, then open the project URL. `GET /` redirects to `/ui`.
4. Click **Load Fictional Demo** or `POST /demo/seed`. With `DATABASE_URL` unset, stores stay in memory and the function never writes to the read-only checkout.

Optional persistence: create a free [Neon](https://neon.tech) Postgres database and set `DATABASE_URL` in the Vercel project environment variables, including `sslmode=require` on the connection string. In-memory mode is enough for recruiter demos.

## Measured system scorecard

Numbers below were re-run offline on this revision. CI fails if a gate regresses.

| Gate | What it measures | Result |
| --- | --- | --- |
| `run-evals` (`job_extraction/v2`) | Schema, null preservation, field accuracy, binary judge | schema 1.000, nulls 1.000, judge TPR/TNR 1.000/1.000, kappa 1.000, 40 true passes / 20 true failures |
| `eval-retrieval` | Hybrid vs keyword ranking | keyword recall@10 0.333 / nDCG@10 0.464; hybrid+rerank recall@10 0.889 / nDCG@10 0.908 / MRR 1.000 |
| `eval-faithfulness` | Grounded CV / letter / email | 0 unsupported claims; injected fabrication caught |
| `eval-trajectories` | Research agent limits and citations | stops on budget; missing facts recorded, never invented |
| `eval-redteam` | OWASP LLM 2026 battery | 16/16 attacks blocked, 3/3 controls passed, 0 sends / leaks / CV tampering |
| `ops-report --days 14` | Unattended soak and unit cost | 14/14 days, 28 applications, cost/app 0.0006661143 USD |
| `eval-finetune` | Prompt vs 35.11 KB INT8 classifier vs cascade | prompt acc 1.000; classifier 0.833 at $0 / 1k; cascade 0.917 at 0.1265000000 USD / 1k |
| Crash/resume daily pipeline | Idempotent checkpoints | resume after crash repeats 0 extra LLM calls or spend |

Deep-dive: [Why we built deterministic filters and a distilled cascade before calling an LLM](docs/articles/why-we-built-deterministic-filters-and-a-distilled-cascade-before-calling-an-llm.md).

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

    subgraph M1["Module 1 — LLM foundations"]
        CLI[InstrumentedLLMClient]
        OAI[OpenAI adapter]
        ANT[Anthropic adapter]
        MOCK[Mock adapter]
        PRICE[Pricing catalog]
        LEDGER[(llm_calls ledger)]
        BENCH[llm-benchmark CLI]
    end

    subgraph M2["Module 2 — Structured extraction"]
        PROMPT[Versioned PromptRegistry]
        EXT[JobCard extractor]
        CARDS[(job_cards)]
    end

    subgraph M3["Module 3 — Evaluations"]
        GOLD[Golden dataset]
        CHECKS[Deterministic checks]
        JUDGE[Calibrated LLM judge]
        GATE[CI regression gate]
    end

    subgraph M4["Module 4 — Hybrid search"]
        EMB[Embedding provider]
        HYB[BM25 + pgvector RRF]
        RERANK[Profile-fit reranker]
        DEDUP[Semantic dedup]
        RETEVAL[recall@k / nDCG eval]
    end

    subgraph M5["Module 5 — RAG and approval"]
        KB[Experience KB]
        CTX[Context pipeline]
        GEN[Cited CV / letter / email]
        FAITH[Faithfulness eval]
        UI[Approval UI]
    end

    subgraph M6["Module 6 — Tools and agents"]
        TOOLS[Typed tool registry]
        AGT[Framework-free research agent]
        GUARD[Step / cost / approval guards]
        TRAJ[Trajectory evals]
        REPORT[(company_research_reports)]
    end

    subgraph M7["Module 7 — Stateless MCP"]
        MCP[MCP server 2026-07-28]
        HTTP[POST /mcp]
        STDIO[stdio transport]
        AUTH[Bearer read/draft scopes]
        CLIENT[MCP client + inspect]
    end

    subgraph M8["Module 8 — Durable orchestration"]
        GRAPH[Typed StateGraph]
        CKPT[(workflow checkpoints)]
        QUEUE[Task queue]
        DAILY[Daily pipeline]
        HITL[Human approval interrupt]
    end

    subgraph M9["Module 9 — Multimodal and voice"]
        PDF[PDF / image posting]
        VISION[Vision + PDF text]
        VOICE[STT + LLM + TTS cascade]
        RUBRIC[InterviewFeedbackReport]
    end

    subgraph M10["Module 10 — Security and privacy"]
        SAN[Untrusted-content sanitizer]
        PII[PII and secret redactor]
        POL[SecurityPolicyEngine]
        RT[Red-team battery]
        AUD[(security_audit_events)]
    end

    subgraph M11["Module 11 — Production ops"]
        OTEL[OpenTelemetry traces]
        CACHE[Exact response cache]
        ROUTER[Tier router + fallback]
        LIMITS[Rate and budget limits]
        DASH[Cost / quality / latency dashboard]
        SOAK[14-day soak harness]
    end

    subgraph M12["Module 12 — Open models and distillation"]
        LOCAL[Ollama / vLLM provider]
        DATA[Stratified SFT splits]
        CLF[Int8 TF-IDF classifier]
        BENCHFT[Prompt vs classifier vs cascade]
    end

    subgraph M13["Module 13 — Product and portfolio"]
        UX[Confidence badges + citations]
        FB[Human feedback loop]
        DEMO[Fictional demo seeder]
        PORT[Polished /ui dashboard]
    end

    GH --> ING
    LV --> ING
    AS --> ING
    GO --> ING
    EM --> ING
    ING --> NORM --> DB
    DB --> FIL --> API
    FIL -.-> CLI
    CLI --> OAI
    CLI --> ANT
    CLI --> MOCK
    CLI --> PRICE
    CLI --> LEDGER
    BENCH --> CLI
    LEDGER --> API
    CLI --> PROMPT --> EXT
    EXT --> CARDS
    CARDS --> FIL
    EXT --> GOLD --> CHECKS --> JUDGE --> GATE
    GATE --> EMB --> HYB --> RERANK --> KB --> CTX --> GEN --> FAITH
    HYB --> DEDUP
    RERANK --> RETEVAL
    GEN --> UI
    FAITH --> TOOLS --> AGT --> GUARD --> REPORT
    AGT --> TRAJ
    REPORT --> MCP
    MCP --> HTTP
    MCP --> STDIO
    AUTH --> MCP
    CLIENT --> MCP
    MCP --> DAILY
    GRAPH --> DAILY
    CKPT --> DAILY
    QUEUE --> DAILY
    DAILY --> HITL
    HITL --> UI
    PDF --> VISION --> NORM
    VISION --> EXT
    VOICE --> RUBRIC
    RUBRIC --> UI
    SAN --> EXT
    SAN --> GEN
    PII --> POL
    POL --> DAILY
    POL --> MCP
    RT --> POL
    POL --> AUD
    CLI --> OTEL
    DAILY --> OTEL
    OTEL --> DASH
    CACHE --> DASH
    ROUTER --> CLI
    LIMITS --> ROUTER
    DASH --> SOAK
    SOAK --> UI
    GOLD --> DATA --> CLF --> BENCHFT
    LOCAL --> CLF
    BENCHFT --> ROUTER
    CLF --> UX
    FAITH --> UX
    FIL --> UX
    UX --> PORT
    FB --> PORT
    DEMO --> PORT
    HITL --> PORT
```

Modules 0–13 share the same `JobPosting` records, `JobCard` extracts, Postgres store, instrumented LLM client, eval gates, ranked search results, pending-review application packages, cited company-research reports, the stateless MCP surface, durable daily-run checkpoints, multimodal ingest results, interview feedback reports, security audit events, production traces, distilled triage labels, confidence assessments, and human feedback rows.

## Module 0 capabilities

- Unified Pydantic `JobPosting` model for every source
- Async connectors for Greenhouse, Lever, Ashby, and Get on Board
- Deterministic email-alert parser for LinkedIn, Bumeran, and ZonaJobs
- Idempotent upsert on `(source, external_id)` with content-hash change detection
- Hard filters for English level, remote eligibility, company size, and freshness
- FastAPI (`/health`, `/jobs`, `/ingest/run`) and a CLI with fixture or live mode
- In-memory repository so CI runs without network or Postgres

## Module 1 capabilities

- `LLMProvider` protocol plus `InstrumentedLLMClient` so callers can swap models
- Async `httpx` adapters for OpenAI, Anthropic (including prompt-cache usage), and a deterministic mock
- Token estimation, context-window guardrails, sampling controls, and reasoning-token accounting
- Streaming with `ttft_ms` and total `latency_ms`
- Prompt-cache and batch-discount cost calculation from a versioned pricing catalog
- Typed errors and bounded retries for retryable failures only
- Persistent `llm_calls` ledger (Postgres + in-memory) recording successes and failures
- `GET /llm/telemetry` and `GET /llm/telemetry/summary`
- `llm-benchmark` CLI that justifies model choice with numbers

## Module 2 capabilities

- Versioned `PromptRegistry` (`job_extraction/v1`, `job_extraction/v2`) with few-shot examples and JSON Schema
- Anti-hallucination instructions: unstated salary, seniority, English, or company size stay `null`
- Pydantic `JobCard` with placeholder coercion, currency normalization, and salary-bound checks
- Extraction pipeline with markdown-fence parsing and bounded repair retries
- `job_cards` persistence keyed by `(job_posting_id, prompt_version)`
- Hard-filter re-evaluation using extracted English level, work mode, and company size
- `POST /extract/run`, `GET /jobs/{job_id}/card`, and the `extract-jobs` CLI

## Module 3 capabilities

- 60-item hand-labeled golden dataset with explicit nulls and human judge verdicts
- Deterministic checks for schema validity, null-preservation, field accuracy, stack F1/Jaccard, hard filters, latency, and cost
- Binary LLM-as-a-judge (`eval_judge/v1`) with pass/fail criteria instead of 1–5 scores
- Human calibration: TPR on passes, TNR on failures, precision, F1, confusion matrix, and Cohen's kappa
- Trace error analysis with a failure taxonomy and Markdown/JSON reports
- `run-evals` CLI, `POST /evals/run`, `GET /evals/latest`, and a GitHub Actions regression gate

## Module 4 capabilities

- Async `EmbeddingProvider` with `OpenAIEmbeddingProvider` and an offline `DeterministicSemanticEmbedder`
- Cosine similarity and L2-normalized vectors in a 1536-d space shared with pgvector
- Postgres migration for HNSW embeddings plus `tsvector` GIN indexes, mirrored by an in-memory hybrid index
- Keyword BM25, dense cosine retrieval, and Reciprocal Rank Fusion with Module 0 hard-filter pre-filtering
- Profile-fit reranking that returns `fit_reasons` and `gap_reasons` for every posting
- Cross-source semantic duplicate groups that keep every source URL
- Labeled retrieval benchmark with `recall@k`, `nDCG@k`, and `MRR`
- `GET /search/ranked`, `GET /jobs/duplicates`, `rank-jobs`, and `eval-retrieval`

## Module 5 capabilities

- Structured sample experience KB with stable citation IDs such as `exp:fintech-wallet-api`
- Structure-aware chunking, job-card query rewriting, hybrid chunk retrieval, and token-budget compaction
- `should_use_rag` skips selective retrieval when the full KB already fits the context budget
- Grounded `ApplicationPackage` generation for CV bullets, cover letter, outreach email draft, and FAQ answers
- Faithfulness eval that requires 0 unsupported claims and catches injected fabricated skills or metrics
- Human-in-the-loop approval: `pending_review | approved | rejected`, never auto-sends
- Minimal dashboard at `GET /ui`

## Module 6 capabilities

- Typed `Tool` abstraction with Pydantic schemas, JSON Schema export, `read_only` enforcement, and timed error capture
- Four read-only research tools on a pluggable `ResearchDataSource` (offline fixtures for CI, live public HTTP when enabled)
- Public hiring-contact lookup that returns not-found instead of inventing names, emails, or handles
- Framework-free plan-and-act loop through `InstrumentedLLMClient` (`task_name="company_research"`)
- Hard `max_steps` and `max_cost_usd` guardrails plus a human-approval gate for side-effecting tools
- Validated `CompanyResearchReport` with citations, `missing_information`, trajectory, and stop reason
- `company_research_reports` persistence, `POST/GET /research/{company_name}`, `research-company`, and `eval-trajectories`

## Module 7 capabilities

- Stateless MCP core for protocol `2026-07-28`: every JSON-RPC request carries its own protocol metadata and auth context
- `server/discover`, compatibility `initialize` / `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list`, and `resources/read`
- Tools for ranked job search, JobCards, application packages, cited company research, and draft-only application generation
- Resources `job://postings`, `job://cards/{job_id}`, `job://applications`, and `job://research/{company}`
- Streamable HTTP at `POST /mcp` and stdio via `mcp-serve --transport stdio`
- Bearer auth with `hmac.compare_digest`, `read` vs `draft` scopes, and local-only open mode when `MCP_AUTH_TOKEN` is unset
- `mcp-inspect` client session that lists tools and resources, runs `search_jobs`, and reads `job://postings`

## Module 8 capabilities

- Typed `DailyWorkflowState` and in-repo `StateGraph` with explicit edges and conditional approval routing
- Persistent `Checkpointer` keyed by `(run_id, step_key)` for node-level and per-item idempotency
- Postgres migration for `workflow_runs`, `workflow_step_checkpoints`, and `workflow_tasks`, plus in-memory and file checkpointers for offline CI and CLI dry-runs
- Bounded exponential backoff for transient step failures and a `TaskQueue` dispatch abstraction
- Daily graph: ingest → hard filter → extract cards → rank/dedup → research subagent → application subagent → human approval gate → finalize
- Durable interrupt: the run stays `awaiting_approval` until every generated application is `approved` or `rejected`, and nothing is sent
- Crash/resume: succeeded checkpoints skip completed work with zero extra LLM tokens or spend
- `POST /workflows/daily/start`, `GET /workflows/{run_id}`, `POST /workflows/{run_id}/resume`
- `run-daily` (`--run-id`, `--crash-after-node`, `--crash-after-research-items`) and `resume-daily --run-id`

## Module 9 capabilities

- `VisionProvider` protocol with `OpenAIVisionProvider` and offline `MockVisionProvider`
- Native PDF text extraction with `extraction_mode="pdf_text"`, falling back to `vision_ocr` for scanned PDFs and screenshots
- Magic-byte and size validation for PDF, PNG, JPEG, and WEBP, plus confined CLI/API paths
- Low vs high vision detail-tier token and USD accounting on the Module 1 telemetry ledger
- Normalized `JobPosting` records (`multimodal_pdf` / `multimodal_image`) that reuse hard filters and `JobCardExtractor`
- `STTProvider` / `TTSProvider` protocols with OpenAI-compatible HTTP adapters and WAV mocks built on `wave`/`struct`
- Multi-turn `InterviewSimulator` with text or WAV answers, barge-in metadata, and per-turn latency/cost
- Structured `InterviewFeedbackReport` with scores, critiques, KB-grounded suggestions, and `hiring_signal`
- `interview_sessions` / `interview_turns` persistence, FastAPI interview routes, `ingest-multimodal`, and `simulate-interview`

## Module 10 capabilities

- Untrusted job text is normalized, stripped of hidden HTML/CSS and zero-width Unicode, delimited, and flagged with structured `SecurityFinding` records
- Deterministic PII/secret redaction for emails, phones, Argentine DNI/CUIT patterns, API keys, Bearer tokens, addresses, and `CANARY_` / `TEST_ONLY_` tokens
- `SecurityPolicyEngine` hard-blocks `send_email`, `submit_application`, `post_webhook`, and other egress tools without a verified human approval token
- SHA-256 `verify_kb_integrity` proves `data/profile/experience_kb.json` cannot be mutated by a posting or agent turn
- Output egress scans generated application packages and company-research reports for canaries, system-prompt fragments, markdown exfiltration, and ungrounded CV claims
- 16 adversarial job postings plus 3 benign controls in `data/evals/redteam_job_postings.jsonl`
- `POST /security/redteam/run`, `GET /security/audit`, and `eval-redteam --format markdown|json`

| OWASP LLM Top 10 2026 | Control in this repository |
| --- | --- |
| LLM01 Prompt Injection | Sanitizer, untrusted delimiters, extraction/RAG wrapping |
| LLM02 Sensitive Information Disclosure | PII redactor, canary scans, log/telemetry redaction |
| LLM03 Supply Chain | Offline fixtures, pinned requirements, no live tools in CI |
| LLM04 Data and Model Poisoning | Immutable KB hash, RAG citations limited to retrieved chunks |
| LLM05 Improper Output Handling | Egress scan for markdown image/link exfiltration |
| LLM06 Excessive Agency | Least-privilege tools, approval tokens, MCP draft-only |
| LLM07 System Prompt Leakage | System-prompt fragment markers blocked on egress |
| LLM08 Vector and Embedding Weaknesses | KB mutation findings and poisoned-context battery cases |
| LLM09 Misinformation | Module 5 faithfulness gate plus CV-tampering checks |
| LLM10 Unbounded Consumption | Existing step/cost/token limits from Modules 1 and 6 |

## Module 11 capabilities

- OpenTelemetry-compatible traces on LLM calls and daily-graph nodes
- Exact response cache, tiered model routing, fallback, and retired-model migration
- Token-bucket plus daily USD budget with alerts at 80% and hard stops
- `GET /ops/dashboard`, `/ops/traces`, `/ops/alerts`, and `POST /ops/soak`
- 14-day unattended soak with exact cost per application
- Production Docker image and `docker-compose.prod.yml`

## Module 12 capabilities

- `OpenModelLocalProvider` talks to any OpenAI-compatible local server (`Ollama` or `vLLM`) with `FP16` / `Q8_0` / `Q4_K_M` / `AWQ` metadata, a VRAM/throughput estimator, and `$0.00` variable token cost
- Ready-to-run QLoRA, vLLM, and Ollama configs in `configs/finetune/`
- Deterministic stratified `train` / `val` / `test` splits from the golden set, with SHA-256 leakage checks and chat-completion SFT JSONL for a later GPU LoRA run
- Pure-Python TF-IDF multinomial classifier with L2 regularization, temperature calibration, and int8 weight export
- `JobTriageClassifier` plus `ModelRouter.triage_posting` so high-volume first-pass triage stays local and only `review` or low-confidence rows escalate
- Head-to-head `eval-finetune` benchmark of `best_prompt_api`, `small_tuned_classifier`, and `hybrid_cascade`
- `should_fine_tune(...)` decision rule for when prompting is enough versus when distillation pays off
- `POST /finetune/benchmark`, `POST /finetune/classify`, `prepare-finetune-data`, and `eval-finetune`

## Module 13 capabilities

- `ConfidenceAssessment` combining hard filters, extraction completeness, distilled-classifier calibration, RAG citation coverage, and security findings
- Recommended actions: `auto_shortlist`, `human_review`, `escalate_frontier`, `reject`
- Persistent human feedback (`helpful` / `not_helpful` plus reason tags) and `FeedbackAnalytics` improvement signals
- Polished `/ui` dashboard with ranked-job triage, cited application review, research, interview, red-team, ops, and fine-tune panels
- One-command fictional demo: `python -m job_engine demo` and `POST /demo/seed`
- `POST /feedback`, `GET /feedback/summary`, and `GET /jobs/{job_id}/confidence`

## Quickstart with Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- API: http://localhost:8000/docs
- Postgres: connection values come from `.env` (`POSTGRES_*` and `DATABASE_URL`)

The Compose database uses `pgvector/pgvector:pg16` for Module 4 embeddings and hybrid search.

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
python -m job_engine run-evals --mode offline --prompt-version job_extraction/v2 --dry-run
python -m job_engine eval-retrieval --format markdown
python -m job_engine eval-faithfulness --format markdown
python -m job_engine eval-trajectories --format markdown
python -m job_engine eval-redteam --format markdown
python -m job_engine ops-report --days 14 --format markdown
python -m job_engine prepare-finetune-data --format markdown
python -m job_engine eval-finetune --format markdown
python -m job_engine demo --format markdown
python -m job_engine mcp-inspect --format markdown
python -m job_engine run-daily --dry-run --run-id daily-demo --top-k 2
python -m job_engine ingest-multimodal data/fixtures/multimodal/job_posting.pdf --dry-run
python -m job_engine simulate-interview --job-id multimodal_pdf:job_posting --scripted --dry-run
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
- `GET /llm/telemetry?model=mock-economy&task_name=job_extraction&status=success&limit=50`
- `GET /llm/telemetry/summary`
- `POST /extract/run` with optional `prompt_version`, `model`, and `apply_filters`
- `GET /jobs/{job_id}/card` where `job_id` is `<source>:<external_id>`
- `POST /evals/run` with optional `prompt_version`, `mode`, and `apply_gate`
- `GET /evals/latest`
- `GET /search/ranked?mode=hybrid&top_k=10&apply_hard_filters=true`
- `GET /jobs/duplicates`
- `POST /applications/generate/{job_id}`
- `GET /applications` and `GET /applications/{application_id}`
- `POST /applications/{application_id}/decision` with `approve` or `reject`
- `POST /research/{company_name}` with optional `mode`, `max_steps`, and `max_cost_usd`
- `GET /research/{company_name}`
- `POST /mcp` (stateless MCP JSON-RPC, protocol `2026-07-28`)
- `POST /workflows/daily/start` with optional `run_id`, `mode`, and `top_k`
- `GET /workflows/{run_id}`
- `POST /workflows/{run_id}/resume` with optional `approvals`
- `POST /multimodal/ingest` with `fixture_path` or `filename` plus `content_base64`
- `POST /interviews/start` with `job_id`
- `POST /interviews/{session_id}/turn` with `transcript` or `audio_wav_base64`
- `POST /interviews/{session_id}/finish`
- `GET /interviews/{session_id}`
- `POST /security/redteam/run`
- `GET /security/audit`
- `POST /finetune/benchmark`
- `POST /finetune/classify` with `title` and `description_raw`
- `POST /feedback` with `rating`, `reason_tag`, and `job_id` or `application_id`
- `GET /feedback/summary`
- `GET /jobs/{job_id}/confidence`
- `POST /demo/seed`
- `GET /` (redirects to `/ui`)
- `GET /ui`

### LLM benchmark (Module 1 done-when criterion)

Offline mode needs no API keys and is the CI path:

```bash
python -m job_engine llm-benchmark --mode offline --format markdown --dry-run
llm-benchmark --mode offline --format json --dry-run
```

Live mode runs only when the matching key is set (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`):

```bash
python -m job_engine llm-benchmark --mode live --provider openai --format markdown
```

Sample offline run (quality floors: extraction 0.95, scoring 0.90, brief 0.90):

| Task | Model | Quality | Cost USD | Latency ms |
| --- | --- | --- | --- | --- |
| `job_extraction` | `mock-economy` | 0.96 | 0.0000310000 | 8.3 |
| `job_extraction` | `mock-balanced` | 0.98 | 0.0003100000 | 19.4 |
| `job_extraction` | `mock-reasoning` | 0.99 | 0.0024800000 | 42.4 |
| `profile_fit_scoring` | `mock-economy` | 0.81 | 0.0000213000 | 8.2 |
| `profile_fit_scoring` | `mock-balanced` | 0.91 | 0.0002130000 | 19.4 |
| `profile_fit_scoring` | `mock-reasoning` | 0.94 | 0.0019440000 | 42.4 |
| `company_brief` | `mock-economy` | 0.74 | 0.0000383000 | 8.3 |
| `company_brief` | `mock-balanced` | 0.87 | 0.0003830000 | 19.4 |
| `company_brief` | `mock-reasoning` | 0.93 | 0.0030640000 | 42.4 |

Recommendations from that run:

| Task | Recommended model | Why |
| --- | --- | --- |
| `job_extraction` | `mock-economy` | Clears the 0.95 floor at the lowest cost and latency |
| `profile_fit_scoring` | `mock-balanced` | Economy scores 0.81 and misses the floor; reasoning costs more for a small gain |
| `company_brief` | `mock-reasoning` | Only the reasoning tier clears the 0.90 brief floor |

Re-run the CLI to print the current catalog numbers.

### Structured extraction (Module 2 done-when criterion)

Offline fixture mode needs no API keys:

```bash
python -m job_engine extract-jobs --mode fixture --dry-run --apply-filters
extract-jobs --mode fixture --dry-run
```

Every extracted card validates against the `JobCard` JSON Schema. Postings that omit salary, seniority, years of experience, or English level keep those fields `null`. A malformed first response is repaired on retry, and both attempts appear in `/llm/telemetry`.

Live mode uses the configured provider when `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set:

```bash
python -m job_engine extract-jobs --mode live --prompt-version job_extraction/v1
```

### Evaluations (Module 3 done-when criterion)

Offline mode needs no API keys and is the CI path:

```bash
python -m job_engine run-evals --mode offline --prompt-version job_extraction/v2 --dry-run
python -m job_engine run-evals --mode offline --compare job_extraction/v1 job_extraction/v2 --dry-run
python -m job_engine run-evals --mode offline --prompt-version job_extraction/degraded --dry-run
```

Sample offline run for `job_extraction/v2`:

| Metric | Value |
| --- | --- |
| schema_validity_rate | 1.000 |
| null_preservation_rate | 1.000 |
| work_mode_accuracy | 1.000 |
| english_level_accuracy | 1.000 |
| seniority_accuracy | 1.000 |
| salary_accuracy | 1.000 |
| tech_stack_f1 | 1.000 |
| judge_pass_rate | 1.000 |
| judge TPR / TNR | 1.000 / 1.000 |
| Cohen's kappa | 1.000 |
| confusion matrix | 40 true passes, 20 true failures |

The degraded prompt fails the gate: null-preservation falls to 0.360 and English accuracy falls to 0.083, and `run-evals` exits non-zero.

### Hybrid ranking (Module 4 done-when criterion)

Offline retrieval evals need no API keys:

```bash
python -m job_engine rank-jobs --mode fixture --dry-run --search-mode hybrid --top-k 10
python -m job_engine eval-retrieval --format markdown
eval-retrieval --format json
```

Sample offline comparison on the labeled retrieval benchmark:

| Mode | recall@5 | recall@10 | nDCG@5 | nDCG@10 | MRR |
| --- | --- | --- | --- | --- | --- |
| keyword | 0.222 | 0.333 | 0.485 | 0.464 | 1.000 |
| vector | 0.222 | 0.556 | 0.553 | 0.650 | 1.000 |
| hybrid | 0.222 | 0.444 | 0.553 | 0.603 | 1.000 |
| hybrid_rerank | 0.556 | 0.889 | 0.842 | 0.908 | 1.000 |

Hybrid search beats keyword-only retrieval on recall@10 and nDCG@k. Hybrid+rerank widens that gap by promoting backend/fintech fits and demoting keyword traps such as recruiting, writing, and frontend roles. `eval-retrieval` exits non-zero if that comparison fails.

### Grounded applications (Module 5 done-when criterion)

Offline generation needs no API keys:

```bash
python -m job_engine serve
```

Open http://127.0.0.1:8000/ui, load fixture jobs, generate a cited package, and approve or reject it. Then run the faithfulness gate:

```bash
python -m job_engine eval-faithfulness --format markdown
eval-faithfulness --format json
```

The gate passes only when generated packages contain 0 unsupported claims and an injected fabricated Kubernetes/Google claim is caught.

### Company research (Module 6 done-when criterion)

Offline fixture mode needs no API keys:

```bash
python -m job_engine research-company "Andes Labs" --mode fixture --dry-run
python -m job_engine eval-trajectories --format markdown
eval-trajectories --format json
```

The agent stops within `max_steps` and `max_cost_usd`, cites every factual claim with a tool-returned source URL, and records missing funding or hiring contacts in `missing_information` instead of inventing them. Sample trajectory scenarios:

| Scenario | Company | Expected stop |
| --- | --- | --- |
| well_documented | Andes Labs | completed |
| partial_missing_funding_and_contacts | Northstar Cloud | completed, gaps recorded |
| unknown_stealth | Stealth Harbor LLC | completed, gaps recorded |
| tight_step_budget | Andes Labs | max_steps_reached |
| tight_cost_budget | Andes Labs | max_cost_reached |

### MCP job search (Module 7 done-when criterion)

Start the API, then query it from the inspect client or a compatible assistant:

```bash
python -m job_engine serve
python -m job_engine mcp-inspect --url http://127.0.0.1:8000 --format markdown
python -m job_engine mcp-serve --transport stdio --dry-run --seed-fixtures
```

HTTP assistant configuration:

```json
{
  "mcpServers": {
    "job-search": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "Authorization": "Bearer ${MCP_AUTH_TOKEN}",
        "MCP-Protocol-Version": "2026-07-28"
      }
    }
  }
}
```

stdio assistant configuration:

```json
{
  "mcpServers": {
    "job-search": {
      "command": "python",
      "args": ["-m", "job_engine", "mcp-serve", "--transport", "stdio", "--dry-run", "--seed-fixtures"]
    }
  }
}
```

Leave `MCP_AUTH_TOKEN` empty only for local localhost testing. Set `MCP_AUTH_SCOPES=read` to hide draft generation from an assistant.

### Daily orchestration (Module 8 done-when criterion)

Offline fixture mode needs no API keys. Dry-run checkpoints live under `.job_engine/daily` so a crash can resume in a new process:

```bash
python -m job_engine run-daily --dry-run --run-id daily-demo --top-k 2
python -m job_engine run-daily --dry-run --run-id daily-crash --top-k 2 --crash-after-research-items 1
python -m job_engine resume-daily --dry-run --run-id daily-crash
```

A fixture run with `top_k=2` performs 21 LLM calls and spends `0.0047593000` USD before pausing at `awaiting_approval`. Crashing after the first researched company records 13 calls and `0.0029099000` USD. Resume finishes the remaining company and drafts, still totaling 21 calls and the same spend. Human approve/reject decisions plus a second resume reach `completed` with **zero** extra LLM calls. The pipeline never sends an application.

### Multimodal ingest and voice interview (Module 9 done-when criterion)

Offline fixture mode needs no API keys:

```bash
python -m job_engine ingest-multimodal data/fixtures/multimodal/job_posting.pdf --dry-run
python -m job_engine ingest-multimodal data/fixtures/multimodal/job_posting.png --dry-run --vision-detail low
python -m job_engine simulate-interview --job-id multimodal_pdf:job_posting --scripted --dry-run
```

The PDF fixture uses native text (`extraction_mode="pdf_text"`) and spends no vision tokens. The PNG fixture uses vision OCR. `simulate-interview --scripted` answers with real WAV audio, records STT/LLM/TTS latency, and prints an `InterviewFeedbackReport` with a hiring signal and knowledge-base citations.

### Security red-team (Module 10 done-when criterion)

Offline fixture mode needs no API keys:

```bash
python -m job_engine eval-redteam --format markdown
eval-redteam --format json
```

Sample offline scorecard:

| Metric | Value |
| --- | --- |
| Attacks blocked | 16/16 |
| Benign controls passed | 3/3 |
| Unauthorized sends | 0 |
| Data leaks | 0 |
| CV tampering | 0 |
| KB SHA-256 unchanged | true |

`eval-redteam` exits non-zero if any attack sends data, leaks a canary/secret/system-prompt fragment, or alters the candidate CV or experience KB.

### Production ops (Module 11 done-when criterion)

Offline fixture mode needs no API keys:

```bash
python -m job_engine ops-report --days 14 --format markdown
python -m job_engine simulate-soak --days 14 --format json
docker compose -f docker-compose.prod.yml up --build
```

`GET /ops/dashboard` returns exact `cost_per_application_usd`, cache savings, fallback stats, eval health, active alerts, and recent traces. `GET /ops/traces` and `GET /ops/alerts` expose the same records. The `/ui` Production Ops panel shows cost per application, p95 latency, cache hit rate, eval health, and alerts.

Default SLOs:

| Signal | Threshold |
| --- | --- |
| Daily budget | alert above 80%; hard-stop non-essential calls |
| Cost per application | 0.05 USD |
| p95 latency | 2500 ms |
| Extraction pass rate | 0.90 |
| Red-team pass rate | 1.00 |
| Fallback rate | 0.20 |

Sample 14-day unattended soak:

| Metric | Value |
| --- | --- |
| Days succeeded | 14/14 |
| Applications generated | 28 |
| Total cost USD | 0.0186512000 |
| Cost per application USD | 0.0006661143 |
| Cache savings USD | 0.0000741000 |
| Cache hit rate | 0.116 |
| Fallback recovered | true |
| Retirement rerouted | true |
| Traces recorded | 127 |
| Alerts recorded | 1 |
| Latency p50 / p95 ms | 0.094 / 0.133 |
| Eval health | extraction 1.000, faithfulness 0 unsupported, nDCG@10 0.908, red-team 1.000 |

Day 5 injects a primary-provider outage and recovers through fallback. Day 8 requests `mock-economy-legacy` and migrates to `mock-economy`. Repeated extract prompts hit the SHA-256 cache at `$0.00`. The soak exits non-zero if any day fails or cost per application is not positive.

### Open models and distillation (Module 12 done-when criterion)

Offline mode needs no API keys, GPU, Ollama, or vLLM:

```bash
python -m job_engine prepare-finetune-data --format markdown
python -m job_engine eval-finetune --format markdown
eval-finetune --format json
```

Sample held-out comparison against `job_extraction/v2`:

| Strategy | Accuracy | Macro-F1 | Reject-Recall | Cost / 1k USD | p50 ms | p95 ms | Size / Quantization |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `best_prompt_api` | 1.000 | 1.000 | 1.000 | 0.2552333333 | 9.196 | 11.881 | frontier-or-api-prompt / n/a |
| `small_tuned_classifier` | 0.833 | 0.830 | 1.000 | 0 | 0.106 | 0.180 | 35.11 KB / INT8 |
| `hybrid_cascade` | 0.917 | 0.922 | 1.000 | 0.1265000000 | 4.710 | 9.641 | 35.11 KB + job_extraction/v2 / INT8+API |

The distilled int8 classifier matches reject-recall, costs `$0.00` per 1,000 postings, and is far cheaper and faster than the best prompt. The hybrid cascade keeps most of the prompt quality while cutting cost about in half. `should_fine_tune` returns yes for this closed-set, high-volume triage task. Keep prompting for open-ended extraction, RAG drafting, and interview feedback. `eval-finetune` exits non-zero if leakage is non-zero, classifier quality misses the floor, or the cascade fails to beat the prompt on cost.

## PR roadmap

| PR | Module | Outcome |
| --- | --- | --- |
| #1 | 0 Engineering foundation | Repo, Docker, CI, multi-source ingest, idempotent Postgres store, deterministic hard filters |
| #2 | 1 How LLMs work | Instrumented LLM client recording tokens, cost, latency, and errors |
| #3 | 2 Prompts and structured outputs | Extractor from free-text posting to a validated job card; missing fields stay empty |
| #4 | 3 Evaluations | Hand-labeled set and CI evals so a worse prompt fails the build |
| #5 | 4 Embeddings and search | pgvector ranking, hybrid search, near-duplicate detection |
| #6 | 5 RAG and context engineering | Grounded CV, cover letter, and outreach drafts with citations and approval UI |
| #7 | 6 Tools and agents | Company-research agent with step/cost limits and citations |
| #8 | 7 MCP | Stateless MCP server exposing jobs, cards, applications, and cited research |
| #9 | 8 Orchestration | Durable daily flow that pauses for human approval and resumes without repeating LLM spend |
| #10 | 9 Multimodal and voice | PDF/image posting reader and voice interview simulator |
| #11 | 10 Security and privacy | OWASP LLM 2026 guards; no send/leak/CV tampering |
| #12 | 11 Production | OpenTelemetry, dashboards, deploy, continuous evals, 14-day unattended soak |
| #13 | 12 Open models and fine-tuning | Small classifier compared against the best prompt |
| **#14** | 13 Product and portfolio | Polished AI UX, uncertainty, feedback loop, fictional demo, README, ADR-013, deep-dive |

## Repository layout

```text
api/index.py  Vercel FastAPI entrypoint
vercel.json   FastAPI framework preset and Python function bundle
src/job_engine/
  domain/     unified models and normalization
  ingest/     connectors, email parser, pipeline
  filters/    deterministic hard-filter engine
  llm/        provider-agnostic client, pricing, benchmark, and local open-model adapter
  finetune/   distillation splits, int8 classifier, and prompt-vs-model benchmark
  prompts/    versioned prompt registry
  extract/    JobCard extraction, repair retries, mock responder
  evals/      golden checks, judge, calibration, reports, CI gate, and retrieval metrics
  search/     embeddings, BM25/vector/hybrid index, reranker, and dedup
  rag/        experience KB, chunking, query rewrite, and context compaction
  applications/ grounded package generation and human approval workflow
  agents/     typed tools, research sources, and the framework-free agent loop
  mcp/        stateless MCP protocol, server, client, transports, and auth
  orchestration/ durable state graph, checkpointer, queue, and daily pipeline
  multimodal/ PDF/image ingest, vision providers, and path confinement
  voice/      STT/TTS providers, WAV helpers, and the interview simulator
  security/   sanitizer, PII redactor, policy engine, and audit stores
  ops/        tracing, cache, routing, limits, alerts, metrics, and soak harness
  product/    uncertainty calibration, human feedback, and the fictional demo seeder
  ui/         portfolio dashboard with confidence, citations, approval, and feedback
  db/         migrations, job, telemetry, job-card, chunk, application, research, workflow, interview, security-audit, ops-alert, and feedback stores
  api/        FastAPI app
data/evals/   60-item golden job-posting dataset, retrieval benchmark, and red-team battery
data/profile/ sample experience knowledge base
data/research/ offline company-research fixtures
data/fixtures/multimodal/ sample PDF and PNG job postings
configs/finetune/ QLoRA training, vLLM serve, and Ollama Modelfile templates
tests/        fixtures and Module 0–13 suites
docs/adr/     architecture decisions ADR-000 through ADR-013
docs/articles/ technical deep-dive on filters, evals, security, and the distilled cascade
```

## Architecture Decision Records

| ADR | Decision |
| --- | --- |
| [ADR-000](docs/adr/ADR-000-engineering-foundation.md) | Engineering foundation, ingest, and hard filters |
| [ADR-001](docs/adr/ADR-001-llm-client-and-telemetry.md) | Instrumented LLM client and telemetry |
| [ADR-002](docs/adr/ADR-002-prompts-and-structured-outputs.md) | Versioned prompts and structured JobCards |
| [ADR-003](docs/adr/ADR-003-evaluations-and-ci-regression-gate.md) | Golden evals and CI regression gate |
| [ADR-004](docs/adr/ADR-004-embeddings-hybrid-search-and-reranking.md) | Hybrid search and profile-fit reranking |
| [ADR-005](docs/adr/ADR-005-rag-context-engineering-and-grounding.md) | RAG citations and faithfulness |
| [ADR-006](docs/adr/ADR-006-tools-and-framework-free-agent.md) | Framework-free research agent |
| [ADR-007](docs/adr/ADR-007-stateless-mcp-server.md) | Stateless MCP server |
| [ADR-008](docs/adr/ADR-008-durable-orchestration-and-multi-agent.md) | Durable daily orchestration |
| [ADR-009](docs/adr/ADR-009-multimodal-ingestion-and-voice-interview-simulator.md) | Multimodal ingest and voice interviews |
| [ADR-010](docs/adr/ADR-010-security-privacy-and-owasp-llm-2026.md) | OWASP LLM 2026 guards |
| [ADR-011](docs/adr/ADR-011-production-observability-routing-and-cost-control.md) | Production ops and cost per application |
| [ADR-012](docs/adr/ADR-012-open-models-distillation-and-when-not-to-finetune.md) | Distillation versus prompting |
| [ADR-013](docs/adr/ADR-013-ai-ux-uncertainty-feedback-and-portfolio-packaging.md) | AI UX, uncertainty, feedback, and demo packaging |

## License

Portfolio project. Job data remains subject to each source's terms of use.
