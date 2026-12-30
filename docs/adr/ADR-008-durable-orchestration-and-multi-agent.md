# ADR-008: Durable State Graphs, Checkpointing, and Specialist Subagents

- Status: Accepted
- Date: 2026-12-30
- Module: 8

## Context

Modules 0–7 ingest postings, extract cards, fail CI on regressions, rank jobs, draft cited applications, research companies, and expose that search over MCP. The syllabus next asks for the **full daily pipeline**, with a durable pause until the owner approves each application. The done-when criterion is operational: cut the process in the middle and resume **without repeating completed steps or LLM spend**.

Three orchestration styles were available:

1. A single agent that plans the whole day.
2. A provider Agent SDK or LangGraph runtime.
3. A small typed state graph owned by this repository.

The daily flow is mostly a fixed sequence with two specialist loops (company research and application drafting) and one human interrupt. That shape does not need an autonomous planner. It does need idempotency keys, persistent checkpoints, bounded retries, and a queue.

## Decision

### Custom typed `StateGraph` with durable checkpoints

Module 8 implements a crisp in-repo engine:

- `DailyWorkflowState` (Pydantic v2) records `run_id`, `status`, `current_node`, `completed_steps`, ranked and researched identifiers, human `approvals`, `step_attempts`, `total_cost_usd`, and `error`.
- `StateGraph` registers named nodes, explicit edges, and conditional routing.
- `Checkpointer` persists the run plus every `(run_id, step_key)` result. Postgres uses `workflow_runs` and `workflow_step_checkpoints`. Offline CI uses an in-memory checkpointer. CLI dry-runs use a JSON file checkpointer so `resume-daily` works across processes.
- Before any node or per-item LLM call, the runtime loads `(run_id, step_key)`. A succeeded checkpoint returns the stored output and spends **zero** extra tokens.

Per-item keys make resume exact:

- `extract_cards:{job_id}`
- `research_subagent:{company_name}`
- `application_subagent:{job_id}`

A crash after one of two companies therefore re-researches only the unfinished company.

### Daily graph and specialist subagents

The graph is:

1. `ingest` — Module 0 multi-source idempotent ingestion
2. `hard_filter` — Module 0 deterministic filters, before new LLM work
3. `extract_cards` — Module 2 validated `JobCard` extraction
4. `rank_and_dedup` — Module 4 hybrid search, rerank, and semantic dedup
5. `research_subagent` — Module 6 company research agent
6. `application_subagent` — Module 5 grounded CV / letter / email packages
7. `human_approval_gate` — durable interrupt with `status="awaiting_approval"`
8. `finalize` — summary and cumulative cost after every human decision

Research and drafting stay specialist subagents because they already have their own tools, citations, and guardrails. The orchestrator does not re-implement those loops. It only decides **whether** a company or job still needs that specialist.

The approval gate never sends email or submits an application. `finalize` records `sent: false`.

### Retries, queues, and crash/resume

Transient step failures use bounded exponential backoff. `SimulatedCrash` is not retryable. `TaskQueue` dispatches nodes through an in-memory implementation for CI and a Postgres `workflow_tasks` table when `DATABASE_URL` is set.

`POST /workflows/daily/start` creates a run or idempotently returns the existing `run_id`. `GET /workflows/{run_id}` returns state, checkpoints, pending approvals, and ledger cost. `POST /workflows/{run_id}/resume` continues a crashed or paused run. The CLI mirrors that with `run-daily --crash-after-node` / `--crash-after-research-items` and `resume-daily --run-id`.

### LangGraph, provider Agent SDKs, and when a single agent is enough

| Option | What it buys | Why Module 8 does not adopt it as the runtime |
| --- | --- | --- |
| Custom typed graph | Exact `(run_id, step_key)` idempotency, zero new dependencies, CI stays offline | Chosen runtime |
| LangGraph | Persistence adapters, visualization, interrupt primitives | Useful later; `langgraph_compat.py` exports the same node/edge vocabulary without importing LangGraph |
| Provider Agent SDKs | Hosted tool loops, tracing, handoff helpers | Strong for open-ended tool use; weaker as the source of truth for a fixed daily graph with human approval |
| Single agent | One planner, fewer moving parts | Enough for Module 6 company research. Not enough for a daily pipeline that must skip finished extract/research/draft work after a crash |

A single agent is enough when the task is one company, one report, and a step/cost budget. Specialist subagents plus a durable graph are the better fit when the day has independent items, expensive LLM calls, and a human interrupt that may last hours.

## Consequences

- Cutting the fixture pipeline after the first researched company resumes with the same `llm_calls` count and USD spend as an uninterrupted single pass.
- CI stays offline: fixture ingest, mock LLM, in-memory or file checkpoints, and no LangGraph dependency.
- Module 9+ can reuse the same checkpointer when multimodal ingest or production workers need crash recovery.
