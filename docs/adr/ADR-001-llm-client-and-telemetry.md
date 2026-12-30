# ADR-001: Provider-Agnostic LLM Client and Telemetry Ledger

- Status: Accepted
- Date: 2026-12-30
- Module: 1

## Context

Module 0 stores and filters job postings without calling a model. Module 1 must add LLM access so later modules can extract job cards, score fit, and draft briefs. The syllabus requires a custom client that records tokens, cost, latency, and errors, and a numeric justification for which model to use on each task. Prompt engineering is Module 2; without a ledger, those prompt changes cannot be compared.

The owner may switch vendors. Call sites therefore cannot depend on the OpenAI or Anthropic SDK shapes.

## Decision

### Provider-agnostic client

`LLMProvider` is a small async protocol: `complete`, `stream`, `submit_batch`, and `aclose`. `InstrumentedLLMClient` is the only object later modules should call. It estimates tokens, rejects context overflow before dispatch, retries only `rate_limit`, `timeout`, and `server_error`, computes USD cost from a versioned catalog, and writes one ledger row per caller-visible invocation.

Adapters use `httpx` directly:

- `OpenAIProvider` talks to Chat Completions, including cached-prompt and reasoning-token usage fields.
- `AnthropicProvider` talks to the Messages API and maps `cache_read_input_tokens` / `cache_creation_input_tokens`.
- `MockLLMProvider` is deterministic and configurable so CI stays offline.

No agent framework is introduced. Module 8 can add one after the call path is measurable.

### Telemetry before prompt engineering

Every success and failure is stored in `llm_calls` with request id, task name, provider, model, token breakdown, estimated cost, latency, TTFT, streaming/batch flags, and error class. FastAPI exposes `GET /llm/telemetry` and `GET /llm/telemetry/summary` so Module 2 prompt versions can be compared on the same metrics. An in-memory ledger keeps tests and fixture runs independent of Postgres.

### Prompt caching and batch trade-offs

Prompt caching helps when a long system prompt or job corpus is reused. Cache reads are cheaper than fresh input, but the first write can cost more than a normal input token, so caching loses money on one-shot prompts. The client records `cached_tokens` and prices cache reads and writes separately.

Batch APIs discount tokens (50% in the catalog) in exchange for asynchronous completion. Module 1 exposes `submit_batch` and applies the discount in cost accounting. Live vendor batch polling can replace the current sequential implementation without changing callers. Interactive scoring stays on the synchronous path; bulk extraction in later modules can opt into batch.

### Quantitative model selection

`llm-benchmark` runs three representative tasks across economy, balanced, and reasoning tiers:

- structured job extraction
- profile-fit scoring
- company brief drafting

Offline mode uses the mock provider with tier-specific latency and quality priors so CI can assert recommendations. Live mode uses the same tasks when `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set. The report picks the cheapest model that clears a task-specific quality floor.

Default offline policy from the catalog and floors:

- extraction → economy, because the schema check is easy and volume is high
- fit scoring → balanced, because economy misses the 0.90 floor
- company brief → reasoning, because the 0.90 floor needs the stronger tier

These defaults are starting points. Live runs should replace the quality priors with measured output checks and Module 3 evals.

## Consequences

- Module 2 can call `InstrumentedLLMClient` and inherit retries, costing, and telemetry.
- Module 3 can read the ledger instead of inventing a second metrics path.
- CI remains offline: mock provider plus in-memory telemetry.
- Pricing is a versioned table (`2026-12-15`). When vendors change list prices, update `pricing.py` and keep historical ledger rows as recorded estimates.
