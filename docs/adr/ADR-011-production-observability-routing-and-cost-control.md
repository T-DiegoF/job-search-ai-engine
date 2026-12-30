# ADR-011: Production Observability, Routing, and Cost Control

- Status: Accepted
- Date: 2026-12-30
- Module: 11

## Context

Modules 0–10 ingest postings, extract cards, fail CI on regressions, rank jobs, draft cited applications, research companies, expose MCP, orchestrate a daily pipeline, read PDF/image postings, and block prompt-injection attacks. The syllabus next asks for a system that can run **unattended for two weeks** while reporting **exact cost per generated application**.

That requirement needs more than a log line. Operators must see traces, cache savings, fallback recovery, retirement reroutes, budget stops, and continuous-eval health without sitting on the process.

## Decision

### OpenTelemetry-compatible tracing

`job_engine.ops.tracing` installs an OpenTelemetry SDK `TracerProvider` with an in-memory exporter. Every `InstrumentedLLMClient.complete` call and every daily-graph node emits a span with W3C `trace_id`, `span_id`, `parent_span_id`, and `traceparent`. GenAI semantic attributes include `gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, plus `job_engine.step`, `job_engine.cost_usd`, `job_engine.cache_hit`, and `job_engine.fallback_used`.

Offline tests never open a network socket. Setting `OTEL_EXPORTER_OTLP_ENDPOINT` additionally POSTs OTLP/HTTP JSON to `/v1/traces`. Export failures are logged and do not fail the request.

### Cache, routing, retirement, and limits

- `ResponseCache` keys exact requests with SHA-256 over model, task, sampling, and messages. Hits return in-process with `$0.00` spend and record the original USD as savings. Entries expire by TTL.
- `ModelRegistry` tracks active, deprecated, and retired ids. `gpt-4o-mini-2024-07-18` migrates to `gpt-4.1-mini`. The soak alias `mock-economy-legacy` migrates to `mock-economy`.
- `ModelRouter` maps tasks onto `cheap`, `balanced`, and `frontier` tiers and falls back when the primary provider raises a retryable error.
- `UsageLimiter` combines a token bucket with a daily USD budget. Crossing 80% hard-stops non-essential calls such as interview practice and emits an alert. Exceeding the cap hard-stops the next call.

### Alerts, continuous eval, and the 14-day soak

`OpsMetricsAggregator` computes `total_cost_usd / applications_generated`, stage costs, p50/p95 latency, cache hit rate, fallback rate, and latest eval scores. `AlertEngine` persists SLO firings in `ops_alerts` (`011_production_ops.sql`) or memory. `ContinuousEvalMonitor` re-runs extraction, retrieval, faithfulness, and red-team gates after the soak.

`ops-report --days 14` simulates 14 daily cycles with cache reuse, a day-5 primary outage, and a day-8 deprecated-model alias.

Offline soak result:

| Metric | Value |
| --- | --- |
| Days succeeded | 14/14 |
| Applications | 28 |
| Total cost USD | 0.0186512000 |
| Cost per application USD | 0.0006661143 |
| Cache savings USD | 0.0000741000 |
| Fallback recovered | true |
| Retirement rerouted | true |
| Traces / alerts | 127 / 1 |
| p50 / p95 latency ms | 0.094 / 0.133 |

Stage spend was extract `0.0000812000`, research `0.0015120000`, RAG draft `0.0015220000`, and interview `0.0155360000`. Continuous eval stayed healthy: extraction pass rate 1.000, 0 unsupported faithfulness claims, retrieval nDCG@10 0.908, red-team pass rate 1.000.

### Deployment packaging

The production image is multi-stage, runs as uid 10001, and health-checks `/health`. `docker-compose.prod.yml` starts Postgres/pgvector, the FastAPI app, and a daily worker loop. FastAPI exposes `/ops/dashboard`, `/ops/traces`, `/ops/alerts`, and `POST /ops/soak`. The approval UI adds a Production Ops summary.

## Consequences

- Direct unit tests keep constructing `InstrumentedLLMClient` without production guards, so Module 1–10 call counts stay stable. The API lifespan and soak harness enable cache, routing, and limits.
- Cost per application is an exact Decimal division of soak spend by generated applications, not an average of rounded per-call displays.
- Module 12 can compare a local classifier against the same dashboard without changing the trace schema.
