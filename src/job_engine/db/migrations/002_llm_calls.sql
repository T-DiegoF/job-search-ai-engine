-- Module 1: persistent telemetry ledger for every LLM call.

CREATE TABLE IF NOT EXISTS llm_calls (
    id UUID PRIMARY KEY,
    request_id TEXT NOT NULL,
    task_name TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd NUMERIC(20, 10) NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    ttft_ms DOUBLE PRECISION,
    is_streaming BOOLEAN NOT NULL DEFAULT FALSE,
    is_batch BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL,
    error_type TEXT,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_llm_calls_created_at
    ON llm_calls (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_llm_calls_model
    ON llm_calls (model);

CREATE INDEX IF NOT EXISTS idx_llm_calls_task_name
    ON llm_calls (task_name);

INSERT INTO schema_migrations (version)
VALUES ('002_llm_calls')
ON CONFLICT (version) DO NOTHING;
