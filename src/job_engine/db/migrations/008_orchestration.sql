-- Module 8: durable workflow runs, per-step checkpoints, and dispatch queue.

CREATE TABLE IF NOT EXISTS workflow_runs (
    run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    current_node TEXT NOT NULL,
    state JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_workflow_runs_status
        CHECK (status IN ('running', 'awaiting_approval', 'completed', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_workflow_runs_status
    ON workflow_runs (status);

CREATE INDEX IF NOT EXISTS idx_workflow_runs_updated_at
    ON workflow_runs (updated_at DESC);

CREATE TABLE IF NOT EXISTS workflow_step_checkpoints (
    run_id TEXT NOT NULL REFERENCES workflow_runs (run_id) ON DELETE CASCADE,
    step_key TEXT NOT NULL,
    status TEXT NOT NULL,
    output JSONB NOT NULL DEFAULT '{}'::jsonb,
    attempts INTEGER NOT NULL DEFAULT 1,
    cost_usd NUMERIC(20, 10) NOT NULL DEFAULT 0,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, step_key),
    CONSTRAINT chk_workflow_step_checkpoints_status
        CHECK (status IN ('succeeded', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_workflow_step_checkpoints_run_id
    ON workflow_step_checkpoints (run_id);

CREATE TABLE IF NOT EXISTS workflow_tasks (
    task_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES workflow_runs (run_id) ON DELETE CASCADE,
    node TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_workflow_tasks_status
        CHECK (status IN ('pending', 'running', 'succeeded', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_workflow_tasks_status_created
    ON workflow_tasks (status, created_at);

CREATE INDEX IF NOT EXISTS idx_workflow_tasks_run_id
    ON workflow_tasks (run_id);

INSERT INTO schema_migrations (version)
VALUES ('008_orchestration')
ON CONFLICT (version) DO NOTHING;
