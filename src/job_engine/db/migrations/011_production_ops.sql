-- Module 11: production SLO alerts and soak run history.

CREATE TABLE IF NOT EXISTS ops_alerts (
    alert_id TEXT PRIMARY KEY,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT NOT NULL,
    observed_value DOUBLE PRECISION NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_ops_alerts_created_at
    ON ops_alerts (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_ops_alerts_status
    ON ops_alerts (status, created_at DESC);

CREATE TABLE IF NOT EXISTS ops_soak_runs (
    run_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    days_requested INTEGER NOT NULL,
    days_succeeded INTEGER NOT NULL,
    applications_generated INTEGER NOT NULL,
    total_cost_usd NUMERIC(20, 10) NOT NULL,
    cost_per_application_usd NUMERIC(20, 10) NOT NULL,
    cache_savings_usd NUMERIC(20, 10) NOT NULL,
    report JSONB NOT NULL
);
