-- Module 6: cited company-research reports with JSONB trajectory and citations.

CREATE TABLE IF NOT EXISTS company_research_reports (
    company_key TEXT PRIMARY KEY,
    company_name TEXT NOT NULL,
    stop_reason TEXT NOT NULL,
    steps_taken INTEGER NOT NULL,
    total_cost_usd NUMERIC(20, 10) NOT NULL,
    payload JSONB NOT NULL,
    trajectory JSONB NOT NULL,
    citations JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_company_research_stop_reason
        CHECK (stop_reason IN ('completed', 'max_steps_reached', 'max_cost_reached'))
);

CREATE INDEX IF NOT EXISTS idx_company_research_reports_company_name
    ON company_research_reports (company_name);

CREATE INDEX IF NOT EXISTS idx_company_research_reports_updated_at
    ON company_research_reports (updated_at DESC);

INSERT INTO schema_migrations (version)
VALUES ('006_company_research')
ON CONFLICT (version) DO NOTHING;
