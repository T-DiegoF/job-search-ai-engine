-- Module 13: structured human feedback on jobs and application drafts.

CREATE TABLE IF NOT EXISTS product_feedback (
    feedback_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    job_id TEXT,
    application_id TEXT,
    rating TEXT NOT NULL,
    reason_tag TEXT NOT NULL,
    note TEXT
);

CREATE INDEX IF NOT EXISTS idx_product_feedback_created_at
    ON product_feedback (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_product_feedback_job_id
    ON product_feedback (job_id, created_at DESC);
