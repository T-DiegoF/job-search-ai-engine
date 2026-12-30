-- Module 10: security findings and blocked-event audit log.

CREATE TABLE IF NOT EXISTS security_audit_events (
    event_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    action TEXT NOT NULL,
    blocked BOOLEAN NOT NULL,
    category TEXT NOT NULL,
    detail TEXT NOT NULL,
    job_posting_id TEXT,
    findings JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_security_audit_events_created_at
    ON security_audit_events (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_security_audit_events_blocked
    ON security_audit_events (blocked, created_at DESC);
