-- Module 0 schema: idempotent job storage with pgvector ready for Module 4.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS job_postings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    canonical_url TEXT NOT NULL,
    company_name TEXT NOT NULL,
    title TEXT NOT NULL,
    description_raw TEXT NOT NULL,
    location TEXT,
    remote_policy TEXT NOT NULL DEFAULT 'unknown',
    english_requirement TEXT NOT NULL DEFAULT 'unknown',
    company_size_max INTEGER,
    salary_raw TEXT,
    posted_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    content_hash TEXT NOT NULL,
    raw_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_job_postings_source_external_id UNIQUE (source, external_id)
);

CREATE INDEX IF NOT EXISTS idx_job_postings_canonical_url
    ON job_postings (canonical_url);

CREATE INDEX IF NOT EXISTS idx_job_postings_content_hash
    ON job_postings (content_hash);

CREATE INDEX IF NOT EXISTS idx_job_postings_posted_at
    ON job_postings (posted_at DESC);

CREATE INDEX IF NOT EXISTS idx_job_postings_source
    ON job_postings (source);

-- Placeholder table for Module 4 embeddings. Dimension is a seam, not a Module 0 runtime dependency.
CREATE TABLE IF NOT EXISTS job_embeddings (
    job_id UUID PRIMARY KEY REFERENCES job_postings (id) ON DELETE CASCADE,
    embedding vector(1536),
    model TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO schema_migrations (version)
VALUES ('001_initial')
ON CONFLICT (version) DO NOTHING;
