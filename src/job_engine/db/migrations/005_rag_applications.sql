-- Module 5: experience chunks with pgvector embeddings and application packages.

CREATE TABLE IF NOT EXISTS experience_chunks (
    chunk_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    title TEXT NOT NULL,
    organization TEXT NOT NULL,
    domain TEXT NOT NULL,
    tech_stack JSONB NOT NULL DEFAULT '[]'::jsonb,
    metrics JSONB NOT NULL DEFAULT '[]'::jsonb,
    token_count INTEGER NOT NULL DEFAULT 0,
    embedding vector(1536),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_experience_chunks_source_id
    ON experience_chunks (source_id);

CREATE INDEX IF NOT EXISTS idx_experience_chunks_hnsw
    ON experience_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS application_packages (
    application_id TEXT PRIMARY KEY,
    job_posting_id TEXT NOT NULL,
    status TEXT NOT NULL,
    human_note TEXT,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at TIMESTAMPTZ,
    CONSTRAINT chk_application_packages_status
        CHECK (status IN ('pending_review', 'approved', 'rejected'))
);

CREATE INDEX IF NOT EXISTS idx_application_packages_job_posting_id
    ON application_packages (job_posting_id);

CREATE INDEX IF NOT EXISTS idx_application_packages_status
    ON application_packages (status);

CREATE INDEX IF NOT EXISTS idx_application_packages_created_at
    ON application_packages (created_at DESC);

INSERT INTO schema_migrations (version)
VALUES ('005_rag_applications')
ON CONFLICT (version) DO NOTHING;
