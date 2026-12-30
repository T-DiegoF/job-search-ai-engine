-- Module 2: validated job cards linked to ingested postings.

CREATE TABLE IF NOT EXISTS job_cards (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_posting_id TEXT NOT NULL,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model_used TEXT NOT NULL,
    extracted_at TIMESTAMPTZ NOT NULL,
    role_title TEXT NOT NULL,
    seniority TEXT,
    work_mode TEXT,
    remote_regions JSONB NOT NULL DEFAULT '[]'::jsonb,
    english_level TEXT,
    tech_stack_required JSONB NOT NULL DEFAULT '[]'::jsonb,
    tech_stack_nice_to_have JSONB NOT NULL DEFAULT '[]'::jsonb,
    years_experience_min INTEGER,
    salary_min DOUBLE PRECISION,
    salary_max DOUBLE PRECISION,
    salary_currency TEXT,
    salary_period TEXT,
    requirements JSONB NOT NULL DEFAULT '[]'::jsonb,
    responsibilities JSONB NOT NULL DEFAULT '[]'::jsonb,
    company_size_max_hint INTEGER,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_job_cards_posting_prompt UNIQUE (job_posting_id, prompt_version),
    CONSTRAINT fk_job_cards_posting
        FOREIGN KEY (source, external_id)
        REFERENCES job_postings (source, external_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_job_cards_job_posting_id
    ON job_cards (job_posting_id);

CREATE INDEX IF NOT EXISTS idx_job_cards_extracted_at
    ON job_cards (extracted_at DESC);

INSERT INTO schema_migrations (version)
VALUES ('003_job_cards')
ON CONFLICT (version) DO NOTHING;
