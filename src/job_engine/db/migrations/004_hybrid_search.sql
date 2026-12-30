-- Module 4: pgvector HNSW embeddings and full-text search indexes.

ALTER TABLE job_embeddings
    ADD COLUMN IF NOT EXISTS content_hash TEXT,
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();

CREATE INDEX IF NOT EXISTS idx_job_embeddings_hnsw
    ON job_embeddings USING hnsw (embedding vector_cosine_ops);

ALTER TABLE job_postings
    ADD COLUMN IF NOT EXISTS search_vector tsvector;

CREATE OR REPLACE FUNCTION job_postings_search_vector_update() RETURNS trigger AS $$
BEGIN
    NEW.search_vector :=
        setweight(to_tsvector('simple', coalesce(NEW.title, '')), 'A') ||
        setweight(to_tsvector('simple', coalesce(NEW.company_name, '')), 'B') ||
        setweight(to_tsvector('simple', coalesce(NEW.location, '')), 'B') ||
        setweight(to_tsvector('simple', coalesce(NEW.description_raw, '')), 'C');
    RETURN NEW;
END
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_job_postings_search_vector ON job_postings;
CREATE TRIGGER trg_job_postings_search_vector
BEFORE INSERT OR UPDATE OF title, company_name, location, description_raw
ON job_postings
FOR EACH ROW
EXECUTE FUNCTION job_postings_search_vector_update();

UPDATE job_postings
SET search_vector =
    setweight(to_tsvector('simple', coalesce(title, '')), 'A') ||
    setweight(to_tsvector('simple', coalesce(company_name, '')), 'B') ||
    setweight(to_tsvector('simple', coalesce(location, '')), 'B') ||
    setweight(to_tsvector('simple', coalesce(description_raw, '')), 'C')
WHERE search_vector IS NULL;

CREATE INDEX IF NOT EXISTS idx_job_postings_search_vector
    ON job_postings USING GIN (search_vector);

ALTER TABLE job_cards
    ADD COLUMN IF NOT EXISTS search_vector tsvector;

CREATE OR REPLACE FUNCTION job_cards_search_vector_update() RETURNS trigger AS $$
BEGIN
    NEW.search_vector :=
        setweight(to_tsvector('simple', coalesce(NEW.role_title, '')), 'A') ||
        setweight(to_tsvector('simple', coalesce(NEW.tech_stack_required::text, '')), 'B') ||
        setweight(to_tsvector('simple', coalesce(NEW.requirements::text, '')), 'C');
    RETURN NEW;
END
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_job_cards_search_vector ON job_cards;
CREATE TRIGGER trg_job_cards_search_vector
BEFORE INSERT OR UPDATE OF role_title, tech_stack_required, requirements
ON job_cards
FOR EACH ROW
EXECUTE FUNCTION job_cards_search_vector_update();

UPDATE job_cards
SET search_vector =
    setweight(to_tsvector('simple', coalesce(role_title, '')), 'A') ||
    setweight(to_tsvector('simple', coalesce(tech_stack_required::text, '')), 'B') ||
    setweight(to_tsvector('simple', coalesce(requirements::text, '')), 'C')
WHERE search_vector IS NULL;

CREATE INDEX IF NOT EXISTS idx_job_cards_search_vector
    ON job_cards USING GIN (search_vector);

INSERT INTO schema_migrations (version)
VALUES ('004_hybrid_search')
ON CONFLICT (version) DO NOTHING;
