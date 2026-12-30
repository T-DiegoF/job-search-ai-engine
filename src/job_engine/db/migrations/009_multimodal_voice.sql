-- Module 9: interview sessions and per-turn voice telemetry.

CREATE TABLE IF NOT EXISTS interview_sessions (
    session_id TEXT PRIMARY KEY,
    job_posting_id TEXT NOT NULL,
    status TEXT NOT NULL,
    payload JSONB NOT NULL,
    total_cost_usd NUMERIC(20, 10) NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_interview_sessions_status
        CHECK (status IN ('in_progress', 'completed'))
);

CREATE INDEX IF NOT EXISTS idx_interview_sessions_job_posting_id
    ON interview_sessions (job_posting_id);

CREATE INDEX IF NOT EXISTS idx_interview_sessions_updated_at
    ON interview_sessions (updated_at DESC);

CREATE TABLE IF NOT EXISTS interview_turns (
    session_id TEXT NOT NULL REFERENCES interview_sessions (session_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    question_id TEXT NOT NULL,
    candidate_transcript TEXT NOT NULL,
    interviewer_text TEXT NOT NULL,
    modality TEXT NOT NULL,
    stt_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    llm_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    tts_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    total_turn_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    barge_in BOOLEAN NOT NULL DEFAULT FALSE,
    cost_usd NUMERIC(20, 10) NOT NULL DEFAULT 0,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, turn_index),
    CONSTRAINT chk_interview_turns_modality
        CHECK (modality IN ('text', 'audio'))
);

CREATE INDEX IF NOT EXISTS idx_interview_turns_session_id
    ON interview_turns (session_id);

INSERT INTO schema_migrations (version)
VALUES ('009_multimodal_voice')
ON CONFLICT (version) DO NOTHING;
