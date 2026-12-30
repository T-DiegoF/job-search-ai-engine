"""Postgres repository for validated job cards."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import asyncpg

from job_engine.domain.job_card import JobCard, split_job_posting_id
from job_engine.domain.text import ensure_utc

_UPSERT_SQL = """
INSERT INTO job_cards (
    job_posting_id,
    source,
    external_id,
    prompt_version,
    model_used,
    extracted_at,
    role_title,
    seniority,
    work_mode,
    remote_regions,
    english_level,
    tech_stack_required,
    tech_stack_nice_to_have,
    years_experience_min,
    salary_min,
    salary_max,
    salary_currency,
    salary_period,
    requirements,
    responsibilities,
    company_size_max_hint,
    payload
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11, $12::jsonb, $13::jsonb,
    $14, $15, $16, $17, $18, $19::jsonb, $20::jsonb, $21, $22::jsonb
)
ON CONFLICT (job_posting_id, prompt_version) DO UPDATE SET
    model_used = EXCLUDED.model_used,
    extracted_at = EXCLUDED.extracted_at,
    role_title = EXCLUDED.role_title,
    seniority = EXCLUDED.seniority,
    work_mode = EXCLUDED.work_mode,
    remote_regions = EXCLUDED.remote_regions,
    english_level = EXCLUDED.english_level,
    tech_stack_required = EXCLUDED.tech_stack_required,
    tech_stack_nice_to_have = EXCLUDED.tech_stack_nice_to_have,
    years_experience_min = EXCLUDED.years_experience_min,
    salary_min = EXCLUDED.salary_min,
    salary_max = EXCLUDED.salary_max,
    salary_currency = EXCLUDED.salary_currency,
    salary_period = EXCLUDED.salary_period,
    requirements = EXCLUDED.requirements,
    responsibilities = EXCLUDED.responsibilities,
    company_size_max_hint = EXCLUDED.company_size_max_hint,
    payload = EXCLUDED.payload,
    updated_at = now()
RETURNING payload
"""


def _payload_dict(card: JobCard) -> dict[str, Any]:
    return card.model_dump(mode="json")


def _row_to_card(row: asyncpg.Record) -> JobCard:
    payload = row["payload"]
    if isinstance(payload, str):
        payload = json.loads(payload)
    data = dict(payload)
    extracted_at = data.get("extracted_at")
    if isinstance(extracted_at, str):
        data["extracted_at"] = ensure_utc(datetime.fromisoformat(extracted_at))
    return JobCard.model_validate(data)


class PostgresJobCardRepository:
    """Postgres-backed job cards with upsert on posting id and prompt version."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def upsert(self, card: JobCard) -> JobCard:
        source, external_id = split_job_posting_id(card.job_posting_id)
        payload = _payload_dict(card)
        async with self._pool.acquire() as connection:
            await connection.fetchrow(
                _UPSERT_SQL,
                card.job_posting_id,
                source,
                external_id,
                card.prompt_version,
                card.model_used,
                card.extracted_at,
                card.role_title,
                card.seniority.value if card.seniority else None,
                card.work_mode.value if card.work_mode else None,
                json.dumps(card.remote_regions),
                card.english_level.value if card.english_level else None,
                json.dumps(card.tech_stack_required),
                json.dumps(card.tech_stack_nice_to_have),
                card.years_experience_min,
                card.salary_min,
                card.salary_max,
                card.salary_currency,
                card.salary_period.value if card.salary_period else None,
                json.dumps(card.requirements),
                json.dumps(card.responsibilities),
                card.company_size_max_hint,
                json.dumps(payload),
            )
        return card

    async def get(
        self,
        job_posting_id: str,
        *,
        prompt_version: str | None = None,
    ) -> JobCard | None:
        async with self._pool.acquire() as connection:
            if prompt_version is None:
                row = await connection.fetchrow(
                    """
                    SELECT payload FROM job_cards
                    WHERE job_posting_id = $1
                    ORDER BY extracted_at DESC
                    LIMIT 1
                    """,
                    job_posting_id,
                )
            else:
                row = await connection.fetchrow(
                    """
                    SELECT payload FROM job_cards
                    WHERE job_posting_id = $1 AND prompt_version = $2
                    """,
                    job_posting_id,
                    prompt_version,
                )
        return _row_to_card(row) if row is not None else None

    async def list_for_posting(self, job_posting_id: str) -> list[JobCard]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT payload FROM job_cards
                WHERE job_posting_id = $1
                ORDER BY extracted_at DESC
                """,
                job_posting_id,
            )
        return [_row_to_card(row) for row in rows]
