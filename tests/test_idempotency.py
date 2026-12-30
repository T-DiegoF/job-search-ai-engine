"""Module 0 done-when criterion: ingest twice without creating duplicates."""

from __future__ import annotations

from pathlib import Path

from job_engine.db.memory import InMemoryJobRepository
from job_engine.ingest.fixtures import build_fixture_connectors
from job_engine.ingest.pipeline import IngestPipeline
from tests.helpers import make_job


async def test_ingestion_is_idempotent_across_two_consecutive_runs(
    fixtures_dir: Path,
    memory_repo: InMemoryJobRepository,
) -> None:
    connectors = build_fixture_connectors(fixtures_dir)
    pipeline = IngestPipeline(connectors, memory_repo)

    first = await pipeline.run()
    count_after_first = await memory_repo.count()
    keys_after_first = memory_repo.snapshot_keys()

    second = await pipeline.run()
    count_after_second = await memory_repo.count()
    keys_after_second = memory_repo.snapshot_keys()

    assert first.errors == []
    assert first.inserted == count_after_first
    assert first.inserted > 0
    assert second.inserted == 0
    assert second.updated == 0
    assert second.skipped == first.inserted
    assert count_after_second == count_after_first
    assert keys_after_second == keys_after_first
    assert len(keys_after_second) == count_after_second


async def test_updated_content_hash_updates_without_duplicating(
    memory_repo: InMemoryJobRepository,
) -> None:
    original = make_job(description_raw="Remote LATAM. Intermediate English.")
    changed = make_job(description_raw="Remote LATAM. Intermediate English. Now with Kafka.")
    first = await memory_repo.upsert_many([original])
    second = await memory_repo.upsert_many([changed])
    third = await memory_repo.upsert_many([changed])

    assert first.inserted == 1
    assert second.updated == 1
    assert third.skipped == 1
    assert await memory_repo.count() == 1
