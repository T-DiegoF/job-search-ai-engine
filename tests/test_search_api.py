"""FastAPI and CLI coverage for ranked search and duplicate detection."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from job_engine.cli import main
from job_engine.db.memory import InMemoryJobRepository
from tests.helpers import make_job


def test_ranked_search_and_duplicates_endpoints(
    api_client: TestClient,
    memory_repo: InMemoryJobRepository,
) -> None:
    ingest = api_client.post("/ingest/run", json={"mode": "fixture"})
    assert ingest.status_code == 200

    ranked = api_client.get(
        "/search/ranked",
        params={"mode": "hybrid", "top_k": 5, "apply_hard_filters": True, "rerank": True},
    )
    assert ranked.status_code == 200
    body = ranked.json()
    assert body["mode"] == "hybrid"
    assert body["total_returned"] == len(body["results"])
    assert body["results"]
    first = body["results"][0]
    assert "hybrid_score" in first
    assert "keyword_score" in first
    assert "vector_score" in first
    assert "rerank_score" in first
    assert isinstance(first["fit_reasons"], list)
    assert isinstance(first["gap_reasons"], list)

    keyword = api_client.get("/search/ranked", params={"mode": "keyword", "top_k": 3})
    vector = api_client.get("/search/ranked", params={"mode": "vector", "top_k": 3})
    assert keyword.status_code == 200
    assert vector.status_code == 200

    duplicates = api_client.get("/jobs/duplicates")
    assert duplicates.status_code == 200
    assert "groups" in duplicates.json()


async def test_duplicates_endpoint_groups_cross_source_reposts(
    api_client: TestClient,
    memory_repo: InMemoryJobRepository,
) -> None:
    jobs = [
        make_job(
            source="greenhouse",
            external_id="dup-gh",
            company_name="Rio Pay",
            title="Senior Backend Engineer NestJS",
            description_raw="NestJS Node.js TypeScript backend. Remote LATAM.",
            canonical_url="https://example.com/gh/dup",
        ),
        make_job(
            source="getonbrd",
            external_id="dup-gob",
            company_name="Rio Pay",
            title="Desarrollador Backend NestJS Senior",
            description_raw="Backend NestJS Node.js TypeScript. Remoto LATAM.",
            canonical_url="https://example.com/gob/dup",
        ),
    ]
    await memory_repo.upsert_many(jobs)
    response = api_client.get("/jobs/duplicates")
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_groups"] >= 1
    urls = {member["canonical_url"] for group in payload["groups"] for member in group["members"]}
    assert "https://example.com/gh/dup" in urls
    assert "https://example.com/gob/dup" in urls


def test_cli_rank_jobs_fixture_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["rank-jobs", "--mode", "fixture", "--dry-run", "--top-k", "5"])
    assert exc_info.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["search_mode"] == "hybrid"
    assert payload["results"]
    assert "fit_reasons" in payload["results"][0]
