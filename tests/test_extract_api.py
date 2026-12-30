"""FastAPI extraction endpoints and CLI command."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from job_engine.cli import main
from job_engine.domain.job_card import JobCard


def test_extract_run_and_get_card(api_client: TestClient) -> None:
    extracted = api_client.post(
        "/extract/run",
        json={"mode": "fixture", "prompt_version": "job_extraction/v1", "apply_filters": True},
    )
    assert extracted.status_code == 200
    body = extracted.json()
    assert body["extracted"] > 0
    assert body["failed"] == 0
    assert body["prompt_version"] == "job_extraction/v1"
    first = body["results"][0]["card"]
    JobCard.model_validate(first)

    card = api_client.get(f"/jobs/{first['job_posting_id']}/card")
    assert card.status_code == 200
    assert card.json()["card"]["job_posting_id"] == first["job_posting_id"]

    telemetry = api_client.get("/llm/telemetry", params={"task_name": "job_extraction"})
    assert telemetry.status_code == 200
    assert telemetry.json()["total_returned"] >= body["extracted"]


def test_missing_card_returns_404(api_client: TestClient) -> None:
    api_client.post("/ingest/run", json={"mode": "fixture"})
    listed = api_client.get("/jobs", params={"limit": 1})
    job = listed.json()["jobs"][0]["job"]
    job_id = f"{job['source']}:{job['external_id']}"
    response = api_client.get(f"/jobs/{job_id}/card")
    assert response.status_code == 404


def test_cli_extract_jobs_fixture(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["extract-jobs", "--mode", "fixture", "--dry-run", "--apply-filters"])
    assert exc_info.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["extracted"] > 0
    assert payload["failed"] == 0
    card = payload["results"][0]["card"]
    assert card["prompt_version"] == "job_extraction/v1"
    assert "salary_min" in card
