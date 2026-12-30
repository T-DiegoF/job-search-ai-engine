"""FastAPI endpoint tests using the in-memory repository."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health(api_client: TestClient) -> None:
    response = api_client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["stored_jobs"] == 0


def test_ingest_and_list_jobs(api_client: TestClient) -> None:
    ingest = api_client.post("/ingest/run", json={"mode": "fixture", "apply_filters": True})
    assert ingest.status_code == 200
    body = ingest.json()
    assert body["report"]["inserted"] > 0
    assert body["report"]["errors"] == []
    assert body["passed_filters"] is not None

    listed = api_client.get("/jobs", params={"apply_filters": True, "limit": 100})
    assert listed.status_code == 200
    jobs = listed.json()["jobs"]
    assert len(jobs) == body["report"]["inserted"]
    assert any(item["passed_filters"] is True for item in jobs)
    assert any(item["passed_filters"] is False for item in jobs)

    filtered = api_client.get("/jobs", params={"source": "greenhouse"})
    assert filtered.status_code == 200
    assert all(item["job"]["source"] == "greenhouse" for item in filtered.json()["jobs"])


def test_second_ingest_creates_no_duplicates(api_client: TestClient) -> None:
    first = api_client.post("/ingest/run", json={"mode": "fixture"})
    second = api_client.post("/ingest/run", json={"mode": "fixture"})
    assert first.json()["report"]["inserted"] > 0
    assert second.json()["report"]["inserted"] == 0
    health = api_client.get("/health")
    assert health.json()["stored_jobs"] == first.json()["report"]["inserted"]
