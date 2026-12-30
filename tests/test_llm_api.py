"""FastAPI telemetry endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import ChatMessage, LLMRequest
from job_engine.llm.providers.mock import MockLLMProvider


async def test_telemetry_endpoints_list_and_summarize(
    api_client: TestClient,
    telemetry_repo: InMemoryTelemetryRepository,
) -> None:
    client = InstrumentedLLMClient(MockLLMProvider(latency_ms=0), telemetry_repo)
    await client.complete(
        LLMRequest(
            model="mock-economy",
            messages=[ChatMessage(role="user", content="Extract the job title.")],
            task_name="job_extraction",
        )
    )
    listed = api_client.get("/llm/telemetry", params={"task_name": "job_extraction"})
    assert listed.status_code == 200
    body = listed.json()
    assert body["total_returned"] == 1
    assert body["calls"][0]["model"] == "mock-economy"
    assert body["calls"][0]["status"] == "success"

    summary = api_client.get("/llm/telemetry/summary")
    assert summary.status_code == 200
    payload = summary.json()
    assert payload["total_calls"] == 1
    assert payload["by_model"][0]["key"] == "mock-economy"
    assert payload["by_task_name"][0]["key"] == "job_extraction"
    assert payload["error_rate"] == 0.0


def test_module_0_health_contract_is_unchanged(api_client: TestClient) -> None:
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
