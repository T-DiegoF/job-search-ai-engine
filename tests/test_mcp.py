"""Stateless MCP protocol, transports, scoped auth, and inspect CLI."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from job_engine.api.app import create_app
from job_engine.cli import main
from job_engine.config import Settings
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.mcp.auth import constant_time_equals
from job_engine.mcp.client import in_process_client
from job_engine.mcp.inspect import inspect_in_process
from job_engine.mcp.protocol import PROTOCOL_VERSION, default_request_meta
from job_engine.mcp.runtime import build_mcp_runtime
from job_engine.mcp.transport import handle_stdio_message

TEST_TOKEN = "mcp-test-token-value"


def _headers(method: str, *, name: str | None = None, token: str | None = None) -> dict[str, str]:
    headers = {
        "MCP-Protocol-Version": PROTOCOL_VERSION,
        "Mcp-Method": method,
        "Accept": "application/json, text/event-stream",
    }
    if name is not None:
        headers["Mcp-Name"] = name
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _payload(
    method: str,
    params: dict[str, Any] | None = None,
    request_id: int = 1,
) -> dict[str, Any]:
    body = dict(params or {})
    body["_meta"] = default_request_meta()
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": body}


def _post(
    client: TestClient,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    request_id: int = 1,
    token: str | None = None,
    name: str | None = None,
) -> Any:
    return client.post(
        "/mcp",
        json=_payload(method, params, request_id=request_id),
        headers=_headers(method, name=name, token=token),
    )


def _ingest(client: TestClient) -> None:
    response = client.post("/ingest/run", json={"mode": "fixture"})
    assert response.status_code == 200


def test_http_initialize_tools_and_resources_are_stateless(api_client: TestClient) -> None:
    _ingest(api_client)
    first = _post(api_client, "initialize", request_id=1)
    second = _post(api_client, "tools/list", request_id=2)
    third = _post(api_client, "resources/list", request_id=3)
    assert first.status_code == 200
    assert first.json()["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert "tools" in first.json()["result"]["capabilities"]
    assert "resources" in first.json()["result"]["capabilities"]
    tool_names = [item["name"] for item in second.json()["result"]["tools"]]
    assert tool_names == [
        "search_jobs",
        "get_job_card",
        "list_applications",
        "get_company_research",
        "generate_application_draft",
    ]
    uris = [item["uri"] for item in third.json()["result"]["resources"]]
    assert "job://postings" in uris
    assert "job://applications" in uris
    templates = _post(api_client, "resources/templates/list", request_id=4)
    template_uris = [
        item["uriTemplate"] for item in templates.json()["result"]["resourceTemplates"]
    ]
    assert "job://cards/{job_id}" in template_uris
    ping = _post(api_client, "ping", request_id=5)
    assert ping.status_code == 200
    discover = _post(api_client, "server/discover", request_id=6)
    assert discover.json()["result"]["supportedVersions"] == [PROTOCOL_VERSION]


def test_http_search_card_research_and_draft_tools(api_client: TestClient) -> None:
    _ingest(api_client)
    search = _post(
        api_client,
        "tools/call",
        {
            "name": "search_jobs",
            "arguments": {"query": "python backend", "mode": "hybrid", "top_k": 3},
        },
        name="search_jobs",
    )
    assert search.status_code == 200
    search_result = search.json()["result"]
    assert search_result["isError"] is False
    hits = search_result["structuredContent"]["results"]
    assert hits
    assert "fit_reasons" in hits[0]
    assert "gap_reasons" in hits[0]
    job = hits[0]["job"]
    job_id = f"{job['source']}:{job['external_id']}"

    card = _post(
        api_client,
        "tools/call",
        {"name": "get_job_card", "arguments": {"job_id": job_id}},
        name="get_job_card",
        request_id=2,
    )
    assert card.json()["result"]["isError"] is False
    assert card.json()["result"]["structuredContent"]["card"]["job_posting_id"] == job_id

    research = _post(
        api_client,
        "tools/call",
        {"name": "get_company_research", "arguments": {"company": "Andes Labs"}},
        name="get_company_research",
        request_id=3,
    )
    report = research.json()["result"]["structuredContent"]
    assert report["company_name"] == "Andes Labs"
    assert "missing_information" in report
    assert "public_hiring_contacts" in report

    draft = _post(
        api_client,
        "tools/call",
        {"name": "generate_application_draft", "arguments": {"job_id": job_id}},
        name="generate_application_draft",
        request_id=4,
    )
    package = draft.json()["result"]["structuredContent"]
    assert package["status"] == "pending_review"
    assert package["sent"] is False
    listed = _post(
        api_client,
        "tools/call",
        {"name": "list_applications", "arguments": {"status": "pending_review"}},
        name="list_applications",
        request_id=5,
    )
    assert listed.json()["result"]["structuredContent"]["total_returned"] >= 1

    postings = _post(
        api_client,
        "resources/read",
        {"uri": "job://postings"},
        name="job://postings",
        request_id=6,
    )
    contents = json.loads(postings.json()["result"]["contents"][0]["text"])
    assert contents["total_returned"] > 0
    card_resource = _post(
        api_client,
        "resources/read",
        {"uri": f"job://cards/{job_id}"},
        name=f"job://cards/{job_id}",
        request_id=7,
    )
    assert card_resource.status_code == 200
    research_resource = _post(
        api_client,
        "resources/read",
        {"uri": "job://research/Andes Labs"},
        name="job://research/Andes Labs",
        request_id=8,
    )
    assert research_resource.status_code == 200


def test_unknown_tool_and_resource_return_jsonrpc_errors(api_client: TestClient) -> None:
    unknown_tool = _post(
        api_client,
        "tools/call",
        {"name": "not_a_tool", "arguments": {}},
        name="not_a_tool",
    )
    assert unknown_tool.json()["error"]["code"] == -32601
    unknown_resource = _post(
        api_client,
        "resources/read",
        {"uri": "job://missing/resource"},
        name="job://missing/resource",
        request_id=2,
    )
    assert unknown_resource.json()["error"]["code"] == -32602
    unknown_method = _post(api_client, "prompts/list", request_id=3)
    assert unknown_method.status_code == 404
    assert unknown_method.json()["error"]["code"] == -32601


def test_http_rejects_missing_protocol_header(api_client: TestClient) -> None:
    response = api_client.post("/mcp", json=_payload("ping"))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32020


def _auth_client(settings: Settings) -> TestClient:
    app = create_app(
        settings=settings,
        repository=InMemoryJobRepository(),
        telemetry_repository=InMemoryTelemetryRepository(),
        card_repository=InMemoryJobCardRepository(),
    )
    return TestClient(app)


def test_bearer_token_and_scope_authorization(settings: Settings) -> None:
    secured = settings.model_copy(update={"mcp_auth_token": TEST_TOKEN, "mcp_auth_scopes": "read"})
    with _auth_client(secured) as client:
        missing = _post(client, "tools/list")
        assert missing.status_code == 401
        wrong = _post(client, "tools/list", token="wrong-token-value")
        assert wrong.status_code == 401
        valid = _post(client, "tools/list", token=TEST_TOKEN)
        assert valid.status_code == 200
        names = [item["name"] for item in valid.json()["result"]["tools"]]
        assert "search_jobs" in names
        assert "generate_application_draft" not in names
        denied = _post(
            client,
            "tools/call",
            {"name": "generate_application_draft", "arguments": {"job_id": "greenhouse:1"}},
            name="generate_application_draft",
            token=TEST_TOKEN,
            request_id=2,
        )
        assert denied.status_code == 403
        assert denied.json()["error"]["message"].startswith("Insufficient scope")


def test_constant_time_token_compare() -> None:
    assert constant_time_equals(TEST_TOKEN, TEST_TOKEN) is True
    assert constant_time_equals("short", TEST_TOKEN) is False


async def test_stdio_round_trip_without_session_state(settings: Settings) -> None:
    runtime = await build_mcp_runtime(settings, dry_run=True, seed_fixtures=True)
    try:
        first = await handle_stdio_message(
            json.dumps(_payload("initialize", request_id=1)),
            runtime,
            settings,
        )
        second = await handle_stdio_message(
            json.dumps(_payload("tools/list", request_id=2)),
            runtime,
            settings,
        )
        third = await handle_stdio_message(
            json.dumps(
                _payload(
                    "tools/call",
                    {"name": "search_jobs", "arguments": {"top_k": 2, "apply_hard_filters": False}},
                    request_id=3,
                )
            ),
            runtime,
            settings,
        )
        fourth = await handle_stdio_message(
            json.dumps(_payload("resources/read", {"uri": "job://postings"}, request_id=4)),
            runtime,
            settings,
        )
        assert first is not None
        assert json.loads(first)["result"]["protocolVersion"] == PROTOCOL_VERSION
        assert second is not None
        assert json.loads(second)["result"]["tools"]
        assert third is not None
        assert json.loads(third)["result"]["isError"] is False
        assert fourth is not None
        assert json.loads(fourth)["result"]["contents"]
    finally:
        await runtime.aclose()


async def test_in_process_client_and_inspect(settings: Settings) -> None:
    report = await inspect_in_process(settings, dry_run=True)
    assert report["protocol_version"] == PROTOCOL_VERSION
    assert "search_jobs" in report["tools"]
    assert report["search_error"] is False
    assert report["search_total"] >= 1
    runtime = await build_mcp_runtime(settings, dry_run=True, seed_fixtures=True)
    client = in_process_client(runtime, settings)
    try:
        tools = await client.list_tools()
        assert tools[0]["name"] == "search_jobs"
        ping = await client.ping()
        assert ping["resultType"] == "complete"
    finally:
        await client.aclose()
        await runtime.aclose()


def test_mcp_inspect_cli(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["mcp-inspect", "--format", "json"])
    assert exited.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol_version"] == PROTOCOL_VERSION
    assert "search_jobs" in payload["tools"]
    assert payload["search_total"] >= 1
