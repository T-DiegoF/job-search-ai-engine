"""End-to-end MCP inspect session used by the CLI and tests."""

from __future__ import annotations

from typing import Any

from job_engine.config import Settings
from job_engine.mcp.client import HttpTransport, MCPClient, in_process_client
from job_engine.mcp.protocol import PROTOCOL_VERSION
from job_engine.mcp.runtime import build_mcp_runtime


async def run_inspect_session(
    client: MCPClient,
    *,
    search_query: str = "backend python remote",
) -> dict[str, Any]:
    """Run initialize, discovery, listing, search, and a sample resource read."""
    initialized = await client.initialize()
    discovered = await client.discover()
    tools = await client.list_tools()
    resources = await client.list_resources()
    templates = await client.list_resource_templates()
    search = await client.call_tool(
        "search_jobs",
        {"query": search_query, "mode": "hybrid", "top_k": 3, "apply_hard_filters": False},
    )
    postings = await client.read_resource("job://postings")
    search_payload = _tool_payload(search)
    return {
        "protocol_version": initialized.get("protocolVersion") or PROTOCOL_VERSION,
        "capabilities": initialized.get("capabilities") or discovered.get("capabilities"),
        "supported_versions": discovered.get("supportedVersions"),
        "tools": [item.get("name") for item in tools],
        "resources": [item.get("uri") for item in resources],
        "templates": [item.get("uriTemplate") for item in templates],
        "search_total": search_payload.get("total_returned"),
        "search_error": search.get("isError"),
        "postings_bytes": _resource_size(postings),
    }


def render_inspect_summary(report: dict[str, Any]) -> str:
    """Render a compact human-readable inspect summary."""
    tools = ", ".join(str(name) for name in report.get("tools") or [])
    resources = ", ".join(str(uri) for uri in report.get("resources") or [])
    lines = [
        "MCP inspect summary",
        f"protocol: {report.get('protocol_version')}",
        f"tools: {tools}",
        f"resources: {resources}",
        f"search_jobs returned: {report.get('search_total')}",
        f"job://postings bytes: {report.get('postings_bytes')}",
    ]
    return "\n".join(lines)


async def inspect_in_process(
    settings: Settings,
    *,
    dry_run: bool = True,
    token: str | None = None,
) -> dict[str, Any]:
    """Seed fixture jobs and inspect an in-process MCP server."""
    runtime = await build_mcp_runtime(settings, dry_run=dry_run, seed_fixtures=True)
    client = in_process_client(runtime, settings, token=token)
    try:
        return await run_inspect_session(client)
    finally:
        await client.aclose()
        await runtime.aclose()


async def inspect_http(
    settings: Settings,
    *,
    base_url: str,
    token: str | None = None,
) -> dict[str, Any]:
    """Inspect a running Streamable HTTP MCP endpoint."""
    del settings
    client = MCPClient(HttpTransport(base_url, token=token), token=token)
    try:
        return await run_inspect_session(client)
    finally:
        await client.aclose()


def _tool_payload(result: dict[str, Any]) -> dict[str, Any]:
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    return {}


def _resource_size(result: dict[str, Any]) -> int:
    contents = result.get("contents")
    if not isinstance(contents, list) or not contents:
        return 0
    first = contents[0]
    if not isinstance(first, dict):
        return 0
    text = first.get("text")
    return len(text) if isinstance(text, str) else 0
