"""Async MCP client for HTTP, stdio, and in-process transports."""

from __future__ import annotations

import json
from typing import Any, Protocol

import httpx

from job_engine.config import Settings
from job_engine.mcp.auth import authorize_request
from job_engine.mcp.protocol import (
    META_AUTHORIZATION,
    PROTOCOL_VERSION,
    default_request_meta,
)
from job_engine.mcp.runtime import MCPRuntime
from job_engine.mcp.server import MCPServer


class MCPTransport(Protocol):
    """Minimal request/response transport used by MCPClient."""

    async def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one JSON-RPC request and return the decoded response."""

    async def aclose(self) -> None:
        """Release transport resources."""


class InProcessTransport:
    """Call an MCPServer in the same process without sockets."""

    def __init__(
        self,
        runtime: MCPRuntime,
        settings: Settings,
        *,
        token: str | None = None,
    ) -> None:
        self._runtime = runtime
        self._settings = settings
        self._token = token
        self._server = MCPServer(runtime)

    async def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        auth = authorize_request(
            self._settings,
            presented_token=self._token,
            local_request=True,
        )
        response = await self._server.handle_payload(payload, auth, require_modern_meta=True)
        if response is None:
            return {"jsonrpc": "2.0", "result": {}}
        return response

    async def aclose(self) -> None:
        return None


class HttpTransport:
    """POST JSON-RPC messages to a Streamable HTTP `/mcp` endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout_seconds: float = 20.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + "/mcp"
        self._token = token
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            "Mcp-Method": str(payload.get("method") or ""),
        }
        params = payload.get("params")
        if isinstance(params, dict):
            name = params.get("name") or params.get("uri")
            if isinstance(name, str) and name:
                headers["Mcp-Name"] = name
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        response = await self._client.post(self._url, json=payload, headers=headers)
        body = response.json()
        if not isinstance(body, dict):
            raise RuntimeError("MCP HTTP response was not a JSON object")
        return body

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class StdioTransport:
    """Exchange newline-delimited JSON-RPC with a stdio MCP process."""

    def __init__(self, process: Any) -> None:
        self._process = process

    async def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        import asyncio

        stdin = self._process.stdin
        stdout = self._process.stdout
        if stdin is None or stdout is None:
            raise RuntimeError("stdio process is missing stdin or stdout")
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        stdin.write(line.encode("utf-8"))
        await stdin.drain()
        raw = await asyncio.wait_for(stdout.readline(), timeout=30)
        decoded = json.loads(raw.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise RuntimeError("MCP stdio response was not a JSON object")
        return decoded

    async def aclose(self) -> None:
        return None


class MCPClient:
    """Discover and invoke MCP tools and resources over any supported transport."""

    def __init__(self, transport: MCPTransport, *, token: str | None = None) -> None:
        self._transport = transport
        self._token = token
        self._next_id = 1

    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._transport.aclose()

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one self-contained JSON-RPC request with modern `_meta`."""
        request_id = self._next_id
        self._next_id += 1
        body_params = dict(params or {})
        meta = default_request_meta()
        if self._token:
            meta[META_AUTHORIZATION] = f"Bearer {self._token}"
        existing_meta = body_params.get("_meta")
        if isinstance(existing_meta, dict):
            merged = dict(meta)
            merged.update(existing_meta)
            body_params["_meta"] = merged
        else:
            body_params["_meta"] = meta
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": body_params,
        }
        response = await self._transport.send(payload)
        if "error" in response:
            error = response["error"]
            message = error.get("message") if isinstance(error, dict) else "MCP request failed"
            raise RuntimeError(str(message))
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("MCP response missing result object")
        return result

    async def initialize(self) -> dict[str, Any]:
        """Call the compatibility initialize method without creating a session."""
        return await self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "job-engine-mcp-client", "version": "0.8.0"},
            },
        )

    async def discover(self) -> dict[str, Any]:
        """Call `server/discover` for protocol 2026-07-28 capabilities."""
        return await self.request("server/discover")

    async def ping(self) -> dict[str, Any]:
        """Call the compatibility ping method."""
        return await self.request("ping")

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return the server tool catalog."""
        result = await self.request("tools/list")
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise RuntimeError("tools/list did not return a tools array")
        return [item for item in tools if isinstance(item, dict)]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke one tool and return the MCP tools/call result."""
        return await self.request("tools/call", {"name": name, "arguments": arguments or {}})

    async def list_resources(self) -> list[dict[str, Any]]:
        """Return currently advertised resources."""
        result = await self.request("resources/list")
        resources = result.get("resources")
        if not isinstance(resources, list):
            raise RuntimeError("resources/list did not return a resources array")
        return [item for item in resources if isinstance(item, dict)]

    async def list_resource_templates(self) -> list[dict[str, Any]]:
        """Return parameterized resource templates."""
        result = await self.request("resources/templates/list")
        templates = result.get("resourceTemplates")
        if not isinstance(templates, list):
            raise RuntimeError("resources/templates/list did not return templates")
        return [item for item in templates if isinstance(item, dict)]

    async def read_resource(self, uri: str) -> dict[str, Any]:
        """Read one resource URI."""
        return await self.request("resources/read", {"uri": uri})


def in_process_client(
    runtime: MCPRuntime,
    settings: Settings,
    *,
    token: str | None = None,
) -> MCPClient:
    """Build a client that talks to an in-process MCP runtime."""
    return MCPClient(InProcessTransport(runtime, settings, token=token), token=token)
