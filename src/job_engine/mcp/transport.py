"""Streamable HTTP and stdio transports for the stateless MCP server."""

from __future__ import annotations

import json
import sys
from typing import Any
from urllib.parse import urlparse

from fastapi import Request
from fastapi.responses import JSONResponse, Response

from job_engine.config import Settings
from job_engine.mcp.auth import (
    McpAuthError,
    authorize_request,
    extract_bearer_token,
    is_local_host,
)
from job_engine.mcp.protocol import (
    HEADER_MISMATCH,
    HTTP_BAD_REQUEST,
    INVALID_REQUEST,
    META_AUTHORIZATION,
    META_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    PROTOCOL_VERSION,
    UNSUPPORTED_PROTOCOL_VERSION,
    error_payload,
    extract_meta,
)
from job_engine.mcp.runtime import MCPRuntime
from job_engine.mcp.server import MCPProtocolError, MCPServer, parse_error_response

ALLOWED_ORIGIN_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def origin_allowed(origin: str | None) -> bool:
    """Allow missing Origin (non-browser clients) and local browser origins."""
    if origin is None or not origin.strip():
        return True
    parsed = urlparse(origin.strip())
    host = (parsed.hostname or "").lower()
    return host in ALLOWED_ORIGIN_HOSTS


def presented_token_from_http(request: Request, payload: dict[str, Any] | None) -> str | None:
    """Read a bearer token from the HTTP header or per-request `_meta`."""
    header_token = extract_bearer_token(request.headers.get("authorization"))
    if header_token is not None:
        return header_token
    if payload is None:
        return None
    params = payload.get("params")
    meta = extract_meta(params if isinstance(params, dict) else None)
    raw = meta.get(META_AUTHORIZATION)
    if isinstance(raw, str):
        return extract_bearer_token(raw) or raw.strip() or None
    return None


def local_http_request(request: Request) -> bool:
    """Return True when the HTTP peer or Host header is local."""
    client_host = request.client.host if request.client is not None else None
    header_host = request.headers.get("host")
    return is_local_host(client_host) or is_local_host(header_host)


def validate_http_headers(request: Request, payload: dict[str, Any]) -> None:
    """Reject mismatched or missing Streamable HTTP routing headers."""
    header_version = request.headers.get("mcp-protocol-version")
    method = payload.get("method")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    meta = extract_meta(params if isinstance(params, dict) else None)
    body_version = meta.get(META_PROTOCOL_VERSION)
    if not header_version:
        raise MCPProtocolError(
            "Missing MCP-Protocol-Version header",
            code=HEADER_MISMATCH,
            http_status=HTTP_BAD_REQUEST,
        )
    if header_version != PROTOCOL_VERSION:
        raise MCPProtocolError(
            "Unsupported protocol version",
            code=UNSUPPORTED_PROTOCOL_VERSION,
            data={"supported": [PROTOCOL_VERSION], "requested": header_version},
            http_status=HTTP_BAD_REQUEST,
        )
    if body_version is not None and body_version != header_version:
        raise MCPProtocolError(
            "MCP-Protocol-Version does not match request _meta",
            code=HEADER_MISMATCH,
            http_status=HTTP_BAD_REQUEST,
        )
    header_method = request.headers.get("mcp-method")
    if header_method and isinstance(method, str) and header_method != method:
        raise MCPProtocolError(
            "Mcp-Method does not match request body",
            code=HEADER_MISMATCH,
            http_status=HTTP_BAD_REQUEST,
        )
    _validate_mcp_name(request, method if isinstance(method, str) else "", params)


def _validate_mcp_name(request: Request, method: str, params: Any) -> None:
    if method not in {"tools/call", "resources/read"}:
        return
    header_name = request.headers.get("mcp-name")
    if not header_name or not isinstance(params, dict):
        return
    expected = params.get("name") if method == "tools/call" else params.get("uri")
    if isinstance(expected, str) and header_name != expected:
        raise MCPProtocolError(
            "Mcp-Name does not match request body",
            code=HEADER_MISMATCH,
            http_status=HTTP_BAD_REQUEST,
        )


def http_status_for_rpc(response: dict[str, Any] | None) -> int:
    """Map a JSON-RPC response onto the Streamable HTTP status code."""
    if response is None:
        return 202
    error = response.get("error")
    if not isinstance(error, dict):
        return 200
    data = error.get("data")
    if isinstance(data, dict) and isinstance(data.get("http_status"), int):
        return int(data["http_status"])
    code = error.get("code")
    if code == METHOD_NOT_FOUND:
        return 404
    if code in {PARSE_ERROR, INVALID_REQUEST, HEADER_MISMATCH, UNSUPPORTED_PROTOCOL_VERSION}:
        return 400
    if code == -32602:
        return 400
    return 200


async def handle_http_mcp(
    request: Request,
    runtime: MCPRuntime,
    settings: Settings,
) -> Response:
    """Handle one stateless Streamable HTTP POST to `/mcp`."""
    if not origin_allowed(request.headers.get("origin")):
        return JSONResponse(
            error_payload(request_id=None, code=INVALID_REQUEST, message="Invalid Origin"),
            status_code=403,
        )
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(parse_error_response(), status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse(
            error_payload(request_id=None, code=INVALID_REQUEST, message="Invalid Request"),
            status_code=400,
        )
    request_id = payload.get("id") if isinstance(payload.get("id"), str | int) else None
    try:
        validate_http_headers(request, payload)
        auth = authorize_request(
            settings,
            presented_token=presented_token_from_http(request, payload),
            local_request=local_http_request(request),
        )
        server = MCPServer(runtime)
        rpc_response = await server.handle_payload(payload, auth, require_modern_meta=True)
    except McpAuthError as exc:
        body = error_payload(
            request_id=request_id,
            code=exc.rpc_code,
            message=exc.message,
            data={"http_status": exc.http_status},
        )
        return JSONResponse(body, status_code=exc.http_status)
    except MCPProtocolError as exc:
        body = error_payload(
            request_id=request_id,
            code=exc.code,
            message=exc.message,
            data=exc.data,
        )
        return JSONResponse(body, status_code=exc.http_status)
    if rpc_response is None:
        return Response(status_code=202)
    return JSONResponse(rpc_response, status_code=http_status_for_rpc(rpc_response))


def presented_token_from_stdio(payload: dict[str, Any]) -> str | None:
    """Read a bearer token from stdio `_meta` authorization."""
    params = payload.get("params")
    meta = extract_meta(params if isinstance(params, dict) else None)
    raw = meta.get(META_AUTHORIZATION)
    if isinstance(raw, str):
        return extract_bearer_token(raw) or raw.strip() or None
    return None


async def handle_stdio_message(
    raw_line: str,
    runtime: MCPRuntime,
    settings: Settings,
) -> str | None:
    """Handle one newline-delimited JSON-RPC message from stdin."""
    line = raw_line.strip()
    if not line:
        return None
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return json.dumps(parse_error_response())
    if not isinstance(payload, dict):
        return json.dumps(
            error_payload(request_id=None, code=INVALID_REQUEST, message="Invalid Request")
        )
    request_id = payload.get("id") if isinstance(payload.get("id"), str | int) else None
    try:
        auth = authorize_request(
            settings,
            presented_token=presented_token_from_stdio(payload),
            local_request=True,
        )
        server = MCPServer(runtime)
        response = await server.handle_payload(payload, auth, require_modern_meta=True)
    except McpAuthError as exc:
        response = error_payload(
            request_id=request_id,
            code=exc.rpc_code,
            message=exc.message,
            data={"http_status": exc.http_status},
        )
    if response is None:
        return None
    return json.dumps(response, default=str)


async def serve_stdio(runtime: MCPRuntime, settings: Settings) -> None:
    """Read JSON-RPC lines from stdin and write responses to stdout."""
    while True:
        raw = await _read_stdin_line()
        if raw is None:
            return
        response = await handle_stdio_message(raw, runtime, settings)
        if response is None:
            continue
        sys.stdout.write(response + "\n")
        sys.stdout.flush()


async def _read_stdin_line() -> str | None:
    import asyncio

    line = await asyncio.to_thread(sys.stdin.readline)
    if line == "":
        return None
    return line
