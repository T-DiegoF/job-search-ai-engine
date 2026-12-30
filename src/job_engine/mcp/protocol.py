"""JSON-RPC 2.0 models and constants for MCP protocol version 2026-07-28."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

PROTOCOL_VERSION = "2026-07-28"
SERVER_NAME = "job-search-ai-engine"
SERVER_VERSION = "0.8.0"
JSONRPC_VERSION = "2.0"

META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
META_AUTHORIZATION = "job_engine/authorization"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
UNSUPPORTED_PROTOCOL_VERSION = -32022
UNAUTHORIZED = 401
FORBIDDEN = 403

HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404

COMPAT_METHODS = frozenset({"initialize", "ping"})
MODERN_METHODS = frozenset(
    {
        "server/discover",
        "tools/list",
        "tools/call",
        "resources/list",
        "resources/templates/list",
        "resources/read",
    }
)
SUPPORTED_METHODS = COMPAT_METHODS | MODERN_METHODS

LIST_TTL_MS = 60_000
READ_TTL_MS = 15_000
DISCOVER_TTL_MS = 3_600_000


class ImplementationInfo(BaseModel):
    """Self-reported client or server identity."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str


class JsonRpcErrorBody(BaseModel):
    """JSON-RPC error object."""

    model_config = ConfigDict(extra="forbid")

    code: int
    message: str
    data: dict[str, Any] | None = None


class JsonRpcRequest(BaseModel):
    """One JSON-RPC request. Notifications omit `id`."""

    model_config = ConfigDict(extra="allow")

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None = None
    method: str
    params: dict[str, Any] | None = None

    @field_validator("method")
    @classmethod
    def require_method(cls, value: str) -> str:
        method = value.strip()
        if not method:
            raise ValueError("method must not be empty")
        return method

    @property
    def is_notification(self) -> bool:
        """Return True when the message has no request id."""
        return self.id is None


class JsonRpcSuccess(BaseModel):
    """JSON-RPC success response."""

    model_config = ConfigDict(extra="forbid")

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int
    result: dict[str, Any]


class JsonRpcFailure(BaseModel):
    """JSON-RPC error response."""

    model_config = ConfigDict(extra="forbid")

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None = None
    error: JsonRpcErrorBody


def server_info() -> dict[str, str]:
    """Return the server identity advertised on every result."""
    return {"name": SERVER_NAME, "version": SERVER_VERSION}


def server_capabilities() -> dict[str, Any]:
    """Return tools and resources capabilities without list-changed sessions."""
    return {"tools": {}, "resources": {}}


def success_result(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach 2026-07-28 result metadata to a handler payload."""
    result = dict(payload)
    result.setdefault("resultType", "complete")
    meta = dict(result.get("_meta") or {})
    meta[META_SERVER_INFO] = server_info()
    result["_meta"] = meta
    return result


def error_payload(
    *,
    request_id: str | int | None,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-RPC error response body."""
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error}


def success_payload(request_id: str | int, result: dict[str, Any]) -> dict[str, Any]:
    """Build a JSON-RPC success response body."""
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": success_result(result)}


def extract_meta(params: dict[str, Any] | None) -> dict[str, Any]:
    """Return the `_meta` object from request params, if present."""
    if not params:
        return {}
    raw = params.get("_meta")
    if isinstance(raw, dict):
        return raw
    return {}


def default_request_meta() -> dict[str, Any]:
    """Return the required modern `_meta` fields for this server's client."""
    return {
        META_PROTOCOL_VERSION: PROTOCOL_VERSION,
        META_CLIENT_INFO: {"name": "job-engine-mcp-client", "version": SERVER_VERSION},
        META_CLIENT_CAPABILITIES: {},
    }
