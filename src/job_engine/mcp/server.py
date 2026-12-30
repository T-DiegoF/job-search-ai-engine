"""Stateless MCP server: each JSON-RPC request is handled independently."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from job_engine.mcp.auth import AuthContext, McpAuthError, required_scope_for_tool
from job_engine.mcp.catalog import (
    ResourceError,
    ToolCallError,
    execute_tool,
    list_resource_templates,
    list_resources,
    read_resource,
    text_content,
    tool_definitions,
)
from job_engine.mcp.protocol import (
    COMPAT_METHODS,
    DISCOVER_TTL_MS,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    LIST_TTL_MS,
    META_CLIENT_CAPABILITIES,
    META_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    PROTOCOL_VERSION,
    READ_TTL_MS,
    SERVER_NAME,
    SERVER_VERSION,
    JsonRpcRequest,
    error_payload,
    extract_meta,
    server_capabilities,
    success_payload,
)
from job_engine.mcp.runtime import MCPRuntime


class MCPProtocolError(Exception):
    """JSON-RPC protocol failure raised while validating one request."""

    def __init__(
        self,
        message: str,
        *,
        code: int,
        data: dict[str, Any] | None = None,
        http_status: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.data = data
        self.http_status = http_status


class MCPServer:
    """Handle MCP JSON-RPC methods without sticky session state."""

    def __init__(self, runtime: MCPRuntime) -> None:
        self._runtime = runtime

    async def handle_payload(
        self,
        payload: Any,
        auth: AuthContext,
        *,
        require_modern_meta: bool = True,
    ) -> dict[str, Any] | None:
        """Validate and dispatch one decoded JSON-RPC message."""
        request = self._parse_request(payload)
        if request.is_notification:
            return None
        assert request.id is not None
        try:
            self._validate_protocol(request, require_modern_meta=require_modern_meta)
            result = await self._dispatch(request, auth)
        except McpAuthError as exc:
            return error_payload(
                request_id=request.id,
                code=exc.rpc_code,
                message=exc.message,
                data={"http_status": exc.http_status},
            )
        except MCPProtocolError as exc:
            return error_payload(
                request_id=request.id,
                code=exc.code,
                message=exc.message,
                data=exc.data,
            )
        except ResourceError as exc:
            return error_payload(
                request_id=request.id,
                code=exc.code,
                message=exc.message,
                data={"uri": exc.uri},
            )
        except Exception as exc:
            return error_payload(
                request_id=request.id,
                code=INTERNAL_ERROR,
                message="Internal error",
                data={"detail": str(exc)},
            )
        return success_payload(request.id, result)

    def _parse_request(self, payload: Any) -> JsonRpcRequest:
        if not isinstance(payload, dict):
            raise MCPProtocolError("Invalid Request", code=INVALID_REQUEST)
        try:
            return JsonRpcRequest.model_validate(payload)
        except ValidationError as exc:
            raise MCPProtocolError(
                "Invalid Request",
                code=INVALID_REQUEST,
                data={"detail": str(exc)},
            ) from exc

    def _validate_protocol(self, request: JsonRpcRequest, *, require_modern_meta: bool) -> None:
        meta = extract_meta(request.params)
        version = meta.get(META_PROTOCOL_VERSION)
        if request.method in COMPAT_METHODS and not require_modern_meta:
            return
        if request.method in COMPAT_METHODS and version is None:
            return
        if version is None or META_CLIENT_CAPABILITIES not in meta:
            raise MCPProtocolError(
                "Missing required per-request protocol metadata",
                code=INVALID_PARAMS,
                data={"required": [META_PROTOCOL_VERSION, META_CLIENT_CAPABILITIES]},
            )
        if version != PROTOCOL_VERSION:
            raise MCPProtocolError(
                "Unsupported protocol version",
                code=-32022,
                data={"supported": [PROTOCOL_VERSION], "requested": version},
            )

    async def _dispatch(self, request: JsonRpcRequest, auth: AuthContext) -> dict[str, Any]:
        params = request.params or {}
        handlers = {
            "initialize": self._initialize,
            "ping": self._ping,
            "server/discover": self._discover,
            "tools/list": self._tools_list,
            "tools/call": self._tools_call,
            "resources/list": self._resources_list,
            "resources/templates/list": self._templates_list,
            "resources/read": self._resources_read,
        }
        handler = handlers.get(request.method)
        if handler is None:
            raise MCPProtocolError(
                f"Method not found: {request.method}",
                code=METHOD_NOT_FOUND,
                http_status=404,
            )
        if request.method not in {"initialize", "ping", "server/discover"}:
            auth.require("read")
        return await handler(params, auth)

    async def _initialize(self, params: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        del params, auth
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": server_capabilities(),
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": (
                "Stateless job-search MCP server. Query postings, JobCards, "
                "application drafts, and cited company research. Draft tools "
                "never send applications."
            ),
        }

    async def _ping(self, params: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        del params, auth
        return {}

    async def _discover(self, params: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        del params, auth
        return {
            "supportedVersions": [PROTOCOL_VERSION],
            "capabilities": server_capabilities(),
            "instructions": (
                "Each request carries protocol version, client capabilities, "
                "and authorization. No session handshake is required."
            ),
            "ttlMs": DISCOVER_TTL_MS,
            "cacheScope": "public",
        }

    async def _tools_list(self, params: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        del params
        tools = tool_definitions()
        if "draft" not in auth.scopes:
            tools = [item for item in tools if item["name"] != "generate_application_draft"]
        return {"tools": tools, "ttlMs": LIST_TTL_MS, "cacheScope": "private"}

    async def _tools_call(self, params: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise MCPProtocolError("tools/call requires params.name", code=INVALID_PARAMS)
        tool_name = name.strip()
        known = {item["name"] for item in tool_definitions()}
        if tool_name not in known:
            raise MCPProtocolError(
                f"Unknown tool: {tool_name}",
                code=METHOD_NOT_FOUND,
                data={"name": tool_name},
            )
        auth.require(required_scope_for_tool(tool_name))
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise MCPProtocolError("tools/call arguments must be an object", code=INVALID_PARAMS)
        try:
            payload = await execute_tool(self._runtime, tool_name, arguments)
        except ToolCallError as exc:
            return {"content": text_content({"error": exc.message}), "isError": True}
        return {"content": text_content(payload), "isError": False, "structuredContent": payload}

    async def _resources_list(self, params: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        del params, auth
        resources = await list_resources(self._runtime)
        return {"resources": resources, "ttlMs": LIST_TTL_MS, "cacheScope": "private"}

    async def _templates_list(self, params: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        del params, auth
        return {
            "resourceTemplates": list_resource_templates(),
            "ttlMs": LIST_TTL_MS,
            "cacheScope": "public",
        }

    async def _resources_read(self, params: dict[str, Any], auth: AuthContext) -> dict[str, Any]:
        del auth
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            raise MCPProtocolError("resources/read requires params.uri", code=INVALID_PARAMS)
        result = await read_resource(self._runtime, uri.strip())
        result["ttlMs"] = READ_TTL_MS
        result["cacheScope"] = "private"
        return result


def parse_error_response(message: str = "Parse error") -> dict[str, Any]:
    """Return a JSON-RPC parse-error response with a null id."""
    return error_payload(request_id=None, code=PARSE_ERROR, message=message)
