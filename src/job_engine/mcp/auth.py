"""Bearer-token authentication and read/draft scope checks for MCP."""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Literal

from job_engine.config import Settings
from job_engine.mcp.protocol import FORBIDDEN, HTTP_FORBIDDEN, HTTP_UNAUTHORIZED, UNAUTHORIZED

McpScope = Literal["read", "draft"]
READ_SCOPE: McpScope = "read"
DRAFT_SCOPE: McpScope = "draft"
ALL_SCOPES: frozenset[McpScope] = frozenset({READ_SCOPE, DRAFT_SCOPE})
DRAFT_TOOLS = frozenset({"generate_application_draft"})
LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient", "testserver"})


class McpAuthError(Exception):
    """Raised when a request is unauthenticated or missing a required scope."""

    def __init__(self, message: str, *, http_status: int, rpc_code: int) -> None:
        super().__init__(message)
        self.message = message
        self.http_status = http_status
        self.rpc_code = rpc_code


@dataclass(frozen=True)
class AuthContext:
    """Authorization outcome for one self-contained MCP request."""

    authenticated: bool
    scopes: frozenset[McpScope]
    dev_mode: bool

    def require(self, scope: McpScope) -> None:
        """Raise when the granted scopes do not include `scope`."""
        if scope in self.scopes:
            return
        if scope == READ_SCOPE and DRAFT_SCOPE in self.scopes:
            return
        raise McpAuthError(
            f"Insufficient scope: '{scope}' is required",
            http_status=HTTP_FORBIDDEN,
            rpc_code=FORBIDDEN,
        )


def parse_scopes(raw: str | list[str] | None) -> frozenset[McpScope]:
    """Parse configured scopes, defaulting to read and draft."""
    if raw is None:
        return ALL_SCOPES
    items = raw if isinstance(raw, list) else [part.strip() for part in raw.split(",")]
    scopes: set[McpScope] = set()
    for item in items:
        value = item.strip().lower()
        if value == READ_SCOPE:
            scopes.add(READ_SCOPE)
        elif value == DRAFT_SCOPE:
            scopes.add(DRAFT_SCOPE)
    return frozenset(scopes) if scopes else ALL_SCOPES


def constant_time_equals(provided: str, expected: str) -> bool:
    """Compare secrets without leaking length through early returns."""
    provided_bytes = provided.encode("utf-8")
    expected_bytes = expected.encode("utf-8")
    if len(provided_bytes) != len(expected_bytes):
        hmac.compare_digest(expected_bytes, expected_bytes)
        return False
    return hmac.compare_digest(provided_bytes, expected_bytes)


def extract_bearer_token(authorization_header: str | None) -> str | None:
    """Return the bearer token from an Authorization header, if present."""
    if authorization_header is None:
        return None
    scheme, _, remainder = authorization_header.strip().partition(" ")
    if scheme.lower() != "bearer" or not remainder.strip():
        return None
    return remainder.strip()


def is_local_host(host: str | None) -> bool:
    """Return True when the peer or Host header is a local testing address."""
    if host is None:
        return False
    cleaned = host.strip().lower().split("%", maxsplit=1)[0]
    if cleaned.startswith("[") and "]" in cleaned:
        cleaned = cleaned[1 : cleaned.index("]")]
    if ":" in cleaned and cleaned.count(":") == 1:
        cleaned = cleaned.split(":", maxsplit=1)[0]
    return cleaned in LOCAL_HOSTS


def authorize_request(
    settings: Settings,
    *,
    presented_token: str | None,
    local_request: bool,
) -> AuthContext:
    """Authenticate one request without consulting prior connection state."""
    expected = (settings.mcp_auth_token or "").strip()
    scopes = parse_scopes(settings.mcp_auth_scopes)
    if not expected:
        if local_request:
            return AuthContext(authenticated=True, scopes=ALL_SCOPES, dev_mode=True)
        raise McpAuthError(
            "MCP authentication is required for non-local requests",
            http_status=HTTP_UNAUTHORIZED,
            rpc_code=UNAUTHORIZED,
        )
    if presented_token is None or not constant_time_equals(presented_token, expected):
        raise McpAuthError(
            "Unauthorized",
            http_status=HTTP_UNAUTHORIZED,
            rpc_code=UNAUTHORIZED,
        )
    return AuthContext(authenticated=True, scopes=scopes, dev_mode=False)


def required_scope_for_tool(tool_name: str) -> McpScope:
    """Return the scope needed to invoke one MCP tool."""
    if tool_name in DRAFT_TOOLS:
        return DRAFT_SCOPE
    return READ_SCOPE
