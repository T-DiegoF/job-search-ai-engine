# ADR-007: Stateless MCP Server, Resources, Tools, and Scoped Auth

- Status: Accepted
- Date: 2026-12-30
- Module: 7

## Context

Modules 0–6 ingest postings, extract cards, rank jobs, draft cited applications, and research companies. The syllabus next asks for an MCP server so a compatible assistant can query that job search. The protocol revision to study is **2026-07-28**: MCP moved to a **stateless core**. Older tutorials still describe an `initialize` handshake, `Mcp-Session-Id`, and sticky server memory. Those assumptions break horizontal scaling and leave many public examples outdated.

Two product constraints stay in force. The assistant may read the search and may create drafts. It must never send an application. Authorization therefore has to be request-scoped, constant-time, and split into `read` versus `draft`.

## Decision

### Stateless 2026-07-28 core

Every JSON-RPC call is self-contained. Protocol version, client capabilities, and credentials travel with the request (`MCP-Protocol-Version` on HTTP, `_meta` on every transport). The server does not keep a session table and does not require connection affinity. Any replica can answer `tools/list`, `tools/call`, or `resources/read`.

`server/discover` advertises protocol `2026-07-28`, `tools`, and `resources`. `initialize` and `ping` remain as compatibility methods for assistants that still open with a handshake, but they do **not** create server-side session state. A later `tools/call` succeeds even if it never saw `initialize`.

List and read results include `resultType: "complete"` plus cache hints (`ttlMs`, `cacheScope`) so clients can reuse catalogs without polling a session.

### Tools and resources over existing services

The MCP layer is an adapter, not a second business stack:

- Tools: `search_jobs`, `get_job_card`, `list_applications`, `get_company_research`, `generate_application_draft`
- Resources: `job://postings`, `job://cards/{job_id}`, `job://applications`, `job://research/{company}`

Search reuses Module 4 ranking and fit/gap explanations. Cards reuse Module 2 extraction. Research reuses the Module 6 cited report, including public hiring contacts and `missing_information`. Draft generation reuses Module 5 and always stores `pending_review`. The draft tool sets `sent: false`.

### Transports

**Streamable HTTP** is mounted at `POST /mcp` on the existing FastAPI app. Each POST is one JSON-RPC request. The handler validates `MCP-Protocol-Version: 2026-07-28`, optional `Mcp-Method` / `Mcp-Name`, and local `Origin` values.

**stdio** is `python -m job_engine mcp-serve --transport stdio`. Messages are newline-delimited JSON-RPC on stdin/stdout. Logs stay on stderr. Desktop assistants can launch this process without opening an HTTP port.

HTTP fits remote or multi-client use behind a load balancer. stdio fits a local assistant that owns the process lifetime. Both transports share the same server object and the same per-request auth check.

### Read and draft scopes

When `MCP_AUTH_TOKEN` is set, every request must present that bearer token. Comparison uses `hmac.compare_digest`. `MCP_AUTH_SCOPES` grants `read`, `draft`, or both. Read covers listing and retrieval. Draft is required for `generate_application_draft`. A read-only token never sees the draft tool in `tools/list` and receives HTTP 403 / JSON-RPC forbidden if it tries to call it.

If the token is unset, the server opens only for local requests (`localhost`, `127.0.0.1`, and the test client). That keeps laptop demos simple without exposing an unauthenticated non-local endpoint. Missing or wrong tokens return 401. Insufficient scope returns 403.

Human approval stays outside MCP. Assistants can prepare a draft; they cannot approve or send it.

## Consequences

- Module 8 can orchestrate the same tools without inventing a second integration surface.
- CI stays offline: fixture ingest, in-memory stores, in-process inspect, and no MCP SDK dependency.
- Compatible assistants can query the job search over HTTP or stdio using the configuration snippets in the README.
