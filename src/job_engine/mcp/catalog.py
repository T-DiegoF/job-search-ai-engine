"""MCP tool and resource catalogs backed by existing job-search services."""

from __future__ import annotations

import json
from typing import Any, Literal
from urllib.parse import quote, unquote

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from job_engine.applications.models import ApprovalStatus
from job_engine.applications.service import JobNotFoundError
from job_engine.db.repository import JobListFilters
from job_engine.domain.job_card import make_job_posting_id
from job_engine.mcp.protocol import INVALID_PARAMS
from job_engine.mcp.runtime import MCPRuntime
from job_engine.search.models import RetrievalMode
from job_engine.security.policy import EGRESS_TOOLS, default_policy_engine

POSTINGS_URI = "job://postings"
APPLICATIONS_URI = "job://applications"
CARD_URI_PREFIX = "job://cards/"
RESEARCH_URI_PREFIX = "job://research/"
JSON_MIME = "application/json"


class ToolCallError(Exception):
    """Raised when a tool cannot complete and should return isError content."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ResourceError(Exception):
    """Raised when a resource URI is unknown or cannot be read."""

    def __init__(self, message: str, *, uri: str) -> None:
        super().__init__(message)
        self.message = message
        self.uri = uri
        self.code = INVALID_PARAMS


class SearchJobsInput(BaseModel):
    """Arguments for hybrid, keyword, or vector job search."""

    model_config = ConfigDict(extra="forbid")

    query: str | None = None
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=10, ge=1, le=50)
    apply_hard_filters: bool = True
    rerank: bool = True


class GetJobCardInput(BaseModel):
    """Arguments for fetching one posting and its validated JobCard."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=3)


class ListApplicationsInput(BaseModel):
    """Arguments for listing application packages by approval status."""

    model_config = ConfigDict(extra="forbid")

    status: ApprovalStatus | None = None
    limit: int = Field(default=50, ge=1, le=200)


class GetCompanyResearchInput(BaseModel):
    """Arguments for retrieving or running cited company research."""

    model_config = ConfigDict(extra="forbid")

    company: str = Field(min_length=1, max_length=200)
    run_if_missing: bool = True
    mode: Literal["fixture", "live"] = "fixture"


class GenerateApplicationDraftInput(BaseModel):
    """Arguments for creating a pending-review application draft."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=3)


TOOL_MODELS: dict[str, type[BaseModel]] = {
    "search_jobs": SearchJobsInput,
    "get_job_card": GetJobCardInput,
    "list_applications": ListApplicationsInput,
    "get_company_research": GetCompanyResearchInput,
    "generate_application_draft": GenerateApplicationDraftInput,
}

TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "search_jobs",
        "description": (
            "Search ingested jobs with keyword, vector, or hybrid ranking, "
            "hard filters, and fit/gap explanations."
        ),
        "inputSchema": SearchJobsInput.model_json_schema(),
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "get_job_card",
        "description": "Fetch the validated JobCard and raw posting details for one job_id.",
        "inputSchema": GetJobCardInput.model_json_schema(),
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "list_applications",
        "description": (
            "List generated application packages filtered by approval status "
            "(pending_review, approved, or rejected)."
        ),
        "inputSchema": ListApplicationsInput.model_json_schema(),
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    {
        "name": "get_company_research",
        "description": (
            "Retrieve or run a cited company research report, including public "
            "hiring contacts and missing_information."
        ),
        "inputSchema": GetCompanyResearchInput.model_json_schema(),
        "annotations": {"readOnlyHint": True, "idempotentHint": False},
    },
    {
        "name": "generate_application_draft",
        "description": (
            "Generate a grounded, cited application draft in pending_review. "
            "This tool never sends email or submits an application."
        ),
        "inputSchema": GenerateApplicationDraftInput.model_json_schema(),
        "annotations": {"readOnlyHint": False, "idempotentHint": False},
    },
)

RESOURCE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "uriTemplate": "job://cards/{job_id}",
        "name": "job_card",
        "description": "Validated JobCard JSON for one posting.",
        "mimeType": JSON_MIME,
    },
    {
        "uriTemplate": "job://research/{company}",
        "name": "company_research",
        "description": "Cited company research report JSON.",
        "mimeType": JSON_MIME,
    },
)


def tool_definitions() -> list[dict[str, Any]]:
    """Return tools in a deterministic name order."""
    return [dict(item) for item in TOOL_DEFINITIONS]


def parse_tool_arguments(name: str, arguments: dict[str, Any] | None) -> BaseModel:
    """Validate tool arguments against the registered Pydantic model."""
    model = TOOL_MODELS.get(name)
    if model is None:
        raise ToolCallError(f"Unknown tool: {name}")
    try:
        return model.model_validate(arguments or {})
    except ValidationError as exc:
        raise ToolCallError(f"Invalid arguments for {name}: {exc}") from exc


def text_content(payload: Any) -> list[dict[str, str]]:
    """Wrap a JSON-serializable payload as MCP text content."""
    return [{"type": "text", "text": json.dumps(payload, default=str, indent=2)}]


async def execute_tool(runtime: MCPRuntime, name: str, arguments: dict[str, Any] | None) -> Any:
    """Dispatch one validated tool call to the matching application service."""
    if name in EGRESS_TOOLS:
        decision = await default_policy_engine().authorize_tool(name, read_only=False)
        raise ToolCallError(decision.reason)
    parsed = parse_tool_arguments(name, arguments)
    handlers = {
        "search_jobs": _search_jobs,
        "get_job_card": _get_job_card,
        "list_applications": _list_applications,
        "get_company_research": _get_company_research,
        "generate_application_draft": _generate_application_draft,
    }
    handler = handlers.get(name)
    if handler is None:
        raise ToolCallError(f"Unknown tool: {name}")
    return await handler(runtime, parsed)


async def _search_jobs(runtime: MCPRuntime, parsed: BaseModel) -> dict[str, Any]:
    payload = SearchJobsInput.model_validate(parsed.model_dump())
    results = await runtime.search.ranked_search(
        mode=payload.mode,
        top_k=payload.top_k,
        apply_hard_filters=payload.apply_hard_filters,
        rerank=payload.rerank,
        query=payload.query,
    )
    return {
        "mode": payload.mode,
        "query": payload.query or "candidate profile",
        "total_returned": len(results),
        "results": [item.model_dump(mode="json") for item in results],
    }


async def _ensure_card(runtime: MCPRuntime, job_id: str) -> Any:
    card = await runtime.cards.get(job_id)
    if card is not None:
        return card
    job = await runtime.jobs.get_by_public_id(job_id)
    if job is None:
        raise ToolCallError(f"Job posting not found: {job_id}")
    extracted = await runtime.extractor.extract(job)
    await runtime.cards.upsert(extracted.card)
    return extracted.card


async def _get_job_card(runtime: MCPRuntime, parsed: BaseModel) -> dict[str, Any]:
    payload = GetJobCardInput.model_validate(parsed.model_dump())
    job = await runtime.jobs.get_by_public_id(payload.job_id)
    if job is None:
        raise ToolCallError(f"Job posting not found: {payload.job_id}")
    card = await _ensure_card(runtime, payload.job_id)
    return {
        "job_id": payload.job_id,
        "job": job.model_dump(mode="json"),
        "card": card.model_dump(mode="json"),
    }


async def _list_applications(runtime: MCPRuntime, parsed: BaseModel) -> dict[str, Any]:
    payload = ListApplicationsInput.model_validate(parsed.model_dump())
    fetch_limit = 200 if payload.status is not None else payload.limit
    packages = await runtime.applications.list_packages(limit=fetch_limit)
    if payload.status is not None:
        packages = [item for item in packages if item.status == payload.status][: payload.limit]
    return {
        "status": payload.status,
        "total_returned": len(packages),
        "applications": [item.model_dump(mode="json") for item in packages],
    }


async def _get_company_research(runtime: MCPRuntime, parsed: BaseModel) -> dict[str, Any]:
    payload = GetCompanyResearchInput.model_validate(parsed.model_dump())
    company = " ".join(payload.company.split())
    report = await runtime.research.get(company)
    ran = False
    if report is None and payload.run_if_missing:
        report = await runtime.research.research(company, source_mode=payload.mode)
        ran = True
    if report is None:
        raise ToolCallError(f"Company research report not found: {company}")
    body = report.model_dump(mode="json")
    body["retrieved_from_store"] = not ran
    return body


async def _generate_application_draft(runtime: MCPRuntime, parsed: BaseModel) -> dict[str, Any]:
    payload = GenerateApplicationDraftInput.model_validate(parsed.model_dump())
    try:
        package = await runtime.applications.generate_for_job(
            payload.job_id,
            model=runtime.settings.llm_default_model,
            budget_tokens=runtime.settings.context_budget_tokens,
        )
    except JobNotFoundError as exc:
        raise ToolCallError(f"Job posting not found: {payload.job_id}") from exc
    dumped = package.model_dump(mode="json")
    dumped["sent"] = False
    dumped["draft_only"] = True
    return dumped


async def list_resources(runtime: MCPRuntime) -> list[dict[str, Any]]:
    """Return static collections plus currently stored cards and reports."""
    resources: list[dict[str, Any]] = [
        {
            "uri": POSTINGS_URI,
            "name": "job_postings",
            "description": "JSON list of ingested job postings.",
            "mimeType": JSON_MIME,
        },
        {
            "uri": APPLICATIONS_URI,
            "name": "applications",
            "description": "JSON list of application packages and approval statuses.",
            "mimeType": JSON_MIME,
        },
    ]
    jobs = await runtime.jobs.list_jobs(JobListFilters(limit=500, offset=0))
    for job in jobs:
        job_id = make_job_posting_id(job.source, job.external_id)
        card = await runtime.cards.get(job_id)
        if card is None:
            continue
        resources.append(
            {
                "uri": f"{CARD_URI_PREFIX}{quote(job_id, safe=':')}",
                "name": f"card:{job_id}",
                "description": f"Validated JobCard for {job.title} at {job.company_name}.",
                "mimeType": JSON_MIME,
            }
        )
    return resources


def list_resource_templates() -> list[dict[str, Any]]:
    """Return URI templates for parameterized job resources."""
    return [dict(item) for item in RESOURCE_TEMPLATES]


async def read_resource(runtime: MCPRuntime, uri: str) -> dict[str, Any]:
    """Read one job resource URI and return MCP resource contents."""
    cleaned = uri.strip()
    if cleaned == POSTINGS_URI:
        jobs = await runtime.jobs.list_jobs(JobListFilters(limit=500, offset=0))
        payload = {
            "total_returned": len(jobs),
            "jobs": [job.model_dump(mode="json") for job in jobs],
        }
        return _resource_contents(cleaned, payload)
    if cleaned == APPLICATIONS_URI:
        packages = await runtime.applications.list_packages(limit=200)
        payload = {
            "total_returned": len(packages),
            "applications": [item.model_dump(mode="json") for item in packages],
        }
        return _resource_contents(cleaned, payload)
    if cleaned.startswith(CARD_URI_PREFIX):
        job_id = unquote(cleaned[len(CARD_URI_PREFIX) :])
        return await _read_card_resource(runtime, cleaned, job_id)
    if cleaned.startswith(RESEARCH_URI_PREFIX):
        company = unquote(cleaned[len(RESEARCH_URI_PREFIX) :])
        return await _read_research_resource(runtime, cleaned, company)
    raise ResourceError("Resource not found", uri=cleaned)


async def _read_card_resource(runtime: MCPRuntime, uri: str, job_id: str) -> dict[str, Any]:
    if not job_id.strip():
        raise ResourceError("Resource not found", uri=uri)
    job = await runtime.jobs.get_by_public_id(job_id)
    if job is None:
        raise ResourceError("Resource not found", uri=uri)
    card = await runtime.cards.get(job_id)
    if card is None:
        raise ResourceError("Resource not found", uri=uri)
    payload = {
        "job_id": job_id,
        "job": job.model_dump(mode="json"),
        "card": card.model_dump(mode="json"),
    }
    return _resource_contents(uri, payload)


async def _read_research_resource(runtime: MCPRuntime, uri: str, company: str) -> dict[str, Any]:
    cleaned = " ".join(unquote(company).split())
    if not cleaned:
        raise ResourceError("Resource not found", uri=uri)
    report = await runtime.research.get(cleaned)
    if report is None:
        raise ResourceError("Resource not found", uri=uri)
    return _resource_contents(uri, report.model_dump(mode="json"))


def _resource_contents(uri: str, payload: Any) -> dict[str, Any]:
    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": JSON_MIME,
                "text": json.dumps(payload, default=str, indent=2),
            }
        ]
    }
