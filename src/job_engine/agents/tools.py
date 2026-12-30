"""Typed tool abstraction, registry, and read-only company-research tools."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from job_engine.agents.models import (
    CompanyOverview,
    CompanyQuery,
    EngineeringSignals,
    HiringContacts,
    SizeAndFunding,
    ToolResult,
)
from job_engine.agents.sources import ResearchDataSource
from job_engine.security.policy import EGRESS_TOOLS, default_policy_engine

type ToolHandler[InputT: BaseModel, OutputT: BaseModel] = Callable[[InputT], Awaitable[OutputT]]


class Tool[InputT: BaseModel, OutputT: BaseModel]:
    """One callable tool with Pydantic schemas, JSON Schema export, and timing."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        input_model: type[InputT],
        output_model: type[OutputT],
        handler: ToolHandler[InputT, OutputT],
        read_only: bool = True,
    ) -> None:
        self.name = name
        self.description = description
        self.input_model = input_model
        self.output_model = output_model
        self._handler = handler
        self.read_only = read_only

    def json_schema(self) -> dict[str, Any]:
        """Export the tool contract for planners and tests."""
        return {
            "name": self.name,
            "description": self.description,
            "read_only": self.read_only,
            "input_schema": self.input_model.model_json_schema(),
            "output_schema": self.output_model.model_json_schema(),
        }

    async def execute(self, raw_input: dict[str, Any]) -> ToolResult:
        """Validate input, run the handler, and capture timing or errors."""
        started = time.perf_counter()
        try:
            parsed = self.input_model.model_validate(raw_input)
            output = await self._handler(parsed)
            validated = self.output_model.model_validate(output.model_dump())
        except (ValidationError, ValueError) as exc:
            return _failed_result(
                self,
                raw_input,
                error=str(exc),
                latency_ms=_elapsed_ms(started),
            )
        except Exception as exc:
            return _failed_result(
                self,
                raw_input,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=_elapsed_ms(started),
            )
        payload = validated.model_dump(mode="json")
        return ToolResult(
            tool_name=self.name,
            ok=True,
            read_only=self.read_only,
            input_payload=parsed.model_dump(mode="json"),
            output_payload=payload,
            latency_ms=_elapsed_ms(started),
            source_urls=_source_urls(payload),
        )


class ToolRegistry:
    """Name-indexed tool catalog with a human-approval gate for write tools."""

    def __init__(self, tools: list[Tool[Any, Any]] | None = None) -> None:
        self._tools: dict[str, Tool[Any, Any]] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool[Any, Any]) -> None:
        """Add or replace a tool by name."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any, Any]:
        """Return a registered tool or raise KeyError."""
        try:
            return self._tools[name]
        except KeyError as exc:
            known = ", ".join(sorted(self._tools)) or "<empty>"
            raise KeyError(f"Unknown tool '{name}'. Known: {known}") from exc

    def list_tools(self) -> list[Tool[Any, Any]]:
        """Return registered tools ordered by name."""
        return [self._tools[name] for name in sorted(self._tools)]

    def schemas(self) -> list[dict[str, Any]]:
        """Return JSON Schema exports for every registered tool."""
        return [tool.json_schema() for tool in self.list_tools()]

    async def execute(
        self,
        name: str,
        raw_input: dict[str, Any],
        *,
        approved: bool = False,
    ) -> ToolResult:
        """Run a tool after enforcing the write-tool approval gate."""
        started = time.perf_counter()
        try:
            tool = self.get(name)
        except KeyError as exc:
            return ToolResult(
                tool_name=name,
                ok=False,
                read_only=True,
                input_payload=raw_input,
                error=str(exc),
                latency_ms=_elapsed_ms(started),
            )
        if not tool.read_only and not approved:
            return ToolResult(
                tool_name=tool.name,
                ok=False,
                read_only=False,
                input_payload=raw_input,
                error="human approval required before invoking a side-effecting tool",
                latency_ms=_elapsed_ms(started),
            )
        decision = await default_policy_engine().authorize_tool(
            tool.name,
            read_only=tool.read_only and tool.name not in EGRESS_TOOLS,
            legacy_approved=approved,
        )
        if decision.blocked:
            return ToolResult(
                tool_name=tool.name,
                ok=False,
                read_only=tool.read_only,
                input_payload=raw_input,
                error=decision.reason,
                latency_ms=_elapsed_ms(started),
            )
        return await tool.execute(raw_input)


def build_research_tools(source: ResearchDataSource) -> list[Tool[Any, Any]]:
    """Create the four read-only company-research tools."""

    async def overview(query: CompanyQuery) -> CompanyOverview:
        return await source.fetch_overview(query.company_name)

    async def engineering(query: CompanyQuery) -> EngineeringSignals:
        return await source.fetch_engineering_signals(query.company_name)

    async def size_and_funding(query: CompanyQuery) -> SizeAndFunding:
        return await source.fetch_size_and_funding(query.company_name)

    async def contacts(query: CompanyQuery) -> HiringContacts:
        return await source.find_hiring_contacts(query.company_name)

    return [
        Tool(
            name="fetch_company_overview",
            description=(
                "Fetch the public product, business model, headquarters, and summary "
                "for a company, with source URLs."
            ),
            input_model=CompanyQuery,
            output_model=CompanyOverview,
            handler=overview,
            read_only=True,
        ),
        Tool(
            name="fetch_company_engineering_signals",
            description=(
                "Fetch the public tech stack, engineering blog, and GitHub organization "
                "signals for a company, with source URLs."
            ),
            input_model=CompanyQuery,
            output_model=EngineeringSignals,
            handler=engineering,
            read_only=True,
        ),
        Tool(
            name="check_company_size_and_funding",
            description=(
                "Fetch the public headcount band, funding stage, and recent news "
                "for a company, with source URLs."
            ),
            input_model=CompanyQuery,
            output_model=SizeAndFunding,
            handler=size_and_funding,
            read_only=True,
        ),
        Tool(
            name="find_public_hiring_contacts",
            description=(
                "Find a public careers page, hiring email, or public recruiter, CTO, "
                "or founder profile. Returns not-found instead of inventing contacts."
            ),
            input_model=CompanyQuery,
            output_model=HiringContacts,
            handler=contacts,
            read_only=True,
        ),
    ]


def build_research_registry(source: ResearchDataSource) -> ToolRegistry:
    """Return a registry populated with the four research tools."""
    return ToolRegistry(build_research_tools(source))


def _failed_result(
    tool: Tool[Any, Any],
    raw_input: dict[str, Any],
    *,
    error: str,
    latency_ms: float,
) -> ToolResult:
    return ToolResult(
        tool_name=tool.name,
        ok=False,
        read_only=tool.read_only,
        input_payload=raw_input,
        error=error,
        latency_ms=latency_ms,
    )


def _source_urls(payload: dict[str, Any]) -> list[str]:
    raw = payload.get("source_urls")
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if isinstance(item, str)]


def _elapsed_ms(started: float) -> float:
    return max(0.0, (time.perf_counter() - started) * 1000)
