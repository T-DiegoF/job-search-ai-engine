"""Framework-free plan-and-act company research agent with step and cost guards."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from typing import Any

from pydantic import ValidationError

from job_engine.agents.models import (
    RESEARCH_TOOL_NAMES,
    AgentAction,
    AgentStep,
    AgentStepKind,
    CompanyResearchDraft,
    CompanyResearchReport,
    ResearchPlan,
    StopReason,
    ToolResult,
)
from job_engine.agents.prompts import (
    COMPANY_RESEARCH_TASK,
    render_act_messages,
    render_plan_messages,
    render_synthesize_messages,
)
from job_engine.agents.report import draft_citations_are_grounded, draft_from_observations
from job_engine.agents.tools import ToolRegistry
from job_engine.extract.parser import parse_json_object
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import ChatMessage, LLMRequest, SamplingConfig
from job_engine.logging import get_logger
from job_engine.security.policy import default_policy_engine
from job_engine.security.sanitizer import sanitize_untrusted_text

logger = get_logger(__name__)

ApprovalHook = Callable[[str], bool]
DEFAULT_MAX_STEPS = 12
DEFAULT_MAX_COST_USD = Decimal("0.50")


class CompanyResearchAgent:
    """Plan, reason, and act without an external agent framework."""

    def __init__(
        self,
        client: InstrumentedLLMClient,
        registry: ToolRegistry,
        *,
        default_model: str,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_cost_usd: Decimal = DEFAULT_MAX_COST_USD,
        approval_hook: ApprovalHook | None = None,
        approved_write_tools: set[str] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if max_cost_usd < 0:
            raise ValueError("max_cost_usd must be non-negative")
        self._client = client
        self._registry = registry
        self._default_model = default_model
        self._max_steps = max_steps
        self._max_cost_usd = max_cost_usd
        self._approval_hook = approval_hook
        self._approved_write_tools = set(approved_write_tools or [])

    async def research(
        self,
        company_name: str,
        *,
        model: str | None = None,
    ) -> CompanyResearchReport:
        """Run the guarded loop and return a cited best-effort report."""
        sanitized_name = sanitize_untrusted_text(company_name).cleaned or " ".join(
            company_name.split()
        )
        runtime = _ResearchRuntime(
            company_name=sanitized_name,
            model=model or self._default_model,
            max_steps=self._max_steps,
            max_cost_usd=self._max_cost_usd,
        )
        if not runtime.company_name:
            raise ValueError("company_name must not be empty")

        plan = await self._plan(runtime)
        await self._react_loop(runtime, plan)
        draft = await self._synthesize(runtime)
        report = _to_report(runtime, draft)
        decision = default_policy_engine().scan_research_report(report)
        if decision.blocked:
            logger.warning("company_research_egress_blocked", reason=decision.reason)
            raise ValueError(decision.reason)
        return report

    async def _plan(self, runtime: _ResearchRuntime) -> ResearchPlan:
        fallback = ResearchPlan(
            tools=list(RESEARCH_TOOL_NAMES),
            rationale="Default plan covering every read-only research tool.",
        )
        if runtime.budget_exhausted():
            runtime.record_guardrail(runtime.stop_reason or "max_cost_reached")
            return fallback
        response = await self._complete(
            runtime,
            render_plan_messages(
                runtime.company_name,
                self._registry.schemas(),
            ),
        )
        plan = _parse_plan(response, fallback)
        runtime.add_step(
            kind="plan",
            thought=plan.rationale,
            llm_cost_usd=runtime.last_cost,
        )
        return plan

    async def _react_loop(self, runtime: _ResearchRuntime, plan: ResearchPlan) -> None:
        remaining = [name for name in plan.tools if name not in runtime.attempted]
        while remaining:
            stop = runtime.budget_exhausted()
            if stop:
                runtime.record_guardrail(stop)
                return
            action = await self._reason(runtime, plan, remaining)
            if action.action == "finish":
                return
            tool_name = (action.tool_name or "").strip()
            if tool_name not in remaining:
                remaining = [name for name in remaining if name != tool_name]
                if tool_name not in RESEARCH_TOOL_NAMES and tool_name not in {
                    tool.name for tool in self._registry.list_tools()
                }:
                    runtime.add_step(
                        kind="guardrail",
                        thought=action.thought,
                        tool_name=tool_name,
                        error=f"unknown tool '{tool_name}'",
                    )
                continue
            if runtime.budget_exhausted():
                runtime.record_guardrail(runtime.stop_reason or "max_steps_reached")
                return
            await self._invoke_tool(runtime, action, tool_name)
            remaining = [name for name in remaining if name not in runtime.attempted]

    async def _reason(
        self,
        runtime: _ResearchRuntime,
        plan: ResearchPlan,
        remaining: list[str],
    ) -> AgentAction:
        response = await self._complete(
            runtime,
            render_act_messages(
                runtime.company_name,
                plan=plan.model_dump(mode="json"),
                observations=runtime.observations,
                remaining_tools=remaining,
            ),
        )
        action = _parse_action(response, remaining, runtime.company_name)
        runtime.add_step(kind="reason", thought=action.thought, llm_cost_usd=runtime.last_cost)
        return action

    async def _invoke_tool(
        self,
        runtime: _ResearchRuntime,
        action: AgentAction,
        tool_name: str,
    ) -> None:
        arguments = dict(action.arguments)
        arguments.setdefault("company_name", runtime.company_name)
        approved = self._is_approved(tool_name)
        result = await self._registry.execute(tool_name, arguments, approved=approved)
        runtime.attempted.add(tool_name)
        runtime.record_tool(result, thought=action.thought)
        if result.ok and result.output_payload is not None:
            runtime.observations[tool_name] = result.output_payload
            _record_observation_gaps(runtime, tool_name, result.output_payload)
        elif result.error:
            runtime.missing.append(f"Tool {tool_name} failed: {result.error}")

    async def _synthesize(self, runtime: _ResearchRuntime) -> CompanyResearchDraft:
        fallback = draft_from_observations(
            runtime.company_name,
            runtime.observations,
            extra_missing=runtime.missing,
        )
        if runtime.budget_exhausted() or runtime.steps_taken >= runtime.max_steps:
            if runtime.stop_reason is None and runtime.steps_taken >= runtime.max_steps:
                runtime.stop_reason = "max_steps_reached"
            runtime.record_guardrail(runtime.stop_reason or "max_steps_reached")
            return fallback
        response = await self._complete(
            runtime,
            render_synthesize_messages(
                runtime.company_name,
                runtime.observations,
                runtime.missing,
            ),
        )
        draft = _parse_draft(response, fallback)
        if not draft_citations_are_grounded(draft, runtime.observations):
            draft = fallback
        draft = _ensure_missing_gaps(draft, fallback)
        runtime.add_step(
            kind="synthesize",
            thought="Wrote a cited company-research report from tool observations.",
            llm_cost_usd=runtime.last_cost,
        )
        if runtime.stop_reason is None:
            runtime.stop_reason = "completed"
        return draft

    async def _complete(self, runtime: _ResearchRuntime, messages: list[ChatMessage]) -> str:
        request = LLMRequest(
            model=runtime.model,
            messages=messages,
            sampling=SamplingConfig(temperature=0.0, max_tokens=1200),
            task_name=COMPANY_RESEARCH_TASK,
        )
        response = await self._client.complete(request)
        runtime.last_cost = response.estimated_cost_usd
        runtime.total_cost += response.estimated_cost_usd
        logger.info(
            "company_research_llm_call",
            company_name=runtime.company_name,
            cost_usd=str(response.estimated_cost_usd),
            total_cost_usd=str(runtime.total_cost),
        )
        return response.content

    def _is_approved(self, tool_name: str) -> bool:
        if tool_name in self._approved_write_tools:
            return True
        if self._approval_hook is None:
            return False
        return bool(self._approval_hook(tool_name))


class _ResearchRuntime:
    """Mutable loop state kept out of the public agent API."""

    def __init__(
        self,
        *,
        company_name: str,
        model: str,
        max_steps: int,
        max_cost_usd: Decimal,
    ) -> None:
        self.company_name = company_name
        self.model = model
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.observations: dict[str, dict[str, Any]] = {}
        self.attempted: set[str] = set()
        self.missing: list[str] = []
        self.trajectory: list[AgentStep] = []
        self.total_cost = Decimal("0")
        self.last_cost = Decimal("0")
        self.stop_reason: StopReason | None = None

    @property
    def steps_taken(self) -> int:
        return sum(1 for step in self.trajectory if step.kind != "guardrail")

    def budget_exhausted(self) -> StopReason | None:
        if self.steps_taken >= self.max_steps:
            self.stop_reason = "max_steps_reached"
            return self.stop_reason
        if self.total_cost >= self.max_cost_usd:
            self.stop_reason = "max_cost_reached"
            return self.stop_reason
        return None

    def add_step(
        self,
        *,
        kind: AgentStepKind,
        thought: str | None = None,
        tool_name: str | None = None,
        tool_input: dict[str, Any] | None = None,
        tool_output: dict[str, Any] | None = None,
        source_urls: list[str] | None = None,
        llm_cost_usd: Decimal = Decimal("0"),
        latency_ms: float = 0.0,
        error: str | None = None,
    ) -> None:
        self.trajectory.append(
            AgentStep(
                step_index=len(self.trajectory) + 1,
                kind=kind,
                thought=thought,
                tool_name=tool_name,
                tool_input=tool_input,
                tool_output=tool_output,
                source_urls=source_urls or [],
                llm_cost_usd=llm_cost_usd,
                latency_ms=latency_ms,
                error=error,
            )
        )

    def record_tool(self, result: ToolResult, *, thought: str) -> None:
        self.add_step(
            kind="tool",
            thought=thought,
            tool_name=result.tool_name,
            tool_input=result.input_payload,
            tool_output=result.output_payload,
            source_urls=result.source_urls,
            latency_ms=result.latency_ms,
            error=result.error,
        )

    def record_guardrail(self, reason: StopReason) -> None:
        self.stop_reason = reason
        self.add_step(
            kind="guardrail",
            thought=f"Stopped because {reason}.",
            error=reason,
        )


def _to_report(runtime: _ResearchRuntime, draft: CompanyResearchDraft) -> CompanyResearchReport:
    stop_reason = runtime.stop_reason or "completed"
    missing = list(draft.missing_information)
    if stop_reason == "max_steps_reached":
        missing.append("Research stopped after reaching max_steps.")
    if stop_reason == "max_cost_reached":
        missing.append("Research stopped after reaching max_cost_usd.")
    payload = draft.model_dump()
    payload["missing_information"] = _unique(missing)
    payload["company_name"] = runtime.company_name
    return CompanyResearchReport(
        **payload,
        stop_reason=stop_reason,
        steps_taken=runtime.steps_taken,
        total_cost_usd=runtime.total_cost,
        trajectory=runtime.trajectory,
        max_steps=runtime.max_steps,
        max_cost_usd=runtime.max_cost_usd,
    )


def _parse_plan(content: str, fallback: ResearchPlan) -> ResearchPlan:
    try:
        return ResearchPlan.model_validate(parse_json_object(content))
    except (ValueError, ValidationError):
        return fallback


def _parse_action(content: str, remaining: list[str], company_name: str) -> AgentAction:
    fallback = AgentAction(
        action="call_tool" if remaining else "finish",
        thought="Fallback to the next remaining research tool.",
        tool_name=remaining[0] if remaining else None,
        arguments={"company_name": company_name} if remaining else {},
    )
    try:
        return AgentAction.model_validate(parse_json_object(content))
    except (ValueError, ValidationError):
        return fallback


def _parse_draft(content: str, fallback: CompanyResearchDraft) -> CompanyResearchDraft:
    try:
        return CompanyResearchDraft.model_validate(parse_json_object(content))
    except (ValueError, ValidationError):
        return fallback


def _ensure_missing_gaps(
    draft: CompanyResearchDraft,
    fallback: CompanyResearchDraft,
) -> CompanyResearchDraft:
    missing = _unique([*draft.missing_information, *fallback.missing_information])
    updates: dict[str, Any] = {"missing_information": missing}
    if fallback.funding_stage is None:
        updates["funding_stage"] = None
    if fallback.company_size_estimate is None:
        updates["company_size_estimate"] = None
    if not fallback.public_hiring_contacts:
        updates["public_hiring_contacts"] = []
    if fallback.summary is None:
        updates["summary"] = None
    if fallback.engineering_signals is None:
        updates["engineering_signals"] = None
    if fallback.product_and_market is None:
        updates["product_and_market"] = None
    if not draft.citations:
        updates["citations"] = fallback.citations
    return draft.model_copy(update=updates)


def _record_observation_gaps(
    runtime: _ResearchRuntime,
    tool_name: str,
    payload: dict[str, Any],
) -> None:
    found = payload.get("found")
    if found is False:
        return
    if tool_name == "check_company_size_and_funding":
        if not payload.get("funding_stage"):
            runtime.missing.append(f"Funding stage was not found for {runtime.company_name}.")
        if not payload.get("headcount_band"):
            runtime.missing.append(f"Headcount band was not found for {runtime.company_name}.")
    if tool_name == "find_public_hiring_contacts" and not payload.get("contacts"):
        runtime.missing.append(f"No public hiring contacts were found for {runtime.company_name}.")


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in values:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique.append(cleaned)
    return unique
