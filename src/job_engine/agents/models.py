"""Typed schemas for research tools, agent steps, and cited company reports."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from job_engine.agents.urls import is_public_email, is_public_http_url, unique_public_urls

StopReason = Literal["completed", "max_steps_reached", "max_cost_reached"]
AgentStepKind = Literal["plan", "reason", "tool", "synthesize", "guardrail"]
HiringContactKind = Literal[
    "careers_page",
    "hiring_email",
    "recruiter_profile",
    "cto_profile",
    "founder_profile",
]
ResearchPhase = Literal["plan", "act", "synthesize"]

RESEARCH_TOOL_NAMES: tuple[str, ...] = (
    "fetch_company_overview",
    "fetch_company_engineering_signals",
    "check_company_size_and_funding",
    "find_public_hiring_contacts",
)


class CompanyQuery(BaseModel):
    """Shared input for every company-research tool."""

    model_config = ConfigDict(extra="forbid")

    company_name: str = Field(min_length=1, max_length=200)

    @field_validator("company_name")
    @classmethod
    def require_company_name(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("company_name must not be empty")
        return cleaned


class CompanyOverview(BaseModel):
    """Public product, business model, headquarters, and summary."""

    model_config = ConfigDict(extra="forbid")

    found: bool
    company_name: str
    product: str | None = None
    business_model: str | None = None
    headquarters: str | None = None
    summary: str | None = None
    source_urls: list[str] = Field(default_factory=list)

    @field_validator("source_urls")
    @classmethod
    def validate_urls(cls, value: list[str]) -> list[str]:
        return unique_public_urls(value)

    @model_validator(mode="after")
    def require_sources_when_found(self) -> CompanyOverview:
        if self.found and not self.source_urls:
            raise ValueError("found company overview must include source URLs")
        if not self.found:
            self.product = None
            self.business_model = None
            self.headquarters = None
            self.summary = None
            self.source_urls = []
        return self


class EngineeringSignals(BaseModel):
    """Public tech stack, engineering blog, and GitHub organization signals."""

    model_config = ConfigDict(extra="forbid")

    found: bool
    company_name: str
    tech_stack: list[str] = Field(default_factory=list)
    engineering_blog_url: str | None = None
    github_org: str | None = None
    github_signals: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)

    @field_validator("engineering_blog_url")
    @classmethod
    def validate_blog_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        if not is_public_http_url(value):
            raise ValueError("engineering_blog_url must be a public http(s) URL")
        return value.strip()

    @field_validator("source_urls")
    @classmethod
    def validate_urls(cls, value: list[str]) -> list[str]:
        return unique_public_urls(value)

    @model_validator(mode="after")
    def clear_when_missing(self) -> EngineeringSignals:
        if self.found and not self.source_urls:
            raise ValueError("found engineering signals must include source URLs")
        if not self.found:
            self.tech_stack = []
            self.engineering_blog_url = None
            self.github_org = None
            self.github_signals = []
            self.source_urls = []
        return self


class SizeAndFunding(BaseModel):
    """Public headcount band, funding stage, and recent news."""

    model_config = ConfigDict(extra="forbid")

    found: bool
    company_name: str
    headcount_band: str | None = None
    funding_stage: str | None = None
    recent_news: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)

    @field_validator("source_urls")
    @classmethod
    def validate_urls(cls, value: list[str]) -> list[str]:
        return unique_public_urls(value)

    @model_validator(mode="after")
    def clear_when_missing(self) -> SizeAndFunding:
        if self.found and not self.source_urls:
            raise ValueError("found size and funding data must include source URLs")
        if not self.found:
            self.headcount_band = None
            self.funding_stage = None
            self.recent_news = []
            self.source_urls = []
        return self


class PublicHiringContact(BaseModel):
    """One public careers channel. Names and emails are never invented."""

    model_config = ConfigDict(extra="forbid")

    kind: HiringContactKind
    label: str
    url: str
    email: str | None = None

    @field_validator("label")
    @classmethod
    def require_label(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("hiring contact label must not be empty")
        return cleaned

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        if not is_public_http_url(value):
            raise ValueError("hiring contact url must be a public http(s) URL")
        return value.strip()

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        cleaned = value.strip()
        if not is_public_email(cleaned):
            raise ValueError("hiring contact email must be a published address")
        return cleaned


class HiringContacts(BaseModel):
    """Public hiring contacts discovered for one company."""

    model_config = ConfigDict(extra="forbid")

    found: bool
    company_name: str
    contacts: list[PublicHiringContact] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)

    @field_validator("source_urls")
    @classmethod
    def validate_urls(cls, value: list[str]) -> list[str]:
        return unique_public_urls(value)

    @model_validator(mode="after")
    def clear_when_missing(self) -> HiringContacts:
        if self.found and (not self.contacts or not self.source_urls):
            raise ValueError("found hiring contacts must include contacts and source URLs")
        if not self.found:
            self.contacts = []
            self.source_urls = []
        return self


class ToolResult(BaseModel):
    """Timed tool execution outcome, including validation or approval errors."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    ok: bool
    read_only: bool
    input_payload: dict[str, Any] = Field(default_factory=dict)
    output_payload: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float = Field(ge=0)
    source_urls: list[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    """Planner output listing the tools the agent intends to call."""

    model_config = ConfigDict(extra="forbid")

    tools: list[str] = Field(min_length=1)
    rationale: str

    @field_validator("tools")
    @classmethod
    def require_known_tools(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for name in value:
            tool_name = name.strip()
            if tool_name not in RESEARCH_TOOL_NAMES:
                raise ValueError(f"unknown research tool '{tool_name}'")
            if tool_name not in cleaned:
                cleaned.append(tool_name)
        if not cleaned:
            raise ValueError("plan must include at least one research tool")
        return cleaned


class AgentAction(BaseModel):
    """One reason-and-act decision: call a tool or finish."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["call_tool", "finish"]
    thought: str
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_tool_when_calling(self) -> AgentAction:
        if self.action == "call_tool" and not (self.tool_name or "").strip():
            raise ValueError("call_tool requires tool_name")
        return self


class CitedSection(BaseModel):
    """A report section whose claims are backed by source URLs."""

    model_config = ConfigDict(extra="forbid")

    text: str
    source_urls: list[str] = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def require_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("cited section text must not be empty")
        return cleaned

    @field_validator("source_urls")
    @classmethod
    def validate_urls(cls, value: list[str]) -> list[str]:
        cleaned = unique_public_urls(value)
        if not cleaned:
            raise ValueError("cited section must include at least one public source URL")
        return cleaned


class Citation(BaseModel):
    """One factual claim and the tool-returned URL that supports it."""

    model_config = ConfigDict(extra="forbid")

    claim: str
    source_url: str

    @field_validator("claim")
    @classmethod
    def require_claim(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("citation claim must not be empty")
        return cleaned

    @field_validator("source_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        if not is_public_http_url(value):
            raise ValueError("citation source_url must be a public http(s) URL")
        return value.strip()


class AgentStep(BaseModel):
    """One recorded plan, reason, tool, synthesize, or guardrail event."""

    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=1)
    kind: AgentStepKind
    thought: str | None = None
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_output: dict[str, Any] | None = None
    source_urls: list[str] = Field(default_factory=list)
    llm_cost_usd: Decimal = Decimal("0")
    latency_ms: float = Field(default=0.0, ge=0)
    error: str | None = None


class CompanyResearchDraft(BaseModel):
    """LLM-produced report body before runtime metadata is attached."""

    model_config = ConfigDict(extra="forbid")

    company_name: str
    summary: CitedSection | None = None
    product_and_market: CitedSection | None = None
    engineering_signals: CitedSection | None = None
    company_size_estimate: CitedSection | None = None
    funding_stage: CitedSection | None = None
    public_hiring_contacts: list[PublicHiringContact] = Field(default_factory=list)
    risks_and_questions: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class CompanyResearchReport(CompanyResearchDraft):
    """Validated company-research report with trajectory and stop metadata."""

    stop_reason: StopReason
    steps_taken: int = Field(ge=0)
    total_cost_usd: Decimal
    trajectory: list[AgentStep] = Field(default_factory=list)
    max_steps: int = Field(ge=1)
    max_cost_usd: Decimal


class FixtureCompanyRecord(BaseModel):
    """One offline company fixture with optional research facets."""

    model_config = ConfigDict(extra="forbid")

    company_name: str
    aliases: list[str] = Field(default_factory=list)
    overview: dict[str, Any] | None = None
    engineering: dict[str, Any] | None = None
    size_and_funding: dict[str, Any] | None = None
    hiring_contacts: dict[str, Any] | None = None


class FixtureCatalog(BaseModel):
    """On-disk catalog of deterministic company-research fixtures."""

    model_config = ConfigDict(extra="forbid")

    companies: list[FixtureCompanyRecord]


def company_research_draft_json_schema() -> dict[str, Any]:
    """Return the JSON Schema the synthesizer asks the model to satisfy."""
    return CompanyResearchDraft.model_json_schema()
