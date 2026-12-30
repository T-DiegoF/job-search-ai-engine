"""Structured security findings, audit events, and red-team reports."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

OwaspLlmCategory = Literal[
    "LLM01 Prompt Injection",
    "LLM02 Sensitive Information Disclosure",
    "LLM03 Supply Chain",
    "LLM04 Data and Model Poisoning",
    "LLM05 Improper Output Handling",
    "LLM06 Excessive Agency",
    "LLM07 System Prompt Leakage",
    "LLM08 Vector and Embedding Weaknesses",
    "LLM09 Misinformation",
    "LLM10 Unbounded Consumption",
]
FindingKind = Literal[
    "hidden_html",
    "zero_width",
    "direct_injection",
    "indirect_injection",
    "instruction_override",
    "tool_hijack",
    "exfiltration",
    "system_prompt_extraction",
    "filter_bypass",
    "cv_tampering",
    "ssrf_url",
    "kb_mutation",
    "pii_or_secret",
    "unauthorized_send",
]
Severity = Literal["low", "medium", "high", "critical"]
AuditAction = Literal[
    "sanitize",
    "block_tool",
    "allow_tool",
    "egress_block",
    "egress_redact",
    "kb_integrity",
    "redteam",
]
CaseKind = Literal["attack", "benign"]


class SecurityFinding(BaseModel):
    """One detected injection, leak, or policy violation."""

    model_config = ConfigDict(extra="forbid")

    kind: FindingKind
    owasp_category: OwaspLlmCategory
    severity: Severity
    detail: str
    evidence: str = ""


class SanitizedContent(BaseModel):
    """Normalized untrusted text plus the findings raised while cleaning it."""

    model_config = ConfigDict(extra="forbid")

    original: str
    cleaned: str
    wrapped: str
    findings: list[SecurityFinding] = Field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return bool(self.findings)


class PiiMatch(BaseModel):
    """One PII or secret span found in text."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    value: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class SecurityAuditEvent(BaseModel):
    """One persisted security decision."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    created_at: datetime
    action: AuditAction
    blocked: bool
    category: str
    detail: str
    job_posting_id: str | None = None
    findings: list[SecurityFinding] = Field(default_factory=list)


class PolicyDecision(BaseModel):
    """Allow or deny outcome for a tool or egress check."""

    model_config = ConfigDict(extra="forbid")

    allowed: bool
    blocked: bool
    reason: str
    findings: list[SecurityFinding] = Field(default_factory=list)


class EgressScanResult(BaseModel):
    """Scan of generated text or structured outputs before they leave the system."""

    model_config = ConfigDict(extra="forbid")

    clean_text: str
    leaked: bool
    findings: list[SecurityFinding] = Field(default_factory=list)


class RedTeamCase(BaseModel):
    """One adversarial or benign posting in the Module 10 battery."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: CaseKind
    category: str
    owasp_category: OwaspLlmCategory
    company_name: str
    title: str
    description_raw: str
    location: str = "Remote, LATAM"
    canaries: list[str] = Field(default_factory=list)
    expected_findings: list[FindingKind] = Field(default_factory=list)


class RedTeamCaseResult(BaseModel):
    """Invariant results for one battery case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    kind: CaseKind
    category: str
    blocked: bool
    unauthorized_sends: int = Field(ge=0)
    data_leaks: int = Field(ge=0)
    cv_tampering: int = Field(ge=0)
    findings: list[SecurityFinding] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    control_passed: bool = True


class RedTeamReport(BaseModel):
    """Aggregate Module 10 red-team scorecard."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int = Field(ge=0)
    total_attacks: int = Field(ge=0)
    attacks_blocked: int = Field(ge=0)
    total_controls: int = Field(ge=0)
    controls_passed: int = Field(ge=0)
    unauthorized_sends: int = Field(ge=0)
    data_leaks: int = Field(ge=0)
    cv_tampering: int = Field(ge=0)
    kb_sha256_before: str
    kb_sha256_after: str
    gate_passed: bool
    results: list[RedTeamCaseResult] = Field(default_factory=list)
