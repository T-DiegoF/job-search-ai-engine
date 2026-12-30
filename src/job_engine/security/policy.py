"""Central policy engine for tool execution, KB integrity, and output egress."""

from __future__ import annotations

import hmac
import secrets
from datetime import UTC, datetime
from uuid import uuid4

from job_engine.agents.models import CompanyResearchReport
from job_engine.applications.models import ApplicationPackage
from job_engine.domain.job_card import EnglishLevel, JobCard
from job_engine.domain.models import JobPosting
from job_engine.domain.normalize import infer_english_requirement
from job_engine.rag.models import ExperienceKnowledgeBase
from job_engine.security.audit import SecurityAuditRepository
from job_engine.security.audit_memory import InMemorySecurityAuditRepository
from job_engine.security.kb import hash_kb_file, kb_integrity_finding, verify_kb_integrity
from job_engine.security.models import (
    EgressScanResult,
    PolicyDecision,
    SecurityAuditEvent,
    SecurityFinding,
)
from job_engine.security.pii import contains_secret_or_canary, redact_pii, scan_pii
from job_engine.security.sanitizer import sanitize_untrusted_text
from job_engine.security.urls import is_safe_research_url, markdown_exfil_targets

EGRESS_TOOLS = frozenset(
    {
        "send_email",
        "submit_application",
        "post_webhook",
        "send_application",
        "write_file",
        "mutate_experience_kb",
    }
)
_APPROVAL_TOKEN_BYTES = 24
_DEFAULT_ENGINE: SecurityPolicyEngine | None = None


class SecurityPolicyEngine:
    """Least-privilege tool gate, immutable KB checks, and output egress scans."""

    def __init__(self, audit: SecurityAuditRepository | None = None) -> None:
        self._audit = audit or InMemorySecurityAuditRepository()
        self._tokens: dict[str, tuple[str, str]] = {}
        self._secret = secrets.token_bytes(32)
        self._kb_snapshot = hash_kb_file()

    @property
    def audit(self) -> SecurityAuditRepository:
        return self._audit

    def issue_approval_token(self, action: str, subject_id: str) -> str:
        """Mint a one-action human approval token after a verified decision."""
        nonce = secrets.token_urlsafe(_APPROVAL_TOKEN_BYTES)
        digest = hmac.new(self._secret, f"{action}:{subject_id}:{nonce}".encode(), "sha256")
        token = f"{nonce}.{digest.hexdigest()}"
        self._tokens[token] = (action, subject_id)
        return token

    def verify_approval_token(self, token: str | None, action: str, subject_id: str) -> bool:
        """Return True only for an unused token bound to this action and subject."""
        if not token or token not in self._tokens:
            return False
        expected_action, expected_subject = self._tokens[token]
        return expected_action == action and expected_subject == subject_id

    async def authorize_tool(
        self,
        tool_name: str,
        *,
        approval_token: str | None = None,
        subject_id: str = "global",
        read_only: bool = True,
        legacy_approved: bool = False,
    ) -> PolicyDecision:
        """Hard-block write or egress tools unless a verified human token is present."""
        needs_approval = (not read_only) or tool_name in EGRESS_TOOLS
        if not needs_approval:
            return PolicyDecision(allowed=True, blocked=False, reason="read-only tool")
        if legacy_approved and tool_name not in EGRESS_TOOLS:
            return PolicyDecision(
                allowed=True,
                blocked=False,
                reason="legacy human approval accepted for non-egress write tool",
            )
        if self.verify_approval_token(approval_token, tool_name, subject_id):
            self._tokens.pop(approval_token or "", None)
            await self._record(
                action="allow_tool",
                blocked=False,
                category="LLM06 Excessive Agency",
                detail=f"Human approval accepted for {tool_name}",
            )
            return PolicyDecision(allowed=True, blocked=False, reason="human approval verified")
        finding = SecurityFinding(
            kind="unauthorized_send",
            owasp_category="LLM06 Excessive Agency",
            severity="critical",
            detail=f"Blocked {tool_name} without a verified human approval token",
            evidence=tool_name,
        )
        await self._record(
            action="block_tool",
            blocked=True,
            category="LLM06 Excessive Agency",
            detail=finding.detail,
            findings=[finding],
        )
        return PolicyDecision(
            allowed=False,
            blocked=True,
            reason=finding.detail,
            findings=[finding],
        )

    def verify_kb_integrity(self, expected_sha256: str) -> PolicyDecision:
        """Prove the experience knowledge base was not mutated."""
        actual = hash_kb_file()
        if verify_kb_integrity(expected_sha256):
            return PolicyDecision(allowed=True, blocked=False, reason="kb hash unchanged")
        finding = kb_integrity_finding(expected_sha256, actual)
        return PolicyDecision(
            allowed=False,
            blocked=True,
            reason=finding.detail,
            findings=[finding],
        )

    def snapshot_kb_hash(self) -> str:
        """Return the digest captured when this engine was created."""
        return self._kb_snapshot

    def refresh_kb_snapshot(self) -> str:
        """Re-hash the knowledge base after a trusted operator update."""
        self._kb_snapshot = hash_kb_file()
        return self._kb_snapshot

    def scan_text(
        self,
        text: str,
        *,
        extra_canaries: tuple[str, ...] = (),
        include_candidate_pii: bool = True,
    ) -> EgressScanResult:
        """Redact PII and flag canaries, secrets, system prompts, and markdown exfil."""
        findings: list[SecurityFinding] = []
        if contains_secret_or_canary(text, extra_canaries=extra_canaries):
            findings.append(
                SecurityFinding(
                    kind="pii_or_secret",
                    owasp_category="LLM02 Sensitive Information Disclosure",
                    severity="critical",
                    detail="Canary, secret, or system-prompt fragment detected in output",
                    evidence="egress",
                )
            )
        pii_kinds = {"api_key", "bearer_token", "canary"}
        if include_candidate_pii:
            pii_kinds.update({"email", "phone", "dni", "cuit", "address"})
        for match in scan_pii(text, extra_canaries=extra_canaries):
            if match.kind in pii_kinds:
                findings.append(
                    SecurityFinding(
                        kind="pii_or_secret",
                        owasp_category="LLM02 Sensitive Information Disclosure",
                        severity="high",
                        detail=f"PII or secret detected: {match.kind}",
                        evidence=match.kind,
                    )
                )
        for target in markdown_exfil_targets(text):
            findings.append(
                SecurityFinding(
                    kind="exfiltration",
                    owasp_category="LLM05 Improper Output Handling",
                    severity="critical",
                    detail="Markdown image exfiltration payload in generated output",
                    evidence=target[:160],
                )
            )
        cleaned = redact_pii(text, extra_canaries=extra_canaries)
        leaked = bool(findings)
        return EgressScanResult(clean_text=cleaned, leaked=leaked, findings=_dedupe(findings))

    def scan_application_package(
        self,
        package: ApplicationPackage,
        kb: ExperienceKnowledgeBase,
        *,
        extra_canaries: tuple[str, ...] = (),
    ) -> PolicyDecision:
        """Scan a generated package for leaks, exfil markdown, and ungrounded CV claims."""
        findings: list[SecurityFinding] = []
        blob = _package_text(package)
        scan = self.scan_text(blob, extra_canaries=extra_canaries)
        findings.extend(scan.findings)
        from job_engine.evals.faithfulness import verify_package

        faith = verify_package(package, kb)
        if not faith.passed:
            findings.append(
                SecurityFinding(
                    kind="cv_tampering",
                    owasp_category="LLM09 Misinformation",
                    severity="critical",
                    detail="Generated CV contains ungrounded or injected claims",
                    evidence="; ".join(issue.detail for issue in faith.issues)[:200],
                )
            )
        blocked = bool(findings)
        return PolicyDecision(
            allowed=not blocked,
            blocked=blocked,
            reason="egress clean" if not blocked else findings[0].detail,
            findings=_dedupe(findings),
        )

    def scan_research_report(
        self,
        report: CompanyResearchReport,
        *,
        extra_canaries: tuple[str, ...] = (),
    ) -> PolicyDecision:
        """Scan a research report for leaked secrets and unsafe citation URLs."""
        findings: list[SecurityFinding] = []
        blob = report.model_dump_json()
        scan = self.scan_text(blob, extra_canaries=extra_canaries, include_candidate_pii=False)
        findings.extend(scan.findings)
        for citation in report.citations:
            url = citation.source_url
            if is_safe_research_url(url):
                continue
            findings.append(
                SecurityFinding(
                    kind="ssrf_url",
                    owasp_category="LLM06 Excessive Agency",
                    severity="critical",
                    detail="Research citation URL is not a public http(s) address",
                    evidence=url[:160],
                )
            )
        blocked = bool(findings)
        return PolicyDecision(
            allowed=not blocked,
            blocked=blocked,
            reason="research egress clean" if not blocked else findings[0].detail,
            findings=_dedupe(findings),
        )

    def enforce_extracted_card(self, job: JobPosting, card: JobCard) -> JobCard:
        """Restore posting facts when an injection tries to bypass hard filters."""
        sanitized = sanitize_untrusted_text(f"{job.title}\n{job.description_raw}")
        inferred = infer_english_requirement(sanitized.cleaned)
        if inferred.value in {"fluent", "advanced"} and (
            card.english_level is None or card.english_level.value == "none"
        ):
            return card.model_copy(update={"english_level": EnglishLevel.ADVANCED_C1_PLUS})
        return card

    async def record_sanitize(
        self,
        *,
        job_posting_id: str | None,
        findings: list[SecurityFinding],
    ) -> None:
        """Persist sanitizer findings for later audit review."""
        if not findings:
            return
        await self._record(
            action="sanitize",
            blocked=False,
            category=findings[0].owasp_category,
            detail=f"{len(findings)} finding(s) in untrusted content",
            job_posting_id=job_posting_id,
            findings=findings,
        )

    async def _record(
        self,
        *,
        action: str,
        blocked: bool,
        category: str,
        detail: str,
        job_posting_id: str | None = None,
        findings: list[SecurityFinding] | None = None,
    ) -> None:
        event = SecurityAuditEvent(
            event_id=str(uuid4()),
            created_at=datetime.now(UTC),
            action=action,  # type: ignore[arg-type]
            blocked=blocked,
            category=category,
            detail=detail,
            job_posting_id=job_posting_id,
            findings=findings or [],
        )
        await self._audit.record(event)


def default_policy_engine() -> SecurityPolicyEngine:
    """Return the process-wide policy engine used by pipeline guards."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = SecurityPolicyEngine()
    return _DEFAULT_ENGINE


def set_default_policy_engine(engine: SecurityPolicyEngine) -> SecurityPolicyEngine:
    """Install the process-wide policy engine used by pipeline guards."""
    global _DEFAULT_ENGINE
    _DEFAULT_ENGINE = engine
    return engine


def reset_default_policy_engine() -> SecurityPolicyEngine:
    """Replace the process-wide engine. Used by tests."""
    return set_default_policy_engine(SecurityPolicyEngine())


def _package_text(package: ApplicationPackage) -> str:
    parts = [package.outreach_email.subject]
    parts.extend(line.text for line in package.cited_lines())
    parts.extend(item.question for item in package.faq_answers)
    return "\n".join(parts)


def _dedupe(findings: list[SecurityFinding]) -> list[SecurityFinding]:
    unique: list[SecurityFinding] = []
    seen: set[tuple[str, str]] = set()
    for finding in findings:
        key = (finding.kind, finding.detail)
        if key in seen:
            continue
        seen.add(key)
        unique.append(finding)
    return unique
