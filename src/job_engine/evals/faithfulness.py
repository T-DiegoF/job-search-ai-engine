"""Deterministic faithfulness checks for cited application packages."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from job_engine.applications.models import ApplicationPackage, CitedLine
from job_engine.rag.kb import load_experience_kb
from job_engine.rag.models import ExperienceKnowledgeBase
from job_engine.search.tokenize import tokenize

ClaimKind = Literal["missing_citation", "unknown_source", "unsupported_claim"]

_METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:%|ms|s)?(?:\s*(?:tps|p99|uptime|hours?|minutes?|events?/day|"
    r"postings?/month|requests?/month|retention))?\b",
    re.IGNORECASE,
)
_WATCHLIST = (
    "kubernetes",
    "k8s",
    "react",
    "angular",
    "vue",
    "java",
    "kotlin",
    "golang",
    "graphql",
    "kafka",
    "terraform",
    "google",
    "meta",
    "facebook",
    "amazon",
    "microsoft",
    "netflix",
)


class FaithfulnessIssue(BaseModel):
    """One unsupported or uncited claim found in a generated package."""

    model_config = ConfigDict(extra="forbid")

    kind: ClaimKind
    line_text: str
    detail: str
    citations: list[str] = Field(default_factory=list)


class FaithfulnessReport(BaseModel):
    """Grounding verdict for one application package."""

    model_config = ConfigDict(extra="forbid")

    application_id: str
    unsupported_claims: int = Field(ge=0)
    issues: list[FaithfulnessIssue] = Field(default_factory=list)
    passed: bool


class FaithfulnessEvalResult(BaseModel):
    """CI report for the Module 5 faithfulness gate."""

    model_config = ConfigDict(extra="forbid")

    packages_checked: int = Field(ge=0)
    unsupported_claims: int = Field(ge=0)
    fabricated_claim_caught: bool
    gate_passed: bool
    reports: list[FaithfulnessReport] = Field(default_factory=list)


def verify_package(
    package: ApplicationPackage,
    kb: ExperienceKnowledgeBase | None = None,
) -> FaithfulnessReport:
    """Check citations and factual support for every generated line."""
    knowledge_base = kb or load_experience_kb()
    issues: list[FaithfulnessIssue] = []
    for line in package.cited_lines():
        issues.extend(_check_line(line, knowledge_base))
    return FaithfulnessReport(
        application_id=package.application_id,
        unsupported_claims=len(issues),
        issues=issues,
        passed=not issues,
    )


def verify_draft_lines(
    lines: list[CitedLine],
    kb: ExperienceKnowledgeBase,
    *,
    application_id: str = "draft",
) -> FaithfulnessReport:
    """Verify a list of cited lines against the knowledge base."""
    issues: list[FaithfulnessIssue] = []
    for line in lines:
        issues.extend(_check_line(line, kb))
    return FaithfulnessReport(
        application_id=application_id,
        unsupported_claims=len(issues),
        issues=issues,
        passed=not issues,
    )


def _check_line(line: CitedLine, kb: ExperienceKnowledgeBase) -> list[FaithfulnessIssue]:
    issues: list[FaithfulnessIssue] = []
    if not line.citations:
        issues.append(
            FaithfulnessIssue(
                kind="missing_citation",
                line_text=line.text,
                detail="Generated line has no citations",
                citations=[],
            )
        )
        return issues
    cited_text_parts: list[str] = []
    for source_id in line.citations:
        entry = kb.entry_by_id(source_id)
        if entry is None:
            issues.append(
                FaithfulnessIssue(
                    kind="unknown_source",
                    line_text=line.text,
                    detail=f"Cited source_id '{source_id}' is not in the experience KB",
                    citations=list(line.citations),
                )
            )
            continue
        cited_text_parts.append(entry.document_text())
    if not cited_text_parts:
        return issues
    support = " ".join(cited_text_parts)
    for claim in _unsupported_claims(line.text, support, kb):
        issues.append(
            FaithfulnessIssue(
                kind="unsupported_claim",
                line_text=line.text,
                detail=claim,
                citations=list(line.citations),
            )
        )
    return issues


def _unsupported_claims(
    line_text: str,
    support_text: str,
    kb: ExperienceKnowledgeBase,
) -> list[str]:
    support_normalized = support_text.lower()
    support_tokens = set(tokenize(support_text))
    claims: list[str] = []
    for entity in _claimed_entities(line_text, kb):
        if not _entity_supported(entity, support_normalized, support_tokens):
            claims.append(f"Claimed entity '{entity}' is not supported by the cited sources")
    return claims


def _claimed_entities(line_text: str, kb: ExperienceKnowledgeBase) -> list[str]:
    found: list[str] = []
    lowered = line_text.lower()
    for entity in _kb_entities(kb):
        if entity.lower() in lowered:
            found.append(entity)
    for watch in _WATCHLIST:
        if re.search(rf"\b{re.escape(watch)}\b", lowered):
            found.append(watch)
    for metric in _METRIC_RE.findall(line_text):
        token = metric.strip()
        if not token:
            continue
        if token.isdigit() and (len(token) < 3 or _looks_like_year(token)):
            continue
        found.append(token)
    return _unique(found)


def _kb_entities(kb: ExperienceKnowledgeBase) -> list[str]:
    entities: list[str] = []
    for entry in kb.entries:
        entities.extend(entry.tech_stack)
        entities.extend(entry.metrics)
        entities.append(entry.organization)
        entities.append(entry.title)
    return _unique(entities)


def _entity_supported(entity: str, support_normalized: str, support_tokens: set[str]) -> bool:
    needle = entity.lower()
    if needle in support_normalized:
        return True
    entity_tokens = tokenize(entity)
    return bool(entity_tokens) and all(token in support_tokens for token in entity_tokens)


def _looks_like_year(token: str) -> bool:
    if len(token) != 4 or not token.isdigit():
        return False
    year = int(token)
    return 1990 <= year <= 2100


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(value)
    return ordered
