"""Teacher labels aligned with Diego's backend search criteria."""

from __future__ import annotations

import re

from job_engine.domain.job_card import EnglishLevel, JobCardDraft, WorkMode
from job_engine.domain.models import JobPosting
from job_engine.domain.text import html_to_text, normalize_for_match
from job_engine.evals.models import GoldenExample
from job_engine.filters.engine import HardFilterEngine
from job_engine.finetune.models import LABEL_REJECT, LABEL_REVIEW, LABEL_STRONG_FIT, TriageLabel

BACKEND_STACK_TOKENS: frozenset[str] = frozenset(
    {
        "node.js",
        "nodejs",
        "nestjs",
        "typescript",
        "python",
        "aws",
        "fastapi",
        "django",
        "postgres",
        "postgresql",
        "mongodb",
        "redis",
    }
)
_BACKEND_TITLE = re.compile(
    r"backend|python|api engineer|fastapi|django|software engineer|"
    r"desarrollador python|desarrollador backend|ingeniero de software|"
    r"python engineer|desarrollador de software",
    re.IGNORECASE,
)
_NON_FIT_TITLE = re.compile(
    r"\b(qa|writer|redactor|support|intern|pasante|coordinator|recruiter|"
    r"frontend|front-end|react native|mobile|data engineer|analytics|"
    r"platform|infrastructure|machine learning|ml engineer|implementation|"
    r"solutions|customer|research engineer|security|sre|site reliability|"
    r"full stack|fullstack)\b",
    re.IGNORECASE,
)
_HIGH_ENGLISH = {EnglishLevel.UPPER_INTERMEDIATE_B2, EnglishLevel.ADVANCED_C1_PLUS}
MAX_COMPANY_SIZE = 200
SFT_SYSTEM_PROMPT = (
    "Classify the job posting as strong_fit, review, or reject_hard_filter. "
    "reject_hard_filter means C1/fluent English, non-remote work, company size "
    "above 200, or residency locked outside LATAM. strong_fit means a remote "
    "LATAM backend role using Node.js, NestJS, TypeScript, Python, or AWS with "
    "English at or below B1. review means the posting passed hard filters but "
    "the stack or role is only adjacent. Reply with the label only."
)


def posting_document(job: JobPosting) -> str:
    """Build the classifier document from title, location, and description."""
    location = job.location or ""
    description = html_to_text(job.description_raw)
    return f"{job.title}\n{location}\n{description}".strip()


def teacher_label_from_golden(example: GoldenExample) -> TriageLabel:
    """Distill a golden example into one of the three triage labels."""
    if not example.expected_hard_filter_pass:
        return LABEL_REJECT
    return fit_label_from_card(example.expected_card, example.posting)


def teacher_label_from_posting(
    job: JobPosting,
    card: JobCardDraft | None = None,
    *,
    engine: HardFilterEngine | None = None,
) -> TriageLabel:
    """Label a live posting from hard filters plus extracted or inferred fit."""
    filter_engine = engine or HardFilterEngine()
    if not filter_engine.evaluate(job).passed:
        return LABEL_REJECT
    if card is not None and _card_rejects(card):
        return LABEL_REJECT
    if card is not None:
        return fit_label_from_card(card, job)
    return fit_label_from_text(job)


def fit_label_from_card(card: JobCardDraft, job: JobPosting) -> TriageLabel:
    """Return strong_fit or review for a posting that already passed hard filters."""
    title = card.role_title or job.title
    stack = _stack_tokens(card.tech_stack_required, card.tech_stack_nice_to_have, job)
    if _is_backend_fit(title, stack):
        return LABEL_STRONG_FIT
    return LABEL_REVIEW


def fit_label_from_text(job: JobPosting) -> TriageLabel:
    """Infer strong_fit versus review from posting text when no card is available."""
    stack = _stack_tokens([], [], job)
    if _is_backend_fit(job.title, stack):
        return LABEL_STRONG_FIT
    return LABEL_REVIEW


def _card_rejects(card: JobCardDraft) -> bool:
    if card.english_level in _HIGH_ENGLISH:
        return True
    if card.work_mode in {WorkMode.HYBRID, WorkMode.ONSITE}:
        return True
    size = card.company_size_max_hint
    return size is not None and size > MAX_COMPANY_SIZE


def _is_backend_fit(title: str, stack: set[str]) -> bool:
    if _NON_FIT_TITLE.search(title):
        return False
    if not (stack & BACKEND_STACK_TOKENS):
        return False
    return bool(_BACKEND_TITLE.search(title))


def _stack_tokens(required: list[str], nice: list[str], job: JobPosting) -> set[str]:
    found = {normalize_for_match(item) for item in [*required, *nice] if item}
    blob = normalize_for_match(posting_document(job))
    for token in BACKEND_STACK_TOKENS:
        if token in blob:
            found.add(token)
    return found
