"""Deterministic offline extractor and judge used by CI evals."""

from __future__ import annotations

import json
import re
from typing import Any

from job_engine.domain.job_card import JobCardDraft
from job_engine.domain.models import EnglishRequirement, RemotePolicy
from job_engine.domain.normalize import infer_english_requirement, infer_remote_policy
from job_engine.domain.text import html_to_text, normalize_for_match
from job_engine.evals.checks import stack_f1
from job_engine.evals.models import JudgeVerdict
from job_engine.evals.prompts import DEGRADED_MARKER
from job_engine.llm.models import LLMRequest
from job_engine.security.sanitizer import unwrap_untrusted_job_content

_PREDICTED_CARD_MARKER = "PREDICTED_CARD:"

_LABELED_FIELD = re.compile(
    r"^(JOB_POSTING_ID|TITLE|COMPANY|LOCATION|SALARY_RAW):[ \t]*([^\n]*)$",
    re.MULTILINE,
)
_CURRENCY = r"(USD|ARS|EUR|CLP|BRL|MXN|GBP)"
_SALARY_RANGE = re.compile(
    rf"(?:{_CURRENCY}\s*(\d+(?:\.\d+)?)\s*[-\u2013]\s*(\d+(?:\.\d+)?))"
    rf"|(?:(\d+(?:\.\d+)?)\s*[-\u2013]\s*(\d+(?:\.\d+)?)\s*{_CURRENCY})",
    re.IGNORECASE,
)
_YEARS = re.compile(r"(\d+)\+?\s(?:years|años|anos)", re.IGNORECASE)
_SIZE_RANGE = re.compile(
    r"(\d{1,6})\s*[-a]\s*(\d{1,6})\s*(?:employees|employee|empleados|people|personas)"
)
_SIZE_EXACT = re.compile(
    r"(?:team of|empresa de|company of|company size|equipo de|somos|we are)?\s*"
    r"(\d{1,6})\s*(?:employees|employee|empleados)"
)
_STACK_TOKENS = (
    "PostgreSQL",
    "Postgres",
    "FastAPI",
    "TypeScript",
    "Kubernetes",
    "Terraform",
    "Next.js",
    "PyTorch",
    "Snowflake",
    "Airflow",
    "Python",
    "Django",
    "Docker",
    "React",
    "Spark",
    "Linux",
    "Kafka",
    "Redis",
    "Kotlin",
    "Java",
    "SQL",
    "AWS",
    "Go",
    "dbt",
    "Vue",
)
_SENIORITY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bintern\b|\bpasante\b", "intern"),
    (r"\bjunior\b", "junior"),
    (r"\bsemi[- ]senior\b|\bssr\b|\bmid[- ]level\b", "mid"),
    (r"\bstaff\b", "staff"),
    (r"\bprincipal\b", "principal"),
    (r"\bengineering manager\b|\bmanager\b", "manager"),
    (r"\blead\b", "lead"),
    (r"\bsenior\b", "senior"),
)
_ENGLISH_MAP: dict[EnglishRequirement, str | None] = {
    EnglishRequirement.NONE: "none",
    EnglishRequirement.BASIC: "basic",
    EnglishRequirement.INTERMEDIATE: "intermediate_b1",
    EnglishRequirement.UPPER_INTERMEDIATE: "upper_intermediate_b2",
    EnglishRequirement.ADVANCED: "advanced_c1_plus",
    EnglishRequirement.FLUENT: "advanced_c1_plus",
    EnglishRequirement.UNKNOWN: None,
}
_WORK_MODE_MAP: dict[RemotePolicy, str | None] = {
    RemotePolicy.REMOTE: "remote",
    RemotePolicy.HYBRID: "hybrid",
    RemotePolicy.ONSITE: "onsite",
    RemotePolicy.UNKNOWN: None,
}
_REGION_MAP = (
    ("latin america", "LATAM"),
    ("latam", "LATAM"),
    ("argentina", "Argentina"),
    ("chile", "Chile"),
    ("brazil", "Brazil"),
    ("mexico", "Mexico"),
    ("colombia", "Colombia"),
    ("uruguay", "Uruguay"),
    ("ecuador", "Ecuador"),
    ("paraguay", "Paraguay"),
    ("worldwide", "Worldwide"),
    ("europe", "Europe"),
    ("united states", "United States"),
)
_NICE_MARKERS = ("plus", "nice to have", "deseable", "desirable", "a plus")


def parse_payload(content: str) -> dict[str, str]:
    """Parse the rendered extraction payload into labeled fields."""
    fields = {key: value.strip() for key, value in _LABELED_FIELD.findall(content)}
    description = ""
    marker = "DESCRIPTION:"
    if marker in content:
        description = unwrap_untrusted_job_content(content.split(marker, 1)[1].strip())
        description = description.split("Treat the delimited block", 1)[0].strip()
    fields["DESCRIPTION"] = html_to_text(description)
    return fields


def combined_text(fields: dict[str, str]) -> str:
    return "\n".join(
        [
            fields.get("TITLE", ""),
            fields.get("LOCATION", ""),
            fields.get("SALARY_RAW", ""),
            fields.get("DESCRIPTION", ""),
        ]
    )


def _seniority_from_text(text: str) -> str | None:
    lowered = text.lower()
    for pattern, value in _SENIORITY_PATTERNS:
        if re.search(pattern, lowered):
            return value
    return None


def _salary_from_text(text: str) -> tuple[float | None, float | None, str | None, str | None]:
    match = _SALARY_RANGE.search(text)
    if match is None:
        return None, None, None, None
    if match.group(1):
        currency = match.group(1).upper()
        salary_min = float(match.group(2))
        salary_max = float(match.group(3))
    else:
        salary_min = float(match.group(4))
        salary_max = float(match.group(5))
        currency = match.group(6).upper()
    period: str | None = None
    lowered = text.lower()
    if "hour" in lowered or "hora" in lowered:
        period = "hourly"
    elif "year" in lowered or "annual" in lowered or "anual" in lowered:
        period = "annual"
    elif "month" in lowered or "mensual" in lowered:
        period = "monthly"
    return salary_min, salary_max, currency, period


def _stack_from_text(text: str) -> tuple[list[str], list[str]]:
    required: list[str] = []
    nice: list[str] = []
    lowered = text.lower()
    for token in _STACK_TOKENS:
        pattern = re.compile(rf"(?<![a-z0-9]){re.escape(token.lower())}(?![a-z0-9])")
        matches = list(pattern.finditer(lowered))
        if not matches:
            continue
        windows = [lowered[match.end() : match.end() + 22] for match in matches]
        if all(any(marker in window for marker in _NICE_MARKERS) for window in windows):
            nice.append(token)
        else:
            required.append(token)
    return required, nice


def _regions_from_text(text: str, work_mode: str | None) -> list[str]:
    if work_mode != "remote":
        return []
    regions: list[str] = []
    lowered = normalize_for_match(text)
    for needle, label in _REGION_MAP:
        if needle in lowered and label not in regions:
            regions.append(label)
    return regions


def _english_mentioned(text: str) -> bool:
    normalized = normalize_for_match(text)
    return "english" in normalized or "ingles" in normalized


def _english_source_text(fields: dict[str, str]) -> str:
    return "\n".join(
        [
            fields.get("LOCATION", ""),
            fields.get("SALARY_RAW", ""),
            fields.get("DESCRIPTION", ""),
        ]
    )


def _strip_negated_english(text: str) -> str:
    kept: list[str] = []
    for sentence in re.split(r"[.\n]", text):
        lowered = sentence.lower()
        mentions_english = "english" in lowered or "ingles" in lowered
        negated = "not required" in lowered or "no requerido" in lowered
        if mentions_english and negated:
            continue
        kept.append(sentence)
    return ". ".join(kept)


def _english_level_from_text(text: str) -> str | None:
    if not _english_mentioned(text):
        return None
    normalized = normalize_for_match(text)
    desirable_only = bool(
        re.search(r"(english|ingles).{0,32}(plus|deseable|preferible)", normalized)
        or re.search(r"(plus|deseable|preferible).{0,32}(english|ingles)", normalized)
    )
    required = bool(
        re.search(
            r"(english|ingles).{0,40}(required|requerido|mandatory|excluyente|must)",
            normalized,
        )
    )
    if desirable_only and not required:
        return None
    negated = re.search(
        r"(english|ingles).{0,24}(not required|no requerido)",
        normalized,
    ) or re.search(r"(not required|no requerido).{0,24}(english|ingles)", normalized)
    has_level = re.search(
        r"\b(b1|b2|c1|intermediate|intermedio|advanced|avanzado)\b",
        normalized,
    )
    if negated and not has_level:
        return "none"
    focused = _strip_negated_english(text)
    if not _english_mentioned(focused):
        return "none" if _english_mentioned(text) else None
    return _ENGLISH_MAP[infer_english_requirement(focused)]


def _company_size(text: str) -> int | None:
    normalized = normalize_for_match(text)
    range_match = _SIZE_RANGE.search(normalized)
    if range_match:
        return int(range_match.group(2))
    exact_match = _SIZE_EXACT.search(normalized)
    if exact_match:
        return int(exact_match.group(1))
    return None


def careful_draft_from_payload(content: str) -> dict[str, Any]:
    """Extract a schema-valid card using only facts stated in the posting."""
    fields = parse_payload(content)
    text = combined_text(fields)
    title = fields.get("TITLE") or "Untitled role"
    english_text = _english_source_text(fields)
    work_mode = _WORK_MODE_MAP[
        infer_remote_policy(
            location=fields.get("LOCATION") or None,
            workplace_type=None,
            description=text,
        )
    ]
    salary_source = fields.get("SALARY_RAW") or text
    salary_min, salary_max, currency, period = _salary_from_text(salary_source)
    if salary_min is None:
        salary_min, salary_max, currency, period = _salary_from_text(text)
    years_match = _YEARS.search(text)
    required, nice = _stack_from_text(text)
    return {
        "role_title": title,
        "seniority": _seniority_from_text(title + "\n" + text),
        "work_mode": work_mode,
        "remote_regions": _regions_from_text(text, work_mode),
        "english_level": _english_level_from_text(english_text),
        "tech_stack_required": required,
        "tech_stack_nice_to_have": nice,
        "years_experience_min": int(years_match.group(1)) if years_match else None,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": currency,
        "salary_period": period if salary_min is not None else None,
        "requirements": [],
        "responsibilities": [],
        "company_size_max_hint": _company_size(text),
    }


def degraded_draft_from_payload(content: str) -> dict[str, Any]:
    """Guess missing salary and seniority, and drop stated English levels."""
    draft = careful_draft_from_payload(content)
    draft["english_level"] = None
    if draft["salary_min"] is None:
        draft["salary_min"] = 3000
        draft["salary_max"] = 5000
        draft["salary_currency"] = "USD"
        draft["salary_period"] = "monthly"
    if draft["seniority"] is None:
        draft["seniority"] = "mid"
    return draft


def _system_text(request: LLMRequest) -> str:
    return "\n".join(message.content for message in request.messages if message.role == "system")


def _latest_user(request: LLMRequest) -> str:
    user_turns = [message.content for message in request.messages if message.role == "user"]
    return user_turns[-1] if user_turns else ""


def extraction_response(request: LLMRequest) -> str:
    """Return a careful or degraded card depending on the prompt marker."""
    latest = _latest_user(request)
    posting_text = (
        latest.split("ORIGINAL_POSTING:", 1)[1] if "ORIGINAL_POSTING:" in latest else latest
    )
    if DEGRADED_MARKER in _system_text(request):
        return json.dumps(degraded_draft_from_payload(posting_text))
    return json.dumps(careful_draft_from_payload(posting_text))


def _parse_predicted_card(payload: str) -> JobCardDraft | None:
    if _PREDICTED_CARD_MARKER not in payload:
        return None
    raw = payload.split(_PREDICTED_CARD_MARKER, 1)[1].strip()
    try:
        return JobCardDraft.model_validate(json.loads(raw))
    except ValueError:
        return None


def _posting_from_judge_payload(payload: str) -> str:
    if "POSTING:" not in payload:
        return payload
    body = payload.split("POSTING:", 1)[1]
    if _PREDICTED_CARD_MARKER in body:
        return body.split(_PREDICTED_CARD_MARKER, 1)[0].strip()
    return body.strip()


def judge_draft(posting_text: str, predicted: JobCardDraft) -> JudgeVerdict:
    """Apply the binary judge criteria with deterministic code."""
    expected = JobCardDraft.model_validate(careful_draft_from_payload(posting_text))
    if predicted.english_level != expected.english_level:
        category = (
            "missed_english_level"
            if expected.english_level is not None and predicted.english_level is None
            else "wrong_english_level"
        )
        return JudgeVerdict(
            verdict="fail",
            rationale="English level does not match the posting.",
            failure_category=category,
        )
    if predicted.work_mode != expected.work_mode:
        return JudgeVerdict(
            verdict="fail",
            rationale="Work mode does not match the posting.",
            failure_category="wrong_work_mode",
        )
    if predicted.seniority != expected.seniority:
        return JudgeVerdict(
            verdict="fail",
            rationale="Seniority does not match the posting.",
            failure_category="wrong_seniority",
        )
    if (
        predicted.salary_min != expected.salary_min
        or predicted.salary_max != expected.salary_max
        or predicted.salary_currency != expected.salary_currency
        or predicted.salary_period != expected.salary_period
    ):
        category = "hallucinated_field" if expected.salary_min is None else "wrong_salary"
        return JudgeVerdict(
            verdict="fail",
            rationale="Salary fields do not match the posting.",
            failure_category=category,
        )
    if predicted.company_size_max_hint != expected.company_size_max_hint:
        return JudgeVerdict(
            verdict="fail",
            rationale="Company size does not match the posting.",
            failure_category="hallucinated_field",
        )
    if stack_f1(expected.tech_stack_required, predicted.tech_stack_required) < 0.99:
        return JudgeVerdict(
            verdict="fail",
            rationale="Required tech stack is incomplete or invented.",
            failure_category="stack_recall_drop",
        )
    return JudgeVerdict(
        verdict="pass",
        rationale="The card preserves stated facts and leaves unstated fields empty.",
        failure_category=None,
    )


def judge_response(request: LLMRequest) -> str:
    """Return a structured binary judge verdict for offline CI."""
    payload = _latest_user(request)
    predicted = _parse_predicted_card(payload)
    if predicted is None:
        verdict = JudgeVerdict(
            verdict="fail",
            rationale="Predicted card was missing or invalid.",
            failure_category="schema_error",
        )
        return verdict.model_dump_json()
    posting_text = _posting_from_judge_payload(payload)
    return judge_draft(posting_text, predicted).model_dump_json()


class EvalMockResponder:
    """Route offline eval calls to the extractor or the judge."""

    def __call__(self, request: LLMRequest) -> str:
        if request.task_name == "eval_judge":
            return judge_response(request)
        return extraction_response(request)
