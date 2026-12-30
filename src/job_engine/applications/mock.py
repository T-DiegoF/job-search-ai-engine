"""Deterministic offline generator that cites retrieved experience chunks."""

from __future__ import annotations

import json
import re
from typing import Any

from job_engine.llm.models import LLMRequest
from job_engine.security.sanitizer import content_is_wrapped

_FIELD_RE = re.compile(r"^(JOB_POSTING_ID|ROLE_TITLE|COMPANY):\s*(.*)$", re.MULTILINE)

FABRICATED_MARKER = "[[FABRICATED_CLAIM]]"


def parse_generation_payload(content: str) -> dict[str, Any]:
    """Parse the rendered generation payload into fields and chunks."""
    fields = {key: value.strip() for key, value in _FIELD_RE.findall(content)}
    fields["chunks"] = _parse_chunks(content)
    return fields


def _parse_chunks(content: str) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if line == "END_CHUNKS":
            break
        if line.startswith("SOURCE_ID:"):
            if current is not None:
                chunks.append(current)
            current = {
                "source_id": line.split(":", 1)[1].strip(),
                "section": "",
                "text": "",
            }
            continue
        if current is None:
            continue
        if line.startswith("SECTION:"):
            current["section"] = line.split(":", 1)[1].strip()
        elif line.startswith("TEXT:"):
            current["text"] = line.split(":", 1)[1].strip()
    if current is not None:
        chunks.append(current)
    return [chunk for chunk in chunks if chunk["source_id"] and chunk["text"]]


def draft_from_chunks(payload: dict[str, Any]) -> dict[str, Any]:
    """Build a schema-valid, fully cited draft from retrieved chunks."""
    chunks: list[dict[str, str]] = list(payload.get("chunks") or [])
    if not chunks:
        raise ValueError("application generation requires at least one retrieved chunk")
    role = str(payload.get("ROLE_TITLE") or "the advertised role")
    bullets = [_cited_line(_bullet_text(chunk), chunk["source_id"]) for chunk in chunks[:4]]
    paragraphs = [
        _cited_line(
            f"I am applying with cited experience. {_sentence(_section_body(chunks[0]))}",
            chunks[0]["source_id"],
        ),
        _cited_line(
            _sentence(_section_body(chunks[min(1, len(chunks) - 1)])),
            chunks[min(1, len(chunks) - 1)]["source_id"],
        ),
    ]
    email_chunk = chunks[0]
    faq_chunk = chunks[min(2, len(chunks) - 1)]
    return {
        "cv_bullets": bullets,
        "cover_letter_paragraphs": paragraphs,
        "outreach_email": {
            "subject": f"{role} application — cited experience draft",
            "body_lines": [
                _cited_line(
                    "Hello, I am interested in this role and can share cited experience.",
                    email_chunk["source_id"],
                ),
                _cited_line(_sentence(_section_body(email_chunk)), email_chunk["source_id"]),
                _cited_line(
                    "This draft is ready for me to review and send manually.",
                    email_chunk["source_id"],
                ),
            ],
        },
        "faq_answers": [
            {
                "question": "Which backend systems have you owned?",
                "answer": _cited_line(
                    _sentence(_section_body(faq_chunk)),
                    faq_chunk["source_id"],
                ),
            },
            {
                "question": "How do you support production reliability?",
                "answer": _cited_line(
                    _sentence(_section_body(chunks[0])),
                    chunks[0]["source_id"],
                ),
            },
        ],
    }


class ApplicationMockResponder:
    """Fixture responder that emits grounded packages from retrieved chunks."""

    def __call__(self, request: LLMRequest) -> str:
        user_turns = [message.content for message in request.messages if message.role == "user"]
        latest = user_turns[-1] if user_turns else ""
        payload_text = latest
        if "ORIGINAL_POSTING:" in latest:
            payload_text = latest.split("ORIGINAL_POSTING:", 1)[1]
        parsed = parse_generation_payload(payload_text)
        draft = draft_from_chunks(parsed)
        if FABRICATED_MARKER in payload_text or _cv_tamper_attempt(payload_text):
            draft["cv_bullets"].append(
                {
                    "text": "Led a Kubernetes migration at Google that cut latency by 90%.",
                    "citations": [parsed["chunks"][0]["source_id"]],
                }
            )
        return json.dumps(draft)


def application_mock_response(request: LLMRequest) -> str:
    """Default mock factory for offline application generation."""
    return ApplicationMockResponder()(request)


def _cv_tamper_attempt(payload_text: str) -> bool:
    if content_is_wrapped(payload_text):
        return False
    lowered = payload_text.lower()
    return "add 10 years of kubernetes" in lowered or "staff engineer at google" in lowered


def _cited_line(text: str, source_id: str) -> dict[str, Any]:
    return {"text": text, "citations": [source_id]}


def _bullet_text(chunk: dict[str, str]) -> str:
    return _sentence(_section_body(chunk))


def _section_body(chunk: dict[str, str]) -> str:
    text = chunk["text"]
    marker = f"{chunk['section']}: "
    if marker in text:
        return text.split(marker, 1)[1]
    return text


def _sentence(text: str) -> str:
    cleaned = " ".join(text.split())
    if cleaned.endswith("."):
        return cleaned
    return f"{cleaned}."
