"""Versioned prompt registry tests."""

from __future__ import annotations

import pytest

from job_engine.prompts.job_extraction import render_job_payload
from job_engine.prompts.registry import default_prompt_registry
from tests.helpers import make_job


def test_registry_exposes_extraction_versions_for_ab_evals() -> None:
    registry = default_prompt_registry()
    assert registry.list_ids("job_extraction") == ["job_extraction/v1", "job_extraction/v2"]
    v1 = registry.get("job_extraction/v1")
    v2 = registry.get("job_extraction/v2")
    assert v1.system_instructions != v2.system_instructions
    assert "null" in v1.system_instructions.lower()
    assert "N/A" in v1.system_instructions
    assert v1.json_schema["additionalProperties"] is False
    assert len(v1.few_shot_examples) >= 2


def test_unknown_prompt_id_raises() -> None:
    registry = default_prompt_registry()
    with pytest.raises(KeyError, match="Unknown prompt_id"):
        registry.get("job_extraction/v9")


def test_payload_strips_html_before_prompting() -> None:
    job = make_job(description_raw="<p>Remote LATAM. <strong>Python</strong> required.</p>")
    payload = render_job_payload(job, posting_id="greenhouse:job-1")
    assert "<p>" not in payload
    assert "Python" in payload
    assert "JOB_POSTING_ID: greenhouse:job-1" in payload


def test_prompt_renders_system_few_shot_and_user_turns() -> None:
    prompt = default_prompt_registry().get("job_extraction/v1")
    messages = prompt.render_messages("TITLE: Backend Engineer")
    assert messages[0].role == "system"
    assert messages[-1].role == "user"
    assert any(message.role == "assistant" for message in messages)
