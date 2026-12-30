"""In-process registry of versioned prompts."""

from __future__ import annotations

from job_engine.prompts.application_generation import application_generation_v1
from job_engine.prompts.interview import interview_feedback_v1, interview_turn_v1
from job_engine.prompts.job_extraction import job_extraction_v1, job_extraction_v2
from job_engine.prompts.models import PromptVersion

DEFAULT_EXTRACTION_PROMPT_ID = "job_extraction/v1"


class PromptRegistry:
    """Lookup table so later evals can A/B prompt versions by identifier."""

    def __init__(self, prompts: list[PromptVersion] | None = None) -> None:
        self._prompts: dict[str, PromptVersion] = {}
        for prompt in prompts or []:
            self.register(prompt)

    def register(self, prompt: PromptVersion) -> None:
        """Add or replace a prompt version."""
        self._prompts[prompt.prompt_id] = prompt

    def get(self, prompt_id: str) -> PromptVersion:
        """Return a prompt version or raise KeyError with the known identifiers."""
        try:
            return self._prompts[prompt_id]
        except KeyError as exc:
            known = ", ".join(sorted(self._prompts)) or "<empty>"
            raise KeyError(f"Unknown prompt_id '{prompt_id}'. Known: {known}") from exc

    def list_ids(self, task_name: str | None = None) -> list[str]:
        """Return registered prompt identifiers, optionally filtered by task."""
        ids = [
            prompt.prompt_id
            for prompt in self._prompts.values()
            if task_name is None or prompt.task_name == task_name
        ]
        return sorted(ids)

    def versions_for(self, task_name: str) -> list[PromptVersion]:
        """Return every registered version for a task, ordered by identifier."""
        return [self.get(prompt_id) for prompt_id in self.list_ids(task_name)]


def default_prompt_registry() -> PromptRegistry:
    """Registry shipped with extraction prompts and grounded application generation."""
    return PromptRegistry(
        [
            job_extraction_v1(),
            job_extraction_v2(),
            application_generation_v1(),
            interview_turn_v1(),
            interview_feedback_v1(),
        ]
    )
