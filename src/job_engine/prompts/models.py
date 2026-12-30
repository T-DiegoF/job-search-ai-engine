"""Typed prompt-version records used by the registry."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from job_engine.llm.models import ChatMessage


class FewShotExample(BaseModel):
    """One user/assistant demonstration embedded in a prompt version."""

    model_config = ConfigDict(extra="forbid")

    user: str
    assistant: str


class PromptVersion(BaseModel):
    """Immutable prompt package identified as `<task>/<version>`."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    task_name: str
    version: str
    system_instructions: str
    few_shot_examples: list[FewShotExample] = Field(default_factory=list)
    json_schema: dict[str, Any]
    repair_instructions: str

    def render_messages(self, user_payload: str) -> list[ChatMessage]:
        """Assemble system, few-shot, and user turns for one extraction call."""
        messages = [ChatMessage(role="system", content=self.system_instructions)]
        for example in self.few_shot_examples:
            messages.append(ChatMessage(role="user", content=example.user))
            messages.append(ChatMessage(role="assistant", content=example.assistant))
        messages.append(ChatMessage(role="user", content=user_payload))
        return messages

    def render_repair_messages(
        self,
        *,
        user_payload: str,
        previous_output: str,
        validation_errors: str,
    ) -> list[ChatMessage]:
        """Build a targeted repair turn that quotes the exact validation errors."""
        repair_payload = (
            f"{self.repair_instructions}\n\n"
            f"VALIDATION_ERRORS:\n{validation_errors}\n\n"
            f"PREVIOUS_OUTPUT:\n{previous_output}\n\n"
            f"ORIGINAL_POSTING:\n{user_payload}"
        )
        return [
            ChatMessage(role="system", content=self.system_instructions),
            ChatMessage(role="user", content=repair_payload),
        ]
