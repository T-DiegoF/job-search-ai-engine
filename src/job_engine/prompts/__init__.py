"""Versioned prompt registry for structured extraction, evals, and applications."""

from job_engine.prompts.models import FewShotExample, PromptVersion
from job_engine.prompts.registry import (
    DEFAULT_EXTRACTION_PROMPT_ID,
    PromptRegistry,
    default_prompt_registry,
)

__all__ = [
    "DEFAULT_EXTRACTION_PROMPT_ID",
    "FewShotExample",
    "PromptRegistry",
    "PromptVersion",
    "default_prompt_registry",
]
