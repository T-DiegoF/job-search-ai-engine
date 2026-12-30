"""Typed extraction failures raised after validation and repair are exhausted."""

from __future__ import annotations


class StructuredExtractionError(Exception):
    """Raised when every extraction and repair attempt fails schema validation."""

    def __init__(
        self,
        message: str,
        *,
        job_posting_id: str,
        prompt_version: str,
        attempts: int,
        last_errors: str,
    ) -> None:
        super().__init__(message)
        self.job_posting_id = job_posting_id
        self.prompt_version = prompt_version
        self.attempts = attempts
        self.last_errors = last_errors
