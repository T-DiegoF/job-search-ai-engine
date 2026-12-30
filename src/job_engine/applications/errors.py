"""Typed failures raised by grounded application generation."""

from __future__ import annotations


class ApplicationGenerationError(Exception):
    """Raised when generation cannot produce a faithful cited package."""

    def __init__(
        self,
        message: str,
        *,
        job_posting_id: str,
        prompt_version: str,
        last_errors: str,
    ) -> None:
        super().__init__(message)
        self.job_posting_id = job_posting_id
        self.prompt_version = prompt_version
        self.last_errors = last_errors
