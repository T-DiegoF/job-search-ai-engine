"""Application-package repository protocol."""

from __future__ import annotations

from typing import Protocol

from job_engine.applications.models import ApplicationPackage, ApprovalStatus


class ApplicationRepository(Protocol):
    """Async persistence API for generated application packages."""

    async def upsert(self, package: ApplicationPackage) -> ApplicationPackage:
        """Insert or replace one application package."""

    async def get(self, application_id: str) -> ApplicationPackage | None:
        """Return one package by identifier."""

    async def list_packages(
        self,
        *,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> list[ApplicationPackage]:
        """Return stored packages, newest first."""
