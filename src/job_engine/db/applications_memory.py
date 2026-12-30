"""In-memory application-package repository for tests and fixture runs."""

from __future__ import annotations

from job_engine.applications.models import ApplicationPackage, ApprovalStatus


class InMemoryApplicationRepository:
    """Process-local store for generated application packages."""

    def __init__(self) -> None:
        self._packages: dict[str, ApplicationPackage] = {}

    async def upsert(self, package: ApplicationPackage) -> ApplicationPackage:
        self._packages[package.application_id] = package
        return package

    async def get(self, application_id: str) -> ApplicationPackage | None:
        return self._packages.get(application_id)

    async def list_packages(
        self,
        *,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> list[ApplicationPackage]:
        packages = list(self._packages.values())
        if status is not None:
            packages = [item for item in packages if item.status == status]
        packages.sort(key=lambda item: item.created_at, reverse=True)
        return packages[: max(1, limit)]
