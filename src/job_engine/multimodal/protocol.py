"""Vision provider protocol so native multimodal models can be swapped."""

from __future__ import annotations

from typing import Protocol

from job_engine.multimodal.models import VisionRequest, VisionResult


class VisionProvider(Protocol):
    """Async adapter for native multimodal vision or a deterministic mock."""

    name: str

    async def extract(self, request: VisionRequest) -> VisionResult:
        """Read a PDF or image and return posting text with cost accounting."""

    async def aclose(self) -> None:
        """Release network resources held by the adapter."""
