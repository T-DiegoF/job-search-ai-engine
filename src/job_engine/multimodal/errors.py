"""Typed errors for multimodal document ingestion."""

from __future__ import annotations


class MultimodalError(ValueError):
    """Base error for rejected or unreadable multimodal inputs."""


class UnsafePathError(MultimodalError):
    """Raised when a CLI or API path fails confinement checks."""


class UnsupportedMediaError(MultimodalError):
    """Raised when magic bytes, size, or media type are not accepted."""


class EmptyDocumentError(MultimodalError):
    """Raised when neither native text nor vision produced posting text."""
