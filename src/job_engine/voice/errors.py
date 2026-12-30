"""Typed errors for the voice interview simulator."""

from __future__ import annotations


class VoiceError(ValueError):
    """Base error for interview session and audio failures."""


class InterviewNotFoundError(VoiceError):
    """Raised when a session identifier does not exist."""


class InterviewConflictError(VoiceError):
    """Raised when a turn or finish call is invalid for the current session."""


class InvalidAudioError(VoiceError):
    """Raised when WAV bytes cannot be parsed."""
