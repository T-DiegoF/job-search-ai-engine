"""Vercel Python runtime entrypoint for the FastAPI app and `/ui` dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"

if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

os.environ.setdefault("JOB_ENGINE_ROOT", str(_ROOT))

from job_engine.api.app import app  # noqa: E402

__all__ = ["app"]
