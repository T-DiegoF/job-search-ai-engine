"""Parse model output into JSON, including optional markdown fences."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_text(content: str) -> str:
    """Return the JSON payload, stripping a surrounding markdown fence if present."""
    stripped = content.strip()
    match = _FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object from model output.

    Raises:
        json.JSONDecodeError: when the payload is not valid JSON.
        ValueError: when the payload is valid JSON but not an object.
    """
    payload = json.loads(extract_json_text(content))
    if not isinstance(payload, dict):
        raise ValueError("extraction output must be a JSON object")
    return payload
