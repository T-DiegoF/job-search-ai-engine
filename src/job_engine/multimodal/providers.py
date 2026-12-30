"""OpenAI-compatible vision adapter and deterministic offline mock."""

from __future__ import annotations

import base64
import time
from pathlib import Path

import httpx

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.providers.http import map_httpx_error, raise_for_provider_status
from job_engine.multimodal.media import read_png_text_chunk
from job_engine.multimodal.models import VisionRequest, VisionResult
from job_engine.multimodal.paths import default_fixture_dir
from job_engine.multimodal.pricing import (
    completion_tokens_for_text,
    estimate_vision_cost_usd,
    estimate_vision_prompt_tokens,
)

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_VISION_MODEL = "mock-economy"
LIVE_VISION_MODEL = "gpt-6-luna"


class MockVisionProvider:
    """Offline vision provider that reads fixture text without network calls."""

    name = "mock"

    def __init__(self, *, model: str = DEFAULT_VISION_MODEL, latency_ms: float = 6.0) -> None:
        self._model = model
        self._latency_ms = latency_ms

    async def extract(self, request: VisionRequest) -> VisionResult:
        started = time.perf_counter()
        text = _mock_extract_text(request)
        prompt_tokens = estimate_vision_prompt_tokens(
            detail=request.detail,
            width=request.width,
            height=request.height,
            prompt_chars=len(request.prompt),
        )
        completion_tokens = completion_tokens_for_text(text)
        latency_ms = max(self._latency_ms, (time.perf_counter() - started) * 1000)
        return VisionResult(
            text=text,
            provider=self.name,
            model=self._model,
            detail=request.detail,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimate_vision_cost_usd(
                self._model, prompt_tokens, completion_tokens
            ),
            latency_ms=latency_ms,
        )

    async def aclose(self) -> None:
        return None


class OpenAIVisionProvider:
    """Native multimodal vision over the OpenAI-compatible chat completions API."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        model: str = LIVE_VISION_MODEL,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
        base_url: str = OPENAI_CHAT_URL,
    ) -> None:
        if not api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "OPENAI_API_KEY is required for vision")
        self._api_key = api_key
        self._model = model
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = base_url

    async def extract(self, request: VisionRequest) -> VisionResult:
        started = time.perf_counter()
        payload = _openai_vision_payload(request, self._model)
        data = await self._post_json(payload)
        text = _content_from_openai(data)
        usage_raw = data.get("usage") or {}
        usage = usage_raw if isinstance(usage_raw, dict) else {}
        prompt_tokens = _usage_int(usage, "prompt_tokens") or estimate_vision_prompt_tokens(
            detail=request.detail,
            width=request.width,
            height=request.height,
            prompt_chars=len(request.prompt),
        )
        completion_tokens = _usage_int(usage, "completion_tokens") or completion_tokens_for_text(
            text
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return VisionResult(
            text=text,
            provider=self.name,
            model=self._model,
            detail=request.detail,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimate_vision_cost_usd(
                self._model, prompt_tokens, completion_tokens
            ),
            latency_ms=latency_ms,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _post_json(self, payload: dict[str, object]) -> dict[str, object]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = await self._client.post(self._base_url, headers=headers, json=payload)
            raise_for_provider_status(response, provider=self.name)
            data = response.json()
        except LLMError:
            raise
        except Exception as exc:
            raise map_httpx_error(exc, provider=self.name) from exc
        if not isinstance(data, dict):
            raise LLMError(LLMErrorType.INVALID_REQUEST, "OpenAI vision returned a non-object")
        return data


def _openai_vision_payload(request: VisionRequest, model: str) -> dict[str, object]:
    encoded = base64.b64encode(request.media_bytes).decode("ascii")
    data_url = f"data:{request.mime_type};base64,{encoded}"
    image_part: dict[str, object] = {
        "type": "image_url",
        "image_url": {"url": data_url, "detail": request.detail},
    }
    return {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": request.prompt},
                    image_part,
                ],
            }
        ],
    }


def _usage_int(usage: dict[object, object], key: str) -> int:
    value = usage.get(key) or 0
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return 0
    return int(value)


def _content_from_openai(data: dict[str, object]) -> str:
    choices = data.get("choices") or []
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message") or {}
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _mock_extract_text(request: VisionRequest) -> str:
    png_text = read_png_text_chunk(request.media_bytes)
    if png_text and png_text.strip():
        return png_text.strip()
    fixture_text = _fixture_posting_text()
    if fixture_text:
        return fixture_text
    decoded = request.media_bytes.decode("latin-1", errors="ignore")
    if "TITLE:" in decoded and "COMPANY:" in decoded:
        return decoded
    return (
        "COMPANY: Andes Ledger\n"
        "TITLE: Senior Backend Engineer\n"
        "LOCATION: Remote, LATAM\n"
        "SALARY: USD 4000-5500 monthly\n"
        "URL: https://fixtures.job-engine.local/multimodal/andes-ledger-senior-backend\n\n"
        "Andes Ledger is hiring a Senior Backend Engineer. Remote, LATAM. "
        "Intermediate English. Python, FastAPI, Postgres, Docker."
    )


def _fixture_posting_text() -> str:
    path = default_fixture_dir() / "job_posting.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return ""


def fixture_text_path() -> Path:
    """Return the canonical fixture posting text path."""
    return default_fixture_dir() / "job_posting.txt"
