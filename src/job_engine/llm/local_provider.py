"""OpenAI-compatible local inference adapter for Ollama and vLLM."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import (
    BatchJobRequest,
    BatchJobResult,
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
)
from job_engine.llm.pricing import COST_QUANTUM, quantize_usd
from job_engine.llm.providers.http import map_httpx_error, raise_for_provider_status

QuantizationFormat = Literal["FP16", "Q8_0", "Q4_K_M", "AWQ"]
LocalServerKind = Literal["ollama", "vllm"]

OLLAMA_BASE_URL = "http://localhost:11434/v1"
VLLM_BASE_URL = "http://localhost:8000/v1"
CHAT_COMPLETIONS_PATH = "/chat/completions"
DEFAULT_LOCAL_MODEL = "llama-3.2-3b"
DEFAULT_LOCAL_API_KEY = "local-open-model"
JSON_CONTENT_TYPE = "application/json"

_BYTES_PER_PARAM: dict[QuantizationFormat, float] = {
    "FP16": 2.0,
    "Q8_0": 1.05,
    "Q4_K_M": 0.58,
    "AWQ": 0.55,
}
_VRAM_OVERHEAD_GB = 1.2
_BASE_TOKENS_PER_SECOND: dict[QuantizationFormat, float] = {
    "FP16": 42.0,
    "Q8_0": 58.0,
    "Q4_K_M": 74.0,
    "AWQ": 70.0,
}


class LocalRuntimeEstimate(BaseModel):
    """VRAM and throughput estimate for one open-weight serving profile."""

    model_config = ConfigDict(extra="forbid")

    parameter_billions: float = Field(gt=0)
    quantization: QuantizationFormat
    estimated_vram_gb: float
    estimated_tokens_per_second: float
    fits_in_vram_gb: float | None = None


class OpenModelLocalProvider:
    """LLMProvider for any OpenAI-compatible local server such as Ollama or vLLM."""

    name = "local-open-model"

    def __init__(
        self,
        *,
        base_url: str = OLLAMA_BASE_URL,
        model: str = DEFAULT_LOCAL_MODEL,
        quantization: QuantizationFormat = "Q4_K_M",
        api_key: str = DEFAULT_LOCAL_API_KEY,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
        server_kind: LocalServerKind = "ollama",
        parameter_billions: float = 3.0,
        amortized_gpu_usd_per_1k: Decimal = Decimal("0"),
        available_vram_gb: float | None = None,
    ) -> None:
        self.model = model
        self.quantization = quantization
        self.server_kind = server_kind
        self.parameter_billions = parameter_billions
        self.amortized_gpu_usd_per_1k = amortized_gpu_usd_per_1k
        self.available_vram_gb = available_vram_gb
        self._api_key = api_key or DEFAULT_LOCAL_API_KEY
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = _chat_url(base_url)

    def runtime_estimate(self) -> LocalRuntimeEstimate:
        """Estimate VRAM and decode throughput for the configured quantization."""
        bytes_per_param = _BYTES_PER_PARAM[self.quantization]
        vram = self.parameter_billions * bytes_per_param + _VRAM_OVERHEAD_GB
        tokens_per_second = _BASE_TOKENS_PER_SECOND[self.quantization] * (
            3.0 / self.parameter_billions
        )
        fits = None
        if self.available_vram_gb is not None:
            fits = self.available_vram_gb
        return LocalRuntimeEstimate(
            parameter_billions=self.parameter_billions,
            quantization=self.quantization,
            estimated_vram_gb=round(vram, 2),
            estimated_tokens_per_second=round(tokens_per_second, 2),
            fits_in_vram_gb=fits,
        )

    def request_cost_usd(self) -> Decimal:
        """Return $0.00 token cost plus optional amortized GPU cost for one request."""
        if self.amortized_gpu_usd_per_1k == 0:
            return Decimal("0").quantize(COST_QUANTUM)
        return quantize_usd(self.amortized_gpu_usd_per_1k / Decimal(1000))

    async def complete(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        payload = self._build_payload(request, stream=False)
        data = await self._post_json(payload)
        usage = _usage_from_openai(data.get("usage") or {})
        content = _content_from_openai(data)
        latency_ms = (time.perf_counter() - started) * 1000
        return LLMResponse(
            request_id=request.request_id or str(data.get("id") or "local-request"),
            provider=self.name,
            model=request.model or self.model,
            content=content,
            usage=usage,
            finish_reason=_finish_reason(data),
            latency_ms=latency_ms,
            estimated_cost_usd=self.request_cost_usd(),
            is_batch=request.is_batch,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        started = time.perf_counter()
        payload = self._build_payload(request, stream=True)
        first_token = True
        usage = TokenUsage()
        finish_reason: str | None = None
        try:
            async with self._client.stream(
                "POST", self._base_url, headers=self._headers(), json=payload
            ) as response:
                if not response.is_success:
                    await response.aread()
                    raise_for_provider_status(response, provider=self.name)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    event = json.loads(data_str)
                    delta = _delta_text(event)
                    if delta:
                        ttft = (time.perf_counter() - started) * 1000 if first_token else None
                        first_token = False
                        yield StreamChunk(type="text", text=delta, ttft_ms=ttft)
                    if event.get("usage"):
                        usage = _usage_from_openai(event["usage"])
                    finish_reason = _finish_reason(event) or finish_reason
        except LLMError:
            raise
        except Exception as exc:
            raise map_httpx_error(exc, provider=self.name) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        yield StreamChunk(type="usage", usage=usage, latency_ms=latency_ms)
        yield StreamChunk(type="done", latency_ms=latency_ms, finish_reason=finish_reason)

    async def submit_batch(self, request: BatchJobRequest) -> BatchJobResult:
        results: list[LLMResponse] = []
        errors: list[str] = []
        for item in request.requests:
            batched = item.model_copy(update={"is_batch": True, "task_name": request.task_name})
            try:
                results.append(await self.complete(batched))
            except LLMError as exc:
                errors.append(exc.message)
        total = sum((row.estimated_cost_usd for row in results), Decimal("0"))
        return BatchJobResult(
            job_id=f"local-batch-{request.task_name}",
            status="failed" if errors and not results else "completed",
            results=results,
            total_cost_usd=total,
            batch_discount_applied=False,
            errors=errors,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": JSON_CONTENT_TYPE,
        }

    def _build_payload(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": stream,
        }
        sampling = request.sampling
        if sampling.temperature is not None:
            payload["temperature"] = sampling.temperature
        if sampling.top_p is not None:
            payload["top_p"] = sampling.top_p
        if sampling.max_tokens is not None:
            payload["max_tokens"] = sampling.max_tokens
        if sampling.stop:
            payload["stop"] = sampling.stop
        if sampling.seed is not None:
            payload["seed"] = sampling.seed
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(
                self._base_url, headers=self._headers(), json=payload
            )
            raise_for_provider_status(response, provider=self.name)
            data = response.json()
        except LLMError:
            raise
        except Exception as exc:
            raise map_httpx_error(exc, provider=self.name) from exc
        if not isinstance(data, dict):
            raise LLMError(
                LLMErrorType.INVALID_REQUEST,
                "Local inference server returned a non-object payload",
            )
        return data


def default_base_url(server_kind: LocalServerKind) -> str:
    """Return the default OpenAI-compatible base URL for Ollama or vLLM."""
    if server_kind == "vllm":
        return VLLM_BASE_URL
    return OLLAMA_BASE_URL


def _chat_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith(CHAT_COMPLETIONS_PATH):
        return trimmed
    return f"{trimmed}{CHAT_COMPLETIONS_PATH}"


def _usage_from_openai(raw: dict[str, Any]) -> TokenUsage:
    prompt_details = raw.get("prompt_tokens_details") or {}
    completion_details = raw.get("completion_tokens_details") or {}
    return TokenUsage(
        prompt_tokens=int(raw.get("prompt_tokens") or 0),
        completion_tokens=int(raw.get("completion_tokens") or 0),
        cached_tokens=int(prompt_details.get("cached_tokens") or 0),
        reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0),
    )


def _content_from_openai(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _finish_reason(data: dict[str, Any]) -> str | None:
    choices = data.get("choices") or []
    if not choices:
        return None
    reason = choices[0].get("finish_reason")
    return reason if isinstance(reason, str) else None


def _delta_text(event: dict[str, Any]) -> str:
    choices = event.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if isinstance(content, str) else ""
