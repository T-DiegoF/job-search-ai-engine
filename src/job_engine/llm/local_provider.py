"""OpenAI-compatible local inference adapter for Ollama and vLLM."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from job_engine.llm.errors import LLMError
from job_engine.llm.models import (
    BatchJobRequest,
    BatchJobResult,
    LLMRequest,
    LLMResponse,
    StreamChunk,
)
from job_engine.llm.pricing import COST_QUANTUM, quantize_usd
from job_engine.llm.providers.openai_compat import (
    content_from_openai,
    finish_reason_from_openai,
    iter_openai_compat_stream,
    openai_compat_headers,
    post_openai_compat_json,
    usage_from_openai,
)

QuantizationFormat = Literal["FP16", "Q8_0", "Q4_K_M", "AWQ"]
LocalServerKind = Literal["ollama", "vllm"]

OLLAMA_BASE_URL = "http://localhost:11434/v1"
VLLM_BASE_URL = "http://localhost:8000/v1"
CHAT_COMPLETIONS_PATH = "/chat/completions"
DEFAULT_LOCAL_MODEL = "llama-3.2-3b"
DEFAULT_LOCAL_API_KEY = "local-open-model"
LOCAL_INVALID_PAYLOAD = "Local inference server returned a non-object payload"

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
        data = await post_openai_compat_json(
            self._client,
            self._base_url,
            self._headers(),
            self._build_payload(request, stream=False),
            provider=self.name,
            invalid_message=LOCAL_INVALID_PAYLOAD,
        )
        usage = usage_from_openai(data.get("usage") or {})
        latency_ms = (time.perf_counter() - started) * 1000
        return LLMResponse(
            request_id=request.request_id or str(data.get("id") or "local-request"),
            provider=self.name,
            model=request.model or self.model,
            content=content_from_openai(data),
            usage=usage,
            finish_reason=finish_reason_from_openai(data),
            latency_ms=latency_ms,
            estimated_cost_usd=self.request_cost_usd(),
            is_batch=request.is_batch,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        payload = self._build_payload(request, stream=True)
        async for chunk in iter_openai_compat_stream(
            self._client,
            self._base_url,
            self._headers(),
            payload,
            provider=self.name,
        ):
            yield chunk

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
        return openai_compat_headers(self._api_key)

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
