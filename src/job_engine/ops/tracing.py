"""OpenTelemetry-compatible tracing with W3C ids, in-memory collection, and optional OTLP JSON."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import httpx
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Span, Status, StatusCode

from job_engine.logging import get_logger
from job_engine.ops.models import SpanRecord

logger = get_logger(__name__)

SERVICE_NAME = "job-search-ai-engine"
TRACER_NAME = "job_engine.ops"
OTLP_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_ENDPOINT"
MAX_COLLECTED_SPANS = 2000
TRACEPARENT_VERSION = "00"
SAMPLED_FLAGS = "01"

ATTR_GEN_AI_SYSTEM = "gen_ai.system"
ATTR_GEN_AI_MODEL = "gen_ai.request.model"
ATTR_GEN_AI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
ATTR_GEN_AI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
ATTR_STEP = "job_engine.step"
ATTR_COST = "job_engine.cost_usd"
ATTR_CACHE_HIT = "job_engine.cache_hit"
ATTR_FALLBACK = "job_engine.fallback_used"


def format_trace_id(trace_id: int) -> str:
    """Return a 32-character lowercase hex W3C trace id."""
    return format(trace_id, "032x")


def format_span_id(span_id: int) -> str:
    """Return a 16-character lowercase hex W3C span id."""
    return format(span_id, "016x")


def format_traceparent(trace_id: str, span_id: str, *, sampled: bool = True) -> str:
    """Build a W3C traceparent header value."""
    flags = SAMPLED_FLAGS if sampled else "00"
    return f"{TRACEPARENT_VERSION}-{trace_id}-{span_id}-{flags}"


def _otlp_attribute(key: str, value: str | int | float | bool) -> dict[str, object]:
    if isinstance(value, bool):
        typed: dict[str, object] = {"boolValue": value}
    elif isinstance(value, int):
        typed = {"intValue": str(value)}
    elif isinstance(value, float):
        typed = {"doubleValue": value}
    else:
        typed = {"stringValue": value}
    return {"key": key, "value": typed}


def span_to_record(span: ReadableSpan) -> SpanRecord:
    """Convert a finished SDK span into the API/store record."""
    context = span.context
    if context is None:
        raise ValueError("finished span is missing a context")
    trace_id = format_trace_id(context.trace_id)
    span_id = format_span_id(context.span_id)
    parent_span_id = None
    if span.parent is not None:
        parent_span_id = format_span_id(span.parent.span_id)
    start = int(span.start_time or 0)
    end = int(span.end_time or start)
    duration_ms = max(0.0, (end - start) / 1_000_000)
    attributes: dict[str, str | int | float | bool] = {}
    for key, value in (span.attributes or {}).items():
        if isinstance(value, (str, int, float, bool)):
            attributes[str(key)] = value
        else:
            attributes[str(key)] = str(value)
    status = "ok"
    if span.status is not None and span.status.status_code == StatusCode.ERROR:
        status = "error"
    return SpanRecord(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=span.name,
        traceparent=format_traceparent(trace_id, span_id),
        start_time_unix_nano=start,
        end_time_unix_nano=end,
        duration_ms=duration_ms,
        status=status,
        attributes=attributes,
    )


def spans_to_otlp_json(spans: list[ReadableSpan]) -> dict[str, object]:
    """Serialize finished spans as an OTLP/HTTP JSON traces payload."""
    encoded: list[dict[str, object]] = []
    for span in spans:
        record = span_to_record(span)
        encoded.append(
            {
                "traceId": record.trace_id,
                "spanId": record.span_id,
                "parentSpanId": record.parent_span_id or "",
                "name": record.name,
                "kind": 1,
                "startTimeUnixNano": str(record.start_time_unix_nano),
                "endTimeUnixNano": str(record.end_time_unix_nano),
                "attributes": [
                    _otlp_attribute(key, value) for key, value in record.attributes.items()
                ],
                "status": {"code": 2 if record.status == "error" else 1},
            }
        )
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [_otlp_attribute("service.name", SERVICE_NAME)],
                },
                "scopeSpans": [
                    {
                        "scope": {"name": TRACER_NAME},
                        "spans": encoded,
                    }
                ],
            }
        ]
    }


class InMemorySpanExporter(SpanExporter):
    """Collect finished spans in process and optionally POST OTLP JSON."""

    def __init__(self, *, otlp_endpoint: str | None = None) -> None:
        self._spans: list[ReadableSpan] = []
        self._records: list[SpanRecord] = []
        self._otlp_endpoint = otlp_endpoint
        self.exported_payloads: list[dict[str, object]] = []

    def export(self, spans: Any) -> SpanExportResult:
        finished = list(spans)
        self._spans.extend(finished)
        records = [span_to_record(span) for span in finished]
        self._records.extend(records)
        overflow = len(self._records) - MAX_COLLECTED_SPANS
        if overflow > 0:
            self._records = self._records[overflow:]
            self._spans = self._spans[overflow:]
        if self._otlp_endpoint:
            self._export_otlp(finished)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        del timeout_millis
        return True

    def records(self) -> list[SpanRecord]:
        return list(self._records)

    def clear(self) -> None:
        self._spans.clear()
        self._records.clear()
        self.exported_payloads.clear()

    def _export_otlp(self, spans: list[ReadableSpan]) -> None:
        endpoint = self._otlp_endpoint
        if not endpoint:
            return
        payload = spans_to_otlp_json(spans)
        self.exported_payloads.append(payload)
        url = endpoint.rstrip("/")
        if not url.endswith("/v1/traces"):
            url = f"{url}/v1/traces"
        try:
            httpx.post(url, json=payload, timeout=2.0)
        except httpx.HTTPError as exc:
            logger.warning("otlp_export_failed", error=str(exc))


class JobEngineTracer:
    """Thin wrapper around the OpenTelemetry SDK tracer."""

    def __init__(self, exporter: InMemorySpanExporter, provider: TracerProvider) -> None:
        self._exporter = exporter
        self._provider = provider
        self._tracer = provider.get_tracer(TRACER_NAME)

    @property
    def exporter(self) -> InMemorySpanExporter:
        return self._exporter

    def recent_spans(self, *, limit: int = 50) -> list[SpanRecord]:
        capped = max(1, min(limit, 500))
        records = self._exporter.records()
        return list(reversed(records[-capped:]))

    def clear(self) -> None:
        self._exporter.clear()

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, str | int | float | bool] | None = None,
    ) -> Iterator[Span]:
        with self._tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, value)
            try:
                yield span
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    def set_llm_attributes(
        self,
        span: Span,
        *,
        system: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        step: str,
        cost_usd: float,
        cache_hit: bool,
        fallback_used: bool,
    ) -> None:
        span.set_attribute(ATTR_GEN_AI_SYSTEM, system)
        span.set_attribute(ATTR_GEN_AI_MODEL, model)
        span.set_attribute(ATTR_GEN_AI_INPUT_TOKENS, input_tokens)
        span.set_attribute(ATTR_GEN_AI_OUTPUT_TOKENS, output_tokens)
        span.set_attribute(ATTR_STEP, step)
        span.set_attribute(ATTR_COST, cost_usd)
        span.set_attribute(ATTR_CACHE_HIT, cache_hit)
        span.set_attribute(ATTR_FALLBACK, fallback_used)

    def current_traceparent(self) -> str | None:
        span = trace.get_current_span()
        context = span.get_span_context()
        if not context.is_valid:
            return None
        return format_traceparent(
            format_trace_id(context.trace_id), format_span_id(context.span_id)
        )

    def force_flush(self) -> None:
        self._provider.force_flush()


_TRACER: JobEngineTracer | None = None


def _endpoint_from_env() -> str | None:
    value = os.environ.get(OTLP_ENDPOINT_ENV, "").strip()
    return value or None


def configure_tracing(*, otlp_endpoint: str | None = None) -> JobEngineTracer:
    """Install a process-wide tracer provider with in-memory collection."""
    global _TRACER
    if _TRACER is not None:
        return _TRACER
    endpoint = otlp_endpoint if otlp_endpoint is not None else _endpoint_from_env()
    exporter = InMemorySpanExporter(otlp_endpoint=endpoint)
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _TRACER = JobEngineTracer(exporter, provider)
    return _TRACER


def get_tracer() -> JobEngineTracer:
    """Return the process tracer, configuring it on first use."""
    if _TRACER is None:
        return configure_tracing()
    return _TRACER


def reset_tracer() -> JobEngineTracer:
    """Clear collected spans. Used by tests and soak isolation."""
    tracer = get_tracer()
    tracer.clear()
    return tracer


def monotonic_ns() -> int:
    """Return a monotonic timestamp in nanoseconds."""
    return time.time_ns()


def dumps_otlp(spans: list[ReadableSpan]) -> str:
    """Return compact OTLP JSON for debugging."""
    return json.dumps(spans_to_otlp_json(spans), separators=(",", ":"))
