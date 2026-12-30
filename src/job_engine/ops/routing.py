"""Model registry, retirement migration, tier routing, and provider fallback."""

from __future__ import annotations

from job_engine.domain.models import JobPosting
from job_engine.finetune.classifier import JobTriageClassifier
from job_engine.finetune.models import ClassificationResult
from job_engine.llm.errors import LLMError
from job_engine.llm.models import LLMRequest, LLMResponse
from job_engine.llm.protocol import LLMProvider
from job_engine.ops.errors import ModelRetiredError, RoutingError
from job_engine.ops.models import ModelRecord, RouteDecision, RouteTier

TASK_TIER_MAP: dict[str, RouteTier] = {
    "extract": "cheap",
    "job_extraction": "cheap",
    "triage": "cheap",
    "research": "balanced",
    "company_research": "balanced",
    "rag_draft": "balanced",
    "application_generation": "balanced",
    "interview": "frontier",
    "interview_feedback": "frontier",
    "complex_reasoning": "frontier",
}

TIER_DEFAULT_MODELS: dict[RouteTier, str] = {
    "cheap": "mock-economy",
    "balanced": "mock-balanced",
    "frontier": "mock-reasoning",
}

LEGACY_MINI_MODEL = "gpt-4o-mini-2024-07-18"
CURRENT_MINI_MODEL = "gpt-4.1-mini"
LEGACY_MOCK_MODEL = "mock-economy-legacy"


def default_model_records() -> list[ModelRecord]:
    """Return the production registry, including documented retirement aliases."""
    return [
        ModelRecord(model_id="mock-economy", provider="mock", tier="cheap"),
        ModelRecord(model_id="mock-balanced", provider="mock", tier="balanced"),
        ModelRecord(model_id="mock-reasoning", provider="mock", tier="frontier"),
        ModelRecord(model_id="gpt-6-luna", provider="openai", tier="cheap"),
        ModelRecord(model_id="gpt-6.1-terra", provider="openai", tier="balanced"),
        ModelRecord(model_id="gpt-6.3-astra", provider="openai", tier="frontier"),
        ModelRecord(model_id="claude-haiku-5-5", provider="anthropic", tier="cheap"),
        ModelRecord(model_id="claude-sonnet-5-6", provider="anthropic", tier="balanced"),
        ModelRecord(model_id="claude-opus-5-6", provider="anthropic", tier="frontier"),
        ModelRecord(model_id=CURRENT_MINI_MODEL, provider="openai", tier="cheap"),
        ModelRecord(
            model_id=LEGACY_MINI_MODEL,
            provider="openai",
            tier="cheap",
            status="deprecated",
            replacement_model_id=CURRENT_MINI_MODEL,
            deprecation_warning=(
                f"{LEGACY_MINI_MODEL} is deprecated; migrate to {CURRENT_MINI_MODEL}."
            ),
        ),
        ModelRecord(
            model_id=LEGACY_MOCK_MODEL,
            provider="mock",
            tier="cheap",
            status="deprecated",
            replacement_model_id="mock-economy",
            deprecation_warning=(f"{LEGACY_MOCK_MODEL} is deprecated; migrate to mock-economy."),
        ),
        ModelRecord(
            model_id="mock-economy-retired",
            provider="mock",
            tier="cheap",
            status="retired",
            replacement_model_id="mock-economy",
            deprecation_warning="mock-economy-retired is retired; traffic moved to mock-economy.",
        ),
    ]


class ModelRegistry:
    """Track active, deprecated, and retired model ids with migration targets."""

    def __init__(self, records: list[ModelRecord] | None = None) -> None:
        self._records = {record.model_id: record for record in (records or default_model_records())}

    def get(self, model_id: str) -> ModelRecord | None:
        return self._records.get(model_id)

    def resolve(self, model_id: str) -> tuple[str, ModelRecord | None, bool]:
        """Return the live model id, registry row, and whether a migration occurred."""
        record = self._records.get(model_id)
        if record is None:
            return model_id, None, False
        if record.status == "active":
            return record.model_id, record, False
        replacement = record.replacement_model_id
        if not replacement:
            raise ModelRetiredError(f"Model '{model_id}' is {record.status} and has no replacement")
        live = self._records.get(replacement)
        if live is None or live.status != "active":
            raise ModelRetiredError(
                f"Model '{model_id}' migrates to unavailable replacement '{replacement}'"
            )
        return live.model_id, record, True

    def default_for_tier(self, tier: RouteTier) -> str:
        preferred = TIER_DEFAULT_MODELS[tier]
        resolved, _, _ = self.resolve(preferred)
        return resolved


class ModelRouter:
    """Route tasks by tier and fall back when the primary provider fails."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        triage_classifier: JobTriageClassifier | None = None,
    ) -> None:
        self._registry = registry
        self._primary = primary
        self._fallback = fallback
        self._triage_classifier = triage_classifier
        self.fallback_count = 0
        self.retirement_count = 0
        self.primary_failures = 0
        self.triage_local_count = 0
        self.triage_escalation_count = 0

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    def tier_for_task(self, task_name: str) -> RouteTier:
        return TASK_TIER_MAP.get(task_name, "balanced")

    def decide(self, request: LLMRequest) -> RouteDecision:
        requested = request.model
        resolved, record, migrated = self._registry.resolve(requested)
        if migrated:
            self.retirement_count += 1
        tier = record.tier if record is not None else self.tier_for_task(request.task_name)
        warning = record.deprecation_warning if record is not None else None
        return RouteDecision(
            requested_model=requested,
            resolved_model=resolved,
            tier=tier,
            retirement_migrated=migrated,
            deprecation_warning=warning,
        )

    def route_request(self, request: LLMRequest) -> tuple[LLMRequest, RouteDecision]:
        decision = self.decide(request)
        routed = request.model_copy(update={"model": decision.resolved_model})
        return routed, decision

    def attach_triage_classifier(self, classifier: JobTriageClassifier) -> None:
        """Send high-volume first-pass triage to the distilled local classifier."""
        self._triage_classifier = classifier

    def triage_posting(self, job: JobPosting) -> ClassificationResult | None:
        """Run the local classifier when attached. Escalate review or low confidence."""
        if self._triage_classifier is None:
            return None
        result = self._triage_classifier.classify_posting(job)
        if result.escalate:
            self.triage_escalation_count += 1
        else:
            self.triage_local_count += 1
        return result

    async def complete(
        self,
        request: LLMRequest,
        *,
        primary: LLMProvider | None = None,
    ) -> tuple[LLMResponse, RouteDecision]:
        """Call the primary provider and fall back on retryable failures."""
        routed, decision = self.route_request(request)
        adapter = primary or self._primary
        try:
            response = await adapter.complete(routed)
            return response, decision
        except LLMError as exc:
            if not exc.retryable or self._fallback is None:
                raise
            self.primary_failures += 1
            self.fallback_count += 1
            fallback_response = await self._fallback.complete(routed)
            recovered = decision.model_copy(
                update={"fallback_used": True, "fallback_from": adapter.name}
            )
            return fallback_response, recovered
        except Exception as exc:
            raise RoutingError(str(exc)) from exc
