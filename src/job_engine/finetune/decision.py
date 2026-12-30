"""Decision rule for when prompting is enough versus when fine-tuning pays off."""

from __future__ import annotations

from decimal import Decimal

from job_engine.finetune.models import FineTuneDecision

MIN_LABELED_EXAMPLES = 50
DEFAULT_QUALITY_FLOOR = 0.80
DEFAULT_MONTHLY_VOLUME = 2000
COST_SAVINGS_FLOOR = Decimal("0.05")
QUALITY_GAIN_FLOOR = 0.02


def should_fine_tune(
    *,
    labeled_examples: int,
    prompt_macro_f1: float,
    tuned_macro_f1: float,
    prompt_cost_per_1k: Decimal,
    tuned_cost_per_1k: Decimal,
    monthly_volume: int = DEFAULT_MONTHLY_VOLUME,
    quality_floor: float = DEFAULT_QUALITY_FLOOR,
    task_is_closed_set: bool = True,
    labels_stable: bool = True,
) -> FineTuneDecision:
    """Return whether distillation or LoRA is worth the training cost.

    Fine-tuning is skipped when the task is open-ended, labels keep changing,
    the labeled set is too small, or the best prompt already clears the quality
    floor at a volume that does not repay training. Distillation pays off for
    stable, high-volume closed-set triage when the small model holds quality
    and cuts cost.
    """
    labeled_ok = labeled_examples >= MIN_LABELED_EXAMPLES
    quality_holds = tuned_macro_f1 + 1e-12 >= quality_floor
    prompt_sufficient = prompt_macro_f1 + 1e-12 >= quality_floor
    monthly_prompt_cost = prompt_cost_per_1k * Decimal(monthly_volume) / Decimal(1000)
    monthly_tuned_cost = tuned_cost_per_1k * Decimal(monthly_volume) / Decimal(1000)
    savings = monthly_prompt_cost - monthly_tuned_cost
    volume_ok = monthly_volume >= 500 and savings >= COST_SAVINGS_FLOOR
    quality_gain = tuned_macro_f1 - prompt_macro_f1

    if not task_is_closed_set:
        return _decision(
            False,
            "Keep prompting: the task is open-ended generation, not closed-set triage.",
            prompt_sufficient,
            volume_ok,
            labeled_ok,
            quality_holds,
        )
    if not labels_stable:
        return _decision(
            False,
            "Keep prompting: labels or search criteria still change too often to freeze a model.",
            prompt_sufficient,
            volume_ok,
            labeled_ok,
            quality_holds,
        )
    if not labeled_ok:
        return _decision(
            False,
            "Keep prompting: fewer than 50 labeled or distilled examples are available.",
            prompt_sufficient,
            volume_ok,
            labeled_ok,
            quality_holds,
        )
    if not quality_holds:
        return _decision(
            False,
            "Keep prompting: the tuned classifier missed the quality floor on held-out data.",
            prompt_sufficient,
            volume_ok,
            labeled_ok,
            quality_holds,
        )
    if prompt_sufficient and not volume_ok and quality_gain < QUALITY_GAIN_FLOOR:
        return _decision(
            False,
            "Keep prompting: quality already clears the floor and volume does not repay training.",
            prompt_sufficient,
            volume_ok,
            labeled_ok,
            quality_holds,
        )
    if quality_holds and (volume_ok or quality_gain >= QUALITY_GAIN_FLOOR):
        return _decision(
            True,
            "Fine-tune or distill: closed-set triage holds quality and reduces cost or latency.",
            prompt_sufficient,
            volume_ok,
            labeled_ok,
            quality_holds,
        )
    return _decision(
        False,
        "Keep prompting and RAG: the measured gain does not justify a dedicated model.",
        prompt_sufficient,
        volume_ok,
        labeled_ok,
        quality_holds,
    )


def _decision(
    flag: bool,
    reason: str,
    prompt_sufficient: bool,
    volume_ok: bool,
    labeled_ok: bool,
    quality_holds: bool,
) -> FineTuneDecision:
    return FineTuneDecision(
        should_fine_tune=flag,
        reason=reason,
        prompt_sufficient=prompt_sufficient,
        volume_justifies_training=volume_ok,
        labeled_examples_sufficient=labeled_ok,
        quality_holds=quality_holds,
    )
