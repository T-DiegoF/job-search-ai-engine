"""Build a tailored interview plan from a JobCard and the candidate KB."""

from __future__ import annotations

from job_engine.domain.job_card import JobCard
from job_engine.domain.models import JobPosting
from job_engine.rag.models import ExperienceKnowledgeBase
from job_engine.voice.models import InterviewPlan, InterviewQuestion


def build_interview_plan(
    job: JobPosting,
    card: JobCard | None,
    knowledge_base: ExperienceKnowledgeBase,
) -> InterviewPlan:
    """Create 4-5 targeted questions covering architecture, stack, impact, and trade-offs."""
    role = card.role_title if card is not None else job.title
    stack = _stack_phrase(card)
    source_ids = [entry.source_id for entry in knowledge_base.entries[:4]]
    questions = [
        InterviewQuestion(
            question_id="q1-architecture",
            prompt=(
                f"Walk me through a backend architecture you owned that is relevant to "
                f"the {role} role at {job.company_name}."
            ),
            focus="backend architecture",
            kb_source_ids=_pick(source_ids, "exp:fintech-wallet-api"),
        ),
        InterviewQuestion(
            question_id="q2-stack",
            prompt=(
                f"This posting emphasizes {stack}. How have you used those tools in production, "
                "and where did you hit limits?"
            ),
            focus="stack skills",
            kb_source_ids=_pick(source_ids, "exp:python-django-payments"),
        ),
        InterviewQuestion(
            question_id="q3-impact",
            prompt=(
                "Tell me about a fintech or payments outcome you delivered. "
                "What changed for the business, and how did you measure it?"
            ),
            focus="behavioral fintech impact",
            kb_source_ids=_pick(source_ids, "exp:event-driven-sqs"),
        ),
        InterviewQuestion(
            question_id="q4-tradeoffs",
            prompt=(
                f"For a {role} on this team, how would you trade consistency, latency, "
                "and operational complexity in a ledger or payments API?"
            ),
            focus="role-specific trade-offs",
            kb_source_ids=_pick(source_ids, "exp:nestjs-ledger-service"),
        ),
        InterviewQuestion(
            question_id="q5-reliability",
            prompt=(
                "Describe a reliability incident or scaling constraint you handled. "
                "What did you change afterwards?"
            ),
            focus="reliability",
            kb_source_ids=_pick(source_ids, "exp:redis-rate-limiter"),
        ),
    ]
    return InterviewPlan(
        job_posting_id=(
            card.job_posting_id if card is not None else f"{job.source}:{job.external_id}"
        ),
        role_title=role,
        company_name=job.company_name,
        questions=questions,
    )


def _stack_phrase(card: JobCard | None) -> str:
    if card is None or not card.tech_stack_required:
        return "backend services, APIs, and data stores"
    return ", ".join(card.tech_stack_required[:4])


def _pick(source_ids: list[str], preferred: str) -> list[str]:
    if preferred in source_ids:
        return [preferred]
    return source_ids[:1]
