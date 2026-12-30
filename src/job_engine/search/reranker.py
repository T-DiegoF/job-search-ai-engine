"""Profile-fit reranking with structured fit and gap explanations."""

from __future__ import annotations

from job_engine.domain.models import EnglishRequirement, JobPosting, RemotePolicy
from job_engine.domain.normalize import infer_english_requirement, infer_remote_policy
from job_engine.domain.text import html_to_text, normalize_for_match
from job_engine.search.embeddings import detect_concepts
from job_engine.search.models import CandidateProfile, RankedJobResult, SearchHit
from job_engine.search.tokenize import job_document_text, tokenize

_ADVANCED_ENGLISH = {
    EnglishRequirement.ADVANCED,
    EnglishRequirement.FLUENT,
    EnglishRequirement.UPPER_INTERMEDIATE,
}
_NON_ENGINEERING_MARKERS = (
    "recruiter",
    "recruiting",
    "technical writer",
    "redactor",
    "copywriter",
    "support engineer",
    "qa analyst",
    "quality assurance",
    "account executive",
    "developer advocate",
    "sales executive",
)
_FRONTEND_MARKERS = ("frontend", "front-end", "front end")


def rerank_hits(
    hits: list[SearchHit],
    profile: CandidateProfile,
) -> list[RankedJobResult]:
    """Rerank retrieval hits against the candidate profile and explain fit."""
    scored = [_score_hit(hit, profile) for hit in hits]
    scored.sort(key=lambda item: (-item.rerank_score, item.job.source, item.job.external_id))
    ranked: list[RankedJobResult] = []
    for rank, item in enumerate(scored, start=1):
        ranked.append(item.model_copy(update={"rank": rank}))
    return ranked


def hits_as_ranked(hits: list[SearchHit]) -> list[RankedJobResult]:
    """Convert retrieval hits into RankedJobResult rows without explanations."""
    results: list[RankedJobResult] = []
    for hit in hits:
        results.append(
            RankedJobResult(
                job=hit.job,
                hybrid_score=hit.hybrid_score,
                keyword_score=hit.keyword_score,
                vector_score=hit.vector_score,
                rerank_score=hit.hybrid_score,
                fit_reasons=[],
                gap_reasons=[],
                rank=hit.rank,
            )
        )
    return results


def _score_hit(hit: SearchHit, profile: CandidateProfile) -> RankedJobResult:
    document = job_document_text(
        title=hit.job.title,
        company_name=hit.job.company_name,
        description_raw=hit.job.description_raw,
        location=hit.job.location,
    )
    skill_hits, missing_skills = _skill_overlap(document, profile.skills)
    domain_hit = _domain_overlap(document, profile.domains)
    remote_fit, remote_reason, remote_gap = _remote_fit(hit.job, profile)
    english_fit, english_reason, english_gap = _english_fit(hit.job, profile)
    location_fit, location_reason = _location_fit(document, profile)
    role_fit, role_reason, role_gap = _role_fit(hit.job, document)
    fit_reasons, gap_reasons = _explanations(
        skill_hits=skill_hits,
        missing_skills=missing_skills,
        domain_hit=domain_hit,
        remote_reason=remote_reason,
        remote_gap=remote_gap,
        english_reason=english_reason,
        english_gap=english_gap,
        location_reason=location_reason,
        role_reason=role_reason,
        role_gap=role_gap,
        profile=profile,
    )
    skill_score = _ratio(len(skill_hits), max(len(profile.skills), 1))
    rerank_score = (
        0.32 * skill_score
        + 0.16 * _clamp(hit.vector_score)
        + 0.10 * _normalized_hybrid(hit.hybrid_score)
        + 0.12 * remote_fit
        + 0.10 * english_fit
        + 0.12 * role_fit
        + 0.04 * (1.0 if domain_hit else 0.0)
        + 0.04 * location_fit
    )
    return RankedJobResult(
        job=hit.job,
        hybrid_score=hit.hybrid_score,
        keyword_score=hit.keyword_score,
        vector_score=hit.vector_score,
        rerank_score=rerank_score,
        fit_reasons=fit_reasons,
        gap_reasons=gap_reasons,
        rank=hit.rank,
    )


def _skill_overlap(document: str, skills: list[str]) -> tuple[list[str], list[str]]:
    tokens = set(tokenize(document))
    concepts = detect_concepts(document)
    hits: list[str] = []
    missing: list[str] = []
    for skill in skills:
        if _skill_present(skill, tokens, concepts, document):
            hits.append(skill)
        else:
            missing.append(skill)
    return hits, missing


def _skill_present(skill: str, tokens: set[str], concepts: set[str], document: str) -> bool:
    skill_tokens = tokenize(skill)
    if skill_tokens and all(token in tokens for token in skill_tokens):
        return True
    skill_concepts = detect_concepts(skill)
    if skill_concepts and skill_concepts <= concepts:
        return True
    return normalize_for_match(skill) in normalize_for_match(document)


def _domain_overlap(document: str, domains: list[str]) -> bool:
    concepts = detect_concepts(document)
    tokens = set(tokenize(document))
    for domain in domains:
        if detect_concepts(domain) & concepts:
            return True
        if any(token in tokens for token in tokenize(domain)):
            return True
    return False


def _remote_fit(
    job: JobPosting,
    profile: CandidateProfile,
) -> tuple[float, str | None, str | None]:
    if not profile.remote_only:
        return 1.0, None, None
    policy = job.remote_policy
    if policy is RemotePolicy.UNKNOWN:
        policy = infer_remote_policy(
            location=job.location,
            workplace_type=None,
            description=job.description_raw,
        )
    if policy is RemotePolicy.REMOTE:
        return 1.0, "Remote workplace matches the profile requirement", None
    if policy is RemotePolicy.HYBRID:
        return 0.2, None, "Workplace is hybrid rather than fully remote"
    if policy is RemotePolicy.ONSITE:
        return 0.0, None, "Workplace is onsite rather than fully remote"
    return 0.4, None, "Remote eligibility is unspecified"


def _english_fit(
    job: JobPosting,
    profile: CandidateProfile,
) -> tuple[float, str | None, str | None]:
    requirement = job.english_requirement
    if requirement is EnglishRequirement.UNKNOWN:
        blob = f"{job.title}\n{job.location or ''}\n{html_to_text(job.description_raw)}"
        requirement = infer_english_requirement(blob)
    if requirement in {EnglishRequirement.UNKNOWN, EnglishRequirement.NONE}:
        return 0.8, "English requirement is unspecified or not required", None
    if requirement in _ADVANCED_ENGLISH and profile.max_english == "intermediate":
        return 0.1, None, f"English requirement is {requirement.value}, above intermediate"
    return 1.0, f"English requirement {requirement.value} fits the profile", None


def _role_fit(job: JobPosting, document: str) -> tuple[float, str | None, str | None]:
    title = normalize_for_match(job.title)
    blob = normalize_for_match(document)
    for marker in _NON_ENGINEERING_MARKERS:
        if marker in title or marker in blob:
            return 0.05, None, f"Role looks like {marker}, not a backend engineering seat"
    frontend_title = any(marker in title for marker in _FRONTEND_MARKERS)
    backend_title = "backend" in title or "back-end" in title or "api" in title
    if frontend_title and not backend_title:
        return 0.15, None, "Title is frontend-focused rather than backend"
    if backend_title or "backend" in blob or "api" in blob or "microservicio" in blob:
        return 1.0, "Role is a backend or API engineering position", None
    return 0.45, None, "Backend engineering scope is not explicit"


def _location_fit(document: str, profile: CandidateProfile) -> tuple[float, str | None]:
    blob = normalize_for_match(document)
    for location in profile.preferred_locations:
        if normalize_for_match(location) in blob:
            return 1.0, f"Location mentions {location}"
    if "latam" in blob or "latin america" in blob or "argentina" in blob:
        return 1.0, "Location is compatible with Argentina/LATAM"
    return 0.3, None


def _explanations(
    *,
    skill_hits: list[str],
    missing_skills: list[str],
    domain_hit: bool,
    remote_reason: str | None,
    remote_gap: str | None,
    english_reason: str | None,
    english_gap: str | None,
    location_reason: str | None,
    role_reason: str | None,
    role_gap: str | None,
    profile: CandidateProfile,
) -> tuple[list[str], list[str]]:
    fit: list[str] = []
    gaps: list[str] = []
    if skill_hits:
        fit.append("Profile skills present: " + ", ".join(skill_hits))
    if domain_hit:
        fit.append("Domain overlap with " + ", ".join(profile.domains))
    if remote_reason:
        fit.append(remote_reason)
    if english_reason:
        fit.append(english_reason)
    if location_reason:
        fit.append(location_reason)
    if role_reason:
        fit.append(role_reason)
    if missing_skills:
        gaps.append("Profile skills not stated: " + ", ".join(missing_skills[:5]))
    if remote_gap:
        gaps.append(remote_gap)
    if english_gap:
        gaps.append(english_gap)
    if role_gap:
        gaps.append(role_gap)
    if not fit:
        fit.append("Limited explicit overlap with the candidate profile")
    return fit, gaps


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _clamp(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _normalized_hybrid(score: float) -> float:
    # RRF scores are small; map a typical top hit near 0.03 onto a 0-1 scale.
    scaled = score / 0.04
    return _clamp(scaled)
