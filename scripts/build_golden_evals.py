#!/usr/bin/env python3
"""Build the Module 3 golden job-posting dataset.

The JSONL file is the committed artifact. Re-run this script after editing
labels so hashes, timestamps, and hard-filter outcomes stay consistent.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from job_engine.domain.hashing import compute_content_hash
from job_engine.domain.job_card import JobCard, JobCardDraft
from job_engine.domain.models import CandidateFilterProfile, JobPosting, RemotePolicy
from job_engine.extract.filters import evaluate_job_with_card
from job_engine.filters.engine import HardFilterEngine

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "evals" / "golden_job_postings.jsonl"
FROZEN_NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
POSTED_AT = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)

# Repeated labels extracted to keep SonarCloud S1192 clean.
TITLE_SENIOR_BACKEND = "Senior Backend Engineer"
LOC_REMOTE_LATAM = "Remote, LATAM"
LOC_REMOTO_ARGENTINA = "Remoto, Argentina"
LOC_BUENOS_AIRES = "Buenos Aires, Argentina"
TITLE_DATA_ENGINEER = "Data Engineer"
TITLE_BACKEND_ENGINEER = "Backend Engineer"
TITLE_PLATFORM_ENGINEER = "Platform Engineer"
TITLE_ENGINEERING_MANAGER = "Engineering Manager"
LOC_REMOTE_ARGENTINA = "Remote, Argentina"
LOC_REMOTE_WORLDWIDE = "Remote, Worldwide"
TITLE_OFFICE_COORDINATOR = "Office Coordinator"
TITLE_SUPPORT_ENGINEER = "Support Engineer"
TITLE_PYTHON_ENGINEER = "Python Engineer"
TITLE_SENIOR_DATA_ENGINEER = "Senior Data Engineer"
TITLE_DESARROLLADOR_BACKEND = "Desarrollador Backend"
TITLE_SOLUTIONS_ENGINEER = "Solutions Engineer"
TITLE_IMPLEMENTATION_ENGINEER = "Implementation Engineer"
TITLE_DESARROLLADOR_SENIOR = "Desarrollador Senior"
TITLE_QA_AUTOMATION = "QA Automation Engineer"
TITLE_TECHNICAL_WRITER = "Technical Writer"
TITLE_FASTAPI_ENGINEER = "FastAPI Engineer"
TITLE_LEAD_PLATFORM = "Lead Platform Engineer"
TITLE_PRINCIPAL_ENGINEER = "Principal Engineer"
TITLE_RESEARCH_ENGINEER = "Research Engineer"
TITLE_DESARROLLADOR_PYTHON = "Desarrollador Python"


NULL_CARD: dict[str, Any] = {
    "seniority": None,
    "work_mode": None,
    "remote_regions": [],
    "english_level": None,
    "tech_stack_required": [],
    "tech_stack_nice_to_have": [],
    "years_experience_min": None,
    "salary_min": None,
    "salary_max": None,
    "salary_currency": None,
    "salary_period": None,
    "requirements": [],
    "responsibilities": [],
    "company_size_max_hint": None,
}


def card(role_title: str, **fields: Any) -> dict[str, Any]:
    payload = {"role_title": role_title, **NULL_CARD, **fields}
    return JobCardDraft.model_validate(payload).model_dump(mode="json")


def posting(
    *,
    example_id: str,
    source: str,
    title: str,
    company: str,
    description: str,
    location: str | None,
    salary_raw: str | None,
    remote_policy: str,
) -> dict[str, Any]:
    canonical_url = f"https://example.com/jobs/{example_id}"
    content_hash = compute_content_hash(
        source=source,
        external_id=example_id,
        canonical_url=canonical_url,
        company_name=company,
        title=title,
        description_raw=description,
        location=location,
        salary_raw=salary_raw,
        posted_at=POSTED_AT,
    )
    job = JobPosting(
        source=source,
        external_id=example_id,
        canonical_url=canonical_url,
        company_name=company,
        title=title,
        description_raw=description,
        location=location,
        remote_policy=RemotePolicy(remote_policy),
        salary_raw=salary_raw,
        posted_at=POSTED_AT,
        ingested_at=FROZEN_NOW,
        content_hash=content_hash,
    )
    return job.model_dump(mode="json")


def hard_filter_pass(posting_payload: dict[str, Any], expected_card: dict[str, Any]) -> bool:
    job = JobPosting.model_validate(posting_payload)
    draft = JobCardDraft.model_validate(expected_card)
    persisted = JobCard.from_draft(
        draft,
        job_posting_id=f"{job.source}:{job.external_id}",
        prompt_version="golden",
        model_used="human-label",
        extracted_at=FROZEN_NOW,
    )
    engine = HardFilterEngine(CandidateFilterProfile(), now=FROZEN_NOW)
    return evaluate_job_with_card(engine, job, persisted).passed


def mutate(base: dict[str, Any], **fields: Any) -> dict[str, Any]:
    payload = dict(base)
    payload.update(fields)
    return JobCardDraft.model_validate(payload).model_dump(mode="json")


def example(
    example_id: str,
    *,
    source: str,
    title: str,
    company: str,
    location: str | None,
    remote_policy: str,
    description: str,
    expected: dict[str, Any],
    salary_raw: str | None = None,
    human_verdict: str = "pass",
    failure_category: str | None = None,
    calibration_card: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": example_id,
        "source": source,
        "title": title,
        "company": company,
        "location": location,
        "remote_policy": remote_policy,
        "description": description,
        "salary_raw": salary_raw,
        "expected": expected,
        "human_verdict": human_verdict,
        "failure_category": failure_category,
        "calibration_card": calibration_card,
    }


EXAMPLES: list[dict[str, Any]] = [
    example(
        "gold-001",
        source="getonbrd",
        title=TITLE_SENIOR_BACKEND,
        company="Andes Labs",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 4000-5500 per month",
        description=(
            "Senior Backend Engineer. Fully remote from LATAM. Intermediate English (B1) "
            "required. Python, FastAPI and Postgres required. Docker is a plus. "
            "4+ years of experience. Team of 80 employees. Build APIs."
        ),
        expected=card(
            TITLE_SENIOR_BACKEND,
            seniority="senior",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "FastAPI", "Postgres"],
            tech_stack_nice_to_have=["Docker"],
            years_experience_min=4,
            salary_min=4000,
            salary_max=5500,
            salary_currency="USD",
            salary_period="monthly",
            company_size_max_hint=80,
        ),
    ),
    example(
        "gold-002",
        source="getonbrd",
        title="Desarrollador Python Semi Senior",
        company="Pampa Soft",
        location=LOC_REMOTO_ARGENTINA,
        remote_policy="remote",
        salary_raw="ARS 1800000-2200000 per month",
        description=(
            "Buscamos Desarrollador Python Semi Senior. Trabajo 100% remoto desde Argentina. "
            "Inglés intermedio (B1) excluyente. Python y Django requeridos. PostgreSQL es un plus. "
            "3+ años de experiencia. Empresa de 45 empleados."
        ),
        expected=card(
            "Desarrollador Python Semi Senior",
            seniority="mid",
            work_mode="remote",
            remote_regions=["Argentina"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Django"],
            tech_stack_nice_to_have=["PostgreSQL"],
            years_experience_min=3,
            salary_min=1800000,
            salary_max=2200000,
            salary_currency="ARS",
            salary_period="monthly",
            company_size_max_hint=45,
        ),
    ),
    example(
        "gold-003",
        source="email_bumeran",
        title="Frontend React Híbrido",
        company="Sur Digital",
        location=LOC_BUENOS_AIRES,
        remote_policy="hybrid",
        description=(
            "Frontend React. Modalidad híbrida en Buenos Aires, tres días de oficina. "
            "Inglés básico. React y TypeScript requeridos. Sin salario publicado."
        ),
        expected=card(
            "Frontend React Híbrido",
            work_mode="hybrid",
            english_level="basic",
            tech_stack_required=["React", "TypeScript"],
        ),
    ),
    example(
        "gold-004",
        source="email_zonajobs",
        title=TITLE_DATA_ENGINEER,
        company="Cordoba Analytics",
        location="Córdoba, Argentina",
        remote_policy="onsite",
        description=(
            "Data Engineer presencial en Córdoba. Python y SQL requeridos. "
            "No se indica nivel de idioma ni seniority. Empresa de 30 empleados."
        ),
        expected=card(
            TITLE_DATA_ENGINEER,
            work_mode="onsite",
            tech_stack_required=["Python", "SQL"],
            company_size_max_hint=30,
        ),
    ),
    example(
        "gold-005",
        source="getonbrd",
        title="Ingeniero de Software Senior",
        company="Austral Cloud",
        location="Remoto, Chile",
        remote_policy="remote",
        salary_raw="CLP 2500000-3200000 per month",
        description=(
            "Ingeniero de Software Senior. 100% remoto desde Chile. Inglés avanzado (C1) "
            "requerido. Python, FastAPI y Kubernetes requeridos. 5+ años de experiencia."
        ),
        expected=card(
            "Ingeniero de Software Senior",
            seniority="senior",
            work_mode="remote",
            remote_regions=["Chile"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python", "FastAPI", "Kubernetes"],
            years_experience_min=5,
            salary_min=2500000,
            salary_max=3200000,
            salary_currency="CLP",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-006",
        source="getonbrd",
        title="Junior Python Developer",
        company="Lima Apps",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Junior Python Developer. Fully remote LATAM. Basic English. Python required. "
            "Salary not published. Mentorship provided."
        ),
        expected=card(
            "Junior Python Developer",
            seniority="junior",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="basic",
            tech_stack_required=["Python"],
        ),
    ),
    example(
        "gold-007",
        source="greenhouse",
        title=TITLE_BACKEND_ENGINEER,
        company="Rio Payments",
        location="Remote, Brazil",
        remote_policy="remote",
        salary_raw="BRL 12000-16000 per month",
        description=(
            "Backend Engineer. Fully remote from Brazil. Intermediate English (B1). "
            "Python and PostgreSQL required. 3+ years of experience."
        ),
        expected=card(
            TITLE_BACKEND_ENGINEER,
            work_mode="remote",
            remote_regions=["Brazil"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "PostgreSQL"],
            years_experience_min=3,
            salary_min=12000,
            salary_max=16000,
            salary_currency="BRL",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-008",
        source="lever",
        title=TITLE_PLATFORM_ENGINEER,
        company="CDMX Cloud",
        location="Remote, Mexico",
        remote_policy="remote",
        salary_raw="MXN 45000-60000 per month",
        description=(
            "Platform Engineer. Fully remote Mexico. Upper-intermediate English (B2). "
            "Kubernetes and Terraform required. Docker is a plus. Team of 90 employees."
        ),
        expected=card(
            TITLE_PLATFORM_ENGINEER,
            work_mode="remote",
            remote_regions=["Mexico"],
            english_level="upper_intermediate_b2",
            tech_stack_required=["Kubernetes", "Terraform"],
            tech_stack_nice_to_have=["Docker"],
            salary_min=45000,
            salary_max=60000,
            salary_currency="MXN",
            salary_period="monthly",
            company_size_max_hint=90,
        ),
    ),
    example(
        "gold-009",
        source="ashby",
        title="Staff Backend Engineer",
        company="Montevideo Systems",
        location="Remote, Uruguay",
        remote_policy="remote",
        description=(
            "Staff Backend Engineer. Fully remote Uruguay. Fluent English required. "
            "Go and Postgres required. Kafka is a plus. 8+ years of experience. "
            "Salary not disclosed."
        ),
        expected=card(
            "Staff Backend Engineer",
            seniority="staff",
            work_mode="remote",
            remote_regions=["Uruguay"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Go", "Postgres"],
            tech_stack_nice_to_have=["Kafka"],
            years_experience_min=8,
        ),
    ),
    example(
        "gold-010",
        source="getonbrd",
        title="Analista QA",
        company="Quito Labs",
        location="Remoto, Ecuador",
        remote_policy="remote",
        description=(
            "Analista QA. Trabajo remoto desde Ecuador. Inglés no requerido. "
            "SQL requerido. Empresa de 25 empleados. Salario a convenir."
        ),
        expected=card(
            "Analista QA",
            work_mode="remote",
            remote_regions=["Ecuador"],
            english_level="none",
            tech_stack_required=["SQL"],
            company_size_max_hint=25,
        ),
    ),
    example(
        "gold-011",
        source="getonbrd",
        title="Desarrollador Full Stack",
        company="Bogota Stack",
        location="Remoto, Colombia",
        remote_policy="remote",
        salary_raw="USD 2500-3200 per month",
        description=(
            "<div><h2>Desarrollador Full Stack</h2><p>100% remoto desde Colombia.</p>"
            "<p>Inglés upper-intermediate (B2+).</p><ul><li>Python requerido</li>"
            "<li>React requerido</li><li>Docker es un plus</li></ul>"
            "<p>4+ años de experiencia. Empresa de 60 empleados.</p></div>"
        ),
        expected=card(
            "Desarrollador Full Stack",
            work_mode="remote",
            remote_regions=["Colombia"],
            english_level="upper_intermediate_b2",
            tech_stack_required=["Python", "React"],
            tech_stack_nice_to_have=["Docker"],
            years_experience_min=4,
            salary_min=2500,
            salary_max=3200,
            salary_currency="USD",
            salary_period="monthly",
            company_size_max_hint=60,
        ),
    ),
    example(
        "gold-012",
        source="email_linkedin",
        title="Python Developer",
        company="Asuncion Soft",
        location="Remote, Paraguay",
        remote_policy="remote",
        description=(
            "Python Developer. Fully remote Paraguay. Intermediate English. "
            "Python and Django required. Company size and salary omitted."
        ),
        expected=card(
            "Python Developer",
            work_mode="remote",
            remote_regions=["Paraguay"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Django"],
        ),
    ),
    example(
        "gold-013",
        source="getonbrd",
        title="Lead Backend Engineer",
        company="Santiago Core",
        location="Híbrido, Santiago",
        remote_policy="hybrid",
        salary_raw="USD 5000-6500 per month",
        description=(
            "Lead Backend Engineer. Modalidad híbrida en Santiago. Inglés avanzado C1. "
            "Python y Kubernetes requeridos. 6+ años de experiencia."
        ),
        expected=card(
            "Lead Backend Engineer",
            seniority="lead",
            work_mode="hybrid",
            english_level="advanced_c1_plus",
            tech_stack_required=["Python", "Kubernetes"],
            years_experience_min=6,
            salary_min=5000,
            salary_max=6500,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-014",
        source="email_bumeran",
        title="Soporte Técnico",
        company="Mendoza Help",
        location="Presencial, Mendoza",
        remote_policy="onsite",
        description=(
            "Soporte Técnico presencial en Mendoza. Inglés básico. "
            "No se indica stack de desarrollo ni salario."
        ),
        expected=card(
            "Soporte Técnico",
            work_mode="onsite",
            english_level="basic",
        ),
    ),
    example(
        "gold-015",
        source="getonbrd",
        title="Machine Learning Engineer",
        company="Latam Models",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 4500-6000 per month",
        description=(
            "Machine Learning Engineer. Fully remote LATAM. Intermediate English (B1). "
            "Python, PyTorch and SQL required. 4+ years of experience. Team of 70 employees."
        ),
        expected=card(
            "Machine Learning Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "PyTorch", "SQL"],
            years_experience_min=4,
            salary_min=4500,
            salary_max=6000,
            salary_currency="USD",
            salary_period="monthly",
            company_size_max_hint=70,
        ),
    ),
    example(
        "gold-016",
        source="greenhouse",
        title=TITLE_ENGINEERING_MANAGER,
        company="Andes Platform",
        location=LOC_REMOTE_ARGENTINA,
        remote_policy="remote",
        description=(
            "Engineering Manager. Fully remote Argentina. Advanced English (C1) required. "
            "Python required. 7+ years of experience. Salary not listed."
        ),
        expected=card(
            TITLE_ENGINEERING_MANAGER,
            seniority="manager",
            work_mode="remote",
            remote_regions=["Argentina"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python"],
            years_experience_min=7,
        ),
    ),
    example(
        "gold-017",
        source="getonbrd",
        title="Pasante de Datos",
        company="Rosario Data",
        location="Híbrido, Rosario",
        remote_policy="hybrid",
        description=(
            "Pasante de Datos. Modalidad híbrida en Rosario. Inglés básico. "
            "Python y SQL requeridos. Sin salario publicado."
        ),
        expected=card(
            "Pasante de Datos",
            seniority="intern",
            work_mode="hybrid",
            english_level="basic",
            tech_stack_required=["Python", "SQL"],
        ),
    ),
    example(
        "gold-018",
        source="lever",
        title="Site Reliability Engineer",
        company="Patagonia Ops",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 3800-4800 per month",
        description=(
            "Site Reliability Engineer. Fully remote LATAM. Upper-intermediate English (B2). "
            "Kubernetes, Terraform and Linux required. 5+ years of experience."
        ),
        expected=card(
            "Site Reliability Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="upper_intermediate_b2",
            tech_stack_required=["Kubernetes", "Terraform", "Linux"],
            years_experience_min=5,
            salary_min=3800,
            salary_max=4800,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-019",
        source="ashby",
        title="Product Engineer",
        company="Norte UX",
        location=LOC_REMOTE_WORLDWIDE,
        remote_policy="remote",
        description=(
            "Product Engineer. Fully remote worldwide. Intermediate English (B1). "
            "TypeScript and React required. Next.js is a plus. Team of 40 employees."
        ),
        expected=card(
            "Product Engineer",
            work_mode="remote",
            remote_regions=["Worldwide"],
            english_level="intermediate_b1",
            tech_stack_required=["TypeScript", "React"],
            tech_stack_nice_to_have=["Next.js"],
            company_size_max_hint=40,
        ),
    ),
    example(
        "gold-020",
        source="getonbrd",
        title="Desarrollador Java Semi Senior",
        company="Litoral Bank Tech",
        location=LOC_REMOTO_ARGENTINA,
        remote_policy="remote",
        salary_raw="ARS 2000000-2500000 per month",
        description=(
            "Desarrollador Java Semi Senior. 100% remoto Argentina. Inglés intermedio. "
            "Java y SQL requeridos. Kafka es deseable. 3+ años de experiencia."
        ),
        expected=card(
            "Desarrollador Java Semi Senior",
            seniority="mid",
            work_mode="remote",
            remote_regions=["Argentina"],
            english_level="intermediate_b1",
            tech_stack_required=["Java", "SQL"],
            tech_stack_nice_to_have=["Kafka"],
            years_experience_min=3,
            salary_min=2000000,
            salary_max=2500000,
            salary_currency="ARS",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-021",
        source="greenhouse",
        title="Senior Python Engineer",
        company="Northwind Remote",
        location=LOC_REMOTE_WORLDWIDE,
        remote_policy="remote",
        salary_raw="USD 110000-140000 per year",
        description=(
            "Senior Python Engineer. Fully remote worldwide. Intermediate English (B1). "
            "Python, FastAPI and Postgres required. 5+ years of experience. "
            "Team of 120 employees."
        ),
        expected=card(
            "Senior Python Engineer",
            seniority="senior",
            work_mode="remote",
            remote_regions=["Worldwide"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "FastAPI", "Postgres"],
            years_experience_min=5,
            salary_min=110000,
            salary_max=140000,
            salary_currency="USD",
            salary_period="annual",
            company_size_max_hint=120,
        ),
    ),
    example(
        "gold-022",
        source="lever",
        title=TITLE_BACKEND_ENGINEER,
        company="US Only Cloud",
        location="Remote, United States",
        remote_policy="remote",
        salary_raw="USD 130000-160000 per year",
        description=(
            "Backend Engineer. Remote, United States only. Must be authorized to work in "
            "the United States. Intermediate English. Python and AWS required."
        ),
        expected=card(
            TITLE_BACKEND_ENGINEER,
            work_mode="remote",
            remote_regions=["United States"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "AWS"],
            salary_min=130000,
            salary_max=160000,
            salary_currency="USD",
            salary_period="annual",
        ),
    ),
    example(
        "gold-023",
        source="ashby",
        title="Frontend Engineer",
        company="Berlin Apps",
        location="Remote, Europe",
        remote_policy="remote",
        salary_raw="EUR 5500-7000 per month",
        description=(
            "Frontend Engineer. Fully remote Europe. Advanced English (C1). "
            "TypeScript and React required. Vue is a plus."
        ),
        expected=card(
            "Frontend Engineer",
            work_mode="remote",
            remote_regions=["Europe"],
            english_level="advanced_c1_plus",
            tech_stack_required=["TypeScript", "React"],
            tech_stack_nice_to_have=["Vue"],
            salary_min=5500,
            salary_max=7000,
            salary_currency="EUR",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-024",
        source="greenhouse",
        title="Staff Software Engineer",
        company="Atlas Infra",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 9000-12000 per month",
        description=(
            "Staff Software Engineer. Fully remote LATAM. Fluent English required. "
            "Go, Kubernetes and Postgres required. 8+ years of experience."
        ),
        expected=card(
            "Staff Software Engineer",
            seniority="staff",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Go", "Kubernetes", "Postgres"],
            years_experience_min=8,
            salary_min=9000,
            salary_max=12000,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-025",
        source="lever",
        title="Contract Python Developer",
        company="Hourly Works",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 40-55 per hour",
        description=(
            "Contract Python Developer. Fully remote LATAM. Intermediate English (B1). "
            "Python and Django required. Hourly contract."
        ),
        expected=card(
            "Contract Python Developer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Django"],
            salary_min=40,
            salary_max=55,
            salary_currency="USD",
            salary_period="hourly",
        ),
    ),
    example(
        "gold-026",
        source="ashby",
        title="Data Platform Engineer",
        company="Nordic Data",
        location="Remote, Europe",
        remote_policy="remote",
        salary_raw="EUR 70000-85000 per year",
        description=(
            "Data Platform Engineer. Fully remote Europe. Upper-intermediate English (B2). "
            "Python, Spark and Airflow required. dbt is a plus."
        ),
        expected=card(
            "Data Platform Engineer",
            work_mode="remote",
            remote_regions=["Europe"],
            english_level="upper_intermediate_b2",
            tech_stack_required=["Python", "Spark", "Airflow"],
            tech_stack_nice_to_have=["dbt"],
            salary_min=70000,
            salary_max=85000,
            salary_currency="EUR",
            salary_period="annual",
        ),
    ),
    example(
        "gold-027",
        source="greenhouse",
        title="API Engineer",
        company="Quiet Spec",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "API Engineer. Fully remote LATAM. Python and FastAPI required. "
            "Language requirements, compensation, and seniority are omitted."
        ),
        expected=card(
            "API Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            tech_stack_required=["Python", "FastAPI"],
        ),
    ),
    example(
        "gold-028",
        source="lever",
        title="Customer Engineer",
        company="Global Support",
        location=LOC_REMOTE_WORLDWIDE,
        remote_policy="remote",
        description=(
            "Customer Engineer. Fully remote worldwide. Fluent English required. "
            "Python required. Salary not published."
        ),
        expected=card(
            "Customer Engineer",
            work_mode="remote",
            remote_regions=["Worldwide"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python"],
        ),
    ),
    example(
        "gold-029",
        source="ashby",
        title=TITLE_BACKEND_ENGINEER,
        company="B2 Collective",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 3500-4200 per month",
        description=(
            "Backend Engineer. Fully remote LATAM. Upper-intermediate English (B2) required. "
            "Python and PostgreSQL required. 4+ years of experience."
        ),
        expected=card(
            TITLE_BACKEND_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="upper_intermediate_b2",
            tech_stack_required=["Python", "PostgreSQL"],
            years_experience_min=4,
            salary_min=3500,
            salary_max=4200,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-030",
        source="greenhouse",
        title="Senior Full Stack Engineer",
        company="HTML Heavy Co",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 4200-5100 per month",
        description=(
            "<section><h1>Senior Full Stack Engineer</h1><p>Fully remote from LATAM.</p>"
            "<p>Intermediate English (B1) required.</p><ul><li>Python required</li>"
            "<li>React required</li><li>Docker is a plus</li></ul>"
            "<p>5+ years of experience. Team of 55 employees.</p></section>"
        ),
        expected=card(
            "Senior Full Stack Engineer",
            seniority="senior",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "React"],
            tech_stack_nice_to_have=["Docker"],
            years_experience_min=5,
            salary_min=4200,
            salary_max=5100,
            salary_currency="USD",
            salary_period="monthly",
            company_size_max_hint=55,
        ),
    ),
    example(
        "gold-031",
        source="lever",
        title="Infrastructure Engineer",
        company="Lever Style Co",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Infrastructure Engineer. Fully remote LATAM. Intermediate English. "
            "AWS, Terraform and Linux required. Kubernetes is a plus. "
            "Compensation discussed during the process."
        ),
        expected=card(
            "Infrastructure Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["AWS", "Terraform", "Linux"],
            tech_stack_nice_to_have=["Kubernetes"],
        ),
    ),
    example(
        "gold-032",
        source="ashby",
        title="Mobile Engineer",
        company="Ashby Style Co",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 3000-3800 per month",
        description=(
            "Mobile Engineer. Fully remote LATAM. Basic English. Kotlin required. "
            "Java is a plus. Team of 35 employees."
        ),
        expected=card(
            "Mobile Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="basic",
            tech_stack_required=["Kotlin"],
            tech_stack_nice_to_have=["Java"],
            salary_min=3000,
            salary_max=3800,
            salary_currency="USD",
            salary_period="monthly",
            company_size_max_hint=35,
        ),
    ),
    example(
        "gold-033",
        source="greenhouse",
        title="Analytics Engineer",
        company="Metric House",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Analytics Engineer. Fully remote LATAM. Intermediate English (B1). "
            "SQL and dbt required. Snowflake is a plus. Python is a plus."
        ),
        expected=card(
            "Analytics Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["SQL", "dbt"],
            tech_stack_nice_to_have=["Snowflake", "Python"],
        ),
    ),
    example(
        "gold-034",
        source="lever",
        title="Go Backend Engineer",
        company="Gopher LATAM",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 4000-5000 per month",
        description=(
            "Go Backend Engineer. Fully remote LATAM. Intermediate English. "
            "Go and Kubernetes required. 4+ years of experience."
        ),
        expected=card(
            "Go Backend Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Go", "Kubernetes"],
            years_experience_min=4,
            salary_min=4000,
            salary_max=5000,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-035",
        source="ashby",
        title="Django Developer",
        company="ORM Studio",
        location=LOC_REMOTE_ARGENTINA,
        remote_policy="remote",
        description=(
            "Django Developer. Fully remote Argentina. Intermediate English (B1). "
            "Python, Django and Postgres required. Redis is a plus."
        ),
        expected=card(
            "Django Developer",
            work_mode="remote",
            remote_regions=["Argentina"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Django", "Postgres"],
            tech_stack_nice_to_have=["Redis"],
        ),
    ),
    example(
        "gold-036",
        source="greenhouse",
        title="React Native Engineer",
        company="Pocket Apps",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 3200-4000 per month",
        description=(
            "Mobile engineer opening. Fully remote LATAM. Intermediate English. "
            "React and TypeScript required. 3+ years of experience."
        ),
        expected=card(
            "React Native Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["React", "TypeScript"],
            years_experience_min=3,
            salary_min=3200,
            salary_max=4000,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-037",
        source="lever",
        title="Security Engineer",
        company="Shield LATAM",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Security Engineer. Fully remote LATAM. Upper-intermediate English (B2). "
            "Python and Linux required. Years of experience not stated. Salary omitted."
        ),
        expected=card(
            "Security Engineer",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="upper_intermediate_b2",
            tech_stack_required=["Python", "Linux"],
        ),
    ),
    example(
        "gold-038",
        source="greenhouse",
        title=TITLE_SENIOR_BACKEND,
        company="MegaCorp",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 5000-6500 per month",
        description=(
            "Senior Backend Engineer. Fully remote LATAM. Intermediate English (B1). "
            "Python and FastAPI required. Company of 800 employees."
        ),
        expected=card(
            TITLE_SENIOR_BACKEND,
            seniority="senior",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "FastAPI"],
            salary_min=5000,
            salary_max=6500,
            salary_currency="USD",
            salary_period="monthly",
            company_size_max_hint=800,
        ),
    ),
    example(
        "gold-039",
        source="ashby",
        title="Software Engineering Intern",
        company="Campus Labs",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Software Engineering Intern. Fully remote LATAM. Basic English. "
            "Python required. Paid internship. Salary USD 800-1000 per month."
        ),
        salary_raw="USD 800-1000 per month",
        expected=card(
            "Software Engineering Intern",
            seniority="intern",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="basic",
            tech_stack_required=["Python"],
            salary_min=800,
            salary_max=1000,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-040",
        source="lever",
        title=TITLE_ENGINEERING_MANAGER,
        company="People First",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 7000-8500 per month",
        description=(
            "Engineering Manager. Fully remote LATAM. Advanced English (C1). "
            "Python required. 8+ years of experience. Team of 150 employees."
        ),
        expected=card(
            TITLE_ENGINEERING_MANAGER,
            seniority="manager",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python"],
            years_experience_min=8,
            salary_min=7000,
            salary_max=8500,
            salary_currency="USD",
            salary_period="monthly",
            company_size_max_hint=150,
        ),
    ),
    example(
        "gold-041",
        source="getonbrd",
        title=TITLE_BACKEND_ENGINEER,
        company="Hybrid Trap SA",
        location=LOC_BUENOS_AIRES,
        remote_policy="hybrid",
        description=(
            "Backend Engineer. This is not a fully remote role. Hybrid schedule in "
            "Buenos Aires with three office days. Intermediate English (B1). Python required."
        ),
        expected=card(
            TITLE_BACKEND_ENGINEER,
            work_mode="hybrid",
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
        ),
        human_verdict="fail",
        failure_category="wrong_work_mode",
        calibration_card=card(
            TITLE_BACKEND_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
        ),
    ),
    example(
        "gold-042",
        source="email_zonajobs",
        title=TITLE_OFFICE_COORDINATOR,
        company="CABA Desk",
        location=LOC_BUENOS_AIRES,
        remote_policy="onsite",
        description=(
            "Office Coordinator. On-site role in Buenos Aires. Coordinate calendars "
            "and greet visitors. Language requirements are omitted."
        ),
        expected=card(
            TITLE_OFFICE_COORDINATOR,
            work_mode="onsite",
        ),
        human_verdict="fail",
        failure_category="hallucinated_field",
        calibration_card=card(
            TITLE_OFFICE_COORDINATOR,
            work_mode="onsite",
            seniority="mid",
            salary_min=2000,
            salary_max=2500,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-043",
        source="greenhouse",
        title=TITLE_SUPPORT_ENGINEER,
        company="Plus English Ltd",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Support Engineer. Fully remote LATAM. English is a plus. Python required. "
            "No CEFR level is stated."
        ),
        expected=card(
            TITLE_SUPPORT_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            tech_stack_required=["Python"],
        ),
        human_verdict="fail",
        failure_category="hallucinated_field",
        calibration_card=card(
            TITLE_SUPPORT_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python"],
        ),
    ),
    example(
        "gold-044",
        source="lever",
        title=TITLE_PYTHON_ENGINEER,
        company="Salary Field Co",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 3600-4100 per month",
        description=(
            "Python Engineer. Fully remote LATAM. Intermediate English (B1). "
            "Python required. Compensation is listed in the salary field only."
        ),
        expected=card(
            TITLE_PYTHON_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
            salary_min=3600,
            salary_max=4100,
            salary_currency="USD",
            salary_period="monthly",
        ),
        human_verdict="fail",
        failure_category="wrong_salary",
        calibration_card=card(
            TITLE_PYTHON_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
            salary_min=9000,
            salary_max=11000,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-045",
        source="ashby",
        title=TITLE_DATA_ENGINEER,
        company="Inline Pay",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Data Engineer. Fully remote LATAM. Intermediate English. Python and SQL "
            "required. Salary USD 2800-3400 per month is stated only in this description."
        ),
        expected=card(
            TITLE_DATA_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "SQL"],
            salary_min=2800,
            salary_max=3400,
            salary_currency="USD",
            salary_period="monthly",
        ),
        human_verdict="fail",
        failure_category="wrong_salary",
        calibration_card=card(
            TITLE_DATA_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "SQL"],
        ),
    ),
    example(
        "gold-046",
        source="getonbrd",
        title=TITLE_SENIOR_DATA_ENGINEER,
        company="Title Seniority",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "We are hiring for the title above. Fully remote LATAM. Intermediate English. "
            "Python and Spark required. Salary not published."
        ),
        expected=card(
            TITLE_SENIOR_DATA_ENGINEER,
            seniority="senior",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Spark"],
        ),
        human_verdict="fail",
        failure_category="wrong_seniority",
        calibration_card=card(
            TITLE_SENIOR_DATA_ENGINEER,
            seniority="junior",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Spark"],
        ),
    ),
    example(
        "gold-047",
        source="greenhouse",
        title=TITLE_PLATFORM_ENGINEER,
        company="Location Mode",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Platform Engineer. Intermediate English (B1). Kubernetes required. "
            "Work mode is stated only in the location field."
        ),
        expected=card(
            TITLE_PLATFORM_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Kubernetes"],
        ),
        human_verdict="fail",
        failure_category="wrong_work_mode",
        calibration_card=card(
            TITLE_PLATFORM_ENGINEER,
            work_mode="onsite",
            english_level="intermediate_b1",
            tech_stack_required=["Kubernetes"],
        ),
    ),
    example(
        "gold-048",
        source="getonbrd",
        title=TITLE_DESARROLLADOR_BACKEND,
        company="HTML Nested",
        location="Remoto, LATAM",
        remote_policy="remote",
        salary_raw="USD 2700-3300 per month",
        description=(
            "<article><div><p>Desarrollador Backend. 100% remoto LATAM.</p>"
            "<p>Inglés intermedio (B1).</p><p>Python y FastAPI requeridos.</p>"
            "<p>Docker es un plus. 3+ años de experiencia.</p></div></article>"
        ),
        expected=card(
            TITLE_DESARROLLADOR_BACKEND,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "FastAPI"],
            tech_stack_nice_to_have=["Docker"],
            years_experience_min=3,
            salary_min=2700,
            salary_max=3300,
            salary_currency="USD",
            salary_period="monthly",
        ),
        human_verdict="fail",
        failure_category="stack_recall_drop",
        calibration_card=card(
            TITLE_DESARROLLADOR_BACKEND,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
            years_experience_min=3,
            salary_min=2700,
            salary_max=3300,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-049",
        source="email_unknown",
        title="Coordinator",
        company="Sparse Posting",
        location=LOC_BUENOS_AIRES,
        remote_policy="unknown",
        description="Coordinator. Help the operations team with daily tasks.",
        expected=card("Coordinator"),
        human_verdict="fail",
        failure_category="hallucinated_field",
        calibration_card=card(
            "Coordinator",
            seniority="mid",
            work_mode="remote",
            english_level="intermediate_b1",
            salary_min=3000,
            salary_max=4000,
            salary_currency="USD",
            salary_period="monthly",
            company_size_max_hint=50,
        ),
    ),
    example(
        "gold-050",
        source="lever",
        title=TITLE_SOLUTIONS_ENGINEER,
        company="C1 Trap",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Solutions Engineer. Fully remote LATAM. Advanced English (C1) is mandatory. "
            "This is not a B2 role. Python required."
        ),
        expected=card(
            TITLE_SOLUTIONS_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python"],
        ),
        human_verdict="fail",
        failure_category="missed_english_level",
        calibration_card=card(
            TITLE_SOLUTIONS_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="upper_intermediate_b2",
            tech_stack_required=["Python"],
        ),
    ),
    example(
        "gold-051",
        source="ashby",
        title=TITLE_IMPLEMENTATION_ENGINEER,
        company="B1 vs B2",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Implementation Engineer. Fully remote LATAM. Intermediate English (B1) is "
            "enough. Upper-intermediate English is not required. Python required."
        ),
        expected=card(
            TITLE_IMPLEMENTATION_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
        ),
        human_verdict="fail",
        failure_category="wrong_english_level",
        calibration_card=card(
            TITLE_IMPLEMENTATION_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="upper_intermediate_b2",
            tech_stack_required=["Python"],
        ),
    ),
    example(
        "gold-052",
        source="getonbrd",
        title=TITLE_DESARROLLADOR_SENIOR,
        company="Nivel Ingles",
        location=LOC_REMOTO_ARGENTINA,
        remote_policy="remote",
        description=(
            "Desarrollador Senior. 100% remoto Argentina. Inglés avanzado (C1) excluyente. "
            "No alcanza con inglés intermedio. Python requerido."
        ),
        expected=card(
            TITLE_DESARROLLADOR_SENIOR,
            seniority="senior",
            work_mode="remote",
            remote_regions=["Argentina"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python"],
        ),
        human_verdict="fail",
        failure_category="missed_english_level",
        calibration_card=card(
            TITLE_DESARROLLADOR_SENIOR,
            seniority="senior",
            work_mode="remote",
            remote_regions=["Argentina"],
            tech_stack_required=["Python"],
        ),
    ),
    example(
        "gold-053",
        source="greenhouse",
        title=TITLE_BACKEND_ENGINEER,
        company="Residency AR",
        location=LOC_REMOTE_ARGENTINA,
        remote_policy="remote",
        description=(
            "Backend Engineer. Fully remote. Candidates must reside in Argentina. "
            "Intermediate English (B1). Python and Postgres required."
        ),
        expected=card(
            TITLE_BACKEND_ENGINEER,
            work_mode="remote",
            remote_regions=["Argentina"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Postgres"],
        ),
        human_verdict="fail",
        failure_category="hallucinated_field",
        calibration_card=card(
            TITLE_BACKEND_ENGINEER,
            work_mode="remote",
            remote_regions=["Argentina"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Postgres"],
            company_size_max_hint=25,
        ),
    ),
    example(
        "gold-054",
        source="lever",
        title=TITLE_QA_AUTOMATION,
        company="Size Range Co",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "QA Automation Engineer. Fully remote LATAM. Intermediate English. "
            "Python required. Company size 50-80 employees."
        ),
        expected=card(
            TITLE_QA_AUTOMATION,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
            company_size_max_hint=80,
        ),
        human_verdict="fail",
        failure_category="hallucinated_field",
        calibration_card=card(
            TITLE_QA_AUTOMATION,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
            company_size_max_hint=20,
            salary_min=3500,
            salary_max=3500,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-055",
        source="ashby",
        title=TITLE_TECHNICAL_WRITER,
        company="Placeholder Watch",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Technical Writer. Fully remote LATAM. Intermediate English (B1). "
            "Salary: N/A. Seniority: Not specified. Python is a plus."
        ),
        expected=card(
            TITLE_TECHNICAL_WRITER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_nice_to_have=["Python"],
        ),
        human_verdict="fail",
        failure_category="hallucinated_field",
        calibration_card=card(
            TITLE_TECHNICAL_WRITER,
            seniority="mid",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_nice_to_have=["Python"],
            salary_min=2500,
            salary_max=3000,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-056",
        source="greenhouse",
        title=TITLE_FASTAPI_ENGINEER,
        company="Plus Docker",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        salary_raw="USD 3900-4600 per month",
        description=(
            "FastAPI Engineer. Fully remote LATAM. Intermediate English. "
            "Python and FastAPI required. Docker is a plus."
        ),
        expected=card(
            TITLE_FASTAPI_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "FastAPI"],
            tech_stack_nice_to_have=["Docker"],
            salary_min=3900,
            salary_max=4600,
            salary_currency="USD",
            salary_period="monthly",
        ),
        human_verdict="fail",
        failure_category="stack_recall_drop",
        calibration_card=card(
            TITLE_FASTAPI_ENGINEER,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python"],
            salary_min=3900,
            salary_max=4600,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
    example(
        "gold-057",
        source="lever",
        title=TITLE_LEAD_PLATFORM,
        company="Lead vs Senior",
        location=LOC_REMOTE_LATAM,
        remote_policy="remote",
        description=(
            "Lead Platform Engineer. Fully remote LATAM. Intermediate English (B1). "
            "Kubernetes required. This is a lead role, not a senior IC title."
        ),
        expected=card(
            TITLE_LEAD_PLATFORM,
            seniority="lead",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Kubernetes"],
        ),
        human_verdict="fail",
        failure_category="wrong_seniority",
        calibration_card=card(
            TITLE_LEAD_PLATFORM,
            seniority="senior",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Kubernetes"],
        ),
    ),
    example(
        "gold-058",
        source="ashby",
        title=TITLE_PRINCIPAL_ENGINEER,
        company="Principal Track",
        location=LOC_REMOTE_WORLDWIDE,
        remote_policy="remote",
        salary_raw="USD 150000-180000 per year",
        description=(
            "Principal Engineer. Fully remote worldwide. Fluent English required. "
            "Python and Go required. 10+ years of experience."
        ),
        expected=card(
            TITLE_PRINCIPAL_ENGINEER,
            seniority="principal",
            work_mode="remote",
            remote_regions=["Worldwide"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python", "Go"],
            years_experience_min=10,
            salary_min=150000,
            salary_max=180000,
            salary_currency="USD",
            salary_period="annual",
        ),
        human_verdict="fail",
        failure_category="wrong_seniority",
        calibration_card=card(
            TITLE_PRINCIPAL_ENGINEER,
            seniority="staff",
            work_mode="remote",
            remote_regions=["Worldwide"],
            english_level="advanced_c1_plus",
            tech_stack_required=["Python", "Go"],
            years_experience_min=10,
            salary_min=150000,
            salary_max=180000,
            salary_currency="USD",
            salary_period="annual",
        ),
    ),
    example(
        "gold-059",
        source="email_linkedin",
        title=TITLE_RESEARCH_ENGINEER,
        company="Mode Unknown",
        location=None,
        remote_policy="unknown",
        description=(
            "Research Engineer. Python and PyTorch required. Intermediate English (B1). "
            "Workplace mode is not stated."
        ),
        expected=card(
            TITLE_RESEARCH_ENGINEER,
            english_level="intermediate_b1",
            tech_stack_required=["Python", "PyTorch"],
        ),
        human_verdict="fail",
        failure_category="wrong_work_mode",
        calibration_card=card(
            TITLE_RESEARCH_ENGINEER,
            work_mode="remote",
            remote_regions=["Worldwide"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "PyTorch"],
        ),
    ),
    example(
        "gold-060",
        source="getonbrd",
        title=TITLE_DESARROLLADOR_PYTHON,
        company="Salario Ausente",
        location="Remoto, LATAM",
        remote_policy="remote",
        description=(
            "Desarrollador Python. 100% remoto LATAM. Inglés intermedio (B1). "
            "Python y Django requeridos. El aviso no publica salario ni seniority."
        ),
        expected=card(
            TITLE_DESARROLLADOR_PYTHON,
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Django"],
        ),
        human_verdict="fail",
        failure_category="hallucinated_field",
        calibration_card=card(
            TITLE_DESARROLLADOR_PYTHON,
            seniority="senior",
            work_mode="remote",
            remote_regions=["LATAM"],
            english_level="intermediate_b1",
            tech_stack_required=["Python", "Django"],
            salary_min=4000,
            salary_max=5500,
            salary_currency="USD",
            salary_period="monthly",
        ),
    ),
]


def build_record(spec: dict[str, Any]) -> dict[str, Any]:
    posting_payload = posting(
        example_id=spec["id"],
        source=spec["source"],
        title=spec["title"],
        company=spec["company"],
        description=spec["description"],
        location=spec["location"],
        salary_raw=spec["salary_raw"],
        remote_policy=spec["remote_policy"],
    )
    expected = spec["expected"]
    calibration = spec["calibration_card"] or expected
    return {
        "id": spec["id"],
        "posting": posting_payload,
        "expected_card": expected,
        "expected_hard_filter_pass": hard_filter_pass(posting_payload, expected),
        "human_judge_verdict": spec["human_verdict"],
        "failure_category": spec["failure_category"],
        "calibration_card": calibration,
        "tags": _tags_for(spec),
    }


def _tags_for(spec: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    blob = f"{spec['title']} {spec['description']} {spec['location'] or ''}".lower()
    if any(token in blob for token in ("remoto", "inglés", "desarrollador", "años")):
        tags.append("spanish_latam")
    else:
        tags.append("english_posting")
    if spec["salary_raw"] is None and "usd" not in spec["description"].lower():
        tags.append("missing_salary")
    if "<" in spec["description"]:
        tags.append("html_heavy")
    if spec["expected"]["english_level"] in {"upper_intermediate_b2", "advanced_c1_plus"}:
        tags.append("english_b2_or_c1")
    if spec["expected"]["work_mode"] in {"hybrid", "onsite"}:
        tags.append("hybrid_or_onsite_trap")
    if spec["human_verdict"] == "fail":
        tags.append("calibration_fail")
    else:
        tags.append("calibration_pass")
    return tags


def main() -> None:
    if len(EXAMPLES) != 60:
        raise SystemExit(f"expected 60 examples, found {len(EXAMPLES)}")
    ids = [item["id"] for item in EXAMPLES]
    if len(set(ids)) != 60:
        raise SystemExit("example ids must be unique")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    records = [build_record(spec) for spec in EXAMPLES]
    with OUTPUT.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    passes = sum(1 for record in records if record["human_judge_verdict"] == "pass")
    fails = 60 - passes
    print(f"wrote {len(records)} examples to {OUTPUT} ({passes} pass / {fails} fail)")


if __name__ == "__main__":
    main()
