"""Build the Module 4 labeled retrieval benchmark JSONL file."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from job_engine.domain.hashing import compute_content_hash
from job_engine.domain.models import EnglishRequirement, JobPosting, RemotePolicy

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "evals" / "retrieval_benchmark.jsonl"
INGESTED_AT = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
POSTED_AT = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
QUERY = "NestJS Node.js TypeScript backend engineer fintech remote LATAM intermediate English"

ROWS: list[dict[str, object]] = [
    {
        "id": "ret-001",
        "source": "greenhouse",
        "company": "Rio Pay",
        "title": "Senior Backend Engineer NestJS Node.js TypeScript",
        "description": (
            "Senior backend engineer. NestJS, Node.js and TypeScript required. "
            "Fintech payments platform. Fully remote LATAM. Intermediate English."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 3,
        "notes": "Exact stack match for the candidate profile.",
        "tags": ["exact_stack", "english"],
    },
    {
        "id": "ret-002",
        "source": "getonbrd",
        "company": "Pampa Ledger",
        "title": "Desarrollador Backend Node.js NestJS",
        "description": (
            "Buscamos desarrollador backend con Node.js, NestJS y TypeScript. "
            "Fintech de pagos. 100% remoto desde Argentina. Inglés intermedio."
        ),
        "location": "Remoto, Argentina",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 3,
        "notes": "Spanish posting with the same backend stack.",
        "tags": ["spanish", "exact_stack"],
    },
    {
        "id": "ret-003",
        "source": "email_bumeran",
        "company": "Andes Clearing",
        "title": "Ingeniero de APIs REST y microservicios",
        "description": (
            "Ingeniero de APIs REST y microservicios para pagos digitales. "
            "Trabajo 100% remoto desde LATAM. Inglés intermedio."
        ),
        "location": "Remoto, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 3,
        "notes": "Semantic Spanish match with no NestJS/Node/TypeScript tokens.",
        "tags": ["semantic", "spanish", "bilingual"],
    },
    {
        "id": "ret-004",
        "source": "lever",
        "company": "Southbank Payments",
        "title": "Engineer for payment APIs and microservices",
        "description": (
            "Build payment APIs and microservices for a LATAM fintech. "
            "Fully remote. Intermediate English. Own HTTP contracts."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 3,
        "notes": "Semantic English match that omits the profile stack keywords.",
        "tags": ["semantic", "english"],
    },
    {
        "id": "ret-005",
        "source": "ashby",
        "company": "Delta Wallet",
        "title": "Python Django PostgreSQL backend engineer",
        "description": (
            "Backend engineer using Python, Django and PostgreSQL. "
            "Fintech ledger. Fully remote LATAM. Intermediate English."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 3,
        "notes": "Python/Django profile skill match without Node keywords.",
        "tags": ["python_stack", "semantic"],
    },
    {
        "id": "ret-006",
        "source": "getonbrd",
        "company": "Cuyo APIs",
        "title": "Desarrollador de servicios y APIs",
        "description": (
            "Desarrollador de servicios HTTP, APIs REST y microservicios. "
            "Producto de pagos. Remoto Argentina. Inglés intermedio."
        ),
        "location": "Remoto, Argentina",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 2,
        "notes": "Spanish API/microservices role without Node tokens.",
        "tags": ["semantic", "spanish"],
    },
    {
        "id": "ret-007",
        "source": "greenhouse",
        "company": "Nimbus Cash",
        "title": "Backend engineer Python FastAPI Redis",
        "description": (
            "Backend engineer. Python, FastAPI, Redis and AWS. Fully remote LATAM. "
            "Intermediate English. Internal services for a payments company."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 2,
        "notes": "Adjacent backend stack from the candidate profile.",
        "tags": ["python_stack"],
    },
    {
        "id": "ret-008",
        "source": "lever",
        "company": "Montevideo Soft",
        "title": "Fullstack Node.js React engineer",
        "description": (
            "Fullstack engineer. Node.js and React. Remote LATAM. "
            "Intermediate English. Mix of UI and APIs."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 2,
        "notes": "Partial fit: Node.js present, but role is fullstack.",
        "tags": ["partial"],
    },
    {
        "id": "ret-009",
        "source": "ashby",
        "company": "Patagonia Cloud",
        "title": "Backend engineer MongoDB AWS",
        "description": (
            "Backend engineer working with MongoDB, Redis and AWS. "
            "Remote LATAM. Intermediate English."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 2,
        "notes": "Backend role covering remaining profile infrastructure skills.",
        "tags": ["backend"],
    },
    {
        "id": "ret-010",
        "source": "email_zonajobs",
        "company": "Sur QA",
        "title": "QA analyst TypeScript backend remote LATAM",
        "description": (
            "QA analyst for a TypeScript backend engineer team. Remote LATAM. "
            "Intermediate English. Write test cases, not production services."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 1,
        "notes": "Keyword trap: repeats query tokens but the role is QA.",
        "tags": ["keyword_trap"],
    },
    {
        "id": "ret-011",
        "source": "greenhouse",
        "company": "Docufin",
        "title": "Technical writer TypeScript backend engineer",
        "description": (
            "Technical writer documenting TypeScript backend engineer guides. "
            "Remote LATAM. Intermediate English. Fintech SDK docs."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Keyword trap with nearly every query token and no engineering fit.",
        "tags": ["keyword_trap"],
    },
    {
        "id": "ret-012",
        "source": "lever",
        "company": "Pixel Ledger",
        "title": "Frontend TypeScript engineer fintech",
        "description": (
            "Frontend engineer. TypeScript and React required. Fintech dashboard. "
            "Remote LATAM. Intermediate English. UI work only."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Keyword trap: TypeScript frontend role.",
        "tags": ["keyword_trap", "frontend"],
    },
    {
        "id": "ret-013",
        "source": "ashby",
        "company": "Vista UI",
        "title": "React TypeScript frontend engineer remote LATAM",
        "description": (
            "Frontend engineer building React and TypeScript screens. "
            "Remote LATAM. Intermediate English. Design system work."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Frontend distractor with TypeScript overlap.",
        "tags": ["frontend"],
    },
    {
        "id": "ret-014",
        "source": "getonbrd",
        "company": "Andes Data",
        "title": "Data scientist Python remote LATAM",
        "description": (
            "Data scientist. Python notebooks and dashboards. Remote LATAM. "
            "Intermediate English. No backend services."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Python overlap without backend fit.",
        "tags": ["data"],
    },
    {
        "id": "ret-015",
        "source": "email_linkedin",
        "company": "Mobile Sur",
        "title": "iOS engineer remote LATAM",
        "description": "iOS engineer. Swift. Remote LATAM. Intermediate English.",
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Unrelated mobile role.",
        "tags": ["mobile"],
    },
    {
        "id": "ret-016",
        "source": "greenhouse",
        "company": "Office First",
        "title": "NestJS Node.js TypeScript backend engineer onsite",
        "description": (
            "NestJS Node.js TypeScript backend engineer. Onsite Buenos Aires. "
            "Intermediate English. Fintech."
        ),
        "location": "Buenos Aires, Argentina",
        "remote": RemotePolicy.ONSITE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Exact stack but onsite, so not a fit.",
        "tags": ["onsite", "exact_stack"],
    },
    {
        "id": "ret-017",
        "source": "lever",
        "company": "Global Fluent",
        "title": "NestJS backend engineer C1 English",
        "description": (
            "NestJS Node.js TypeScript backend engineer. Remote LATAM. "
            "Advanced English C1 required. Fintech."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.ADVANCED,
        "relevance": 0,
        "notes": "Exact stack but advanced English is a gap.",
        "tags": ["english_gap", "exact_stack"],
    },
    {
        "id": "ret-018",
        "source": "ashby",
        "company": "Sales Hub",
        "title": "Account executive fintech remote LATAM",
        "description": (
            "Account executive selling fintech APIs. Remote LATAM. "
            "Intermediate English. Not an engineering role."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Non-engineering distractor.",
        "tags": ["non_engineering"],
    },
    {
        "id": "ret-019",
        "source": "getonbrd",
        "company": "K8s Only",
        "title": "Platform engineer Kubernetes",
        "description": (
            "Platform engineer running Kubernetes clusters. Remote LATAM. Intermediate English."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 1,
        "notes": "Infrastructure-adjacent, weak profile fit.",
        "tags": ["platform"],
    },
    {
        "id": "ret-020",
        "source": "email_bumeran",
        "company": "Redactores SA",
        "title": "Redactor de contenidos TypeScript backend",
        "description": (
            "Redactor de contenidos para documentar un backend TypeScript. "
            "Remoto LATAM. Inglés intermedio. Fintech. Sin desarrollo de APIs."
        ),
        "location": "Remoto, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Spanish keyword trap repeating TypeScript and backend.",
        "tags": ["keyword_trap", "spanish"],
    },
    {
        "id": "ret-021",
        "source": "greenhouse",
        "company": "Advocate Labs",
        "title": "Developer advocate Node.js TypeScript",
        "description": (
            "Developer advocate for Node.js and TypeScript audiences. "
            "Remote LATAM. Intermediate English. Talks and sample apps."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 1,
        "notes": "Shares stack tokens but is not a backend engineering role.",
        "tags": ["keyword_trap"],
    },
    {
        "id": "ret-022",
        "source": "lever",
        "company": "Support Pay",
        "title": "Support engineer TypeScript backend remote",
        "description": (
            "Support engineer answering TypeScript backend tickets. Remote LATAM. "
            "Intermediate English. Fintech customers."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Support role with heavy query-token overlap.",
        "tags": ["keyword_trap"],
    },
    {
        "id": "ret-023",
        "source": "ashby",
        "company": "Recursa",
        "title": "Technical recruiter backend engineer",
        "description": (
            "Technical recruiter hiring backend engineer TypeScript Node.js talent. "
            "Remote LATAM. Intermediate English. Fintech clients."
        ),
        "location": "Remote, LATAM",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 0,
        "notes": "Recruiting distractor with stack keywords.",
        "tags": ["keyword_trap"],
    },
    {
        "id": "ret-024",
        "source": "getonbrd",
        "company": "Java Andes",
        "title": "Desarrollador Java Spring backend",
        "description": (
            "Desarrollador Java Spring backend. Remoto Argentina. "
            "Inglés intermedio. Stack Java y Spring."
        ),
        "location": "Remoto, Argentina",
        "remote": RemotePolicy.REMOTE,
        "english": EnglishRequirement.INTERMEDIATE,
        "relevance": 1,
        "notes": "Backend role outside the candidate stack.",
        "tags": ["other_backend"],
    },
]


def _posting(row: dict[str, object]) -> JobPosting:
    job_id = str(row["id"])
    source = str(row["source"])
    company = str(row["company"])
    title = str(row["title"])
    description = str(row["description"])
    location = str(row["location"])
    canonical_url = f"https://example.com/jobs/{job_id}"
    content_hash = compute_content_hash(
        source=source,
        external_id=job_id,
        canonical_url=canonical_url,
        company_name=company,
        title=title,
        description_raw=description,
        location=location,
        salary_raw=None,
        posted_at=POSTED_AT,
    )
    remote = row["remote"]
    english = row["english"]
    if not isinstance(remote, RemotePolicy) or not isinstance(english, EnglishRequirement):
        raise TypeError("benchmark rows must use RemotePolicy and EnglishRequirement enums")
    return JobPosting(
        source=source,
        external_id=job_id,
        canonical_url=canonical_url,
        company_name=company,
        title=title,
        description_raw=description,
        location=location,
        remote_policy=remote,
        english_requirement=english,
        company_size_max=70,
        salary_raw=None,
        posted_at=POSTED_AT,
        ingested_at=INGESTED_AT,
        content_hash=content_hash,
        raw_metadata={},
    )


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"type": "query", "query": QUERY}, ensure_ascii=True)]
    for row in ROWS:
        posting = _posting(row)
        payload = {
            "id": posting.external_id,
            "posting": posting.model_dump(mode="json"),
            "relevance": row["relevance"],
            "notes": row["notes"],
            "tags": row["tags"],
        }
        lines.append(json.dumps(payload, ensure_ascii=True))
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(ROWS)} judgments to {OUTPUT}")


if __name__ == "__main__":
    main()
