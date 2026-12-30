"""Cross-source semantic duplicate detection with provenance preserved."""

from __future__ import annotations

from job_engine.search.dedup import detect_duplicate_groups
from job_engine.search.embeddings import DeterministicSemanticEmbedder
from job_engine.search.tokenize import job_document_text
from tests.helpers import make_job


async def test_semantic_dedup_groups_cross_source_reposts() -> None:
    greenhouse = make_job(
        source="greenhouse",
        external_id="gh-1",
        company_name="Rio Pay",
        title="Senior Backend Engineer NestJS",
        description_raw="NestJS Node.js TypeScript backend. Remote LATAM. Intermediate English.",
        canonical_url="https://boards.greenhouse.io/riopay/jobs/1",
    )
    board = make_job(
        source="getonbrd",
        external_id="gob-1",
        company_name="Rio Pay",
        title="Desarrollador Backend NestJS Senior",
        description_raw="Backend NestJS Node.js TypeScript. 100% remoto LATAM. Inglés intermedio.",
        canonical_url="https://www.getonbrd.com/jobs/rio-pay-backend",
    )
    email = make_job(
        source="email_linkedin",
        external_id="li-1",
        company_name="Rio Pay",
        title="Senior Backend Engineer NestJS Node.js",
        description_raw=(
            "Rio Pay is hiring a NestJS Node.js TypeScript backend engineer. Remote LATAM."
        ),
        canonical_url="https://www.linkedin.com/jobs/view/1",
    )
    other = make_job(
        source="lever",
        external_id="lv-9",
        company_name="Vista UI",
        title="React frontend designer",
        description_raw="Design React screens. Remote LATAM.",
        canonical_url="https://jobs.lever.co/vista/9",
    )
    jobs = [greenhouse, board, email, other]
    embedder = DeterministicSemanticEmbedder()
    documents = [
        job_document_text(
            title=job.title,
            company_name=job.company_name,
            description_raw=job.description_raw,
            location=job.location,
        )
        for job in jobs
    ]
    vectors = await embedder.embed(documents)
    embeddings = {
        f"{job.source}:{job.external_id}": vector for job, vector in zip(jobs, vectors, strict=True)
    }
    groups = detect_duplicate_groups(jobs, embeddings, threshold=0.80)
    assert len(groups) == 1
    group = groups[0]
    sources = {member.source for member in group.members}
    urls = {member.canonical_url for member in group.members}
    assert sources == {"greenhouse", "getonbrd", "email_linkedin"}
    assert len(urls) == 3
    assert all(member.canonical_url for member in group.members)
