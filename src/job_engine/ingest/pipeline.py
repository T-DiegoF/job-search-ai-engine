"""Idempotent multi-source ingestion pipeline."""

from __future__ import annotations

from collections.abc import Sequence

from job_engine.db.repository import JobRepository
from job_engine.domain.models import ConnectorError, IngestReport, JobPosting
from job_engine.ingest.protocol import ConnectorFetchError, JobConnector
from job_engine.logging import get_logger

logger = get_logger(__name__)


def dedupe_batch(jobs: Sequence[JobPosting]) -> tuple[list[JobPosting], int]:
    """Drop duplicate (source, external_id) pairs inside a single fetch batch."""
    unique: dict[tuple[str, str], JobPosting] = {}
    duplicates = 0
    for job in jobs:
        key = job.dedupe_key
        if key in unique:
            duplicates += 1
            continue
        unique[key] = job
    return list(unique.values()), duplicates


class IngestPipeline:
    """Fetch from connectors, normalize, and upsert idempotently."""

    def __init__(self, connectors: Sequence[JobConnector], repository: JobRepository) -> None:
        self.connectors = list(connectors)
        self.repository = repository

    async def run(self) -> IngestReport:
        report = IngestReport()
        collected: list[JobPosting] = []
        for connector in self.connectors:
            try:
                jobs = await connector.fetch()
            except ConnectorFetchError as exc:
                report.errors.append(ConnectorError(source=exc.source, message=exc.message))
                logger.warning("connector_failed", source=exc.source, error=exc.message)
                continue
            except Exception as exc:
                report.errors.append(
                    ConnectorError(source=connector.source, message=str(exc)),
                )
                logger.exception("connector_crashed", source=connector.source)
                continue
            report.sources[connector.source] = report.sources.get(connector.source, 0) + len(jobs)
            collected.extend(jobs)

        report.fetched = len(collected)
        unique_jobs, duplicates = dedupe_batch(collected)
        report.duplicates_in_batch = duplicates
        upsert = await self.repository.upsert_many(unique_jobs)
        report.inserted = upsert.inserted
        report.updated = upsert.updated
        report.skipped = upsert.skipped
        logger.info(
            "ingest_completed",
            fetched=report.fetched,
            inserted=report.inserted,
            updated=report.updated,
            skipped=report.skipped,
            duplicates_in_batch=report.duplicates_in_batch,
            errors=len(report.errors),
        )
        return report
