"""Multi-source job ingestion."""

from job_engine.ingest.pipeline import IngestPipeline
from job_engine.ingest.protocol import JobConnector

__all__ = ["IngestPipeline", "JobConnector"]
