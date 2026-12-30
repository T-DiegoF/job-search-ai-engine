"""Module 5 RAG and context engineering for the candidate experience KB."""

from job_engine.rag.kb import load_experience_kb
from job_engine.rag.pipeline import RagPipeline, should_use_rag

__all__ = ["RagPipeline", "load_experience_kb", "should_use_rag"]
