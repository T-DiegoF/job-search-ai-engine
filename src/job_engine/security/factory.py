"""Build in-memory or Postgres security audit stores."""

from __future__ import annotations

import asyncpg

from job_engine.security.audit import SecurityAuditRepository
from job_engine.security.audit_memory import InMemorySecurityAuditRepository
from job_engine.security.audit_postgres import PostgresSecurityAuditRepository
from job_engine.security.policy import SecurityPolicyEngine


def build_audit_repository(pool: asyncpg.Pool | None = None) -> SecurityAuditRepository:
    """Return a Postgres audit store when a pool is available, else memory."""
    if pool is None:
        return InMemorySecurityAuditRepository()
    return PostgresSecurityAuditRepository(pool)


def build_policy_engine(pool: asyncpg.Pool | None = None) -> SecurityPolicyEngine:
    """Create a policy engine bound to the selected audit store."""
    return SecurityPolicyEngine(build_audit_repository(pool))
