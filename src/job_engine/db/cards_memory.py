"""In-memory job-card repository for tests and fixture runs."""

from __future__ import annotations

from job_engine.domain.job_card import JobCard


class InMemoryJobCardRepository:
    """Process-local card store keyed by posting id and prompt version."""

    def __init__(self) -> None:
        self._cards: dict[tuple[str, str], JobCard] = {}

    async def upsert(self, card: JobCard) -> JobCard:
        self._cards[(card.job_posting_id, card.prompt_version)] = card
        return card

    async def get(
        self,
        job_posting_id: str,
        *,
        prompt_version: str | None = None,
    ) -> JobCard | None:
        if prompt_version is not None:
            return self._cards.get((job_posting_id, prompt_version))
        matches = [
            card for (posting_id, _), card in self._cards.items() if posting_id == job_posting_id
        ]
        if not matches:
            return None
        return max(matches, key=lambda card: card.extracted_at)

    async def list_for_posting(self, job_posting_id: str) -> list[JobCard]:
        cards = [
            card for (posting_id, _), card in self._cards.items() if posting_id == job_posting_id
        ]
        cards.sort(key=lambda card: card.extracted_at, reverse=True)
        return cards

    async def list_all(self) -> list[JobCard]:
        """Return every stored card. Used by CLI dry-run snapshots."""
        return list(self._cards.values())
