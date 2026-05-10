"""Short-term working memory implementation."""

from __future__ import annotations

from datetime import timedelta
from typing import Optional, Sequence

from ..base import BaseMemory, MemoryConfig, MemoryItem, utcnow


class WorkingMemory(BaseMemory):
    """In-memory short-lived working memory."""

    def __init__(self, config: MemoryConfig) -> None:
        super().__init__(config=config, memory_type="working")
        self._items: dict[str, MemoryItem] = {}

    def save(self, item: MemoryItem) -> MemoryItem:
        if item.expires_at is None:
            item.expires_at = utcnow() + timedelta(
                seconds=max(self.config.working_ttl_seconds, 0)
            )
        item.touch()
        self._items[item.id] = item
        self._purge_expired()
        return item

    def recall(self, query: str, top_k: Optional[int] = None) -> list[MemoryItem]:
        self._purge_expired()
        query_terms = {term for term in query.lower().split() if term}
        scored: list[MemoryItem] = []

        for item in self._items.values():
            haystack = f"{item.summary} {item.content}".lower()
            overlap = sum(1 for term in query_terms if term in haystack)
            if overlap == 0 and query_terms:
                continue
            item.score = float(overlap or 1)
            scored.append(item)

        scored.sort(key=lambda item: (item.score or 0.0, item.updated_at), reverse=True)
        return scored[: top_k or self.config.top_k]

    def recent(self, limit: Optional[int] = None) -> list[MemoryItem]:
        self._purge_expired()
        items = sorted(self._items.values(), key=lambda item: item.updated_at, reverse=True)
        return items[: limit or self.config.top_k]

    def forget(self, memory_id: str) -> bool:
        return self._items.pop(memory_id, None) is not None

    def format_for_prompt(self, items: Sequence[MemoryItem]) -> str:
        if not items:
            return ""
        lines = ["[Working Memory]"]
        for item in items:
            summary = item.summary or item.content
            lines.append(f"- {summary}")
        return "\n".join(lines)

    def _purge_expired(self) -> None:
        now = utcnow()
        expired = [memory_id for memory_id, item in self._items.items() if item.is_expired(now)]
        for memory_id in expired:
            self._items.pop(memory_id, None)
