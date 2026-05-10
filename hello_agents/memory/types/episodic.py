"""Event-style episodic memory implementation."""

from __future__ import annotations

from datetime import datetime
from typing import Optional, Sequence

from ..base import BaseMemory, MemoryConfig, MemoryItem, utcnow
from ..embedding import EmbeddingClient
from ...storage.document_store import DocumentStore
from ...storage.milvus_store import MilvusStore


class EpisodicMemory(BaseMemory):
    """Persist task outcomes and notable interaction episodes."""

    def __init__(
        self,
        config: MemoryConfig,
        embedder: EmbeddingClient,
        document_store: DocumentStore,
        milvus_store: MilvusStore,
    ) -> None:
        super().__init__(config=config, memory_type="episodic")
        self.embedder = embedder
        self.document_store = document_store
        self.milvus_store = milvus_store

    def save(self, item: MemoryItem) -> MemoryItem:
        item.touch()
        self.document_store.save_item(item)
        vector = self.embedder.embed_query(item.summary or item.content)
        self.milvus_store.upsert(self.memory_type, item, vector)
        return item

    def recall(self, query: str, top_k: Optional[int] = None) -> list[MemoryItem]:
        limit = top_k or self.config.top_k
        vector = self.embedder.embed_query(query)
        results = self.milvus_store.search(self.memory_type, vector, limit)
        items = self.document_store.get_items(result["id"] for result in results)
        by_id = {item.id: item for item in items}

        scored: list[MemoryItem] = []
        now = utcnow()
        for result in results:
            item = by_id.get(str(result.get("id")))
            if not item:
                continue
            score = float(result.get("score") or 0.0)
            recency = self._recency_bonus(item.updated_at, now)
            item.score = score + recency
            scored.append(item)

        scored.sort(key=lambda item: (item.score or 0.0, item.updated_at), reverse=True)
        return scored[:limit]

    def recent(self, limit: Optional[int] = None) -> list[MemoryItem]:
        return self.document_store.get_recent_items(self.memory_type, limit or self.config.top_k)

    def forget(self, memory_id: str) -> bool:
        deleted_doc = self.document_store.delete_item(memory_id)
        deleted_vector = self.milvus_store.delete(self.memory_type, memory_id)
        return deleted_doc or deleted_vector

    def format_for_prompt(self, items: Sequence[MemoryItem]) -> str:
        if not items:
            return ""
        lines = ["[Episodic Memory]"]
        for item in items:
            text = item.summary or item.content
            lines.append(f"- {text}")
        return "\n".join(lines)

    def _recency_bonus(self, updated_at: datetime, now: datetime) -> float:
        age_seconds = max((now - updated_at).total_seconds(), 0)
        return max(0.0, 1.0 - age_seconds / 86400.0)
