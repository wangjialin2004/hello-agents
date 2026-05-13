"""Event-style episodic memory implementation."""

from __future__ import annotations

from datetime import datetime
from typing import Optional, Sequence

from ..base import BaseMemory, MemoryConfig, MemoryItem, utcnow
from ..embedding import EmbeddingClient
from ..utils import rank_by_overlap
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
        if self._embedder_ready():
            vector = self.embedder.embed_query(item.summary or item.content)
            if vector and self._milvus_ready():
                self.milvus_store.upsert(self.memory_type, item, vector)
        return item

    def recall(self, query: str, top_k: Optional[int] = None) -> list[MemoryItem]:
        limit = top_k or self.config.top_k
        now = utcnow()
        use_vector = False
        results: list[dict[str, object]] = []
        if self._embedder_ready():
            vector = self.embedder.embed_query(query)
            if vector and self._milvus_ready():
                results = self.milvus_store.search(self.memory_type, vector, limit)
                use_vector = True

        scored: list[MemoryItem] = []
        if use_vector:
            items = self.document_store.get_items(result["id"] for result in results)
            by_id = {item.id: item for item in items}
            for result in results:
                item = by_id.get(str(result.get("id")))
                if not item:
                    continue
                score = float(result.get("score") or 0.0)
                recency = self._recency_bonus(item.updated_at, now)
                item.score = score + recency
                scored.append(item)
        else:
            for item in rank_by_overlap(query, self.document_store.get_all_items(self.memory_type)):
                item.score = (item.score or 0.0) + self._recency_bonus(item.updated_at, now)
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
        age_hours = max((now - updated_at).total_seconds(), 0.0) / 3600.0
        half_life = max(float(self.config.episodic_recency_half_life_hours), 1.0)
        return max(0.1, 0.5 ** (age_hours / half_life))

    def _embedder_ready(self) -> bool:
        if getattr(self.embedder, "available", False):
            return True
        refresh = getattr(self.embedder, "refresh_availability", None)
        return bool(refresh()) if callable(refresh) else False

    def _milvus_ready(self) -> bool:
        if getattr(self.milvus_store, "available", False):
            return True
        refresh = getattr(self.milvus_store, "refresh_availability", None)
        return bool(refresh()) if callable(refresh) else False
