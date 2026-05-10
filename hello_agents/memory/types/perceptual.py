"""Perceptual memory implementation."""

from __future__ import annotations

from typing import Optional, Sequence

from ..base import BaseMemory, MemoryConfig, MemoryItem
from ..embedding import EmbeddingClient
from ...storage.document_store import DocumentStore
from ...storage.milvus_store import MilvusStore


class PerceptualMemory(BaseMemory):
    """Persist multimodal references using text descriptions in v1."""

    def __init__(
        self,
        config: MemoryConfig,
        embedder: EmbeddingClient,
        document_store: DocumentStore,
        milvus_store: MilvusStore,
    ) -> None:
        super().__init__(config=config, memory_type="perceptual")
        self.embedder = embedder
        self.document_store = document_store
        self.milvus_store = milvus_store

    def save(self, item: MemoryItem) -> MemoryItem:
        item.touch()
        self.document_store.save_item(item)
        vector = self.embedder.embed_query(self._embedding_text(item))
        self.milvus_store.upsert(self.memory_type, item, vector)
        return item

    def recall(self, query: str, top_k: Optional[int] = None) -> list[MemoryItem]:
        limit = top_k or self.config.top_k
        vector = self.embedder.embed_query(query)
        results = self.milvus_store.search(self.memory_type, vector, limit)
        items = self.document_store.get_items(result["id"] for result in results)
        by_id = {item.id: item for item in items}

        memories: list[MemoryItem] = []
        for result in results:
            item = by_id.get(str(result.get("id")))
            if not item:
                continue
            item.score = float(result.get("score") or 0.0)
            memories.append(item)

        memories.sort(key=lambda item: (item.score or 0.0, item.updated_at), reverse=True)
        return memories[:limit]

    def recent(self, limit: Optional[int] = None) -> list[MemoryItem]:
        return self.document_store.get_recent_items(self.memory_type, limit or self.config.top_k)

    def forget(self, memory_id: str) -> bool:
        deleted_doc = self.document_store.delete_item(memory_id)
        deleted_vector = self.milvus_store.delete(self.memory_type, memory_id)
        return deleted_doc or deleted_vector

    def format_for_prompt(self, items: Sequence[MemoryItem]) -> str:
        if not items:
            return ""
        lines = ["[Perceptual Memory]"]
        for item in items:
            modality = item.metadata.get("modality", "text")
            caption = item.metadata.get("caption") or item.summary or item.content
            source_ref = item.metadata.get("source_ref")
            line = f"- ({modality}) {caption}"
            if source_ref:
                line += f" [source: {source_ref}]"
            lines.append(line)
        return "\n".join(lines)

    def _embedding_text(self, item: MemoryItem) -> str:
        return " ".join(
            [
                str(item.metadata.get("modality", "text")),
                str(item.metadata.get("caption", "")),
                item.summary,
                item.content,
            ]
        ).strip()
