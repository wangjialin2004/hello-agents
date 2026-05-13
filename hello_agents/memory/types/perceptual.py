"""Perceptual memory implementation."""

from __future__ import annotations

from typing import Optional, Sequence

from ..base import BaseMemory, MemoryConfig, MemoryItem
from ..embedding import EmbeddingClient
from ..utils import rank_by_overlap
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
        if self._embedder_ready():
            vector = self.embedder.embed_query(self._embedding_text(item))
            if vector and self._milvus_ready():
                self.milvus_store.upsert(self.memory_type, item, vector)
        return item

    def recall(self, query: str, top_k: Optional[int] = None) -> list[MemoryItem]:
        limit = top_k or self.config.top_k
        memories: list[MemoryItem] = []
        if self._embedder_ready():
            vector = self.embedder.embed_query(query)
            if vector and self._milvus_ready():
                results = self.milvus_store.search(self.memory_type, vector, limit)
                items = self.document_store.get_items(result["id"] for result in results)
                by_id = {item.id: item for item in items}

                for result in results:
                    item = by_id.get(str(result.get("id")))
                    if not item:
                        continue
                    item.score = float(result.get("score") or 0.0)
                    memories.append(item)
        if not memories:
            memories = rank_by_overlap(query, self.document_store.get_all_items(self.memory_type))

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
