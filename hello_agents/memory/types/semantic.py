"""Semantic memory implementation."""

from __future__ import annotations

from typing import Optional, Sequence

from ..base import BaseMemory, MemoryConfig, MemoryItem
from ..embedding import EmbeddingClient
from ...storage.document_store import DocumentStore
from ...storage.milvus_store import MilvusStore
from ...storage.neo4j_store import Neo4jStore


class SemanticMemory(BaseMemory):
    """Persist long-lived facts, preferences, and concepts."""

    def __init__(
        self,
        config: MemoryConfig,
        embedder: EmbeddingClient,
        document_store: DocumentStore,
        milvus_store: MilvusStore,
        graph_store: Neo4jStore,
    ) -> None:
        super().__init__(config=config, memory_type="semantic")
        self.embedder = embedder
        self.document_store = document_store
        self.milvus_store = milvus_store
        self.graph_store = graph_store

    def save(self, item: MemoryItem) -> MemoryItem:
        item.touch()
        self.document_store.save_item(item)
        vector = self.embedder.embed_query(item.summary or item.content)
        self.milvus_store.upsert(self.memory_type, item, vector)
        self.graph_store.save_memory(
            item,
            entities=item.metadata.get("entities"),
            relations=item.metadata.get("relations"),
        )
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
            entities = item.metadata.get("entities") or []
            if entities:
                first_entity = str(entities[0].get("name", "")).strip()
                if first_entity:
                    item.metadata["entity_relations"] = self.graph_store.get_entity_relationships(
                        first_entity,
                        limit=3,
                    )
            memories.append(item)

        memories.sort(key=lambda item: (item.score or 0.0, item.updated_at), reverse=True)
        return memories[:limit]

    def recent(self, limit: Optional[int] = None) -> list[MemoryItem]:
        return self.document_store.get_recent_items(self.memory_type, limit or self.config.top_k)

    def forget(self, memory_id: str) -> bool:
        deleted_doc = self.document_store.delete_item(memory_id)
        deleted_vector = self.milvus_store.delete(self.memory_type, memory_id)
        deleted_graph = self.graph_store.delete_memory(memory_id)
        return deleted_doc or deleted_vector or deleted_graph

    def format_for_prompt(self, items: Sequence[MemoryItem]) -> str:
        if not items:
            return ""
        lines = ["[Semantic Memory]"]
        for item in items:
            text = item.summary or item.content
            lines.append(f"- {text}")
            relations = item.metadata.get("entity_relations") or []
            for relation in relations[:2]:
                lines.append(
                    f"  relation: {relation['source']} -{relation['relation']}-> {relation['target']}"
                )
        return "\n".join(lines)
