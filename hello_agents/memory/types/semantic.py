"""Semantic memory implementation."""

from __future__ import annotations

from typing import Optional, Sequence

from ..base import BaseMemory, MemoryConfig, MemoryItem
from ..embedding import EmbeddingClient
from ..utils import rank_by_overlap
from ...storage.document_store import DocumentStore
from ...storage.milvus_store import MilvusStore
from ...storage.neo4j_store import Neo4jStore


class SemanticMemory(BaseMemory):
    """Persist long-lived facts, preferences, and concepts."""

    USER_PROFILE_KINDS = {
        "user_profile",
        "user_preference",
        "user_constraint",
        "user_goal",
    }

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
        existing = self._find_merge_candidate(item)
        if existing is not None:
            merged = self._merge_item(existing, item)
            self.document_store.save_item(merged)
            self._persist_optional_indexes(merged)
            return merged

        item.touch()
        item.metadata = dict(item.metadata or {})
        item.metadata.setdefault("status", "active")
        self.document_store.save_item(item)
        self._persist_optional_indexes(item)
        return item

    def recall(self, query: str, top_k: Optional[int] = None) -> list[MemoryItem]:
        limit = top_k or self.config.top_k
        memories: list[MemoryItem] = []
        if getattr(self.embedder, "available", False) or self.embedder.refresh_availability():
            vector = self.embedder.embed_query(query)
            if vector and (self.milvus_store.available or self.milvus_store.refresh_availability()):
                results = self.milvus_store.search(self.memory_type, vector, limit)
                items = self.document_store.get_items(result["id"] for result in results)
                by_id = {item.id: item for item in items}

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
        if not memories:
            memories = rank_by_overlap(query, self.document_store.get_all_items(self.memory_type))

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

    def _find_merge_candidate(self, item: MemoryItem) -> Optional[MemoryItem]:
        exact = self._find_exact_match(item)
        if exact is not None:
            return exact

        subject_kind_candidates = [
            candidate
            for candidate in self.document_store.get_all_items(self.memory_type)
            if self._compatible_subject_and_kind(candidate, item)
        ]
        if len(subject_kind_candidates) == 1:
            return subject_kind_candidates[0]

        if self._embedder_ready():
            vector = self.embedder.embed_query(item.summary or item.content)
            if vector and self._milvus_ready():
                results = self.milvus_store.search(self.memory_type, vector, 3)
                for result in results:
                    if float(result.get("score") or 0.0) < 0.92:
                        continue
                    candidate = self.document_store.get_item(str(result.get("id") or ""))
                    if candidate and self._compatible_subject_and_kind(candidate, item):
                        return candidate
        return None

    def _find_exact_match(self, item: MemoryItem) -> Optional[MemoryItem]:
        subject = str(item.metadata.get("subject", "")).strip().lower()
        kind = str(item.metadata.get("kind", "")).strip().lower()
        normalized_summary = self._normalize_text(item.summary)
        normalized_content = self._normalize_text(item.content)

        for candidate in self.document_store.get_all_items(self.memory_type):
            if candidate.memory_type != item.memory_type:
                continue
            candidate_subject = str(candidate.metadata.get("subject", "")).strip().lower()
            candidate_kind = str(candidate.metadata.get("kind", "")).strip().lower()
            if subject and candidate_subject and subject != candidate_subject:
                continue
            if kind and candidate_kind and kind != candidate_kind:
                continue

            if normalized_summary and normalized_summary == self._normalize_text(candidate.summary):
                return candidate
            if normalized_content and normalized_content == self._normalize_text(candidate.content):
                return candidate
        return None

    def _merge_item(self, existing: MemoryItem, incoming: MemoryItem) -> MemoryItem:
        if self._is_user_memory_conflict(existing, incoming):
            existing.metadata = dict(existing.metadata or {})
            existing.metadata["status"] = "superseded"
            existing.metadata["superseded_by"] = incoming.id
            existing.touch()
            self.document_store.save_item(existing)
            self._persist_optional_indexes(existing)

            incoming.metadata = dict(incoming.metadata or {})
            incoming.metadata["supersedes"] = existing.id
            incoming.metadata.setdefault("status", "active")
            incoming.touch()
            return incoming

        existing.metadata = self._merge_metadata(existing.metadata, incoming.metadata)
        existing.metadata.setdefault("status", "active")
        existing.tags = self._merge_tags(existing.tags, incoming.tags)
        existing.summary = incoming.summary or existing.summary
        existing.content = incoming.content or existing.content
        existing.source = incoming.source or existing.source
        existing.importance = max(existing.importance, incoming.importance)
        existing.touch()
        return existing

    def _merge_metadata(
        self,
        existing: dict[str, object],
        incoming: dict[str, object],
    ) -> dict[str, object]:
        merged = dict(existing or {})
        for key, value in dict(incoming or {}).items():
            if key in {"entities", "relations"} and isinstance(value, list):
                prior = merged.get(key)
                merged[key] = self._merge_list_values(prior if isinstance(prior, list) else [], value)
                continue
            if value not in (None, "", []):
                merged[key] = value
        return merged

    def _merge_tags(self, existing: Sequence[str], incoming: Sequence[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for tag in [*existing, *incoming]:
            normalized = str(tag).strip()
            if not normalized:
                continue
            lowered = normalized.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            merged.append(normalized)
        return merged

    def _merge_list_values(
        self,
        existing: Sequence[object],
        incoming: Sequence[object],
    ) -> list[object]:
        merged: list[object] = []
        seen: set[str] = set()
        for value in [*existing, *incoming]:
            marker = str(value)
            if marker in seen:
                continue
            seen.add(marker)
            merged.append(value)
        return merged

    def _normalize_text(self, value: str) -> str:
        return " ".join((value or "").strip().lower().split())

    def _compatible_subject_and_kind(self, existing: MemoryItem, incoming: MemoryItem) -> bool:
        existing_subject = str(existing.metadata.get("subject", "")).strip().lower()
        incoming_subject = str(incoming.metadata.get("subject", "")).strip().lower()
        if existing_subject and incoming_subject and existing_subject != incoming_subject:
            return False

        existing_kind = str(existing.metadata.get("kind", "")).strip().lower()
        incoming_kind = str(incoming.metadata.get("kind", "")).strip().lower()
        if existing_kind and incoming_kind and existing_kind != incoming_kind:
            return False
        return True

    def _is_user_memory_conflict(self, existing: MemoryItem, incoming: MemoryItem) -> bool:
        if not self._compatible_subject_and_kind(existing, incoming):
            return False
        kind = str(existing.metadata.get("kind", "") or incoming.metadata.get("kind", "")).strip()
        if kind not in self.USER_PROFILE_KINDS:
            return False
        return self._normalize_text(existing.content) != self._normalize_text(incoming.content)

    def _persist_optional_indexes(self, item: MemoryItem) -> None:
        if self._embedder_ready():
            vector = self.embedder.embed_query(item.summary or item.content)
            if vector and self._milvus_ready():
                self.milvus_store.upsert(self.memory_type, item, vector)
        if self._graph_ready():
            self.graph_store.save_memory(
                item,
                entities=item.metadata.get("entities"),
                relations=item.metadata.get("relations"),
            )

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

    def _graph_ready(self) -> bool:
        if getattr(self.graph_store, "available", False):
            return True
        refresh = getattr(self.graph_store, "refresh_availability", None)
        return bool(refresh()) if callable(refresh) else False
