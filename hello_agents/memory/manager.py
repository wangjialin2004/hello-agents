"""Coordinator for all memory subsystems."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from typing import Any, Iterable, Optional, Sequence

from ..context import ContextBuilder, ContextRequest
from ..core.config import Config
from ..core.exceptions import ConfigurationError
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
from .base import MemoryConfig, MemoryItem, MemoryType, utcnow
from .embedding import EmbeddingClient
from .types import EpisodicMemory, PerceptualMemory, SemanticMemory, WorkingMemory
from ..storage.document_store import DocumentStore
from ..storage.milvus_store import MilvusStore
from ..storage.neo4j_store import Neo4jStore


class MemoryManager:
    """Central memory coordinator for recall and writeback."""

    def __init__(
        self,
        config: Config | MemoryConfig,
        *,
        llm: Optional[HelloAgentsLLM] = None,
        embedder: Optional[EmbeddingClient] = None,
        document_store: Optional[DocumentStore] = None,
        milvus_store: Optional[MilvusStore] = None,
        qdrant_store: Optional[MilvusStore] = None,
        graph_store: Optional[Neo4jStore] = None,
        working_memory: Optional[WorkingMemory] = None,
        episodic_memory: Optional[EpisodicMemory] = None,
        semantic_memory: Optional[SemanticMemory] = None,
        perceptual_memory: Optional[PerceptualMemory] = None,
        context_builder: Optional[ContextBuilder] = None,
    ) -> None:
        self.runtime_config = config
        self.config = (
            config.to_memory_config() if isinstance(config, Config) else config
        )
        self.llm = llm

        if not self.config.enabled:
            raise ConfigurationError("Memory system is disabled in configuration.")

        self.working_memory = working_memory or WorkingMemory(self.config)

        needs_vector_stack = any(
            memory is None
            for memory in (episodic_memory, semantic_memory, perceptual_memory)
        )

        self.document_store = document_store
        self.embedder = embedder
        self.milvus_store = milvus_store or qdrant_store
        self.graph_store = graph_store

        if needs_vector_stack:
            self.document_store = self.document_store or DocumentStore(
                self.config.document_db_path
            )
            self.embedder = self.embedder or EmbeddingClient(self.config)
            self.milvus_store = self.milvus_store or MilvusStore(self.config)

        if semantic_memory is None:
            self.graph_store = self.graph_store or Neo4jStore(self.config)

        self.episodic_memory = episodic_memory or EpisodicMemory(
            self.config,
            self.embedder,  # type: ignore[arg-type]
            self.document_store,  # type: ignore[arg-type]
            self.milvus_store,  # type: ignore[arg-type]
        )
        self.semantic_memory = semantic_memory or SemanticMemory(
            self.config,
            self.embedder,  # type: ignore[arg-type]
            self.document_store,  # type: ignore[arg-type]
            self.milvus_store,  # type: ignore[arg-type]
            self.graph_store,  # type: ignore[arg-type]
        )
        self.perceptual_memory = perceptual_memory or PerceptualMemory(
            self.config,
            self.embedder,  # type: ignore[arg-type]
            self.document_store,  # type: ignore[arg-type]
            self.milvus_store,  # type: ignore[arg-type]
        )

        self._memory_map = {
            "working": self.working_memory,
            "episodic": self.episodic_memory,
            "semantic": self.semantic_memory,
            "perceptual": self.perceptual_memory,
        }
        self.context_builder = context_builder or ContextBuilder(self.config)

    def consolidate_working_to_episodic(
        self,
        *,
        limit: Optional[int] = None,
        delete_source: bool = False,
    ) -> Optional[MemoryItem]:
        """Compress recent working memories into a single episodic memory."""
        working_items = self.working_memory.recent(limit=limit or self.config.top_k)
        if len(working_items) < 2:
            return None

        summary = self._summarize_working_memories(working_items)
        content = "\n\n".join(
            f"[{index}] {item.summary or item.content}"
            for index, item in enumerate(working_items, start=1)
        )
        episodic_item = MemoryItem(
            memory_type="episodic",
            content=content,
            summary=summary,
            source="manager.consolidate",
            importance=max((item.importance for item in working_items), default=0.5),
            metadata={
                "kind": "working_consolidation",
                "source_ids": [item.id for item in working_items],
                "source_count": len(working_items),
            },
            tags=["consolidated", "working_to_episodic"],
        )
        saved_item = self.episodic_memory.save(episodic_item)

        if delete_source:
            for item in working_items:
                self.working_memory.forget(item.id)

        return saved_item

    def prune_memories(
        self,
        *,
        types: Optional[Sequence[MemoryType]] = None,
        max_per_type: Optional[int] = None,
        min_importance: float = 0.0,
        remove_duplicates: bool = True,
    ) -> dict[str, Any]:
        """Apply basic retention policies across memory types."""
        selected_types = list(types or self._memory_map.keys())
        report: dict[str, Any] = {
            "deleted_count": 0,
            "expired_count": 0,
            "duplicate_count": 0,
            "trimmed_count": 0,
            "by_type": {},
        }

        working_stats = self._prune_working_memory(
            max_items=max_per_type,
            min_importance=min_importance,
        )
        if "working" in selected_types:
            report["by_type"]["working"] = working_stats
            for key in ("deleted_count", "expired_count", "duplicate_count", "trimmed_count"):
                report[key] += int(working_stats.get(key, 0))

        persisted_types = [memory_type for memory_type in selected_types if memory_type != "working"]
        for memory_type in persisted_types:
            type_stats = self._prune_persisted_type(
                memory_type,
                max_items=max_per_type,
                min_importance=min_importance,
                remove_duplicates=remove_duplicates,
            )
            report["by_type"][memory_type] = type_stats
            for key in ("deleted_count", "expired_count", "duplicate_count", "trimmed_count"):
                report[key] += int(type_stats.get(key, 0))

        return report

    def get_memory_stats(self) -> dict[str, Any]:
        """Return a compact cross-type view of memory inventory."""
        now = utcnow()
        stats: dict[str, Any] = {
            "total_count": 0,
            "count_by_type": {},
            "expired_count": 0,
            "expired_by_type": {},
            "recent_by_type": {},
        }

        working_items = self.working_memory.recent(limit=max(self.config.top_k * 10, 10))
        working_expired = self._count_expired(working_items, now)
        stats["count_by_type"]["working"] = len(working_items)
        stats["expired_by_type"]["working"] = working_expired
        stats["recent_by_type"]["working"] = [
            item.summary or item.content for item in working_items[: self.config.top_k]
        ]
        stats["total_count"] += len(working_items)
        stats["expired_count"] += working_expired

        if self.document_store is not None:
            for memory_type in ("episodic", "semantic", "perceptual"):
                items = self.document_store.get_all_items(memory_type)
                expired_count = self._count_expired(items, now)
                stats["count_by_type"][memory_type] = len(items)
                stats["expired_by_type"][memory_type] = expired_count
                stats["recent_by_type"][memory_type] = [
                    item.summary or item.content for item in items[: self.config.top_k]
                ]
                stats["total_count"] += len(items)
                stats["expired_count"] += expired_count

        return stats

    def recall(
        self,
        query: str,
        types: Optional[Sequence[MemoryType]] = None,
        top_k: Optional[int] = None,
    ) -> list[MemoryItem]:
        """Recall memories across one or more memory types."""
        selected_types = list(types or self._memory_map.keys())
        limit = top_k or self.config.top_k
        recalled: list[MemoryItem] = []

        for memory_type in selected_types:
            memory = self._memory_map[memory_type]
            recalled.extend(memory.recall(query, top_k=limit))

        recalled.sort(key=lambda item: (item.score or 0.0, item.updated_at), reverse=True)
        return recalled[:limit]

    def recent(
        self,
        types: Optional[Sequence[MemoryType]] = None,
        limit: Optional[int] = None,
    ) -> list[MemoryItem]:
        """Return recent memories across one or more memory types."""
        selected_types = list(types or self._memory_map.keys())
        collected: list[MemoryItem] = []
        for memory_type in selected_types:
            collected.extend(self._memory_map[memory_type].recent(limit=limit))
        collected.sort(key=lambda item: item.updated_at, reverse=True)
        return collected[: limit or self.config.top_k]

    def save(self, item_or_payload: MemoryItem | dict[str, Any]) -> MemoryItem:
        """Persist a memory item or raw payload."""
        item = (
            item_or_payload
            if isinstance(item_or_payload, MemoryItem)
            else MemoryItem.from_payload(
                {"memory_type": "semantic", **item_or_payload}
            )
        )
        memory = self._memory_map[item.memory_type]
        return memory.save(item)

    def forget(self, memory_id: str) -> bool:
        """Delete a memory item from all memory types."""
        deleted = False
        for memory in self._memory_map.values():
            deleted = memory.forget(memory_id) or deleted
        return deleted

    def build_prompt_context(
        self,
        query: str,
        types: Optional[Sequence[MemoryType]] = None,
        top_k: Optional[int] = None,
        *,
        agent_name: Optional[str] = None,
        agent_kind: Optional[str] = None,
        system_prompt: Optional[str] = None,
        current_step: Optional[str] = None,
        history: Optional[Sequence[Message]] = None,
        tool_descriptions: Optional[Sequence[str]] = None,
        external_evidence: Optional[Sequence[Any]] = None,
    ) -> str:
        """Format recalled memories for prompt injection."""
        if not self.config.context_enabled:
            return self._build_legacy_prompt_context(query, types=types, top_k=top_k)

        gathered = self.gather_context_artifacts(query, top_k=top_k, types=types)
        request = ContextRequest(
            query=query,
            agent_name=agent_name,
            agent_kind=agent_kind,
            system_prompt=system_prompt,
            current_step=current_step,
            history=list(history or []),
            working_memories=gathered.get("working", []),
            episodic_memories=gathered.get("episodic", []),
            semantic_memories=gathered.get("semantic", []),
            perceptual_memories=gathered.get("perceptual", []),
            external_evidence=list(external_evidence or []),
            tool_descriptions=list(tool_descriptions or []),
        )
        return self.context_builder.build(request).rendered

    def gather_context_artifacts(
        self,
        query: str,
        top_k: Optional[int] = None,
        types: Optional[Sequence[MemoryType]] = None,
    ) -> dict[str, list[MemoryItem]]:
        """Return memory candidates grouped for structured context building."""
        limit = top_k or self.config.top_k
        selected_types = set(types or self._memory_map.keys())
        return {
            "working": self.working_memory.recent(limit=limit) if "working" in selected_types else [],
            "episodic": self.episodic_memory.recall(query, top_k=limit) if "episodic" in selected_types else [],
            "semantic": self.semantic_memory.recall(query, top_k=limit) if "semantic" in selected_types else [],
            "perceptual": self.perceptual_memory.recall(query, top_k=limit) if "perceptual" in selected_types else [],
        }

    def _build_legacy_prompt_context(
        self,
        query: str,
        *,
        types: Optional[Sequence[MemoryType]] = None,
        top_k: Optional[int] = None,
    ) -> str:
        """Fallback formatter for legacy prompt construction."""
        selected_types = list(types or self._memory_map.keys())
        sections: list[str] = []
        for memory_type in selected_types:
            memory = self._memory_map[memory_type]
            items = memory.recall(query, top_k=top_k or self.config.top_k)
            formatted = memory.format_for_prompt(items)
            if formatted:
                sections.append(formatted)
        return "\n\n".join(section for section in sections if section)

    def remember_turn(
        self,
        user_text: str,
        assistant_text: str,
        history: Optional[Iterable[Message]] = None,
    ) -> dict[str, list[MemoryItem]]:
        """Extract structured memories from a completed turn and persist them."""
        working_item = MemoryItem(
            memory_type="working",
            content=f"User: {user_text}\nAssistant: {assistant_text}",
            summary=user_text[:200],
            source="conversation",
            metadata={"kind": "turn"},
        )
        self.working_memory.save(working_item)

        if self.llm is None:
            raise ConfigurationError("Memory extraction requires an LLM instance.")

        parsed = self._extract_memories(user_text, assistant_text, history or [])
        created: dict[str, list[MemoryItem]] = {
            "working": [working_item],
            "episodic": [],
            "semantic": [],
            "perceptual": [],
        }

        for semantic_payload in parsed.get("semantic_facts", []):
            item = self.save(self._payload_to_item("semantic", semantic_payload))
            created["semantic"].append(item)

        for episodic_payload in parsed.get("episodic_events", []):
            item = self.save(self._payload_to_item("episodic", episodic_payload))
            created["episodic"].append(item)

        for perceptual_payload in parsed.get("perceptual_references", []):
            item = self.save(self._payload_to_item("perceptual", perceptual_payload))
            created["perceptual"].append(item)

        return created

    def _payload_to_item(
        self,
        memory_type: MemoryType,
        payload: dict[str, Any],
    ) -> MemoryItem:
        normalized = {
            "memory_type": memory_type,
            "content": str(payload.get("content", "")).strip(),
            "summary": str(payload.get("summary", "")).strip(),
            "tags": payload.get("tags") or [],
            "metadata": payload.get("metadata") or {},
            "importance": float(payload.get("importance", 0.5)),
            "source": str(payload.get("source", "conversation")),
        }
        return MemoryItem.from_payload(normalized)

    def _summarize_working_memories(self, items: Sequence[MemoryItem]) -> str:
        if self.llm is None:
            head = items[0].summary or items[0].content
            return f"Consolidated {len(items)} working memories: {head[:120]}"

        prompt = (
            "Summarize the following short-term memories as one durable episodic memory.\n"
            "Return plain text only, under 160 characters, focused on what happened and why it matters.\n\n"
            + "\n".join(
                f"- {item.summary or item.content}"
                for item in items
            )
        )
        response = self.llm.invoke([{"role": "user", "content": prompt}]) or ""
        cleaned = response.strip()
        if cleaned:
            return cleaned[:160]
        head = items[0].summary or items[0].content
        return f"Consolidated {len(items)} working memories: {head[:120]}"

    def _prune_working_memory(
        self,
        *,
        max_items: Optional[int],
        min_importance: float,
    ) -> dict[str, int]:
        items = list(self.working_memory.recent(limit=max(self.config.top_k * 20, 50)))
        item_map = getattr(self.working_memory, "_items", {})
        expired_ids = [item.id for item in items if item.is_expired()]
        for memory_id in expired_ids:
            self.working_memory.forget(memory_id)

        survivors = [
            item for item in self.working_memory.recent(limit=max(self.config.top_k * 20, 50))
            if item.importance >= min_importance
        ]
        trimmed_ids: list[str] = []
        if max_items is not None and len(survivors) > max_items:
            extras = sorted(
                survivors,
                key=lambda item: (item.importance, item.updated_at),
            )[: len(survivors) - max_items]
            trimmed_ids = [item.id for item in extras]
            for memory_id in trimmed_ids:
                self.working_memory.forget(memory_id)

        deleted_total = len(expired_ids) + len(trimmed_ids)
        if not item_map and deleted_total == 0:
            return {"deleted_count": 0, "expired_count": 0, "duplicate_count": 0, "trimmed_count": 0}
        return {
            "deleted_count": deleted_total,
            "expired_count": len(expired_ids),
            "duplicate_count": 0,
            "trimmed_count": len(trimmed_ids),
        }

    def _prune_persisted_type(
        self,
        memory_type: MemoryType,
        *,
        max_items: Optional[int],
        min_importance: float,
        remove_duplicates: bool,
    ) -> dict[str, int]:
        if self.document_store is None:
            return {"deleted_count": 0, "expired_count": 0, "duplicate_count": 0, "trimmed_count": 0}

        items = self.document_store.get_all_items(memory_type)
        deleted_ids: set[str] = set()
        expired_ids = {
            item.id
            for item in items
            if item.is_expired()
        }
        deleted_ids.update(expired_ids)

        if remove_duplicates:
            seen: dict[tuple[str, str], MemoryItem] = {}
            for item in items:
                if item.id in deleted_ids:
                    continue
                key = (
                    (item.summary or "").strip().lower(),
                    item.content.strip().lower(),
                )
                previous = seen.get(key)
                if previous is None or item.updated_at > previous.updated_at:
                    if previous is not None:
                        deleted_ids.add(previous.id)
                    seen[key] = item
                else:
                    deleted_ids.add(item.id)

        survivors = [
            item
            for item in items
            if item.id not in deleted_ids and item.importance >= min_importance
        ]
        trimmed_ids: set[str] = set()
        if max_items is not None and len(survivors) > max_items:
            extras = sorted(
                survivors,
                key=lambda item: (item.importance, item.updated_at),
            )[: len(survivors) - max_items]
            trimmed_ids = {item.id for item in extras}
            deleted_ids.update(trimmed_ids)

        for memory_id in deleted_ids:
            self._memory_map[memory_type].forget(memory_id)

        duplicate_count = len(
            {
                memory_id for memory_id in deleted_ids
                if memory_id not in expired_ids and memory_id not in trimmed_ids
            }
        )
        return {
            "deleted_count": len(deleted_ids),
            "expired_count": len(expired_ids),
            "duplicate_count": duplicate_count,
            "trimmed_count": len(trimmed_ids),
        }

    def _count_expired(self, items: Sequence[MemoryItem], now: datetime) -> int:
        return sum(1 for item in items if item.is_expired(now))

    def _extract_memories(
        self,
        user_text: str,
        assistant_text: str,
        history: Iterable[Message],
    ) -> dict[str, Any]:
        history_lines = [f"{message.role}: {message.content}" for message in history]
        prompt = (
            "Extract structured memories from the conversation.\n"
            "Return JSON only with keys semantic_facts, episodic_events, perceptual_references.\n"
            "Each entry should contain content, summary, tags, metadata, importance, source.\n"
            "For semantic_facts metadata may include entities and relations.\n"
            "For perceptual_references metadata may include modality, caption, source_ref.\n"
            "Only include durable or useful memories.\n\n"
            f"History:\n{chr(10).join(history_lines[-8:])}\n\n"
            f"User: {user_text}\n"
            f"Assistant: {assistant_text}"
        )
        response = self.llm.invoke([{"role": "user", "content": prompt}]) or "{}"
        return self._parse_json_response(response)

    def _parse_json_response(self, response: str) -> dict[str, Any]:
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            cleaned = cleaned.rsplit("```", 1)[0]
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return {
                "semantic_facts": [],
                "episodic_events": [],
                "perceptual_references": [],
            }

        return {
            "semantic_facts": list(parsed.get("semantic_facts") or []),
            "episodic_events": list(parsed.get("episodic_events") or []),
            "perceptual_references": list(parsed.get("perceptual_references") or []),
        }
