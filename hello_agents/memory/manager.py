"""Coordinator for all memory subsystems."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..context import ContextBuilder, ContextRequest
from ..core.config import Config
from ..core.exceptions import ConfigurationError
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
from .base import MemoryConfig, MemoryItem, MemoryType, utcnow
from .embedding import EmbeddingClient, NullEmbeddingClient
from .types import EpisodicMemory, PerceptualMemory, SemanticMemory, WorkingMemory
from .utils import tokenize_text
from ..storage.document_store import DocumentStore
from ..storage.milvus_store import MilvusStore
from ..storage.neo4j_store import Neo4jStore


class ExtractedMemoryPayload(BaseModel):
    """Validated shape for a single extracted memory payload."""

    model_config = ConfigDict(extra="ignore")

    content: str
    summary: str = ""
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    importance: float = 0.5
    source: str = "conversation"

    @field_validator("content", "summary", "source", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("content")
    @classmethod
    def _require_content(cls, value: str) -> str:
        if not value:
            raise ValueError("content must not be empty")
        return value

    @field_validator("tags", mode="before")
    @classmethod
    def _normalize_tags(cls, value: Any) -> list[str]:
        if value in (None, ""):
            return []
        if isinstance(value, (list, tuple, set)):
            return [str(tag).strip() for tag in value if str(tag).strip()]
        raise ValueError("tags must be a list-like value")

    @field_validator("metadata", mode="before")
    @classmethod
    def _normalize_metadata(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, dict):
            return dict(value)
        raise ValueError("metadata must be an object")

    @field_validator("importance", mode="before")
    @classmethod
    def _normalize_importance(cls, value: Any) -> float:
        try:
            importance = float(value if value is not None else 0.5)
        except (TypeError, ValueError) as exc:
            raise ValueError("importance must be numeric") from exc
        return max(0.0, min(1.0, importance))


class MemoryManager:
    """Central memory coordinator for recall and writeback."""

    USER_PROFILE_KINDS = {
        "user_profile",
        "user_preference",
        "user_constraint",
        "user_goal",
    }
    QUERY_INTENT_BUDGETS = {
        "profile_lookup": {
            "working": 1,
            "user_profile": 2,
            "episodic": 1,
            "semantic": 2,
            "perceptual": 0,
        },
        "task_continuation": {
            "working": 3,
            "user_profile": 1,
            "episodic": 2,
            "semantic": 1,
            "perceptual": 0,
        },
        "history_lookup": {
            "working": 2,
            "user_profile": 1,
            "episodic": 3,
            "semantic": 1,
            "perceptual": 0,
        },
        "perceptual_lookup": {
            "working": 1,
            "user_profile": 0,
            "episodic": 1,
            "semantic": 1,
            "perceptual": 3,
        },
        "general": {
            "working": 2,
            "user_profile": 2,
            "episodic": 2,
            "semantic": 2,
            "perceptual": 1,
        },
    }
    BUDGET_PRIORITY = ["working", "user_profile", "episodic", "semantic", "perceptual"]
    INTENT_DESCRIPTIONS = {
        "profile_lookup": "querying the user's identity, preferences, goals, language, and constraints",
        "task_continuation": "continuing the current task, the next step, resuming work, and picking up progress",
        "history_lookup": "reviewing what happened earlier, past conversation history, and previous events",
        "perceptual_lookup": "finding screenshots, images, visual observations, and picture descriptions",
    }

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
        self._intent_embedding_cache: dict[str, list[float]] = {}

        if needs_vector_stack:
            self.document_store = self.document_store or DocumentStore(
                self.config.document_db_path
            )
            if self.embedder is None:
                try:
                    self.embedder = EmbeddingClient(self.config)
                except ConfigurationError:
                    self.embedder = NullEmbeddingClient()
            self.milvus_store = self.milvus_store or MilvusStore(self.config)

        if semantic_memory is None:
            self.graph_store = self.graph_store or Neo4jStore(self.config)

        self.embedder = self.embedder or NullEmbeddingClient()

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
        selected = recalled[:limit]
        self._reinforce_memory_items(selected)
        return selected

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
        return self.build_prompt_context_package(
            query,
            types=types,
            top_k=top_k,
            agent_name=agent_name,
            agent_kind=agent_kind,
            system_prompt=system_prompt,
            current_step=current_step,
            history=history,
            tool_descriptions=tool_descriptions,
            external_evidence=external_evidence,
        )["rendered"]

    def build_prompt_context_package(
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
    ) -> dict[str, Any]:
        """Build prompt context along with compact trace metadata."""
        query_intent = self._classify_query_intent(query)
        if not self.config.context_enabled:
            return {
                "rendered": self._build_legacy_prompt_context(query, types=types, top_k=top_k),
                "memory_context_summary": [],
            }

        gathered = self.gather_context_artifacts(
            query,
            top_k=top_k,
            types=types,
            query_intent=query_intent,
        )
        request = ContextRequest(
            query=query,
            query_intent=query_intent,
            agent_name=agent_name,
            agent_kind=agent_kind,
            system_prompt=system_prompt,
            current_step=current_step,
            history=list(history or []),
            working_memories=gathered.get("working", []),
            user_profile_memories=gathered.get("user_profile", []),
            episodic_memories=gathered.get("episodic", []),
            semantic_memories=gathered.get("semantic", []),
            perceptual_memories=gathered.get("perceptual", []),
            external_evidence=list(external_evidence or []),
            tool_descriptions=list(tool_descriptions or []),
        )
        result = self.context_builder.build(request)
        self._reinforce_context_result(result)
        return {
            "rendered": result.rendered,
            "memory_context_summary": self._summarize_context_result(result),
        }

    def gather_context_artifacts(
        self,
        query: str,
        top_k: Optional[int] = None,
        types: Optional[Sequence[MemoryType]] = None,
        query_intent: Optional[str] = None,
    ) -> dict[str, list[MemoryItem]]:
        """Return memory candidates grouped for structured context building."""
        limit = top_k or self.config.top_k
        selected_types = set(types or self._memory_map.keys())
        intent = query_intent or self._classify_query_intent(query)
        budgets = self._resolve_query_budgets(intent, limit)
        base_weights = self.QUERY_INTENT_BUDGETS.get(intent, self.QUERY_INTENT_BUDGETS["general"])
        priority_order = sorted(
            [key for key in self.BUDGET_PRIORITY if key in budgets],
            key=lambda key: (-base_weights.get(key, 0), self.BUDGET_PRIORITY.index(key)),
        )

        full_working = self.working_memory.recent(limit=limit) if "working" in selected_types else []
        full_user_profile = (
            self._select_user_profile_memories(limit=limit)
            if "semantic" in selected_types
            else []
        )
        user_profile_ids = {item.id for item in full_user_profile}
        full_semantic = (
            [
                item for item in self.semantic_memory.recall(query, top_k=limit)
                if item.id not in user_profile_ids
            ]
            if "semantic" in selected_types
            else []
        )
        full_episodic = (
            self.episodic_memory.recall(query, top_k=limit)
            if "episodic" in selected_types
            else []
        )
        full_perceptual = (
            self.perceptual_memory.recall(query, top_k=limit)
            if "perceptual" in selected_types
            else []
        )

        grouped = {
            "working": full_working[: budgets["working"]],
            "user_profile": full_user_profile[: budgets["user_profile"]],
            "episodic": full_episodic[: budgets["episodic"]],
            "semantic": full_semantic[: budgets["semantic"]],
            "perceptual": full_perceptual[: budgets["perceptual"]],
        }
        pools = {
            "working": full_working,
            "user_profile": full_user_profile,
            "episodic": full_episodic,
            "semantic": full_semantic,
            "perceptual": full_perceptual,
        }
        cursors = {key: len(value) for key, value in grouped.items()}
        used_ids = {item.id for items in grouped.values() for item in items}
        total_selected = sum(len(items) for items in grouped.values())

        while total_selected < limit:
            added = False
            for key in priority_order:
                pool = pools.get(key, [])
                cursor = cursors.get(key, 0)
                while cursor < len(pool) and pool[cursor].id in used_ids:
                    cursor += 1
                if cursor >= len(pool):
                    cursors[key] = cursor
                    continue
                item = pool[cursor]
                grouped[key].append(item)
                used_ids.add(item.id)
                cursors[key] = cursor + 1
                total_selected += 1
                added = True
                if total_selected >= limit:
                    break
            if not added:
                break

        return grouped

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
            protected_ids = {
                item.id
                for item in survivors
                if self._is_high_stability_user_profile(item)
            }
            trimmable = [item for item in survivors if item.id not in protected_ids]
            overflow = len(survivors) - max_items
            extras = sorted(
                trimmable,
                key=lambda item: (
                    self._retention_score(item),
                    1 if str(item.metadata.get("status", "")).strip().lower() == "active" else 0,
                    item.updated_at,
                ),
            )[:overflow]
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

    def _classify_query_intent(self, query: str) -> str:
        tokens = self._tokenize(query)
        lowered = query.lower()

        if {"image", "screenshot", "screen", "vision", "observation", "photo"} & tokens:
            return "perceptual_lookup"
        if {"图片", "截图", "图像", "画面", "观察", "照片"} & tokens:
            return "perceptual_lookup"

        if {"before", "earlier", "previous", "happened", "history", "last"} & tokens:
            return "history_lookup"
        if {"之前", "刚才", "历史", "发生", "上次", "以前"} & tokens:
            return "history_lookup"

        if {"continue", "next", "step", "current", "resume"} & tokens:
            return "task_continuation"
        if {"继续", "下一步", "当前", "步骤", "接着", "恢复"} & tokens:
            return "task_continuation"

        profile_terms = {
            "preference",
            "prefer",
            "profile",
            "constraint",
            "goal",
            "name",
            "language",
            "user",
        }
        if profile_terms & tokens:
            return "profile_lookup"
        if {"偏好", "喜好", "约束", "目标", "名字", "名称", "用户"} & tokens:
            return "profile_lookup"

        if "what do i like" in lowered or "who am i" in lowered:
            return "profile_lookup"
        semantic_intent = self._semantic_query_intent(query)
        if semantic_intent:
            return semantic_intent
        return "general"

    def _resolve_query_budgets(self, query_intent: str, top_k: int) -> dict[str, int]:
        base = dict(
            self.QUERY_INTENT_BUDGETS.get(
                query_intent,
                self.QUERY_INTENT_BUDGETS["general"],
            )
        )
        limit = max(int(top_k), 0)
        positive_keys = [key for key in self.BUDGET_PRIORITY if base.get(key, 0) > 0]
        budgets = {key: 0 for key in base}
        if limit <= 0 or not positive_keys:
            return budgets
        if limit < len(positive_keys):
            ordered = sorted(
                positive_keys,
                key=lambda key: (-base[key], self.BUDGET_PRIORITY.index(key)),
            )
            for key in ordered[:limit]:
                budgets[key] = 1
            return budgets

        for key in positive_keys:
            budgets[key] = 1

        remaining = limit - len(positive_keys)
        if remaining <= 0:
            return budgets

        base_total = sum(base[key] for key in positive_keys) or 1
        scaled_shares: dict[str, float] = {}
        allocated = 0
        for key in positive_keys:
            scaled_value = (base[key] / base_total) * limit
            extra_share = max(0.0, scaled_value - 1.0)
            whole = int(math.floor(extra_share))
            scaled_shares[key] = extra_share
            budgets[key] += whole
            allocated += whole

        remainder = remaining - allocated
        if remainder > 0:
            ordered = sorted(
                positive_keys,
                key=lambda key: (
                    scaled_shares[key] - math.floor(scaled_shares[key]),
                    base[key],
                    -self.BUDGET_PRIORITY.index(key),
                ),
                reverse=True,
            )
            for key in ordered[:remainder]:
                budgets[key] += 1
        return budgets

    def _reinforce_memory_items(self, items: Sequence[MemoryItem]) -> None:
        for item in items:
            metadata = dict(item.metadata or {})
            try:
                access_count = int(metadata.get("access_count", 0))
            except (TypeError, ValueError):
                access_count = 0
            metadata["access_count"] = max(access_count, 0) + 1
            metadata["last_accessed_at"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
            item.metadata = metadata
            self._persist_reinforced_item(item)

    def _persist_reinforced_item(self, item: MemoryItem) -> None:
        if item.memory_type == "working":
            memory = self._memory_map[item.memory_type]
            item_map = getattr(memory, "_items", None)
            if isinstance(item_map, dict):
                item_map[item.id] = item
            return
        if self.document_store is not None:
            self.document_store.save_item(item)

    def _reinforce_context_result(self, result: Any) -> None:
        artifact_ids: set[str] = set()
        for section in getattr(result, "sections", []):
            for artifact in getattr(section, "artifacts", []):
                if getattr(artifact, "source_type", "") not in self._memory_map:
                    continue
                artifact_ids.add(str(artifact.id))
        if not artifact_ids:
            return

        items: list[MemoryItem] = []
        for memory_id in artifact_ids:
            item = self._find_memory_item_by_id(memory_id)
            if item is not None:
                items.append(item)
        self._reinforce_memory_items(items)

    def _retention_score(self, item: MemoryItem) -> float:
        metadata = item.metadata or {}
        recency = self._recency_score(item.updated_at)
        try:
            access_count = int(metadata.get("access_count", 0))
        except (TypeError, ValueError):
            access_count = 0
        access_score = min(max(access_count, 0), 5) / 5.0
        stability_bonus = 1.0 if str(metadata.get("stability", "")).strip().lower() == "high" else 0.0

        confidence = metadata.get("confidence")
        if confidence is not None:
            try:
                credibility = max(0.0, min(float(confidence), 1.0))
            except (TypeError, ValueError):
                credibility = self._default_credibility(item)
        else:
            credibility = self._default_credibility(item)

        return (
            item.importance * 0.45
            + recency * 0.20
            + access_score * 0.15
            + stability_bonus * 0.10
            + credibility * 0.10
        )

    def _recency_score(self, updated_at: datetime) -> float:
        if updated_at.tzinfo is None:
            updated = updated_at.replace(tzinfo=timezone.utc)
        else:
            updated = updated_at.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        age_hours = max((now - updated).total_seconds(), 0.0) / 3600.0
        if age_hours <= 0:
            return 1.0
        half_life = max(float(self.config.episodic_recency_half_life_hours), 1.0)
        return max(0.15, min(1.0, 0.5 ** (age_hours / half_life)))

    def _default_credibility(self, item: MemoryItem) -> float:
        mapping = {
            "semantic": 0.92,
            "episodic": 0.75,
            "perceptual": 0.72,
            "working": 0.58,
        }
        return mapping.get(item.memory_type, 0.50)

    def _is_high_stability_user_profile(self, item: MemoryItem) -> bool:
        metadata = item.metadata or {}
        return self._is_user_profile_memory(item) and str(
            metadata.get("stability", "")
        ).strip().lower() == "high"

    def _find_memory_item_by_id(self, memory_id: str) -> Optional[MemoryItem]:
        working_items = getattr(self.working_memory, "_items", {})
        if memory_id in working_items:
            return working_items[memory_id]
        if self.document_store is not None:
            item = self.document_store.get_item(memory_id)
            if item is not None:
                return item
        for memory in self._memory_map.values():
            items = getattr(memory, "items", None)
            if not isinstance(items, list):
                continue
            for item in items:
                if item.id == memory_id:
                    return item
        return None

    def _tokenize(self, text: str) -> set[str]:
        return tokenize_text(text)

    def _semantic_query_intent(self, query: str) -> Optional[str]:
        if not getattr(self.embedder, "available", False):
            return None
        query_vec = self.embedder.embed_query(query)
        if not query_vec:
            return None

        best_intent: Optional[str] = None
        best_score = 0.0
        for intent, description in self.INTENT_DESCRIPTIONS.items():
            intent_vec = self._intent_vector(intent, description)
            if not intent_vec:
                continue
            score = self._cosine_similarity(query_vec, intent_vec)
            if score > best_score:
                best_intent = intent
                best_score = score
        if best_score >= 0.65:
            return best_intent
        return None

    def _intent_vector(self, intent: str, description: str) -> list[float]:
        cached = self._intent_embedding_cache.get(intent)
        if cached:
            return cached
        vector = self.embedder.embed_query(description)
        if vector:
            self._intent_embedding_cache[intent] = vector
        return vector

    def _cosine_similarity(self, left: Sequence[float], right: Sequence[float]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0
        numerator = sum(l * r for l, r in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return numerator / (left_norm * right_norm)

    def restore_working_memory_from_history(self, history: Sequence[Message]) -> None:
        """Rebuild short-term working memory from a restored conversation history."""
        if not history:
            return

        existing_items = list(self.working_memory.recent(limit=max(self.config.top_k * 20, 50)))
        for item in existing_items:
            self.working_memory.forget(item.id)

        pairs: list[tuple[Message, Message]] = []
        pending_user: Message | None = None
        for message in history:
            if message.role == "user":
                pending_user = message
                continue
            if message.role == "assistant" and pending_user is not None:
                pairs.append((pending_user, message))
                pending_user = None

        recent_pairs = pairs[-max(self.config.top_k * 4, 8):]
        for user_message, assistant_message in recent_pairs:
            item = MemoryItem(
                memory_type="working",
                content=f"User: {user_message.content}\nAssistant: {assistant_message.content}",
                summary=user_message.content[:200],
                source="restored_session",
                metadata={"kind": "turn", "restored": True},
                created_at=user_message.timestamp,
                updated_at=assistant_message.timestamp,
            )
            self.working_memory.save(item)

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
            "For semantic_facts prioritize durable user identity, stable preferences, and long-term constraints.\n"
            "When a semantic fact is about the user, set metadata.subject to 'user' and "
            "metadata.kind to one of user_profile, user_preference, user_constraint, user_goal.\n"
            "Use metadata.stability='high' for identity/preferences/constraints and 'medium' for goals.\n"
            "Do not store one-off chatter, temporary task steps, or low-value trivia as semantic facts.\n"
            "For semantic_facts metadata may include entities and relations.\n"
            "For perceptual_references metadata may include modality, caption, source_ref.\n"
            "Only include durable or useful memories.\n\n"
            f"History:\n{chr(10).join(history_lines[-8:])}\n\n"
            f"User: {user_text}\n"
            f"Assistant: {assistant_text}"
        )
        response = self.llm.invoke([{"role": "user", "content": prompt}]) or "{}"
        parsed = self._parse_json_response(response)
        semantic_facts = parsed.get("semantic_facts", [])
        if not semantic_facts:
            semantic_facts = self._fallback_extract(user_text, assistant_text)
        parsed["semantic_facts"] = self._normalize_semantic_payloads(semantic_facts)
        return parsed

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

        if not isinstance(parsed, dict):
            return {
                "semantic_facts": [],
                "episodic_events": [],
                "perceptual_references": [],
            }

        return {
            "semantic_facts": self._validate_memory_payloads(parsed.get("semantic_facts")),
            "episodic_events": self._validate_memory_payloads(parsed.get("episodic_events")),
            "perceptual_references": self._validate_memory_payloads(parsed.get("perceptual_references")),
        }

    def _validate_memory_payloads(self, payloads: Any) -> list[dict[str, Any]]:
        if not isinstance(payloads, list):
            return []

        validated: list[dict[str, Any]] = []
        for payload in payloads:
            if not isinstance(payload, dict):
                continue
            try:
                validated.append(ExtractedMemoryPayload.model_validate(payload).model_dump())
            except (ValidationError, TypeError, ValueError):
                continue
        return validated

    def _normalize_semantic_payloads(self, payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for payload in payloads:
            metadata = dict(payload.get("metadata") or {})
            tags = [str(tag).strip() for tag in payload.get("tags") or [] if str(tag).strip()]

            inferred_kind = self._infer_user_profile_kind(metadata, tags)
            if inferred_kind and not metadata.get("kind"):
                metadata["kind"] = inferred_kind

            if metadata.get("kind") in self.USER_PROFILE_KINDS:
                metadata.setdefault("subject", "user")
                metadata.setdefault(
                    "stability",
                    "medium" if metadata.get("kind") == "user_goal" else "high",
                )
                tags = self._merge_tags(tags, [metadata["kind"], "user_memory"])

            normalized.append(
                {
                    **payload,
                    "metadata": metadata,
                    "tags": tags,
                }
            )
        return normalized

    def _fallback_extract(self, user_text: str, assistant_text: str) -> list[dict[str, Any]]:
        del assistant_text
        patterns = [
            (r"我喜欢(?P<value>.+)", "user_preference", ["user_memory", "preference"], 0.8),
            (r"我偏好(?P<value>.+)", "user_preference", ["user_memory", "preference"], 0.8),
            (r"我叫(?P<value>.+)", "user_profile", ["user_memory", "identity"], 0.85),
            (r"我不喜欢(?P<value>.+)", "user_constraint", ["user_memory", "constraint"], 0.8),
            (r"我的目标是(?P<value>.+)", "user_goal", ["user_memory", "goal"], 0.75),
            (r"(?:my name is|i am)\s+(?P<value>.+)", "user_profile", ["user_memory", "identity"], 0.85),
            (r"(?:i prefer|i like)\s+(?P<value>.+)", "user_preference", ["user_memory", "preference"], 0.8),
            (r"(?:i do not like|i don't like)\s+(?P<value>.+)", "user_constraint", ["user_memory", "constraint"], 0.8),
            (r"(?:my goal is|i want to)\s+(?P<value>.+)", "user_goal", ["user_memory", "goal"], 0.75),
        ]

        extracted: list[dict[str, Any]] = []
        for pattern, kind, tags, importance in patterns:
            match = re.search(pattern, user_text, re.IGNORECASE)
            if not match:
                continue
            extracted.append(
                {
                    "content": user_text.strip(),
                    "summary": match.group(0).strip()[:100],
                    "metadata": {
                        "subject": "user",
                        "kind": kind,
                        "stability": "medium" if kind == "user_goal" else "high",
                    },
                    "importance": importance,
                    "tags": tags,
                    "source": "fallback_extract",
                }
            )
        return extracted

    def _infer_user_profile_kind(self, metadata: dict[str, Any], tags: Sequence[str]) -> Optional[str]:
        raw_kind = str(metadata.get("kind", "")).strip()
        if raw_kind in self.USER_PROFILE_KINDS:
            return raw_kind

        lowered_tags = {tag.lower() for tag in tags}
        if "preference" in lowered_tags or "preferences" in lowered_tags:
            return "user_preference"
        if "profile" in lowered_tags or "identity" in lowered_tags:
            return "user_profile"
        if "constraint" in lowered_tags or "constraints" in lowered_tags:
            return "user_constraint"
        if "goal" in lowered_tags or "goals" in lowered_tags:
            return "user_goal"
        return None

    def _merge_tags(self, tags: Sequence[str], extra_tags: Sequence[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for tag in [*tags, *extra_tags]:
            normalized = str(tag).strip()
            if not normalized:
                continue
            lowered = normalized.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            merged.append(normalized)
        return merged

    def _is_user_profile_memory(self, item: MemoryItem) -> bool:
        metadata = item.metadata or {}
        kind = str(metadata.get("kind", "")).strip()
        if kind in self.USER_PROFILE_KINDS:
            return True
        return str(metadata.get("subject", "")).strip() == "user"

    def _select_user_profile_memories(self, limit: int) -> list[MemoryItem]:
        candidates: list[MemoryItem]
        if self.document_store is not None:
            candidates = self.document_store.get_all_items("semantic")
        else:
            candidates = self.semantic_memory.recent(limit=max(limit * 5, 10))

        selected = [item for item in candidates if self._is_user_profile_memory(item)]
        selected.sort(
            key=lambda item: (
                1 if str(item.metadata.get("stability", "")).strip() == "high" else 0,
                item.updated_at,
            ),
            reverse=True,
        )
        return selected[:limit]

    def _summarize_context_result(self, result: ContextResult) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        state_section = result.get_section("State")
        if state_section is None:
            return summaries

        for artifact in state_section.artifacts:
            if not self._is_user_profile_artifact(artifact):
                continue
            summary = artifact.text
            if not summary:
                continue
            summaries.append(
                {
                    "memory_type": artifact.source_type,
                    "kind": artifact.metadata.get("kind"),
                    "summary": summary[:200],
                    "tags": list(artifact.metadata.get("tags", []))[:5],
                    "stability": artifact.metadata.get("stability"),
                }
            )
        return summaries

    def _is_user_profile_artifact(self, artifact: Any) -> bool:
        metadata = getattr(artifact, "metadata", {}) or {}
        kind = str(metadata.get("kind", "")).strip()
        if kind in self.USER_PROFILE_KINDS:
            return True
        return str(metadata.get("subject", "")).strip() == "user"
