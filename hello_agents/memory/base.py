"""Shared memory abstractions and data models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Literal, Optional, Sequence
from uuid import uuid4


MemoryType = Literal["working", "episodic", "semantic", "perceptual"]


def utcnow() -> datetime:
    """Return a timezone-naive UTC timestamp for persistence."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def to_iso8601(value: Optional[datetime]) -> Optional[str]:
    """Serialize a datetime value to ISO 8601."""
    return value.isoformat() if value else None


def from_iso8601(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO 8601 value into a datetime."""
    if not value:
        return None
    return datetime.fromisoformat(value)


@dataclass
class MemoryItem:
    """A normalized memory record shared across all memory types."""

    content: str
    memory_type: MemoryType
    summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    source: str = "conversation"
    importance: float = 0.5
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)
    expires_at: Optional[datetime] = None
    score: Optional[float] = None

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        """Return whether the memory has expired."""
        if self.expires_at is None:
            return False
        return self.expires_at <= (now or utcnow())

    def touch(self) -> None:
        """Refresh the update timestamp."""
        self.updated_at = utcnow()

    def with_expiry(self, ttl_seconds: int) -> "MemoryItem":
        """Apply a TTL to the memory item and return itself."""
        self.expires_at = utcnow() + timedelta(seconds=max(ttl_seconds, 0))
        return self

    def to_payload(self) -> Dict[str, Any]:
        """Convert the memory item into a JSON-safe payload."""
        return {
            "id": self.id,
            "memory_type": self.memory_type,
            "content": self.content,
            "summary": self.summary,
            "metadata": self.metadata,
            "tags": self.tags,
            "source": self.source,
            "importance": self.importance,
            "created_at": to_iso8601(self.created_at),
            "updated_at": to_iso8601(self.updated_at),
            "expires_at": to_iso8601(self.expires_at),
            "score": self.score,
        }

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "MemoryItem":
        """Build a memory item from a payload."""
        item = cls(
            id=str(payload.get("id") or uuid4()),
            memory_type=str(payload.get("memory_type", "semantic")),  # type: ignore[arg-type]
            content=str(payload.get("content", "")),
            summary=str(payload.get("summary", "")),
            metadata=dict(payload.get("metadata") or {}),
            tags=[str(tag) for tag in payload.get("tags") or []],
            source=str(payload.get("source", "conversation")),
            importance=float(payload.get("importance", 0.5)),
            created_at=from_iso8601(payload.get("created_at")) or utcnow(),
            updated_at=from_iso8601(payload.get("updated_at")) or utcnow(),
            expires_at=from_iso8601(payload.get("expires_at")),
            score=(
                float(payload["score"])
                if payload.get("score") is not None
                else None
            ),
        )
        return item


@dataclass
class MemoryConfig:
    """Configuration for the memory system and its backends."""

    enabled: bool = True
    top_k: int = 5
    working_ttl_seconds: int = 3600
    episodic_recency_half_life_hours: float = 72.0
    context_enabled: bool = True
    context_max_chars: int = 4000
    context_top_k_per_section: int = 3
    context_score_threshold: float = 0.2
    context_weight_relevance: float = 0.35
    context_weight_recency: float = 0.15
    context_weight_causality: float = 0.15
    context_weight_credibility: float = 0.15
    context_weight_scarcity: float = 0.10
    context_weight_task_dependency: float = 0.10
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: Optional[str] = None
    embedding_api_key: Optional[str] = None
    embedding_timeout: int = 30
    milvus_uri: Optional[str] = None
    milvus_token: Optional[str] = None
    milvus_database: str = "default"
    milvus_collection_prefix: str = "hello_agents"
    milvus_vector_size: int = 1536
    milvus_metric_type: str = "COSINE"
    milvus_timeout: int = 30
    neo4j_uri: Optional[str] = None
    neo4j_user: Optional[str] = None
    neo4j_password: Optional[str] = None
    neo4j_database: str = "neo4j"
    document_db_path: str = "hello_agents_memory.db"


class BaseMemory(ABC):
    """Base protocol for memory implementations."""

    def __init__(self, config: MemoryConfig, memory_type: MemoryType) -> None:
        self.config = config
        self.memory_type = memory_type

    @abstractmethod
    def save(self, item: MemoryItem) -> MemoryItem:
        """Persist a memory item."""

    @abstractmethod
    def recall(self, query: str, top_k: Optional[int] = None) -> list[MemoryItem]:
        """Recall relevant memories for a query."""

    @abstractmethod
    def recent(self, limit: Optional[int] = None) -> list[MemoryItem]:
        """Return recent memories."""

    @abstractmethod
    def forget(self, memory_id: str) -> bool:
        """Delete a memory item."""

    @abstractmethod
    def format_for_prompt(self, items: Sequence[MemoryItem]) -> str:
        """Format a list of memories for prompt injection."""
