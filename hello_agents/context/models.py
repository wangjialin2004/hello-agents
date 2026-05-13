"""Shared models for structured prompt context building."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Sequence
from uuid import uuid4

from ..core.message import Message
from ..memory.base import MemoryItem


SECTION_ORDER = ("Goal", "Task", "State", "Evidence", "Tools", "Trace", "Output")


@dataclass
class ContextArtifact:
    """A normalized piece of context that can be scored and placed into a section."""

    content: str
    section: str
    source_type: str
    id: str = field(default_factory=lambda: str(uuid4()))
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    base_score: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    total_score: float = 0.0
    priority: int = 0

    @property
    def text(self) -> str:
        """Return the best available display text."""
        return (self.summary or self.content).strip()

    def dedupe_key(self) -> str:
        """Return a stable key for duplicate detection."""
        canonical_key = str(self.metadata.get("canonical_key", "")).strip()
        if canonical_key:
            return canonical_key.lower()

        summary_key = " ".join((self.summary or "").lower().split())
        content_key = " ".join((self.content or "").lower().split())
        if summary_key or content_key:
            return f"{summary_key}::{content_key}"
        return ""

    @classmethod
    def from_memory_item(cls, item: MemoryItem, section: str) -> "ContextArtifact":
        """Convert a memory item into a context artifact."""
        return cls(
            id=item.id,
            content=item.content,
            summary=item.summary,
            section=section,
            source_type=item.memory_type,
            metadata=dict(item.metadata),
            created_at=item.created_at,
            updated_at=item.updated_at,
            base_score=float(item.score or 0.0),
        )


@dataclass
class ContextRequest:
    """Inputs required to construct a structured context block."""

    query: str
    query_intent: str = "general"
    agent_name: Optional[str] = None
    agent_kind: Optional[str] = None
    system_prompt: Optional[str] = None
    current_step: Optional[str] = None
    history: list[Message] = field(default_factory=list)
    working_memories: list[MemoryItem] = field(default_factory=list)
    user_profile_memories: list[MemoryItem] = field(default_factory=list)
    episodic_memories: list[MemoryItem] = field(default_factory=list)
    semantic_memories: list[MemoryItem] = field(default_factory=list)
    perceptual_memories: list[MemoryItem] = field(default_factory=list)
    external_evidence: list[Any] = field(default_factory=list)
    tool_descriptions: list[str] = field(default_factory=list)


@dataclass
class ContextRoute:
    """Deterministic routing decision for a request."""

    agent_kind: str
    section_priority: list[str]
    task_keywords: list[str] = field(default_factory=list)
    trace_keywords: list[str] = field(default_factory=list)
    score_weights: dict[str, float] = field(default_factory=dict)
    section_biases: dict[str, float] = field(default_factory=dict)


@dataclass
class ContextSection:
    """A rendered section in the final context block."""

    name: str
    lines: list[str] = field(default_factory=list)
    artifacts: list[ContextArtifact] = field(default_factory=list)

    def char_count(self) -> int:
        """Approximate size of the section when rendered."""
        if not self.lines:
            return len(self.name) + 10
        return len(self.name) + sum(len(line) + 1 for line in self.lines) + 4


@dataclass
class ContextResult:
    """Final structured context along with section metadata."""

    sections: list[ContextSection]
    route: ContextRoute
    rendered: str = ""

    def get_section(self, name: str) -> Optional[ContextSection]:
        """Find a section by name."""
        for section in self.sections:
            if section.name == name:
                return section
        return None

    def total_chars(self) -> int:
        """Approximate total rendered size."""
        return len(self.rendered or "")


def ensure_messages(messages: Optional[Sequence[Message]]) -> list[Message]:
    """Normalize a message sequence into a list."""
    return list(messages or [])
