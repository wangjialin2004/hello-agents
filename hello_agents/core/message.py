"""Conversation message model."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Literal


MessageRole = Literal["user", "assistant", "system", "tool"]


@dataclass
class Message:
    """Lightweight message container used across agents."""

    content: str
    role: MessageRole
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to the message format expected by chat completion APIs."""
        return {
            "role": self.role,
            "content": self.content,
        }

    def __str__(self) -> str:
        return f"[{self.role}] {self.content}"
