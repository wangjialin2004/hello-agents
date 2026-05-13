from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence

from .config import Config
from .llm import HelloAgentsLLM
from .message import Message


class Agent(ABC):
    """Base agent abstraction."""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
    ) -> None:
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._history: list[Message] = []

    @abstractmethod
    def run(self, input_text: str, **kwargs: Any) -> str:
        """Run the agent and return the final response."""

    def add_message(self, message: Message) -> None:
        """Append a message to the in-memory conversation history."""
        self._history.append(message)

    def clear_history(self) -> None:
        """Reset conversation history."""
        self._history.clear()

    def get_history(self) -> list[Message]:
        """Return a shallow copy of the conversation history."""
        return self._history.copy()

    def replace_history(self, history: Sequence[Message]) -> None:
        """Replace conversation history using a stable public hook."""
        self._history = list(history)
        self._on_history_replaced()

    def _on_history_replaced(self) -> None:
        """Hook for subclasses that keep derived state from conversation history."""

    def _trim_history(self) -> None:
        """Keep only the most recent configured history messages."""
        max_history_length = max(int(self.config.max_history_length), 0)
        if max_history_length and len(self._history) > max_history_length:
            self._history = self._history[-max_history_length:]

    def __str__(self) -> str:
        return f"Agent(name={self.name}, provider={self.llm.provider})"
