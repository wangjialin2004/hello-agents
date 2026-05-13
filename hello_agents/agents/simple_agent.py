"""Simple conversational agent implementation."""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Sequence

from ..core.agent import Agent
from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message


class SimpleAgent(Agent):
    """Minimal chat agent with conversation history."""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
    ) -> None:
        super().__init__(name=name, llm=llm, system_prompt=system_prompt, config=config)

    def _build_messages(
        self,
        input_text: str,
        *,
        parent_history: Sequence[Message] | None = None,
    ) -> List[Dict[str, str]]:
        """Build the message list sent to the LLM.

        When called from an orchestrator, *parent_history* provides the
        shared conversation context without overwriting this agent's own
        ``_history``.
        """
        messages: List[Dict[str, str]] = []
        system_prompt = self.system_prompt or "You are a helpful AI assistant."
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        history = parent_history if parent_history is not None else self._history
        for msg in history:
            messages.append(msg.to_dict())

        messages.append({"role": "user", "content": input_text})
        return messages

    def _generate_response(self, input_text: str, **kwargs: Any) -> str:
        """Generate a response without mutating history."""
        parent_history: Sequence[Message] | None = kwargs.pop("parent_history", None)
        messages = self._build_messages(input_text, parent_history=parent_history)
        response = self.llm.invoke(messages, **kwargs)
        return response or ""

    def _stream_response(self, input_text: str, **kwargs: Any) -> Iterator[str]:
        """Stream a response without mutating history."""
        parent_history: Sequence[Message] | None = kwargs.pop("parent_history", None)
        messages = self._build_messages(input_text, parent_history=parent_history)
        yield from self.llm.stream_invoke(messages, **kwargs)

    def _store_turn(self, input_text: str, response_text: str) -> None:
        """Persist the completed turn into agent history."""
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(response_text, "assistant"))
        self._trim_history()

    def run(self, input_text: str, **kwargs: Any) -> str:
        """Run the agent and store the resulting turn."""
        final_response = self._generate_response(input_text, **kwargs)
        self._store_turn(input_text, final_response)
        return final_response

    def stream_run(self, input_text: str, **kwargs: Any) -> Iterator[str]:
        """Run the agent using streaming output."""
        chunks: List[str] = []
        for chunk in self._stream_response(input_text, **kwargs):
            chunks.append(chunk)
            yield chunk

        self._store_turn(input_text, "".join(chunks))

    def reply(self, input_text: str, **kwargs: Any) -> str:
        """Alias for ``run``."""
        return self.run(input_text, **kwargs)
