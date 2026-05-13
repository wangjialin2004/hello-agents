"""Custom conversational agent with tool calling and memory integration."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List, Optional, Sequence

from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
from ..memory.manager import MemoryManager
from ..tools.builtin.memory_tool import MemoryTool
from ..tools.registry import ToolRegistry
from .simple_agent import SimpleAgent


class MySimpleAgent(SimpleAgent):
    """A simple agent with native tool calling and memory recall."""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        tool_registry: Optional[ToolRegistry] = None,
        enable_tool_calling: bool = True,
        memory_manager: Optional[MemoryManager] = None,
        enable_memory: bool = True,
    ) -> None:
        super().__init__(name=name, llm=llm, system_prompt=system_prompt, config=config)
        self.tool_registry = tool_registry
        self.enable_tool_calling = enable_tool_calling and tool_registry is not None
        self.memory_manager = memory_manager
        self.enable_memory = enable_memory and memory_manager is not None
        self.last_memory_context_summary: list[dict[str, Any]] = []

        if self.enable_memory and self.tool_registry and not self.tool_registry.get_tool("memory"):
            self.tool_registry.register_tool(MemoryTool(self.memory_manager))

    def run(self, input_text: str, max_tool_iterations: int = 3, **kwargs: Any) -> str:
        final_response = self._generate_response(
            input_text,
            max_tool_iterations=max_tool_iterations,
            **kwargs,
        )
        self._store_turn_with_memory(input_text, final_response)
        return final_response

    def _generate_response(
        self,
        input_text: str,
        max_tool_iterations: int = 3,
        **kwargs: Any,
    ) -> str:
        """Generate a response without mutating history or memory."""
        parent_history: Sequence[Message] | None = kwargs.pop("parent_history", None)
        messages = self._build_messages(
            input_text,
            parent_history=parent_history,
            memory_history=parent_history,
        )
        if not self.enable_tool_calling:
            return self.llm.invoke(messages, **kwargs) or ""
        return self._run_with_tools(messages, max_tool_iterations=max_tool_iterations, **kwargs)

    def stream_run(self, input_text: str, **kwargs: Any) -> Iterator[str]:
        chunks: List[str] = []
        for chunk in self._stream_response(input_text, **kwargs):
            chunks.append(chunk)
            yield chunk
        self._store_turn_with_memory(input_text, "".join(chunks))

    def _stream_response(self, input_text: str, **kwargs: Any) -> Iterator[str]:
        """Stream a response without mutating history or memory."""
        parent_history: Sequence[Message] | None = kwargs.pop("parent_history", None)
        messages = self._build_messages(
            input_text,
            parent_history=parent_history,
            memory_history=parent_history,
        )
        yield from self.llm.stream_invoke(messages, **kwargs)

    def add_tool(self, tool: Any) -> None:
        if not self.tool_registry:
            self.tool_registry = ToolRegistry()
            self.enable_tool_calling = True
        self.tool_registry.register_tool(tool)

    def has_tools(self) -> bool:
        return self.enable_tool_calling and self.tool_registry is not None

    def remove_tool(self, tool_name: str) -> bool:
        if self.tool_registry:
            return self.tool_registry.unregister(tool_name)
        return False

    def list_tools(self) -> list[str]:
        if self.tool_registry:
            return self.tool_registry.list_tools()
        return []

    def _build_messages(
        self,
        input_text: str,
        *,
        parent_history: Sequence[Message] | None = None,
        memory_history: Sequence[Message] | None = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        memory_context = self._build_memory_context(input_text, history=memory_history)
        system_prompt = self._get_enhanced_system_prompt(memory_context)
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        history = parent_history if parent_history is not None else self._history
        for msg in history:
            messages.append(msg.to_dict())

        messages.append({"role": "user", "content": input_text})
        return messages

    def _build_memory_context(
        self,
        input_text: str,
        *,
        history: Sequence[Message] | None = None,
    ) -> str:
        self.last_memory_context_summary = []
        if not self.enable_memory or not self.memory_manager:
            return ""
        try:
            tool_descriptions: list[str] = []
            if self.tool_registry:
                tool_descriptions = [
                    f"{name}: {self.tool_registry.get_tool(name).description}"
                    for name in self.tool_registry.list_tools()
                    if self.tool_registry.get_tool(name) is not None
                ]
            package = self.memory_manager.build_prompt_context_package(
                input_text,
                agent_name=self.name,
                agent_kind=self.__class__.__name__,
                system_prompt=self.system_prompt,
                history=list(history) if history is not None else self._history,
                tool_descriptions=tool_descriptions,
            )
            self.last_memory_context_summary = list(package.get("memory_context_summary", []))
            return str(package.get("rendered", ""))
        except TypeError:
            return self.memory_manager.build_prompt_context(input_text)
        except Exception as exc:
            return f"[Memory unavailable: {exc}]"

    def _get_enhanced_system_prompt(self, memory_context: str = "") -> str:
        base_prompt = self.system_prompt or "You are a helpful AI assistant."
        sections = [base_prompt]

        if memory_context:
            sections.append("## Structured Context")
            sections.append(memory_context)

        if self.enable_tool_calling and self.tool_registry:
            sections.append("Use the available tools when they help answer the user accurately.")
        return "\n\n".join(section for section in sections if section)

    def _run_with_tools(
        self,
        messages: List[Dict[str, Any]],
        max_tool_iterations: int,
        **kwargs: Any,
    ) -> str:
        current_iteration = 0
        final_response = ""
        tool_schemas = self.tool_registry.to_openai_schemas() if self.tool_registry else []

        while current_iteration < max_tool_iterations:
            response = self.llm.invoke_with_tools(messages, tools=tool_schemas, **kwargs)
            content = response.get("content", "") or ""
            tool_calls = response.get("tool_calls", []) or []
            reasoning_content = response.get("reasoning_content")

            if not tool_calls:
                final_response = content
                break

            assistant_message = {
                "role": "assistant",
                "content": content,
                "tool_calls": tool_calls,
            }
            if reasoning_content:
                # DeepSeek reasoning models require the previous reasoning content
                # to be echoed back on the next tool-turn request.
                assistant_message["reasoning_content"] = reasoning_content

            messages.append(assistant_message)

            for call in tool_calls:
                result = self._execute_tool_call(call)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": result,
                    }
                )
            current_iteration += 1

        if current_iteration >= max_tool_iterations and not final_response:
            final_response = self.llm.invoke(messages, **kwargs) or ""

        return final_response

    def _execute_tool_call(self, tool_call: Dict[str, Any]) -> str:
        if not self.tool_registry:
            return "Error: no tool registry configured."

        function = tool_call.get("function") or {}
        tool_name = str(function.get("name", "")).strip()
        if not tool_name:
            return "Error: tool name is missing."

        try:
            parameters = self._parse_tool_arguments(function.get("arguments", ""))
            return self.tool_registry.execute_tool(tool_name, parameters)
        except Exception as exc:
            return f"Error: tool '{tool_name}' execution failed: {exc}"

    def _parse_tool_arguments(self, arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, dict):
            return dict(arguments)
        if arguments in (None, ""):
            return {}

        parsed = json.loads(str(arguments))
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must decode to a JSON object.")
        return parsed

    def _store_turn_with_memory(self, input_text: str, response_text: str) -> None:
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(response_text, "assistant"))
        self._trim_history()

        if self.enable_memory and self.memory_manager:
            try:
                self.memory_manager.remember_turn(
                    input_text,
                    response_text,
                    history=self._history[:-2],
                )
            except Exception:
                pass
