"""Tool-calling ReAct-style agent implementation."""

from __future__ import annotations

from typing import Any, Optional

from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..tools.registry import ToolRegistry
from .my_simple_agent import MySimpleAgent

DEFAULT_REACT_PROMPT = """You are a reasoning-and-action assistant.
Plan briefly, use the provided tools when they help, and return the final answer directly.
Do not emit Thought/Action markup. Keep intermediate reasoning internal unless the user asks for it."""


class ReActAgent(MySimpleAgent):
    """Reasoning-plus-tool-use agent powered by native tool calling."""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        tool_registry: Optional[ToolRegistry] = None,
        max_steps: int = 5,
        prompt_template: Optional[str] = None,
    ) -> None:
        react_prompt = prompt_template or DEFAULT_REACT_PROMPT
        merged_prompt = react_prompt if not system_prompt else f"{system_prompt}\n\n{react_prompt}"
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=merged_prompt,
            config=config,
            tool_registry=tool_registry,
            enable_tool_calling=True,
            memory_manager=None,
            enable_memory=False,
        )
        self.max_steps = max_steps

    def _generate_response(self, input_text: str, **kwargs: Any) -> str:
        """Run the tool-calling loop without mutating history."""
        if not self.tool_registry:
            raise RuntimeError("ReActAgent requires a tool_registry before it can run.")

        max_tool_iterations = int(kwargs.pop("max_tool_iterations", self.max_steps))
        return super()._generate_response(
            input_text,
            max_tool_iterations=max_tool_iterations,
            **kwargs,
        )
