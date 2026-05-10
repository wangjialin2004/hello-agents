"""ReAct agent implementation."""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

from ..core.agent import Agent
from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
from ..tools.registry import ToolRegistry

DEFAULT_REACT_PROMPT = """You are a reasoning-and-action assistant.
You may think through the problem and call tools before producing an answer.

## Available Tools
{tools}

## Response Format
Respond using exactly one step at a time:

Thought: your reasoning about the next step
Action: either `tool_name[tool_input]` or `Finish[final answer]`

## Task
Question: {question}

## Working Trace
{history}
"""


class ReActAgent(Agent):
    """Reasoning-plus-tool-use agent."""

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
        super().__init__(name=name, llm=llm, system_prompt=system_prompt, config=config)
        self.tool_registry = tool_registry
        self.max_steps = max_steps
        self.current_history: List[str] = []
        self.prompt_template = prompt_template or DEFAULT_REACT_PROMPT

    def _build_prompt(self, question: str) -> str:
        """Build the prompt used for each ReAct step."""
        tools_desc = (
            self.tool_registry.get_tools_description()
            if self.tool_registry
            else "No tools available."
        )
        history_str = "\n".join(self.current_history) if self.current_history else "None"
        prompt = self.prompt_template.format(
            tools=tools_desc,
            question=question,
            history=history_str,
        )

        if self.system_prompt:
            return f"{self.system_prompt}\n\n{prompt}"
        return prompt

    def _parse_output(self, text: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        """Parse ``Thought`` and ``Action`` fields from the model output."""
        if not text:
            return None, None

        thought_match = re.search(
            r"Thought:\s*(.*?)(?=\nAction:|\Z)",
            text,
            re.DOTALL,
        )
        action_match = re.search(
            r"Action:\s*(.*?)(?=\n(?:Observation|Thought):|\Z)",
            text,
            re.DOTALL,
        )

        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None

        if action is None:
            stripped = text.strip()
            if stripped.startswith("Finish["):
                action = stripped

        return thought, action

    def _parse_action(self, action: str) -> Tuple[str, str]:
        """Parse an action like ``tool_name[input]``."""
        match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\[(.*)\]\s*$", action, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse Action: {action}")
        return match.group(1).strip(), match.group(2).strip()

    def _parse_action_input(self, action: str) -> str:
        """Extract the bracket payload from an action string."""
        match = re.match(r"\s*[A-Za-z_][A-Za-z0-9_]*\[(.*)\]\s*$", action, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse action input: {action}")
        return match.group(1).strip()

    def _generate_response(self, input_text: str, **kwargs: Any) -> str:
        """Run the ReAct loop without mutating history."""
        if not self.tool_registry:
            raise RuntimeError("ReActAgent requires a tool_registry before it can run.")

        self.current_history = []

        for step in range(1, self.max_steps + 1):
            prompt = self._build_prompt(input_text)
            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm.invoke(messages, **kwargs) or ""

            thought, action = self._parse_output(response_text)
            if thought:
                self.current_history.append(f"Thought: {thought}")

            if not action:
                return response_text

            if action.startswith("Finish["):
                return self._parse_action_input(action)

            tool_name, tool_input = self._parse_action(action)
            observation = self.tool_registry.execute_tool(tool_name, tool_input)
            self.current_history.append(f"Action: {action}")
            self.current_history.append(f"Observation: {observation}")

            if step == self.max_steps:
                return "Sorry, I could not complete the task within the configured step limit."

        return "Sorry, I could not complete the task within the configured step limit."

    def _store_turn(self, input_text: str, response_text: str) -> None:
        """Persist the completed turn into agent history."""
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(response_text, "assistant"))
        self._trim_history()

    def run(self, input_text: str, **kwargs: Any) -> str:
        """Run the ReAct loop and store the final answer."""
        final_answer = self._generate_response(input_text, **kwargs)
        self._store_turn(input_text, final_answer)
        return final_answer
