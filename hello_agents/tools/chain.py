"""Sequential tool execution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .registry import ToolRegistry


StepInput = Any | Callable[[Dict[str, Any]], Any]


@dataclass
class ChainStep:
    """One step in a tool chain."""

    tool_name: str
    input_data: StepInput = None
    save_as: Optional[str] = None


class ToolChain:
    """Execute multiple tools in sequence while carrying shared context."""

    def __init__(self, tool_registry: ToolRegistry, *, stop_on_error: bool = True) -> None:
        self.tool_registry = tool_registry
        self.stop_on_error = stop_on_error
        self._steps: List[ChainStep] = []

    def add_step(
        self,
        tool_name: str,
        input_data: StepInput = None,
        *,
        save_as: Optional[str] = None,
    ) -> "ToolChain":
        """Append a step and return self for fluent chaining."""
        self._steps.append(
            ChainStep(tool_name=tool_name, input_data=input_data, save_as=save_as)
        )
        return self

    def clear(self) -> None:
        """Remove all configured steps."""
        self._steps.clear()

    def run(self, initial_input: Any = None) -> Dict[str, Any]:
        """Run the chain and return the accumulated execution context."""
        context: Dict[str, Any] = {
            "input": initial_input,
            "last_result": initial_input,
            "steps": [],
        }

        for index, step in enumerate(self._steps, start=1):
            step_input = self._resolve_input(step.input_data, context)
            result = self.tool_registry.execute_tool(step.tool_name, step_input)
            context["steps"].append(
                {
                    "index": index,
                    "tool_name": step.tool_name,
                    "input": step_input,
                    "result": result,
                }
            )
            context["last_result"] = result
            context[step.save_as or f"step_{index}"] = result

            if self.stop_on_error and isinstance(result, str) and result.startswith("Error:"):
                break

        return context

    def run_to_text(self, initial_input: Any = None) -> str:
        """Run the chain and return only the last result."""
        context = self.run(initial_input=initial_input)
        return str(context.get("last_result", ""))

    @staticmethod
    def _resolve_input(value: StepInput, context: Dict[str, Any]) -> Any:
        if callable(value):
            return value(context)
        if value is not None:
            return value
        return context.get("last_result")
