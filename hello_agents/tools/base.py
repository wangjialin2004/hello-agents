"""Base abstractions for tools."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List


@dataclass
class ToolParameter:
    """Tool parameter definition."""

    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None


class Tool(ABC):
    """Abstract tool interface."""

    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description

    @abstractmethod
    def run(self, parameters: Dict[str, Any]) -> str:
        """Execute the tool."""

    @abstractmethod
    def get_parameters(self) -> List[ToolParameter]:
        """Return tool parameter definitions."""

    def to_openai_schema(self) -> Dict[str, Any]:
        """Convert the tool definition to OpenAI tool schema."""
        properties: Dict[str, Any] = {}
        required: List[str] = []

        for param in self.get_parameters():
            prop: Dict[str, Any] = {
                "type": param.type,
                "description": param.description,
            }
            if param.default is not None:
                prop["description"] = f"{param.description} (默认: {param.default})"
            if param.type == "array":
                prop["items"] = {"type": "string"}

            properties[param.name] = prop
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


class FunctionTool(Tool):
    """Adapt a plain Python callable into a Tool object."""

    def __init__(self, name: str, description: str, func: Callable[..., Any]) -> None:
        super().__init__(name=name, description=description)
        self.func = func
        self._signature = inspect.signature(func)

    def get_parameters(self) -> List[ToolParameter]:
        parameters: List[ToolParameter] = []
        for param in self._signature.parameters.values():
            if param.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                continue

            annotation = "string"
            if param.annotation in (int, "int"):
                annotation = "integer"
            elif param.annotation in (float, "float"):
                annotation = "number"
            elif param.annotation in (bool, "bool"):
                annotation = "boolean"

            required = param.default is inspect._empty
            default = None if required else param.default
            parameters.append(
                ToolParameter(
                    name=param.name,
                    type=annotation,
                    description=f"参数 {param.name}",
                    required=required,
                    default=default,
                )
            )

        return parameters

    def run(self, parameters: Dict[str, Any]) -> str:
        kwargs = dict(parameters)
        signature_params = list(self._signature.parameters.values())

        if len(signature_params) == 1 and signature_params[0].name not in kwargs:
            first_name = signature_params[0].name
            if "input" in kwargs:
                kwargs[first_name] = kwargs.pop("input")
            elif "query" in kwargs:
                kwargs[first_name] = kwargs["query"]
            elif "expression" in kwargs:
                kwargs[first_name] = kwargs["expression"]

        result = self.func(**kwargs)
        return result if isinstance(result, str) else str(result)
