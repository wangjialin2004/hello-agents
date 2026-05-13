"""Tool adapter for MCP-discovered tools."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List

from ..tools.base import Tool, ToolParameter
from .runtime import MCPToolDescriptor

if TYPE_CHECKING:
    from .manager import MCPServerManager


class MCPTool(Tool):
    """Expose an MCP tool through the existing hello_agents tool interface."""

    def __init__(
        self,
        descriptor: MCPToolDescriptor,
        manager: "MCPServerManager",
    ) -> None:
        super().__init__(name=descriptor.exposed_name, description=descriptor.description)
        self.descriptor = descriptor
        self.manager = manager

    def get_parameters(self) -> List[ToolParameter]:
        schema = self.descriptor.input_schema or {}
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        parameters: list[ToolParameter] = []
        if not isinstance(properties, dict):
            return parameters

        for name, definition in properties.items():
            if not isinstance(definition, dict):
                continue
            parameters.append(
                ToolParameter(
                    name=str(name),
                    type=str(definition.get("type", "string")),
                    description=str(definition.get("description", "")),
                    required=str(name) in required,
                    default=definition.get("default"),
                )
            )
        return parameters

    def to_openai_schema(self) -> Dict[str, Any]:
        schema = self.descriptor.input_schema if isinstance(self.descriptor.input_schema, dict) else {}
        if schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def run(self, parameters: Dict[str, Any]) -> str:
        if not isinstance(parameters, dict):
            return "Error: MCP tool parameters must be a JSON object."
        try:
            return self.manager.call_tool(
                self.descriptor.server_name,
                self.descriptor.tool_name,
                dict(parameters),
            )
        except Exception as exc:
            return f"Error: {exc}"
