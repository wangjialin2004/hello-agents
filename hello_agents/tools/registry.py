"""Registry for discovering and executing tools."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from .base import FunctionTool, Tool

if TYPE_CHECKING:
    from ..mcp.manager import MCPServerManager
    from ..memory.manager import MemoryManager

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Central registry for both Tool objects and plain callables."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        self._functions: Dict[str, Dict[str, Any]] = {}

    def register_tool(self, tool: Tool) -> None:
        """Register a Tool instance."""
        if tool.name in self._tools or tool.name in self._functions:
            logger.warning("Tool '%s' already exists and will be overwritten.", tool.name)

        self._functions.pop(tool.name, None)
        self._tools[tool.name] = tool
        logger.debug("Registered tool '%s'.", tool.name)

    def register_function(
        self,
        name: str,
        description: str,
        func: Callable[..., Any],
    ) -> None:
        """Register a plain Python function as a tool."""
        if name in self._tools or name in self._functions:
            logger.warning("Tool '%s' already exists and will be overwritten.", name)

        self._tools.pop(name, None)
        self._functions[name] = {
            "description": description,
            "func": func,
        }
        logger.debug("Registered tool '%s'.", name)

    def register_builtin_tools(self, memory_manager: Optional["MemoryManager"] = None) -> None:
        """Register the built-in tools shipped with the package."""
        from .builtin import CalculatorTool, MemoryTool, SearchTool

        self.register_tool(CalculatorTool())
        self.register_tool(SearchTool())
        if memory_manager is not None:
            self.register_tool(MemoryTool(memory_manager))

    def register_mcp_tools(self, manager: "MCPServerManager") -> list[str]:
        """Discover and register tools exposed by configured MCP servers."""
        from ..mcp.tool import MCPTool

        registered: list[str] = []
        for descriptor in manager.discover_tools():
            self.register_tool(MCPTool(descriptor, manager))
            registered.append(descriptor.exposed_name)
        return registered

    def _build_function_tool(self, name: str) -> Optional[FunctionTool]:
        info = self._functions.get(name)
        if not info:
            return None
        return FunctionTool(
            name=name,
            description=info["description"],
            func=info["func"],
        )

    def get_tool(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        if name in self._tools:
            return self._tools[name]
        return self._build_function_tool(name)

    def unregister(self, name: str) -> bool:
        """Remove a tool or registered function by name."""
        removed = False
        if name in self._tools:
            del self._tools[name]
            removed = True
        if name in self._functions:
            del self._functions[name]
            removed = True
        return removed

    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        names = set(self._tools.keys()) | set(self._functions.keys())
        return sorted(names)

    def get_tools_description(self) -> str:
        """Return formatted descriptions for prompt injection."""
        descriptions: List[str] = []

        for tool in self._tools.values():
            descriptions.append(f"- {tool.name}: {tool.description}")

        for name, info in self._functions.items():
            descriptions.append(f"- {name}: {info['description']}")

        return "\n".join(descriptions) if descriptions else "No tools available"

    def execute_tool(self, name: str, input_data: Any) -> str:
        """Execute a tool and normalize the response to text."""
        tool = self.get_tool(name)
        if not tool:
            return f"Error: tool '{name}' not found"

        if isinstance(input_data, dict):
            parameters = input_data
        else:
            parameter_defs = tool.get_parameters()
            if len(parameter_defs) == 1:
                parameters = {parameter_defs[0].name: input_data}
            else:
                parameters = {"input": input_data}

        try:
            result = tool.run(parameters)
            return result if isinstance(result, str) else str(result)
        except Exception as exc:
            return f"Error: tool '{name}' execution failed: {exc}"

    def to_openai_schemas(self) -> List[Dict[str, Any]]:
        """Export all tools as OpenAI function schemas."""
        schemas: List[Dict[str, Any]] = []
        for tool in self._tools.values():
            schemas.append(tool.to_openai_schema())
        for name in self._functions:
            function_tool = self._build_function_tool(name)
            if function_tool:
                schemas.append(function_tool.to_openai_schema())
        return schemas
