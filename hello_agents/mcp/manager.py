"""High-level manager for MCP server runtimes."""

from __future__ import annotations

import logging
from typing import Callable

from ..core.config import Config
from .config import MCPServerConfig, MCPSettings, load_mcp_settings
from .runtime import MCPServerRuntime, MCPToolDescriptor

logger = logging.getLogger(__name__)


class MCPServerManager:
    """Own and share MCP server runtimes across agent sessions."""

    def __init__(
        self,
        settings: MCPSettings,
        *,
        runtime_factory: Callable[[MCPServerConfig], MCPServerRuntime] | None = None,
    ) -> None:
        self.settings = settings
        self._runtime_factory = runtime_factory or MCPServerRuntime
        self._runtimes = {
            server.name: self._runtime_factory(server)
            for server in settings.servers
        }
        self._tool_cache: list[MCPToolDescriptor] | None = None
        self._closed = False

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        runtime_factory: Callable[[MCPServerConfig], MCPServerRuntime] | None = None,
    ) -> "MCPServerManager | None":
        if not config.mcp_enabled:
            return None
        settings = load_mcp_settings(config.mcp_config_path)
        return cls(settings, runtime_factory=runtime_factory)

    def discover_tools(self) -> list[MCPToolDescriptor]:
        if self._closed:
            return []
        if self._tool_cache is not None:
            return list(self._tool_cache)

        discovered: list[MCPToolDescriptor] = []
        seen_names: set[str] = set()
        allowed_by_server = {
            server.name: set(server.allowed_tools)
            for server in self.settings.servers
        }
        for server_name, runtime in self._runtimes.items():
            try:
                descriptors = runtime.list_allowed_tools()
            except Exception as exc:
                logger.warning("Skipping MCP server '%s' during tool discovery: %s", server_name, exc)
                continue

            for descriptor in descriptors:
                if descriptor.tool_name not in allowed_by_server.get(server_name, set()):
                    continue
                if descriptor.exposed_name in seen_names:
                    logger.warning(
                        "Skipping duplicate MCP tool name '%s' from server '%s'.",
                        descriptor.exposed_name,
                        server_name,
                    )
                    continue
                seen_names.add(descriptor.exposed_name)
                discovered.append(descriptor)

        self._tool_cache = discovered
        return list(discovered)

    def call_tool(self, server_name: str, tool_name: str, arguments: dict[str, object]) -> str:
        runtime = self._runtimes[server_name]
        return runtime.call_tool(tool_name, arguments)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for runtime in self._runtimes.values():
            runtime.close()
        self._tool_cache = None
