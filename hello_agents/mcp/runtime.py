"""Runtime bridge for MCP stdio servers."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from ..core.exceptions import ConfigurationError, ToolExecutionError
from .config import MCPServerConfig

logger = logging.getLogger(__name__)

_SANITIZE_PATTERN = re.compile(r"[^a-zA-Z0-9_]+")


@dataclass(frozen=True)
class MCPToolDescriptor:
    """A discovered MCP tool exposed through the local tool registry."""

    exposed_name: str
    server_name: str
    tool_name: str
    description: str
    input_schema: dict[str, Any]


def build_exposed_tool_name(server_name: str, tool_name: str) -> str:
    """Build the stable tool name exposed to the model."""

    def _sanitize(value: str) -> str:
        normalized = _SANITIZE_PATTERN.sub("_", value.strip().lower())
        normalized = re.sub(r"_+", "_", normalized).strip("_")
        return normalized or "tool"

    return f"mcp_{_sanitize(server_name)}_{_sanitize(tool_name)}"


class _LoopThreadRunner:
    """Run coroutines on a dedicated event loop thread."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._closed = False

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        loop.run_forever()
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()

    def _ensure_started(self) -> None:
        if self._closed:
            raise RuntimeError("MCP loop runner is closed.")
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run_loop,
            name="hello-agents-mcp-loop",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()

    def run(self, coro: Any) -> Any:
        self._ensure_started()
        if self._loop is None:
            raise RuntimeError("MCP event loop failed to initialize.")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None
        self._loop = None


def _get_field(value: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(value, dict) and name in value:
            return value[name]
        if hasattr(value, name):
            return getattr(value, name)
    return default


def _coerce_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(key): _coerce_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_coerce_jsonable(item) for item in value]
    return value


class MCPServerRuntime:
    """Lazy MCP stdio session holder for one configured server."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._runner = _LoopThreadRunner()
        self._state_lock = threading.Lock()
        self._exit_stack: AsyncExitStack | None = None
        self._session: Any = None
        self._tool_cache: list[MCPToolDescriptor] | None = None
        self._closed = False

    def _import_sdk(self) -> tuple[Any, Any, Any]:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:  # pragma: no cover - depends on environment.
            raise ConfigurationError(
                "The 'mcp' package is required for MCP integration. Install it with `pip install mcp`."
            ) from exc
        return ClientSession, StdioServerParameters, stdio_client

    async def _async_connect(self) -> None:
        if self._session is not None:
            return

        ClientSession, StdioServerParameters, stdio_client = self._import_sdk()
        stack = AsyncExitStack()
        server_params = StdioServerParameters(
            command=self.config.command,
            args=list(self.config.args),
            env={**os.environ, **self.config.env} if self.config.env else None,
            cwd=self.config.cwd,
        )
        read_stream, write_stream = await stack.enter_async_context(stdio_client(server_params))
        session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        self._exit_stack = stack
        self._session = session

    def _ensure_session(self) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError(f"MCP server runtime '{self.config.name}' is closed.")
            if self._session is None:
                self._runner.run(self._async_connect())

    async def _async_list_tools(self) -> Any:
        if self._session is None:
            raise RuntimeError("MCP session has not been initialized.")
        return await self._session.list_tools()

    def list_allowed_tools(self) -> list[MCPToolDescriptor]:
        if self._tool_cache is not None:
            return list(self._tool_cache)

        self._ensure_session()
        response = self._runner.run(self._async_list_tools())
        tools = _get_field(response, "tools", default=[]) or []
        allowed = set(self.config.allowed_tools)

        descriptors: list[MCPToolDescriptor] = []
        for tool in tools:
            tool_name = str(_get_field(tool, "name", default="")).strip()
            if not tool_name or tool_name not in allowed:
                continue

            description = str(_get_field(tool, "description", default="") or "").strip()
            input_schema = _get_field(tool, "inputSchema", "input_schema", default=None)
            schema = input_schema if isinstance(input_schema, dict) else {}
            if schema.get("type") != "object":
                schema = {"type": "object", "properties": {}}

            descriptors.append(
                MCPToolDescriptor(
                    exposed_name=build_exposed_tool_name(self.config.name, tool_name),
                    server_name=self.config.name,
                    tool_name=tool_name,
                    description=description or f"MCP tool {tool_name} from server {self.config.name}.",
                    input_schema=schema,
                )
            )

        self._tool_cache = descriptors
        return list(descriptors)

    async def _async_call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if self._session is None:
            raise RuntimeError("MCP session has not been initialized.")
        return await self._session.call_tool(tool_name, arguments)

    def _normalize_tool_result(self, result: Any) -> str:
        text_parts: list[str] = []
        opaque_blocks: list[Any] = []
        is_error = bool(_get_field(result, "isError", "is_error", default=False))
        content = _get_field(result, "content", default=[]) or []

        for block in content:
            block_type = _get_field(block, "type", default="")
            if block_type == "text":
                text = str(_get_field(block, "text", default="") or "").strip()
                if text:
                    text_parts.append(text)
                continue
            opaque_blocks.append(_coerce_jsonable(block))

        if text_parts:
            joined = "\n".join(text_parts)
            return f"Error: {joined}" if is_error else joined

        payload: dict[str, Any] = {}
        structured_content = _get_field(result, "structuredContent", "structured_content", default=None)
        if structured_content not in (None, "", [], {}):
            payload["structured_content"] = _coerce_jsonable(structured_content)
        if opaque_blocks:
            payload["content"] = opaque_blocks

        if payload:
            serialized = json.dumps(payload, ensure_ascii=False)
            return f"Error: {serialized}" if is_error else serialized

        return "Error: MCP tool returned an error." if is_error else ""

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        self._ensure_session()
        try:
            result = self._runner.run(self._async_call_tool(tool_name, arguments))
        except Exception as exc:
            raise ToolExecutionError(
                f"MCP tool '{tool_name}' on server '{self.config.name}' failed: {exc}"
            ) from exc
        return self._normalize_tool_result(result)

    async def _async_close(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
        self._exit_stack = None
        self._session = None

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        try:
            if self._session is not None or self._exit_stack is not None:
                self._runner.run(self._async_close())
        except Exception as exc:
            logger.warning("Failed to close MCP runtime for server '%s': %s", self.config.name, exc)
        finally:
            self._runner.close()
