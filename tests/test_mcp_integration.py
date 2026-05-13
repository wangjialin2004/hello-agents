from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hello_agents.agents.my_simple_agent import MySimpleAgent
from hello_agents.mcp.config import MCPServerConfig, load_mcp_settings
from hello_agents.mcp.manager import MCPServerManager
from hello_agents.mcp.runtime import MCPServerRuntime, MCPToolDescriptor, build_exposed_tool_name
from hello_agents.mcp.tool import MCPTool
from hello_agents.tools.registry import ToolRegistry

web_app_module = importlib.import_module("hello_agents.web.app")


class StubLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self._tool_round = 0

    def invoke(self, messages, **kwargs):  # noqa: ANN001, ANN201
        del messages, kwargs
        return "plain reply"

    def invoke_with_tools(self, messages, tools, **kwargs):  # noqa: ANN001, ANN201
        self.calls.append({"messages": messages, "tools": tools, "kwargs": kwargs})
        self._tool_round += 1
        if self._tool_round > 1:
            return {"content": "done", "tool_calls": []}
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "function": {
                        "name": "mcp_filesystem_read_file",
                        "arguments": json.dumps({"path": "README.md"}),
                    },
                }
            ],
        }

    def stream_invoke(self, messages, **kwargs):  # noqa: ANN001, ANN201
        del messages, kwargs
        yield "stream"


class FakeRuntime:
    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self.closed = False
        self.calls: list[tuple[str, dict[str, object]]] = []

    def list_allowed_tools(self) -> list[MCPToolDescriptor]:
        return [
            MCPToolDescriptor(
                exposed_name=build_exposed_tool_name(self.config.name, "read_file"),
                server_name=self.config.name,
                tool_name="read_file",
                description="Read a file from disk.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to read"},
                    },
                    "required": ["path"],
                },
            ),
            MCPToolDescriptor(
                exposed_name=build_exposed_tool_name(self.config.name, "ignored_tool"),
                server_name=self.config.name,
                tool_name="ignored_tool",
                description="Should not be listed when config whitelist excludes it.",
                input_schema={"type": "object", "properties": {}},
            ),
        ]

    def call_tool(self, tool_name: str, arguments: dict[str, object]) -> str:
        self.calls.append((tool_name, arguments))
        return f"mcp:{tool_name}:{arguments.get('path', '')}"

    def close(self) -> None:
        self.closed = True


class FailingRuntime(FakeRuntime):
    def list_allowed_tools(self) -> list[MCPToolDescriptor]:
        raise RuntimeError("boom")


class ClosingManager:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def write_config(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_mcp_settings_rejects_invalid_transport(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        {
            "servers": [
                {
                    "name": "filesystem",
                    "transport": "http",
                    "command": "python",
                    "allowed_tools": ["read_file"],
                }
            ]
        },
    )

    with pytest.raises(Exception, match="only stdio transport"):
        load_mcp_settings(str(config_path))


def test_load_mcp_settings_rejects_duplicate_names(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        {
            "servers": [
                {
                    "name": "filesystem",
                    "transport": "stdio",
                    "command": "python",
                    "allowed_tools": ["read_file"],
                },
                {
                    "name": "filesystem",
                    "transport": "stdio",
                    "command": "python",
                    "allowed_tools": ["list_dir"],
                },
            ]
        },
    )

    with pytest.raises(Exception, match="duplicate MCP server names"):
        load_mcp_settings(str(config_path))


def test_load_mcp_settings_rejects_blank_allowed_tool_and_bad_cwd(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        {
            "servers": [
                {
                    "name": "filesystem",
                    "transport": "stdio",
                    "command": "python",
                    "cwd": str(tmp_path / "missing-dir"),
                    "allowed_tools": ["read_file", " "],
                }
            ]
        },
    )

    with pytest.raises(Exception, match="cwd does not exist|allowed_tools"):
        load_mcp_settings(str(config_path))


def test_tool_registry_registers_whitelisted_mcp_tools_and_preserves_schema(tmp_path: Path) -> None:
    config = MCPServerConfig(
        name="filesystem",
        transport="stdio",
        command="python",
        cwd=str(tmp_path),
        allowed_tools=["read_file"],
    )
    manager = MCPServerManager(
        settings=load_mcp_settings(
            str(
                write_config(
                    tmp_path,
                    {
                        "servers": [
                            {
                                "name": "filesystem",
                                "transport": "stdio",
                                "command": "python",
                                "cwd": str(tmp_path),
                                "allowed_tools": ["read_file"],
                            }
                        ]
                    },
                )
            )
        ),
        runtime_factory=lambda _: FakeRuntime(config),
    )
    registry = ToolRegistry()
    registry.register_builtin_tools()

    registered = registry.register_mcp_tools(manager)

    assert registered == ["mcp_filesystem_read_file"]
    assert "search" in registry.list_tools()
    schema = registry.get_tool("mcp_filesystem_read_file").to_openai_schema()  # type: ignore[union-attr]
    assert schema["function"]["parameters"]["properties"]["path"]["type"] == "string"


def test_manager_skips_failing_runtime_discovery(tmp_path: Path) -> None:
    settings = load_mcp_settings(
        str(
            write_config(
                tmp_path,
                {
                    "servers": [
                        {
                            "name": "broken",
                            "transport": "stdio",
                            "command": "python",
                            "cwd": str(tmp_path),
                            "allowed_tools": ["read_file"],
                        }
                    ]
                },
            )
        )
    )
    manager = MCPServerManager(settings, runtime_factory=FailingRuntime)

    assert manager.discover_tools() == []


def test_mcp_tool_run_returns_error_text_on_failure(tmp_path: Path) -> None:
    config = MCPServerConfig(
        name="filesystem",
        transport="stdio",
        command="python",
        cwd=str(tmp_path),
        allowed_tools=["read_file"],
    )

    class ErrorManager:
        def call_tool(self, server_name: str, tool_name: str, arguments: dict[str, object]) -> str:
            del server_name, tool_name, arguments
            raise RuntimeError("tool failed")

    tool = MCPTool(
        MCPToolDescriptor(
            exposed_name="mcp_filesystem_read_file",
            server_name=config.name,
            tool_name="read_file",
            description="Read file",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
        ErrorManager(),  # type: ignore[arg-type]
    )

    assert tool.run({"path": "README.md"}) == "Error: tool failed"


def test_runtime_normalizes_text_and_structured_results(tmp_path: Path) -> None:
    runtime = MCPServerRuntime.__new__(MCPServerRuntime)
    runtime.config = MCPServerConfig(
        name="filesystem",
        transport="stdio",
        command="python",
        cwd=str(tmp_path),
        allowed_tools=["read_file"],
    )

    text_result = type(
        "CallToolResult",
        (),
        {
            "isError": False,
            "content": [type("TextBlock", (), {"type": "text", "text": "hello"})()],
        },
    )()
    structured_result = type(
        "CallToolResult",
        (),
        {
            "isError": False,
            "content": [],
            "structuredContent": {"path": "README.md", "size": 3},
        },
    )()

    assert runtime._normalize_tool_result(text_result) == "hello"
    assert '"path": "README.md"' in runtime._normalize_tool_result(structured_result)


def test_simple_agent_can_call_registered_mcp_tool(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        {
            "servers": [
                {
                    "name": "filesystem",
                    "transport": "stdio",
                    "command": "python",
                    "cwd": str(tmp_path),
                    "allowed_tools": ["read_file"],
                }
            ]
        },
    )
    settings = load_mcp_settings(str(config_path))
    runtime_holder: dict[str, FakeRuntime] = {}

    def factory(server_config: MCPServerConfig) -> FakeRuntime:
        runtime = FakeRuntime(server_config)
        runtime_holder[server_config.name] = runtime
        return runtime

    manager = MCPServerManager(settings, runtime_factory=factory)
    registry = ToolRegistry()
    registry.register_mcp_tools(manager)
    llm = StubLLM()
    agent = MySimpleAgent(name="agent", llm=llm, tool_registry=registry, enable_memory=False)

    reply = agent.run("Read the file")

    assert reply == "done"
    assert runtime_holder["filesystem"].calls == [("read_file", {"path": "README.md"})]
    tool_names = {tool["function"]["name"] for tool in llm.calls[0]["tools"]}  # type: ignore[index]
    assert "mcp_filesystem_read_file" in tool_names


def test_create_app_closes_shared_mcp_manager_on_shutdown(monkeypatch) -> None:
    manager = ClosingManager()
    monkeypatch.setattr(
        web_app_module.MCPServerManager,
        "from_config",
        classmethod(lambda cls, config: manager),
    )

    app = web_app_module.create_app(
        agent_factory=lambda _: type(
            "Agent",
            (),
            {
                "run": lambda self, input_text: "ok",
                "stream_run": lambda self, input_text: iter(["ok"]),
                "get_history": lambda self: [],
                "replace_history": lambda self, history: None,
                "clear_history": lambda self: None,
                "last_trace": {},
            },
        )()
    )
    with TestClient(app):
        pass

    assert manager.closed is True
