"""Tests for MySimpleAgent memory integration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
project_root_str = str(PROJECT_ROOT)

if sys.path[0] != project_root_str:
    try:
        sys.path.remove(project_root_str)
    except ValueError:
        pass
    sys.path.insert(0, project_root_str)

from hello_agents.agents.my_simple_agent import MySimpleAgent
from hello_agents.core.config import Config
from hello_agents.tools.builtin.calculator import CalculatorTool
from hello_agents.tools.registry import ToolRegistry


class FakeLLM:
    def __init__(self, response: str = "final answer") -> None:
        self.response = response
        self.last_messages = []
        self.last_tools = []

    def invoke(self, messages, **kwargs):
        self.last_messages = messages
        return self.response

    def invoke_with_tools(self, messages, tools, **kwargs):
        self.last_messages = messages
        self.last_tools = tools
        return {"content": self.response, "tool_calls": []}

    def stream_invoke(self, messages, **kwargs):
        self.last_messages = messages
        for chunk in ["final ", "answer"]:
            yield chunk


class FakeToolCallingLLM(FakeLLM):
    def __init__(self) -> None:
        super().__init__(response="final answer")
        self.responses = [
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "calculator",
                            "arguments": "{\"expression\": \"(2 + 3) * 4\"}",
                        },
                    }
                ],
            },
            {
                "content": "The result is 20.",
                "tool_calls": [],
            },
        ]

    def invoke_with_tools(self, messages, tools, **kwargs):
        self.last_messages = messages
        self.last_tools = tools
        return self.responses.pop(0)


class FakeMemoryManager:
    def __init__(self) -> None:
        self.context_queries = []
        self.remembered = []
        self.context_calls = []

    def build_prompt_context(self, query, **kwargs):
        self.context_queries.append(query)
        self.context_calls.append(kwargs)
        return "[Semantic Memory]\n- user prefers Python"

    def remember_turn(self, user_text, assistant_text, history=None):
        self.remembered.append((user_text, assistant_text, list(history or [])))
        return {}


class MySimpleAgentMemoryTests(unittest.TestCase):
    def test_agent_injects_memory_context_and_writes_back(self) -> None:
        llm = FakeLLM()
        memory_manager = FakeMemoryManager()
        agent = MySimpleAgent(
            name="tester",
            llm=llm,
            config=Config(),
            memory_manager=memory_manager,  # type: ignore[arg-type]
            enable_tool_calling=False,
        )

        result = agent.run("What language do I like?")

        self.assertEqual(result, "final answer")
        self.assertIn("Structured Context", llm.last_messages[0]["content"])
        self.assertEqual(memory_manager.context_queries, ["What language do I like?"])
        self.assertEqual(memory_manager.context_calls[0]["agent_kind"], "MySimpleAgent")
        self.assertEqual(memory_manager.remembered[0][0], "What language do I like?")

    def test_agent_auto_registers_memory_tool(self) -> None:
        registry = ToolRegistry()
        agent = MySimpleAgent(
            name="tester",
            llm=FakeLLM(),
            config=Config(),
            tool_registry=registry,
            memory_manager=FakeMemoryManager(),  # type: ignore[arg-type]
        )
        self.assertTrue(agent.has_tools())
        self.assertIsNotNone(registry.get_tool("memory"))

    def test_agent_executes_native_tool_calls(self) -> None:
        registry = ToolRegistry()
        registry.register_tool(CalculatorTool())
        llm = FakeToolCallingLLM()
        agent = MySimpleAgent(
            name="tester",
            llm=llm,
            config=Config(),
            tool_registry=registry,
            enable_memory=False,
        )

        result = agent.run("Please calculate (2 + 3) * 4.")

        self.assertEqual(result, "The result is 20.")
        self.assertTrue(any(tool["function"]["name"] == "calculator" for tool in llm.last_tools))
        self.assertEqual(llm.last_messages[-1]["role"], "tool")
        self.assertEqual(llm.last_messages[-1]["content"], "20")


if __name__ == "__main__":
    unittest.main()
