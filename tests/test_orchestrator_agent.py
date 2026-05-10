"""Tests for OrchestratorAgent and reflection refinement."""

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

from hello_agents.agents.orchestrator_agent import OrchestratorAgent
from hello_agents.agents.reflection_agent import ReflectionAgent
from hello_agents.core.agent import Agent
from hello_agents.core.config import Config
from hello_agents.core.message import Message
from hello_agents.tools.registry import ToolRegistry

NO_IMPROVEMENT_TOKEN = "\u65e0\u9700\u6539\u8fdb"


class FakeLLM:
    def invoke(self, messages, **kwargs):
        return "unused"

    def stream_invoke(self, messages, **kwargs):
        yield "unused"


class StubChildAgent(Agent):
    def __init__(self, name: str, response: str) -> None:
        super().__init__(name=name, llm=FakeLLM())  # type: ignore[arg-type]
        self.response = response
        self.calls: list[str] = []

    def _generate_response(self, input_text: str, **kwargs):
        self.calls.append(input_text)
        return self.response

    def _stream_response(self, input_text: str, **kwargs):
        self.calls.append(input_text)
        for chunk in [self.response]:
            yield chunk

    def run(self, input_text: str, **kwargs):
        return self._generate_response(input_text, **kwargs)


class StubReflectionAgent(StubChildAgent):
    def __init__(self, response: str) -> None:
        super().__init__(name="reflection", response=response)
        self.refine_calls: list[tuple[str, str]] = []

    def refine(self, task: str, draft: str, **kwargs):
        self.refine_calls.append((task, draft))
        return self.response


class FakeMemoryManager:
    def __init__(self) -> None:
        self.calls = []

    def remember_turn(self, user_text, assistant_text, history=None):
        self.calls.append((user_text, assistant_text, list(history or [])))
        return {}


class ExplodingMemoryManager(FakeMemoryManager):
    def remember_turn(self, user_text, assistant_text, history=None):
        raise RuntimeError("memory down")


class QueueLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def invoke(self, messages, **kwargs):
        self.prompts.append(messages[0]["content"])
        return self.responses.pop(0)


class ExplodingChildAgent(StubChildAgent):
    def _generate_response(self, input_text: str, **kwargs):
        self.calls.append(input_text)
        raise RuntimeError(f"{self.name} failed")


class StreamingLLM(FakeLLM):
    def stream_invoke(self, messages, **kwargs):
        for chunk in ["hello ", "world"]:
            yield chunk


class OrchestratorAgentTests(unittest.TestCase):
    def _build_agent(
        self,
        *,
        enable_reflection: bool = False,
        tool_registry: ToolRegistry | None = None,
        memory_manager: FakeMemoryManager | None = None,
    ) -> OrchestratorAgent:
        agent = OrchestratorAgent(
            name="orch",
            llm=FakeLLM(),  # type: ignore[arg-type]
            config=Config(),
            tool_registry=tool_registry,
            memory_manager=memory_manager,  # type: ignore[arg-type]
            enable_reflection=enable_reflection,
        )
        agent.simple_agent = StubChildAgent("simple", "simple answer")  # type: ignore[assignment]
        agent.react_agent = StubChildAgent("react", "react answer")  # type: ignore[assignment]
        agent.plan_agent = StubChildAgent("plan", "plan answer")  # type: ignore[assignment]
        agent.reflection_agent = StubReflectionAgent("refined answer")  # type: ignore[assignment]
        return agent

    def test_general_question_routes_to_my_simple_agent(self) -> None:
        agent = self._build_agent()

        result = agent.run("What is Python?")

        self.assertEqual(result, "simple answer")
        self.assertEqual(agent.simple_agent.calls, ["What is Python?"])  # type: ignore[attr-defined]
        self.assertEqual(agent.react_agent.calls, [])  # type: ignore[attr-defined]
        self.assertEqual(agent.plan_agent.calls, [])  # type: ignore[attr-defined]

    def test_tool_request_routes_to_react_agent(self) -> None:
        agent = self._build_agent(tool_registry=ToolRegistry())

        result = agent.run("Please calculate 2 + 2")

        self.assertEqual(result, "react answer")
        self.assertEqual(agent.react_agent.calls, ["Please calculate 2 + 2"])  # type: ignore[attr-defined]

    def test_ambiguous_keyword_route_uses_llm_fallback(self) -> None:
        llm = QueueLLM(["plan"])
        agent = OrchestratorAgent(
            name="orch",
            llm=llm,  # type: ignore[arg-type]
            config=Config(),
        )
        agent.simple_agent = StubChildAgent("simple", "simple answer")  # type: ignore[assignment]
        agent.react_agent = StubChildAgent("react", "react answer")  # type: ignore[assignment]
        agent.plan_agent = StubChildAgent("plan", "plan answer")  # type: ignore[assignment]
        agent.reflection_agent = StubReflectionAgent("refined answer")  # type: ignore[assignment]

        result = agent.run("\u641c\u7d22\u4e00\u4e0b\u8ba1\u5212")

        self.assertEqual(result, "plan answer")
        self.assertEqual(agent.plan_agent.calls, ["\u641c\u7d22\u4e00\u4e0b\u8ba1\u5212"])  # type: ignore[attr-defined]
        self.assertEqual(agent.last_trace["route_source"], "llm_fallback")

    def test_follow_up_request_reuses_recent_route(self) -> None:
        agent = self._build_agent()

        agent.run("Please create a plan with steps for deployment")
        result = agent.run("\u7ee7\u7eed")

        self.assertEqual(result, "plan answer")
        self.assertEqual(agent.plan_agent.calls[-1], "\u7ee7\u7eed")  # type: ignore[attr-defined]
        self.assertEqual(agent.last_trace["route_source"], "history")

    def test_plan_request_routes_to_plan_agent(self) -> None:
        agent = self._build_agent()

        result = agent.run("Please create a plan with steps for deployment")

        self.assertEqual(result, "plan answer")
        self.assertEqual(agent.plan_agent.calls, ["Please create a plan with steps for deployment"])  # type: ignore[attr-defined]

    def test_react_route_falls_back_to_simple_without_tool_registry(self) -> None:
        agent = self._build_agent(tool_registry=None)

        result = agent.run("Search the web for release notes")

        self.assertEqual(result, "simple answer")
        self.assertEqual(agent.simple_agent.calls, ["Search the web for release notes"])  # type: ignore[attr-defined]
        self.assertEqual(agent.react_agent.calls, [])  # type: ignore[attr-defined]

    def test_reflection_disabled_returns_primary_draft(self) -> None:
        agent = self._build_agent(enable_reflection=False)

        result = agent.run("What is Python?")

        self.assertEqual(result, "simple answer")
        self.assertEqual(agent.reflection_agent.refine_calls, [])  # type: ignore[attr-defined]

    def test_reflection_enabled_returns_refined_answer(self) -> None:
        agent = self._build_agent(enable_reflection=True)

        result = agent.run("What is Python?")

        self.assertEqual(result, "refined answer")
        self.assertEqual(
            agent.reflection_agent.refine_calls,  # type: ignore[attr-defined]
            [("What is Python?", "simple answer")],
        )

    def test_orchestrator_stores_only_one_final_turn(self) -> None:
        agent = self._build_agent(enable_reflection=True)

        agent.run("What is Python?")

        history = agent.get_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].content, "What is Python?")
        self.assertEqual(history[1].content, "refined answer")

    def test_memory_writeback_uses_final_reflected_answer(self) -> None:
        memory_manager = FakeMemoryManager()
        agent = self._build_agent(enable_reflection=True, memory_manager=memory_manager)

        agent.run("What is Python?")

        self.assertEqual(len(memory_manager.calls), 1)
        self.assertEqual(memory_manager.calls[0][0], "What is Python?")
        self.assertEqual(memory_manager.calls[0][1], "refined answer")

    def test_memory_writeback_failure_does_not_abort_response(self) -> None:
        agent = self._build_agent(memory_manager=ExplodingMemoryManager())

        result = agent.run("What is Python?")

        self.assertEqual(result, "simple answer")

    def test_child_history_is_ephemeral_copy_of_orchestrator_history(self) -> None:
        agent = self._build_agent()
        agent.add_message(Message("old question", "user"))
        agent.add_message(Message("old answer", "assistant"))

        agent.run("What is Python?")

        self.assertEqual(len(agent.simple_agent._history), 2)  # type: ignore[attr-defined]
        self.assertEqual(agent.simple_agent._history[0].content, "old question")  # type: ignore[attr-defined]
        self.assertEqual(agent.get_history()[-1].content, "simple answer")

    def test_child_failure_falls_back_to_simple(self) -> None:
        agent = self._build_agent(tool_registry=ToolRegistry())
        agent.react_agent = ExplodingChildAgent("react", "react answer")  # type: ignore[assignment]

        result = agent.run("Please calculate 2 + 2")

        self.assertEqual(result, "simple answer")
        self.assertEqual(agent.last_trace["route"], "simple")
        self.assertEqual(agent.last_trace["fallback_route"], "simple")
        self.assertTrue(agent.last_trace["errors"])

    def test_stream_run_passes_through_simple_streaming(self) -> None:
        agent = OrchestratorAgent(
            name="orch",
            llm=StreamingLLM(),  # type: ignore[arg-type]
            config=Config(),
            enable_reflection=False,
        )

        result = "".join(agent.stream_run("What is Python?"))

        self.assertEqual(result, "hello world")
        self.assertEqual(agent.get_history()[-1].content, "hello world")

    def test_stream_run_buffers_non_streaming_routes(self) -> None:
        agent = self._build_agent()

        result = list(agent.stream_run("Please create a plan with steps for deployment"))

        self.assertEqual(result, ["plan answer"])
        self.assertEqual(agent.get_history()[-1].content, "plan answer")

    def test_trace_metadata_is_stored_on_assistant_message(self) -> None:
        agent = self._build_agent()

        agent.run("What is Python?")

        assistant_message = agent.get_history()[-1]
        self.assertEqual(assistant_message.metadata["route"], "simple")
        self.assertIn("duration_ms", assistant_message.metadata)
        self.assertIn("route_source", assistant_message.metadata)
        self.assertIn("child_agent", assistant_message.metadata)
        self.assertIn("reflection_applied", assistant_message.metadata)
        self.assertNotIn("input_text", assistant_message.metadata)
        self.assertNotIn("matched_routes", assistant_message.metadata)
        self.assertNotIn("reason", assistant_message.metadata)

    def test_full_trace_available_on_last_trace(self) -> None:
        agent = self._build_agent()

        agent.run("What is Python?")

        self.assertIn("input_text", agent.last_trace)
        self.assertIn("reason", agent.last_trace)
        self.assertIn("matched_routes", agent.last_trace)

    def test_no_keyword_match_uses_llm_classify_for_complex_input(self) -> None:
        llm = QueueLLM(["react"])
        agent = OrchestratorAgent(
            name="orch",
            llm=llm,  # type: ignore[arg-type]
            config=Config(),
            tool_registry=ToolRegistry(),
        )
        agent.simple_agent = StubChildAgent("simple", "simple answer")  # type: ignore[assignment]
        agent.react_agent = StubChildAgent("react", "react answer")  # type: ignore[assignment]
        agent.plan_agent = StubChildAgent("plan", "plan answer")  # type: ignore[assignment]
        agent.reflection_agent = StubReflectionAgent("refined answer")  # type: ignore[assignment]

        result = agent.run("tell me the current weather in Beijing right now")

        self.assertEqual(result, "react answer")
        self.assertEqual(agent.last_trace["route_source"], "llm_classify")

    def test_no_keyword_match_short_input_defaults_to_simple(self) -> None:
        agent = self._build_agent()

        result = agent.run("hello")

        self.assertEqual(result, "simple answer")
        self.assertEqual(agent.last_trace["route_source"], "default")


class ReflectionAgentRefineTests(unittest.TestCase):
    def test_refine_uses_provided_draft_and_skips_initial_phase(self) -> None:
        llm = QueueLLM(["Needs more detail", "Refined answer"])
        agent = ReflectionAgent(name="reflection", llm=llm, max_iterations=1)  # type: ignore[arg-type]

        result = agent.refine("Explain Python", "Draft answer")

        self.assertEqual(result, "Refined answer")
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn("Current Answer", llm.prompts[0])
        self.assertNotIn("Complete the task", llm.prompts[0])

    def test_refine_returns_original_draft_when_no_improvement_needed(self) -> None:
        llm = QueueLLM([NO_IMPROVEMENT_TOKEN])
        agent = ReflectionAgent(name="reflection", llm=llm)  # type: ignore[arg-type]

        result = agent.refine("Explain Python", "Draft answer")

        self.assertEqual(result, "Draft answer")
        self.assertEqual(len(llm.prompts), 1)


if __name__ == "__main__":
    unittest.main()
