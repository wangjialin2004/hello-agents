from __future__ import annotations

from copy import deepcopy

from fastapi.testclient import TestClient

from hello_agents.agents.intent_classifier import IntentClassifier, IntentDecision
from hello_agents.agents.orchestrator_agent import OrchestratorAgent
from hello_agents.core.message import Message
from hello_agents.web.app import create_app


class StubLLM:
    def __init__(self, classifier_responses: list[str] | None = None) -> None:
        self.classifier_responses = list(classifier_responses or [])

    def invoke(self, messages, temperature=None, max_tokens=None, **kwargs):  # noqa: ANN001, ANN201
        prompt = messages[-1]["content"]
        if "Valid outputs: simple, react, plan." in prompt:
            if self.classifier_responses:
                return self.classifier_responses.pop(0)
            return "simple"
        if "You are a planning specialist." in prompt:
            return '["Inspect the request"]'
        if "You are an execution specialist." in prompt:
            return "completed step"
        if "You are a reasoning-and-action assistant." in prompt:
            return "Thought: done\nAction: Finish[react reply]"
        return "simple reply"

    def invoke_with_tools(self, messages, tools, **kwargs):  # noqa: ANN001, ANN201
        return {"content": "tool-backed reply", "tool_calls": []}

    def stream_invoke(self, messages, **kwargs):  # noqa: ANN001, ANN201
        yield "simple "
        yield "reply"


class StaticClassifier:
    def __init__(self, decision: IntentDecision) -> None:
        self.decision = decision

    def classify(self, input_text: str, history: list[Message]) -> IntentDecision:
        del input_text, history
        return deepcopy(self.decision)


class FakeWebAgent:
    def __init__(self) -> None:
        self._history: list[Message] = []
        self.last_trace = {
            "requested_route": "plan",
            "route": "plan",
            "route_source": "rule",
            "matched_routes": ["plan"],
            "reason": "single specialized route matched keywords",
            "confidence": 0.92,
            "signals": {
                "input_length": 8,
                "matched_keywords": {"plan": ["计划"]},
                "follow_up_keywords": [],
                "used_llm": False,
            },
            "llm_route": None,
            "follow_up": False,
            "fallback_route": None,
            "errors": [],
        }

    def run(self, input_text: str) -> str:
        self._history.append(Message(input_text, "user"))
        self._history.append(Message("ok", "assistant", metadata={"route": "plan"}))
        return "ok"

    def stream_run(self, input_text: str):  # noqa: ANN001, ANN201
        yield self.run(input_text)

    def get_history(self) -> list[Message]:
        return list(self._history)

    def replace_history(self, history: list[Message]) -> None:
        self._history = list(history)

    def clear_history(self) -> None:
        self._history.clear()


def build_decision(route: str, **overrides) -> IntentDecision:
    payload = {
        "requested_route": route,
        "route": route,
        "source": "rule",
        "matched_routes": [route] if route != "simple" else [],
        "recent_route": None,
        "follow_up": False,
        "reason": "test decision",
        "confidence": 0.9,
        "signals": {"used_llm": False},
        "llm_route": None,
        "fallback_route": None,
        "errors": [],
    }
    payload.update(overrides)
    return IntentDecision(**payload)


def test_intent_classifier_defaults_to_simple_for_plain_request() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)

    decision = classifier.classify("你好", [])

    assert decision.route == "simple"
    assert decision.source == "default"
    assert decision.signals["used_llm"] is False


def test_intent_classifier_routes_react_from_keywords() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)

    decision = classifier.classify("请帮我搜索一下文档", [])

    assert decision.route == "react"
    assert decision.source == "rule"
    assert decision.matched_routes == ["react"]
    assert decision.signals["matched_keywords"] == {"react": ["搜索"]}


def test_intent_classifier_routes_plan_from_keywords() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)

    decision = classifier.classify("帮我做一个实现计划，并拆解步骤", [])

    assert decision.route == "plan"
    assert decision.source == "rule"
    assert decision.matched_routes == ["plan"]


def test_intent_classifier_routes_learning_path_to_plan() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)

    decision = classifier.classify("写一个agent意图识别的学习路径", [])

    assert decision.route == "plan"
    assert decision.source == "rule"
    assert decision.signals["matched_keywords"] == {"plan": ["学习路径"]}


def test_intent_classifier_reuses_recent_route_for_follow_up() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)
    history = [
        Message("请先搜索文档", "user"),
        Message("我找到了一些结果", "assistant", metadata={"route": "react"}),
    ]

    decision = classifier.classify("继续", history)

    assert decision.route == "react"
    assert decision.source == "history"
    assert decision.follow_up is True
    assert decision.recent_route == "react"


def test_intent_classifier_uses_llm_for_conflicting_routes() -> None:
    classifier = IntentClassifier(StubLLM(["plan"]))

    decision = classifier.classify("先搜索资料，再给我一个计划", [])

    assert decision.route == "plan"
    assert decision.source == "llm_fallback"
    assert decision.llm_route == "plan"
    assert decision.signals["used_llm"] is True


def test_intent_classifier_uses_llm_for_long_unmatched_request() -> None:
    classifier = IntentClassifier(StubLLM(["react"]))

    decision = classifier.classify("我需要你整理最近的公开资料并给出一个事实性回答", [])

    assert decision.route == "react"
    assert decision.source == "llm_classify"
    assert decision.llm_route == "react"


def test_intent_classifier_falls_back_to_simple_when_llm_output_is_invalid() -> None:
    classifier = IntentClassifier(StubLLM(["not json at all"]))

    decision = classifier.classify("这是一段比较长但没有明显关键词的请求内容", [])

    assert decision.route == "simple"
    assert decision.source == "llm_default_after_error"
    assert decision.errors


def test_intent_classifier_recovers_route_from_non_json_llm_output() -> None:
    classifier = IntentClassifier(StubLLM(["plan"]))

    decision = classifier.classify("请给我一个较完整的实现思路说明", [])

    assert decision.route == "plan"
    assert decision.source == "llm_classify"
    assert decision.signals["llm_parse_mode"] == "token"
    assert decision.errors == []


def test_intent_classifier_accepts_legacy_json_output() -> None:
    classifier = IntentClassifier(
        StubLLM(['{"route":"react","reason":"needs external retrieval","confidence":0.73}'])
    )

    decision = classifier.classify("我需要你整理最近的公开资料并给出一个事实性回答", [])

    assert decision.route == "react"
    assert decision.source == "llm_classify"
    assert decision.signals["llm_parse_mode"] == "json"


def test_orchestrator_uses_classifier_decision_for_plan_route() -> None:
    agent = OrchestratorAgent(
        name="test-agent",
        llm=StubLLM(),
        intent_classifier=StaticClassifier(build_decision("plan")),
    )

    reply = agent.run("帮我规划一下实现步骤")

    assert reply == "completed step"
    assert agent.last_trace["route"] == "plan"
    assert agent.last_trace["child_agent"] == "PlanAndSolveAgent"
    assert agent.last_trace["requested_route"] == "plan"


def test_orchestrator_falls_back_to_simple_when_react_has_no_tools() -> None:
    agent = OrchestratorAgent(
        name="test-agent",
        llm=StubLLM(),
        intent_classifier=StaticClassifier(build_decision("react")),
        tool_registry=None,
    )

    reply = agent.run("请搜索一下")

    assert reply == "simple reply"
    assert agent.last_trace["requested_route"] == "react"
    assert agent.last_trace["route"] == "simple"
    assert agent.last_trace["fallback_route"] == "simple"
    assert agent.last_trace["child_agent"] == "MySimpleAgent"


def test_api_chat_and_session_trace_include_intent_fields() -> None:
    app = create_app(agent_factory=lambda _: FakeWebAgent())
    client = TestClient(app)

    chat_response = client.post(
        "/api/chat",
        json={"sessionId": "session-1", "message": "帮我做个计划", "stream": False},
    )
    session_response = client.get("/api/sessions/session-1")

    assert chat_response.status_code == 200
    assert session_response.status_code == 200

    chat_trace = chat_response.json()["trace"]
    session_trace = session_response.json()["trace"]

    assert chat_trace["confidence"] == 0.92
    assert chat_trace["signals"]["matched_keywords"] == {"plan": ["计划"]}
    assert chat_trace["reason"] == "single specialized route matched keywords"
    assert session_trace["confidence"] == 0.92
    assert session_trace["signals"]["used_llm"] is False


def test_keyword_word_boundary_prevents_substring_match() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)

    decision = classifier.classify("I love computer science and footsteps", [])

    assert decision.route == "simple"
    assert decision.matched_routes == []


def test_keyword_word_boundary_allows_exact_word() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)

    decision = classifier.classify("please find the document for me", [])

    assert decision.route == "react"
    assert "find" in decision.signals["matched_keywords"]["react"]


def test_follow_up_with_route_keyword_prefers_keyword_route() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)
    history = [
        Message("你好", "user"),
        Message("你好！", "assistant", metadata={"route": "simple"}),
    ]

    decision = classifier.classify("继续，帮我搜索天气", history)

    assert decision.route == "react"
    assert decision.follow_up is False


def test_multi_route_conflict_uses_heuristic_when_llm_disabled() -> None:
    classifier = IntentClassifier(StubLLM(), enable_llm_fallback=False)

    decision = classifier.classify("搜索资料然后做一个计划和步骤", [])

    assert decision.route in ("react", "plan")
    assert decision.source == "heuristic"
    assert decision.confidence == 0.65
