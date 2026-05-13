from __future__ import annotations

from hello_agents.agents.intent_classifier import IntentClassifier


class StubLLM:
    def __init__(self, classifier_responses: list[str] | None = None) -> None:
        self.classifier_responses = list(classifier_responses or [])

    def invoke(self, messages, temperature=None, max_tokens=None, **kwargs):  # noqa: ANN001, ANN201
        prompt = messages[-1]["content"]
        if "Valid outputs: simple, react, plan." in prompt:
            if self.classifier_responses:
                return self.classifier_responses.pop(0)
            return ""
        return "simple reply"


def test_intent_classifier_uses_semantic_fallback_for_retrieval_wording_after_llm_error() -> None:
    classifier = IntentClassifier(StubLLM([""]))

    decision = classifier.classify("我需要你整理最近的公开资料并给出事实性回答", [])

    assert decision.route == "react"
    assert decision.source == "heuristic_after_llm_error"
    assert decision.errors


def test_intent_classifier_uses_semantic_fallback_for_planning_wording_after_llm_error() -> None:
    classifier = IntentClassifier(StubLLM([""]))

    decision = classifier.classify("请帮我规划长期记忆的实现路线和里程碑", [])

    assert decision.route == "plan"
    assert decision.source == "heuristic_after_llm_error"
    assert decision.errors
