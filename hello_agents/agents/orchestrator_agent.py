"""Top-level orchestrator that routes requests across agent strategies."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import Any, Iterator, Optional

from ..core.agent import Agent
from ..core.config import Config
from ..core.exceptions import AgentError
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
from ..memory.manager import MemoryManager
from ..tools.registry import ToolRegistry
from .intent_classifier import (
    DEFAULT_ROUTE_KEYWORDS,
    IntentClassifier,
    IntentDecision,
)
from .my_simple_agent import MySimpleAgent
from .plan_solve_agent import PlanAndSolveAgent
from .react_agent import ReActAgent
from .reflection_agent import ReflectionAgent

logger = logging.getLogger(__name__)


class OrchestratorAgent(Agent):
    """Route a request to the best strategy agent and optionally refine it."""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        tool_registry: Optional[ToolRegistry] = None,
        memory_manager: Optional[MemoryManager] = None,
        enable_reflection: bool = False,
        route_keywords: Optional[dict[str, list[str]]] = None,
        enable_llm_fallback: bool = True,
        react_max_steps: int = 5,
        simple_max_tool_iterations: int = 3,
        intent_classifier: Optional[IntentClassifier] = None,
    ) -> None:
        super().__init__(name=name, llm=llm, system_prompt=system_prompt, config=config)
        self.tool_registry = tool_registry
        self.memory_manager = memory_manager
        self.enable_reflection = enable_reflection
        self.enable_llm_fallback = enable_llm_fallback
        self.react_max_steps = react_max_steps
        self.simple_max_tool_iterations = simple_max_tool_iterations
        self.route_keywords = self._build_route_keywords(route_keywords)
        self.last_trace: dict[str, Any] = {}
        self.intent_classifier = intent_classifier or IntentClassifier(
            llm=llm,
            route_keywords=self.route_keywords,
            enable_llm_fallback=enable_llm_fallback,
        )

        self.simple_agent = MySimpleAgent(
            name=f"{name}-simple",
            llm=llm,
            system_prompt=system_prompt,
            config=self.config,
            tool_registry=tool_registry,
            memory_manager=memory_manager,
        )
        self.react_agent = ReActAgent(
            name=f"{name}-react",
            llm=llm,
            system_prompt=system_prompt,
            config=self.config,
            tool_registry=tool_registry,
            max_steps=react_max_steps,
        )
        self.plan_agent = PlanAndSolveAgent(
            name=f"{name}-plan",
            llm=llm,
            system_prompt=system_prompt,
            config=self.config,
        )
        self.reflection_agent = ReflectionAgent(
            name=f"{name}-reflection",
            llm=llm,
            system_prompt=system_prompt,
            config=self.config,
        )

    def _build_route_keywords(
        self,
        route_keywords: Optional[dict[str, list[str]]],
    ) -> dict[str, list[str]]:
        merged = {route: list(keywords) for route, keywords in DEFAULT_ROUTE_KEYWORDS.items()}
        if not route_keywords:
            return merged

        for route_name, keywords in route_keywords.items():
            merged[route_name] = list(keywords or [])
        return merged

    def _select_route(self, input_text: str) -> IntentDecision:
        return self.intent_classifier.classify(input_text, self._history)

    def _resolve_child(self, decision: IntentDecision) -> tuple[Agent, IntentDecision]:
        requested_route = decision.route
        resolved_route = requested_route
        child: Agent

        if requested_route == "react" and self.tool_registry is None:
            resolved_route = "simple"
            child = self.simple_agent
            decision.reason = (
                f"{decision.reason}; react requested without tool registry, fell back to simple"
            )
        elif requested_route == "react":
            child = self.react_agent
        elif requested_route == "plan":
            child = self.plan_agent
        else:
            child = self.simple_agent

        decision.route = resolved_route
        decision.fallback_route = resolved_route if resolved_route != requested_route else None
        return child, decision

    def _build_trace(self, input_text: str, decision: IntentDecision, child: Agent) -> dict[str, Any]:
        return {
            "input_text": input_text,
            "requested_route": decision.requested_route,
            "route": decision.route,
            "route_source": decision.source,
            "matched_routes": list(decision.matched_routes),
            "recent_route": decision.recent_route,
            "llm_route": decision.llm_route,
            "follow_up": decision.follow_up,
            "reason": decision.reason,
            "confidence": decision.confidence,
            "signals": dict(decision.signals),
            "child_agent": child.__class__.__name__,
            "fallback_route": decision.fallback_route,
            "reflection_applied": False,
            "duration_ms": 0.0,
            "errors": list(decision.errors),
            "memory_context_summary": [],
        }

    def _slim_metadata(self, trace: dict[str, Any]) -> dict[str, Any]:
        return {
            "route": trace.get("route"),
            "route_source": trace.get("route_source"),
            "child_agent": trace.get("child_agent"),
            "reflection_applied": trace.get("reflection_applied", False),
            "duration_ms": trace.get("duration_ms", 0.0),
            "memory_context_summary": list(trace.get("memory_context_summary", [])),
        }

    def _store_turn(self, input_text: str, response_text: str, trace: dict[str, Any]) -> None:
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(response_text, "assistant", metadata=self._slim_metadata(trace)))
        self._trim_history()

    def _remember_turn(self, input_text: str, final_response: str) -> None:
        if self.memory_manager is None:
            return
        try:
            self.memory_manager.remember_turn(
                input_text,
                final_response,
                history=self._history[:-2],
            )
        except Exception as exc:
            logger.warning("Memory writeback failed in OrchestratorAgent: %s", exc)

    def _run_child(self, child: Agent, input_text: str, **kwargs: Any) -> str:
        kwargs["parent_history"] = self._history
        if child is self.simple_agent:
            return child._generate_response(  # type: ignore[attr-defined]
                input_text,
                max_tool_iterations=self.simple_max_tool_iterations,
                **kwargs,
            )
        return child._generate_response(input_text, **kwargs)  # type: ignore[attr-defined]

    def _recover_from_child_failure(
        self,
        child: Agent,
        input_text: str,
        trace: dict[str, Any],
        exc: Exception,
        **kwargs: Any,
    ) -> str:
        message = f"{child.__class__.__name__} failed: {exc}"
        trace["errors"].append(message)
        logger.exception("Primary child agent failed in OrchestratorAgent")

        if child is self.simple_agent:
            raise AgentError(message) from exc

        trace["fallback_route"] = "simple"
        trace["route"] = "simple"
        trace["child_agent"] = self.simple_agent.__class__.__name__
        trace["reason"] = f"{trace['reason']}; primary child failed, fell back to simple"

        try:
            return self._run_child(self.simple_agent, input_text, **kwargs)
        except Exception as fallback_exc:
            fallback_message = f"Simple fallback failed: {fallback_exc}"
            trace["errors"].append(fallback_message)
            logger.exception("Simple fallback failed in OrchestratorAgent")
            raise AgentError(fallback_message) from fallback_exc

    def _apply_reflection(
        self,
        input_text: str,
        primary_response: str,
        trace: dict[str, Any],
        **kwargs: Any,
    ) -> str:
        if not self.enable_reflection:
            return primary_response

        try:
            refined = self.reflection_agent.refine(
                task=input_text,
                draft=primary_response,
                **kwargs,
            )
            trace["reflection_applied"] = True
            return refined
        except Exception as exc:
            trace["errors"].append(f"ReflectionAgent failed: {exc}")
            logger.exception("ReflectionAgent failed in OrchestratorAgent; returning primary response")
            return primary_response

    def _execute_turn(self, input_text: str, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        decision = self._select_route(input_text)
        child, decision = self._resolve_child(decision)
        trace = self._build_trace(input_text, decision, child)
        start = perf_counter()

        logger.info(
            "OrchestratorAgent route selected: route=%s source=%s child=%s matched=%s",
            trace["route"],
            trace["route_source"],
            trace["child_agent"],
            trace["matched_routes"],
        )

        try:
            primary_response = self._run_child(child, input_text, **kwargs)
        except Exception as exc:
            primary_response = self._recover_from_child_failure(child, input_text, trace, exc, **kwargs)

        trace["memory_context_summary"] = list(
            getattr(child, "last_memory_context_summary", []) or []
        )
        final_response = self._apply_reflection(input_text, primary_response, trace, **kwargs)
        trace["duration_ms"] = round((perf_counter() - start) * 1000, 3)
        self.last_trace = dict(trace)
        return final_response, trace

    def run(self, input_text: str, **kwargs: Any) -> str:
        final_response, trace = self._execute_turn(input_text, **kwargs)
        self._store_turn(input_text, final_response, trace)
        self._remember_turn(input_text, final_response)
        return final_response

    def stream_run(self, input_text: str, **kwargs: Any) -> Iterator[str]:
        decision = self._select_route(input_text)
        child, decision = self._resolve_child(decision)

        if self.enable_reflection or child is not self.simple_agent:
            final_response, trace = self._execute_turn(input_text, **kwargs)
            self._store_turn(input_text, final_response, trace)
            self._remember_turn(input_text, final_response)
            yield final_response
            return

        trace = self._build_trace(input_text, decision, child)
        start = perf_counter()

        chunks: list[str] = []
        try:
            kwargs["parent_history"] = self._history
            stream_response = child._stream_response(input_text, **kwargs)  # type: ignore[attr-defined]
            for chunk in stream_response:
                chunks.append(chunk)
                yield chunk
            final_response = "".join(chunks)
        except Exception as exc:
            final_response = self._recover_from_child_failure(child, input_text, trace, exc, **kwargs)
            yield final_response

        trace["duration_ms"] = round((perf_counter() - start) * 1000, 3)
        self.last_trace = dict(trace)
        self._store_turn(input_text, final_response, trace)
        self._remember_turn(input_text, final_response)
