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
from .my_simple_agent import MySimpleAgent
from .plan_solve_agent import PlanAndSolveAgent
from .react_agent import ReActAgent
from .reflection_agent import ReflectionAgent

logger = logging.getLogger(__name__)

FOLLOW_UP_KEYWORDS = {
    "continue",
    "go on",
    "next step",
    "keep going",
    "continue this",
    "继续",
    "接着",
    "下一步",
}

DEFAULT_ROUTE_KEYWORDS: dict[str, list[str]] = {
    "react": [
        "search",
        "look up",
        "find",
        "calculate",
        "compute",
        "retrieve",
        "use tool",
        "web",
        "rag",
        "\u641c\u7d22",
        "\u67e5\u627e",
        "\u8ba1\u7b97",
        "\u68c0\u7d22",
        "\u5de5\u5177",
    ],
    "plan": [
        "plan",
        "steps",
        "roadmap",
        "strategy",
        "break down",
        "implementation plan",
        "todo",
        "\u8ba1\u5212",
        "\u6b65\u9aa4",
        "\u65b9\u6848",
        "\u62c6\u89e3",
    ],
}

VALID_ROUTES = {"simple", "react", "plan"}
DEFAULT_TRACE_WINDOW = 6
LLM_CLASSIFY_MIN_LENGTH = 15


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

    def _matches_keywords(self, input_text: str, keywords: list[str]) -> bool:
        haystack = input_text.casefold()
        return any(keyword.casefold() in haystack for keyword in keywords)

    def _recent_route(self) -> Optional[str]:
        for message in reversed(self._history):
            if message.role != "assistant":
                continue
            route = str(message.metadata.get("route", "")).strip().lower()
            if route in VALID_ROUTES:
                return route
        return None

    def _recent_history_text(self, limit: int = DEFAULT_TRACE_WINDOW) -> str:
        recent_messages = self._history[-limit:]
        if not recent_messages:
            return "None"
        return "\n".join(f"{message.role}: {message.content}" for message in recent_messages)

    def _looks_like_follow_up(self, input_text: str) -> bool:
        haystack = input_text.casefold()
        return any(keyword.casefold() in haystack for keyword in FOLLOW_UP_KEYWORDS)

    def _classify_route_with_llm(
        self,
        input_text: str,
        *,
        candidates: list[str],
        recent_route: Optional[str],
    ) -> Optional[str]:
        if not self.enable_llm_fallback:
            return None

        candidate_text = ", ".join(candidates) if candidates else "simple, react, plan"
        recent_route_text = recent_route or "none"
        prompt = (
            "Choose the best route for the user's latest request.\n"
            "Available routes:\n"
            "- simple: direct answer or ordinary conversation\n"
            "- react: tool use, search, retrieval, calculation, or action-oriented tasks\n"
            "- plan: explicit planning, decomposition, roadmap, or multi-step execution\n\n"
            f"Candidate routes: {candidate_text}\n"
            f"Most recent route: {recent_route_text}\n"
            f"Recent conversation:\n{self._recent_history_text()}\n\n"
            f"Latest user request:\n{input_text}\n\n"
            "Return exactly one token: simple, react, or plan."
        )
        response = self.llm.invoke(
            [{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=8,
        )
        if not response:
            return None
        token = response.strip().split()[0].lower().strip("`.,:;!?")
        return token if token in VALID_ROUTES else None

    def _select_route(self, input_text: str) -> dict[str, Any]:
        matches = [
            route_name
            for route_name in ("react", "plan")
            if self._matches_keywords(input_text, self.route_keywords.get(route_name, []))
        ]
        recent_route = self._recent_route()
        follow_up = self._looks_like_follow_up(input_text)

        if follow_up and recent_route in VALID_ROUTES:
            return {
                "requested_route": recent_route,
                "route": recent_route,
                "source": "history",
                "matched_routes": matches,
                "recent_route": recent_route,
                "llm_route": None,
                "follow_up": True,
                "reason": "follow-up request reused the most recent route",
            }

        if len(matches) == 1:
            return {
                "requested_route": matches[0],
                "route": matches[0],
                "source": "rule",
                "matched_routes": matches,
                "recent_route": recent_route,
                "llm_route": None,
                "follow_up": follow_up,
                "reason": "single keyword route match",
            }

        if len(matches) > 1:
            llm_route = self._classify_route_with_llm(
                input_text,
                candidates=matches + ["simple"],
                recent_route=recent_route,
            )
            if llm_route:
                return {
                    "requested_route": llm_route,
                    "route": llm_route,
                    "source": "llm_fallback",
                    "matched_routes": matches,
                    "recent_route": recent_route,
                    "llm_route": llm_route,
                    "follow_up": follow_up,
                    "reason": "multiple keyword matches required LLM disambiguation",
                }

        if len(input_text) >= LLM_CLASSIFY_MIN_LENGTH:
            llm_route = self._classify_route_with_llm(
                input_text,
                candidates=["simple", "react", "plan"],
                recent_route=recent_route,
            )
            if llm_route and llm_route != "simple":
                return {
                    "requested_route": llm_route,
                    "route": llm_route,
                    "source": "llm_classify",
                    "matched_routes": matches,
                    "recent_route": recent_route,
                    "llm_route": llm_route,
                    "follow_up": follow_up,
                    "reason": "no keyword match but LLM classified a specialized route",
                }

        return {
            "requested_route": "simple",
            "route": "simple",
            "source": "default",
            "matched_routes": matches,
            "recent_route": recent_route,
            "llm_route": None,
            "follow_up": follow_up,
            "reason": "no unambiguous specialized route matched",
        }

    def _copy_history_to_child(self, child: Agent) -> None:
        child._history = list(self._history)  # type: ignore[attr-defined]

    def _resolve_child(self, route_info: dict[str, Any]) -> tuple[Agent, dict[str, Any]]:
        requested_route = str(route_info["route"])
        resolved_route = requested_route
        child: Agent

        if requested_route == "react" and self.tool_registry is None:
            resolved_route = "simple"
            child = self.simple_agent
            route_info["reason"] = f"{route_info['reason']}; react requested without tool registry, fell back to simple"
        elif requested_route == "react":
            child = self.react_agent
        elif requested_route == "plan":
            child = self.plan_agent
        else:
            child = self.simple_agent

        route_info["route"] = resolved_route
        route_info["child_agent"] = child.__class__.__name__
        route_info["fallback_route"] = resolved_route if resolved_route != requested_route else None
        return child, route_info

    def _build_trace(self, input_text: str, route_info: dict[str, Any]) -> dict[str, Any]:
        return {
            "input_text": input_text,
            "requested_route": route_info.get("requested_route"),
            "route": route_info.get("route"),
            "route_source": route_info.get("source"),
            "matched_routes": list(route_info.get("matched_routes", [])),
            "recent_route": route_info.get("recent_route"),
            "llm_route": route_info.get("llm_route"),
            "follow_up": bool(route_info.get("follow_up")),
            "reason": route_info.get("reason"),
            "child_agent": route_info.get("child_agent"),
            "fallback_route": route_info.get("fallback_route"),
            "reflection_applied": False,
            "duration_ms": 0.0,
            "errors": [],
        }

    def _slim_metadata(self, trace: dict[str, Any]) -> dict[str, Any]:
        return {
            "route": trace.get("route"),
            "route_source": trace.get("route_source"),
            "child_agent": trace.get("child_agent"),
            "reflection_applied": trace.get("reflection_applied", False),
            "duration_ms": trace.get("duration_ms", 0.0),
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

        self._copy_history_to_child(self.simple_agent)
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

    def _apply_reflection(self, input_text: str, primary_response: str, trace: dict[str, Any], **kwargs: Any) -> str:
        if not self.enable_reflection:
            return primary_response

        self._copy_history_to_child(self.reflection_agent)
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
        route_info = self._select_route(input_text)
        child, route_info = self._resolve_child(route_info)
        trace = self._build_trace(input_text, route_info)
        start = perf_counter()

        logger.info(
            "OrchestratorAgent route selected: route=%s source=%s child=%s matched=%s",
            trace["route"],
            trace["route_source"],
            trace["child_agent"],
            trace["matched_routes"],
        )

        self._copy_history_to_child(child)
        try:
            primary_response = self._run_child(child, input_text, **kwargs)
        except Exception as exc:
            primary_response = self._recover_from_child_failure(child, input_text, trace, exc, **kwargs)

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
        route_info = self._select_route(input_text)
        child, route_info = self._resolve_child(route_info)

        # Reflection and non-streaming child strategies fall back to buffered execution.
        if self.enable_reflection or child is not self.simple_agent:
            final_response, trace = self._execute_turn(input_text, **kwargs)
            self._store_turn(input_text, final_response, trace)
            self._remember_turn(input_text, final_response)
            yield final_response
            return

        trace = self._build_trace(input_text, route_info)
        start = perf_counter()
        self._copy_history_to_child(child)

        chunks: list[str] = []
        try:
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
