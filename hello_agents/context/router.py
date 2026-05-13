"""Routing rules for structured context building."""

from __future__ import annotations

from .models import ContextRequest, ContextRoute


class ContextRouter:
    """Choose section priority and task hints from agent type."""

    def route(self, request: ContextRequest) -> ContextRoute:
        agent_kind = (request.agent_kind or request.agent_name or "agent").strip()
        normalized = agent_kind.lower()
        query_intent = (request.query_intent or "general").strip().lower()

        if normalized == "mysimpleagent":
            route = ContextRoute(
                agent_kind=agent_kind,
                section_priority=["Task", "Evidence", "State", "Output", "Tools", "Trace", "Goal"],
                task_keywords=["answer", "respond", "user", "request"],
                trace_keywords=["history", "memory", "recent"],
                score_weights={
                    "relevance": 0.38,
                    "recency": 0.12,
                    "causality": 0.12,
                    "credibility": 0.18,
                    "scarcity": 0.08,
                    "task_dependency": 0.12,
                },
                section_biases={"Evidence": 0.05, "Task": 0.03, "Goal": 0.02},
            )
            return self._apply_intent_biases(route, query_intent)
        if normalized == "planandsolveagent":
            route = ContextRoute(
                agent_kind=agent_kind,
                section_priority=["Goal", "Task", "State", "Trace", "Output", "Evidence", "Tools"],
                task_keywords=["plan", "step", "execute", "solve"],
                trace_keywords=["step", "result", "history"],
                score_weights={
                    "relevance": 0.27,
                    "recency": 0.18,
                    "causality": 0.16,
                    "credibility": 0.12,
                    "scarcity": 0.07,
                    "task_dependency": 0.20,
                },
                section_biases={"Goal": 0.08, "Trace": 0.05, "State": 0.03},
            )
            return self._apply_intent_biases(route, query_intent)
        if normalized == "reflectionagent":
            route = ContextRoute(
                agent_kind=agent_kind,
                section_priority=["Task", "State", "Trace", "Output", "Goal", "Evidence", "Tools"],
                task_keywords=["reflect", "feedback", "refine", "quality"],
                trace_keywords=["attempt", "feedback", "revision"],
                score_weights={
                    "relevance": 0.26,
                    "recency": 0.12,
                    "causality": 0.20,
                    "credibility": 0.22,
                    "scarcity": 0.08,
                    "task_dependency": 0.12,
                },
                section_biases={"Trace": 0.07, "State": 0.04, "Output": 0.02},
            )
            return self._apply_intent_biases(route, query_intent)
        if normalized == "reactagent":
            route = ContextRoute(
                agent_kind=agent_kind,
                section_priority=["Task", "Evidence", "Tools", "Trace", "Output", "State", "Goal"],
                task_keywords=["action", "tool", "observe", "react"],
                trace_keywords=["thought", "action", "observation"],
                score_weights={
                    "relevance": 0.32,
                    "recency": 0.12,
                    "causality": 0.15,
                    "credibility": 0.18,
                    "scarcity": 0.07,
                    "task_dependency": 0.16,
                },
                section_biases={"Tools": 0.06, "Evidence": 0.05, "Trace": 0.03},
            )
            return self._apply_intent_biases(route, query_intent)

        route = ContextRoute(
            agent_kind=agent_kind,
            section_priority=["Task", "Evidence", "State", "Output", "Tools", "Trace", "Goal"],
            task_keywords=["answer", "solve", "respond"],
            trace_keywords=["history", "recent", "trace"],
            score_weights={
                "relevance": 0.35,
                "recency": 0.15,
                "causality": 0.15,
                "credibility": 0.15,
                "scarcity": 0.10,
                "task_dependency": 0.10,
            },
            section_biases={"Evidence": 0.03, "Goal": 0.02},
        )
        return self._apply_intent_biases(route, query_intent)

    def _apply_intent_biases(
        self,
        route: ContextRoute,
        query_intent: str,
    ) -> ContextRoute:
        biases = dict(route.section_biases)
        if query_intent == "profile_lookup":
            biases["State"] = biases.get("State", 0.0) + 0.07
        elif query_intent == "task_continuation":
            biases["Trace"] = biases.get("Trace", 0.0) + 0.05
            biases["Evidence"] = biases.get("Evidence", 0.0) + 0.03
        elif query_intent == "history_lookup":
            biases["Trace"] = biases.get("Trace", 0.0) + 0.04
            biases["Evidence"] = biases.get("Evidence", 0.0) + 0.05
        route.section_biases = biases
        return route
