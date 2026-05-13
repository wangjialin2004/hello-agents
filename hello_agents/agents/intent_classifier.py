"""Intent classification for orchestrating agent routes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ..core.message import Message

VALID_ROUTES = ("simple", "react", "plan")
SPECIALIZED_ROUTES = ("react", "plan")
DEFAULT_TRACE_WINDOW = 6
LLM_CLASSIFY_MIN_LENGTH = 12
LLM_CLASSIFY_MAX_TOKENS = 64

FOLLOW_UP_KEYWORDS = {
    "continue",
    "go on",
    "next step",
    "keep going",
    "continue this",
    "follow up",
    "继续",
    "接着",
    "下一步",
    "然后呢",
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
        "搜索",
        "查找",
        "计算",
        "检索",
        "工具",
    ],
    "plan": [
        "plan",
        "steps",
        "roadmap",
        "learning path",
        "study plan",
        "strategy",
        "break down",
        "implementation plan",
        "todo",
        "计划",
        "步骤",
        "方案",
        "拆解",
        "学习路径",
        "路线图",
    ],
}


@dataclass
class IntentDecision:
    """Structured route decision for a user turn."""

    requested_route: str
    route: str
    source: str
    matched_routes: list[str]
    recent_route: str | None
    follow_up: bool
    reason: str
    confidence: float
    signals: dict[str, Any] = field(default_factory=dict)
    llm_route: str | None = None
    fallback_route: str | None = None
    errors: list[str] = field(default_factory=list)


class IntentClassifier:
    """Classify a user request into a routing strategy."""

    def __init__(
        self,
        llm: Any,
        *,
        route_keywords: Optional[dict[str, list[str]]] = None,
        enable_llm_fallback: bool = True,
        llm_classify_min_length: int = LLM_CLASSIFY_MIN_LENGTH,
    ) -> None:
        self.llm = llm
        self.enable_llm_fallback = enable_llm_fallback
        self.llm_classify_min_length = llm_classify_min_length
        self.route_keywords = self._build_route_keywords(route_keywords)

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

    def classify(self, input_text: str, history: list[Message]) -> IntentDecision:
        matched_keywords = self._collect_keyword_matches(input_text)
        matched_routes = [route for route in SPECIALIZED_ROUTES if matched_keywords.get(route)]
        follow_up_keywords = self._matched_follow_up_keywords(input_text)
        recent_route = self._recent_route(history)
        signals = {
            "input_length": len(input_text.strip()),
            "matched_keywords": matched_keywords,
            "follow_up_keywords": follow_up_keywords,
            "used_llm": False,
        }

        if follow_up_keywords and recent_route in VALID_ROUTES and not matched_routes:
            return IntentDecision(
                requested_route=recent_route,
                route=recent_route,
                source="history",
                matched_routes=matched_routes,
                recent_route=recent_route,
                follow_up=True,
                reason="follow-up request reused the most recent route",
                confidence=0.98,
                signals=signals,
            )

        if len(matched_routes) == 1:
            return IntentDecision(
                requested_route=matched_routes[0],
                route=matched_routes[0],
                source="rule",
                matched_routes=matched_routes,
                recent_route=recent_route,
                follow_up=False,
                reason="single specialized route matched keywords",
                confidence=0.92,
                signals=signals,
            )

        if len(matched_routes) > 1:
            llm_decision = self._classify_with_llm(
                input_text,
                history,
                signals=signals,
                recent_route=recent_route,
                candidates=list(matched_routes) + ["simple"],
                source="llm_fallback",
                reason="multiple specialized route matches required LLM disambiguation",
                matched_routes=matched_routes,
            )
            if llm_decision is not None:
                return llm_decision
            best = self._heuristic_pick(matched_routes, matched_keywords)
            return IntentDecision(
                requested_route=best,
                route=best,
                source="heuristic",
                matched_routes=matched_routes,
                recent_route=recent_route,
                follow_up=False,
                reason="LLM unavailable, picked route with most keyword matches",
                confidence=0.65,
                signals=signals,
            )

        if len(input_text.strip()) >= self.llm_classify_min_length:
            llm_decision = self._classify_with_llm(
                input_text,
                history,
                signals=signals,
                recent_route=recent_route,
                candidates=list(VALID_ROUTES),
                source="llm_classify",
                reason="no clear keyword winner, used LLM classification",
                matched_routes=matched_routes,
            )
            if llm_decision is not None:
                return llm_decision

        return IntentDecision(
            requested_route="simple",
            route="simple",
            source="default",
            matched_routes=matched_routes,
            recent_route=recent_route,
            follow_up=False,
            reason="no unambiguous specialized route matched",
            confidence=0.55,
            signals=signals,
        )

    def _collect_keyword_matches(self, input_text: str) -> dict[str, list[str]]:
        haystack = input_text.casefold()
        matches: dict[str, list[str]] = {}
        for route_name, keywords in self.route_keywords.items():
            matched = [kw for kw in keywords if self._keyword_in_text(kw, haystack)]
            if matched:
                matches[route_name] = matched
        return matches

    def _keyword_in_text(self, keyword: str, haystack: str) -> bool:
        if keyword.isascii():
            return bool(re.search(r"\b" + re.escape(keyword.casefold()) + r"\b", haystack))
        return keyword.casefold() in haystack

    def _heuristic_pick(
        self, matched_routes: list[str], matched_keywords: dict[str, list[str]]
    ) -> str:
        priority = ("plan", "react")
        best = matched_routes[0]
        best_count = len(matched_keywords.get(best, []))
        for route in matched_routes[1:]:
            count = len(matched_keywords.get(route, []))
            if count > best_count:
                best, best_count = route, count
            elif count == best_count:
                for p in priority:
                    if p in (best, route):
                        best = p
                        break
        return best

    def _matched_follow_up_keywords(self, input_text: str) -> list[str]:
        haystack = input_text.casefold()
        return [keyword for keyword in FOLLOW_UP_KEYWORDS if keyword.casefold() in haystack]

    def _recent_route(self, history: list[Message]) -> str | None:
        for message in reversed(history):
            if message.role != "assistant":
                continue
            route = str(message.metadata.get("route", "")).strip().lower()
            if route in VALID_ROUTES:
                return route
        return None

    def _recent_history_text(self, history: list[Message], limit: int = DEFAULT_TRACE_WINDOW) -> str:
        recent_messages = history[-limit:]
        if not recent_messages:
            return "None"
        return "\n".join(f"{message.role}: {message.content}" for message in recent_messages)

    def _classify_with_llm(
        self,
        input_text: str,
        history: list[Message],
        *,
        signals: dict[str, Any],
        recent_route: str | None,
        candidates: list[str],
        source: str,
        reason: str,
        matched_routes: list[str],
    ) -> IntentDecision | None:
        if not self.enable_llm_fallback:
            return None

        next_signals = dict(signals)
        next_signals["used_llm"] = True
        next_signals["llm_candidates"] = candidates
        parsed, error = self._invoke_llm_classifier(
            input_text,
            history,
            candidates=candidates,
            recent_route=recent_route,
        )
        if error is not None:
            heuristic_route, heuristic_reason, heuristic_confidence = self._semantic_fallback_route(
                input_text,
                recent_route=recent_route,
            )
            next_signals["llm_classifier_error"] = error
            return IntentDecision(
                requested_route=heuristic_route,
                route=heuristic_route,
                source="llm_default_after_error" if heuristic_route == "simple" else "heuristic_after_llm_error",
                matched_routes=matched_routes,
                recent_route=recent_route,
                follow_up=False,
                reason=heuristic_reason,
                confidence=heuristic_confidence,
                signals=next_signals,
                errors=[error],
            )

        assert parsed is not None
        next_signals["llm_reason"] = parsed["reason"]
        next_signals["llm_parse_mode"] = parsed["parse_mode"]
        if parsed.get("raw_preview"):
            next_signals["llm_raw_preview"] = parsed["raw_preview"]
        return IntentDecision(
            requested_route=parsed["route"],
            route=parsed["route"],
            source=source,
            matched_routes=matched_routes,
            recent_route=recent_route,
            follow_up=False,
            reason=reason,
            confidence=parsed["confidence"],
            signals=next_signals,
            llm_route=parsed["route"],
        )

    def _invoke_llm_classifier(
        self,
        input_text: str,
        history: list[Message],
        *,
        candidates: list[str],
        recent_route: str | None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        prompt = self._build_llm_prompt(
            input_text,
            history,
            candidates=candidates,
            recent_route=recent_route,
        )
        response = self.llm.invoke(
            [{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=LLM_CLASSIFY_MAX_TOKENS,
            allow_reasoning_fallback=True,
        )
        if not response:
            return None, "Intent classifier LLM returned an empty response."

        try:
            parsed = self._parse_llm_response(response)
            parsed["raw_preview"] = self._preview_text(response)
            return parsed, None
        except ValueError as exc:
            return None, (
                f"Intent classifier LLM returned an invalid route output: {exc}. "
                f"Raw preview: {self._preview_text(response)}"
            )

    def _build_llm_prompt(
        self,
        input_text: str,
        history: list[Message],
        *,
        candidates: list[str],
        recent_route: str | None,
    ) -> str:
        candidate_text = ", ".join(candidates)
        recent_route_text = recent_route or "none"
        return (
            "Choose the best route for the user's latest request.\n"
            "Available routes:\n"
            "- simple: direct answer or ordinary conversation\n"
            "- react: tool use, search, retrieval, calculation, or action-oriented tasks\n"
            "- plan: explicit planning, decomposition, roadmap, or multi-step execution\n\n"
            f"Candidate routes: {candidate_text}\n"
            f"Most recent route: {recent_route_text}\n"
            f"Recent conversation:\n{self._recent_history_text(history)}\n\n"
            f"Latest user request:\n{input_text}\n\n"
            "Return the route name only on the first line whenever possible.\n"
            "Return exactly one of: simple, react, plan.\n"
            "You may optionally return JSON: {\"route\": \"...\", \"reason\": \"...\", \"confidence\": 0.0-1.0}\n"
            "Valid outputs: simple, react, plan.\n"
            "Do not add markdown fences."
        )

    def _parse_llm_response(self, response: str) -> dict[str, Any]:
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

        route = self._extract_route_token(cleaned)
        if route is not None:
            return {
                "route": route,
                "reason": "Recovered route from minimal classifier output.",
                "confidence": 0.72,
                "parse_mode": "token",
            }

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end >= start:
            payload = json.loads(cleaned[start : end + 1])
            route = str(payload.get("route", "")).strip().lower()
            reason = str(payload.get("reason", "")).strip()
            confidence = payload.get("confidence")

            if route not in VALID_ROUTES:
                raise ValueError(f"invalid route '{route}'")
            if not reason:
                raise ValueError("reason must not be empty")

            try:
                numeric_confidence = float(confidence)
            except (TypeError, ValueError) as exc:
                raise ValueError("confidence must be numeric") from exc

            numeric_confidence = max(0.0, min(1.0, numeric_confidence))
            return {
                "route": route,
                "reason": reason,
                "confidence": numeric_confidence,
                "parse_mode": "json",
            }

        route = self._extract_route_from_text(cleaned)
        if route is None:
            raise ValueError("missing route token")

        return {
            "route": route,
            "reason": "Recovered route from non-JSON classifier output.",
            "confidence": 0.6,
            "parse_mode": "text_fallback",
        }

    def _extract_route_token(self, text: str) -> str | None:
        normalized = text.casefold().strip().strip("`.,:;!?\"'()[]{}")
        return normalized if normalized in VALID_ROUTES else None

    def _extract_route_from_text(self, text: str) -> str | None:
        normalized = text.casefold().strip()
        compact = "".join(char for char in normalized if char.isalpha())

        decision_matches = list(
            re.finditer(
                r"(?:best route|route|choose|chosen|select|selected|use|using|answer)\s*(?:is|:)?\s*(simple|react|plan)\b",
                normalized,
            )
        )
        if decision_matches:
            return str(decision_matches[-1].group(1))

        standalone_matches = [
            match.group(1)
            for match in re.finditer(r"\b(simple|react|plan)\b", normalized)
        ]
        if standalone_matches:
            unique_matches = list(dict.fromkeys(standalone_matches))
            if len(unique_matches) == 1:
                return unique_matches[0]

            tail_matches = [
                match.group(1)
                for match in re.finditer(r"\b(simple|react|plan)\b", normalized[-120:])
            ]
            if len(set(tail_matches)) == 1 and tail_matches:
                return tail_matches[-1]

        alias_map = {
            "simple": {
                "simple",
                "普通对话",
                "直接回答",
                "直接问答",
                "闲聊",
                "对话",
            },
            "react": {
                "react",
                "tool",
                "tools",
                "search",
                "retrieve",
                "calculation",
                "工具",
                "搜索",
                "检索",
                "计算",
            },
            "plan": {
                "plan",
                "planning",
                "roadmap",
                "steps",
                "multi-step",
                "学习路径",
                "计划",
                "步骤",
                "路线图",
                "拆解",
            },
        }

        if normalized in VALID_ROUTES:
            return normalized

        for route, aliases in alias_map.items():
            for alias in aliases:
                alias_text = alias.casefold()
                alias_compact = "".join(char for char in alias_text if char.isalpha())
                if alias_text and alias_text in normalized and len(normalized) <= 80:
                    return route
                if alias_compact and alias_compact == compact:
                    return route
        return None

    def _semantic_fallback_route(
        self,
        input_text: str,
        *,
        recent_route: str | None,
    ) -> tuple[str, str, float]:
        text = input_text.casefold()
        react_score = 0
        plan_score = 0

        react_phrases = (
            "latest",
            "recent",
            "today",
            "news",
            "public information",
            "public info",
            "facts",
            "factual",
            "research",
            "search",
            "look up",
            "find out",
            "资料",
            "公开资料",
            "最新",
            "最近",
            "新闻",
            "事实",
            "检索",
            "搜索",
            "查一下",
        )
        plan_phrases = (
            "outline",
            "milestones",
            "plan",
            "roadmap",
            "step by step",
            "steps",
            "break down",
            "strategy",
            "implementation plan",
            "todo",
            "规划",
            "计划",
            "步骤",
            "拆解",
            "方案",
            "路线",
        )

        for phrase in react_phrases:
            if phrase in text:
                react_score += 1
        for phrase in plan_phrases:
            if phrase in text:
                plan_score += 1

        if react_score == 0 and plan_score == 0 and recent_route in SPECIALIZED_ROUTES:
            return recent_route, "LLM classification failed, reused the most recent specialized route", 0.4
        if react_score > plan_score:
            return "react", "LLM classification failed, inferred react from retrieval-oriented wording", 0.42
        if plan_score > react_score:
            return "plan", "LLM classification failed, inferred plan from planning-oriented wording", 0.42
        if react_score and plan_score:
            return "plan", "LLM classification failed, preferred plan for mixed planning and research wording", 0.38
        return "simple", "LLM classification failed, defaulted to simple", 0.25

    def _preview_text(self, text: str, limit: int = 160) -> str:
        compact = " ".join(str(text).split())
        if len(compact) <= limit:
            return compact
        return compact[:limit].rstrip() + "..."
