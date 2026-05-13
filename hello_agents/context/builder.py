"""Main structured context builder implementation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Optional, Sequence

from .budget import BudgetGuard
from .models import ContextArtifact, ContextRequest, ContextResult
from .router import ContextRouter
from .scorer import MultiDimScorer
from .templates import build_empty_sections, render_sections
from ..core.message import Message
from ..memory.base import MemoryConfig, MemoryItem


class ContextBuilder:
    """Build stable, scored prompt context blocks."""

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self.router = ContextRouter()
        self.scorer = MultiDimScorer(
            relevance_weight=config.context_weight_relevance,
            recency_weight=config.context_weight_recency,
            causality_weight=config.context_weight_causality,
            credibility_weight=config.context_weight_credibility,
            scarcity_weight=config.context_weight_scarcity,
            task_dependency_weight=config.context_weight_task_dependency,
            recency_half_life_hours=config.episodic_recency_half_life_hours,
        )
        self.budget_guard = BudgetGuard(max_chars=config.context_max_chars)

    def build(self, request: ContextRequest) -> ContextResult:
        """Build a structured context result from the request."""
        route = self.router.route(request)
        sections = build_empty_sections()
        artifacts = self._gather_artifacts(request, route.section_priority)
        scored = self.scorer.score(request, route, artifacts)
        threshold = max(float(self.config.context_score_threshold), 0.0)
        top_k = max(int(self.config.context_top_k_per_section), 1)

        section_map = {section.name: section for section in sections}
        section_map["Goal"].lines = self._build_goal_lines(request)
        section_map["Task"].lines = [f"- {request.query.strip()}"]
        section_map["Output"].lines = self._build_output_lines(request)
        section_map["State"].lines = self._build_state_anchor_lines(request)

        grouped: dict[str, list[ContextArtifact]] = defaultdict(list)
        for artifact in scored:
            if artifact.total_score < threshold:
                continue
            grouped[artifact.section].append(artifact)

        for section_name in ("State", "Evidence", "Tools", "Trace"):
            selected = self._select_section_artifacts(grouped.get(section_name, []), top_k)
            section = section_map[section_name]
            existing_lines = list(section.lines)
            section.artifacts = selected
            section.lines = existing_lines + [self._artifact_to_line(artifact) for artifact in selected]

        result = ContextResult(sections=sections, route=route)
        result.rendered = render_sections(result.sections)
        return self.budget_guard.apply(result)

    def _gather_artifacts(
        self,
        request: ContextRequest,
        section_priority: Sequence[str],
    ) -> list[ContextArtifact]:
        priorities = {name: index for index, name in enumerate(section_priority, start=1)}
        artifacts: list[ContextArtifact] = []

        artifacts.extend(
            self._memory_artifacts(request.working_memories, "State", priorities)
        )
        artifacts.extend(
            self._memory_artifacts(request.user_profile_memories, "State", priorities)
        )
        artifacts.extend(
            self._memory_artifacts(request.episodic_memories, "Evidence", priorities)
        )
        artifacts.extend(
            self._memory_artifacts(request.semantic_memories, "Evidence", priorities)
        )
        artifacts.extend(
            self._memory_artifacts(request.perceptual_memories, "Evidence", priorities)
        )
        artifacts.extend(
            self._history_artifacts(request.history, priorities)
        )
        artifacts.extend(
            self._tool_artifacts(request.tool_descriptions, priorities)
        )
        artifacts.extend(
            self._external_evidence_artifacts(request.external_evidence, priorities)
        )
        return artifacts

    def _memory_artifacts(
        self,
        items: Sequence[MemoryItem],
        section: str,
        priorities: dict[str, int],
    ) -> list[ContextArtifact]:
        artifacts = [ContextArtifact.from_memory_item(item, section=section) for item in items]
        for artifact in artifacts:
            artifact.priority = priorities.get(section, len(priorities) + 1)
            artifact.metadata.setdefault("tags", [])
            if self._is_user_profile_artifact(artifact):
                artifact.metadata.setdefault("subject", "user")
                artifact.metadata.setdefault("stability", "high")
                artifact.base_score = max(artifact.base_score, 1.0)
        return artifacts

    def _history_artifacts(
        self,
        history: Sequence[Message],
        priorities: dict[str, int],
    ) -> list[ContextArtifact]:
        artifacts: list[ContextArtifact] = []
        recent_history = list(history)[-6:]
        for index, message in enumerate(recent_history, start=1):
            section = "Trace"
            content = f"{message.role}: {message.content}"
            artifacts.append(
                ContextArtifact(
                    content=content,
                    summary=content[:200],
                    section=section,
                    source_type=message.role,
                    metadata={"kind": "history_message", "trace_index": index, **message.metadata},
                    created_at=message.timestamp,
                    updated_at=message.timestamp,
                    priority=priorities.get(section, len(priorities) + 1),
                )
            )
        return artifacts

    def _tool_artifacts(
        self,
        tool_descriptions: Sequence[str],
        priorities: dict[str, int],
    ) -> list[ContextArtifact]:
        artifacts: list[ContextArtifact] = []
        for description in tool_descriptions:
            text = str(description).strip()
            if not text:
                continue
            artifacts.append(
                ContextArtifact(
                    content=text,
                    summary=text,
                    section="Tools",
                    source_type="tool_catalog",
                    priority=priorities.get("Tools", len(priorities) + 1),
                )
            )
        return artifacts

    def _external_evidence_artifacts(
        self,
        evidence: Sequence[Any],
        priorities: dict[str, int],
    ) -> list[ContextArtifact]:
        artifacts: list[ContextArtifact] = []
        for item in evidence:
            normalized = self._normalize_external_item(item)
            if normalized is None:
                continue
            normalized.priority = priorities.get("Evidence", len(priorities) + 1)
            artifacts.append(normalized)
        return artifacts

    def _normalize_external_item(self, item: Any) -> Optional[ContextArtifact]:
        if isinstance(item, ContextArtifact):
            return item
        if isinstance(item, dict):
            content = str(item.get("content") or item.get("summary") or "").strip()
            if not content:
                return None
            return ContextArtifact(
                content=content,
                summary=str(item.get("summary") or ""),
                section="Evidence",
                source_type=str(item.get("source_type") or "external_store"),
                metadata=dict(item.get("metadata") or {}),
                base_score=float(item.get("score") or 0.0),
            )
        text = str(item).strip()
        if not text:
            return None
        return ContextArtifact(
            content=text,
            summary=text,
            section="Evidence",
            source_type="external_store",
        )

    def _build_goal_lines(self, request: ContextRequest) -> list[str]:
        anchor = request.current_step.strip() if request.current_step else request.query.strip()
        goal = "Help the agent answer the user's latest request accurately and efficiently."
        if request.agent_kind and request.agent_kind.lower() == "planandsolveagent":
            goal = "Complete the user's request by following a clear plan and preserving useful execution state."
        elif request.agent_kind and request.agent_kind.lower() == "reflectionagent":
            goal = "Improve answer quality by preserving relevant state and prior reasoning."
        elif request.agent_kind and request.agent_kind.lower() == "reactagent":
            goal = "Use available evidence and tools to progress toward the user's request."
        return [f"- Goal Anchor: {anchor}", f"- {goal}"]

    def _build_state_anchor_lines(self, request: ContextRequest) -> list[str]:
        anchor = request.current_step.strip() if request.current_step else request.query.strip()
        lines = [f"- Goal Anchor: {anchor}"]
        if request.current_step:
            lines.append(f"- Current Step: {request.current_step.strip()}")
        return lines

    def _build_output_lines(self, request: ContextRequest) -> list[str]:
        lines = ["- Return a direct, grounded response to the latest user request."]
        if request.agent_kind and request.agent_kind.lower() == "planandsolveagent":
            lines[0] = "- Return the best current execution result for the plan."
        elif request.agent_kind and request.agent_kind.lower() == "reflectionagent":
            lines[0] = "- Return the refined answer after considering prior attempts and feedback."
        elif request.agent_kind and request.agent_kind.lower() == "reactagent":
            lines[0] = "- Return the next best answer using available evidence and tools."
        return lines

    def _artifact_to_line(self, artifact: ContextArtifact) -> str:
        text = artifact.text
        if artifact.section == "Tools":
            return f"- {text}"
        if artifact.section == "Trace":
            return f"- {text[:240]}"
        if artifact.section == "State" and self._is_user_profile_artifact(artifact):
            label = self._user_profile_label(artifact)
            return f"- [User {label}] {text[:240]}"
        return f"- [{artifact.source_type}] {text[:240]}"

    def _select_section_artifacts(
        self,
        artifacts: Sequence[ContextArtifact],
        top_k: int,
    ) -> list[ContextArtifact]:
        selected: list[ContextArtifact] = []
        seen_keys: set[str] = set()
        duplicates: list[ContextArtifact] = []

        for artifact in artifacts:
            key = artifact.dedupe_key()
            if key and key in seen_keys:
                duplicates.append(artifact)
                continue
            selected.append(artifact)
            if key:
                seen_keys.add(key)
            if len(selected) >= top_k:
                return selected

        for artifact in duplicates:
            selected.append(artifact)
            if len(selected) >= top_k:
                break
        return selected

    def _is_user_profile_artifact(self, artifact: ContextArtifact) -> bool:
        kind = str(artifact.metadata.get("kind", "")).strip()
        if kind in {"user_profile", "user_preference", "user_constraint", "user_goal"}:
            return True
        return str(artifact.metadata.get("subject", "")).strip() == "user"

    def _user_profile_label(self, artifact: ContextArtifact) -> str:
        kind = str(artifact.metadata.get("kind", "")).strip()
        mapping = {
            "user_profile": "Profile",
            "user_preference": "Preference",
            "user_constraint": "Constraint",
            "user_goal": "Goal",
        }
        return mapping.get(kind, "Memory")


def build_context_request(
    *,
    query: str,
    agent_name: Optional[str] = None,
    agent_kind: Optional[str] = None,
    system_prompt: Optional[str] = None,
    current_step: Optional[str] = None,
    history: Optional[Iterable[Message]] = None,
    working_memories: Optional[Sequence[MemoryItem]] = None,
    episodic_memories: Optional[Sequence[MemoryItem]] = None,
    semantic_memories: Optional[Sequence[MemoryItem]] = None,
    perceptual_memories: Optional[Sequence[MemoryItem]] = None,
    external_evidence: Optional[Sequence[Any]] = None,
    tool_descriptions: Optional[Sequence[str]] = None,
) -> ContextRequest:
    """Convenience factory for a normalized context request."""
    return ContextRequest(
        query=query,
        agent_name=agent_name,
        agent_kind=agent_kind,
        system_prompt=system_prompt,
        current_step=current_step,
        history=list(history or []),
        working_memories=list(working_memories or []),
        episodic_memories=list(episodic_memories or []),
        semantic_memories=list(semantic_memories or []),
        perceptual_memories=list(perceptual_memories or []),
        external_evidence=list(external_evidence or []),
        tool_descriptions=list(tool_descriptions or []),
    )
