"""Rule-based multi-dimensional scoring for context artifacts."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Iterable

from .models import ContextArtifact, ContextRequest, ContextRoute


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_\-\u4e00-\u9fff]+")


class MultiDimScorer:
    """Score artifacts across multiple prompt-context dimensions."""

    def __init__(
        self,
        *,
        relevance_weight: float = 0.35,
        recency_weight: float = 0.15,
        causality_weight: float = 0.15,
        credibility_weight: float = 0.15,
        scarcity_weight: float = 0.10,
        task_dependency_weight: float = 0.10,
        recency_half_life_hours: float = 72.0,
    ) -> None:
        self.default_weights = {
            "relevance": relevance_weight,
            "recency": recency_weight,
            "causality": causality_weight,
            "credibility": credibility_weight,
            "scarcity": scarcity_weight,
            "task_dependency": task_dependency_weight,
        }
        self.recency_half_life_hours = max(float(recency_half_life_hours), 1.0)

    def score(
        self,
        request: ContextRequest,
        route: ContextRoute,
        artifacts: Iterable[ContextArtifact],
    ) -> list[ContextArtifact]:
        """Score and sort context artifacts."""
        scored = list(artifacts)
        query_tokens = self._tokenize(request.query)
        step_tokens = self._tokenize(request.current_step or "")
        duplicate_groups: dict[str, list[ContextArtifact]] = defaultdict(list)
        weights = dict(self.default_weights)
        weights.update(route.score_weights or {})

        for artifact in scored:
            duplicate_groups[artifact.dedupe_key()].append(artifact)
            artifact.scores = {
                "relevance": self._relevance(query_tokens, artifact),
                "recency": self._recency(artifact),
                "causality": self._causality(artifact),
                "credibility": self._credibility(artifact),
                "task_dependency": self._task_dependency(route, artifact, query_tokens, step_tokens),
                "scarcity": 1.0,
            }

        for duplicates in duplicate_groups.values():
            duplicates.sort(
                key=lambda artifact: (
                    artifact.scores["relevance"],
                    artifact.scores["credibility"],
                    artifact.base_score,
                    len(artifact.text),
                ),
                reverse=True,
            )
            for index, artifact in enumerate(duplicates):
                artifact.scores["scarcity"] = 1.0 if index == 0 else 0.35

        for artifact in scored:
            weighted = sum(
                weights[name] * value for name, value in artifact.scores.items()
            )
            priority_bonus = max(0, 7 - artifact.priority) * 0.01
            section_bias = float((route.section_biases or {}).get(artifact.section, 0.0))
            artifact.total_score = (
                weighted
                + priority_bonus
                + section_bias
                + self._metadata_adjustment(artifact)
            )

        scored.sort(key=lambda artifact: (artifact.total_score, artifact.base_score), reverse=True)
        return scored

    def _relevance(self, query_tokens: set[str], artifact: ContextArtifact) -> float:
        if not query_tokens:
            return 0.5
        artifact_tokens = self._tokenize(
            " ".join(
                [
                    artifact.summary,
                    artifact.content,
                    " ".join(str(tag) for tag in artifact.metadata.get("tags", [])),
                ]
            )
        )
        if not artifact_tokens:
            return 0.0
        overlap = len(query_tokens & artifact_tokens)
        overlap_score = overlap / max(len(query_tokens), 1)
        base_bonus = min(max(artifact.base_score, 0.0), 3.0) / 3.0
        return min(1.0, overlap_score * 0.8 + base_bonus * 0.2)

    def _recency(self, artifact: ContextArtifact) -> float:
        updated_at = artifact.updated_at or artifact.created_at
        if updated_at is None:
            return 0.5

        if updated_at.tzinfo is None:
            updated = updated_at.replace(tzinfo=timezone.utc)
        else:
            updated = updated_at.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        age_hours = max((now - updated).total_seconds(), 0.0) / 3600.0
        half_life_hours = self.recency_half_life_hours
        floor = 0.15
        if age_hours <= 0:
            return 1.0
        decay = 0.5 ** (age_hours / half_life_hours)
        return max(floor, min(1.0, decay))

    def _causality(self, artifact: ContextArtifact) -> float:
        metadata = artifact.metadata or {}
        score = 0.2
        if metadata.get("kind") in {"turn", "tool_result", "working_consolidation"}:
            score += 0.25
        if metadata.get("source_ids"):
            score += 0.25
        if metadata.get("depends_on") or metadata.get("step"):
            score += 0.20
        if artifact.section == "Trace":
            score += 0.10
        return min(score, 1.0)

    def _credibility(self, artifact: ContextArtifact) -> float:
        metadata = artifact.metadata or {}
        explicit_confidence = metadata.get("confidence")
        if explicit_confidence is not None:
            try:
                return max(0.0, min(float(explicit_confidence), 1.0))
            except (TypeError, ValueError):
                pass
        mapping = {
            "tool": 0.96,
            "semantic": 0.92,
            "tool_catalog": 0.82,
            "external_store": 0.78,
            "perceptual": 0.72,
            "episodic": 0.75,
            "working": 0.58,
            "conversation": 0.45,
            "user": 0.62,
            "assistant": 0.40,
        }
        score = mapping.get(artifact.source_type, 0.50)
        if metadata.get("verified") is True:
            score += 0.08
        if metadata.get("source_ref"):
            score += 0.03
        return min(score, 1.0)

    def _metadata_adjustment(self, artifact: ContextArtifact) -> float:
        metadata = artifact.metadata or {}
        adjustment = 0.0

        status_penalties = {
            "stale": -0.15,
            "contradicted": -0.35,
            "archived": -0.50,
        }
        status = str(metadata.get("status", "")).strip().lower()
        adjustment += status_penalties.get(status, 0.0)

        access_count = metadata.get("access_count", 0)
        try:
            adjustment += min(max(int(access_count), 0), 5) * 0.03
        except (TypeError, ValueError):
            pass

        if artifact.section in {"State", "Evidence"}:
            stability = str(metadata.get("stability", "")).strip().lower()
            if stability == "high":
                adjustment += 0.05

        return adjustment

    def _task_dependency(
        self,
        route: ContextRoute,
        artifact: ContextArtifact,
        query_tokens: set[str],
        step_tokens: set[str],
    ) -> float:
        text = " ".join(
            [
                artifact.text,
                str(artifact.metadata.get("kind", "")),
                str(artifact.metadata.get("step", "")),
                " ".join(str(tag) for tag in artifact.metadata.get("tags", [])),
            ]
        )
        artifact_tokens = self._tokenize(text)
        if not artifact_tokens:
            return 0.0

        route_task_tokens = {
            token
            for keyword in route.task_keywords
            for token in self._tokenize(keyword)
        }
        route_trace_tokens = {
            token
            for keyword in route.trace_keywords
            for token in self._tokenize(keyword)
        }
        task_overlap = len(artifact_tokens & (route_task_tokens | query_tokens))
        trace_overlap = len(artifact_tokens & route_trace_tokens)
        step_overlap = len(artifact_tokens & step_tokens)

        task_score = task_overlap / max(len(route_task_tokens | query_tokens), 1)
        trace_score = trace_overlap / max(len(route_trace_tokens), 1) if route_trace_tokens else 0.0
        step_score = step_overlap / max(len(step_tokens), 1) if step_tokens else 0.0

        exact_step = 0.0
        step_text = " ".join(sorted(step_tokens))
        if step_text and step_text in " ".join(sorted(artifact_tokens)):
            exact_step = 0.2

        metadata_bonus = 0.0
        if artifact.metadata.get("step"):
            metadata_bonus += 0.1
        if artifact.metadata.get("depends_on"):
            metadata_bonus += 0.1

        return min(1.0, task_score * 0.45 + trace_score * 0.15 + step_score * 0.30 + exact_step + metadata_bonus)

    def _tokenize(self, text: str) -> set[str]:
        return {token.lower() for token in TOKEN_PATTERN.findall(text or "") if token}
