"""Tests for structured context building."""

from __future__ import annotations

import sys
import unittest
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
project_root_str = str(PROJECT_ROOT)

if sys.path[0] != project_root_str:
    try:
        sys.path.remove(project_root_str)
    except ValueError:
        pass
    sys.path.insert(0, project_root_str)

from hello_agents.context import ContextBuilder, ContextRequest
from hello_agents.context.budget import BudgetGuard
from hello_agents.context.models import ContextArtifact, ContextResult, ContextSection
from hello_agents.context.router import ContextRouter
from hello_agents.context.scorer import MultiDimScorer
from hello_agents.core.config import Config
from hello_agents.core.message import Message
from hello_agents.memory.base import MemoryItem, utcnow
from hello_agents.memory.manager import MemoryManager


class DummyMemory:
    def __init__(self, memory_type: str) -> None:
        self.memory_type = memory_type

    def save(self, item: MemoryItem) -> MemoryItem:
        return item

    def recall(self, query: str, top_k: int | None = None) -> list[MemoryItem]:
        item = MemoryItem(
            memory_type=self.memory_type,  # type: ignore[arg-type]
            content=f"{self.memory_type}:{query}",
            summary=f"{self.memory_type} summary",
        )
        item.score = 0.8
        return [item]

    def recent(self, limit: int | None = None) -> list[MemoryItem]:
        return self.recall("recent", limit)

    def forget(self, memory_id: str) -> bool:
        return False

    def format_for_prompt(self, items):
        return "\n".join(item.summary for item in items)


class ContextBuilderTests(unittest.TestCase):
    def test_router_prefers_expected_sections_by_agent_type(self) -> None:
        router = ContextRouter()

        my_simple = router.route(ContextRequest(query="python", agent_kind="MySimpleAgent"))
        planner = router.route(ContextRequest(query="python", agent_kind="PlanAndSolveAgent"))
        reflector = router.route(ContextRequest(query="python", agent_kind="ReflectionAgent"))
        react = router.route(ContextRequest(query="python", agent_kind="ReActAgent"))

        self.assertEqual(my_simple.section_priority[:3], ["Task", "Evidence", "State"])
        self.assertEqual(planner.section_priority[:4], ["Goal", "Task", "State", "Trace"])
        self.assertEqual(reflector.section_priority[:4], ["Task", "State", "Trace", "Output"])
        self.assertEqual(react.section_priority[:5], ["Task", "Evidence", "Tools", "Trace", "Output"])
        self.assertGreater(planner.score_weights["task_dependency"], my_simple.score_weights["task_dependency"])
        self.assertGreater(react.section_biases["Tools"], 0.0)

    def test_multi_dim_scorer_prefers_relevant_recent_credible_artifact(self) -> None:
        scorer = MultiDimScorer()
        request = ContextRequest(query="python deployment", agent_kind="MySimpleAgent")
        route = ContextRouter().route(request)
        fresh_semantic = ContextArtifact(
            content="Python deployment checklist",
            summary="Python deployment checklist",
            section="Evidence",
            source_type="semantic",
            updated_at=utcnow(),
        )
        old_working = ContextArtifact(
            content="deployment notes",
            summary="deployment notes",
            section="Evidence",
            source_type="working",
            updated_at=utcnow() - timedelta(days=5),
        )

        scored = scorer.score(request, route, [old_working, fresh_semantic])

        self.assertIs(scored[0], fresh_semantic)
        self.assertGreater(scored[0].total_score, scored[1].total_score)

    def test_recency_decay_keeps_nonzero_floor_for_old_artifacts(self) -> None:
        scorer = MultiDimScorer()
        artifact = ContextArtifact(
            content="old but durable fact",
            summary="old but durable fact",
            section="Evidence",
            source_type="semantic",
            updated_at=utcnow() - timedelta(days=30),
        )

        score = scorer._recency(artifact)

        self.assertGreaterEqual(score, 0.15)
        self.assertLess(score, 0.5)

    def test_credibility_prefers_semantic_and_tools_over_raw_external(self) -> None:
        scorer = MultiDimScorer()
        semantic = ContextArtifact(content="fact", summary="fact", section="Evidence", source_type="semantic")
        external = ContextArtifact(content="fact", summary="fact", section="Evidence", source_type="external_store")
        tool = ContextArtifact(content="fact", summary="fact", section="Evidence", source_type="tool")

        self.assertGreater(scorer._credibility(tool), scorer._credibility(external))
        self.assertGreater(scorer._credibility(semantic), scorer._credibility(external))

    def test_task_dependency_uses_token_overlap_and_step_alignment(self) -> None:
        scorer = MultiDimScorer()
        request = ContextRequest(
            query="deploy python service",
            agent_kind="PlanAndSolveAgent",
            current_step="deploy service",
        )
        route = ContextRouter().route(request)
        matched = ContextArtifact(
            content="deploy service to production",
            summary="deploy service to production",
            section="Trace",
            source_type="episodic",
            metadata={"step": "deploy service"},
        )
        noisy = ContextArtifact(
            content="user requested a general response",
            summary="user requested a general response",
            section="Trace",
            source_type="episodic",
        )

        matched_score = scorer.score(request, route, [matched, noisy])[0]

        self.assertIs(matched_score, matched)
        self.assertGreater(matched.scores["task_dependency"], noisy.scores["task_dependency"])

    def test_budget_guard_trims_trace_before_required_sections(self) -> None:
        result = ContextResult(
            route=ContextRouter().route(ContextRequest(query="budget", agent_kind="MySimpleAgent")),
            sections=[
                ContextSection(name="Goal", lines=["- Keep the answer on track."]),
                ContextSection(name="Task", lines=["- budget question"]),
                ContextSection(name="State", lines=["- state " + ("x" * 120)]),
                ContextSection(name="Evidence", lines=["- evidence " + ("y" * 120)]),
                ContextSection(name="Tools", lines=["- calculator: simple math"]),
                ContextSection(name="Trace", lines=["- trace " + ("z" * 200)]),
                ContextSection(name="Output", lines=["- Return a direct answer."]),
            ],
        )

        guarded = BudgetGuard(max_chars=220).apply(result)

        self.assertIn("[Goal]", guarded.rendered)
        self.assertIn("[Task]", guarded.rendered)
        self.assertIn("[Output]", guarded.rendered)
        self.assertIn("[Trace]\n- None", guarded.rendered)

    def test_context_builder_renders_fixed_sections(self) -> None:
        builder = ContextBuilder(Config().to_memory_config())
        request = ContextRequest(
            query="What language do I like?",
            agent_kind="MySimpleAgent",
            history=[Message("What language do I like?", "user")],
            working_memories=[MemoryItem(memory_type="working", content="recent turn", summary="recent turn")],
            semantic_memories=[MemoryItem(memory_type="semantic", content="User likes Python", summary="User likes Python")],
            external_evidence=["Profile says Python is preferred."],
            tool_descriptions=["memory: Save and recall memories."],
        )

        rendered = builder.build(request).rendered

        for section_name in ("Goal", "Task", "State", "Evidence", "Tools", "Trace", "Output"):
            self.assertIn(f"[{section_name}]", rendered)
        self.assertIn("Goal Anchor: What language do I like?", rendered)
        self.assertIn("[semantic] User likes Python", rendered)
        self.assertIn("memory: Save and recall memories.", rendered)
        self.assertIn("user: What language do I like?", rendered)

    def test_context_builder_outputs_minimal_template_without_inputs(self) -> None:
        builder = ContextBuilder(Config().to_memory_config())
        rendered = builder.build(ContextRequest(query="Just answer this")).rendered

        for section_name in ("Goal", "Task", "State", "Evidence", "Tools", "Trace", "Output"):
            self.assertIn(f"[{section_name}]", rendered)
        self.assertIn("[Evidence]\n- None", rendered)
        self.assertIn("[Trace]\n- None", rendered)

    def test_context_builder_deduplicates_duplicate_evidence(self) -> None:
        builder = ContextBuilder(Config().to_memory_config())
        request = ContextRequest(
            query="python preference",
            semantic_memories=[
                MemoryItem(memory_type="semantic", content="User likes Python", summary="User likes Python"),
                MemoryItem(memory_type="semantic", content="User likes Python", summary="User likes Python"),
            ],
        )

        rendered = builder.build(request).rendered

        self.assertEqual(rendered.count("User likes Python"), 1)

    def test_manager_build_prompt_context_returns_structured_template(self) -> None:
        manager = MemoryManager(
            Config(),
            working_memory=DummyMemory("working"),  # type: ignore[arg-type]
            episodic_memory=DummyMemory("episodic"),  # type: ignore[arg-type]
            semantic_memory=DummyMemory("semantic"),  # type: ignore[arg-type]
            perceptual_memory=DummyMemory("perceptual"),  # type: ignore[arg-type]
        )

        prompt = manager.build_prompt_context(
            "python",
            agent_kind="MySimpleAgent",
            history=[Message("python", "user")],
        )

        self.assertIn("[Goal]", prompt)
        self.assertIn("[Evidence]", prompt)
        self.assertIn("[Trace]", prompt)


if __name__ == "__main__":
    unittest.main()
