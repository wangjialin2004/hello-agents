from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

from hello_agents.agents.orchestrator_agent import OrchestratorAgent
from hello_agents.agents.react_agent import ReActAgent
from hello_agents.context.builder import ContextBuilder
from hello_agents.context.scorer import MultiDimScorer
from hello_agents.core.message import Message
from hello_agents.memory.base import MemoryConfig, MemoryItem, utcnow
from hello_agents.memory.manager import MemoryManager
from hello_agents.memory.types.episodic import EpisodicMemory
from hello_agents.memory.types.semantic import SemanticMemory
from hello_agents.memory.types.working import WorkingMemory
from hello_agents.tools.registry import ToolRegistry
from hello_agents.web.app import AgentSessionStore, ChatRequest, SessionHistoryStore, _stream_chat


class TrackingLLM:
    def __init__(self, memory_response: str = "{}") -> None:
        self.memory_response = memory_response
        self.invoke_calls = 0
        self.invoke_with_tools_calls = 0

    def invoke(self, messages, **kwargs):  # noqa: ANN001, ANN201
        self.invoke_calls += 1
        prompt = messages[-1]["content"]
        if "Extract structured memories from the conversation." in prompt:
            return self.memory_response
        if "Valid outputs: simple, react, plan." in prompt:
            return "simple"
        return "plain reply"

    def invoke_with_tools(self, messages, tools, **kwargs):  # noqa: ANN001, ANN201
        self.invoke_with_tools_calls += 1
        return {"content": "tool-backed react reply", "tool_calls": []}

    def stream_invoke(self, messages, **kwargs):  # noqa: ANN001, ANN201
        yield "stream"


class FakeMemory:
    def __init__(self, memory_type: str) -> None:
        self.memory_type = memory_type
        self.items: list[MemoryItem] = []

    def save(self, item: MemoryItem) -> MemoryItem:
        self.items.append(item)
        return item

    def recall(self, query: str, top_k: int | None = None) -> list[MemoryItem]:
        query_lower = (query or "").lower()
        if not query_lower:
            return self.items[: top_k or len(self.items)]
        matched = [
            item
            for item in self.items
            if query_lower in (item.summary or "").lower()
            or query_lower in (item.content or "").lower()
            or any(term in (item.summary or item.content).lower() for term in query_lower.split())
        ]
        selected = matched or self.items
        return selected[: top_k or len(selected)]

    def recent(self, limit: int | None = None) -> list[MemoryItem]:
        return self.items[: limit or len(self.items)]

    def forget(self, memory_id: str) -> bool:
        before = len(self.items)
        self.items = [item for item in self.items if item.id != memory_id]
        return len(self.items) != before

    def format_for_prompt(self, items):  # noqa: ANN001, ANN201
        return "\n".join(item.content for item in items)


class FakeSemanticMemory(FakeMemory):
    def save(self, item: MemoryItem) -> MemoryItem:
        subject = str(item.metadata.get("subject", "")).strip().lower()
        kind = str(item.metadata.get("kind", "")).strip().lower()
        normalized_summary = " ".join((item.summary or "").strip().lower().split())
        normalized_content = " ".join((item.content or "").strip().lower().split())

        for existing in self.items:
            existing_subject = str(existing.metadata.get("subject", "")).strip().lower()
            existing_kind = str(existing.metadata.get("kind", "")).strip().lower()
            if subject and existing_subject and subject != existing_subject:
                continue
            if kind and existing_kind and kind != existing_kind:
                continue

            existing_summary = " ".join((existing.summary or "").strip().lower().split())
            existing_content = " ".join((existing.content or "").strip().lower().split())
            if (normalized_summary and normalized_summary == existing_summary) or (
                normalized_content and normalized_content == existing_content
            ):
                existing.metadata.update(item.metadata)
                for tag in item.tags:
                    if tag not in existing.tags:
                        existing.tags.append(tag)
                existing.summary = item.summary or existing.summary
                existing.content = item.content or existing.content
                existing.importance = max(existing.importance, item.importance)
                return existing

        self.items.append(item)
        return item


class FakeUnavailableEmbedder:
    available = False

    def refresh_availability(self) -> bool:
        return False

    def embed_query(self, text: str) -> list[float]:
        del text
        return []


class RecoveringEmbedder:
    def __init__(self) -> None:
        self.available = False

    def refresh_availability(self) -> bool:
        self.available = True
        return True

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text or "")), 1.0]


class FakeUnavailableMilvus:
    def __init__(self) -> None:
        self.available = False
        self.saved: dict[str, MemoryItem] = {}

    def refresh_availability(self) -> bool:
        return False

    def upsert(self, memory_type: str, item: MemoryItem, vector: list[float]) -> None:
        del memory_type, vector
        self.saved[item.id] = item

    def search(self, memory_type: str, vector: list[float], limit: int) -> list[dict[str, object]]:
        del memory_type, vector, limit
        return []

    def delete(self, memory_type: str, memory_id: str) -> bool:
        del memory_type, memory_id
        return False


class RecoveringMilvus(FakeUnavailableMilvus):
    def __init__(self) -> None:
        super().__init__()
        self.search_calls = 0

    def refresh_availability(self) -> bool:
        self.available = True
        return True

    def search(self, memory_type: str, vector: list[float], limit: int) -> list[dict[str, object]]:
        del memory_type, vector
        self.search_calls += 1
        return [{"id": memory_id, "score": 0.99} for memory_id in list(self.saved.keys())[:limit]]


class FakeUnavailableGraph:
    available = False

    def refresh_availability(self) -> bool:
        return False

    def save_memory(self, item: MemoryItem, entities=None, relations=None) -> None:  # noqa: ANN001
        del item, entities, relations

    def get_entity_relationships(self, entity_name: str, limit: int = 3) -> list[dict[str, str]]:
        del entity_name, limit
        return []

    def delete_memory(self, memory_id: str) -> bool:
        del memory_id
        return False


class FakeWebAgent:
    def __init__(self, session_id: str = "session") -> None:
        self.session_id = session_id
        self._history: list[Message] = []
        self.last_trace: dict[str, object] = {"route": "simple"}

    def run(self, input_text: str) -> str:
        self._history.append(Message(input_text, "user"))
        self._history.append(Message(f"reply:{self.session_id}", "assistant"))
        return f"reply:{self.session_id}"

    def stream_run(self, input_text: str):
        self.run(input_text)
        yield "chunk-1"
        yield "chunk-2"

    def get_history(self) -> list[Message]:
        return list(self._history)

    def replace_history(self, history: list[Message]) -> None:
        self._history = list(history)

    def clear_history(self) -> None:
        self._history.clear()


def build_memory_manager(llm: TrackingLLM) -> MemoryManager:
    config = MemoryConfig(enabled=True, context_enabled=False)
    return MemoryManager(
        config,
        llm=llm,
        working_memory=FakeMemory("working"),
        episodic_memory=FakeMemory("episodic"),
        semantic_memory=FakeSemanticMemory("semantic"),
        perceptual_memory=FakeMemory("perceptual"),
    )


def build_context_enabled_memory_manager(llm: TrackingLLM) -> MemoryManager:
    config = MemoryConfig(enabled=True, context_enabled=True, top_k=3, context_top_k_per_section=3)
    return MemoryManager(
        config,
        llm=llm,
        working_memory=FakeMemory("working"),
        episodic_memory=FakeMemory("episodic"),
        semantic_memory=FakeSemanticMemory("semantic"),
        perceptual_memory=FakeMemory("perceptual"),
        context_builder=ContextBuilder(config),
    )


def test_react_agent_uses_native_tool_calling() -> None:
    llm = TrackingLLM()
    registry = ToolRegistry()
    registry.register_function("lookup", "Return canned info", lambda query: f"info:{query}")
    agent = ReActAgent(name="react", llm=llm, tool_registry=registry, max_steps=2)

    reply = agent.run("help me")

    assert reply == "tool-backed react reply"
    assert llm.invoke_with_tools_calls == 1
    assert llm.invoke_calls == 0


def test_orchestrator_passes_parent_history_without_overwriting_child() -> None:
    llm = TrackingLLM()
    agent = OrchestratorAgent(name="orch", llm=llm)
    agent.add_message(Message("earlier user", "user"))
    agent.add_message(Message("earlier reply", "assistant"))

    agent.simple_agent.add_message(Message("child internal", "user"))

    reply = agent.run("next turn")

    assert reply == "plain reply"
    # Child's own history should NOT have been overwritten
    child_history = agent.simple_agent.get_history()
    assert any(m.content == "child internal" for m in child_history)


def test_memory_manager_discards_invalid_extracted_payloads() -> None:
    llm = TrackingLLM(
        """
        {
          "semantic_facts": [
            {"content": "Alice likes tea", "summary": "preference", "tags": ["profile"], "metadata": {"topic": "drink"}, "importance": "0.8", "source": "conversation"},
            {"summary": "missing content"}
          ],
          "episodic_events": {"content": "not-a-list"},
          "perceptual_references": [
            {"content": "Screenshot note", "metadata": ["bad-shape"]}
          ]
        }
        """
    )
    manager = build_memory_manager(llm)

    created = manager.remember_turn("user turn", "assistant turn")

    assert len(created["working"]) == 1
    assert len(created["semantic"]) == 1
    assert created["semantic"][0].content == "Alice likes tea"
    assert created["semantic"][0].importance == 0.8
    assert created["episodic"] == []
    assert created["perceptual"] == []


def test_memory_manager_marks_user_profile_semantic_facts() -> None:
    llm = TrackingLLM(
        """
        {
          "semantic_facts": [
            {"content": "The user prefers Chinese responses.", "summary": "Respond in Chinese", "tags": ["preference"], "metadata": {}, "importance": 0.9, "source": "conversation"},
            {"content": "The user goes by Jack.", "summary": "User name is Jack", "tags": ["identity"], "metadata": {"subject": "user"}, "importance": 0.85, "source": "conversation"}
          ],
          "episodic_events": [],
          "perceptual_references": []
        }
        """
    )
    manager = build_memory_manager(llm)

    created = manager.remember_turn(
        "我喜欢中文回答，以后叫我 Jack。",
        "好的，我会用中文并叫你 Jack。",
    )

    assert len(created["semantic"]) == 2
    first = created["semantic"][0]
    second = created["semantic"][1]
    assert first.metadata["kind"] == "user_preference"
    assert first.metadata["subject"] == "user"
    assert first.metadata["stability"] == "high"
    assert "user_memory" in first.tags
    assert second.metadata["subject"] == "user"


def test_working_memory_recall_matches_chinese_without_spaces() -> None:
    memory = WorkingMemory(MemoryConfig(enabled=True, context_enabled=False, top_k=3))
    memory.save(
        MemoryItem(
            memory_type="working",
            content="用户喜欢中文回答，并希望后续继续保持。",
            summary="喜欢中文回答",
        )
    )

    recalled = memory.recall("中文回答", top_k=1)

    assert len(recalled) == 1
    assert recalled[0].summary == "喜欢中文回答"


def test_memory_manager_build_prompt_context_package_includes_user_profile_summary() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={"kind": "user_preference", "subject": "user", "stability": "high", "tags": ["user_memory"]},
        )
    )
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user is named Jack.",
            summary="User name is Jack",
            metadata={"kind": "user_profile", "subject": "user", "stability": "high"},
        )
    )
    manager.episodic_memory.save(
        MemoryItem(
            memory_type="episodic",
            content="Temporary debugging thread",
            summary="A noisy older task",
        )
    )

    package = manager.build_prompt_context_package("帮我写个回答", history=[])

    assert "Respond in Chinese" in package["rendered"]
    assert "User name is Jack" in package["rendered"]
    assert len(package["memory_context_summary"]) == 2
    assert {item["kind"] for item in package["memory_context_summary"]} == {
        "user_preference",
        "user_profile",
    }


def test_query_budgets_scale_with_top_k() -> None:
    manager = build_context_enabled_memory_manager(TrackingLLM())

    tiny = manager._resolve_query_budgets("general", 1)
    medium = manager._resolve_query_budgets("general", 3)
    normal = manager._resolve_query_budgets("perceptual_lookup", 6)

    assert sum(tiny.values()) == 1
    assert tiny["working"] == 1
    assert tiny["semantic"] == 0

    assert sum(medium.values()) == 3
    assert medium["working"] == 1
    assert medium["user_profile"] == 1

    assert sum(normal.values()) == 6
    assert normal["perceptual"] >= normal["semantic"]


def test_orchestrator_trace_exposes_memory_context_summary() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={"kind": "user_preference", "subject": "user", "stability": "high"},
        )
    )
    agent = OrchestratorAgent(
        name="orch",
        llm=llm,
        memory_manager=manager,
        tool_registry=ToolRegistry(),
    )

    reply = agent.run("你好")

    assert reply in {"plain reply", "tool-backed react reply"}
    assert agent.last_trace["memory_context_summary"]
    assert agent.last_trace["memory_context_summary"][0]["summary"] == "Respond in Chinese"


def test_session_store_evicts_lru_session_when_full() -> None:
    clock = [0.0]
    store = AgentSessionStore(
        agent_factory=lambda session_id: FakeWebAgent(session_id),
        max_sessions=2,
        ttl_seconds=60,
        time_fn=lambda: clock[0],
    )

    first = store.get("first")
    second = store.get("second")
    store.get("first")
    third = store.get("third")

    assert third is store.get("third")
    assert first is store.get("first")
    assert second is not store.get("second")


def test_session_store_expires_idle_sessions() -> None:
    clock = [0.0]
    store = AgentSessionStore(
        agent_factory=lambda session_id: FakeWebAgent(session_id),
        max_sessions=2,
        ttl_seconds=10,
        time_fn=lambda: clock[0],
    )

    original = store.get("session-a")
    clock[0] = 11.0
    replacement = store.get("session-a")

    assert replacement is not original


def test_session_store_restores_persisted_history_after_restart(tmp_path: Path) -> None:
    history_store = SessionHistoryStore(str(tmp_path / "web_sessions.db"))

    store = AgentSessionStore(
        agent_factory=lambda session_id: FakeWebAgent(session_id),
        max_sessions=2,
        ttl_seconds=60,
        time_fn=lambda: 0.0,
        history_store=history_store,
    )
    agent = store.get("session-a")
    reply = agent.run("hello")
    assert reply == "reply:session-a"
    store.persist("session-a", agent)

    restarted_store = AgentSessionStore(
        agent_factory=lambda session_id: FakeWebAgent(session_id),
        max_sessions=2,
        ttl_seconds=60,
        time_fn=lambda: 0.0,
        history_store=history_store,
    )
    restored_agent = restarted_store.get("session-a")
    snapshot = restarted_store.snapshot("session-a")

    assert [message.content for message in restored_agent.get_history()] == ["hello", "reply:session-a"]
    assert [message.content for message in snapshot.history] == ["hello", "reply:session-a"]
    assert snapshot.trace["route"] == "simple"


def test_session_store_reset_clears_persisted_history(tmp_path: Path) -> None:
    history_store = SessionHistoryStore(str(tmp_path / "web_sessions.db"))
    store = AgentSessionStore(
        agent_factory=lambda session_id: FakeWebAgent(session_id),
        max_sessions=2,
        ttl_seconds=60,
        time_fn=lambda: 0.0,
        history_store=history_store,
    )
    agent = store.get("session-b")
    agent.run("hello")
    store.persist("session-b", agent)

    store.reset("session-b")

    restarted_store = AgentSessionStore(
        agent_factory=lambda session_id: FakeWebAgent(session_id),
        max_sessions=2,
        ttl_seconds=60,
        time_fn=lambda: 0.0,
        history_store=history_store,
    )
    snapshot = restarted_store.snapshot("session-b")

    assert snapshot.history == []
    assert snapshot.trace == {}


def test_restored_history_rehydrates_working_memory_for_context() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    history = [
        Message("I prefer Chinese responses", "user"),
        Message("Okay, I will answer in Chinese.", "assistant", metadata={"route": "simple"}),
    ]

    manager.restore_working_memory_from_history(history)
    package = manager.build_prompt_context_package("continue helping me", history=history)

    assert "I prefer Chinese responses" in package["rendered"]


def test_fallback_extracts_user_memories_from_invalid_json() -> None:
    llm = TrackingLLM("not-json")
    manager = build_memory_manager(llm)

    created = manager.remember_turn("I prefer Chinese responses", "okay")

    assert len(created["semantic"]) == 1
    assert created["semantic"][0].metadata["kind"] == "user_preference"
    assert created["semantic"][0].source == "fallback_extract"


def test_fallback_extracts_english_user_identity() -> None:
    llm = TrackingLLM("not-json")
    manager = build_memory_manager(llm)

    created = manager.remember_turn("my name is Jack", "nice to meet you")

    assert len(created["semantic"]) == 1
    assert created["semantic"][0].metadata["kind"] == "user_profile"


def test_stream_chat_wraps_sync_generator_for_async_iteration() -> None:
    agent = FakeWebAgent("stream")
    payload = ChatRequest(sessionId="stream", message="hello", stream=True)

    async def collect_events() -> list[str]:
        return [event async for event in _stream_chat(agent, payload)]

    events = asyncio.run(collect_events())

    assert any('"type": "chunk"' in event for event in events)
    assert any('"type": "done"' in event for event in events)


def test_profile_query_prioritizes_user_profile_memories_in_state() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={"kind": "user_preference", "subject": "user", "stability": "high"},
        )
    )
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The framework supports markdown output.",
            summary="Framework markdown support",
            metadata={"kind": "fact"},
        )
    )

    package = manager.build_prompt_context_package("What language does the user prefer?", history=[])

    assert "[User Preference] Respond in Chinese" in package["rendered"]
    assert package["memory_context_summary"][0]["kind"] == "user_preference"


def test_task_continuation_query_prefers_working_and_episodic_context() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    manager.working_memory.save(
        MemoryItem(
            memory_type="working",
            content="User: continue from the debugging checklist\nAssistant: next step is to write tests",
            summary="Continue debugging checklist",
            metadata={"kind": "turn"},
        )
    )
    manager.episodic_memory.save(
        MemoryItem(
            memory_type="episodic",
            content="The agent previously finished the logging refactor.",
            summary="Finished logging refactor",
            metadata={"kind": "working_consolidation"},
        )
    )
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The documentation site uses markdown.",
            summary="Markdown docs",
        )
    )

    package = manager.build_prompt_context_package("continue with the next step", history=[])

    assert "Continue debugging checklist" in package["rendered"]
    assert "Finished logging refactor" in package["rendered"]


def test_perceptual_query_prefers_perceptual_memories() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    manager.perceptual_memory.save(
        MemoryItem(
            memory_type="perceptual",
            content="Screenshot shows a failing login form.",
            summary="Failing login screenshot",
            metadata={"modality": "image", "caption": "Failing login screenshot"},
        )
    )
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The app has an auth module.",
            summary="Auth module exists",
        )
    )

    package = manager.build_prompt_context_package("screenshot", history=[])

    assert "Failing login screenshot" in package["rendered"]


def test_context_builder_diversity_prefers_distinct_groups() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={"canonical_key": "user.preference.language", "kind": "user_preference", "subject": "user"},
        )
    )
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user likes replies in Chinese.",
            summary="Reply in Chinese",
            metadata={"canonical_key": "user.preference.language", "kind": "user_preference", "subject": "user"},
        )
    )
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user is named Jack.",
            summary="User name is Jack",
            metadata={"canonical_key": "user.profile.name", "kind": "user_profile", "subject": "user"},
        )
    )

    package = manager.build_prompt_context_package("Chinese responses", history=[])

    assert "Respond in Chinese" in package["rendered"] or "Reply in Chinese" in package["rendered"]
    assert "User name is Jack" in package["rendered"]


def test_recall_and_context_selection_reinforce_access_metadata() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    item = manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={"kind": "user_preference", "subject": "user"},
        )
    )

    recalled = manager.recall("Chinese responses", types=["semantic"], top_k=1)

    assert recalled[0].metadata["access_count"] >= 1
    assert recalled[0].metadata["last_accessed_at"]

    package = manager.build_prompt_context_package("What language should you use?", history=[])
    assert "Respond in Chinese" in package["rendered"]
    assert item.metadata["access_count"] >= 2


def test_context_scorer_uses_configured_recency_half_life() -> None:
    scorer = MultiDimScorer(recency_half_life_hours=24.0)
    stale = utcnow() - timedelta(hours=24)
    fresh = utcnow()

    old_score = scorer._recency(  # noqa: SLF001
        type("Artifact", (), {"updated_at": stale, "created_at": stale})()
    )
    new_score = scorer._recency(  # noqa: SLF001
        type("Artifact", (), {"updated_at": fresh, "created_at": fresh})()
    )

    assert new_score > old_score
    assert old_score <= 0.5


def test_semantic_duplicate_save_merges_records() -> None:
    llm = TrackingLLM()
    manager = build_memory_manager(llm)

    first = manager.save(
        {
            "memory_type": "semantic",
            "content": "The user prefers Chinese responses.",
            "summary": "Respond in Chinese",
            "metadata": {"kind": "user_preference", "subject": "user"},
            "tags": ["language"],
        }
    )
    second = manager.save(
        {
            "memory_type": "semantic",
            "content": "The user prefers Chinese responses.",
            "summary": "Respond in Chinese",
            "metadata": {"kind": "user_preference", "subject": "user", "confidence": 0.9},
            "tags": ["preference"],
        }
    )

    assert first.id == second.id
    assert len(manager.semantic_memory.items) == 1
    assert second.metadata["confidence"] == 0.9
    assert "language" in second.tags
    assert "preference" in second.tags


def test_semantic_conflict_creates_superseded_records_with_document_store(tmp_path: Path) -> None:
    from hello_agents.storage.document_store import DocumentStore

    config = MemoryConfig(enabled=True, context_enabled=False)
    store = DocumentStore(str(tmp_path / "semantic_conflict.db"))
    semantic = SemanticMemory(
        config,
        FakeUnavailableEmbedder(),  # type: ignore[arg-type]
        store,
        FakeUnavailableMilvus(),  # type: ignore[arg-type]
        FakeUnavailableGraph(),  # type: ignore[arg-type]
    )

    first = semantic.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={"kind": "user_preference", "subject": "user"},
        )
    )
    second = semantic.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers English responses.",
            summary="Respond in English",
            metadata={"kind": "user_preference", "subject": "user"},
        )
    )

    first_stored = store.get_item(first.id)
    second_stored = store.get_item(second.id)

    assert first_stored is not None
    assert second_stored is not None
    assert first_stored.metadata["status"] == "superseded"
    assert first_stored.metadata["superseded_by"] == second.id
    assert second_stored.metadata["supersedes"] == first.id
    store.close()


def test_degraded_semantic_memory_uses_document_store_when_dependencies_unavailable(tmp_path: Path) -> None:
    from hello_agents.storage.document_store import DocumentStore

    config = MemoryConfig(enabled=True, context_enabled=False)
    store = DocumentStore(str(tmp_path / "semantic_degraded.db"))
    semantic = SemanticMemory(
        config,
        FakeUnavailableEmbedder(),  # type: ignore[arg-type]
        store,
        FakeUnavailableMilvus(),  # type: ignore[arg-type]
        FakeUnavailableGraph(),  # type: ignore[arg-type]
    )

    semantic.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
        )
    )

    recalled = semantic.recall("Chinese responses", top_k=1)

    assert len(recalled) == 1
    assert recalled[0].summary == "Respond in Chinese"
    store.close()


def test_degraded_semantic_memory_recovers_vector_search_lazily(tmp_path: Path) -> None:
    from hello_agents.storage.document_store import DocumentStore

    config = MemoryConfig(enabled=True, context_enabled=False)
    store = DocumentStore(str(tmp_path / "semantic_recover.db"))
    milvus = RecoveringMilvus()
    semantic = SemanticMemory(
        config,
        RecoveringEmbedder(),  # type: ignore[arg-type]
        store,
        milvus,  # type: ignore[arg-type]
        FakeUnavailableGraph(),  # type: ignore[arg-type]
    )

    item = semantic.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
        )
    )
    recalled = semantic.recall("Chinese responses", top_k=1)

    assert recalled[0].id == item.id
    assert milvus.search_calls >= 1


def test_prune_prefers_high_stability_high_access_semantic_facts(tmp_path: Path) -> None:
    from hello_agents.storage.document_store import DocumentStore

    class FakeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return [float(len(text or ""))]

    class FakeMilvus:
        def __init__(self) -> None:
            self.saved: dict[str, MemoryItem] = {}

        def upsert(self, memory_type: str, item: MemoryItem, vector: list[float]) -> None:
            del memory_type, vector
            self.saved[item.id] = item

        def search(self, memory_type: str, vector: list[float], limit: int) -> list[dict[str, object]]:
            del memory_type, vector
            return [{"id": memory_id, "score": 1.0} for memory_id in list(self.saved.keys())[:limit]]

        def delete(self, memory_type: str, memory_id: str) -> bool:
            del memory_type
            self.saved.pop(memory_id, None)
            return True

    class FakeGraph:
        def save_memory(self, item: MemoryItem, entities=None, relations=None) -> None:  # noqa: ANN001
            del item, entities, relations

        def get_entity_relationships(self, entity_name: str, limit: int = 3) -> list[dict[str, str]]:
            del entity_name, limit
            return []

        def delete_memory(self, memory_id: str) -> bool:
            del memory_id
            return True

    llm = TrackingLLM()
    config = MemoryConfig(enabled=True, context_enabled=False)
    store = DocumentStore(str(tmp_path / "test_prune_memory.db"))
    semantic = SemanticMemory(
        config,
        FakeEmbedder(),  # type: ignore[arg-type]
        store,
        FakeMilvus(),  # type: ignore[arg-type]
        FakeGraph(),  # type: ignore[arg-type]
    )
    manager = MemoryManager(
        config,
        llm=llm,
        working_memory=FakeMemory("working"),
        episodic_memory=FakeMemory("episodic"),
        semantic_memory=semantic,
        perceptual_memory=FakeMemory("perceptual"),
        document_store=store,
    )

    preferred = manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={
                "kind": "user_preference",
                "subject": "user",
                "stability": "high",
                "access_count": 4,
                "status": "active",
            },
            importance=0.7,
        )
    )
    stale_item = manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="A low-value recent detail.",
            summary="Low-value detail",
            metadata={"status": "archived"},
            importance=0.2,
            updated_at=utcnow() + timedelta(minutes=1),
        )
    )

    report = manager.prune_memories(types=["semantic"], max_per_type=1)
    remaining = store.get_all_items("semantic")

    assert report["by_type"]["semantic"]["trimmed_count"] == 1
    assert len(remaining) == 1
    assert remaining[0].id == preferred.id
    assert all(item.id != stale_item.id for item in remaining)
    store.close()


def test_context_builder_works_without_new_metadata_fields() -> None:
    llm = TrackingLLM()
    manager = build_context_enabled_memory_manager(llm)
    manager.semantic_memory.save(
        MemoryItem(
            memory_type="semantic",
            content="Plain legacy fact",
            summary="Legacy fact",
        )
    )

    package = manager.build_prompt_context_package("Legacy fact", history=[])

    assert "Legacy fact" in package["rendered"]


def test_semantic_memory_merges_duplicate_records_with_document_store(tmp_path: Path) -> None:
    from hello_agents.memory.embedding import EmbeddingClient
    from hello_agents.storage.document_store import DocumentStore

    class FakeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return [float(len(text or ""))]

    class FakeMilvus:
        def __init__(self) -> None:
            self.saved: dict[str, MemoryItem] = {}

        def upsert(self, memory_type: str, item: MemoryItem, vector: list[float]) -> None:
            del memory_type, vector
            self.saved[item.id] = item

        def search(self, memory_type: str, vector: list[float], limit: int) -> list[dict[str, object]]:
            del memory_type, vector
            return [{"id": memory_id, "score": 1.0} for memory_id in list(self.saved.keys())[:limit]]

        def delete(self, memory_type: str, memory_id: str) -> bool:
            del memory_type
            return self.saved.pop(memory_id, None) is not None

    class FakeGraph:
        def save_memory(self, item: MemoryItem, entities=None, relations=None) -> None:  # noqa: ANN001
            del item, entities, relations

        def get_entity_relationships(self, entity_name: str, limit: int = 3) -> list[dict[str, str]]:
            del entity_name, limit
            return []

        def delete_memory(self, memory_id: str) -> bool:
            del memory_id
            return True

    config = MemoryConfig(enabled=True, context_enabled=False)
    store = DocumentStore(str(tmp_path / "semantic.db"))
    semantic = SemanticMemory(
        config,
        FakeEmbedder(),  # type: ignore[arg-type]
        store,
        FakeMilvus(),  # type: ignore[arg-type]
        FakeGraph(),  # type: ignore[arg-type]
    )

    first = semantic.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={"kind": "user_preference", "subject": "user"},
            tags=["language"],
        )
    )
    second = semantic.save(
        MemoryItem(
            memory_type="semantic",
            content="The user prefers Chinese responses.",
            summary="Respond in Chinese",
            metadata={"kind": "user_preference", "subject": "user", "confidence": 0.8},
            tags=["preference"],
        )
    )

    stored = store.get_all_items("semantic")
    assert first.id == second.id
    assert len(stored) == 1
    assert stored[0].metadata["confidence"] == 0.8
