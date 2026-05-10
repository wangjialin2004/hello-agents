"""Tests for core memory data structures and manager routing."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
project_root_str = str(PROJECT_ROOT)

if sys.path[0] != project_root_str:
    try:
        sys.path.remove(project_root_str)
    except ValueError:
        pass
    sys.path.insert(0, project_root_str)

from hello_agents.core.config import Config
from hello_agents.memory.base import MemoryItem
from hello_agents.memory.manager import MemoryManager
from hello_agents.memory.types.working import WorkingMemory
from hello_agents.storage.document_store import DocumentStore


class DummyMemory:
    def __init__(self, memory_type: str) -> None:
        self.memory_type = memory_type
        self.saved: list[MemoryItem] = []

    def save(self, item: MemoryItem) -> MemoryItem:
        self.saved.append(item)
        return item

    def recall(self, query: str, top_k: int | None = None) -> list[MemoryItem]:
        item = MemoryItem(
            memory_type=self.memory_type,  # type: ignore[arg-type]
            content=f"{self.memory_type}:{query}",
            summary=f"{self.memory_type} summary",
        )
        item.score = float({"working": 0.2, "episodic": 0.5, "semantic": 0.9, "perceptual": 0.3}[self.memory_type])
        return [item]

    def recent(self, limit: int | None = None) -> list[MemoryItem]:
        return self.recall("recent", limit)

    def forget(self, memory_id: str) -> bool:
        return memory_id == "known-id"

    def format_for_prompt(self, items: list[MemoryItem]) -> str:
        return f"[{self.memory_type}] " + ", ".join(item.summary for item in items)


class RecordingMemory(DummyMemory):
    def __init__(self, memory_type: str) -> None:
        super().__init__(memory_type)
        self.deleted_ids: list[str] = []

    def forget(self, memory_id: str) -> bool:
        self.deleted_ids.append(memory_id)
        return True


class MemoryCoreTests(unittest.TestCase):
    def test_config_reads_milvus_env(self) -> None:
        original = {key: os.environ.get(key) for key in [
            "MILVUS_URI",
            "MILVUS_TOKEN",
            "MILVUS_DATABASE",
            "MILVUS_COLLECTION",
            "MILVUS_VECTOR_SIZE",
            "MILVUS_METRIC_TYPE",
            "MILVUS_TIMEOUT",
        ]}
        try:
            os.environ["MILVUS_URI"] = "http://localhost:19530"
            os.environ["MILVUS_TOKEN"] = "root:Milvus"
            os.environ["MILVUS_DATABASE"] = "default"
            os.environ["MILVUS_COLLECTION"] = "memory_vectors"
            os.environ["MILVUS_VECTOR_SIZE"] = "768"
            os.environ["MILVUS_METRIC_TYPE"] = "IP"
            os.environ["MILVUS_TIMEOUT"] = "45"

            config = Config.from_env()

            self.assertEqual(config.milvus_uri, "http://localhost:19530")
            self.assertEqual(config.milvus_token, "root:Milvus")
            self.assertEqual(config.milvus_database, "default")
            self.assertEqual(config.milvus_collection_prefix, "memory_vectors")
            self.assertEqual(config.milvus_vector_size, 768)
            self.assertEqual(config.milvus_metric_type, "IP")
            self.assertEqual(config.milvus_timeout, 45)
        finally:
            for key, value in original.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_memory_item_round_trip(self) -> None:
        item = MemoryItem(
            memory_type="semantic",
            content="User likes Python.",
            summary="User prefers Python",
            metadata={"topic": "language"},
            tags=["preference"],
            source="tool",
            importance=0.8,
        )
        restored = MemoryItem.from_payload(item.to_payload())
        self.assertEqual(restored.memory_type, "semantic")
        self.assertEqual(restored.summary, "User prefers Python")
        self.assertEqual(restored.metadata["topic"], "language")
        self.assertEqual(restored.tags, ["preference"])

    def test_working_memory_recent_and_forget(self) -> None:
        memory = WorkingMemory(Config().to_memory_config())
        first = memory.save(MemoryItem(memory_type="working", content="first turn"))
        second = memory.save(MemoryItem(memory_type="working", content="second turn"))
        recent = memory.recent(limit=2)
        self.assertEqual([item.id for item in recent], [second.id, first.id])
        self.assertTrue(memory.forget(first.id))
        self.assertFalse(any(item.id == first.id for item in memory.recent(limit=5)))

    def test_document_store_persists_and_reads_recent(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            store = DocumentStore(str(Path(temp_dir) / "memory.db"))
            first = MemoryItem(memory_type="episodic", content="Episode A")
            second = MemoryItem(memory_type="episodic", content="Episode B")
            store.save_item(first)
            store.save_item(second)
            recent = store.get_recent_items("episodic", limit=2)
            self.assertEqual(len(recent), 2)
            self.assertEqual(recent[0].memory_type, "episodic")
            store.close()

    def test_manager_routes_and_sorts_across_memory_types(self) -> None:
        config = Config()
        manager = MemoryManager(
            config,
            working_memory=DummyMemory("working"),  # type: ignore[arg-type]
            episodic_memory=DummyMemory("episodic"),  # type: ignore[arg-type]
            semantic_memory=DummyMemory("semantic"),  # type: ignore[arg-type]
            perceptual_memory=DummyMemory("perceptual"),  # type: ignore[arg-type]
        )
        recalled = manager.recall("python", top_k=4)
        self.assertEqual([item.memory_type for item in recalled], ["semantic", "episodic", "perceptual", "working"])
        prompt = manager.build_prompt_context("python")
        self.assertIn("[semantic]", prompt)

    def test_manager_consolidates_working_into_episodic(self) -> None:
        config = Config(memory_enabled=True)
        working = WorkingMemory(config.to_memory_config())
        working.save(MemoryItem(memory_type="working", content="User asked about deployment", summary="deployment"))
        working.save(MemoryItem(memory_type="working", content="Assistant proposed Milvus setup", summary="milvus"))
        episodic = RecordingMemory("episodic")
        manager = MemoryManager(
            config,
            working_memory=working,
            episodic_memory=episodic,  # type: ignore[arg-type]
            semantic_memory=DummyMemory("semantic"),  # type: ignore[arg-type]
            perceptual_memory=DummyMemory("perceptual"),  # type: ignore[arg-type]
        )

        item = manager.consolidate_working_to_episodic(delete_source=True)

        self.assertIsNotNone(item)
        self.assertEqual(item.memory_type, "episodic")
        self.assertEqual(len(episodic.saved), 1)
        self.assertEqual(len(working.recent(limit=10)), 0)

    def test_manager_prune_and_stats_use_document_store(self) -> None:
        db_path = str(PROJECT_ROOT / "tests_memory_core.db")
        try:
            store = DocumentStore(db_path)
            semantic_memory = RecordingMemory("semantic")
            manager = MemoryManager(
                Config(document_db_path=db_path),
                working_memory=WorkingMemory(Config().to_memory_config()),
                episodic_memory=DummyMemory("episodic"),  # type: ignore[arg-type]
                semantic_memory=semantic_memory,  # type: ignore[arg-type]
                perceptual_memory=DummyMemory("perceptual"),  # type: ignore[arg-type]
                document_store=store,
            )

            first = MemoryItem(memory_type="semantic", content="Python", summary="User likes Python", importance=0.2)
            second = MemoryItem(memory_type="semantic", content="Python", summary="User likes Python", importance=0.9)
            store.save_item(first)
            store.save_item(second)

            report = manager.prune_memories(types=["semantic"], max_per_type=1)
            stats = manager.get_memory_stats()

            self.assertEqual(report["deleted_count"], 1)
            self.assertEqual(len(semantic_memory.deleted_ids), 1)
            self.assertEqual(stats["count_by_type"]["semantic"], 2)
        finally:
            Path(db_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
