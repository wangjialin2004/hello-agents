"""Tests for the built-in memory tool."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
project_root_str = str(PROJECT_ROOT)

if sys.path[0] != project_root_str:
    try:
        sys.path.remove(project_root_str)
    except ValueError:
        pass
    sys.path.insert(0, project_root_str)

from hello_agents.memory.base import MemoryItem
from hello_agents.tools.builtin.memory_tool import MemoryTool


class FakeMemoryManager:
    def __init__(self) -> None:
        self.saved_payloads = []
        self.forget_calls = []
        self.consolidate_calls = []
        self.prune_calls = []

    def save(self, payload):
        self.saved_payloads.append(payload)
        return MemoryItem.from_payload(payload)

    def recall(self, query, types=None, top_k=None):
        return [
            MemoryItem(memory_type="semantic", content=query, summary="matched fact"),
            MemoryItem(memory_type="episodic", content=query, summary="matched event"),
        ]

    def recent(self, types=None, limit=None):
        return [MemoryItem(memory_type="working", content="recent", summary="recent")]

    def forget(self, memory_id):
        self.forget_calls.append(memory_id)
        return memory_id == "exists"

    def consolidate_working_to_episodic(self, limit=None, delete_source=False):
        self.consolidate_calls.append((limit, delete_source))
        return MemoryItem(memory_type="episodic", content="merged", summary="merged summary")

    def prune_memories(self, types=None, max_per_type=None, min_importance=0.0):
        self.prune_calls.append((types, max_per_type, min_importance))
        return {"deleted_count": 2, "by_type": {"semantic": {"deleted_count": 2}}}

    def get_memory_stats(self):
        return {"total_count": 3, "count_by_type": {"working": 1, "semantic": 2}}


class MemoryToolTests(unittest.TestCase):
    def test_save_action_uses_default_semantic_memory(self) -> None:
        manager = FakeMemoryManager()
        tool = MemoryTool(manager)
        result = tool.run({"action": "save", "content": "Remember this"})
        self.assertIn("Saved semantic memory", result)
        self.assertEqual(manager.saved_payloads[0]["memory_type"], "semantic")

    def test_recall_and_recent_actions_return_text(self) -> None:
        tool = MemoryTool(FakeMemoryManager())
        recall_result = tool.run({"action": "recall", "query": "python"})
        recent_result = tool.run({"action": "recent"})
        self.assertIn("[semantic]", recall_result)
        self.assertIn("[working]", recent_result)

    def test_forget_action_reports_status(self) -> None:
        tool = MemoryTool(FakeMemoryManager())
        found = tool.run({"action": "forget", "id": "exists"})
        missing = tool.run({"action": "forget", "id": "missing"})
        self.assertIn("deleted", found)
        self.assertIn("not found", missing)

    def test_consolidate_action_uses_manager(self) -> None:
        manager = FakeMemoryManager()
        tool = MemoryTool(manager)
        result = tool.run({"action": "consolidate", "top_k": 4, "delete_source": True})
        self.assertIn("Consolidated working memories", result)
        self.assertEqual(manager.consolidate_calls[0], (4, True))

    def test_prune_and_stats_actions_return_json(self) -> None:
        manager = FakeMemoryManager()
        tool = MemoryTool(manager)
        prune_result = tool.run({"action": "prune", "memory_type": "semantic", "max_per_type": 10})
        stats_result = tool.run({"action": "stats"})
        self.assertEqual(json.loads(prune_result)["deleted_count"], 2)
        self.assertEqual(json.loads(stats_result)["total_count"], 3)


if __name__ == "__main__":
    unittest.main()
