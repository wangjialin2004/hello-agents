"""Built-in tool for interacting with the memory system."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ...core.exceptions import ToolValidationError
from ...memory.manager import MemoryManager
from ..base import Tool, ToolParameter


class MemoryTool(Tool):
    """Expose memory save/recall/recent/forget operations to agents."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        name: str = "memory",
        description: str | None = None,
    ) -> None:
        super().__init__(
            name=name,
            description=description
            or "Save, recall, inspect, and forget structured agent memories.",
        )
        self.memory_manager = memory_manager

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="action",
                type="string",
                description="One of save, recall, recent, forget, consolidate, prune, stats.",
            ),
            ToolParameter(
                name="memory_type",
                type="string",
                description="Optional memory type filter: working, episodic, semantic, perceptual.",
                required=False,
            ),
            ToolParameter(
                name="query",
                type="string",
                description="Query text for recall actions.",
                required=False,
            ),
            ToolParameter(
                name="content",
                type="string",
                description="Memory content to save.",
                required=False,
            ),
            ToolParameter(
                name="metadata",
                type="string",
                description="Optional metadata as JSON string.",
                required=False,
            ),
            ToolParameter(
                name="top_k",
                type="integer",
                description="Maximum memories to return.",
                required=False,
                default=5,
            ),
            ToolParameter(
                name="id",
                type="string",
                description="Memory id for forget action.",
                required=False,
            ),
            ToolParameter(
                name="delete_source",
                type="boolean",
                description="Whether consolidation should delete source working memories.",
                required=False,
                default=False,
            ),
            ToolParameter(
                name="max_per_type",
                type="integer",
                description="Maximum items to keep per memory type during prune.",
                required=False,
            ),
            ToolParameter(
                name="min_importance",
                type="number",
                description="Minimum importance to retain during prune.",
                required=False,
                default=0.0,
            ),
        ]

    def run(self, parameters: Dict[str, Any]) -> str:
        action = str(parameters.get("action", "")).strip().lower()
        if action not in {"save", "recall", "recent", "forget", "consolidate", "prune", "stats"}:
            raise ToolValidationError(
                "memory action must be save, recall, recent, forget, consolidate, prune, or stats."
            )

        memory_type = str(parameters.get("memory_type", "")).strip().lower() or None
        top_k = parameters.get("top_k")
        top_k_value = int(top_k) if top_k not in (None, "") else None
        types = [memory_type] if memory_type else None

        if action == "save":
            content = str(parameters.get("content", "")).strip()
            if not content:
                raise ToolValidationError("memory save requires non-empty 'content'.")
            metadata = self._parse_metadata(parameters.get("metadata"))
            item = self.memory_manager.save(
                {
                    "memory_type": memory_type or "semantic",
                    "content": content,
                    "summary": str(metadata.pop("summary", "")),
                    "metadata": metadata,
                    "tags": metadata.pop("tags", []),
                    "source": "tool",
                }
            )
            return f"Saved {item.memory_type} memory {item.id}: {item.summary or item.content}"

        if action == "recall":
            query = str(parameters.get("query", "")).strip()
            if not query:
                raise ToolValidationError("memory recall requires non-empty 'query'.")
            items = self.memory_manager.recall(query, types=types, top_k=top_k_value)
            return self._format_items(items)

        if action == "recent":
            items = self.memory_manager.recent(types=types, limit=top_k_value)
            return self._format_items(items)

        if action == "consolidate":
            delete_source = self._parse_bool(parameters.get("delete_source", False))
            item = self.memory_manager.consolidate_working_to_episodic(
                limit=top_k_value,
                delete_source=delete_source,
            )
            if item is None:
                return "No working memories were consolidated."
            return f"Consolidated working memories into episodic memory {item.id}: {item.summary or item.content}"

        if action == "prune":
            max_per_type = parameters.get("max_per_type")
            max_per_type_value = (
                int(max_per_type) if max_per_type not in (None, "") else None
            )
            min_importance = float(parameters.get("min_importance", 0.0) or 0.0)
            report = self.memory_manager.prune_memories(
                types=types,
                max_per_type=max_per_type_value,
                min_importance=min_importance,
            )
            return json.dumps(report, ensure_ascii=True)

        if action == "stats":
            return json.dumps(self.memory_manager.get_memory_stats(), ensure_ascii=True)

        memory_id = str(parameters.get("id", "")).strip()
        if not memory_id:
            raise ToolValidationError("memory forget requires non-empty 'id'.")
        deleted = self.memory_manager.forget(memory_id)
        return f"Forget {memory_id}: {'deleted' if deleted else 'not found'}"

    def _parse_metadata(self, raw_metadata: Any) -> dict[str, Any]:
        if raw_metadata in (None, ""):
            return {}
        if isinstance(raw_metadata, dict):
            return dict(raw_metadata)
        try:
            parsed = json.loads(str(raw_metadata))
        except json.JSONDecodeError as exc:
            raise ToolValidationError("memory metadata must be valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise ToolValidationError("memory metadata must decode to a JSON object.")
        return parsed

    def _format_items(self, items: list[Any]) -> str:
        if not items:
            return "No memories found."
        lines = []
        for item in items:
            score_suffix = (
                f" (score={item.score:.3f})"
                if getattr(item, "score", None) is not None
                else ""
            )
            lines.append(
                f"- [{item.memory_type}] {item.id}: {item.summary or item.content}{score_suffix}"
            )
        return "\n".join(lines)

    def _parse_bool(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
