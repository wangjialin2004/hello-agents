"""Parallel tool execution helpers."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from .registry import ToolRegistry


@dataclass
class ToolTask:
    """A single tool execution request."""

    tool_name: str
    input_data: Any
    label: Optional[str] = None


class AsyncToolExecutor:
    """Execute registry tools concurrently with a thread pool."""

    def __init__(self, tool_registry: ToolRegistry, max_workers: int = 4) -> None:
        self.tool_registry = tool_registry
        self.max_workers = max_workers
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def submit(self, tool_name: str, input_data: Any) -> Future[str]:
        """Submit a single tool execution job."""
        return self._executor.submit(self.tool_registry.execute_tool, tool_name, input_data)

    def execute(self, tool_name: str, input_data: Any) -> str:
        """Run a single tool and wait for the result."""
        return self.submit(tool_name, input_data).result()

    def execute_many(self, tasks: Iterable[ToolTask]) -> Dict[str, str]:
        """Run multiple tools in parallel and return results by label."""
        future_map: Dict[Future[str], str] = {}
        for index, task in enumerate(tasks, start=1):
            label = task.label or f"{task.tool_name}_{index}"
            future = self.submit(task.tool_name, task.input_data)
            future_map[future] = label

        results: Dict[str, str] = {}
        for future in as_completed(future_map):
            results[future_map[future]] = future.result()
        return results

    def shutdown(self, wait: bool = True) -> None:
        """Release executor resources."""
        self._executor.shutdown(wait=wait)
