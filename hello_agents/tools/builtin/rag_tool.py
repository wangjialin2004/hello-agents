"""Placeholder RAG tool kept independent from memory."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from ...core.exceptions import ToolExecutionError, ToolValidationError
from ..base import Tool, ToolParameter


class RAGTool(Tool):
    """Independent RAG tool wrapper."""

    def __init__(
        self,
        runner: Optional[Callable[[str, int], str]] = None,
        name: str = "rag",
        description: str | None = None,
    ) -> None:
        super().__init__(
            name=name,
            description=description or "Query an external RAG pipeline when configured.",
        )
        self.runner = runner

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(name="query", type="string", description="Question for the RAG pipeline."),
            ToolParameter(
                name="top_k",
                type="integer",
                description="Number of candidate chunks to retrieve.",
                required=False,
                default=3,
            ),
        ]

    def run(self, parameters: Dict[str, Any]) -> str:
        query = str(parameters.get("query", "")).strip()
        if not query:
            raise ToolValidationError("rag requires non-empty 'query'.")
        if not self.runner:
            raise ToolExecutionError("RAG pipeline is not configured.")
        top_k = int(parameters.get("top_k", 3))
        return self.runner(query, top_k)
