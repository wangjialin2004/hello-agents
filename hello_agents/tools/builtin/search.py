"""Built-in search tool backed by Wikipedia's open API."""

from __future__ import annotations

import json
from typing import Any, Dict, List
from urllib.parse import urlencode
from urllib.request import urlopen

from ...core.exceptions import ToolExecutionError, ToolValidationError
from ..base import Tool, ToolParameter


class SearchTool(Tool):
    """Search Wikipedia and format the results as plain text."""

    def __init__(
        self,
        name: str = "search",
        description: str | None = None,
        *,
        default_limit: int = 3,
        timeout: int = 10,
    ) -> None:
        super().__init__(
            name=name,
            description=description or "Search Wikipedia for short factual results.",
        )
        self.default_limit = default_limit
        self.timeout = timeout

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="query",
                type="string",
                description="Search keywords.",
            ),
            ToolParameter(
                name="limit",
                type="integer",
                description="Maximum number of results to return.",
                required=False,
                default=self.default_limit,
            ),
            ToolParameter(
                name="language",
                type="string",
                description="Wikipedia language code, such as en or zh.",
                required=False,
                default="en",
            ),
        ]

    def run(self, parameters: Dict[str, Any]) -> str:
        query = str(parameters.get("query", "")).strip()
        if not query:
            raise ToolValidationError("search requires a non-empty 'query'.")

        language = str(parameters.get("language", "en")).strip() or "en"
        limit = parameters.get("limit", self.default_limit)
        try:
            limit_value = max(1, min(int(limit), 10))
        except (TypeError, ValueError) as exc:
            raise ToolValidationError("search 'limit' must be an integer.") from exc

        params = urlencode(
            {
                "action": "opensearch",
                "search": query,
                "limit": limit_value,
                "namespace": 0,
                "format": "json",
            }
        )
        url = f"https://{language}.wikipedia.org/w/api.php?{params}"

        try:
            with urlopen(url, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise ToolExecutionError(f"search request failed: {exc}") from exc

        titles = payload[1] if len(payload) > 1 else []
        descriptions = payload[2] if len(payload) > 2 else []
        links = payload[3] if len(payload) > 3 else []

        if not titles:
            return f"No search results found for: {query}"

        lines = [f"Search results for '{query}':"]
        for index, title in enumerate(titles, start=1):
            description = descriptions[index - 1] if index - 1 < len(descriptions) else ""
            link = links[index - 1] if index - 1 < len(links) else ""
            line = f"{index}. {title}"
            if description:
                line += f" - {description}"
            if link:
                line += f" ({link})"
            lines.append(line)

        return "\n".join(lines)
