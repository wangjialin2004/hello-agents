"""Character-budget protection for structured context output."""

from __future__ import annotations

from .models import ContextResult
from .templates import render_sections


class BudgetGuard:
    """Trim lower-priority context content to fit a character budget."""

    def __init__(self, max_chars: int = 4000) -> None:
        self.max_chars = max_chars

    def apply(self, result: ContextResult) -> ContextResult:
        """Trim optional sections until the rendered output fits the budget."""
        result.rendered = render_sections(result.sections)
        if len(result.rendered) <= self.max_chars:
            return result

        for section_name in ("Trace", "Evidence", "Tools", "State"):
            section = result.get_section(section_name)
            if section is None:
                continue
            while section.lines and len(render_sections(result.sections)) > self.max_chars:
                lowest_index = self._find_lowest_score_index(section)
                if lowest_index < 0:
                    break
                section.lines.pop(lowest_index)
                if lowest_index < len(section.artifacts):
                    section.artifacts.pop(lowest_index)

        result.rendered = render_sections(result.sections)
        if len(result.rendered) <= self.max_chars:
            return result

        for section_name in ("Goal", "Task", "Output"):
            section = result.get_section(section_name)
            if section is None:
                continue
            for index, line in enumerate(list(section.lines)):
                if len(result.rendered) <= self.max_chars:
                    break
                section.lines[index] = self._truncate_line(line)
                result.rendered = render_sections(result.sections)

        return result

    def _find_lowest_score_index(self, section) -> int:
        if not section.artifacts:
            return len(section.lines) - 1
        lowest_index = 0
        lowest_score = section.artifacts[0].total_score
        for index, artifact in enumerate(section.artifacts):
            if artifact.total_score < lowest_score:
                lowest_index = index
                lowest_score = artifact.total_score
        return lowest_index

    def _truncate_line(self, line: str) -> str:
        if len(line) <= 120:
            return line
        return f"{line[:117].rstrip()}..."
