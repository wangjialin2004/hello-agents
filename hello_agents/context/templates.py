"""Rendering helpers for structured context output."""

from __future__ import annotations

from .models import ContextSection, SECTION_ORDER


def build_empty_sections() -> list[ContextSection]:
    """Create the stable output section list."""
    return [ContextSection(name=name) for name in SECTION_ORDER]


def render_sections(sections: list[ContextSection]) -> str:
    """Render the final stable context template."""
    rendered_sections: list[str] = []
    for section in sections:
        lines = section.lines or ["- None"]
        rendered_sections.append("\n".join([f"[{section.name}]", *lines]))
    return "\n\n".join(rendered_sections)
