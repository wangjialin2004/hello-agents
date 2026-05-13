"""Shared helpers for memory tokenization and degraded recall."""

from __future__ import annotations

import re
from typing import Iterable

from .base import MemoryItem


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_\-\u4e00-\u9fff]+")


def tokenize_text(text: str) -> set[str]:
    """Tokenize Latin and CJK text into lowercase units."""
    normalized: set[str] = set()
    for token in TOKEN_PATTERN.findall(text or ""):
        lowered = token.lower()
        if not lowered:
            continue
        normalized.add(lowered)
        if any("\u4e00" <= char <= "\u9fff" for char in lowered):
            normalized.update(char for char in lowered if "\u4e00" <= char <= "\u9fff")
    return normalized


def memory_text(item: MemoryItem) -> str:
    """Return the combined searchable text for a memory item."""
    return " ".join(part for part in (item.summary, item.content) if part).strip()


def overlap_score(query: str, item: MemoryItem) -> float:
    """Compute a simple overlap score between query and memory text."""
    query_tokens = tokenize_text(query)
    if not query_tokens:
        return 1.0
    item_tokens = tokenize_text(memory_text(item))
    if not item_tokens:
        return 0.0
    return float(len(query_tokens & item_tokens)) / float(max(len(query_tokens), 1))


def rank_by_overlap(query: str, items: Iterable[MemoryItem]) -> list[MemoryItem]:
    """Score and rank memory items using shared token overlap."""
    ranked: list[MemoryItem] = []
    query_tokens = tokenize_text(query)
    for item in items:
        item_tokens = tokenize_text(memory_text(item))
        if not query_tokens:
            score = 1.0
        else:
            overlap = len(query_tokens & item_tokens)
            if overlap == 0:
                continue
            score = float(overlap) / float(max(len(query_tokens), 1))
        item.score = score
        ranked.append(item)
    ranked.sort(key=lambda candidate: (candidate.score or 0.0, candidate.updated_at), reverse=True)
    return ranked
