"""Embedding helpers for the memory system."""

from __future__ import annotations

import os
from typing import Iterable, List, Optional

from ..core.exceptions import ConfigurationError
from .base import MemoryConfig

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - environment specific.
    OpenAI = None


class EmbeddingClient:
    """Thin OpenAI-compatible embeddings client."""

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self.model = ""
        self.client = None
        self.available = False
        self.refresh_availability()

    def refresh_availability(self) -> bool:
        """Try to initialize an embedding client and cache availability."""
        if OpenAI is None:
            self.available = False
            self.client = None
            return False

        api_key = self.config.embedding_api_key or os.getenv("EMBED_API_KEY")
        base_url = self.config.embedding_base_url or os.getenv("EMBED_BASE_URL")
        model = self.config.embedding_model or os.getenv("EMBED_MODEL_NAME")

        if not model or not api_key or not base_url:
            self.available = False
            self.client = None
            self.model = model or ""
            return False

        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.config.embedding_timeout,
        )
        self.available = True
        return True

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        """Embed multiple text values."""
        values = [text.strip() for text in texts if text and text.strip()]
        if not values:
            return []
        if not self.available and not self.refresh_availability():
            return []
        if self.client is None or not self.model:
            return []
        try:
            response = self.client.embeddings.create(model=self.model, input=values)
        except Exception:
            self.available = False
            return []
        self.available = True
        return [list(item.embedding) for item in response.data]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        embedded = self.embed_texts([text])
        return embedded[0] if embedded else []


class NullEmbeddingClient:
    """Embedding stub used when vector search is unavailable."""

    available = False

    def refresh_availability(self) -> bool:
        return False

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        del texts
        return []

    def embed_query(self, text: str) -> List[float]:
        del text
        return []
