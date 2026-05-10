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
        if OpenAI is None:
            raise ConfigurationError(
                "The 'openai' package is required for embedding support."
            )

        api_key = config.embedding_api_key or os.getenv("EMBED_API_KEY")
        base_url = config.embedding_base_url or os.getenv("EMBED_BASE_URL")
        model = config.embedding_model or os.getenv("EMBED_MODEL_NAME")

        if not model:
            raise ConfigurationError("Embedding model must be configured.")
        if not api_key:
            raise ConfigurationError("Embedding API key must be configured.")
        if not base_url:
            raise ConfigurationError("Embedding base URL must be configured.")

        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=config.embedding_timeout,
        )

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        """Embed multiple text values."""
        values = [text.strip() for text in texts if text and text.strip()]
        if not values:
            return []
        response = self.client.embeddings.create(model=self.model, input=values)
        return [list(item.embedding) for item in response.data]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        embedded = self.embed_texts([text])
        return embedded[0] if embedded else []
