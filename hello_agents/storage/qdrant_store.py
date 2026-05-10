"""Backward-compatible alias for the Milvus vector store."""

from .milvus_store import MilvusStore

QdrantStore = MilvusStore

__all__ = ["QdrantStore"]
