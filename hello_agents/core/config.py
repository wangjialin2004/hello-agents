"""Configuration helpers for hello_agents."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


def _load_local_env_file() -> None:
    """Load a package-local .env file without overriding existing env vars."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = value.strip()


@dataclass
class Config:
    """Centralized configuration for the framework."""

    default_model: str = "gpt-4o-mini"
    default_provider: str = "openai"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    debug: bool = False
    log_level: str = "INFO"
    max_history_length: int = 100
    memory_enabled: bool = True
    memory_top_k: int = 5
    working_ttl_seconds: int = 3600
    episodic_recency_half_life_hours: float = 72.0
    context_enabled: bool = True
    context_max_chars: int = 4000
    context_top_k_per_section: int = 3
    context_score_threshold: float = 0.2
    context_weight_relevance: float = 0.35
    context_weight_recency: float = 0.15
    context_weight_causality: float = 0.15
    context_weight_credibility: float = 0.15
    context_weight_scarcity: float = 0.10
    context_weight_task_dependency: float = 0.10
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: Optional[str] = None
    embedding_api_key: Optional[str] = None
    embedding_timeout: int = 30
    milvus_uri: Optional[str] = None
    milvus_token: Optional[str] = None
    milvus_database: str = "default"
    milvus_collection_prefix: str = "hello_agents"
    milvus_vector_size: int = 1536
    milvus_metric_type: str = "COSINE"
    milvus_timeout: int = 30
    neo4j_uri: Optional[str] = None
    neo4j_user: Optional[str] = None
    neo4j_password: Optional[str] = None
    neo4j_database: str = "neo4j"
    document_db_path: str = "hello_agents_memory.db"
    mcp_enabled: bool = False
    mcp_config_path: str = "mcp_servers.json"

    @classmethod
    def from_env(cls) -> "Config":
        """Build config from environment variables."""
        _load_local_env_file()
        max_tokens = os.getenv("MAX_TOKENS")
        return cls(
            default_model=os.getenv("LLM_MODEL_ID", "gpt-4o-mini"),
            default_provider=os.getenv("LLM_PROVIDER", "openai"),
            temperature=float(os.getenv("TEMPERATURE", "0.7")),
            max_tokens=int(max_tokens) if max_tokens else None,
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            max_history_length=int(os.getenv("MAX_HISTORY_LENGTH", "100")),
            memory_enabled=os.getenv("MEMORY_ENABLED", "true").lower() == "true",
            memory_top_k=int(os.getenv("MEMORY_TOP_K", "5")),
            working_ttl_seconds=int(os.getenv("WORKING_TTL_SECONDS", "3600")),
            episodic_recency_half_life_hours=float(
                os.getenv("EPISODIC_RECENCY_HALF_LIFE_HOURS", "72")
            ),
            context_enabled=os.getenv("CONTEXT_ENABLED", "true").lower() == "true",
            context_max_chars=int(os.getenv("CONTEXT_MAX_CHARS", "4000")),
            context_top_k_per_section=int(os.getenv("CONTEXT_TOP_K_PER_SECTION", "3")),
            context_score_threshold=float(os.getenv("CONTEXT_SCORE_THRESHOLD", "0.2")),
            context_weight_relevance=float(os.getenv("CONTEXT_WEIGHT_RELEVANCE", "0.35")),
            context_weight_recency=float(os.getenv("CONTEXT_WEIGHT_RECENCY", "0.15")),
            context_weight_causality=float(os.getenv("CONTEXT_WEIGHT_CAUSALITY", "0.15")),
            context_weight_credibility=float(os.getenv("CONTEXT_WEIGHT_CREDIBILITY", "0.15")),
            context_weight_scarcity=float(os.getenv("CONTEXT_WEIGHT_SCARCITY", "0.10")),
            context_weight_task_dependency=float(os.getenv("CONTEXT_WEIGHT_TASK_DEPENDENCY", "0.10")),
            embedding_model=os.getenv("EMBED_MODEL_NAME", "text-embedding-3-small"),
            embedding_base_url=os.getenv("EMBED_BASE_URL"),
            embedding_api_key=os.getenv("EMBED_API_KEY"),
            embedding_timeout=int(os.getenv("EMBED_TIMEOUT", "30")),
            milvus_uri=os.getenv("MILVUS_URI") or os.getenv("MILVUS_URL") or os.getenv("QDRANT_URL"),
            milvus_token=(
                os.getenv("MILVUS_TOKEN")
                or (
                    f"{os.getenv('MILVUS_USERNAME')}:{os.getenv('MILVUS_PASSWORD')}"
                    if os.getenv("MILVUS_USERNAME") and os.getenv("MILVUS_PASSWORD")
                    else None
                )
                or os.getenv("QDRANT_API_KEY")
            ),
            milvus_database=os.getenv("MILVUS_DATABASE", os.getenv("MILVUS_DB_NAME", "default")),
            milvus_collection_prefix=os.getenv(
                "MILVUS_COLLECTION_PREFIX",
                os.getenv(
                    "MILVUS_COLLECTION",
                    os.getenv(
                        "QDRANT_COLLECTION_PREFIX",
                        os.getenv("QDRANT_COLLECTION", "hello_agents"),
                    ),
                ),
            ),
            milvus_vector_size=int(
                os.getenv("MILVUS_VECTOR_SIZE", os.getenv("QDRANT_VECTOR_SIZE", "1536"))
            ),
            milvus_metric_type=os.getenv(
                "MILVUS_METRIC_TYPE",
                os.getenv("QDRANT_DISTANCE", "COSINE"),
            ).upper(),
            milvus_timeout=int(os.getenv("MILVUS_TIMEOUT", os.getenv("QDRANT_TIMEOUT", "30"))),
            neo4j_uri=os.getenv("NEO4J_URI"),
            neo4j_user=os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER"),
            neo4j_password=os.getenv("NEO4J_PASSWORD"),
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
            document_db_path=os.getenv(
                "DOCUMENT_DB_PATH",
                "hello_agents_memory.db",
            ),
            mcp_enabled=os.getenv("MCP_ENABLED", "false").lower() == "true",
            mcp_config_path=os.getenv("MCP_CONFIG_PATH", "mcp_servers.json"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert the config to a plain dictionary."""
        return asdict(self)

    def to_memory_config(self) -> "MemoryConfig":
        """Build a memory config view from the shared runtime config."""
        from ..memory.base import MemoryConfig

        return MemoryConfig(
            enabled=self.memory_enabled,
            top_k=self.memory_top_k,
            working_ttl_seconds=self.working_ttl_seconds,
            episodic_recency_half_life_hours=self.episodic_recency_half_life_hours,
            context_enabled=self.context_enabled,
            context_max_chars=self.context_max_chars,
            context_top_k_per_section=self.context_top_k_per_section,
            context_score_threshold=self.context_score_threshold,
            context_weight_relevance=self.context_weight_relevance,
            context_weight_recency=self.context_weight_recency,
            context_weight_causality=self.context_weight_causality,
            context_weight_credibility=self.context_weight_credibility,
            context_weight_scarcity=self.context_weight_scarcity,
            context_weight_task_dependency=self.context_weight_task_dependency,
            embedding_model=self.embedding_model,
            embedding_base_url=self.embedding_base_url,
            embedding_api_key=self.embedding_api_key,
            embedding_timeout=self.embedding_timeout,
            milvus_uri=self.milvus_uri,
            milvus_token=self.milvus_token,
            milvus_database=self.milvus_database,
            milvus_collection_prefix=self.milvus_collection_prefix,
            milvus_vector_size=self.milvus_vector_size,
            milvus_metric_type=self.milvus_metric_type,
            milvus_timeout=self.milvus_timeout,
            neo4j_uri=self.neo4j_uri,
            neo4j_user=self.neo4j_user,
            neo4j_password=self.neo4j_password,
            neo4j_database=self.neo4j_database,
            document_db_path=self.document_db_path,
        )
