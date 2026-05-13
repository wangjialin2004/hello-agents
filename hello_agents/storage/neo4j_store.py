"""Neo4j-backed graph storage for semantic memory relations."""

from __future__ import annotations

from typing import Any, Iterable, Optional

from ..core.exceptions import ConfigurationError, ToolExecutionError
from ..memory.base import MemoryConfig, MemoryItem, to_iso8601

try:
    from neo4j import GraphDatabase
except ImportError:  # pragma: no cover - environment specific.
    GraphDatabase = None


class Neo4jStore:
    """Persist semantic memory entities and their relationships in Neo4j."""

    def __init__(self, config: MemoryConfig) -> None:
        self.database = config.neo4j_database
        self.uri = config.neo4j_uri
        self.user = config.neo4j_user
        self.password = config.neo4j_password
        self.driver = None
        self.available = False
        self.refresh_availability()

    def refresh_availability(self) -> bool:
        """Probe graph availability and cache the result."""
        if GraphDatabase is None:
            self.available = False
            return False
        if not self.uri or not self.user or not self.password:
            self.available = False
            return False
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
            )
            self.driver.verify_connectivity()
        except Exception as exc:  # pragma: no cover - depends on external service.
            self.available = False
            self.driver = None
            return False
        self.available = True
        return True

    def save_memory(
        self,
        item: MemoryItem,
        entities: Optional[Iterable[dict[str, Any]]] = None,
        relations: Optional[Iterable[dict[str, Any]]] = None,
    ) -> None:
        """Upsert a semantic memory node and attach entities/relations."""
        if not self.available and not self.refresh_availability():
            return
        query = """
        MERGE (m:Memory {id: $id})
        SET m.memory_type = $memory_type,
            m.content = $content,
            m.summary = $summary,
            m.source = $source,
            m.importance = $importance,
            m.updated_at = $updated_at,
            m.created_at = $created_at
        """
        self._run(
            query,
            {
                "id": item.id,
                "memory_type": item.memory_type,
                "content": item.content,
                "summary": item.summary,
                "source": item.source,
                "importance": item.importance,
                "updated_at": to_iso8601(item.updated_at),
                "created_at": to_iso8601(item.created_at),
            },
        )

        for entity in entities or []:
            self._run(
                """
                MERGE (m:Memory {id: $memory_id})
                MERGE (e:Entity {name: $name})
                SET e.type = $entity_type
                MERGE (m)-[:HAS_ENTITY]->(e)
                """,
                {
                    "memory_id": item.id,
                    "name": str(entity.get("name", "")).strip(),
                    "entity_type": str(entity.get("type", "concept")),
                },
            )

        for relation in relations or []:
            relation_type = str(relation.get("type", "RELATED_TO")).upper()
            relation_type = "".join(
                char if char.isalnum() or char == "_" else "_"
                for char in relation_type
            ) or "RELATED_TO"
            self._run(
                f"""
                MERGE (source:Entity {{name: $source}})
                MERGE (target:Entity {{name: $target}})
                MERGE (memory:Memory {{id: $memory_id}})
                MERGE (source)-[r:{relation_type}]->(target)
                MERGE (memory)-[:MENTIONS_RELATION]->(source)
                MERGE (memory)-[:MENTIONS_RELATION]->(target)
                """,
                {
                    "source": str(relation.get("source", "")).strip(),
                    "target": str(relation.get("target", "")).strip(),
                    "memory_id": item.id,
                },
            )

    def get_entity_relationships(
        self,
        entity_name: str,
        limit: int = 5,
    ) -> list[dict[str, str]]:
        """Return relationship summaries for an entity."""
        if not self.available and not self.refresh_availability():
            return []
        records = self._run(
            """
            MATCH (source:Entity {name: $entity_name})-[r]->(target:Entity)
            RETURN source.name AS source, type(r) AS relation, target.name AS target
            LIMIT $limit
            """,
            {"entity_name": entity_name, "limit": max(1, limit)},
            fetch=True,
        )
        return [dict(record) for record in records]

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory node and attached edges."""
        if not self.available and not self.refresh_availability():
            return False
        result = self._run(
            """
            MATCH (m:Memory {id: $memory_id})
            DETACH DELETE m
            RETURN count(*) AS deleted
            """,
            {"memory_id": memory_id},
            fetch=True,
        )
        if not result:
            return False
        return bool(result[0].get("deleted", 0))

    def _run(
        self,
        query: str,
        parameters: dict[str, Any],
        *,
        fetch: bool = False,
    ) -> list[dict[str, Any]]:
        if self.driver is None and not self.refresh_availability():
            raise ToolExecutionError("Neo4j is unavailable.")
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query, parameters)
                return [record.data() for record in result] if fetch else []
        except Exception as exc:  # pragma: no cover - depends on external service.
            self.available = False
            self.driver = None
            raise ToolExecutionError(f"Neo4j query failed: {exc}") from exc
