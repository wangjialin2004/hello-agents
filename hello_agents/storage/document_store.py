"""SQLite-backed storage for persisted memory documents."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable, Optional

from ..memory.base import MemoryItem, from_iso8601, to_iso8601


class DocumentStore:
    """Persist normalized memory items inside a local SQLite database."""

    def __init__(self, db_path: str) -> None:
        self.db_path = str(Path(db_path))
        self._initialize()

    def close(self) -> None:
        """Release any resources held by the store."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    summary TEXT,
                    metadata TEXT,
                    tags TEXT,
                    source TEXT,
                    importance REAL,
                    created_at TEXT,
                    updated_at TEXT,
                    expires_at TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_type_updated
                ON memory_items(memory_type, updated_at DESC)
                """
            )

    def save_item(self, item: MemoryItem) -> MemoryItem:
        """Upsert a memory item."""
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO memory_items (
                    id, memory_type, content, summary, metadata, tags, source,
                    importance, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    memory_type = excluded.memory_type,
                    content = excluded.content,
                    summary = excluded.summary,
                    metadata = excluded.metadata,
                    tags = excluded.tags,
                    source = excluded.source,
                    importance = excluded.importance,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    expires_at = excluded.expires_at
                """,
                (
                    item.id,
                    item.memory_type,
                    item.content,
                    item.summary,
                    json.dumps(item.metadata, ensure_ascii=True),
                    json.dumps(item.tags, ensure_ascii=True),
                    item.source,
                    item.importance,
                    to_iso8601(item.created_at),
                    to_iso8601(item.updated_at),
                    to_iso8601(item.expires_at),
                ),
            )
        return item

    def get_item(self, memory_id: str) -> Optional[MemoryItem]:
        """Fetch a single memory item."""
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                "SELECT * FROM memory_items WHERE id = ?",
                (memory_id,),
            ).fetchone()
        return self._row_to_item(row) if row else None

    def get_items(self, memory_ids: Iterable[str]) -> list[MemoryItem]:
        """Fetch multiple memory items by id."""
        ids = [memory_id for memory_id in memory_ids if memory_id]
        if not ids:
            return []

        placeholders = ",".join("?" for _ in ids)
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                f"SELECT * FROM memory_items WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        items = [self._row_to_item(row) for row in rows]
        order_map = {memory_id: index for index, memory_id in enumerate(ids)}
        return sorted(items, key=lambda item: order_map.get(item.id, len(order_map)))

    def get_recent_items(
        self,
        memory_type: Optional[str] = None,
        limit: int = 10,
    ) -> list[MemoryItem]:
        """Fetch recent items, optionally filtered by memory type."""
        query = "SELECT * FROM memory_items"
        parameters: list[object] = []
        if memory_type:
            query += " WHERE memory_type = ?"
            parameters.append(memory_type)
        query += " ORDER BY updated_at DESC LIMIT ?"
        parameters.append(max(1, limit))

        with closing(self._connect()) as connection, connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._row_to_item(row) for row in rows]

    def get_all_items(self, memory_type: Optional[str] = None) -> list[MemoryItem]:
        """Fetch all items, optionally filtered by memory type."""
        query = "SELECT * FROM memory_items"
        parameters: list[object] = []
        if memory_type:
            query += " WHERE memory_type = ?"
            parameters.append(memory_type)
        query += " ORDER BY updated_at DESC"

        with closing(self._connect()) as connection, connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._row_to_item(row) for row in rows]

    def count_items(self, memory_type: Optional[str] = None) -> int:
        """Count items, optionally filtered by memory type."""
        query = "SELECT COUNT(*) AS count FROM memory_items"
        parameters: list[object] = []
        if memory_type:
            query += " WHERE memory_type = ?"
            parameters.append(memory_type)

        with closing(self._connect()) as connection, connection:
            row = connection.execute(query, parameters).fetchone()
        return int(row["count"] if row else 0)

    def delete_item(self, memory_id: str) -> bool:
        """Delete a memory item by id."""
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "DELETE FROM memory_items WHERE id = ?",
                (memory_id,),
            )
        return cursor.rowcount > 0

    def _row_to_item(self, row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            memory_type=row["memory_type"],
            content=row["content"],
            summary=row["summary"] or "",
            metadata=json.loads(row["metadata"] or "{}"),
            tags=json.loads(row["tags"] or "[]"),
            source=row["source"] or "conversation",
            importance=float(row["importance"] or 0.5),
            created_at=from_iso8601(row["created_at"]) or MemoryItem(
                content=row["content"],
                memory_type=row["memory_type"],
            ).created_at,
            updated_at=from_iso8601(row["updated_at"]) or MemoryItem(
                content=row["content"],
                memory_type=row["memory_type"],
            ).updated_at,
            expires_at=from_iso8601(row["expires_at"]),
        )
