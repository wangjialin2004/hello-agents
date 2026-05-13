"""Milvus-backed vector storage for memory retrieval."""

from __future__ import annotations

import json
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from ..core.exceptions import ConfigurationError, ToolExecutionError
from ..memory.base import MemoryConfig, MemoryItem


class MilvusStore:
    """Minimal REST client for Milvus collections used by memory types."""

    def __init__(self, config: MemoryConfig) -> None:
        self.base_url = config.milvus_uri.rstrip("/") + "/" if config.milvus_uri else ""
        self.token = config.milvus_token
        self.database = config.milvus_database
        self.collection_prefix = config.milvus_collection_prefix
        self.vector_size = config.milvus_vector_size
        self.metric_type = config.milvus_metric_type.upper()
        self.timeout = config.milvus_timeout
        self.available = False

        self.refresh_availability()

    def verify_connectivity(self) -> None:
        """Ensure the Milvus service is reachable."""
        if not self.base_url:
            raise ConfigurationError("Milvus URI must be configured.")
        self._request("POST", "v2/vectordb/collections/list", self._db_payload())

    def refresh_availability(self) -> bool:
        """Probe service availability and cache the result."""
        try:
            self.verify_connectivity()
        except (ConfigurationError, ToolExecutionError):
            self.available = False
        else:
            self.available = True
        return self.available

    def collection_name(self, memory_type: str) -> str:
        """Return the collection name for a memory type."""
        return f"{self.collection_prefix}_{memory_type}"

    def ensure_collection(self, memory_type: str) -> None:
        """Create and load the collection on demand when it does not exist."""
        if not self.available and not self.refresh_availability():
            raise ConfigurationError("Milvus is unavailable.")
        collection = self.collection_name(memory_type)
        if not self._has_collection(collection):
            self._request(
                "POST",
                "v2/vectordb/collections/create",
                {
                    **self._db_payload(),
                    "collectionName": collection,
                    "dimension": self.vector_size,
                    "metricType": self.metric_type,
                    "primaryFieldName": "id",
                    "vectorFieldName": "vector",
                    "idType": "VarChar",
                    "autoID": False,
                    "params": {"max_length": 128},
                },
            )
        self._request(
            "POST",
            "v2/vectordb/collections/load",
            {
                **self._db_payload(),
                "collectionName": collection,
            },
        )

    def upsert(self, memory_type: str, item: MemoryItem, vector: list[float]) -> None:
        """Persist a vector for a memory item."""
        self.ensure_collection(memory_type)
        self._request(
            "POST",
            "v2/vectordb/entities/upsert",
            {
                **self._db_payload(),
                "collectionName": self.collection_name(memory_type),
                "data": [
                    {
                        "id": item.id,
                        "vector": vector,
                    }
                ],
            },
        )

    def search(
        self,
        memory_type: str,
        vector: list[float],
        limit: int,
    ) -> list[dict[str, Any]]:
        """Search a memory collection using a query vector."""
        if limit <= 0:
            return []
        self.ensure_collection(memory_type)
        response = self._request(
            "POST",
            "v2/vectordb/entities/search",
            {
                **self._db_payload(),
                "collectionName": self.collection_name(memory_type),
                "data": [vector],
                "annsField": "vector",
                "limit": max(1, limit),
                "outputFields": ["id"],
            },
        )

        results = response.get("data") or []
        if results and isinstance(results[0], list):
            results = results[0]
        normalized: list[dict[str, Any]] = []
        for result in results:
            if not isinstance(result, dict):
                continue
            distance = float(result.get("distance") or result.get("score") or 0.0)
            normalized.append(
                {
                    "id": str(result.get("id", "")),
                    "score": self._distance_to_score(distance),
                    "distance": distance,
                }
            )
        return normalized

    def delete(self, memory_type: str, memory_id: str) -> bool:
        """Delete a vector from a memory collection."""
        if not self.available and not self.refresh_availability():
            return False
        self.ensure_collection(memory_type)
        response = self._request(
            "POST",
            "v2/vectordb/entities/delete",
            {
                **self._db_payload(),
                "collectionName": self.collection_name(memory_type),
                "filter": f"id == {json.dumps(memory_id, ensure_ascii=True)}",
            },
        )
        deleted = response.get("data")
        if isinstance(deleted, dict):
            return bool(deleted.get("deleteCount") or deleted.get("count"))
        return True

    def _has_collection(self, collection_name: str) -> bool:
        response = self._request(
            "POST",
            "v2/vectordb/collections/has",
            {
                **self._db_payload(),
                "collectionName": collection_name,
            },
        )
        data = response.get("data")
        if isinstance(data, dict):
            return bool(data.get("has"))
        return bool(data)

    def _distance_to_score(self, distance: float) -> float:
        if self.metric_type == "L2":
            return -distance
        return distance

    def _db_payload(self) -> dict[str, Any]:
        return {"dbName": self.database}

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        url = urljoin(self.base_url, path)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=True).encode("utf-8")

        request = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            self.available = False
            raise ToolExecutionError(
                f"Milvus request failed ({exc.code}): {detail or exc.reason}"
            ) from exc
        except URLError as exc:
            self.available = False
            raise ConfigurationError(f"Unable to connect to Milvus: {exc.reason}") from exc

        code = raw.get("code")
        if code not in (None, 0, 200):
            message = raw.get("message") or raw.get("msg") or raw.get("data") or "unknown error"
            self.available = False
            raise ToolExecutionError(f"Milvus request failed ({code}): {message}")
        self.available = True
        return raw
