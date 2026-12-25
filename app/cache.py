"""Tenant-isolated, embedding-versioned Qdrant semantic cache (Phase 3.2).

Key guarantees (ADR-004, ADR-007):
- Never imports ML packages or connects to Qdrant at module import time.
- Uses versioned collections derived from provider, model, dimension, and schema version.
- NEVER deletes, recreates, migrates, or writes into legacy ``orchestrator_cache``.
- Validates exact vector dimension and finiteness before every query and upsert.
- Degrades safely when embeddings are disabled or Qdrant is unreachable.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.embeddings import (
    LEGACY_QDRANT_COLLECTION,
    CollectionSpec,
    EmbeddingError,
    EmbeddingProvider,
    VectorDimensionMismatchError,
    build_collection_spec,
    create_embedding_provider,
    validate_vector,
)


def _extract_existing_vector_params(collection_info: Any) -> tuple[int | None, Any]:
    """Extracts declared vector dimension and distance metric from a Qdrant CollectionInfo."""
    cfg = getattr(collection_info, "config", None)
    params = getattr(cfg, "params", None)
    vectors = getattr(params, "vectors", None)
    if vectors is None or isinstance(vectors, dict):
        # Named vector dict unsupported by single-vector semantic cache
        return None, None
    size = getattr(vectors, "size", None)
    distance = getattr(vectors, "distance", None)
    return (size if isinstance(size, int) and not isinstance(size, bool) else None), distance


class SemanticCache:
    def __init__(
        self,
        url: str | None = None,
        *,
        embedder: EmbeddingProvider | None = None,
        collection_spec: CollectionSpec | None = None,
        client: Any = None,
        prefix: str | None = None,
        schema_version: int | None = None,
    ) -> None:
        self.url = url or settings.QDRANT_URL
        self._client = client
        self._collection_lock = threading.Lock()
        self._collection_ready = False

        if embedder is not None:
            self.embedder: EmbeddingProvider | None = embedder
        else:
            try:
                self.embedder = create_embedding_provider()
            except EmbeddingError:
                self.embedder = None

        if collection_spec is not None:
            if collection_spec.name == LEGACY_QDRANT_COLLECTION:
                raise ValueError(
                    f"Versioned SemanticCache refuses to target legacy collection '{LEGACY_QDRANT_COLLECTION}'."
                )
            self.collection_spec: CollectionSpec | None = collection_spec
        elif self.embedder is not None:
            self.collection_spec = build_collection_spec(
                self.embedder,
                prefix=prefix,
                schema_version=schema_version,
            )
        else:
            self.collection_spec = None

        if self.collection_spec is not None:
            self.collection_name: str = self.collection_spec.name
            self.vector_size: int | None = self.collection_spec.dimension
        else:
            self.collection_name = ""
            self.vector_size = None

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = QdrantClient(url=self.url)
        return self._client

    @client.setter
    def client(self, value: Any) -> None:
        self._client = value

    @property
    def is_enabled(self) -> bool:
        return bool(self.collection_name and self.vector_size and self.vector_size > 0)

    def _assert_not_legacy_collection(self) -> None:
        if getattr(self, "collection_name", "") == LEGACY_QDRANT_COLLECTION:
            raise ValueError(
                f"Refusing to access, create, or modify legacy collection '{LEGACY_QDRANT_COLLECTION}'."
            )

    def _verify_existing_collection(self) -> None:
        info = self.client.get_collection(self.collection_name)
        existing_size, existing_distance = _extract_existing_vector_params(info)
        if existing_size is None:
            raise VectorDimensionMismatchError(
                f"Existing Qdrant collection '{self.collection_name}' has unexpected or incompatible vector config."
            )
        if existing_size != self.vector_size:
            raise VectorDimensionMismatchError(
                f"Qdrant collection '{self.collection_name}' dimension mismatch: "
                f"collection has {existing_size}, expected {self.vector_size}."
            )
        if existing_distance is None:
            raise VectorDimensionMismatchError(
                f"Existing Qdrant collection '{self.collection_name}' is missing distance metric metadata."
            )
        dist_name = (
            existing_distance.value
            if hasattr(existing_distance, "value")
            else str(existing_distance)
        ).upper()
        if dist_name != models.Distance.COSINE.value.upper():
            raise VectorDimensionMismatchError(
                f"Qdrant collection '{self.collection_name}' distance mismatch: "
                f"collection uses '{dist_name}', expected '{models.Distance.COSINE.value}'."
            )

    def ensure_collection(self) -> None:
        """Lazily and safely creates or verifies the versioned collection.

        - Never touches legacy ``orchestrator_cache``.
        - Verifies both dimension and COSINE distance when collection already exists.
        - Handles concurrent creation races by re-verifying existing metadata.
        """
        if not self.is_enabled:
            return
        self._assert_not_legacy_collection()
        if self._collection_ready:
            return
        lock = getattr(self, "_collection_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._collection_lock = lock
        with lock:
            if self._collection_ready:
                return
            if self.client.collection_exists(self.collection_name):
                self._verify_existing_collection()
            else:
                try:
                    self.client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=models.VectorParams(
                            size=int(self.vector_size),
                            distance=models.Distance.COSINE,
                        ),
                    )
                except Exception as exc:
                    # Handle race where another replica created the collection simultaneously.
                    if self.client.collection_exists(self.collection_name):
                        self._verify_existing_collection()
                    else:
                        raise exc
            self._collection_ready = True

    def _validate_if_configured(self, embedding: list[float]) -> list[float]:
        expected = getattr(self, "vector_size", None)
        if expected is not None:
            return validate_vector(embedding, int(expected))
        return list(embedding)

    def _embedding_metadata(self) -> dict[str, Any]:
        spec = getattr(self, "collection_spec", None)
        if spec is None:
            return {}
        return {
            "embedding_provider": spec.provider_id,
            "embedding_model": spec.model_id,
            "embedding_dim": spec.dimension,
            "cache_schema_version": spec.schema_version,
        }

    def search_cache(
        self,
        query_embedding: list[float] | None,
        threshold: float,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Searches the versioned cache using Qdrant's Query API with strict tenant filtering."""
        if not getattr(self, "collection_name", ""):
            return None
        self._assert_not_legacy_collection()
        if query_embedding is None:
            return None

        validated_query = self._validate_if_configured(query_embedding)
        if getattr(self, "collection_spec", None) is not None:
            self.ensure_collection()

        query_filter = None
        if tenant_id is not None:
            must = [
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=str(tenant_id)),
                )
            ]
            if user_id is not None:
                must.append(
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=str(user_id)),
                    )
                )
            query_filter = models.Filter(must=must)

        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=validated_query,
            query_filter=query_filter,
            limit=1,
            score_threshold=threshold,
        ).points

        if search_result:
            hit = search_result[0]
            return {
                "payload": hit.payload or {},
                "score": hit.score,
            }
        return None

    def store_in_cache(
        self,
        prompt: str,
        embedding: list[float] | None,
        response: str,
        category: str,
        confidence: float,
        requires_action: bool = False,
        reason_codes: list[str] | None = None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        conversation_id: str | None = None,
    ) -> bool:
        """Saves a non-PII AI response and versioned embedding/tenant metadata into Qdrant."""
        if not getattr(self, "collection_name", ""):
            return False
        self._assert_not_legacy_collection()
        if embedding is None:
            return False

        validated_vec = self._validate_if_configured(embedding)
        if getattr(self, "collection_spec", None) is not None:
            self.ensure_collection()

        payload: dict[str, Any] = {
            "prompt": prompt,
            "response": response,
            "category": category,
            "confidence_score": float(confidence),
            "requires_action": bool(requires_action),
            "reason_codes": list(reason_codes or []),
            "created_at": datetime.now(timezone.utc).isoformat(),
            **self._embedding_metadata(),
        }
        if tenant_id is not None:
            payload["tenant_id"] = str(tenant_id)
        if user_id is not None:
            payload["user_id"] = str(user_id)
        if conversation_id is not None:
            payload["conversation_id"] = str(conversation_id)

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=validated_vec,
                    payload=payload,
                )
            ],
        )
        return True


# Lazy singleton management — importing app.cache performs ZERO Qdrant network connections.
_vector_cache_instance: SemanticCache | None = None


def get_vector_cache(url: str | None = None) -> SemanticCache:
    global _vector_cache_instance
    if _vector_cache_instance is None:
        _vector_cache_instance = SemanticCache(url=url)
    return _vector_cache_instance


def reset_vector_cache() -> None:
    global _vector_cache_instance
    _vector_cache_instance = None


class _LazyVectorCacheProxy:
    """Backward-compatible proxy for `from app.cache import vector_cache` without import-time I/O."""

    @property
    def is_initialized(self) -> bool:
        return _vector_cache_instance is not None

    def __getattr__(self, name: str):
        return getattr(get_vector_cache(), name)


vector_cache = _LazyVectorCacheProxy()
