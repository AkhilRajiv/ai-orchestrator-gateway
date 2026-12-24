from uuid import uuid4
from datetime import datetime, timezone
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.config import settings


class SemanticCache:
    def __init__(self, url: str | None = None):
        # Use centralized Qdrant URL from config (defaults to localhost:6333)
        self.url = url or settings.QDRANT_URL
        self.client = QdrantClient(url=self.url)
        self.collection_name = "orchestrator_cache"
        self.vector_size = 384  # Exact output dimension size of our all-MiniLM-L6-v2 model

        # Boot up the database collection if it doesn't exist yet
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def search_cache(
        self,
        query_embedding: list[float],
        threshold: float,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ):
        """
        Searches the cache for a highly similar past prompt using Qdrant's Query API.
        When ``tenant_id`` is provided, strictly enforces tenant-scoped filtering (ADR-007).
        """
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
            query=query_embedding,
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
        embedding: list[float],
        response: str,
        category: str,
        confidence: float,
        requires_action: bool = False,
        reason_codes: list[str] | None = None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        conversation_id: str | None = None,
    ):
        """Saves a successfully generated, non-PII AI response and tenant metadata into Qdrant."""
        payload = {
            "prompt": prompt,
            "response": response,
            "category": category,
            "confidence_score": float(confidence),
            "requires_action": bool(requires_action),
            "reason_codes": list(reason_codes or []),
            "created_at": datetime.now(timezone.utc).isoformat(),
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
                    vector=embedding,
                    payload=payload,
                )
            ],
        )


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