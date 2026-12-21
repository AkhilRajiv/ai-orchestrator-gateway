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

    def search_cache(self, query_embedding: list[float], threshold: float):
        """
        Searches the cache for a highly similar past prompt using Qdrant's Query API
        and a dynamically injected threshold from config. Returns both payload AND score.
        """
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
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
    ):
        """Saves a successfully generated, non-PII AI response and analytical metadata into Qdrant."""
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=embedding,
                    payload={
                        "prompt": prompt,
                        "response": response,
                        "category": category,
                        "confidence_score": float(confidence),
                        "requires_action": bool(requires_action),
                        "reason_codes": list(reason_codes or []),
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
            ],
        )


# Initialize it as a singleton
vector_cache = SemanticCache()