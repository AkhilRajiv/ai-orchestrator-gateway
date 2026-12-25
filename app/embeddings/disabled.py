"""Zero-ML disabled embedding provider for CPU-only, CI, and minimal deployments."""

from __future__ import annotations

from app.embeddings.base import EmbeddingError, EmbeddingHealth, EmbeddingResult


class DisabledEmbedder:
    """Explicit no-op embedder that never imports ML libraries or fabricates vectors."""

    provider_id = "disabled"
    model_id = "none"
    dimension = 0
    is_available = False

    def encode_sync(self, _texts: list[str]) -> list[list[float]]:
        raise EmbeddingError(
            "Embeddings are disabled (EMBEDDING_MODE=disabled); no vectors available."
        )

    async def embed_texts(self, _texts: list[str]) -> EmbeddingResult:
        raise EmbeddingError(
            "Embeddings are disabled (EMBEDDING_MODE=disabled); no vectors available."
        )

    async def embed_query(self, _text: str) -> list[float]:
        raise EmbeddingError(
            "Embeddings are disabled (EMBEDDING_MODE=disabled); no vectors available."
        )

    async def health_check(self) -> EmbeddingHealth:
        return EmbeddingHealth(
            provider_id=self.provider_id,
            model_id=self.model_id,
            status="disabled",
            dimension=0,
            detail="EMBEDDING_MODE=disabled; semantic cache inactive.",
        )

    async def close(self) -> None:
        return None
