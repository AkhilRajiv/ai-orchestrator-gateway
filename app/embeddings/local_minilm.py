"""Lazy optional SentenceTransformer embedder preserving all-MiniLM-L6-v2 (384-dim).

Imports ``sentence_transformers`` ONLY when explicitly loaded. Never downloads models
on module import or during CPU-only/disabled deployments.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from app.embeddings.base import (
    EmbeddingError,
    EmbeddingHealth,
    EmbeddingResult,
    validate_vector,
)
from app.providers.base import redact_secrets


class LocalMiniLMEmbedder:
    """Thread-safe lazy wrapper around local ``all-MiniLM-L6-v2`` (CPU, 384 dims)."""

    def __init__(
        self,
        *,
        model_id: str = "all-MiniLM-L6-v2",
        expected_dimension: int = 384,
        device: str = "cpu",
    ) -> None:
        if expected_dimension <= 0:
            raise ValueError("expected_dimension must be > 0.")
        self.provider_id = "local_minilm"
        self.model_id = model_id
        self.dimension = int(expected_dimension)
        self.device = device
        self._model: Any = None
        self._lock = threading.Lock()
        # Separate permanent load failures from recoverable transient inference errors.
        self._load_error: str | None = None
        self._last_inference_error: str | None = None

    @property
    def is_available(self) -> bool:
        return self._load_error is None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_id, device=self.device)
                self._load_error = None
                return self._model
            except Exception as exc:
                self._load_error = redact_secrets(f"{type(exc).__name__}: {exc}")[:200]
                raise EmbeddingError(
                    f"Failed to load local embedding model '{self.model_id}': {self._load_error}"
                ) from exc

    def encode_sync(self, texts: list[str]) -> list[list[float]]:
        """Synchronously encodes texts into validated float vectors (used by IntentClassifier)."""
        if not texts:
            return []
        model = self._ensure_model()
        try:
            raw_vectors = model.encode(texts)
        except Exception as exc:
            self._last_inference_error = redact_secrets(f"{type(exc).__name__}: {exc}")[:200]
            raise EmbeddingError(
                f"Embedding inference failed for '{self.model_id}': {self._last_inference_error}"
            ) from exc

        validated: list[list[float]] = []
        for raw in raw_vectors:
            row = raw.tolist() if hasattr(raw, "tolist") else list(raw)
            validated.append(validate_vector(row, self.dimension))
        # Successful encode clears any prior transient inference error.
        self._last_inference_error = None
        return validated

    async def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(
                vectors=(),
                provider_id=self.provider_id,
                model_id=self.model_id,
                dimension=self.dimension,
            )
        vectors = await asyncio.to_thread(self.encode_sync, list(texts))
        return EmbeddingResult(
            vectors=tuple(tuple(v) for v in vectors),
            provider_id=self.provider_id,
            model_id=self.model_id,
            dimension=self.dimension,
        )

    async def embed_query(self, text: str) -> list[float]:
        result = await self.embed_texts([text])
        if not result.vectors:
            raise EmbeddingError("Embedding provider returned no vector for query.")
        return list(result.vectors[0])

    async def health_check(self) -> EmbeddingHealth:
        if self._load_error is not None:
            return EmbeddingHealth(
                provider_id=self.provider_id,
                model_id=self.model_id,
                status="unavailable",
                dimension=self.dimension,
                detail=self._load_error,
            )
        if self._last_inference_error is not None:
            return EmbeddingHealth(
                provider_id=self.provider_id,
                model_id=self.model_id,
                status="degraded",
                dimension=self.dimension,
                detail=self._last_inference_error,
            )
        return EmbeddingHealth(
            provider_id=self.provider_id,
            model_id=self.model_id,
            status="healthy" if self._model is not None else "uninitialized",
            dimension=self.dimension,
            detail="Loaded in memory." if self._model is not None else "Lazy; not yet loaded.",
        )

    async def close(self) -> None:
        with self._lock:
            self._model = None
