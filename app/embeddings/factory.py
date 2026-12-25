"""Configuration-driven factory for EmbeddingProvider and versioned Qdrant specs."""

from __future__ import annotations

from app.config import settings
from app.embeddings.base import (
    CollectionSpec,
    EmbeddingError,
    EmbeddingProvider,
    build_collection_name,
)
from app.embeddings.disabled import DisabledEmbedder
from app.embeddings.local_minilm import LocalMiniLMEmbedder


def create_embedding_provider(
    mode: str | None = None,
    *,
    model_id: str | None = None,
    expected_dimension: int | None = None,
) -> EmbeddingProvider:
    """Constructs the configured ``EmbeddingProvider`` without loading models on import.

    Supported modes:
      - ``disabled``: zero-ML no-op embedder.
      - ``local_minilm``: lazy ``all-MiniLM-L6-v2`` (384-dim) wrapper.
      - ``openai_compatible``: reserved for a future stage; raises ``EmbeddingError``.
    """
    resolved = (settings.EMBEDDING_MODE if mode is None else mode).strip().lower()
    if resolved == "disabled":
        return DisabledEmbedder()
    if resolved == "local_minilm":
        return LocalMiniLMEmbedder(
            model_id=model_id or settings.EMBEDDING_MODEL,
            expected_dimension=expected_dimension or settings.EMBEDDING_DIMENSION,
            device="cpu",
        )
    if resolved == "openai_compatible":
        raise EmbeddingError(
            "Embedding mode 'openai_compatible' is not yet implemented in Phase 3.2. "
            "Use 'disabled' or 'local_minilm'."
        )
    raise ValueError(
        f"Unsupported EMBEDDING_MODE '{mode}'. Expected one of: disabled, local_minilm, openai_compatible."
    )


def build_collection_spec(
    embedder: EmbeddingProvider,
    *,
    prefix: str | None = None,
    schema_version: int | None = None,
) -> CollectionSpec | None:
    """Returns a versioned Qdrant ``CollectionSpec`` or ``None`` when embeddings are disabled."""
    if not embedder.is_available or embedder.dimension <= 0:
        return None
    resolved_prefix = prefix or settings.QDRANT_CACHE_PREFIX
    resolved_schema = (
        settings.QDRANT_CACHE_SCHEMA_VERSION
        if schema_version is None
        else int(schema_version)
    )
    return CollectionSpec(
        name=build_collection_name(
            provider_id=embedder.provider_id,
            model_id=embedder.model_id,
            dimension=embedder.dimension,
            schema_version=resolved_schema,
            prefix=resolved_prefix,
        ),
        provider_id=embedder.provider_id,
        model_id=embedder.model_id,
        dimension=embedder.dimension,
        schema_version=resolved_schema,
    )
