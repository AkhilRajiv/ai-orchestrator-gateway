"""Provider-independent embedding abstraction and versioned collection helpers (Phase 3.2)."""

from app.embeddings.base import (
    LEGACY_QDRANT_COLLECTION,
    CollectionSpec,
    EmbeddingError,
    EmbeddingHealth,
    EmbeddingProvider,
    EmbeddingResult,
    VectorDimensionMismatchError,
    build_collection_name,
    slugify_identifier,
    validate_vector,
)
from app.embeddings.disabled import DisabledEmbedder
from app.embeddings.factory import build_collection_spec, create_embedding_provider
from app.embeddings.local_minilm import LocalMiniLMEmbedder

__all__ = [
    "LEGACY_QDRANT_COLLECTION",
    "CollectionSpec",
    "DisabledEmbedder",
    "EmbeddingError",
    "EmbeddingHealth",
    "EmbeddingProvider",
    "EmbeddingResult",
    "LocalMiniLMEmbedder",
    "VectorDimensionMismatchError",
    "build_collection_name",
    "build_collection_spec",
    "create_embedding_provider",
    "slugify_identifier",
    "validate_vector",
]
