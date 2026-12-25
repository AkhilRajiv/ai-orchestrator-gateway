"""Provider-independent embedding contracts and versioned collection helpers (Phase 3.2).

Zero ML/GPU dependencies at import time. Remote embedding providers can implement
``EmbeddingProvider`` without changing cache or intent-classification callers.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Protocol, Sequence, runtime_checkable

LEGACY_QDRANT_COLLECTION = "orchestrator_cache"
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider is unavailable or fails to produce vectors."""


class VectorDimensionMismatchError(EmbeddingError):
    """Raised when vector or Qdrant collection dimensions do not match the declared model."""


def slugify_identifier(value: str) -> str:
    cleaned = _SLUG_RE.sub("_", (value or "").strip().lower()).strip("_")
    return cleaned or "unknown"


def build_collection_name(
    *,
    provider_id: str,
    model_id: str,
    dimension: int,
    schema_version: int = 1,
    prefix: str = "aog_cache",
) -> str:
    """Builds an explicit, collision-resistant Qdrant collection name (ADR-004).

    Format: ``{prefix}_{provider_slug}_{model_slug}_{dimension}_v{schema_version}``
    Guarantees the versioned name never collides with legacy ``orchestrator_cache``.
    """
    if dimension <= 0:
        raise ValueError("Embedding dimension must be > 0 to derive a collection name.")
    if schema_version < 1:
        raise ValueError("Cache schema_version must be >= 1.")
    name = (
        f"{slugify_identifier(prefix)}_"
        f"{slugify_identifier(provider_id)}_"
        f"{slugify_identifier(model_id)}_"
        f"{int(dimension)}_v{int(schema_version)}"
    )
    if name == LEGACY_QDRANT_COLLECTION:
        raise ValueError(
            f"Derived collection name must not collide with legacy '{LEGACY_QDRANT_COLLECTION}'."
        )
    return name


def validate_vector(vector: Sequence[float], expected_dimension: int) -> list[float]:
    """Validates exact vector length and finiteness before Qdrant read/write."""
    if expected_dimension <= 0:
        raise VectorDimensionMismatchError("Expected embedding dimension must be > 0.")
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes)):
        raise VectorDimensionMismatchError("Embedding vector must be a sequence of floats.")
    if len(vector) != expected_dimension:
        raise VectorDimensionMismatchError(
            f"Vector dimension mismatch: got {len(vector)}, expected {expected_dimension}."
        )
    out: list[float] = []
    for idx, val in enumerate(vector):
        if isinstance(val, bool):
            raise VectorDimensionMismatchError(
                f"Boolean value is not a valid embedding element at index {idx}."
            )
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise VectorDimensionMismatchError(
                f"Non-numeric embedding element at index {idx}."
            ) from exc
        if not math.isfinite(fval):
            raise VectorDimensionMismatchError(
                f"Non-finite embedding value at index {idx}."
            )
        out.append(fval)
    return out


@dataclass(frozen=True)
class CollectionSpec:
    """Versioned identity of a Qdrant collection bound to one embedding space."""

    name: str
    provider_id: str
    model_id: str
    dimension: int
    schema_version: int = 1


@dataclass(frozen=True)
class EmbeddingHealth:
    provider_id: str
    model_id: str
    status: Literal["healthy", "degraded", "disabled", "unavailable", "uninitialized"]
    dimension: int
    checked_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    detail: str = ""


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: tuple[tuple[float, ...], ...]
    provider_id: str
    model_id: str
    dimension: int

    def as_lists(self) -> list[list[float]]:
        return [list(v) for v in self.vectors]


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Asynchronous provider-independent embedding interface (ADR-004)."""

    provider_id: str
    model_id: str
    dimension: int
    is_available: bool

    async def embed_texts(self, texts: list[str]) -> EmbeddingResult: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def health_check(self) -> EmbeddingHealth: ...

    async def close(self) -> None: ...
