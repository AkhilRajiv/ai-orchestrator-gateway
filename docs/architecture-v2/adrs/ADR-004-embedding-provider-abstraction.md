# ADR-004: Embedding Provider Abstraction & Versioned Qdrant Collections

- **Status:** Approved (2026-12-23)
- **Scope:** Intent classification, semantic caching, and RAG retrieval

## Context & Problem

`app/nlp.py` eagerly imports `sentence_transformers` and loads `all-MiniLM-L6-v2` at module import time, while `app/cache.py` hardcodes `vector_size = 384` and connects to Qdrant on import. That breaks CPU-only lightweight gateway builds, prevents running without model downloads, and risks silent vector-dimension corruption if the embedding model changes.

## Options Considered

1. **Keep hardcoded `all-MiniLM-L6-v2` (384-dim) in `app/nlp.py`**
2. **Require a paid cloud embedding API**
3. **`EmbeddingProvider` protocol (optional local MiniLM + optional remote OpenAI-compatible adapter) + versioned Qdrant collections**

## Decision

Adopt **Option 3**:
- Introduce an async/lazy `EmbeddingProvider` protocol (`embed_texts`, `dimension`, `provider_id`, `model_id`, `health_check`, `close`).
- Support three modes via configuration:
  1. `disabled` (default for minimal CPU/CI builds — zero ML downloads; semantic cache skipped, intent falls back to lightweight rule/heuristic classifier).
  2. `local_minilm` (optional `local-ml` dependency extra reusing existing `all-MiniLM-L6-v2`, lazy-loaded in lifespan, respecting `HF_HOME`).
  3. `openai_compatible` (remote `/embeddings` endpoint via `httpx.AsyncClient`).
- Namespace Qdrant collections by `{prefix}_{model_slug}_{dim}_v{schema}` (e.g., `aog_cache_minilm_l6_v2_384_v1`) and store `embedding_model` + `cache_schema_version` on every point.

## Rationale

Preserves zero-cost local embeddings and the validated multi-prototype intent classifier (23/24 held-out accuracy) where desired, while allowing clean cloud/CPU deployments with zero model downloads and protecting Qdrant from dimension mismatches.

## Consequences & Trade-offs

- **Positive:** Clean container separation, zero import-time failures, safe model upgrades without corrupting existing vectors.
- **Negative:** Changing embedding models starts a fresh cache collection (cold cache until warmed); when `disabled`, semantic cache hits drop to 0%.

## Reconsideration Conditions

Revisit adding hybrid lexical (BM25) + vector retrieval or reranking when RAG over user-uploaded documents enters scope (post-V2.0).
