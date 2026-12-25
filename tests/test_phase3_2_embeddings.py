"""Phase 3.2 tests: embedding abstraction, lazy loading, versioned Qdrant collections, and graceful degradation."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np

from app.cache import SemanticCache
from app.embeddings import (
    LEGACY_QDRANT_COLLECTION,
    CollectionSpec,
    DisabledEmbedder,
    EmbeddingError,
    EmbeddingProvider,
    LocalMiniLMEmbedder,
    VectorDimensionMismatchError,
    build_collection_name,
    build_collection_spec,
    create_embedding_provider,
    validate_vector,
)


def _fake_collection_info(size: int, distance: str = "Cosine") -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(vectors=SimpleNamespace(size=size, distance=distance))
        )
    )


class TestEmbeddingContractsAndFactory(unittest.TestCase):
    def test_disabled_embedder_protocol_and_no_fabricated_vectors(self):
        emb = DisabledEmbedder()
        self.assertIsInstance(emb, EmbeddingProvider)
        self.assertFalse(emb.is_available)
        self.assertEqual(emb.dimension, 0)
        self.assertIsNone(build_collection_spec(emb))

        with self.assertRaises(EmbeddingError):
            emb.encode_sync(["hello"])
        with self.assertRaises(EmbeddingError):
            asyncio.run(emb.embed_texts(["hello"]))
        with self.assertRaises(EmbeddingError):
            asyncio.run(emb.embed_query("hello"))

        health = asyncio.run(emb.health_check())
        self.assertEqual(health.status, "disabled")
        self.assertEqual(health.dimension, 0)

    def test_factory_selection_and_invalid_modes(self):
        dis = create_embedding_provider("disabled")
        self.assertIsInstance(dis, DisabledEmbedder)

        loc = create_embedding_provider("local_minilm")
        self.assertIsInstance(loc, LocalMiniLMEmbedder)
        self.assertEqual(loc.dimension, 384)
        self.assertFalse(loc.is_loaded)

        with self.assertRaises(EmbeddingError):
            create_embedding_provider("openai_compatible")
        with self.assertRaises(ValueError):
            create_embedding_provider("bogus_mode")

    def test_cpu_only_import_does_not_load_ml_packages(self):
        code = (
            "import sys;"
            "import app.embeddings, app.cache, app.nlp;"
            "p = app.embeddings.create_embedding_provider('disabled');"
            "assert p.provider_id == 'disabled';"
            "forbidden = ('torch', 'transformers', 'sentence_transformers');"
            "loaded = [m for m in forbidden if m in sys.modules];"
            "assert not loaded, f'ML packages loaded eagerly: {loaded}';"
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_local_minilm_mocked_lazy_batch_and_failure(self):
        created_models = []

        class _FakeST:
            def __init__(self, model_id: str, device: str = "cpu"):
                created_models.append((model_id, device))

            def encode(self, texts):
                return np.full((len(texts), 384), 0.25, dtype=np.float32)

        fake_mod = types.ModuleType("sentence_transformers")
        fake_mod.SentenceTransformer = _FakeST

        with patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
            emb = LocalMiniLMEmbedder()
            self.assertFalse(emb.is_loaded)
            self.assertEqual(created_models, [])

            res = asyncio.run(emb.embed_texts(["one", "two"]))
            self.assertTrue(emb.is_loaded)
            self.assertEqual(created_models, [("all-MiniLM-L6-v2", "cpu")])
            self.assertEqual(res.dimension, 384)
            self.assertEqual(len(res.vectors), 2)
            self.assertEqual(len(res.vectors[0]), 384)

            q = asyncio.run(emb.embed_query("query"))
            self.assertEqual(len(q), 384)

            health = asyncio.run(emb.health_check())
            self.assertEqual(health.status, "healthy")

            # Close clears loaded handle
            asyncio.run(emb.close())
            self.assertFalse(emb.is_loaded)

        # Missing model / load failure surfaces cleanly as EmbeddingError
        class _BrokenST:
            def __init__(self, *_a, **_kw):
                raise OSError("model not cached locally")

        broken_mod = types.ModuleType("sentence_transformers")
        broken_mod.SentenceTransformer = _BrokenST
        with patch.dict(sys.modules, {"sentence_transformers": broken_mod}):
            emb_bad = LocalMiniLMEmbedder()
            with self.assertRaises(EmbeddingError):
                asyncio.run(emb_bad.embed_query("hello"))
            self.assertFalse(emb_bad.is_available)
            self.assertEqual(asyncio.run(emb_bad.health_check()).status, "unavailable")

    def test_vector_validation_and_collection_naming(self):
        vec = validate_vector([0.1, 0.2, 0.3], 3)
        self.assertEqual(vec, [0.1, 0.2, 0.3])

        with self.assertRaises(VectorDimensionMismatchError):
            validate_vector([0.1, 0.2], 3)
        with self.assertRaises(VectorDimensionMismatchError):
            validate_vector([0.1, float("nan"), 0.3], 3)
        with self.assertRaises(VectorDimensionMismatchError):
            validate_vector([0.1, float("inf"), 0.3], 3)

        name_a = build_collection_name(
            provider_id="local_minilm",
            model_id="all-MiniLM-L6-v2",
            dimension=384,
            schema_version=1,
        )
        name_b = build_collection_name(
            provider_id="openai_compatible",
            model_id="text-embedding-3-small",
            dimension=1536,
            schema_version=1,
        )
        self.assertEqual(name_a, "aog_cache_local_minilm_all_minilm_l6_v2_384_v1")
        self.assertNotEqual(name_a, name_b)
        self.assertNotEqual(name_a, LEGACY_QDRANT_COLLECTION)

        with self.assertRaises(ValueError):
            build_collection_name(
                provider_id="x",
                model_id="y",
                dimension=0,
                schema_version=1,
            )


class TestVersionedSemanticCacheAndNlpDegradation(unittest.TestCase):
    def test_legacy_collection_is_never_targeted_or_modified(self):
        legacy_spec = CollectionSpec(
            name=LEGACY_QDRANT_COLLECTION,
            provider_id="local_minilm",
            model_id="all-MiniLM-L6-v2",
            dimension=384,
            schema_version=1,
        )
        with self.assertRaises(ValueError):
            SemanticCache(embedder=LocalMiniLMEmbedder(), collection_spec=legacy_spec, client=MagicMock())

    def test_disabled_embedder_disables_cache_gracefully_without_qdrant_io(self):
        client = MagicMock()
        cache = SemanticCache(embedder=DisabledEmbedder(), client=client)
        self.assertFalse(cache.is_enabled)
        self.assertIsNone(cache.search_cache([0.1] * 4, 0.9))
        self.assertFalse(
            cache.store_in_cache("hi", [0.1] * 4, "hello", "general_chat", 0.9)
        )
        client.collection_exists.assert_not_called()
        client.create_collection.assert_not_called()
        client.query_points.assert_not_called()
        client.upsert.assert_not_called()

    def test_versioned_collection_metadata_tenant_filter_and_dimension_guard(self):
        emb = LocalMiniLMEmbedder(model_id="all-MiniLM-L6-v2", expected_dimension=4)
        client = MagicMock()
        client.collection_exists.return_value = False
        client.query_points.return_value = SimpleNamespace(points=[])

        cache = SemanticCache(embedder=emb, client=client, prefix="aog_cache", schema_version=1)
        expected_col = "aog_cache_local_minilm_all_minilm_l6_v2_4_v1"
        self.assertEqual(cache.collection_name, expected_col)
        # Lazy: no Qdrant calls during construction
        client.collection_exists.assert_not_called()

        tid, uid = str(uuid4()), str(uuid4())
        stored = cache.store_in_cache(
            "hi",
            [0.1, 0.2, 0.3, 0.4],
            "hello",
            "general_chat",
            0.92,
            tenant_id=tid,
            user_id=uid,
        )
        self.assertTrue(stored)
        client.create_collection.assert_called_once()
        self.assertEqual(
            client.create_collection.call_args.kwargs["collection_name"],
            expected_col,
        )
        point = client.upsert.call_args.kwargs["points"][0]
        self.assertEqual(point.payload["tenant_id"], tid)
        self.assertEqual(point.payload["user_id"], uid)
        self.assertEqual(point.payload["embedding_provider"], "local_minilm")
        self.assertEqual(point.payload["embedding_model"], "all-MiniLM-L6-v2")
        self.assertEqual(point.payload["embedding_dim"], 4)
        self.assertEqual(point.payload["cache_schema_version"], 1)
        self.assertIn("created_at", point.payload)

        # Search enforces tenant + user filter
        cache.search_cache([0.1, 0.2, 0.3, 0.4], 0.9, tenant_id=tid, user_id=uid)
        q_kw = client.query_points.call_args.kwargs
        self.assertEqual(q_kw["collection_name"], expected_col)
        self.assertEqual(len(q_kw["query_filter"].must), 2)

        # Wrong vector dimension rejected before hitting Qdrant
        client.query_points.reset_mock()
        with self.assertRaises(VectorDimensionMismatchError):
            cache.search_cache([0.1, 0.2], 0.9, tenant_id=tid)
        client.query_points.assert_not_called()

    def test_existing_incompatible_collection_fails_safely(self):
        emb = LocalMiniLMEmbedder(model_id="all-MiniLM-L6-v2", expected_dimension=384)
        client = MagicMock()
        client.collection_exists.return_value = True
        client.get_collection.return_value = _fake_collection_info(768)

        cache = SemanticCache(embedder=emb, client=client)
        with self.assertRaises(VectorDimensionMismatchError):
            cache.search_cache([0.1] * 384, 0.9)
        client.delete_collection.assert_not_called()
        client.create_collection.assert_not_called()

    def test_intent_classifier_falls_back_to_rules_on_runtime_embedding_failure(self):
        from app.nlp import IntentClassifier

        class _FlakyEmbedder:
            provider_id = "local_minilm"
            model_id = "mock"
            dimension = 4
            is_available = True

            def __init__(self):
                self.calls = 0

            def encode_sync(self, texts):
                self.calls += 1
                # Exemplar init succeeds (first 3 category batches); query fails
                if self.calls <= 3:
                    return [[0.5, 0.5, 0.0, 0.0] for _ in texts]
                raise EmbeddingError("transient embedding failure")

        clf = IntentClassifier(embedder=_FlakyEmbedder())
        result, vec = clf.classify_with_embedding("My Docker container throws a database error")
        self.assertIsNone(vec)
        self.assertEqual(result["classifier_mode"], "rule_based_fallback")
        self.assertEqual(result["category"], "technical_support")


if __name__ == "__main__":
    unittest.main()
