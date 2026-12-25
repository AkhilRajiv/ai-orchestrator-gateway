"""Phase 3.2.1 regression tests covering all 12 audit remediation items."""

from __future__ import annotations

import asyncio
import importlib
import sys
import threading
import time
import types
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from app.cache import SemanticCache
from app.circuit_breaker import CircuitBreaker
from app.config import settings
from app.embeddings import (
    LEGACY_QDRANT_COLLECTION,
    EmbeddingError,
    LocalMiniLMEmbedder,
    VectorDimensionMismatchError,
    validate_vector,
)
from app.providers import (
    ChatMessage,
    InferenceRequest,
    ModelPricing,
    ProviderError,
    ProviderErrorCode,
    UsageMetrics,
    estimate_cost_usd,
)


def _fake_collection_info(size: int, distance: str | None = "Cosine") -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(vectors=SimpleNamespace(size=size, distance=distance))
        )
    )


class _HalfOpenFakeRedis:
    """Thread/async-safe fake Redis supporting full CLOSED/OPEN/HALF-OPEN Lua scripts."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lock = asyncio.Lock()

    async def get(self, key: str):
        return self.kv.get(key)

    async def eval(self, script: str, numkeys: int, *args):
        async with self.lock:
            keys = list(args[:numkeys])
            argv = list(args[numkeys:])
            if "raw_cooldown" in script:
                state_key, cooldown_key, probe_key = keys
                now = float(argv[0])
                state = self.kv.get(state_key)
                if not state or state == "CLOSED":
                    return 0
                if state == "OPEN":
                    raw_cd = self.kv.get(cooldown_key)
                    if raw_cd is None or now >= float(raw_cd):
                        self.kv[state_key] = "HALF-OPEN"
                        self.kv[probe_key] = "1"
                        return 0
                    return 1
                if state == "HALF-OPEN":
                    if probe_key in self.kv:
                        return 1
                    self.kv[probe_key] = "1"
                    return 0
                return 0
            if "window_seconds" in script:
                state_key, breaker_key, cooldown_key, probe_key = keys
                threshold, cooldown_target = int(argv[0]), argv[1]
                state = self.kv.get(state_key) or "CLOSED"
                if state == "HALF-OPEN":
                    self.kv[state_key] = "OPEN"
                    self.kv[cooldown_key] = cooldown_target
                    self.kv.pop(breaker_key, None)
                    self.kv.pop(probe_key, None)
                    return "OPEN"
                failures = int(self.kv.get(breaker_key, "0")) + 1
                self.kv[breaker_key] = str(failures)
                if failures >= threshold:
                    self.kv[state_key] = "OPEN"
                    self.kv[cooldown_key] = cooldown_target
                    self.kv.pop(breaker_key, None)
                    self.kv.pop(probe_key, None)
                    return "OPEN"
                return "CLOSED"
            if "prev" in script:
                state_key, breaker_key, cooldown_key, probe_key = keys
                prev = self.kv.get(state_key) or "CLOSED"
                self.kv[state_key] = "CLOSED"
                self.kv.pop(breaker_key, None)
                self.kv.pop(cooldown_key, None)
                self.kv.pop(probe_key, None)
                return prev
            raise AssertionError("Unexpected Lua script")


def _load_main_for_async_tests():
    fake_redis = MagicMock()

    async def _noop(*_a, **_kw):
        return 1

    async def _noop_list(*_a, **_kw):
        return []

    async def _noop_get(*_a, **_kw):
        return None

    fake_redis.incr = _noop
    fake_redis.expire = _noop
    fake_redis.lrange = _noop_list
    fake_redis.rpush = _noop
    fake_redis.ltrim = _noop
    fake_redis.llen = _noop
    fake_redis.get = _noop_get
    fake_redis.eval = _noop
    fake_redis.ping = _noop

    sys.modules.pop("app.main", None)
    with (
        patch.object(settings, "LOCAL_INFERENCE_ENABLED", False),
        patch.object(settings, "EMBEDDING_MODE", "disabled"),
        patch("redis.asyncio.from_url", return_value=fake_redis),
    ):
        main_mod = importlib.import_module("app.main")
    return main_mod


class TestPhase321Remediation(unittest.TestCase):
    def test_01_direct_intent_classifier_respects_disabled_mode(self):
        from app.nlp import IntentClassifier

        with patch.object(settings, "EMBEDDING_MODE", "disabled"):
            with self.assertRaises(EmbeddingError):
                IntentClassifier()

    def test_02_03_chat_endpoint_runs_embedding_and_qdrant_off_event_loop(self):
        main_mod = _load_main_for_async_tests()
        event_loop_thread_ids: list[int] = []
        classify_thread_ids: list[int] = []
        qdrant_thread_ids: list[int] = []

        class _SlowClassifier:
            def classify_with_embedding(self, _prompt: str):
                classify_thread_ids.append(threading.get_ident())
                time.sleep(0.05)
                return (
                    {
                        "category": "general_chat",
                        "confidence": 0.9,
                        "is_followup": False,
                        "is_ambiguous": False,
                    },
                    [0.1] * 4,
                )

        class _SlowCache:
            def search_cache(self, **_kw):
                qdrant_thread_ids.append(threading.get_ident())
                time.sleep(0.05)
                return {
                    "score": 0.99,
                    "payload": {
                        "response": "cached ok",
                        "category": "general_chat",
                        "confidence_score": 0.95,
                        "requires_action": False,
                    },
                }

        async def _verify():
            event_loop_thread_ids.append(threading.get_ident())
            ticks = 0

            async def _ticker():
                nonlocal ticks
                for _ in range(8):
                    await asyncio.sleep(0.01)
                    ticks += 1

            fake_req = SimpleNamespace(
                state=SimpleNamespace(trace_id="t_async_check"),
                headers={},
                cookies={},
                client=SimpleNamespace(host="127.0.0.1"),
            )
            from app.schemas import ChatRequest

            with (
                patch.object(main_mod, "classifier", _SlowClassifier()),
                patch.object(main_mod, "vector_cache", _SlowCache()),
                patch.object(settings, "ALLOW_LEGACY_UNAUTH_CHAT", True),
            ):
                resp, _ = await asyncio.gather(
                    main_mod.chat_endpoint(
                        ChatRequest(prompt="hello world", session_id="async_t1"),
                        fake_req,
                    ),
                    _ticker(),
                )
            self.assertEqual(resp.response, "cached ok")
            self.assertTrue(classify_thread_ids)
            self.assertTrue(qdrant_thread_ids)
            self.assertNotEqual(classify_thread_ids[0], event_loop_thread_ids[0])
            self.assertNotEqual(qdrant_thread_ids[0], event_loop_thread_ids[0])
            self.assertGreaterEqual(ticks, 4, "Event loop must remain responsive during blocking calls")

        asyncio.run(_verify())

    def test_04_concurrent_ensure_collection_race_safe(self):
        emb = LocalMiniLMEmbedder(model_id="all-MiniLM-L6-v2", expected_dimension=4)
        state = {"exists": False, "create_calls": 0}
        state_lock = threading.Lock()
        client = MagicMock()

        def _exists(_name: str) -> bool:
            with state_lock:
                return state["exists"]

        def _create(**_kw):
            with state_lock:
                state["create_calls"] += 1
                if state["exists"]:
                    raise RuntimeError("409 Conflict: collection already exists")
                time.sleep(0.02)
                state["exists"] = True

        client.collection_exists.side_effect = _exists
        client.create_collection.side_effect = _create
        client.get_collection.return_value = _fake_collection_info(4, "Cosine")

        # Two independent SemanticCache instances race against the same Qdrant collection.
        cache_a = SemanticCache(embedder=emb, client=client, prefix="aog_cache", schema_version=1)
        cache_b = SemanticCache(embedder=emb, client=client, prefix="aog_cache", schema_version=1)
        barrier = threading.Barrier(2)
        errors: list[Exception] = []

        def _worker(c: SemanticCache):
            try:
                barrier.wait(timeout=5)
                c.ensure_collection()
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker, args=(cache_a,))
        t2 = threading.Thread(target=_worker, args=(cache_b,))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        self.assertEqual(errors, [])
        self.assertTrue(cache_a._collection_ready)
        self.assertTrue(cache_b._collection_ready)

    def test_05_collection_distance_mismatch_and_missing_distance_fail_safely(self):
        emb = LocalMiniLMEmbedder(model_id="all-MiniLM-L6-v2", expected_dimension=384)
        for bad_dist in ("Dot", "Euclid", None):
            client = MagicMock()
            client.collection_exists.return_value = True
            client.get_collection.return_value = _fake_collection_info(384, bad_dist)
            cache = SemanticCache(embedder=emb, client=client)
            with self.assertRaises(VectorDimensionMismatchError):
                cache.search_cache([0.1] * 384, 0.9)
            client.delete_collection.assert_not_called()
            client.create_collection.assert_not_called()

    def test_06_local_minilm_recovers_after_transient_inference_failure(self):
        state = {"fail": True}

        class _FlakyST:
            def __init__(self, *_a, **_kw):
                pass

            def encode(self, texts):
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("transient encoder glitch")
                return np.full((len(texts), 384), 0.1, dtype=np.float32)

        fake_mod = types.ModuleType("sentence_transformers")
        fake_mod.SentenceTransformer = _FlakyST

        with patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
            emb = LocalMiniLMEmbedder()
            with self.assertRaises(EmbeddingError):
                emb.encode_sync(["boom"])
            # Transient encode error does NOT permanently mark provider unavailable
            self.assertTrue(emb.is_available)
            self.assertEqual(asyncio.run(emb.health_check()).status, "degraded")

            vecs = emb.encode_sync(["recovered"])
            self.assertEqual(len(vecs), 1)
            self.assertEqual(len(vecs[0]), 384)
            self.assertEqual(asyncio.run(emb.health_check()).status, "healthy")

    def test_07_provider_error_redacts_credentials(self):
        raw = (
            "Auth failed: Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secret "
            "key1=gsk_1234567890abcdef key2=sk-abcdef1234567890 "
            "api_key=my_super_secret_value password='hidden-password' "
            "aog_live_12345678_abcdefghijklmnopqrstuvwxyz"
        )
        err = ProviderError(ProviderErrorCode.AUTH_ERROR, raw, provider_id="testp", http_status=401)
        rendered = str(err)
        for leak in (
            "eyJhbGciOiJIUzI1NiJ9.secret",
            "gsk_1234567890abcdef",
            "sk-abcdef1234567890",
            "my_super_secret_value",
            "hidden-password",
            "aog_live_12345678_abcdefghijklmnopqrstuvwxyz",
        ):
            self.assertNotIn(leak, rendered)
        self.assertIn("[REDACTED]", rendered)

    def test_08_validate_vector_rejects_booleans(self):
        with self.assertRaises(VectorDimensionMismatchError):
            validate_vector([True, False, 0.5], 3)
        with self.assertRaises(VectorDimensionMismatchError):
            validate_vector([1.0, False], 2)

    def test_09_independent_half_open_probe_leases_across_providers(self):
        redis = _HalfOpenFakeRedis()
        cb_a = CircuitBreaker(redis, failure_threshold=1, cooldown_seconds=0, provider_id="alpha")
        cb_b = CircuitBreaker(redis, failure_threshold=1, cooldown_seconds=0, provider_id="beta")

        async def _scenario():
            # Trip alpha into OPEN with expired cooldown
            self.assertEqual(await cb_a.record_failure(), "OPEN")
            # First caller wins alpha's HALF-OPEN canary probe
            self.assertFalse(await cb_a.is_open())
            self.assertEqual(await cb_a.get_state(), "HALF-OPEN")
            # Second concurrent caller is blocked on alpha's probe lease
            self.assertTrue(await cb_a.is_open())

            # Beta is completely independent and unaffected
            self.assertFalse(await cb_b.is_open())
            self.assertEqual(await cb_b.record_failure(), "OPEN")
            # Beta gets its own independent HALF-OPEN probe lease
            self.assertFalse(await cb_b.is_open())
            self.assertTrue(await cb_b.is_open())

            # Closing alpha does NOT affect beta's HALF-OPEN state
            await cb_a.record_success()
            self.assertEqual(await cb_a.get_state(), "CLOSED")
            self.assertEqual(await cb_b.get_state(), "HALF-OPEN")

        asyncio.run(_scenario())

    def test_10_legacy_collection_guard_blocks_mutated_stubs(self):
        cache = SemanticCache.__new__(SemanticCache)
        cache.collection_name = LEGACY_QDRANT_COLLECTION
        cache.vector_size = None
        cache.collection_spec = None
        cache.client = MagicMock()

        with self.assertRaises(ValueError):
            cache.search_cache([0.1] * 4, 0.9)
        with self.assertRaises(ValueError):
            cache.store_in_cache("hi", [0.1] * 4, "hello", "general_chat", 0.9)
        cache.client.query_points.assert_not_called()
        cache.client.upsert.assert_not_called()

    def test_11_non_usd_pricing_rejected(self):
        eur = ModelPricing(
            input_per_million=Decimal("1.00"),
            output_per_million=Decimal("2.00"),
            currency="EUR",
        )
        usage = UsageMetrics(prompt_tokens=100, completion_tokens=50, total_tokens=150)
        with self.assertRaises(ValueError):
            estimate_cost_usd(usage, eur)

    def test_12_inference_request_repr_omits_prompt_content(self):
        secret_prompt = "TOP_SECRET_USER_PROMPT_DO_NOT_LOG_98765"
        msg = ChatMessage(role="user", content=secret_prompt)
        req = InferenceRequest(
            messages=(msg,),
            model="mock-default",
            request_id="req_safe",
            trace_id="trace_safe",
        )
        self.assertNotIn(secret_prompt, repr(msg))
        self.assertNotIn(secret_prompt, str(msg))
        self.assertNotIn(secret_prompt, repr(req))
        self.assertNotIn(secret_prompt, str(req))
        self.assertIn("req_safe", repr(req))
        self.assertIn("messages=1", repr(req))


if __name__ == "__main__":
    unittest.main()
