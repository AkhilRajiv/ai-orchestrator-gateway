import importlib
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient
from pydantic import ValidationError


def _load_main_hardened():
    import app.dlq  # noqa: F401
    import app.observability  # noqa: F401

    fake_redis = MagicMock()
    fake_redis.ping = MagicMock()
    fake_cache = MagicMock()
    fake_cache.client.get_collections.return_value = []
    fake_cache.search_cache.return_value = None

    fake_cache_mod = types.ModuleType("app.cache")
    fake_cache_mod.vector_cache = fake_cache

    fake_local_mod = types.ModuleType("app.local_ml")

    class _FakeLocal:
        device = "cuda"
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"

        def generate_with_status(self, _ctx, _prompt, conversation_history=None):
            _ = conversation_history
            return (
                '{"answer":"degraded ok","intent_category":"general_chat","confidence_score":0.9,"requires_action":false}',
                np.array([-0.05], dtype=np.float32),
                False,
            )

    fake_local_mod.LocalInferenceEngine = _FakeLocal

    fake_tasks_mod = types.ModuleType("app.tasks")
    fake_task = MagicMock()
    fake_task.delay = MagicMock()
    fake_tasks_mod.audit_and_cache_response = fake_task

    fake_st = types.ModuleType("sentence_transformers")

    class _DummyST:
        def __init__(self, *_a, **_kw):
            pass

        def encode(self, texts):
            return np.zeros((len(texts), 384), dtype=np.float32)

    fake_st.SentenceTransformer = _DummyST

    from app.config import settings

    sys.modules.pop("app.main", None)
    sys.modules.pop("app.nlp", None)
    with (
        patch.object(settings, "LOCAL_INFERENCE_ENABLED", True),
        patch.object(settings, "EMBEDDING_MODE", "local_minilm"),
        patch("redis.asyncio.from_url", return_value=fake_redis),
        patch.dict(
            sys.modules,
            {
                "app.cache": fake_cache_mod,
                "app.local_ml": fake_local_mod,
                "app.tasks": fake_tasks_mod,
                "sentence_transformers": fake_st,
            },
        ),
    ):
        mod = importlib.import_module("app.main")
        importlib.import_module("app.nlp").get_classifier("local_minilm")
    return mod, fake_redis, fake_cache, fake_task


class TestSchemaAndConfigValidation(unittest.TestCase):
    def test_session_id_rejects_injection_and_excess_length(self):
        from app.schemas import ChatRequest

        self.assertEqual(ChatRequest(prompt="hi", session_id="sess_abc-123").session_id, "sess_abc-123")
        for bad in ("rate_limit:127.0.0.1", "a b", "../evil", "x" * 65, ""):
            with self.assertRaises(ValidationError):
                ChatRequest(prompt="hi", session_id=bad)

    def test_settings_rejects_invalid_bounds(self):
        from app.config import Settings

        with self.assertRaises(ValidationError):
            Settings(GROQ_API_KEY="dummy", NEAR_MISS_THRESHOLD=0.95, CACHE_SIMILARITY_THRESHOLD=0.80)
        with self.assertRaises(ValidationError):
            Settings(GROQ_API_KEY="dummy", RATE_LIMIT_PER_MINUTE=0)
        with self.assertRaises(ValidationError):
            Settings(GROQ_API_KEY="dummy", SEMAPHORE_LIMIT=0)
        with self.assertRaises(ValidationError):
            Settings(GROQ_API_KEY="dummy", LOCAL_TEMPERATURE=3.0)
        with self.assertRaises(ValidationError):
            Settings(GROQ_API_KEY="dummy", GROQ_TIMEOUT_SECONDS=0)
        with self.assertRaises(ValidationError):
            Settings(
                GROQ_API_KEY="dummy",
                INTENT_DRIFT_HIGH_THRESHOLD=0.50,
                INTENT_DRIFT_MODERATE_THRESHOLD=0.30,
            )


class TestHardeningAndDegradation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main, cls.fake_redis, cls.fake_cache, cls.fake_task = _load_main_hardened()
        cls.client = TestClient(cls.main.app, raise_server_exceptions=False)

    def setUp(self):
        self.fake_cache.search_cache.side_effect = None
        self.fake_cache.search_cache.return_value = None
        self.fake_task.delay.side_effect = None
        self.fake_task.delay.reset_mock()
        self.main.model_router.groq_client = None

    def test_dlq_admin_api_key_enforced_when_configured(self):
        from app.config import settings

        async def _empty_list(*_a, **_kw):
            return []

        orig_lrange = self.fake_redis.lrange
        self.fake_redis.lrange = _empty_list
        try:
            with patch.object(settings, "ADMIN_API_KEY", "test-admin-secret"):
                self.assertEqual(self.client.get("/api/v1/dlq").status_code, 401)
                self.assertEqual(
                    self.client.get("/api/v1/dlq", headers={"X-API-Key": "wrong"}).status_code,
                    401,
                )
                self.assertEqual(
                    self.client.get(
                        "/api/v1/dlq", headers={"X-API-Key": "test-admin-secret"}
                    ).status_code,
                    200,
                )
        finally:
            self.fake_redis.lrange = orig_lrange

    def test_qdrant_down_degrades_gracefully_to_inference(self):
        async def _noop(*_a, **_kw):
            return 1

        async def _noop_list(*_a, **_kw):
            return []

        self.fake_redis.incr = _noop
        self.fake_redis.expire = _noop
        self.fake_redis.lrange = _noop_list
        self.fake_redis.rpush = _noop
        self.fake_redis.ltrim = _noop
        self.fake_redis.eval = _noop
        self.fake_cache.search_cache.side_effect = ConnectionError("Qdrant unreachable")

        r = self.client.post("/api/v1/chat", json={"prompt": "hello", "session_id": "qdown_1"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["response"], "degraded ok")
        self.assertFalse(r.json()["metadata"]["cache_hit"])

    def test_celery_broker_down_returns_llm_response_with_audit_enqueued_false(self):
        async def _noop(*_a, **_kw):
            return 1

        async def _noop_list(*_a, **_kw):
            return []

        self.fake_redis.incr = _noop
        self.fake_redis.expire = _noop
        self.fake_redis.lrange = _noop_list
        self.fake_redis.rpush = _noop
        self.fake_redis.ltrim = _noop
        self.fake_redis.eval = _noop
        self.fake_task.delay.side_effect = RuntimeError("Broker unavailable")

        r = self.client.post("/api/v1/chat", json={"prompt": "hello", "session_id": "cdown_1"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["response"], "degraded ok")
        self.assertFalse(r.json()["metadata"]["audit_enqueued"])

    def test_unhandled_exception_hides_stack_trace_and_secrets(self):
        from fastapi import APIRouter

        rtr = APIRouter()

        @rtr.get("/__test_boom")
        async def _boom():
            raise RuntimeError("SECRET_DB_PASSWORD=supersecret")

        self.main.app.include_router(rtr)
        resp = self.client.get("/__test_boom")
        self.assertEqual(resp.status_code, 500)
        self.assertNotIn("supersecret", resp.text)
        self.assertNotIn("Traceback", resp.text)
        self.assertEqual(resp.json()["detail"], "Internal gateway error.")
        self.assertIn("trace_id", resp.json())

    def test_redis_down_allows_chat_gracefully_and_invalid_session_id_422(self):
        bad = self.client.post("/api/v1/chat", json={"prompt": "hi", "session_id": "rate_limit:x"})
        self.assertEqual(bad.status_code, 422)

        async def _fail(*_a, **_kw):
            raise ConnectionError("Redis offline")

        self.fake_redis.incr = _fail
        self.fake_redis.lrange = _fail
        self.fake_redis.rpush = _fail
        self.fake_redis.eval = _fail

        r = self.client.post("/api/v1/chat", json={"prompt": "hello", "session_id": "rdown_1"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["response"], "degraded ok")


if __name__ == "__main__":
    unittest.main()
