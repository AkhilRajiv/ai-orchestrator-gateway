import asyncio
import importlib
import os
import subprocess
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError


class _FakeAsyncRedis:
    def __init__(self, ping_ok: bool = True):
        self.ping_ok = ping_ok

    async def ping(self):
        return self.ping_ok

    async def incr(self, _key: str):
        return 1

    async def expire(self, _key: str, _ttl: int):
        return True

    async def llen(self, _key: str):
        return 0

    async def get(self, _key: str):
        return None

    async def lrange(self, _key: str, _s: int, _e: int):
        return []

    async def eval(self, *_args):
        return 0


class TestPhase11Decoupling(unittest.TestCase):
    def test_import_app_main_offline_cpu_only_no_ml_imports(self):
        """Proves app.main imports cleanly with zero provider keys, GPU, ML libraries, or DB/Redis I/O."""
        env = os.environ.copy()
        env.update({
            "PYTHONDONTWRITEBYTECODE": "1",
            "APP_ENV": "test",
            "GROQ_API_KEY": "",
            "EMBEDDING_MODE": "disabled",
            "LOCAL_INFERENCE_ENABLED": "false",
            "POSTGRES_ENABLED": "false",
        })
        code = (
            "import sys, app.main; "
            "bad = [m for m in ('torch', 'transformers', 'sentence_transformers') if m in sys.modules]; "
            "assert not bad, f'Unexpected ML imports: {bad}'; "
            "assert app.main.local_llm is None, 'local_llm should be None when disabled'; "
            "from app.cache import vector_cache; "
            "assert not vector_cache.is_initialized, 'vector_cache must not connect on import'; "
            "print('OFFLINE_CPU_IMPORT_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("OFFLINE_CPU_IMPORT_OK", proc.stdout)

    def test_rule_based_classifier_zero_ml_and_none_embedding(self):
        from app.nlp import RuleBasedIntentClassifier

        clf = RuleBasedIntentClassifier()
        res, emb = clf.classify_with_embedding("How do I fix a CORS error in FastAPI?")
        self.assertEqual(res["category"], "technical_support")
        self.assertIsNone(emb)

        fin, emb2 = clf.classify_with_embedding("I need a refund for my cancelled billing charge.")
        self.assertEqual(fin["category"], "financial_policy")
        self.assertIsNone(emb2)

        amb, _ = clf.classify_with_embedding("hmm")
        self.assertTrue(amb["is_ambiguous"])
        self.assertEqual(amb["category"], "general_chat")

    def test_settings_fail_closed_in_staging_and_production(self):
        from app.config import Settings

        # Dev allows legacy unauth chat and empty GROQ_API_KEY
        dev = Settings(APP_ENV="development", GROQ_API_KEY="", EMBEDDING_MODE="disabled")
        self.assertEqual(dev.GROQ_API_KEY, "")
        self.assertEqual(dev.EMBEDDING_MODE, "disabled")
        self.assertFalse(dev.LOCAL_INFERENCE_ENABLED)

        # Staging/production reject legacy unauth chat and wildcard CORS
        for env_name in ("staging", "production"):
            with self.assertRaises(ValidationError):
                Settings(APP_ENV=env_name, ALLOW_LEGACY_UNAUTH_CHAT=True)
            with self.assertRaises(ValidationError):
                Settings(
                    APP_ENV=env_name,
                    ALLOW_LEGACY_UNAUTH_CHAT=False,
                    CORS_ALLOWED_ORIGINS="*",
                )

        # Metrics auth requires token when enabled
        with self.assertRaises(ValidationError):
            Settings(METRICS_REQUIRE_AUTH=True, METRICS_AUTH_TOKEN="")

        # Invalid enum values rejected
        with self.assertRaises(ValidationError):
            Settings(APP_ENV="invalid")
        with self.assertRaises(ValidationError):
            Settings(EMBEDDING_MODE="unknown_mode")

    def test_router_handles_disabled_local_engine_gracefully(self):
        from app.router import HybridRouter

        router = HybridRouter(local_engine=None, redis_client=MagicMock())
        raw, source, conf, reasons = asyncio.run(
            router._execute_local(
                prompt="hi",
                context="sys",
                semaphore=asyncio.Semaphore(1),
                intent_category="general_chat",
            )
        )
        self.assertEqual(source, "fallback_local_error")
        self.assertEqual(conf, 0.0)
        self.assertIn("LOCAL_INFERENCE_DISABLED", reasons)
        self.assertIn("answer", raw)

    def test_tasks_skips_qdrant_when_embedding_is_none(self):
        fake_cache_mod = types.ModuleType("app.cache")
        fake_vec = MagicMock()
        fake_cache_mod.vector_cache = fake_vec
        sys.modules.pop("app.tasks", None)
        with patch.dict(sys.modules, {"app.cache": fake_cache_mod}):
            tasks = importlib.import_module("app.tasks")

        res = tasks.audit_and_cache_response(
            prompt="hello",
            prompt_embedding=None,
            response="world",
            category="general_chat",
            confidence=0.95,
            reason_codes=[],
            allow_cache=True,
        )
        self.assertEqual(res["status"], "skipped_no_embedding")
        fake_vec.store_in_cache.assert_not_called()

    def test_ready_chat_gate_and_metrics_auth_when_decoupled(self):
        import app.dlq  # noqa: F401
        import app.observability  # noqa: F401
        from app.config import settings
        from app.nlp import reset_classifier

        fake_redis = _FakeAsyncRedis(ping_ok=True)
        sys.modules.pop("app.main", None)
        reset_classifier()
        with (
            patch.object(settings, "GROQ_API_KEY", ""),
            patch.object(settings, "LOCAL_INFERENCE_ENABLED", False),
            patch.object(settings, "EMBEDDING_MODE", "disabled"),
            patch("redis.asyncio.from_url", return_value=fake_redis),
        ):
            mod = importlib.import_module("app.main")
            client = TestClient(mod.app)

            ready = client.get("/ready")
            self.assertEqual(ready.status_code, 200)
            body = ready.json()
            self.assertEqual(body["status"], "ready")
            self.assertEqual(body["qdrant"], "disabled")
            self.assertEqual(body["gpu_device"], "disabled")

            with patch.object(settings, "ALLOW_LEGACY_UNAUTH_CHAT", False):
                blocked = client.post("/api/v1/chat", json={"prompt": "hi", "session_id": "s1"})
                self.assertEqual(blocked.status_code, 403)

            with (
                patch.object(settings, "METRICS_REQUIRE_AUTH", True),
                patch.object(settings, "METRICS_AUTH_TOKEN", "secret-scrape-token"),
            ):
                self.assertEqual(client.get("/metrics").status_code, 401)
                self.assertEqual(
                    client.get(
                        "/metrics",
                        headers={"Authorization": "Bearer wrong"},
                    ).status_code,
                    401,
                )
                self.assertEqual(
                    client.get(
                        "/metrics",
                        headers={"Authorization": "Bearer secret-scrape-token"},
                    ).status_code,
                    200,
                )

            # Reset observability/dlq cleanly after test
            reset_classifier()


if __name__ == "__main__":
    unittest.main()
