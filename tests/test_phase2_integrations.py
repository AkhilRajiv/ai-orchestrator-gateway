import asyncio
import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient


class _DlqFakeAsyncRedis:
    """In-memory async Redis supporting DLQ list, retry locks (NX/EX), and atomic Lua scripts."""

    def __init__(self):
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.ping_ok = True

    async def ping(self):
        if not self.ping_ok:
            raise ConnectionError("Redis offline")
        return True

    async def get(self, key: str):
        return self.kv.get(key)

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None):
        _ = ex
        if nx and key in self.kv:
            return False
        self.kv[key] = str(value)
        return True

    async def delete(self, *keys: str):
        for k in keys:
            self.kv.pop(k, None)

    async def incr(self, key: str):
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    async def expire(self, _key: str, _seconds: int):
        return True

    async def llen(self, key: str):
        return len(self.lists.get(key, []))

    async def lrange(self, key: str, start: int, stop: int):
        bucket = self.lists.get(key, [])
        n = len(bucket)
        s = max(0, n + start) if start < 0 else start
        e = n + stop if stop < 0 else stop
        if e < s:
            return []
        return bucket[s : e + 1]

    async def rpush(self, key: str, *values: str):
        bucket = self.lists.setdefault(key, [])
        bucket.extend(values)
        return len(bucket)

    async def ltrim(self, key: str, start: int, stop: int):
        bucket = self.lists.get(key, [])
        n = len(bucket)
        s = max(0, n + start) if start < 0 else start
        e = n + stop if stop < 0 else stop
        self.lists[key] = bucket[s : e + 1] if e >= s else []
        return True

    async def eval(self, script: str, numkeys: int, *args):
        keys = list(args[:numkeys])
        argv = list(args[numkeys:])
        if "LREM" in script:
            list_key = keys[0]
            target = argv[0]
            bucket = self.lists.get(list_key, [])
            removed = 0
            if target in bucket:
                bucket.remove(target)
                removed = 1
            return [removed, len(bucket)]
        if "LSET" in script:
            list_key = keys[0]
            target, updated = argv[0], argv[1]
            bucket = self.lists.get(list_key, [])
            for idx, item in enumerate(bucket):
                if item == target:
                    bucket[idx] = updated
                    return 1
            return 0
        if "raw_cooldown" in script:
            return 0
        if "INCR" in script:
            return "CLOSED"
        if "prev" in script:
            return "CLOSED"
        raise AssertionError("Unexpected Lua script")


def _load_main_isolated():
    fake_redis = _DlqFakeAsyncRedis()
    fake_cache = MagicMock()
    fake_cache.client.get_collections.return_value = []
    fake_cache.search_cache.return_value = None

    fake_cache_mod = types.ModuleType("app.cache")
    fake_cache_mod.vector_cache = fake_cache

    fake_local_mod = types.ModuleType("app.local_ml")

    class _FakeLocal:
        device = "cuda"
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"

        def generate_with_status(self, _ctx, _prompt):
            return (
                '{"answer":"hi","intent_category":"general_chat","confidence_score":0.9,"requires_action":false}',
                np.array([-0.05], dtype=np.float32),
                False,
            )

    fake_local_mod.LocalInferenceEngine = _FakeLocal

    fake_st = types.ModuleType("sentence_transformers")

    class _DummyST:
        def __init__(self, *_a, **_kw):
            pass

        def encode(self, texts):
            return np.zeros((len(texts), 384), dtype=np.float32)

    fake_st.SentenceTransformer = _DummyST

    fake_tasks_mod = types.ModuleType("app.tasks")
    fake_delay = MagicMock()
    fake_task_obj = MagicMock()
    fake_task_obj.delay = fake_delay
    fake_tasks_mod.audit_and_cache_response = fake_task_obj

    # Import submodules BEFORE patch.dict(sys.modules, ...) so they are not evicted on exit
    import app.observability  # noqa: F401
    import app.dlq  # noqa: F401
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
        main_mod = importlib.import_module("app.main")
        importlib.import_module("app.nlp").get_classifier("local_minilm")

    return main_mod, fake_redis, fake_cache, fake_delay


class TestPhase2ObservabilityAndDlq(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main, cls.fake_redis, cls.fake_cache, cls.fake_delay = _load_main_isolated()
        cls.client = TestClient(cls.main.app)

    def setUp(self):
        self.fake_redis.kv.clear()
        self.fake_redis.lists.clear()
        self.fake_redis.ping_ok = True
        self.fake_cache.client.get_collections.side_effect = None
        self.fake_cache.search_cache.return_value = None
        self.fake_delay.reset_mock()
        self.main.model_router.groq_client = None

    def test_observability_endpoints_and_graceful_prometheus_offline(self):
        from app.metrics import clear_recent_traces

        clear_recent_traces()
        # Generate one live chat request so summary reflects actual activity
        r_chat = self.client.post("/api/v1/chat", json={"prompt": "hello world", "session_id": "obs-s1"})
        self.assertEqual(r_chat.status_code, 200)

        import app.observability as obs_mod

        async def _fake_prom_unreachable():
            return {"status": "unreachable", "url": "http://localhost:9090"}

        with patch.object(obs_mod, "_check_prometheus_server", _fake_prom_unreachable):
            summary_resp = self.client.get("/api/v1/observability/summary")
            metrics_resp = self.client.get("/api/v1/observability/metrics")
            health_resp = self.client.get("/api/v1/observability/health")

        self.assertEqual(summary_resp.status_code, 200)
        summary = summary_resp.json()
        self.assertIn("timestamp", summary)
        self.assertEqual(summary["metrics_source"], "in_process_prometheus_registry")
        self.assertEqual(summary["recent_traces_storage"], "in_memory_process_window")
        self.assertGreaterEqual(summary["requests"]["total"], 1)
        self.assertIn("avg_ms", summary["latency"])
        self.assertEqual(summary["latency"]["unit"], "milliseconds")
        self.assertIn("hit_ratio", summary["cache"])
        self.assertIn("by_group", summary["routing"])
        self.assertIn("gpu", summary)
        self.assertIn("circuit_breaker", summary)
        self.assertIn("dependencies", summary)
        self.assertEqual(summary["dependencies"]["prometheus"]["status"], "unreachable")

        # Ensure no raw prompt text leaks into recent traces
        raw_json = json.dumps(summary["recent_traces"])
        self.assertNotIn("hello world", raw_json)

        self.assertEqual(metrics_resp.status_code, 200)
        self.assertEqual(metrics_resp.json()["prometheus_server"]["status"], "unreachable")

        self.assertEqual(health_resp.status_code, 200)
        health = health_resp.json()
        self.assertEqual(health["status"], "healthy")
        self.assertEqual(health["dependencies"]["redis"]["status"], "connected")

    def test_observability_degraded_when_redis_down(self):
        self.fake_redis.ping_ok = False
        resp = self.client.get("/api/v1/observability/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(body["dependencies"]["redis"]["status"], "disconnected")

    def test_dlq_listing_pagination_privacy_and_legacy_support(self):
        from app.dlq import build_dlq_record

        rec_ok = build_dlq_record(
            task_id="dlq_retryable_1",
            category="technical_support",
            reasons=["LOW_LOGIT_CONFIDENCE"],
            confidence=0.45,
            prompt="How do I fix login crash?",
            prompt_embedding=[0.1] * 384,
            response="Try restarting.",
            trace_id="trace_abc123",
            allow_cache=True,
        )
        rec_pii = build_dlq_record(
            task_id="dlq_pii_1",
            category="financial_policy",
            reasons=["STRUCTURAL_FAILURE"],
            confidence=0.10,
            prompt="Card [REDACTED_CARD] secret@example.com",
            prompt_embedding=[0.2] * 384,
            response="Sensitive answer",
            allow_cache=False,
        )
        legacy = json.dumps({
            "timestamp": 1700000000.0,
            "category": "general_chat",
            "prompt": "legacy raw prompt text",
            "reasons": ["STRUCTURAL_FAILURE"],
            "confidence": 0.2,
        })

        self.fake_redis.lists["dead_letter_queue"] = [
            json.dumps(rec_ok),
            json.dumps(rec_pii),
            legacy,
        ]

        # PII record must not persist raw prompt or retry_payload even inside Redis
        self.assertNotIn("retry_payload", rec_pii)
        self.assertNotIn("secret@example.com", json.dumps(rec_pii))

        page = self.client.get("/api/v1/dlq?limit=2&offset=0").json()
        self.assertEqual(page["total"], 3)
        self.assertEqual(len(page["items"]), 2)
        serialized = json.dumps(page)
        self.assertNotIn("How do I fix login crash?", serialized)
        self.assertNotIn("legacy raw prompt text", serialized)
        self.assertNotIn("retry_payload", serialized)

        # Search filters by metadata without exposing prompts
        filtered = self.client.get("/api/v1/dlq?q=trace_abc123").json()
        self.assertEqual(filtered["total"], 1)
        self.assertEqual(filtered["items"][0]["task_id"], "dlq_retryable_1")

    def test_dlq_retry_validation_idempotency_and_max_retries(self):
        from app.dlq import build_dlq_record

        rec_ok = build_dlq_record(
            task_id="dlq_ok_99",
            category="technical_support",
            reasons=["LOW_LOGIT_CONFIDENCE"],
            confidence=0.50,
            prompt="safe prompt",
            prompt_embedding=[0.1] * 384,
            response="safe resp",
            allow_cache=True,
        )
        rec_pii = build_dlq_record(
            task_id="dlq_pii_99",
            category="financial_policy",
            reasons=["STRUCTURAL_FAILURE"],
            confidence=0.20,
            prompt="masked",
            allow_cache=False,
        )
        self.fake_redis.lists["dead_letter_queue"] = [json.dumps(rec_ok), json.dumps(rec_pii)]

        # Invalid format -> 400
        self.assertEqual(self.client.post("/api/v1/dlq/bad!id/retry").status_code, 400)
        # Missing -> 404
        self.assertEqual(self.client.post("/api/v1/dlq/dlq_missing_1/retry").status_code, 404)
        # PII record -> 422
        self.assertEqual(self.client.post("/api/v1/dlq/dlq_pii_99/retry").status_code, 422)

        # First retry succeeds -> 202
        r_retry = self.client.post("/api/v1/dlq/dlq_ok_99/retry")
        self.assertEqual(r_retry.status_code, 202)
        self.assertEqual(r_retry.json()["retry_count"], 1)
        self.fake_delay.assert_called_once()

        # Duplicate concurrent retry blocked by Redis NX lock -> 409
        r_dup = self.client.post("/api/v1/dlq/dlq_ok_99/retry")
        self.assertEqual(r_dup.status_code, 409)
        self.assertEqual(self.fake_delay.call_count, 1)

        # Max retries enforced -> 409
        self.fake_redis.kv.pop("dead_letter_queue:retry_lock:dlq_ok_99", None)
        rec_max = json.loads(self.fake_redis.lists["dead_letter_queue"][0])
        rec_max["retry_count"] = rec_max["max_retries"]
        self.fake_redis.lists["dead_letter_queue"][0] = json.dumps(rec_max)
        self.assertEqual(self.client.post("/api/v1/dlq/dlq_ok_99/retry").status_code, 409)

    def test_dlq_delete_removes_only_target_record(self):
        from app.dlq import build_dlq_record

        r1 = build_dlq_record(task_id="dlq_keep_1", category="general_chat", reasons=["X"], confidence=0.1)
        r2 = build_dlq_record(task_id="dlq_del_2", category="general_chat", reasons=["Y"], confidence=0.2)
        self.fake_redis.lists["dead_letter_queue"] = [json.dumps(r1), json.dumps(r2)]

        self.assertEqual(self.client.delete("/api/v1/dlq/bad!").status_code, 400)
        self.assertEqual(self.client.delete("/api/v1/dlq/dlq_none_0").status_code, 404)

        resp = self.client.delete("/api/v1/dlq/dlq_del_2")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["remaining_dlq_size"], 1)
        remaining = json.loads(self.fake_redis.lists["dead_letter_queue"][0])
        self.assertEqual(remaining["task_id"], "dlq_keep_1")


class TestOpenTelemetryTracing(unittest.TestCase):
    def test_attribute_sanitization_blocks_sensitive_keys(self):
        from app.tracing import _sanitize_attributes

        cleaned = _sanitize_attributes({
            "intent.category": "technical_support",
            "user_prompt": "secret",
            "api_key": "gsk_123",
            "authorization": "Bearer abc",
            "email": "a@b.com",
            "latency_ms": 12.5,
        })
        self.assertEqual(cleaned, {"intent.category": "technical_support", "latency_ms": 12.5})

    def test_trace_context_propagation_roundtrip(self):
        from app.tracing import (
            configure_tracing,
            extract_trace_context,
            get_current_trace_id_hex,
            inject_trace_context,
            start_span,
        )

        configure_tracing(enabled=True, exporter="none")
        with start_span("parent.request", {"orchestrator.route": "test"}):
            parent_tid = get_current_trace_id_hex()
            carrier = inject_trace_context()

        self.assertIsNotNone(parent_tid)
        self.assertIn("traceparent", carrier)
        extracted = extract_trace_context(carrier)
        with start_span("child.celery_task", context=extracted):
            child_tid = get_current_trace_id_hex()
        self.assertEqual(child_tid, parent_tid)


class TestPostgresAuditStore(unittest.TestCase):
    def test_disabled_and_unconfigured_states(self):
        from app.database import PostgresAuditStore, hash_session_id

        disabled = PostgresAuditStore(enabled=False, database_url="")
        self.assertEqual(disabled.get_status()["status"], "disabled")
        self.assertFalse(disabled.init_schema())

        unconf = PostgresAuditStore(enabled=True, database_url="")
        self.assertEqual(unconf.get_status()["status"], "unconfigured")

        self.assertNotEqual(hash_session_id("raw-user-session"), "raw-user-session")
        self.assertEqual(len(hash_session_id("raw-user-session")), 24)

    def test_records_metadata_with_fake_driver(self):
        from app.database import PostgresAuditStore

        store = PostgresAuditStore(enabled=True, database_url="postgresql://u:p@localhost:5432/db")
        executed = []

        class _FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def execute(self, sql, params=None):
                executed.append((sql, params))

            def fetchone(self):
                return (1,)

        class _FakeConn:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def cursor(self):
                return _FakeCursor()

            def commit(self):
                pass

        fake_driver = MagicMock()
        fake_driver.connect.return_value = _FakeConn()
        store._driver = fake_driver
        store._driver_name = "psycopg"

        self.assertTrue(store.init_schema())
        self.assertTrue(
            store.record_request_audit(
                trace_id="t1",
                session_id="raw-sess",
                intent_category="general_chat",
                execution_source="local_rtx_4050",
                outcome="success",
                cache_hit=False,
                pii_detected=True,
                pii_types=["EMAIL"],
                confidence=0.88,
                requires_action=False,
                latency_ms=42.5,
                reason_codes=[],
            )
        )
        # Ensure raw session id is hashed before DB insert
        insert_params = executed[-1][1]
        self.assertNotIn("raw-sess", insert_params)


class TestConfigAndInfraHygiene(unittest.TestCase):
    def test_env_example_contains_no_real_secrets(self):
        import re

        text = Path(".env.example").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"gsk_[A-Za-z0-9]{20,}", text))
        self.assertIsNone(re.search(r"hf_[A-Za-z0-9]{20,}", text))
        self.assertIn("GROQ_API_KEY=", text)
        self.assertIn("DATABASE_URL=", text)
        self.assertIn("OTEL_EXPORTER=", text)

    def test_docker_compose_mounts_alert_rules_and_grafana(self):
        text = Path("docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("./alert.rules.yml:/etc/prometheus/alert.rules.yml:ro", text)
        self.assertIn("./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro", text)
        self.assertIn("GRAFANA_ADMIN_PASSWORD", text)


if __name__ == "__main__":
    unittest.main()
