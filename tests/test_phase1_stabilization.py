import asyncio
import importlib
import json
import sys
import threading
import time
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


class _FakeAsyncRedis:
    """In-memory async Redis supporting list, counter, ping, and the circuit breaker Lua scripts."""

    def __init__(self):
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.ttls: dict[str, int] = {}
        self.ping_ok = True
        self.fail_eval = False
        self._lock = asyncio.Lock()

    async def ping(self):
        if not self.ping_ok:
            raise ConnectionError("Redis unavailable")
        return True

    async def get(self, key: str):
        return self.kv.get(key)

    async def set(self, key: str, value: str):
        self.kv[key] = str(value)

    async def delete(self, *keys: str):
        for k in keys:
            self.kv.pop(k, None)

    async def incr(self, key: str):
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    async def expire(self, key: str, seconds: int):
        self.ttls[key] = seconds
        return True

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

    async def lrange(self, key: str, start: int, stop: int):
        bucket = self.lists.get(key, [])
        n = len(bucket)
        s = max(0, n + start) if start < 0 else start
        e = n + stop if stop < 0 else stop
        if e < s:
            return []
        return bucket[s : e + 1]

    async def llen(self, key: str):
        return len(self.lists.get(key, []))

    async def eval(self, script: str, numkeys: int, *args):
        async with self._lock:
            keys = list(args[:numkeys])
            argv = list(args[numkeys:])

            if "raw_cooldown" in script:
                # _CHECK_AND_ACQUIRE_LUA
                state_key, cooldown_key, probe_key = keys
                now = float(argv[0])
                probe_ttl = int(argv[1])
                state = self.kv.get(state_key)
                if not state or state == "CLOSED":
                    return 0
                if state == "OPEN":
                    raw_cd = self.kv.get(cooldown_key)
                    cooldown_until = float(raw_cd) if raw_cd is not None else None
                    if cooldown_until is None or now >= cooldown_until:
                        self.kv[state_key] = "HALF-OPEN"
                        self.kv[probe_key] = "1"
                        self.ttls[probe_key] = probe_ttl
                        return 0
                    return 1
                if state == "HALF-OPEN":
                    if probe_key not in self.kv:
                        self.kv[probe_key] = "1"
                        self.ttls[probe_key] = probe_ttl
                        return 0
                    return 1
                return 0

            if numkeys == 1 and "INCR" in script:
                # _ATOMIC_INCR_EXPIRE_LUA
                key = keys[0]
                window_seconds = int(argv[0])
                count = int(self.kv.get(key, "0")) + 1
                self.kv[key] = str(count)
                if count == 1:
                    self.ttls[key] = window_seconds
                return count

            if "INCR" in script:
                # _RECORD_FAILURE_LUA
                state_key, breaker_key, cooldown_key, probe_key = keys
                threshold = int(argv[0])
                cooldown_target = str(argv[1])
                window_seconds = int(argv[2])
                state = self.kv.get(state_key, "CLOSED")
                if state == "HALF-OPEN":
                    self.kv[state_key] = "OPEN"
                    self.kv[cooldown_key] = cooldown_target
                    self.kv.pop(breaker_key, None)
                    self.kv.pop(probe_key, None)
                    return "OPEN"
                if state == "OPEN":
                    self.kv.setdefault(cooldown_key, cooldown_target)
                    return "OPEN"
                failures = int(self.kv.get(breaker_key, "0")) + 1
                self.kv[breaker_key] = str(failures)
                if failures == 1 or breaker_key not in self.ttls:
                    self.ttls[breaker_key] = window_seconds
                if failures >= threshold:
                    self.kv[state_key] = "OPEN"
                    self.kv[cooldown_key] = cooldown_target
                    self.kv.pop(breaker_key, None)
                    self.kv.pop(probe_key, None)
                    return "OPEN"
                return "CLOSED"

            if "prev" in script:
                # _RECORD_SUCCESS_LUA
                state_key, breaker_key, cooldown_key, probe_key = keys
                prev = self.kv.get(state_key, "CLOSED")
                self.kv[state_key] = "CLOSED"
                for k in (breaker_key, cooldown_key, probe_key):
                    self.kv.pop(k, None)
                return prev

            raise AssertionError("Unexpected Lua script in fake Redis")


def _import_nlp_without_model_load():
    """Imports app.nlp with SentenceTransformer stubbed to avoid slow model loading during unit tests."""
    fake_st = types.ModuleType("sentence_transformers")

    class _DummyST:
        def __init__(self, *_a, **_kw):
            pass

        def encode(self, texts):
            return np.zeros((len(texts), 384), dtype=np.float32)

    fake_st.SentenceTransformer = _DummyST
    sys.modules.pop("app.nlp", None)
    with patch.dict(sys.modules, {"sentence_transformers": fake_st}):
        return importlib.import_module("app.nlp")


class TestPiiMaskingAndTaxonomy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlp = _import_nlp_without_model_load()

    def test_unformatted_16_digit_card_no_trailing_leak(self):
        masked, types_found = self.nlp.detect_and_mask_pii("Card 4111222233334444 charged.")
        self.assertEqual(masked, "Card [REDACTED_CARD] charged.")
        self.assertIn("CARD", types_found)
        self.assertNotIn("444", masked)

    def test_formatted_cards_masked(self):
        self.assertEqual(
            self.nlp.mask_pii("Use 4111-2222-3333-4444 or 4111 2222 3333 4444."),
            "Use [REDACTED_CARD] or [REDACTED_CARD].",
        )
        self.assertEqual(
            self.nlp.mask_pii("Amex 3782-822463-10005"),
            "Amex [REDACTED_CARD]",
        )

    def test_indian_and_international_phone_numbers(self):
        self.assertEqual(self.nlp.mask_pii("Call 9876543210 now."), "Call [REDACTED_PHONE] now.")
        self.assertEqual(self.nlp.mask_pii("Call 98765 43210"), "Call [REDACTED_PHONE]")
        self.assertEqual(self.nlp.mask_pii("Call +91-9876543210."), "Call [REDACTED_PHONE].")
        self.assertEqual(self.nlp.mask_pii("Call +91 98765 43210"), "Call [REDACTED_PHONE]")
        self.assertEqual(self.nlp.mask_pii("US +1 (555) 123-4567!"), "US [REDACTED_PHONE]!")
        self.assertEqual(self.nlp.mask_pii("Desk 555-123-4567"), "Desk [REDACTED_PHONE]")

    def test_ssn_redaction(self):
        masked, types_found = self.nlp.detect_and_mask_pii("SSN is 123-45-6789.")
        self.assertEqual(masked, "SSN is [REDACTED_SSN].")
        self.assertEqual(types_found, ["SSN"])

    def test_email_preserves_trailing_punctuation(self):
        self.assertEqual(self.nlp.mask_pii("Email john@example.com."), "Email [REDACTED_EMAIL].")
        self.assertEqual(
            self.nlp.mask_pii("Send to a.b+1@sub.domain.co.uk, thanks!"),
            "Send to [REDACTED_EMAIL], thanks!",
        )
        self.assertEqual(self.nlp.mask_pii("(alice@test.org)"), "([REDACTED_EMAIL])")

    def test_avoids_common_false_positives(self):
        clean = "In 2026-12-20 HTTP 500 occurred; pi is 3.1415926535 and ticket ID is 42019."
        masked, types_found = self.nlp.detect_and_mask_pii(clean)
        self.assertEqual(masked, clean)
        self.assertEqual(types_found, [])

    def test_canonical_intent_normalization(self):
        self.assertEqual(self.nlp.normalize_intent_category("technical"), "technical_support")
        self.assertEqual(self.nlp.normalize_intent_category("Financial"), "financial_policy")
        self.assertEqual(self.nlp.normalize_intent_category("general"), "general_chat")
        self.assertEqual(
            self.nlp.normalize_intent_category("invented_label", fallback="financial_policy"),
            "financial_policy",
        )


class TestConfidenceEngine(unittest.TestCase):
    def setUp(self):
        from app.confidence import TriFactorConfidenceEngine

        self.engine = TriFactorConfidenceEngine()

    def test_nan_logits_fail_conservatively(self):
        score, reasons = self.engine.calculate(np.array([-0.1, np.nan]), True, 0.9)
        self.assertEqual(score, 0.01)
        self.assertIn("NON_FINITE_LOGITS", reasons)

    def test_pos_and_neg_inf_fail_conservatively(self):
        s_pos, r_pos = self.engine.calculate(np.array([np.inf]), True, 0.9)
        s_neg, r_neg = self.engine.calculate(np.array([-np.inf]), True, 0.9)
        self.assertEqual(s_pos, 0.01)
        self.assertEqual(s_neg, 0.01)
        self.assertIn("NON_FINITE_LOGITS", r_pos)
        self.assertIn("NON_FINITE_LOGITS", r_neg)

    def test_positive_invalid_log_probs_rejected(self):
        score, reasons = self.engine.calculate(np.array([5.0]), True, 0.9)
        self.assertEqual(score, 0.01)
        self.assertIn("INVALID_LOGITS", reasons)

    def test_nan_intent_confidence_penalized(self):
        score, reasons = self.engine.calculate(np.array([-0.1, -0.1]), True, float("nan"))
        self.assertIn("HIGH_SEMANTIC_DRIFT", reasons)
        self.assertLess(score, 0.80)

    def test_missing_logits_and_normal_logits(self):
        s_missing, r_missing = self.engine.calculate(None, True, 0.9)
        self.assertEqual(s_missing, 0.01)
        self.assertIn("MISSING_LOGITS", r_missing)

        s_ok, r_ok = self.engine.calculate(np.array([-0.05, -0.05]), True, 0.95)
        self.assertAlmostEqual(s_ok, float(np.exp(-0.05)), places=3)
        self.assertEqual(r_ok, [])


class TestGuardrail(unittest.TestCase):
    def test_strip_fences_and_parse_object(self):
        from app.guardrail import OutputGuardrail

        ok, parsed = OutputGuardrail.parse_json_object(
            '```json\n{"answer":"hi","intent_category":"general_chat","confidence_score":0.9,"requires_action":false}\n```'
        )
        self.assertTrue(ok)
        self.assertEqual(parsed["answer"], "hi")

    def test_non_dict_and_truncated_json_rejected(self):
        from app.guardrail import OutputGuardrail

        ok_arr, _ = OutputGuardrail.parse_json_object("[1, 2, 3]")
        self.assertFalse(ok_arr)
        res_arr = OutputGuardrail.enforce_json_schema("[1, 2, 3]")
        self.assertEqual(res_arr.intent_category, "error")

        res_trunc = OutputGuardrail.enforce_json_schema('{"answer": "cut off')
        self.assertEqual(res_trunc.intent_category, "error")

    def test_system_prompt_leak_blocked(self):
        from app.guardrail import OutputGuardrail

        res = OutputGuardrail.enforce_json_schema(
            '{"answer":"[SYSTEM OVERRIDE] secret","intent_category":"general_chat","confidence_score":0.9,"requires_action":false}'
        )
        self.assertEqual(res.intent_category, "error")


@unittest.skipUnless(_HAS_TORCH, "torch is optional (requirements-local-ml.txt)")
class TestLocalMlHelpers(unittest.TestCase):
    def _make_bare_engine(self):
        from app.local_ml import LocalInferenceEngine

        eng = LocalInferenceEngine.__new__(LocalInferenceEngine)
        eng.device = "cpu"
        eng.max_context_tokens = 4096
        eng._generation_lock = threading.Lock()
        eng.last_generation_truncated = False
        return eng

    def test_bf16_transition_scores_convert_to_float32_numpy(self):
        eng = self._make_bare_engine()
        mock_model = MagicMock()
        mock_model.compute_transition_scores.return_value = torch.tensor(
            [[-0.25, -0.5]], dtype=torch.bfloat16
        )
        eng.model = mock_model

        arr = eng._extract_transition_scores(torch.tensor([[1, 2, 3]]), (torch.zeros(1, 5),))
        self.assertEqual(arr.dtype, np.float32)
        self.assertEqual(arr.shape, (2,))
        self.assertAlmostEqual(float(arr[0]), -0.25, places=3)

    def test_truncation_detection(self):
        eng = self._make_bare_engine()
        eng.tokenizer = MagicMock(eos_token_id=2)
        self.assertTrue(eng._was_truncated(torch.tensor([10, 11, 12]), 3))
        self.assertFalse(eng._was_truncated(torch.tensor([10, 11, 2]), 3))
        self.assertFalse(eng._was_truncated(torch.tensor([10, 11]), 3))

    def test_single_flight_lock_serializes_concurrent_threads(self):
        eng = self._make_bare_engine()
        eng.tokenizer = MagicMock()
        eng.tokenizer.eos_token_id = 2
        eng.tokenizer.apply_chat_template.return_value = "prompt"
        mock_inputs = MagicMock()
        mock_inputs.input_ids = torch.tensor([[1, 2]])
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.items.return_value = [("input_ids", mock_inputs.input_ids)]
        mock_inputs.keys.return_value = ["input_ids"]
        mock_inputs.__getitem__.return_value = mock_inputs.input_ids
        eng.tokenizer.return_value = mock_inputs
        eng.tokenizer.decode.return_value = '{"answer":"ok","intent_category":"general_chat","confidence_score":0.9,"requires_action":false}'

        in_flight = 0
        max_in_flight = 0
        counter_lock = threading.Lock()

        def _fake_generate(**_kw):
            nonlocal in_flight, max_in_flight
            with counter_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            time.sleep(0.05)
            with counter_lock:
                in_flight -= 1
            out = MagicMock()
            out.sequences = torch.tensor([[1, 2, 3, 2]])
            out.scores = (torch.zeros(1, 5), torch.zeros(1, 5))
            return out

        eng.model = MagicMock()
        eng.model.generate.side_effect = _fake_generate
        eng.model.compute_transition_scores.return_value = torch.tensor(
            [[-0.1, -0.1]], dtype=torch.bfloat16
        )

        # Unpack mock_inputs as dict in generate call
        eng.tokenizer.return_value = MagicMock(
            to=lambda _d: {"input_ids": torch.tensor([[1, 2]])},
            input_ids=torch.tensor([[1, 2]]),
        )
        class _FakeBatch(dict):
            @property
            def input_ids(self):
                return self["input_ids"]
            def to(self, _device):
                return self

        eng.tokenizer.return_value = _FakeBatch(input_ids=torch.tensor([[1, 2]]))

        threads = [
            threading.Thread(target=eng.generate_with_status, args=("sys", "usr", 16))
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(max_in_flight, 1)


class TestCircuitBreaker(unittest.IsolatedAsyncioTestCase):
    async def test_lifecycle_and_single_half_open_probe(self):
        from app.circuit_breaker import CircuitBreaker

        redis_fake = _FakeAsyncRedis()
        cb = CircuitBreaker(redis_fake, failure_threshold=2, cooldown_seconds=10, probe_lease_seconds=30)

        self.assertFalse(await cb.is_open())
        self.assertEqual(await cb.record_failure(), "CLOSED")
        self.assertEqual(await cb.record_failure(), "OPEN")
        self.assertTrue(await cb.is_open())

        # Expire cooldown -> exactly ONE concurrent request allowed as HALF-OPEN probe
        redis_fake.kv[cb.cooldown_key] = str(time.time() - 1)
        results = await asyncio.gather(cb.is_open(), cb.is_open(), cb.is_open())
        self.assertEqual(results.count(False), 1)
        self.assertEqual(results.count(True), 2)

        # Canary fails -> fast-trip back to OPEN
        self.assertEqual(await cb.record_failure(), "OPEN")
        self.assertTrue(await cb.is_open())

        # Expire cooldown again -> canary passes -> CLOSED
        redis_fake.kv[cb.cooldown_key] = str(time.time() - 1)
        self.assertFalse(await cb.is_open())
        await cb.record_success()
        self.assertEqual(redis_fake.kv[cb.state_key], "CLOSED")
        self.assertFalse(await cb.is_open())

    async def test_open_without_cooldown_key_recovers(self):
        from app.circuit_breaker import CircuitBreaker

        redis_fake = _FakeAsyncRedis()
        cb = CircuitBreaker(redis_fake)
        redis_fake.kv[cb.state_key] = "OPEN"
        self.assertFalse(await cb.is_open())
        self.assertEqual(redis_fake.kv[cb.state_key], "HALF-OPEN")


class TestHybridRouterAndMetrics(unittest.IsolatedAsyncioTestCase):
    async def test_rule2_failure_does_not_double_call_groq_in_rule3(self):
        from app.router import HybridRouter

        redis_fake = _FakeAsyncRedis()
        local_engine = MagicMock()
        local_engine.generate_with_status.return_value = (
            '{"answer":"local ok","intent_category":"general_chat","confidence_score":0.9,"requires_action":false}',
            np.array([-0.05, -0.05], dtype=np.float32),
            False,
        )
        router = HybridRouter(local_engine, redis_fake)
        router.groq_client = MagicMock()
        cloud_mock = AsyncMock(side_effect=RuntimeError("Groq 503"))
        router._execute_cloud = cloud_mock

        sem = asyncio.Semaphore(1)
        await sem.acquire()  # Simulate saturated GPU so Rule 2 fires

        async def _release_soon():
            await asyncio.sleep(0.02)
            sem.release()

        releaser = asyncio.create_task(_release_soon())
        _text, source, _conf, _reasons = await router.generate_response(
            user_prompt="hello",
            system_context="ctx",
            has_pii=False,
            confidence_score=0.30,  # Would otherwise trigger Rule 3!
            gpu_semaphore=sem,
            intent_category="general_chat",
        )
        await releaser

        self.assertEqual(cloud_mock.await_count, 1)
        self.assertEqual(source, "local_rtx_4050_failover")

    async def test_gpu_metrics_single_writer_and_no_private_attr_usage(self):
        from app.metrics import GPU_ACTIVE_GAUGE, GPU_QUEUE_GAUGE, GPU_SATURATION_GAUGE
        from app.router import HybridRouter

        redis_fake = _FakeAsyncRedis()
        entered = threading.Event()
        release = threading.Event()

        def _blocking_gen(_ctx, _prompt, **_kwargs):
            entered.set()
            release.wait(timeout=2)
            return (
                '```json\n{"answer":"ok","intent_category":"general_chat","confidence_score":0.9,"requires_action":false}\n```',
                np.array([-0.05], dtype=np.float32),
                False,
            )

        local_engine = MagicMock()
        local_engine.generate_with_status.side_effect = _blocking_gen
        router = HybridRouter(local_engine, redis_fake)
        router.groq_client = None
        sem = asyncio.Semaphore(1)

        t1 = asyncio.create_task(router.generate_response("p1", "ctx", False, 0.9, sem, "general_chat"))
        await asyncio.to_thread(entered.wait, 2)
        t2 = asyncio.create_task(router.generate_response("p2", "ctx", False, 0.9, sem, "general_chat"))
        await asyncio.sleep(0.05)

        self.assertEqual(GPU_ACTIVE_GAUGE._value.get(), 1.0)
        self.assertEqual(GPU_QUEUE_GAUGE._value.get(), 1.0)
        self.assertEqual(GPU_SATURATION_GAUGE._value.get(), 1.0)

        release.set()
        await asyncio.gather(t1, t2)

        self.assertEqual(GPU_ACTIVE_GAUGE._value.get(), 0.0)
        self.assertEqual(GPU_QUEUE_GAUGE._value.get(), 0.0)
        self.assertEqual(GPU_SATURATION_GAUGE._value.get(), 0.0)
        # Markdown fence was accepted on Attempt 1 without unnecessary repair retry
        self.assertEqual(local_engine.generate_with_status.call_count, 2)

    async def test_local_inference_exception_returns_controlled_fallback(self):
        from app.router import HybridRouter

        redis_fake = _FakeAsyncRedis()
        local_engine = MagicMock()
        local_engine.generate_with_status.side_effect = RuntimeError("CUDA OOM")
        router = HybridRouter(local_engine, redis_fake)
        router.groq_client = None
        sem = asyncio.Semaphore(1)

        raw, source, conf, reasons = await router.generate_response(
            "hi", "ctx", True, 0.9, sem, "financial_policy"
        )
        self.assertEqual(source, "fallback_local_error")
        self.assertEqual(conf, 0.0)
        self.assertIn("LOCAL_INFERENCE_ERROR", reasons)
        parsed = json.loads(raw)
        self.assertIn("billing portal", parsed["answer"])


class TestMainPipelineMiddlewareAndReadiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Stub external heavy singletons before importing app.main
        cls.fake_redis = _FakeAsyncRedis()
        cls.fake_cache = MagicMock()
        cls.fake_cache.client.get_collections.return_value = []
        cls.fake_cache.search_cache.return_value = None

        fake_cache_mod = types.ModuleType("app.cache")
        fake_cache_mod.vector_cache = cls.fake_cache

        fake_local_mod = types.ModuleType("app.local_ml")
        class _FakeLocal:
            device = "cuda"
            def generate_with_status(self, _ctx, _prompt):
                return (
                    '{"answer":"hello","intent_category":"general","confidence_score":0.9,"requires_action":false}',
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
        cls.fake_audit_delay = MagicMock()
        fake_task_obj = MagicMock()
        fake_task_obj.delay = cls.fake_audit_delay
        fake_tasks_mod.audit_and_cache_response = fake_task_obj

        from app.config import settings

        sys.modules.pop("app.main", None)
        sys.modules.pop("app.nlp", None)
        cls._orig_local_enabled = settings.LOCAL_INFERENCE_ENABLED
        cls._orig_emb_mode = settings.EMBEDDING_MODE
        settings.LOCAL_INFERENCE_ENABLED = True
        settings.EMBEDDING_MODE = "local_minilm"
        with (
            patch("redis.asyncio.from_url", return_value=cls.fake_redis),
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
            cls.main = importlib.import_module("app.main")
            importlib.import_module("app.nlp").get_classifier("local_minilm")

        cls.client = TestClient(cls.main.app)

    @classmethod
    def tearDownClass(cls):
        from app.config import settings
        from app.nlp import reset_classifier

        settings.LOCAL_INFERENCE_ENABLED = cls._orig_local_enabled
        settings.EMBEDDING_MODE = cls._orig_emb_mode
        reset_classifier()

    def setUp(self):
        self.fake_redis.kv.clear()
        self.fake_redis.lists.clear()
        self.fake_redis.ping_ok = True
        self.fake_cache.client.get_collections.side_effect = None
        self.fake_cache.search_cache.return_value = None
        self.fake_audit_delay.reset_mock()
        self.fake_cache.search_cache.reset_mock()
        self.main.model_router.groq_client = None

    def test_session_memory_returns_latest_complete_turns(self):
        async def _run():
            key = "session:mem-test"
            for i in range(1, 7):
                await self.main.append_session_turn(key, f"q{i}", f"a{i}")
            history = await self.main.get_recent_session_history(key)
            self.assertEqual(
                history,
                ["User: q4", "AI: a4", "User: q5", "AI: a5", "User: q6", "AI: a6"],
            )

            # Odd legacy list drops leading orphan to preserve complete pairs
            self.fake_redis.lists["session:odd"] = ["AI: orphan", "User: u1", "AI: a1"]
            odd_hist = await self.main.get_recent_session_history("session:odd")
            self.assertEqual(odd_hist, ["User: u1", "AI: a1"])

        asyncio.run(_run())

    def test_readiness_checks_real_redis_and_qdrant(self):
        r_ok = self.client.get("/ready")
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["redis"], "connected")

        self.fake_redis.ping_ok = False
        r_bad_redis = self.client.get("/ready")
        self.assertEqual(r_bad_redis.status_code, 503)
        self.assertEqual(r_bad_redis.json()["redis"], "disconnected")
        self.assertEqual(r_bad_redis.json()["status"], "degraded")

    def test_rate_limit_has_cors_and_exempts_health_ready_metrics(self):
        with patch.object(self.main.settings, "RATE_LIMIT_PER_MINUTE", 1):
            r1 = self.client.post(
                "/api/v1/chat",
                json={"prompt": "hi", "session_id": "s1"},
                headers={"Origin": "http://localhost:5173"},
            )
            self.assertEqual(r1.status_code, 200)

            r2 = self.client.post(
                "/api/v1/chat",
                json={"prompt": "hi again", "session_id": "s1"},
                headers={"Origin": "http://localhost:5173"},
            )
            self.assertEqual(r2.status_code, 429)
            self.assertEqual(r2.headers.get("access-control-allow-origin"), "http://localhost:5173")
            self.assertIn("x-trace-id", r2.headers)
            self.assertIn("x-process-time-sec", r2.headers)

            # Exempt endpoints stay accessible even after chat limit is hit
            self.assertEqual(self.client.get("/health").status_code, 200)
            self.assertEqual(self.client.get("/ready").status_code, 200)
            self.assertEqual(self.client.get("/metrics").status_code, 200)

    def test_missing_client_address_handled_safely(self):
        async def _run():
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/v1/chat",
                "raw_path": b"/api/v1/chat",
                "query_string": b"",
                "headers": [],
                "client": None,
                "server": ("testserver", 80),
            }
            req = types.SimpleNamespace(
                state=types.SimpleNamespace(),
                url=types.SimpleNamespace(path="/api/v1/chat"),
                method="POST",
                client=None,
                scope=scope,
            )

            async def _call_next(_r):
                from fastapi.responses import JSONResponse
                return JSONResponse(status_code=200, content={"ok": True})

            resp = await self.main.gateway_defense_middleware(req, _call_next)
            self.assertEqual(resp.status_code, 200)
            self.assertIn("x-trace-id", resp.headers)
            self.assertIn("rate_limit:unknown", self.fake_redis.kv)

        asyncio.run(_run())

    def test_cache_hit_and_miss_share_schema_and_canonical_category(self):
        miss = self.client.post("/api/v1/chat", json={"prompt": "hello", "session_id": "s-miss"}).json()
        miss_meta = miss["metadata"]
        self.assertFalse(miss_meta["cache_hit"])
        self.assertEqual(miss_meta["intent_category"], "general_chat")  # normalized from "general"

        self.fake_cache.search_cache.return_value = {
            "score": 0.95,
            "payload": {
                "response": "cached answer",
                "category": "technical",
                "confidence_score": 0.88,
                "requires_action": True,
            },
        }
        hit = self.client.post("/api/v1/chat", json={"prompt": "hello", "session_id": "s-hit"}).json()
        hit_meta = hit["metadata"]
        self.assertTrue(hit_meta["cache_hit"])
        self.assertEqual(hit_meta["intent_category"], "technical_support")  # normalized
        self.assertEqual(hit_meta["confidence"], 0.88)
        self.assertEqual(hit_meta["reason_codes"], ["CACHE_HIT"])
        self.assertTrue(hit_meta["requires_action"])
        self.assertFalse(hit_meta["audit_enqueued"])

        for required_key in (
            "source",
            "intent_category",
            "confidence",
            "reason_codes",
            "requires_action",
            "cache_hit",
            "pii_detected",
            "pii_types",
            "audit_enqueued",
            "trace_id",
        ):
            self.assertIn(required_key, miss_meta)
            self.assertIn(required_key, hit_meta)

        # Cache hit persisted into session memory
        self.assertEqual(len(self.fake_redis.lists.get("session:s-hit", [])), 2)

    def test_pii_prompt_bypasses_global_cache_lookup_and_storage(self):
        self.fake_cache.search_cache.return_value = {
            "score": 0.99,
            "payload": {"response": "other user data", "category": "financial_policy"},
        }
        res = self.client.post(
            "/api/v1/chat",
            json={"prompt": "My card is 4111222233334444", "session_id": "s-pii"},
        ).json()
        meta = res["metadata"]
        self.assertTrue(meta["pii_detected"])
        self.assertIn("CARD", meta["pii_types"])
        self.assertFalse(meta["cache_hit"])
        self.assertEqual(meta["source"], "local_rtx_4050_privacy_lock")
        self.fake_cache.search_cache.assert_not_called()
        self.fake_audit_delay.assert_called_once()
        kwargs = self.fake_audit_delay.call_args.kwargs
        self.assertFalse(kwargs["allow_cache"])
        self.assertNotIn("444", kwargs["prompt"])


class TestCeleryCachePrivacy(unittest.TestCase):
    def test_allow_cache_false_skips_qdrant_store(self):
        fake_cache_mod = types.ModuleType("app.cache")
        fake_vec = MagicMock()
        fake_cache_mod.vector_cache = fake_vec
        sys.modules.pop("app.tasks", None)
        with (
            patch("redis.from_url", return_value=MagicMock()),
            patch.dict(sys.modules, {"app.cache": fake_cache_mod}),
        ):
            tasks = importlib.import_module("app.tasks")

        tasks.audit_and_cache_response(
            prompt="masked [REDACTED_CARD]",
            prompt_embedding=[0.0] * 384,
            response="ok",
            category="financial_policy",
            confidence=0.92,
            reason_codes=[],
            requires_action=False,
            allow_cache=False,
        )
        fake_vec.store_in_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
