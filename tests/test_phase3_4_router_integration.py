"""Phase 3.4 integration tests: ProviderRegistry, CPU-first routing, PII gate, and observability.

All tests run deterministically with MockProvider and in-memory fakes.
Zero live provider calls, zero network access, zero ML/GPU imports.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
import sys
import threading
import types
import unittest
from collections.abc import AsyncIterator
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app import metrics, observability
from app.circuit_breaker import CircuitBreaker
from app.config import settings
from app.providers.base import (
    InferenceRequest,
    ModelDescriptor,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    ProviderHealth,
    StreamChunk,
    UsageMetrics,
)
from app.providers.factory import populate_default_registry
from app.providers.local_engine import LocalEngineProvider
from app.providers.mock import MockProvider
from app.providers.pricing import ModelPricing, PricingTable
from app.providers.registry import ProviderRegistry
from app.router import HybridRouter


class _FakeBreakerRedis:
    """In-memory async Redis supporting the CircuitBreaker Lua scripts deterministically."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.ping_ok = True

    async def ping(self) -> bool:
        return self.ping_ok

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set(self, key: str, value: str, **_kwargs) -> bool:
        self.kv[key] = str(value)
        return True

    async def incr(self, key: str) -> int:
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    async def expire(self, _key: str, _ttl: int) -> bool:
        return True

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        items = self.lists.get(key, [])
        if start < 0:
            start = max(0, len(items) + start)
        if end < 0:
            end = len(items) + end
        return list(items[start : end + 1])

    async def rpush(self, key: str, *values: str) -> int:
        bucket = self.lists.setdefault(key, [])
        bucket.extend(values)
        return len(bucket)

    async def ltrim(self, key: str, start: int, end: int) -> bool:
        items = self.lists.get(key, [])
        if start < 0:
            start = max(0, len(items) + start)
        if end < 0:
            end = len(items) + end
        self.lists[key] = items[start : end + 1]
        return True

    async def eval(self, script: str, numkeys: int, *args) -> object:
        keys = args[:numkeys]
        argv = args[numkeys:]
        if "probe_key" in script and "INCR" in script:
            state_key, breaker_key, cooldown_key, probe_key = keys
            threshold = int(argv[0])
            cooldown_target = str(argv[1])
            state = self.kv.get(state_key, "CLOSED")
            if state == "HALF-OPEN":
                self.kv[state_key] = "OPEN"
                self.kv[cooldown_key] = cooldown_target
                self.kv.pop(breaker_key, None)
                self.kv.pop(probe_key, None)
                return "OPEN"
            if state == "OPEN":
                if cooldown_key not in self.kv:
                    self.kv[cooldown_key] = cooldown_target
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
        if "DEL" in script and "prev" in script:
            state_key, breaker_key, cooldown_key, probe_key = keys
            prev = self.kv.get(state_key, "CLOSED")
            self.kv[state_key] = "CLOSED"
            for k in (breaker_key, cooldown_key, probe_key):
                self.kv.pop(k, None)
            return prev
        # _CHECK_AND_ACQUIRE_LUA
        state_key, cooldown_key, probe_key = keys
        now = float(argv[0])
        state = self.kv.get(state_key, "CLOSED")
        if state == "CLOSED":
            return 0
        if state == "OPEN":
            raw_cd = self.kv.get(cooldown_key)
            cd = float(raw_cd) if raw_cd is not None else 0.0
            if now >= cd:
                self.kv[state_key] = "HALF-OPEN"
                self.kv[probe_key] = "1"
                return 0
            return 1
        if state == "HALF-OPEN":
            if probe_key not in self.kv:
                self.kv[probe_key] = "1"
                return 0
            return 1
        return 0


class _MidStreamFailProvider:
    """Custom fake provider that emits output chunks before failing."""

    def __init__(
        self,
        provider_id: str,
        *,
        emit_before_fail: bool,
        error: ProviderError,
        as_chunk_error: bool = False,
        model_id: str = "stream-m1",
    ) -> None:
        self.provider_id = provider_id
        self.emit_before_fail = emit_before_fail
        self.error = error
        self.as_chunk_error = as_chunk_error
        self._models = {
            model_id: ProviderCapabilities(
                supports_streaming=True, privacy_tier="standard_no_train"
            )
        }
        self.stream_calls = 0

    async def generate(self, req: InferenceRequest):
        raise self.error

    async def stream(self, req: InferenceRequest) -> AsyncIterator[StreamChunk]:
        self.stream_calls += 1
        if self.emit_before_fail:
            yield StreamChunk(delta_text="partial ", provider_id=self.provider_id, model=req.model)
            await asyncio.sleep(0)
        if self.as_chunk_error:
            yield StreamChunk(error=self.error, provider_id=self.provider_id, model=req.model)
            return
        raise self.error

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_id=self.provider_id, status="healthy")

    async def list_models(self) -> list[ModelDescriptor]:
        return [
            ModelDescriptor(model_id=m, provider_id=self.provider_id, capabilities=c)
            for m, c in self._models.items()
        ]

    def get_capabilities(self, model_id: str) -> ProviderCapabilities:
        return self._models[model_id]

    def normalize_usage(self, raw_usage, req, output_text):
        return UsageMetrics()

    async def close(self) -> None:
        return None


def _json_answer(text: str, category: str = "general_chat") -> str:
    return json.dumps({
        "answer": text,
        "intent_category": category,
        "confidence_score": 0.92,
        "requires_action": False,
    })


class TestPhase34RouterIntegration(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        metrics.reset_provider_runtime_statuses()

    def tearDown(self) -> None:
        metrics.reset_provider_runtime_statuses()

    async def test_cpu_only_routes_to_eligible_cloud_provider(self) -> None:
        """Scenario 2: LOCAL_INFERENCE_ENABLED=false routes normal requests to eligible cloud provider."""
        redis_fake = _FakeBreakerRedis()
        registry = ProviderRegistry()
        cloud = MockProvider(
            provider_id="cloud_a",
            default_response=_json_answer("Hello from cloud A"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        registry.register(cloud)

        router = HybridRouter(
            local_engine=None,
            redis_client=redis_fake,
            provider_registry=registry,
            default_model="m1",
        )
        result = await router.generate_response_detailed(
            user_prompt="What is Python?",
            system_context="You are helpful.",
            has_pii=False,
            confidence_score=0.85,
            gpu_semaphore=asyncio.Semaphore(1),
            intent_category="technical_support",
        )
        self.assertEqual(result.provider_id, "cloud_a")
        self.assertEqual(result.source, "provider:cloud_a")
        self.assertEqual(result.model, "m1")
        self.assertFalse(result.fallback_used)
        self.assertEqual(json.loads(result.raw_text)["answer"], "Hello from cloud A")
        self.assertEqual(len(cloud.calls), 1)

    async def test_fallback_on_transient_errors_and_no_fallback_on_auth_error(self) -> None:
        """Scenario 3: Falls back on TIMEOUT/RATE_LIMITED/UNAVAILABLE; stops on AUTH_ERROR."""
        redis_fake = _FakeBreakerRedis()

        for code in (
            ProviderErrorCode.TIMEOUT,
            ProviderErrorCode.PROVIDER_UNAVAILABLE,
            ProviderErrorCode.RATE_LIMITED,
        ):
            registry = ProviderRegistry()
            primary = MockProvider(
                provider_id="primary",
                always_fail=ProviderError(code, f"fail {code.value}", provider_id="primary"),
                models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
            )
            backup = MockProvider(
                provider_id="backup",
                default_response=_json_answer(f"Recovered from {code.value}"),
                models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
            )
            registry.register(primary)
            registry.register(backup)
            router = HybridRouter(
                None,
                redis_fake,
                provider_registry=registry,
                provider_order=("primary", "backup"),
                default_model="m1",
            )
            res = await router.generate_response_detailed(
                "hi", "ctx", False, 0.9, asyncio.Semaphore(1), "general_chat"
            )
            self.assertEqual(res.provider_id, "backup")
            self.assertTrue(res.fallback_used)
            self.assertIn("FALLBACK_USED", res.reason_codes)

        # AUTH_ERROR must NOT fall back to backup and must NOT trip the circuit breaker.
        registry2 = ProviderRegistry()
        auth_fail = MockProvider(
            provider_id="auth_p",
            always_fail=ProviderError(ProviderErrorCode.AUTH_ERROR, "bad key", provider_id="auth_p", http_status=401),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        backup2 = MockProvider(
            provider_id="backup_p",
            default_response=_json_answer("should not be called"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        registry2.register(auth_fail)
        registry2.register(backup2)
        router2 = HybridRouter(
            None,
            _FakeBreakerRedis(),
            provider_registry=registry2,
            provider_order=("auth_p", "backup_p"),
            default_model="m1",
        )
        res2 = await router2.generate_response_detailed(
            "hi", "ctx", False, 0.9, asyncio.Semaphore(1), "general_chat"
        )
        self.assertEqual(res2.source, "fallback_no_eligible_provider")
        self.assertEqual(len(backup2.calls), 0)
        self.assertEqual(await router2.get_breaker("auth_p").get_state(), "CLOSED")

    async def test_streaming_no_fallback_after_output_started_and_fallback_before(self) -> None:
        """Scenario 4: Fallback forbidden once streaming emits; allowed before output begins."""
        # Case A: failure AFTER emitting chunk (raised exception) -> NO fallback
        reg_a = ProviderRegistry()
        p_fail_mid = _MidStreamFailProvider(
            "mid_fail",
            emit_before_fail=True,
            error=ProviderError(ProviderErrorCode.PROVIDER_UNAVAILABLE, "dropped", provider_id="mid_fail"),
        )
        p_backup_a = MockProvider(
            provider_id="backup_a",
            default_response="SHOULD_NOT_APPEAR",
            models={"stream-m1": ProviderCapabilities(supports_streaming=True, privacy_tier="standard_no_train")},
        )
        reg_a.register(p_fail_mid)
        reg_a.register(p_backup_a)
        router_a = HybridRouter(
            None, _FakeBreakerRedis(), provider_registry=reg_a, provider_order=("mid_fail", "backup_a"), default_model="stream-m1"
        )
        chunks_a = [c async for c in router_a.stream_response("hi", "sys")]
        self.assertTrue(any(c.delta_text == "partial " for c in chunks_a))
        self.assertIsNotNone(chunks_a[-1].error)
        self.assertEqual(len(p_backup_a.calls), 0)

        # Case B: failure via StreamChunk(error=...) AFTER emitting chunk -> NO fallback
        reg_b = ProviderRegistry()
        p_chunk_err = _MidStreamFailProvider(
            "chunk_err",
            emit_before_fail=True,
            as_chunk_error=True,
            error=ProviderError(ProviderErrorCode.INVALID_RESPONSE, "eof", provider_id="chunk_err"),
        )
        p_backup_b = MockProvider(
            provider_id="backup_b",
            default_response="SHOULD_NOT_APPEAR",
            models={"stream-m1": ProviderCapabilities(supports_streaming=True, privacy_tier="standard_no_train")},
        )
        reg_b.register(p_chunk_err)
        reg_b.register(p_backup_b)
        router_b = HybridRouter(
            None, _FakeBreakerRedis(), provider_registry=reg_b, provider_order=("chunk_err", "backup_b"), default_model="stream-m1"
        )
        chunks_b = [c async for c in router_b.stream_response("hi", "sys")]
        self.assertIsNotNone(chunks_b[-1].error)
        self.assertEqual(len(p_backup_b.calls), 0)

        # Case C: failure BEFORE emitting any chunk -> fallback succeeds
        reg_c = ProviderRegistry()
        p_fail_pre = _MidStreamFailProvider(
            "pre_fail",
            emit_before_fail=False,
            error=ProviderError(ProviderErrorCode.PROVIDER_UNAVAILABLE, "down", provider_id="pre_fail"),
        )
        p_backup_c = MockProvider(
            provider_id="backup_c",
            default_response="Recovered stream",
            models={"stream-m1": ProviderCapabilities(supports_streaming=True, privacy_tier="standard_no_train")},
        )
        reg_c.register(p_fail_pre)
        reg_c.register(p_backup_c)
        router_c = HybridRouter(
            None, _FakeBreakerRedis(), provider_registry=reg_c, provider_order=("pre_fail", "backup_c"), default_model="stream-m1"
        )
        chunks_c = [c async for c in router_c.stream_response("hi", "sys")]
        self.assertEqual("".join(c.delta_text for c in chunks_c), "Recovered stream")
        self.assertEqual(len(p_backup_c.calls), 1)

    async def test_pii_rejected_for_ordinary_and_unapproved_zdr_providers(self) -> None:
        """Scenario 5: PII fails closed for standard_no_train AND unapproved zdr_verified."""
        registry = ProviderRegistry()
        ordinary = MockProvider(
            provider_id="ordinary_cloud",
            default_response=_json_answer("LEAKED"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        unapproved_zdr = MockProvider(
            provider_id="zdr_unapproved",
            default_response=_json_answer("LEAKED_ZDR"),
            models={"m1": ProviderCapabilities(privacy_tier="zdr_verified")},
        )
        registry.register(ordinary)
        registry.register(unapproved_zdr)

        router = HybridRouter(
            local_engine=None,
            redis_client=_FakeBreakerRedis(),
            provider_registry=registry,
            zdr_approved_providers=frozenset(),  # NOT approved by policy
            default_model="m1",
        )
        res = await router.generate_response_detailed(
            user_prompt="My SSN is [REDACTED_SSN]",
            system_context="ctx",
            has_pii=True,
            confidence_score=0.9,
            gpu_semaphore=asyncio.Semaphore(1),
            intent_category="general_chat",
        )
        self.assertEqual(res.source, "fallback_no_eligible_provider")
        self.assertEqual(res.confidence, 0.0)
        self.assertIn("NO_ELIGIBLE_PRIVATE_PROVIDER", res.reason_codes)
        self.assertEqual(len(ordinary.calls), 0)
        self.assertEqual(len(unapproved_zdr.calls), 0)

    async def test_pii_routes_to_approved_zdr_and_local_private(self) -> None:
        """Scenario 6: Approved zdr_verified and local_private providers are allowed for PII."""
        # Approved ZDR
        reg1 = ProviderRegistry()
        ordinary = MockProvider(
            provider_id="ordinary",
            default_response=_json_answer("NEVER"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        zdr_ok = MockProvider(
            provider_id="zdr_approved",
            default_response=_json_answer("Safe ZDR answer"),
            models={"m1": ProviderCapabilities(privacy_tier="zdr_verified")},
        )
        reg1.register(ordinary)
        reg1.register(zdr_ok)
        router1 = HybridRouter(
            None,
            _FakeBreakerRedis(),
            provider_registry=reg1,
            provider_order=("ordinary", "zdr_approved"),
            zdr_approved_providers=frozenset({"zdr_approved"}),
            default_model="m1",
        )
        res1 = await router1.generate_response_detailed(
            "My email is [REDACTED_EMAIL]", "ctx", True, 0.9, asyncio.Semaphore(1), "general_chat"
        )
        self.assertEqual(res1.provider_id, "zdr_approved")
        self.assertEqual(res1.source, "provider:zdr_approved_privacy_lock")
        self.assertEqual(len(ordinary.calls), 0)
        self.assertEqual(len(zdr_ok.calls), 1)

        # Local-private worker in registry
        reg2 = ProviderRegistry()
        local_worker = MockProvider(
            provider_id="local_worker",
            default_response=_json_answer("Safe local worker"),
            models={"m1": ProviderCapabilities(privacy_tier="local_private")},
        )
        reg2.register(local_worker)
        router2 = HybridRouter(
            None,
            _FakeBreakerRedis(),
            provider_registry=reg2,
            default_model="m1",
        )
        res2 = await router2.generate_response_detailed(
            "My phone is [REDACTED_PHONE]", "ctx", True, 0.9, asyncio.Semaphore(1), "general_chat"
        )
        self.assertEqual(res2.provider_id, "local_worker")
        self.assertEqual(res2.source, "provider:local_worker_privacy_lock")

    async def test_no_eligible_provider_returns_safe_fallback(self) -> None:
        """Scenario 7: Empty registry or all breakers open fails safely."""
        router = HybridRouter(None, _FakeBreakerRedis(), provider_registry=ProviderRegistry())
        res = await router.generate_response_detailed(
            "hello", "ctx", False, 0.9, asyncio.Semaphore(1), "general_chat"
        )
        self.assertEqual(res.source, "fallback_no_eligible_provider")
        self.assertEqual(res.confidence, 0.0)
        self.assertIn("NO_ELIGIBLE_PROVIDER", res.reason_codes)

    async def test_circuit_breaker_isolation_between_providers(self) -> None:
        """Scenario 8: Tripping provider alpha's breaker never blocks provider beta or legacy groq."""
        redis_fake = _FakeBreakerRedis()
        reg = ProviderRegistry()
        alpha = MockProvider(
            provider_id="alpha",
            always_fail=ProviderError(ProviderErrorCode.TIMEOUT, "timeout", provider_id="alpha"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        beta = MockProvider(
            provider_id="beta",
            default_response=_json_answer("beta alive"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        reg.register(alpha)
        reg.register(beta)

        cb_alpha = CircuitBreaker(redis_fake, failure_threshold=2, provider_id="alpha")
        cb_beta = CircuitBreaker(redis_fake, failure_threshold=2, provider_id="beta")
        cb_groq = CircuitBreaker(redis_fake, failure_threshold=2, provider_id="groq")

        router = HybridRouter(
            None,
            redis_fake,
            provider_registry=reg,
            provider_breakers={"alpha": cb_alpha, "beta": cb_beta, "groq": cb_groq},
            provider_order=("alpha", "beta"),
            default_model="m1",
        )
        for _ in range(2):
            res = await router.generate_response_detailed(
                "hi", "ctx", False, 0.9, asyncio.Semaphore(1), "general_chat"
            )
            self.assertEqual(res.provider_id, "beta")

        self.assertEqual(await cb_alpha.get_state(), "OPEN")
        self.assertEqual(await cb_beta.get_state(), "CLOSED")
        self.assertEqual(await cb_groq.get_state(), "CLOSED")
        self.assertEqual(redis_fake.kv.get("cb:alpha:state"), "OPEN")
        self.assertNotEqual(redis_fake.kv.get("circuit_breaker:groq:state"), "OPEN")

    async def test_usage_and_cost_metric_attribution_no_fake_zero(self) -> None:
        """Scenario 9: Tracks tokens accurately and records cost ONLY when pricing is known."""
        table = PricingTable()
        table.register(
            "priced_p",
            "m_priced",
            ModelPricing(
                input_per_million=Decimal("1.00"),
                output_per_million=Decimal("2.00"),
                currency="USD",
            ),
        )
        reg = ProviderRegistry()
        priced = MockProvider(
            provider_id="priced_p",
            default_response=_json_answer("priced ok"),
            models={"m_priced": ProviderCapabilities(privacy_tier="standard_no_train")},
            usage_override=UsageMetrics(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            pricing_table=table,
        )
        unpriced = MockProvider(
            provider_id="unpriced_p",
            default_response=_json_answer("unpriced ok"),
            models={"m_unpriced": ProviderCapabilities(privacy_tier="standard_no_train")},
            usage_override=UsageMetrics(prompt_tokens=200, completion_tokens=100, total_tokens=300),
        )
        reg.register(priced)
        reg.register(unpriced)

        before = metrics.read_prometheus_metrics()["providers"]
        before_priced_cost = before["cost_usd"].get("priced_p", {}).get("m_priced", 0.0)
        before_unpriced_cost = before["cost_usd"].get("unpriced_p", {})

        r1 = HybridRouter(None, _FakeBreakerRedis(), provider_registry=reg, provider_order=("priced_p",), default_model="m_priced")
        r2 = HybridRouter(None, _FakeBreakerRedis(), provider_registry=reg, provider_order=("unpriced_p",), default_model="m_unpriced")
        res1 = await r1.generate_response_detailed("hi", "ctx", False, 0.9, asyncio.Semaphore(1), "general_chat")
        res2 = await r2.generate_response_detailed("hi", "ctx", False, 0.9, asyncio.Semaphore(1), "general_chat")

        self.assertEqual(res1.usage.estimated_cost_usd, Decimal("0.00200000"))
        self.assertIsNone(res2.usage.estimated_cost_usd)

        after = metrics.read_prometheus_metrics()["providers"]
        self.assertAlmostEqual(
            after["cost_usd"]["priced_p"]["m_priced"] - before_priced_cost,
            0.002,
            places=6,
        )
        # Unpriced model MUST NOT emit a fabricated 0.0 cost series!
        self.assertEqual(after["cost_usd"].get("unpriced_p", {}), before_unpriced_cost)
        self.assertGreaterEqual(after["tokens"]["priced_p"]["prompt"], 1000)
        self.assertGreaterEqual(after["tokens"]["priced_p"]["completion"], 500)


class TestPhase34AppLifecycleAndObservability(unittest.TestCase):
    def _load_cpu_main(self):
        fake_redis = _FakeBreakerRedis()
        fake_cache = MagicMock()
        fake_cache.is_initialized = False
        fake_cache.client.get_collections.return_value = []
        fake_cache.search_cache.return_value = None
        fake_cache_mod = types.ModuleType("app.cache")
        fake_cache_mod.vector_cache = fake_cache

        fake_tasks_mod = types.ModuleType("app.tasks")
        fake_delay = MagicMock()
        fake_tasks_mod.audit_and_cache_response = MagicMock(delay=fake_delay)

        sys.modules.pop("app.main", None)
        sys.modules.pop("app.nlp", None)
        with (
            patch.object(settings, "GROQ_API_KEY", ""),
            patch.object(settings, "LOCAL_INFERENCE_ENABLED", False),
            patch.object(settings, "EMBEDDING_MODE", "disabled"),
            patch.object(settings, "POSTGRES_ENABLED", False),
            patch("redis.asyncio.from_url", return_value=fake_redis),
            patch.dict(sys.modules, {"app.cache": fake_cache_mod, "app.tasks": fake_tasks_mod}),
        ):
            main_mod = importlib.import_module("app.main")
        return main_mod, fake_redis, fake_cache, fake_delay

    def test_lazy_import_zero_groq_sdk_and_shutdown_closes_providers(self) -> None:
        """Scenario 11: Zero AsyncGroq import, lazy startup population, close_all() on shutdown."""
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
            "assert 'groq' not in sys.modules, 'groq SDK must not be imported'; "
            "assert len(app.main.provider_registry) == 0, 'registry must start empty on import'; "
            "print('LAZY_NO_GROQ_OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, msg=f"STDERR:\n{proc.stderr}")
        self.assertIn("LAZY_NO_GROQ_OK", proc.stdout)

        main_mod, _r, _c, _d = self._load_cpu_main()
        mock_p = MockProvider(
            provider_id="lifecycle_mock",
            default_response=_json_answer("ok"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )

        def _fake_populate(reg: ProviderRegistry, **_kw):
            reg.register(mock_p)
            return ["lifecycle_mock"]

        with (
            patch.object(main_mod, "populate_default_registry", side_effect=_fake_populate),
            patch.object(main_mod, "dispose_db_engine", new=AsyncMock()),
        ):
            with TestClient(main_mod.app) as client:
                self.assertIn("lifecycle_mock", main_mod.provider_registry)
                self.assertEqual(client.get("/health/live").status_code, 200)
        self.assertTrue(mock_p.closed)
        self.assertEqual(len(main_mod.provider_registry), 0)

    def test_factory_validates_url_and_never_assumes_zdr(self) -> None:
        """Factory blocks unsafe GROQ_BASE_URL and defaults cloud privacy_tier to standard_no_train."""
        reg = ProviderRegistry()
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_only_not_real_123456"}),
            patch.object(settings, "GROQ_BASE_URL", "http://169.254.169.254/latest/meta-data"),
            patch.object(settings, "APP_ENV", "production"),
        ):
            with self.assertRaises(ValueError):
                populate_default_registry(reg)

        reg2 = ProviderRegistry()
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_only_not_real_123456"}),
            patch.object(settings, "GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            patch.object(settings, "GROQ_MODEL", "openai/gpt-oss-20b"),
        ):
            added = populate_default_registry(reg2)
            self.assertEqual(added, ["groq"])
            adapter = reg2.require("groq")
            caps = adapter.get_capabilities("openai/gpt-oss-20b")
            self.assertEqual(caps.privacy_tier, "standard_no_train")
            asyncio.run(reg2.close_all())

    def test_cpu_only_end_to_end_chat_and_legacy_contract(self) -> None:
        """Scenarios 1 & 10: Full /api/v1/chat in CPU-only mode preserves legacy ChatResponse contract."""
        main_mod, fake_redis, _fake_cache, fake_delay = self._load_cpu_main()
        mock_cloud = MockProvider(
            provider_id="mock_cloud",
            default_response=_json_answer("CPU-only gateway works!", "technical_support"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        main_mod.provider_registry.register(mock_cloud)
        with (
            patch.object(settings, "EMBEDDING_MODE", "disabled"),
            patch.object(settings, "ALLOW_LEGACY_UNAUTH_CHAT", True),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
            patch.object(main_mod, "populate_default_registry", return_value=[]),
        ):
            client = TestClient(main_mod.app)
            resp = client.post("/api/v1/chat", json={"prompt": "How do I debug FastAPI?", "session_id": "cpu-s1"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["response"], "CPU-only gateway works!")
            meta = body["metadata"]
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
                self.assertIn(required_key, meta)
            self.assertEqual(meta["source"], "provider:mock_cloud")
            self.assertFalse(meta["cache_hit"])
            self.assertFalse(meta["pii_detected"])
            self.assertEqual(len(mock_cloud.calls), 1)
            self.assertIn("session:cpu-s1", fake_redis.lists)
            # Cleanup registered mock
            asyncio.run(main_mod.provider_registry.close_all())

    def test_health_readiness_optional_disabled_and_qdrant_offloaded(self) -> None:
        """Scenario 12: Disabled optional services stay ready; _check_qdrant runs off the event loop."""
        main_mod, fake_redis, fake_cache, _fake_delay = self._load_cpu_main()
        qdrant_threads: list[int] = []
        main_thread_id = threading.get_ident()

        def _fake_collections():
            qdrant_threads.append(threading.get_ident())
            return []

        fake_cache.is_initialized = True
        fake_cache.client.get_collections.side_effect = _fake_collections
        async def _fake_prom():
            return {"status": "unreachable", "url": "http://localhost:9090"}

        with (
            patch.object(settings, "EMBEDDING_MODE", "disabled"),
            patch.object(settings, "LOCAL_INFERENCE_ENABLED", False),
            patch.object(settings, "POSTGRES_ENABLED", False),
            patch.object(settings, "OBSERVABILITY_REQUIRE_AUTH", False),
            patch.object(observability, "_check_prometheus_server", _fake_prom),
        ):
            client = TestClient(main_mod.app)
            r_ready = client.get("/health/ready")
            self.assertEqual(r_ready.status_code, 200)
            ready_body = r_ready.json()
            self.assertEqual(ready_body["status"], "ready")
            self.assertIn("providers", ready_body["dependencies"])
            self.assertFalse(ready_body["dependencies"]["providers"]["required"])

            r_obs = client.get("/api/v1/observability/health")
            self.assertEqual(r_obs.status_code, 200)
            obs_body = r_obs.json()
            self.assertEqual(obs_body["status"], "healthy")
            self.assertIn("providers", obs_body["dependencies"])
            self.assertIn("groq_cloud", obs_body["dependencies"])
            # _check_qdrant ran in worker thread, not event loop thread
            self.assertTrue(qdrant_threads)
            self.assertNotIn(main_thread_id, qdrant_threads)

    def test_auth_tenant_isolation_and_fallback_not_cached(self) -> None:
        """Scenario 13: Auth/scope checks, tenant-scoped session keys, and PII fallback not cached."""
        main_mod, fake_redis, _fake_cache, fake_delay = self._load_cpu_main()
        from app.auth.context import TenantContext

        tenant_id = uuid4()
        user_id = uuid4()
        auth_ctx = TenantContext(
            user_id=user_id,
            tenant_id=tenant_id,
            role="member",
            is_platform_admin=False,
            auth_type="api_key",
            scopes=frozenset({"chat:invoke"}),
            api_key_id=uuid4(),
        )
        mock_local_priv = MockProvider(
            provider_id="priv_worker",
            default_response=_json_answer("Tenant safe"),
            models={"m1": ProviderCapabilities(privacy_tier="local_private")},
        )
        main_mod.provider_registry.register(mock_local_priv)

        class _FakeSessionCM:
            async def __aenter__(self):
                return object()
            async def __aexit__(self, *_a):
                return False

        with (
            patch.object(settings, "ALLOW_LEGACY_UNAUTH_CHAT", False),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
            patch("app.db.session.get_session_factory", return_value=lambda: _FakeSessionCM()),
            patch(
                "app.auth.dependencies.resolve_request_auth",
                new=AsyncMock(return_value=(auth_ctx, None)),
            ),
        ):
            client = TestClient(main_mod.app)
            # Unauthenticated call fails closed
            r_unauth = client.post("/api/v1/chat", json={"prompt": "hi", "session_id": "s1"})
            self.assertEqual(r_unauth.status_code, 403)

            # Authenticated call uses tenant-scoped Redis key
            r_ok = client.post(
                "/api/v1/chat",
                json={"prompt": "hello tenant", "session_id": "s1"},
                headers={"Authorization": "Bearer aog_test_dummy"},
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertIn(f"sess_hot:{tenant_id}:s1", fake_redis.lists)
            self.assertNotIn("session:s1", fake_redis.lists)

        # Fallback (no eligible private provider for PII) must NOT write memory or cache
        asyncio.run(main_mod.provider_registry.close_all())
        fake_delay.reset_mock()
        fake_redis.lists.clear()
        with patch.object(settings, "ALLOW_LEGACY_UNAUTH_CHAT", True):
            client = TestClient(main_mod.app)
            r_pii = client.post(
                "/api/v1/chat",
                json={"prompt": "My SSN is 123-45-6789", "session_id": "pii-s1"},
            )
            self.assertEqual(r_pii.status_code, 200)
            self.assertEqual(r_pii.json()["metadata"]["source"], "fallback_no_eligible_provider")
            self.assertIn("NO_ELIGIBLE_PRIVATE_PROVIDER", r_pii.json()["metadata"]["reason_codes"])
            self.assertNotIn("session:pii-s1", fake_redis.lists)
            fake_delay.assert_not_called()

    def test_local_engine_provider_protocol_bridge(self) -> None:
        """LocalEngineProvider bridges legacy generate_with_status cleanly without ML imports."""
        fake_engine = MagicMock()
        fake_engine.device = "cuda"
        fake_engine.model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        fake_engine.generate_with_status.return_value = (
            _json_answer("local reply"),
            [0.1],
            False,
        )
        bridge = LocalEngineProvider(fake_engine)
        caps = bridge.get_capabilities("Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(caps.privacy_tier, "local_private")
        self.assertFalse(caps.supports_streaming)
        health = asyncio.run(bridge.health_check())
        self.assertEqual(health.status, "healthy")
        asyncio.run(bridge.close())
        self.assertEqual(asyncio.run(bridge.health_check()).status, "unavailable")


if __name__ == "__main__":
    unittest.main()
