"""Phase 4.0 integration tests: End-to-end /v1/chat/completions & /v1/models gateway.

Covers all 13 required scenarios using deterministic MockProvider and in-memory fakes.
Zero live provider calls, zero network access, zero ML/GPU imports.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import types
import unittest
from collections.abc import AsyncIterator
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import metrics, openai_api
from app.auth.context import TenantContext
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
from app.providers.mock import MockProvider
from app.providers.pricing import ModelPricing, PricingTable


class _FakeAsyncRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.counts: dict[str, int] = {}

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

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

    async def expire(self, _key: str, _ttl: int) -> bool:
        return True

    async def eval(self, script: str, numkeys: int, *args) -> object:
        keys = args[:numkeys]
        argv = args[numkeys:]
        if "INCRBY" in script:
            # _ATOMIC_RESERVE_TPM_LUA
            k = keys[0]
            amount = int(argv[0])
            limit = int(argv[1])
            current = self.counts.get(k, 0)
            if current + amount > limit:
                return [0, current]
            updated = current + amount
            self.counts[k] = updated
            return [1, updated]
        if "SET" in script and "delta" in script:
            # _ATOMIC_RECONCILE_TPM_LUA
            k = keys[0]
            delta = int(argv[0])
            current = self.counts.get(k, 0)
            updated = max(0, current + delta)
            self.counts[k] = updated
            return updated
        if "INCR" in script and "probe_key" not in script:
            k = keys[0]
            self.counts[k] = self.counts.get(k, 0) + 1
            return self.counts[k]
        if "probe_key" in script and "INCR" in script:
            state_key, breaker_key, cooldown_key, probe_key = keys
            threshold = int(argv[0])
            cooldown_target = str(argv[1])
            state = self.kv.get(state_key, "CLOSED")
            if state == "OPEN":
                return "OPEN"
            failures = int(self.kv.get(breaker_key, "0")) + 1
            self.kv[breaker_key] = str(failures)
            if failures >= threshold:
                self.kv[state_key] = "OPEN"
                self.kv[cooldown_key] = cooldown_target
                self.kv.pop(breaker_key, None)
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
        state_key, _cooldown_key, _probe_key = keys
        return 1 if self.kv.get(state_key, "CLOSED") == "OPEN" else 0


class _CancelTrackProvider:
    """Fake streaming provider recording whether upstream stream was closed cleanly."""

    def __init__(self, provider_id: str, model_id: str = "stream-m1") -> None:
        self.provider_id = provider_id
        self._models = {
            model_id: ProviderCapabilities(
                supports_streaming=True, privacy_tier="standard_no_train"
            )
        }
        self.stream_closed = False
        self.chunks_yielded = 0

    async def generate(self, req: InferenceRequest):
        raise NotImplementedError

    async def stream(self, req: InferenceRequest) -> AsyncIterator[StreamChunk]:
        try:
            for part in ("first ", "second ", "third"):
                self.chunks_yielded += 1
                yield StreamChunk(delta_text=part, provider_id=self.provider_id, model=req.model)
                await asyncio.sleep(0)
            yield StreamChunk(delta_text="", finish_reason="stop", provider_id=self.provider_id, model=req.model)
        finally:
            self.stream_closed = True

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


class _MidStreamErrorProvider(_CancelTrackProvider):
    def __init__(self, provider_id: str, error: ProviderError, model_id: str = "stream-m1") -> None:
        super().__init__(provider_id, model_id)
        self._error = error

    async def stream(self, req: InferenceRequest) -> AsyncIterator[StreamChunk]:
        try:
            yield StreamChunk(delta_text="partial ", provider_id=self.provider_id, model=req.model)
            await asyncio.sleep(0)
            raise self._error
        finally:
            self.stream_closed = True


class _FakeSessionCM:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, *_a):
        return False


def _make_ctx(
    *,
    tenant_id: UUID | None = None,
    user_id: UUID | None = None,
    scopes: frozenset[str] = frozenset({"chat:invoke", "models:read"}),
    role: str = "member",
) -> TenantContext:
    return TenantContext(
        user_id=user_id or uuid4(),
        tenant_id=tenant_id or uuid4(),
        role=role,
        is_platform_admin=False,
        auth_type="api_key",
        scopes=scopes,
        api_key_id=uuid4(),
    )


def _load_gateway():
    fake_redis = _FakeAsyncRedis()
    fake_cache = MagicMock()
    fake_cache.is_initialized = False
    fake_cache.search_cache.return_value = None
    fake_cache.client.get_collections.return_value = []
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


class TestPhase40GatewayIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.main, cls.redis, cls.cache, cls.delay = _load_gateway()
        cls.client = TestClient(cls.main.app)

    def setUp(self) -> None:
        asyncio.run(self.main.provider_registry.close_all())
        self.main.model_router._provider_breakers.clear()
        self.redis.kv.clear()
        self.redis.lists.clear()
        self.redis.counts.clear()
        self.cache.search_cache.reset_mock()
        self.cache.search_cache.side_effect = None
        self.cache.search_cache.return_value = None
        self.delay.reset_mock()
        metrics.reset_provider_runtime_statuses()
        openai_api._deps["classify_fn"] = lambda _p: (
            {"category": "general_chat", "is_followup": False},
            [0.1, 0.2, 0.3],
        )
        openai_api._deps["session_factory_fn"] = lambda: (lambda: _FakeSessionCM())

    def _auth_patch(self, ctx_or_exc):
        if isinstance(ctx_or_exc, Exception):
            return patch(
                "app.openai_api.resolve_request_auth",
                new=AsyncMock(side_effect=ctx_or_exc),
            )
        return patch(
            "app.openai_api.resolve_request_auth",
            new=AsyncMock(return_value=(ctx_or_exc, None)),
        )

    def test_01_authenticated_non_streaming_completion_and_08_format(self) -> None:
        """Scenarios 1 & 8: Authenticated completion returns OpenAI-compatible non-streaming JSON."""
        table = PricingTable()
        table.register(
            "mock_primary",
            "m1",
            ModelPricing(
                input_per_million=Decimal("1.00"),
                output_per_million=Decimal("2.00"),
                currency="USD",
            ),
        )
        provider = MockProvider(
            provider_id="mock_primary",
            default_response="Hello from Phase 4.0 gateway.",
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
            usage_override=UsageMetrics(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            pricing_table=table,
        )
        self.main.provider_registry.register(provider)
        ctx = _make_ctx()

        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "mock_primary"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
        ):
            resp = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_valid"},
                json={"messages": [{"role": "user", "content": "Say hello"}], "model": "m1"},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertTrue(body["id"].startswith("chatcmpl-"))
        self.assertEqual(body["model"], "m1")
        self.assertEqual(body["choices"][0]["message"]["role"], "assistant")
        self.assertEqual(body["choices"][0]["message"]["content"], "Hello from Phase 4.0 gateway.")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["prompt_tokens"], 100)
        self.assertEqual(body["usage"]["completion_tokens"], 50)
        self.assertAlmostEqual(body["usage"]["estimated_cost_usd"], 0.0002, places=6)
        self.assertEqual(body["x_gateway"]["provider"], "mock_primary")
        self.assertFalse(body["x_gateway"]["cache_hit"])

    def test_02_missing_invalid_revoked_and_unscoped_api_keys(self) -> None:
        """Scenario 2: Missing, invalid/revoked API keys return 401; missing scope returns 403."""
        # Missing credential -> 401 OpenAI error envelope
        r_missing = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(r_missing.status_code, 401)
        self.assertIn("error", r_missing.json())
        self.assertEqual(r_missing.json()["error"]["type"], "authentication_error")

        # Invalid or revoked key -> 401
        with self._auth_patch(HTTPException(status_code=401, detail="Invalid or expired API key.")):
            r_revoked = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_revoked"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
        self.assertEqual(r_revoked.status_code, 401)
        self.assertEqual(r_revoked.json()["error"]["code"], "invalid_credentials")

        # Missing chat:invoke scope -> 403
        ctx_no_chat = _make_ctx(scopes=frozenset({"models:read"}))
        with self._auth_patch(ctx_no_chat):
            r_scope = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_limited"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
        self.assertEqual(r_scope.status_code, 403)
        self.assertEqual(r_scope.json()["error"]["code"], "insufficient_scope")

    def test_03_tenant_isolation_cache_and_history(self) -> None:
        """Scenario 3: Client-supplied tenant_id is ignored; cache & Redis history are tenant-scoped."""
        provider = MockProvider(
            provider_id="mock_t",
            default_response="tenant answer",
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        self.main.provider_registry.register(provider)
        real_tenant = uuid4()
        real_user = uuid4()
        spoof_tenant = uuid4()
        conv_id = uuid4()
        ctx = _make_ctx(tenant_id=real_tenant, user_id=real_user)

        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "mock_t"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
        ):
            r = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_t"},
                json={
                    "messages": [{"role": "user", "content": "Hello tenant"}],
                    "conversation_id": str(conv_id),
                    "tenant_id": str(spoof_tenant),  # MUST be ignored!
                    "user_id": str(uuid4()),
                },
            )
        self.assertEqual(r.status_code, 200)
        # History key uses server-resolved tenant_id, NEVER spoof_tenant
        self.assertIn(f"sess_hot:{real_tenant}:{conv_id}", self.redis.lists)
        self.assertNotIn(f"sess_hot:{spoof_tenant}:{conv_id}", self.redis.lists)
        # Cache lookup used server-resolved tenant_id + user_id
        self.cache.search_cache.assert_called_once()
        kw = self.cache.search_cache.call_args.kwargs
        self.assertEqual(kw["tenant_id"], str(real_tenant))
        self.assertEqual(kw["user_id"], str(real_user))

    def test_04_cache_hit_and_miss_and_05_cache_failure_graceful(self) -> None:
        """Scenarios 4 & 5: Cache hit bypasses provider; miss & cache error fall through to inference."""
        provider = MockProvider(
            provider_id="mock_c",
            default_response="live answer",
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        self.main.provider_registry.register(provider)
        ctx = _make_ctx()

        # Hit
        self.cache.search_cache.return_value = {
            "score": 0.96,
            "payload": {"response": "cached answer", "model_id": "m1"},
        }
        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "mock_c"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
        ):
            r_hit = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_c"},
                json={"messages": [{"role": "user", "content": "repeat me"}]},
            )
        self.assertEqual(r_hit.status_code, 200)
        self.assertTrue(r_hit.json()["x_gateway"]["cache_hit"])
        self.assertEqual(r_hit.json()["choices"][0]["message"]["content"], "cached answer")
        self.assertEqual(len(provider.calls), 0)

        # Cache failure -> degrades cleanly to live inference
        self.cache.search_cache.side_effect = RuntimeError("Qdrant offline")
        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "mock_c"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
        ):
            r_deg = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_c"},
                json={"messages": [{"role": "user", "content": "still works"}]},
            )
        self.assertEqual(r_deg.status_code, 200)
        self.assertFalse(r_deg.json()["x_gateway"]["cache_hit"])
        self.assertEqual(r_deg.json()["choices"][0]["message"]["content"], "live answer")
        self.assertEqual(len(provider.calls), 1)

    def test_06_provider_fallback_and_isolated_circuit_breaker(self) -> None:
        """Scenario 6: Transient failure falls back and trips only the failing provider's breaker."""
        p_fail = MockProvider(
            provider_id="alpha",
            always_fail=ProviderError(ProviderErrorCode.TIMEOUT, "timeout", provider_id="alpha"),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        p_ok = MockProvider(
            provider_id="beta",
            default_response="beta ok",
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        self.main.provider_registry.register(p_fail)
        self.main.provider_registry.register(p_ok)
        self.main.model_router._provider_breakers["alpha"] = CircuitBreaker(
            self.redis, failure_threshold=2, provider_id="alpha"
        )
        self.main.model_router._provider_breakers["beta"] = CircuitBreaker(
            self.redis, failure_threshold=2, provider_id="beta"
        )
        ctx = _make_ctx()

        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "alpha,beta"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
        ):
            for _ in range(2):
                r = self.client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer aog_test_fb"},
                    json={"messages": [{"role": "user", "content": "hello"}]},
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["x_gateway"]["provider"], "beta")
                self.assertEqual(r.json()["x_gateway"]["route_reason"], "fallback")

        self.assertEqual(self.redis.kv.get("cb:alpha:state"), "OPEN")
        self.assertNotEqual(self.redis.kv.get("cb:beta:state"), "OPEN")

    def test_07_pii_privacy_restrictions_and_local_only(self) -> None:
        """Scenario 7: PII fails closed (422) without approved private provider and skips cache."""
        ordinary = MockProvider(
            provider_id="cloud_std",
            default_response="MUST_NOT_SEND",
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        self.main.provider_registry.register(ordinary)
        ctx = _make_ctx()

        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "cloud_std"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
            patch.object(settings, "ZDR_APPROVED_PROVIDERS", ""),
        ):
            r = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_pii"},
                json={"messages": [{"role": "user", "content": "My SSN is 123-45-6789"}]},
            )
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "no_eligible_private_provider")
        self.assertEqual(len(ordinary.calls), 0)
        self.cache.search_cache.assert_not_called()
        self.delay.assert_not_called()

        # local_only rejects even approved zdr_verified cloud providers
        zdr = MockProvider(
            provider_id="cloud_zdr",
            default_response="MUST_NOT_SEND_ZDR",
            models={"m1": ProviderCapabilities(privacy_tier="zdr_verified")},
        )
        self.main.provider_registry.register(zdr)
        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "cloud_zdr"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
            patch.object(settings, "ZDR_APPROVED_PROVIDERS", "cloud_zdr"),
        ):
            r_lo = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_lo"},
                json={
                    "messages": [{"role": "user", "content": "normal text"}],
                    "privacy_mode": "local_only",
                },
            )
        self.assertEqual(r_lo.status_code, 422)
        self.assertEqual(len(zdr.calls), 0)

    def test_09_streaming_sse_format_and_midstream_error_no_done(self) -> None:
        """Scenario 9: Proper OpenAI SSE format with [DONE], and no [DONE]/fallback on mid-stream error."""
        ok_p = MockProvider(
            provider_id="mock_s",
            default_response="Hello stream world!",
            chunk_size=6,
            models={"m1": ProviderCapabilities(supports_streaming=True, supports_usage_in_stream=True, privacy_tier="standard_no_train")},
        )
        self.main.provider_registry.register(ok_p)
        ctx = _make_ctx()

        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "mock_s"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
        ):
            r = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_s"},
                json={"messages": [{"role": "user", "content": "stream it"}], "stream": True},
            )
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/event-stream", r.headers["content-type"])
        lines = [ln for ln in r.text.splitlines() if ln.startswith("data: ")]
        self.assertEqual(lines[-1], "data: [DONE]")
        first_chunk = json.loads(lines[0][6:])
        self.assertEqual(first_chunk["object"], "chat.completion.chunk")
        self.assertEqual(first_chunk["choices"][0]["delta"]["role"], "assistant")
        combined = "".join(
            json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
            for ln in lines[:-1]
        )
        self.assertEqual(combined, "Hello stream world!")

        # Mid-stream error: NO fallback, NO data: [DONE]
        asyncio.run(self.main.provider_registry.close_all())
        p_err = _MidStreamErrorProvider(
            "err_s",
            ProviderError(ProviderErrorCode.PROVIDER_UNAVAILABLE, "secret gsk_fake1234567890", provider_id="err_s"),
        )
        p_backup = MockProvider(
            provider_id="backup_s",
            default_response="NEVER",
            models={"stream-m1": ProviderCapabilities(supports_streaming=True, privacy_tier="standard_no_train")},
        )
        self.main.provider_registry.register(p_err)
        self.main.provider_registry.register(p_backup)
        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "err_s,backup_s"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "stream-m1"),
        ):
            r_err = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_s2"},
                json={"messages": [{"role": "user", "content": "stream fail"}], "stream": True},
            )
        self.assertNotIn("data: [DONE]", r_err.text)
        self.assertNotIn("gsk_", r_err.text)
        self.assertIn('"error"', r_err.text)
        self.assertEqual(len(p_backup.calls), 0)
        self.assertTrue(p_err.stream_closed)

    def test_10_client_cancellation_closes_upstream_stream(self) -> None:
        """Scenario 10: Client disconnect triggers clean upstream stream closure without caching."""
        p_cancel = _CancelTrackProvider("cancel_s")
        self.main.provider_registry.register(p_cancel)
        ctx = _make_ctx()
        checks = {"n": 0}

        async def _disconnect_on_second(_self):
            checks["n"] += 1
            return checks["n"] >= 2

        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "cancel_s"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "stream-m1"),
            patch("starlette.requests.Request.is_disconnected", _disconnect_on_second),
        ):
            try:
                self.client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer aog_test_cancel"},
                    json={"messages": [{"role": "user", "content": "cancel me"}], "stream": True},
                )
            except Exception:
                pass

        self.assertTrue(p_cancel.stream_closed)
        self.delay.assert_not_called()

    def test_11_usage_cost_tracking_and_12_safe_provider_error(self) -> None:
        """Scenarios 11 & 12: Cost/usage recorded when known; provider errors never leak secrets."""
        secret_val = "gsk_" + "FAKEV1SECRET0000111122223333"
        p_auth = MockProvider(
            provider_id="bad_auth",
            always_fail=ProviderError(
                ProviderErrorCode.AUTH_ERROR,
                f"Rejected {secret_val}",
                provider_id="bad_auth",
                http_status=401,
            ),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        self.main.provider_registry.register(p_auth)
        ctx = _make_ctx()

        with (
            self._auth_patch(ctx),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "bad_auth"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
        ):
            r = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_err"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
        self.assertEqual(r.status_code, 502)
        self.assertNotIn(secret_val, r.text)
        self.assertEqual(r.json()["error"]["code"], "auth_error")

        # Optional UsageRecord persistence invoked only when POSTGRES_ENABLED=true
        added_records: list[object] = []

        class _CaptureSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

            def add(self, obj):
                added_records.append(obj)

            async def commit(self):
                return None

        asyncio.run(self.main.provider_registry.close_all())
        p_ok = MockProvider(
            provider_id="ok_u",
            default_response="tracked",
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
            usage_override=UsageMetrics(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        self.main.provider_registry.register(p_ok)
        openai_api._deps["session_factory_fn"] = lambda: (lambda: _CaptureSession())
        fake_db_models = types.ModuleType("app.db.models")

        class _FakeUsageRecord:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        fake_db_models.UsageRecord = _FakeUsageRecord

        with (
            self._auth_patch(ctx),
            patch.dict(sys.modules, {"app.db.models": fake_db_models}),
            patch.object(settings, "POSTGRES_ENABLED", True),
            patch.object(settings, "DEFAULT_PROVIDER_ORDER", "ok_u"),
            patch.object(settings, "DEFAULT_PROVIDER_MODEL", "m1"),
        ):
            r_ok = self.client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer aog_test_usage"},
                json={"messages": [{"role": "user", "content": "track"}]},
            )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(len(added_records), 1)
        rec = added_records[0]
        self.assertEqual(rec.tenant_id, ctx.tenant_id)
        self.assertEqual(rec.provider_key, "ok_u")
        self.assertEqual(rec.total_tokens, 15)
        self.assertIsNone(rec.estimated_cost_usd)  # Unknown pricing stays None!

    def test_13_v1_models_lists_only_configured_models(self) -> None:
        """Scenario 13: GET /v1/models requires auth and lists only registered models without secrets."""
        r_unauth = self.client.get("/v1/models")
        self.assertEqual(r_unauth.status_code, 401)

        p1 = MockProvider(
            provider_id="prov_one",
            models={"model-alpha": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        self.main.provider_registry.register(p1)
        ctx = _make_ctx()
        with self._auth_patch(ctx):
            r = self.client.get("/v1/models", headers={"Authorization": "Bearer aog_test_m"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["object"], "list")
        self.assertEqual(len(body["data"]), 1)
        self.assertEqual(body["data"][0]["id"], "model-alpha")
        self.assertEqual(body["data"][0]["owned_by"], "prov_one")
        self.assertNotIn("secret_env_ref", r.text)


if __name__ == "__main__":
    unittest.main()
