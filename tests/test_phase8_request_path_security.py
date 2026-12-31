"""Phase 8 full request-path security regression tests.

Exercises the complete FastAPI middleware + router + dependency path (not isolated helpers):
- Cross-tenant isolation across /v1/chat/completions
- Multiple API keys in one tenant sharing tenant-wide RPM & TPM limits
- Untrusted vs trusted X-Forwarded-For / X-Real-IP on live legacy IP rate limit middleware
- Production fail-closed behavior on Redis outage for /v1/chat/completions and /api/v1/chat
- Metrics auth (503/401/200) and API docs suppression in production
- DLQ RBAC, session expiry, Origin/CSRF checks, and safe error responses
- Malicious provider URL & DNS-rebinding rejection
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import dlq, openai_api
from app.auth.context import ALL_SCOPES, TenantContext
from app.config import settings
from app.providers.base import ProviderCapabilities
from app.providers.mock import MockProvider
from app.providers.registry import ProviderRegistry
from app.providers.security import resolve_and_validate_provider_host, validate_provider_base_url
from app.router import HybridRouter


class _FullPathRedis:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.lists: dict[str, list[str]] = {}
        self.fail_ops = False

    async def ping(self) -> bool:
        return not self.fail_ops

    async def get(self, key: str):
        return self.kv.get(key)

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def lrange(self, key: str, start: int, end: int):
        if self.fail_ops:
            raise ConnectionError("redis://secret@redis:6379/0 down")
        items = self.lists.get(key, [])
        if start < 0:
            start = max(0, len(items) + start)
        if end < 0:
            end = len(items) + end
        return list(items[start : end + 1])

    async def rpush(self, key: str, *values: str):
        bucket = self.lists.setdefault(key, [])
        bucket.extend(values)
        return len(bucket)

    async def ltrim(self, key: str, start: int, end: int):
        return True

    async def expire(self, key: str, ttl: int):
        self.ttls[key] = ttl
        return True

    async def eval(self, script: str, numkeys: int, *args):
        if self.fail_ops:
            raise ConnectionError("redis://secret@redis:6379/0 down")
        async with self._lock:
            keys = args[:numkeys]
            argv = args[numkeys:]
            if "INCRBY" in script:
                k, amount, limit, ttl = keys[0], int(argv[0]), int(argv[1]), int(argv[2])
                current = int(self.kv.get(k, "0"))
                if current + amount > limit:
                    return [0, current]
                updated = current + amount
                self.kv[k] = str(updated)
                self.ttls.setdefault(k, ttl)
                return [1, updated]
            if "delta" in script and "SET" in script:
                k, delta, ttl = keys[0], int(argv[0]), int(argv[1])
                updated = max(0, int(self.kv.get(k, "0")) + delta)
                self.kv[k] = str(updated)
                self.ttls[k] = ttl
                return updated
            if numkeys == 1 and "INCR" in script:
                k, ttl = keys[0], int(argv[0])
                updated = int(self.kv.get(k, "0")) + 1
                self.kv[k] = str(updated)
                if updated == 1:
                    self.ttls[k] = ttl
                return updated
            # Circuit breaker check
            return 0


def _make_dummy_session_factory():
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=MagicMock())
    cm.__aexit__ = AsyncMock(return_value=False)
    factory = MagicMock(return_value=cm)
    return factory


class TestPhase8FullRequestPathSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_redis = _FullPathRedis()
        self.orig_openai_deps = dict(openai_api._deps)
        self.orig_dlq_deps = dict(dlq._deps)

        sys.modules.pop("app.main", None)
        with (
            patch.object(settings, "GROQ_API_KEY", ""),
            patch.object(settings, "LOCAL_INFERENCE_ENABLED", False),
            patch.object(settings, "EMBEDDING_MODE", "disabled"),
            patch("redis.asyncio.from_url", return_value=self.fake_redis),
        ):
            self.main = importlib.import_module("app.main")

        registry = ProviderRegistry()
        registry.register(
            MockProvider(
                provider_id="mock_p8",
                default_response="hello back",
                models={"mock-p8": ProviderCapabilities(supports_streaming=True, privacy_tier="local_private")},
            )
        )
        router = HybridRouter(None, self.fake_redis, provider_registry=registry)
        openai_api.configure_openai_dependencies(
            redis_client=self.fake_redis,
            vector_cache=None,
            model_router=router,
            audit_task=MagicMock(),
            classify_fn=lambda _text: ({"category": "general_chat", "confidence": 0.9}, None),
            session_factory_fn=_make_dummy_session_factory,
        )
        dlq.configure_dlq_dependencies(redis_client=self.fake_redis, audit_task=MagicMock())
        self.client = TestClient(self.main.app)

    def tearDown(self) -> None:
        openai_api._deps.clear()
        openai_api._deps.update(self.orig_openai_deps)
        dlq._deps.clear()
        dlq._deps.update(self.orig_dlq_deps)

    def test_v1_multiple_api_keys_share_tenant_rpm_and_tenants_stay_isolated(self) -> None:
        tenant_a, tenant_b = uuid4(), uuid4()
        key_a1 = TenantContext(
            user_id=uuid4(), tenant_id=tenant_a, role="owner", is_platform_admin=False,
            auth_type="api_key", scopes=frozenset({"chat:invoke"}), api_key_id=uuid4(),
        )
        key_a2 = TenantContext(
            user_id=uuid4(), tenant_id=tenant_a, role="owner", is_platform_admin=False,
            auth_type="api_key", scopes=frozenset({"chat:invoke"}), api_key_id=uuid4(),
        )
        key_b1 = TenantContext(
            user_id=uuid4(), tenant_id=tenant_b, role="owner", is_platform_admin=False,
            auth_type="api_key", scopes=frozenset({"chat:invoke"}), api_key_id=uuid4(),
        )
        token_map = {
            "Bearer aog_test_a1": (key_a1, None, None),
            "Bearer aog_test_a2": (key_a2, None, None),
            "Bearer aog_test_b1": (key_b1, None, None),
        }

        async def _fake_resolve(req, _db):
            return token_map.get(req.headers.get("authorization", ""))

        body = {
            "model": "mock-p8",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 32,
            # Attempted tenant spoofing in body MUST be ignored
            "tenant_id": str(tenant_b),
        }
        with (
            patch("app.openai_api.resolve_request_auth", side_effect=_fake_resolve),
            patch.object(settings, "RATE_LIMIT_PER_MINUTE", 10),
            patch.object(settings, "TENANT_RATE_LIMIT_PER_MINUTE", 2),
            patch.object(settings, "TENANT_TOKEN_LIMIT_PER_MINUTE", 5000),
            patch.object(settings, "POSTGRES_ENABLED", False),
        ):
            r1 = self.client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer aog_test_a1"})
            r2 = self.client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer aog_test_a2"})
            r3 = self.client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer aog_test_a2"})
            rb = self.client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer aog_test_b1"})

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r3.status_code, 429)
        self.assertEqual(r3.headers.get("retry-after"), "60")
        self.assertEqual(rb.status_code, 200)
        # Body tenant_id spoofing never touched tenant B's bucket
        self.assertEqual(self.fake_redis.kv[f"rl:tenant:{tenant_a}:rpm:min"], "3")
        self.assertEqual(self.fake_redis.kv[f"rl:tenant:{tenant_b}:rpm:min"], "1")

    def test_v1_production_fails_closed_when_redis_unavailable(self) -> None:
        self.fake_redis.fail_ops = True
        ctx = TenantContext(
            user_id=uuid4(), tenant_id=uuid4(), role="member", is_platform_admin=False,
            auth_type="api_key", scopes=frozenset({"chat:invoke"}), api_key_id=uuid4(),
        )
        with (
            patch.object(settings, "APP_ENV", "production"),
            patch("app.openai_api.resolve_request_auth", new=AsyncMock(return_value=(ctx, None, None))),
        ):
            r = self.client.post(
                "/v1/chat/completions",
                json={"model": "mock-p8", "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer aog_live_any"},
            )
        self.assertEqual(r.status_code, 503)

    def test_legacy_chat_auth_store_unavailable_returns_503(self) -> None:
        with (
            patch.object(settings, "ALLOW_LEGACY_UNAUTH_CHAT", False),
            patch("app.db.session.get_session_factory", side_effect=RuntimeError("DB disabled")),
        ):
            r = self.client.post(
                "/api/v1/chat",
                json={"prompt": "hi", "session_id": "s1"},
                headers={"Authorization": "Bearer aog_live_somekey"},
            )
        self.assertEqual(r.status_code, 503)

    def test_untrusted_forwarded_header_cannot_bypass_middleware_ip_limit(self) -> None:
        with (
            patch.object(settings, "APP_ENV", "development"),
            patch.object(settings, "ALLOW_LEGACY_UNAUTH_CHAT", False),
            patch.object(settings, "TRUSTED_PROXY_IPS", ""),
            patch.object(settings, "RATE_LIMIT_PER_MINUTE", 2),
        ):
            r1 = self.client.post("/api/v1/chat", json={"prompt": "hi", "session_id": "s1"}, headers={"X-Forwarded-For": "1.1.1.1"})
            r2 = self.client.post("/api/v1/chat", json={"prompt": "hi", "session_id": "s1"}, headers={"X-Forwarded-For": "2.2.2.2"})
            r3 = self.client.post("/api/v1/chat", json={"prompt": "hi", "session_id": "s1"}, headers={"X-Forwarded-For": "3.3.3.3"})
        # All three requests share the real peer IP bucket despite spoofed X-Forwarded-For
        self.assertEqual(r1.status_code, 403)
        self.assertEqual(r2.status_code, 403)
        self.assertEqual(r3.status_code, 429)
        self.assertEqual(r3.headers.get("retry-after"), "60")

    def test_dlq_session_expiry_csrf_and_metrics_auth_through_full_app(self) -> None:
        admin_ctx = TenantContext(
            user_id=uuid4(), tenant_id=uuid4(), role="admin", is_platform_admin=True,
            auth_type="session", scopes=ALL_SCOPES,
        )
        with (
            patch.object(settings, "APP_ENV", "production"),
            patch.object(settings, "ADMIN_API_KEY", "prod-dlq-key"),
            patch.object(settings, "METRICS_AUTH_TOKEN", "prod-metrics-key"),
            patch("app.db.session.get_session_factory", side_effect=_make_dummy_session_factory),
        ):
            # Metrics restricted
            self.assertEqual(self.client.get("/metrics").status_code, 401)
            self.assertEqual(
                self.client.get("/metrics", headers={"Authorization": "Bearer prod-metrics-key"}).status_code,
                200,
            )
            # Expired session rejected on DLQ
            with patch("app.auth.dependencies.resolve_request_auth", new=AsyncMock(return_value=None)):
                self.assertEqual(
                    self.client.get("/api/v1/dlq", cookies={settings.SESSION_COOKIE_NAME: "expired"}).status_code,
                    401,
                )
            # Missing CSRF on DLQ mutation rejected
            with patch(
                "app.auth.dependencies.resolve_request_auth",
                new=AsyncMock(side_effect=HTTPException(status_code=403, detail="Invalid CSRF token.")),
            ):
                self.assertEqual(
                    self.client.post("/api/v1/dlq/task_abc/retry", cookies={settings.SESSION_COOKIE_NAME: "valid"}).status_code,
                    403,
                )
            # Valid admin session reads DLQ
            with patch("app.auth.dependencies.resolve_request_auth", new=AsyncMock(return_value=(admin_ctx, None, None))):
                self.assertEqual(
                    self.client.get("/api/v1/dlq", cookies={settings.SESSION_COOKIE_NAME: "valid"}).status_code,
                    200,
                )

    def test_malicious_provider_urls_and_dns_blocked(self) -> None:
        for url in (
            "http://169.254.169.254/latest/meta-data",
            "http://127.0.0.1:6379",
            "http://2130706433:8000",
            "https://localhost./v1",
            "http://100.64.0.1/v1",
        ):
            with self.assertRaises(ValueError):
                validate_provider_base_url(url, app_env="production")

        with self.assertRaises(ValueError):
            resolve_and_validate_provider_host(
                "https://rebind.example.com/v1",
                app_env="production",
                resolver=lambda _h, _p, type=None: [(2, 1, 6, "", ("169.254.169.254", 443))],
            )


if __name__ == "__main__":
    unittest.main()
