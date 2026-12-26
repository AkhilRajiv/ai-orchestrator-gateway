"""Phase 7 security regression tests: tenant RPM/TPM, DLQ RBAC+CSRF, metrics, DNS egress & proxy trust.

Strictly offline: zero external AI calls, zero DNS/network calls, zero paid services.
"""

from __future__ import annotations

import asyncio
import importlib
import socket
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from app import dlq, openai_api
from app.auth.context import ALL_SCOPES, Permission, TenantContext
from app.auth.dependencies import (
    check_atomic_rate_limit,
    get_trusted_client_ip,
    reconcile_atomic_token_budget,
    reserve_atomic_token_budget,
)
from app.config import Settings, settings
from app.providers.base import ProviderCapabilities, ProviderError, ProviderErrorCode, InferenceRequest, ChatMessage
from app.providers.openai_compat import OpenAICompatibleAdapter
from app.providers.security import resolve_and_validate_provider_host


class _AtomicLuaFakeRedis:
    """Thread/async-safe simulation of the Redis Lua RPM & TPM scripts."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.lists: dict[str, list[str]] = {}
        self.fail_ops = False

    async def ping(self) -> bool:
        return True

    async def get(self, key: str):
        return self.kv.get(key)

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def lrange(self, key: str, start: int, end: int):
        if self.fail_ops:
            raise ConnectionError("redis://user:supersecret@redis:6379/0 refused")
        items = self.lists.get(key, [])
        if start < 0:
            start = max(0, len(items) + start)
        if end < 0:
            end = len(items) + end
        return list(items[start : end + 1])

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None):
        if self.fail_ops:
            raise ConnectionError("redis://user:supersecret@redis:6379/0 refused")
        if nx and key in self.kv:
            return False
        self.kv[key] = str(value)
        if ex is not None:
            self.ttls[key] = ex
        return True

    async def delete(self, *keys: str):
        for k in keys:
            self.kv.pop(k, None)

    async def eval(self, script: str, numkeys: int, *args):
        if self.fail_ops:
            raise ConnectionError("redis://user:supersecret@redis:6379/0 refused")
        async with self._lock:
            keys = args[:numkeys]
            argv = args[numkeys:]
            if "INCRBY" in script:
                k = keys[0]
                amount = int(argv[0])
                limit = int(argv[1])
                ttl = int(argv[2])
                current = int(self.kv.get(k, "0"))
                if current + amount > limit:
                    return [0, current]
                updated = current + amount
                self.kv[k] = str(updated)
                if k not in self.ttls:
                    self.ttls[k] = ttl
                return [1, updated]
            if "delta" in script and "SET" in script:
                k = keys[0]
                delta = int(argv[0])
                ttl = int(argv[1])
                updated = max(0, int(self.kv.get(k, "0")) + delta)
                self.kv[k] = str(updated)
                self.ttls[k] = ttl
                return updated
            if numkeys == 1 and "INCR" in script:
                k = keys[0]
                ttl = int(argv[0])
                updated = int(self.kv.get(k, "0")) + 1
                self.kv[k] = str(updated)
                if updated == 1:
                    self.ttls[k] = ttl
                return updated
            raise AssertionError("Unexpected Lua script")


def _make_request(peer_ip: str, headers: dict[str, str] | None = None) -> Request:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/test",
        "headers": raw_headers,
        "client": (peer_ip, 50000),
        "scheme": "https",
    }
    return Request(scope)


class TestPhase7RateLimitingAndAtomicity(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_tpm_reservation_never_oversubscribes_and_reconciles(self) -> None:
        r = _AtomicLuaFakeRedis()
        results = await asyncio.gather(
            *(reserve_atomic_token_budget(r, "rl:tenant:t1:tpm:min", 300, 1000, 60) for _ in range(10))
        )
        allowed = [ok for ok, _ in results if ok]
        denied = [ok for ok, _ in results if not ok]
        self.assertEqual(len(allowed), 3)
        self.assertEqual(len(denied), 7)
        self.assertEqual(int(r.kv["rl:tenant:t1:tpm:min"]), 900)
        self.assertEqual(r.ttls["rl:tenant:t1:tpm:min"], 60)

        # Reconcile downward and clamp at 0
        after = await reconcile_atomic_token_budget(r, "rl:tenant:t1:tpm:min", -500, 60)
        self.assertEqual(after, 400)
        clamped = await reconcile_atomic_token_budget(r, "rl:tenant:t1:tpm:min", -9999, 60)
        self.assertEqual(clamped, 0)

    async def test_tenant_rpm_shared_across_multiple_api_keys_and_isolated_by_tenant(self) -> None:
        r = _AtomicLuaFakeRedis()
        tenant_a = uuid4()
        tenant_b = uuid4()
        ctx_a_key1 = TenantContext(
            user_id=uuid4(), tenant_id=tenant_a, role="owner", is_platform_admin=False,
            auth_type="api_key", scopes=frozenset({"chat:invoke"}), api_key_id=uuid4(),
        )
        ctx_a_key2 = TenantContext(
            user_id=uuid4(), tenant_id=tenant_a, role="owner", is_platform_admin=False,
            auth_type="api_key", scopes=frozenset({"chat:invoke"}), api_key_id=uuid4(),
        )
        ctx_b_key1 = TenantContext(
            user_id=uuid4(), tenant_id=tenant_b, role="owner", is_platform_admin=False,
            auth_type="api_key", scopes=frozenset({"chat:invoke"}), api_key_id=uuid4(),
        )

        orig_redis = openai_api._deps["redis_client"]
        openai_api._deps["redis_client"] = r
        try:
            with (
                patch.object(settings, "RATE_LIMIT_PER_MINUTE", 10),
                patch.object(settings, "TENANT_RATE_LIMIT_PER_MINUTE", 2),
                patch.object(settings, "TENANT_TOKEN_LIMIT_PER_MINUTE", 1000),
            ):
                self.assertIsNone(await openai_api._enforce_tenant_rate_limit(ctx_a_key1, "t1"))
                self.assertIsNone(await openai_api._enforce_tenant_rate_limit(ctx_a_key2, "t2"))
                # Third request from tenant A on a fresh key MUST be blocked with 429 + Retry-After
                blocked = await openai_api._enforce_tenant_rate_limit(ctx_a_key2, "t3")
                self.assertIsNotNone(blocked)
                self.assertEqual(blocked.status_code, 429)
                self.assertEqual(blocked.headers.get("retry-after"), "60")
                # Tenant B stays completely unaffected
                self.assertIsNone(await openai_api._enforce_tenant_rate_limit(ctx_b_key1, "t4"))
        finally:
            openai_api._deps["redis_client"] = orig_redis

    async def test_tenant_rate_limit_and_tpm_fail_closed_in_production(self) -> None:
        r = _AtomicLuaFakeRedis()
        r.fail_ops = True
        ctx = TenantContext(
            user_id=uuid4(), tenant_id=uuid4(), role="member", is_platform_admin=False,
            auth_type="api_key", scopes=frozenset({"chat:invoke"}), api_key_id=uuid4(),
        )
        orig_redis = openai_api._deps["redis_client"]
        openai_api._deps["redis_client"] = r
        try:
            with patch.object(settings, "APP_ENV", "production"):
                rpm_err = await openai_api._enforce_tenant_rate_limit(ctx, "t1")
                self.assertIsNotNone(rpm_err)
                self.assertEqual(rpm_err.status_code, 503)

                ok, tpm_err = await openai_api._reserve_tenant_tpm(ctx, 100, "t2")
                self.assertFalse(ok)
                self.assertIsNotNone(tpm_err)
                self.assertEqual(tpm_err.status_code, 503)
        finally:
            openai_api._deps["redis_client"] = orig_redis

    async def test_atomic_ip_rate_limit_sets_ttl_once(self) -> None:
        r = _AtomicLuaFakeRedis()
        ok1, c1 = await check_atomic_rate_limit(r, "rate_limit:1.2.3.4", 2, 60)
        ok2, c2 = await check_atomic_rate_limit(r, "rate_limit:1.2.3.4", 2, 60)
        ok3, c3 = await check_atomic_rate_limit(r, "rate_limit:1.2.3.4", 2, 60)
        self.assertEqual((ok1, c1, ok2, c2, ok3, c3), (True, 1, True, 2, False, 3))
        self.assertEqual(r.ttls["rate_limit:1.2.3.4"], 60)


class TestPhase7DlqAuthCsrfAndSanitization(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_redis = _AtomicLuaFakeRedis()
        self.orig_deps = dict(dlq._deps)
        dlq.configure_dlq_dependencies(redis_client=self.fake_redis, audit_task=MagicMock())
        app = FastAPI()
        app.include_router(dlq.router)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        dlq._deps.clear()
        dlq._deps.update(self.orig_deps)

    def test_dlq_production_blocks_unauth_non_admin_expired_csrf_and_readonly_key(self) -> None:
        tid = uuid4()
        uid = uuid4()
        member_ctx = TenantContext(
            user_id=uid, tenant_id=tid, role="owner", is_platform_admin=False,
            auth_type="session", scopes=ALL_SCOPES - {"admin:read", "admin:write"},
        )
        admin_session_ctx = TenantContext(
            user_id=uid, tenant_id=tid, role="admin", is_platform_admin=True,
            auth_type="session", scopes=ALL_SCOPES,
        )
        readonly_admin_key = TenantContext(
            user_id=uid, tenant_id=tid, role="admin", is_platform_admin=True,
            auth_type="api_key", scopes=frozenset({"admin:read"}), api_key_id=uuid4(),
        )
        dummy_factory = MagicMock()
        dummy_cm = MagicMock()
        dummy_cm.__aenter__ = AsyncMock(return_value=MagicMock())
        dummy_cm.__aexit__ = AsyncMock(return_value=False)
        dummy_factory.return_value = dummy_cm

        with (
            patch.object(settings, "APP_ENV", "production"),
            patch.object(settings, "ADMIN_API_KEY", "prod-admin-key-xyz"),
            patch("app.db.session.get_session_factory", return_value=dummy_factory),
        ):
            # 1. Unauthenticated / bad key -> 401
            self.assertEqual(self.client.get("/api/v1/dlq").status_code, 401)
            self.assertEqual(self.client.get("/api/v1/dlq", headers={"X-API-Key": "wrong"}).status_code, 401)

            # 2. Valid X-API-Key -> 200
            self.assertEqual(
                self.client.get("/api/v1/dlq", headers={"X-API-Key": "prod-admin-key-xyz"}).status_code,
                200,
            )

            # 3. Non-admin tenant owner session -> 403
            with patch("app.auth.dependencies.resolve_request_auth", new=AsyncMock(return_value=(member_ctx, None, None))):
                resp = self.client.get("/api/v1/dlq", cookies={settings.SESSION_COOKIE_NAME: "sess-tok"})
                self.assertEqual(resp.status_code, 403)

            # 4. Expired / revoked session -> 401
            with patch("app.auth.dependencies.resolve_request_auth", new=AsyncMock(return_value=None)):
                resp = self.client.get("/api/v1/dlq", cookies={settings.SESSION_COOKIE_NAME: "expired"})
                self.assertEqual(resp.status_code, 401)

            # 5. Platform-admin session mutation rejected when CSRF fails (403)
            with patch(
                "app.auth.dependencies.resolve_request_auth",
                new=AsyncMock(side_effect=HTTPException(status_code=403, detail="Invalid CSRF token.")),
            ):
                resp = self.client.post(
                    "/api/v1/dlq/task_123/retry",
                    cookies={settings.SESSION_COOKIE_NAME: "admin-sess"},
                )
                self.assertEqual(resp.status_code, 403)

            # 6. Platform-admin session GET succeeds
            with patch("app.auth.dependencies.resolve_request_auth", new=AsyncMock(return_value=(admin_session_ctx, None, None))):
                resp = self.client.get("/api/v1/dlq", cookies={settings.SESSION_COOKIE_NAME: "admin-sess"})
                self.assertEqual(resp.status_code, 200)

            # 7. Read-only admin API key: GET 200, POST/DELETE 403
            with patch("app.auth.dependencies.resolve_request_auth", new=AsyncMock(return_value=(readonly_admin_key, None, None))):
                self.assertEqual(
                    self.client.get("/api/v1/dlq", headers={"Authorization": "Bearer aog_live_readonly"}).status_code,
                    200,
                )
                self.assertEqual(
                    self.client.post("/api/v1/dlq/task_123/retry", headers={"Authorization": "Bearer aog_live_readonly"}).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.delete("/api/v1/dlq/task_123", headers={"Authorization": "Bearer aog_live_readonly"}).status_code,
                    403,
                )

    def test_dlq_errors_do_not_leak_redis_credentials(self) -> None:
        self.fake_redis.fail_ops = True
        with patch.object(settings, "ADMIN_API_KEY", "test-key"):
            resp = self.client.get("/api/v1/dlq", headers={"X-API-Key": "test-key"})
            self.assertEqual(resp.status_code, 503)
            self.assertNotIn("supersecret", resp.text)
            self.assertNotIn("redis://", resp.text)


class TestPhase7MetricsDocsAndProxyTrust(unittest.TestCase):
    def test_api_docs_disabled_in_staging_and_production_by_default(self) -> None:
        prod_s = Settings(
            APP_ENV="production",
            ALLOW_LEGACY_UNAUTH_CHAT=False,
            CORS_ALLOWED_ORIGINS="https://app.example.com",
            SESSION_COOKIE_SECURE=True,
            DATABASE_URL="postgresql://u:p@db:5432/app",
            CSRF_SECRET_KEY="x" * 40,
        )
        self.assertFalse(prod_s.api_docs_enabled())
        self.assertTrue(Settings(APP_ENV="development").api_docs_enabled())
        self.assertTrue(
            Settings(
                APP_ENV="production",
                ALLOW_LEGACY_UNAUTH_CHAT=False,
                CORS_ALLOWED_ORIGINS="https://app.example.com",
                SESSION_COOKIE_SECURE=True,
                DATABASE_URL="postgresql://u:p@db:5432/app",
                CSRF_SECRET_KEY="x" * 40,
                ENABLE_API_DOCS=True,
            ).api_docs_enabled()
        )

    def test_metrics_and_legacy_rate_limiter_fail_closed_in_production(self) -> None:
        fake_redis = _AtomicLuaFakeRedis()
        sys.modules.pop("app.main", None)
        with (
            patch.object(settings, "GROQ_API_KEY", ""),
            patch.object(settings, "LOCAL_INFERENCE_ENABLED", False),
            patch.object(settings, "EMBEDDING_MODE", "disabled"),
            patch("redis.asyncio.from_url", return_value=fake_redis),
        ):
            mod = importlib.import_module("app.main")
            client = TestClient(mod.app)

            # Production without METRICS_AUTH_TOKEN -> 503 fail closed
            with (
                patch.object(settings, "APP_ENV", "production"),
                patch.object(settings, "METRICS_AUTH_TOKEN", ""),
                patch.object(settings, "METRICS_ALLOW_UNAUTH_INTERNAL", False),
            ):
                resp = client.get("/metrics")
                self.assertEqual(resp.status_code, 503)
                self.assertEqual(resp.headers.get("cache-control"), "no-store")

            # Production with token -> 401 missing/wrong, 200 valid
            with (
                patch.object(settings, "APP_ENV", "production"),
                patch.object(settings, "METRICS_AUTH_TOKEN", "prod-metrics-secret"),
            ):
                r_unauth = client.get("/metrics")
                self.assertEqual(r_unauth.status_code, 401)
                self.assertEqual(r_unauth.headers.get("www-authenticate"), "Bearer")
                r_ok = client.get("/metrics", headers={"Authorization": "Bearer prod-metrics-secret"})
                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual(r_ok.headers.get("x-content-type-options"), "nosniff")

            # Legacy IP rate limiter fails closed (503) in production when Redis is down
            fake_redis.fail_ops = True
            with (
                patch.object(settings, "APP_ENV", "production"),
                patch.object(settings, "ALLOW_LEGACY_UNAUTH_CHAT", False),
            ):
                resp = client.post("/api/v1/chat", json={"prompt": "hi", "session_id": "s1"})
                self.assertEqual(resp.status_code, 503)

    def test_forwarded_header_trust_boundary(self) -> None:
        # Empty allowlist: ignore spoofed X-Forwarded-For / X-Real-IP
        req_spoof = _make_request(
            "203.0.113.5",
            {"X-Forwarded-For": "1.1.1.1", "X-Real-IP": "8.8.8.8"},
        )
        with patch.object(settings, "TRUSTED_PROXY_IPS", ""):
            self.assertEqual(get_trusted_client_ip(req_spoof), "203.0.113.5")

        # Untrusted peer: still ignore spoofed headers
        with patch.object(settings, "TRUSTED_PROXY_IPS", "172.29.0.0/24"):
            self.assertEqual(get_trusted_client_ip(req_spoof), "203.0.113.5")

            # Trusted proxy: walk right-to-left skipping trusted hops, ignore attacker left hop
            req_proxy = _make_request(
                "172.29.0.2",
                {"X-Forwarded-For": "1.1.1.1, 198.51.100.42, 172.29.0.10"},
            )
            self.assertEqual(get_trusted_client_ip(req_proxy), "198.51.100.42")

            # Malformed hop stops traversal safely (falls back to peer)
            req_bad = _make_request(
                "172.29.0.2",
                {"X-Forwarded-For": "198.51.100.42, not-an-ip"},
            )
            self.assertEqual(get_trusted_client_ip(req_bad), "172.29.0.2")


class TestPhase7DnsRebindingAndEgressSecurity(unittest.IsolatedAsyncioTestCase):
    def test_dns_resolver_blocks_private_loopback_metadata_cgnat_and_ipv4_mapped(self) -> None:
        for bad_ip in (
            "127.0.0.1",
            "10.0.0.5",
            "172.16.0.10",
            "192.168.1.50",
            "169.254.169.254",
            "100.64.0.1",
            "::ffff:127.0.0.1",
        ):
            def _fake_resolve(_h, _p, type=None, _ip=bad_ip):
                fam = socket.AF_INET6 if ":" in _ip else socket.AF_INET
                return [(fam, socket.SOCK_STREAM, 6, "", (_ip, 443))]

            with self.assertRaises(ValueError) as ctx:
                resolve_and_validate_provider_host(
                    "https://evil-rebind.example.com/v1",
                    app_env="production",
                    resolver=_fake_resolve,
                )
            self.assertNotIn(bad_ip, str(ctx.exception))

        # Explicitly approved private worker IP:port succeeds
        def _worker_resolve(_h, _p, type=None):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.50", 8080))]

        ips = resolve_and_validate_provider_host(
            "http://local-worker:8080/v1",
            app_env="production",
            allow_http_local=True,
            allowed_private_hosts=("local-worker:8080",),
            resolver=_worker_resolve,
        )
        self.assertEqual(ips, ["192.168.1.50"])

    async def test_adapter_blocks_dns_rebind_without_fallback_or_breaker_trip(self) -> None:
        adapter = OpenAICompatibleAdapter(
            provider_id="rebind_test",
            base_url="https://api.example.com/v1",
            api_key="gsk_" + "FAKETESTKEY0000000000",
            models={"m1": ProviderCapabilities()},
            app_env="production",
            enforce_dns_egress_check=True,
        )
        try:
            with patch(
                "app.providers.openai_compat.resolve_and_validate_provider_host",
                side_effect=ValueError("Provider hostname resolved to a prohibited internal IP address."),
            ):
                with self.assertRaises(ProviderError) as ctx:
                    await adapter.generate(
                        InferenceRequest(
                            messages=(ChatMessage(role="user", content="hi"),),
                            model="m1",
                        )
                    )
                self.assertEqual(ctx.exception.code, ProviderErrorCode.INVALID_REQUEST)
                self.assertFalse(ctx.exception.fallback_eligible)
                self.assertFalse(ctx.exception.trips_circuit_breaker)
        finally:
            await adapter.close()


if __name__ == "__main__":
    unittest.main()
