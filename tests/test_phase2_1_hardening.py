"""Phase 2.1 security hardening & regression tests (unit/mocked, offline-safe).

Live PostgreSQL + Argon2id integration verification lives in
``tests/integration/test_phase2_live_pg.py`` and runs in GitHub Actions CI.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


def _install_fake_sqlalchemy():
    """Minimal stub for app.db.models & sqlalchemy when SQLAlchemy is not installed locally."""

    class _DummyField:
        def __eq__(self, _other): return self
        def __gt__(self, _other): return self
        def __and__(self, _other): return self
        def is_(self, _other): return self
        def asc(self): return self
        def desc(self): return self

    class _DummyMeta(type):
        def __getattr__(cls, _name):
            return _DummyField()

    class _DummyModel(metaclass=_DummyMeta):
        def __init__(self, **kw):
            self.id = kw.pop("id", uuid4())
            for k, v in kw.items():
                setattr(self, k, v)
            self.created_at = getattr(self, "created_at", datetime.now(timezone.utc))
            self.revoked_at = getattr(self, "revoked_at", None)
            self.used_at = getattr(self, "used_at", None)
            self.last_used_at = getattr(self, "last_used_at", None)
            self.last_seen_at = getattr(self, "last_seen_at", datetime.now(timezone.utc))

        def __getattr__(self, _name):
            return _DummyField()

    class _FakeStmt:
        def where(self, *_a, **_kw): return self
        def join(self, *_a, **_kw): return self
        def order_by(self, *_a, **_kw): return self
        def values(self, **_kw): return self
        def returning(self, *_a): return self
        def limit(self, *_a): return self
        def with_for_update(self): return self

    fake_sa = types.ModuleType("sqlalchemy")
    fake_sa.select = lambda *_a, **_kw: _FakeStmt()
    fake_sa.update = lambda *_a, **_kw: _FakeStmt()
    fake_sa.text = lambda s: s

    fake_models = types.ModuleType("app.db.models")
    for name in (
        "User",
        "Tenant",
        "TenantMembership",
        "InviteToken",
        "Session",
        "ApiKey",
        "UserPreference",
        "AuditEvent",
    ):
        setattr(fake_models, name, type(name, (_DummyModel,), {}))

    return {"sqlalchemy": fake_sa, "app.db.models": fake_models}, fake_models


class _SeqResult:
    def __init__(self, value=None):
        self._value = value

    def scalar_one_or_none(self):
        return self._value

    def first(self):
        return self._value

    def scalars(self):
        return self

    def all(self):
        return list(self._value) if isinstance(self._value, (list, tuple)) else []


class _FakeDb:
    def __init__(self, results):
        self._results = list(results)
        self.added = []
        self.commits = 0
        self.rollbacks = 0
        self.flushes = 0
        self.executed = []

    async def execute(self, stmt, params=None):
        self.executed.append((stmt, params))
        return _SeqResult(self._results.pop(0) if self._results else None)

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        self.flushes += 1

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


class TestCsrfRecoveryAndOriginChecks(unittest.TestCase):
    def test_frontend_auth_recovers_csrf_and_never_uses_web_storage(self):
        for rel in (
            "ai-orchestrator-console/src/lib/auth.ts",
            "ai-orchestrator-console/src/components/auth/AuthContext.tsx",
            "ai-orchestrator-console/src/pages/LoginPage.tsx",
            "ai-orchestrator-console/src/pages/AccountPage.tsx",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            code_lines = [
                line for line in src.splitlines()
                if not line.strip().startswith("//")
            ]
            code_only = "\n".join(code_lines)
            self.assertNotIn("localStorage.", code_only, f"{rel} must not use localStorage")
            self.assertNotIn("sessionStorage.", code_only, f"{rel} must not use sessionStorage")
            self.assertNotIn("localStorage[", code_only, f"{rel} must not use localStorage")
            self.assertNotIn("sessionStorage[", code_only, f"{rel} must not use sessionStorage")

        auth_ts = (ROOT / "ai-orchestrator-console/src/lib/auth.ts").read_text(encoding="utf-8")
        self.assertIn("setCsrfToken(user.csrf_token ?? null)", auth_ts)
        self.assertIn('if (resp.status === 401)', auth_ts)

    def test_multitab_csrf_returns_identical_token_and_rejects_inactive_session(self):
        from app.auth.context import ALL_SCOPES, TenantContext
        from app.auth.security import derive_session_csrf_token, sha256_hex
        from app.auth.service import AuthError, issue_session_csrf_token, resolve_session_context

        mods, _ = _install_fake_sqlalchemy()
        sess_id = uuid4()
        uid = uuid4()
        tid = uuid4()
        seed_hash = sha256_hex("session-csrf-seed")
        ctx = TenantContext(
            user_id=uid,
            tenant_id=tid,
            role="owner",
            is_platform_admin=False,
            auth_type="session",
            scopes=ALL_SCOPES,
            session_id=sess_id,
        )
        api_ctx = TenantContext(
            user_id=uid,
            tenant_id=tid,
            role="owner",
            is_platform_admin=False,
            auth_type="api_key",
            scopes=frozenset({"chat:invoke"}),
            api_key_id=uuid4(),
        )
        with patch.dict(sys.modules, mods):
            # Two browser tabs call GET /auth/me sequentially -> SAME valid token, zero DB mutation
            db_tab_a = _FakeDb([(sess_id, seed_hash)])
            db_tab_b = _FakeDb([(sess_id, seed_hash)])
            tok_a = asyncio.run(issue_session_csrf_token(db_tab_a, ctx=ctx))
            tok_b = asyncio.run(issue_session_csrf_token(db_tab_b, ctx=ctx))
            self.assertEqual(tok_a, tok_b)
            self.assertEqual(tok_a, derive_session_csrf_token(sess_id, seed_hash))
            self.assertNotEqual(tok_a, seed_hash)
            self.assertEqual(db_tab_a.commits, 0)
            self.assertEqual(db_tab_b.commits, 0)

            # Tab A's token remains accepted after Tab B reloads
            sess_row = SimpleNamespace(
                id=sess_id,
                csrf_token_hash=seed_hash,
                last_seen_at=datetime.now(timezone.utc),
            )
            user_row = SimpleNamespace(id=uid, is_platform_admin=False)
            tenant_row = SimpleNamespace(id=tid)
            mem_row = SimpleNamespace(role="owner")
            db_mut = _FakeDb([(sess_row, user_row, tenant_row, mem_row)])
            resolved = asyncio.run(
                resolve_session_context(
                    db_mut,
                    raw_session_token="raw-session-tok",
                    csrf_header=tok_a,
                    require_csrf=True,
                )
            )
            self.assertIsNotNone(resolved)

            # Another session's token is rejected (strictly session-bound)
            other_tok = derive_session_csrf_token(uuid4(), seed_hash)
            db_bad = _FakeDb([(sess_row, user_row, tenant_row, mem_row)])
            with self.assertRaises(AuthError) as err_other:
                asyncio.run(
                    resolve_session_context(
                        db_bad,
                        raw_session_token="raw-session-tok",
                        csrf_header=other_tok,
                        require_csrf=True,
                    )
                )
            self.assertEqual(err_other.exception.status_code, 403)

            # API key never receives a CSRF token
            db_api = _FakeDb([])
            self.assertIsNone(asyncio.run(issue_session_csrf_token(db_api, ctx=api_ctx)))

            # Expired/revoked session fails with 401
            db_dead = _FakeDb([None])
            with self.assertRaises(AuthError) as err:
                asyncio.run(issue_session_csrf_token(db_dead, ctx=ctx))
            self.assertEqual(err.exception.status_code, 401)

    def test_auth_me_returns_stable_csrf_and_no_store_headers(self):
        from app.auth.context import ALL_SCOPES, TenantContext
        from app.auth.dependencies import get_auth_bundle
        from app.auth.router import router as auth_router
        from app.db.session import get_db_session

        app = FastAPI()
        app.include_router(auth_router)

        user_id, tenant_id, sess_id = uuid4(), uuid4(), uuid4()
        ctx = TenantContext(
            user_id=user_id,
            tenant_id=tenant_id,
            role="owner",
            is_platform_admin=False,
            auth_type="session",
            scopes=ALL_SCOPES,
            session_id=sess_id,
        )
        user = SimpleNamespace(email="a@example.com", display_name="Alice")
        tenant = SimpleNamespace(id=tenant_id, name="Alice WS", slug="alice-1", tenant_type="personal")

        async def _fake_bundle():
            return ctx, user, tenant

        async def _fake_db():
            yield _FakeDb([])

        app.dependency_overrides[get_auth_bundle] = _fake_bundle
        app.dependency_overrides[get_db_session] = _fake_db

        with patch("app.auth.router.issue_session_csrf_token", new=AsyncMock(return_value="stable-csrf-tok")):
            client = TestClient(app)
            resp_a = client.get("/api/v1/auth/me")
            resp_b = client.get("/api/v1/auth/me")
            self.assertEqual(resp_a.status_code, 200)
            self.assertEqual(resp_b.status_code, 200)
            self.assertEqual(resp_a.json()["csrf_token"], "stable-csrf-tok")
            self.assertEqual(resp_b.json()["csrf_token"], "stable-csrf-tok")
            self.assertEqual(resp_a.headers.get("cache-control"), "no-store")
            self.assertNotIn("set-cookie", {k.lower() for k in resp_a.headers})

    def test_verify_request_origin_strict_and_no_host_bypass(self):
        from app.auth.dependencies import resolve_request_auth, verify_request_origin
        from app.config import settings

        def _req(headers: dict[str, str], method: str = "POST", cookies: dict[str, str] | None = None):
            hdrs = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
            if cookies:
                cookie_str = "; ".join(f"{k}={v}" for k, v in cookies.items())
                hdrs.append((b"cookie", cookie_str.encode()))
            scope = {
                "type": "http",
                "method": method,
                "path": "/api/v1/keys",
                "scheme": "https",
                "server": ("evil.example", 443),
                "headers": hdrs,
            }
            return Request(scope)

        with patch.object(settings, "CORS_ALLOWED_ORIGINS", "https://app.example.com,*"):
            # Allowed explicit CORS origin
            verify_request_origin(_req({"Origin": "https://app.example.com"}))
            # Allowed explicit Referer origin
            verify_request_origin(_req({"Referer": "https://app.example.com/account"}))
            # Spoofed Host header matching Origin MUST NOT bypass allowlist
            with self.assertRaises(HTTPException) as err_host:
                verify_request_origin(_req({"Origin": "https://evil.example", "Host": "evil.example"}))
            self.assertEqual(err_host.exception.status_code, 403)
            # Missing headers rejected by default (required=True)
            with self.assertRaises(HTTPException) as err_missing:
                verify_request_origin(_req({}))
            self.assertEqual(err_missing.exception.status_code, 403)
            # Null Origin rejected
            with self.assertRaises(HTTPException) as err_null:
                verify_request_origin(_req({"Origin": "null"}))
            self.assertEqual(err_null.exception.status_code, 403)
            # Mismatched Origin and Referer rejected
            with self.assertRaises(HTTPException) as err_ref:
                verify_request_origin(_req({"Referer": "https://attacker.example/phish"}))
            self.assertEqual(err_ref.exception.status_code, 403)

            # Cookie-authenticated mutation without Origin/Referer is rejected (required=True)
            with self.assertRaises(HTTPException) as err_cookie:
                asyncio.run(
                    resolve_request_auth(
                        _req({}, method="POST", cookies={settings.SESSION_COOKIE_NAME: "tok"}),
                        _FakeDb([]),
                    )
                )
            self.assertEqual(err_cookie.exception.status_code, 403)

            # Bearer API-key request succeeds WITHOUT browser Origin/Referer headers
            fake_ctx = SimpleNamespace(auth_type="api_key")
            with patch(
                "app.auth.dependencies.resolve_api_key_context",
                new=AsyncMock(return_value=(fake_ctx, None, None)),
            ):
                resolved = asyncio.run(
                    resolve_request_auth(
                        _req({"Authorization": "Bearer aog_test_12345678_" + "x" * 32}, method="POST"),
                        _FakeDb([]),
                    )
                )
                self.assertIsNotNone(resolved)

    def test_csrf_secret_required_in_staging_and_production(self):
        from pydantic import ValidationError
        from app.config import Settings

        with self.assertRaises(ValidationError):
            Settings(
                APP_ENV="production",
                ALLOW_LEGACY_UNAUTH_CHAT=False,
                CORS_ALLOWED_ORIGINS="https://app.example.com",
                SESSION_COOKIE_SECURE=True,
                DATABASE_URL="postgresql://u:p@db:5432/app",
                CSRF_SECRET_KEY="too-short",
            )
        ok = Settings(
            APP_ENV="production",
            ALLOW_LEGACY_UNAUTH_CHAT=False,
            CORS_ALLOWED_ORIGINS="https://app.example.com",
            SESSION_COOKIE_SECURE=True,
            DATABASE_URL="postgresql://u:p@db:5432/app",
            CSRF_SECRET_KEY="s" * 40,
        )
        self.assertEqual(ok.APP_ENV, "production")

    def test_observability_auth_boundary_and_production_fail_closed(self):
        from app.auth.context import ALL_SCOPES, Permission, TenantContext
        from app.config import settings
        from app.observability import router as obs_router

        app = FastAPI()
        app.include_router(obs_router)
        client = TestClient(app)

        # In production: unauthenticated -> 401
        with patch.object(settings, "APP_ENV", "production"), patch.object(
            settings, "ADMIN_API_KEY", "obs-secret-key"
        ):
            self.assertEqual(client.get("/api/v1/observability/metrics").status_code, 401)
            self.assertEqual(
                client.get("/api/v1/observability/metrics", headers={"X-API-Key": "wrong"}).status_code,
                401,
            )
            self.assertEqual(
                client.get("/api/v1/observability/metrics", headers={"X-API-Key": "obs-secret-key"}).status_code,
                200,
            )

        # Non-admin session -> 403; platform-admin session -> 200
        member_ctx = TenantContext(
            user_id=uuid4(),
            tenant_id=uuid4(),
            role="member",
            is_platform_admin=False,
            auth_type="session",
            scopes=ALL_SCOPES - {"admin:read", "admin:write"},
        )
        admin_ctx = TenantContext(
            user_id=uuid4(),
            tenant_id=uuid4(),
            role="owner",
            is_platform_admin=True,
            auth_type="session",
            scopes=ALL_SCOPES,
        )
        self.assertFalse(member_ctx.is_platform_admin)
        self.assertTrue(admin_ctx.is_platform_admin)

        class _FakeFactory:
            def __call__(self):
                return self
            async def __aenter__(self):
                return _FakeDb([])
            async def __aexit__(self, *_a):
                return False

        with (
            patch.object(settings, "OBSERVABILITY_REQUIRE_AUTH", True),
            patch("app.db.session.get_session_factory", return_value=_FakeFactory()),
            patch("app.auth.dependencies.resolve_request_auth", new=AsyncMock(return_value=(member_ctx, None, None))),
        ):
            r403 = client.get(
                "/api/v1/observability/metrics",
                cookies={settings.SESSION_COOKIE_NAME: "tok-member"},
            )
            self.assertEqual(r403.status_code, 403)

        with (
            patch.object(settings, "OBSERVABILITY_REQUIRE_AUTH", True),
            patch("app.db.session.get_session_factory", return_value=_FakeFactory()),
            patch("app.auth.dependencies.resolve_request_auth", new=AsyncMock(return_value=(admin_ctx, None, None))),
        ):
            r200 = client.get(
                "/api/v1/observability/metrics",
                cookies={settings.SESSION_COOKIE_NAME: "tok-admin"},
            )
            self.assertEqual(r200.status_code, 200)


class TestRbacApiKeyInviteAndRateLimitHardening(unittest.TestCase):
    def test_api_key_cannot_mint_broader_scopes(self):
        from app.auth.context import TenantContext
        from app.auth.service import AuthError, create_api_key

        mods, _ = _install_fake_sqlalchemy()
        narrow_key_ctx = TenantContext(
            user_id=uuid4(),
            tenant_id=uuid4(),
            role="owner",
            is_platform_admin=False,
            auth_type="api_key",
            scopes=frozenset({"keys:manage", "models:read"}),
            api_key_id=uuid4(),
        )
        with patch.dict(sys.modules, mods):
            db = _FakeDb([])
            with self.assertRaises(AuthError) as err:
                asyncio.run(
                    create_api_key(
                        db,
                        ctx=narrow_key_ctx,
                        label="escalated",
                        scopes=["keys:manage", "chat:invoke"],
                        expires_in_days=None,
                        rpm_override=None,
                    )
                )
            self.assertEqual(err.exception.status_code, 403)
            self.assertEqual(db.commits, 0)

            # Subset succeeds
            row, raw = asyncio.run(
                create_api_key(
                    db,
                    ctx=narrow_key_ctx,
                    label="subset",
                    scopes=["models:read"],
                    expires_in_days=30,
                    rpm_override=None,
                )
            )
            self.assertEqual(row.scopes, ["models:read"])
            self.assertTrue(raw.startswith("aog_"))
            self.assertEqual(db.commits, 1)

    def test_accept_invite_rejects_inactive_target_tenant(self):
        from app.auth.service import AuthError, accept_invite

        mods, models = _install_fake_sqlalchemy()
        target_tid = uuid4()
        invite = models.InviteToken(
            token_hash="a" * 64,
            email_hint=None,
            tenant_id=target_tid,
            role="member",
            grant_platform_admin=False,
        )
        with (
            patch.dict(sys.modules, mods),
            patch("app.auth.service.hash_password", return_value="$argon2id$stub"),
        ):
            # 1) UPDATE returns invite, 2) existing user check -> None, 3) target tenant -> None (suspended/deleted)
            db = _FakeDb([invite, None, None])
            with self.assertRaises(AuthError) as err:
                asyncio.run(
                    accept_invite(
                        db,
                        token="x" * 32,
                        email="new@example.com",
                        display_name="New User",
                        password="very-strong-password-123",
                    )
                )
            self.assertEqual(err.exception.status_code, 400)
            self.assertEqual(db.rollbacks, 1)
            self.assertEqual(db.commits, 0)

    def test_suspended_creator_disables_api_key(self):
        from app.auth.security import generate_api_key
        from app.auth.service import resolve_api_key_context

        mods, models = _install_fake_sqlalchemy()
        raw, prefix, key_hash = generate_api_key("test")
        tid, creator_id = uuid4(), uuid4()
        key_row = models.ApiKey(
            tenant_id=tid,
            created_by_user_id=creator_id,
            key_prefix=prefix,
            key_hash=key_hash,
            scopes=["chat:invoke"],
            expires_at=None,
            revoked_at=None,
            last_used_at=None,
        )
        tenant = models.Tenant(id=tid, status="active")
        with patch.dict(sys.modules, mods):
            # 1) ApiKey + Tenant found, 2) Active creator membership NOT found -> denied (None)
            db = _FakeDb([(key_row, tenant), None])
            res = asyncio.run(resolve_api_key_context(db, raw_api_key=raw))
            self.assertIsNone(res)
            self.assertEqual(db.commits, 0)

    def test_login_rate_limit_fails_closed_in_prod_on_redis_outage(self):
        from app.auth.dependencies import enforce_login_rate_limit
        from app.config import settings

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/auth/login",
            "scheme": "https",
            "client": ("203.0.113.10", 12345),
            "headers": [],
        }
        req = Request(scope)
        broken_redis = MagicMock()
        broken_redis.eval = AsyncMock(side_effect=ConnectionError("Redis down"))

        with patch.object(settings, "APP_ENV", "production"), patch.object(
            settings, "AUTH_RATE_LIMIT_FAIL_CLOSED", True
        ):
            with self.assertRaises(HTTPException) as err_down:
                asyncio.run(enforce_login_rate_limit(req, broken_redis))
            self.assertEqual(err_down.exception.status_code, 503)

            with self.assertRaises(HTTPException) as err_none:
                asyncio.run(enforce_login_rate_limit(req, None))
            self.assertEqual(err_none.exception.status_code, 503)

        # In dev/test default, fails open so offline local testing works
        with patch.object(settings, "APP_ENV", "test"), patch.object(
            settings, "AUTH_RATE_LIMIT_FAIL_CLOSED", False
        ):
            asyncio.run(enforce_login_rate_limit(req, broken_redis))


class TestDlqProductionHardeningAndTenantProvenance(unittest.TestCase):
    def test_dlq_fails_closed_in_production_when_admin_key_unset(self):
        from app.config import settings
        from app.dlq import verify_admin_access

        with patch.object(settings, "APP_ENV", "production"), patch.object(
            settings, "ADMIN_API_KEY", ""
        ):
            with self.assertRaises(HTTPException) as err:
                verify_admin_access(x_api_key=None)
            self.assertEqual(err.exception.status_code, 503)

    def test_dlq_preserves_tenant_provenance_and_never_leaks_pii_payload(self):
        from app.dlq import build_dlq_record, sanitize_dlq_record

        tid, uid = str(uuid4()), str(uuid4())
        clean_rec = build_dlq_record(
            category="general_chat",
            reasons=["LOW_LOGIT_CONFIDENCE"],
            confidence=0.4,
            prompt="hello",
            prompt_embedding=[0.1] * 4,
            response="hi",
            allow_cache=True,
            tenant_id=tid,
            user_id=uid,
        )
        self.assertEqual(clean_rec["tenant_id"], tid)
        self.assertEqual(clean_rec["retry_payload"]["user_id"], uid)
        sanitized = sanitize_dlq_record(clean_rec)
        self.assertEqual(sanitized["tenant_id"], tid)
        self.assertNotIn("retry_payload", sanitized)

        pii_rec = build_dlq_record(
            category="general_chat",
            reasons=["LOW_LOGIT_CONFIDENCE"],
            confidence=0.4,
            prompt="my ssn is [REDACTED_SSN]",
            prompt_embedding=[0.1] * 4,
            response="redacted",
            pii_detected=True,
            allow_cache=False,
            tenant_id=tid,
            user_id=uid,
        )
        self.assertEqual(pii_rec["tenant_id"], tid)
        self.assertNotIn("retry_payload", pii_rec)
        self.assertFalse(pii_rec["retryable"])


class TestBootstrapCli(unittest.TestCase):
    def test_cli_has_no_password_flag_and_enforces_single_bootstrap(self):
        from app.cli import BOOTSTRAP_ADVISORY_LOCK_ID, BootstrapError, _build_parser, bootstrap_first_admin

        parser = _build_parser()
        # Ensure --password CLI arg does NOT exist (prevents shell history / ps leaks)
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["bootstrap-admin", "--email", "a@b.com", "--display-name", "A", "--password", "secret123456"]
            )

        mods, _ = _install_fake_sqlalchemy()
        with (
            patch.dict(sys.modules, mods),
            patch("app.cli.hash_password", return_value="$argon2id$stub"),
        ):
            # 1) Advisory lock result, 2) existing admin None, 3) existing email None
            db_ok = _FakeDb([None, None, None])
            res = asyncio.run(
                bootstrap_first_admin(
                    db_ok,
                    email="Admin@Example.com",
                    display_name="Platform Admin",
                    password="strong-initial-password",
                )
            )
            self.assertEqual(res["email"], "admin@example.com")
            self.assertEqual(db_ok.commits, 1)
            # First executed statement MUST acquire the PostgreSQL advisory lock
            self.assertIn("pg_advisory_xact_lock", str(db_ok.executed[0][0]))
            self.assertEqual(db_ok.executed[0][1]["lock_id"], BOOTSTRAP_ADVISORY_LOCK_ID)

            # Subsequent attempt refuses when an admin already exists
            db_dup = _FakeDb([None, uuid4()])
            with self.assertRaises(BootstrapError):
                asyncio.run(
                    bootstrap_first_admin(
                        db_dup,
                        email="other@example.com",
                        display_name="Other",
                        password="strong-initial-password",
                    )
                )
            self.assertEqual(db_dup.rollbacks, 1)
            self.assertEqual(db_dup.commits, 0)


if __name__ == "__main__":
    unittest.main()
