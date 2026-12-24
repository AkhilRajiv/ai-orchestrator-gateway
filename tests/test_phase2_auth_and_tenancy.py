import ast
import asyncio
import importlib
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent

try:
    import argon2  # noqa: F401

    _HAS_ARGON2 = True
except ImportError:
    _HAS_ARGON2 = False


class TestPhase2SecurityAndCrypto(unittest.TestCase):
    def test_api_key_format_hash_and_prefix(self):
        from app.auth.security import generate_api_key, parse_api_key, sha256_hex

        raw, prefix, key_hash = generate_api_key("live")
        self.assertTrue(raw.startswith("aog_live_"))
        self.assertEqual(len(key_hash), 64)
        self.assertEqual(key_hash, sha256_hex(raw))
        self.assertNotEqual(raw, key_hash)

        parsed = parse_api_key(raw)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed[0], prefix)
        self.assertEqual(parsed[1], key_hash)

        self.assertIsNone(parse_api_key("not-a-key"))
        self.assertIsNone(parse_api_key("aog_live_short_secret"))

    def test_opaque_tokens_are_unique_and_hashed(self):
        from app.auth.security import constant_time_equals, generate_opaque_token, sha256_hex

        t1, h1 = generate_opaque_token()
        t2, h2 = generate_opaque_token()
        self.assertNotEqual(t1, t2)
        self.assertNotEqual(h1, h2)
        self.assertEqual(len(h1), 64)
        self.assertTrue(constant_time_equals(h1, sha256_hex(t1)))
        self.assertFalse(constant_time_equals(h1, h2))

    def test_cookie_flags_secure_in_staging_and_production(self):
        from app.auth.security import cookie_security_flags
        from app.config import settings

        with patch.object(settings, "APP_ENV", "production"), patch.object(settings, "SESSION_COOKIE_SECURE", False):
            flags = cookie_security_flags()
            self.assertTrue(flags["httponly"])
            self.assertTrue(flags["secure"])
            self.assertEqual(flags["samesite"], "lax")

    def test_settings_fail_closed_for_cookie_secure_and_database_url(self):
        from app.config import Settings

        with self.assertRaises(ValidationError):
            Settings(
                APP_ENV="production",
                ALLOW_LEGACY_UNAUTH_CHAT=False,
                CORS_ALLOWED_ORIGINS="https://app.example.com",
                SESSION_COOKIE_SECURE=False,
                DATABASE_URL="postgresql://u:p@db:5432/app",
            )
        with self.assertRaises(ValidationError):
            Settings(
                APP_ENV="staging",
                ALLOW_LEGACY_UNAUTH_CHAT=False,
                CORS_ALLOWED_ORIGINS="https://staging.example.com",
                SESSION_COOKIE_SECURE=True,
                DATABASE_URL="",
            )

    @unittest.skipUnless(_HAS_ARGON2, "argon2-cffi installed in CI / requirements-core.txt")
    def test_argon2id_password_hash_and_verify(self):
        from app.auth.security import hash_password, verify_password

        pw = "correct horse battery staple"
        hashed = hash_password(pw)
        self.assertTrue(hashed.startswith("$argon2id$"))
        self.assertTrue(verify_password(pw, hashed))
        self.assertFalse(verify_password("wrong password!", hashed))
        with self.assertRaises(ValueError):
            hash_password("short")


class TestPhase2RbacAndCrossStoreIsolation(unittest.TestCase):
    def _ctx(self, role="member", auth_type="session", scopes=None, is_admin=False):
        from app.auth.context import ALL_SCOPES, TenantContext

        return TenantContext(
            user_id=uuid4(),
            tenant_id=uuid4(),
            role=role,
            is_platform_admin=is_admin,
            auth_type=auth_type,
            scopes=frozenset(scopes) if scopes is not None else ALL_SCOPES,
        )

    def test_rbac_role_permissions_and_api_key_scopes(self):
        from app.auth.context import Permission, can_manage_target_role, has_permission

        owner = self._ctx(role="owner")
        admin = self._ctx(role="admin")
        member = self._ctx(role="member")

        self.assertTrue(has_permission(owner, Permission.INVITE_MANAGE))
        self.assertTrue(has_permission(owner, Permission.KEY_MANAGE))
        self.assertTrue(has_permission(owner, Permission.TENANT_SETTINGS))

        self.assertTrue(has_permission(admin, Permission.INVITE_MANAGE))
        self.assertFalse(has_permission(admin, Permission.TENANT_SETTINGS))
        self.assertFalse(has_permission(admin, Permission.PLATFORM_ADMIN))

        self.assertFalse(has_permission(member, Permission.INVITE_MANAGE))
        self.assertFalse(has_permission(member, Permission.KEY_MANAGE))
        self.assertTrue(has_permission(member, Permission.CHAT_INVOKE))

        # Scoped API key cannot bypass scope restrictions even if creator is owner
        narrow_key = self._ctx(role="owner", auth_type="api_key", scopes=["models:read"])
        self.assertTrue(has_permission(narrow_key, Permission.MODELS_READ))
        self.assertFalse(has_permission(narrow_key, Permission.CHAT_INVOKE))
        self.assertFalse(has_permission(narrow_key, Permission.KEY_MANAGE))

        # Hierarchy protection
        self.assertFalse(can_manage_target_role("admin", "owner", "member"))
        self.assertFalse(can_manage_target_role("admin", "member", "owner"))
        self.assertTrue(can_manage_target_role("admin", "member", "admin"))
        self.assertFalse(can_manage_target_role("member", "member", "admin"))
        self.assertTrue(can_manage_target_role("owner", "owner", "admin"))

    def test_validate_requested_scopes_blocks_non_admin_escalation(self):
        from app.auth.service import AuthError, validate_requested_scopes

        self.assertEqual(
            validate_requested_scopes(["models:read", "chat:invoke", "chat:invoke"], is_platform_admin=False),
            ["chat:invoke", "models:read"],
        )
        with self.assertRaises(AuthError) as ctx_empty:
            validate_requested_scopes([], is_platform_admin=False)
        self.assertEqual(ctx_empty.exception.status_code, 422)
        with self.assertRaises(AuthError) as ctx_bad:
            validate_requested_scopes(["super:root"], is_platform_admin=False)
        self.assertEqual(ctx_bad.exception.status_code, 422)
        with self.assertRaises(AuthError) as ctx_esc:
            validate_requested_scopes(["admin:write"], is_platform_admin=False)
        self.assertEqual(ctx_esc.exception.status_code, 403)
        self.assertEqual(
            validate_requested_scopes(["admin:read"], is_platform_admin=True),
            ["admin:read"],
        )

    def test_cross_store_isolation_helpers_and_qdrant_filter(self):
        from app.auth.context import qdrant_tenant_filter, redis_rate_limit_key, redis_session_key
        from app.cache import SemanticCache

        t1, t2 = uuid4(), uuid4()
        u1 = uuid4()
        self.assertNotEqual(redis_rate_limit_key(t1), redis_rate_limit_key(t2))
        self.assertNotEqual(redis_session_key(t1, "conv1"), redis_session_key(t2, "conv1"))
        flt = qdrant_tenant_filter(t1, u1)
        self.assertEqual(len(flt["must"]), 2)

        # Verify SemanticCache injects mandatory Qdrant filter + tenant payload when tenant_id supplied
        sc = SemanticCache.__new__(SemanticCache)
        sc.collection_name = "test_col"
        sc.client = MagicMock()
        sc.client.query_points.return_value = SimpleNamespace(points=[])

        sc.search_cache([0.1] * 4, 0.9, tenant_id=str(t1), user_id=str(u1))
        call_kw = sc.client.query_points.call_args.kwargs
        self.assertIsNotNone(call_kw["query_filter"])
        self.assertEqual(len(call_kw["query_filter"].must), 2)

        sc.store_in_cache(
            "hi", [0.1] * 4, "hello", "general_chat", 0.9, tenant_id=str(t1), user_id=str(u1)
        )
        point = sc.client.upsert.call_args.kwargs["points"][0]
        self.assertEqual(point.payload["tenant_id"], str(t1))
        self.assertEqual(point.payload["user_id"], str(u1))


class TestPhase2MigrationAndRequirements(unittest.TestCase):
    def test_requirements_core_includes_argon2(self):
        text = (ROOT / "requirements-core.txt").read_text(encoding="utf-8")
        self.assertIn("argon2-cffi", text)

    def test_migration_0002_chains_cleanly_and_is_reversible(self):
        p = ROOT / "alembic" / "versions" / "0002_phase2_invite_enhancements.py"
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src)
        self.assertIn('down_revision: str | None = "0001_initial_v2_schema"', src)
        for col in ("tenant_id", "role", "revoked_at"):
            self.assertIn(f'"{col}"', src)
        funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertEqual(funcs, {"upgrade", "downgrade"})
        self.assertNotIn("request_audit_logs", src)
        self.assertNotIn("dlq_audit_events", src)


class TestPhase2ServiceAndRoutesMocked(unittest.TestCase):
    """Tests service rules & HTTP contract with stubbed SQLAlchemy/DB layer (not live Postgres)."""

    def _install_fake_db_layer(self):
        """Provides lightweight stub app.db.models & sqlalchemy symbols when SQLAlchemy isn't installed locally."""
        class _DummyField:
            def __eq__(self, _other): return self
            def __gt__(self, _other): return self
            def __and__(self, _other): return self
            def is_(self, _other): return self
            def asc(self): return self
            def desc(self): return self

        class _DummyModel:
            def __init__(self, **kw):
                self.id = kw.pop("id", uuid4())
                for k, v in kw.items():
                    setattr(self, k, v)
                if not hasattr(self, "created_at"):
                    self.created_at = datetime.now(timezone.utc)
                if not hasattr(self, "revoked_at"):
                    self.revoked_at = None
                if not hasattr(self, "used_at"):
                    self.used_at = None
                if not hasattr(self, "last_used_at"):
                    self.last_used_at = None
                if not hasattr(self, "last_seen_at"):
                    self.last_seen_at = datetime.now(timezone.utc)
            def __getattr__(self, _name):
                return _DummyField()

        class _FakeStmt:
            def where(self, *_a, **_kw): return self
            def join(self, *_a, **_kw): return self
            def order_by(self, *_a, **_kw): return self
            def values(self, **_kw): return self
            def returning(self, *_a): return self
            def with_for_update(self): return self

        fake_sa = types.ModuleType("sqlalchemy")
        fake_sa.select = lambda *_a: _FakeStmt()
        fake_sa.update = lambda *_a: _FakeStmt()

        fake_models = types.ModuleType("app.db.models")
        for cls_name in (
            "User", "Tenant", "TenantMembership", "InviteToken", "Session",
            "ApiKey", "UserPreference", "AuditEvent",
        ):
            setattr(fake_models, cls_name, type(cls_name, (_DummyModel,), {"id": _DummyField(), "email": _DummyField(), "token_hash": _DummyField(), "used_at": _DummyField(), "revoked_at": _DummyField(), "expires_at": _DummyField(), "tenant_id": _DummyField(), "active_tenant_id": _DummyField(), "user_id": _DummyField(), "role": _DummyField(), "status": _DummyField(), "key_prefix": _DummyField(), "key_hash": _DummyField(), "created_at": _DummyField()}))
        return fake_sa, fake_models

    def test_accept_invite_rejects_reused_or_expired_token(self):
        fake_sa, fake_models = self._install_fake_db_layer()
        from app.auth import service

        fake_result = MagicMock()
        fake_result.scalar_one_or_none.return_value = None
        fake_db = AsyncMock()
        fake_db.execute.return_value = fake_result

        with (
            patch.dict(sys.modules, {"sqlalchemy": fake_sa, "app.db.models": fake_models}),
            patch.object(service, "hash_password", return_value="$argon2id$fake"),
        ):
            with self.assertRaises(service.AuthError) as ctx:
                asyncio.run(
                    service.accept_invite(
                        fake_db,
                        token="tok_" + "x" * 32,
                        email="u@example.com",
                        display_name="Test",
                        password="long-secure-password",
                    )
                )
        self.assertEqual(ctx.exception.status_code, 400)

    def test_last_owner_demote_and_remove_blocked_with_409(self):
        fake_sa, fake_models = self._install_fake_db_layer()
        from app.auth import service
        from app.auth.context import ALL_SCOPES, TenantContext

        tid = uuid4()
        uid = uuid4()
        mid = uuid4()
        ctx = TenantContext(
            user_id=uid, tenant_id=tid, role="owner",
            is_platform_admin=False, auth_type="session", scopes=ALL_SCOPES,
        )
        member_obj = SimpleNamespace(id=mid, tenant_id=tid, user_id=uid, role="owner", status="active")
        user_obj = SimpleNamespace(id=uid, email="owner@example.com", display_name="Owner")

        res_member = MagicMock()
        res_member.first.return_value = (member_obj, user_obj)
        res_member.scalar_one_or_none.return_value = member_obj
        res_owners = MagicMock()
        res_owners.scalars.return_value.all.return_value = [mid]  # only 1 active owner!

        fake_db = AsyncMock()
        fake_db.execute.side_effect = [res_member, res_owners]
        with patch.dict(sys.modules, {"sqlalchemy": fake_sa, "app.db.models": fake_models}):
            with self.assertRaises(service.AuthError) as err1:
                asyncio.run(service.update_member_role(fake_db, ctx=ctx, member_id=mid, new_role="admin"))
            self.assertEqual(err1.exception.status_code, 409)

            fake_db.execute.side_effect = [res_member, res_owners]
            with self.assertRaises(service.AuthError) as err2:
                asyncio.run(service.remove_member(fake_db, ctx=ctx, member_id=mid))
            self.assertEqual(err2.exception.status_code, 409)

    def test_csrf_mismatch_and_cross_tenant_api_key_404(self):
        fake_sa, fake_models = self._install_fake_db_layer()
        from app.auth import service
        from app.auth.context import ALL_SCOPES, TenantContext
        from app.auth.security import derive_session_csrf_token, sha256_hex

        tid, uid = uuid4(), uuid4()
        sess = SimpleNamespace(
            id=uuid4(),
            token_hash=sha256_hex("raw-sess"),
            csrf_token_hash=sha256_hex("seed-csrf"),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            last_seen_at=datetime.now(timezone.utc),
        )
        valid_csrf = derive_session_csrf_token(sess.id, sess.csrf_token_hash)
        user = SimpleNamespace(id=uid, email="a@example.com", display_name="A", is_platform_admin=False)
        tenant = SimpleNamespace(id=tid, name="WS", slug="ws", tenant_type="personal")
        mem = SimpleNamespace(role="owner")

        r1 = MagicMock()
        r1.first.return_value = (sess, user, tenant, mem)
        fake_db = AsyncMock()
        fake_db.execute.return_value = r1

        with patch.dict(sys.modules, {"sqlalchemy": fake_sa, "app.db.models": fake_models}):
            # Missing or wrong CSRF rejected with 403
            with self.assertRaises(service.AuthError) as err_csrf:
                asyncio.run(
                    service.resolve_session_context(
                        fake_db, raw_session_token="raw-sess", csrf_header="wrong", require_csrf=True
                    )
                )
            self.assertEqual(err_csrf.exception.status_code, 403)

            # Valid session-bound derived CSRF succeeds
            resolved = asyncio.run(
                service.resolve_session_context(
                    fake_db, raw_session_token="raw-sess", csrf_header=valid_csrf, require_csrf=True
                )
            )
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertEqual(resolved[0].tenant_id, tid)

            # Cross-tenant API key lookup returns 404 (anti-enumeration)
            r_empty = MagicMock()
            r_empty.scalar_one_or_none.return_value = None
            fake_db.execute.return_value = r_empty
            ctx_b = TenantContext(
                user_id=uuid4(), tenant_id=uuid4(), role="owner",
                is_platform_admin=False, auth_type="session", scopes=ALL_SCOPES,
            )
            with self.assertRaises(service.AuthError) as err_404:
                asyncio.run(service.get_api_key(fake_db, ctx=ctx_b, key_id=uuid4()))
            self.assertEqual(err_404.exception.status_code, 404)

    def test_auth_router_api_contract_and_no_hash_exposure(self):
        from fastapi import FastAPI
        from app.auth.context import ALL_SCOPES, TenantContext
        from app.auth.dependencies import get_tenant_context
        from app.auth.router import router as auth_router
        from app.db.session import get_db_session

        app = FastAPI()
        app.include_router(auth_router)

        tid, uid = uuid4(), uuid4()
        ctx = TenantContext(
            user_id=uid, tenant_id=tid, role="owner",
            is_platform_admin=False, auth_type="session", scopes=ALL_SCOPES,
        )

        async def _fake_db():
            yield AsyncMock()

        app.dependency_overrides[get_db_session] = _fake_db
        app.dependency_overrides[get_tenant_context] = lambda: ctx
        client = TestClient(app)

        fake_row = SimpleNamespace(
            id=uuid4(),
            tenant_id=tid,
            label="ci-key",
            key_prefix="aog_dev_12345678",
            key_hash="SHOULD_NEVER_APPEAR",
            scopes=["chat:invoke", "models:read"],
            rpm_override=None,
            expires_at=None,
            last_used_at=None,
            revoked_at=None,
            created_at=datetime.now(timezone.utc),
        )
        with patch("app.auth.router.create_api_key", AsyncMock(return_value=(fake_row, "aog_dev_12345678_rawsecret"))):
            r = client.post("/api/v1/keys", json={"label": "ci-key", "scopes": ["chat:invoke", "models:read"]})
        self.assertEqual(r.status_code, 201)
        body = r.json()
        self.assertEqual(body["api_key"], "aog_dev_12345678_rawsecret")
        self.assertNotIn("key_hash", body)
        self.assertNotIn("SHOULD_NEVER_APPEAR", r.text)

    def test_chat_endpoint_rejects_bad_or_wrong_scope_bearer_key(self):
        import app.dlq  # noqa: F401
        import app.observability  # noqa: F401
        from app.auth.context import TenantContext
        from app.config import settings
        from app.nlp import reset_classifier

        sys.modules.pop("app.main", None)
        reset_classifier()
        fake_redis = MagicMock()
        fake_redis.incr = AsyncMock(return_value=1)
        fake_redis.expire = AsyncMock(return_value=True)
        fake_factory = MagicMock()
        fake_sess_ctx = AsyncMock()
        fake_sess_ctx.__aenter__.return_value = AsyncMock()
        fake_sess_ctx.__aexit__.return_value = False
        fake_factory.return_value = fake_sess_ctx

        with (
            patch.object(settings, "GROQ_API_KEY", ""),
            patch.object(settings, "LOCAL_INFERENCE_ENABLED", False),
            patch.object(settings, "EMBEDDING_MODE", "disabled"),
            patch("redis.asyncio.from_url", return_value=fake_redis),
        ):
            mod = importlib.import_module("app.main")
            client = TestClient(mod.app)

            narrow_ctx = TenantContext(
                user_id=uuid4(), tenant_id=uuid4(), role="owner",
                is_platform_admin=False, auth_type="api_key", scopes=frozenset({"models:read"}),
            )
            with (
                patch("app.db.session.get_session_factory", return_value=fake_factory),
                patch("app.auth.dependencies.resolve_request_auth", AsyncMock(return_value=(narrow_ctx, None, None))),
            ):
                r403 = client.post(
                    "/api/v1/chat",
                    json={"prompt": "hi", "session_id": "s1"},
                    headers={"Authorization": "Bearer aog_test_12345678_" + "a" * 32},
                )
            self.assertEqual(r403.status_code, 403)

            with (
                patch("app.db.session.get_session_factory", return_value=fake_factory),
                patch("app.auth.dependencies.resolve_request_auth", AsyncMock(return_value=None)),
            ):
                r401 = client.post(
                    "/api/v1/chat",
                    json={"prompt": "hi", "session_id": "s1"},
                    headers={"Authorization": "Bearer aog_test_12345678_" + "a" * 32},
                )
            self.assertEqual(r401.status_code, 401)


if __name__ == "__main__":
    unittest.main()
