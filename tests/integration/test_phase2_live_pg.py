"""Live PostgreSQL + Argon2id integration suite for Phase 2 & Phase 2.1.

Runs automatically inside GitHub Actions ``postgres-migrations`` job against an
ephemeral PostgreSQL 16 container (``RUN_LIVE_PG_TESTS=1``). Skipped locally
when SQLAlchemy/psycopg/argon2-cffi or a test database are unavailable.
"""

from __future__ import annotations

import asyncio
import os
import unittest
from datetime import datetime, timedelta, timezone
from uuid import uuid4

_RUN_LIVE = os.environ.get("RUN_LIVE_PG_TESTS") == "1"


@unittest.skipUnless(_RUN_LIVE, "Live PostgreSQL integration tests run in CI (RUN_LIVE_PG_TESTS=1)")
class TestPhase2LivePostgresIntegration(unittest.TestCase):
    def setUp(self):
        self.db_url = os.environ["DATABASE_URL"]

    def _run(self, coro):
        from app.db.session import dispose_db_engine

        async def _wrapper():
            try:
                return await coro
            finally:
                await dispose_db_engine()

        return asyncio.run(_wrapper())

    def test_argon2id_bootstrap_invite_race_session_csrf_and_isolation(self):
        from sqlalchemy import delete, select, text
        from app.auth.security import hash_password, sha256_hex, verify_password
        from app.auth.service import (
            AuthError,
            accept_invite,
            create_api_key,
            create_invite,
            get_api_key,
            issue_session_csrf_token,
            list_api_keys,
            list_invites,
            list_members,
            login_user,
            remove_member,
            resolve_api_key_context,
            resolve_session_context,
            revoke_session,
            rotate_csrf_token,
            update_member_role,
        )
        from app.cli import BootstrapError, bootstrap_first_admin, issue_operator_invite
        from app.db.models import Tenant, TenantMembership, User
        from app.db.session import get_session_factory

        # 1. Real Argon2id hash/verify
        pw = f"CI-Strong-Pass-{uuid4().hex[:12]}"
        pw_hash = hash_password(pw)
        self.assertTrue(pw_hash.startswith("$argon2id$"))
        self.assertTrue(verify_password(pw, pw_hash))
        self.assertFalse(verify_password("incorrect-password", pw_hash))

        async def _scenario():
            factory = get_session_factory(self.db_url)

            # 2. First-admin bootstrap race: exactly one succeeds under pg_advisory_xact_lock
            async def _try_bootstrap(idx: int):
                async with factory() as db:
                    try:
                        return await bootstrap_first_admin(
                            db,
                            email=f"admin{idx}-{uuid4().hex[:6]}@ci.local",
                            display_name=f"Admin {idx}",
                            password=pw,
                        )
                    except BootstrapError:
                        return "rejected"

            # Clean slate check only on ephemeral CI DB
            async with factory() as db:
                await db.execute(text("DELETE FROM users"))
                await db.execute(text("DELETE FROM tenants"))
                await db.commit()

            results = await asyncio.gather(_try_bootstrap(1), _try_bootstrap(2))
            successes = [r for r in results if isinstance(r, dict)]
            rejections = [r for r in results if r == "rejected"]
            self.assertEqual(len(successes), 1, f"Expected 1 bootstrap success, got {results}")
            self.assertEqual(len(rejections), 1, f"Expected 1 bootstrap rejection, got {results}")
            admin_email = successes[0]["email"]

            # 3. Admin login + session lifecycle + CSRF rotation + logout revocation
            async with factory() as db:
                login1 = await login_user(db, email=admin_email, password=pw)
                tok1 = login1["raw_session_token"]
                csrf1 = login1["raw_csrf_token"]

                # Valid CSRF succeeds
                ctx1, _, _ = await resolve_session_context(
                    db, raw_session_token=tok1, csrf_header=csrf1, require_csrf=True
                )
                self.assertTrue(ctx1.is_platform_admin)

                # Multi-tab CSRF: Tab A & Tab B calling /auth/me get the exact same session-bound token
                csrf_tab_a = await issue_session_csrf_token(db, ctx=ctx1)
                csrf_tab_b = await issue_session_csrf_token(db, ctx=ctx1)
                self.assertEqual(csrf1, csrf_tab_a)
                self.assertEqual(csrf_tab_a, csrf_tab_b)
                await resolve_session_context(
                    db, raw_session_token=tok1, csrf_header=csrf_tab_a, require_csrf=True
                )

                # Explicit manual CSRF rotation invalidates old CSRF token
                csrf2 = await rotate_csrf_token(db, ctx=ctx1)
                self.assertIsNotNone(csrf2)
                self.assertNotEqual(csrf1, csrf2)

                # Old CSRF is now rejected
                with self.assertRaises(AuthError):
                    await resolve_session_context(
                        db, raw_session_token=tok1, csrf_header=csrf1, require_csrf=True
                    )
                # New CSRF succeeds
                await resolve_session_context(
                    db, raw_session_token=tok1, csrf_header=csrf2, require_csrf=True
                )

                # Re-login rotates session token (revokes tok1)
                login2 = await login_user(
                    db, email=admin_email, password=pw, prior_session_token=tok1
                )
                tok2 = login2["raw_session_token"]
                self.assertIsNone(await resolve_session_context(db, raw_session_token=tok1))

                # Logout revokes tok2
                ctx2, _, _ = await resolve_session_context(db, raw_session_token=tok2)
                await revoke_session(db, ctx=ctx2)
                self.assertIsNone(await resolve_session_context(db, raw_session_token=tok2))

                # Keep an active admin context for invites
                login3 = await login_user(db, email=admin_email, password=pw)
                admin_ctx, _, _ = await resolve_session_context(
                    db, raw_session_token=login3["raw_session_token"]
                )

            # 4. Concurrent invite redemption race: single-use enforced by Postgres
            async with factory() as db:
                inv = await issue_operator_invite(
                    db,
                    email_hint=None,
                    role="member",
                    tenant_id=None,
                    grant_platform_admin=False,
                    expires_hours=24,
                )
                raw_invite = inv["token"]

            async def _redeem(tag: str):
                async with factory() as db:
                    try:
                        return await accept_invite(
                            db,
                            token=raw_invite,
                            email=f"race-{tag}-{uuid4().hex[:6]}@ci.local",
                            display_name=f"User {tag}",
                            password=pw,
                        )
                    except AuthError:
                        return "rejected"

            redeem_results = await asyncio.gather(_redeem("a"), _redeem("b"))
            redeemed = [r for r in redeem_results if isinstance(r, dict)]
            self.assertEqual(len(redeemed), 1)
            self.assertEqual(redeem_results.count("rejected"), 1)
            user_b_ctx, _, _ = await (
                lambda t: self._resolve_one(factory, t)
            )(redeemed[0]["raw_session_token"])

            # 5. Cross-tenant isolation across API keys, invites, members, and last-owner protection
            async with factory() as db:
                key_a, raw_key_a = await create_api_key(
                    db,
                    ctx=admin_ctx,
                    label="tenant-a-key",
                    scopes=["keys:manage", "models:read"],
                    expires_in_days=7,
                    rpm_override=None,
                )
                # Tenant B cannot see or inspect Tenant A's API key
                self.assertEqual(await list_api_keys(db, ctx=user_b_ctx), [])
                with self.assertRaises(AuthError) as err_x:
                    await get_api_key(db, ctx=user_b_ctx, key_id=key_a.id)
                self.assertEqual(err_x.exception.status_code, 404)

                # Scoped API key cannot mint broader scope
                key_a_ctx, _, _ = await resolve_api_key_context(db, raw_api_key=raw_key_a)
                with self.assertRaises(AuthError) as err_esc:
                    await create_api_key(
                        db,
                        ctx=key_a_ctx,
                        label="illegal-escalation",
                        scopes=["keys:manage", "chat:invoke"],
                        expires_in_days=None,
                        rpm_override=None,
                    )
                self.assertEqual(err_esc.exception.status_code, 403)

                # Last-owner protection (cannot demote or remove sole owner)
                members_a = await list_members(db, ctx=admin_ctx)
                self.assertEqual(len(members_a), 1)
                owner_member_id = members_a[0][0].id
                with self.assertRaises(AuthError) as err_demote:
                    await update_member_role(
                        db, ctx=admin_ctx, member_id=owner_member_id, new_role="member"
                    )
                self.assertEqual(err_demote.exception.status_code, 409)
                with self.assertRaises(AuthError) as err_rm:
                    await remove_member(db, ctx=admin_ctx, member_id=owner_member_id)
                self.assertEqual(err_rm.exception.status_code, 409)

                # Invite pointing to inactive tenant fails cleanly on acceptance
                dead_tenant = Tenant(
                    slug=f"dead-{uuid4().hex[:6]}",
                    name="Dead WS",
                    tenant_type="organization",
                    status="suspended",
                )
                db.add(dead_tenant)
                await db.flush()
                from app.db.models import InviteToken

                bad_tok = f"bad-inv-{uuid4().hex}"
                db.add(
                    InviteToken(
                        token_hash=sha256_hex(bad_tok),
                        tenant_id=dead_tenant.id,
                        role="member",
                        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
                    )
                )
                await db.commit()
                with self.assertRaises(AuthError) as err_dead:
                    await accept_invite(
                        db,
                        token=bad_tok,
                        email=f"ghost-{uuid4().hex[:6]}@ci.local",
                        display_name="Ghost",
                        password=pw,
                    )
                self.assertEqual(err_dead.exception.status_code, 400)

                # Tenant B cannot list Tenant A's invites
                await create_invite(
                    db,
                    ctx=admin_ctx,
                    email_hint=None,
                    role="member",
                    join_current_tenant=True,
                    expires_in_hours=24,
                    grant_platform_admin=False,
                )
                self.assertEqual(await list_invites(db, ctx=user_b_ctx), [])

                # Suspending creator immediately disables their API key
                await db.execute(
                    text("UPDATE users SET status = 'suspended' WHERE id = :uid"),
                    {"uid": admin_ctx.user_id},
                )
                await db.commit()
                self.assertIsNone(await resolve_api_key_context(db, raw_api_key=raw_key_a))

                # Ensure clean CI state
                await db.execute(delete(TenantMembership))
                await db.execute(delete(User))
                await db.execute(delete(Tenant))
                await db.commit()

        self._run(_scenario())

    @staticmethod
    async def _resolve_one(factory, raw_token: str):
        from app.auth.service import resolve_session_context

        async with factory() as db:
            return await resolve_session_context(db, raw_session_token=raw_token)


if __name__ == "__main__":
    unittest.main()
