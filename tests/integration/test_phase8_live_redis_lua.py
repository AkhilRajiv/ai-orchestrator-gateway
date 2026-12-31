"""Phase 8 live Redis Lua integration tests (gated behind RUN_LIVE_REDIS_TESTS=1).

Uses strictly isolated UUID-namespaced keys and deletes ONLY those keys on teardown.
NEVER calls FLUSHDB/FLUSHALL or touches existing Redis keys (including dead_letter_queue).
"""

from __future__ import annotations

import asyncio
import os
import unittest
from uuid import uuid4

import redis.asyncio as redis

from app.auth.dependencies import (
    check_atomic_rate_limit,
    reconcile_atomic_token_budget,
    reserve_atomic_token_budget,
)
from app.config import settings

RUN_LIVE_REDIS = os.environ.get("RUN_LIVE_REDIS_TESTS") == "1"


@unittest.skipUnless(RUN_LIVE_REDIS, "Set RUN_LIVE_REDIS_TESTS=1 to run against live Redis.")
class TestPhase8LiveRedisLua(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.redis_url = os.environ.get("TEST_REDIS_URL", settings.REDIS_URL)
        self.r = redis.from_url(self.redis_url, decode_responses=True)
        self.prefix = f"test:p8:{uuid4().hex[:12]}"
        self.created_keys: list[str] = []
        self.dlq_before = int(await self.r.llen(settings.DLQ_REDIS_KEY))

    async def asyncTearDown(self) -> None:
        try:
            if self.created_keys:
                await self.r.delete(*self.created_keys)
            dlq_after = int(await self.r.llen(settings.DLQ_REDIS_KEY))
            self.assertEqual(dlq_after, self.dlq_before, "Live Redis test must never alter DLQ")
        finally:
            await self.r.aclose()

    def _key(self, suffix: str) -> str:
        k = f"{self.prefix}:{suffix}"
        self.created_keys.append(k)
        return k

    async def test_per_key_rpm_and_ttl_set_once(self) -> None:
        key = self._key("rl:perkey")
        ok1, c1 = await check_atomic_rate_limit(self.r, key, limit=2, window_seconds=30)
        ttl1 = await self.r.ttl(key)
        await asyncio.sleep(0.05)
        ok2, c2 = await check_atomic_rate_limit(self.r, key, limit=2, window_seconds=30)
        ok3, c3 = await check_atomic_rate_limit(self.r, key, limit=2, window_seconds=30)
        ttl3 = await self.r.ttl(key)

        self.assertEqual((ok1, c1, ok2, c2, ok3, c3), (True, 1, True, 2, False, 3))
        self.assertGreater(ttl1, 0)
        self.assertLessEqual(ttl1, 30)
        self.assertGreater(ttl3, 0)
        self.assertLessEqual(ttl3, ttl1)

    async def test_tenant_rpm_shared_across_keys_and_concurrent(self) -> None:
        tenant_a_key = self._key("rl:tenant_a:rpm")
        tenant_b_key = self._key("rl:tenant_b:rpm")

        # 20 concurrent hits against limit=5 on real Redis Lua
        results = await asyncio.gather(
            *(check_atomic_rate_limit(self.r, tenant_a_key, limit=5, window_seconds=60) for _ in range(20))
        )
        allowed = sum(1 for ok, _ in results if ok)
        denied = sum(1 for ok, _ in results if not ok)
        self.assertEqual(allowed, 5)
        self.assertEqual(denied, 15)
        self.assertEqual(int(await self.r.get(tenant_a_key)), 20)
        self.assertGreater(await self.r.ttl(tenant_a_key), 0)

        # Tenant B completely isolated
        ok_b, c_b = await check_atomic_rate_limit(self.r, tenant_b_key, limit=5, window_seconds=60)
        self.assertEqual((ok_b, c_b), (True, 1))

    async def test_tenant_tpm_reservation_concurrency_and_reconciliation(self) -> None:
        tpm_key = self._key("rl:tenant_a:tpm")

        # 20 concurrent 300-token reservations against 1000-token cap -> strictly 3 allowed (900)
        results = await asyncio.gather(
            *(reserve_atomic_token_budget(self.r, tpm_key, 300, 1000, 60) for _ in range(20))
        )
        allowed = sum(1 for ok, _ in results if ok)
        denied = sum(1 for ok, _ in results if not ok)
        self.assertEqual(allowed, 3)
        self.assertEqual(denied, 17)
        self.assertEqual(int(await self.r.get(tpm_key)), 900)
        ttl_before = await self.r.ttl(tpm_key)
        self.assertGreater(ttl_before, 0)

        # Reconcile downward accurately while preserving TTL
        after = await reconcile_atomic_token_budget(self.r, tpm_key, -500, 60)
        self.assertEqual(after, 400)
        self.assertEqual(int(await self.r.get(tpm_key)), 400)
        self.assertGreater(await self.r.ttl(tpm_key), 0)

        # Over-refund clamps strictly at 0
        clamped = await reconcile_atomic_token_budget(self.r, tpm_key, -9999, 60)
        self.assertEqual(clamped, 0)
        self.assertEqual(int(await self.r.get(tpm_key)), 0)

    async def test_window_expiration_resets_cleanly(self) -> None:
        rpm_key = self._key("rl:exp:rpm")
        tpm_key = self._key("rl:exp:tpm")

        ok1, c1 = await check_atomic_rate_limit(self.r, rpm_key, limit=1, window_seconds=2)
        ok2, _ = await check_atomic_rate_limit(self.r, rpm_key, limit=1, window_seconds=2)
        self.assertTrue(ok1)
        self.assertEqual(c1, 1)
        self.assertFalse(ok2)

        t_ok1, t_val1 = await reserve_atomic_token_budget(self.r, tpm_key, 500, 600, 2)
        t_ok2, t_val2 = await reserve_atomic_token_budget(self.r, tpm_key, 500, 600, 2)
        self.assertEqual((t_ok1, t_val1), (True, 500))
        self.assertEqual((t_ok2, t_val2), (False, 500))

        await asyncio.sleep(2.3)

        self.assertEqual(await self.r.exists(rpm_key), 0)
        self.assertEqual(await self.r.exists(tpm_key), 0)

        ok_after, c_after = await check_atomic_rate_limit(self.r, rpm_key, limit=1, window_seconds=2)
        t_after, tv_after = await reserve_atomic_token_budget(self.r, tpm_key, 500, 600, 2)
        self.assertEqual((ok_after, c_after), (True, 1))
        self.assertEqual((t_after, tv_after), (True, 500))


if __name__ == "__main__":
    unittest.main()
