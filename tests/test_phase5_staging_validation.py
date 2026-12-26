"""Phase 5/5.1 regression tests for staging runtime discoveries."""

from __future__ import annotations

import asyncio
import pathlib
import sys
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from app import cli
from app.database import PostgresAuditStore
from app.db.session import get_db_session


class TestPhase5DbUnavailableMapping(unittest.TestCase):
    def test_get_db_session_returns_503_when_db_unavailable(self) -> None:
        """Prevents /api/v1/auth/me and /api/v1/keys from returning HTTP 500 when DB is unconfigured."""
        async def _consume() -> None:
            gen = get_db_session()
            await gen.__anext__()

        with patch(
            "app.db.session.get_session_factory",
            side_effect=RuntimeError("DATABASE_URL is not configured."),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(_consume())
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertIn("unavailable", str(ctx.exception.detail).lower())


class TestPhase51PostgresUrlAndSafeErrors(unittest.TestCase):
    def test_libpq_url_normalizes_sqlalchemy_dialect_prefixes(self) -> None:
        cases = {
            "postgresql+psycopg://user:pw@127.0.0.1:5432/db": "postgresql://user:pw@127.0.0.1:5432/db",
            "postgresql+asyncpg://user:pw@127.0.0.1:5432/db": "postgresql://user:pw@127.0.0.1:5432/db",
            "postgresql+psycopg2://user:pw@127.0.0.1:5432/db": "postgresql://user:pw@127.0.0.1:5432/db",
            "postgresql://user:pw@127.0.0.1:5432/db": "postgresql://user:pw@127.0.0.1:5432/db",
        }
        for raw, expected in cases.items():
            store = PostgresAuditStore(enabled=True, database_url=raw)
            self.assertEqual(store._libpq_url(), expected)

    def test_database_errors_never_leak_connection_string_or_password(self) -> None:
        secret = "SuperSecretPgPw123!"
        dsn = f"postgresql+psycopg://orchestrator:{secret}@127.0.0.1:5432/orchestrator"
        store = PostgresAuditStore(enabled=True, database_url=dsn)

        fake_driver = MagicMock()
        fake_driver.connect.side_effect = ValueError(f'bad connection info: "{dsn}"')
        with patch.object(store, "_load_driver", return_value=fake_driver):
            status = store.get_status()
            self.assertEqual(status["status"], "disconnected")
            self.assertNotIn(secret, status["detail"])
            self.assertNotIn(secret, store._last_error or "")
            self.assertIn("ValueError", status["detail"])

            ok = store.init_schema()
            self.assertFalse(ok)
            self.assertNotIn(secret, store._last_error or "")

            ok_audit = store.record_request_audit(
                trace_id="t1",
                session_id="s1",
                intent_category="general_chat",
                execution_source="mock",
                outcome="success",
                cache_hit=False,
                pii_detected=False,
                pii_types=[],
                confidence=0.9,
                requires_action=False,
                latency_ms=10.0,
                reason_codes=[],
            )
            self.assertFalse(ok_audit)
            self.assertNotIn(secret, store._last_error or "")

            ok_dlq = store.record_dlq_event(
                task_id="task1",
                trace_id="t1",
                category="general_chat",
                error_category="err",
                action="enqueued",
                retry_count=0,
                confidence=0.0,
                reasons=[],
            )
            self.assertFalse(ok_dlq)
            self.assertNotIn(secret, store._last_error or "")

        # Verify sync driver received normalized libpq URL (no +psycopg)
        called_dsn = fake_driver.connect.call_args.args[0]
        self.assertTrue(called_dsn.startswith("postgresql://"))
        self.assertNotIn("+psycopg", called_dsn)


class TestPhase51WindowsEventLoopSelection(unittest.TestCase):
    def test_cli_selects_selector_event_loop_on_windows_only(self) -> None:
        recorded: list[tuple[str, object]] = []

        def _fake_run(coro, **kwargs):
            coro.close()
            recorded.append((sys.platform, kwargs.get("loop_factory")))
            return 0

        argv = ["bootstrap-admin", "--email", "a@example.com", "--display-name", "Admin"]
        with (
            patch.object(cli.sys, "platform", "win32"),
            patch.object(cli.asyncio, "run", side_effect=_fake_run),
        ):
            self.assertEqual(cli.main(argv), 0)
        self.assertEqual(recorded[-1][1], asyncio.SelectorEventLoop)

        with (
            patch.object(cli.sys, "platform", "linux"),
            patch.object(cli.asyncio, "run", side_effect=_fake_run),
        ):
            self.assertEqual(cli.main(argv), 0)
        self.assertIsNone(recorded[-1][1])

    def test_alembic_env_guards_selector_event_loop_for_win32(self) -> None:
        src = pathlib.Path("alembic/env.py").read_text(encoding="utf-8")
        self.assertIn('if sys.platform == "win32":', src)
        self.assertIn("loop_factory=asyncio.SelectorEventLoop", src)
        self.assertIn("else:\n        asyncio.run(run_async_migrations())", src)


if __name__ == "__main__":
    unittest.main()
