import ast
import asyncio
import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
MODELS_PATH = ROOT / "app" / "db" / "models.py"
BASE_PATH = ROOT / "app" / "db" / "base.py"
MIGRATION_PATH = ROOT / "alembic" / "versions" / "0001_initial_v2_schema.py"
ALEMBIC_ENV_PATH = ROOT / "alembic" / "env.py"

EXPECTED_V2_TABLES = {
    "users",
    "tenants",
    "tenant_memberships",
    "invite_tokens",
    "sessions",
    "api_keys",
    "provider_configs",
    "routing_policies",
    "user_preferences",
    "conversations",
    "messages",
    "usage_records",
    "idempotency_keys",
    "dlq_events",
    "audit_events",
}

LEGACY_TABLES = {"request_audit_logs", "dlq_audit_events"}


def _parse_model_tables(path: Path) -> dict[str, ast.ClassDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: dict[str, ast.ClassDef] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "__tablename__" for t in stmt.targets)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    found[stmt.value.value] = node
    return found


def _parse_migration_ops(path: Path) -> tuple[list[str], list[str], list[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    created_tables: list[str] = []
    dropped_tables: list[str] = []
    created_indexes: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "upgrade":
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    if call.func.attr == "create_table" and call.args and isinstance(call.args[0], ast.Constant):
                        created_tables.append(str(call.args[0].value))
                    elif call.func.attr == "create_index" and call.args and isinstance(call.args[0], ast.Constant):
                        created_indexes.append(str(call.args[0].value))
        elif isinstance(node, ast.FunctionDef) and node.name == "downgrade":
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    if call.func.attr == "drop_table" and call.args and isinstance(call.args[0], ast.Constant):
                        dropped_tables.append(str(call.args[0].value))
    return created_tables, dropped_tables, created_indexes


class TestPhase12DbModelsAndMigrations(unittest.TestCase):
    def test_models_define_all_15_v2_tables_and_no_legacy_tables(self):
        tables = _parse_model_tables(MODELS_PATH)
        self.assertEqual(set(tables.keys()), EXPECTED_V2_TABLES)
        self.assertTrue(LEGACY_TABLES.isdisjoint(tables.keys()))

        # Ensure tenant-owned tables define tenant_id or active_tenant_id
        for tname in ("tenant_memberships", "api_keys", "conversations", "messages", "usage_records", "idempotency_keys"):
            src = ast.get_source_segment(MODELS_PATH.read_text(encoding="utf-8"), tables[tname]) or ""
            self.assertIn("tenant_id", src, f"{tname} missing tenant_id")

        # Ensure messages role check forbids untrusted 'system' role in history
        msg_src = ast.get_source_segment(MODELS_PATH.read_text(encoding="utf-8"), tables["messages"]) or ""
        self.assertIn("role IN ('user', 'assistant', 'tool')", msg_src)

        # Ensure provider_configs stores secret references only, never raw secret columns
        prov_src = ast.get_source_segment(MODELS_PATH.read_text(encoding="utf-8"), tables["provider_configs"]) or ""
        self.assertIn("secret_env_ref", prov_src)
        self.assertNotIn("api_key:", prov_src)

    def test_migration_0001_symmetry_indexes_and_legacy_safety(self):
        created, dropped, indexes = _parse_migration_ops(MIGRATION_PATH)
        self.assertEqual(len(created), len(EXPECTED_V2_TABLES))
        self.assertEqual(set(created), EXPECTED_V2_TABLES)
        self.assertEqual(set(dropped), EXPECTED_V2_TABLES)
        # Downgrade must reverse creation order for safe FK teardown
        self.assertEqual(dropped, list(reversed(created)))
        # Never touch legacy tables
        self.assertTrue(LEGACY_TABLES.isdisjoint(created))
        self.assertTrue(LEGACY_TABLES.isdisjoint(dropped))
        # Key indexes present
        for idx in (
            "ix_sessions_user_revoked",
            "ix_api_keys_tenant_revoked",
            "uq_provider_configs_scope_key",
            "ix_conversations_tenant_user_updated",
            "ix_messages_conversation_seq",
            "ix_usage_records_tenant_created",
            "ix_dlq_events_status_created",
            "ix_audit_events_tenant_created",
        ):
            self.assertIn(idx, indexes)

    def test_alembic_env_protects_legacy_tables_and_contains_no_hardcoded_url(self):
        env_text = ALEMBIC_ENV_PATH.read_text(encoding="utf-8")
        self.assertIn("LEGACY_PROTECTED_TABLES", env_text)
        self.assertIn("V2_OWNED_TABLES", env_text)
        self.assertIn("include_object", env_text)
        ini_text = (ROOT / "alembic.ini").read_text(encoding="utf-8")
        self.assertNotIn("postgresql://", ini_text)
        self.assertNotIn("postgres://", ini_text)

    def test_url_normalization_and_credential_redaction(self):
        from app.db.session import normalize_database_url, redact_database_url

        self.assertEqual(normalize_database_url(""), "")
        self.assertEqual(
            normalize_database_url("postgresql://u:p@localhost:5432/db"),
            "postgresql+psycopg://u:p@localhost:5432/db",
        )
        self.assertEqual(
            normalize_database_url("postgres://u:p@db:5432/app"),
            "postgresql+psycopg://u:p@db:5432/app",
        )
        self.assertEqual(
            normalize_database_url("postgresql+asyncpg://u:p@localhost:5432/db"),
            "postgresql+asyncpg://u:p@localhost:5432/db",
        )
        redacted = redact_database_url("postgresql+psycopg://admin:supersecret@db.internal:5432/app")
        self.assertNotIn("supersecret", redacted)
        self.assertNotIn("admin", redacted)
        self.assertIn("db.internal:5432/app", redacted)

    def test_check_postgres_health_states_without_installing_drivers(self):
        from app.db.session import check_postgres_health

        disabled = asyncio.run(check_postgres_health(enabled=False, database_url=""))
        self.assertEqual(disabled["status"], "disabled")
        self.assertFalse(disabled["required"])

        unconf = asyncio.run(check_postgres_health(enabled=True, database_url=""))
        self.assertEqual(unconf["status"], "unconfigured")
        self.assertTrue(unconf["required"])

        with patch("app.db.session._check_dependencies", return_value=(False, "SQLAlchemy 2.x is not installed")):
            missing = asyncio.run(
                check_postgres_health(enabled=True, database_url="postgresql://u:p@localhost:5432/db")
            )
            self.assertEqual(missing["status"], "driver_missing")
            self.assertTrue(missing["required"])

        # Mocked connected engine path (explicitly NOT a live DB integration test)
        fake_conn = AsyncMock()
        fake_conn.execute = AsyncMock(return_value=None)
        fake_ctx = AsyncMock()
        fake_ctx.__aenter__.return_value = fake_conn
        fake_ctx.__aexit__.return_value = False
        fake_engine = MagicMock()
        fake_engine.connect.return_value = fake_ctx
        fake_sa = type("FakeSA", (), {"text": lambda s: s})

        with (
            patch("app.db.session._check_dependencies", return_value=(True, None)),
            patch("app.db.session.get_async_engine", return_value=fake_engine),
            patch.dict(sys.modules, {"sqlalchemy": fake_sa}),
        ):
            conn_res = asyncio.run(
                check_postgres_health(enabled=True, database_url="postgresql://u:secret@localhost:5432/db")
            )
            self.assertEqual(conn_res["status"], "connected")
            self.assertNotIn("secret", str(conn_res))

    def test_settings_pool_and_retention_bounds(self):
        from app.config import Settings

        s = Settings()
        self.assertEqual(s.AUDIT_RETENTION_DAYS, 90)
        self.assertEqual(s.DLQ_RETENTION_DAYS, 90)
        self.assertEqual(s.DATABASE_POOL_SIZE, 5)
        with self.assertRaises(ValidationError):
            Settings(DATABASE_POOL_SIZE=0)
        with self.assertRaises(ValidationError):
            Settings(AUDIT_RETENTION_DAYS=-1)


class _FakeRedis:
    def __init__(self, ping_ok: bool = True):
        self.ping_ok = ping_ok

    async def ping(self):
        if not self.ping_ok:
            raise ConnectionError("redis down")
        return True

    async def llen(self, _k: str):
        return 0

    async def get(self, _k: str):
        return None


class TestPhase12HealthEndpoints(unittest.TestCase):
    def _load_app(self, fake_redis):
        import app.dlq  # noqa: F401
        import app.observability  # noqa: F401
        from app.config import settings
        from app.nlp import reset_classifier

        sys.modules.pop("app.main", None)
        reset_classifier()
        with (
            patch.object(settings, "GROQ_API_KEY", ""),
            patch.object(settings, "LOCAL_INFERENCE_ENABLED", False),
            patch.object(settings, "EMBEDDING_MODE", "disabled"),
            patch("redis.asyncio.from_url", return_value=fake_redis),
        ):
            mod = importlib.import_module("app.main")
        return mod, TestClient(mod.app)

    def test_health_live_ignores_down_dependencies(self):
        mod, client = self._load_app(_FakeRedis(ping_ok=False))
        with (
            patch.object(
                mod,
                "check_postgres_health",
                AsyncMock(return_value={"status": "disconnected", "required": True}),
            ),
        ):
            resp = client.get("/health/live")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "alive")

    def test_health_ready_optional_disabled_services_return_200(self):
        mod, client = self._load_app(_FakeRedis(ping_ok=True))
        with patch.object(
            mod,
            "check_postgres_health",
            AsyncMock(return_value={"status": "disabled", "required": False}),
        ):
            resp = client.get("/health/ready")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ready")
        self.assertEqual(body["dependencies"]["postgres"]["status"], "disabled")
        self.assertEqual(body["dependencies"]["qdrant"]["status"], "disabled")
        self.assertEqual(body["dependencies"]["local_inference"]["status"], "disabled")

    def test_health_ready_returns_503_when_enabled_postgres_unavailable(self):
        mod, client = self._load_app(_FakeRedis(ping_ok=True))
        with patch.object(
            mod,
            "check_postgres_health",
            AsyncMock(return_value={"status": "disconnected", "required": True}),
        ):
            resp = client.get("/health/ready")
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["status"], "degraded")

    def test_health_ready_returns_503_when_redis_unavailable(self):
        mod, client = self._load_app(_FakeRedis(ping_ok=False))
        with patch.object(
            mod,
            "check_postgres_health",
            AsyncMock(return_value={"status": "disabled", "required": False}),
        ):
            resp = client.get("/health/ready")
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["dependencies"]["redis"]["status"], "disconnected")

    def test_qdrant_probe_runs_off_event_loop_via_to_thread(self):
        mod, client = self._load_app(_FakeRedis(ping_ok=True))
        fake_vc = MagicMock()
        fake_vc.is_initialized = True
        fake_vc.client.get_collections.return_value = []
        with (
            patch.object(mod, "vector_cache", fake_vc),
            patch.object(mod.asyncio, "to_thread", wraps=asyncio.to_thread) as spy_to_thread,
            patch.object(
                mod,
                "check_postgres_health",
                AsyncMock(return_value={"status": "disabled", "required": False}),
            ),
        ):
            resp = client.get("/health/ready")
        self.assertEqual(resp.status_code, 200)
        spy_to_thread.assert_called_once()
        self.assertEqual(resp.json()["dependencies"]["qdrant"]["status"], "connected")


if __name__ == "__main__":
    unittest.main()
