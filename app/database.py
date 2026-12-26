import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings

_SCHEMA_PATH = Path(__file__).with_name("db_schema.sql")


def hash_session_id(session_id: str) -> str:
    """One-way truncated SHA-256 hash so raw session IDs are not stored in audit tables."""
    return hashlib.sha256((session_id or "anonymous").encode("utf-8")).hexdigest()[:24]


class PostgresAuditStore:
    """
    Optional PostgreSQL persistence layer for PII-free operational audit metadata.
    Degrades gracefully when disabled, unconfigured, missing drivers, or unreachable.
    """

    def __init__(self, enabled: Optional[bool] = None, database_url: Optional[str] = None):
        self.enabled = settings.POSTGRES_ENABLED if enabled is None else enabled
        self.database_url = settings.DATABASE_URL if database_url is None else database_url
        self._driver_name: Optional[str] = None
        self._driver: Any = None
        self._last_error: Optional[str] = None

    def _libpq_url(self) -> str:
        """Converts SQLAlchemy-style dialect URLs to plain libpq URLs for sync drivers."""
        url = (self.database_url or "").strip()
        for prefix in ("postgresql+psycopg://", "postgresql+asyncpg://", "postgresql+psycopg2://"):
            if url.startswith(prefix):
                return "postgresql://" + url[len(prefix):]
        return url

    def _safe_error(self, exc: Exception) -> str:
        """Prevents libpq connection strings or credentials from leaking in logs/status."""
        return type(exc).__name__

    def _load_driver(self) -> Optional[Any]:
        if self._driver is not None:
            return self._driver
        for module_name in ("psycopg", "psycopg2"):
            try:
                module = __import__(module_name)
                self._driver = module
                self._driver_name = module_name
                return module
            except ImportError:
                continue
        return None

    def get_status(self) -> Dict[str, Any]:
        if not self.enabled:
            return {
                "status": "disabled",
                "configured": bool(self.database_url),
                "driver": self._driver_name,
                "detail": "Set POSTGRES_ENABLED=true and DATABASE_URL to enable durable audit logs.",
            }
        if not self.database_url:
            return {
                "status": "unconfigured",
                "configured": False,
                "driver": None,
                "detail": "POSTGRES_ENABLED=true but DATABASE_URL is empty.",
            }
        driver = self._load_driver()
        if driver is None:
            return {
                "status": "driver_missing",
                "configured": True,
                "driver": None,
                "detail": "Install optional psycopg[binary] (or psycopg2-binary) on D: drive to connect.",
            }
        try:
            with driver.connect(self._libpq_url(), connect_timeout=2) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.fetchone()
            self._last_error = None
            return {
                "status": "connected",
                "configured": True,
                "driver": self._driver_name,
                "detail": "PostgreSQL reachable.",
            }
        except Exception as exc:
            safe = self._safe_error(exc)
            self._last_error = safe
            return {
                "status": "disconnected",
                "configured": True,
                "driver": self._driver_name,
                "detail": f"Connection failed ({safe}).",
            }

    def init_schema(self) -> bool:
        """Initializes request_audit_logs and dlq_audit_events tables idempotently."""
        if not self.enabled or not self.database_url:
            return False
        driver = self._load_driver()
        if driver is None or not _SCHEMA_PATH.exists():
            return False
        sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        try:
            with driver.connect(self._libpq_url(), connect_timeout=3) as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                conn.commit()
            return True
        except Exception as exc:
            safe = self._safe_error(exc)
            self._last_error = safe
            print(f"⚠️ [POSTGRES] Schema init skipped ({safe}).")
            return False

    def record_request_audit(
        self,
        *,
        trace_id: str,
        session_id: str,
        intent_category: str,
        execution_source: str,
        outcome: str,
        cache_hit: bool,
        pii_detected: bool,
        pii_types: Optional[List[str]],
        confidence: float,
        requires_action: bool,
        latency_ms: float,
        reason_codes: Optional[List[str]],
    ) -> bool:
        """Stores PII-free request metadata. Silently returns False when unavailable."""
        if not self.enabled or not self.database_url:
            return False
        driver = self._load_driver()
        if driver is None:
            return False
        try:
            with driver.connect(self._libpq_url(), connect_timeout=2) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO request_audit_logs (
                            trace_id, session_id_hash, intent_category, execution_source,
                            outcome, cache_hit, pii_detected, pii_types, confidence,
                            requires_action, latency_ms, reason_codes
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            trace_id,
                            hash_session_id(session_id),
                            intent_category,
                            execution_source,
                            outcome,
                            bool(cache_hit),
                            bool(pii_detected),
                            list(pii_types or []),
                            float(confidence),
                            bool(requires_action),
                            round(float(latency_ms), 2),
                            list(reason_codes or []),
                        ),
                    )
                conn.commit()
            return True
        except Exception as exc:
            self._last_error = self._safe_error(exc)
            return False

    def record_dlq_event(
        self,
        *,
        task_id: str,
        trace_id: Optional[str],
        category: str,
        error_category: str,
        action: str,
        retry_count: int,
        confidence: float,
        reasons: Optional[List[str]],
    ) -> bool:
        """Stores PII-free DLQ lifecycle events (enqueued/retried/deleted)."""
        if not self.enabled or not self.database_url:
            return False
        driver = self._load_driver()
        if driver is None:
            return False
        try:
            with driver.connect(self._libpq_url(), connect_timeout=2) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO dlq_audit_events (
                            task_id, trace_id, category, error_category,
                            action, retry_count, confidence, reasons
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            task_id,
                            trace_id,
                            category,
                            error_category,
                            action,
                            int(retry_count),
                            float(confidence),
                            list(reasons or []),
                        ),
                    )
                conn.commit()
            return True
        except Exception as exc:
            self._last_error = self._safe_error(exc)
            return False


audit_store = PostgresAuditStore()
