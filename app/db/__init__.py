"""V2 authoritative PostgreSQL database package (SQLAlchemy 2.x async).

Coexists safely alongside the untouched legacy ``app.database`` adapter and
``app/db_schema.sql``. Importing this package never opens database connections
and degrades cleanly if optional SQLAlchemy/driver packages are not installed yet.
"""

from app.db.session import (
    check_postgres_health,
    dispose_db_engine,
    get_async_engine,
    get_db_session,
    get_session_factory,
    normalize_database_url,
    redact_database_url,
)

__all__ = [
    "check_postgres_health",
    "dispose_db_engine",
    "get_async_engine",
    "get_db_session",
    "get_session_factory",
    "normalize_database_url",
    "redact_database_url",
]
