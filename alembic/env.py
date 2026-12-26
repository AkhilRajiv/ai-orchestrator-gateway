"""Alembic migration environment for Architecture V2 (PostgreSQL async/offline).

Strict safety guard: ``include_object`` restricts Alembic strictly to
``V2_OWNED_TABLES`` so legacy prototype tables (``request_audit_logs``,
``dlq_audit_events``) are never altered or dropped automatically.
"""

from __future__ import annotations

import asyncio
import sys
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.config import settings
from app.db.base import LEGACY_PROTECTED_TABLES, V2_OWNED_TABLES, Base
from app.db import models as _models  # noqa: F401  (registers all ORM metadata)
from app.db.session import normalize_database_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def include_object(object_, name, type_, reflected, compare_to):
    """Prevents Alembic from touching legacy prototype or unrelated tables."""
    _ = (reflected, compare_to)
    if type_ == "table":
        if name in LEGACY_PROTECTED_TABLES:
            return False
        return name in V2_OWNED_TABLES
    parent_table = getattr(object_, "table", None)
    if parent_table is not None:
        if parent_table.name in LEGACY_PROTECTED_TABLES:
            return False
        return parent_table.name in V2_OWNED_TABLES
    return True


def _get_url() -> str:
    configured = config.get_main_option("sqlalchemy.url") or ""
    raw = configured.strip() or settings.DATABASE_URL
    url = normalize_database_url(raw)
    if not url:
        raise RuntimeError(
            "DATABASE_URL must be configured (via environment or -x db_url=...) to run Alembic."
        )
    return url


def run_migrations_offline() -> None:
    url = _get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=include_object,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    cfg = config.get_section(config.config_ini_section, {})
    cfg["sqlalchemy.url"] = _get_url()
    connectable = async_engine_from_config(
        cfg,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    if sys.platform == "win32":
        # psycopg async mode requires SelectorEventLoop on Windows (incompatible with ProactorEventLoop).
        asyncio.run(run_async_migrations(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
