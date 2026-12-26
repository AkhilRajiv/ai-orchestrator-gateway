"""Async SQLAlchemy 2.x engine, connection pool, session factory, and health probe.

Designed so importing this module performs zero network I/O and works even before
SQLAlchemy / async PostgreSQL drivers are installed in the virtual environment.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from app.config import settings

_engine: Any = None
_session_factory: Any = None
_engine_url: str | None = None


def normalize_database_url(raw_url: str, preferred_async_driver: str = "psycopg") -> str:
    """Normalizes a PostgreSQL URL for SQLAlchemy 2.x async execution.

    - ``postgresql://...`` or ``postgres://...`` -> ``postgresql+<driver>://...``
    - Preserves explicit async driver URLs such as ``postgresql+psycopg://`` or
      ``postgresql+asyncpg://``.
    - Returns ``""`` unchanged when empty.
    """
    url = (raw_url or "").strip()
    if not url:
        return ""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return f"postgresql+{preferred_async_driver}://" + url[len("postgresql://"):]
    return url


def redact_database_url(raw_url: str) -> str:
    """Strips credentials from a database URL before logging or returning diagnostics."""
    url = (raw_url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        if parts.password is None and parts.username is None:
            return url
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        netloc = f"***@{host}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        return "<redacted>"


def _detect_driver_package(async_url: str) -> str:
    if "+asyncpg" in async_url:
        return "asyncpg"
    return "psycopg"


def _check_dependencies(async_url: str) -> tuple[bool, str | None]:
    try:
        __import__("sqlalchemy.ext.asyncio")
    except ImportError:
        return False, "SQLAlchemy 2.x is not installed in the active environment."

    driver_pkg = _detect_driver_package(async_url)
    try:
        __import__(driver_pkg)
    except ImportError:
        return False, f"Async PostgreSQL driver '{driver_pkg}' is not installed."

    return True, None


def get_async_engine(database_url: str | None = None) -> Any:
    """Returns a singleton pooled AsyncEngine, initializing lazily on first call."""
    global _engine, _session_factory, _engine_url

    raw_url = settings.DATABASE_URL if database_url is None else database_url
    async_url = normalize_database_url(raw_url)
    if not async_url:
        raise RuntimeError("DATABASE_URL is not configured.")

    if _engine is not None and _engine_url == async_url:
        return _engine

    ok, err = _check_dependencies(async_url)
    if not ok:
        raise RuntimeError(err)

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    _engine = create_async_engine(
        async_url,
        echo=settings.DATABASE_ECHO,
        pool_size=settings.DATABASE_POOL_SIZE,
        max_overflow=settings.DATABASE_MAX_OVERFLOW,
        pool_timeout=settings.DATABASE_POOL_TIMEOUT,
        pool_pre_ping=True,
        pool_recycle=1800,
    )
    _session_factory = async_sessionmaker(
        bind=_engine,
        expire_on_commit=False,
        autoflush=False,
    )
    _engine_url = async_url
    return _engine


def get_session_factory(database_url: str | None = None) -> Any:
    """Returns the async_sessionmaker bound to the pooled AsyncEngine."""
    get_async_engine(database_url=database_url)
    return _session_factory


async def get_db_session() -> AsyncIterator[Any]:
    """FastAPI dependency yielding an async SQLAlchemy session.

    Maps unconfigured database / missing-driver ``RuntimeError`` to HTTP ``503``
    so auth and management routes fail cleanly instead of returning ``500``.
    """
    from fastapi import HTTPException

    try:
        factory = get_session_factory()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Database/authentication store is unavailable.",
        ) from exc
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def dispose_db_engine() -> None:
    """Gracefully disposes the pooled AsyncEngine during shutdown."""
    global _engine, _session_factory, _engine_url
    if _engine is not None:
        try:
            await _engine.dispose()
        finally:
            _engine = None
            _session_factory = None
            _engine_url = None


async def check_postgres_health(
    *,
    enabled: bool | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Non-blocking async PostgreSQL readiness probe (never exposes credentials)."""
    is_enabled = settings.POSTGRES_ENABLED if enabled is None else enabled
    raw_url = settings.DATABASE_URL if database_url is None else database_url

    if not is_enabled:
        return {
            "status": "disabled",
            "required": False,
            "configured": bool(raw_url),
            "detail": "POSTGRES_ENABLED=false; V2 PostgreSQL store is inactive.",
        }

    async_url = normalize_database_url(raw_url)
    if not async_url:
        return {
            "status": "unconfigured",
            "required": True,
            "configured": False,
            "detail": "POSTGRES_ENABLED=true but DATABASE_URL is empty.",
        }

    ok, err = _check_dependencies(async_url)
    if not ok:
        return {
            "status": "driver_missing",
            "required": True,
            "configured": True,
            "driver": _detect_driver_package(async_url),
            "detail": err,
        }

    try:
        from sqlalchemy import text

        engine = get_async_engine(database_url=raw_url)
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return {
            "status": "connected",
            "required": True,
            "configured": True,
            "driver": _detect_driver_package(async_url),
            "target": redact_database_url(async_url),
        }
    except Exception as exc:
        return {
            "status": "disconnected",
            "required": True,
            "configured": True,
            "driver": _detect_driver_package(async_url),
            "detail": str(exc)[:160],
        }
