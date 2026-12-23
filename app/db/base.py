"""SQLAlchemy 2.x declarative base with deterministic constraint naming."""

from __future__ import annotations

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

# Explicit naming convention ensures reproducible Alembic upgrades and downgrades.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

V2_OWNED_TABLES = frozenset({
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
})

# Legacy tables from app/db_schema.sql — MUST NEVER be dropped or altered automatically.
LEGACY_PROTECTED_TABLES = frozenset({
    "request_audit_logs",
    "dlq_audit_events",
})


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
