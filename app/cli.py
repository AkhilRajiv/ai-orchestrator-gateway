"""Operator-only CLI for secure initial administrator bootstrap and invite issuance.

Security guarantees:
- Never accepts passwords via command-line arguments (avoids shell history / ps leaks).
- Reads passwords interactively via getpass or from stdin (--password-stdin).
- Uses a PostgreSQL transaction-scoped advisory lock to prevent concurrent double-bootstrap.
- Refuses to bootstrap if ANY platform administrator already exists.
- Never logs or persists raw passwords or raw invite tokens.

Usage:
    python -m app.cli bootstrap-admin --email admin@example.com --display-name "Platform Admin"
    printf '%s\\n' "$INIT_PW" | python -m app.cli bootstrap-admin --email admin@example.com --display-name "Platform Admin" --password-stdin
    python -m app.cli create-invite --email user@example.com --role member --expires-hours 168
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import sys
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

from app.auth.security import (
    generate_opaque_token,
    hash_password,
    make_personal_tenant_slug,
)
from app.config import settings
from app.db.session import dispose_db_engine, get_session_factory

# Stable 64-bit advisory lock ID dedicated to initial administrator bootstrap
BOOTSTRAP_ADVISORY_LOCK_ID = 7249103821042026


class BootstrapError(Exception):
    """Expected operator-facing error raised by CLI commands."""


def _normalize_email(raw: str) -> str:
    cleaned = (raw or "").strip().lower()
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
        raise BootstrapError("Invalid email address.")
    return cleaned


def _read_password(*, from_stdin: bool) -> str:
    if from_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    else:
        password = getpass.getpass("Initial admin password (min 12 chars): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            raise BootstrapError("Passwords do not match.")
    if len(password) < 12:
        raise BootstrapError("Password must be at least 12 characters long.")
    return password


async def bootstrap_first_admin(
    db: Any,
    *,
    email: str,
    display_name: str,
    password: str,
) -> dict[str, Any]:
    """Atomically creates the first platform administrator and personal workspace.

    Race-safe via ``pg_advisory_xact_lock`` inside a single DB transaction.
    Raises ``BootstrapError`` if any platform admin already exists.
    """
    from sqlalchemy import select, text
    from app.db.models import AuditEvent, Tenant, TenantMembership, User, UserPreference

    norm_email = _normalize_email(email)
    clean_name = (display_name or "").strip()
    if not clean_name:
        raise BootstrapError("Display name must not be empty.")
    try:
        pw_hash = hash_password(password)
    except ValueError as exc:
        raise BootstrapError(str(exc)) from exc

    # Serialize concurrent bootstrap invocations on PostgreSQL
    await db.execute(
        text("SELECT pg_advisory_xact_lock(:lock_id)"),
        {"lock_id": BOOTSTRAP_ADVISORY_LOCK_ID},
    )

    existing_admin = (
        await db.execute(
            select(User.id).where(User.is_platform_admin.is_(True)).limit(1)
        )
    ).scalar_one_or_none()
    if existing_admin is not None:
        await db.rollback()
        raise BootstrapError(
            "Bootstrap already completed: a platform administrator already exists."
        )

    existing_email = (
        await db.execute(select(User.id).where(User.email == norm_email).limit(1))
    ).scalar_one_or_none()
    if existing_email is not None:
        await db.rollback()
        raise BootstrapError("A user with this email address already exists.")

    user = User(
        email=norm_email,
        display_name=clean_name,
        password_hash=pw_hash,
        is_platform_admin=True,
        status="active",
    )
    db.add(user)
    await db.flush()

    tenant = Tenant(
        slug=make_personal_tenant_slug(norm_email),
        name=f"{clean_name}'s Workspace",
        tenant_type="personal",
        status="active",
    )
    db.add(tenant)
    await db.flush()

    db.add(
        TenantMembership(
            tenant_id=tenant.id,
            user_id=user.id,
            role="owner",
            status="active",
        )
    )
    db.add(UserPreference(tenant_id=tenant.id))
    db.add(
        AuditEvent(
            tenant_id=tenant.id,
            actor_user_id=user.id,
            action="system.admin_bootstrapped",
            resource_type="user",
            resource_id=str(user.id),
            outcome="success",
            details_json={"bootstrap_method": "cli"},
        )
    )
    await db.commit()
    return {"user_id": user.id, "tenant_id": tenant.id, "email": user.email}


async def issue_operator_invite(
    db: Any,
    *,
    email_hint: str | None,
    role: str,
    tenant_id: UUID | None,
    grant_platform_admin: bool,
    expires_hours: int,
) -> dict[str, Any]:
    """Creates a single-use invite token directly via the operator CLI."""
    from sqlalchemy import select
    from app.db.models import AuditEvent, InviteToken, Tenant

    if role not in ("owner", "admin", "member"):
        raise BootstrapError("Role must be one of: owner, admin, member.")
    if expires_hours < 1 or expires_hours > 24 * 30:
        raise BootstrapError("expires-hours must be between 1 and 720.")

    norm_hint = _normalize_email(email_hint) if email_hint else None
    if tenant_id is not None:
        target = (
            await db.execute(
                select(Tenant.id).where(Tenant.id == tenant_id, Tenant.status == "active")
            )
        ).scalar_one_or_none()
        if target is None:
            raise BootstrapError("Target tenant not found or inactive.")

    raw_token, token_hash = generate_opaque_token(32)
    expires_at = datetime.now(timezone.utc) + timedelta(hours=expires_hours)
    invite = InviteToken(
        token_hash=token_hash,
        email_hint=norm_hint,
        tenant_id=tenant_id,
        role=role,
        grant_platform_admin=bool(grant_platform_admin),
        expires_at=expires_at,
    )
    db.add(invite)
    await db.flush()
    db.add(
        AuditEvent(
            tenant_id=tenant_id,
            action="invite.operator_created",
            resource_type="invite",
            resource_id=str(invite.id),
            outcome="success",
            details_json={"role": role, "grant_platform_admin": bool(grant_platform_admin)},
        )
    )
    await db.commit()
    return {
        "invite_id": invite.id,
        "token": raw_token,
        "expires_at": expires_at.isoformat(),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Universal AI Response Orchestrator operator CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser(
        "bootstrap-admin",
        help="Create the initial platform administrator on a fresh deployment.",
    )
    p_boot.add_argument("--email", required=True, help="Administrator email address.")
    p_boot.add_argument("--display-name", required=True, help="Administrator display name.")
    p_boot.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read password from the first line of stdin instead of interactive prompt.",
    )

    p_inv = sub.add_parser(
        "create-invite",
        help="Issue a single-use invitation token (prints token once to stdout).",
    )
    p_inv.add_argument("--email", default=None, help="Optional email address hint to bind the invite.")
    p_inv.add_argument("--role", default="member", choices=("owner", "admin", "member"))
    p_inv.add_argument("--tenant-id", default=None, help="Optional active tenant UUID to join.")
    p_inv.add_argument("--admin", action="store_true", help="Grant platform administrator privileges.")
    p_inv.add_argument(
        "--expires-hours",
        type=int,
        default=settings.INVITE_TTL_HOURS,
        help="Token validity window in hours (1-720).",
    )
    return parser


async def _run(args: argparse.Namespace) -> int:
    factory = get_session_factory()
    try:
        async with factory() as db:
            if args.command == "bootstrap-admin":
                password = _read_password(from_stdin=bool(args.password_stdin))
                result = await bootstrap_first_admin(
                    db,
                    email=args.email,
                    display_name=args.display_name,
                    password=password,
                )
                print(
                    f"Bootstrap complete. user_id={result['user_id']} "
                    f"tenant_id={result['tenant_id']} email={result['email']}"
                )
                return 0

            if args.command == "create-invite":
                tid = UUID(args.tenant_id) if args.tenant_id else None
                result = await issue_operator_invite(
                    db,
                    email_hint=args.email,
                    role=args.role,
                    tenant_id=tid,
                    grant_platform_admin=bool(args.admin),
                    expires_hours=args.expires_hours,
                )
                print(f"invite_id={result['invite_id']} expires_at={result['expires_at']}")
                print(f"token={result['token']}")
                return 0
    finally:
        await dispose_db_engine()
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if sys.platform == "win32":
            # psycopg async mode requires SelectorEventLoop on Windows.
            return asyncio.run(_run(args), loop_factory=asyncio.SelectorEventLoop)
        return asyncio.run(_run(args))
    except BootstrapError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
