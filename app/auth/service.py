"""Transactional async business logic for Phase 2 auth, invites, tenancy, RBAC, and API keys."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

from app.auth.context import (
    ALL_SCOPES,
    Permission,
    TenantContext,
    can_manage_target_role,
    has_permission,
)
from app.auth.security import (
    constant_time_equals,
    derive_session_csrf_token,
    dummy_verify_password,
    generate_api_key,
    generate_opaque_token,
    hash_password,
    make_personal_tenant_slug,
    parse_api_key,
    sha256_hex,
    verify_password,
)
from app.config import settings


class AuthError(Exception):
    """Domain error mapped cleanly to HTTP status codes by the router."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
        raise AuthError(422, "Invalid email address.")
    return cleaned


def _record_audit(
    db: Any,
    *,
    action: str,
    resource_type: str,
    outcome: str,
    tenant_id: UUID | None = None,
    actor_user_id: UUID | None = None,
    actor_api_key_id: UUID | None = None,
    resource_id: str | None = None,
    trace_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    from app.db.models import AuditEvent

    db.add(
        AuditEvent(
            tenant_id=tenant_id,
            actor_user_id=actor_user_id,
            actor_api_key_id=actor_api_key_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            trace_id=trace_id or None,
            details_json=details or {},
        )
    )


async def _create_session_row(
    db: Any,
    *,
    user_id: UUID,
    active_tenant_id: UUID,
    user_agent: str | None = None,
    client_ip: str | None = None,
) -> tuple[Any, str, str]:
    from app.db.models import Session as SessionModel

    raw_session, session_hash = generate_opaque_token(32)
    _, csrf_seed_hash = generate_opaque_token(32)
    now = _now()
    expires_at = now + timedelta(hours=settings.SESSION_IDLE_TTL_HOURS)
    ua_hash = sha256_hex(user_agent) if user_agent else None
    row = SessionModel(
        token_hash=session_hash,
        csrf_token_hash=csrf_seed_hash,
        user_id=user_id,
        active_tenant_id=active_tenant_id,
        user_agent_hash=ua_hash,
        ip_prefix=client_ip if client_ip and client_ip != "unknown" else None,
        expires_at=expires_at,
        last_seen_at=now,
    )
    db.add(row)
    await db.flush()
    derived_csrf = derive_session_csrf_token(row.id, row.csrf_token_hash)
    return row, raw_session, derived_csrf


async def accept_invite(
    db: Any,
    *,
    token: str,
    email: str,
    display_name: str,
    password: str,
    user_agent: str | None = None,
    client_ip: str | None = None,
    trace_id: str = "",
) -> dict[str, Any]:
    """Atomically redeems a single-use invite token and creates user + personal tenant (+ optional invited membership)."""
    from sqlalchemy import select, update
    from app.db.models import InviteToken, Tenant, TenantMembership, User, UserPreference

    norm_email = _normalize_email(email)
    try:
        pw_hash = hash_password(password)
    except ValueError as exc:
        raise AuthError(422, str(exc)) from exc

    now = _now()
    token_hash = sha256_hex(token.strip())

    # Atomic conditional UPDATE prevents race-condition double redemption
    stmt = (
        update(InviteToken)
        .where(
            InviteToken.token_hash == token_hash,
            InviteToken.used_at.is_(None),
            InviteToken.revoked_at.is_(None),
            InviteToken.expires_at > now,
        )
        .values(used_at=now)
        .returning(InviteToken)
    )
    invite = (await db.execute(stmt)).scalar_one_or_none()
    if invite is None:
        raise AuthError(400, "Invalid, expired, revoked, or already used invitation token.")

    if invite.email_hint and not constant_time_equals(invite.email_hint.lower(), norm_email):
        await db.rollback()
        raise AuthError(400, "Invitation token does not match the provided email address.")

    existing = (await db.execute(select(User.id).where(User.email == norm_email))).scalar_one_or_none()
    if existing is not None:
        await db.rollback()
        raise AuthError(409, "Unable to complete registration for the provided email.")

    user = User(
        email=norm_email,
        display_name=display_name.strip(),
        password_hash=pw_hash,
        is_platform_admin=bool(invite.grant_platform_admin),
        status="active",
    )
    db.add(user)
    await db.flush()

    # Every registered user always receives an isolated personal workspace
    personal_tenant = Tenant(
        slug=make_personal_tenant_slug(norm_email),
        name=f"{user.display_name}'s Workspace",
        tenant_type="personal",
        status="active",
    )
    db.add(personal_tenant)
    await db.flush()

    db.add(
        TenantMembership(
            tenant_id=personal_tenant.id,
            user_id=user.id,
            role="owner",
            status="active",
        )
    )
    db.add(UserPreference(tenant_id=personal_tenant.id))

    active_tenant = personal_tenant
    active_role = "owner"

    # If the invite targets an existing shared tenant, it MUST still be active
    if invite.tenant_id is not None:
        target_tenant = (
            await db.execute(
                select(Tenant).where(Tenant.id == invite.tenant_id, Tenant.status == "active")
            )
        ).scalar_one_or_none()
        if target_tenant is None:
            await db.rollback()
            raise AuthError(400, "Target workspace for this invitation is no longer active.")
        db.add(
            TenantMembership(
                tenant_id=target_tenant.id,
                user_id=user.id,
                role=invite.role,
                status="active",
            )
        )
        active_tenant = target_tenant
        active_role = invite.role

    invite.used_by_user_id = user.id
    session_row, raw_session, raw_csrf = await _create_session_row(
        db,
        user_id=user.id,
        active_tenant_id=active_tenant.id,
        user_agent=user_agent,
        client_ip=client_ip,
    )
    _record_audit(
        db,
        action="auth.invite_accepted",
        resource_type="user",
        resource_id=str(user.id),
        outcome="success",
        tenant_id=active_tenant.id,
        actor_user_id=user.id,
        trace_id=trace_id,
        details={"role": active_role, "joined_existing_tenant": invite.tenant_id is not None},
    )
    await db.commit()
    return {
        "user": user,
        "tenant": active_tenant,
        "role": active_role,
        "session": session_row,
        "raw_session_token": raw_session,
        "raw_csrf_token": raw_csrf,
    }


async def login_user(
    db: Any,
    *,
    email: str,
    password: str,
    prior_session_token: str | None = None,
    user_agent: str | None = None,
    client_ip: str | None = None,
    trace_id: str = "",
) -> dict[str, Any]:
    """Authenticates via Argon2id, equalizes timing on missing users, and rotates session tokens."""
    from sqlalchemy import select, update
    from app.db.models import Session as SessionModel, Tenant, TenantMembership, User

    norm_email = (email or "").strip().lower()
    user = (await db.execute(select(User).where(User.email == norm_email))).scalar_one_or_none()
    if user is None:
        dummy_verify_password(password)
        raise AuthError(401, "Invalid email or password.")

    if not verify_password(password, user.password_hash) or user.status != "active":
        _record_audit(
            db,
            action="auth.login",
            resource_type="user",
            resource_id=str(user.id),
            outcome="denied",
            actor_user_id=user.id,
            trace_id=trace_id,
        )
        await db.commit()
        raise AuthError(401, "Invalid email or password.")

    # Resolve active tenant membership (always from DB, never client-supplied)
    membership_row = (
        await db.execute(
            select(TenantMembership, Tenant)
            .join(Tenant, Tenant.id == TenantMembership.tenant_id)
            .where(
                TenantMembership.user_id == user.id,
                TenantMembership.status == "active",
                Tenant.status == "active",
            )
            .order_by(TenantMembership.created_at.asc())
        )
    ).first()
    if membership_row is None:
        raise AuthError(403, "No active workspace membership found.")
    membership, tenant = membership_row

    # Revoke prior session cookie on login to prevent session fixation
    if prior_session_token:
        prior_hash = sha256_hex(prior_session_token)
        await db.execute(
            update(SessionModel)
            .where(SessionModel.token_hash == prior_hash, SessionModel.revoked_at.is_(None))
            .values(revoked_at=_now())
        )

    session_row, raw_session, raw_csrf = await _create_session_row(
        db,
        user_id=user.id,
        active_tenant_id=tenant.id,
        user_agent=user_agent,
        client_ip=client_ip,
    )
    _record_audit(
        db,
        action="auth.login",
        resource_type="session",
        resource_id=str(session_row.id),
        outcome="success",
        tenant_id=tenant.id,
        actor_user_id=user.id,
        trace_id=trace_id,
    )
    await db.commit()
    return {
        "user": user,
        "tenant": tenant,
        "role": membership.role,
        "session": session_row,
        "raw_session_token": raw_session,
        "raw_csrf_token": raw_csrf,
    }


async def resolve_session_context(
    db: Any,
    *,
    raw_session_token: str,
    csrf_header: str | None = None,
    require_csrf: bool = False,
    request_id: str = "",
    trace_id: str = "",
) -> tuple[TenantContext, Any, Any] | None:
    """Resolves an opaque session cookie into an immutable TenantContext."""
    from sqlalchemy import select
    from app.db.models import Session as SessionModel, Tenant, TenantMembership, User

    if not raw_session_token:
        return None
    now = _now()
    token_hash = sha256_hex(raw_session_token)
    row = (
        await db.execute(
            select(SessionModel, User, Tenant, TenantMembership)
            .join(User, User.id == SessionModel.user_id)
            .join(Tenant, Tenant.id == SessionModel.active_tenant_id)
            .join(
                TenantMembership,
                (TenantMembership.tenant_id == SessionModel.active_tenant_id)
                & (TenantMembership.user_id == SessionModel.user_id),
            )
            .where(
                SessionModel.token_hash == token_hash,
                SessionModel.revoked_at.is_(None),
                SessionModel.expires_at > now,
                User.status == "active",
                Tenant.status == "active",
                TenantMembership.status == "active",
            )
        )
    ).first()
    if row is None:
        return None
    session_row, user, tenant, membership = row

    if require_csrf:
        expected_csrf = derive_session_csrf_token(session_row.id, session_row.csrf_token_hash)
        if not csrf_header or not constant_time_equals(csrf_header.strip(), expected_csrf):
            raise AuthError(403, "Missing or invalid CSRF token.")

    # Slide last_seen lazily (avoid excessive DB writes)
    if (now - session_row.last_seen_at).total_seconds() >= 60:
        session_row.last_seen_at = now
        await db.commit()

    ctx = TenantContext(
        user_id=user.id,
        tenant_id=tenant.id,
        role=membership.role,
        is_platform_admin=bool(user.is_platform_admin),
        auth_type="session",
        scopes=ALL_SCOPES if user.is_platform_admin else (ALL_SCOPES - {"admin:read", "admin:write"}),
        session_id=session_row.id,
        request_id=request_id,
        trace_id=trace_id,
    )
    return ctx, user, tenant


async def resolve_api_key_context(
    db: Any,
    *,
    raw_api_key: str,
    request_id: str = "",
    trace_id: str = "",
) -> tuple[TenantContext, Any, Any] | None:
    """Resolves a bearer API key into a tenant-bound TenantContext (hash lookup only)."""
    from sqlalchemy import select
    from app.db.models import ApiKey, Tenant, TenantMembership, User

    parsed = parse_api_key(raw_api_key)
    if parsed is None:
        return None
    key_prefix, key_hash = parsed
    now = _now()
    row = (
        await db.execute(
            select(ApiKey, Tenant)
            .join(Tenant, Tenant.id == ApiKey.tenant_id)
            .where(
                ApiKey.key_prefix == key_prefix,
                ApiKey.key_hash == key_hash,
                ApiKey.revoked_at.is_(None),
                Tenant.status == "active",
            )
        )
    ).first()
    if row is None:
        return None
    key_row, tenant = row
    if key_row.expires_at is not None and key_row.expires_at <= now:
        return None

    # Resolve role/admin flags from creator's active membership.
    # If the creator was suspended or removed from the tenant, revoke effective access (fail closed).
    role = "member"
    is_admin = False
    actor_user = None
    if key_row.created_by_user_id is not None:
        mem = (
            await db.execute(
                select(TenantMembership, User)
                .join(User, User.id == TenantMembership.user_id)
                .where(
                    TenantMembership.tenant_id == tenant.id,
                    TenantMembership.user_id == key_row.created_by_user_id,
                    TenantMembership.status == "active",
                    User.status == "active",
                )
            )
        ).first()
        if mem is None:
            return None
        role = mem[0].role
        actor_user = mem[1]
        is_admin = bool(actor_user.is_platform_admin)

    # Debounced last_used_at update to minimize write amplification
    if (
        key_row.last_used_at is None
        or (now - key_row.last_used_at).total_seconds() >= settings.API_KEY_LAST_USED_DEBOUNCE_SECONDS
    ):
        key_row.last_used_at = now
        await db.commit()

    ctx = TenantContext(
        user_id=key_row.created_by_user_id or tenant.id,
        tenant_id=tenant.id,
        role=role,
        is_platform_admin=is_admin,
        auth_type="api_key",
        scopes=frozenset(key_row.scopes or []),
        api_key_id=key_row.id,
        request_id=request_id,
        trace_id=trace_id,
    )
    return ctx, actor_user, tenant


async def issue_session_csrf_token(db: Any, *, ctx: TenantContext) -> str | None:
    """Returns the multi-tab-safe derived CSRF token bound to the active session.

    Re-checks ``revoked_at IS NULL AND expires_at > now`` in PostgreSQL so revoked or
    expired sessions can never recover a CSRF token. Does NOT overwrite the DB hash,
    so multiple open browser tabs calling ``GET /api/v1/auth/me`` stay synchronized
    instead of invalidating each other.
    Returns ``None`` for API-key requests or non-session contexts.
    """
    from sqlalchemy import select
    from app.db.models import Session as SessionModel

    if ctx.auth_type != "session" or ctx.session_id is None:
        return None
    now = _now()
    row = (
        await db.execute(
            select(SessionModel.id, SessionModel.csrf_token_hash).where(
                SessionModel.id == ctx.session_id,
                SessionModel.user_id == ctx.user_id,
                SessionModel.revoked_at.is_(None),
                SessionModel.expires_at > now,
            )
        )
    ).first()
    if row is None:
        raise AuthError(401, "Session is no longer active.")
    return derive_session_csrf_token(row[0], row[1])


async def rotate_csrf_token(db: Any, *, ctx: TenantContext) -> str | None:
    """Explicitly rotates the session's CSRF seed (e.g., manual security reset).

    Not called by ``GET /api/v1/auth/me`` so concurrent browser tabs do not race.
    """
    from sqlalchemy import update
    from app.db.models import Session as SessionModel

    if ctx.auth_type != "session" or ctx.session_id is None:
        return None
    _, new_seed_hash = generate_opaque_token(32)
    now = _now()
    row = (
        await db.execute(
            update(SessionModel)
            .where(
                SessionModel.id == ctx.session_id,
                SessionModel.user_id == ctx.user_id,
                SessionModel.revoked_at.is_(None),
                SessionModel.expires_at > now,
            )
            .values(csrf_token_hash=new_seed_hash)
            .returning(SessionModel.id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise AuthError(401, "Session is no longer active.")
    await db.commit()
    return derive_session_csrf_token(row, new_seed_hash)


async def revoke_session(db: Any, *, ctx: TenantContext) -> None:
    from sqlalchemy import update
    from app.db.models import Session as SessionModel

    if ctx.session_id is None:
        return
    await db.execute(
        update(SessionModel)
        .where(SessionModel.id == ctx.session_id, SessionModel.user_id == ctx.user_id)
        .values(revoked_at=_now())
    )
    _record_audit(
        db,
        action="auth.logout",
        resource_type="session",
        resource_id=str(ctx.session_id),
        outcome="success",
        tenant_id=ctx.tenant_id,
        actor_user_id=ctx.user_id,
        trace_id=ctx.trace_id,
    )
    await db.commit()


# --- Invitations ---

async def create_invite(
    db: Any,
    *,
    ctx: TenantContext,
    email_hint: str | None,
    role: str,
    join_current_tenant: bool,
    expires_in_hours: int | None,
    grant_platform_admin: bool,
) -> tuple[Any, str]:
    from app.db.models import InviteToken

    if not has_permission(ctx, Permission.INVITE_MANAGE):
        raise AuthError(403, "Insufficient permissions to create invitations.")
    if grant_platform_admin and not ctx.is_platform_admin:
        raise AuthError(403, "Only platform admins may grant platform admin privileges.")
    if not join_current_tenant and not ctx.is_platform_admin:
        raise AuthError(403, "Only platform admins may create standalone workspace invites.")
    if role == "owner" and ctx.role != "owner" and not ctx.is_platform_admin:
        raise AuthError(403, "Only owners may invite another owner.")

    raw_token, token_hash = generate_opaque_token(32)
    ttl_hours = expires_in_hours or settings.INVITE_TTL_HOURS
    invite = InviteToken(
        token_hash=token_hash,
        email_hint=_normalize_email(email_hint) if email_hint else None,
        tenant_id=ctx.tenant_id if join_current_tenant else None,
        role=role,
        created_by_user_id=ctx.user_id,
        grant_platform_admin=bool(grant_platform_admin),
        expires_at=_now() + timedelta(hours=ttl_hours),
    )
    db.add(invite)
    await db.flush()
    _record_audit(
        db,
        action="invite.created",
        resource_type="invite",
        resource_id=str(invite.id),
        outcome="success",
        tenant_id=ctx.tenant_id,
        actor_user_id=ctx.user_id,
        actor_api_key_id=ctx.api_key_id,
        trace_id=ctx.trace_id,
        details={"role": role, "join_current_tenant": join_current_tenant},
    )
    await db.commit()
    return invite, raw_token


async def list_invites(db: Any, *, ctx: TenantContext) -> list[Any]:
    from sqlalchemy import select
    from app.db.models import InviteToken

    if not has_permission(ctx, Permission.INVITE_MANAGE):
        raise AuthError(403, "Insufficient permissions to list invitations.")
    stmt = (
        select(InviteToken)
        .where(InviteToken.tenant_id == ctx.tenant_id)
        .order_by(InviteToken.created_at.desc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def revoke_invite(db: Any, *, ctx: TenantContext, invite_id: UUID) -> Any:
    from sqlalchemy import select
    from app.db.models import InviteToken

    if not has_permission(ctx, Permission.INVITE_MANAGE):
        raise AuthError(403, "Insufficient permissions to revoke invitations.")
    invite = (
        await db.execute(
            select(InviteToken).where(
                InviteToken.id == invite_id,
                InviteToken.tenant_id == ctx.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if invite is None:
        raise AuthError(404, "Invitation not found.")
    if invite.used_at is not None:
        raise AuthError(409, "Cannot revoke an already redeemed invitation.")
    invite.revoked_at = _now()
    _record_audit(
        db,
        action="invite.revoked",
        resource_type="invite",
        resource_id=str(invite.id),
        outcome="success",
        tenant_id=ctx.tenant_id,
        actor_user_id=ctx.user_id,
        actor_api_key_id=ctx.api_key_id,
        trace_id=ctx.trace_id,
    )
    await db.commit()
    return invite


# --- Tenant Memberships (RBAC + Last-Owner Protection) ---

async def list_members(db: Any, *, ctx: TenantContext) -> list[tuple[Any, Any]]:
    from sqlalchemy import select
    from app.db.models import TenantMembership, User

    if not has_permission(ctx, Permission.MEMBER_READ):
        raise AuthError(403, "Insufficient permissions to view workspace members.")
    stmt = (
        select(TenantMembership, User)
        .join(User, User.id == TenantMembership.user_id)
        .where(TenantMembership.tenant_id == ctx.tenant_id)
        .order_by(TenantMembership.created_at.asc())
    )
    return list((await db.execute(stmt)).all())


async def update_member_role(
    db: Any, *, ctx: TenantContext, member_id: UUID, new_role: str
) -> tuple[Any, Any]:
    from sqlalchemy import select
    from app.db.models import TenantMembership, User

    if not has_permission(ctx, Permission.MEMBER_MANAGE):
        raise AuthError(403, "Insufficient permissions to manage workspace members.")

    row = (
        await db.execute(
            select(TenantMembership, User)
            .join(User, User.id == TenantMembership.user_id)
            .where(
                TenantMembership.id == member_id,
                TenantMembership.tenant_id == ctx.tenant_id,
                TenantMembership.status == "active",
            )
            .with_for_update()
        )
    ).first()
    if row is None:
        raise AuthError(404, "Member not found.")
    member, user = row

    if not can_manage_target_role(ctx.role, member.role, new_role):
        raise AuthError(403, "Insufficient role privileges for the requested membership change.")

    if member.role == "owner" and new_role != "owner":
        owners = (
            await db.execute(
                select(TenantMembership.id)
                .where(
                    TenantMembership.tenant_id == ctx.tenant_id,
                    TenantMembership.role == "owner",
                    TenantMembership.status == "active",
                )
                .with_for_update()
            )
        ).scalars().all()
        if len(owners) <= 1:
            raise AuthError(409, "Cannot demote the last active owner of a workspace.")

    prev_role = member.role
    member.role = new_role
    _record_audit(
        db,
        action="member.role_updated",
        resource_type="tenant_membership",
        resource_id=str(member.id),
        outcome="success",
        tenant_id=ctx.tenant_id,
        actor_user_id=ctx.user_id,
        actor_api_key_id=ctx.api_key_id,
        trace_id=ctx.trace_id,
        details={"prev_role": prev_role, "new_role": new_role},
    )
    await db.commit()
    return member, user


async def remove_member(db: Any, *, ctx: TenantContext, member_id: UUID) -> None:
    from sqlalchemy import select
    from app.db.models import TenantMembership

    if not has_permission(ctx, Permission.MEMBER_MANAGE):
        raise AuthError(403, "Insufficient permissions to remove workspace members.")

    member = (
        await db.execute(
            select(TenantMembership)
            .where(
                TenantMembership.id == member_id,
                TenantMembership.tenant_id == ctx.tenant_id,
                TenantMembership.status == "active",
            )
            .with_for_update()
        )
    ).scalar_one_or_none()
    if member is None:
        raise AuthError(404, "Member not found.")

    if not can_manage_target_role(ctx.role, member.role):
        raise AuthError(403, "Insufficient role privileges to remove this member.")

    if member.role == "owner":
        owners = (
            await db.execute(
                select(TenantMembership.id)
                .where(
                    TenantMembership.tenant_id == ctx.tenant_id,
                    TenantMembership.role == "owner",
                    TenantMembership.status == "active",
                )
                .with_for_update()
            )
        ).scalars().all()
        if len(owners) <= 1:
            raise AuthError(409, "Cannot remove the last active owner of a workspace.")

    member.status = "revoked"
    _record_audit(
        db,
        action="member.removed",
        resource_type="tenant_membership",
        resource_id=str(member.id),
        outcome="success",
        tenant_id=ctx.tenant_id,
        actor_user_id=ctx.user_id,
        actor_api_key_id=ctx.api_key_id,
        trace_id=ctx.trace_id,
    )
    await db.commit()


# --- Scoped API Keys ---

def validate_requested_scopes(
    scopes: list[str],
    *,
    is_platform_admin: bool,
    caller_scopes: frozenset[str] | None = None,
) -> list[str]:
    clean = sorted({str(s).strip() for s in scopes if str(s).strip()})
    if not clean:
        raise AuthError(422, "At least one API key scope is required.")
    invalid = [s for s in clean if s not in ALL_SCOPES]
    if invalid:
        raise AuthError(422, f"Unsupported scope(s): {', '.join(invalid)}")
    if ({"admin:read", "admin:write"} & set(clean)) and not is_platform_admin:
        raise AuthError(403, "Only platform admins may create keys with admin scopes.")
    if caller_scopes is not None:
        disallowed = [s for s in clean if s not in caller_scopes]
        if disallowed:
            raise AuthError(
                403,
                f"Cannot grant scope(s) not held by the calling API key: {', '.join(disallowed)}",
            )
    return clean


async def create_api_key(
    db: Any,
    *,
    ctx: TenantContext,
    label: str,
    scopes: list[str],
    expires_in_days: int | None,
    rpm_override: int | None,
) -> tuple[Any, str]:
    from app.db.models import ApiKey

    if not has_permission(ctx, Permission.KEY_MANAGE):
        raise AuthError(403, "Insufficient permissions to create API keys.")
    valid_scopes = validate_requested_scopes(
        scopes,
        is_platform_admin=ctx.is_platform_admin,
        caller_scopes=ctx.scopes if ctx.auth_type == "api_key" else None,
    )

    raw_key, key_prefix, key_hash = generate_api_key()
    expires_at = _now() + timedelta(days=expires_in_days) if expires_in_days else None
    key_row = ApiKey(
        tenant_id=ctx.tenant_id,
        created_by_user_id=ctx.user_id,
        label=label.strip(),
        key_prefix=key_prefix,
        key_hash=key_hash,
        scopes=valid_scopes,
        rpm_override=rpm_override,
        expires_at=expires_at,
    )
    db.add(key_row)
    await db.flush()
    _record_audit(
        db,
        action="api_key.created",
        resource_type="api_key",
        resource_id=str(key_row.id),
        outcome="success",
        tenant_id=ctx.tenant_id,
        actor_user_id=ctx.user_id,
        actor_api_key_id=ctx.api_key_id,
        trace_id=ctx.trace_id,
        details={"key_prefix": key_prefix, "scopes": valid_scopes},
    )
    await db.commit()
    return key_row, raw_key


async def list_api_keys(db: Any, *, ctx: TenantContext) -> list[Any]:
    from sqlalchemy import select
    from app.db.models import ApiKey

    if not has_permission(ctx, Permission.KEY_MANAGE):
        raise AuthError(403, "Insufficient permissions to list API keys.")
    stmt = (
        select(ApiKey)
        .where(ApiKey.tenant_id == ctx.tenant_id)
        .order_by(ApiKey.created_at.desc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def get_api_key(db: Any, *, ctx: TenantContext, key_id: UUID) -> Any:
    from sqlalchemy import select
    from app.db.models import ApiKey

    if not has_permission(ctx, Permission.KEY_MANAGE):
        raise AuthError(403, "Insufficient permissions to inspect API keys.")
    key_row = (
        await db.execute(
            select(ApiKey).where(ApiKey.id == key_id, ApiKey.tenant_id == ctx.tenant_id)
        )
    ).scalar_one_or_none()
    if key_row is None:
        raise AuthError(404, "API key not found.")
    return key_row


async def revoke_api_key(db: Any, *, ctx: TenantContext, key_id: UUID) -> Any:
    key_row = await get_api_key(db, ctx=ctx, key_id=key_id)
    if key_row.revoked_at is None:
        key_row.revoked_at = _now()
        _record_audit(
            db,
            action="api_key.revoked",
            resource_type="api_key",
            resource_id=str(key_row.id),
            outcome="success",
            tenant_id=ctx.tenant_id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            trace_id=ctx.trace_id,
            details={"key_prefix": key_row.key_prefix},
        )
        await db.commit()
    return key_row


# --- User Profile ---

async def get_profile(db: Any, *, ctx: TenantContext) -> Any:
    from sqlalchemy import select
    from app.db.models import User

    user = (await db.execute(select(User).where(User.id == ctx.user_id))).scalar_one_or_none()
    if user is None:
        raise AuthError(404, "User not found.")
    return user


async def update_profile(db: Any, *, ctx: TenantContext, display_name: str) -> Any:
    user = await get_profile(db, ctx=ctx)
    user.display_name = display_name.strip()
    _record_audit(
        db,
        action="profile.updated",
        resource_type="user",
        resource_id=str(user.id),
        outcome="success",
        tenant_id=ctx.tenant_id,
        actor_user_id=ctx.user_id,
        trace_id=ctx.trace_id,
    )
    await db.commit()
    return user
