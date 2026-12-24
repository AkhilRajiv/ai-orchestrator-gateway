"""Cryptographic primitives for Phase 2 identity, sessions, invites, and API keys.

Uses Argon2id (via ``argon2-cffi``) for passwords and SHA-256 + CSPRNG tokens
for high-entropy opaque secrets (sessions, CSRF tokens, invites, API keys).
Raw secrets are never logged or persisted in the database.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from typing import Any
from uuid import UUID

from app.config import settings

_API_KEY_PATTERN = re.compile(r"^aog_(live|test|dev)_([a-f0-9]{8})_([A-Za-z0-9_-]{32,128})$")
_SLUG_SANITIZE = re.compile(r"[^a-z0-9]+")

# Process-local ephemeral CSPRNG fallback used ONLY in development/test when CSRF_SECRET_KEY is unset.
# Staging/production fail closed at startup unless CSRF_SECRET_KEY (>=32 chars) is configured.
_EPHEMERAL_DEV_CSRF_KEY: bytes = secrets.token_bytes(32)

_password_hasher: Any = None
# Lazily computed valid Argon2id dummy hash for constant-time missing-user login checks
_dummy_password_hash: str | None = None


def _get_password_hasher() -> Any:
    global _password_hasher
    if _password_hasher is not None:
        return _password_hasher
    try:
        from argon2 import PasswordHasher, Type
    except ImportError as exc:
        raise RuntimeError(
            "argon2-cffi is required for password hashing. Install requirements-core.txt."
        ) from exc
    _password_hasher = PasswordHasher(
        time_cost=2,
        memory_cost=65536,  # 64 MiB
        parallelism=1,
        hash_len=32,
        salt_len=16,
        type=Type.ID,
    )
    return _password_hasher


def hash_password(password: str) -> str:
    """Hashes a plaintext password with Argon2id."""
    if not password or len(password) < 12:
        raise ValueError("Password must be at least 12 characters long.")
    return str(_get_password_hasher().hash(password))


def verify_password(password: str, password_hash: str) -> bool:
    """Verifies a plaintext password against an Argon2id hash without raising."""
    if not password or not password_hash:
        return False
    hasher = _get_password_hasher()
    try:
        return bool(hasher.verify(password_hash, password))
    except Exception:
        return False


def dummy_verify_password(password: str) -> None:
    """Runs an Argon2id verify against a dummy hash to equalize missing-user timing."""
    global _dummy_password_hash
    try:
        hasher = _get_password_hasher()
        if _dummy_password_hash is None:
            _dummy_password_hash = str(hasher.hash("dummy-timing-equalizer-secret-value"))
        try:
            hasher.verify(_dummy_password_hash, password or "invalid")
        except Exception:
            pass
    except RuntimeError:
        # Avoid crashing if argon2-cffi is absent in minimal offline tests
        return


def needs_password_rehash(password_hash: str) -> bool:
    try:
        return bool(_get_password_hasher().check_needs_rehash(password_hash))
    except Exception:
        return False


def sha256_hex(value: str) -> str:
    """Returns a 64-char lowercase SHA-256 hex digest."""
    return hashlib.sha256((value or "").encode("utf-8")).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest((a or "").encode("utf-8"), (b or "").encode("utf-8"))


def generate_opaque_token(nbytes: int = 32) -> tuple[str, str]:
    """Returns ``(raw_token, sha256_hash)`` for sessions, CSRF, or invites."""
    raw = secrets.token_urlsafe(nbytes)
    return raw, sha256_hex(raw)


def _get_csrf_hmac_key() -> bytes:
    configured = settings.CSRF_SECRET_KEY.strip()
    if configured:
        return configured.encode("utf-8")
    if settings.APP_ENV in ("staging", "production"):
        raise RuntimeError("CSRF_SECRET_KEY must be configured in staging/production.")
    return _EPHEMERAL_DEV_CSRF_KEY


def derive_session_csrf_token(session_id: UUID | str, session_csrf_hash: str) -> str:
    """Derives a stable, multi-tab-safe CSRF token bound strictly to one session.

    Computed as ``base64url(HMAC-SHA256(CSRF_SECRET_KEY, "aog-csrf-v1:{session_id}:{csrf_hash}"))``.
    - Multiple browser tabs reading ``GET /api/v1/auth/me`` receive the exact same token,
      eliminating cross-tab invalidation races.
    - Rotating or revoking the session changes ``session_id``/``csrf_hash`` or marks the row
      revoked in PostgreSQL, immediately invalidating the derived token.
    - Never exposes the session cookie secret or raw DB ``csrf_token_hash``.
    """
    msg = f"aog-csrf-v1:{session_id}:{session_csrf_hash}".encode("utf-8")
    digest = hmac.new(_get_csrf_hmac_key(), msg, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _api_key_env_tag() -> str:
    env = settings.APP_ENV.lower()
    if env == "production":
        return "live"
    if env == "test":
        return "test"
    return "dev"


def generate_api_key(env_tag: str | None = None) -> tuple[str, str, str]:
    """Generates a tenant-scoped API key.

    Format: ``aog_<env>_<8-hex-id-prefix>_<secret>``
    Returns: ``(raw_key, key_prefix, key_hash)``
      - ``raw_key`` is returned to the caller ONCE at creation and never stored.
      - ``key_prefix`` (e.g., ``aog_live_1a2b3c4d``) identifies the key safely in UI/logs.
      - ``key_hash`` is the SHA-256 hex digest stored in PostgreSQL.
    """
    tag = (env_tag or _api_key_env_tag()).lower()
    if tag not in ("live", "test", "dev"):
        raise ValueError("Invalid API key environment tag.")
    prefix_id = secrets.token_hex(4)
    secret_part = secrets.token_urlsafe(32)
    key_prefix = f"aog_{tag}_{prefix_id}"
    raw_key = f"{key_prefix}_{secret_part}"
    return raw_key, key_prefix, sha256_hex(raw_key)


def parse_api_key(raw_key: str) -> tuple[str, str] | None:
    """Validates key format and returns ``(key_prefix, key_hash)`` without logging raw key."""
    candidate = (raw_key or "").strip()
    match = _API_KEY_PATTERN.match(candidate)
    if not match:
        return None
    env_tag, prefix_id, _ = match.groups()
    return f"aog_{env_tag}_{prefix_id}", sha256_hex(candidate)


def make_personal_tenant_slug(email: str) -> str:
    """Generates a deterministic-prefix, collision-resistant tenant slug."""
    local = (email or "user").split("@", 1)[0].lower()
    base = _SLUG_SANITIZE.sub("-", local).strip("-")[:24] or "user"
    return f"{base}-{secrets.token_hex(4)}"


def cookie_security_flags() -> dict[str, Any]:
    """Returns HttpOnly/SameSite/Secure cookie attributes matching APP_ENV."""
    secure = True if settings.APP_ENV in ("staging", "production") else bool(settings.SESSION_COOKIE_SECURE)
    return {
        "httponly": True,
        "samesite": settings.SESSION_COOKIE_SAMESITE,
        "secure": secure,
        "path": "/",
    }
