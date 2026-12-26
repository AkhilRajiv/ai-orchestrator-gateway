"""SSRF-safe base URL validation and strict secret_env_ref resolution (Phase 3.3.2).

Performs zero DNS lookups or network requests during validation.
NOTE (DNS-rebinding limitation): Static URL validation blocks literal loopback,
private, link-local, CGNAT, multicast, unspecified, reserved IPs, alternate IPv4
encodings, and localhost variants. A public hostname that later resolves via DNS
to a private IP at connect time must additionally be restricted via container/network
egress firewalling or an IP-pinned transport in production.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from collections.abc import Collection
from urllib.parse import urlsplit

# Strict allowlist of environment variable names permitted for provider_configs.secret_env_ref.
# Arbitrary env var names (e.g. DATABASE_URL, CSRF_SECRET_KEY, ADMIN_API_KEY) are ALWAYS rejected.
DEFAULT_ALLOWED_SECRET_ENV_REFS: frozenset[str] = frozenset({
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "CEREBRAS_API_KEY",
    "DEEPSEEK_API_KEY",
    "LOCAL_WORKER_API_KEY",
})

_ENV_REF_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")
_ALT_IPV4_SINGLE_INT_RE = re.compile(r"^\d+$")
_ALT_IPV4_HEX_RE = re.compile(r"^0x[0-9a-f]+$", re.IGNORECASE)
_ALT_IPV4_PART_RE = re.compile(r"^(?:0x[0-9a-f]+|\d+)$", re.IGNORECASE)
_LEADING_ZERO_OCTET_RE = re.compile(r"^0\d+$")
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")

_DISALLOWED_HEADERS = frozenset({
    "authorization",
    "proxy-authorization",
    "host",
    "content-length",
    "content-type",
    "cookie",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "te",
    "upgrade",
})


def validate_secret_env_ref(
    env_ref: str | None,
    *,
    allowed_refs: Collection[str] = DEFAULT_ALLOWED_SECRET_ENV_REFS,
) -> str | None:
    """Validates a ``secret_env_ref`` strictly against an explicit allowlist.

    Rejects surrounding whitespace rather than silently normalizing it.
    """
    if env_ref is None:
        return None
    if not isinstance(env_ref, str):
        raise ValueError("secret_env_ref must be a string or None.")
    if env_ref == "":
        return None
    if env_ref != env_ref.strip():
        raise ValueError("secret_env_ref must not contain leading or trailing whitespace.")
    if not _ENV_REF_PATTERN.match(env_ref):
        raise ValueError("Invalid secret_env_ref format.")
    if env_ref not in set(allowed_refs):
        raise ValueError(
            f"secret_env_ref '{env_ref}' is not in the approved provider secret allowlist."
        )
    return env_ref


def resolve_secret_from_env(
    env_ref: str | None,
    *,
    allowed_refs: Collection[str] = DEFAULT_ALLOWED_SECRET_ENV_REFS,
) -> str | None:
    """Resolves an allowlisted environment variable reference without logging its value."""
    validated = validate_secret_env_ref(env_ref, allowed_refs=allowed_refs)
    if validated is None:
        return None
    raw = os.environ.get(validated, "").strip()
    return raw or None


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    in_cgnat = isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NETWORK
    return bool(
        in_cgnat
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or ip_obj.is_reserved
    )


def _is_localhost_variant(host: str) -> bool:
    normalized = host.rstrip(".")
    return (
        normalized == "localhost"
        or normalized == "localhost.localdomain"
        or normalized.endswith(".localhost")
        or normalized.endswith(".localhost.localdomain")
    )


def _is_alternate_ipv4_encoding(host: str) -> bool:
    """Detects decimal, hex, octal, and abbreviated dotted IPv4 forms (e.g. 2130706433, 0x7f000001, 0177.0.0.1, 127.1)."""
    if _ALT_IPV4_SINGLE_INT_RE.match(host) or _ALT_IPV4_HEX_RE.match(host):
        return True
    parts = host.split(".")
    if 2 <= len(parts) <= 4 and all(_ALT_IPV4_PART_RE.match(p) for p in parts):
        if len(parts) < 4:
            return True
        if any(p.lower().startswith("0x") or _LEADING_ZERO_OCTET_RE.match(p) for p in parts):
            return True
    return False


def _parse_allowed_private_endpoints(
    entries: Collection[str],
) -> set[tuple[str, int]]:
    """Parses explicit port-scoped ``host:port`` allowlist entries."""
    parsed: set[tuple[str, int]] = set()
    for raw in entries:
        item = (raw or "").strip().lower()
        if not item:
            continue
        # Wrap bracketed IPv6 or standard host:port through urlsplit for uniform parsing.
        parts = urlsplit(f"http://{item}")
        if parts.username is not None or parts.password is not None or parts.path or parts.query:
            raise ValueError(f"Invalid allowed_private_hosts entry '{raw}'. Expected 'host:port'.")
        host = (parts.hostname or "").rstrip(".")
        port = parts.port
        if not host or port is None:
            raise ValueError(
                f"allowed_private_hosts entry '{raw}' must include an explicit port (e.g. 'local-worker:8080')."
            )
        parsed.add((host, port))
    return parsed


def _is_internal_single_label_host(host: str) -> bool:
    """Single-label hostnames (e.g. Docker service 'local-worker') have no dot."""
    return bool(host) and "." not in host and ":" not in host


def validate_provider_base_url(
    base_url: str,
    *,
    app_env: str = "development",
    allow_http_local: bool = False,
    allowed_private_hosts: Collection[str] = (),
) -> str:
    """Validates and normalizes a provider API base URL without making network/DNS calls.

    Rules:
    - HTTPS is required by default.
    - Rejects URL credentials, query strings, fragments, whitespace, and unsupported schemes.
    - Rejects alternate IPv4 encodings (decimal/hex/octal/abbreviated) and trailing-dot/subdomain localhost variants.
    - Blocks private, loopback, link-local (incl. cloud metadata), CGNAT (100.64.0.0/10),
      multicast, unspecified, and reserved IPs unless explicitly matched by ``host:port``
      in ``allowed_private_hosts``.
    - Plaintext HTTP is NEVER allowed to public hosts in staging/production, even if allowlisted.
    """
    raw = (base_url or "").strip()
    if not raw:
        raise ValueError("Provider base_url must not be empty.")
    if any(ch.isspace() for ch in raw):
        raise ValueError("Provider base_url must not contain whitespace.")

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ("https", "http"):
        raise ValueError(f"Unsupported provider base_url scheme '{scheme}'.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("Provider base_url must not contain embedded credentials.")
    if parts.query or parts.fragment:
        raise ValueError("Provider base_url must not contain query strings or fragments.")

    raw_host = (parts.hostname or "").strip().lower()
    if not raw_host:
        raise ValueError("Provider base_url must include a valid hostname.")
    if raw_host.endswith("."):
        raise ValueError("Provider base_url hostname must not end with a trailing dot.")

    # Touch port early to reject malformed or out-of-range ports cleanly.
    explicit_port = parts.port
    effective_port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)

    if _is_alternate_ipv4_encoding(raw_host):
        raise ValueError("Alternate or ambiguous IPv4 host encodings are forbidden.")

    env = (app_env or "development").strip().lower()
    is_prod_like = env in ("staging", "production")
    approved_endpoints = _parse_allowed_private_endpoints(allowed_private_hosts)

    parsed_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        parsed_ip = ipaddress.ip_address(raw_host)
    except ValueError:
        parsed_ip = None

    is_localhost = _is_localhost_variant(raw_host)
    is_loopback_host = is_localhost or (
        parsed_ip is not None and parsed_ip.is_loopback
    )
    is_private_or_special = (
        is_loopback_host
        or _is_internal_single_label_host(raw_host)
        or (parsed_ip is not None and _is_disallowed_ip(parsed_ip))
    )
    endpoint_approved = (raw_host, effective_port) in approved_endpoints

    if is_private_or_special and not endpoint_approved:
        if is_prod_like:
            raise ValueError(
                "Private or loopback provider destinations are forbidden in staging/production "
                "unless explicitly allowlisted by host:port."
            )
        if not (allow_http_local and is_loopback_host and not raw_host.endswith(".localhost")):
            raise ValueError(
                "Private or loopback provider destinations require explicit host:port approval."
            )

    if scheme == "http":
        # Never permit plaintext HTTP to public hosts in staging/production, even if allowlisted.
        if is_prod_like and not is_private_or_special:
            raise ValueError("HTTP to public hosts is forbidden in staging/production.")
        if is_prod_like and not (allow_http_local and endpoint_approved):
            raise ValueError("HTTP provider URLs are forbidden in staging/production.")
        if not (
            allow_http_local
            and (
                (is_loopback_host and not raw_host.endswith(".localhost"))
                or endpoint_approved
            )
        ):
            raise ValueError("HTTPS is required for provider base_url.")

    path = parts.path.rstrip("/")
    netloc = parts.netloc
    return f"{scheme}://{netloc}{path}"


def validate_extra_headers(headers: dict[str, str] | None) -> dict[str, str]:
    """Blocks callers from overriding sensitive/hop-by-hop headers or injecting CRLF values."""
    if not headers:
        return {}
    clean: dict[str, str] = {}
    for key, val in headers.items():
        k = str(key).strip()
        v = str(val).strip()
        if not k or "\r" in k or "\n" in k or "\r" in v or "\n" in v:
            raise ValueError("Invalid extra header name or value.")
        if k.lower() in _DISALLOWED_HEADERS:
            raise ValueError(f"Header '{k}' cannot be overridden via extra_headers.")
        clean[k] = v
    return clean


def resolve_and_validate_provider_host(
    base_url: str,
    *,
    app_env: str = "development",
    allow_http_local: bool = False,
    allowed_private_hosts: Collection[str] = (),
    resolver: Any = None,
) -> list[str]:
    """Defense-in-depth DNS resolution check blocking hosts resolving to prohibited IPs.

    NOTE: Pre-connect DNS resolution narrows SSRF exposure but does NOT eliminate
    TOCTOU DNS rebinding completely (a second lookup inside the HTTP client could
    return a different IP). Production deployments MUST also enforce outbound egress
    firewalling at the container/host network boundary.
    """
    validated_url = validate_provider_base_url(
        base_url,
        app_env=app_env,
        allow_http_local=allow_http_local,
        allowed_private_hosts=allowed_private_hosts,
    )
    parts = urlsplit(validated_url)
    host = (parts.hostname or "").strip().lower().rstrip(".")
    port = parts.port if parts.port is not None else (443 if parts.scheme.lower() == "https" else 80)
    approved_endpoints = _parse_allowed_private_endpoints(allowed_private_hosts)
    endpoint_approved = (host, port) in approved_endpoints

    getaddrinfo = resolver if resolver is not None else socket.getaddrinfo
    try:
        infos = getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except Exception as exc:
        raise ValueError("Provider hostname could not be resolved.") from exc

    resolved_ips: list[str] = []
    for entry in infos or []:
        sockaddr = entry[4] if len(entry) > 4 else None
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise ValueError("Provider hostname returned an invalid IP address.") from exc
        if _is_disallowed_ip(ip_obj) and not endpoint_approved:
            env = (app_env or "development").strip().lower()
            is_prod_like = env in ("staging", "production")
            if is_prod_like or not (
                allow_http_local and ip_obj.is_loopback and not host.endswith(".localhost")
            ):
                raise ValueError(
                    "Provider hostname resolved to a prohibited internal IP address."
                )
        resolved_ips.append(str(ip_obj))

    if not resolved_ips:
        raise ValueError("Provider hostname resolved to zero addresses.")
    return resolved_ips
