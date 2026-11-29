"""Admin Password Protection (scrypt + HMAC-SHA256 HttpOnly cookie / X-Admin-Token), Secure Defaults & Dynamic CORS.

Secure defaults:
- A gateway bound to a non-loopback address (or running with COLAB2API_ENV=production) never serves the
  admin API without a password: if none is configured, one is generated at startup and printed once.
- While no password is configured, /admin/api/* only answers direct local requests (loopback peer, no
  reverse-proxy headers, loopback/IP-literal Host to defeat DNS rebinding, no foreign Origin to defeat CSRF).
- COLAB2API_ALLOWED_HOSTS optionally restricts the accepted Host header for every request.
- COLAB2API_INSECURE_NO_ADMIN_AUTH=1 is the explicit opt-out for deployments protected by an external gate.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from starlette.datastructures import Headers
from starlette.middleware.base import BaseHTTPMiddleware

from colab2api.db import Database, get_db, utc_now_iso

ADMIN_COOKIE_NAME = "colab2api_admin_session"
DEFAULT_SESSION_TTL_SEC = 7 * 24 * 3600  # 7 days

_SETTING_ENABLED = "admin_auth_enabled"
_SETTING_HASH = "admin_password_hash"
_SETTING_SECRET = "admin_session_secret"
_SETTING_API_TOKEN = "admin_api_token"

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32

_REVOKED_LOCK = threading.Lock()
_REVOKED_TOKENS: Dict[str, float] = {}  # token_digest -> expiry_ts


# ---------------------------------------------------------------------------
# Raw Settings KV Helpers (stored in existing SQLite `settings` table)
# ---------------------------------------------------------------------------


def _get_raw_setting(db: Database, key: str, default: Any = None) -> Any:
    with db._lock:
        with db._connect() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["value_json"])
            except Exception:
                return default


def _set_raw_settings(db: Database, pairs: Dict[str, Any]) -> None:
    now = utc_now_iso()
    with db._lock:
        with db._connect() as conn:
            for k, v in pairs.items():
                conn.execute(
                    """
                    INSERT INTO settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (k, json.dumps(v), now),
                )


# ---------------------------------------------------------------------------
# Password Hashing (stdlib hashlib.scrypt)
# ---------------------------------------------------------------------------


def hash_password(password: str) -> str:
    """Hash password with stdlib hashlib.scrypt and random 16-byte salt."""
    if not isinstance(password, str) or len(password) < 4:
        raise ValueError("Password must be at least 4 characters long")
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: Optional[str]) -> bool:
    """Verify plaintext password against stored scrypt hash in constant time."""
    if not password or not stored_hash or not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# HTTPS Detection (Headless Linux behind Nginx / Caddy / Traefik)
# ---------------------------------------------------------------------------


def _request_scheme(request: Request) -> str:
    scope = getattr(request, "scope", None)
    if isinstance(scope, dict) and scope.get("scheme"):
        return str(scope["scheme"])
    return str(getattr(getattr(request, "url", None), "scheme", "") or "http")


def _request_path(request: Request) -> str:
    scope = getattr(request, "scope", None)
    if isinstance(scope, dict) and "path" in scope:
        return str(scope.get("path") or "")
    return str(getattr(getattr(request, "url", None), "path", "") or "")


def is_https_request(request: Request) -> bool:
    """Honor X-Forwarded-Proto / Forwarded headers and request scheme."""
    xf_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    if xf_proto == "https":
        return True
    if xf_proto == "http":
        return False

    xf_scheme = (request.headers.get("x-forwarded-scheme") or "").strip().lower()
    if xf_scheme == "https":
        return True

    fwd = (request.headers.get("forwarded") or "").lower()
    if "proto=https" in fwd:
        return True

    return _request_scheme(request).lower() == "https"


# ---------------------------------------------------------------------------
# Auth Configuration State & Session Token Signing (HMAC-SHA256)
# ---------------------------------------------------------------------------


def _env_admin_password() -> str:
    return (os.environ.get("COLAB2API_ADMIN_PASSWORD") or "").strip()


def _env_admin_token() -> str:
    return (os.environ.get("COLAB2API_ADMIN_TOKEN") or "").strip()


def _ensure_session_secret(db: Database) -> str:
    sec = _get_raw_setting(db, _SETTING_SECRET)
    if isinstance(sec, str) and len(sec) >= 32:
        return sec
    sec = secrets.token_hex(32)
    _set_raw_settings(db, {_SETTING_SECRET: sec})
    return sec


def is_admin_auth_enabled(db: Optional[Database] = None) -> bool:
    """Return True if admin authentication is enabled via env var or DB settings."""
    if _env_admin_password():
        return True
    target_db = db or get_db()
    return bool(_get_raw_setting(target_db, _SETTING_ENABLED, False))


def ensure_env_admin_password(db: Optional[Database] = None) -> bool:
    """Ensure session secret exists when COLAB2API_ADMIN_PASSWORD env var is active."""
    env_pw = _env_admin_password()
    if not env_pw:
        return False
    target_db = db or get_db()
    _ensure_session_secret(target_db)
    return True


def ensure_admin_auth_for_exposed_bind(db: Optional[Database] = None) -> Optional[str]:
    """Lock the admin API with a generated password when the gateway is exposed without one.

    Returns the generated plaintext password (the caller shows it exactly once), or None when nothing
    was generated: a password is already configured, the gateway only binds loopback, or the operator
    explicitly opted out with COLAB2API_INSECURE_NO_ADMIN_AUTH=1. Only the scrypt hash is stored.
    """
    if _env_admin_password():
        return None
    target_db = db or get_db()
    if is_admin_auth_enabled(target_db):
        return None
    if not is_exposed_deployment() or insecure_no_admin_auth():
        return None
    password = secrets.token_urlsafe(18)
    setup_admin_password(password, db=target_db)
    return password


def setup_admin_password(
    password: str,
    *,
    db: Optional[Database] = None,
) -> Dict[str, Any]:
    """Enable admin password protection (or rotate password) and issue initial tokens."""
    if not isinstance(password, str) or len(password.strip()) < 6:
        raise ValueError("Admin password must be at least 6 characters long")
    target_db = db or get_db()
    pw_hash = hash_password(password)
    session_secret = secrets.token_hex(32)
    api_token = f"c2a_adm_{secrets.token_urlsafe(24)}"
    _set_raw_settings(
        target_db,
        {
            _SETTING_ENABLED: True,
            _SETTING_HASH: pw_hash,
            _SETTING_SECRET: session_secret,
            _SETTING_API_TOKEN: api_token,
        },
    )
    sess_token, exp_ts = create_session_token(target_db)
    return {
        "enabled": True,
        "session_token": sess_token,
        "admin_token": api_token,
        "expires_at": datetime.fromtimestamp(exp_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def disable_admin_auth(*, db: Optional[Database] = None) -> None:
    if _env_admin_password():
        raise ValueError(
            "Admin auth is enforced by COLAB2API_ADMIN_PASSWORD environment variable; unset it to disable."
        )
    target_db = db or get_db()
    _set_raw_settings(
        target_db,
        {
            _SETTING_ENABLED: False,
            _SETTING_SECRET: secrets.token_hex(32),
        },
    )


def verify_admin_password(password: str, *, db: Optional[Database] = None) -> bool:
    if not password:
        return False
    env_pw = _env_admin_password()
    if env_pw:
        return hmac.compare_digest(password.encode("utf-8"), env_pw.encode("utf-8"))
    target_db = db or get_db()
    stored = _get_raw_setting(target_db, _SETTING_HASH)
    if stored and verify_password(password, stored):
        return True
    return False


def create_session_token(
    db: Optional[Database] = None,
    *,
    ttl_sec: int = DEFAULT_SESSION_TTL_SEC,
) -> Tuple[str, int]:
    """Create an HMAC-SHA256 signed stateless session token `(token, exp_unix_ts)`."""
    target_db = db or get_db()
    secret = _ensure_session_secret(target_db)
    now = int(time.time())
    exp = now + max(60, int(ttl_sec))
    nonce = secrets.token_hex(12)
    payload = f"v1.{now}.{exp}.{nonce}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}", exp


def _prune_revoked_locked(now: float) -> None:
    stale = [k for k, exp in _REVOKED_TOKENS.items() if exp <= now]
    for k in stale:
        _REVOKED_TOKENS.pop(k, None)


def revoke_session_token(token: Optional[str]) -> None:
    """Immediately revoke a session token so replaying the cookie/header fails with 401."""
    if not token or not isinstance(token, str):
        return
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    exp = time.time() + DEFAULT_SESSION_TTL_SEC
    parts = token.split(".")
    if len(parts) == 5:
        try:
            exp = max(time.time() + 60.0, float(int(parts[2])))
        except ValueError:
            pass
    with _REVOKED_LOCK:
        _prune_revoked_locked(time.time())
        _REVOKED_TOKENS[digest] = exp


def verify_session_token(token: Optional[str], *, db: Optional[Database] = None) -> Tuple[bool, Optional[int]]:
    """Validate HMAC-SHA256 signed session token, expiration, and revocation state."""
    if not token or not isinstance(token, str):
        return False, None
    parts = token.strip().split(".")
    if len(parts) != 5 or parts[0] != "v1":
        return False, None
    try:
        _iat = int(parts[1])
        exp = int(parts[2])
    except ValueError:
        return False, None
    if exp <= int(time.time()):
        return False, None

    digest = hashlib.sha256(token.strip().encode("utf-8")).hexdigest()
    with _REVOKED_LOCK:
        _prune_revoked_locked(time.time())
        if digest in _REVOKED_TOKENS:
            return False, None

    target_db = db or get_db()
    secret = _get_raw_setting(target_db, _SETTING_SECRET)
    if not isinstance(secret, str) or not secret:
        return False, None
    payload = ".".join(parts[:4])
    expected_sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(parts[4], expected_sig):
        return False, None
    return True, exp


def authenticate_admin_request(
    request: Request,
    *,
    db: Optional[Database] = None,
) -> Tuple[bool, Optional[str], Optional[int]]:
    """Inspect request cookie & X-Admin-Token header.

    Returns `(authenticated, via, expires_at_unix)`. Without a configured password only direct local
    requests (see `is_local_admin_request`) count as authenticated, unless the operator opted out.
    """
    target_db = db or get_db()
    if not is_admin_auth_enabled(target_db):
        if insecure_no_admin_auth() or is_local_admin_request(request):
            return True, "disabled", None
        return False, None, None

    # 1. X-Admin-Token header (for headless Linux automation scripts / curl)
    x_token = (request.headers.get("x-admin-token") or "").strip()
    if x_token:
        env_tok = _env_admin_token()
        if env_tok and hmac.compare_digest(x_token, env_tok):
            return True, "token", None
        stored_tok = _get_raw_setting(target_db, _SETTING_API_TOKEN)
        if isinstance(stored_tok, str) and stored_tok and hmac.compare_digest(x_token, stored_tok):
            return True, "token", None
        ok_sess, exp = verify_session_token(x_token, db=target_db)
        if ok_sess:
            return True, "token", exp

    # 2. Signed HttpOnly session cookie
    cookie_val = request.cookies.get(ADMIN_COOKIE_NAME)
    if cookie_val:
        ok_cookie, exp = verify_session_token(cookie_val, db=target_db)
        if ok_cookie:
            return True, "cookie", exp

    return False, None, None


def set_admin_session_cookie(
    response: Response,
    request: Request,
    token: str,
    *,
    max_age: int = DEFAULT_SESSION_TTL_SEC,
) -> None:
    """Set HttpOnly, SameSite=Lax, reverse-proxy HTTPS-aware Secure cookie."""
    response.set_cookie(
        key=ADMIN_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def clear_admin_session_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(
        key=ADMIN_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
    )


def get_auth_status_payload(request: Request, *, db: Optional[Database] = None) -> Dict[str, Any]:
    target_db = db or get_db()
    enabled = is_admin_auth_enabled(target_db)
    authed, via, exp = authenticate_admin_request(request, db=target_db)
    exp_iso = (
        datetime.fromtimestamp(exp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if exp
        else None
    )
    return {
        "enabled": enabled,
        "authenticated": authed,
        "env_locked": bool(_env_admin_password()),
        "local_only": (not enabled) and not insecure_no_admin_auth(),
        "via": via,
        "https_detected": is_https_request(request),
        "cookie_name": ADMIN_COOKIE_NAME,
        "session_expires_at": exp_iso,
    }


# ---------------------------------------------------------------------------
# Secure Defaults: Local-Only Open Mode, Host Allowlist & Opt-Out
# ---------------------------------------------------------------------------

_TRUTHY_ENV_VALUES = ("1", "true", "yes", "on")

# Headers only a reverse proxy or tunnel adds: their presence means the request did not come
# straight from a browser or script running on the gateway host itself.
_PROXY_HEADER_NAMES = (
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-forwarded-scheme",
    "x-real-ip",
    "cf-connecting-ip",
    "true-client-ip",
)

LOCAL_ONLY_DETAIL = (
    "未设置管理员密码，管理 API 目前只接受网关本机的直接访问。请设置 COLAB2API_ADMIN_PASSWORD 后重启，"
    "或在网关本机打开控制台设置密码。 / No admin password is configured, so the admin API only accepts "
    "direct requests from the gateway host. Set COLAB2API_ADMIN_PASSWORD and restart, or set a password "
    "from the gateway host."
)


def insecure_no_admin_auth() -> bool:
    """Explicit opt-out (COLAB2API_INSECURE_NO_ADMIN_AUTH=1): serve the admin API without a password to anyone."""
    return (os.environ.get("COLAB2API_INSECURE_NO_ADMIN_AUTH") or "").strip().lower() in _TRUTHY_ENV_VALUES


def is_exposed_deployment() -> bool:
    """True when the gateway binds a non-loopback address or runs in production/server mode."""
    return _is_non_loopback_bind()


def _host_only(value: Optional[str]) -> str:
    """Lowercase host part of a Host header / bind address (port and IPv6 brackets removed)."""
    raw = (value or "").strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return raw
        tail = raw[end + 1 :]
        if tail and not (tail.startswith(":") and tail[1:].isdigit()):
            return raw
        raw = raw[1:end]
    elif raw.count(":") == 1:
        host_part, port_part = raw.split(":", 1)
        if port_part.isdigit():
            raw = host_part
    return raw.rstrip(".")


def _parse_ip(host: str) -> Optional[Any]:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _is_loopback_host(value: Optional[str]) -> bool:
    host = _host_only(value)
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    ip = _parse_ip(host)
    return bool(ip is not None and ip.is_loopback)


def _configured_allowed_hosts() -> List[str]:
    """COLAB2API_ALLOWED_HOSTS entries: exact hosts, `*.example.com` (subdomains only) or `*` (any)."""
    raw = os.environ.get("COLAB2API_ALLOWED_HOSTS") or ""
    return [host for host in (_host_only(part) for part in raw.split(",")) if host]


def _host_matches(host: str, patterns: List[str]) -> bool:
    for pat in patterns:
        if pat == "*" or host == pat:
            return True
        if pat.startswith("*.") and host != pat[1:] and not host.startswith(".") and host.endswith(pat[1:]):
            return True
    return False


def _implicitly_allowed_hosts() -> Set[str]:
    """Hosts of COLAB2API_PUBLIC_BASE_URL / COLAB2API_ALLOWED_ORIGINS are always acceptable Host values."""
    hosts: Set[str] = set()
    urls = [os.environ.get("COLAB2API_PUBLIC_BASE_URL") or ""] + _parse_env_allowed_origins()
    for url in urls:
        try:
            host = urllib.parse.urlparse(url.strip()).hostname
        except ValueError:
            host = None
        if host:
            hosts.add(host.lower().rstrip("."))
    return hosts


def is_host_header_allowed(host_header: Optional[str]) -> bool:
    """COLAB2API_ALLOWED_HOSTS check. Without that variable every Host is accepted; loopback always is."""
    patterns = _configured_allowed_hosts()
    if not patterns or "*" in patterns:
        return True
    host = _host_only(host_header)
    if not host:
        return False
    if _is_loopback_host(host):
        return True
    return _host_matches(host, patterns) or host in _implicitly_allowed_hosts()


def _local_host_header_ok(host_header: Optional[str]) -> bool:
    """DNS-rebinding guard: a password-less admin API only answers to loopback / IP-literal / listed hosts."""
    host = _host_only(host_header)
    if not host or _is_loopback_host(host) or _parse_ip(host) is not None:
        return True
    return _host_matches(host, _configured_allowed_hosts())


def _is_trusted_origin(request: Request, origin: str) -> bool:
    clean = (origin or "").strip().rstrip("/")
    if not clean or clean.lower() == "null":
        return False
    if _is_loopback_origin(clean) or clean in _request_self_origins(request):
        return True
    return clean in _parse_env_allowed_origins()


def is_local_admin_request(request: Request) -> bool:
    """True only for requests made directly on the gateway host, not via a proxy or another website.

    Requires a loopback (or unix-socket) peer, no reverse-proxy headers, a Host header that cannot be the
    result of DNS rebinding, and no cross-site Origin / Sec-Fetch-Site (CSRF from a page the user visits).
    """
    client = request.client
    peer = (client.host if client else "") or ""
    if peer:
        peer_ip = _parse_ip(peer)
        if peer_ip is None or not peer_ip.is_loopback:
            return False
    headers = request.headers
    if any(headers.get(name) for name in _PROXY_HEADER_NAMES):
        return False
    if not _local_host_header_ok(headers.get("host")):
        return False
    origin = headers.get("origin")
    if origin is not None:
        return _is_trusted_origin(request, origin)
    return (headers.get("sec-fetch-site") or "").strip().lower() != "cross-site"


def admin_auth_disable_blocked_reason(request: Request) -> Optional[str]:
    """Why /auth/disable must be refused for this request, or None when disabling is allowed."""
    if _env_admin_password() or insecure_no_admin_auth():
        return None  # env-locked deployments are rejected by disable_admin_auth itself
    if is_exposed_deployment():
        return (
            "此网关监听在非回环地址上（或处于 production 模式），不能关闭管理员密码；如已在前面加了外部鉴权，"
            "请设置 COLAB2API_INSECURE_NO_ADMIN_AUTH=1。 / This gateway is exposed beyond loopback, so the admin "
            "password cannot be disabled. If an external auth gate protects it, set COLAB2API_INSECURE_NO_ADMIN_AUTH=1."
        )
    if not is_local_admin_request(request):
        return (
            "只能在网关本机关闭管理员密码（关闭后管理 API 只接受本机访问）。 / Disable the admin password from the "
            "gateway host itself: without a password the admin API only answers local requests."
        )
    return None


class TrustedHostGuardMiddleware:
    """Pure-ASGI Host header allowlist driven by COLAB2API_ALLOWED_HOSTS (no-op when unset)."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") in ("http", "websocket"):
            host_header = Headers(scope=scope).get("host")
            if not is_host_header_allowed(host_header):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                    return
                response = PlainTextResponse("Invalid host header", status_code=400)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


# ---------------------------------------------------------------------------
# FastAPI Admin Auth Middleware
# ---------------------------------------------------------------------------

_ALWAYS_EXEMPT_ADMIN_PATHS = frozenset(
    {
        "/admin/api/auth/status",
        "/admin/api/auth/login",
        "/admin/api/auth/logout",
    }
)


class AdminAuthMiddleware(BaseHTTPMiddleware):
    """Protects /admin/api/* whenever admin password protection is enabled."""

    async def dispatch(self, request: Request, call_next):
        path = _request_path(request)
        if not path.startswith("/admin/api"):
            return await call_next(request)

        if request.method.upper() == "OPTIONS":
            return await call_next(request)

        normalized = path.rstrip("/")
        if normalized in _ALWAYS_EXEMPT_ADMIN_PATHS:
            return await call_next(request)

        db = get_db()
        if not is_admin_auth_enabled(db):
            # No password configured: open only to direct local requests (this also keeps the
            # first-time /admin/api/auth/setup call from being claimed by a remote client).
            if insecure_no_admin_auth() or is_local_admin_request(request):
                return await call_next(request)
            return JSONResponse(
                status_code=403,
                content={
                    "detail": LOCAL_ONLY_DETAIL,
                    "error": "admin_auth_not_configured",
                    "auth_enabled": False,
                    "authenticated": False,
                },
            )

        authed, _via, _exp = authenticate_admin_request(request, db=db)
        if not authed:
            return JSONResponse(
                status_code=401,
                content={
                    "detail": "admin_auth_required",
                    "auth_enabled": True,
                    "authenticated": False,
                },
            )
        return await call_next(request)


# ---------------------------------------------------------------------------
# Dynamic CORS Middleware (Tightens automatically for Admin Auth / Linux Server)
# ---------------------------------------------------------------------------


def _parse_env_allowed_origins() -> List[str]:
    raw = (os.environ.get("COLAB2API_ALLOWED_ORIGINS") or "").strip()
    if not raw:
        return []
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def _is_loopback_origin(origin: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(origin)
        return _is_loopback_host(parsed.hostname or "")
    except Exception:
        return False


def _is_non_loopback_bind() -> bool:
    host = (os.environ.get("COLAB2API_HOST") or os.environ.get("HOST") or "").strip().lower()
    env_mode = (os.environ.get("COLAB2API_ENV") or "").strip().lower()
    if env_mode in ("production", "prod", "server", "docker"):
        return True
    if host and not _is_loopback_host(host):
        return True
    return False


def _request_self_origins(request: Request) -> Set[str]:
    origins: Set[str] = set()
    base_scheme = _request_scheme(request) or "http"
    scheme = "https" if is_https_request(request) else base_scheme
    xf_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    if xf_host:
        origins.add(f"{scheme}://{xf_host}".rstrip("/"))
    host_hdr = (request.headers.get("host") or "").strip()
    if host_hdr:
        origins.add(f"{scheme}://{host_hdr}".rstrip("/"))
        origins.add(f"{base_scheme}://{host_hdr}".rstrip("/"))
    return origins


def resolve_cors_policy(request: Request, origin: str) -> Tuple[Optional[str], bool]:
    """Return `(allow_origin_header_or_None, allow_credentials)` for the given request Origin."""
    clean_origin = (origin or "").strip().rstrip("/")
    if not clean_origin:
        return None, False

    explicit = _parse_env_allowed_origins()
    if explicit:
        if "*" in explicit:
            # Never emit wildcard + credentials simultaneously
            return "*", False
        if clean_origin in explicit or clean_origin in _request_self_origins(request):
            return clean_origin, True
        return None, False

    try:
        db = get_db()
        auth_enabled = is_admin_auth_enabled(db)
        configured_pub = (db.get_settings().default_public_base_url or "").strip().rstrip("/")
    except Exception:
        auth_enabled = bool(_env_admin_password())
        configured_pub = ""

    strict = auth_enabled or _is_non_loopback_bind()
    if strict:
        allowed_set = _request_self_origins(request)
        if configured_pub and configured_pub.startswith(("http://", "https://")):
            parsed_pub = urllib.parse.urlparse(configured_pub)
            if parsed_pub.scheme and parsed_pub.netloc:
                allowed_set.add(f"{parsed_pub.scheme}://{parsed_pub.netloc}")
        if clean_origin in allowed_set:
            return clean_origin, True
        # Allow loopback dev origin only when not restricted by COLAB2API_ALLOWED_ORIGINS and request is local
        if not auth_enabled and _is_loopback_origin(clean_origin):
            return clean_origin, True
        return None, False

    # Default local/unauthenticated developer mode: permissive CORS for the bearer-token APIs, but the
    # password-less admin API is only readable by pages served from this machine (or listed origins).
    if _request_path(request).startswith("/admin/api") and not _is_trusted_origin(request, clean_origin):
        return None, False
    return clean_origin, True


class DynamicCORSMiddleware(BaseHTTPMiddleware):
    """Reverse-proxy & auth-aware CORS middleware tightening cross-origin credential access."""

    async def dispatch(self, request: Request, call_next):
        origin = request.headers.get("origin")
        if not origin:
            return await call_next(request)

        allow_origin, allow_creds = resolve_cors_policy(request, origin)

        if request.method.upper() == "OPTIONS" and request.headers.get("access-control-request-method"):
            resp = Response(status_code=204)
            if allow_origin:
                resp.headers["Access-Control-Allow-Origin"] = allow_origin
                if allow_creds:
                    resp.headers["Access-Control-Allow-Credentials"] = "true"
                req_hdrs = request.headers.get("access-control-request-headers") or "*"
                resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
                resp.headers["Access-Control-Allow-Headers"] = req_hdrs
                resp.headers["Access-Control-Max-Age"] = "600"
            resp.headers["Vary"] = "Origin"
            return resp

        response = await call_next(request)
        if allow_origin:
            response.headers["Access-Control-Allow-Origin"] = allow_origin
            if allow_creds:
                response.headers["Access-Control-Allow-Credentials"] = "true"
        existing_vary = response.headers.get("Vary")
        if not existing_vary:
            response.headers["Vary"] = "Origin"
        elif "origin" not in existing_vary.lower():
            response.headers["Vary"] = f"{existing_vary}, Origin"
        return response
