"""Optional Admin Password Protection (scrypt + HMAC-SHA256 HttpOnly cookie / X-Admin-Token) & Dynamic CORS."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import Request
from fastapi.responses import JSONResponse, Response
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


def is_https_request(request: Request) -> bool:
    """Honor X-Forwarded-Proto / Forwarded headers and request.url.scheme."""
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

    return (request.url.scheme or "").lower() == "https"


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
        if hmac.compare_digest(password, env_pw):
            return True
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

    Returns `(authenticated, via, expires_at_unix)`.
    """
    target_db = db or get_db()
    if not is_admin_auth_enabled(target_db):
        return True, "disabled", None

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
        "via": via,
        "https_detected": is_https_request(request),
        "cookie_name": ADMIN_COOKIE_NAME,
        "session_expires_at": exp_iso,
    }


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
        path = request.url.path or ""
        if not path.startswith("/admin/api"):
            return await call_next(request)

        if request.method.upper() == "OPTIONS":
            return await call_next(request)

        normalized = path.rstrip("/")
        if normalized in _ALWAYS_EXEMPT_ADMIN_PATHS:
            return await call_next(request)

        db = get_db()
        if not is_admin_auth_enabled(db):
            return await call_next(request)

        # /admin/api/auth/setup is ONLY exempt when auth is currently disabled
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
        host = (parsed.hostname or "").strip().lower()
        return host in ("127.0.0.1", "localhost", "::1")
    except Exception:
        return False


def _is_non_loopback_bind() -> bool:
    host = (os.environ.get("COLAB2API_HOST") or os.environ.get("HOST") or "").strip().lower()
    env_mode = (os.environ.get("COLAB2API_ENV") or "").strip().lower()
    if env_mode in ("production", "prod", "server", "docker"):
        return True
    if host and host not in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


def _request_self_origins(request: Request) -> Set[str]:
    origins: Set[str] = set()
    scheme = "https" if is_https_request(request) else (request.url.scheme or "http")
    xf_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    if xf_host:
        origins.add(f"{scheme}://{xf_host}".rstrip("/"))
    host_hdr = (request.headers.get("host") or "").strip()
    if host_hdr:
        origins.add(f"{scheme}://{host_hdr}".rstrip("/"))
        origins.add(f"{request.url.scheme or 'http'}://{host_hdr}".rstrip("/"))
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

    # Default local/unauthenticated developer mode: permissive CORS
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
