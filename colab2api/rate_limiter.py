"""API key governance, sliding-window RPM rate limiter, IP/CIDR allowlist, and concurrency slots."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import fnmatch
import ipaddress
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Deque, Dict, Mapping, Optional, Sequence, Tuple, Union

from colab2api.db import parse_iso_dt
from colab2api.schemas import ApiKeyRecord


# ---------------------------------------------------------------------------
# Exceptions & Structured Access Result
# ---------------------------------------------------------------------------


class RateLimitExceededError(Exception):
    """Raised when an API key exceeds its sliding-window RPM limit."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: int = 1,
        key_id: Optional[str] = None,
        rpm_limit: int = 0,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = max(1, int(retry_after))
        self.status_code = 429
        self.code = "rate_limit_exceeded"
        self.key_id = key_id
        self.rpm_limit = rpm_limit

    @property
    def headers(self) -> Dict[str, str]:
        return {"Retry-After": str(self.retry_after)}

    def to_payload(self) -> Dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": "rate_limit_error",
                "code": self.code,
                "retry_after": self.retry_after,
            },
            "detail": self.message,
        }


class ConcurrencyLimitError(Exception):
    """Raised when an API key, node, or group has reached its max_concurrency cap."""

    def __init__(
        self,
        message: str,
        *,
        scope: str,
        target_id: str,
        limit: int,
        in_flight: int,
        retry_after: int = 2,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.scope = scope  # "api_key" | "node" | "group"
        self.target_id = target_id
        self.limit = limit
        self.in_flight = in_flight
        self.retry_after = max(1, int(retry_after))
        self.status_code = 429
        self.code = "concurrency_limit_exceeded"

    @property
    def headers(self) -> Dict[str, str]:
        return {"Retry-After": str(self.retry_after)}

    def to_payload(self) -> Dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": "rate_limit_error",
                "code": self.code,
                "scope": self.scope,
                "target_id": self.target_id,
                "limit": self.limit,
                "in_flight": self.in_flight,
                "retry_after": self.retry_after,
            },
            "detail": self.message,
        }


@dataclass
class KeyAccessResult:
    """Outcome of API key governance checks."""

    ok: bool
    status_code: int = 200
    error: Optional[str] = None
    code: Optional[str] = None
    retry_after: Optional[int] = None

    @property
    def headers(self) -> Dict[str, str]:
        if self.retry_after is not None and self.retry_after > 0:
            return {"Retry-After": str(int(self.retry_after))}
        return {}


# ---------------------------------------------------------------------------
# Reverse-Proxy-Aware Client IP Parsing & CIDR Allowlist Matching
# ---------------------------------------------------------------------------


def _normalize_ip_token(raw: Optional[str]) -> Optional[str]:
    """Normalize a single IP string (stripping quotes, ports, brackets, and ::ffff: prefix)."""
    if not raw:
        return None
    s = str(raw).strip().strip('"').strip("'")
    if not s:
        return None

    # Handle comma-separated chains (e.g., X-Forwarded-For passed directly)
    if "," in s:
        for part in s.split(","):
            norm = _normalize_ip_token(part)
            if norm:
                return norm
        return None

    low = s.lower()
    if low == "unknown":
        return None

    # Handle bracketed IPv6 with optional port: [2001:db8::1]:8443
    if s.startswith("["):
        end = s.find("]")
        if end != -1:
            s = s[1:end]
    elif s.count(":") == 1 and "." in s:
        # IPv4:port -> strip port
        s = s.split(":", 1)[0]

    # Strip IPv6 zone index if present (e.g. fe80::1%eth0)
    if "%" in s:
        s = s.split("%", 1)[0]

    s = s.strip()
    if s.lower().startswith("::ffff:"):
        mapped = s[7:]
        try:
            ipaddress.IPv4Address(mapped)
            s = mapped
        except ValueError:
            pass
    return s or None


def extract_client_ip(source: Any) -> Optional[str]:
    """Extract client IP cleanly from a FastAPI Request, header mapping, or raw IP string.

    Respects reverse-proxy headers (`X-Forwarded-For`, `X-Real-IP`) for headless Linux
    deployments behind Nginx, Caddy, Traefik, or Cloudflare Tunnel.
    """
    if source is None:
        return None
    if isinstance(source, str):
        return _normalize_ip_token(source)

    headers: Optional[Mapping[str, Any]] = None
    peer_host: Optional[str] = None

    # Check Request/HTTPConnection objects BEFORE isinstance(..., Mapping),
    # because Starlette's Request subclasses HTTPConnection(Mapping) for ASGI scope!
    src_headers = getattr(source, "headers", None)
    if src_headers is not None:
        headers = src_headers
        client = getattr(source, "client", None)
        if client is not None:
            peer_host = getattr(client, "host", None)
    elif isinstance(source, Mapping):
        headers = source
    else:
        client = getattr(source, "client", None)
        if client is not None:
            peer_host = getattr(client, "host", None)

    if headers is not None:
        # Case-insensitive lookup for plain dicts as well as Starlette Headers
        xff = None
        xri = None
        if hasattr(headers, "get"):
            xff = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
            xri = headers.get("x-real-ip") or headers.get("X-Real-IP")
        if xff is None and isinstance(headers, Mapping):
            for k, v in headers.items():
                kl = str(k).lower()
                if kl == "x-forwarded-for" and xff is None:
                    xff = v
                elif kl == "x-real-ip" and xri is None:
                    xri = v
        if xff:
            norm = _normalize_ip_token(str(xff))
            if norm:
                return norm
        if xri:
            norm = _normalize_ip_token(str(xri))
            if norm:
                return norm

    return _normalize_ip_token(peer_host)


def _parse_ip_address(ip_str: Optional[str]) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    norm = _normalize_ip_token(ip_str)
    if not norm:
        return None
    if norm.lower() in ("localhost", "testclient"):
        norm = "127.0.0.1"
    try:
        addr = ipaddress.ip_address(norm)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return addr.ipv4_mapped
        return addr
    except ValueError:
        return None


def is_ip_allowed(client_ip: Optional[str], allow_ips: Optional[Sequence[str]]) -> bool:
    """Return True if `client_ip` matches at least one exact IP or CIDR range in `allow_ips`."""
    if not allow_ips:
        return True
    cleaned = [str(entry).strip() for entry in allow_ips if str(entry).strip()]
    if not cleaned:
        return True
    if any(entry in ("*", "0.0.0.0/0", "::/0") for entry in cleaned):
        return True

    norm_client = _normalize_ip_token(client_ip)
    if not norm_client:
        return False

    parsed_client = _parse_ip_address(norm_client)

    for rule in cleaned:
        if rule.lower() == norm_client.lower():
            return True
        if rule.lower() == "localhost" and parsed_client is not None and parsed_client.is_loopback:
            return True
        if parsed_client is None:
            continue
        try:
            if "/" in rule:
                net = ipaddress.ip_network(rule, strict=False)
                if parsed_client.version == net.version and parsed_client in net:
                    return True
            else:
                target = _parse_ip_address(rule)
                if target is not None and parsed_client == target:
                    return True
        except ValueError:
            continue

    return False


# ---------------------------------------------------------------------------
# RateLimiter & Atomic Concurrency Slot Manager
# ---------------------------------------------------------------------------


class RateLimiter:
    """Sliding-window per-key RPM limiter + atomic concurrency slot manager + key governance."""

    def __init__(self, *, window_seconds: float = 60.0) -> None:
        self._window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._rpm_buckets: Dict[str, Deque[float]] = {}
        self._key_in_flight: Dict[str, int] = {}
        self._node_in_flight: Dict[str, int] = {}
        self._group_in_flight: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Sliding-Window Per-Key RPM Limiter
    # ------------------------------------------------------------------

    def check_rpm(
        self,
        key_id: str,
        rpm_limit: int,
        *,
        record: bool = True,
        now: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Check per-key sliding-window RPM limit.

        Returns `(ok, retry_after_sec)`. When `ok` is False, `retry_after_sec` is >= 1.0.
        """
        limit = int(rpm_limit or 0)
        if limit <= 0 or not key_id:
            return True, 0.0

        current = time.monotonic() if now is None else float(now)
        cutoff = current - self._window_seconds

        with self._lock:
            dq = self._rpm_buckets.get(key_id)
            if dq is None:
                dq = collections.deque()
                self._rpm_buckets[key_id] = dq

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                oldest = dq[0]
                retry_after = max(1.0, float(math.ceil(self._window_seconds - (current - oldest))))
                return False, retry_after

            if record:
                dq.append(current)
            return True, 0.0

    def peek_rpm_remaining(
        self,
        key_id: str,
        rpm_limit: int,
        *,
        now: Optional[float] = None,
    ) -> int:
        limit = int(rpm_limit or 0)
        if limit <= 0:
            return 0
        current = time.monotonic() if now is None else float(now)
        cutoff = current - self._window_seconds
        with self._lock:
            dq = self._rpm_buckets.get(key_id)
            if not dq:
                return limit
            while dq and dq[0] <= cutoff:
                dq.popleft()
            return max(0, limit - len(dq))

    def reset_rpm(self, key_id: Optional[str] = None) -> None:
        with self._lock:
            if key_id is None:
                self._rpm_buckets.clear()
            else:
                self._rpm_buckets.pop(key_id, None)

    # ------------------------------------------------------------------
    # Atomic Concurrency Slot Manager (Key, Node, Group)
    # ------------------------------------------------------------------

    def get_key_in_flight(self, key_id: str) -> int:
        with self._lock:
            return int(self._key_in_flight.get(key_id, 0))

    def get_node_in_flight(self, node_id: str) -> int:
        with self._lock:
            return int(self._node_in_flight.get(node_id, 0))

    def get_group_in_flight(self, group_id: str) -> int:
        with self._lock:
            return int(self._group_in_flight.get(group_id, 0))

    def is_node_saturated(self, node_id: str, max_concurrency: int) -> bool:
        limit = int(max_concurrency or 0)
        if limit <= 0:
            return False
        with self._lock:
            return int(self._node_in_flight.get(node_id, 0)) >= limit

    def try_acquire_key_slot(self, key_id: Optional[str], max_concurrency: int) -> bool:
        if not key_id:
            return True
        limit = int(max_concurrency or 0)
        with self._lock:
            cur = self._key_in_flight.get(key_id, 0)
            if limit > 0 and cur >= limit:
                return False
            self._key_in_flight[key_id] = cur + 1
            return True

    def release_key_slot(self, key_id: Optional[str]) -> None:
        if not key_id:
            return
        with self._lock:
            cur = self._key_in_flight.get(key_id, 0)
            if cur <= 1:
                self._key_in_flight.pop(key_id, None)
            else:
                self._key_in_flight[key_id] = cur - 1

    def try_acquire_node_slot(self, node_id: str, max_concurrency: int) -> bool:
        limit = int(max_concurrency or 0)
        with self._lock:
            cur = self._node_in_flight.get(node_id, 0)
            if limit > 0 and cur >= limit:
                return False
            self._node_in_flight[node_id] = cur + 1
            return True

    def release_node_slot(self, node_id: str) -> None:
        with self._lock:
            cur = self._node_in_flight.get(node_id, 0)
            if cur <= 1:
                self._node_in_flight.pop(node_id, None)
            else:
                self._node_in_flight[node_id] = cur - 1

    def try_acquire_group_slot(self, group_id: Optional[str], max_concurrency: int) -> bool:
        if not group_id:
            return True
        limit = int(max_concurrency or 0)
        with self._lock:
            cur = self._group_in_flight.get(group_id, 0)
            if limit > 0 and cur >= limit:
                return False
            self._group_in_flight[group_id] = cur + 1
            return True

    def release_group_slot(self, group_id: Optional[str]) -> None:
        if not group_id:
            return
        with self._lock:
            cur = self._group_in_flight.get(group_id, 0)
            if cur <= 1:
                self._group_in_flight.pop(group_id, None)
            else:
                self._group_in_flight[group_id] = cur - 1

    @contextlib.asynccontextmanager
    async def acquire_key_slot(
        self,
        key_id: Optional[str],
        max_concurrency: int,
        *,
        wait_timeout: float = 0.0,
    ) -> AsyncIterator[None]:
        """Atomically acquire a concurrency slot for an API key, guaranteed release in `finally`."""
        limit = int(max_concurrency or 0)
        if not key_id or limit <= 0:
            yield
            return

        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        acquired = False
        while True:
            if self.try_acquire_key_slot(key_id, limit):
                acquired = True
                break
            if wait_timeout <= 0 or time.monotonic() >= deadline:
                cur = self.get_key_in_flight(key_id)
                raise ConcurrencyLimitError(
                    f"API key concurrency limit reached ({cur}/{limit})",
                    scope="api_key",
                    target_id=key_id,
                    limit=limit,
                    in_flight=cur,
                    retry_after=2,
                )
            await asyncio.sleep(0.05)

        try:
            yield
        finally:
            if acquired:
                self.release_key_slot(key_id)

    @contextlib.asynccontextmanager
    async def acquire_node_slot(
        self,
        node_id: str,
        max_concurrency: int,
        *,
        wait_timeout: float = 0.0,
    ) -> AsyncIterator[None]:
        """Atomically acquire a concurrency slot for a GPU node, guaranteed release in `finally`."""
        limit = int(max_concurrency or 0)
        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        acquired = False
        while True:
            if self.try_acquire_node_slot(node_id, limit):
                acquired = True
                break
            if wait_timeout <= 0 or time.monotonic() >= deadline:
                cur = self.get_node_in_flight(node_id)
                raise ConcurrencyLimitError(
                    f"Node '{node_id}' concurrency limit reached ({cur}/{limit})",
                    scope="node",
                    target_id=node_id,
                    limit=limit,
                    in_flight=cur,
                    retry_after=2,
                )
            await asyncio.sleep(0.05)

        try:
            yield
        finally:
            if acquired:
                self.release_node_slot(node_id)

    @contextlib.asynccontextmanager
    async def acquire_group_slot(
        self,
        group_id: Optional[str],
        max_concurrency: int,
        *,
        wait_timeout: float = 0.0,
    ) -> AsyncIterator[None]:
        """Atomically acquire a concurrency slot for a routing group, guaranteed release in `finally`."""
        limit = int(max_concurrency or 0)
        if not group_id or limit <= 0:
            yield
            return

        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        acquired = False
        while True:
            if self.try_acquire_group_slot(group_id, limit):
                acquired = True
                break
            if wait_timeout <= 0 or time.monotonic() >= deadline:
                cur = self.get_group_in_flight(group_id)
                raise ConcurrencyLimitError(
                    f"Group '{group_id}' concurrency limit reached ({cur}/{limit})",
                    scope="group",
                    target_id=group_id,
                    limit=limit,
                    in_flight=cur,
                    retry_after=2,
                )
            await asyncio.sleep(0.05)

        try:
            yield
        finally:
            if acquired:
                self.release_group_slot(group_id)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "key_in_flight": dict(self._key_in_flight),
                "node_in_flight": dict(self._node_in_flight),
                "group_in_flight": dict(self._group_in_flight),
                "tracked_rpm_keys": len(self._rpm_buckets),
            }

    def reset_all(self) -> None:
        with self._lock:
            self._rpm_buckets.clear()
            self._key_in_flight.clear()
            self._node_in_flight.clear()
            self._group_in_flight.clear()

    # ------------------------------------------------------------------
    # Unified API Key Governance Verifier
    # ------------------------------------------------------------------

    @staticmethod
    def _model_permitted(
        allowed_models: Sequence[str],
        requested_model: Optional[str],
        resolved_model: Optional[str] = None,
    ) -> bool:
        if not allowed_models or not requested_model:
            return True
        patterns = [str(m).strip().lower() for m in allowed_models if str(m).strip()]
        if not patterns or "*" in patterns:
            return True

        candidates = [requested_model.strip().lower()]
        if resolved_model and resolved_model.strip():
            rl = resolved_model.strip().lower()
            if rl not in candidates:
                candidates.append(rl)

        for cand in candidates:
            for pat in patterns:
                if cand == pat or fnmatch.fnmatchcase(cand, pat):
                    return True
        return False

    def check_key_access(
        self,
        key_rec: Optional[ApiKeyRecord],
        client_ip: Optional[Any] = None,
        model: Optional[str] = None,
        *,
        resolved_model: Optional[str] = None,
        consume_rpm: bool = True,
        now: Optional[datetime] = None,
        mono_now: Optional[float] = None,
    ) -> KeyAccessResult:
        """Verify enabled status, expiry (403), IP/CIDR allowlist (403), model allowlist (403),
        quota remaining (429), and sliding-window RPM limit (429 + Retry-After).
        """
        if key_rec is None:
            return KeyAccessResult(
                ok=False,
                status_code=401,
                error="Missing or invalid API key",
                code="invalid_api_key",
            )

        if not key_rec.enabled:
            return KeyAccessResult(
                ok=False,
                status_code=403,
                error="API key is disabled or revoked",
                code="key_disabled",
            )

        current_utc = now or datetime.now(timezone.utc)
        if current_utc.tzinfo is None:
            current_utc = current_utc.replace(tzinfo=timezone.utc)
        if key_rec.expires_at:
            exp_dt = parse_iso_dt(key_rec.expires_at)
            if exp_dt is not None and exp_dt <= current_utc:
                return KeyAccessResult(
                    ok=False,
                    status_code=403,
                    error=f"API key '{key_rec.name}' has expired",
                    code="key_expired",
                )

        if key_rec.allow_ips:
            norm_ip = extract_client_ip(client_ip)
            if not is_ip_allowed(norm_ip, key_rec.allow_ips):
                return KeyAccessResult(
                    ok=False,
                    status_code=403,
                    error=f"Client IP '{norm_ip or 'unknown'}' is not permitted for API key '{key_rec.name}'",
                    code="ip_not_allowed",
                )

        if model and key_rec.allowed_models:
            if not self._model_permitted(key_rec.allowed_models, model, resolved_model):
                return KeyAccessResult(
                    ok=False,
                    status_code=403,
                    error=f"Model '{model}' is not permitted for API key '{key_rec.name}'",
                    code="model_not_allowed",
                )

        if key_rec.quota_limit is not None and key_rec.quota_used >= key_rec.quota_limit:
            return KeyAccessResult(
                ok=False,
                status_code=429,
                error=f"API key quota exhausted ({key_rec.quota_used}/{key_rec.quota_limit})",
                code="quota_exceeded",
            )

        if int(key_rec.rpm_limit or 0) > 0:
            ok_rpm, retry_after = self.check_rpm(
                key_rec.id,
                int(key_rec.rpm_limit),
                record=consume_rpm,
                now=mono_now,
            )
            if not ok_rpm:
                ra = max(1, int(math.ceil(retry_after)))
                return KeyAccessResult(
                    ok=False,
                    status_code=429,
                    error=f"Rate limit exceeded ({key_rec.rpm_limit} RPM). Retry after {ra}s.",
                    code="rate_limit_exceeded",
                    retry_after=ra,
                )

        return KeyAccessResult(ok=True, status_code=200)


# ---------------------------------------------------------------------------
# Module Singleton & Convenience Wrappers
# ---------------------------------------------------------------------------


_rate_limiter_instance: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    global _rate_limiter_instance
    if _rate_limiter_instance is None:
        _rate_limiter_instance = RateLimiter()
    return _rate_limiter_instance


def set_rate_limiter(instance: RateLimiter) -> RateLimiter:
    global _rate_limiter_instance
    _rate_limiter_instance = instance
    return instance


def check_key_access(
    key_rec: Optional[ApiKeyRecord],
    client_ip: Optional[Any] = None,
    model: Optional[str] = None,
    *,
    resolved_model: Optional[str] = None,
    consume_rpm: bool = True,
    now: Optional[datetime] = None,
    mono_now: Optional[float] = None,
) -> KeyAccessResult:
    """Module-level convenience wrapper around `get_rate_limiter().check_key_access(...)`."""
    return get_rate_limiter().check_key_access(
        key_rec,
        client_ip,
        model,
        resolved_model=resolved_model,
        consume_rpm=consume_rpm,
        now=now,
        mono_now=mono_now,
    )
