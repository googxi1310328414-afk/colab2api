"""Python-native Google Colab runtime engine built directly on colab_cli & OAuthVault.

Replaces brittle subprocess shelling to `colab` CLI with direct in-process calls to:
- ``colab_cli.client.Client(Prod(), session)`` (account usage, assignments, assign/unassign)
- ``colab_cli.runtime.ColabRuntime`` (Jupyter WS code execution, kernel restart, native drivefs hook)
- ``colab_cli.contents.ContentsClient`` (remote VM file browser & orphan tunnel probe)
- ``colab_cli.state.StateStore`` (isolated per-node session state)

Designed cross-platform with headless Linux servers as the primary deployment target
(POSIX 0600 Ed25519 keys, zero stdin blocking, per-account OAuthVault isolation, zero
global keyring or ``os.environ`` mutations).
"""

from __future__ import annotations

import contextlib
import json
import logging
import mimetypes
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests

from colab2api import SESSIONS_DIR, SSH_DIR
from colab2api.db import Database, get_db, parse_iso_dt, utc_now_iso
from colab2api.oauth_vault import OAuthVault, get_oauth_vault
from colab2api.recipes import HIGH_MEM_UNSUPPORTED_GPUS, get_recipe
from colab2api.schemas import (
    AccountRecord,
    NodeExecResponse,
    NodeRecord,
    RemoteFileEntry,
    SshInfoResponse,
)

logger = logging.getLogger(__name__)

COLAB_DOMAIN = "https://colab.research.google.com"
PROXY_TOKEN_REFRESH_MARGIN_SEC = 600  # Refresh ~1h RuntimeProxyInfo when <= 10m left
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB upload limit via ContentsClient
DEFAULT_REQUEST_TIMEOUT = 120.0
_EXIT_MARKER = "__COLAB2API_SHELL_EXIT__:"
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_URL_EXTRACT_RE = re.compile(r"https?://[^\s'\"<>]+")


class RuntimePreemptedError(RuntimeError):
    """Raised when a Colab assignment disappears from the server (preempted or expired)."""


class SessionNotFoundError(RuntimeError):
    """Raised when a node has no active Colab session state."""


class DriveConsentTimeoutError(TimeoutError):
    """Raised when interactive Google Drive consent times out or is declined."""


class ColabProvisionError(RuntimeError):
    """Raised when allocating a Google Colab VM fails, carrying actionable diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        tried_gpus: Optional[List[str]] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.tried_gpus = list(tried_gpus or [])
        self.retryable = bool(retryable)


_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_RICH_BOX_LINE_RE = re.compile(r"^[\s╭╮╰╯│─━═┌┐└┘┬┴┼├┤]+$")


def sanitize_cli_output(text: str) -> str:
    """Strip ANSI escape codes and Rich traceback box-drawing noise from CLI/SDK output."""
    cleaned = _ANSI_ESCAPE_RE.sub("", str(text or ""))
    lines: List[str] = []
    for raw in cleaned.splitlines():
        s = raw.strip()
        if not s:
            continue
        if _RICH_BOX_LINE_RE.match(s):
            continue
        if s.startswith("│") and s.endswith("│"):
            inner = s.strip("│ ").strip()
            if inner:
                lines.append(inner)
            continue
        lines.append(s)
    return "\n".join(lines)


def _extract_http_status(exc_or_text: Any) -> Optional[int]:
    if isinstance(exc_or_text, Exception):
        try:
            from colab_cli.utils import get_status_code

            code = get_status_code(exc_or_text)
            if code is not None:
                return int(code)
        except Exception:
            pass
        resp = getattr(exc_or_text, "response", None)
        status = getattr(resp, "status_code", None)
        if status is not None:
            return int(status)
        direct_status = getattr(exc_or_text, "status_code", None)
        if isinstance(direct_status, int):
            return int(direct_status)

    low = str(exc_or_text or "").lower()
    for code in (503, 504, 502, 412, 400, 401, 403, 404, 429):
        if f" {code}" in low or f"http {code}" in low or f"({code})" in low or f"status {code}" in low:
            return code
    if "service unavailable" in low:
        return 503
    if "precondition failed" in low or "too many" in low:
        return 412
    if "bad request" in low:
        return 400
    if "unauthorized" in low:
        return 401
    if "forbidden" in low:
        return 403
    return None


def _is_retryable_assign_exc(exc: Exception, status: Optional[int]) -> bool:
    if status == 412:
        return False
    if status in (502, 503, 504, 429):
        return True
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError, TimeoutError)):
        return True
    low = str(exc).lower()
    return any(
        tok in low
        for tok in ("service unavailable", "readtimeout", "timed out", "temporarily unavailable", "502", "503", "504")
    )


def _create_keepalive_runtime(
    url: str,
    token: str,
    *,
    session_name: Optional[str] = None,
    kernel_id: Optional[str] = None,
    session_id: Optional[str] = None,
    on_kernel_started: Optional[Callable[[str], None]] = None,
    on_session_started: Optional[Callable[[str], None]] = None,
    ping_interval: float = 15.0,
) -> Any:
    """Create a ``ColabRuntime`` whose WebSocket sends keepalive pings every 15s (not 60s)."""
    import jupyter_kernel_client
    from colab_cli.runtime import ColabRuntime

    if not isinstance(ColabRuntime, type) or not hasattr(ColabRuntime, "_apply_ws_hook"):
        return ColabRuntime(
            url,
            token,
            session_name=session_name,
            kernel_id=kernel_id,
            session_id=session_id,
            on_kernel_started=on_kernel_started,
            on_session_started=on_session_started,
        )

    class _KeepaliveColabRuntime(ColabRuntime):
        @property
        def kernel_client(self):  # type: ignore[override]
            if not self._kernel_client:
                retries = 3
                backoff = 2
                last_err: Optional[Exception] = None
                for i in range(retries):
                    try:
                        client_kwargs: Dict[str, Any] = {
                            "subprotocol": jupyter_kernel_client.JupyterSubprotocol.DEFAULT,
                            "extra_params": {"colab-runtime-proxy-token": self.token},
                            "ping_interval": ping_interval,
                        }
                        if self.session_id:
                            client_kwargs["session"] = self.session_id

                        if hasattr(jupyter_kernel_client, "ColabKernelClient"):
                            client_cls = jupyter_kernel_client.ColabKernelClient
                            token_kw = "proxy_token"
                        elif hasattr(jupyter_kernel_client, "KernelClient"):
                            client_cls = jupyter_kernel_client.KernelClient
                            token_kw = "token"
                        else:
                            client_cls = jupyter_kernel_client.JupyterKernelClient
                            token_kw = "token"

                        self._kernel_client = client_cls(
                            server_url=self.url,
                            **{token_kw: self.token},
                            kernel_id=self.kernel_id,
                            client_kwargs=client_kwargs,
                            headers={
                                "X-Colab-Client-Agent": "colab-cli",
                                "X-Colab-Runtime-Proxy-Token": self.token,
                            },
                        )
                        self._kernel_client._own_kernel = False
                        self._kernel_client.start()
                        self._apply_ws_hook()

                        if not self.kernel_id and self._kernel_client.id:
                            self.kernel_id = self._kernel_client.id
                            if self.on_kernel_started:
                                self.on_kernel_started(self.kernel_id)
                        if (
                            not self.session_id
                            and self._kernel_client._manager.client.session.session
                        ):
                            self.session_id = self._kernel_client._manager.client.session.session
                            if self.on_session_started:
                                self.on_session_started(self.session_id)
                        break
                    except (
                        requests.exceptions.ReadTimeout,
                        requests.exceptions.ConnectTimeout,
                    ) as exc:
                        last_err = exc
                        if i < retries - 1:
                            time.sleep(backoff ** (i + 1))
                        else:
                            raise last_err
            return self._kernel_client

    return _KeepaliveColabRuntime(
        url,
        token,
        session_name=session_name,
        kernel_id=kernel_id,
        session_id=session_id,
        on_kernel_started=on_kernel_started,
        on_session_started=on_session_started,
    )


def _is_transient_runtime_error(exc: Exception, *, _seen: Optional[set] = None) -> bool:
    """Return True for transient Jupyter WebSocket / transport / dead-kernel disconnects."""
    if isinstance(exc, RuntimePreemptedError):
        return False
    seen = _seen if _seen is not None else set()
    exc_id = id(exc)
    if exc_id in seen or len(seen) > 8:
        return False
    seen.add(exc_id)

    status = _extract_http_status(exc)
    if status in (401, 403, 404):
        return False

    cls_name = type(exc).__name__.lower()
    cls_mod = (type(exc).__module__ or "").lower()
    if "websocket" in cls_name or cls_mod.startswith("websocket"):
        return True

    if isinstance(
        exc,
        (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True

    low = str(exc or "").lower()
    if any(
        tok in low
        for tok in (
            "socket is already closed",
            "socket is closed",
            "connection is already closed",
            "connection closed",
            "unexpected eof",
            "handshake status 502",
            "handshake status 503",
            "handshake status 504",
            "connection was lost",
            "kernel dead",
            "kernel restarting",
            "connection reset",
            "connection aborted",
            "broken pipe",
            "websocket",
            "timed out",
            "readtimeout",
            "connecttimeout",
            "no attribute 'sock'",
            "remote end closed",
            "eof occurred",
            "10053",
            "10054",
            "bad gateway",
            "service unavailable",
        )
    ):
        return True

    cause = getattr(exc, "__cause__", None)
    if isinstance(cause, Exception) and _is_transient_runtime_error(cause, _seen=seen):
        return True
    ctx = getattr(exc, "__context__", None)
    if isinstance(ctx, Exception) and _is_transient_runtime_error(ctx, _seen=seen):
        return True
    return False


def _is_transient_http_error(exc: Exception) -> bool:
    """Return True for transient socket/proxy/5xx transport errors safe to retry on read/idempotent calls."""
    if isinstance(exc, (FileNotFoundError, PermissionError, ValueError, KeyError, RuntimePreemptedError)):
        return False
    low = str(exc or "").lower()
    if any(
        tok in low
        for tok in (
            "nameresolutionerror",
            "failed to resolve",
            "getaddrinfo failed",
            "nodename nor servname",
            "name or service not known",
        )
    ):
        return False
    status = _extract_http_status(exc)
    if status is not None:
        if status in (400, 401, 403, 404, 412):
            return False
        if status in (408, 429, 500, 502, 503, 504):
            return True
    if isinstance(
        exc,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
            ConnectionError,
            TimeoutError,
        ),
    ):
        return True
    if any(
        tok in low
        for tok in (
            "connection aborted",
            "connection reset",
            "remote end closed",
            "remotedisconnected",
            "broken pipe",
            "timed out",
            "readtimeout",
            "connecttimeout",
            "eof occurred",
            "protocolerror",
            "10053",
            "10054",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
        )
    ):
        return True
    return False


def _call_with_transient_retry(
    fn: Callable[[], Any],
    *,
    op_name: str,
    attempts: int = 3,
    delays: Tuple[float, ...] = (0.8, 1.6),
) -> Any:
    """Execute a synchronous Colab HTTP/Contents call with brief backoff on transient socket resets."""
    total = max(1, int(attempts))
    last_exc: Optional[Exception] = None
    for idx in range(total):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if idx + 1 >= total or not _is_transient_http_error(exc):
                raise
            delay = delays[min(idx, len(delays) - 1)] if delays else 0.8
            logger.warning(
                "[ColabEngine] %s transient transport error (%s); retrying (%d/%d) in %.1fs...",
                op_name,
                str(exc)[:180],
                idx + 2,
                total,
                delay,
            )
            if delay > 0:
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def format_colab_provision_error(
    exc_or_text: Any,
    gpu_tier: str,
    *,
    tried_gpus: Optional[List[str]] = None,
    active_assignments_count: int = 0,
) -> str:
    """Translate raw Colab assign exceptions/tracebacks into crisp, actionable Chinese messages."""
    status = _extract_http_status(exc_or_text)
    raw = sanitize_cli_output(str(exc_or_text or ""))
    low = raw.lower()
    tier = (gpu_tier or "GPU").strip().upper()
    tried = [g.strip().upper() for g in (tried_gpus or [tier]) if g]
    tried_label = " → ".join(dict.fromkeys(tried)) or tier

    if status == 412 or "toomanyassignments" in low or "too many" in low or "precondition failed" in low:
        return (
            f"当前 Google Colab 账号同时运行的实例数量已达上限 (HTTP 412)。"
            f"请前往「账号池」检查并释放游离会话，或先停机现有运行中节点后重试。"
        )
    if status in (502, 503, 504) or "service unavailable" in low or "readtimeout" in low or "timed out" in low:
        if active_assignments_count >= 1:
            return (
                f"检测到当前 Google 账号已有 {active_assignments_count} 台运行中的云端实例，"
                f"同时申请 {tried_label} 返回 HTTP {status or 503} (Service Unavailable)。"
                f"Google Colab 在机房繁忙时会动态限制单个账号同时持有多个高阶 GPU。"
                f"建议：前往「账号池」接入第二个 Google 账号进行多号并发扩容，或先停机现有实例后再申请。"
            )
        return (
            f"Google Colab 当前区域 {tried_label} GPU 算力池繁忙或分配超时 (HTTP {status or 503} Service Unavailable)。"
            f"这属于 Google Colab 云端全球高阶卡池临时无空闲卡所致（近期 H100/G4/A100/L4 频繁满载，T4 通常可秒级分配），并非账号或本地配置异常。"
            f"建议：1) 点击卡片上的「自动抢卡排队 (15分钟)」让网关自动多卡轮询等待空闲位；"
            f"2) 点击「改用其他 GPU」或「编辑」切换兼容规格；"
            f"3) 或在 colab.research.google.com 网页端手动连接 GPU 后，于「账号池」同步并接管复用。"
        )
    if status == 400 or "bad request" in low:
        return (
            f"Google Colab 拒绝了 {tried_label} 实例规格请求 (HTTP 400 Bad Request)。"
            f"请确认账号订阅等级支持该 GPU，且未对单规格 GPU（G4/L4/H100/TPU）强制开启 --high-mem。"
        )
    if status in (401, 403) or "reauth_required" in low or "invalid_grant" in low or "unauthorized" in low:
        return (
            f"Google Colab OAuth 凭证已失效或缺少权限 (HTTP {status or 401})。"
            f"请前往「账号池」重新执行 OAuth 授权或重新导入凭证 JSON。"
        )

    # Fallback: keep concise last non-empty error line without traceback frames
    tail_lines = [ln for ln in raw.splitlines() if ln and not ln.startswith(("File ", "Traceback"))]
    summary = tail_lines[-1] if tail_lines else (raw[-300:] or "unknown error")
    return f"Colab {tried_label} 实例分配失败: {summary[:320]}"


@dataclass
class _DriveConsentWaiter:
    node_id: str
    auth_url: str
    event: threading.Event = field(default_factory=threading.Event)
    approved: Optional[bool] = None
    created_at: float = field(default_factory=time.monotonic)


# ---------------------------------------------------------------------------
# Pure Helpers
# ---------------------------------------------------------------------------


def _dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _strip_xssi(text: str) -> str:
    if not text:
        return ""
    if text.startswith(")]}'"):
        parts = text.split("\n", 1)
        return parts[1] if len(parts) > 1 else ""
    return text


def _normalize_remote_path(path: Optional[str], *, default: str = "content") -> str:
    """Normalize a Colab Contents API path (root-relative, no leading slash, no '..')."""
    raw = (path if path is not None else default).strip().replace("\\", "/")
    cleaned = raw.strip("/")
    if not cleaned:
        return default
    parts = [p for p in cleaned.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise ValueError(f"Invalid remote path traversal: {path!r}")
    return "/".join(parts)


def _is_http_auth_or_missing_error(exc: Exception) -> bool:
    """Return True if an exception indicates 401/403/404 from the Colab runtime proxy."""
    try:
        from colab_cli.utils import get_status_code, is_terminal_error

        if is_terminal_error(exc):
            return True
        code = get_status_code(exc)
        if code in (401, 403, 404):
            return True
    except Exception:
        pass

    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status in (401, 403, 404):
        return True

    msg = str(exc).lower()
    return any(tok in msg for tok in ("401", "403", "404", "unauthorized", "forbidden", "not found"))


def _build_env_prelude(env: Optional[Dict[str, str]]) -> str:
    if not env:
        return ""
    lines = ["import os"]
    for key, val in env.items():
        if not _ENV_KEY_RE.fullmatch(str(key)):
            raise ValueError(f"Invalid environment variable name: {key!r}")
        lines.append(f"os.environ[{key!r}] = {str(val)!r}")
    return "\n".join(lines) + "\n"


def _wrap_shell_command(command: str) -> str:
    """Wrap a shell command for streaming execution inside the Colab Python kernel."""
    cmd_repr = repr(command)
    marker_repr = repr(_EXIT_MARKER)
    return (
        "import os, subprocess, sys, threading\n"
        "os.makedirs('/content', exist_ok=True)\n"
        f"_proc = subprocess.Popen(['/bin/bash', '-lc', {cmd_repr}], cwd='/content', "
        "stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', bufsize=1)\n"
        "def _pump(src, dst):\n"
        "    try:\n"
        "        for _line in src:\n"
        "            dst.write(_line)\n"
        "            dst.flush()\n"
        "    finally:\n"
        "        src.close()\n"
        "_t1 = threading.Thread(target=_pump, args=(_proc.stdout, sys.stdout), daemon=True)\n"
        "_t2 = threading.Thread(target=_pump, args=(_proc.stderr, sys.stderr), daemon=True)\n"
        "_t1.start(); _t2.start()\n"
        "_rc = _proc.wait()\n"
        "_t1.join(timeout=5); _t2.join(timeout=5)\n"
        f"print({marker_repr} + str(_rc), flush=True)\n"
    )


def resolve_colab_runtime_options(
    gpu: Optional[str],
    *,
    high_mem: bool = False,
) -> Tuple[Any, Any, Optional[Any]]:
    """Map a GPU/TPU tier string + high_mem flag to `(Variant, Accelerator, Optional[Shape])`.

    Enforces `HIGH_MEM_UNSUPPORTED_GPUS` (`G4`, `L4`, `H100`, `V5E1`, `V6E1`): NEVER returns
    `Shape.HIGH_RAM` for single-shape accelerators (fixing google-colab-cli 0.8.0's HTTP 400 bug).
    """
    from colab_cli.client import Accelerator, Shape, Variant

    tier = (gpu or "CPU").strip().upper()
    if tier in ("V5E1", "V6E1"):
        variant = Variant.TPU
        accelerator = Accelerator[tier]
    elif tier in ("G4", "L4", "A100", "H100", "T4"):
        variant = Variant.GPU
        accelerator = Accelerator[tier]
    elif tier in ("CPU", "NONE", ""):
        variant = Variant.DEFAULT
        accelerator = Accelerator.NONE
    else:
        raise ValueError(f"Unsupported Colab accelerator tier: {gpu!r}")

    if high_mem and tier not in HIGH_MEM_UNSUPPORTED_GPUS:
        shape: Optional[Any] = Shape.HIGH_RAM
    else:
        shape = None

    return variant, accelerator, shape


def build_colab_connect_url(endpoint: str, *, host: str = COLAB_DOMAIN) -> str:
    """Build the official Colab browser attach URL (`?dbu=...#datalabBackendUrl=...`)."""
    ep = (endpoint or "").strip()
    if not ep:
        raise ValueError("Colab endpoint is required to build attach URL")
    host_clean = (host or COLAB_DOMAIN).rstrip("/")
    backend_path = f"/tun/m/{ep}"
    dbu_value = quote(backend_path, safe="")
    fragment_value = f"{host_clean}{backend_path}"
    return (
        f"{host_clean}/notebooks/empty.ipynb"
        f"?dbu={dbu_value}"
        f"#datalabBackendUrl={fragment_value}"
    )


def _apply_session_default_timeout(session: Any, timeout: float) -> Any:
    """Ensure a requests/AuthorizedSession applies an explicit timeout and Content-Length: 0 on empty POSTs."""
    orig_request = getattr(session, "request", None)
    if orig_request is None or getattr(session, "_colab2api_timeout_wrapped", False):
        return session

    def _wrapped_request(method: str, url: str, **kwargs: Any):
        kwargs.setdefault("timeout", timeout)
        if str(method or "").upper() == "POST" and kwargs.get("data") is None and kwargs.get("json") is None:
            hdrs = dict(kwargs.get("headers") or {})
            if not any(k.lower() == "content-length" for k in hdrs):
                hdrs["Content-Length"] = "0"
            kwargs["headers"] = hdrs
        return orig_request(method, url, **kwargs)

    session.request = _wrapped_request
    setattr(session, "_colab2api_timeout_wrapped", True)
    return session


# ---------------------------------------------------------------------------
# ColabEngine
# ---------------------------------------------------------------------------


class ColabEngine:
    """Direct Python engine wrapping Colab REST API, Jupyter WS Runtime, Contents API, and SSH."""

    def __init__(
        self,
        *,
        vault: Optional[OAuthVault] = None,
        db: Optional[Database] = None,
        ssh_dir: Optional[Path] = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        self._vault = vault
        self._db = db
        self.ssh_dir = Path(ssh_dir) if ssh_dir else SSH_DIR
        self.request_timeout = float(request_timeout)
        self._consent_lock = threading.Lock()
        self._drive_consents: Dict[str, _DriveConsentWaiter] = {}

    @property
    def vault(self) -> OAuthVault:
        return self._vault if self._vault is not None else get_oauth_vault()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def _get_global_proxy_url(self) -> Optional[str]:
        try:
            return self.db.get_settings().proxy_url
        except Exception:
            return None

    def _resolve_account(
        self,
        node: Optional[NodeRecord] = None,
        account: Optional[AccountRecord] = None,
    ) -> AccountRecord:
        if account is not None:
            return account
        if node is not None and node.account_id:
            found = self.db.get_account(node.account_id)
            if found is not None:
                return found
        default_acc = self.db.get_default_account()
        if default_acc is None:
            raise ValueError("No Colab account configured")
        return default_acc

    def build_session(self, account: AccountRecord) -> Any:
        """Build a per-account AuthorizedSession with explicit default timeout and proxy rules."""
        session = self.vault.build_authorized_session(
            account,
            global_proxy_url=self._get_global_proxy_url(),
            auto_refresh=True,
            db=self.db,
        )
        return _apply_session_default_timeout(session, self.request_timeout)

    def build_client(self, account: AccountRecord) -> Any:
        """Build a ``colab_cli.client.Client(Prod(), session)`` for an account."""
        from colab_cli.client import Client, Prod

        os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", str(int(self.request_timeout)))
        session = self.build_session(account)
        return Client(Prod(), session)

    # ------------------------------------------------------------------
    # StateStore Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _session_config_path(node: NodeRecord) -> str:
        return node.colab_config_path or str(SESSIONS_DIR / f"{node.id}.json")

    @staticmethod
    def _session_name(node: NodeRecord) -> str:
        return node.colab_session_name or node.id

    def load_session_state(self, node: NodeRecord) -> Optional[Any]:
        from colab_cli.state import StateStore

        cfg_path = self._session_config_path(node)
        if not cfg_path or not Path(cfg_path).exists():
            return None
        try:
            return StateStore(cfg_path).get(self._session_name(node))
        except Exception as exc:
            logger.debug("Failed to read StateStore for %s: %s", node.id, exc)
            return None

    def save_session_state(self, node: NodeRecord, session_state: Any) -> None:
        from colab_cli.state import StateStore

        cfg_path = self._session_config_path(node)
        Path(cfg_path).parent.mkdir(parents=True, exist_ok=True)
        StateStore(cfg_path).add(session_state)

    def remove_session_state(self, node: NodeRecord) -> None:
        from colab_cli.state import StateStore

        cfg_path = self._session_config_path(node)
        if cfg_path and Path(cfg_path).exists():
            with contextlib.suppress(Exception):
                StateStore(cfg_path).remove(self._session_name(node))

    # ------------------------------------------------------------------
    # Account-Level Operations
    # ------------------------------------------------------------------

    def get_usage(self, account: AccountRecord) -> Dict[str, Any]:
        """Fetch live Colab CU balance, hourly burn rate, and active assignment count."""
        info = _call_with_transient_retry(
            lambda: self.build_client(account).get_consumption_user_info(),
            op_name="get_usage",
        )
        return {
            "balance_cu": float(info.paid_compute_units_balance),
            "usage_rate_cu_hr": float(info.consumption_rate_hourly),
            "active_assignments": int(info.assignments_count),
        }

    def list_assignments(self, account: AccountRecord) -> List[Any]:
        """List all server-side Colab runtime assignments for ``account``."""
        return list(
            _call_with_transient_retry(
                lambda: self.build_client(account).list_assignments(),
                op_name="list_assignments",
            )
        )

    def assign_runtime(
        self,
        account: AccountRecord,
        gpu: str,
        high_mem: bool = False,
        *,
        session_name: Optional[str] = None,
        config_path: Optional[str] = None,
        fallback_gpus: Optional[List[str]] = None,
        max_retries: Optional[int] = None,
        retry_backoff_sec: Optional[float] = None,
        queue_wait_minutes: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
        on_log: Optional[Callable[[str, str], None]] = None,
        on_stage: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """Allocate a Colab runtime directly via Python Client with same-nbh reconciliation & optional GPU fallback.

        - NEVER passes ``Shape.HIGH_RAM`` for ``HIGH_MEM_UNSUPPORTED_GPUS`` (G4/L4/H100/V5E1/V6E1).
        - Reuses a single ``notebook_hash`` (``nbh``) per GPU tier across retries AND checks
          ``list_assignments()`` diff after 503/timeout so late-booting VMs are never orphaned.
        - Streams real-time retry/fallback progress via ``on_log`` / ``on_stage``.
        - Optionally walks ``fallback_gpus`` when the primary tier returns persistent HTTP 503/timeout.
        - Honors ``cancel_event`` immediately and unassigns any late in-flight VM if cancelled mid-POST.
        """
        from colab_cli.client import Assignment, Client, Shape, TooManyAssignmentsError
        from colab_cli.state import SessionState, StateStore

        def _is_cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        def _check_cancelled(allocated_obj: Optional[Any] = None) -> None:
            if not _is_cancelled():
                return
            if allocated_obj is not None:
                ep = getattr(allocated_obj, "endpoint", None)
                if isinstance(ep, str) and ep:
                    with contextlib.suppress(Exception):
                        client.unassign(ep)
            raise RuntimeError("Deployment cancelled")

        def _wait_backoff(delay_sec: float) -> None:
            if delay_sec <= 0:
                _check_cancelled()
                return
            if cancel_event is not None:
                if cancel_event.wait(timeout=delay_sec):
                    raise RuntimeError("Deployment cancelled")
            else:
                time.sleep(delay_sec)

        def _log(msg: str, level: str = "info") -> None:
            if _is_cancelled():
                return
            if on_log is not None:
                with contextlib.suppress(Exception):
                    on_log(msg, level)

        def _stage(msg: str) -> None:
            if _is_cancelled():
                return
            if on_stage is not None:
                with contextlib.suppress(Exception):
                    on_stage(msg)

        primary_tier = (gpu or "CPU").strip().upper()
        candidates: List[str] = [primary_tier]
        for fb in fallback_gpus or []:
            cand = str(fb or "").strip().upper()
            if cand and cand not in candidates:
                candidates.append(cand)

        _check_cancelled()
        client = self.build_client(account)
        use_step_api = isinstance(client, Client)

        # Snapshot pre-existing server assignments so we can detect late-booted VMs after 503/timeout
        pre_endpoints: set[str] = set()
        try:
            raw_pre = client.list_assignments()
            if isinstance(raw_pre, (list, tuple, set)):
                for item in raw_pre:
                    ep = getattr(item, "endpoint", None)
                    if isinstance(ep, str) and ep:
                        pre_endpoints.add(ep)
        except Exception:
            pass

        def _find_new_assignment_for(target_accel: Any) -> Optional[Any]:
            try:
                raw_post = client.list_assignments()
                if not isinstance(raw_post, (list, tuple, set)):
                    return None
                target_val = getattr(target_accel, "value", str(target_accel)).upper()
                for item in raw_post:
                    ep = getattr(item, "endpoint", None)
                    if not isinstance(ep, str) or not ep or ep in pre_endpoints:
                        continue
                    item_accel = getattr(item, "accelerator", None)
                    item_val = getattr(item_accel, "value", str(item_accel or "")).upper()
                    if item_val == target_val or not target_val:
                        return item
            except Exception:
                return None
            return None

        res: Any = None
        allocated_tier = primary_tier
        allocated_variant: Any = None
        allocated_accel: Any = None
        allocated_shape: Any = None
        tried_gpus: List[str] = []
        last_exc: Optional[Exception] = None
        last_status: Optional[int] = None

        # Faster per-tier failover when fallback_gpus are configured (1 retry = 2 sweeps)
        has_fallback = len(candidates) > 1
        eff_retries = (1 if has_fallback else 2) if max_retries is None else max(0, int(max_retries))
        eff_backoff = (5.0 if has_fallback else 8.0) if retry_backoff_sec is None else max(0.0, float(retry_backoff_sec))
        max_sweeps = eff_retries + 1

        queue_wait_min = max(0.0, float(queue_wait_minutes or 0.0))
        queue_deadline = (time.monotonic() + queue_wait_min * 60.0) if queue_wait_min > 0 else None

        def _fmt_remaining(rem_sec: float) -> str:
            sec = max(0, int(rem_sec))
            mins, s = divmod(sec, 60)
            return f"{mins}分{s:02d}秒" if mins > 0 else f"{s}秒"

        if queue_deadline is not None:
            _log(
                f"[ColabEngine] 已启用自动抢卡排队模式（最长等待 {queue_wait_min:g} 分钟，轮询候选 GPU: {' -> '.join(candidates)}）...",
                "info",
            )

        if use_step_api:
            # Round-robin sweep across candidates with per-tier nbh tracking & optional auto-queue loop.
            # Trying each fallback GPU on Sweep 1 prevents wasting 65-115s on an exhausted primary GPU
            # before probing a healthy fallback tier.
            tier_opts = {t: resolve_colab_runtime_options(t, high_mem=high_mem) for t in candidates}
            tier_nbh: Dict[str, uuid.UUID] = {t: uuid.uuid4() for t in candidates}
            tier_attempts: Dict[str, int] = {t: 0 for t in candidates}

            sweep = 0
            while res is None:
                _check_cancelled()
                if queue_deadline is None:
                    if sweep >= max_sweeps:
                        break
                elif sweep > 0 and time.monotonic() >= queue_deadline:
                    break

                sweep_last_elapsed = 0.0
                sweep_rotate_note = ""

                for idx, tier in enumerate(candidates):
                    _check_cancelled()
                    if queue_deadline is not None and sweep > 0 and time.monotonic() >= queue_deadline:
                        break
                    if tier not in tried_gpus:
                        tried_gpus.append(tier)
                    variant, accelerator, shape = tier_opts[tier]
                    nbh = tier_nbh[tier]
                    tier_res: Any = None
                    assignment: Any = None

                    if idx > 0 and sweep == 0:
                        _log(
                            f"[ColabEngine] 首选 GPU 暂时无空闲算力，立即轮询尝试备选 GPU: {tier}...",
                            "warning",
                        )

                    if queue_deadline is not None:
                        rem_str = _fmt_remaining(queue_deadline - time.monotonic())
                        _stage(
                            f"Google 卡池繁忙 · 自动抢卡排队中 (第 {sweep + 1} 轮 · 正在尝试 {tier} · 剩余 {rem_str})..."
                        )
                    elif idx > 0:
                        _stage(f"首选 GPU 繁忙，正在自动轮询尝试备选 {tier} (第 {sweep + 1}/{max_sweeps} 轮)...")
                    elif sweep > 0:
                        _stage(f"Colab {tier} 暂时繁忙，正在第 {sweep + 1}/{max_sweeps} 轮重试...")

                    # Step A: Fetch fresh XSRF token (or recover already-assigned VM for this nbh)
                    try:
                        got = client._get_assignment(nbh, variant, accelerator, shape)
                        if isinstance(got, Assignment):
                            _check_cancelled(got)
                            tier_res = got
                        else:
                            assignment = got
                    except Exception as exc:
                        _check_cancelled()
                        last_exc = exc
                        last_status = _extract_http_status(exc)
                        if last_status == 412 or isinstance(exc, TooManyAssignmentsError):
                            raise ColabProvisionError(
                                format_colab_provision_error(exc, tier, tried_gpus=tried_gpus),
                                status_code=412,
                                tried_gpus=tried_gpus,
                                retryable=False,
                            ) from exc
                        if not _is_retryable_assign_exc(exc, last_status):
                            raise ColabProvisionError(
                                format_colab_provision_error(exc, tier, tried_gpus=tried_gpus),
                                status_code=last_status,
                                tried_gpus=tried_gpus,
                                retryable=False,
                            ) from exc
                        _log(
                            f"[ColabEngine] {tier} 预检分配接口繁忙 (HTTP {last_status or 'timeout'})，本轮跳过该档位...",
                            "warning",
                        )
                        continue

                    # Step B: POST /tun/m/assign
                    if tier_res is None:
                        tier_attempts[tier] += 1
                        attempt_label = (
                            f"第 {tier_attempts[tier]} 次排队尝试"
                            if queue_deadline is not None
                            else f"第 {tier_attempts[tier]}/{max_sweeps} 次尝试"
                        )
                        _log(
                            f"[ColabEngine] 申请 {tier}{' 实例' if tier == 'CPU' else ' GPU 实例'} ({attempt_label}, nbh={str(nbh)[:8]})...",
                            "info",
                        )
                        t_post = time.perf_counter()
                        try:
                            tier_res = client._post_assignment(
                                nbh, assignment.token, variant, accelerator, shape
                            )
                            _check_cancelled(tier_res)
                        except Exception as exc:
                            post_elapsed = time.perf_counter() - t_post
                            sweep_last_elapsed = post_elapsed
                            _check_cancelled()
                            last_exc = exc
                            last_status = _extract_http_status(exc)
                            if last_status == 412 or isinstance(exc, TooManyAssignmentsError):
                                raise ColabProvisionError(
                                    format_colab_provision_error(exc, tier, tried_gpus=tried_gpus),
                                    status_code=412,
                                    tried_gpus=tried_gpus,
                                    retryable=False,
                                ) from exc

                            retryable = _is_retryable_assign_exc(exc, last_status)
                            confirmed_unassigned = False

                            # Reconcile uncertain POST immediately using SAME nbh + list_assignments diff
                            if retryable:
                                with contextlib.suppress(Exception):
                                    recon = client._get_assignment(nbh, variant, accelerator, shape)
                                    if isinstance(recon, Assignment):
                                        _check_cancelled(recon)
                                        _log(
                                            f"[ColabEngine] 检测到 {tier} 实例已在后台分配成功 (same-nbh 校验恢复: {recon.endpoint})",
                                            "info",
                                        )
                                        tier_res = recon
                                    else:
                                        confirmed_unassigned = True

                                if tier_res is None:
                                    found_late = _find_new_assignment_for(accelerator)
                                    if found_late is not None:
                                        _check_cancelled(found_late)
                                        _log(
                                            f"[ColabEngine] 从云端会话列表检测到延迟就绪的 {tier} 实例 ({found_late.endpoint})，已自动接管",
                                            "info",
                                        )
                                        tier_res = found_late

                            if tier_res is None:
                                if not retryable:
                                    raise ColabProvisionError(
                                        format_colab_provision_error(exc, tier, tried_gpus=tried_gpus),
                                        status_code=last_status,
                                        tried_gpus=tried_gpus,
                                        retryable=False,
                                    ) from exc

                                will_retry_later = (
                                    (queue_deadline is not None and time.monotonic() < queue_deadline)
                                    or (queue_deadline is None and (sweep + 1) < max_sweeps)
                                )
                                rotate_note = ""
                                if confirmed_unassigned and will_retry_later:
                                    # Old nbh is 100% confirmed unassigned on server; rotate nbh so Google can route
                                    # the next sweep to a different backend cell / zone without risking duplicate VMs.
                                    new_nbh = uuid.uuid4()
                                    tier_nbh[tier] = new_nbh
                                    rotate_note = f"，已切换新 nbh={str(new_nbh)[:8]} 避开拥塞分区"
                                    sweep_rotate_note = rotate_note

                                if idx + 1 < len(candidates):
                                    next_tier = candidates[idx + 1]
                                    _log(
                                        f"[ColabEngine] {tier} 暂时繁忙 (HTTP {last_status or 'timeout'}, 耗时 {post_elapsed:.1f}s)"
                                        f"{rotate_note}，立即轮询下一个候选 {next_tier}...",
                                        "warning",
                                    )
                                    if post_elapsed < 1.0 and eff_backoff > 0:
                                        _wait_backoff(min(eff_backoff, 1.0))
                                elif not will_retry_later:
                                    _log(
                                        f"[ColabEngine] {tier} 分配失败 (HTTP {last_status or 'timeout'}, 耗时 {post_elapsed:.1f}s，已尝试 {tier_attempts[tier]} 次)",
                                        "warning",
                                    )

                    if tier_res is not None:
                        _check_cancelled(tier_res)
                        res = tier_res
                        allocated_tier = tier
                        allocated_variant = variant
                        allocated_accel = accelerator
                        allocated_shape = shape
                        break

                if res is not None:
                    break

                # Decide inter-sweep sleep & whether to continue
                if queue_deadline is not None:
                    rem_sec = queue_deadline - time.monotonic()
                    if rem_sec <= 0:
                        _log(
                            f"[ColabEngine] 自动抢卡排队已达上限 ({queue_wait_min:g} 分钟，共完成 {sweep + 1} 轮轮询)，仍无可用 GPU 算力。",
                            "warning",
                        )
                        break
                    if retry_backoff_sec is not None:
                        delay = min(eff_backoff, rem_sec)
                    elif sweep_last_elapsed >= 25.0:
                        delay = min(4.0, rem_sec)
                    else:
                        delay = min(max(eff_backoff, 5.0), 15.0, rem_sec)
                    rem_str = _fmt_remaining(rem_sec)
                    _log(
                        f"[ColabEngine] 第 {sweep + 1} 轮抢卡未命中 ({'/'.join(candidates)} 均繁忙, HTTP {last_status or 'timeout'})"
                        f"{sweep_rotate_note}，{delay:.0f}s 后开始第 {sweep + 2} 轮（队列剩余 {rem_str}）...",
                        "warning",
                    )
                    _stage(
                        f"Google 卡池繁忙 · 第 {sweep + 1} 轮未命中，{delay:.0f}s 后第 {sweep + 2} 轮抢卡 (剩余 {rem_str})..."
                    )
                    _wait_backoff(delay)
                else:
                    if sweep + 1 >= max_sweeps:
                        break
                    delay = eff_backoff * (2**sweep)
                    if sweep_last_elapsed >= 25.0:
                        delay = min(delay, 2.0 if has_fallback else 4.0)
                    _log(
                        f"[ColabEngine] {'/'.join(candidates)} 暂时繁忙 (HTTP {last_status or 'timeout'}, 耗时 {sweep_last_elapsed:.1f}s)，"
                        f"{delay:.0f}s 后重试{sweep_rotate_note or ''}...",
                        "warning",
                    )
                    _stage(
                        f"Colab {'/'.join(candidates)} 暂时繁忙 (HTTP {last_status or 503}, 耗时 {sweep_last_elapsed:.0f}s)，"
                        f"{delay:.0f}s 后第 {sweep + 2}/{max_sweeps} 轮重试..."
                    )
                    _wait_backoff(delay)

                sweep += 1
        else:
            # Compatible path for mocked/custom Client objects implementing `assign(...)`
            sweep = 0
            while res is None:
                _check_cancelled()
                if queue_deadline is None:
                    if sweep >= 1:
                        break
                elif sweep > 0 and time.monotonic() >= queue_deadline:
                    break

                for idx, tier in enumerate(candidates):
                    _check_cancelled()
                    if tier not in tried_gpus:
                        tried_gpus.append(tier)
                    variant, accelerator, shape = resolve_colab_runtime_options(tier, high_mem=high_mem)
                    nbh = uuid.uuid4()
                    tier_res = None

                    if idx > 0:
                        _log(
                            f"[ColabEngine] 首选 GPU 暂时无空闲算力，自动降级尝试备选 GPU: {tier}...",
                            "warning",
                        )
                        _stage(f"首选 GPU 繁忙，正在自动降级申请 {tier} 实例...")

                    per_tier_attempts = 1 if queue_deadline is not None else (eff_retries + 1)
                    for attempt in range(per_tier_attempts):
                        _check_cancelled()
                        _log(
                            f"[ColabEngine] 申请 {tier} GPU 实例 (第 {attempt + 1}/{per_tier_attempts} 次尝试, nbh={str(nbh)[:8]})...",
                            "info",
                        )
                        try:
                            tier_res = client.assign(
                                nbh,
                                variant=variant,
                                accelerator=accelerator,
                                shape=shape,
                            )
                            _check_cancelled(tier_res)
                            break
                        except Exception as exc:
                            _check_cancelled()
                            last_exc = exc
                            last_status = _extract_http_status(exc)
                            if last_status == 412 or isinstance(exc, TooManyAssignmentsError):
                                raise ColabProvisionError(
                                    format_colab_provision_error(exc, tier, tried_gpus=tried_gpus),
                                    status_code=412,
                                    tried_gpus=tried_gpus,
                                    retryable=False,
                                ) from exc
                            retryable = _is_retryable_assign_exc(exc, last_status)
                            if retryable:
                                found_late = _find_new_assignment_for(accelerator)
                                if found_late is not None:
                                    _check_cancelled(found_late)
                                    _log(
                                        f"[ColabEngine] 从云端会话列表检测到延迟就绪的 {tier} 实例 ({found_late.endpoint})，已自动接管",
                                        "info",
                                    )
                                    tier_res = found_late
                                    break
                            if not retryable:
                                raise ColabProvisionError(
                                    format_colab_provision_error(exc, tier, tried_gpus=tried_gpus),
                                    status_code=last_status,
                                    tried_gpus=tried_gpus,
                                    retryable=False,
                                ) from exc
                            if attempt + 1 >= per_tier_attempts:
                                break
                            delay = eff_backoff * (2**attempt)
                            _log(
                                f"[ColabEngine] {tier} 暂时繁忙 (HTTP {last_status or 'timeout'})，{delay:.0f}s 后重试...",
                                "warning",
                            )
                            _stage(
                                f"Colab {tier} 暂时繁忙 (HTTP {last_status or 503})，{delay:.0f}s 后重试 ({attempt + 1}/{eff_retries})..."
                            )
                            _wait_backoff(delay)

                    if tier_res is not None:
                        _check_cancelled(tier_res)
                        res = tier_res
                        allocated_tier = tier
                        allocated_variant = variant
                        allocated_accel = accelerator
                        allocated_shape = shape
                        break

                if res is not None or queue_deadline is None:
                    break
                rem_sec = queue_deadline - time.monotonic()
                if rem_sec <= 0:
                    break
                _wait_backoff(min(eff_backoff, rem_sec))
                sweep += 1

        if res is None:
            friendly = format_colab_provision_error(
                last_exc or "503 Service Unavailable",
                primary_tier,
                tried_gpus=tried_gpus,
                active_assignments_count=len(pre_endpoints),
            )
            raise ColabProvisionError(
                friendly,
                status_code=last_status or 503,
                tried_gpus=tried_gpus,
                retryable=True,
            ) from last_exc

        proxy_info = getattr(res, "runtime_proxy_info", None)
        token = proxy_info.token if proxy_info is not None else getattr(res, "runtime_proxy_token", "")
        url = proxy_info.url if proxy_info is not None else ""
        expires_at = proxy_info.expires_at() if proxy_info is not None and hasattr(proxy_info, "expires_at") else None
        endpoint = res.endpoint

        sname = session_name or f"sess-{uuid.uuid4().hex[:8]}"
        sess_state = SessionState(
            name=sname,
            token=token,
            url=url,
            endpoint=endpoint,
            token_expires_at=expires_at,
            variant=allocated_variant.value,
            accelerator=allocated_accel.value,
            machine_shape=Shape.HIGH_RAM.name if allocated_shape == Shape.HIGH_RAM else Shape.STANDARD.name,
        )
        if config_path:
            Path(config_path).parent.mkdir(parents=True, exist_ok=True)
            StateStore(str(config_path)).add(sess_state)
        return sess_state

    def unassign_runtime(
        self,
        account: AccountRecord,
        endpoint: str,
        *,
        config_path: Optional[str] = None,
        session_name: Optional[str] = None,
    ) -> bool:
        """Unassign a Colab runtime endpoint and prune its local StateStore entry if provided."""
        from colab_cli.runtime import ColabRuntime
        from colab_cli.state import StateStore

        if config_path and session_name and Path(config_path).exists():
            try:
                store = StateStore(str(config_path))
                sess = store.get(session_name)
                if sess is not None:
                    with contextlib.suppress(Exception):
                        rt = ColabRuntime(sess.url, sess.token, kernel_id=sess.kernel_id)
                        rt.stop(shutdown_kernel=True)
                    store.remove(session_name)
            except Exception as exc:
                logger.debug("Best-effort kernel shutdown before unassign failed: %s", exc)

        _call_with_transient_retry(
            lambda: self.build_client(account).unassign(endpoint),
            op_name=f"unassign({endpoint})",
        )
        return True

    # ------------------------------------------------------------------
    # Proxy JWT Auto-Refresh & Preemption Detection
    # ------------------------------------------------------------------

    @staticmethod
    def needs_proxy_refresh(
        node: NodeRecord,
        session_state: Optional[Any] = None,
        *,
        margin_sec: int = PROXY_TOKEN_REFRESH_MARGIN_SEC,
        now: Optional[datetime] = None,
    ) -> bool:
        """Return True if the runtime proxy JWT is missing or within ``margin_sec`` of expiry."""
        if session_state is None or not getattr(session_state, "token", None) or not getattr(session_state, "url", None):
            return True

        current = now or datetime.now(timezone.utc)
        exp_dt = getattr(session_state, "token_expires_at", None)
        if isinstance(exp_dt, str):
            exp_dt = parse_iso_dt(exp_dt)
        if exp_dt is None and node.proxy_token_expires_at:
            exp_dt = parse_iso_dt(node.proxy_token_expires_at)
        if exp_dt is None:
            return True
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        else:
            exp_dt = exp_dt.astimezone(timezone.utc)
        return (exp_dt - current).total_seconds() <= margin_sec

    def refresh_node_proxy_token(
        self,
        node: NodeRecord,
        account: Optional[AccountRecord] = None,
        *,
        force: bool = False,
        margin_sec: int = PROXY_TOKEN_REFRESH_MARGIN_SEC,
        now: Optional[datetime] = None,
    ) -> Optional[Any]:
        """Refresh a node's ~1h RuntimeProxyInfo JWT via ``list_assignments()``.

        - If the local token is still valid beyond ``margin_sec`` (default 10m) and ``force`` is False,
          returns the cached ``SessionState`` without making a network request.
        - If refreshed, updates both local ``StateStore`` and SQLite ``proxy_url`` / ``proxy_token_expires_at``.
        - If the node's endpoint has vanished from ``list_assignments()`` (VM preempted / terminated),
          prunes local ``StateStore``, marks the node ``offline`` in SQLite cleanly, and returns ``None``.
        """
        from colab_cli.state import SessionState

        sess = self.load_session_state(node)
        endpoint = node.colab_endpoint or (sess.endpoint if sess is not None else None)
        if not endpoint:
            raise SessionNotFoundError(f"Node '{node.id}' has no active Colab endpoint")

        if not force and sess is not None and not self.needs_proxy_refresh(
            node, sess, margin_sec=margin_sec, now=now
        ):
            exp_iso = _dt_to_iso(getattr(sess, "token_expires_at", None))
            if node.proxy_url != sess.url or (exp_iso and node.proxy_token_expires_at != exp_iso):
                self.db.update_node(
                    node.id,
                    proxy_url=sess.url,
                    proxy_token_expires_at=exp_iso or node.proxy_token_expires_at,
                )
            return sess

        acc = self._resolve_account(node=node, account=account)
        assignments = self.list_assignments(acc)
        target = next((a for a in assignments if a.endpoint == endpoint), None)

        if target is None:
            # VM was preempted or reclaimed server-side!
            logger.warning("Colab endpoint %s for node %s disappeared (preempted).", endpoint, node.id)
            self.remove_session_state(node)
            self.db.update_node(
                node.id,
                status="offline",
                stage="Colab VM 已被系统回收或抢占",
                error_message=f"Colab runtime {endpoint} is no longer assigned (preempted or expired).",
                proxy_url=None,
                proxy_token_expires_at=None,
                queue_running=0,
                queue_pending=0,
            )
            return None

        proxy_info = target.runtime_proxy_info
        expires_dt = (
            proxy_info.expires_at()
            if hasattr(proxy_info, "expires_at")
            else datetime.now(timezone.utc) + timedelta(seconds=int(getattr(proxy_info, "token_expires_in_seconds", 3600)))
        )
        expires_iso = _dt_to_iso(expires_dt)

        if sess is None:
            variant_val = target.variant.name if hasattr(target.variant, "name") else str(target.variant)
            accel_val = target.accelerator.value if hasattr(target.accelerator, "value") else str(target.accelerator)
            shape_val = target.machine_shape.name if hasattr(target.machine_shape, "name") else str(target.machine_shape)
            sess = SessionState(
                name=self._session_name(node),
                token=proxy_info.token,
                url=proxy_info.url,
                endpoint=target.endpoint,
                token_expires_at=expires_dt,
                variant=variant_val,
                accelerator=accel_val,
                machine_shape=shape_val,
            )
        else:
            sess.token = proxy_info.token
            sess.url = proxy_info.url
            sess.endpoint = target.endpoint
            sess.token_expires_at = expires_dt

        self.save_session_state(node, sess)
        self.db.update_node(
            node.id,
            colab_endpoint=target.endpoint,
            proxy_url=sess.url,
            proxy_token_expires_at=expires_iso,
        )
        return sess

    def ensure_valid_session(
        self,
        node: NodeRecord,
        account: Optional[AccountRecord] = None,
        *,
        force_refresh: bool = False,
    ) -> Any:
        """Return a valid ``SessionState`` (refreshing JWT if near expiry) or raise ``RuntimePreemptedError``."""
        sess = self.refresh_node_proxy_token(node, account=account, force=force_refresh)
        if sess is None:
            raise RuntimePreemptedError(
                f"Colab VM for node '{node.id}' ({node.colab_endpoint}) was preempted or terminated."
            )
        return sess

    # ------------------------------------------------------------------
    # Native Python Google Drive Mount Hook (Headless + Non-Blocking Web Consent)
    # ------------------------------------------------------------------

    def build_drivefs_hook(
        self,
        node: NodeRecord,
        account: AccountRecord,
        *,
        endpoint: Optional[str] = None,
        session: Optional[Any] = None,
        colab_domain: str = COLAB_DOMAIN,
        consent_timeout_sec: float = 300.0,
        on_consent_required: Optional[Callable[[str], None]] = None,
        on_log: Optional[Callable[[str, str], None]] = None,
        state_out: Optional[Dict[str, Any]] = None,
    ) -> Callable[[Dict[str, Any], Any], bool]:
        """Build a non-blocking ``colab_request`` hook for Google Drive ``dfs_ephemeral`` auth.

        Uses the account's own ``AuthorizedSession`` (never global keyring or ``stdin``).
        - If ``dryrun=true`` returns ``success=true``, mounts headlessly without pause.
        - If ``dryrun=true`` returns ``success=false``, records ``pending_drive_auth_url`` on
          the node and waits on an in-memory ``threading.Event`` resolved by
          ``confirm_drive_consent(node.id)`` (or times out cleanly).
        """
        ep = endpoint or node.colab_endpoint
        if not ep:
            sess = self.load_session_state(node)
            ep = sess.endpoint if sess is not None else None
        if not ep:
            raise ValueError(f"Cannot build drivefs_hook without Colab endpoint for node '{node.id}'")

        def _log(msg: str, level: str = "info") -> None:
            if on_log is not None:
                with contextlib.suppress(Exception):
                    on_log(msg, level)

        def drivefs_hook(deserialize_msg: Dict[str, Any], wsclient: Any) -> bool:
            content = deserialize_msg.get("content", {}) or {}
            req_info = content.get("request", {}) or {}
            if req_info.get("authType") != "dfs_ephemeral":
                return False

            msg_id = (deserialize_msg.get("metadata") or {}).get("colab_msg_id")
            url = f"{colab_domain.rstrip('/')}/tun/m/credentials-propagation/{ep}"
            params = {
                "authuser": "0",
                "authtype": "dfs_ephemeral",
                "version": "2",
                "dryrun": "true",
                "propagate": "true",
                "record": "false",
            }
            _log(f"Intercepted Google Drive auth request (dfs_ephemeral) for {ep}", "info")

            auth_sess = session if session is not None else self.build_session(account)

            # Step 1: GET XSRF token
            resp_get = auth_sess.request("GET", url, params=params)
            status_get = getattr(resp_get, "status_code", 200)
            xsrf_token = None
            if status_get == 200:
                try:
                    xsrf_token = json.loads(_strip_xssi(resp_get.text)).get("token")
                except Exception:
                    xsrf_token = None
            headers = {"x-goog-colab-token": xsrf_token or ""}

            # Step 2: Dry-run POST to check pre-authorization
            resp_dry = auth_sess.request(
                "POST",
                url,
                params=params,
                headers=headers,
                files={"file_id": (None, "empty.ipynb")},
            )
            try:
                dry_data = json.loads(_strip_xssi(resp_dry.text))
            except Exception as exc:
                _log(f"Drive dryrun response parse error: {exc}", "error")
                if state_out is not None:
                    state_out.update({"propagated": False, "error": str(exc)})
                return True

            if not dry_data.get("success"):
                auth_uri = str(dry_data.get("unauthorized_redirect_uri") or "").strip()
                if state_out is not None:
                    state_out["auth_url"] = auth_uri
                    state_out["consent_required"] = True

                waiter = _DriveConsentWaiter(node_id=node.id, auth_url=auth_uri)
                with self._consent_lock:
                    self._drive_consents[node.id] = waiter

                with contextlib.suppress(Exception):
                    self.db.update_node(
                        node.id,
                        pending_drive_auth_url=auth_uri or None,
                        stage="等待 Google Drive 授权确认...",
                    )
                _log(
                    f"Google Drive consent required. Open URL and click Confirm: {auth_uri}",
                    "warning",
                )
                if on_consent_required is not None and auth_uri:
                    with contextlib.suppress(Exception):
                        on_consent_required(auth_uri)

                signaled = waiter.event.wait(timeout=max(0.1, float(consent_timeout_sec)))

                with self._consent_lock:
                    if self._drive_consents.get(node.id) is waiter:
                        self._drive_consents.pop(node.id, None)
                with contextlib.suppress(Exception):
                    self.db.update_node(node.id, pending_drive_auth_url=None)

                if not signaled or waiter.approved is False:
                    reason = "declined" if waiter.approved is False else "timeout"
                    _log(f"Google Drive consent {reason}; skipping Drive mount (falling back to local SSD).", "warning")
                    if state_out is not None:
                        state_out.update({"propagated": False, "reason": reason})
                    # Send an empty reply so the kernel doesn't hang waiting forever if possible
                    with contextlib.suppress(Exception):
                        reply = wsclient.session.msg(
                            "input_reply",
                            {"value": {"type": "colab_reply", "colab_msg_id": msg_id, "error": f"drive_consent_{reason}"}},
                        )
                        if "header" in deserialize_msg:
                            reply["parent_header"] = deserialize_msg["header"]
                        wsclient.stdin_channel.send(reply)
                    return True

            # Step 3: Propagate credentials (dryrun=false)
            params["dryrun"] = "false"
            resp_prop = auth_sess.request(
                "POST",
                url,
                params=params,
                headers=headers,
                files={"file_id": (None, "empty.ipynb")},
            )
            status_prop = getattr(resp_prop, "status_code", 500)
            if status_prop == 200:
                _log("Google Drive credentials propagated; resuming mount.", "info")
                if state_out is not None:
                    state_out["propagated"] = True
                reply = wsclient.session.msg(
                    "input_reply",
                    {"value": {"type": "colab_reply", "colab_msg_id": msg_id}},
                )
                if "header" in deserialize_msg:
                    reply["parent_header"] = deserialize_msg["header"]
                wsclient.stdin_channel.send(reply)
            else:
                err_txt = f"Drive credential propagation failed (HTTP {status_prop}): {getattr(resp_prop, 'text', '')[:300]}"
                _log(err_txt, "error")
                if state_out is not None:
                    state_out.update({"propagated": False, "error": err_txt})
            return True

        return drivefs_hook

    def confirm_drive_consent(self, node_id: str, *, approved: bool = True) -> Dict[str, Any]:
        """Resolve a pending non-blocking Google Drive consent waiter for ``node_id``."""
        with self._consent_lock:
            waiter = self._drive_consents.get(node_id)
            if waiter is not None:
                waiter.approved = bool(approved)
                waiter.event.set()
                had_waiter = True
            else:
                had_waiter = False

        with contextlib.suppress(Exception):
            self.db.update_node(node_id, pending_drive_auth_url=None)

        return {
            "ok": True,
            "node_id": node_id,
            "approved": bool(approved),
            "pending_resolved": had_waiter,
        }

    def get_pending_drive_auth_url(self, node_id: str) -> Optional[str]:
        with self._consent_lock:
            waiter = self._drive_consents.get(node_id)
            return waiter.auth_url if waiter is not None else None

    def mount_google_drive(
        self,
        node: NodeRecord,
        account: Optional[AccountRecord] = None,
        *,
        mount_path: str = "/content/drive",
        consent_timeout_sec: float = 300.0,
        on_consent_required: Optional[Callable[[str], None]] = None,
        on_log: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        """Mount Google Drive inside the remote Colab VM using our non-blocking ``drivefs_hook``."""
        from colab_cli.runtime import ColabRuntime

        acc = self._resolve_account(node=node, account=account)
        sess = self.ensure_valid_session(node, account=acc)
        hook_state: Dict[str, Any] = {}

        def _on_kernel(kid: str) -> None:
            sess.kernel_id = kid
            self.save_session_state(node, sess)

        def _on_sess(sid: str) -> None:
            sess.session_id = sid
            self.save_session_state(node, sess)

        runtime = ColabRuntime(
            sess.url,
            sess.token,
            session_name=sess.name,
            kernel_id=sess.kernel_id,
            session_id=sess.session_id,
            on_kernel_started=_on_kernel,
            on_session_started=_on_sess,
        )
        runtime.colab_request_hook = self.build_drivefs_hook(
            node,
            acc,
            endpoint=sess.endpoint,
            consent_timeout_sec=consent_timeout_sec,
            on_consent_required=on_consent_required,
            on_log=on_log,
            state_out=hook_state,
        )

        safe_mount = mount_path.replace("'", "")
        code = (
            "import os\n"
            f"if os.path.isdir('{safe_mount}/MyDrive'):\n"
            "    print('DRIVE_ALREADY_MOUNTED', flush=True)\n"
            "else:\n"
            "    from google.colab import drive\n"
            f"    drive.mount('{safe_mount}')\n"
            "    print('DRIVE_MOUNT_OK', flush=True)\n"
        )
        stdout_parts: List[str] = []
        stderr_parts: List[str] = []
        error_msg: Optional[str] = None
        try:
            outputs = runtime.execute_code(
                code,
                allow_stdin=True,
                stdin_hook=lambda _prompt: "",
                timeout=max(60.0, float(consent_timeout_sec) + 60.0),
            )
            for out in outputs or []:
                otype = out.get("output_type")
                if otype == "stream":
                    if out.get("name") == "stderr":
                        stderr_parts.append(str(out.get("text", "")))
                    else:
                        stdout_parts.append(str(out.get("text", "")))
                elif otype == "error":
                    error_msg = f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"
        except Exception as exc:
            error_msg = str(exc)
        finally:
            runtime.stop()

        stdout = "".join(stdout_parts)
        stderr = "".join(stderr_parts)
        mounted = (
            error_msg is None
            and ("DRIVE_MOUNT_OK" in stdout or "DRIVE_ALREADY_MOUNTED" in stdout or bool(hook_state.get("propagated")))
        )
        return {
            "ok": mounted,
            "mounted": mounted,
            "mount_path": safe_mount,
            "stdout": stdout,
            "stderr": stderr,
            "error": error_msg or hook_state.get("error") or hook_state.get("reason"),
            "hook_state": hook_state,
        }

    # ------------------------------------------------------------------
    # Remote Code Execution, Kernel Restart & ContentsClient Files
    # ------------------------------------------------------------------

    def _run_with_jwt_retry(
        self,
        node: NodeRecord,
        account: Optional[AccountRecord],
        fn: Callable[[Any], Any],
    ) -> Any:
        acc = self._resolve_account(node=node, account=account)
        sess = self.ensure_valid_session(node, account=acc)
        try:
            return fn(sess)
        except Exception as exc:
            if not _is_http_auth_or_missing_error(exc):
                raise
            logger.info("Remote call hit 401/403/404 on node %s; refreshing proxy JWT and retrying once.", node.id)
            fresh_sess = self.ensure_valid_session(node, account=acc, force_refresh=True)
            return fn(fresh_sess)

    def exec_code(
        self,
        node: NodeRecord,
        code: str,
        *,
        account: Optional[AccountRecord] = None,
        shell: bool = False,
        timeout: float = 120.0,
        env: Optional[Dict[str, str]] = None,
        on_output: Optional[Callable[[str, str], None]] = None,
        max_retries: int = 0,
        cancel_event: Optional[threading.Event] = None,
    ) -> NodeExecResponse:
        """Execute Python or bash shell code on a Colab node via ``ColabRuntime``."""
        from colab_cli.runtime import ColabRuntime

        if not (code or "").strip():
            raise ValueError("code cannot be empty")

        prelude = "import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')\n"
        prelude += _build_env_prelude(env)
        payload_code = prelude + (_wrap_shell_command(code) if shell else code)
        t0 = time.perf_counter()

        def _do_exec(sess: Any) -> NodeExecResponse:
            def _on_kernel(kid: str) -> None:
                sess.kernel_id = kid
                self.save_session_state(node, sess)

            def _on_sess(sid: str) -> None:
                sess.session_id = sid
                self.save_session_state(node, sess)

            runtime = _create_keepalive_runtime(
                sess.url,
                sess.token,
                session_name=sess.name,
                kernel_id=sess.kernel_id,
                session_id=sess.session_id,
                on_kernel_started=_on_kernel,
                on_session_started=_on_sess,
            )

            stdout_chunks: List[str] = []
            stderr_chunks: List[str] = []
            tb_lines: List[str] = []

            def _output_hook(out: Dict[str, Any]) -> None:
                otype = out.get("output_type")
                if otype == "stream":
                    txt = str(out.get("text", ""))
                    name = out.get("name", "stdout")
                    if name == "stderr":
                        if on_output is not None:
                            for ln in txt.splitlines():
                                if ln.strip():
                                    on_output(ln, "error")
                    else:
                        if on_output is not None:
                            for ln in txt.splitlines():
                                if ln.strip() and not ln.startswith(_EXIT_MARKER):
                                    on_output(ln, "info")
                elif otype == "error":
                    if on_output is not None:
                        ename = out.get("ename", "Error")
                        evalue = out.get("evalue", "")
                        on_output(f"{ename}: {evalue}", "error")

            try:
                outputs = runtime.execute_code(
                    payload_code,
                    output_hook=_output_hook,
                    timeout=timeout if timeout and timeout > 0 else None,
                )
            finally:
                with contextlib.suppress(Exception):
                    runtime.stop()

            for out in outputs or []:
                otype = out.get("output_type")
                if otype == "stream":
                    txt = str(out.get("text", ""))
                    if out.get("name") == "stderr":
                        stderr_chunks.append(txt)
                    else:
                        stdout_chunks.append(txt)
                elif "data" in out:
                    data = out.get("data") or {}
                    plain = data.get("text/plain")
                    if plain is not None:
                        stdout_chunks.append(str(plain) + "\n")
                elif otype == "error":
                    tb = out.get("traceback") or []
                    if tb:
                        tb_lines.extend(str(x) for x in tb)
                    else:
                        tb_lines.append(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}")

            stdout_text = "".join(stdout_chunks)
            stderr_text = "".join(stderr_chunks)
            traceback_text = "\n".join(tb_lines).strip() or None
            exit_code = 1 if traceback_text else 0

            if shell:
                cleaned_lines: List[str] = []
                for ln in stdout_text.splitlines(keepends=True):
                    if ln.startswith(_EXIT_MARKER):
                        try:
                            exit_code = int(ln[len(_EXIT_MARKER):].strip())
                        except ValueError:
                            exit_code = 1
                    else:
                        cleaned_lines.append(ln)
                stdout_text = "".join(cleaned_lines)

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return NodeExecResponse(
                ok=(exit_code == 0 and traceback_text is None),
                node_id=node.id,
                shell=shell,
                stdout=stdout_text,
                stderr=stderr_text,
                traceback=traceback_text,
                exit_code=exit_code,
                elapsed_ms=elapsed_ms,
            )

        total_retries = max(0, int(max_retries))
        for attempt in range(total_retries + 1):
            try:
                return self._run_with_jwt_retry(node, account, _do_exec)
            except Exception as exc:
                if attempt >= total_retries or not _is_transient_runtime_error(exc):
                    raise
                if cancel_event is not None and cancel_event.is_set():
                    raise
                warn_msg = (
                    f"[ColabEngine] 远程执行连接中断 ({exc})，刷新代理通道后自动重试 ({attempt + 1}/{total_retries})..."
                )
                logger.warning("Node %s %s", node.id, warn_msg)
                if on_output is not None:
                    with contextlib.suppress(Exception):
                        on_output(warn_msg, "warning")
                # Force-refresh proxy JWT (also detects VM preemption immediately) and cleanly terminate stale kernel
                fresh_sess = self.ensure_valid_session(node, account=account, force_refresh=True)
                old_kid = getattr(fresh_sess, "kernel_id", None)
                if old_kid:
                    with contextlib.suppress(Exception):
                        ColabRuntime(fresh_sess.url, fresh_sess.token, kernel_id=old_kid).stop(shutdown_kernel=True)
                fresh_sess.kernel_id = None
                fresh_sess.session_id = None
                self.save_session_state(node, fresh_sess)
                delay = min(6.0, 2.5 * (attempt + 1))
                if cancel_event is not None:
                    if cancel_event.wait(delay):
                        raise
                else:
                    time.sleep(delay)
        raise RuntimeError("Unreachable retry exhaustion in exec_code")

    def list_files(
        self,
        node: NodeRecord,
        path: str = "content",
        *,
        account: Optional[AccountRecord] = None,
    ) -> List[RemoteFileEntry]:
        """List files/directories on a Colab VM via ``ContentsClient``."""
        from colab_cli.contents import ContentsClient

        norm_path = _normalize_remote_path(path, default="content")

        def _do_list(sess: Any) -> List[RemoteFileEntry]:
            data = ContentsClient(sess).list_dir(norm_path)
            if not isinstance(data, dict):
                return []
            raw_items = data.get("content") if data.get("type") == "directory" else [data]
            entries: List[RemoteFileEntry] = []
            for item in raw_items or []:
                if not isinstance(item, dict):
                    continue
                entries.append(
                    RemoteFileEntry(
                        name=str(item.get("name") or ""),
                        path=str(item.get("path") or norm_path),
                        type=str(item.get("type") or "file"),
                        size=int(item["size"]) if item.get("size") is not None else None,
                        mimetype=item.get("mimetype"),
                        last_modified=item.get("last_modified"),
                        created=item.get("created"),
                        writable=bool(item.get("writable", True)),
                    )
                )
            entries.sort(key=lambda e: (0 if e.type == "directory" else 1, e.name.lower()))
            return entries

        return self._run_with_jwt_retry(node, account, _do_list)

    def upload_file(
        self,
        node: NodeRecord,
        remote_path: str,
        content_bytes: bytes,
        *,
        account: Optional[AccountRecord] = None,
    ) -> Dict[str, Any]:
        """Upload raw bytes to ``remote_path`` via ``ContentsClient`` (enforcing 25 MB cap)."""
        from colab_cli.contents import ContentsClient

        if len(content_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Upload size ({len(content_bytes)} bytes) exceeds maximum limit of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
            )
        norm_path = _normalize_remote_path(remote_path)

        def _do_upload(sess: Any) -> Dict[str, Any]:
            tmp_path: Optional[str] = None
            try:
                with tempfile.NamedTemporaryFile(delete=False) as tf:
                    tf.write(content_bytes)
                    tmp_path = tf.name
                res = ContentsClient(sess).upload(tmp_path, norm_path)
                return {
                    "ok": True,
                    "path": norm_path,
                    "size": len(content_bytes),
                    "result": res,
                }
            finally:
                if tmp_path:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)

        return self._run_with_jwt_retry(node, account, _do_upload)

    def download_file(
        self,
        node: NodeRecord,
        remote_path: str,
        *,
        account: Optional[AccountRecord] = None,
    ) -> Tuple[bytes, str, str]:
        """Download ``remote_path`` via ``ContentsClient`` (with `/files/` fallback for large binaries)."""
        from colab_cli.contents import ContentsClient

        norm_path = _normalize_remote_path(remote_path)
        filename = norm_path.rsplit("/", 1)[-1] or "download.bin"
        mimetype = mimetypes.guess_type(filename)[0] or "application/octet-stream"

        def _do_download(sess: Any) -> Tuple[bytes, str, str]:
            tmp_path: Optional[str] = None
            try:
                with tempfile.NamedTemporaryFile(delete=False) as tf:
                    tmp_path = tf.name
                try:
                    ContentsClient(sess).download(norm_path, tmp_path)
                    data = Path(tmp_path).read_bytes()
                    return data, filename, mimetype
                except (FileNotFoundError, IsADirectoryError):
                    raise
                except Exception as exc:
                    if _is_http_auth_or_missing_error(exc):
                        raise
                    # Opportunistic fallback to /files/{path} for large binary artifacts
                    quoted = quote(norm_path, safe="/")
                    fallback_url = f"{sess.url.rstrip('/')}/files/{quoted}"
                    resp = requests.get(
                        fallback_url,
                        params={"authuser": "0", "colab-runtime-proxy-token": sess.token},
                        timeout=self.request_timeout,
                    )
                    if resp.status_code == 200:
                        return resp.content, filename, resp.headers.get("content-type", mimetype)
                    raise exc
            finally:
                if tmp_path:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)

        return self._run_with_jwt_retry(node, account, _do_download)

    def delete_file(
        self,
        node: NodeRecord,
        remote_path: str,
        *,
        account: Optional[AccountRecord] = None,
    ) -> Dict[str, Any]:
        """Delete a file or directory on a Colab VM via ``ContentsClient``."""
        from colab_cli.contents import ContentsClient

        norm_path = _normalize_remote_path(remote_path)

        def _do_rm(sess: Any) -> Dict[str, Any]:
            ContentsClient(sess).rm(norm_path)
            return {"ok": True, "deleted": norm_path}

        return self._run_with_jwt_retry(node, account, _do_rm)

    def restart_kernel(
        self,
        node: NodeRecord,
        *,
        account: Optional[AccountRecord] = None,
        timeout: float = 60.0,
    ) -> Dict[str, Any]:
        """Restart the remote Jupyter kernel without destroying the Colab VM or weights."""
        from colab_cli.runtime import ColabRuntime

        def _do_restart(sess: Any) -> Dict[str, Any]:
            def _on_kernel(kid: str) -> None:
                sess.kernel_id = kid
                self.save_session_state(node, sess)

            def _on_sess(sid: str) -> None:
                sess.session_id = sid
                self.save_session_state(node, sess)

            runtime = _create_keepalive_runtime(
                sess.url,
                sess.token,
                session_name=sess.name,
                kernel_id=sess.kernel_id,
                session_id=sess.session_id,
                on_kernel_started=_on_kernel,
                on_session_started=_on_sess,
            )
            try:
                runtime.restart(timeout=timeout)
            finally:
                runtime.stop()
            return {
                "ok": True,
                "node_id": node.id,
                "endpoint": sess.endpoint,
                "kernel_id": runtime.kernel_id,
            }

        return self._run_with_jwt_retry(node, account, _do_restart)

    def get_colab_url(self, node: NodeRecord, *, host: str = COLAB_DOMAIN) -> str:
        """Return the Colab browser URL that attaches directly to this node's existing VM."""
        endpoint = node.colab_endpoint
        if not endpoint:
            sess = self.load_session_state(node)
            endpoint = sess.endpoint if sess is not None else None
        if not endpoint:
            raise SessionNotFoundError(f"Node '{node.id}' has no active Colab endpoint")
        return build_colab_connect_url(endpoint, host=host)

    _RECIPE_URL_FILES: Dict[str, Tuple[str, ...]] = {
        "qwen-image-2.1": ("content/qwen_public_url.txt",),
        "flux-2": ("content/flux2_public_url.txt",),
        "vllm-openai": ("content/vllm_public_url.txt",),
        "minimax-h3": ("content/comfyui_public_url.txt",),
        "comfyui-base": ("content/comfyui_public_url.txt",),
        "hub-llm-vllm": ("content/vllm_public_url.txt",),
        "hub-llm-ollama": ("content/ollama_public_url.txt",),
        "hub-image-diffusers": ("content/hub_image_public_url.txt",),
        "hub-video-diffusers": ("content/hub_video_public_url.txt",),
    }
    _ALL_URL_FILES: Tuple[str, ...] = (
        "content/comfyui_public_url.txt",
        "content/qwen_public_url.txt",
        "content/flux2_public_url.txt",
        "content/vllm_public_url.txt",
        "content/ollama_public_url.txt",
        "content/hub_image_public_url.txt",
        "content/hub_video_public_url.txt",
        "content/custom_public_url.txt",
    )
    _RECIPE_TOKEN_FILES: Dict[str, Tuple[str, ...]] = {
        "qwen-image-2.1": ("content/qwen_worker_token.txt",),
        "flux-2": ("content/flux2_worker_token.txt",),
        "vllm-openai": ("content/vllm_worker_token.txt",),
        "minimax-h3": ("content/comfyui_worker_token.txt",),
        "comfyui-base": ("content/comfyui_worker_token.txt",),
        "hub-llm-vllm": ("content/vllm_worker_token.txt",),
        "hub-llm-ollama": ("content/ollama_worker_token.txt",),
        "hub-image-diffusers": ("content/hub_image_worker_token.txt",),
        "hub-video-diffusers": ("content/hub_video_worker_token.txt",),
    }
    _ALL_TOKEN_FILES: Tuple[str, ...] = (
        "content/qwen_worker_token.txt",
        "content/flux2_worker_token.txt",
        "content/vllm_worker_token.txt",
        "content/comfyui_worker_token.txt",
        "content/ollama_worker_token.txt",
        "content/hub_image_worker_token.txt",
        "content/hub_video_worker_token.txt",
        "content/worker_token.txt",
    )

    def _ordered_probe_paths(
        self,
        recipe_id: Optional[str],
        recipe_map: Dict[str, Tuple[str, ...]],
        all_paths: Tuple[str, ...],
    ) -> List[str]:
        rid = (recipe_id or "").strip().lower()
        ordered: List[str] = list(recipe_map.get(rid, ()))
        for p in all_paths:
            if p not in ordered:
                ordered.append(p)
        return ordered

    def _download_small_remote_text(
        self,
        endpoint: str,
        proxy_url: str,
        proxy_token: str,
        candidate_paths: List[str],
    ) -> Optional[str]:
        from colab_cli.contents import ContentsClient
        from colab_cli.state import SessionState

        if not proxy_url or not proxy_token:
            return None

        sess = SessionState(
            name=f"probe-{endpoint[:8]}",
            token=proxy_token,
            url=proxy_url,
            endpoint=endpoint,
        )
        for remote_path in candidate_paths:
            tmp_path: Optional[str] = None
            try:
                with tempfile.NamedTemporaryFile(delete=False) as tf:
                    tmp_path = tf.name
                _call_with_transient_retry(
                    lambda rp=remote_path, tp=tmp_path: ContentsClient(sess).download(rp, tp),
                    op_name=f"probe_remote_file({remote_path})",
                    attempts=2,
                    delays=(0.5,),
                )
                text = Path(tmp_path).read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    return text
            except FileNotFoundError:
                continue
            except Exception as exc:
                logger.debug("Orphan probe %s on %s failed: %s", remote_path, endpoint, exc)
                continue
            finally:
                if tmp_path:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)
        return None

    def probe_orphan_tunnel(
        self,
        account: Optional[AccountRecord],
        endpoint: str,
        proxy_url: str,
        proxy_token: str,
        *,
        recipe_id: Optional[str] = None,
    ) -> Optional[str]:
        """Probe recipe-prioritized `/content/*_public_url.txt` files via ContentsClient."""
        candidates = self._ordered_probe_paths(
            recipe_id, self._RECIPE_URL_FILES, self._ALL_URL_FILES
        )
        from colab_cli.contents import ContentsClient
        from colab_cli.state import SessionState

        if not proxy_url or not proxy_token:
            return None

        sess = SessionState(
            name=f"probe-{endpoint[:8]}",
            token=proxy_token,
            url=proxy_url,
            endpoint=endpoint,
        )
        for remote_path in candidates:
            tmp_path: Optional[str] = None
            try:
                with tempfile.NamedTemporaryFile(delete=False) as tf:
                    tmp_path = tf.name
                _call_with_transient_retry(
                    lambda rp=remote_path, tp=tmp_path: ContentsClient(sess).download(rp, tp),
                    op_name=f"probe_orphan_tunnel({remote_path})",
                    attempts=2,
                    delays=(0.5,),
                )
                text = Path(tmp_path).read_text(encoding="utf-8", errors="replace").strip()
                m = _URL_EXTRACT_RE.search(text)
                if m:
                    return m.group(0).rstrip("/")
            except FileNotFoundError:
                continue
            except Exception as exc:
                logger.debug("Orphan tunnel probe %s on %s failed: %s", remote_path, endpoint, exc)
                continue
            finally:
                if tmp_path:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)
        return None

    def probe_orphan_auth_token(
        self,
        account: Optional[AccountRecord],
        endpoint: str,
        proxy_url: str,
        proxy_token: str,
        *,
        recipe_id: Optional[str] = None,
    ) -> Optional[str]:
        """Probe persisted 0o600 worker bearer token files (`/content/*_worker_token.txt`) via ContentsClient."""
        candidates = self._ordered_probe_paths(
            recipe_id, self._RECIPE_TOKEN_FILES, self._ALL_TOKEN_FILES
        )
        raw = self._download_small_remote_text(endpoint, proxy_url, proxy_token, candidates)
        if not raw:
            return None
        first_line = raw.splitlines()[0].strip()
        return first_line or None

    # ------------------------------------------------------------------
    # Ed25519 SSH Key Management & SSH-over-WS Tunnel Info
    # ------------------------------------------------------------------

    def ensure_ed25519_keypair(self) -> Tuple[Path, Path, str]:
        """Ensure a dedicated Ed25519 keypair exists under ``data/ssh/colab2api_ed25519``.

        NEVER generates RSA (Google Colab rejects ``ssh-rsa`` with HTTP 400).
        Applies POSIX ``0o600`` permissions on the private key and ``0o644`` on ``.pub``.
        """
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519

        self.ssh_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(self.ssh_dir, 0o700)

        priv_path = self.ssh_dir / "colab2api_ed25519"
        pub_path = self.ssh_dir / "colab2api_ed25519.pub"

        if priv_path.is_file() and pub_path.is_file():
            pub_text = pub_path.read_text(encoding="utf-8").strip()
            if pub_text.startswith("ssh-ed25519 "):
                if os.name != "nt":
                    with contextlib.suppress(OSError):
                        os.chmod(priv_path, 0o600)
                return priv_path, pub_path, pub_text

        private_key = ed25519.Ed25519PrivateKey.generate()
        priv_bytes = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.OpenSSH,
            encryption_algorithm=serialization.NoEncryption(),
        )
        pub_bytes = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH,
        )
        pub_text = pub_bytes.decode("ascii").strip() + " colab2api"

        priv_tmp = self.ssh_dir / f".colab2api_ed25519.{uuid.uuid4().hex[:6]}.tmp"
        pub_tmp = self.ssh_dir / f".colab2api_ed25519.pub.{uuid.uuid4().hex[:6]}.tmp"
        try:
            priv_tmp.write_bytes(priv_bytes)
            if os.name != "nt":
                with contextlib.suppress(OSError):
                    os.chmod(priv_tmp, 0o600)
            os.replace(str(priv_tmp), str(priv_path))
            if os.name != "nt":
                with contextlib.suppress(OSError):
                    os.chmod(priv_path, 0o600)

            pub_tmp.write_text(pub_text + "\n", encoding="utf-8")
            if os.name != "nt":
                with contextlib.suppress(OSError):
                    os.chmod(pub_tmp, 0o644)
            os.replace(str(pub_tmp), str(pub_path))
        finally:
            for p in (priv_tmp, pub_tmp):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink(missing_ok=True)

        return priv_path, pub_path, pub_text

    def get_ssh_info(
        self,
        node: NodeRecord,
        *,
        account: Optional[AccountRecord] = None,
        local_port: Optional[int] = None,
    ) -> SshInfoResponse:
        """Return copyable SSH-over-WebSocket config & `-N -L` port-forwarding command for ``node``."""
        priv_path, pub_path, _ = self.ensure_ed25519_keypair()
        recipe = get_recipe(node.recipe_id)
        remote_port = recipe.default_port if recipe is not None else 8188
        eff_local_port = int(local_port) if local_port else (10000 + remote_port)

        sess = self.load_session_state(node)
        endpoint = node.colab_endpoint or (sess.endpoint if sess is not None else None)

        # Best-effort proxy JWT refresh when running on Colab with credentials available
        if endpoint and node.source == "colab":
            try:
                refreshed = self.refresh_node_proxy_token(node, account=account, force=False)
                if refreshed is not None:
                    sess = refreshed
            except Exception as exc:
                logger.debug("Best-effort proxy token refresh during get_ssh_info skipped: %s", exc)

        proxy_url = (sess.url if sess is not None else None) or node.proxy_url
        proxy_token = sess.token if sess is not None else ""
        expires_dt = getattr(sess, "token_expires_at", None) if sess is not None else None
        if isinstance(expires_dt, str):
            expires_dt = parse_iso_dt(expires_dt)
        if expires_dt is None and node.proxy_token_expires_at:
            expires_dt = parse_iso_dt(node.proxy_token_expires_at)
        expires_iso = _dt_to_iso(expires_dt)
        ttl_sec: Optional[int] = None
        if expires_dt is not None:
            dt_utc = expires_dt.replace(tzinfo=timezone.utc) if expires_dt.tzinfo is None else expires_dt.astimezone(timezone.utc)
            ttl_sec = max(0, int((dt_utc - datetime.now(timezone.utc)).total_seconds()))

        colab_url = build_colab_connect_url(endpoint) if endpoint else None

        priv_str = priv_path.as_posix()
        pub_str = pub_path.as_posix()
        host_alias = f"colab2api-{node.id}"

        if not proxy_url or not proxy_token:
            return SshInfoResponse(
                node_id=node.id,
                endpoint=endpoint,
                proxy_url=proxy_url,
                proxy_token_expires_at=expires_iso,
                proxy_token_ttl_sec=ttl_sec,
                remote_port=remote_port,
                local_port=eff_local_port,
                key_path=priv_str,
                pubkey_path=pub_str,
                pubkey_type="ssh-ed25519",
                ssh_command="",
                ssh_config_snippet="",
                bridge_command="",
                colab_url=colab_url,
                supported=False,
                notes="Node has no active Colab runtime proxy token. Deploy or adopt a running Colab VM first.",
            )

        q_url = shlex.quote(proxy_url)
        q_tok = shlex.quote(proxy_token)
        q_pub = shlex.quote(pub_str)
        q_priv = shlex.quote(priv_str)

        bridge_cmd = f"python -m colab2api.ssh_bridge {q_url} {q_tok} {q_pub}"
        ssh_config_snippet = (
            f"Host {host_alias}\n"
            f"    HostName colab-runtime\n"
            f"    User root\n"
            f"    IdentityFile {priv_str}\n"
            f"    StrictHostKeyChecking no\n"
            f"    UserKnownHostsFile /dev/null\n"
            f"    LogLevel ERROR\n"
            f"    ProxyCommand {bridge_cmd}\n"
        )
        # Linux-first copyable ssh -N -L fallback tunnel command (quotes paths with spaces cleanly)
        ssh_command = (
            f"ssh -N -L 127.0.0.1:{eff_local_port}:127.0.0.1:{remote_port} "
            f"-i {q_priv} "
            f"-o StrictHostKeyChecking=no "
            f"-o UserKnownHostsFile=/dev/null "
            f"-o LogLevel=ERROR "
            f'-o ProxyCommand="{bridge_cmd}" '
            f"root@colab-runtime"
        )
        return SshInfoResponse(
            node_id=node.id,
            endpoint=endpoint,
            proxy_url=proxy_url,
            proxy_token_expires_at=expires_iso,
            proxy_token_ttl_sec=ttl_sec,
            remote_port=remote_port,
            local_port=eff_local_port,
            key_path=priv_str,
            pubkey_path=pub_str,
            pubkey_type="ssh-ed25519",
            ssh_command=ssh_command,
            ssh_config_snippet=ssh_config_snippet,
            bridge_command=bridge_cmd,
            colab_url=colab_url,
            supported=True,
            notes=(
                "Uses Ed25519 key (Colab rejects RSA) and cross-platform O_BINARY-safe "
                "colab2api.ssh_bridge over wss://.../colab/ssh. Token expires in ~1h."
            ),
        )


# ---------------------------------------------------------------------------
# Process-Wide Singleton Accessors
# ---------------------------------------------------------------------------

_engine_instance: Optional[ColabEngine] = None


def get_colab_engine() -> ColabEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = ColabEngine()
    return _engine_instance


def set_colab_engine(instance: ColabEngine) -> ColabEngine:
    global _engine_instance
    _engine_instance = instance
    return instance
