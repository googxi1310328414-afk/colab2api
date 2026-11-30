"""Google Colab account, orphan session, node deployment, SSE log streaming, and lifecycle manager."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import os
import queue
import re
import secrets
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Deque, Dict, List, Optional, Tuple

from colab2api import DEFAULT_DB_PATH, SCRIPTS_DIR, SESSIONS_DIR
from colab2api.colab_engine import (
    ColabEngine,
    ColabProvisionError,
    RuntimePreemptedError,
    format_colab_provision_error,
    get_colab_engine,
    sanitize_cli_output,
)
from colab2api.db import Database, get_db, parse_iso_dt, utc_now_iso
from colab2api.oauth_vault import OAuthVault, get_oauth_vault
from colab2api.recipes import (
    HIGH_MEM_UNSUPPORTED_GPUS,
    get_hot_restart_script,
    get_recipe,
    get_recipe_scripts,
    get_refresh_tunnel_script,
)
from colab2api.schemas import (
    AccountRecord,
    AdoptSessionRequest,
    ManualNodeCreate,
    NodeCreate,
    NodeExecResponse,
    NodeLogEntry,
    NodeRecord,
    OrphanSession,
    RemoteFileEntry,
    SshInfoResponse,
)

logger = logging.getLogger(__name__)


class VramGuardrailError(ValueError):
    """Raised when a Model Hub / Colab node deployment violates the pre-flight VRAM guardrail."""

    def __init__(
        self,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
        estimate: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})
        self.estimate = dict(estimate or {})

    def to_http_detail(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "message": self.message,
            "code": str(self.details.get("code") or "vram_exceeded"),
            "vram_estimate": self.estimate,
            "resource_plan": self.estimate.get("resource_plan"),
            "compatibility": self.estimate.get("compatibility"),
            "recommended_gpu": self.details.get("recommended_gpu") or self.estimate.get("recommended_gpu"),
            "recommended_quant": self.details.get("recommended_quant") or self.estimate.get("recommended_quant"),
            "recommended_offload": self.details.get("recommended_offload") or self.estimate.get("offload_effective"),
            "gpu_tier": self.details.get("gpu_tier"),
            "status": self.details.get("status", "blocked"),
            "estimated_vram_gb": self.details.get("estimated_vram_gb"),
            "usable_vram_gb": self.details.get("usable_vram_gb"),
            "utilization_pct": self.details.get("utilization_pct"),
            "headroom_gb": self.details.get("headroom_gb"),
            "disk_required_gb": self.details.get("disk_required_gb"),
            "disk_status": self.details.get("disk_status"),
            "allow_vram_overflow": bool(self.details.get("allow_vram_overflow", False)),
        }
        if "suggested_base_models" in self.details:
            out["suggested_base_models"] = self.details["suggested_base_models"]
        return out

TUNNEL_URL_RE = re.compile(r"https://[a-zA-Z0-9\-]+\.trycloudflare\.com")
PUBLIC_URL_LINE_RE = re.compile(r"PUBLIC_URL:\s*(https?://[^\s'\"<>]+)")
SESSION_LINE_RE = re.compile(
    r"^\[([^\]]+)\]\s+(\S+)\s*\|\s*Hardware:\s*([^|]+?)\s*\|\s*Shape:\s*([^|]+?)\s*\|\s*Variant:\s*([^|\r\n]+)",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Pure CLI Builders & Output Parsers (backward-compatible & directly unit-testable)
# ---------------------------------------------------------------------------


def build_colab_base_cmd(
    *,
    colab_bin: str = "colab",
    account: Optional[AccountRecord] = None,
    config_path: Optional[str] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Build base `colab` CLI argv and process environment for an account & isolated config."""
    cmd: List[str] = [colab_bin]
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    if account is not None:
        provider = (account.auth_provider or "oauth2").strip().lower()
        if provider in ("oauth2", "adc"):
            cmd.extend(["--auth", provider])
        if provider == "oauth2" and account.oauth_config_path:
            cmd.extend(["-c", account.oauth_config_path])
        if provider == "adc" and account.adc_credentials_path:
            env["GOOGLE_APPLICATION_CREDENTIALS"] = account.adc_credentials_path

    if config_path:
        cmd.extend(["--config", str(config_path)])

    return cmd, env


def build_colab_new_cmd(
    *,
    session_name: str,
    gpu_tier: str = "G4",
    high_mem: bool = False,
    config_path: Optional[str] = None,
    account: Optional[AccountRecord] = None,
    colab_bin: str = "colab",
) -> Tuple[List[str], Dict[str, str]]:
    """Build `colab new` command, automatically omitting `--high-mem` for single-shape GPUs.

    Google Colab backend rejects `colab new --gpu G4 --high-mem` with HTTP 400 because
    G4, L4, V5E1, and V6E1 only offer a single standard high-RAM shape.
    """
    cmd, env = build_colab_base_cmd(
        colab_bin=colab_bin,
        account=account,
        config_path=config_path,
    )
    cmd.extend(["new", "-s", session_name])

    tier = (gpu_tier or "G4").strip().upper()
    if tier in ("V5E1", "V6E1"):
        cmd.extend(["--tpu", tier])
    elif tier not in ("CPU", "NONE", ""):
        cmd.extend(["--gpu", tier])

    if high_mem and tier not in HIGH_MEM_UNSUPPORTED_GPUS:
        cmd.append("--high-mem")

    return cmd, env


def parse_whoami_output(text: str) -> Dict[str, Any]:
    email = ""
    auth_provider = "oauth2"
    m_email = re.search(r"Email:\s*([^\s]+)", text or "")
    m_prov = re.search(r"Auth provider:\s*([^\s]+)", text or "")
    if m_email:
        email = m_email.group(1).strip()
    if m_prov:
        auth_provider = m_prov.group(1).strip().lower()
    return {"email": email, "auth_provider": auth_provider}


def parse_usage_output(text: str) -> Dict[str, Any]:
    balance: Optional[float] = None
    rate = 0.0
    active = 0
    m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", text or "")
    m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", text or "")
    m_act = re.search(r"Active assignments:\s*(\d+)", text or "")
    if m_bal:
        balance = float(m_bal.group(1))
    if m_rate:
        rate = float(m_rate.group(1))
    if m_act:
        active = int(m_act.group(1))
    return {
        "balance_cu": balance,
        "usage_rate_cu_hr": rate,
        "active_assignments": active,
    }


def parse_sessions_output(text: str, *, account_id: str = "") -> List[OrphanSession]:
    """Parse `colab sessions` output lines into structured session/orphan records."""
    sessions: List[OrphanSession] = []
    for m in SESSION_LINE_RE.finditer(text or ""):
        local_name = m.group(1).strip()
        endpoint = m.group(2).strip()
        hardware = m.group(3).strip()
        shape = m.group(4).strip()
        variant = m.group(5).strip().split("|")[0].strip()
        accelerator = "NONE" if hardware.upper() == "CPU" else hardware.upper()
        sessions.append(
            OrphanSession(
                endpoint=endpoint,
                accelerator=accelerator,
                hardware_label=hardware,
                variant=variant,
                machine_shape=shape,
                account_id=account_id,
                tracked_node_id=None if local_name == "?" else local_name,
                is_orphan=(local_name == "?"),
            )
        )
    return sessions


def extract_tunnel_url(text: str) -> Optional[str]:
    """Extract Cloudflare Quick Tunnel or Named Tunnel HTTPS URL from remote startup output."""
    if not text:
        return None
    m_pref = PUBLIC_URL_LINE_RE.findall(text)
    if m_pref:
        cand = m_pref[-1].rstrip("/")
        if cand.lower() != "none":
            return cand
    matches = TUNNEL_URL_RE.findall(text)
    if matches:
        return matches[-1].rstrip("/")
    return None


# ---------------------------------------------------------------------------
# Subprocess Execution Helper (Fixed Hang Bug: Threaded Reader + Hard Deadline)
# ---------------------------------------------------------------------------


def _run_subprocess_streaming_sync(
    cmd: List[str],
    env: Dict[str, str],
    on_line: Optional[Callable[[str], None]] = None,
    timeout: Optional[float] = None,
) -> Tuple[int, str]:
    """Run a subprocess with streaming line callback AND hard wall-clock deadline.

    Reads stdout on a background thread so a hung child holding stdout open can NEVER
    bypass ``timeout``. Kills the child cleanly when the deadline expires.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        bufsize=1,
    )
    line_queue: "queue.Queue[Optional[str]]" = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                line_queue.put(raw_line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                proc.stdout.close()
            line_queue.put(None)

    reader_thread = threading.Thread(target=_reader, name="colab-subproc-reader", daemon=True)
    reader_thread.start()

    lines: List[str] = []
    deadline = (time.monotonic() + float(timeout)) if timeout is not None and timeout > 0 else None
    eof = False

    try:
        while not eof:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Command timed out after {timeout}s: {' '.join(cmd)}")
                wait_slice = min(0.25, remaining)
            else:
                wait_slice = 0.25

            try:
                item = line_queue.get(timeout=wait_slice)
            except queue.Empty:
                continue

            if item is None:
                eof = True
                break
            lines.append(item)
            if on_line is not None and item.strip():
                on_line(item)

        if deadline is not None:
            remaining = max(0.0, deadline - time.monotonic())
            rc = proc.wait(timeout=remaining)
        else:
            rc = proc.wait()
        reader_thread.join(timeout=2.0)
        return rc, "\n".join(lines)
    except (subprocess.TimeoutExpired, TimeoutError):
        with contextlib.suppress(Exception):
            proc.kill()
        if proc.stdout is not None:
            with contextlib.suppress(Exception):
                proc.stdout.close()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5.0)
        reader_thread.join(timeout=2.0)
        raise TimeoutError(f"Command timed out after {timeout}s: {' '.join(cmd)}")


def _is_retryable_provision_error(output: str) -> bool:
    low = (output or "").lower()
    if any(code in low for code in ("400", "412", "entitlement", "precondition failed", "too many active")):
        return False
    return any(
        tok in low
        for tok in ("503", "502", "504", "service unavailable", "readtimeout", "timed out", "temporarily unavailable")
    )


def _dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# ColabManager
# ---------------------------------------------------------------------------


class ColabManager:
    """Orchestrates Colab accounts, nodes, deployments, live SSE logs, remote VM ops & watchdogs."""

    def __init__(
        self,
        db: Optional[Database] = None,
        *,
        colab_bin: Optional[str] = None,
        log_buffer_size: int = 1500,
        engine: Optional[ColabEngine] = None,
        vault: Optional[OAuthVault] = None,
        auto_migrate_keyring: Optional[bool] = None,
    ):
        self._db = db
        self._explicit_engine = engine is not None
        self._engine = engine
        if vault is not None:
            self._vault: Optional[OAuthVault] = vault
        elif db is not None and Path(db.db_path).resolve() != DEFAULT_DB_PATH.resolve():
            # Keep isolated test/custom databases strictly separated from host data/credentials
            self._vault = OAuthVault(credentials_dir=Path(db.db_path).parent / "credentials")
        else:
            self._vault = None
        self._auto_migrate_keyring = (db is None) if auto_migrate_keyring is None else bool(auto_migrate_keyring)
        self.colab_bin = colab_bin or shutil.which("colab") or "colab"
        self._log_buffer_size = log_buffer_size
        self._log_lock = threading.Lock()
        self._node_logs: Dict[str, Deque[NodeLogEntry]] = {}
        self._log_subscribers: Dict[str, List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        self._deploy_tasks: Dict[str, asyncio.Task] = {}
        self._deploy_cancel_events: Dict[str, threading.Event] = {}

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    @property
    def vault(self) -> OAuthVault:
        return self._vault if self._vault is not None else get_oauth_vault()

    @property
    def engine(self) -> ColabEngine:
        if self._engine is not None:
            return self._engine
        if self._db is not None or self._vault is not None:
            self._engine = ColabEngine(vault=self._vault, db=self._db)
            return self._engine
        return get_colab_engine()

    def _effective_extra_config(self, raw_extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Return a copy of `extra_config` inheriting global `settings.hf_endpoint` when unset."""
        cfg = dict(raw_extra or {})
        if not str(cfg.get("hf_endpoint") or "").strip():
            with contextlib.suppress(Exception):
                global_ep = str(getattr(self.db.get_settings(), "hf_endpoint", "") or "").strip()
                if global_ep:
                    cfg["hf_endpoint"] = global_ep
        return cfg

    def _has_vault_credentials(self, account: Optional[AccountRecord]) -> bool:
        """Return True if ``account`` has isolated OAuthVault JSON or ADC credentials."""
        if account is None:
            return False
        provider = (account.auth_provider or "oauth2").strip().lower()
        if provider == "adc":
            return bool(account.adc_credentials_path and Path(account.adc_credentials_path).is_file())
        if account.token_vault_path and Path(account.token_vault_path).is_file():
            return True
        try:
            return self.vault.vault_path_for(account.id).is_file()
        except Exception:
            return False

    def _can_use_engine(self, account: Optional[AccountRecord]) -> bool:
        """Use Python-native ColabEngine whenever account has vaulted creds or engine was injected."""
        if self._explicit_engine:
            return True
        return self._has_vault_credentials(account)

    def ensure_default_keyring_vaulted(
        self,
        account_id: Optional[str] = None,
    ) -> Optional[AccountRecord]:
        """Auto-import legacy desktop OS keyring token into OAuthVault for unlinked default accounts.

        - Read-only against OS keyring; NEVER mutates or deletes keyring entries.
        - Silently no-ops on headless Linux servers where no keyring backend exists.
        - Upgrades legacy desktop `colab auth login` users seamlessly to Python-native `ColabEngine`.
        """
        account = self.db.get_account(account_id) if account_id else self.db.get_default_account()
        if account is None:
            return None
        provider = (account.auth_provider or "oauth2").strip().lower()
        if provider != "oauth2":
            return account

        # If vault file already exists on disk but DB path column is blank, sync metadata cleanly
        if self._has_vault_credentials(account):
            if not account.token_vault_path:
                cand = self.vault.vault_path_for(account.id)
                if cand.is_file():
                    updated = self.db.update_account(account.id, token_vault_path=str(cand))
                    return updated or account
            return account

        avail, _ = self.vault.is_keyring_available()
        if not avail:
            return account

        eff_proxy = (account.proxy_url or "").strip() or None
        if not eff_proxy:
            with contextlib.suppress(Exception):
                eff_proxy = self.db.get_settings().proxy_url

        try:
            imported = self.vault.import_from_keyring(
                account_id=account.id,
                proxy_url=eff_proxy,
                probe_tokeninfo=False,
            )
        except Exception as exc:
            logger.debug("Optional OS keyring auto-import skipped for %s: %s", account.id, exc)
            return account

        upd_fields: Dict[str, Any] = {
            "token_vault_path": imported.get("token_vault_path"),
            "token_expires_at": imported.get("token_expires_at") or account.token_expires_at,
            "token_scopes": imported.get("scopes") or account.token_scopes,
            "status": "active",
            "last_error": None,
        }
        imp_email = (imported.get("email") or "").strip()
        if imp_email and (not account.email or account.email == "local-colab-cli"):
            upd_fields["email"] = imp_email

        updated = self.db.update_account(account.id, **upd_fields)
        logger.info("Auto-migrated OS keyring credentials into isolated OAuthVault for account '%s'", account.id)
        return updated or account

    # ------------------------------------------------------------------
    # Log Ring Buffer & Live Per-Node SSE Broadcaster
    # ------------------------------------------------------------------

    @staticmethod
    def _push_to_queue_nowait(q: asyncio.Queue, entry: NodeLogEntry) -> None:
        try:
            q.put_nowait(entry)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(entry)

    def append_log(
        self,
        node_id: str,
        message: str,
        *,
        level: str = "info",
        stage: str = "",
    ) -> NodeLogEntry:
        entry = NodeLogEntry(
            ts=utc_now_iso(),
            level=level,
            stage=stage,
            message=str(message),
        )
        with self._log_lock:
            buf = self._node_logs.get(node_id)
            if buf is None:
                buf = collections.deque(maxlen=self._log_buffer_size)
                self._node_logs[node_id] = buf
            buf.append(entry)
            subs = list(self._log_subscribers.get(node_id, ()))

        for loop, q in subs:
            if loop.is_closed():
                continue
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._push_to_queue_nowait, q, entry)

        return entry

    def _reset_router_circuit(self, node_id: str) -> None:
        """Reset circuit breaker state in GatewayRouter (in-memory + DB) when a node recovers."""
        try:
            from colab2api.router import get_router

            gw_router = get_router()
            if gw_router.db.get_node(node_id) is not None:
                gw_router.reset_node_circuit(node_id)
        except Exception as exc:
            logger.debug("Router circuit reset skipped for %s: %s", node_id, exc)

    def emit_node_status(self, node: Optional[NodeRecord]) -> None:
        """Push a live SSE ``status`` event to active workbench drawer subscribers (zero polling needed)."""
        if node is None:
            return
        payload = {
            "type": "status",
            "node_id": node.id,
            "status": node.status,
            "stage": node.stage,
            "gpu_tier": node.gpu_tier,
            "public_url": node.public_url,
            "error_message": node.error_message,
            "pending_drive_auth_url": node.pending_drive_auth_url,
        }
        with self._log_lock:
            subs = list(self._log_subscribers.get(node.id, ()))
        for loop, q in subs:
            if loop.is_closed():
                continue
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._push_to_queue_nowait, q, payload)

    def get_node_logs(self, node_id: str, limit: int = 300) -> List[NodeLogEntry]:
        with self._log_lock:
            buf = self._node_logs.get(node_id)
            if not buf:
                return []
            items = list(buf)
        return items[-limit:] if limit > 0 else items

    def clear_node_logs(self, node_id: str) -> None:
        with self._log_lock:
            self._node_logs.pop(node_id, None)

    def subscribe_logs(
        self,
        node_id: str,
        *,
        replay_limit: int = 300,
        maxsize: int = 500,
    ) -> asyncio.Queue:
        """Subscribe to a node's live log stream, pre-populated with buffered history."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=max(maxsize, replay_limit + 50))
        with self._log_lock:
            buf = self._node_logs.get(node_id)
            history = list(buf)[-replay_limit:] if (buf and replay_limit > 0) else []
            for item in history:
                self._push_to_queue_nowait(q, item)
            self._log_subscribers.setdefault(node_id, []).append((loop, q))
        return q

    def unsubscribe_logs(self, node_id: str, q: asyncio.Queue) -> None:
        """Remove a subscriber queue from a node's SSE broadcaster."""
        with self._log_lock:
            subs = self._log_subscribers.get(node_id)
            if not subs:
                return
            remaining = [(lp, sub_q) for lp, sub_q in subs if sub_q is not q]
            if remaining:
                self._log_subscribers[node_id] = remaining
            else:
                self._log_subscribers.pop(node_id, None)

    async def stream_node_logs(
        self,
        node_id: str,
        *,
        replay_limit: int = 300,
        keepalive_sec: float = 15.0,
    ) -> AsyncIterator[Optional[NodeLogEntry]]:
        """Async generator yielding buffered + live ``NodeLogEntry`` items (or ``None`` keepalives)."""
        q = self.subscribe_logs(node_id, replay_limit=replay_limit)
        try:
            while True:
                try:
                    entry = await asyncio.wait_for(q.get(), timeout=keepalive_sec)
                    yield entry
                except asyncio.TimeoutError:
                    yield None
        finally:
            self.unsubscribe_logs(node_id, q)

    # ------------------------------------------------------------------
    # Legacy CLI Execution Abstraction (preserved for fallback & legacy tests)
    # ------------------------------------------------------------------

    async def run_cli(
        self,
        cmd: List[str],
        env: Dict[str, str],
        *,
        node_id: Optional[str] = None,
        stage: str = "",
        timeout: Optional[float] = None,
    ) -> Tuple[int, str]:
        def _on_line(line: str) -> None:
            if node_id:
                lvl = "error" if any(k in line.lower() for k in ("error", "traceback", "failed")) else "info"
                self.append_log(node_id, line, level=lvl, stage=stage)

        return await asyncio.to_thread(
            _run_subprocess_streaming_sync,
            cmd,
            env,
            _on_line if node_id else None,
            timeout,
        )

    def _build_colab_python_client(self, account: Optional[AccountRecord] = None):
        """Construct a ``colab_cli.client.Client`` preferring OAuthVault over legacy keyring."""
        if account is not None and self._can_use_engine(account):
            return self.engine.build_client(account)

        from colab_cli.auth import AuthProvider, get_credentials
        from colab_cli.client import Client, Prod

        provider_str = (account.auth_provider if account else "oauth2") or "oauth2"
        provider = AuthProvider(provider_str.lower())
        oauth_path = account.oauth_config_path if account else None

        prev_adc = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        set_adc = bool(account and provider == AuthProvider.ADC and account.adc_credentials_path)
        try:
            if set_adc and account and account.adc_credentials_path:
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = account.adc_credentials_path
            session = get_credentials(config_path=oauth_path, provider=provider)
        finally:
            if set_adc:
                if prev_adc is None:
                    os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
                else:
                    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = prev_adc

        return Client(Prod(), session)

    def _read_session_endpoint(self, config_path: Optional[str], session_name: Optional[str]) -> Optional[str]:
        if not config_path or not session_name:
            return None
        try:
            from colab_cli.state import StateStore

            s = StateStore(config_path).get(session_name)
            return s.endpoint if s else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Account & Orphan Session Management
    # ------------------------------------------------------------------

    async def sync_account(self, account_id: str) -> AccountRecord:
        """Refresh account identity, CU balance, and server assignments/orphans.

        Uses Python-native ``ColabEngine`` + ``OAuthVault`` whenever the account has isolated
        credentials (zero subprocess latency), falling back to legacy CLI only for unlinked accounts.
        """
        account = self.db.get_account(account_id)
        if not account:
            raise ValueError(f"Account not found: {account_id}")

        if self._auto_migrate_keyring and not self._has_vault_credentials(account) and (account.is_default or account.id == "acc-default"):
            migrated = await asyncio.to_thread(self.ensure_default_keyring_vaulted, account.id)
            if migrated is not None:
                account = migrated

        if self._can_use_engine(account):
            return await self._sync_account_engine(account)

        return await self._sync_account_cli_fallback(account)

    async def _sync_account_engine(self, account: AccountRecord) -> AccountRecord:
        account_id = account.id
        errors: List[str] = []
        email = account.email
        balance_cu = account.balance_cu
        usage_rate = account.usage_rate_cu_hr
        active_assignments = account.active_assignments
        token_expires_at = account.token_expires_at
        token_scopes = list(account.token_scopes or [])
        status = "active"

        def _sync_sync() -> Tuple[Dict[str, Any], List[Any], Dict[str, Any]]:
            token_meta: Dict[str, Any] = {}
            usage_res: Dict[str, Any] = {}
            assignments_res: List[Any] = []

            try:
                global_proxy = None
                with contextlib.suppress(Exception):
                    global_proxy = self.db.get_settings().proxy_url
                creds = self.vault.get_credentials(account, global_proxy_url=global_proxy, db=self.db)
                if getattr(creds, "expiry", None) is not None:
                    token_meta["token_expires_at"] = _dt_to_iso(creds.expiry)
                if getattr(creds, "scopes", None):
                    token_meta["token_scopes"] = list(creds.scopes)
                if (not email or email == "local-colab-cli") and getattr(creds, "token", None):
                    info = self.vault.fetch_token_info(
                        creds.token,
                        proxy_url=account.proxy_url or global_proxy,
                    )
                    if info.get("email"):
                        token_meta["email"] = info["email"]
                    if info.get("scopes"):
                        token_meta["token_scopes"] = info["scopes"]
                    if info.get("expires_at"):
                        token_meta["token_expires_at"] = info["expires_at"]
            except Exception as exc:
                errors.append(f"auth error: {exc}")

            try:
                usage_res = self.engine.get_usage(account)
            except Exception as exc:
                errors.append(f"usage error: {exc}")

            try:
                assignments_res = self.engine.list_assignments(account)
            except Exception as exc:
                errors.append(f"assignments error: {exc}")

            return usage_res, assignments_res, token_meta

        usage_res, assignments_res, token_meta = await asyncio.to_thread(_sync_sync)

        if token_meta.get("email"):
            email = str(token_meta["email"])
        if token_meta.get("token_expires_at"):
            token_expires_at = str(token_meta["token_expires_at"])
        if token_meta.get("token_scopes"):
            token_scopes = list(token_meta["token_scopes"])

        if usage_res:
            if usage_res.get("balance_cu") is not None:
                balance_cu = float(usage_res["balance_cu"])
            usage_rate = float(usage_res.get("usage_rate_cu_hr", usage_rate))
            active_assignments = int(usage_res.get("active_assignments", len(assignments_res)))

        # Reconcile server assignments with tracked nodes & detect orphans / preemptions
        tracked_nodes = self.db.list_nodes(account_id=account_id)
        # Match ALL nodes of this account that still reference a Colab endpoint (even if previously error/stopped)
        tracked_by_ep: Dict[str, NodeRecord] = {}
        for n in tracked_nodes:
            if not n.colab_endpoint:
                continue
            prev = tracked_by_ep.get(n.colab_endpoint)
            if prev is None or (prev.status == "stopped" and n.status != "stopped"):
                tracked_by_ep[n.colab_endpoint] = n

        live_endpoints = set()
        orphans: List[OrphanSession] = []

        for a in assignments_res:
            ep = a.endpoint
            live_endpoints.add(ep)
            accel = a.accelerator.value if hasattr(a.accelerator, "value") else str(a.accelerator)
            hardware = "CPU" if accel == "NONE" else accel
            variant = a.variant.name if hasattr(a.variant, "name") else str(a.variant)
            shape = a.machine_shape.name if hasattr(a.machine_shape, "name") else str(a.machine_shape)
            proxy_info = getattr(a, "runtime_proxy_info", None)
            p_url = getattr(proxy_info, "url", None) if proxy_info is not None else None
            p_tok = getattr(proxy_info, "token", None) if proxy_info is not None else None
            p_exp_dt = proxy_info.expires_at() if proxy_info is not None and hasattr(proxy_info, "expires_at") else None
            p_exp_iso = _dt_to_iso(p_exp_dt)

            node = tracked_by_ep.get(ep)
            if node is not None:
                # Refresh StateStore token + SQLite metadata while we have fresh server assignments
                if p_url and p_tok:
                    with contextlib.suppress(Exception):
                        from colab_cli.state import SessionState

                        existing_sess = self.engine.load_session_state(node)
                        if existing_sess is not None:
                            existing_sess.token = p_tok
                            existing_sess.url = p_url
                            existing_sess.endpoint = ep
                            existing_sess.token_expires_at = p_exp_dt
                            self.engine.save_session_state(node, existing_sess)
                        else:
                            self.engine.save_session_state(
                                node,
                                SessionState(
                                    name=self.engine._session_name(node),
                                    token=p_tok,
                                    url=p_url,
                                    endpoint=ep,
                                    token_expires_at=p_exp_dt,
                                    variant=variant,
                                    accelerator=accel,
                                    machine_shape=shape,
                                ),
                            )

                upd_fields: Dict[str, Any] = {
                    "gpu_tier": hardware,
                }
                if p_url:
                    upd_fields["proxy_url"] = p_url
                if p_exp_iso:
                    upd_fields["proxy_token_expires_at"] = p_exp_iso

                # If this node isn't actively deploying locally yet its cloud VM is alive, reconcile status!
                deploy_task = self._deploy_tasks.get(node.id)
                deploy_active = deploy_task is not None and not deploy_task.done()
                if not deploy_active and node.status in (
                    "error",
                    "offline",
                    "stopped",
                    "provisioning",
                    "installing",
                    "downloading",
                    "starting",
                ):
                    probed_url = node.public_url
                    if not probed_url and p_url and p_tok:
                        with contextlib.suppress(Exception):
                            probed_url = await asyncio.to_thread(
                                self.engine.probe_orphan_tunnel,
                                account,
                                ep,
                                p_url,
                                p_tok,
                                recipe_id=node.recipe_id,
                            )
                    if (
                        node.backend_type in ("comfyui", "qwen_http", "openai_http", "video_http")
                        and not (node.extra_config or {}).get("auth_token")
                        and p_url
                        and p_tok
                    ):
                        probed_tok: Optional[str] = None
                        with contextlib.suppress(Exception):
                            probed_tok = await asyncio.to_thread(
                                self.engine.probe_orphan_auth_token,
                                account,
                                ep,
                                p_url,
                                p_tok,
                                recipe_id=node.recipe_id,
                            )
                        if probed_tok:
                            merged_extra = dict(node.extra_config or {})
                            merged_extra["auth_token"] = probed_tok
                            upd_fields["extra_config"] = merged_extra
                    if probed_url:
                        upd_fields.update(
                            status="online",
                            stage="已自动同步运行中云端实例",
                            public_url=probed_url,
                            circuit_state="closed",
                            cooldown_until=None,
                            consecutive_failures=0,
                            error_message=None,
                        )
                    else:
                        upd_fields.update(
                            status="idle",
                            stage="云端 GPU 实例运行中（点击「继续部署」直接复用，免重新申请）",
                            error_message=None,
                        )
                updated_node = self.db.update_node(node.id, **upd_fields)
                if updated_node is not None and upd_fields.get("status") == "online":
                    self._reset_router_circuit(updated_node.id)
                if updated_node is not None and updated_node.status != node.status:
                    self.emit_node_status(updated_node)
            else:
                orphans.append(
                    OrphanSession(
                        endpoint=ep,
                        accelerator=accel,
                        hardware_label=hardware,
                        variant=variant,
                        machine_shape=shape,
                        account_id=account_id,
                        tracked_node_id=None,
                        is_orphan=True,
                        proxy_url=p_url,
                        proxy_token_expires_at=p_exp_iso,
                    )
                )

        # Mark any tracked active node whose endpoint vanished from server assignments as offline
        if not any(e.startswith("assignments error:") for e in errors):
            for ep, node in tracked_by_ep.items():
                deploy_task = self._deploy_tasks.get(node.id)
                deploy_active = deploy_task is not None and not deploy_task.done()
                if ep not in live_endpoints and not deploy_active:
                    if node.status in ("online", "idle"):
                        upd_off = self.db.update_node(
                            node.id,
                            status="offline",
                            stage="Colab VM 已被系统回收或抢占",
                            colab_endpoint=None,
                            proxy_url=None,
                            proxy_token_expires_at=None,
                        )
                        self.emit_node_status(upd_off)
                    elif node.status in ("stopped", "error", "offline"):
                        # Prune dead endpoint pointer cleanly
                        self.db.update_node(
                            node.id,
                            colab_endpoint=None,
                            proxy_url=None,
                            proxy_token_expires_at=None,
                        )

        if errors and balance_cu is None and not assignments_res:
            status = "error"

        updated = self.db.update_account(
            account_id,
            email=email,
            balance_cu=balance_cu,
            usage_rate_cu_hr=usage_rate,
            active_assignments=active_assignments,
            orphan_sessions=orphans,
            token_expires_at=token_expires_at,
            token_scopes=token_scopes,
            status=status,
            last_error="; ".join(errors) if errors else None,
            last_synced_at=utc_now_iso(),
        )
        assert updated is not None
        return updated

    async def _sync_account_cli_fallback(self, account: AccountRecord) -> AccountRecord:
        account_id = account.id
        base_cmd, env = build_colab_base_cmd(colab_bin=self.colab_bin, account=account)
        errors: List[str] = []

        email = account.email
        auth_provider = account.auth_provider
        balance_cu = account.balance_cu
        usage_rate = account.usage_rate_cu_hr
        active_assignments = account.active_assignments
        status = "active"

        try:
            rc_w, out_w = await self.run_cli(base_cmd + ["whoami"], env, timeout=20.0)
            who = parse_whoami_output(out_w)
            if who["email"]:
                email = who["email"]
            if who["auth_provider"]:
                auth_provider = who["auth_provider"]
            if rc_w != 0 and not who["email"]:
                errors.append(f"whoami exit {rc_w}")
        except Exception as exc:
            errors.append(f"whoami error: {exc}")

        try:
            rc_u, out_u = await self.run_cli(base_cmd + ["usage"], env, timeout=20.0)
            usage = parse_usage_output(out_u)
            if usage["balance_cu"] is not None:
                balance_cu = usage["balance_cu"]
            usage_rate = usage["usage_rate_cu_hr"]
            active_assignments = usage["active_assignments"]
            if rc_u != 0 and usage["balance_cu"] is None:
                errors.append(f"usage exit {rc_u}: {out_u[-200:]}")
        except Exception as exc:
            errors.append(f"usage error: {exc}")

        orphans: List[OrphanSession] = []
        try:
            rc_s, out_s = await self.run_cli(base_cmd + ["sessions"], env, timeout=20.0)
            parsed = parse_sessions_output(out_s, account_id=account_id)
            tracked_by_ep = {
                n.colab_endpoint: n
                for n in self.db.list_nodes(account_id=account_id)
                if n.colab_endpoint and n.status not in ("stopped",)
            }
            for sess in parsed:
                node = tracked_by_ep.get(sess.endpoint)
                if node:
                    sess.tracked_node_id = node.id
                    sess.is_orphan = False
                else:
                    sess.tracked_node_id = None
                    sess.is_orphan = True
                orphans.append(sess)
            if rc_s != 0 and not parsed and "no active sessions" not in out_s.lower():
                errors.append(f"sessions exit {rc_s}")
        except Exception as exc:
            errors.append(f"sessions error: {exc}")

        if errors and balance_cu is None and not email:
            status = "error"

        updated = self.db.update_account(
            account_id,
            email=email,
            auth_provider=auth_provider,
            balance_cu=balance_cu,
            usage_rate_cu_hr=usage_rate,
            active_assignments=active_assignments,
            orphan_sessions=[o for o in orphans if o.is_orphan],
            status=status,
            last_error="; ".join(errors) if errors else None,
            last_synced_at=utc_now_iso(),
        )
        assert updated is not None
        return updated

    async def adopt_orphan_session(
        self, account_id: str, req: AdoptSessionRequest
    ) -> NodeRecord:
        """Adopt an untracked server-side Colab assignment into an isolated local StateStore & Node.

        Automatically probes `/content/comfyui_public_url.txt` and `/content/qwen_public_url.txt`
        via ``ContentsClient`` when ``req.public_url`` is omitted.
        """
        account = self.db.get_account(account_id)
        if not account:
            raise ValueError(f"Account not found: {account_id}")

        recipe = get_recipe(req.recipe_id)
        if not recipe:
            raise ValueError(f"Unknown recipe_id: {req.recipe_id}")

        def _fetch_and_store(node_id: str, config_path: str) -> Dict[str, Any]:
            from colab_cli.state import SessionState, StateStore

            if self._can_use_engine(account):
                assignments = self.engine.list_assignments(account)
            else:
                from colab2api.colab_engine import _call_with_transient_retry

                assignments = list(
                    _call_with_transient_retry(
                        lambda: self._build_colab_python_client(account).list_assignments(),
                        op_name="adopt_list_assignments",
                    )
                )

            target = next((a for a in assignments if a.endpoint == req.endpoint), None)
            if target is None:
                raise RuntimeError(f"Server assignment not found on Colab: {req.endpoint}")

            proxy_info = target.runtime_proxy_info
            expires_dt = proxy_info.expires_at() if hasattr(proxy_info, "expires_at") else None
            variant_name = target.variant.name if hasattr(target.variant, "name") else str(target.variant)
            accel_val = target.accelerator.value if hasattr(target.accelerator, "value") else str(target.accelerator)
            shape_name = target.machine_shape.name if hasattr(target.machine_shape, "name") else str(target.machine_shape)

            sess_state = SessionState(
                name=node_id,
                token=proxy_info.token,
                url=proxy_info.url,
                endpoint=target.endpoint,
                token_expires_at=expires_dt,
                variant=variant_name,
                accelerator=accel_val,
                machine_shape=shape_name,
            )
            Path(config_path).parent.mkdir(parents=True, exist_ok=True)
            StateStore(config_path).add(sess_state)

            probed_url: Optional[str] = None
            if not req.public_url:
                probed_url = self.engine.probe_orphan_tunnel(
                    account,
                    target.endpoint,
                    proxy_info.url,
                    proxy_info.token,
                    recipe_id=recipe.id,
                )

            probed_auth_token: Optional[str] = None
            if recipe.backend_type in ("comfyui", "qwen_http", "openai_http", "video_http"):
                with contextlib.suppress(Exception):
                    probed_auth_token = self.engine.probe_orphan_auth_token(
                        account,
                        target.endpoint,
                        proxy_info.url,
                        proxy_info.token,
                        recipe_id=recipe.id,
                    )

            return {
                "accelerator": accel_val,
                "machine_shape": shape_name,
                "endpoint": target.endpoint,
                "proxy_url": proxy_info.url,
                "proxy_token_expires_at": _dt_to_iso(expires_dt),
                "probed_public_url": probed_url,
                "probed_auth_token": probed_auth_token,
            }

        node_id = f"node-{uuid.uuid4().hex[:8]}"
        config_path = str(SESSIONS_DIR / f"{node_id}.json")
        info = await asyncio.to_thread(_fetch_and_store, node_id, config_path)

        now = utc_now_iso()
        gpu_tier = "CPU" if info["accelerator"] == "NONE" else info["accelerator"]
        node_name = req.name or f"Adopted {gpu_tier} ({req.endpoint[:10]})"
        public_url = (
            req.public_url.strip().rstrip("/")
            if req.public_url
            else info.get("probed_public_url")
        )
        extra_config: Dict[str, Any] = {}
        if info.get("probed_auth_token"):
            extra_config["auth_token"] = info["probed_auth_token"]

        node = self.db.create_node(
            {
                "id": node_id,
                "name": node_name,
                "source": "colab",
                "account_id": account_id,
                "recipe_id": recipe.id,
                "backend_type": recipe.backend_type,
                "gpu_tier": gpu_tier,
                "high_mem": info["machine_shape"] == "HIGH_RAM",
                "status": "online" if public_url else "idle",
                "stage": "已接管运行中会话" if public_url else "已接管会话（可点击刷新隧道或部署）",
                "public_url": public_url,
                "proxy_url": info.get("proxy_url"),
                "proxy_token_expires_at": info.get("proxy_token_expires_at"),
                "colab_session_name": node_id,
                "colab_config_path": config_path,
                "colab_endpoint": req.endpoint,
                "models": list(recipe.models),
                "circuit_state": "closed",
                "cooldown_until": None,
                "consecutive_failures": 0,
                "extra_config": extra_config,
                "auto_idle_minutes": req.auto_idle_minutes,
                "started_at": now,
                "last_used_at": now,
            }
        )
        self._reset_router_circuit(node.id)
        self.append_log(
            node.id,
            f"Adopted orphan Colab assignment {req.endpoint} ({gpu_tier}) into {config_path}"
            + (f" (auto-recovered tunnel: {public_url})" if info.get("probed_public_url") else "")
            + (" (auto-recovered worker auth token)" if info.get("probed_auth_token") else ""),
            stage="adopted",
        )

        remaining = [o for o in account.orphan_sessions if o.endpoint != req.endpoint]
        self.db.update_account(account_id, orphan_sessions=remaining)
        return node

    async def unassign_orphan_session(self, account_id: str, endpoint: str) -> Dict[str, Any]:
        """Directly terminate/unassign an orphan server-side Colab assignment to stop billing."""
        account = self.db.get_account(account_id)
        if not account:
            raise ValueError(f"Account not found: {account_id}")

        def _do_unassign() -> None:
            if self._can_use_engine(account):
                self.engine.unassign_runtime(account, endpoint)
            else:
                client = self._build_colab_python_client(account)
                client.unassign(endpoint)

        await asyncio.to_thread(_do_unassign)

        existing_node = self.db.get_node_by_endpoint(endpoint)
        if existing_node:
            self.db.update_node(
                existing_node.id,
                status="stopped",
                stage="已释放停机",
                public_url=None,
                proxy_url=None,
                proxy_token_expires_at=None,
                queue_running=0,
                queue_pending=0,
            )

        remaining = [o for o in account.orphan_sessions if o.endpoint != endpoint]
        self.db.update_account(
            account_id,
            orphan_sessions=remaining,
            active_assignments=max(0, account.active_assignments - 1),
        )
        return {"ok": True, "endpoint": endpoint, "account_id": account_id}

    # ------------------------------------------------------------------
    # Node Creation & Manual Channel Attachment
    # ------------------------------------------------------------------

    async def create_colab_node(self, req: NodeCreate) -> NodeRecord:
        recipe = get_recipe(req.recipe_id)
        if not recipe:
            raise ValueError(f"Unknown recipe_id: {req.recipe_id}")

        account_id = req.account_id
        if not account_id:
            default_acc = self.db.get_default_account()
            account_id = default_acc.id if default_acc else None

        gpu_tier = (req.gpu_tier or recipe.recommended_gpu).upper()
        node_id = f"node-{uuid.uuid4().hex[:8]}"
        models = req.models if req.models else list(recipe.models)
        name = req.name or f"{recipe.id}-{gpu_tier.lower()}-{node_id[-4:]}"

        extra = dict(req.extra_config or {})
        allow_overflow = bool(req.allow_vram_overflow or extra.get("allow_vram_overflow"))
        if allow_overflow:
            extra["allow_vram_overflow"] = True

        # Enforce pre-flight VRAM & LoRA base-model guardrail for Model Hub runtimes when called directly via /nodes
        try:
            from colab2api.hub_runtimes import is_hub_runtime
            from colab2api.vram_estimator import (
                estimate_model_vram,
                get_suggested_base_models,
                validate_vram_guardrail,
            )

            if is_hub_runtime(recipe.id) and not extra.get("vram_guardrail_verified"):
                is_lora = bool(extra.get("is_lora", False))
                base_model_repo = str(extra.get("base_model_repo") or "").strip() or None
                if is_lora and not base_model_repo:
                    base_hint = str(extra.get("base_model") or extra.get("architecture") or "").strip() or None
                    raise VramGuardrailError(
                        "LoRA 适配器不能独立运行，请先选择或填写兼容的基座模型仓库 (base_model_repo)。",
                        details={
                            "code": "lora_base_required",
                            "gpu_tier": gpu_tier,
                            "status": "blocked",
                            "suggested_base_models": get_suggested_base_models(base_hint),
                        },
                        estimate={},
                    )
                hub_repo = str(
                    extra.get("hub_repo_id")
                    or extra.get("repo_id")
                    or extra.get("hf_model_id")
                    or ""
                ).strip()
                if hub_repo:
                    mod_map = {
                        "hub-llm-vllm": "text",
                        "hub-llm-ollama": "text",
                        "hub-image-diffusers": "image",
                        "hub-video-diffusers": "video",
                    }
                    est = estimate_model_vram(
                        modality=str(extra.get("hub_modality") or mod_map.get(recipe.id, "text")),
                        repo_id=hub_repo,
                        name=str(req.name or hub_repo),
                        weight_bytes=extra.get("weight_bytes"),
                        param_billions=extra.get("param_billions"),
                        precision=str(extra.get("precision") or "auto"),
                        quantization=extra.get("quantization"),
                        offload_mode=str(extra.get("offload_mode") or "auto"),
                        context_length=int(extra.get("context_length") or extra.get("max_model_len") or 8192),
                        max_resolution=extra.get("max_resolution"),
                        max_frames=int(extra.get("max_frames") or 49),
                        selected_gpu=gpu_tier,
                        architecture=extra.get("architecture") or extra.get("base_model"),
                        source=str(extra.get("hub_source") or "huggingface"),
                        runtime_id=recipe.id,
                        gated=bool(extra.get("gated", False)),
                        requires_token=bool(extra.get("requires_token", False)),
                        has_token=bool(extra.get("hub_token") or extra.get("hf_token")),
                        is_lora=is_lora,
                        base_model=extra.get("base_model"),
                        base_model_repo=base_model_repo,
                    )
                    guard_ok, guard_err, guard_details = validate_vram_guardrail(
                        est,
                        gpu_tier,
                        allow_vram_overflow=allow_overflow,
                    )
                    if not guard_ok:
                        raise VramGuardrailError(
                            guard_err or "显存预检拦截：超出目标 GPU 可用显存上限",
                            details=guard_details,
                            estimate=est,
                        )
                    if not isinstance(extra.get("vram_limits"), dict) or not extra["vram_limits"]:
                        extra["vram_limits"] = dict(
                            guard_details.get("safe_limits") or est.get("safe_runtime_limits") or {}
                        )
                    extra.setdefault(
                        "vram_estimate_summary",
                        {
                            "weights_gb": est.get("weights_gb"),
                            "total_full_gb": est.get("total_full_gb"),
                            "total_offload_gb": est.get("total_offload_gb"),
                            "effective_vram_gb": est.get("effective_vram_gb"),
                            "disk_required_gb": est.get("disk_required_gb"),
                            "disk_status": guard_details.get("disk_status"),
                            "precision_effective": est.get("precision_effective"),
                            "offload_effective": est.get("offload_effective"),
                            "gpu_tier": gpu_tier,
                            "status": guard_details.get("status"),
                            "utilization_pct": guard_details.get("utilization_pct"),
                            "headroom_gb": guard_details.get("headroom_gb"),
                            "recommended_gpu": est.get("recommended_gpu"),
                            "recommended_quant": est.get("recommended_quant"),
                        },
                    )
                    if est.get("resource_plan"):
                        extra.setdefault("resource_plan", est.get("resource_plan"))
                    extra["vram_guardrail_verified"] = True
        except VramGuardrailError:
            raise
        except Exception as exc:
            logger.debug("Optional hub VRAM guardrail check skipped: %s", exc)

        drive_cache_enabled = bool(req.drive_cache_enabled or extra.get("use_drive_cache"))
        if drive_cache_enabled:
            extra["use_drive_cache"] = True
        if not extra.get("auth_token"):
            extra["auth_token"] = secrets.token_urlsafe(24)

        tunnel_mode = req.tunnel_mode or "cloudflared_quick"
        if extra.get("cloudflared_token"):
            tunnel_mode = "cloudflared_named"

        node = self.db.create_node(
            {
                "id": node_id,
                "name": name,
                "source": "colab",
                "account_id": account_id,
                "recipe_id": recipe.id,
                "backend_type": recipe.backend_type,
                "gpu_tier": gpu_tier,
                "high_mem": bool(req.high_mem and gpu_tier not in HIGH_MEM_UNSUPPORTED_GPUS),
                "status": "provisioning" if req.auto_deploy else "stopped",
                "stage": "排队准备部署..." if req.auto_deploy else "已创建（未启动）",
                "colab_session_name": node_id,
                "colab_config_path": str(SESSIONS_DIR / f"{node_id}.json"),
                "models": models,
                "priority": req.priority,
                "weight": req.weight,
                "max_concurrency": req.max_concurrency,
                "group_id": req.group_id,
                "tags": list(req.tags or []),
                "tunnel_mode": tunnel_mode,
                "drive_cache_enabled": drive_cache_enabled,
                "wake_on_demand": req.wake_on_demand,
                "auto_idle_minutes": req.auto_idle_minutes,
                "extra_config": extra,
            }
        )
        if req.auto_deploy:
            self.start_deploy_task(node.id)
        return node

    create_node = create_colab_node

    def create_manual_node(self, req: ManualNodeCreate) -> NodeRecord:
        recipe = get_recipe(req.recipe_id)
        backend_type = req.backend_type or (recipe.backend_type if recipe else "comfyui")
        models = req.models if req.models else (list(recipe.models) if recipe else [req.recipe_id])
        extra = dict(req.extra_config or {})
        if req.auth_token:
            extra["auth_token"] = req.auth_token

        url = req.public_url.strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise ValueError("public_url must start with http:// or https://")

        now = utc_now_iso()
        return self.db.create_node(
            {
                "name": req.name.strip(),
                "source": "manual",
                "account_id": None,
                "recipe_id": req.recipe_id,
                "backend_type": backend_type,
                "gpu_tier": (req.gpu_tier or "G4").upper(),
                "high_mem": False,
                "status": "online",
                "stage": "外部渠道已接入",
                "public_url": url,
                "models": models,
                "priority": req.priority,
                "weight": req.weight,
                "max_concurrency": req.max_concurrency,
                "group_id": req.group_id,
                "tags": list(req.tags or []),
                "auto_idle_minutes": req.auto_idle_minutes,
                "extra_config": extra,
                "started_at": now,
                "last_used_at": now,
            }
        )

    # ------------------------------------------------------------------
    # One-Click Async Deployment Pipeline (Python-native Engine + Legacy Fallback)
    # ------------------------------------------------------------------

    def start_deploy_task(self, node_id: str) -> asyncio.Task:
        existing = self._deploy_tasks.get(node_id)
        if existing and not existing.done():
            return existing
        task = asyncio.create_task(self.deploy_node(node_id), name=f"deploy-{node_id}")
        self._deploy_tasks[node_id] = task
        return task

    async def deploy_node(self, node_id: str) -> NodeRecord:
        """Full one-click deploy pipeline: provision -> (drive mount) -> install -> download -> start -> online."""
        node = self.db.get_node(node_id)
        if not node:
            raise ValueError(f"Node not found: {node_id}")
        if node.source != "colab":
            raise ValueError("Only Colab-managed nodes can be deployed via ColabManager")

        account = self.db.get_account(node.account_id) if node.account_id else self.db.get_default_account()
        if (
            self._auto_migrate_keyring
            and account is not None
            and not self._has_vault_credentials(account)
            and (account.is_default or account.id == "acc-default")
        ):
            migrated = await asyncio.to_thread(self.ensure_default_keyring_vaulted, account.id)
            if migrated is not None:
                account = migrated

        session_name = node.colab_session_name or node.id
        config_path = node.colab_config_path or str(SESSIONS_DIR / f"{node.id}.json")
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)

        # Ensure per-node worker auth_token exists in extra_config
        extra_cfg = dict(node.extra_config or {})
        if not extra_cfg.get("auth_token"):
            extra_cfg["auth_token"] = secrets.token_urlsafe(24)
        use_drive_cache = bool(node.drive_cache_enabled or extra_cfg.get("use_drive_cache"))
        if use_drive_cache:
            extra_cfg["use_drive_cache"] = True
        tunnel_mode = "cloudflared_named" if extra_cfg.get("cloudflared_token") else (node.tunnel_mode or "cloudflared_quick")

        self.clear_node_logs(node_id)
        self.append_log(
            node_id,
            f"Starting one-click deployment: recipe={node.recipe_id}, gpu={node.gpu_tier}, "
            f"session={session_name}, drive_cache={use_drive_cache}, tunnel={tunnel_mode}",
            stage="provisioning",
        )
        node = self.db.update_node(
            node_id,
            status="provisioning",
            stage=f"正在申请 Colab {node.gpu_tier} GPU 实例...",
            error_message=None,
            pending_drive_auth_url=None,
            colab_session_name=session_name,
            colab_config_path=config_path,
            drive_cache_enabled=use_drive_cache,
            tunnel_mode=tunnel_mode,
            extra_config=extra_cfg,
        )
        assert node is not None
        self.emit_node_status(node)

        cancel_event = threading.Event()
        self._deploy_cancel_events[node_id] = cancel_event

        try:
            if self._can_use_engine(account):
                return await self._deploy_node_via_engine(
                    node=node,
                    account=account,
                    session_name=session_name,
                    config_path=config_path,
                    extra_cfg=extra_cfg,
                    use_drive_cache=use_drive_cache,
                    cancel_event=cancel_event,
                )
            return await self._deploy_node_via_cli_fallback(
                node=node,
                account=account,
                session_name=session_name,
                config_path=config_path,
                extra_cfg=extra_cfg,
            )
        except asyncio.CancelledError:
            cancel_event.set()
            self.append_log(node_id, "Deployment cancelled by user", level="warning", stage="stopped")
            stopped_node = self.db.update_node(
                node_id,
                status="stopped",
                stage="部署已取消",
                error_message="Deployment cancelled",
                pending_drive_auth_url=None,
            )
            self.emit_node_status(stopped_node)
            raise
        except Exception as exc:
            if cancel_event.is_set():
                stopped_node = self.db.update_node(
                    node_id,
                    status="stopped",
                    stage="部署已取消",
                    error_message="Deployment cancelled",
                    pending_drive_auth_url=None,
                )
                assert stopped_node is not None
                self.emit_node_status(stopped_node)
                return stopped_node
            err = str(exc) if isinstance(exc, ColabProvisionError) else sanitize_cli_output(str(exc))
            self.append_log(node_id, f"Deployment failed: {err}", level="error", stage="error")
            updated = self.db.update_node(
                node_id,
                status="error",
                stage="部署失败",
                error_message=err[:1000],
                pending_drive_auth_url=None,
            )
            assert updated is not None
            self.emit_node_status(updated)
            return updated
        finally:
            cancel_event.set()
            if self._deploy_cancel_events.get(node_id) is cancel_event:
                self._deploy_cancel_events.pop(node_id, None)
            cur = self._deploy_tasks.get(node_id)
            if cur is asyncio.current_task():
                self._deploy_tasks.pop(node_id, None)

    async def _deploy_node_via_engine(
        self,
        *,
        node: NodeRecord,
        account: Optional[AccountRecord],
        session_name: str,
        config_path: str,
        extra_cfg: Dict[str, Any],
        use_drive_cache: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> NodeRecord:
        assert account is not None
        node_id = node.id

        raw_fb = extra_cfg.get("fallback_gpus")
        fallback_gpus: List[str] = (
            [str(g).strip().upper() for g in raw_fb if str(g or "").strip()]
            if isinstance(raw_fb, list)
            else []
        )
        try:
            queue_wait_minutes = max(0, min(120, int(extra_cfg.get("queue_wait_minutes") or 0)))
        except (TypeError, ValueError):
            queue_wait_minutes = 0
        fb_note = f", fallback={fallback_gpus}" if fallback_gpus else ""
        qw_note = f", queue_wait={queue_wait_minutes}m" if queue_wait_minutes > 0 else ""

        # Stage 1: Reuse existing live Colab VM bound to this node if still running, else allocate new VM
        reused_sess: Optional[Any] = None
        if node.colab_endpoint:
            self.append_log(
                node_id,
                f"[ColabEngine] Checking existing bound Colab VM {node.colab_endpoint} before provisioning...",
                stage="provisioning",
            )
            try:
                live_assignments = await asyncio.to_thread(self.engine.list_assignments, account)
                existing_a = next((a for a in live_assignments if a.endpoint == node.colab_endpoint), None)
                if existing_a is not None:
                    from colab_cli.state import SessionState, StateStore

                    p_info = getattr(existing_a, "runtime_proxy_info", None)
                    p_tok = getattr(p_info, "token", "") if p_info is not None else ""
                    p_url = getattr(p_info, "url", "") if p_info is not None else ""
                    p_exp = p_info.expires_at() if p_info is not None and hasattr(p_info, "expires_at") else None
                    accel_val = (
                        existing_a.accelerator.value
                        if hasattr(existing_a.accelerator, "value")
                        else str(existing_a.accelerator)
                    )
                    var_val = (
                        existing_a.variant.name
                        if hasattr(existing_a.variant, "name")
                        else str(existing_a.variant)
                    )
                    shape_val = (
                        existing_a.machine_shape.name
                        if hasattr(existing_a.machine_shape, "name")
                        else str(existing_a.machine_shape)
                    )
                    prev_sess = self.engine.load_session_state(node)
                    reused_sess = SessionState(
                        name=session_name,
                        token=p_tok,
                        url=p_url,
                        endpoint=existing_a.endpoint,
                        token_expires_at=p_exp,
                        variant=var_val,
                        accelerator=accel_val,
                        machine_shape=shape_val,
                        kernel_id=getattr(prev_sess, "kernel_id", None) if prev_sess else None,
                        session_id=getattr(prev_sess, "session_id", None) if prev_sess else None,
                    )
                    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
                    StateStore(str(config_path)).add(reused_sess)
                    self.append_log(
                        node_id,
                        f"[ColabEngine] 检测到已绑定的云端实例 {existing_a.endpoint} ({accel_val}) 仍在运行，直接复用（免重复申请与计费）！",
                        stage="provisioning",
                    )
                else:
                    self.append_log(
                        node_id,
                        f"[ColabEngine] Previously bound endpoint {node.colab_endpoint} is no longer active; allocating a fresh VM.",
                        stage="provisioning",
                    )
            except Exception as exc:
                self.append_log(
                    node_id,
                    f"[ColabEngine] Existing endpoint check warning ({exc}); proceeding with allocation.",
                    level="warning",
                    stage="provisioning",
                )

        if reused_sess is not None:
            sess = reused_sess
        else:
            # Stage 1b: Python-native VM allocation with same-nbh reconciliation & optional GPU fallback
            self.append_log(
                node_id,
                f"[ColabEngine] Requesting {node.gpu_tier} runtime "
                f"(high_mem={node.high_mem and node.gpu_tier not in HIGH_MEM_UNSUPPORTED_GPUS}{fb_note}{qw_note})...",
                stage="provisioning",
            )

            def _on_assign_log(msg: str, lvl: str) -> None:
                if cancel_event is not None and cancel_event.is_set():
                    return
                self.append_log(node_id, msg, level=lvl, stage="provisioning")

            def _on_assign_stage(stage_text: str) -> None:
                if cancel_event is not None and cancel_event.is_set():
                    return
                upd = self.db.update_node(node_id, stage=stage_text)
                self.emit_node_status(upd)

            sess = await asyncio.to_thread(
                self.engine.assign_runtime,
                account,
                node.gpu_tier,
                node.high_mem,
                session_name=session_name,
                config_path=config_path,
                fallback_gpus=fallback_gpus or None,
                queue_wait_minutes=queue_wait_minutes,
                cancel_event=cancel_event,
                on_log=_on_assign_log,
                on_stage=_on_assign_stage,
            )
        actual_gpu = str(getattr(sess, "accelerator", "") or node.gpu_tier).strip().upper()
        if actual_gpu == "NONE":
            actual_gpu = "CPU"
        fell_back = bool(actual_gpu and actual_gpu != node.gpu_tier.upper())
        # Adapt Model Hub VRAM safe_limits when falling back to a different GPU tier (e.g. A100 -> L4)
        compat_limits = extra_cfg.get("compatible_gpu_limits")
        if fell_back and isinstance(compat_limits, dict) and isinstance(compat_limits.get(actual_gpu), dict):
            adapted = dict(compat_limits[actual_gpu])
            extra_cfg["vram_limits"] = adapted
            if adapted.get("offload_mode"):
                extra_cfg["offload_mode"] = adapted["offload_mode"]
        now_started = utc_now_iso()
        node = self.db.update_node(
            node_id,
            gpu_tier=actual_gpu or node.gpu_tier,
            high_mem=bool(node.high_mem and actual_gpu not in HIGH_MEM_UNSUPPORTED_GPUS),
            colab_endpoint=sess.endpoint,
            proxy_url=sess.url,
            proxy_token_expires_at=_dt_to_iso(getattr(sess, "token_expires_at", None)),
            extra_config=extra_cfg,
            started_at=now_started,
            last_used_at=now_started,
        )
        assert node is not None
        self.emit_node_status(node)
        self.append_log(
            node_id,
            (f"已自动降级分配至 {node.gpu_tier} GPU！" if fell_back else "")
            + f"Colab VM allocated: gpu={node.gpu_tier}, endpoint={sess.endpoint}, proxy={sess.url}",
            stage="provisioning",
        )

        # Optional Stage 1.5: Google Drive Mount (non-blocking hook, graceful SSD fallback)
        if use_drive_cache:
            upd_drv = self.db.update_node(node_id, stage="正在挂载 Google Drive 权重缓存...")
            self.emit_node_status(upd_drv)
            self.append_log(node_id, "Mounting Google Drive (/content/drive) for staged weight cache...", stage="drive_mount")

            def _on_drive_consent(uri: str) -> None:
                self.append_log(
                    node_id,
                    f"DRIVE_CONSENT_REQUIRED: {uri}",
                    level="warning",
                    stage="drive_mount",
                )
                self.emit_node_status(self.db.get_node(node_id))

            def _on_drive_log(msg: str, lvl: str) -> None:
                self.append_log(node_id, msg, level=lvl, stage="drive_mount")

            mount_res = await asyncio.to_thread(
                self.engine.mount_google_drive,
                node,
                account,
                on_consent_required=_on_drive_consent,
                on_log=_on_drive_log,
            )
            self.emit_node_status(self.db.get_node(node_id))
            if mount_res.get("mounted"):
                self.append_log(node_id, "Google Drive mounted cleanly at /content/drive.", stage="drive_mount")
            else:
                self.append_log(
                    node_id,
                    f"Google Drive mount skipped/failed ({mount_res.get('error')}); continuing with local /content SSD.",
                    level="warning",
                    stage="drive_mount",
                )

        # Stages 2..4: Execute recipe scripts via ColabRuntime
        scripts = get_recipe_scripts(
            node.recipe_id,
            gpu_tier=node.gpu_tier,
            extra_config=self._effective_extra_config(extra_cfg),
        )
        stage_labels = {
            "installing": "正在安装依赖与 Cloudflare 隧道...",
            "downloading": "正在高速拉取模型权重 (hf_transfer)...",
            "starting": "正在启动推理服务并建立 HTTPS 隧道...",
        }

        public_url: Optional[str] = None
        node_script_dir = SCRIPTS_DIR / node.id
        node_script_dir.mkdir(parents=True, exist_ok=True)

        for stage_name, filename, source in scripts:
            script_path = node_script_dir / filename
            script_path.write_text(source, encoding="utf-8")
            upd_stg = self.db.update_node(
                node_id,
                status=stage_name,
                stage=stage_labels.get(stage_name, f"执行阶段: {stage_name}"),
            )
            self.emit_node_status(upd_stg)
            self.append_log(node_id, f"=== Stage: {stage_name} ({filename}) ===", stage=stage_name)

            def _stream_out(line: str, lvl: str, _stage: str = stage_name) -> None:
                self.append_log(node_id, line, level=lvl, stage=_stage)

            exec_res = await asyncio.to_thread(
                self.engine.exec_code,
                node,
                source,
                account=account,
                shell=False,
                timeout=0,  # idle timeout disabled during long downloads/installs
                on_output=_stream_out,
                max_retries=2,
                cancel_event=cancel_event,
            )
            combined = (exec_res.stdout or "") + "\n" + (exec_res.stderr or "")
            found_url = extract_tunnel_url(combined)
            if found_url:
                public_url = found_url
            if not exec_res.ok:
                detail = sanitize_cli_output(exec_res.traceback or exec_res.stderr or exec_res.stdout or "unknown error")
                raise RuntimeError(f"阶段 {stage_name} 执行失败: {detail[-600:]}")

        if not public_url:
            raise RuntimeError("服务已启动，但未能从远程日志提取 Cloudflare 隧道公网地址")

        ready_ts = utc_now_iso()
        updated = self.db.update_node(
            node_id,
            status="online",
            stage="在线就绪",
            public_url=public_url,
            circuit_state="closed",
            cooldown_until=None,
            consecutive_failures=0,
            error_message=None,
            pending_drive_auth_url=None,
            last_used_at=ready_ts,
            last_health_at=ready_ts,
        )
        self._reset_router_circuit(node_id)
        self.emit_node_status(updated)
        self.append_log(node_id, f"Deployment complete! Public URL: {public_url}", level="info", stage="online")
        assert updated is not None
        return updated

    async def _deploy_node_via_cli_fallback(
        self,
        *,
        node: NodeRecord,
        account: Optional[AccountRecord],
        session_name: str,
        config_path: str,
        extra_cfg: Dict[str, Any],
    ) -> NodeRecord:
        node_id = node.id
        new_cmd, env = build_colab_new_cmd(
            session_name=session_name,
            gpu_tier=node.gpu_tier,
            high_mem=node.high_mem,
            config_path=config_path,
            account=account,
            colab_bin=self.colab_bin,
        )
        # Preserve colab_cli's internal same-nbh reconciliation (2 retries * 8s backoff)
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "2")
        env.setdefault("COLAB_CLI_RETRY_BACKOFF", "8")
        env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "120")

        max_retries = 1
        provision_ok = False
        last_out = ""
        for attempt in range(max_retries + 1):
            self.append_log(
                node_id,
                f"[provision attempt {attempt + 1}/{max_retries + 1}] {' '.join(new_cmd)}",
                stage="provisioning",
            )
            rc, out = await self.run_cli(
                new_cmd,
                env,
                node_id=node_id,
                stage="provisioning",
                timeout=240.0,
            )
            last_out = out
            if rc == 0:
                provision_ok = True
                break
            if attempt < max_retries and _is_retryable_provision_error(out):
                delay = 12
                self.append_log(
                    node_id,
                    f"Colab backend transient error (503/timeout); retrying in {delay}s...",
                    level="warning",
                    stage="provisioning",
                )
                upd_retry = self.db.update_node(
                    node_id,
                    stage=f"Colab 临时繁忙，{delay}s 后自动重试申请 ({attempt + 1}/{max_retries})...",
                )
                self.emit_node_status(upd_retry)
                await asyncio.sleep(delay)
            else:
                break

        if not provision_ok:
            raise ColabProvisionError(
                format_colab_provision_error(last_out, node.gpu_tier),
                tried_gpus=[node.gpu_tier],
                retryable=_is_retryable_provision_error(last_out),
            )

        endpoint = self._read_session_endpoint(config_path, session_name)
        now_started = utc_now_iso()
        self.db.update_node(
            node_id,
            colab_endpoint=endpoint,
            started_at=now_started,
            last_used_at=now_started,
        )

        base_cmd, env = build_colab_base_cmd(
            colab_bin=self.colab_bin,
            account=account,
            config_path=config_path,
        )
        scripts = get_recipe_scripts(
            node.recipe_id,
            gpu_tier=node.gpu_tier,
            extra_config=self._effective_extra_config(extra_cfg),
        )
        stage_labels = {
            "installing": "正在安装依赖与 Cloudflare 隧道...",
            "downloading": "正在高速拉取模型权重 (hf_transfer)...",
            "starting": "正在启动推理服务并建立 HTTPS 隧道...",
        }

        public_url: Optional[str] = None
        node_script_dir = SCRIPTS_DIR / node.id
        node_script_dir.mkdir(parents=True, exist_ok=True)

        for stage_name, filename, source in scripts:
            script_path = node_script_dir / filename
            script_path.write_text(source, encoding="utf-8")
            self.db.update_node(
                node_id,
                status=stage_name,
                stage=stage_labels.get(stage_name, f"执行阶段: {stage_name}"),
            )
            self.append_log(node_id, f"=== Stage: {stage_name} ({filename}) ===", stage=stage_name)
            exec_cmd = base_cmd + ["exec", "-s", session_name, "--timeout", "0", "-f", str(script_path)]
            rc, out = await self.run_cli(
                exec_cmd,
                env,
                node_id=node_id,
                stage=stage_name,
                timeout=3600.0,
            )
            found_url = extract_tunnel_url(out)
            if found_url:
                public_url = found_url
            if rc != 0:
                raise RuntimeError(f"阶段 {stage_name} 执行失败 (exit {rc}): {out[-600:]}")

        if not public_url:
            raise RuntimeError("服务已启动，但未能从远程日志提取 Cloudflare 隧道公网地址")

        ready_ts = utc_now_iso()
        updated = self.db.update_node(
            node_id,
            status="online",
            stage="在线就绪",
            public_url=public_url,
            circuit_state="closed",
            cooldown_until=None,
            consecutive_failures=0,
            error_message=None,
            last_used_at=ready_ts,
            last_health_at=ready_ts,
        )
        self._reset_router_circuit(node_id)
        self.emit_node_status(updated)
        self.append_log(node_id, f"Deployment complete! Public URL: {public_url}", level="info", stage="online")
        assert updated is not None
        return updated

    # ------------------------------------------------------------------
    # Stop, Emergency Stop All, Non-Destructive Tunnel Refresh, Delete
    # ------------------------------------------------------------------

    async def stop_node(self, node_id: str, *, reason: str = "user_requested") -> NodeRecord:
        """Stop a managed Colab VM (or mark manual node stopped) and release compute billing."""
        node = self.db.get_node(node_id)
        if not node:
            raise ValueError(f"Node not found: {node_id}")

        # Signal any active background deploy thread & Drive consent waiter to stop immediately
        cancel_ev = self._deploy_cancel_events.get(node_id)
        if cancel_ev is not None:
            cancel_ev.set()
        with contextlib.suppress(Exception):
            self.engine.confirm_drive_consent(node_id, approved=False)

        task = self._deploy_tasks.pop(node_id, None)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

        if node.source == "manual":
            updated = self.db.update_node(
                node_id,
                status="stopped",
                stage="已停用",
                queue_running=0,
                queue_pending=0,
            )
            assert updated is not None
            return updated

        self.db.update_node(node_id, status="stopping", stage="正在停止并释放 Colab GPU...")
        self.append_log(node_id, f"Stopping Colab node ({reason})...", stage="stopping")

        account = self.db.get_account(node.account_id) if node.account_id else self.db.get_default_account()
        session_name = node.colab_session_name or node.id
        config_path = node.colab_config_path

        stopped_via_engine = False
        if account is not None and self._can_use_engine(account) and node.colab_endpoint:
            try:
                await asyncio.to_thread(
                    self.engine.unassign_runtime,
                    account,
                    node.colab_endpoint,
                    config_path=config_path,
                    session_name=session_name,
                )
                stopped_via_engine = True
                self.append_log(
                    node_id,
                    f"Released Colab assignment {node.colab_endpoint} via ColabEngine",
                    stage="stopping",
                )
            except Exception as exc:
                self.append_log(
                    node_id,
                    f"ColabEngine unassign warning: {exc}",
                    level="warning",
                    stage="stopping",
                )

        if not stopped_via_engine:
            stopped_via_cli = False
            if config_path and Path(config_path).exists():
                base_cmd, env = build_colab_base_cmd(
                    colab_bin=self.colab_bin,
                    account=account,
                    config_path=config_path,
                )
                try:
                    rc, out = await self.run_cli(
                        base_cmd + ["stop", "-s", session_name],
                        env,
                        node_id=node_id,
                        stage="stopping",
                        timeout=60.0,
                    )
                    stopped_via_cli = rc == 0
                    if not stopped_via_cli:
                        self.append_log(
                            node_id,
                            f"colab stop returned {rc}: {out[-300:]}",
                            level="warning",
                            stage="stopping",
                        )
                except Exception as exc:
                    self.append_log(
                        node_id,
                        f"colab stop exception: {exc}",
                        level="warning",
                        stage="stopping",
                    )

            if not stopped_via_cli and node.colab_endpoint:
                try:
                    def _unassign():
                        client = self._build_colab_python_client(account)
                        client.unassign(node.colab_endpoint)

                    await asyncio.to_thread(_unassign)
                    self.append_log(
                        node_id,
                        f"Released Colab assignment {node.colab_endpoint} via direct unassign",
                        stage="stopping",
                    )
                except Exception as exc:
                    self.append_log(
                        node_id,
                        f"Fallback unassign notice: {exc}",
                        level="warning",
                        stage="stopping",
                    )

        stage_label = "空闲超时已自动停机" if reason == "auto_idle_timeout" else "已停机释放"
        updated = self.db.update_node(
            node_id,
            status="stopped",
            stage=stage_label,
            public_url=None,
            colab_endpoint=None,
            proxy_url=None,
            proxy_token_expires_at=None,
            pending_drive_auth_url=None,
            queue_running=0,
            queue_pending=0,
            vram_used_gb=0.0,
            ram_used_gb=0.0,
            consecutive_failures=0,
        )
        self.append_log(node_id, f"Node stopped ({reason}).", stage="stopped")
        self.emit_node_status(updated)
        assert updated is not None
        return updated

    async def stop_all_nodes(
        self,
        *,
        reason: str = "emergency_stop_all",
        include_orphans: bool = True,
    ) -> Dict[str, Any]:
        """Emergency Stop All: terminate every running Colab node and any live cloud orphan assignments."""
        stopped_nodes: List[str] = []
        unassigned_orphans: List[str] = []
        errors: List[str] = []

        nodes = self.db.list_nodes()
        for node in nodes:
            if node.source != "colab":
                continue
            if node.status == "stopped" and not node.colab_endpoint:
                continue
            try:
                await self.stop_node(node.id, reason=reason)
                stopped_nodes.append(node.id)
            except Exception as exc:
                errors.append(f"node {node.id}: {exc}")

        if include_orphans:
            # Refresh live cloud assignments first so newly created untracked orphans are never missed
            with contextlib.suppress(Exception):
                await self.sync_all_accounts_once()
            for acc in self.db.list_accounts():
                for orphan in list(acc.orphan_sessions):
                    try:
                        await self.unassign_orphan_session(acc.id, orphan.endpoint)
                        unassigned_orphans.append(orphan.endpoint)
                    except Exception as exc:
                        errors.append(f"orphan {orphan.endpoint}: {exc}")

        return {
            "ok": len(errors) == 0,
            "stopped_nodes": stopped_nodes,
            "unassigned_orphans": unassigned_orphans,
            "errors": errors,
        }

    async def refresh_tunnel(self, node_id: str) -> NodeRecord:
        """Non-destructively restart ONLY cloudflared (keeping healthy ComfyUI/Qwen VRAM warm)."""
        node = self.db.get_node(node_id)
        if not node:
            raise ValueError(f"Node not found: {node_id}")
        if node.source != "colab":
            raise ValueError("Cannot refresh Colab tunnel on a manual external channel")

        account = self.db.get_account(node.account_id) if node.account_id else self.db.get_default_account()
        session_name = node.colab_session_name or node.id
        config_path = node.colab_config_path

        filename, source = get_refresh_tunnel_script(
            node.recipe_id,
            extra_config=self._effective_extra_config(node.extra_config),
        )
        node_script_dir = SCRIPTS_DIR / node.id
        node_script_dir.mkdir(parents=True, exist_ok=True)
        script_path = node_script_dir / filename
        script_path.write_text(source, encoding="utf-8")

        prev_status = node.status
        upd_start = self.db.update_node(
            node_id,
            status="starting",
            stage="正在无损刷新 Cloudflare 隧道...",
            error_message=None,
        )
        self.emit_node_status(upd_start)
        self.append_log(node_id, f"Refreshing tunnel non-destructively via {filename}...", stage="refresh_tunnel")

        try:
            if account is not None and self._can_use_engine(account):
                def _stream_out(line: str, lvl: str) -> None:
                    self.append_log(node_id, line, level=lvl, stage="refresh_tunnel")

                exec_res = await asyncio.to_thread(
                    self.engine.exec_code,
                    node,
                    source,
                    account=account,
                    shell=False,
                    timeout=180.0,
                    on_output=_stream_out,
                    max_retries=2,
                )
                combined = (exec_res.stdout or "") + "\n" + (exec_res.stderr or "")
                new_url = extract_tunnel_url(combined)
                if not exec_res.ok or not new_url:
                    err = f"刷新隧道失败: {(exec_res.traceback or combined)[-400:]}"
                    self.append_log(node_id, err, level="error", stage="refresh_tunnel")
                    raise RuntimeError(err)
            else:
                if not config_path or not Path(config_path).exists():
                    raise RuntimeError("Colab session config not found; deploy the node first")

                base_cmd, env = build_colab_base_cmd(
                    colab_bin=self.colab_bin,
                    account=account,
                    config_path=config_path,
                )
                rc, out = await self.run_cli(
                    base_cmd + ["exec", "-s", session_name, "--timeout", "180", "-f", str(script_path)],
                    env,
                    node_id=node_id,
                    stage="refresh_tunnel",
                    timeout=240.0,
                )
                new_url = extract_tunnel_url(out)
                if rc != 0 or not new_url:
                    err = f"刷新隧道失败 (exit {rc}): {out[-400:]}"
                    self.append_log(node_id, err, level="error", stage="refresh_tunnel")
                    raise RuntimeError(err)
        except Exception as exc:
            fallback_status = "offline" if prev_status == "online" else prev_status
            upd_fail = self.db.update_node(
                node_id,
                status=fallback_status,
                stage="刷新隧道失败",
                error_message=str(exc)[:1000],
            )
            self.emit_node_status(upd_fail)
            raise

        now = utc_now_iso()
        updated = self.db.update_node(
            node_id,
            status="online",
            stage="在线就绪",
            public_url=new_url,
            circuit_state="closed",
            cooldown_until=None,
            consecutive_failures=0,
            error_message=None,
            last_health_at=now,
        )
        self._reset_router_circuit(node_id)
        self.append_log(node_id, f"Tunnel refreshed (non-destructive): {new_url}", stage="online")
        self.emit_node_status(updated)
        assert updated is not None
        return updated

    async def apply_safe_limits(self, node_id: str) -> Dict[str, Any]:
        """Compute strictly tighter anti-OOM VRAM limits, persist, and hot-restart ONLY the remote worker on the same VM."""
        from colab2api.vram_estimator import apply_safer_vram_limits

        node = self.db.get_node(node_id)
        if not node:
            raise KeyError(f"Node not found: {node_id}")

        extra = dict(node.extra_config or {})
        gpu_tier = (node.gpu_tier or "L4").strip().upper()
        btype = (node.backend_type or "").strip().lower()
        modality = str(extra.get("hub_modality") or "").strip().lower()
        if modality not in ("text", "image", "video"):
            if btype == "openai_http":
                modality = "text"
            elif btype == "qwen_http":
                modality = "image"
            else:
                modality = "video"

        safer = apply_safer_vram_limits(
            extra,
            gpu_tier=gpu_tier,
            modality=modality,
            runtime_id=node.recipe_id,
        )
        changes = list(safer.get("changes") or [])
        existing_limits = dict(extra.get("vram_limits") or {}) if isinstance(extra.get("vram_limits"), dict) else {}
        new_limits = {
            **existing_limits,
            **{k: v for k, v in safer.items() if k not in ("tightened", "changes")},
        }
        extra["vram_limits"] = new_limits
        if safer.get("offload_mode"):
            extra["offload_mode"] = str(safer["offload_mode"])
        if safer.get("max_model_len") is not None:
            extra["max_model_len"] = int(safer["max_model_len"])
            extra["context_length"] = int(safer["max_model_len"])
        elif safer.get("num_ctx") is not None:
            extra["context_length"] = int(safer["num_ctx"])
        if safer.get("gpu_memory_utilization") is not None:
            extra["gpu_memory_utilization"] = float(safer["gpu_memory_utilization"])
        if safer.get("dtype"):
            extra["dtype"] = str(safer["dtype"])
        if safer.get("max_width") is not None:
            extra["max_resolution"] = int(safer["max_width"])
        if safer.get("max_frames") is not None:
            extra["max_frames"] = int(safer["max_frames"])
        extra["_runtime_telemetry"] = {
            "oom_count": 0,
            "last_oom_at": None,
            "degraded_mode": False,
            "offload_mode": extra.get("offload_mode"),
            "active_limits": dict(new_limits),
            "updated_at": utc_now_iso(),
        }

        node = self.db.update_node(node_id, extra_config=extra) or node
        self.append_log(
            node_id,
            f"Computed safer VRAM limits ({', '.join(changes) if changes else 'tightened'}).",
            stage="apply_safe_limits",
        )

        restarted_remote = False
        has_live_vm = node.source == "colab" and bool(node.colab_endpoint)
        if has_live_vm:
            account = self.db.get_account(node.account_id) if node.account_id else self.db.get_default_account()
            session_name = node.colab_session_name or node.id
            config_path = node.colab_config_path
            eff_extra = self._effective_extra_config(extra)
            filename, source = get_hot_restart_script(
                node.recipe_id,
                gpu_tier=gpu_tier,
                extra_config=eff_extra,
                auth_token=eff_extra.get("auth_token"),
            )
            node_script_dir = SCRIPTS_DIR / node.id
            node_script_dir.mkdir(parents=True, exist_ok=True)
            script_path = node_script_dir / filename
            script_path.write_text(source, encoding="utf-8")

            prev_status = node.status
            upd_start = self.db.update_node(
                node_id,
                status="starting",
                stage="正在应用安全显存上限并热重启推理服务...",
                error_message=None,
            )
            self.emit_node_status(upd_start)
            self.append_log(
                node_id,
                f"Hot-restarting remote worker on SAME Colab VM ({node.colab_endpoint}) via {filename}...",
                stage="apply_safe_limits",
            )

            try:
                if account is not None and self._can_use_engine(account):
                    def _stream_out(line: str, lvl: str) -> None:
                        self.append_log(node_id, line, level=lvl, stage="apply_safe_limits")

                    exec_res = await asyncio.to_thread(
                        self.engine.exec_code,
                        node,
                        source,
                        account=account,
                        shell=False,
                        timeout=300.0,
                        on_output=_stream_out,
                        max_retries=2,
                    )
                    combined = (exec_res.stdout or "") + "\n" + (exec_res.stderr or "")
                    new_url = extract_tunnel_url(combined) or node.public_url
                    if not exec_res.ok or not new_url:
                        err = f"热重启应用安全显存上限失败: {(exec_res.traceback or combined)[-400:]}"
                        self.append_log(node_id, err, level="error", stage="apply_safe_limits")
                        raise RuntimeError(err)
                else:
                    if not config_path or not Path(config_path).exists():
                        raise RuntimeError("Colab session config not found; deploy the node first")
                    base_cmd, env = build_colab_base_cmd(
                        colab_bin=self.colab_bin,
                        account=account,
                        config_path=config_path,
                    )
                    rc, out = await self.run_cli(
                        base_cmd + ["exec", "-s", session_name, "--timeout", "300", "-f", str(script_path)],
                        env,
                        node_id=node_id,
                        stage="apply_safe_limits",
                        timeout=360.0,
                    )
                    new_url = extract_tunnel_url(out) or node.public_url
                    if rc != 0 or not new_url:
                        err = f"热重启应用安全显存上限失败 (exit {rc}): {out[-400:]}"
                        self.append_log(node_id, err, level="error", stage="apply_safe_limits")
                        raise RuntimeError(err)
            except Exception as exc:
                fallback_status = "offline" if prev_status == "online" else prev_status
                upd_fail = self.db.update_node(
                    node_id,
                    status=fallback_status,
                    stage="热重启应用安全上限失败",
                    error_message=str(exc)[:1000],
                )
                self.emit_node_status(upd_fail)
                raise

            restarted_remote = True
            now = utc_now_iso()
            refreshed = self.db.update_node(
                node_id,
                status="online",
                stage="已应用安全显存上限并热重启",
                public_url=new_url,
                circuit_state="closed",
                cooldown_until=None,
                consecutive_failures=0,
                error_message=None,
                last_health_at=now,
            )
            self._reset_router_circuit(node_id)
            self.append_log(
                node_id,
                f"Hot worker restart complete with safer limits! Public URL: {new_url}",
                stage="online",
            )
            self.emit_node_status(refreshed)
        else:
            refreshed = self.db.update_node(
                node_id,
                circuit_state="closed",
                cooldown_until=None,
                consecutive_failures=0,
                error_message=None,
            )
            self._reset_router_circuit(node_id)
            self.append_log(
                node_id,
                "Saved safer VRAM limits (no active Colab VM to hot-restart; limits active for gateway clamping & next deploy).",
                stage="apply_safe_limits",
            )
            self.emit_node_status(refreshed)

        assert refreshed is not None
        return {
            "ok": True,
            "node": refreshed,
            "vram_limits": new_limits,
            "safer_plan": safer,
            "changes": changes,
            "restarted_remote": restarted_remote,
            "public_url": refreshed.public_url,
        }

    async def delete_node(self, node_id: str) -> bool:
        """Stop active Colab runtime if needed, clean up local session state, and remove node."""
        node = self.db.get_node(node_id)
        if not node:
            return False
        if node.source == "colab" and (node.status != "stopped" or bool(node.colab_endpoint)):
            try:
                await self.stop_node(node_id, reason="node_deleted")
            except Exception:
                pass
        if node.colab_config_path:
            cfg = Path(node.colab_config_path)
            cfg.unlink(missing_ok=True)
            Path(f"{cfg}.lock").unlink(missing_ok=True)
        shutil.rmtree(SCRIPTS_DIR / node_id, ignore_errors=True)
        self.clear_node_logs(node_id)
        return self.db.delete_node(node_id)

    # ------------------------------------------------------------------
    # Remote VM Operations Delegation (Terminal, Files, Kernel, URL, SSH, Drive)
    # ------------------------------------------------------------------

    def _require_colab_node(self, node_id: str) -> Tuple[NodeRecord, Optional[AccountRecord]]:
        node = self.db.get_node(node_id)
        if not node:
            raise KeyError(f"Node not found: {node_id}")
        if node.source != "colab":
            raise ValueError("Remote VM operations are only supported on Colab-managed nodes")
        account = self.db.get_account(node.account_id) if node.account_id else self.db.get_default_account()
        return node, account

    async def exec_on_node(
        self,
        node_id: str,
        code: str,
        *,
        shell: bool = False,
        timeout: int = 120,
        env: Optional[Dict[str, str]] = None,
        max_retries: int = 2,
    ) -> NodeExecResponse:
        node, account = self._require_colab_node(node_id)
        self.append_log(
            node_id,
            f"[terminal {'bash' if shell else 'python'}] {code.strip().splitlines()[0][:120]}",
            stage="exec",
        )
        res = await asyncio.to_thread(
            self.engine.exec_code,
            node,
            code,
            account=account,
            shell=shell,
            timeout=float(timeout),
            env=env,
            max_retries=max(0, int(max_retries)),
        )
        return res

    async def list_node_files(self, node_id: str, path: str = "content") -> List[RemoteFileEntry]:
        node, account = self._require_colab_node(node_id)
        return await asyncio.to_thread(self.engine.list_files, node, path, account=account)

    async def upload_node_file(
        self, node_id: str, remote_path: str, content_bytes: bytes
    ) -> Dict[str, Any]:
        node, account = self._require_colab_node(node_id)
        return await asyncio.to_thread(
            self.engine.upload_file, node, remote_path, content_bytes, account=account
        )

    async def download_node_file(self, node_id: str, remote_path: str) -> Tuple[bytes, str, str]:
        node, account = self._require_colab_node(node_id)
        return await asyncio.to_thread(self.engine.download_file, node, remote_path, account=account)

    async def delete_node_file(self, node_id: str, remote_path: str) -> Dict[str, Any]:
        node, account = self._require_colab_node(node_id)
        return await asyncio.to_thread(self.engine.delete_file, node, remote_path, account=account)

    async def restart_node_kernel(self, node_id: str) -> Dict[str, Any]:
        node, account = self._require_colab_node(node_id)
        self.append_log(node_id, "Restarting remote Jupyter kernel (VM & weights preserved)...", stage="kernel")
        res = await asyncio.to_thread(self.engine.restart_kernel, node, account=account)
        self.append_log(node_id, f"Remote kernel restarted (kernel_id={res.get('kernel_id')}).", stage="kernel")
        return res

    async def get_node_colab_url(self, node_id: str) -> str:
        node, _ = self._require_colab_node(node_id)
        return self.engine.get_colab_url(node)

    async def get_node_ssh_info(
        self, node_id: str, *, local_port: Optional[int] = None
    ) -> SshInfoResponse:
        node, account = self._require_colab_node(node_id)
        return await asyncio.to_thread(
            self.engine.get_ssh_info, node, account=account, local_port=local_port
        )

    async def confirm_drive_consent(self, node_id: str, *, approved: bool = True) -> Dict[str, Any]:
        node = self.db.get_node(node_id)
        if not node:
            raise KeyError(f"Node not found: {node_id}")
        res = self.engine.confirm_drive_consent(node_id, approved=approved)
        self.append_log(
            node_id,
            "Google Drive consent approved by user; propagating credentials..."
            if approved
            else "Google Drive consent declined by user.",
            level="info" if approved else "warning",
            stage="drive_mount",
        )
        return res

    async def mount_node_drive(
        self, node_id: str, *, mount_path: str = "/content/drive"
    ) -> Dict[str, Any]:
        node, account = self._require_colab_node(node_id)
        return await asyncio.to_thread(
            self.engine.mount_google_drive,
            node,
            account,
            mount_path=mount_path,
            on_consent_required=lambda uri: self.append_log(
                node_id, f"DRIVE_CONSENT_REQUIRED: {uri}", level="warning", stage="drive_mount"
            ),
            on_log=lambda msg, lvl: self.append_log(node_id, msg, level=lvl, stage="drive_mount"),
        )

    # ------------------------------------------------------------------
    # Proxy JWT Auto-Refresh & Preemption Watchdog
    # ------------------------------------------------------------------

    async def refresh_proxy_tokens_once(
        self, *, now: Optional[datetime] = None, force: bool = False
    ) -> Dict[str, Any]:
        """Inspect active Colab nodes and refresh near-expiry ~1h proxy JWTs (or flag preempted VMs)."""
        refreshed_ids: List[str] = []
        preempted_ids: List[str] = []
        errors: List[str] = []

        active_statuses = {"online", "idle", "installing", "downloading", "starting"}
        for node in self.db.list_nodes():
            if node.source != "colab" or node.status not in active_statuses or not node.colab_endpoint:
                continue
            account = self.db.get_account(node.account_id) if node.account_id else self.db.get_default_account()
            if not self._can_use_engine(account):
                continue
            try:
                sess_before = self.engine.load_session_state(node)
                if not force and not self.engine.needs_proxy_refresh(node, sess_before, now=now):
                    continue
                sess_after = await asyncio.to_thread(
                    self.engine.refresh_node_proxy_token,
                    node,
                    account,
                    force=force,
                    now=now,
                )
                if sess_after is None:
                    preempted_ids.append(node.id)
                    self.append_log(
                        node.id,
                        f"Preemption detected: Colab endpoint {node.colab_endpoint} disappeared; marked offline.",
                        level="warning",
                        stage="watchdog",
                    )
                else:
                    refreshed_ids.append(node.id)
                    self.append_log(
                        node.id,
                        f"Refreshed Colab proxy JWT (expires {_dt_to_iso(getattr(sess_after, 'token_expires_at', None))}).",
                        level="info",
                        stage="watchdog",
                    )
            except Exception as exc:
                errors.append(f"{node.id}: {exc}")
                logger.debug("Proxy JWT refresh check failed for %s: %s", node.id, exc)

        return {
            "refreshed": refreshed_ids,
            "preempted": preempted_ids,
            "errors": errors,
        }

    async def proxy_token_refresh_loop(self, interval_sec: float = 300.0) -> None:
        """Background coroutine periodically refreshing ~1h Colab proxy JWTs & detecting preemptions."""
        while True:
            try:
                await self.refresh_proxy_tokens_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("proxy_token_refresh_loop iteration error: %s", exc)
            await asyncio.sleep(interval_sec)

    async def sync_all_accounts_once(self) -> List[str]:
        """Reconcile CU balance, active cloud assignments, and orphan sessions for all accounts."""
        synced: List[str] = []
        for acc in self.db.list_accounts():
            if not self._can_use_engine(acc):
                continue
            try:
                await self.sync_account(acc.id)
                synced.append(acc.id)
            except Exception as exc:
                logger.debug("Background sync_account failed for %s: %s", acc.id, exc)
        return synced

    async def account_sync_loop(self, interval_sec: float = 60.0) -> None:
        """Background coroutine reconciling Google Colab cloud assignments & CU telemetry."""
        while True:
            try:
                await self.sync_all_accounts_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("account_sync_loop iteration error: %s", exc)
            await asyncio.sleep(interval_sec)

    # ------------------------------------------------------------------
    # Auto-Idle Watchdog (prevents accidental CU drain!)
    # ------------------------------------------------------------------

    async def check_idle_nodes_once(self, now: Optional[datetime] = None) -> List[str]:
        """Inspect online/idle Colab nodes with live endpoints and stop any exceeding `auto_idle_minutes`."""
        current = now or datetime.now(timezone.utc)
        stopped_ids: List[str] = []

        candidates = list(self.db.list_nodes(status="online")) + [
            n for n in self.db.list_nodes(status="idle") if n.colab_endpoint
        ]
        for node in candidates:
            if node.source != "colab":
                continue
            if node.auto_idle_minutes <= 0:
                continue
            if node.queue_running > 0 or node.queue_pending > 0:
                continue

            ref_dt = (
                parse_iso_dt(node.last_used_at)
                or parse_iso_dt(node.started_at)
                or parse_iso_dt(node.updated_at)
            )
            if ref_dt is None:
                continue

            idle_sec = (current - ref_dt).total_seconds()
            if idle_sec >= node.auto_idle_minutes * 60:
                self.append_log(
                    node.id,
                    f"Auto-idle watchdog: node idle for {idle_sec / 60:.1f}m "
                    f"(limit {node.auto_idle_minutes}m) -> stopping VM to protect CU balance",
                    level="warning",
                    stage="watchdog",
                )
                try:
                    await self.stop_node(node.id, reason="auto_idle_timeout")
                    stopped_ids.append(node.id)
                except Exception as exc:
                    self.append_log(
                        node.id,
                        f"Auto-idle stop failed: {exc}",
                        level="error",
                        stage="watchdog",
                    )

        return stopped_ids

    async def idle_watchdog_loop(self, interval_sec: float = 60.0) -> None:
        """Background coroutine periodically running `check_idle_nodes_once`."""
        while True:
            try:
                await self.check_idle_nodes_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(interval_sec)


_manager_instance: Optional[ColabManager] = None


def get_colab_manager() -> ColabManager:
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = ColabManager()
    return _manager_instance


def set_colab_manager(instance: ColabManager) -> ColabManager:
    global _manager_instance
    _manager_instance = instance
    return instance
