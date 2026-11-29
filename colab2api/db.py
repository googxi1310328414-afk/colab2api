"""SQLite persistence layer (Schema v2), additive migrations, and startup auto-seeding."""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import threading
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from colab2api import DEFAULT_DB_PATH, OUTPUTS_DIR, SESSIONS_DIR
from colab2api.oauth_vault import compute_token_status
from colab2api.schemas import (
    AccountCreate,
    AccountRecord,
    AccountUpdate,
    ApiKeyCreate,
    ApiKeyRecord,
    ApiKeyUpdate,
    CustomRecipeCreate,
    CustomRecipeRecord,
    CustomRecipeUpdate,
    GatewaySettings,
    GroupCreate,
    GroupRecord,
    GroupUpdate,
    HourlyMetricRecord,
    HubBookmarkCreate,
    HubBookmarkRecord,
    JobRecord,
    ModelMappingCreate,
    ModelMappingRecord,
    ModelMappingUpdate,
    NodeRecord,
    OrphanSession,
    RequestLogCreate,
    RequestLogRecord,
    SettingsUpdate,
    TaskCreate,
    TaskRecord,
    WebhookCreate,
    WebhookRecord,
    WebhookUpdate,
)

SCHEMA_VERSION = 2


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_hour_bucket(dt: Optional[datetime] = None) -> str:
    target = dt or datetime.now(timezone.utc)
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    else:
        target = target.astimezone(timezone.utc)
    return target.strftime("%Y-%m-%dT%H:00:00Z")


def parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    s = value.strip()
    try:
        if s.endswith("Z"):
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    return None


def _safe_json_loads(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _row_get(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (IndexError, KeyError):
        return default


def _detect_system_proxy() -> Optional[str]:
    env_override = os.environ.get("COLAB2API_PROXY_URL", "").strip()
    if env_override:
        return env_override
    try:
        proxies = urllib.request.getproxies()
        return proxies.get("https") or proxies.get("http") or proxies.get("all")
    except Exception:
        return None


def _probe_colab_cli_sync(timeout: float = 10.0) -> Dict[str, Any]:
    """Read-only probe of `colab whoami` and `colab usage` for first-run seeding."""
    info: Dict[str, Any] = {
        "email": "",
        "auth_provider": "oauth2",
        "balance_cu": None,
        "usage_rate_cu_hr": 0.0,
        "active_assignments": 0,
        "status": "offline",
        "error": None,
    }
    colab_bin = shutil.which("colab")
    if not colab_bin:
        info["error"] = "colab CLI not found in PATH"
        return info

    try:
        r_who = subprocess.run(
            [colab_bin, "whoami"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out_who = (r_who.stdout or "") + "\n" + (r_who.stderr or "")
        m_email = re.search(r"Email:\s*([^\s]+)", out_who)
        m_prov = re.search(r"Auth provider:\s*([^\s]+)", out_who)
        if m_email:
            info["email"] = m_email.group(1).strip()
        if m_prov:
            info["auth_provider"] = m_prov.group(1).strip().lower()
    except Exception as exc:
        info["error"] = f"whoami failed: {exc}"

    try:
        r_use = subprocess.run(
            [colab_bin, "usage"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out_use = (r_use.stdout or "") + "\n" + (r_use.stderr or "")
        m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", out_use)
        m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", out_use)
        m_act = re.search(r"Active assignments:\s*(\d+)", out_use)
        if m_bal:
            info["balance_cu"] = float(m_bal.group(1))
            info["status"] = "active"
        if m_rate:
            info["usage_rate_cu_hr"] = float(m_rate.group(1))
        if m_act:
            info["active_assignments"] = int(m_act.group(1))
        if info["email"] and info["status"] != "active":
            info["status"] = "active"
    except Exception as exc:
        if not info["error"]:
            info["error"] = f"usage failed: {exc}"

    return info


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS accounts (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL DEFAULT '',
    auth_provider TEXT NOT NULL DEFAULT 'oauth2',
    oauth_config_path TEXT,
    adc_credentials_path TEXT,
    token_vault_path TEXT,
    token_expires_at TEXT,
    token_scopes_json TEXT NOT NULL DEFAULT '[]',
    proxy_url TEXT,
    cu_alert_threshold REAL NOT NULL DEFAULT 20.0,
    group_id TEXT NOT NULL DEFAULT 'default',
    weight INTEGER NOT NULL DEFAULT 100,
    cooldown_until TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    balance_cu REAL,
    usage_rate_cu_hr REAL NOT NULL DEFAULT 0.0,
    active_assignments INTEGER NOT NULL DEFAULT 0,
    orphan_sessions_json TEXT NOT NULL DEFAULT '[]',
    is_default INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    last_error TEXT,
    last_synced_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'colab',
    account_id TEXT,
    recipe_id TEXT NOT NULL DEFAULT 'minimax-h3',
    backend_type TEXT NOT NULL DEFAULT 'comfyui',
    gpu_tier TEXT NOT NULL DEFAULT 'G4',
    high_mem INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'stopped',
    stage TEXT NOT NULL DEFAULT '',
    public_url TEXT,
    colab_session_name TEXT,
    colab_config_path TEXT,
    colab_endpoint TEXT,
    models_json TEXT NOT NULL DEFAULT '[]',
    priority INTEGER NOT NULL DEFAULT 10,
    weight INTEGER NOT NULL DEFAULT 100,
    max_concurrency INTEGER NOT NULL DEFAULT 1,
    group_id TEXT NOT NULL DEFAULT 'default',
    tags_json TEXT NOT NULL DEFAULT '[]',
    tunnel_mode TEXT NOT NULL DEFAULT 'cloudflared_quick',
    proxy_url TEXT,
    proxy_token_expires_at TEXT,
    drive_cache_enabled INTEGER NOT NULL DEFAULT 0,
    circuit_state TEXT NOT NULL DEFAULT 'closed',
    cooldown_until TEXT,
    wake_on_demand INTEGER NOT NULL DEFAULT 0,
    pending_drive_auth_url TEXT,
    auto_idle_minutes INTEGER NOT NULL DEFAULT 30,
    queue_running INTEGER NOT NULL DEFAULT 0,
    queue_pending INTEGER NOT NULL DEFAULT 0,
    gpu_name TEXT,
    vram_total_gb REAL NOT NULL DEFAULT 0.0,
    vram_used_gb REAL NOT NULL DEFAULT 0.0,
    ram_total_gb REAL NOT NULL DEFAULT 0.0,
    ram_used_gb REAL NOT NULL DEFAULT 0.0,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    extra_config_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT,
    last_used_at TEXT,
    last_health_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key TEXT NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    allowed_models_json TEXT NOT NULL DEFAULT '[]',
    quota_limit INTEGER,
    quota_used INTEGER NOT NULL DEFAULT 0,
    total_requests INTEGER NOT NULL DEFAULT 0,
    rpm_limit INTEGER NOT NULL DEFAULT 0,
    max_concurrency INTEGER NOT NULL DEFAULT 0,
    expires_at TEXT,
    allow_ips_json TEXT NOT NULL DEFAULT '[]',
    group_id TEXT NOT NULL DEFAULT 'default',
    notes TEXT NOT NULL DEFAULT '',
    last_used_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL DEFAULT 'video',
    model TEXT NOT NULL DEFAULT 'minimax-h3',
    node_id TEXT,
    api_key_id TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 't2v',
    precision TEXT NOT NULL DEFAULT 'bf16',
    speed TEXT NOT NULL DEFAULT 'turbo_8',
    width INTEGER NOT NULL DEFAULT 1344,
    height INTEGER NOT NULL DEFAULT 768,
    duration REAL,
    frames INTEGER,
    step INTEGER NOT NULL DEFAULT 0,
    total_steps INTEGER NOT NULL DEFAULT 8,
    progress_pct INTEGER NOT NULL DEFAULT 0,
    sec_per_step REAL,
    eta_sec REAL,
    elapsed_sec REAL NOT NULL DEFAULT 0.0,
    seed INTEGER,
    prompt_id TEXT,
    filename TEXT,
    output_url TEXT,
    video_url TEXT,
    image_urls_json TEXT NOT NULL DEFAULT '[]',
    file_size_mb REAL,
    error TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS request_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    api_key_id TEXT,
    api_key_name TEXT,
    node_id TEXT,
    node_name TEXT,
    endpoint TEXT NOT NULL,
    method TEXT NOT NULL DEFAULT 'POST',
    model TEXT,
    status_code INTEGER NOT NULL DEFAULT 200,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    error_detail TEXT,
    client_ip TEXT,
    request_meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS groups (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    routing_strategy TEXT NOT NULL DEFAULT 'least-busy',
    max_concurrency INTEGER NOT NULL DEFAULT 0,
    priority INTEGER NOT NULL DEFAULT 10,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_mappings (
    id TEXT PRIMARY KEY,
    alias TEXT NOT NULL,
    target_model TEXT NOT NULL,
    node_id TEXT,
    match_type TEXT NOT NULL DEFAULT 'exact',
    priority INTEGER NOT NULL DEFAULT 10,
    enabled INTEGER NOT NULL DEFAULT 1,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    batch_id TEXT,
    job_id TEXT,
    task_type TEXT NOT NULL,
    model TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued',
    priority INTEGER NOT NULL DEFAULT 10,
    retries INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 2,
    api_key_id TEXT,
    node_id TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS webhooks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT 'generic',
    url TEXT NOT NULL,
    secret TEXT,
    events_json TEXT NOT NULL DEFAULT '[]',
    enabled INTEGER NOT NULL DEFAULT 1,
    last_status INTEGER,
    last_error TEXT,
    last_triggered_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics_hourly (
    bucket TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '__all__',
    node_id TEXT NOT NULL DEFAULT '__all__',
    total_requests INTEGER NOT NULL DEFAULT 0,
    success_requests INTEGER NOT NULL DEFAULT 0,
    error_requests INTEGER NOT NULL DEFAULT 0,
    total_latency_ms REAL NOT NULL DEFAULT 0.0,
    cu_burned_est REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (bucket, model, node_id)
);

CREATE TABLE IF NOT EXISTS custom_recipes (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    short_description TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    backend_type TEXT NOT NULL DEFAULT 'comfyui',
    category TEXT NOT NULL DEFAULT 'general',
    recommended_gpu TEXT NOT NULL DEFAULT 'L4',
    supported_gpus_json TEXT NOT NULL DEFAULT '[]',
    min_vram_gb INTEGER NOT NULL DEFAULT 16,
    disk_required_gb INTEGER NOT NULL DEFAULT 20,
    estimated_deploy_minutes INTEGER NOT NULL DEFAULT 5,
    estimated_cu_per_hr REAL NOT NULL DEFAULT 4.8,
    default_port INTEGER NOT NULL DEFAULT 8188,
    models_json TEXT NOT NULL DEFAULT '[]',
    capabilities_json TEXT NOT NULL DEFAULT '[]',
    default_config_json TEXT NOT NULL DEFAULT '{}',
    setup_script TEXT,
    download_script TEXT,
    start_script TEXT,
    workflow_json TEXT,
    workflow_bindings_json TEXT NOT NULL DEFAULT '{}',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hub_bookmarks (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT 'huggingface',
    repo_id TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    modality TEXT NOT NULL DEFAULT 'text',
    runtime_id TEXT,
    variant_id TEXT,
    preferred_gpu TEXT,
    precision TEXT NOT NULL DEFAULT 'auto',
    offload_mode TEXT NOT NULL DEFAULT 'auto',
    base_model_repo TEXT,
    lora_scale REAL NOT NULL DEFAULT 0.85,
    config_json TEXT NOT NULL DEFAULT '{}',
    is_starred INTEGER NOT NULL DEFAULT 0,
    deploy_count INTEGER NOT NULL DEFAULT 0,
    last_deployed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(source, repo_id)
);

CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_type ON jobs(job_type);
CREATE INDEX IF NOT EXISTS idx_logs_created ON request_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_logs_model ON request_logs(model);
CREATE INDEX IF NOT EXISTS idx_api_keys_key ON api_keys(key);
CREATE INDEX IF NOT EXISTS idx_model_mappings_alias ON model_mappings(alias);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_tasks_batch ON tasks(batch_id);
CREATE INDEX IF NOT EXISTS idx_metrics_hourly_bucket ON metrics_hourly(bucket);
CREATE INDEX IF NOT EXISTS idx_hub_bookmarks_starred ON hub_bookmarks(is_starred DESC, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_hub_bookmarks_deployed ON hub_bookmarks(last_deployed_at DESC);
"""

# Strictly additive v2 column migrations guarded via PRAGMA table_info(...)
ADDITIVE_COLUMN_MIGRATIONS: Dict[str, List[Tuple[str, str]]] = {
    "accounts": [
        ("token_vault_path", "TEXT"),
        ("token_expires_at", "TEXT"),
        ("token_scopes_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("proxy_url", "TEXT"),
        ("cu_alert_threshold", "REAL NOT NULL DEFAULT 20.0"),
        ("group_id", "TEXT NOT NULL DEFAULT 'default'"),
        ("weight", "INTEGER NOT NULL DEFAULT 100"),
        ("cooldown_until", "TEXT"),
    ],
    "nodes": [
        ("weight", "INTEGER NOT NULL DEFAULT 100"),
        ("max_concurrency", "INTEGER NOT NULL DEFAULT 1"),
        ("group_id", "TEXT NOT NULL DEFAULT 'default'"),
        ("tags_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("tunnel_mode", "TEXT NOT NULL DEFAULT 'cloudflared_quick'"),
        ("proxy_url", "TEXT"),
        ("proxy_token_expires_at", "TEXT"),
        ("drive_cache_enabled", "INTEGER NOT NULL DEFAULT 0"),
        ("circuit_state", "TEXT NOT NULL DEFAULT 'closed'"),
        ("cooldown_until", "TEXT"),
        ("wake_on_demand", "INTEGER NOT NULL DEFAULT 0"),
        ("pending_drive_auth_url", "TEXT"),
    ],
    "api_keys": [
        ("rpm_limit", "INTEGER NOT NULL DEFAULT 0"),
        ("max_concurrency", "INTEGER NOT NULL DEFAULT 0"),
        ("expires_at", "TEXT"),
        ("allow_ips_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("group_id", "TEXT NOT NULL DEFAULT 'default'"),
    ],
}

STARTER_MODEL_MAPPINGS: List[Dict[str, Any]] = [
    {
        "id": "map-dall-e-3",
        "alias": "dall-e-3",
        "target_model": "qwen-image-2.1-turbo",
        "match_type": "exact",
        "priority": 10,
        "enabled": True,
        "notes": "Starter OpenAI DALL-E 3 compatible alias",
    },
    {
        "id": "map-sora-2",
        "alias": "sora-2",
        "target_model": "minimax-h3",
        "match_type": "exact",
        "priority": 10,
        "enabled": True,
        "notes": "Starter OpenAI Sora 2 compatible alias",
    },
]


class Database:
    """Thread-safe SQLite data access layer for Colab2API (Schema v2)."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables and run strictly additive Schema v2 column migrations."""
        now = utc_now_iso()
        with self._lock:
            with self._connect() as conn:
                conn.executescript(SCHEMA_SQL)
                self._apply_additive_column_migrations(conn)
                # Ensure default group always exists for referential defaults
                conn.execute(
                    """
                    INSERT OR IGNORE INTO groups (
                        id, name, description, routing_strategy, max_concurrency, priority, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "default",
                        "default",
                        "Default GPU pool routing group",
                        "least-busy",
                        0,
                        10,
                        now,
                        now,
                    ),
                )
                for ver in (1, SCHEMA_VERSION):
                    conn.execute(
                        "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (ver, now),
                    )

    @staticmethod
    def _apply_additive_column_migrations(conn: sqlite3.Connection) -> None:
        for table, columns in ADDITIVE_COLUMN_MIGRATIONS.items():
            existing = {
                row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_def in columns:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    def get_schema_version(self) -> int:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
                return int(row["v"] or 0) if row else 0

    def list_schema_migrations(self) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT version, applied_at FROM schema_migrations ORDER BY version ASC"
                ).fetchall()
                return [{"version": int(r["version"]), "applied_at": r["applied_at"]} for r in rows]

    # ------------------------------------------------------------------
    # Startup Auto-Seeding
    # ------------------------------------------------------------------

    def seed_defaults(
        self,
        *,
        detect_cli: bool = True,
        outputs_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Idempotently seed settings, default group, starter mappings, account, key, and outputs."""
        summary: Dict[str, Any] = {
            "account_seeded": False,
            "api_key_seeded": False,
            "imported_videos": 0,
            "group_seeded": False,
            "mappings_seeded": 0,
        }
        now = utc_now_iso()

        # 1. Settings defaults
        with self._lock:
            with self._connect() as conn:
                existing_keys = {
                    row["key"] for row in conn.execute("SELECT key FROM settings").fetchall()
                }
                defaults = GatewaySettings(proxy_url=_detect_system_proxy()).model_dump()
                for k, v in defaults.items():
                    if k not in existing_keys:
                        conn.execute(
                            "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                            (k, json.dumps(v), now),
                        )

        # 2. Ensure default group exists
        if self.get_group("default") is None:
            self.create_group(
                GroupCreate(
                    name="default",
                    description="Default GPU pool routing group",
                    routing_strategy="least-busy",
                    max_concurrency=0,
                    priority=10,
                ),
                group_id="default",
            )
            summary["group_seeded"] = True

        # 3. Seed starter model mappings (only when table is empty so deletions stick)
        if not self.list_model_mappings():
            seeded_count = 0
            for item in STARTER_MODEL_MAPPINGS:
                self.create_model_mapping(
                    ModelMappingCreate(
                        alias=item["alias"],
                        target_model=item["target_model"],
                        match_type=item["match_type"],
                        priority=item["priority"],
                        enabled=item["enabled"],
                        notes=item["notes"],
                    ),
                    mapping_id=item["id"],
                )
                seeded_count += 1
            summary["mappings_seeded"] = seeded_count

        # 4. Default Colab account
        if not self.list_accounts():
            cli_info = _probe_colab_cli_sync() if detect_cli else {
                "email": "local-colab-cli",
                "auth_provider": "oauth2",
                "balance_cu": None,
                "usage_rate_cu_hr": 0.0,
                "active_assignments": 0,
                "status": "unconfigured",
                "error": None,
            }
            email = cli_info.get("email") or "local-colab-cli"
            acc_name = f"Default Colab ({email})" if email != "local-colab-cli" else "Default Colab CLI"
            self.create_account(
                AccountCreate(
                    name=acc_name,
                    email=email,
                    auth_provider=cli_info.get("auth_provider") or "oauth2",
                    is_default=True,
                    notes="Auto-detected from local google-colab-cli",
                ),
                account_id="acc-default",
                status=cli_info.get("status") or "offline",
                balance_cu=cli_info.get("balance_cu"),
                usage_rate_cu_hr=float(cli_info.get("usage_rate_cu_hr") or 0.0),
                active_assignments=int(cli_info.get("active_assignments") or 0),
                last_error=cli_info.get("error"),
                last_synced_at=now if detect_cli else None,
            )
            summary["account_seeded"] = True

        # 5. Default Admin API Key
        if not self.list_api_keys():
            self.create_api_key(
                ApiKeyCreate(
                    name="Default Admin Key",
                    allowed_models=[],
                    quota_limit=None,
                    enabled=True,
                    notes="Auto-generated default gateway API key",
                ),
                key_id="key-default",
                raw_key=f"sk-colab2api-default-{secrets.token_hex(12)}",
            )
            summary["api_key_seeded"] = True

        # 6. Import existing local videos from outputs/history.json
        target_outputs = Path(outputs_dir) if outputs_dir else OUTPUTS_DIR
        summary["imported_videos"] = self.import_existing_outputs(target_outputs)
        return summary

    def import_existing_outputs(self, outputs_dir: Optional[Path] = None) -> int:
        """Import existing MiniMax-H3 videos from outputs/history.json into jobs table."""
        out_dir = Path(outputs_dir) if outputs_dir else OUTPUTS_DIR
        history_path = out_dir / "history.json"
        if not history_path.exists():
            return 0
        try:
            items = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception:
            return 0
        if not isinstance(items, list):
            return 0

        imported = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            job_id = str(item.get("job_id") or "").strip()
            filename = str(item.get("filename") or "").strip()
            if not job_id or not filename:
                continue
            if self.get_job(job_id) is not None:
                continue

            precision = str(item.get("precision") or "bf16")
            steps = int(item.get("steps") or 8)
            created_raw = str(item.get("created_at") or utc_now_iso())
            parsed_dt = parse_iso_dt(created_raw)
            created_iso = (
                parsed_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if parsed_dt else utc_now_iso()
            )
            media_url = f"/media/{filename}"
            file_size_mb = item.get("file_size_mb")
            fpath = out_dir / filename
            if file_size_mb is None and fpath.exists():
                file_size_mb = round(fpath.stat().st_size / (1024 * 1024), 2)

            self.create_job(
                {
                    "id": job_id,
                    "job_type": "video",
                    "model": "minimax-h3-bf16" if precision == "bf16" else "minimax-h3-int8",
                    "node_id": None,
                    "status": "completed",
                    "stage": "成片已就绪",
                    "prompt": str(item.get("prompt") or ""),
                    "mode": str(item.get("mode") or "t2v"),
                    "precision": precision,
                    "speed": str(item.get("speed") or "turbo_8"),
                    "width": int(item.get("width") or 1344),
                    "height": int(item.get("height") or 768),
                    "duration": float(item["duration"]) if item.get("duration") is not None else None,
                    "frames": int(item["frames"]) if item.get("frames") is not None else None,
                    "step": steps,
                    "total_steps": steps,
                    "progress_pct": 100,
                    "elapsed_sec": float(item.get("elapsed_sec") or 0.0),
                    "seed": int(item["seed"]) if item.get("seed") is not None else None,
                    "filename": filename,
                    "output_url": media_url,
                    "video_url": media_url,
                    "file_size_mb": float(file_size_mb) if file_size_mb is not None else None,
                    "meta": {"imported_from": "outputs/history.json"},
                    "created_at": created_iso,
                    "updated_at": created_iso,
                    "completed_at": created_iso,
                }
            )
            imported += 1
        return imported

    # ------------------------------------------------------------------
    # Accounts CRUD
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_account(row: sqlite3.Row) -> AccountRecord:
        orphans_raw = _safe_json_loads(row["orphan_sessions_json"], [])
        orphans = [OrphanSession.model_validate(o) for o in orphans_raw if isinstance(o, dict)]
        token_vault_path = _row_get(row, "token_vault_path")
        token_expires_at = _row_get(row, "token_expires_at")
        token_scopes = _safe_json_loads(_row_get(row, "token_scopes_json"), [])
        auth_provider = row["auth_provider"]
        adc_credentials_path = row["adc_credentials_path"]
        last_error = row["last_error"]

        token_status = compute_token_status(
            auth_provider=auth_provider,
            token_vault_path=token_vault_path,
            token_expires_at=token_expires_at,
            adc_credentials_path=adc_credentials_path,
            last_error=last_error,
        )

        return AccountRecord(
            id=row["id"],
            name=row["name"],
            email=row["email"],
            auth_provider=auth_provider,
            oauth_config_path=row["oauth_config_path"],
            adc_credentials_path=adc_credentials_path,
            token_vault_path=token_vault_path,
            token_expires_at=token_expires_at,
            token_scopes=token_scopes if isinstance(token_scopes, list) else [],
            token_status=token_status,
            proxy_url=_row_get(row, "proxy_url"),
            cu_alert_threshold=float(_row_get(row, "cu_alert_threshold", 20.0) or 20.0),
            group_id=str(_row_get(row, "group_id", "default") or "default"),
            weight=int(_row_get(row, "weight", 100) or 100),
            cooldown_until=_row_get(row, "cooldown_until"),
            status=row["status"],
            balance_cu=row["balance_cu"],
            usage_rate_cu_hr=float(row["usage_rate_cu_hr"] or 0.0),
            active_assignments=int(row["active_assignments"] or 0),
            orphan_sessions=orphans,
            is_default=bool(row["is_default"]),
            notes=row["notes"] or "",
            last_error=last_error,
            last_synced_at=row["last_synced_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_accounts(self, *, group_id: Optional[str] = None) -> List[AccountRecord]:
        with self._lock:
            with self._connect() as conn:
                if group_id:
                    rows = conn.execute(
                        "SELECT * FROM accounts WHERE group_id = ? ORDER BY is_default DESC, created_at ASC",
                        (group_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM accounts ORDER BY is_default DESC, created_at ASC"
                    ).fetchall()
                return [self._row_to_account(r) for r in rows]

    def get_account(self, account_id: str) -> Optional[AccountRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM accounts WHERE id = ?", (account_id,)).fetchone()
                return self._row_to_account(row) if row else None

    def get_account_by_email(self, email: str) -> Optional[AccountRecord]:
        clean = (email or "").strip().lower()
        if not clean:
            return None
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM accounts WHERE LOWER(email) = ? LIMIT 1", (clean,)
                ).fetchone()
                return self._row_to_account(row) if row else None

    def get_default_account(self) -> Optional[AccountRecord]:
        accounts = self.list_accounts()
        if not accounts:
            return None
        for acc in accounts:
            if acc.is_default:
                return acc
        return accounts[0]

    def create_account(
        self,
        data: Union[AccountCreate, Dict[str, Any]],
        *,
        account_id: Optional[str] = None,
        status: str = "active",
        balance_cu: Optional[float] = None,
        usage_rate_cu_hr: float = 0.0,
        active_assignments: int = 0,
        last_error: Optional[str] = None,
        last_synced_at: Optional[str] = None,
        token_vault_path: Optional[str] = None,
        token_expires_at: Optional[str] = None,
        token_scopes: Optional[List[str]] = None,
        proxy_url: Optional[str] = None,
        cu_alert_threshold: Optional[float] = None,
        group_id: Optional[str] = None,
        weight: Optional[int] = None,
        cooldown_until: Optional[str] = None,
    ) -> AccountRecord:
        payload = data.model_dump() if isinstance(data, AccountCreate) else dict(data)
        now = utc_now_iso()
        aid = account_id or f"acc-{uuid.uuid4().hex[:8]}"
        is_default = bool(payload.get("is_default", False))

        eff_vault_path = token_vault_path if token_vault_path is not None else payload.get("token_vault_path")
        eff_expires_at = token_expires_at if token_expires_at is not None else payload.get("token_expires_at")
        eff_scopes = token_scopes if token_scopes is not None else (payload.get("token_scopes") or [])
        eff_proxy = proxy_url if proxy_url is not None else payload.get("proxy_url")
        if isinstance(eff_proxy, str):
            eff_proxy = eff_proxy.strip() or None
        eff_alert = (
            float(cu_alert_threshold)
            if cu_alert_threshold is not None
            else float(payload.get("cu_alert_threshold", 20.0))
        )
        eff_group = str(group_id or payload.get("group_id") or "default")
        eff_weight = int(weight if weight is not None else payload.get("weight", 100))
        eff_cooldown = cooldown_until if cooldown_until is not None else payload.get("cooldown_until")

        with self._lock:
            with self._connect() as conn:
                if is_default:
                    conn.execute("UPDATE accounts SET is_default = 0")
                conn.execute(
                    """
                    INSERT INTO accounts (
                        id, name, email, auth_provider, oauth_config_path, adc_credentials_path,
                        token_vault_path, token_expires_at, token_scopes_json, proxy_url,
                        cu_alert_threshold, group_id, weight, cooldown_until,
                        status, balance_cu, usage_rate_cu_hr, active_assignments, orphan_sessions_json,
                        is_default, notes, last_error, last_synced_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        aid,
                        payload["name"],
                        payload.get("email") or "",
                        payload.get("auth_provider") or "oauth2",
                        payload.get("oauth_config_path"),
                        payload.get("adc_credentials_path"),
                        eff_vault_path,
                        eff_expires_at,
                        json.dumps(eff_scopes, ensure_ascii=False),
                        eff_proxy,
                        eff_alert,
                        eff_group,
                        eff_weight,
                        eff_cooldown,
                        status,
                        balance_cu,
                        usage_rate_cu_hr,
                        active_assignments,
                        "[]",
                        1 if is_default else 0,
                        payload.get("notes") or "",
                        last_error,
                        last_synced_at,
                        now,
                        now,
                    ),
                )
        acc = self.get_account(aid)
        assert acc is not None
        return acc

    def update_account(
        self,
        account_id: str,
        data: Optional[Union[AccountUpdate, Dict[str, Any]]] = None,
        **fields: Any,
    ) -> Optional[AccountRecord]:
        merged: Dict[str, Any] = {}
        if data is not None:
            merged.update(
                data.model_dump(exclude_unset=True) if isinstance(data, AccountUpdate) else dict(data)
            )
        merged.update(fields)
        if not merged:
            return self.get_account(account_id)

        allowed = {
            "name",
            "email",
            "auth_provider",
            "oauth_config_path",
            "adc_credentials_path",
            "token_vault_path",
            "token_expires_at",
            "token_scopes",
            "proxy_url",
            "cu_alert_threshold",
            "group_id",
            "weight",
            "cooldown_until",
            "status",
            "balance_cu",
            "usage_rate_cu_hr",
            "active_assignments",
            "orphan_sessions",
            "is_default",
            "notes",
            "last_error",
            "last_synced_at",
        }
        cols: List[str] = []
        vals: List[Any] = []
        reset_default = False
        for k, v in merged.items():
            if k not in allowed:
                continue
            if k == "orphan_sessions":
                serialized = [
                    o.model_dump() if isinstance(o, OrphanSession) else o for o in (v or [])
                ]
                cols.append("orphan_sessions_json = ?")
                vals.append(json.dumps(serialized, ensure_ascii=False))
            elif k == "token_scopes":
                cols.append("token_scopes_json = ?")
                vals.append(json.dumps(list(v or []), ensure_ascii=False))
            elif k == "proxy_url":
                cols.append("proxy_url = ?")
                vals.append(v.strip() if isinstance(v, str) and v.strip() else None)
            elif k == "is_default":
                if v:
                    reset_default = True
                cols.append("is_default = ?")
                vals.append(1 if v else 0)
            else:
                cols.append(f"{k} = ?")
                vals.append(v)

        if not cols:
            return self.get_account(account_id)

        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(account_id)

        with self._lock:
            with self._connect() as conn:
                if reset_default:
                    conn.execute("UPDATE accounts SET is_default = 0")
                cur = conn.execute(
                    f"UPDATE accounts SET {', '.join(cols)} WHERE id = ?",
                    vals,
                )
                if cur.rowcount == 0:
                    return None
        return self.get_account(account_id)

    def delete_account(self, account_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM accounts WHERE id = ?", (account_id,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Nodes CRUD
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> NodeRecord:
        tags = _safe_json_loads(_row_get(row, "tags_json"), [])
        return NodeRecord(
            id=row["id"],
            name=row["name"],
            source=row["source"],
            account_id=row["account_id"],
            recipe_id=row["recipe_id"],
            backend_type=row["backend_type"],
            gpu_tier=row["gpu_tier"],
            high_mem=bool(row["high_mem"]),
            status=row["status"],
            stage=row["stage"] or "",
            public_url=row["public_url"],
            colab_session_name=row["colab_session_name"],
            colab_config_path=row["colab_config_path"],
            colab_endpoint=row["colab_endpoint"],
            models=_safe_json_loads(row["models_json"], []),
            priority=int(row["priority"]) if row["priority"] is not None else 10,
            weight=int(_row_get(row, "weight", 100)) if _row_get(row, "weight", 100) is not None else 100,
            max_concurrency=int(_row_get(row, "max_concurrency", 1) or 1),
            group_id=str(_row_get(row, "group_id", "default") or "default"),
            tags=tags if isinstance(tags, list) else [],
            tunnel_mode=str(_row_get(row, "tunnel_mode", "cloudflared_quick") or "cloudflared_quick"),
            proxy_url=_row_get(row, "proxy_url"),
            proxy_token_expires_at=_row_get(row, "proxy_token_expires_at"),
            drive_cache_enabled=bool(_row_get(row, "drive_cache_enabled", 0)),
            circuit_state=str(_row_get(row, "circuit_state", "closed") or "closed"),
            cooldown_until=_row_get(row, "cooldown_until"),
            wake_on_demand=bool(_row_get(row, "wake_on_demand", 0)),
            pending_drive_auth_url=_row_get(row, "pending_drive_auth_url"),
            auto_idle_minutes=int(row["auto_idle_minutes"] or 0),
            queue_running=int(row["queue_running"] or 0),
            queue_pending=int(row["queue_pending"] or 0),
            gpu_name=row["gpu_name"],
            vram_total_gb=float(row["vram_total_gb"] or 0.0),
            vram_used_gb=float(row["vram_used_gb"] or 0.0),
            ram_total_gb=float(row["ram_total_gb"] or 0.0),
            ram_used_gb=float(row["ram_used_gb"] or 0.0),
            consecutive_failures=int(row["consecutive_failures"] or 0),
            error_message=row["error_message"],
            extra_config=_safe_json_loads(row["extra_config_json"], {}),
            started_at=row["started_at"],
            last_used_at=row["last_used_at"],
            last_health_at=row["last_health_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_nodes(
        self,
        *,
        status: Optional[str] = None,
        recipe_id: Optional[str] = None,
        account_id: Optional[str] = None,
        group_id: Optional[str] = None,
    ) -> List[NodeRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if recipe_id:
            clauses.append("recipe_id = ?")
            params.append(recipe_id)
        if account_id:
            clauses.append("account_id = ?")
            params.append(account_id)
        if group_id:
            clauses.append("group_id = ?")
            params.append(group_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM nodes {where} ORDER BY priority DESC, created_at DESC",
                    params,
                ).fetchall()
                return [self._row_to_node(r) for r in rows]

    def get_node(self, node_id: str) -> Optional[NodeRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
                return self._row_to_node(row) if row else None

    def get_node_by_endpoint(self, endpoint: str) -> Optional[NodeRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM nodes WHERE colab_endpoint = ? LIMIT 1", (endpoint,)
                ).fetchone()
                return self._row_to_node(row) if row else None

    def create_node(self, data: Dict[str, Any]) -> NodeRecord:
        now = utc_now_iso()
        nid = data.get("id") or f"node-{uuid.uuid4().hex[:8]}"
        source = data.get("source") or "colab"
        session_name = data.get("colab_session_name") or (nid if source == "colab" else None)
        config_path = data.get("colab_config_path") or (
            str(SESSIONS_DIR / f"{nid}.json") if source == "colab" else None
        )
        models = data.get("models") or []
        tags = data.get("tags") or []
        extra = data.get("extra_config") or {}
        public_url = data.get("public_url")
        if public_url:
            public_url = public_url.strip().rstrip("/")

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO nodes (
                        id, name, source, account_id, recipe_id, backend_type, gpu_tier, high_mem,
                        status, stage, public_url, colab_session_name, colab_config_path, colab_endpoint,
                        models_json, priority, weight, max_concurrency, group_id, tags_json,
                        tunnel_mode, proxy_url, proxy_token_expires_at, drive_cache_enabled,
                        circuit_state, cooldown_until, wake_on_demand, pending_drive_auth_url,
                        auto_idle_minutes, queue_running, queue_pending,
                        gpu_name, vram_total_gb, vram_used_gb, ram_total_gb, ram_used_gb,
                        consecutive_failures, error_message, extra_config_json,
                        started_at, last_used_at, last_health_at, created_at, updated_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?
                    )
                    """,
                    (
                        nid,
                        data.get("name") or f"{data.get('recipe_id', 'node')}-{nid[-4:]}",
                        source,
                        data.get("account_id"),
                        data.get("recipe_id") or "minimax-h3",
                        data.get("backend_type") or "comfyui",
                        (data.get("gpu_tier") or "G4").upper(),
                        1 if data.get("high_mem") else 0,
                        data.get("status") or ("online" if source == "manual" else "stopped"),
                        data.get("stage") or "",
                        public_url,
                        session_name,
                        config_path,
                        data.get("colab_endpoint"),
                        json.dumps(models, ensure_ascii=False),
                        int(data.get("priority", 10)),
                        int(data.get("weight", 100)),
                        max(1, int(data.get("max_concurrency", 1))),
                        str(data.get("group_id") or "default"),
                        json.dumps(tags, ensure_ascii=False),
                        str(data.get("tunnel_mode") or "cloudflared_quick"),
                        data.get("proxy_url"),
                        data.get("proxy_token_expires_at"),
                        1 if data.get("drive_cache_enabled") else 0,
                        str(data.get("circuit_state") or "closed"),
                        data.get("cooldown_until"),
                        1 if data.get("wake_on_demand") else 0,
                        data.get("pending_drive_auth_url"),
                        int(data.get("auto_idle_minutes", 30 if source == "colab" else 0)),
                        int(data.get("queue_running", 0)),
                        int(data.get("queue_pending", 0)),
                        data.get("gpu_name"),
                        float(data.get("vram_total_gb", 0.0)),
                        float(data.get("vram_used_gb", 0.0)),
                        float(data.get("ram_total_gb", 0.0)),
                        float(data.get("ram_used_gb", 0.0)),
                        int(data.get("consecutive_failures", 0)),
                        data.get("error_message"),
                        json.dumps(extra, ensure_ascii=False),
                        data.get("started_at"),
                        data.get("last_used_at"),
                        data.get("last_health_at"),
                        now,
                        now,
                    ),
                )
        node = self.get_node(nid)
        assert node is not None
        return node

    def update_node(self, node_id: str, **fields: Any) -> Optional[NodeRecord]:
        if not fields:
            return self.get_node(node_id)
        if "base_url" in fields and "public_url" not in fields:
            fields["public_url"] = fields.pop("base_url")
        else:
            fields.pop("base_url", None)

        allowed = {
            "name",
            "source",
            "account_id",
            "recipe_id",
            "backend_type",
            "gpu_tier",
            "high_mem",
            "status",
            "stage",
            "public_url",
            "colab_session_name",
            "colab_config_path",
            "colab_endpoint",
            "models",
            "priority",
            "weight",
            "max_concurrency",
            "group_id",
            "tags",
            "tunnel_mode",
            "proxy_url",
            "proxy_token_expires_at",
            "drive_cache_enabled",
            "circuit_state",
            "cooldown_until",
            "wake_on_demand",
            "pending_drive_auth_url",
            "auto_idle_minutes",
            "queue_running",
            "queue_pending",
            "gpu_name",
            "vram_total_gb",
            "vram_used_gb",
            "ram_total_gb",
            "ram_used_gb",
            "consecutive_failures",
            "error_message",
            "extra_config",
            "started_at",
            "last_used_at",
            "last_health_at",
        }
        cols: List[str] = []
        vals: List[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "models":
                cols.append("models_json = ?")
                vals.append(json.dumps(v or [], ensure_ascii=False))
            elif k == "tags":
                cleaned = [str(t).strip() for t in (v or []) if str(t).strip()]
                cols.append("tags_json = ?")
                vals.append(json.dumps(cleaned, ensure_ascii=False))
            elif k == "extra_config":
                cols.append("extra_config_json = ?")
                vals.append(json.dumps(v or {}, ensure_ascii=False))
            elif k in ("high_mem", "drive_cache_enabled", "wake_on_demand"):
                cols.append(f"{k} = ?")
                vals.append(1 if v else 0)
            elif k == "max_concurrency":
                cols.append("max_concurrency = ?")
                vals.append(max(1, int(v)) if v is not None else 1)
            elif k == "public_url":
                cols.append("public_url = ?")
                vals.append(v.strip().rstrip("/") if isinstance(v, str) and v.strip() else None)
            elif k == "gpu_tier" and isinstance(v, str):
                cols.append("gpu_tier = ?")
                vals.append(v.upper())
            else:
                cols.append(f"{k} = ?")
                vals.append(v)

        if not cols:
            return self.get_node(node_id)

        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(node_id)

        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    f"UPDATE nodes SET {', '.join(cols)} WHERE id = ?",
                    vals,
                )
                if cur.rowcount == 0:
                    return None
        return self.get_node(node_id)

    def touch_node_used(self, node_id: str) -> Optional[NodeRecord]:
        return self.update_node(node_id, last_used_at=utc_now_iso())

    def delete_node(self, node_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # API Keys CRUD & Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_api_key(row: sqlite3.Row) -> ApiKeyRecord:
        allow_ips = _safe_json_loads(_row_get(row, "allow_ips_json"), [])
        return ApiKeyRecord(
            id=row["id"],
            name=row["name"],
            key=row["key"],
            key_prefix=row["key_prefix"],
            enabled=bool(row["enabled"]),
            allowed_models=_safe_json_loads(row["allowed_models_json"], []),
            quota_limit=row["quota_limit"],
            quota_used=int(row["quota_used"] or 0),
            total_requests=int(row["total_requests"] or 0),
            rpm_limit=int(_row_get(row, "rpm_limit", 0) or 0),
            max_concurrency=int(_row_get(row, "max_concurrency", 0) or 0),
            expires_at=_row_get(row, "expires_at"),
            allow_ips=allow_ips if isinstance(allow_ips, list) else [],
            group_id=str(_row_get(row, "group_id", "default") or "default"),
            notes=row["notes"] or "",
            last_used_at=row["last_used_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_api_keys(self, *, group_id: Optional[str] = None) -> List[ApiKeyRecord]:
        with self._lock:
            with self._connect() as conn:
                if group_id:
                    rows = conn.execute(
                        "SELECT * FROM api_keys WHERE group_id = ? ORDER BY created_at DESC",
                        (group_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM api_keys ORDER BY created_at DESC"
                    ).fetchall()
                return [self._row_to_api_key(r) for r in rows]

    def get_api_key(self, key_id: str) -> Optional[ApiKeyRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
                return self._row_to_api_key(row) if row else None

    def get_api_key_by_secret(self, secret_key: str) -> Optional[ApiKeyRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM api_keys WHERE key = ?", (secret_key,)).fetchone()
                return self._row_to_api_key(row) if row else None

    def create_api_key(
        self,
        data: Union[ApiKeyCreate, Dict[str, Any]],
        *,
        key_id: Optional[str] = None,
        raw_key: Optional[str] = None,
    ) -> ApiKeyRecord:
        payload = data.model_dump() if isinstance(data, ApiKeyCreate) else dict(data)
        now = utc_now_iso()
        kid = key_id or f"key-{uuid.uuid4().hex[:8]}"
        secret_val = raw_key or f"sk-colab2api-{secrets.token_hex(16)}"
        prefix = secret_val[:18] + "..."
        allowed_models = [str(m).strip() for m in (payload.get("allowed_models") or []) if str(m).strip()]
        allow_ips = [str(ip).strip() for ip in (payload.get("allow_ips") or []) if str(ip).strip()]
        quota_limit = payload.get("quota_limit")
        if quota_limit is not None and int(quota_limit) <= 0:
            quota_limit = None
        rpm_limit = max(0, int(payload.get("rpm_limit") or 0))
        max_concurrency = max(0, int(payload.get("max_concurrency") or 0))
        expires_at = payload.get("expires_at")
        if isinstance(expires_at, str):
            expires_at = expires_at.strip() or None
        group_id = str(payload.get("group_id") or "default")

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO api_keys (
                        id, name, key, key_prefix, enabled, allowed_models_json,
                        quota_limit, quota_used, total_requests,
                        rpm_limit, max_concurrency, expires_at, allow_ips_json, group_id,
                        notes, last_used_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        kid,
                        payload["name"],
                        secret_val,
                        prefix,
                        1 if payload.get("enabled", True) else 0,
                        json.dumps(allowed_models, ensure_ascii=False),
                        quota_limit,
                        0,
                        0,
                        rpm_limit,
                        max_concurrency,
                        expires_at,
                        json.dumps(allow_ips, ensure_ascii=False),
                        group_id,
                        payload.get("notes") or "",
                        None,
                        now,
                        now,
                    ),
                )
        rec = self.get_api_key(kid)
        assert rec is not None
        return rec

    def update_api_key(
        self, key_id: str, data: Union[ApiKeyUpdate, Dict[str, Any]]
    ) -> Optional[ApiKeyRecord]:
        payload = (
            data.model_dump(exclude_unset=True)
            if isinstance(data, ApiKeyUpdate)
            else dict(data)
        )
        cols: List[str] = []
        vals: List[Any] = []
        for k, v in payload.items():
            if k == "name" and v is not None:
                cols.append("name = ?")
                vals.append(v)
            elif k == "enabled" and v is not None:
                cols.append("enabled = ?")
                vals.append(1 if v else 0)
            elif k == "allowed_models" and v is not None:
                cleaned = [str(m).strip() for m in v if str(m).strip()]
                cols.append("allowed_models_json = ?")
                vals.append(json.dumps(cleaned, ensure_ascii=False))
            elif k == "quota_limit":
                cols.append("quota_limit = ?")
                vals.append(None if (v is None or int(v) <= 0) else int(v))
            elif k == "rpm_limit" and v is not None:
                cols.append("rpm_limit = ?")
                vals.append(max(0, int(v)))
            elif k == "max_concurrency" and v is not None:
                cols.append("max_concurrency = ?")
                vals.append(max(0, int(v)))
            elif k == "expires_at":
                cols.append("expires_at = ?")
                vals.append(v.strip() if isinstance(v, str) and v.strip() else None)
            elif k == "allow_ips" and v is not None:
                cleaned_ips = [str(ip).strip() for ip in v if str(ip).strip()]
                cols.append("allow_ips_json = ?")
                vals.append(json.dumps(cleaned_ips, ensure_ascii=False))
            elif k == "group_id" and v is not None:
                cols.append("group_id = ?")
                vals.append(str(v).strip() or "default")
            elif k == "notes" and v is not None:
                cols.append("notes = ?")
                vals.append(v)

        if not cols:
            return self.get_api_key(key_id)

        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(key_id)

        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    f"UPDATE api_keys SET {', '.join(cols)} WHERE id = ?",
                    vals,
                )
                if cur.rowcount == 0:
                    return None
        return self.get_api_key(key_id)

    def increment_api_key_usage(self, key_id: str) -> None:
        now = utc_now_iso()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE api_keys
                    SET quota_used = quota_used + 1,
                        total_requests = total_requests + 1,
                        last_used_at = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (now, now, key_id),
                )

    def refund_api_key_quota(self, key_id: str, amount: int = 1) -> None:
        now = utc_now_iso()
        dec = max(0, int(amount))
        if dec == 0:
            return
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE api_keys
                    SET quota_used = MAX(0, quota_used - ?),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (dec, now, key_id),
                )

    def delete_api_key(self, key_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
                return cur.rowcount > 0

    def validate_api_key(
        self, secret_key: Optional[str], model: Optional[str] = None
    ) -> Tuple[bool, Optional[ApiKeyRecord], Optional[str], int]:
        """Validate Bearer API key against enabled status, expiry, quota, and model allowlist.

        Returns `(ok, key_record, error_message, http_status)`.
        """
        if not secret_key:
            return False, None, "Missing Authorization Bearer API key", 401
        rec = self.get_api_key_by_secret(secret_key.strip())
        if not rec:
            return False, None, "Invalid API key", 401
        if not rec.enabled:
            return False, rec, "API key is disabled or revoked", 403
        if rec.expires_at:
            exp_dt = parse_iso_dt(rec.expires_at)
            if exp_dt is not None and exp_dt <= datetime.now(timezone.utc):
                return False, rec, f"API key '{rec.name}' has expired", 403
        if rec.quota_limit is not None and rec.quota_used >= rec.quota_limit:
            return False, rec, f"API key quota exhausted ({rec.quota_used}/{rec.quota_limit})", 429
        if model and rec.allowed_models:
            allowed_set = {m.lower() for m in rec.allowed_models}
            if model.lower() not in allowed_set and "*" not in allowed_set:
                return (
                    False,
                    rec,
                    f"Model '{model}' is not permitted for API key '{rec.name}'",
                    403,
                )
        return True, rec, None, 200

    # ------------------------------------------------------------------
    # Jobs CRUD
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            id=row["id"],
            job_type=row["job_type"],
            model=row["model"],
            node_id=row["node_id"],
            api_key_id=row["api_key_id"],
            status=row["status"],
            stage=row["stage"] or "",
            prompt=row["prompt"] or "",
            mode=row["mode"] or "t2v",
            precision=row["precision"] or "bf16",
            speed=row["speed"] or "turbo_8",
            width=int(row["width"] or 1344),
            height=int(row["height"] or 768),
            duration=row["duration"],
            frames=row["frames"],
            step=int(row["step"] or 0),
            total_steps=int(row["total_steps"] or 1),
            progress_pct=int(row["progress_pct"] or 0),
            sec_per_step=row["sec_per_step"],
            eta_sec=row["eta_sec"],
            elapsed_sec=float(row["elapsed_sec"] or 0.0),
            seed=row["seed"],
            prompt_id=row["prompt_id"],
            filename=row["filename"],
            output_url=row["output_url"],
            video_url=row["video_url"],
            image_urls=_safe_json_loads(row["image_urls_json"], []),
            file_size_mb=row["file_size_mb"],
            error=row["error"],
            meta=_safe_json_loads(row["meta_json"], {}),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    def list_jobs(
        self,
        *,
        job_type: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[JobRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if job_type:
            clauses.append("job_type = ?")
            params.append(job_type)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM jobs {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    params,
                ).fetchall()
                return [self._row_to_job(r) for r in rows]

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                return self._row_to_job(row) if row else None

    def create_job(self, data: Dict[str, Any]) -> JobRecord:
        now = utc_now_iso()
        jid = str(data.get("id") or uuid.uuid4().hex[:12])
        image_urls = data.get("image_urls") or []
        meta = data.get("meta") or {}
        output_url = data.get("output_url") or data.get("video_url")
        video_url = data.get("video_url") or (
            output_url if data.get("job_type", "video") == "video" else None
        )

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        id, job_type, model, node_id, api_key_id, status, stage, prompt,
                        mode, precision, speed, width, height, duration, frames,
                        step, total_steps, progress_pct, sec_per_step, eta_sec, elapsed_sec,
                        seed, prompt_id, filename, output_url, video_url, image_urls_json,
                        file_size_mb, error, meta_json, created_at, updated_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        jid,
                        data.get("job_type") or "video",
                        data.get("model") or "minimax-h3",
                        data.get("node_id"),
                        data.get("api_key_id"),
                        data.get("status") or "queued",
                        data.get("stage") or "",
                        data.get("prompt") or "",
                        data.get("mode") or "t2v",
                        data.get("precision") or "bf16",
                        data.get("speed") or "turbo_8",
                        int(data.get("width") or 1344),
                        int(data.get("height") or 768),
                        data.get("duration"),
                        data.get("frames"),
                        int(data.get("step") or 0),
                        int(data.get("total_steps") or 8),
                        int(data.get("progress_pct") or 0),
                        data.get("sec_per_step"),
                        data.get("eta_sec"),
                        float(data.get("elapsed_sec") or 0.0),
                        data.get("seed"),
                        data.get("prompt_id"),
                        data.get("filename"),
                        output_url,
                        video_url,
                        json.dumps(image_urls, ensure_ascii=False),
                        data.get("file_size_mb"),
                        data.get("error"),
                        json.dumps(meta, ensure_ascii=False),
                        data.get("created_at") or now,
                        data.get("updated_at") or now,
                        data.get("completed_at"),
                    ),
                )
        job = self.get_job(jid)
        assert job is not None
        return job

    def update_job(self, job_id: str, **fields: Any) -> Optional[JobRecord]:
        if not fields:
            return self.get_job(job_id)
        allowed = {
            "job_type",
            "model",
            "node_id",
            "api_key_id",
            "status",
            "stage",
            "prompt",
            "mode",
            "precision",
            "speed",
            "width",
            "height",
            "duration",
            "frames",
            "step",
            "total_steps",
            "progress_pct",
            "sec_per_step",
            "eta_sec",
            "elapsed_sec",
            "seed",
            "prompt_id",
            "filename",
            "output_url",
            "video_url",
            "image_urls",
            "file_size_mb",
            "error",
            "meta",
            "completed_at",
        }
        cols: List[str] = []
        vals: List[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "image_urls":
                cols.append("image_urls_json = ?")
                vals.append(json.dumps(v or [], ensure_ascii=False))
            elif k == "meta":
                cols.append("meta_json = ?")
                vals.append(json.dumps(v or {}, ensure_ascii=False))
            else:
                cols.append(f"{k} = ?")
                vals.append(v)

        if not cols:
            return self.get_job(job_id)

        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(job_id)

        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    f"UPDATE jobs SET {', '.join(cols)} WHERE id = ?",
                    vals,
                )
                if cur.rowcount == 0:
                    return None
        return self.get_job(job_id)

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Request Logs CRUD & Analytics
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_request_log(row: sqlite3.Row) -> RequestLogRecord:
        return RequestLogRecord(
            id=int(row["id"]),
            api_key_id=row["api_key_id"],
            api_key_name=row["api_key_name"],
            node_id=row["node_id"],
            node_name=row["node_name"],
            endpoint=row["endpoint"],
            method=row["method"],
            model=row["model"],
            status_code=int(row["status_code"]),
            latency_ms=float(row["latency_ms"] or 0.0),
            error_detail=row["error_detail"],
            client_ip=row["client_ip"],
            request_meta=_safe_json_loads(row["request_meta_json"], {}),
            created_at=row["created_at"],
        )

    @staticmethod
    def _upsert_hourly_metric_conn(
        conn: sqlite3.Connection,
        *,
        bucket: str,
        model: str,
        node_id: str,
        requests: int,
        success: int,
        errors: int,
        latency_ms: float,
        cu_burned_est: float,
    ) -> None:
        conn.execute(
            """
            INSERT INTO metrics_hourly (
                bucket, model, node_id, total_requests, success_requests, error_requests,
                total_latency_ms, cu_burned_est
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(bucket, model, node_id) DO UPDATE SET
                total_requests = total_requests + excluded.total_requests,
                success_requests = success_requests + excluded.success_requests,
                error_requests = error_requests + excluded.error_requests,
                total_latency_ms = total_latency_ms + excluded.total_latency_ms,
                cu_burned_est = cu_burned_est + excluded.cu_burned_est
            """,
            (
                bucket,
                model,
                node_id,
                int(requests),
                int(success),
                int(errors),
                float(latency_ms),
                float(cu_burned_est),
            ),
        )

    def create_request_log(self, data: Union[RequestLogCreate, Dict[str, Any]]) -> RequestLogRecord:
        payload = data.model_dump() if isinstance(data, RequestLogCreate) else dict(data)
        now_dt = datetime.now(timezone.utc)
        now = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        bucket = utc_hour_bucket(now_dt)
        status_code = int(payload.get("status_code", 200))
        latency_ms = float(payload.get("latency_ms", 0.0))
        is_ok = 1 if 200 <= status_code < 400 else 0
        is_err = 1 if status_code >= 400 else 0
        model_val = payload.get("model")
        node_val = payload.get("node_id")

        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO request_logs (
                        api_key_id, api_key_name, node_id, node_name, endpoint, method,
                        model, status_code, latency_ms, error_detail, client_ip,
                        request_meta_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload.get("api_key_id"),
                        payload.get("api_key_name"),
                        node_val,
                        payload.get("node_name"),
                        payload["endpoint"],
                        payload.get("method") or "POST",
                        model_val,
                        status_code,
                        latency_ms,
                        payload.get("error_detail"),
                        payload.get("client_ip"),
                        json.dumps(payload.get("request_meta") or {}, ensure_ascii=False),
                        now,
                    ),
                )
                row_id = cur.lastrowid
                # Roll up into hourly metrics bucket automatically
                self._upsert_hourly_metric_conn(
                    conn,
                    bucket=bucket,
                    model="__all__",
                    node_id="__all__",
                    requests=1,
                    success=is_ok,
                    errors=is_err,
                    latency_ms=latency_ms,
                    cu_burned_est=0.0,
                )
                if model_val or node_val:
                    self._upsert_hourly_metric_conn(
                        conn,
                        bucket=bucket,
                        model=str(model_val or "__all__"),
                        node_id=str(node_val or "__all__"),
                        requests=1,
                        success=is_ok,
                        errors=is_err,
                        latency_ms=latency_ms,
                        cu_burned_est=0.0,
                    )
                row = conn.execute("SELECT * FROM request_logs WHERE id = ?", (row_id,)).fetchone()
                return self._row_to_request_log(row)

    def get_request_log(self, log_id: int) -> Optional[RequestLogRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM request_logs WHERE id = ?", (int(log_id),)).fetchone()
                return self._row_to_request_log(row) if row else None

    def list_request_logs(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        model: Optional[str] = None,
        status_code: Optional[int] = None,
        api_key_id: Optional[str] = None,
        node_id: Optional[str] = None,
        search: Optional[str] = None,
    ) -> Tuple[List[RequestLogRecord], int]:
        clauses: List[str] = []
        params: List[Any] = []
        if model:
            clauses.append("model = ?")
            params.append(model)
        if status_code is not None:
            clauses.append("status_code = ?")
            params.append(int(status_code))
        if api_key_id:
            clauses.append("api_key_id = ?")
            params.append(api_key_id)
        if node_id:
            clauses.append("node_id = ?")
            params.append(node_id)
        if search:
            like = f"%{search}%"
            clauses.append(
                "(endpoint LIKE ? OR model LIKE ? OR error_detail LIKE ? OR api_key_name LIKE ? OR node_name LIKE ?)"
            )
            params.extend([like, like, like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            with self._connect() as conn:
                total = int(
                    conn.execute(f"SELECT COUNT(*) AS c FROM request_logs {where}", params).fetchone()["c"]
                )
                rows = conn.execute(
                    f"SELECT * FROM request_logs {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                    params + [limit, offset],
                ).fetchall()
                return [self._row_to_request_log(r) for r in rows], total

    def get_request_stats_24h(self) -> Dict[str, Any]:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_requests,
                        SUM(CASE WHEN status_code >= 200 AND status_code < 400 THEN 1 ELSE 0 END) AS success_requests,
                        SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END) AS error_requests,
                        AVG(latency_ms) AS avg_latency_ms
                    FROM request_logs
                    WHERE created_at >= ?
                    """,
                    (cutoff,),
                ).fetchone()
                total = int(row["total_requests"] or 0)
                success = int(row["success_requests"] or 0)
                errors = int(row["error_requests"] or 0)
                avg_lat = round(float(row["avg_latency_ms"] or 0.0), 1)
                rate = round((success / total) * 100.0, 1) if total > 0 else 100.0
                return {
                    "total_requests": total,
                    "success_requests": success,
                    "error_requests": errors,
                    "success_rate": rate,
                    "avg_latency_ms": avg_lat,
                }

    # ------------------------------------------------------------------
    # Groups CRUD (Schema v2)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_group(row: sqlite3.Row) -> GroupRecord:
        return GroupRecord(
            id=row["id"],
            name=row["name"],
            description=row["description"] or "",
            routing_strategy=row["routing_strategy"] or "least-busy",
            max_concurrency=int(row["max_concurrency"] or 0),
            priority=int(row["priority"]) if row["priority"] is not None else 10,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_groups(self) -> List[GroupRecord]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM groups ORDER BY priority DESC, created_at ASC"
                ).fetchall()
                return [self._row_to_group(r) for r in rows]

    def get_group(self, group_id: str) -> Optional[GroupRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM groups WHERE id = ?", (group_id,)).fetchone()
                return self._row_to_group(row) if row else None

    def get_group_by_name(self, name: str) -> Optional[GroupRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM groups WHERE name = ?", (name,)).fetchone()
                return self._row_to_group(row) if row else None

    def create_group(
        self, data: Union[GroupCreate, Dict[str, Any]], *, group_id: Optional[str] = None
    ) -> GroupRecord:
        payload = data.model_dump() if isinstance(data, GroupCreate) else dict(data)
        now = utc_now_iso()
        gid = group_id or f"grp-{uuid.uuid4().hex[:8]}"
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO groups (
                        id, name, description, routing_strategy, max_concurrency, priority,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        gid,
                        payload["name"],
                        payload.get("description") or "",
                        payload.get("routing_strategy") or "least-busy",
                        max(0, int(payload.get("max_concurrency") or 0)),
                        int(payload.get("priority", 10)),
                        now,
                        now,
                    ),
                )
        rec = self.get_group(gid)
        assert rec is not None
        return rec

    def update_group(
        self, group_id: str, data: Union[GroupUpdate, Dict[str, Any]]
    ) -> Optional[GroupRecord]:
        payload = (
            data.model_dump(exclude_unset=True) if isinstance(data, GroupUpdate) else dict(data)
        )
        allowed = {"name", "description", "routing_strategy", "max_concurrency", "priority"}
        cols: List[str] = []
        vals: List[Any] = []
        for k, v in payload.items():
            if k not in allowed or v is None:
                continue
            if k == "max_concurrency":
                cols.append("max_concurrency = ?")
                vals.append(max(0, int(v)))
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        if not cols:
            return self.get_group(group_id)
        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(group_id)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(f"UPDATE groups SET {', '.join(cols)} WHERE id = ?", vals)
                if cur.rowcount == 0:
                    return None
        return self.get_group(group_id)

    def delete_group(self, group_id: str) -> bool:
        if group_id == "default":
            raise ValueError("Cannot delete the built-in 'default' group")
        now = utc_now_iso()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE nodes SET group_id = 'default', updated_at = ? WHERE group_id = ?",
                    (now, group_id),
                )
                conn.execute(
                    "UPDATE accounts SET group_id = 'default', updated_at = ? WHERE group_id = ?",
                    (now, group_id),
                )
                conn.execute(
                    "UPDATE api_keys SET group_id = 'default', updated_at = ? WHERE group_id = ?",
                    (now, group_id),
                )
                cur = conn.execute("DELETE FROM groups WHERE id = ?", (group_id,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Model Mappings CRUD (Schema v2)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_model_mapping(row: sqlite3.Row) -> ModelMappingRecord:
        return ModelMappingRecord(
            id=row["id"],
            alias=row["alias"],
            target_model=row["target_model"],
            node_id=row["node_id"],
            match_type=row["match_type"] or "exact",
            priority=int(row["priority"]) if row["priority"] is not None else 10,
            enabled=bool(row["enabled"]),
            notes=row["notes"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_model_mappings(self, *, enabled_only: bool = False) -> List[ModelMappingRecord]:
        where = "WHERE enabled = 1" if enabled_only else ""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM model_mappings {where} ORDER BY priority DESC, created_at ASC"
                ).fetchall()
                return [self._row_to_model_mapping(r) for r in rows]

    def get_model_mapping(self, mapping_id: str) -> Optional[ModelMappingRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM model_mappings WHERE id = ?", (mapping_id,)
                ).fetchone()
                return self._row_to_model_mapping(row) if row else None

    def create_model_mapping(
        self,
        data: Union[ModelMappingCreate, Dict[str, Any]],
        *,
        mapping_id: Optional[str] = None,
    ) -> ModelMappingRecord:
        payload = data.model_dump() if isinstance(data, ModelMappingCreate) else dict(data)
        now = utc_now_iso()
        mid = mapping_id or f"map-{uuid.uuid4().hex[:8]}"
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO model_mappings (
                        id, alias, target_model, node_id, match_type, priority, enabled,
                        notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mid,
                        payload["alias"].strip(),
                        payload["target_model"].strip(),
                        payload.get("node_id"),
                        payload.get("match_type") or "exact",
                        int(payload.get("priority", 10)),
                        1 if payload.get("enabled", True) else 0,
                        payload.get("notes") or "",
                        now,
                        now,
                    ),
                )
        rec = self.get_model_mapping(mid)
        assert rec is not None
        return rec

    def update_model_mapping(
        self, mapping_id: str, data: Union[ModelMappingUpdate, Dict[str, Any]]
    ) -> Optional[ModelMappingRecord]:
        payload = (
            data.model_dump(exclude_unset=True)
            if isinstance(data, ModelMappingUpdate)
            else dict(data)
        )
        allowed = {"alias", "target_model", "node_id", "match_type", "priority", "enabled", "notes"}
        cols: List[str] = []
        vals: List[Any] = []
        for k, v in payload.items():
            if k not in allowed:
                continue
            if k == "enabled" and v is not None:
                cols.append("enabled = ?")
                vals.append(1 if v else 0)
            elif k in ("alias", "target_model") and isinstance(v, str):
                cols.append(f"{k} = ?")
                vals.append(v.strip())
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        if not cols:
            return self.get_model_mapping(mapping_id)
        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(mapping_id)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    f"UPDATE model_mappings SET {', '.join(cols)} WHERE id = ?", vals
                )
                if cur.rowcount == 0:
                    return None
        return self.get_model_mapping(mapping_id)

    def delete_model_mapping(self, mapping_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM model_mappings WHERE id = ?", (mapping_id,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Tasks CRUD (Schema v2)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            id=row["id"],
            batch_id=row["batch_id"],
            job_id=row["job_id"],
            task_type=row["task_type"],
            model=row["model"],
            payload=_safe_json_loads(row["payload_json"], {}),
            status=row["status"],
            priority=int(row["priority"]) if row["priority"] is not None else 10,
            retries=int(row["retries"]) if row["retries"] is not None else 0,
            max_retries=int(row["max_retries"]) if row["max_retries"] is not None else 2,
            api_key_id=row["api_key_id"],
            node_id=row["node_id"],
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )

    def list_tasks(
        self,
        *,
        status: Optional[str] = None,
        batch_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[TaskRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if batch_id:
            clauses.append("batch_id = ?")
            params.append(batch_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM tasks {where} ORDER BY priority DESC, created_at DESC LIMIT ? OFFSET ?",
                    params,
                ).fetchall()
                return [self._row_to_task(r) for r in rows]

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
                return self._row_to_task(row) if row else None

    def get_task_by_job_id(self, job_id: str) -> Optional[TaskRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE job_id = ? ORDER BY created_at DESC LIMIT 1",
                    (job_id,),
                ).fetchone()
                return self._row_to_task(row) if row else None

    def claim_next_queued_task(self) -> Optional[TaskRecord]:
        """Atomically claim the highest-priority oldest queued task and mark it `running`."""
        now = utc_now_iso()
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE status = 'queued'
                    ORDER BY priority DESC, created_at ASC
                    LIMIT 1
                    """
                ).fetchone()
                if not row:
                    return None
                cur = conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'running', started_at = ?, updated_at = ?
                    WHERE id = ? AND status = 'queued'
                    """,
                    (now, now, row["id"]),
                )
                if cur.rowcount == 0:
                    return None
                updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (row["id"],)).fetchone()
                return self._row_to_task(updated) if updated else None

    def count_tasks_by_status(self) -> Dict[str, int]:
        counts: Dict[str, int] = {
            "queued": 0,
            "running": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
        }
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT status, COUNT(*) AS c FROM tasks GROUP BY status"
                ).fetchall()
                for r in rows:
                    counts[str(r["status"])] = int(r["c"] or 0)
        return counts

    def reconcile_interrupted_tasks(self) -> Dict[str, int]:
        """Recover or finalize tasks & jobs left in-flight across an unclean server restart."""
        now = utc_now_iso()
        requeued_tasks = 0
        failed_tasks = 0
        failed_jobs = 0
        with self._lock:
            with self._connect() as conn:
                running_tasks = conn.execute(
                    "SELECT id, retries, max_retries FROM tasks WHERE status = 'running'"
                ).fetchall()
                for t in running_tasks:
                    retries = int(t["retries"] or 0)
                    max_retries = int(t["max_retries"] or 0)
                    if retries < max_retries:
                        conn.execute(
                            """
                            UPDATE tasks
                            SET status = 'queued',
                                retries = ?,
                                error = ?,
                                started_at = NULL,
                                updated_at = ?
                            WHERE id = ?
                            """,
                            (
                                retries + 1,
                                "Re-queued automatically after server restart",
                                now,
                                t["id"],
                            ),
                        )
                        requeued_tasks += 1
                    else:
                        conn.execute(
                            """
                            UPDATE tasks
                            SET status = 'failed',
                                error = ?,
                                completed_at = ?,
                                updated_at = ?
                            WHERE id = ?
                            """,
                            (
                                "Interrupted by server restart (retries exhausted)",
                                now,
                                now,
                                t["id"],
                            ),
                        )
                        failed_tasks += 1

                cur_jobs = conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed',
                        stage = '服务重启中断',
                        error = COALESCE(error, 'Interrupted by server restart'),
                        completed_at = COALESCE(completed_at, ?),
                        updated_at = ?
                    WHERE status IN ('queued', 'uploading', 'running', 'downloading')
                    """,
                    (now, now),
                )
                failed_jobs = int(cur_jobs.rowcount or 0)
        return {
            "requeued_tasks": requeued_tasks,
            "failed_tasks": failed_tasks,
            "failed_jobs": failed_jobs,
            "tasks_requeued": requeued_tasks,
            "tasks_failed": failed_tasks,
            "jobs_failed": failed_jobs,
        }

    def create_task(
        self, data: Union[TaskCreate, Dict[str, Any]], *, task_id: Optional[str] = None
    ) -> TaskRecord:
        payload = data.model_dump() if isinstance(data, TaskCreate) else dict(data)
        now = utc_now_iso()
        tid = task_id or f"task-{uuid.uuid4().hex[:10]}"
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO tasks (
                        id, batch_id, job_id, task_type, model, payload_json, status, priority,
                        retries, max_retries, api_key_id, node_id, error,
                        created_at, updated_at, started_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tid,
                        payload.get("batch_id"),
                        payload.get("job_id"),
                        payload["task_type"],
                        payload["model"],
                        json.dumps(payload.get("payload") or {}, ensure_ascii=False),
                        payload.get("status") or "queued",
                        int(payload.get("priority", 10)),
                        int(payload.get("retries", 0)),
                        int(payload.get("max_retries", 2)),
                        payload.get("api_key_id"),
                        payload.get("node_id"),
                        payload.get("error"),
                        now,
                        now,
                        payload.get("started_at"),
                        payload.get("completed_at"),
                    ),
                )
        rec = self.get_task(tid)
        assert rec is not None
        return rec

    def update_task(self, task_id: str, **fields: Any) -> Optional[TaskRecord]:
        if not fields:
            return self.get_task(task_id)
        allowed = {
            "batch_id",
            "job_id",
            "task_type",
            "model",
            "payload",
            "status",
            "priority",
            "retries",
            "max_retries",
            "api_key_id",
            "node_id",
            "error",
            "started_at",
            "completed_at",
        }
        cols: List[str] = []
        vals: List[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "payload":
                cols.append("payload_json = ?")
                vals.append(json.dumps(v or {}, ensure_ascii=False))
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        if not cols:
            return self.get_task(task_id)
        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(task_id)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(f"UPDATE tasks SET {', '.join(cols)} WHERE id = ?", vals)
                if cur.rowcount == 0:
                    return None
        return self.get_task(task_id)

    def delete_task(self, task_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Webhooks CRUD (Schema v2)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_webhook(row: sqlite3.Row) -> WebhookRecord:
        events = _safe_json_loads(row["events_json"], [])
        return WebhookRecord(
            id=row["id"],
            name=row["name"],
            provider=row["provider"] or "generic",
            url=row["url"],
            secret=row["secret"],
            events=events if isinstance(events, list) else [],
            enabled=bool(row["enabled"]),
            last_status=row["last_status"],
            last_error=row["last_error"],
            last_triggered_at=row["last_triggered_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_webhooks(self, *, enabled_only: bool = False) -> List[WebhookRecord]:
        where = "WHERE enabled = 1" if enabled_only else ""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM webhooks {where} ORDER BY created_at DESC"
                ).fetchall()
                return [self._row_to_webhook(r) for r in rows]

    def get_webhook(self, webhook_id: str) -> Optional[WebhookRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM webhooks WHERE id = ?", (webhook_id,)).fetchone()
                return self._row_to_webhook(row) if row else None

    def create_webhook(
        self, data: Union[WebhookCreate, Dict[str, Any]], *, webhook_id: Optional[str] = None
    ) -> WebhookRecord:
        payload = data.model_dump() if isinstance(data, WebhookCreate) else dict(data)
        now = utc_now_iso()
        wid = webhook_id or f"wh-{uuid.uuid4().hex[:8]}"
        events = [str(e).strip() for e in (payload.get("events") or []) if str(e).strip()]
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO webhooks (
                        id, name, provider, url, secret, events_json, enabled,
                        last_status, last_error, last_triggered_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        wid,
                        payload["name"],
                        payload.get("provider") or "generic",
                        payload["url"].strip(),
                        payload.get("secret"),
                        json.dumps(events, ensure_ascii=False),
                        1 if payload.get("enabled", True) else 0,
                        None,
                        None,
                        None,
                        now,
                        now,
                    ),
                )
        rec = self.get_webhook(wid)
        assert rec is not None
        return rec

    def update_webhook(
        self, webhook_id: str, data: Union[WebhookUpdate, Dict[str, Any]]
    ) -> Optional[WebhookRecord]:
        payload = (
            data.model_dump(exclude_unset=True) if isinstance(data, WebhookUpdate) else dict(data)
        )
        allowed = {
            "name",
            "provider",
            "url",
            "secret",
            "events",
            "enabled",
            "last_status",
            "last_error",
            "last_triggered_at",
        }
        cols: List[str] = []
        vals: List[Any] = []
        for k, v in payload.items():
            if k not in allowed:
                continue
            if k == "events" and v is not None:
                cleaned = [str(e).strip() for e in v if str(e).strip()]
                cols.append("events_json = ?")
                vals.append(json.dumps(cleaned, ensure_ascii=False))
            elif k == "enabled" and v is not None:
                cols.append("enabled = ?")
                vals.append(1 if v else 0)
            elif k == "url" and isinstance(v, str):
                cols.append("url = ?")
                vals.append(v.strip())
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        if not cols:
            return self.get_webhook(webhook_id)
        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(webhook_id)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(f"UPDATE webhooks SET {', '.join(cols)} WHERE id = ?", vals)
                if cur.rowcount == 0:
                    return None
        return self.get_webhook(webhook_id)

    def delete_webhook(self, webhook_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM webhooks WHERE id = ?", (webhook_id,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Metrics Hourly CRUD (Schema v2)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_hourly_metric(row: sqlite3.Row) -> HourlyMetricRecord:
        return HourlyMetricRecord(
            bucket=row["bucket"],
            model=row["model"],
            node_id=row["node_id"],
            total_requests=int(row["total_requests"] or 0),
            success_requests=int(row["success_requests"] or 0),
            error_requests=int(row["error_requests"] or 0),
            total_latency_ms=float(row["total_latency_ms"] or 0.0),
            cu_burned_est=float(row["cu_burned_est"] or 0.0),
        )

    def record_hourly_metric(
        self,
        *,
        bucket: Optional[str] = None,
        model: str = "__all__",
        node_id: str = "__all__",
        requests: int = 1,
        success: int = 0,
        errors: int = 0,
        latency_ms: float = 0.0,
        cu_burned_est: float = 0.0,
    ) -> None:
        eff_bucket = bucket or utc_hour_bucket()
        with self._lock:
            with self._connect() as conn:
                self._upsert_hourly_metric_conn(
                    conn,
                    bucket=eff_bucket,
                    model=model,
                    node_id=node_id,
                    requests=requests,
                    success=success,
                    errors=errors,
                    latency_ms=latency_ms,
                    cu_burned_est=cu_burned_est,
                )

    def list_hourly_metrics(
        self,
        *,
        hours: int = 24,
        model: Optional[str] = None,
        node_id: Optional[str] = None,
    ) -> List[HourlyMetricRecord]:
        cutoff = utc_hour_bucket(datetime.now(timezone.utc) - timedelta(hours=max(1, hours)))
        clauses = ["bucket >= ?"]
        params: List[Any] = [cutoff]
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if node_id is not None:
            clauses.append("node_id = ?")
            params.append(node_id)
        where = f"WHERE {' AND '.join(clauses)}"
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM metrics_hourly {where} ORDER BY bucket ASC",
                    params,
                ).fetchall()
                return [self._row_to_hourly_metric(r) for r in rows]

    @staticmethod
    def _parse_analytics_range(range_str: str) -> Tuple[str, int]:
        raw = (range_str or "24h").strip().lower()
        m_h = re.fullmatch(r"(\d+)h", raw)
        if m_h:
            hours = max(1, min(720, int(m_h.group(1))))
            return f"{hours}h", hours
        m_d = re.fullmatch(r"(\d+)d", raw)
        if m_d:
            days = max(1, min(30, int(m_d.group(1))))
            return f"{days}d", days * 24
        return "24h", 24

    def get_analytics(self, range_str: str = "24h") -> Dict[str, Any]:
        """Compute gap-free hourly traffic/error/latency/CU series, model breakdown & node perf."""
        norm_range, hours = self._parse_analytics_range(range_str)
        now_utc = datetime.now(timezone.utc)
        buckets = [
            utc_hour_bucket(now_utc - timedelta(hours=offset))
            for offset in range(hours - 1, -1, -1)
        ]
        cutoff = buckets[0]

        with self._lock:
            with self._connect() as conn:
                # 1. Hourly overall series (model='__all__' AND node_id='__all__')
                series_rows = conn.execute(
                    """
                    SELECT bucket, total_requests, success_requests, error_requests,
                           total_latency_ms, cu_burned_est
                    FROM metrics_hourly
                    WHERE bucket >= ? AND model = '__all__' AND node_id = '__all__'
                    ORDER BY bucket ASC
                    """,
                    (cutoff,),
                ).fetchall()

                # 2. Model distribution (exclude synthetic '__all__' and '__cu__' rows)
                model_rows = conn.execute(
                    """
                    SELECT model,
                           SUM(total_requests) AS total_requests,
                           SUM(success_requests) AS success_requests,
                           SUM(error_requests) AS error_requests,
                           SUM(total_latency_ms) AS total_latency_ms
                    FROM metrics_hourly
                    WHERE bucket >= ? AND model NOT IN ('__all__', '__cu__')
                    GROUP BY model
                    ORDER BY total_requests DESC, model ASC
                    """,
                    (cutoff,),
                ).fetchall()

                # 3. Per-node performance
                node_metric_rows = conn.execute(
                    """
                    SELECT node_id,
                           SUM(total_requests) AS total_requests,
                           SUM(success_requests) AS success_requests,
                           SUM(error_requests) AS error_requests,
                           SUM(total_latency_ms) AS total_latency_ms,
                           SUM(cu_burned_est) AS cu_burned_est
                    FROM metrics_hourly
                    WHERE bucket >= ? AND node_id != '__all__'
                    GROUP BY node_id
                    """,
                    (cutoff,),
                ).fetchall()

                active_jobs_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE status IN ('queued', 'uploading', 'running', 'downloading')"
                ).fetchone()
                queued_tasks_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM tasks WHERE status IN ('queued', 'running')"
                ).fetchone()

        by_bucket: Dict[str, sqlite3.Row] = {str(r["bucket"]): r for r in series_rows}
        series: List[Dict[str, Any]] = []
        tot_req = 0
        tot_ok = 0
        tot_err = 0
        tot_lat_sum = 0.0
        tot_cu = 0.0

        for b in buckets:
            row = by_bucket.get(b)
            req = int(row["total_requests"] or 0) if row else 0
            ok = int(row["success_requests"] or 0) if row else 0
            err = int(row["error_requests"] or 0) if row else 0
            lat_sum = float(row["total_latency_ms"] or 0.0) if row else 0.0
            cu = float(row["cu_burned_est"] or 0.0) if row else 0.0
            avg_lat = round(lat_sum / req, 1) if req > 0 else 0.0
            label = b[11:16] if hours <= 24 else f"{b[5:10]} {b[11:16]}"

            tot_req += req
            tot_ok += ok
            tot_err += err
            tot_lat_sum += lat_sum
            tot_cu += cu

            series.append(
                {
                    "bucket": b,
                    "label": label,
                    "total_requests": req,
                    "success_requests": ok,
                    "error_requests": err,
                    "avg_latency_ms": avg_lat,
                    "cu_burned_est": round(cu, 3),
                }
            )

        totals = {
            "total_requests": tot_req,
            "success_requests": tot_ok,
            "error_requests": tot_err,
            "success_rate": round((tot_ok / tot_req) * 100.0, 1) if tot_req > 0 else 100.0,
            "avg_latency_ms": round(tot_lat_sum / tot_req, 1) if tot_req > 0 else 0.0,
            "cu_burned_est": round(tot_cu, 3),
        }

        model_req_sum = sum(int(r["total_requests"] or 0) for r in model_rows)
        models_out: List[Dict[str, Any]] = []
        for r in model_rows:
            m_req = int(r["total_requests"] or 0)
            m_ok = int(r["success_requests"] or 0)
            m_err = int(r["error_requests"] or 0)
            m_lat = float(r["total_latency_ms"] or 0.0)
            models_out.append(
                {
                    "model": str(r["model"]),
                    "total_requests": m_req,
                    "success_requests": m_ok,
                    "error_requests": m_err,
                    "success_rate": round((m_ok / m_req) * 100.0, 1) if m_req > 0 else 100.0,
                    "avg_latency_ms": round(m_lat / m_req, 1) if m_req > 0 else 0.0,
                    "share_pct": round((m_req / model_req_sum) * 100.0, 1) if model_req_sum > 0 else 0.0,
                }
            )

        all_nodes = self.list_nodes()
        node_map = {n.id: n for n in all_nodes}
        node_metrics_map = {str(r["node_id"]): r for r in node_metric_rows}
        seen_node_ids = set()
        nodes_out: List[Dict[str, Any]] = []

        for n in all_nodes:
            seen_node_ids.add(n.id)
            m = node_metrics_map.get(n.id)
            n_req = int(m["total_requests"] or 0) if m else 0
            n_ok = int(m["success_requests"] or 0) if m else 0
            n_err = int(m["error_requests"] or 0) if m else 0
            n_lat = float(m["total_latency_ms"] or 0.0) if m else 0.0
            n_cu = float(m["cu_burned_est"] or 0.0) if m else 0.0
            nodes_out.append(
                {
                    "node_id": n.id,
                    "node_name": n.name,
                    "status": n.status,
                    "circuit_state": n.circuit_state,
                    "gpu_tier": n.gpu_tier,
                    "vram_total_gb": n.vram_total_gb,
                    "vram_used_gb": n.vram_used_gb,
                    "queue_running": n.queue_running,
                    "queue_pending": n.queue_pending,
                    "total_requests": n_req,
                    "success_requests": n_ok,
                    "error_requests": n_err,
                    "success_rate": round((n_ok / n_req) * 100.0, 1) if n_req > 0 else 100.0,
                    "avg_latency_ms": round(n_lat / n_req, 1) if n_req > 0 else 0.0,
                    "cu_burned_est": round(n_cu, 3),
                }
            )

        for nid, m in node_metrics_map.items():
            if nid in seen_node_ids:
                continue
            n_req = int(m["total_requests"] or 0)
            n_ok = int(m["success_requests"] or 0)
            n_err = int(m["error_requests"] or 0)
            n_lat = float(m["total_latency_ms"] or 0.0)
            n_cu = float(m["cu_burned_est"] or 0.0)
            nodes_out.append(
                {
                    "node_id": nid,
                    "node_name": nid,
                    "status": "deleted",
                    "circuit_state": "closed",
                    "gpu_tier": "",
                    "vram_total_gb": 0.0,
                    "vram_used_gb": 0.0,
                    "queue_running": 0,
                    "queue_pending": 0,
                    "total_requests": n_req,
                    "success_requests": n_ok,
                    "error_requests": n_err,
                    "success_rate": round((n_ok / n_req) * 100.0, 1) if n_req > 0 else 100.0,
                    "avg_latency_ms": round(n_lat / n_req, 1) if n_req > 0 else 0.0,
                    "cu_burned_est": round(n_cu, 3),
                }
            )

        nodes_out.sort(key=lambda item: (-item["total_requests"], item["node_name"]))

        accounts = self.list_accounts()
        total_balance_cu = round(sum(float(a.balance_cu or 0.0) for a in accounts), 2)
        total_burn_rate = round(sum(float(a.usage_rate_cu_hr or 0.0) for a in accounts), 2)
        runway_hours = round(total_balance_cu / total_burn_rate, 1) if total_burn_rate > 0 else None
        online_nodes = sum(1 for n in all_nodes if n.status == "online")
        open_circuits = sum(1 for n in all_nodes if n.circuit_state == "open")
        half_open_circuits = sum(1 for n in all_nodes if n.circuit_state == "half_open")

        pool = {
            "total_balance_cu": total_balance_cu,
            "total_burn_rate_cu_hr": total_burn_rate,
            "estimated_runway_hours": runway_hours,
            "online_nodes": online_nodes,
            "total_nodes": len(all_nodes),
            "open_circuits": open_circuits,
            "half_open_circuits": half_open_circuits,
            "active_jobs": int(active_jobs_row["c"] or 0) if active_jobs_row else 0,
            "queued_tasks": int(queued_tasks_row["c"] or 0) if queued_tasks_row else 0,
        }

        return {
            "range": norm_range,
            "hours": hours,
            "totals": totals,
            "series": series,
            "models": models_out,
            "nodes": nodes_out,
            "pool": pool,
        }

    # ------------------------------------------------------------------
    # Custom Recipes CRUD (Schema v2 / Round 3 Studio)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_custom_recipe(row: sqlite3.Row) -> CustomRecipeRecord:
        return CustomRecipeRecord(
            id=row["id"],
            name=row["name"],
            short_description=row["short_description"] or "",
            description=row["description"] or "",
            backend_type=row["backend_type"] or "comfyui",
            category=row["category"] or "general",
            recommended_gpu=row["recommended_gpu"] or "L4",
            supported_gpus=_safe_json_loads(row["supported_gpus_json"], []),
            min_vram_gb=int(row["min_vram_gb"] or 16),
            disk_required_gb=int(row["disk_required_gb"] or 20),
            estimated_deploy_minutes=int(row["estimated_deploy_minutes"] or 5),
            estimated_cu_per_hr=float(row["estimated_cu_per_hr"] or 4.8),
            default_port=int(row["default_port"] or 8188),
            models=_safe_json_loads(row["models_json"], []),
            capabilities=_safe_json_loads(row["capabilities_json"], []),
            default_config=_safe_json_loads(row["default_config_json"], {}),
            setup_script=row["setup_script"],
            download_script=row["download_script"],
            start_script=row["start_script"],
            workflow_json=row["workflow_json"],
            workflow_bindings=_safe_json_loads(row["workflow_bindings_json"], {}),
            enabled=bool(row["enabled"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_custom_recipes(self, *, enabled_only: bool = False) -> List[CustomRecipeRecord]:
        where = "WHERE enabled = 1" if enabled_only else ""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM custom_recipes {where} ORDER BY created_at DESC"
                ).fetchall()
                return [self._row_to_custom_recipe(r) for r in rows]

    def get_custom_recipe(self, recipe_id: str) -> Optional[CustomRecipeRecord]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM custom_recipes WHERE id = ?", (recipe_id,)
                ).fetchone()
                return self._row_to_custom_recipe(row) if row else None

    def create_custom_recipe(
        self,
        data: Union[CustomRecipeCreate, Dict[str, Any]],
        *,
        recipe_id: Optional[str] = None,
    ) -> CustomRecipeRecord:
        payload = data.model_dump() if isinstance(data, CustomRecipeCreate) else dict(data)
        now = utc_now_iso()
        rid = recipe_id or payload.get("id") or f"custom-{uuid.uuid4().hex[:8]}"
        wf_raw = payload.get("workflow_json")
        wf_str = json.dumps(wf_raw, ensure_ascii=False) if isinstance(wf_raw, dict) else wf_raw

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO custom_recipes (
                        id, name, short_description, description, backend_type, category,
                        recommended_gpu, supported_gpus_json, min_vram_gb, disk_required_gb,
                        estimated_deploy_minutes, estimated_cu_per_hr, default_port,
                        models_json, capabilities_json, default_config_json,
                        setup_script, download_script, start_script,
                        workflow_json, workflow_bindings_json, enabled, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid,
                        payload["name"],
                        payload.get("short_description") or "",
                        payload.get("description") or "",
                        payload.get("backend_type") or "comfyui",
                        payload.get("category") or "general",
                        payload.get("recommended_gpu") or "L4",
                        json.dumps(payload.get("supported_gpus") or [], ensure_ascii=False),
                        int(payload.get("min_vram_gb", 16)),
                        int(payload.get("disk_required_gb", 20)),
                        int(payload.get("estimated_deploy_minutes", 5)),
                        float(payload.get("estimated_cu_per_hr", 4.8)),
                        int(payload.get("default_port", 8188)),
                        json.dumps(payload.get("models") or [], ensure_ascii=False),
                        json.dumps(payload.get("capabilities") or [], ensure_ascii=False),
                        json.dumps(payload.get("default_config") or {}, ensure_ascii=False),
                        payload.get("setup_script"),
                        payload.get("download_script"),
                        payload.get("start_script"),
                        wf_str,
                        json.dumps(payload.get("workflow_bindings") or {}, ensure_ascii=False),
                        1 if payload.get("enabled", True) else 0,
                        now,
                        now,
                    ),
                )
        rec = self.get_custom_recipe(rid)
        assert rec is not None
        return rec

    def update_custom_recipe(
        self, recipe_id: str, data: Union[CustomRecipeUpdate, Dict[str, Any]]
    ) -> Optional[CustomRecipeRecord]:
        payload = (
            data.model_dump(exclude_unset=True)
            if isinstance(data, CustomRecipeUpdate)
            else dict(data)
        )
        json_map = {
            "supported_gpus": "supported_gpus_json",
            "models": "models_json",
            "capabilities": "capabilities_json",
            "default_config": "default_config_json",
            "workflow_bindings": "workflow_bindings_json",
        }
        direct = {
            "name",
            "short_description",
            "description",
            "backend_type",
            "category",
            "recommended_gpu",
            "min_vram_gb",
            "disk_required_gb",
            "estimated_deploy_minutes",
            "estimated_cu_per_hr",
            "default_port",
            "setup_script",
            "download_script",
            "start_script",
        }
        cols: List[str] = []
        vals: List[Any] = []
        for k, v in payload.items():
            if k in json_map:
                cols.append(f"{json_map[k]} = ?")
                vals.append(json.dumps(v if v is not None else [], ensure_ascii=False))
            elif k == "workflow_json":
                cols.append("workflow_json = ?")
                vals.append(json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)
            elif k == "enabled" and v is not None:
                cols.append("enabled = ?")
                vals.append(1 if v else 0)
            elif k in direct:
                cols.append(f"{k} = ?")
                vals.append(v)
        if not cols:
            return self.get_custom_recipe(recipe_id)
        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(recipe_id)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    f"UPDATE custom_recipes SET {', '.join(cols)} WHERE id = ?", vals
                )
                if cur.rowcount == 0:
                    return None
        return self.get_custom_recipe(recipe_id)

    def delete_custom_recipe(self, recipe_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM custom_recipes WHERE id = ?", (recipe_id,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Model Hub Bookmarks & Recent Deploy History (independent table)
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_hub_bookmark_config(raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        clean: Dict[str, Any] = {}
        for k, v in raw.items():
            ks = str(k or "").strip()
            if not ks:
                continue
            low = ks.lower()
            if any(sec in low for sec in ("token", "secret", "password", "api_key")):
                continue
            clean[ks] = v
        return clean

    @staticmethod
    def _row_to_hub_bookmark(row: sqlite3.Row) -> HubBookmarkRecord:
        return HubBookmarkRecord(
            id=row["id"],
            source=row["source"] or "huggingface",
            repo_id=row["repo_id"],
            name=row["name"] or "",
            modality=row["modality"] or "text",
            runtime_id=row["runtime_id"],
            variant_id=row["variant_id"],
            preferred_gpu=row["preferred_gpu"],
            precision=row["precision"] or "auto",
            offload_mode=row["offload_mode"] or "auto",
            base_model_repo=row["base_model_repo"],
            lora_scale=float(row["lora_scale"] if row["lora_scale"] is not None else 0.85),
            config=_safe_json_loads(row["config_json"], {}),
            is_starred=bool(row["is_starred"]),
            deploy_count=int(row["deploy_count"] or 0),
            last_deployed_at=row["last_deployed_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_hub_bookmarks(
        self,
        *,
        starred_only: bool = False,
        recent_only: bool = False,
        limit: int = 100,
    ) -> List[HubBookmarkRecord]:
        clauses: List[str] = []
        if starred_only:
            clauses.append("is_starred = 1")
        if recent_only:
            clauses.append("(deploy_count > 0 OR last_deployed_at IS NOT NULL)")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(500, int(limit or 100)))
        sql = (
            f"SELECT * FROM hub_bookmarks {where_sql} "
            "ORDER BY is_starred DESC, COALESCE(last_deployed_at, '') DESC, updated_at DESC "
            "LIMIT ?"
        )
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(sql, (lim,)).fetchall()
                return [self._row_to_hub_bookmark(r) for r in rows]

    def get_hub_bookmark(self, bookmark_id: str) -> Optional[HubBookmarkRecord]:
        bid = (bookmark_id or "").strip()
        if not bid:
            return None
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM hub_bookmarks WHERE id = ?", (bid,)).fetchone()
                return self._row_to_hub_bookmark(row) if row else None

    def get_hub_bookmark_by_repo(self, source: str, repo_id: str) -> Optional[HubBookmarkRecord]:
        src = (source or "huggingface").strip().lower()
        rid = (repo_id or "").strip()
        if not rid:
            return None
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM hub_bookmarks WHERE source = ? AND repo_id = ?",
                    (src, rid),
                ).fetchone()
                return self._row_to_hub_bookmark(row) if row else None

    def upsert_hub_bookmark(
        self,
        data: Union[HubBookmarkCreate, Dict[str, Any]],
    ) -> HubBookmarkRecord:
        payload = (
            data.model_dump(exclude_unset=True)
            if isinstance(data, HubBookmarkCreate)
            else dict(data)
        )
        src = str(payload.get("source") or "huggingface").strip().lower() or "huggingface"
        rid = str(payload.get("repo_id") or "").strip()
        if not rid:
            raise ValueError("repo_id is required")

        now = utc_now_iso()
        req_id = str(payload.get("id") or "").strip() or None
        raw_gpu = payload.get("preferred_gpu")
        eff_gpu = str(raw_gpu).strip().upper() if raw_gpu else None
        raw_scale = payload.get("lora_scale")
        try:
            eff_scale = round(max(0.05, min(2.0, float(raw_scale))), 2) if raw_scale is not None else 0.85
        except (TypeError, ValueError):
            eff_scale = 0.85

        with self._lock:
            with self._connect() as conn:
                existing_row = None
                if req_id:
                    existing_row = conn.execute(
                        "SELECT * FROM hub_bookmarks WHERE id = ?", (req_id,)
                    ).fetchone()
                if existing_row is None:
                    existing_row = conn.execute(
                        "SELECT * FROM hub_bookmarks WHERE source = ? AND repo_id = ?",
                        (src, rid),
                    ).fetchone()

                if existing_row is not None:
                    existing = self._row_to_hub_bookmark(existing_row)
                    merged_cfg = dict(existing.config or {})
                    if "config" in payload and isinstance(payload["config"], dict):
                        merged_cfg.update(self._sanitize_hub_bookmark_config(payload["config"]))
                    new_name = (
                        str(payload["name"]).strip()
                        if payload.get("name") is not None and str(payload["name"]).strip()
                        else existing.name or rid.split("/")[-1]
                    )
                    new_mod = (
                        str(payload["modality"]).strip().lower()
                        if payload.get("modality")
                        else existing.modality
                    )
                    new_runtime = (
                        str(payload["runtime_id"]).strip() or None
                        if "runtime_id" in payload
                        else existing.runtime_id
                    )
                    new_variant = (
                        str(payload["variant_id"]).strip() or None
                        if "variant_id" in payload
                        else existing.variant_id
                    )
                    new_gpu = eff_gpu if "preferred_gpu" in payload else existing.preferred_gpu
                    new_prec = (
                        str(payload["precision"]).strip() or "auto"
                        if payload.get("precision")
                        else existing.precision
                    )
                    new_offload = (
                        str(payload["offload_mode"]).strip() or "auto"
                        if payload.get("offload_mode")
                        else existing.offload_mode
                    )
                    new_base = (
                        str(payload["base_model_repo"]).strip() or None
                        if "base_model_repo" in payload
                        else existing.base_model_repo
                    )
                    new_scale = eff_scale if "lora_scale" in payload else existing.lora_scale
                    new_starred = (
                        bool(payload["is_starred"])
                        if payload.get("is_starred") is not None
                        else existing.is_starred
                    )
                    conn.execute(
                        """
                        UPDATE hub_bookmarks
                        SET name = ?, modality = ?, runtime_id = ?, variant_id = ?,
                            preferred_gpu = ?, precision = ?, offload_mode = ?,
                            base_model_repo = ?, lora_scale = ?, config_json = ?,
                            is_starred = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            new_name,
                            new_mod,
                            new_runtime,
                            new_variant,
                            new_gpu,
                            new_prec,
                            new_offload,
                            new_base,
                            new_scale,
                            json.dumps(merged_cfg, ensure_ascii=False),
                            1 if new_starred else 0,
                            now,
                            existing.id,
                        ),
                    )
                    row = conn.execute(
                        "SELECT * FROM hub_bookmarks WHERE id = ?", (existing.id,)
                    ).fetchone()
                    assert row is not None
                    return self._row_to_hub_bookmark(row)

                bid = req_id or f"hb-{uuid.uuid4().hex[:10]}"
                starred_flag = bool(payload["is_starred"]) if payload.get("is_starred") is not None else True
                clean_cfg = self._sanitize_hub_bookmark_config(payload.get("config"))
                name_val = str(payload.get("name") or "").strip() or rid.split("/")[-1]
                mod_val = str(payload.get("modality") or "text").strip().lower() or "text"
                conn.execute(
                    """
                    INSERT INTO hub_bookmarks (
                        id, source, repo_id, name, modality, runtime_id, variant_id,
                        preferred_gpu, precision, offload_mode, base_model_repo, lora_scale,
                        config_json, is_starred, deploy_count, last_deployed_at,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bid,
                        src,
                        rid,
                        name_val,
                        mod_val,
                        str(payload["runtime_id"]).strip() if payload.get("runtime_id") else None,
                        str(payload["variant_id"]).strip() if payload.get("variant_id") else None,
                        eff_gpu,
                        str(payload.get("precision") or "auto").strip() or "auto",
                        str(payload.get("offload_mode") or "auto").strip() or "auto",
                        str(payload["base_model_repo"]).strip() if payload.get("base_model_repo") else None,
                        eff_scale,
                        json.dumps(clean_cfg, ensure_ascii=False),
                        1 if starred_flag else 0,
                        0,
                        None,
                        now,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM hub_bookmarks WHERE id = ?", (bid,)).fetchone()
                assert row is not None
                return self._row_to_hub_bookmark(row)

    def record_hub_deploy_history(
        self,
        *,
        source: str,
        repo_id: str,
        name: str = "",
        modality: str = "text",
        runtime_id: Optional[str] = None,
        variant_id: Optional[str] = None,
        preferred_gpu: Optional[str] = None,
        precision: str = "auto",
        offload_mode: str = "auto",
        base_model_repo: Optional[str] = None,
        lora_scale: float = 0.85,
        config: Optional[Dict[str, Any]] = None,
    ) -> HubBookmarkRecord:
        """Auto-record or increment a Model Hub deployment entry while strictly preserving `is_starred`."""
        src = (source or "huggingface").strip().lower() or "huggingface"
        rid = (repo_id or "").strip()
        if not rid:
            raise ValueError("repo_id is required")

        now = utc_now_iso()
        eff_gpu = (preferred_gpu or "").strip().upper() or None
        clean_cfg = self._sanitize_hub_bookmark_config(config)
        try:
            eff_scale = round(max(0.05, min(2.0, float(lora_scale))), 2)
        except (TypeError, ValueError):
            eff_scale = 0.85

        with self._lock:
            with self._connect() as conn:
                existing_row = conn.execute(
                    "SELECT * FROM hub_bookmarks WHERE source = ? AND repo_id = ?",
                    (src, rid),
                ).fetchone()
                if existing_row is not None:
                    existing = self._row_to_hub_bookmark(existing_row)
                    merged_cfg = dict(existing.config or {})
                    merged_cfg.update(clean_cfg)
                    conn.execute(
                        """
                        UPDATE hub_bookmarks
                        SET name = ?, modality = ?, runtime_id = ?, variant_id = ?,
                            preferred_gpu = ?, precision = ?, offload_mode = ?,
                            base_model_repo = ?, lora_scale = ?, config_json = ?,
                            deploy_count = ?, last_deployed_at = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            (name or "").strip() or existing.name or rid.split("/")[-1],
                            (modality or "").strip().lower() or existing.modality,
                            (runtime_id or "").strip() or existing.runtime_id,
                            (variant_id or "").strip() or existing.variant_id,
                            eff_gpu or existing.preferred_gpu,
                            (precision or "").strip() or existing.precision,
                            (offload_mode or "").strip() or existing.offload_mode,
                            (base_model_repo or "").strip() or existing.base_model_repo,
                            eff_scale,
                            json.dumps(merged_cfg, ensure_ascii=False),
                            int(existing.deploy_count or 0) + 1,
                            now,
                            now,
                            existing.id,
                        ),
                    )
                    row = conn.execute(
                        "SELECT * FROM hub_bookmarks WHERE id = ?", (existing.id,)
                    ).fetchone()
                    assert row is not None
                    return self._row_to_hub_bookmark(row)

                bid = f"hb-{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO hub_bookmarks (
                        id, source, repo_id, name, modality, runtime_id, variant_id,
                        preferred_gpu, precision, offload_mode, base_model_repo, lora_scale,
                        config_json, is_starred, deploy_count, last_deployed_at,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bid,
                        src,
                        rid,
                        (name or "").strip() or rid.split("/")[-1],
                        (modality or "text").strip().lower() or "text",
                        (runtime_id or "").strip() or None,
                        (variant_id or "").strip() or None,
                        eff_gpu,
                        (precision or "auto").strip() or "auto",
                        (offload_mode or "auto").strip() or "auto",
                        (base_model_repo or "").strip() or None,
                        eff_scale,
                        json.dumps(clean_cfg, ensure_ascii=False),
                        0,
                        1,
                        now,
                        now,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM hub_bookmarks WHERE id = ?", (bid,)).fetchone()
                assert row is not None
                return self._row_to_hub_bookmark(row)

    def delete_hub_bookmark(self, bookmark_id: str) -> bool:
        bid = (bookmark_id or "").strip()
        if not bid:
            return False
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM hub_bookmarks WHERE id = ?", (bid,))
                return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Settings CRUD
    # ------------------------------------------------------------------

    def get_settings(self) -> GatewaySettings:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
                raw: Dict[str, Any] = {}
                for r in rows:
                    raw[r["key"]] = _safe_json_loads(r["value_json"], None)
        defaults = GatewaySettings(proxy_url=_detect_system_proxy()).model_dump()
        merged = {**defaults, **{k: v for k, v in raw.items() if k in defaults}}
        if "proxy_url" not in raw:
            merged["proxy_url"] = _detect_system_proxy()
        elif isinstance(raw.get("proxy_url"), str):
            merged["proxy_url"] = raw["proxy_url"].strip() or None
        return GatewaySettings.model_validate(merged)

    def update_settings(self, data: Union[SettingsUpdate, Dict[str, Any]]) -> GatewaySettings:
        payload = (
            data.model_dump(exclude_unset=True)
            if isinstance(data, SettingsUpdate)
            else dict(data)
        )
        valid_keys = set(GatewaySettings.model_fields.keys())
        now = utc_now_iso()
        with self._lock:
            with self._connect() as conn:
                for k, v in payload.items():
                    if k not in valid_keys:
                        continue
                    if k == "proxy_url" and isinstance(v, str):
                        v = v.strip()
                    conn.execute(
                        """
                        INSERT INTO settings (key, value_json, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                        """,
                        (k, json.dumps(v), now),
                    )
        return self.get_settings()


_db_instance: Optional[Database] = None


def get_db() -> Database:
    global _db_instance
    if _db_instance is None:
        _db_instance = Database()
    return _db_instance


def set_db(instance: Database) -> Database:
    """Replace the global Database instance (useful for isolated unit tests)."""
    global _db_instance
    _db_instance = instance
    return instance


def init_db(
    db_path: Optional[Union[str, Path]] = None,
    *,
    auto_seed: bool = True,
    detect_cli: bool = True,
    outputs_dir: Optional[Path] = None,
) -> Database:
    """Initialize (or re-initialize) the global Database and optionally seed defaults."""
    global _db_instance
    _db_instance = Database(db_path=db_path)
    if auto_seed:
        _db_instance.seed_defaults(detect_cli=detect_cli, outputs_dir=outputs_dir)
    return _db_instance
