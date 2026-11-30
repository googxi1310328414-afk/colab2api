"""Round 1 Automated QA Verification Suite for Colab2API.

Covers every gate item in docs/AUDIT_PASS2_ROADMAP.md §3.1.3 and Linux-server
requirements:
- SQLite Schema v2 additive migrations (fresh DB, synthetic v1->v2 DB, and a
  temp copy of real data/colab2api.db with zero data loss).
- Per-account OAuthVault isolation (2+ accounts, zero OS keyring mutation,
  headless-Linux keyring unavailability handling, PKCE code_verifier round-trip,
  expired token auto-refresh + atomic persist, JSON import/export, ADC isolation,
  loopback-bypass proxy handling).
- Python-native ColabEngine & ColabManager (G4/L4/TPU omits Shape.HIGH_RAM,
  proxy JWT auto-refresh + preemption detection, non-blocking drivefs_hook
  headless success=true AND consent pause success=false -> confirm_drive_consent,
  non-destructive refresh_tunnel scripts, Ed25519 SSH keygen + cross-platform
  ssh_bridge, remote exec/files/restart-kernel/colab-url/ssh-info, live SSE
  /logs/stream, and subprocess streaming hard-deadline timeout).
- Security & Reverse-Proxy hardening (external/bare x-colab2api-playground: 1
  blocked with HTTP 401, X-Playground-Token works locally and remotely,
  X-Forwarded-* and default_public_base_url resolution, comfy_client canonical
  graph + proxy/bearer forwarding).

STRICT COST RULE: NEVER allocates real Google Colab GPU VMs. All Google/Colab
REST, WebSocket, Runtime, and Contents calls are fully mocked.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

from colab2api import DEFAULT_DB_PATH as REAL_DB_PATH
from colab2api import colab_engine as ce_mod
from colab2api import colab_manager as cm_mod
from colab2api import comfy_client
from colab2api import recipes as recipes_mod
from colab2api import ssh_bridge
from colab2api.colab_engine import (
    MAX_UPLOAD_BYTES,
    ColabEngine,
    build_colab_connect_url,
    resolve_colab_runtime_options,
    set_colab_engine,
)
from colab2api.colab_manager import (
    ColabManager,
    _run_subprocess_streaming_sync,
    set_colab_manager,
)
from colab2api.db import SCHEMA_VERSION, Database, set_db
from colab2api.oauth_vault import (
    KeyringUnavailableError,
    LoopbackBypassAuthorizedSession,
    OAuthVault,
    REMOTE_REDIRECT_URI,
    ReauthRequiredError,
    set_oauth_vault,
)
from colab2api.router import GatewayRouter, set_router
from colab2api.schemas import (
    AccountCreate,
    AccountUpdate,
    ApiKeyCreate,
    ApiKeyUpdate,
    CustomRecipeCreate,
    GroupCreate,
    ModelMappingCreate,
    NodeUpdate,
    TaskCreate,
    WebhookCreate,
)
from main import create_app
from tests._local_client import local_test_client
from tests.test_gateway import FAKE_PNG_BYTES, _MockUpstreamServer


def _make_authorized_user_dict(
    *,
    token: str = "ya29.mock-access-token",
    refresh_token: str = "1//mock-refresh-token",
    client_id: str = "764086051850-mock.apps.googleusercontent.com",
    client_secret: str = "mock-client-secret",
    expiry_dt: Optional[datetime] = None,
    email: Optional[str] = None,
) -> Dict[str, Any]:
    exp = expiry_dt or (datetime.now(timezone.utc) + timedelta(hours=1))
    data: Dict[str, Any] = {
        "token": token,
        "refresh_token": refresh_token,
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": client_id,
        "client_secret": client_secret,
        "scopes": [
            "openid",
            "https://www.googleapis.com/auth/userinfo.email",
            "https://www.googleapis.com/auth/colaboratory",
        ],
        "expiry": exp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if email:
        data["email"] = email
    return data


def _make_mock_assignment(
    endpoint: str,
    *,
    token: str = "jwt-fresh-token",
    url: str = "https://mock-proxy.prod.colab.googleusercontent.com",
    expires_in_sec: int = 3600,
    accelerator: str = "G4",
    variant: str = "GPU",
    shape: str = "STANDARD",
) -> types.SimpleNamespace:
    exp_dt = datetime.now(timezone.utc) + timedelta(seconds=expires_in_sec)
    proxy_info = types.SimpleNamespace(
        token=token,
        url=url,
        token_expires_in_seconds=expires_in_sec,
        expires_at=lambda _dt=exp_dt: _dt,
    )
    return types.SimpleNamespace(
        endpoint=endpoint,
        accelerator=types.SimpleNamespace(value=accelerator, name=accelerator),
        variant=types.SimpleNamespace(value=variant, name=variant),
        machine_shape=types.SimpleNamespace(value=shape, name=shape),
        runtime_proxy_info=proxy_info,
    )


def _table_columns(db_path: Path, table: str) -> set:
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    return cols


def _table_names(db_path: Path) -> set:
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    return names


EXPECTED_V2_NEW_TABLES = {
    "schema_migrations",
    "groups",
    "model_mappings",
    "tasks",
    "webhooks",
    "metrics_hourly",
    "custom_recipes",
}

EXPECTED_ACCOUNT_V2_COLS = {
    "token_vault_path",
    "token_expires_at",
    "token_scopes_json",
    "proxy_url",
    "cu_alert_threshold",
    "group_id",
    "weight",
    "cooldown_until",
}

EXPECTED_NODE_V2_COLS = {
    "weight",
    "max_concurrency",
    "group_id",
    "tags_json",
    "tunnel_mode",
    "proxy_url",
    "proxy_token_expires_at",
    "drive_cache_enabled",
    "circuit_state",
    "cooldown_until",
    "wake_on_demand",
    "pending_drive_auth_url",
}

EXPECTED_API_KEY_V2_COLS = {
    "rpm_limit",
    "max_concurrency",
    "expires_at",
    "allow_ips_json",
    "group_id",
}


# ===========================================================================
# 1. Schema v2 Additive Migration Tests
# ===========================================================================


class TestSchemaV2MigrationAndPersistence(unittest.TestCase):
    """Verify Schema v2 additive migrations on fresh, v1, and real DB copies."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_fresh_db_schema_v2_tables_seeds_and_crud(self) -> None:
        db_path = self.tmp_path / "fresh_v2.db"
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)

        db = Database(db_path)
        db.seed_defaults(detect_cli=False, outputs_dir=out_dir)

        self.assertEqual(db.get_schema_version(), SCHEMA_VERSION)
        self.assertGreaterEqual(db.get_schema_version(), 2)
        tables = _table_names(db_path)
        self.assertTrue(EXPECTED_V2_NEW_TABLES.issubset(tables))
        self.assertTrue(EXPECTED_ACCOUNT_V2_COLS.issubset(_table_columns(db_path, "accounts")))
        self.assertTrue(EXPECTED_NODE_V2_COLS.issubset(_table_columns(db_path, "nodes")))
        self.assertTrue(EXPECTED_API_KEY_V2_COLS.issubset(_table_columns(db_path, "api_keys")))

        # Default group & starter model mappings seeded
        default_grp = db.get_group("default")
        self.assertIsNotNone(default_grp)
        mappings = db.list_model_mappings()
        alias_map = {m.alias: m.target_model for m in mappings}
        self.assertEqual(alias_map.get("dall-e-3"), "qwen-image-2.1-turbo")
        self.assertEqual(alias_map.get("sora-2"), "minimax-h3")

        # CRUD on v2 tables & extended columns
        grp = db.create_group(GroupCreate(name="gpu-prod", routing_strategy="weighted-priority", priority=20))
        self.assertEqual(grp.routing_strategy, "weighted-priority")

        mm = db.create_model_mapping(
            ModelMappingCreate(alias="gpt-image-1", target_model="qwen-image-2.1", priority=15)
        )
        self.assertEqual(mm.alias, "gpt-image-1")

        task = db.create_task(
            TaskCreate(task_type="image", model="qwen-image-2.1-turbo", payload={"prompt": "hi"})
        )
        self.assertEqual(task.status, "queued")

        wh = db.create_webhook(
            WebhookCreate(name="Ops Alert", provider="feishu", url="https://open.feishu.cn/hook/mock", events=["circuit_open"])
        )
        self.assertEqual(wh.provider, "feishu")

        cr = db.create_custom_recipe(
            CustomRecipeCreate(id="custom-flux", name="Custom Flux", recommended_gpu="L4", models=["flux-custom"])
        )
        self.assertEqual(cr.id, "custom-flux")

        # Extended node & key fields
        node = db.create_node(
            {
                "name": "v2-node",
                "source": "manual",
                "public_url": "http://127.0.0.1:8189",
                "weight": 250,
                "max_concurrency": 3,
                "tags": ["fast", "eu"],
                "wake_on_demand": True,
            }
        )
        upd = db.update_node(node.id, base_url="http://127.0.0.1:8190/", weight=300, tags=["prod"])
        assert upd is not None
        self.assertEqual(upd.public_url, "http://127.0.0.1:8190")
        self.assertEqual(upd.weight, 300)
        self.assertEqual(upd.tags, ["prod"])

        key = db.create_api_key(
            ApiKeyCreate(
                name="GovKey",
                rpm_limit=30,
                max_concurrency=2,
                allow_ips=["10.0.0.0/8"],
                group_id=grp.id,
            )
        )
        self.assertEqual(key.rpm_limit, 30)
        self.assertEqual(key.max_concurrency, 2)
        self.assertEqual(key.allow_ips, ["10.0.0.0/8"])
        upd_k = db.update_api_key(key.id, ApiKeyUpdate(rpm_limit=60, allow_ips=["127.0.0.1"]))
        assert upd_k is not None
        self.assertEqual(upd_k.rpm_limit, 60)
        self.assertEqual(upd_k.allow_ips, ["127.0.0.1"])

        # Settings v2 defaults
        st = db.get_settings()
        self.assertTrue(st.allow_playground_bypass)
        st2 = db.update_settings({"allow_playground_bypass": False, "proxy_url": "http://127.0.0.1:7890"})
        self.assertFalse(st2.allow_playground_bypass)
        self.assertEqual(st2.proxy_url, "http://127.0.0.1:7890")

    def test_synthetic_v1_db_upgrades_cleanly_to_v2_without_data_loss(self) -> None:
        v1_path = self.tmp_path / "legacy_v1.db"
        now = "2026-11-28T10:00:00Z"
        con = sqlite3.connect(str(v1_path))
        try:
            con.executescript(
                """
                CREATE TABLE accounts (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL DEFAULT '',
                    auth_provider TEXT NOT NULL DEFAULT 'oauth2',
                    oauth_config_path TEXT,
                    adc_credentials_path TEXT,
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
                CREATE TABLE nodes (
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
                CREATE TABLE api_keys (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key TEXT NOT NULL UNIQUE,
                    key_prefix TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    allowed_models_json TEXT NOT NULL DEFAULT '[]',
                    quota_limit INTEGER,
                    quota_used INTEGER NOT NULL DEFAULT 0,
                    total_requests INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT '',
                    last_used_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE jobs (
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
                CREATE TABLE request_logs (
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
                CREATE TABLE settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            con.execute(
                "INSERT INTO accounts (id, name, email, balance_cu, is_default, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 1, ?, ?)",
                ("acc-legacy", "Legacy Acc", "legacy@example.com", 512.5, now, now),
            )
            con.execute(
                "INSERT INTO api_keys (id, name, key, key_prefix, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("key-legacy", "Legacy Key", "sk-legacy-1234567890", "sk-legac...7890", now, now),
            )
            con.execute(
                "INSERT INTO jobs (id, job_type, model, status, prompt, filename, video_url, created_at, updated_at) "
                "VALUES (?, 'video', 'minimax-h3', 'completed', 'waves', 'sample.mp4', '/media/sample.mp4', ?, ?)",
                ("job-legacy-1", now, now),
            )
            con.commit()
        finally:
            con.close()

        # Verify it genuinely starts without v2 columns/tables
        self.assertNotIn("groups", _table_names(v1_path))
        self.assertNotIn("token_vault_path", _table_columns(v1_path, "accounts"))

        # Run additive migration via Database()
        db = Database(v1_path)
        self.assertEqual(db.get_schema_version(), SCHEMA_VERSION)
        self.assertTrue(EXPECTED_V2_NEW_TABLES.issubset(_table_names(v1_path)))
        self.assertTrue(EXPECTED_ACCOUNT_V2_COLS.issubset(_table_columns(v1_path, "accounts")))
        self.assertTrue(EXPECTED_NODE_V2_COLS.issubset(_table_columns(v1_path, "nodes")))
        self.assertTrue(EXPECTED_API_KEY_V2_COLS.issubset(_table_columns(v1_path, "api_keys")))

        # Zero data loss verification
        acc = db.get_account("acc-legacy")
        assert acc is not None
        self.assertEqual(acc.email, "legacy@example.com")
        self.assertAlmostEqual(acc.balance_cu or 0.0, 512.5)
        self.assertEqual(acc.group_id, "default")
        self.assertEqual(acc.weight, 100)

        key = db.get_api_key("key-legacy")
        assert key is not None
        self.assertEqual(key.key, "sk-legacy-1234567890")
        self.assertEqual(key.rpm_limit, 0)

        job = db.get_job("job-legacy-1")
        assert job is not None
        self.assertEqual(job.filename, "sample.mp4")

        # Re-initializing Database on already-migrated DB must be 100% idempotent
        db2 = Database(v1_path)
        self.assertEqual(db2.get_schema_version(), SCHEMA_VERSION)
        self.assertEqual(len(db2.list_accounts()), 1)
        self.assertEqual(len(db2.list_api_keys()), 1)
        self.assertEqual(len(db2.list_jobs()), 1)

    def test_real_workspace_db_copy_migration_zero_data_loss(self) -> None:
        if not REAL_DB_PATH.exists():
            self.skipTest(f"Real workspace DB not present at {REAL_DB_PATH}")

        copy_path = self.tmp_path / "real_copy.db"
        shutil.copy2(REAL_DB_PATH, copy_path)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{REAL_DB_PATH}{suffix}")
            if sidecar.exists():
                shutil.copy2(sidecar, Path(f"{copy_path}{suffix}"))

        # Snapshot pre-migration counts and IDs directly via sqlite3
        pre_counts: Dict[str, int] = {}
        pre_job_ids: List[str] = []
        pre_key_secrets: List[str] = []
        with contextlib.closing(sqlite3.connect(str(copy_path))) as con:
            existing_tables = {
                r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            for tbl in ("accounts", "nodes", "api_keys", "jobs", "request_logs"):
                if tbl in existing_tables:
                    pre_counts[tbl] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            if "jobs" in existing_tables:
                pre_job_ids = [r[0] for r in con.execute("SELECT id FROM jobs ORDER BY id").fetchall()]
            if "api_keys" in existing_tables:
                pre_key_secrets = [r[0] for r in con.execute("SELECT key FROM api_keys ORDER BY id").fetchall()]

        # Migrate temp copy with Database()
        db = Database(copy_path)
        self.assertEqual(db.get_schema_version(), SCHEMA_VERSION)
        self.assertTrue(EXPECTED_V2_NEW_TABLES.issubset(_table_names(copy_path)))
        self.assertTrue(EXPECTED_ACCOUNT_V2_COLS.issubset(_table_columns(copy_path, "accounts")))
        self.assertTrue(EXPECTED_NODE_V2_COLS.issubset(_table_columns(copy_path, "nodes")))
        self.assertTrue(EXPECTED_API_KEY_V2_COLS.issubset(_table_columns(copy_path, "api_keys")))

        # Confirm zero data loss across every existing table
        self.assertEqual(len(db.list_accounts()), pre_counts.get("accounts", 0))
        self.assertEqual(len(db.list_nodes()), pre_counts.get("nodes", 0))
        self.assertEqual(len(db.list_api_keys()), pre_counts.get("api_keys", 0))
        self.assertEqual(len(db.list_jobs(limit=500)), pre_counts.get("jobs", 0))
        _, post_log_total = db.list_request_logs(limit=500)
        self.assertEqual(post_log_total, pre_counts.get("request_logs", 0))

        post_job_ids = sorted(j.id for j in db.list_jobs(limit=500))
        self.assertEqual(post_job_ids, pre_job_ids)
        post_key_secrets = sorted(k.key for k in db.list_api_keys())
        self.assertEqual(post_key_secrets, sorted(pre_key_secrets))


# ===========================================================================
# 2. OAuthVault Multi-Account Isolation, PKCE, Refresh & Headless Linux Tests
# ===========================================================================


class TestOAuthVaultIsolationAndPKCE(unittest.TestCase):
    """Tests OAuthVault multi-account isolation, PKCE flow, refresh, and keyring safety."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.creds_dir = self.tmp_path / "credentials"
        self.vault = OAuthVault(credentials_dir=self.creds_dir)
        self.db = Database(self.tmp_path / "vault_test.db")
        self.db.seed_defaults(detect_cli=False, outputs_dir=self.tmp_path / "outputs")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_two_isolated_accounts_json_import_export_never_mutates_keyring(self) -> None:
        def _forbid_keyring_write(*_args, **_kwargs):
            raise AssertionError("OAuthVault MUST NEVER write or delete global OS keyring!")

        fake_keyring = types.SimpleNamespace(
            set_password=_forbid_keyring_write,
            delete_password=_forbid_keyring_write,
            get_password=MagicMock(return_value=None),
            get_keyring=MagicMock(),
        )

        with patch.dict(sys.modules, {"keyring": fake_keyring}):
            c1 = _make_authorized_user_dict(
                token="ya29.account-one-token",
                refresh_token="1//refresh-alpha",
                email="alpha@example.com",
            )
            c2 = _make_authorized_user_dict(
                token="ya29.account-two-token",
                refresh_token="1//refresh-beta",
                email="beta@example.com",
            )

            r1 = self.vault.import_from_json(c1, account_id="acc-alpha", probe_tokeninfo=False)
            r2 = self.vault.import_from_json(json.dumps(c2), account_id="acc-beta", probe_tokeninfo=False)

            p1 = Path(r1["token_vault_path"])
            p2 = Path(r2["token_vault_path"])
            self.assertNotEqual(p1, p2)
            self.assertTrue(p1.is_file())
            self.assertTrue(p2.is_file())
            self.assertEqual(p1.name, "acc-alpha.json")
            self.assertEqual(p2.name, "acc-beta.json")

            exp1 = self.vault.export_account_json("acc-alpha")
            exp2 = self.vault.export_account_json("acc-beta")
            self.assertEqual(exp1["token"], "ya29.account-one-token")
            self.assertEqual(exp1["refresh_token"], "1//refresh-alpha")
            self.assertEqual(exp2["token"], "ya29.account-two-token")
            self.assertEqual(exp2["refresh_token"], "1//refresh-beta")

            # Deleting account 1 must leave account 2 untouched
            self.assertTrue(self.vault.delete_credentials("acc-alpha"))
            self.assertFalse(p1.exists())
            self.assertTrue(p2.exists())
            self.assertEqual(self.vault.export_account_json("acc-beta")["token"], "ya29.account-two-token")

    def test_pkce_code_verifier_roundtrip_and_state_replay_rejected(self) -> None:
        start = self.vault.start_oauth_flow(mode="remote", account_id="acc-pkce")
        state = start["state"]
        self.assertEqual(start["redirect_uri"], REMOTE_REDIRECT_URI)
        self.assertIn("code_challenge=", start["auth_url"])
        self.assertIn("token_usage=remote", start["auth_url"])

        # Inspect cached InstalledAppFlow and verify PKCE code_verifier is preserved
        pending = self.vault._pending_flows.get(state)
        self.assertIsNotNone(pending)
        assert pending is not None
        original_flow = pending.flow
        original_verifier = getattr(original_flow, "code_verifier", None)
        self.assertTrue(original_verifier, "google-auth-oauthlib must generate a PKCE code_verifier")

        captured: Dict[str, Any] = {}
        future_exp = datetime.now(timezone.utc) + timedelta(hours=1)
        mock_creds_dict = _make_authorized_user_dict(
            token="ya29.pkce-exchanged",
            refresh_token="1//pkce-refresh",
            expiry_dt=future_exp,
        )

        from google.oauth2.credentials import Credentials

        exchanged_creds = Credentials.from_authorized_user_info(mock_creds_dict)
        exchanged_creds.expiry = future_exp.replace(tzinfo=None)

        def _fake_fetch(*, code: str = "", **_kw):
            captured["code"] = code
            captured["verifier"] = original_flow.code_verifier
            return {"access_token": exchanged_creds.token}

        with patch.object(original_flow, "fetch_token", side_effect=_fake_fetch), patch.object(
            type(original_flow), "credentials", new_callable=lambda: property(lambda _s: exchanged_creds)
        ), patch.object(
            self.vault,
            "fetch_token_info",
            return_value={
                "email": "pkce-user@example.com",
                "scopes": ["openid", "https://www.googleapis.com/auth/colaboratory"],
                "expires_at": future_exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        ):
            # Also verify URL paste extraction (?code=...)
            done = self.vault.complete_oauth_flow(
                state,
                f"{REMOTE_REDIRECT_URI}?code=4/0MOCK_AUTH_CODE_XYZ&scope=openid",
            )

        self.assertEqual(captured["code"], "4/0MOCK_AUTH_CODE_XYZ")
        self.assertEqual(captured["verifier"], original_verifier)
        self.assertEqual(done["email"], "pkce-user@example.com")
        self.assertTrue(Path(done["token_vault_path"]).is_file())
        self.assertEqual(
            self.vault.export_account_json("acc-pkce")["refresh_token"],
            "1//pkce-refresh",
        )

        # State must be single-use (replay raises ValueError)
        with self.assertRaises(ValueError):
            self.vault.complete_oauth_flow(state, "4/0REPLAY")

    def test_expired_token_auto_refresh_and_atomic_persist(self) -> None:
        past_exp = datetime.now(timezone.utc) - timedelta(minutes=10)
        future_exp = datetime.now(timezone.utc) + timedelta(hours=1)
        expired_payload = _make_authorized_user_dict(
            token="ya29.expired-old-token",
            refresh_token="1//valid-refresh",
            expiry_dt=past_exp,
        )
        vault_path = self.vault.save_credentials("acc-exp", expired_payload)
        acc = self.db.create_account(
            AccountCreate(name="Expiring Acc", email="exp@example.com"),
            account_id="acc-exp",
            token_vault_path=str(vault_path),
            token_expires_at=past_exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        self.assertEqual(self.vault.get_token_status(acc), "expired")

        def _mock_refresh(creds_self, _request):
            creds_self.token = "ya29.freshly-refreshed-token"
            creds_self.expiry = future_exp.replace(tzinfo=None)

        from google.oauth2.credentials import Credentials

        with patch.object(Credentials, "refresh", autospec=True, side_effect=_mock_refresh):
            creds = self.vault.get_credentials(acc, db=self.db)

        self.assertEqual(creds.token, "ya29.freshly-refreshed-token")
        # Persisted atomically to disk
        persisted = json.loads(vault_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["token"], "ya29.freshly-refreshed-token")
        # DB metadata updated & status now valid
        acc_after = self.db.get_account("acc-exp")
        assert acc_after is not None
        self.assertEqual(self.vault.get_token_status(acc_after), "valid")

        # Simulate revoked refresh_token -> ReauthRequiredError & reauth_required status
        expired_again = _make_authorized_user_dict(
            token="ya29.stale",
            refresh_token="1//revoked",
            expiry_dt=past_exp,
        )
        self.vault.save_credentials("acc-exp", expired_again)
        acc_rev = self.db.update_account("acc-exp", token_expires_at=past_exp.strftime("%Y-%m-%dT%H:%M:%SZ"))
        assert acc_rev is not None
        with patch.object(Credentials, "refresh", autospec=True, side_effect=RuntimeError("invalid_grant: Token has been expired or revoked")):
            with self.assertRaises(ReauthRequiredError):
                self.vault.get_credentials(acc_rev, db=self.db)
        acc_err = self.db.get_account("acc-exp")
        assert acc_err is not None
        self.assertEqual(self.vault.get_token_status(acc_err), "reauth_required")

    def test_headless_linux_keyring_unavailable_adc_isolation_and_loopback_proxy(self) -> None:
        # 1. Headless Linux FailKeyring -> graceful KeyringUnavailableError
        class _FailKeyring:
            pass

        _FailKeyring.__module__ = "keyring.backends.fail"
        fake_fail_mod = types.SimpleNamespace(
            get_keyring=lambda: _FailKeyring(),
            get_password=MagicMock(side_effect=RuntimeError("No D-Bus session")),
        )
        with patch.dict(sys.modules, {"keyring": fake_fail_mod}):
            ok, reason = self.vault.is_keyring_available()
            self.assertFalse(ok)
            self.assertIn("headless", (reason or "").lower())
            with self.assertRaises(KeyringUnavailableError):
                self.vault.import_from_keyring(account_id="acc-hl")

        # 2. ADC loading via load_credentials_from_file does NOT mutate os.environ
        adc_file = self.tmp_path / "adc_sa.json"
        adc_file.write_text(json.dumps({"type": "authorized_user"}), encoding="utf-8")
        adc_acc = self.db.create_account(
            AccountCreate(
                name="ADC Account",
                email="sa@example.iam.gserviceaccount.com",
                auth_provider="adc",
                adc_credentials_path=str(adc_file),
            ),
            account_id="acc-adc",
        )
        fake_adc_creds = MagicMock(valid=True, expiry=None, requires_scopes=False)
        env_before = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        with patch("colab2api.oauth_vault.google.auth.load_credentials_from_file", return_value=(fake_adc_creds, "proj")) as m_load:
            loaded = self.vault.get_credentials(adc_acc, auto_refresh=False)
        self.assertIs(loaded, fake_adc_creds)
        m_load.assert_called_once()
        self.assertEqual(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"), env_before)

        # 3. LoopbackBypassAuthorizedSession honors proxy externally, bypasses loopback
        sess = LoopbackBypassAuthorizedSession(fake_adc_creds, proxy_url="http://127.0.0.1:7890")
        try:
            ext_cfg = sess.merge_environment_settings(
                "https://colab.research.google.com/tun/m/assignments", sess.proxies, False, True, None
            )
            self.assertEqual(ext_cfg["proxies"].get("https"), "http://127.0.0.1:7890")
            loc_cfg = sess.merge_environment_settings(
                "http://127.0.0.1:8188/system_stats", sess.proxies, False, True, None
            )
            self.assertEqual(loc_cfg["proxies"], {})
            loc2_cfg = sess.merge_environment_settings(
                "http://localhost:7860/health", sess.proxies, False, True, None
            )
            self.assertEqual(loc2_cfg["proxies"], {})
        finally:
            sess.close()


# ===========================================================================
# 3. ColabEngine, ColabManager, Drive Hook, Tunnel Refresh & SSH Tests
# ===========================================================================


class TestColabEngineAndManager(unittest.IsolatedAsyncioTestCase):
    """Tests ColabEngine/ColabManager Python SDK behavior with all network calls mocked."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db = Database(self.tmp_path / "engine.db")
        self.db.seed_defaults(detect_cli=False, outputs_dir=self.tmp_path / "outputs")
        self.vault = OAuthVault(credentials_dir=self.tmp_path / "credentials")
        self.ssh_dir = self.tmp_path / "ssh"
        self.sessions_dir = self.tmp_path / "sessions"
        self.scripts_dir = self.tmp_path / "scripts"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.scripts_dir.mkdir(parents=True, exist_ok=True)

        self.engine = ColabEngine(vault=self.vault, db=self.db, ssh_dir=self.ssh_dir)
        self.mgr = ColabManager(db=self.db, engine=self.engine, vault=self.vault, colab_bin="colab")

        # Seed a vaulted account so ColabManager uses ColabEngine cleanly
        vpath = self.vault.save_credentials("acc-default", _make_authorized_user_dict(email="test@example.com"))
        self.account = self.db.update_account(
            "acc-default",
            email="test@example.com",
            token_vault_path=str(vpath),
            token_expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        assert self.account is not None

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_g4_l4_tpu_omit_high_ram_shape_while_a100_t4_honor_it(self) -> None:
        from colab_cli.client import Shape

        for tier in ("G4", "L4", "H100", "V5E1", "V6E1"):
            variant, accel, shape = resolve_colab_runtime_options(tier, high_mem=True)
            self.assertIsNone(shape, f"{tier} MUST omit Shape.HIGH_RAM")

            mock_client = MagicMock()
            mock_client.assign.return_value = _make_mock_assignment(f"m-s-{tier.lower()}", accelerator=tier)
            with patch.object(self.engine, "build_client", return_value=mock_client):
                sess = self.engine.assign_runtime(
                    self.account,
                    tier,
                    high_mem=True,
                    session_name=f"sess-{tier.lower()}",
                    config_path=str(self.sessions_dir / f"{tier.lower()}.json"),
                )
            _, kwargs = mock_client.assign.call_args
            self.assertIsNone(kwargs["shape"], f"Client.assign must pass shape=None for {tier}")
            self.assertEqual(sess.endpoint, f"m-s-{tier.lower()}")

        # A100 / T4 / CPU honor high_mem=True -> Shape.HIGH_RAM
        for tier in ("A100", "T4", "CPU"):
            _, _, shape_hi = resolve_colab_runtime_options(tier, high_mem=True)
            self.assertEqual(shape_hi, Shape.HIGH_RAM)
            _, _, shape_lo = resolve_colab_runtime_options(tier, high_mem=False)
            self.assertIsNone(shape_lo)

    async def test_proxy_jwt_refresh_updates_db_and_detects_preempted_vm(self) -> None:
        from colab_cli.state import SessionState, StateStore

        near_exp = datetime.now(timezone.utc) + timedelta(minutes=3)
        cfg_alive = str(self.sessions_dir / "node-alive.json")
        cfg_dead = str(self.sessions_dir / "node-preempt.json")

        StateStore(cfg_alive).add(
            SessionState(
                name="node-alive",
                token="old-jwt-alive",
                url="https://old-alive.prod.colab.googleusercontent.com",
                endpoint="m-s-alive01",
                token_expires_at=near_exp,
                variant="GPU",
                accelerator="G4",
                machine_shape="STANDARD",
            )
        )
        StateStore(cfg_dead).add(
            SessionState(
                name="node-preempt",
                token="old-jwt-dead",
                url="https://old-dead.prod.colab.googleusercontent.com",
                endpoint="m-s-dead99",
                token_expires_at=near_exp,
                variant="GPU",
                accelerator="L4",
                machine_shape="STANDARD",
            )
        )

        n_alive = self.db.create_node(
            {
                "id": "node-alive",
                "name": "Alive Node",
                "source": "colab",
                "account_id": self.account.id,
                "status": "online",
                "colab_session_name": "node-alive",
                "colab_config_path": cfg_alive,
                "colab_endpoint": "m-s-alive01",
                "proxy_url": "https://old-alive.prod.colab.googleusercontent.com",
                "proxy_token_expires_at": near_exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        n_dead = self.db.create_node(
            {
                "id": "node-preempt",
                "name": "Preempted Node",
                "source": "colab",
                "account_id": self.account.id,
                "status": "online",
                "colab_session_name": "node-preempt",
                "colab_config_path": cfg_dead,
                "colab_endpoint": "m-s-dead99",
                "proxy_url": "https://old-dead.prod.colab.googleusercontent.com",
                "proxy_token_expires_at": near_exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

        fresh_assign = _make_mock_assignment(
            "m-s-alive01",
            token="fresh-jwt-alive-2",
            url="https://new-alive.prod.colab.googleusercontent.com",
            expires_in_sec=3600,
        )

        with patch.object(self.engine, "list_assignments", return_value=[fresh_assign]):
            summary = await self.mgr.refresh_proxy_tokens_once()

        self.assertEqual(summary["refreshed"], [n_alive.id])
        self.assertEqual(summary["preempted"], [n_dead.id])
        self.assertEqual(summary["errors"], [])

        # Alive node updated in BOTH SQLite and StateStore
        alive_db = self.db.get_node(n_alive.id)
        assert alive_db is not None
        self.assertEqual(alive_db.status, "online")
        self.assertEqual(alive_db.proxy_url, "https://new-alive.prod.colab.googleusercontent.com")
        self.assertNotEqual(alive_db.proxy_token_expires_at, near_exp.strftime("%Y-%m-%dT%H:%M:%SZ"))
        alive_state = StateStore(cfg_alive).get("node-alive")
        assert alive_state is not None
        self.assertEqual(alive_state.token, "fresh-jwt-alive-2")

        # Preempted node marked offline & StateStore entry pruned
        dead_db = self.db.get_node(n_dead.id)
        assert dead_db is not None
        self.assertEqual(dead_db.status, "offline")
        self.assertIsNone(dead_db.proxy_url)
        self.assertIsNone(StateStore(cfg_dead).get("node-preempt"))

    def test_drivefs_hook_headless_and_consent_pause_confirm_and_decline(self) -> None:
        node = self.db.create_node(
            {
                "id": "node-drv",
                "name": "Drive Node",
                "source": "colab",
                "account_id": self.account.id,
                "status": "provisioning",
                "colab_endpoint": "m-s-drive01",
            }
        )
        ws_msg = {
            "header": {"msg_id": "hdr-1"},
            "metadata": {"colab_msg_id": "cmsg-42"},
            "content": {"request": {"authType": "dfs_ephemeral"}},
        }

        def _make_fake_ws():
            ws = MagicMock()
            ws.session.msg.side_effect = lambda mtype, content: {"msg_type": mtype, "content": content}
            return ws

        # --- Case 1: Headless success=true ---
        calls_headless: List[Dict[str, Any]] = []

        def _req_headless(method: str, url: str, **kwargs):
            calls_headless.append({"method": method, "url": url, "params": dict(kwargs.get("params") or {})})
            if method == "GET":
                return types.SimpleNamespace(status_code=200, text=")]}'\n{\"token\": \"xsrf-1\"}")
            if kwargs["params"].get("dryrun") == "true":
                return types.SimpleNamespace(status_code=200, text=")]}'\n{\"success\": true}")
            return types.SimpleNamespace(status_code=200, text=")]}'\n{\"success\": true}")

        state1: Dict[str, Any] = {}
        ws1 = _make_fake_ws()
        hook1 = self.engine.build_drivefs_hook(
            node,
            self.account,
            session=types.SimpleNamespace(request=_req_headless),
            state_out=state1,
        )
        handled = hook1(ws_msg, ws1)
        self.assertTrue(handled)
        self.assertTrue(state1.get("propagated"))
        self.assertEqual(len(calls_headless), 3)  # GET xsrf + POST dryrun=true + POST dryrun=false
        ws1.stdin_channel.send.assert_called_once()
        self.assertIsNone(self.db.get_node(node.id).pending_drive_auth_url)  # type: ignore[union-attr]

        # --- Case 2: Consent required (success=false) -> confirm_drive_consent(approved=True) ---
        consent_uri = "https://accounts.google.com/o/oauth2/auth?client_id=colab-drive-consent"
        consent_seen = threading.Event()
        seen_urls: List[str] = []

        def _req_consent(method: str, url: str, **kwargs):
            if method == "GET":
                return types.SimpleNamespace(status_code=200, text=")]}'\n{\"token\": \"xsrf-2\"}")
            if kwargs["params"].get("dryrun") == "true":
                body = json.dumps({"success": False, "unauthorized_redirect_uri": consent_uri})
                return types.SimpleNamespace(status_code=200, text=")]}'\n" + body)
            return types.SimpleNamespace(status_code=200, text=")]}'\n{\"success\": true}")

        state2: Dict[str, Any] = {}
        ws2 = _make_fake_ws()
        hook2 = self.engine.build_drivefs_hook(
            node,
            self.account,
            session=types.SimpleNamespace(request=_req_consent),
            consent_timeout_sec=10.0,
            on_consent_required=lambda u: (seen_urls.append(u), consent_seen.set()),
            state_out=state2,
        )
        t = threading.Thread(target=hook2, args=(ws_msg, ws2), daemon=True)
        t.start()
        self.assertTrue(consent_seen.wait(timeout=5.0), "Consent callback did not fire")
        self.assertEqual(seen_urls, [consent_uri])
        self.assertEqual(self.db.get_node(node.id).pending_drive_auth_url, consent_uri)  # type: ignore[union-attr]

        # User clicks "Confirm Drive Consent"
        res_confirm = self.engine.confirm_drive_consent(node.id, approved=True)
        self.assertTrue(res_confirm["pending_resolved"])
        t.join(timeout=5.0)
        self.assertFalse(t.is_alive())
        self.assertTrue(state2.get("propagated"))
        ws2.stdin_channel.send.assert_called_once()
        self.assertIsNone(self.db.get_node(node.id).pending_drive_auth_url)  # type: ignore[union-attr]

        # --- Case 3: Declined consent ---
        consent_seen3 = threading.Event()
        state3: Dict[str, Any] = {}
        ws3 = _make_fake_ws()
        hook3 = self.engine.build_drivefs_hook(
            node,
            self.account,
            session=types.SimpleNamespace(request=_req_consent),
            consent_timeout_sec=10.0,
            on_consent_required=lambda _u: consent_seen3.set(),
            state_out=state3,
        )
        t3 = threading.Thread(target=hook3, args=(ws_msg, ws3), daemon=True)
        t3.start()
        self.assertTrue(consent_seen3.wait(timeout=5.0))
        self.engine.confirm_drive_consent(node.id, approved=False)
        t3.join(timeout=5.0)
        self.assertFalse(state3.get("propagated"))
        self.assertEqual(state3.get("reason"), "declined")

    def test_refresh_tunnel_script_non_destructive_and_recipe_options(self) -> None:
        # Non-destructive tunnel refresh MUST NOT pkill ComfyUI/main.py or qwen_image_server.py
        for rid in ("minimax-h3", "comfyui-base", "qwen-image-2.1"):
            fname, src = recipes_mod.get_refresh_tunnel_script(
                rid,
                extra_config={"auth_token": "tok-secret-1"},
            )
            self.assertTrue(src.isascii(), f"Non-ASCII in refresh script for {rid}")
            compile(src, fname, "exec")  # Valid Python AST
            self.assertNotIn("pkill -f 'ComfyUI/main.py'", src)
            self.assertNotIn("pkill -f 'main.py'", src)
            self.assertNotIn("pkill -f 'qwen_image_server.py'", src)
            self.assertIn("cloudflared", src)
            self.assertIn("REFRESH_TUNNEL_DONE", src)

        # Named Cloudflare Tunnel + Drive Cache + HF_TOKEN + worker auth token
        scripts_h3 = recipes_mod.get_recipe_scripts(
            "minimax-h3",
            gpu_tier="G4",
            extra_config={
                "use_drive_cache": True,
                "hf_token": "hf_mock_123",
                "cloudflared_token": "eyJ_named_token",
                "custom_domain": "gpu1.example.com",
                "auth_token": "worker-bearer-xyz",
            },
        )
        dl_src = dict((stage, src) for stage, _, src in scripts_h3)["downloading"]
        st_src = dict((stage, src) for stage, _, src in scripts_h3)["starting"]
        self.assertTrue(dl_src.isascii() and st_src.isascii())
        self.assertIn("USE_DRIVE_CACHE = True", dl_src)
        self.assertIn("hf_mock_123", dl_src)
        self.assertIn("colab2api_cache", dl_src)
        self.assertIn("eyJ_named_token", st_src)
        self.assertIn("https://gpu1.example.com", st_src)

        scripts_qwen = recipes_mod.get_recipe_scripts(
            "qwen-image-2.1",
            gpu_tier="L4",
            extra_config={"use_drive_cache": True, "hf_token": "hf_qwen_1", "auth_token": "qwen-tok"},
        )
        q_start = dict((stage, src) for stage, _, src in scripts_qwen)["starting"]
        self.assertIn("COLAB2API_WORKER_TOKEN", q_start)
        self.assertIn("qwen-tok", q_start)

    def test_ssh_ed25519_keypair_and_cross_platform_ssh_bridge(self) -> None:
        priv_path, pub_path, pub_text = self.engine.ensure_ed25519_keypair()
        self.assertTrue(priv_path.is_file())
        self.assertTrue(pub_path.is_file())
        self.assertTrue(pub_text.startswith("ssh-ed25519 "))
        self.assertFalse(pub_text.startswith("ssh-rsa "))

        # ssh_bridge accepts Ed25519 and rejects RSA
        self.assertEqual(ssh_bridge.load_pubkey(str(pub_path)), pub_text)
        with self.assertRaises(ValueError):
            ssh_bridge.load_pubkey("ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQ mock@host")

        ws_url = ssh_bridge.build_ssh_ws_url("https://demo.prod.colab.googleusercontent.com", "jwt-abc", mode="proxy")
        self.assertTrue(ws_url.startswith("wss://demo.prod.colab.googleusercontent.com/colab/ssh?"))
        self.assertIn("colab-runtime-proxy-token=jwt-abc", ws_url)

        # Cross-platform Linux behavior: configure_binary_stdio returns False on Linux
        with patch.object(ssh_bridge.sys, "platform", "linux"):
            self.assertFalse(ssh_bridge.configure_binary_stdio())

        # Proxy bypass for loopback WS target
        self.assertEqual(
            ssh_bridge._proxy_connect_kwargs("ws://127.0.0.1:8888/colab/ssh", proxy_url="http://127.0.0.1:7890"),
            {},
        )
        ext_proxy = ssh_bridge._proxy_connect_kwargs(ws_url, proxy_url="http://10.0.0.2:8080")
        self.assertEqual(ext_proxy.get("http_proxy_host"), "10.0.0.2")
        self.assertEqual(ext_proxy.get("http_proxy_port"), 8080)

    def test_subprocess_streaming_hard_deadline_terminates_hung_child(self) -> None:
        t0 = time.monotonic()
        with self.assertRaises(TimeoutError):
            _run_subprocess_streaming_sync(
                [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(10)"],
                env=os.environ.copy(),
                timeout=0.5,
            )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 4.0, "Hung subprocess MUST be killed promptly by hard deadline")

    def test_assign_runtime_reconciles_late_vm_and_falls_back_on_503_and_aborts_412(self) -> None:
        from colab_cli.client import TooManyAssignmentsError
        from colab2api.colab_engine import ColabProvisionError

        # 1. Late-booting VM after 503 is caught via list_assignments() diff using same nbh!
        late_vm = _make_mock_assignment("m-s-late-g4", accelerator="G4")
        mock_c1 = MagicMock()
        mock_c1.list_assignments.side_effect = [[], [late_vm]]
        mock_c1.assign.side_effect = RuntimeError("HTTP 503 Service Unavailable")
        logs1: List[str] = []
        with patch.object(self.engine, "build_client", return_value=mock_c1):
            sess1 = self.engine.assign_runtime(
                self.account,
                "G4",
                max_retries=1,
                retry_backoff_sec=0.0,
                on_log=lambda m, _l: logs1.append(m),
            )
        self.assertEqual(sess1.endpoint, "m-s-late-g4")
        self.assertEqual(mock_c1.assign.call_count, 1)
        self.assertTrue(any("延迟就绪" in m for m in logs1))

        # 2. Persistent 503 on G4 automatically falls back to A100 and reuses same nbh across G4 retries
        seen_calls: List[tuple] = []
        a100_vm = _make_mock_assignment("m-s-fallback-a100", accelerator="A100")

        def _fake_assign(nbh, variant=None, accelerator=None, shape=None):
            seen_calls.append((str(nbh), getattr(accelerator, "value", str(accelerator))))
            if getattr(accelerator, "value", "") == "G4":
                raise RuntimeError("HTTP 503 Service Unavailable")
            return a100_vm

        mock_c2 = MagicMock()
        mock_c2.list_assignments.return_value = []
        mock_c2.assign.side_effect = _fake_assign
        stages2: List[str] = []
        with patch.object(self.engine, "build_client", return_value=mock_c2):
            sess2 = self.engine.assign_runtime(
                self.account,
                "G4",
                fallback_gpus=["A100", "H100"],
                max_retries=1,
                retry_backoff_sec=0.0,
                on_stage=lambda s: stages2.append(s),
            )
        self.assertEqual(sess2.endpoint, "m-s-fallback-a100")
        self.assertEqual(sess2.accelerator, "A100")
        g4_nbhs = {nbh for nbh, acc in seen_calls if acc == "G4"}
        self.assertEqual(len(g4_nbhs), 1, "All retries for G4 MUST reuse the exact same notebook_hash")
        self.assertTrue(any("A100" in s for s in stages2))

        # 3. Persistent 503 across all candidates raises crisp Chinese ColabProvisionError (no Rich box noise)
        mock_c3 = MagicMock()
        mock_c3.list_assignments.return_value = []
        mock_c3.assign.side_effect = RuntimeError("╭── Traceback ──╮\n│ 503 Service Unavailable │\n╰───╯")
        with patch.object(self.engine, "build_client", return_value=mock_c3):
            with self.assertRaises(ColabProvisionError) as ctx3:
                self.engine.assign_runtime(
                    self.account,
                    "G4",
                    fallback_gpus=["A100"],
                    max_retries=0,
                    retry_backoff_sec=0.0,
                )
        self.assertEqual(ctx3.exception.status_code, 503)
        self.assertEqual(ctx3.exception.tried_gpus, ["G4", "A100"])
        self.assertIn("G4 → A100", str(ctx3.exception))
        self.assertNotIn("╭", str(ctx3.exception))

        # 4. HTTP 412 TooManyAssignmentsError aborts immediately WITHOUT trying fallback GPUs
        mock_c4 = MagicMock()
        mock_c4.list_assignments.return_value = []
        mock_c4.assign.side_effect = TooManyAssignmentsError("412 Precondition Failed")
        with patch.object(self.engine, "build_client", return_value=mock_c4):
            with self.assertRaises(ColabProvisionError) as ctx4:
                self.engine.assign_runtime(
                    self.account,
                    "G4",
                    fallback_gpus=["A100", "H100"],
                    max_retries=2,
                    retry_backoff_sec=0.0,
                )
        self.assertEqual(ctx4.exception.status_code, 412)
        self.assertEqual(ctx4.exception.tried_gpus, ["G4"])
        self.assertEqual(mock_c4.assign.call_count, 1)

        # 5. Cancellation mid-POST MUST immediately unassign any late-allocated endpoint (zero orphan leak!)
        cancel_ev = threading.Event()
        late_orphan = _make_mock_assignment("m-s-cancelled-orphan", accelerator="G4")

        def _assign_then_cancel(*_args, **_kwargs):
            cancel_ev.set()
            return late_orphan

        mock_c5 = MagicMock()
        mock_c5.list_assignments.return_value = []
        mock_c5.assign.side_effect = _assign_then_cancel
        with patch.object(self.engine, "build_client", return_value=mock_c5):
            with self.assertRaises(RuntimeError) as ctx5:
                self.engine.assign_runtime(
                    self.account,
                    "G4",
                    fallback_gpus=["A100"],
                    cancel_event=cancel_ev,
                )
        self.assertIn("cancelled", str(ctx5.exception).lower())
        mock_c5.unassign.assert_called_once_with("m-s-cancelled-orphan")

    def test_ensure_default_keyring_vaulted_desktop_and_headless_linux(self) -> None:
        fresh_db = Database(self.tmp_path / "auto_kr.db")
        fresh_db.seed_defaults(detect_cli=False, outputs_dir=self.tmp_path / "outputs_kr")
        fresh_vault = OAuthVault(credentials_dir=self.tmp_path / "creds_kr")
        mgr = ColabManager(db=fresh_db, vault=fresh_vault, auto_migrate_keyring=True)

        # Case A: Headless Linux (keyring unavailable) -> graceful no-op, no exception
        with patch.object(fresh_vault, "is_keyring_available", return_value=(False, "headless linux")):
            acc_headless = mgr.ensure_default_keyring_vaulted("acc-default")
        assert acc_headless is not None
        self.assertIsNone(acc_headless.token_vault_path)
        self.assertFalse(mgr._can_use_engine(acc_headless))

        # Case B: Desktop host with valid OS keyring -> read-only import upgrades acc-default to ColabEngine
        tok_dict = _make_authorized_user_dict(email="desktop-pro@example.com")
        fake_kr = types.SimpleNamespace(
            get_keyring=MagicMock(return_value=types.SimpleNamespace()),
            get_password=MagicMock(return_value=json.dumps(tok_dict)),
            set_password=MagicMock(side_effect=AssertionError("MUST NEVER write OS keyring")),
            delete_password=MagicMock(side_effect=AssertionError("MUST NEVER delete OS keyring")),
        )
        with patch.dict(sys.modules, {"keyring": fake_kr}):
            acc_migrated = mgr.ensure_default_keyring_vaulted("acc-default")
        assert acc_migrated is not None
        self.assertIsNotNone(acc_migrated.token_vault_path)
        self.assertTrue(Path(str(acc_migrated.token_vault_path)).is_file())
        self.assertEqual(acc_migrated.email, "desktop-pro@example.com")
        self.assertTrue(mgr._can_use_engine(acc_migrated))

    async def test_emit_node_status_pushes_sse_without_polluting_log_buffer(self) -> None:
        node = self.db.create_node(
            {
                "id": "node-sse-status",
                "name": "SSE Status Node",
                "source": "colab",
                "status": "provisioning",
                "stage": "正在申请 Colab G4 GPU 实例...",
            }
        )
        q = self.mgr.subscribe_logs(node.id, replay_limit=10)
        try:
            self.mgr.emit_node_status(node)
            evt = await asyncio.wait_for(q.get(), timeout=2.0)
            self.assertIsInstance(evt, dict)
            self.assertEqual(evt["type"], "status")
            self.assertEqual(evt["status"], "provisioning")
            self.assertEqual(self.mgr.get_node_logs(node.id), [])
        finally:
            self.mgr.unsubscribe_logs(node.id, q)

    async def test_sync_account_reconciles_live_cloud_vm_and_deploy_reuses_it(self) -> None:
        # 1. Node marked error after restart, yet its bound Colab endpoint is STILL LIVE on server!
        live_ep = "gpu-g4-s-live-reuse-01"
        orphan_ep = "gpu-l4-s-orphan-99"
        node = self.db.create_node(
            {
                "id": "node-reuse-01",
                "name": "Reuse G4 Node",
                "source": "colab",
                "account_id": self.account.id,
                "recipe_id": "comfyui-base",
                "backend_type": "comfyui",
                "gpu_tier": "G4",
                "status": "error",
                "stage": "部署失败",
                "error_message": "stale error before restart",
                "colab_session_name": "node-reuse-01",
                "colab_config_path": str(self.sessions_dir / "node-reuse-01.json"),
                "colab_endpoint": live_ep,
            }
        )
        live_a = _make_mock_assignment(live_ep, accelerator="G4", token="jwt-live-reuse")
        orphan_a = _make_mock_assignment(orphan_ep, accelerator="L4", token="jwt-orphan-99")

        with patch.object(
            self.engine,
            "get_usage",
            return_value={"balance_cu": 2400.0, "usage_rate_cu_hr": 11.2, "active_assignments": 2},
        ), patch.object(
            self.engine,
            "list_assignments",
            return_value=[live_a, orphan_a],
        ), patch.object(self.engine, "probe_orphan_tunnel", return_value=None):
            acc_after = await self.mgr.sync_account(self.account.id)

        self.assertEqual(acc_after.active_assignments, 2)
        self.assertEqual([o.endpoint for o in acc_after.orphan_sessions], [orphan_ep])
        reconciled = self.db.get_node(node.id)
        assert reconciled is not None
        self.assertEqual(reconciled.status, "idle")
        self.assertIsNone(reconciled.error_message)
        self.assertIn("运行中", reconciled.stage)

        # 2. Deploying this node MUST reuse the existing live VM WITHOUT calling assign_runtime()!
        from colab2api.schemas import NodeExecResponse

        def _fake_exec(_node, _src, **_kwargs):
            return NodeExecResponse(
                ok=True,
                exit_code=0,
                stdout="PUBLIC_URL: https://reused-g4-node.trycloudflare.com\nDONE\n",
                stderr="",
            )

        with patch.object(cm_mod, "SCRIPTS_DIR", self.scripts_dir), patch.object(
            self.engine, "list_assignments", return_value=[live_a]
        ), patch.object(
            self.engine, "assign_runtime", side_effect=AssertionError("MUST NOT allocate duplicate VM!")
        ), patch.object(self.engine, "exec_code", side_effect=_fake_exec):
            deployed = await self.mgr.deploy_node(node.id)

        self.assertEqual(deployed.status, "online")
        self.assertEqual(deployed.colab_endpoint, live_ep)
        self.assertEqual(deployed.public_url, "https://reused-g4-node.trycloudflare.com")

    def test_colab_runtime_proxy_url_never_used_as_outbound_http_proxy(self) -> None:
        colab_rt_proxy = "https://8080-gpu-g4-s-demo.us-east5.prod.r.colab.dev"
        node = self.db.create_node(
            {
                "id": "node-proxy-guard",
                "name": "Proxy Guard Node",
                "source": "colab",
                "account_id": self.account.id,
                "public_url": "https://demo-tunnel.trycloudflare.com",
                "proxy_url": colab_rt_proxy,
            }
        )
        self.assertIsNone(comfy_client.resolve_node_http_proxy(node, self.db))
        with patch.object(comfy_client, "get_configured_proxy", return_value="http://127.0.0.1:7897"):
            # Even if a caller mistakenly passes a *.colab.dev URL as override_proxy, it MUST be ignored!
            eff = comfy_client.get_proxy_for_url(
                "https://demo-tunnel.trycloudflare.com",
                override_proxy=colab_rt_proxy,
            )
            self.assertEqual(eff, "http://127.0.0.1:7897")


# ===========================================================================
# 4. End-to-End Round 1 Admin APIs, Remote VM Ops, SSE & Security Tests
# ===========================================================================


class TestRound1AdminAPIsAndSecurity(unittest.TestCase):
    """End-to-end API tests for Round 1 OAuth, VM ops, SSE logs, proxy & security."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db_path = self.tmp_path / "r1_api.db"
        self.outputs_dir = self.tmp_path / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir = self.tmp_path / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

        self.db = Database(self.db_path)
        self.db.seed_defaults(detect_cli=False, outputs_dir=self.outputs_dir)
        set_db(self.db)

        self.vault = OAuthVault(credentials_dir=self.tmp_path / "credentials")
        set_oauth_vault(self.vault)

        self.engine = ColabEngine(vault=self.vault, db=self.db, ssh_dir=self.tmp_path / "ssh")
        set_colab_engine(self.engine)

        self.router = GatewayRouter(db=self.db, outputs_dir=self.outputs_dir)
        set_router(self.router)

        self.mgr = ColabManager(db=self.db, engine=self.engine, vault=self.vault, colab_bin="colab")
        set_colab_manager(self.mgr)

        self.app = create_app(
            db_path=None,
            auto_seed=False,
            detect_cli=False,
            start_background_loops=False,
        )
        self._client_cm = local_test_client(self.app)
        self.client = self._client_cm.__enter__()
        self.default_key = self.db.list_api_keys()[0]
        self.auth_headers = {"Authorization": f"Bearer {self.default_key.key}"}

        self.mock_qwen = _MockUpstreamServer()
        self.mock_qwen_url = self.mock_qwen.start()

    def tearDown(self) -> None:
        self._client_cm.__exit__(None, None, None)
        self.mock_qwen.stop()
        self.tmp.cleanup()

    def _create_mock_colab_node_with_session(self) -> Any:
        from colab_cli.state import SessionState, StateStore

        vpath = self.vault.save_credentials("acc-default", _make_authorized_user_dict(email="ops@example.com"))
        self.db.update_account(
            "acc-default",
            email="ops@example.com",
            token_vault_path=str(vpath),
            token_expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        node_id = "node-vmops1"
        cfg_path = str(self.sessions_dir / f"{node_id}.json")
        exp_dt = datetime.now(timezone.utc) + timedelta(minutes=50)
        StateStore(cfg_path).add(
            SessionState(
                name=node_id,
                token="mock-proxy-jwt-valid",
                url="https://mock-vm.prod.colab.googleusercontent.com",
                endpoint="m-s-vmops001",
                token_expires_at=exp_dt,
                variant="GPU",
                accelerator="G4",
                machine_shape="STANDARD",
            )
        )
        return self.db.create_node(
            {
                "id": node_id,
                "name": "VM Ops Node",
                "source": "colab",
                "account_id": "acc-default",
                "recipe_id": "minimax-h3",
                "backend_type": "comfyui",
                "gpu_tier": "G4",
                "status": "online",
                "public_url": "https://mock-tunnel.trycloudflare.com",
                "colab_session_name": node_id,
                "colab_config_path": cfg_path,
                "colab_endpoint": "m-s-vmops001",
                "proxy_url": "https://mock-vm.prod.colab.googleusercontent.com",
                "proxy_token_expires_at": exp_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    def test_playground_header_security_and_reverse_proxy_urls(self) -> None:
        # 1. Bare x-colab2api-playground: 1 without X-Playground-Token MUST return 401!
        r_spoof_local = self.client.get("/v1/models", headers={"x-colab2api-playground": "1"})
        self.assertEqual(r_spoof_local.status_code, 401)

        r_spoof_ext = self.client.get(
            "/v1/models",
            headers={
                "x-colab2api-playground": "1",
                "x-forwarded-for": "203.0.113.42",
            },
        )
        self.assertEqual(r_spoof_ext.status_code, 401)

        # Wrong X-Playground-Token MUST return 401
        r_wrong_tok = self.client.get(
            "/v1/models",
            headers={
                "x-colab2api-playground": "1",
                "x-playground-token": "forged-token-value",
            },
        )
        self.assertEqual(r_wrong_tok.status_code, 401)

        # 2. Fetch genuine server-issued playground_token from /admin/api/dashboard.
        # Behind a reverse proxy a password-less admin API is refused unless the operator explicitly
        # opts out (external auth gate); the forwarded headers must still drive gateway_base_url.
        proxied_headers = {
            "x-forwarded-proto": "https",
            "x-forwarded-host": "gpu.linuxbox.example",
        }
        self.assertEqual(self.client.get("/admin/api/dashboard", headers=proxied_headers).status_code, 403)
        with patch.dict(os.environ, {"COLAB2API_INSECURE_NO_ADMIN_AUTH": "1"}):
            dash = self.client.get("/admin/api/dashboard", headers=proxied_headers)
        self.assertEqual(dash.status_code, 200)
        dash_data = dash.json()
        pg_token = dash_data["playground_token"]
        self.assertTrue(isinstance(pg_token, str) and len(pg_token) >= 20)
        self.assertEqual(dash_data["gateway_base_url"], "https://gpu.linuxbox.example")

        # Valid X-Playground-Token works BOTH locally and from remote laptop browser (headless Linux)
        r_pg_ok = self.client.get(
            "/v1/models",
            headers={
                "x-colab2api-playground": "1",
                "x-playground-token": pg_token,
                "x-forwarded-for": "203.0.113.42",
            },
        )
        self.assertEqual(r_pg_ok.status_code, 200)

        # 3. Disabling allow_playground_bypass rejects even valid X-Playground-Token
        self.db.update_settings({"allow_playground_bypass": False})
        r_pg_disabled = self.client.get(
            "/v1/models",
            headers={
                "x-colab2api-playground": "1",
                "x-playground-token": pg_token,
            },
        )
        self.assertEqual(r_pg_disabled.status_code, 401)
        self.db.update_settings({"allow_playground_bypass": True})

        # 4. Media URLs honor X-Forwarded-* and default_public_base_url
        self.db.create_node(
            {
                "name": "qwen-proxy-test",
                "source": "manual",
                "recipe_id": "qwen-image-2.1",
                "backend_type": "qwen_http",
                "gpu_tier": "L4",
                "status": "online",
                "public_url": self.mock_qwen_url,
                "models": ["qwen-image-2.1-turbo"],
            }
        )
        r_xf = self.client.post(
            "/v1/images/generations",
            headers={
                **self.auth_headers,
                "x-forwarded-proto": "https",
                "x-forwarded-host": "media.linuxbox.example",
            },
            json={"model": "qwen-image-2.1-turbo", "prompt": "sun"},
        )
        self.assertEqual(r_xf.status_code, 200)
        self.assertTrue(r_xf.json()["data"][0]["url"].startswith("https://media.linuxbox.example/media/"))

        self.db.update_settings({"default_public_base_url": "https://cdn.custom.dev"})
        r_cfg = self.client.post(
            "/v1/images/generations",
            headers=self.auth_headers,
            json={"model": "qwen-image-2.1-turbo", "prompt": "moon"},
        )
        self.assertEqual(r_cfg.status_code, 200)
        self.assertTrue(r_cfg.json()["data"][0]["url"].startswith("https://cdn.custom.dev/media/"))

    def test_comfy_client_canonical_graph_proxy_and_bearer_auth(self) -> None:
        # Canonical build_minimax_h3_graph imported directly from recipes (no duplicate!)
        self.assertIs(comfy_client.build_minimax_h3_graph, recipes_mod.build_minimax_h3_graph)

        # Proxy settings honored externally and bypassed on loopback
        self.db.update_settings({"proxy_url": "http://10.1.2.3:7890"})
        self.assertEqual(
            comfy_client.get_proxy_for_url("https://abc.trycloudflare.com"),
            "http://10.1.2.3:7890",
        )
        self.assertIsNone(comfy_client.get_proxy_for_url("http://127.0.0.1:8188"))
        self.assertIsNone(comfy_client.get_proxy_for_url("http://localhost:8189"))

        # Per-node extra_config.auth_token forwarded as Bearer header
        async def _check_client() -> str:
            async with comfy_client.make_httpx_client(
                "http://127.0.0.1:8189",
                extra_config={"auth_token": "node-worker-secret"},
            ) as c:
                return c.headers.get("Authorization", "")

        self.assertEqual(asyncio.run(_check_client()), "Bearer node-worker-secret")

    def test_oauth_and_account_admin_endpoints_roundtrip(self) -> None:
        # 1. Start OAuth -> Complete OAuth -> Export JSON
        r_start = self.client.post("/admin/api/accounts/oauth/start", json={"mode": "remote"})
        self.assertEqual(r_start.status_code, 200)
        start_body = r_start.json()
        state = start_body["state"]
        self.assertIn("code_challenge=", start_body["auth_url"])

        mock_creds = _make_authorized_user_dict(token="ya29.web-oauth", refresh_token="1//web-ref")
        complete_result = {
            "credentials": mock_creds,
            "credentials_json": json.dumps(mock_creds),
            "email": "web-oauth@example.com",
            "scopes": mock_creds["scopes"],
            "token_expires_at": mock_creds["expiry"],
            "account_id": None,
            "token_vault_path": None,
        }
        with patch.object(self.vault, "complete_oauth_flow", return_value=complete_result), patch.object(
            self.mgr, "sync_account", new=AsyncMock(side_effect=lambda aid: self.db.get_account(aid))
        ):
            r_done = self.client.post(
                "/admin/api/accounts/oauth/complete",
                json={"state": state, "code": "4/0CODE", "name": "Web OAuth Acc"},
            )
        self.assertEqual(r_done.status_code, 200)
        acc_id = r_done.json()["id"]
        self.assertEqual(r_done.json()["email"], "web-oauth@example.com")
        self.assertEqual(r_done.json()["token_status"], "valid")

        # Export JSON
        r_exp = self.client.get(f"/admin/api/accounts/{acc_id}/export-json")
        self.assertEqual(r_exp.status_code, 200)
        self.assertEqual(r_exp.json()["refresh_token"], "1//web-ref")
        self.assertEqual(r_exp.headers.get("cache-control"), "no-store")

        # 2. Import JSON creates a second isolated account
        second_creds = _make_authorized_user_dict(
            token="ya29.second-json",
            refresh_token="1//second-ref",
            email="second@example.com",
        )
        with patch.object(self.mgr, "sync_account", new=AsyncMock(side_effect=lambda aid: self.db.get_account(aid))):
            r_imp = self.client.post(
                "/admin/api/accounts/import-json",
                json={"name": "JSON Imported", "credentials_json": json.dumps(second_creds)},
            )
        self.assertEqual(r_imp.status_code, 200)
        acc2_id = r_imp.json()["id"]
        self.assertNotEqual(acc2_id, acc_id)
        self.assertEqual(self.client.get(f"/admin/api/accounts/{acc2_id}/export-json").json()["refresh_token"], "1//second-ref")

        # 3. PATCH account updates proxy_url, weight, threshold
        r_patch = self.client.patch(
            f"/admin/api/accounts/{acc2_id}",
            json={"proxy_url": "http://10.0.0.5:7890", "cu_alert_threshold": 50.0, "weight": 200},
        )
        self.assertEqual(r_patch.status_code, 200)
        self.assertEqual(r_patch.json()["proxy_url"], "http://10.0.0.5:7890")
        self.assertEqual(r_patch.json()["weight"], 200)

        # 4. Import keyring on headless Linux returns 400 gracefully
        with patch.object(
            self.vault,
            "import_from_keyring",
            side_effect=KeyringUnavailableError("OS keyring unavailable on headless Linux"),
        ):
            r_kr = self.client.post("/admin/api/accounts/import-keyring", json={})
        self.assertEqual(r_kr.status_code, 400)
        self.assertIn("headless", r_kr.json()["detail"].lower())

    def test_remote_vm_ops_exec_files_kernel_url_ssh_drive_and_sse_logs(self) -> None:
        node = self._create_mock_colab_node_with_session()

        # 1. PATCH node (weight, priority, max_concurrency, tags, base_url)
        r_upd = self.client.patch(
            f"/admin/api/nodes/{node.id}",
            json={
                "priority": 50,
                "weight": 200,
                "max_concurrency": 2,
                "auto_idle_minutes": 45,
                "tags": ["gpu-g4", "prod"],
                "base_url": "https://updated-tunnel.trycloudflare.com/",
            },
        )
        self.assertEqual(r_upd.status_code, 200)
        self.assertEqual(r_upd.json()["priority"], 50)
        self.assertEqual(r_upd.json()["weight"], 200)
        self.assertEqual(r_upd.json()["public_url"], "https://updated-tunnel.trycloudflare.com")
        self.assertEqual(r_upd.json()["tags"], ["gpu-g4", "prod"])

        # 2. Remote exec (Python + Shell) via mocked ColabRuntime
        fake_runtime = MagicMock()
        fake_runtime.kernel_id = "kern-999"
        fake_runtime.execute_code.side_effect = [
            [{"output_type": "stream", "name": "stdout", "text": "hello python\n"}],
            [{"output_type": "stream", "name": "stdout", "text": "Linux vm\n__COLAB2API_SHELL_EXIT__:0\n"}],
        ]
        with patch("colab_cli.runtime.ColabRuntime", return_value=fake_runtime):
            r_py = self.client.post(
                f"/admin/api/nodes/{node.id}/exec",
                json={"code": "print('hello python')", "shell": False},
            )
            self.assertEqual(r_py.status_code, 200)
            self.assertTrue(r_py.json()["ok"])
            self.assertIn("hello python", r_py.json()["stdout"])

            r_sh = self.client.post(
                f"/admin/api/nodes/{node.id}/exec",
                json={"code": "uname -s", "shell": True},
            )
            self.assertEqual(r_sh.status_code, 200)
            self.assertTrue(r_sh.json()["ok"])
            self.assertEqual(r_sh.json()["exit_code"], 0)
            self.assertIn("Linux vm", r_sh.json()["stdout"])
            self.assertNotIn("__COLAB2API_SHELL_EXIT__", r_sh.json()["stdout"])

        # 3. Remote files: ls / upload (+25MB cap) / download / rm via mocked ContentsClient
        fake_contents = MagicMock()
        fake_contents.list_dir.return_value = {
            "type": "directory",
            "content": [
                {"name": "ComfyUI", "path": "content/ComfyUI", "type": "directory"},
                {"name": "comfyui.log", "path": "content/comfyui.log", "type": "file", "size": 1024},
            ],
        }
        uploaded_store: Dict[str, bytes] = {}

        def _fake_upload(local_path: str, remote_path: str):
            uploaded_store[remote_path] = Path(local_path).read_bytes()
            return {"path": remote_path}

        def _fake_download(remote_path: str, local_path: str):
            Path(local_path).write_bytes(uploaded_store.get(remote_path, b"log-line-1\n"))

        fake_contents.upload.side_effect = _fake_upload
        fake_contents.download.side_effect = _fake_download
        fake_contents.rm.return_value = None

        with patch("colab_cli.contents.ContentsClient", return_value=fake_contents):
            r_ls = self.client.get(f"/admin/api/nodes/{node.id}/files", params={"path": "content"})
            self.assertEqual(r_ls.status_code, 200)
            items = r_ls.json()["items"]
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["type"], "directory")
            self.assertEqual(items[1]["name"], "comfyui.log")

            r_up = self.client.post(
                f"/admin/api/nodes/{node.id}/files/upload",
                data={"path": "content"},
                files={"file": ("hello.txt", b"colab2api-file-payload", "text/plain")},
            )
            self.assertEqual(r_up.status_code, 200)
            self.assertEqual(uploaded_store.get("content/hello.txt"), b"colab2api-file-payload")

            r_dl = self.client.get(
                f"/admin/api/nodes/{node.id}/files/download",
                params={"path": "content/hello.txt"},
            )
            self.assertEqual(r_dl.status_code, 200)
            self.assertEqual(r_dl.content, b"colab2api-file-payload")

            r_rm = self.client.delete(
                f"/admin/api/nodes/{node.id}/files",
                params={"path": "content/hello.txt"},
            )
            self.assertEqual(r_rm.status_code, 200)
            self.assertTrue(r_rm.json()["ok"])
            fake_contents.rm.assert_called_once_with("content/hello.txt")

        # 25 MB upload limit rejected with 413
        oversized = b"x" * (MAX_UPLOAD_BYTES + 1)
        r_big = self.client.post(
            f"/admin/api/nodes/{node.id}/files/upload",
            data={"path": "content"},
            files={"file": ("huge.bin", oversized, "application/octet-stream")},
        )
        self.assertEqual(r_big.status_code, 413)

        # 4. Restart kernel
        with patch("colab_cli.runtime.ColabRuntime", return_value=fake_runtime):
            r_rk = self.client.post(f"/admin/api/nodes/{node.id}/restart-kernel")
        self.assertEqual(r_rk.status_code, 200)
        self.assertTrue(r_rk.json()["ok"])
        fake_runtime.restart.assert_called_once()

        # 5. Open in Colab URL
        r_url = self.client.get(f"/admin/api/nodes/{node.id}/colab-url")
        self.assertEqual(r_url.status_code, 200)
        self.assertEqual(r_url.json()["colab_url"], build_colab_connect_url("m-s-vmops001"))
        self.assertIn("datalabBackendUrl=", r_url.json()["colab_url"])

        # 6. SSH Fallback Info (Ed25519 key, Linux-first ssh -N -L command)
        r_ssh = self.client.get(f"/admin/api/nodes/{node.id}/ssh-info", params={"local_port": 18188})
        self.assertEqual(r_ssh.status_code, 200)
        ssh_body = r_ssh.json()
        self.assertTrue(ssh_body["supported"])
        self.assertEqual(ssh_body["pubkey_type"], "ssh-ed25519")
        self.assertEqual(ssh_body["local_port"], 18188)
        self.assertIn("ssh -N -L 127.0.0.1:18188:127.0.0.1:8188", ssh_body["ssh_command"])
        self.assertIn("python -m colab2api.ssh_bridge", ssh_body["ssh_command"])
        self.assertIn("/dev/null", ssh_body["ssh_config_snippet"])

        # 7. Drive consent confirmation endpoint
        r_drv = self.client.post(f"/admin/api/nodes/{node.id}/drive-consent", json={"approved": True})
        self.assertEqual(r_drv.status_code, 200)
        self.assertTrue(r_drv.json()["ok"])

        # 8. Live SSE /logs/stream (replay + live append from another thread!)
        self.mgr.clear_node_logs(node.id)
        self.mgr.append_log(node.id, "historical-line-1", stage="provisioning")
        r_sse_once = self.client.get(f"/admin/api/nodes/{node.id}/logs/stream", params={"once": "true"})
        self.assertEqual(r_sse_once.status_code, 200)
        self.assertIn("text/event-stream", r_sse_once.headers.get("content-type", ""))
        self.assertEqual(r_sse_once.headers.get("x-accel-buffering"), "no")
        self.assertIn("event: status", r_sse_once.text)
        self.assertIn("historical-line-1", r_sse_once.text)

        # Live streaming: append a second event from a background thread while SSE is listening
        def _emit_live():
            time.sleep(0.15)
            self.mgr.append_log(node.id, "live-streamed-line-2", stage="starting")

        t_live = threading.Thread(target=_emit_live, daemon=True)
        t_live.start()
        with self.client.stream(
            "GET",
            f"/admin/api/nodes/{node.id}/logs/stream",
            params={"replay": 10, "max_events": 2},
        ) as resp_stream:
            self.assertEqual(resp_stream.status_code, 200)
            body_text = "".join(resp_stream.iter_text())
        t_live.join(timeout=3.0)
        self.assertIn("event: status", body_text)
        self.assertIn("historical-line-1", body_text)
        self.assertIn("live-streamed-line-2", body_text)


class TestE2EAcceptanceRegressions(unittest.TestCase):
    """Regression tests for real-world E2E acceptance fixes (Phase 1 G4 + Phase 2 L4)."""

    def test_format_provision_error_single_account_concurrency_guidance(self) -> None:
        from colab2api.colab_engine import format_colab_provision_error

        msg_concurrent = format_colab_provision_error(
            "HTTP 503 Service Unavailable",
            "G4",
            tried_gpus=["G4"],
            active_assignments_count=1,
        )
        self.assertIn("已有 1 台运行中的云端实例", msg_concurrent)
        self.assertIn("账号池", msg_concurrent)

        msg_idle = format_colab_provision_error(
            "HTTP 503 Service Unavailable",
            "G4",
            tried_gpus=["G4"],
            active_assignments_count=0,
        )
        self.assertNotIn("已有 1 台运行中", msg_idle)
        self.assertIn("HTTP 503", msg_idle)

    def test_update_step_metrics_ignores_warmup_and_stays_monotonic(self) -> None:
        from colab2api.comfy_client import update_step_metrics

        job: Dict[str, Any] = {"total_steps": 4, "step": 0, "progress_pct": 10, "stage": ""}
        tracker: Dict[str, Any] = {}
        # ComfyUI 0.46.0 initial warmup event (0/1) must NOT clobber total_steps=4
        update_step_metrics(job, 0, 1, "SamplerCustomAdvanced", tracker)
        self.assertEqual(job["total_steps"], 4)
        self.assertEqual(job["step"], 0)

        # Sampling progression must stay monotonically increasing and <= 88% (leaving room for VAE decode 92%..100%)
        update_step_metrics(job, 2, 4, "SamplerCustomAdvanced", tracker)
        self.assertEqual(job["total_steps"], 4)
        self.assertEqual(job["step"], 2)
        p_half = job["progress_pct"]
        self.assertGreater(p_half, 10)
        self.assertLessEqual(p_half, 88)

        update_step_metrics(job, 4, 4, "SamplerCustomAdvanced", tracker)
        self.assertEqual(job["progress_pct"], 88)

        # Once VAE decode advances progress to 92%, a late progress callback must never regress backwards
        job["progress_pct"] = 92
        update_step_metrics(job, 4, 4, "SamplerCustomAdvanced", tracker)
        self.assertEqual(job["progress_pct"], 92)

    def test_stop_all_nodes_syncs_before_sweeping_orphans(self) -> None:
        from colab2api.colab_manager import ColabManager
        from colab2api.schemas import AccountCreate, OrphanSession

        with tempfile.TemporaryDirectory() as td:
            db = Database(Path(td) / "test.db")
            acc = db.create_account(AccountCreate(name="test-acc", email="u@example.com"))
            mgr = ColabManager(db=db, auto_migrate_keyring=False)

            synced_called = {"count": 0}
            unassigned: list[str] = []

            async def _fake_sync():
                synced_called["count"] += 1
                db.update_account(
                    acc.id,
                    active_assignments=1,
                    orphan_sessions=[
                        OrphanSession(
                            endpoint="m-s-late-orphan",
                            accelerator="L4",
                            hardware_label="L4",
                            variant="GPU",
                            machine_shape="STANDARD",
                            account_id=acc.id,
                            is_orphan=True,
                        )
                    ],
                )
                return []

            async def _fake_unassign(account_id: str, endpoint: str):
                unassigned.append(f"{account_id}:{endpoint}")
                return {"ok": True}

            mgr.sync_all_accounts_once = _fake_sync  # type: ignore[method-assign]
            mgr.unassign_orphan_session = _fake_unassign  # type: ignore[method-assign]

            res = asyncio.run(mgr.stop_all_nodes(include_orphans=True))
            self.assertTrue(res["ok"])
            self.assertEqual(synced_called["count"], 1)
            self.assertEqual(res["unassigned_orphans"], ["m-s-late-orphan"])
            self.assertEqual(unassigned, [f"{acc.id}:m-s-late-orphan"])

    def test_exec_code_retries_transient_connection_lost_and_recovers(self) -> None:
        from colab2api.colab_engine import ColabEngine, _is_transient_runtime_error
        from colab2api.schemas import AccountCreate

        self.assertTrue(_is_transient_runtime_error(RuntimeError("Connection was lost.")))
        self.assertTrue(_is_transient_runtime_error(RuntimeError("Kernel dead before the code finished.")))
        self.assertFalse(_is_transient_runtime_error(ValueError("bad argument")))

        with tempfile.TemporaryDirectory() as td:
            db = Database(Path(td) / "test.db")
            acc = db.create_account(AccountCreate(name="retry-acc", email="r@example.com"))
            cfg_path = str(Path(td) / "sess.json")
            node = db.create_node(
                {
                    "id": "node-retry-01",
                    "name": "retry-node",
                    "source": "colab",
                    "account_id": acc.id,
                    "recipe_id": "qwen-image-2.1",
                    "gpu_tier": "L4",
                    "colab_endpoint": "m-s-retry-01",
                    "colab_session_name": "retry-node",
                    "colab_config_path": cfg_path,
                }
            )
            engine = ColabEngine(db=db)

            from colab_cli.state import SessionState

            fake_sess = SessionState(
                name="retry-node",
                token="tok-1",
                url="https://8080-m-s-retry-01.prod.r.colab.dev",
                endpoint="m-s-retry-01",
                kernel_id="old-kernel-id",
                session_id="old-session-id",
            )
            engine.ensure_valid_session = MagicMock(return_value=fake_sess)  # type: ignore[method-assign]
            engine.save_session_state = MagicMock()  # type: ignore[method-assign]

            attempts = {"n": 0}
            fake_runtime = MagicMock()

            def _exec_side_effect(*args, **kwargs):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise RuntimeError("Connection was lost.")
                return [{"output_type": "stream", "name": "stdout", "text": "RECOVERED_OK\n"}]

            fake_runtime.execute_code.side_effect = _exec_side_effect

            with patch("colab_cli.runtime.ColabRuntime", return_value=fake_runtime), patch(
                "colab2api.colab_engine.time.sleep", return_value=None
            ):
                resp = engine.exec_code(node, "print('hi')", account=acc, max_retries=2)

            self.assertTrue(resp.ok)
            self.assertIn("RECOVERED_OK", resp.stdout)
            self.assertEqual(attempts["n"], 2)
            # Stale kernel_id was cleared before retry
            self.assertIsNone(fake_sess.kernel_id)
            self.assertIsNone(fake_sess.session_id)

    def test_all_recipe_scripts_ast_ascii_and_production_guards(self) -> None:
        import ast
        from colab2api.recipes import (
            QWEN_IMAGE_SERVER_SOURCE,
            RECIPES,
            get_recipe_scripts,
            get_refresh_tunnel_script,
        )

        # Remote Qwen server parses cleanly and includes lifespan background prewarm + OOM sequential offload fallback
        ast.parse(QWEN_IMAGE_SERVER_SOURCE)
        self.assertIn("lifespan=_lifespan", QWEN_IMAGE_SERVER_SOURCE)
        self.assertIn("OutOfMemoryError", QWEN_IMAGE_SERVER_SOURCE)
        self.assertIn("enable_sequential_cpu_offload", QWEN_IMAGE_SERVER_SOURCE)
        self.assertNotIn("HF_HUB_ENABLE_HF_TRANSFER", QWEN_IMAGE_SERVER_SOURCE)

        for rid in RECIPES:
            scripts = get_recipe_scripts(rid, gpu_tier="L4")
            for stage, fname, src in scripts:
                ast.parse(src)
                src.encode("ascii")  # Pure ASCII required for Windows cp936 compatibility
                self.assertNotIn("HF_HUB_ENABLE_HF_TRANSFER", src, f"{rid}/{fname} still uses deprecated HF_TRANSFER")
                self.assertNotIn("pkill -f 'cloudflared tunnel'", src, f"{rid}/{fname} unsafe pkill self-match")
                if stage == "installing" and rid in ("qwen-image-2.1", "flux-2"):
                    self.assertIn("--upgrade-package diffusers", src)
                    self.assertIn("tmp_cf = \"/tmp/cloudflared.%d\"", src)
                if stage == "downloading" and rid in ("qwen-image-2.1", "flux-2", "vllm-openai"):
                    self.assertIn("HF_XET_HIGH_PERFORMANCE", src)
                    self.assertIn("HF_HUB_DISABLE_IMPLICIT_TOKEN", src)
                    self.assertIn("token=(HF_TOKEN if HF_TOKEN else False)", src)

            rf_name, rf_src = get_refresh_tunnel_script(rid)
            ast.parse(rf_src)
            rf_src.encode("ascii")
            self.assertNotIn("pkill -f 'cloudflared tunnel'", rf_src, f"{rid}/{rf_name} unsafe pkill")

    def test_adopt_orphan_recovers_worker_auth_token_and_recipe_url(self) -> None:
        from colab2api.colab_engine import ColabEngine
        from colab2api.colab_manager import ColabManager
        from colab2api.recipes import get_recipe_scripts, get_refresh_tunnel_script
        from colab2api.schemas import AccountCreate, AdoptSessionRequest

        # 1. Start & refresh scripts persist 0o600 worker token file and refresh scripts fall back to it
        for rid, expected_tok_file in (
            ("qwen-image-2.1", "/content/qwen_worker_token.txt"),
            ("flux-2", "/content/flux2_worker_token.txt"),
            ("vllm-openai", "/content/vllm_worker_token.txt"),
        ):
            scripts = get_recipe_scripts(rid, extra_config={"auth_token": "tok-abc123"})
            start_src = next(src for stage, _, src in scripts if stage == "starting")
            self.assertIn(expected_tok_file, start_src)
            self.assertIn("0o600", start_src)

            _, rf_src = get_refresh_tunnel_script(rid, extra_config={})
            self.assertIn(expected_tok_file, rf_src)
            self.assertIn('globals().get("WORKER_TOKEN")', rf_src)

        # 2. probe_orphan_tunnel & probe_orphan_auth_token prioritize recipe-specific files
        with tempfile.TemporaryDirectory() as td:
            db = Database(Path(td) / "adopt_tok.db")
            vault = OAuthVault(credentials_dir=Path(td) / "creds")
            vpath = vault.save_credentials("acc-adopt", _make_authorized_user_dict(email="adopt@example.com"))
            acc = db.create_account(
                AccountCreate(name="Adopt Acc", email="adopt@example.com"),
                account_id="acc-adopt",
                token_vault_path=str(vpath),
                token_expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            engine = ColabEngine(vault=vault, db=db, ssh_dir=Path(td) / "ssh")
            mgr = ColabManager(db=db, engine=engine, vault=vault, auto_migrate_keyring=False)

            remote_files = {
                "content/comfyui_public_url.txt": "https://wrong-comfy.trycloudflare.com\n",
                "content/qwen_public_url.txt": "https://right-qwen.trycloudflare.com\n",
                "content/qwen_worker_token.txt": "secret-qwen-bearer-xyz\n",
                "content/flux2_public_url.txt": "https://right-flux2.trycloudflare.com\n",
                "content/vllm_public_url.txt": "https://right-vllm.trycloudflare.com\n",
            }
            fake_contents = MagicMock()

            def _fake_download(remote_path: str, local_path: str) -> None:
                if remote_path not in remote_files:
                    raise FileNotFoundError(remote_path)
                Path(local_path).write_text(remote_files[remote_path], encoding="utf-8")

            fake_contents.download.side_effect = _fake_download

            with patch("colab_cli.contents.ContentsClient", return_value=fake_contents):
                q_url = engine.probe_orphan_tunnel(
                    acc, "m-s-qwen01", "https://proxy.colab.dev", "jwt-1", recipe_id="qwen-image-2.1"
                )
                f_url = engine.probe_orphan_tunnel(
                    acc, "m-s-flux01", "https://proxy.colab.dev", "jwt-1", recipe_id="flux-2"
                )
                v_url = engine.probe_orphan_tunnel(
                    acc, "m-s-vllm01", "https://proxy.colab.dev", "jwt-1", recipe_id="vllm-openai"
                )
                q_tok = engine.probe_orphan_auth_token(
                    acc, "m-s-qwen01", "https://proxy.colab.dev", "jwt-1", recipe_id="qwen-image-2.1"
                )

            self.assertEqual(q_url, "https://right-qwen.trycloudflare.com")
            self.assertEqual(f_url, "https://right-flux2.trycloudflare.com")
            self.assertEqual(v_url, "https://right-vllm.trycloudflare.com")
            self.assertEqual(q_tok, "secret-qwen-bearer-xyz")

            # 3. adopt_orphan_session persists recovered auth_token and initializes closed circuit
            fake_assign = _make_mock_assignment("m-s-qwen01", accelerator="L4")
            with patch.object(engine, "list_assignments", return_value=[fake_assign]), patch(
                "colab_cli.contents.ContentsClient", return_value=fake_contents
            ), patch.object(mgr, "_reset_router_circuit") as m_reset:
                adopted = asyncio.run(
                    mgr.adopt_orphan_session(
                        acc.id,
                        AdoptSessionRequest(endpoint="m-s-qwen01", recipe_id="qwen-image-2.1"),
                    )
                )

            self.assertEqual(adopted.status, "online")
            self.assertEqual(adopted.public_url, "https://right-qwen.trycloudflare.com")
            self.assertEqual(adopted.extra_config.get("auth_token"), "secret-qwen-bearer-xyz")
            self.assertEqual(adopted.circuit_state, "closed")
            self.assertEqual(adopted.consecutive_failures, 0)
            self.assertIsNone(adopted.cooldown_until)
            m_reset.assert_called_once_with(adopted.id)

    def test_refresh_tunnel_guards_health_race_and_resets_circuit_breaker(self) -> None:
        from colab2api.colab_engine import ColabEngine
        from colab2api.colab_manager import ColabManager
        from colab2api.router import GatewayRouter
        from colab2api.schemas import AccountCreate, NodeExecResponse

        with tempfile.TemporaryDirectory() as td:
            db = Database(Path(td) / "refresh_race.db")
            vault = OAuthVault(credentials_dir=Path(td) / "creds")
            vpath = vault.save_credentials("acc-rf", _make_authorized_user_dict(email="rf@example.com"))
            acc = db.create_account(
                AccountCreate(name="Refresh Acc", email="rf@example.com"),
                account_id="acc-rf",
                token_vault_path=str(vpath),
                token_expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            engine = ColabEngine(vault=vault, db=db, ssh_dir=Path(td) / "ssh")
            mgr = ColabManager(db=db, engine=engine, vault=vault, auto_migrate_keyring=False)
            gw_router = GatewayRouter(db=db, outputs_dir=Path(td) / "outputs")

            future_cd = (datetime.now(timezone.utc) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
            node = db.create_node(
                {
                    "id": "node-rf-01",
                    "name": "Qwen L4",
                    "source": "colab",
                    "account_id": acc.id,
                    "recipe_id": "qwen-image-2.1",
                    "backend_type": "qwen_http",
                    "gpu_tier": "L4",
                    "status": "online",
                    "public_url": "https://old-tunnel.trycloudflare.com",
                    "colab_endpoint": "m-s-rf01",
                    "colab_session_name": "node-rf-01",
                    "colab_config_path": str(Path(td) / "node-rf-01.json"),
                    "models": ["qwen-image-2.1"],
                    "circuit_state": "open",
                    "cooldown_until": future_cd,
                    "consecutive_failures": 3,
                    "extra_config": {"auth_token": "tok-rf-01"},
                }
            )
            # While open, router must exclude node
            self.assertEqual(gw_router.select_candidates("qwen-image-2.1"), [])

            observed_status_during_exec: List[str] = []

            def _fake_exec_code(*_args, **_kwargs):
                cur = db.get_node(node.id)
                assert cur is not None
                observed_status_during_exec.append(cur.status)
                return NodeExecResponse(
                    ok=True,
                    stdout="PUBLIC_URL=https://new-tunnel.trycloudflare.com\nREFRESH_TUNNEL_DONE\n",
                    stderr="",
                    exit_code=0,
                    duration_ms=120,
                )

            async def _run_scenario() -> None:
                # 1. Simulate in-flight health probe starting BEFORE refresh_tunnel and finishing DURING/AFTER
                probe_gate = asyncio.Event()
                probe_started = asyncio.Event()

                async def _slow_fail_probe(*_a, **_kw):
                    probe_started.set()
                    await probe_gate.wait()
                    return {"online": False, "error": "HTTP 530 old tunnel killed", "latency_ms": 50}

                with patch("colab2api.router.fetch_node_health", side_effect=_slow_fail_probe), patch(
                    "colab2api.router.get_router", return_value=gw_router
                ), patch.object(engine, "exec_code", side_effect=_fake_exec_code):
                    stale_probe_task = asyncio.create_task(gw_router.check_node_health(node.id))
                    await probe_started.wait()

                    # Run refresh_tunnel while stale probe is still in flight
                    refreshed = await mgr.refresh_tunnel(node.id)
                    self.assertEqual(observed_status_during_exec, ["starting"])
                    self.assertEqual(refreshed.status, "online")
                    self.assertEqual(refreshed.public_url, "https://new-tunnel.trycloudflare.com")
                    self.assertEqual(refreshed.circuit_state, "closed")
                    self.assertEqual(refreshed.consecutive_failures, 0)
                    self.assertIsNone(refreshed.cooldown_until)

                    # Release stale probe from old tunnel; must be marked stale and ignored
                    probe_gate.set()
                    stale_res = await stale_probe_task
                    assert stale_res is not None
                    self.assertTrue(stale_res.get("stale"))

                after = db.get_node(node.id)
                assert after is not None
                self.assertEqual(after.status, "online")
                self.assertEqual(after.circuit_state, "closed")
                self.assertEqual(after.consecutive_failures, 0)
                cands = gw_router.select_candidates("qwen-image-2.1")
                self.assertEqual([c.id for c in cands], [node.id])

            asyncio.run(_run_scenario())

    def test_exec_on_node_retries_transient_ws_disconnect(self) -> None:
        from colab2api.colab_engine import ColabEngine
        from colab2api.colab_manager import ColabManager
        from colab2api.schemas import AccountCreate
        from colab_cli.state import SessionState

        with tempfile.TemporaryDirectory() as td:
            db = Database(Path(td) / "exec_retry.db")
            acc = db.create_account(AccountCreate(name="exec-retry", email="er@example.com"))
            node = db.create_node(
                {
                    "id": "node-exec-retry",
                    "name": "exec-retry-node",
                    "source": "colab",
                    "account_id": acc.id,
                    "recipe_id": "qwen-image-2.1",
                    "gpu_tier": "L4",
                    "colab_endpoint": "m-s-exec01",
                    "colab_session_name": "node-exec-retry",
                    "colab_config_path": str(Path(td) / "sess.json"),
                }
            )
            engine = ColabEngine(db=db)
            mgr = ColabManager(db=db, engine=engine, auto_migrate_keyring=False)

            fake_sess = SessionState(
                name="node-exec-retry",
                token="tok-1",
                url="https://8080-m-s-exec01.prod.r.colab.dev",
                endpoint="m-s-exec01",
                kernel_id="stale-k",
                session_id="stale-s",
            )
            engine.ensure_valid_session = MagicMock(return_value=fake_sess)  # type: ignore[method-assign]
            engine.save_session_state = MagicMock()  # type: ignore[method-assign]

            calls = {"n": 0}
            fake_runtime = MagicMock()

            def _flaky_exec(*_a, **_kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("Connection was lost.")
                return [{"output_type": "stream", "name": "stdout", "text": "EXEC_RECOVERED\n"}]

            fake_runtime.execute_code.side_effect = _flaky_exec

            with patch("colab_cli.runtime.ColabRuntime", return_value=fake_runtime), patch(
                "colab2api.colab_engine.time.sleep", return_value=None
            ):
                res = asyncio.run(mgr.exec_on_node(node.id, "print('ok')", shell=False))

            self.assertTrue(res.ok)
            self.assertIn("EXEC_RECOVERED", res.stdout)
            self.assertEqual(calls["n"], 2)

    def test_step_api_nbh_rotation_and_node_gpu_tier_switching_api(self) -> None:
        from colab_cli.client import Client
        from main import create_app
        from tests._local_client import local_test_client

        # 1. Real step-API path rotates nbh ONLY after _get_assignment confirms zero server allocation
        fake_client = MagicMock(spec=Client)
        fake_client.list_assignments.return_value = []
        seen_post_nbhs: List[str] = []
        ok_vm = _make_mock_assignment("m-s-rotated-l4", accelerator="L4")

        def _fake_get(nbh, variant, accel, shape):
            tok_obj = MagicMock()
            tok_obj.token = f"xsrf-{str(nbh)[:8]}"
            return tok_obj

        def _fake_post(nbh, token, variant, accel, shape):
            seen_post_nbhs.append(str(nbh))
            if len(seen_post_nbhs) == 1:
                raise RuntimeError("HTTP 503 Service Unavailable")
            return ok_vm

        fake_client._get_assignment.side_effect = _fake_get
        fake_client._post_assignment.side_effect = _fake_post

        with tempfile.TemporaryDirectory() as td:
            db = Database(Path(td) / "gpu_switch.db")
            db.seed_defaults(detect_cli=False, outputs_dir=Path(td))
            set_db(db)
            acc = db.create_account(AccountCreate(name="rot-acc", email="rot@example.com"))
            engine = ColabEngine(db=db)
            logs: List[str] = []
            with patch.object(engine, "build_client", return_value=fake_client):
                sess = engine.assign_runtime(
                    acc,
                    "L4",
                    max_retries=1,
                    retry_backoff_sec=0.0,
                    on_log=lambda m, _l: logs.append(m),
                )
            self.assertEqual(sess.endpoint, "m-s-rotated-l4")
            self.assertEqual(len(seen_post_nbhs), 2)
            self.assertNotEqual(seen_post_nbhs[0], seen_post_nbhs[1], "Must rotate nbh after confirmed unassigned 503")
            self.assertTrue(any("避开拥塞分区" in m for m in logs))

            # 2. PATCH /admin/api/nodes/{id} & POST /deploy GPU override + 409 lock on online node
            node = db.create_node(
                {
                    "id": "node-switch-01",
                    "name": "switchable-node",
                    "source": "colab",
                    "account_id": acc.id,
                    "recipe_id": "qwen-image-2.1",
                    "gpu_tier": "G4",
                    "high_mem": False,
                    "status": "error",
                    "extra_config": {"auth_token": "keep-me", "fallback_gpus": ["A100", "H100"]},
                }
            )
            app = create_app(db_path=None, auto_seed=False, detect_cli=False, start_background_loops=False)
            with local_test_client(app) as client:
                r_patch = client.patch(
                    f"/admin/api/nodes/{node.id}",
                    json={"gpu_tier": "L4", "high_mem": True, "fallback_gpus": ["A100", "L4", "T4"]},
                )
                self.assertEqual(r_patch.status_code, 200, r_patch.text)
                body = r_patch.json()
                self.assertEqual(body["gpu_tier"], "L4")
                self.assertFalse(body["high_mem"], "L4 must enforce high_mem=False")
                self.assertEqual(body["extra_config"]["auth_token"], "keep-me")
                self.assertEqual(body["extra_config"]["fallback_gpus"], ["A100", "T4"])

                # POST /deploy accepts optional GPU override before spawning deploy task
                with patch("colab2api.colab_manager.get_colab_manager") as mock_mgr_fn:
                    r_dep = client.post(
                        f"/admin/api/nodes/{node.id}/deploy",
                        json={"gpu_tier": "T4", "fallback_gpus": ["L4"]},
                    )
                    self.assertEqual(r_dep.status_code, 200, r_dep.text)
                    self.assertEqual(r_dep.json()["node"]["gpu_tier"], "T4")
                    self.assertEqual(r_dep.json()["node"]["extra_config"]["fallback_gpus"], ["L4"])
                    mock_mgr_fn.return_value.start_deploy_task.assert_called_once_with(node.id)

                # Online node with active colab_endpoint refuses GPU tier mutation (HTTP 409)
                db.update_node(node.id, status="online", colab_endpoint="m-s-live01")
                r_lock = client.patch(f"/admin/api/nodes/{node.id}", json={"gpu_tier": "G4"})
                self.assertEqual(r_lock.status_code, 409)

    def test_round_robin_sweep_queue_wait_cancel_and_content_length_zero(self) -> None:
        import requests
        from colab_cli.client import Client
        from colab2api.colab_engine import _apply_session_default_timeout
        from main import create_app
        from tests._local_client import local_test_client

        # 1. _apply_session_default_timeout injects Content-Length: 0 on empty POSTs (colab-cli#299)
        sess_http = requests.Session()
        seen_post_headers: List[Dict[str, str]] = []

        def _fake_orig_request(method, url, **kwargs):
            seen_post_headers.append(dict(kwargs.get("headers") or {}))
            return MagicMock(status_code=200)

        sess_http.request = _fake_orig_request  # type: ignore[method-assign]
        _apply_session_default_timeout(sess_http, timeout=15.0)
        sess_http.request("POST", "https://colab.research.google.com/tun/m/assign")
        sess_http.request("POST", "https://colab.research.google.com/tun/m/assign", json={"a": 1})
        self.assertEqual(seen_post_headers[0].get("Content-Length"), "0")
        self.assertNotIn("Content-Length", seen_post_headers[1])
        sess_http.close()

        with tempfile.TemporaryDirectory() as td:
            db = Database(Path(td) / "rr_queue.db")
            db.seed_defaults(detect_cli=False, outputs_dir=Path(td))
            set_db(db)
            acc = db.create_account(AccountCreate(name="rr-acc", email="rr@example.com"))
            engine = ColabEngine(db=db)

            # 2. Multi-tier round-robin: Sweep 1 tries G4 -> A100 -> T4 immediately (NO 2x G4 before A100)
            rr_client = MagicMock(spec=Client)
            rr_client.list_assignments.return_value = []
            post_order: List[str] = []
            t4_vm = _make_mock_assignment("m-s-rr-t4", accelerator="T4")

            def _rr_get(nbh, variant, accel, shape):
                tok = MagicMock()
                tok.token = f"xsrf-{accel.value}-{str(nbh)[:6]}"
                return tok

            def _rr_post(nbh, token, variant, accel, shape):
                post_order.append(accel.value)
                if accel.value in ("G4", "A100"):
                    raise RuntimeError("HTTP 503 Service Unavailable")
                return t4_vm

            rr_client._get_assignment.side_effect = _rr_get
            rr_client._post_assignment.side_effect = _rr_post
            with patch.object(engine, "build_client", return_value=rr_client):
                res_rr = engine.assign_runtime(
                    acc,
                    "G4",
                    fallback_gpus=["A100", "T4"],
                    retry_backoff_sec=0.0,
                )
            self.assertEqual(res_rr.endpoint, "m-s-rr-t4")
            self.assertEqual(post_order, ["G4", "A100", "T4"])

            # 3. Auto-queue loop keeps sweeping past max_retries=0 until A100 succeeds on sweep 4
            q_client = MagicMock(spec=Client)
            q_client.list_assignments.return_value = []
            q_nbhs: List[str] = []
            q_logs: List[str] = []
            a100_vm = _make_mock_assignment("m-s-queued-a100", accelerator="A100")

            def _q_post(nbh, token, variant, accel, shape):
                q_nbhs.append(str(nbh))
                if len(q_nbhs) < 4:
                    raise RuntimeError("HTTP 503 Service Unavailable")
                return a100_vm

            q_client._get_assignment.side_effect = _rr_get
            q_client._post_assignment.side_effect = _q_post
            with patch.object(engine, "build_client", return_value=q_client):
                res_q = engine.assign_runtime(
                    acc,
                    "A100",
                    max_retries=0,
                    retry_backoff_sec=0.0,
                    queue_wait_minutes=0.05,
                    on_log=lambda m, _l: q_logs.append(m),
                )
            self.assertEqual(res_q.endpoint, "m-s-queued-a100")
            self.assertEqual(len(q_nbhs), 4)
            self.assertEqual(len(set(q_nbhs)), 4, "Each confirmed-unassigned sweep must rotate nbh")
            self.assertTrue(any("自动抢卡排队模式" in m for m in q_logs))

            # 4. Queue mode respects cancel_event immediately
            cancel_ev = threading.Event()
            c_client = MagicMock(spec=Client)
            c_client.list_assignments.return_value = []
            c_client._get_assignment.side_effect = _rr_get

            def _c_post(nbh, token, variant, accel, shape):
                cancel_ev.set()
                raise RuntimeError("HTTP 503 Service Unavailable")

            c_client._post_assignment.side_effect = _c_post
            with patch.object(engine, "build_client", return_value=c_client):
                with self.assertRaises(RuntimeError) as ctx_cancel:
                    engine.assign_runtime(
                        acc,
                        "H100",
                        retry_backoff_sec=0.0,
                        queue_wait_minutes=15,
                        cancel_event=cancel_ev,
                    )
            self.assertIn("cancelled", str(ctx_cancel.exception).lower())

            # 5. API persists queue_wait_minutes on PATCH and POST /deploy
            node = db.create_node(
                {
                    "id": "node-qwait-01",
                    "name": "qwait-node",
                    "source": "colab",
                    "account_id": acc.id,
                    "recipe_id": "qwen-image-2.1",
                    "gpu_tier": "L4",
                    "status": "error",
                }
            )
            app = create_app(db_path=None, auto_seed=False, detect_cli=False, start_background_loops=False)
            with local_test_client(app) as client:
                r_p = client.patch(f"/admin/api/nodes/{node.id}", json={"queue_wait_minutes": 15})
                self.assertEqual(r_p.status_code, 200, r_p.text)
                self.assertEqual(r_p.json()["extra_config"]["queue_wait_minutes"], 15)

                with patch("colab2api.colab_manager.get_colab_manager") as mock_mgr_fn:
                    r_d = client.post(
                        f"/admin/api/nodes/{node.id}/deploy",
                        json={"queue_wait_minutes": 30, "fallback_gpus": ["A100", "T4"]},
                    )
                    self.assertEqual(r_d.status_code, 200, r_d.text)
                    ec = r_d.json()["node"]["extra_config"]
                    self.assertEqual(ec["queue_wait_minutes"], 30)
                    self.assertEqual(ec["fallback_gpus"], ["A100", "T4"])
                    mock_mgr_fn.return_value.start_deploy_task.assert_called_once_with(node.id)

                r_clear = client.patch(f"/admin/api/nodes/{node.id}", json={"queue_wait_minutes": 0})
                self.assertEqual(r_clear.status_code, 200)
                self.assertNotIn("queue_wait_minutes", r_clear.json()["extra_config"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
