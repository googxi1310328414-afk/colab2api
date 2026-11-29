"""Secure-default regression tests (no Colab access needed).

Covers:
- Exposed binds (COLAB2API_ENV=production / non-loopback COLAB2API_HOST) without a password get a
  generated admin password, printed once and stored only as a scrypt hash; restarts keep it.
- Without a password the admin API is local-only: remote peers, reverse-proxy headers, DNS-rebinding
  Host headers and cross-site Origins are refused (403), including the first-time /auth/setup.
- /auth/disable is refused on exposed gateways and from non-local sessions.
- COLAB2API_ALLOWED_HOSTS Host allowlist and dev-mode admin CORS tightening.
- MCP node listings no longer leak worker / HF / Cloudflare tokens to plain API keys.
- The ComfyUI auth proxy (run as a real subprocess against a fake ComfyUI) enforces the worker token for
  HTTP and WebSocket, supports the one-time browser login, and never forwards the token upstream.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import aiohttp
import httpx
from aiohttp import web
from fastapi.testclient import TestClient

from colab2api import admin_auth
from colab2api import recipes as recipes_mod
from colab2api.colab_engine import ColabEngine
from colab2api.colab_manager import ColabManager, set_colab_manager
from colab2api.db import Database, set_db
from colab2api.router import GatewayRouter, set_router
from main import create_app
from tests._local_client import local_test_client

_SECURITY_ENV_VARS = (
    "COLAB2API_HOST",
    "HOST",
    "COLAB2API_ENV",
    "COLAB2API_ADMIN_PASSWORD",
    "COLAB2API_ADMIN_TOKEN",
    "COLAB2API_ALLOWED_HOSTS",
    "COLAB2API_ALLOWED_ORIGINS",
    "COLAB2API_PUBLIC_BASE_URL",
    "COLAB2API_INSECURE_NO_ADMIN_AUTH",
)


class _SecureDefaultsBase(unittest.TestCase):
    """Isolated DB + app per test with every security-related environment variable cleared."""

    def setUp(self) -> None:
        env_patch = patch.dict(os.environ, {})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        for var in _SECURITY_ENV_VARS:
            os.environ.pop(var, None)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        outputs_dir = tmp_path / "outputs"
        outputs_dir.mkdir()
        self.db = Database(tmp_path / "security.db")
        self.db.seed_defaults(detect_cli=False, outputs_dir=outputs_dir)
        set_db(self.db)
        set_router(GatewayRouter(db=self.db, outputs_dir=outputs_dir))
        set_colab_manager(ColabManager(db=self.db, colab_bin="colab"))
        self.api_key = self.db.list_api_keys()[0].key

    def make_app(self):
        return create_app(db_path=None, auto_seed=False, detect_cli=False, start_background_loops=False)

    def start(self, client: TestClient) -> Tuple[TestClient, str]:
        """Enter the client (runs the app lifespan) and return what startup printed to stdout."""
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            entered = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return entered, printed.getvalue()

    @staticmethod
    def generated_password(printed: str) -> Optional[str]:
        if "generated password" not in printed:
            return None
        return next(line.strip() for line in printed.splitlines() if line.startswith("    ") and line.strip())

    def stored_settings_blob(self) -> str:
        with self.db._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
        return json.dumps([[r["key"], r["value_json"]] for r in rows])


# ---------------------------------------------------------------------------
# 1. Exposed binds get a generated admin password
# ---------------------------------------------------------------------------


class TestExposedBindAdminPassword(_SecureDefaultsBase):
    def test_exposed_bind_generates_password_once_and_locks_admin_api(self) -> None:
        os.environ["COLAB2API_ENV"] = "production"
        os.environ["COLAB2API_HOST"] = "0.0.0.0"
        remote, printed = self.start(TestClient(self.make_app()))

        password = self.generated_password(printed)
        self.assertIsNotNone(password, printed)
        self.assertGreaterEqual(len(password), 20)
        self.assertNotIn(password, self.stored_settings_blob(), "only the scrypt hash may be stored")

        self.assertEqual(remote.get("/admin/api/keys").status_code, 401)
        self.assertEqual(remote.post("/admin/api/auth/setup", json={"password": "hijack-pass-1"}).status_code, 401)
        self.assertEqual(remote.post("/admin/api/auth/login", json={"password": "wrong-password"}).status_code, 401)
        self.assertEqual(remote.post("/admin/api/auth/login", json={"password": password}).status_code, 200)
        self.assertEqual(remote.get("/admin/api/keys").status_code, 200)

        # A restart keeps the stored password and prints nothing new
        restarted, printed_again = self.start(TestClient(self.make_app()))
        self.assertIsNone(self.generated_password(printed_again))
        self.assertEqual(restarted.post("/admin/api/auth/login", json={"password": password}).status_code, 200)

    def test_non_loopback_host_alone_counts_as_exposed(self) -> None:
        os.environ["COLAB2API_HOST"] = "192.168.10.5"
        _client, printed = self.start(TestClient(self.make_app()))
        self.assertIsNotNone(self.generated_password(printed))
        self.assertTrue(admin_auth.is_admin_auth_enabled(self.db))

    def test_loopback_bind_keeps_local_dev_mode(self) -> None:
        for host in ("127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"):
            os.environ["COLAB2API_HOST"] = host
            self.assertFalse(admin_auth.is_exposed_deployment(), host)
        os.environ.pop("COLAB2API_HOST")
        local, printed = self.start(local_test_client(self.make_app()))
        self.assertIsNone(self.generated_password(printed))
        self.assertFalse(admin_auth.is_admin_auth_enabled(self.db))
        self.assertEqual(local.get("/admin/api/keys").status_code, 200)

    def test_env_password_is_respected(self) -> None:
        os.environ["COLAB2API_ENV"] = "production"
        os.environ["COLAB2API_ADMIN_PASSWORD"] = "EnvLock#2026!"
        client, printed = self.start(TestClient(self.make_app()))
        self.assertIsNone(self.generated_password(printed))
        self.assertEqual(client.get("/admin/api/keys").status_code, 401)
        self.assertEqual(client.post("/admin/api/auth/login", json={"password": "EnvLock#2026!"}).status_code, 200)
        self.assertEqual(client.get("/admin/api/keys").status_code, 200)

    def test_env_password_overrides_startup_generated_password(self) -> None:
        os.environ["COLAB2API_ENV"] = "production"
        os.environ["COLAB2API_HOST"] = "0.0.0.0"
        initial, printed = self.start(TestClient(self.make_app()))
        generated = self.generated_password(printed)
        self.assertIsNotNone(generated)
        self.assertEqual(initial.post("/admin/api/auth/login", json={"password": generated}).status_code, 200)

        # Once COLAB2API_ADMIN_PASSWORD is set, the old log-printed generated password must be rejected.
        os.environ["COLAB2API_ADMIN_PASSWORD"] = "EnvOverride#2026!"
        restarted, printed_again = self.start(TestClient(self.make_app()))
        self.assertIsNone(self.generated_password(printed_again))
        self.assertEqual(restarted.post("/admin/api/auth/login", json={"password": generated}).status_code, 401)
        self.assertEqual(restarted.post("/admin/api/auth/login", json={"password": "中文错误密码"}).status_code, 401)
        self.assertEqual(restarted.post("/admin/api/auth/login", json={"password": "EnvOverride#2026!"}).status_code, 200)

    def test_insecure_opt_out_keeps_admin_open_with_warning(self) -> None:
        os.environ["COLAB2API_ENV"] = "production"
        os.environ["COLAB2API_INSECURE_NO_ADMIN_AUTH"] = "1"
        remote, printed = self.start(TestClient(self.make_app()))
        self.assertIsNone(self.generated_password(printed))
        self.assertIn("COLAB2API_INSECURE_NO_ADMIN_AUTH", printed)
        self.assertEqual(remote.get("/admin/api/keys").status_code, 200)


# ---------------------------------------------------------------------------
# 2. Password-less admin API is local-only (remote / proxy / rebinding / CSRF)
# ---------------------------------------------------------------------------


class TestLocalOnlyOpenMode(_SecureDefaultsBase):
    def setUp(self) -> None:
        super().setUp()
        self.app = self.make_app()
        self.local, _ = self.start(local_test_client(self.app))
        self.remote = TestClient(self.app)  # default Starlette peer "testclient" is not loopback

    def assert_forbidden(self, resp: httpx.Response) -> None:
        self.assertEqual(resp.status_code, 403, resp.text)
        self.assertEqual(resp.json().get("error"), "admin_auth_not_configured")
        self.assertIn("COLAB2API_ADMIN_PASSWORD", resp.json().get("detail", ""))

    def test_remote_peer_is_refused_and_cannot_claim_setup(self) -> None:
        self.assert_forbidden(self.remote.get("/admin/api/keys"))
        self.assert_forbidden(self.remote.get("/admin/api/dashboard"))
        self.assert_forbidden(self.remote.post("/admin/api/auth/setup", json={"password": "hijack-pass-1"}))
        self.assertFalse(admin_auth.is_admin_auth_enabled(self.db))

        status = self.remote.get("/admin/api/auth/status").json()
        self.assertFalse(status["enabled"])
        self.assertFalse(status["authenticated"])
        self.assertTrue(status["local_only"])

        # Public endpoints are unaffected
        self.assertEqual(self.remote.get("/health").status_code, 200)
        self.assertEqual(
            self.remote.get("/v1/models", headers={"Authorization": f"Bearer {self.api_key}"}).status_code, 200
        )

    def test_local_requests_still_work(self) -> None:
        self.assertEqual(self.local.get("/admin/api/keys").status_code, 200)
        self.assertTrue(self.local.get("/admin/api/auth/status").json()["authenticated"])
        for host in ("localhost:7860", "[::1]:7860", "127.0.0.1:7860", "192.168.1.20:7860"):
            self.assertEqual(self.local.get("/admin/api/keys", headers={"Host": host}).status_code, 200, host)

    def test_reverse_proxy_headers_mark_request_as_remote(self) -> None:
        for header, value in (
            ("X-Forwarded-For", "198.51.100.7"),
            ("X-Real-IP", "198.51.100.7"),
            ("Forwarded", "for=198.51.100.7;proto=https"),
            ("CF-Connecting-IP", "198.51.100.7"),
            ("X-Forwarded-Host", "gpu.example.com"),
            ("X-Forwarded-Proto", "https"),
            ("X-Forwarded-Scheme", "https"),
        ):
            self.assert_forbidden(self.local.get("/admin/api/keys", headers={header: value}))

    def test_dns_rebinding_host_is_refused(self) -> None:
        for bad_host in (
            "rebind.attacker.example:7860",
            "127.0.0.1.nip.io:7860",
            "[127.0.0.1]evil.example",
            "[localhost]evil.example",
            "[::1]:notaport",
        ):
            self.assert_forbidden(self.local.get("/admin/api/keys", headers={"Host": bad_host}))
        os.environ["COLAB2API_ALLOWED_HOSTS"] = "colab.lan"
        self.assertEqual(self.local.get("/admin/api/keys", headers={"Host": "colab.lan:7860"}).status_code, 200)

    def test_cross_site_requests_are_refused(self) -> None:
        self.assert_forbidden(
            self.local.post(
                "/admin/api/auth/setup",
                json={"password": "csrf-pass-123"},
                headers={"Origin": "https://evil.example"},
            )
        )
        self.assertFalse(admin_auth.is_admin_auth_enabled(self.db))
        self.assert_forbidden(self.local.get("/admin/api/keys", headers={"Origin": "null"}))
        self.assert_forbidden(self.local.get("/admin/api/keys", headers={"Sec-Fetch-Site": "cross-site"}))

        # Same-origin console and loopback dev origins are fine
        self.assertEqual(self.local.get("/admin/api/keys", headers={"Origin": "http://127.0.0.1"}).status_code, 200)
        self.assertEqual(self.local.get("/admin/api/keys", headers={"Origin": "http://localhost:5173"}).status_code, 200)
        self.assertEqual(self.local.get("/admin/api/keys", headers={"Sec-Fetch-Site": "same-origin"}).status_code, 200)

    def test_admin_cors_not_reflected_for_foreign_origins(self) -> None:
        evil = self.local.get("/admin/api/auth/status", headers={"Origin": "https://evil.example"})
        self.assertNotIn("access-control-allow-origin", evil.headers)
        dev = self.local.get("/admin/api/auth/status", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(dev.headers.get("access-control-allow-origin"), "http://localhost:5173")
        # Bearer-token APIs keep the permissive local-dev CORS
        api = self.local.get(
            "/v1/models",
            headers={"Origin": "https://chat.example", "Authorization": f"Bearer {self.api_key}"},
        )
        self.assertEqual(api.headers.get("access-control-allow-origin"), "https://chat.example")

    def test_local_setup_then_remote_login(self) -> None:
        setup = self.local.post("/admin/api/auth/setup", json={"password": "LocalSetup#2026"})
        self.assertEqual(setup.status_code, 200, setup.text)
        self.assertEqual(self.remote.get("/admin/api/keys").status_code, 401)
        self.assertEqual(
            self.remote.post("/admin/api/auth/login", json={"password": "LocalSetup#2026"}).status_code, 200
        )
        self.assertEqual(self.remote.get("/admin/api/keys").status_code, 200)

    def test_disable_refused_on_exposed_gateway_and_from_remote_sessions(self) -> None:
        admin_token = self.local.post("/admin/api/auth/setup", json={"password": "LocalSetup#2026"}).json()[
            "admin_token"
        ]
        headers = {"X-Admin-Token": admin_token}

        remote_disable = self.remote.post("/admin/api/auth/disable", headers=headers)
        self.assertEqual(remote_disable.status_code, 400, remote_disable.text)
        self.assertTrue(admin_auth.is_admin_auth_enabled(self.db))

        with patch.dict(os.environ, {"COLAB2API_ENV": "production"}):
            exposed_disable = self.local.post("/admin/api/auth/disable", headers=headers)
            self.assertEqual(exposed_disable.status_code, 400, exposed_disable.text)
            self.assertIn("COLAB2API_INSECURE_NO_ADMIN_AUTH", exposed_disable.json()["detail"])
        self.assertTrue(admin_auth.is_admin_auth_enabled(self.db))

        local_disable = self.local.post("/admin/api/auth/disable", headers=headers)
        self.assertEqual(local_disable.status_code, 200, local_disable.text)
        self.assertFalse(admin_auth.is_admin_auth_enabled(self.db))
        self.assert_forbidden(self.remote.get("/admin/api/keys"))


# ---------------------------------------------------------------------------
# 3. COLAB2API_ALLOWED_HOSTS
# ---------------------------------------------------------------------------


class TestTrustedHostAllowlist(_SecureDefaultsBase):
    def test_allowlist_rejects_unknown_hosts(self) -> None:
        os.environ["COLAB2API_ALLOWED_HOSTS"] = "gpu.example.com, *.corp.example"
        os.environ["COLAB2API_PUBLIC_BASE_URL"] = "https://cdn.example.net"
        client, _ = self.start(local_test_client(self.make_app()))

        def status(host: str) -> int:
            return client.get("/health", headers={"Host": host}).status_code

        self.assertEqual(status("evil.example"), 400)
        self.assertEqual(status("corp.example"), 400, "*.corp.example only matches subdomains")
        self.assertEqual(status(".corp.example"), 400, "bare leading-dot host must be rejected")
        self.assertEqual(status("..corp.example"), 400, "leading-dot host must be rejected")
        self.assertEqual(status("[127.0.0.1]evil.example"), 400, "bracket suffix spoofing must be rejected")
        self.assertEqual(status("[localhost]evil.example"), 400, "bracket suffix spoofing must be rejected")
        self.assertEqual(status("gpu.example.com"), 200)
        self.assertEqual(status("gpu.example.com:443"), 200)
        self.assertEqual(status("node.corp.example"), 200)
        self.assertEqual(status("cdn.example.net"), 200, "COLAB2API_PUBLIC_BASE_URL host is implied")
        self.assertEqual(status("127.0.0.1:7860"), 200, "loopback is always accepted")
        self.assertEqual(status("[::1]:7860"), 200, "IPv6 loopback with numeric port is accepted")
        self.assertEqual(status("localhost"), 200)

        # Missing/empty Host header must be rejected when an allowlist is explicitly configured.
        self.assertFalse(admin_auth.is_host_header_allowed(""))
        self.assertFalse(admin_auth.is_host_header_allowed(None))

        async def _call_without_host() -> int:
            sent: List[Dict[str, Any]] = []

            async def _app(_scope, _receive, _send):
                sent.append({"type": "app.reached"})

            async def _receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def _send(msg):
                sent.append(msg)

            guard = admin_auth.TrustedHostGuardMiddleware(_app)
            await guard({"type": "http", "method": "GET", "path": "/health", "headers": []}, _receive, _send)
            return next(m["status"] for m in sent if m.get("type") == "http.response.start")

        self.assertEqual(asyncio.run(_call_without_host()), 400)

    def test_no_allowlist_accepts_any_host(self) -> None:
        client, _ = self.start(local_test_client(self.make_app()))
        self.assertEqual(client.get("/health", headers={"Host": "anything.example"}).status_code, 200)


# ---------------------------------------------------------------------------
# 4. MCP no longer leaks worker secrets
# ---------------------------------------------------------------------------


class TestMcpNodeSecretRedaction(_SecureDefaultsBase):
    def test_mcp_node_views_redact_worker_tokens(self) -> None:
        self.db.create_node(
            {
                "name": "comfy-secret-node",
                "source": "manual",
                "recipe_id": "comfyui-base",
                "backend_type": "comfyui",
                "status": "online",
                "public_url": "https://example-tunnel.trycloudflare.com",
                "models": ["comfyui-base"],
                "extra_config": {
                    "auth_token": "WORKER-SECRET-123",
                    "hf_token": "hf_SECRET_456",
                    "cloudflared_token": "CF-SECRET-789",
                    "use_drive_cache": True,
                },
            }
        )
        client, _ = self.start(TestClient(self.make_app()))
        headers = {"Authorization": f"Bearer {self.api_key}"}

        def rpc(method: str, params: Dict[str, Any]) -> str:
            resp = client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            self.assertEqual(resp.status_code, 200, resp.text)
            return resp.text

        listing = rpc("tools/call", {"name": "list_gpu_nodes", "arguments": {}})
        resource = rpc("resources/read", {"uri": "colab2api://nodes"})
        for text in (listing, resource):
            for secret in ("WORKER-SECRET-123", "hf_SECRET_456", "CF-SECRET-789"):
                self.assertNotIn(secret, text)
            self.assertIn("REDACTED", text)
            self.assertIn("comfy-secret-node", text)
            self.assertIn("use_drive_cache", text)

        # The gateway itself still has the real token for routing
        node = self.db.list_nodes()[0]
        self.assertEqual(node.extra_config["auth_token"], "WORKER-SECRET-123")


# ---------------------------------------------------------------------------
# 5. ComfyUI recipe scripts & auth proxy
# ---------------------------------------------------------------------------


class TestComfyRecipeScripts(unittest.TestCase):
    def test_builtin_comfy_scripts_put_comfyui_behind_the_proxy(self) -> None:
        compile(recipes_mod.COMFYUI_AUTH_PROXY_SOURCE, "colab2api_comfy_proxy.py", "exec")
        scripts = [
            recipes_mod._comfyui_start_script(auth_token="tok-abc"),
            recipes_mod._comfyui_refresh_tunnel_script(auth_token="tok-abc"),
            recipes_mod.get_refresh_tunnel_script("minimax-h3", {"auth_token": "tok-abc"})[1],
        ]
        for rid in ("minimax-h3", "comfyui-base"):
            steps = recipes_mod.get_recipe_scripts(rid, gpu_tier="L4", extra_config={"auth_token": "tok-abc"})
            scripts.append(next(src for stage, _name, src in steps if stage == "starting"))
        for src in scripts:
            compile(src, "comfy_script.py", "exec")
            self.assertIn("COMFY_INTERNAL_PORT = 8187", src)
            self.assertIn('"127.0.0.1",\n                "--port",\n                str(COMFY_INTERNAL_PORT)', src)
            self.assertNotIn('"--listen", "0.0.0.0"', src, "ComfyUI itself must never listen publicly")
            self.assertIn('"http://127.0.0.1:8188"', src, "the tunnel must point at the auth proxy port")
            self.assertIn("WORKER_TOKEN = 'tok-abc'", src)
            self.assertIn("/content/comfyui_worker_token.txt", src)

    def test_orphan_probe_knows_comfy_token_file(self) -> None:
        for rid in ("minimax-h3", "comfyui-base"):
            self.assertIn("content/comfyui_worker_token.txt", ColabEngine._RECIPE_TOKEN_FILES[rid])
        self.assertIn("content/comfyui_worker_token.txt", ColabEngine._ALL_TOKEN_FILES)

    def test_adopt_orphan_and_sync_recover_comfyui_worker_token(self) -> None:
        from datetime import datetime, timedelta, timezone
        from unittest.mock import MagicMock

        from colab2api.oauth_vault import OAuthVault
        from colab2api.schemas import AccountCreate, AdoptSessionRequest
        from tests.test_round1_engine_vault import _make_authorized_user_dict, _make_mock_assignment

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db = Database(td_path / "comfy_adopt.db")
            vault = OAuthVault(credentials_dir=td_path / "creds")
            vpath = vault.save_credentials("acc-comfy", _make_authorized_user_dict(email="comfy@example.com"))
            acc = db.create_account(
                AccountCreate(name="Comfy Acc", email="comfy@example.com"),
                account_id="acc-comfy",
                token_vault_path=str(vpath),
                token_expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            engine = ColabEngine(vault=vault, db=db, ssh_dir=td_path / "ssh")
            mgr = ColabManager(db=db, engine=engine, vault=vault, auto_migrate_keyring=False)

            remote_files = {
                "content/comfyui_public_url.txt": "https://adopted-comfy.trycloudflare.com\n",
                "content/comfyui_worker_token.txt": "comfy-worker-secret-42\n",
            }
            fake_contents = MagicMock()

            def _fake_download(remote_path: str, local_path: str) -> None:
                if remote_path not in remote_files:
                    raise FileNotFoundError(remote_path)
                Path(local_path).write_text(remote_files[remote_path], encoding="utf-8")

            fake_contents.download.side_effect = _fake_download

            # 1. Adopting an orphan minimax-h3 (comfyui) VM recovers both tunnel URL and worker auth_token
            assign_adopt = _make_mock_assignment("m-s-comfy01", accelerator="G4")
            with patch.object(engine, "list_assignments", return_value=[assign_adopt]), patch(
                "colab_cli.contents.ContentsClient", return_value=fake_contents
            ), patch.object(mgr, "_reset_router_circuit"):
                adopted = asyncio.run(
                    mgr.adopt_orphan_session(
                        acc.id,
                        AdoptSessionRequest(endpoint="m-s-comfy01", recipe_id="minimax-h3"),
                    )
                )

            self.assertEqual(adopted.status, "online")
            self.assertEqual(adopted.public_url, "https://adopted-comfy.trycloudflare.com")
            self.assertEqual(adopted.extra_config.get("auth_token"), "comfy-worker-secret-42")

            # 2. Reconciling an offline tracked comfyui-base node lacking auth_token also recovers it
            tracked = db.create_node(
                {
                    "id": "node-comfy-sync",
                    "name": "Tracked Comfy",
                    "source": "colab",
                    "account_id": acc.id,
                    "recipe_id": "comfyui-base",
                    "backend_type": "comfyui",
                    "gpu_tier": "L4",
                    "status": "offline",
                    "colab_endpoint": "m-s-comfy02",
                    "colab_session_name": "node-comfy-sync",
                    "colab_config_path": str(td_path / "node-comfy-sync.json"),
                    "models": ["comfyui-base"],
                    "extra_config": {},
                }
            )
            assign_sync = _make_mock_assignment("m-s-comfy02", accelerator="L4")
            with patch.object(engine, "get_usage", return_value={"balance_cu": 50.0, "usage_rate_cu_hr": 4.8, "active_assignments": 1}), patch.object(
                engine, "list_assignments", return_value=[assign_sync]
            ), patch("colab_cli.contents.ContentsClient", return_value=fake_contents), patch.object(
                mgr, "_reset_router_circuit"
            ):
                asyncio.run(mgr.sync_account(acc.id))

            reconciled = db.get_node(tracked.id)
            self.assertIsNotNone(reconciled)
            assert reconciled is not None
            self.assertEqual(reconciled.status, "online")
            self.assertEqual(reconciled.public_url, "https://adopted-comfy.trycloudflare.com")
            self.assertEqual(reconciled.extra_config.get("auth_token"), "comfy-worker-secret-42")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeComfyUpstream:
    """Minimal ComfyUI stand-in (HTTP + WebSocket) running on its own event loop thread."""

    VIEW_BYTES = bytes(range(256)) * 1024  # 256 KiB binary payload

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.runner: Optional[web.AppRunner] = None
        self.port = 0

    def start(self) -> int:
        self.thread.start()
        self.port = asyncio.run_coroutine_threadsafe(self._start(), self.loop).result(15)
        return self.port

    async def _start(self) -> int:
        app = web.Application()
        app.router.add_get("/system_stats", self._system_stats)
        app.router.add_post("/prompt", self._prompt)
        app.router.add_get("/view", self._view)
        app.router.add_get("/echo", self._echo)
        app.router.add_get("/redirect", self._redirect)
        app.router.add_get("/ws", self._ws)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        port = _free_port()
        await web.TCPSite(self.runner, "127.0.0.1", port).start()
        return port

    def stop(self) -> None:
        if self.runner is not None:
            asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(15)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(15)
        self.loop.close()

    async def _system_stats(self, request: web.Request) -> web.Response:
        return web.json_response({"system": {"comfyui_version": "fake"}, "devices": []})

    async def _prompt(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "prompt_id": "p-1",
                "body": await request.json(),
                "seen_authorization": request.headers.get("Authorization"),
                "seen_cookie": request.headers.get("Cookie"),
            }
        )

    async def _view(self, request: web.Request) -> web.Response:
        return web.Response(body=self.VIEW_BYTES, content_type="video/mp4")

    async def _echo(self, request: web.Request) -> web.Response:
        return web.json_response({"query": dict(request.query), "path": request.path})

    async def _redirect(self, request: web.Request) -> web.Response:
        raise web.HTTPFound("/system_stats")

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps({"type": "status", "client_id": request.query.get("clientId")}))
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                await ws.send_str("echo:" + msg.data)
            elif msg.type == aiohttp.WSMsgType.BINARY:
                await ws.send_bytes(msg.data)
        return ws


class TestComfyAuthProxy(unittest.TestCase):
    TOKEN = "worker-token-for-tests"

    @classmethod
    def setUpClass(cls) -> None:
        cls.upstream = _FakeComfyUpstream()
        upstream_port = cls.upstream.start()
        cls.tmp = tempfile.TemporaryDirectory()
        proxy_path = Path(cls.tmp.name) / "colab2api_comfy_proxy.py"
        proxy_path.write_text(recipes_mod.COMFYUI_AUTH_PROXY_SOURCE, encoding="utf-8")
        cls.proxy_port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.proxy_port}"
        env = dict(os.environ)
        env.update(
            {
                "C2A_PROXY_HOST": "127.0.0.1",
                "C2A_PROXY_PORT": str(cls.proxy_port),
                "C2A_UPSTREAM": f"http://127.0.0.1:{upstream_port}",
                "COLAB2API_WORKER_TOKEN": cls.TOKEN,
            }
        )
        cls.proxy_log = open(Path(cls.tmp.name) / "proxy.log", "w+", encoding="utf-8")
        cls.proxy = subprocess.Popen(
            [sys.executable, str(proxy_path)],
            env=env,
            stdout=cls.proxy_log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if cls.proxy.poll() is not None:
                break
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", cls.proxy_port), timeout=0.5):
                return
            time.sleep(0.1)
        cls._shutdown()
        raise RuntimeError("auth proxy did not start")

    @classmethod
    def _shutdown(cls) -> None:
        if cls.proxy.poll() is None:
            cls.proxy.terminate()
            try:
                cls.proxy.wait(10)
            except subprocess.TimeoutExpired:
                cls.proxy.kill()
                cls.proxy.wait(10)
        cls.proxy_log.close()
        cls.upstream.stop()
        cls.tmp.cleanup()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shutdown()

    def http(self) -> httpx.Client:
        return httpx.Client(base_url=self.base, timeout=10.0, trust_env=False, follow_redirects=False)

    def bearer(self, token: Optional[str] = None) -> Dict[str, str]:
        return {"Authorization": f"Bearer {token or self.TOKEN}"}

    def test_requests_without_valid_token_are_refused(self) -> None:
        with self.http() as c:
            anon = c.get("/system_stats")
            self.assertEqual(anon.status_code, 401)
            self.assertIn("Bearer", anon.headers.get("www-authenticate", ""))
            self.assertIn("c2a_token", anon.text)
            self.assertEqual(c.get("/system_stats", headers=self.bearer("wrong-token")).status_code, 401)
            self.assertEqual(c.post("/prompt", json={"prompt": {}}).status_code, 401)
            self.assertEqual(c.get("/system_stats", params={"c2a_token": "wrong-token"}).status_code, 401)

    def test_bearer_token_is_accepted_and_never_forwarded(self) -> None:
        with self.http() as c:
            stats = c.get("/system_stats", headers=self.bearer())
            self.assertEqual(stats.status_code, 200)
            self.assertEqual(stats.json()["system"]["comfyui_version"], "fake")

            resp = c.post(
                "/prompt",
                json={"prompt": {"3": {"class_type": "KSampler"}}, "client_id": "c-1"},
                headers={**self.bearer(), "Cookie": f"theme=dark; c2a_comfy_token={self.TOKEN}"},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertEqual(body["body"]["client_id"], "c-1")
            self.assertIsNone(body["seen_authorization"])
            self.assertEqual(body["seen_cookie"], "theme=dark")

    def test_browser_login_sets_cookie_and_strips_token(self) -> None:
        with self.http() as c:
            login = c.get("/echo", params={"c2a_token": self.TOKEN, "x": "1"})
            self.assertEqual(login.status_code, 302)
            self.assertEqual(login.headers["location"], "/echo?x=1")
            set_cookie = login.headers.get("set-cookie", "")
            self.assertIn("c2a_comfy_token=", set_cookie)
            self.assertIn("httponly", set_cookie.lower())
            self.assertIn("samesite=lax", set_cookie.lower())

            followed = c.get("/echo", params={"x": "1"})  # cookie jar now carries the login cookie
            self.assertEqual(followed.status_code, 200, followed.text)
            self.assertEqual(followed.json()["query"], {"x": "1"})

    def test_preflight_and_binary_streaming(self) -> None:
        with self.http() as c:
            preflight = c.options(
                "/prompt",
                headers={"Origin": "https://ui.example", "Access-Control-Request-Method": "POST"},
            )
            self.assertNotEqual(preflight.status_code, 401)

            view = c.get("/view", params={"filename": "out.mp4"}, headers=self.bearer())
            self.assertEqual(view.status_code, 200)
            self.assertEqual(view.content, _FakeComfyUpstream.VIEW_BYTES)
            self.assertEqual(int(view.headers["content-length"]), len(_FakeComfyUpstream.VIEW_BYTES))
            self.assertEqual(view.headers["content-type"], "video/mp4")

            redirect = c.get("/redirect", headers=self.bearer())
            self.assertEqual(redirect.status_code, 302)
            self.assertEqual(redirect.headers["location"], "/system_stats")

    def test_websocket_is_bridged_only_with_token(self) -> None:
        async def scenario() -> List[Any]:
            results: List[Any] = []
            async with aiohttp.ClientSession(trust_env=False) as sess:
                async with sess.ws_connect(f"{self.base}/ws?clientId=abc", headers=self.bearer()) as ws:
                    hello = await ws.receive(timeout=10)
                    results.append(json.loads(hello.data))
                    await ws.send_str("hi")
                    results.append((await ws.receive(timeout=10)).data)
                    await ws.send_bytes(b"\x00\x01binary")
                    results.append((await ws.receive(timeout=10)).data)
                try:
                    async with sess.ws_connect(f"{self.base}/ws?clientId=anon"):
                        results.append("unexpected-success")
                except aiohttp.WSServerHandshakeError as exc:
                    results.append(exc.status)
            return results

        hello, text_echo, binary_echo, anon_status = asyncio.run(scenario())
        self.assertEqual(hello, {"type": "status", "client_id": "abc"})
        self.assertEqual(text_echo, "echo:hi")
        self.assertEqual(binary_echo, b"\x00\x01binary")
        self.assertEqual(anon_status, 401)


if __name__ == "__main__":
    unittest.main()
