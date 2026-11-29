"""Comprehensive automated verification suite for Colab2API.

Runs completely isolated against temporary SQLite databases, temporary output
directories, local mock ComfyUI/Qwen HTTP+WebSocket servers, and mocked Colab
CLI calls. NEVER provisions real billable Google Colab GPU VMs.

Compatible with both `python -m unittest discover -s tests -v` and `pytest`.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import tempfile
import threading
import time
import unittest
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, patch

from aiohttp import web

from colab2api import OUTPUTS_DIR as REAL_OUTPUTS_DIR
from colab2api import colab_manager as cm_mod
from colab2api.colab_manager import (
    ColabManager,
    build_colab_new_cmd,
    extract_tunnel_url,
    parse_sessions_output,
    parse_usage_output,
    parse_whoami_output,
    set_colab_manager,
)
from colab2api.db import Database, set_db, utc_now_iso
from colab2api.recipes import (
    build_minimax_h3_graph,
    build_qwen_edit_payload,
    build_qwen_generate_payload,
    get_recipe_scripts,
    parse_image_size,
    snap_h3_frames,
)
from colab2api.router import GatewayRouter, set_router
from colab2api.schemas import AccountCreate, ApiKeyCreate, ManualNodeCreate, NodeCreate
from main import create_app
from tests._local_client import local_test_client


def _make_minimal_png(width: int = 4, height: int = 4, rgb: Tuple[int, int, int] = (29, 78, 216)) -> bytes:
    """Create a valid minimal RGB PNG byte buffer with zero external dependencies."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )


FAKE_PNG_BYTES = _make_minimal_png()
FAKE_PNG_B64 = base64.b64encode(FAKE_PNG_BYTES).decode("ascii")
FAKE_MP4_BYTES = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + (b"\x00" * 512)


class _MockUpstreamServer:
    """Background aiohttp server simulating ComfyUI (HTTP+WS) and Qwen-Image-2.1 workers."""

    def __init__(self, *, fail_generate: bool = False, slow_video_sec: float = 0.05) -> None:
        self.fail_generate = fail_generate
        self.slow_video_sec = slow_video_sec
        self.health_online = True
        self.queue_running = 0
        self.queue_pending = 0
        self.requests: List[Dict[str, Any]] = []
        self.interrupted = False
        self.uploaded_images: List[str] = []
        self._history: Dict[str, Any] = {}
        self._ws_clients: Dict[str, web.WebSocketResponse] = {}
        self._bg_tasks: List[asyncio.Task] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._runner: Optional[web.AppRunner] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self.base_url: str = ""

    def start(self) -> str:
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10.0):
            raise RuntimeError("Mock upstream server failed to start")
        return self.base_url

    async def _shutdown_async(self) -> None:
        for t in list(self._bg_tasks):
            if not t.done():
                t.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()
        for ws in list(self._ws_clients.values()):
            if not ws.closed:
                await ws.close()
        if self._runner:
            await self._runner.cleanup()

    def stop(self) -> None:
        if self._loop and self._runner:
            fut = asyncio.run_coroutine_threadsafe(self._shutdown_async(), self._loop)
            try:
                fut.result(timeout=5.0)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=5.0)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        loop.run_until_complete(self._start_app())
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    async def _start_app(self) -> None:
        app = web.Application(client_max_size=16 * 1024 * 1024)
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/system_stats", self._handle_system_stats)
        app.router.add_get("/queue", self._handle_queue)
        app.router.add_post("/generate", self._handle_qwen_generate)
        app.router.add_post("/edit", self._handle_qwen_edit)
        app.router.add_post("/upload/image", self._handle_comfy_upload)
        app.router.add_post("/prompt", self._handle_comfy_prompt)
        app.router.add_get("/history/{prompt_id}", self._handle_comfy_history)
        app.router.add_get("/view", self._handle_comfy_view)
        app.router.add_post("/interrupt", self._handle_comfy_interrupt)
        app.router.add_get("/ws", self._handle_comfy_ws)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{port}"
        self._runner = runner

    async def _handle_health(self, request: web.Request) -> web.Response:
        if not self.health_online:
            return web.json_response({"status": "down"}, status=503)
        return web.json_response(
            {
                "status": "ok",
                "service": "mock-worker",
                "queue_running": self.queue_running,
                "queue_pending": self.queue_pending,
            }
        )

    async def _handle_system_stats(self, request: web.Request) -> web.Response:
        if not self.health_online:
            return web.json_response({"error": "offline"}, status=503)
        return web.json_response(
            {
                "system": {
                    "comfyui_version": "0.46.0",
                    "pytorch_version": "2.6.0+cu126",
                    "ram_total": 176 * (1024**3),
                    "ram_free": 140 * (1024**3),
                },
                "devices": [
                    {
                        "name": "cuda:0 NVIDIA RTX PRO 6000 : cudaMallocAsync",
                        "type": "cuda",
                        "vram_total": 96 * (1024**3),
                        "vram_free": 72 * (1024**3),
                    }
                ],
                "queue_running": self.queue_running,
                "queue_pending": self.queue_pending,
            }
        )

    async def _handle_queue(self, request: web.Request) -> web.Response:
        if not self.health_online:
            return web.json_response({"error": "offline"}, status=503)
        return web.json_response(
            {
                "queue_running": [1] * self.queue_running,
                "queue_pending": [1] * self.queue_pending,
            }
        )

    async def _handle_qwen_generate(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append({"path": "/generate", "body": body})
        if self.fail_generate:
            return web.json_response({"detail": "simulated GPU OOM"}, status=500)
        n = int(body.get("n", 1))
        images = [
            {
                "b64_png": FAKE_PNG_B64,
                "seed": int(body.get("seed", 42)) + i,
                "width": int(body.get("width", 1024)),
                "height": int(body.get("height", 1024)),
            }
            for i in range(n)
        ]
        return web.json_response({"images": images, "model": body.get("model"), "elapsed_sec": 0.12})

    async def _handle_qwen_edit(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append({"path": "/edit", "body": body})
        if self.fail_generate:
            return web.json_response({"detail": "simulated edit failure"}, status=500)
        images_b64 = body.get("images_b64") or []
        if not images_b64:
            return web.json_response({"detail": "images_b64 required"}, status=400)
        return web.json_response(
            {
                "images": [{"b64_png": FAKE_PNG_B64, "seed": 7, "width": 1024, "height": 1024}],
                "model": body.get("model"),
                "elapsed_sec": 0.15,
            }
        )

    async def _handle_comfy_upload(self, request: web.Request) -> web.Response:
        reader = await request.multipart()
        saved_name = "uploaded.png"
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "image":
                saved_name = part.filename or "uploaded.png"
                await part.read()
        self.uploaded_images.append(saved_name)
        return web.json_response({"name": saved_name, "subfolder": "", "type": "input"})

    async def _handle_comfy_prompt(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append({"path": "/prompt", "body": body})
        if self.fail_generate:
            return web.json_response({"error": "simulated prompt error"}, status=500)
        pid = f"pid-{len(self._history) + 1}"
        client_id = str(body.get("client_id") or "")
        self._bg_tasks.append(asyncio.create_task(self._simulate_comfy_execution(pid, client_id)))
        return web.json_response({"prompt_id": pid})

    async def _simulate_comfy_execution(self, pid: str, client_id: str) -> None:
        # Give WS listener a brief moment to connect and emit ComfyUI 0.46 progress_state
        await asyncio.sleep(self.slow_video_sec)
        ws = self._ws_clients.get(client_id)
        if ws and not ws.closed:
            try:
                await ws.send_json(
                    {
                        "type": "progress_state",
                        "data": {
                            "prompt_id": pid,
                            "nodes": {
                                "11": {
                                    "state": "running",
                                    "value": 4,
                                    "max": 8,
                                }
                            },
                        },
                    }
                )
            except Exception:
                pass
        await asyncio.sleep(self.slow_video_sec)
        if self.interrupted:
            return
        self._history[pid] = {
            "status": {"status_str": "success", "completed": True},
            "outputs": {
                "15": {
                    "videos": [
                        {
                            "filename": f"mock_{pid}.mp4",
                            "subfolder": "video",
                            "type": "output",
                            "metadata": {"duration": 5.17},
                        }
                    ]
                }
            },
        }

    async def _handle_comfy_history(self, request: web.Request) -> web.Response:
        pid = request.match_info["prompt_id"]
        if pid in self._history:
            return web.json_response({pid: self._history[pid]})
        return web.json_response({})

    async def _handle_comfy_view(self, request: web.Request) -> web.Response:
        return web.Response(body=FAKE_MP4_BYTES, content_type="video/mp4")

    async def _handle_comfy_interrupt(self, request: web.Request) -> web.Response:
        self.interrupted = True
        for ws in list(self._ws_clients.values()):
            if not ws.closed:
                try:
                    await ws.send_json({"type": "execution_interrupted", "data": {}})
                except Exception:
                    pass
        return web.json_response({"ok": True})

    async def _handle_comfy_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        cid = request.query.get("clientId", "")
        if cid:
            self._ws_clients[cid] = ws
        try:
            async for _ in ws:
                pass
        finally:
            self._ws_clients.pop(cid, None)
        return ws


class TestDatabaseAndRecipes(unittest.TestCase):
    """Tests SQLite schema initialization, seeding, CRUD, and recipe builders."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db_path = self.tmp_path / "test.db"
        self.outputs_dir = self.tmp_path / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_schema_seeding_and_outputs_import_idempotent(self) -> None:
        sample_mp4 = self.outputs_dir / "sample_video.mp4"
        sample_mp4.write_bytes(FAKE_MP4_BYTES)
        history = [
            {
                "job_id": "seed-vid-001",
                "filename": "sample_video.mp4",
                "prompt": "Ocean waves crashing at dusk",
                "mode": "t2v",
                "precision": "bf16",
                "speed": "turbo_8",
                "width": 1344,
                "height": 768,
                "duration": 5.17,
                "frames": 124,
                "steps": 8,
                "seed": 12345,
                "created_at": "2026-11-28 21:51:28",
            }
        ]
        (self.outputs_dir / "history.json").write_text(json.dumps(history), encoding="utf-8")

        db = Database(self.db_path)
        s1 = db.seed_defaults(detect_cli=False, outputs_dir=self.outputs_dir)
        self.assertTrue(s1["account_seeded"])
        self.assertTrue(s1["api_key_seeded"])
        self.assertEqual(s1["imported_videos"], 1)

        # Verify idempotency on second call
        s2 = db.seed_defaults(detect_cli=False, outputs_dir=self.outputs_dir)
        self.assertFalse(s2["account_seeded"])
        self.assertFalse(s2["api_key_seeded"])
        self.assertEqual(s2["imported_videos"], 0)

        job = db.get_job("seed-vid-001")
        self.assertIsNotNone(job)
        assert job is not None
        self.assertEqual(job.video_url, "/media/sample_video.mp4")
        self.assertEqual(job.model, "minimax-h3-bf16")
        self.assertEqual(job.status, "completed")

        # Also test read-only import against real workspace outputs/history.json
        if (REAL_OUTPUTS_DIR / "history.json").exists():
            db_real = Database(self.tmp_path / "real_seed.db")
            summary_real = db_real.seed_defaults(detect_cli=False, outputs_dir=REAL_OUTPUTS_DIR)
            self.assertGreaterEqual(summary_real["imported_videos"], 1)

    def test_crud_accounts_nodes_keys_logs_settings(self) -> None:
        db = Database(self.db_path)
        db.seed_defaults(detect_cli=False, outputs_dir=self.outputs_dir)

        # Accounts CRUD
        acc = db.create_account(AccountCreate(name="Secondary", email="user2@example.com"))
        self.assertEqual(acc.email, "user2@example.com")
        acc_upd = db.update_account(acc.id, balance_cu=123.45, usage_rate_cu_hr=4.8)
        assert acc_upd is not None
        self.assertEqual(acc_upd.balance_cu, 123.45)
        self.assertTrue(db.delete_account(acc.id))
        self.assertIsNone(db.get_account(acc.id))

        # Nodes CRUD
        node = db.create_node(
            {
                "name": "test-node",
                "source": "manual",
                "recipe_id": "qwen-image-2.1",
                "backend_type": "qwen_http",
                "gpu_tier": "L4",
                "status": "online",
                "public_url": "http://127.0.0.1:9999/",
                "models": ["qwen-image-2.1-turbo"],
            }
        )
        self.assertEqual(node.public_url, "http://127.0.0.1:9999")
        upd_node = db.update_node(node.id, priority=99, queue_running=2)
        assert upd_node is not None
        self.assertEqual(upd_node.priority, 99)
        self.assertEqual(upd_node.queue_running, 2)
        self.assertTrue(db.delete_node(node.id))

        # API keys CRUD & validation
        k = db.create_api_key(
            ApiKeyCreate(
                name="Limited",
                allowed_models=["qwen-image-2.1-turbo"],
                quota_limit=1,
            )
        )
        ok, rec, err, code = db.validate_api_key(k.key, model="qwen-image-2.1-turbo")
        self.assertTrue(ok)
        self.assertEqual(code, 200)
        ok, _, _, code = db.validate_api_key(k.key, model="minimax-h3")
        self.assertFalse(ok)
        self.assertEqual(code, 403)
        db.increment_api_key_usage(k.id)
        ok, _, _, code = db.validate_api_key(k.key, model="qwen-image-2.1-turbo")
        self.assertFalse(ok)
        self.assertEqual(code, 429)
        db.update_api_key(k.id, {"enabled": False})
        ok, _, _, code = db.validate_api_key(k.key, model="qwen-image-2.1-turbo")
        self.assertFalse(ok)
        self.assertEqual(code, 403)
        self.assertTrue(db.delete_api_key(k.id))

        # Logs & 24h stats
        db.create_request_log(
            {"endpoint": "/v1/models", "method": "GET", "status_code": 200, "latency_ms": 12.0}
        )
        db.create_request_log(
            {
                "endpoint": "/v1/images/generations",
                "method": "POST",
                "model": "qwen-image-2.1-turbo",
                "status_code": 503,
                "latency_ms": 8.0,
                "error_detail": "no node",
            }
        )
        items, total = db.list_request_logs(search="qwen")
        self.assertEqual(total, 1)
        self.assertEqual(len(items), 1)
        stats = db.get_request_stats_24h()
        self.assertEqual(stats["total_requests"], 2)
        self.assertEqual(stats["success_requests"], 1)
        self.assertEqual(stats["error_requests"], 1)
        self.assertEqual(stats["success_rate"], 50.0)

        # Settings
        st = db.update_settings({"default_auto_idle_minutes": 45, "require_api_key": False})
        self.assertEqual(st.default_auto_idle_minutes, 45)
        self.assertFalse(st.require_api_key)

    def test_recipes_builders_and_ascii_safety(self) -> None:
        self.assertEqual((snap_h3_frames(5.0) - 5) % 17, 0)
        self.assertEqual(parse_image_size("1344x768"), (1344, 768))
        graph, steps = build_minimax_h3_graph(
            prompt="sunset",
            precision="bf16",
            speed="turbo_4",
            first_frame_name="f.png",
            last_frame_name="l.png",
        )
        self.assertEqual(steps, 4)
        self.assertIn("20", graph)
        self.assertIn("21", graph)

        q_gen = build_qwen_generate_payload(prompt="cat", model="qwen-image-2.1-turbo")
        self.assertEqual(q_gen["steps"], 8)
        self.assertEqual(q_gen["cfg_scale"], 1.0)
        q_edit = build_qwen_edit_payload(prompt="make blue", images_b64=[FAKE_PNG_B64])
        self.assertEqual(q_edit["steps"], 8)

        # Verify all remote Colab scripts are pure ASCII (required for Windows colab exec -f)
        for rid in ("minimax-h3", "qwen-image-2.1", "comfyui-base"):
            for stage, fname, src in get_recipe_scripts(rid):
                self.assertTrue(src.isascii(), f"Non-ASCII char in {rid}/{stage}/{fname}")


class TestColabManagerCLIAndWatchdog(unittest.IsolatedAsyncioTestCase):
    """Tests Colab CLI flags, parsers, mocked deploy pipeline, and auto-idle watchdog."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db = Database(self.tmp_path / "cm.db")
        self.db.seed_defaults(detect_cli=False, outputs_dir=self.tmp_path / "outputs")
        self.sessions_dir = self.tmp_path / "sessions"
        self.scripts_dir = self.tmp_path / "scripts"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.scripts_dir.mkdir(parents=True, exist_ok=True)
        self.mgr = ColabManager(db=self.db, colab_bin="colab")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_colab_new_cmd_gpu_shapes_and_high_mem(self) -> None:
        # G4, L4 & H100 MUST omit --high-mem even when high_mem=True (Google rejects shape=hm with 400)
        for gpu in ("G4", "L4", "H100"):
            cmd, _ = build_colab_new_cmd(
                session_name="s1",
                gpu_tier=gpu,
                high_mem=True,
                config_path="/tmp/s1.json",
            )
            self.assertIn("--gpu", cmd)
            self.assertIn(gpu, cmd)
            self.assertNotIn("--high-mem", cmd)
            self.assertIn("--config", cmd)

        # TPUs omit --high-mem and use --tpu
        cmd_tpu, _ = build_colab_new_cmd(session_name="tpu1", gpu_tier="V5E1", high_mem=True)
        self.assertIn("--tpu", cmd_tpu)
        self.assertIn("V5E1", cmd_tpu)
        self.assertNotIn("--gpu", cmd_tpu)
        self.assertNotIn("--high-mem", cmd_tpu)

        # A100 & T4 honor high_mem=True and high_mem=False
        for gpu in ("A100", "T4"):
            cmd_hi, _ = build_colab_new_cmd(session_name="s2", gpu_tier=gpu, high_mem=True)
            self.assertIn("--gpu", cmd_hi)
            self.assertIn("--high-mem", cmd_hi)
            cmd_lo, _ = build_colab_new_cmd(session_name="s2", gpu_tier=gpu, high_mem=False)
            self.assertNotIn("--high-mem", cmd_lo)

        # CPU omits --gpu and --tpu
        cmd_cpu, _ = build_colab_new_cmd(session_name="cpu1", gpu_tier="CPU", high_mem=True)
        self.assertNotIn("--gpu", cmd_cpu)
        self.assertNotIn("--tpu", cmd_cpu)
        self.assertIn("--high-mem", cmd_cpu)

    def test_parsers_whoami_usage_sessions_tunnel(self) -> None:
        who = parse_whoami_output("Email: alice@example.com\nAuth provider: OAuth2\n")
        self.assertEqual(who["email"], "alice@example.com")
        self.assertEqual(who["auth_provider"], "oauth2")

        use = parse_usage_output(
            "Current balance: 2489.77 compute units\nUsage rate: 13.50/hr\nActive assignments: 1\n"
        )
        self.assertAlmostEqual(use["balance_cu"], 2489.77)
        self.assertAlmostEqual(use["usage_rate_cu_hr"], 13.5)
        self.assertEqual(use["active_assignments"], 1)

        sess_txt = (
            "[?] m-s-abc123 | Hardware: G4 | Shape: STANDARD | Variant: GPU\n"
            "[node-01] m-s-def456 | Hardware: L4 | Shape: STANDARD | Variant: GPU\n"
        )
        parsed = parse_sessions_output(sess_txt, account_id="acc-default")
        self.assertEqual(len(parsed), 2)
        self.assertTrue(parsed[0].is_orphan)
        self.assertEqual(parsed[0].endpoint, "m-s-abc123")
        self.assertEqual(parsed[0].accelerator, "G4")
        self.assertFalse(parsed[1].is_orphan)
        self.assertEqual(parsed[1].tracked_node_id, "node-01")

        url = extract_tunnel_url("Booting...\nPUBLIC_URL: https://demo-tunnel-99.trycloudflare.com\nDONE")
        self.assertEqual(url, "https://demo-tunnel-99.trycloudflare.com")

    async def test_mocked_deploy_pipeline_with_503_retry(self) -> None:
        with patch.object(cm_mod, "SESSIONS_DIR", self.sessions_dir), patch.object(
            cm_mod, "SCRIPTS_DIR", self.scripts_dir
        ):
            node = await self.mgr.create_colab_node(
                NodeCreate(
                    name="mock-qwen",
                    recipe_id="qwen-image-2.1",
                    gpu_tier="L4",
                    high_mem=True,  # Must be sanitized to False for L4
                    auto_deploy=False,
                )
            )
            self.assertFalse(node.high_mem)

            calls: List[List[str]] = []

            async def fake_run_cli(cmd, env, *, node_id=None, stage="", timeout=None):
                calls.append(cmd)
                if "new" in cmd:
                    if sum(1 for c in calls if "new" in c) == 1:
                        return 1, "HTTP 503 Service Unavailable"
                    return 0, "Session created"
                if stage == "starting":
                    return 0, "PUBLIC_URL: https://mock-qwen-node.trycloudflare.com\nSTART_QWEN_IMAGE_DONE"
                return 0, f"{stage} ok"

            with patch.object(self.mgr, "run_cli", side_effect=fake_run_cli), patch.object(
                self.mgr, "_read_session_endpoint", return_value="m-s-mocked99"
            ), patch("colab2api.colab_manager.asyncio.sleep", new=AsyncMock()):
                deployed = await self.mgr.deploy_node(node.id)

            self.assertEqual(deployed.status, "online")
            self.assertEqual(deployed.public_url, "https://mock-qwen-node.trycloudflare.com")
            self.assertEqual(deployed.colab_endpoint, "m-s-mocked99")
            # 2 `colab new` attempts (1st 503 retry + 2nd ok) + 3 script exec stages
            self.assertEqual(len(calls), 5)
            self.assertNotIn("--high-mem", calls[0])
            self.assertGreater(len(self.mgr.get_node_logs(node.id)), 0)

    async def test_auto_idle_watchdog_stops_only_expired_idle_colab_nodes(self) -> None:
        now = datetime.now(timezone.utc)
        old_ts = (now - timedelta(minutes=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
        recent_ts = (now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")

        expired = self.db.create_node(
            {
                "name": "expired-colab",
                "source": "colab",
                "status": "online",
                "public_url": "https://a.trycloudflare.com",
                "auto_idle_minutes": 30,
                "last_used_at": old_ts,
                "queue_running": 0,
            }
        )
        busy = self.db.create_node(
            {
                "name": "busy-colab",
                "source": "colab",
                "status": "online",
                "public_url": "https://b.trycloudflare.com",
                "auto_idle_minutes": 30,
                "last_used_at": old_ts,
                "queue_running": 1,
            }
        )
        fresh = self.db.create_node(
            {
                "name": "fresh-colab",
                "source": "colab",
                "status": "online",
                "public_url": "https://c.trycloudflare.com",
                "auto_idle_minutes": 30,
                "last_used_at": recent_ts,
            }
        )
        disabled = self.db.create_node(
            {
                "name": "disabled-idle",
                "source": "colab",
                "status": "online",
                "public_url": "https://d.trycloudflare.com",
                "auto_idle_minutes": 0,
                "last_used_at": old_ts,
            }
        )
        manual = self.db.create_node(
            {
                "name": "manual-node",
                "source": "manual",
                "status": "online",
                "public_url": "http://127.0.0.1:8188",
                "auto_idle_minutes": 10,
                "last_used_at": old_ts,
            }
        )

        stopped = await self.mgr.check_idle_nodes_once(now=now)
        self.assertEqual(stopped, [expired.id])
        self.assertEqual(self.db.get_node(expired.id).status, "stopped")  # type: ignore[union-attr]
        self.assertEqual(self.db.get_node(busy.id).status, "online")  # type: ignore[union-attr]
        self.assertEqual(self.db.get_node(fresh.id).status, "online")  # type: ignore[union-attr]
        self.assertEqual(self.db.get_node(disabled.id).status, "online")  # type: ignore[union-attr]
        self.assertEqual(self.db.get_node(manual.id).status, "online")  # type: ignore[union-attr]


class TestGatewayAPIAndRouting(unittest.TestCase):
    """End-to-end tests for OpenAI /v1/*, Admin /admin/api/*, LB, failover, and health checks."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db_path = self.tmp_path / "gateway.db"
        self.outputs_dir = self.tmp_path / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self.db = Database(self.db_path)
        self.db.seed_defaults(detect_cli=False, outputs_dir=self.outputs_dir)
        set_db(self.db)

        self.router = GatewayRouter(db=self.db, outputs_dir=self.outputs_dir)
        set_router(self.router)

        self.mgr = ColabManager(db=self.db, colab_bin="colab")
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
        self.mock_comfy = _MockUpstreamServer(slow_video_sec=0.05)
        self.mock_comfy_url = self.mock_comfy.start()
        self.extra_servers: List[_MockUpstreamServer] = []

    def tearDown(self) -> None:
        self._client_cm.__exit__(None, None, None)
        self.mock_qwen.stop()
        self.mock_comfy.stop()
        for srv in self.extra_servers:
            srv.stop()
        self.tmp.cleanup()

    def _add_online_qwen_node(
        self,
        *,
        name: str = "qwen-node-1",
        url: Optional[str] = None,
        priority: int = 10,
        queue_running: int = 0,
        status: str = "online",
    ):
        return self.db.create_node(
            {
                "name": name,
                "source": "manual",
                "recipe_id": "qwen-image-2.1",
                "backend_type": "qwen_http",
                "gpu_tier": "L4",
                "status": status,
                "public_url": url or self.mock_qwen_url,
                "models": ["qwen-image-2.1-turbo", "qwen-image-2.1", "qwen-image-edit-2.1"],
                "priority": priority,
                "queue_running": queue_running,
            }
        )

    def _add_online_comfy_node(
        self,
        *,
        name: str = "h3-node-1",
        url: Optional[str] = None,
        priority: int = 10,
        status: str = "online",
    ):
        return self.db.create_node(
            {
                "name": name,
                "source": "manual",
                "recipe_id": "minimax-h3",
                "backend_type": "comfyui",
                "gpu_tier": "G4",
                "status": status,
                "public_url": url or self.mock_comfy_url,
                "models": ["minimax-h3", "minimax-h3-bf16", "minimax-h3-int8", "minimax-h3-turbo"],
                "priority": priority,
            }
        )

    def test_api_key_auth_allowlist_disabled_and_logging(self) -> None:
        # Missing key -> 401
        r = self.client.get("/v1/models")
        self.assertEqual(r.status_code, 401)

        # Invalid key -> 401
        r = self.client.get("/v1/models", headers={"Authorization": "Bearer sk-invalid-key"})
        self.assertEqual(r.status_code, 401)

        # Disabled/revoked key -> 403
        disabled_key = self.db.create_api_key(ApiKeyCreate(name="Revoked", enabled=False))
        r = self.client.get("/v1/models", headers={"Authorization": f"Bearer {disabled_key.key}"})
        self.assertEqual(r.status_code, 403)

        # Model allowlist enforcement -> 403 for disallowed model, 200 for allowed
        self._add_online_qwen_node()
        scoped_key = self.db.create_api_key(
            ApiKeyCreate(name="ImageOnly", allowed_models=["qwen-image-2.1-turbo"])
        )
        r_denied = self.client.post(
            "/v1/videos/generations",
            headers={"Authorization": f"Bearer {scoped_key.key}"},
            json={"model": "minimax-h3", "prompt": "waves"},
        )
        self.assertEqual(r_denied.status_code, 403)

        r_ok = self.client.post(
            "/v1/images/generations",
            headers={"Authorization": f"Bearer {scoped_key.key}"},
            json={"model": "qwen-image-2.1-turbo", "prompt": "a red cube"},
        )
        self.assertEqual(r_ok.status_code, 200)

        # Verify request logs recorded and usage incremented
        refreshed_key = self.db.get_api_key(scoped_key.id)
        assert refreshed_key is not None
        self.assertEqual(refreshed_key.total_requests, 1)
        logs, total = self.db.list_request_logs(api_key_id=scoped_key.id)
        self.assertGreaterEqual(total, 2)
        self.assertTrue(any(l.status_code == 200 and l.endpoint == "/v1/images/generations" for l in logs))
        self.assertTrue(any(l.status_code == 403 and l.endpoint == "/v1/videos/generations" for l in logs))

    def test_v1_models_and_503_no_online_node(self) -> None:
        r_models = self.client.get("/v1/models", headers=self.auth_headers)
        self.assertEqual(r_models.status_code, 200)
        body = r_models.json()
        self.assertEqual(body["object"], "list")
        ids = {m["id"]: m for m in body["data"]}
        self.assertIn("minimax-h3", ids)
        self.assertIn("qwen-image-2.1-turbo", ids)
        self.assertFalse(ids["qwen-image-2.1-turbo"]["online"])

        # Clean 503 with recommended recipe when no online node matches
        r_503 = self.client.post(
            "/v1/images/generations",
            headers=self.auth_headers,
            json={"model": "qwen-image-2.1-turbo", "prompt": "mountain"},
        )
        self.assertEqual(r_503.status_code, 503)
        err = r_503.json()["error"]
        self.assertEqual(err["code"], "no_online_node")
        self.assertEqual(err["recommended_recipe"], "qwen-image-2.1")
        self.assertEqual(err["recommended_gpu"], "L4")

        # Add online node -> /v1/models reports online=True
        self._add_online_qwen_node()
        r_models2 = self.client.get("/v1/models", headers=self.auth_headers)
        ids2 = {m["id"]: m for m in r_models2.json()["data"]}
        self.assertTrue(ids2["qwen-image-2.1-turbo"]["online"])
        self.assertEqual(ids2["qwen-image-2.1-turbo"]["online_nodes"], 1)

    def test_v1_images_generations_url_and_b64_and_edits(self) -> None:
        self._add_online_qwen_node()

        # 1. Generations with response_format=url
        r_url = self.client.post(
            "/v1/images/generations",
            headers=self.auth_headers,
            json={
                "model": "qwen-image-2.1-turbo",
                "prompt": "architectural glass pavilion",
                "size": "1344x768",
                "response_format": "url",
            },
        )
        self.assertEqual(r_url.status_code, 200)
        data = r_url.json()
        self.assertEqual(len(data["data"]), 1)
        media_path = data["data"][0]["media_path"]
        self.assertTrue(media_path.startswith("/media/"))
        self.assertTrue(data["data"][0]["url"].endswith(media_path))

        # Verify saved PNG is served via /media/ and /api/outputs/
        r_media = self.client.get(media_path)
        self.assertEqual(r_media.status_code, 200)
        self.assertEqual(r_media.content, FAKE_PNG_BYTES)
        fname = media_path.split("/")[-1]
        r_legacy = self.client.get(f"/api/outputs/{fname}")
        self.assertEqual(r_legacy.status_code, 200)
        self.assertEqual(r_legacy.content, FAKE_PNG_BYTES)

        # 2. Generations with response_format=b64_json
        r_b64 = self.client.post(
            "/v1/images/generations",
            headers=self.auth_headers,
            json={
                "model": "qwen-image-2.1-turbo",
                "prompt": "studio portrait",
                "response_format": "b64_json",
            },
        )
        self.assertEqual(r_b64.status_code, 200)
        decoded = base64.b64decode(r_b64.json()["data"][0]["b64_json"])
        self.assertEqual(decoded, FAKE_PNG_BYTES)

        # 3. Multipart /v1/images/edits
        r_edit = self.client.post(
            "/v1/images/edits",
            headers=self.auth_headers,
            data={"prompt": "turn sky golden sunset", "model": "qwen-image-edit-2.1"},
            files=[
                ("image", ("ref1.png", io.BytesIO(FAKE_PNG_BYTES), "image/png")),
                ("image2", ("ref2.png", io.BytesIO(FAKE_PNG_BYTES), "image/png")),
            ],
        )
        self.assertEqual(r_edit.status_code, 200)
        edit_body = r_edit.json()
        self.assertEqual(len(edit_body["data"]), 1)
        edit_reqs = [req for req in self.mock_qwen.requests if req["path"] == "/edit"]
        self.assertEqual(len(edit_reqs), 1)
        self.assertEqual(len(edit_reqs[0]["body"]["images_b64"]), 2)

    def test_v1_videos_generations_progress_media_range_and_cancel(self) -> None:
        self._add_online_comfy_node()

        # Submit multipart I2V video job
        r_start = self.client.post(
            "/v1/videos/generations",
            headers=self.auth_headers,
            data={
                "prompt": "drone pan over alpine lake with wind sound",
                "model": "minimax-h3-bf16",
                "mode": "i2v",
                "speed": "turbo_8",
                "duration": "5.0",
            },
            files={"first_frame": ("start.png", io.BytesIO(FAKE_PNG_BYTES), "image/png")},
        )
        self.assertEqual(r_start.status_code, 200)
        start_data = r_start.json()
        job_id = start_data["job_id"]
        self.assertEqual(start_data["total_steps"], 8)
        self.assertEqual((start_data["frames"] - 5) % 17, 0)

        # Poll until completed
        final_view = None
        for _ in range(40):
            r_poll = self.client.get(f"/v1/videos/generations/{job_id}", headers=self.auth_headers)
            self.assertEqual(r_poll.status_code, 200)
            final_view = r_poll.json()
            if final_view["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert final_view is not None
        self.assertEqual(final_view["status"], "completed", f"Unexpected video job state: {final_view}")
        self.assertEqual(final_view["progress_pct"], 100)
        self.assertTrue(final_view["video_url"].startswith("/media/"))
        self.assertGreaterEqual(len(self.mock_comfy.uploaded_images), 1)

        # Verify Range serving (HTTP 206) for MP4 scrubbing
        r_range = self.client.get(final_view["video_url"], headers={"Range": "bytes=0-15"})
        self.assertEqual(r_range.status_code, 206)
        self.assertEqual(len(r_range.content), 16)
        self.assertEqual(r_range.content, FAKE_MP4_BYTES[:16])

        # Test cancellation on a slow ComfyUI job
        slow_comfy = _MockUpstreamServer(slow_video_sec=5.0)
        self.extra_servers.append(slow_comfy)
        slow_url = slow_comfy.start()
        self.db.update_node(self.db.list_nodes()[0].id, public_url=slow_url)

        r_slow = self.client.post(
            "/v1/videos/generations",
            headers=self.auth_headers,
            json={"prompt": "slow render", "model": "minimax-h3"},
        )
        self.assertEqual(r_slow.status_code, 200)
        slow_jid = r_slow.json()["job_id"]
        time.sleep(0.1)
        r_cancel = self.client.post(
            f"/v1/videos/generations/{slow_jid}/cancel", headers=self.auth_headers
        )
        self.assertEqual(r_cancel.status_code, 200)
        self.assertEqual(r_cancel.json()["status"], "cancelled")
        self.assertTrue(slow_comfy.interrupted)

    def test_v1_chat_completions_multimodal_and_streaming(self) -> None:
        self._add_online_qwen_node()
        self._add_online_comfy_node()

        # 1. Text-to-image via chat
        r_img = self.client.post(
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "qwen-image-2.1-turbo",
                "messages": [{"role": "user", "content": "cyberpunk lantern alley"}],
            },
        )
        self.assertEqual(r_img.status_code, 200)
        content = r_img.json()["choices"][0]["message"]["content"]
        self.assertIn("![qwen-image-2.1-turbo]", content)
        self.assertEqual(r_img.json()["colab2api"]["kind"], "image")

        # 2. Inline data-URI image edit via multimodal chat
        r_chat_edit = self.client.post(
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "qwen-image-edit-2.1",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "add falling snow"},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{FAKE_PNG_B64}"},
                            },
                        ],
                    }
                ],
            },
        )
        self.assertEqual(r_chat_edit.status_code, 200)
        self.assertTrue(any(req["path"] == "/edit" for req in self.mock_qwen.requests))

        # 3. Video model chat with SSE stream=True
        r_sse = self.client.post(
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "minimax-h3",
                "stream": True,
                "messages": [{"role": "user", "content": "rain on window"}],
            },
        )
        self.assertEqual(r_sse.status_code, 200)
        self.assertIn("text/event-stream", r_sse.headers.get("content-type", ""))
        self.assertIn("data: [DONE]", r_sse.text)
        self.assertIn("/v1/videos/generations/", r_sse.text)

    def test_routing_lowest_queue_skips_offline_and_failover(self) -> None:
        bad_server = _MockUpstreamServer(fail_generate=True)
        self.extra_servers.append(bad_server)
        bad_url = bad_server.start()

        # Stopped & offline nodes must be skipped
        self._add_online_qwen_node(name="stopped", status="stopped", priority=100)
        self._add_online_qwen_node(name="offline", status="offline", priority=100)

        # Busy node (queue=3) vs idle node (queue=0)
        busy_node = self._add_online_qwen_node(name="busy-high-prio", priority=50, queue_running=3)
        failing_idle = self._add_online_qwen_node(
            name="failing-idle", url=bad_url, priority=30, queue_running=0
        )
        healthy_backup = self._add_online_qwen_node(
            name="healthy-backup", url=self.mock_qwen_url, priority=10, queue_running=0
        )

        # Candidates ordering: lowest queue first, then higher priority
        cands = self.router.select_candidates("qwen-image-2.1-turbo")
        self.assertEqual([c.id for c in cands], [failing_idle.id, healthy_backup.id, busy_node.id])

        # Request hits failing_idle first, fails over cleanly to healthy_backup!
        r = self.client.post(
            "/v1/images/generations",
            headers=self.auth_headers,
            json={"model": "qwen-image-2.1-turbo", "prompt": "failover test"},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["node_id"], healthy_backup.id)
        self.assertEqual(len(bad_server.requests), 1)
        self.assertEqual(len(self.mock_qwen.requests), 1)
        # Verify last_used_at updated
        updated_backup = self.db.get_node(healthy_backup.id)
        assert updated_backup is not None
        self.assertIsNotNone(updated_backup.last_used_at)

    def test_health_check_two_strike_debounce_and_admin_endpoints(self) -> None:
        node = self._add_online_comfy_node(name="health-target", url=self.mock_comfy_url)

        # Healthy probe updates telemetry
        r1 = self.client.post(f"/admin/api/nodes/{node.id}/health")
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.json()["ok"])
        self.assertEqual(r1.json()["node"]["gpu_name"], "NVIDIA RTX PRO 6000")
        self.assertEqual(r1.json()["node"]["vram_total_gb"], 96.0)
        self.assertEqual(r1.json()["node"]["vram_used_gb"], 24.0)

        # Strike 1 offline -> still "online" (debounce!)
        self.mock_comfy.health_online = False
        r2 = self.client.post(f"/admin/api/nodes/{node.id}/health")
        self.assertEqual(r2.status_code, 200)
        self.assertFalse(r2.json()["ok"])
        self.assertEqual(r2.json()["node"]["status"], "online")
        self.assertEqual(r2.json()["node"]["consecutive_failures"], 1)

        # Strike 2 offline -> transitions to "offline"
        r3 = self.client.post(f"/admin/api/nodes/{node.id}/health")
        self.assertEqual(r3.json()["node"]["status"], "offline")
        self.assertEqual(r3.json()["node"]["consecutive_failures"], 2)

        # Recovery -> resets consecutive_failures=0 and status="online"
        self.mock_comfy.health_online = True
        r4 = self.client.post(f"/admin/api/nodes/{node.id}/health")
        self.assertTrue(r4.json()["ok"])
        self.assertEqual(r4.json()["node"]["status"], "online")
        self.assertEqual(r4.json()["node"]["consecutive_failures"], 0)

        # Smoke-check admin endpoints
        self.assertEqual(self.client.get("/admin/api/dashboard").status_code, 200)
        recipes_resp = self.client.get("/admin/api/recipes")
        self.assertEqual(recipes_resp.status_code, 200)
        self.assertEqual(len(recipes_resp.json()["items"]), 3)
        self.assertGreaterEqual(len(recipes_resp.json()["gpus"]), 5)

        # Playground endpoint works without Authorization header
        self._add_online_qwen_node()
        pg = self.client.post(
            "/admin/api/playground/generate",
            json={"task_type": "image", "model": "qwen-image-2.1-turbo", "prompt": "playground test"},
        )
        self.assertEqual(pg.status_code, 200)
        self.assertEqual(len(pg.json()["images"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
