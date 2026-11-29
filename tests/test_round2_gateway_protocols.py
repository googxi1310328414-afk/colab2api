"""Round 2 Automated QA Verification Suite for Colab2API.

Covers every gate item in docs/AUDIT_PASS2_ROADMAP.md §3.2.3:
- All 5 routing strategies (least-busy, round-robin, weighted-priority,
  fill-first, sticky-session with fallback-safe binding) + per-group override.
- Model mapping resolution (exact, prefix, wildcard, per-node override,
  seeded dall-e-3 & sora-2) advertised in /v1/models & /v1beta/models and
  applied during routing.
- 3-state Circuit Breaker (closed -> open with exponential cooldown ->
  half_open single probe -> closed recovery / re-open), POST /admin/api/nodes/test-all,
  reset-circuit, batch-stop, and Wake-on-Demand HTTP 503 metadata.
- API Key governance: sliding-window RPM 429 + Retry-After, key & node
  concurrency slot saturation + guaranteed release, key expiration (403),
  CIDR allow_ips with X-Forwarded-For / X-Real-IP & Starlette Request (403 vs 200),
  and failed-job / failed-task quota refund.
- Gemini /v1beta/models, :generateContent (T2I, inlineData edit, video alias),
  and :predict (Imagen format) via x-goog-api-key and ?key=.
- Pure-FastAPI Streamable HTTP MCP /mcp JSON-RPC 2.0: GET discovery,
  initialize, notifications/initialized (202), ping, tools/list (all 7 tools),
  tools/call (list_models, list_gpu_nodes, get_cu_balance, generate_image,
  generate_video, get_job_status, stop_gpu_node), and resources/list+read.
- OpenAI /v1/chat/completions stream: true incremental SSE chunks & keepalives.
- Async Task Queue batch submission (/admin/api/tasks/batch), auto-retry,
  manual retry (/tasks/{id}/retry & /jobs/{id}/retry), cancel, reconciliation,
  Webhook payload builders (Feishu/Slack/Discord/Generic + HMAC signatures) &
  mock HTTP delivery/test-fire, Groups/Mappings CRUD, and /admin/api/analytics.

STRICT COST RULE: NEVER allocates real Google Colab GPU VMs. All upstream
inference servers and webhook receivers run on local mocked aiohttp servers.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

from aiohttp import web
from starlette.requests import Request as StarletteRequest

from colab2api.colab_manager import ColabManager, set_colab_manager
from colab2api.db import Database, set_db
from colab2api.rate_limiter import (
    ConcurrencyLimitError,
    RateLimiter,
    extract_client_ip,
    is_ip_allowed,
    set_rate_limiter,
)
from colab2api.router import (
    CIRCUIT_BACKOFF_SCHEDULE,
    GatewayRouter,
    NodeWakingError,
    set_router,
)
from colab2api.schemas import (
    ApiKeyCreate,
    GroupCreate,
    ModelMappingCreate,
    WebhookCreate,
)
from colab2api.webhooks import (
    WEBHOOK_EVENTS,
    WebhookDispatcher,
    build_discord_payload,
    build_feishu_payload,
    build_generic_payload,
    build_slack_payload,
    compute_feishu_sign,
    compute_hmac_sha256_hex,
    set_webhook_dispatcher,
)
from main import create_app
from tests._local_client import local_test_client
from tests.test_gateway import FAKE_MP4_BYTES, FAKE_PNG_B64, FAKE_PNG_BYTES


class _Round2MockServer:
    """Controllable local aiohttp server simulating Qwen, ComfyUI, and Webhook targets."""

    def __init__(
        self,
        *,
        label: str = "mock",
        fail_generate: bool = False,
        fail_health: bool = False,
        generate_delay_sec: float = 0.0,
        slow_video_sec: float = 0.04,
        fail_video_prompt: bool = False,
        webhook_status: int = 200,
    ) -> None:
        self.label = label
        self.fail_generate = fail_generate
        self.fail_health = fail_health
        self.generate_delay_sec = generate_delay_sec
        self.slow_video_sec = slow_video_sec
        self.fail_video_prompt = fail_video_prompt
        self.webhook_status = webhook_status
        self.queue_running = 0
        self.queue_pending = 0
        self.requests: List[Dict[str, Any]] = []
        self.webhook_hits: List[Dict[str, Any]] = []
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
            raise RuntimeError(f"Mock server {self.label} failed to start")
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
        app.router.add_post("/webhook", self._handle_webhook)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{port}"
        self._runner = runner

    async def _handle_health(self, request: web.Request) -> web.Response:
        if self.fail_health:
            return web.json_response({"status": "down"}, status=503)
        return web.json_response(
            {
                "status": "ok",
                "service": self.label,
                "queue_running": self.queue_running,
                "queue_pending": self.queue_pending,
            }
        )

    async def _handle_system_stats(self, request: web.Request) -> web.Response:
        if self.fail_health:
            return web.json_response({"error": "offline"}, status=503)
        return web.json_response(
            {
                "system": {
                    "comfyui_version": "0.46.0",
                    "ram_total": 128 * (1024**3),
                    "ram_free": 96 * (1024**3),
                },
                "devices": [
                    {
                        "name": f"cuda:0 NVIDIA Mock {self.label}",
                        "type": "cuda",
                        "vram_total": 96 * (1024**3),
                        "vram_free": 64 * (1024**3),
                    }
                ],
                "queue_running": self.queue_running,
                "queue_pending": self.queue_pending,
            }
        )

    async def _handle_queue(self, request: web.Request) -> web.Response:
        if self.fail_health:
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
        if self.generate_delay_sec > 0:
            await asyncio.sleep(self.generate_delay_sec)
        if self.fail_generate:
            return web.json_response({"detail": f"simulated failure on {self.label}"}, status=500)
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
        return web.json_response({"images": images, "model": body.get("model"), "elapsed_sec": 0.05})

    async def _handle_qwen_edit(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append({"path": "/edit", "body": body})
        if self.generate_delay_sec > 0:
            await asyncio.sleep(self.generate_delay_sec)
        if self.fail_generate:
            return web.json_response({"detail": f"simulated edit failure on {self.label}"}, status=500)
        images_b64 = body.get("images_b64") or []
        if not images_b64:
            return web.json_response({"detail": "images_b64 required"}, status=400)
        return web.json_response(
            {
                "images": [{"b64_png": FAKE_PNG_B64, "seed": 7, "width": 1024, "height": 1024}],
                "model": body.get("model"),
                "elapsed_sec": 0.05,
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
        return web.json_response({"name": saved_name, "subfolder": "", "type": "input"})

    async def _handle_comfy_prompt(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append({"path": "/prompt", "body": body})
        if self.fail_generate or self.fail_video_prompt:
            return web.json_response({"error": f"simulated prompt error on {self.label}"}, status=500)
        pid = f"pid-{self.label}-{len(self._history) + 1}"
        client_id = str(body.get("client_id") or "")
        self._bg_tasks.append(asyncio.create_task(self._simulate_comfy_execution(pid, client_id)))
        return web.json_response({"prompt_id": pid})

    async def _simulate_comfy_execution(self, pid: str, client_id: str) -> None:
        await asyncio.sleep(self.slow_video_sec)
        ws = self._ws_clients.get(client_id)
        if ws and not ws.closed:
            try:
                await ws.send_json(
                    {
                        "type": "progress_state",
                        "data": {
                            "prompt_id": pid,
                            "nodes": {"11": {"state": "running", "value": 4, "max": 8}},
                        },
                    }
                )
            except Exception:
                pass
        await asyncio.sleep(self.slow_video_sec)
        self._history[pid] = {
            "status": {"status_str": "success", "completed": True},
            "outputs": {
                "15": {
                    "videos": [
                        {
                            "filename": f"mock_{pid}.mp4",
                            "subfolder": "video",
                            "type": "output",
                            "metadata": {"duration": 5.0},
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

    async def _handle_webhook(self, request: web.Request) -> web.Response:
        raw = await request.read()
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = None
        self.webhook_hits.append(
            {
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "raw": raw,
                "json": body,
            }
        )
        return web.json_response({"code": 0, "ok": True}, status=self.webhook_status)


class _Round2BaseTestCase(unittest.TestCase):
    """Base fixture initializing isolated DB, RateLimiter, WebhookDispatcher, Router, and FastAPI app."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db_path = self.tmp_path / "r2_test.db"
        self.outputs_dir = self.tmp_path / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self.db = Database(self.db_path)
        self.db.seed_defaults(detect_cli=False, outputs_dir=self.outputs_dir)
        set_db(self.db)

        self.rate_limiter = RateLimiter()
        set_rate_limiter(self.rate_limiter)

        self.webhooks = WebhookDispatcher(db=self.db, timeout=5.0)
        set_webhook_dispatcher(self.webhooks)

        self.router = GatewayRouter(
            db=self.db,
            outputs_dir=self.outputs_dir,
            rate_limiter=self.rate_limiter,
            webhook_dispatcher=self.webhooks,
        )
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
        self.servers: List[_Round2MockServer] = []

    def tearDown(self) -> None:
        self._client_cm.__exit__(None, None, None)
        for srv in self.servers:
            srv.stop()
        self.servers.clear()
        self.rate_limiter.reset_all()
        self.tmp.cleanup()

    def _spawn_server(self, **kwargs: Any) -> _Round2MockServer:
        srv = _Round2MockServer(**kwargs)
        srv.start()
        self.servers.append(srv)
        return srv

    def _create_qwen_node(
        self,
        name: str,
        url: str,
        *,
        priority: int = 10,
        weight: int = 100,
        max_concurrency: int = 2,
        queue_running: int = 0,
        queue_pending: int = 0,
        group_id: str = "default",
        status: str = "online",
        source: str = "manual",
        wake_on_demand: bool = False,
        models: Optional[List[str]] = None,
    ):
        return self.db.create_node(
            {
                "name": name,
                "source": source,
                "recipe_id": "qwen-image-2.1",
                "backend_type": "qwen_http",
                "gpu_tier": "L4",
                "status": status,
                "public_url": url,
                "models": models or ["qwen-image-2.1-turbo", "qwen-image-2.1", "qwen-image-edit-2.1"],
                "priority": priority,
                "weight": weight,
                "max_concurrency": max_concurrency,
                "queue_running": queue_running,
                "queue_pending": queue_pending,
                "group_id": group_id,
                "wake_on_demand": wake_on_demand,
            }
        )

    def _create_comfy_node(
        self,
        name: str,
        url: str,
        *,
        priority: int = 10,
        weight: int = 100,
        max_concurrency: int = 2,
        status: str = "online",
        source: str = "manual",
        wake_on_demand: bool = False,
    ):
        return self.db.create_node(
            {
                "name": name,
                "source": source,
                "recipe_id": "minimax-h3",
                "backend_type": "comfyui",
                "gpu_tier": "G4",
                "status": status,
                "public_url": url,
                "models": ["minimax-h3", "minimax-h3-bf16", "minimax-h3-int8", "minimax-h3-turbo"],
                "priority": priority,
                "weight": weight,
                "max_concurrency": max_concurrency,
                "wake_on_demand": wake_on_demand,
            }
        )


# ===========================================================================
# 1. All 5 Routing Strategies + Group Override
# ===========================================================================


class TestRoutingStrategies(_Round2BaseTestCase):
    """Deterministically verify all 5 routing strategies across multi-node mock pools."""

    def test_least_busy_and_round_robin(self) -> None:
        s1 = self._spawn_server(label="n1")
        s2 = self._spawn_server(label="n2")
        s3 = self._spawn_server(label="n3")

        n1 = self._create_qwen_node("n1", s1.base_url, priority=10, queue_running=2)
        n2 = self._create_qwen_node("n2", s2.base_url, priority=10, queue_running=0)
        n3 = self._create_qwen_node("n3", s3.base_url, priority=20, queue_running=0)

        # 1. least-busy picks lowest load (0), tie-broken by highest priority (n3 > n2)
        picked = self.router.select_node("qwen-image-2.1-turbo", strategy="least-busy")
        self.assertEqual(picked.id, n3.id)

        # Simulate in-flight slot on n3 -> load becomes 1, so n2 (load 0) wins
        self.assertTrue(self.rate_limiter.try_acquire_node_slot(n3.id, n3.max_concurrency))
        try:
            picked2 = self.router.select_node("qwen-image-2.1-turbo", strategy="least-busy")
            self.assertEqual(picked2.id, n2.id)
        finally:
            self.rate_limiter.release_node_slot(n3.id)

        # 2. round-robin rotates deterministically across all 3 healthy nodes
        self.db.update_node(n1.id, queue_running=0)
        rr_seq = [
            self.router.select_node("qwen-image-2.1-turbo", strategy="round-robin").id
            for _ in range(6)
        ]
        self.assertEqual(len(set(rr_seq[:3])), 3)
        self.assertEqual(rr_seq[:3], rr_seq[3:6])

    def test_weighted_priority_strict_tiers_and_proportional_weights(self) -> None:
        s1 = self._spawn_server(label="hi-heavy")
        s2 = self._spawn_server(label="hi-light")
        s3 = self._spawn_server(label="low-tier")

        n_heavy = self._create_qwen_node("hi-heavy", s1.base_url, priority=50, weight=300)
        n_light = self._create_qwen_node("hi-light", s2.base_url, priority=50, weight=100)
        n_low = self._create_qwen_node("low-tier", s3.base_url, priority=10, weight=999)

        # Strict tiering: priority 10 MUST NEVER be chosen as primary while priority 50 is healthy
        # Smooth weighted round-robin within tier 50: 300:100 -> exact 6:2 across 8 calls
        picks = [
            self.router.select_node("qwen-image-2.1-turbo", strategy="weighted-priority").id
            for _ in range(8)
        ]
        self.assertNotIn(n_low.id, picks)
        self.assertEqual(picks.count(n_heavy.id), 6)
        self.assertEqual(picks.count(n_light.id), 2)

        # When both tier-50 nodes have open circuits, spills cleanly to tier-10
        future = (datetime.now(timezone.utc) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.db.update_node(n_heavy.id, circuit_state="open", cooldown_until=future)
        self.db.update_node(n_light.id, circuit_state="open", cooldown_until=future)
        self.assertEqual(
            self.router.select_node("qwen-image-2.1-turbo", strategy="weighted-priority").id,
            n_low.id,
        )

    def test_fill_first_bin_packing_and_spillover(self) -> None:
        s1 = self._spawn_server(label="ff-primary")
        s2 = self._spawn_server(label="ff-secondary")

        n1 = self._create_qwen_node("ff-primary", s1.base_url, priority=20, max_concurrency=2)
        n2 = self._create_qwen_node("ff-secondary", s2.base_url, priority=10, max_concurrency=2)

        # Empty -> picks highest-priority n1
        self.assertEqual(self.router.select_node("qwen-image-2.1-turbo", strategy="fill-first").id, n1.id)

        # 1 in-flight on n1 (still < max_concurrency=2) -> keeps packing onto warm n1!
        self.assertTrue(self.rate_limiter.try_acquire_node_slot(n1.id, n1.max_concurrency))
        try:
            self.assertEqual(
                self.router.select_node("qwen-image-2.1-turbo", strategy="fill-first").id,
                n1.id,
            )
            # 2nd in-flight on n1 (now saturated at 2/2) -> spills over to n2!
            self.assertTrue(self.rate_limiter.try_acquire_node_slot(n1.id, n1.max_concurrency))
            try:
                self.assertEqual(
                    self.router.select_node("qwen-image-2.1-turbo", strategy="fill-first").id,
                    n2.id,
                )
            finally:
                self.rate_limiter.release_node_slot(n1.id)
        finally:
            self.rate_limiter.release_node_slot(n1.id)

        # Also if secondary is already warm (queue_running=1) at same priority, fill-first packs warm node
        self.db.update_node(n2.id, priority=20, queue_running=1)
        self.assertEqual(self.router.select_node("qwen-image-2.1-turbo", strategy="fill-first").id, n2.id)

    def test_sticky_session_fallback_safe_and_group_override(self) -> None:
        s1 = self._spawn_server(label="sticky-1")
        s2 = self._spawn_server(label="sticky-2")

        n1 = self._create_qwen_node("sticky-1", s1.base_url, priority=10)
        n2 = self._create_qwen_node("sticky-2", s2.base_url, priority=10)

        # Initial call establishes sticky binding
        first_pick = self.router.select_node(
            "qwen-image-2.1-turbo",
            strategy="sticky-session",
            session_key="user-session-alpha",
        )
        bound_id = self.router.get_sticky_binding("qwen-image-2.1-turbo", "user-session-alpha")
        self.assertEqual(bound_id, first_pick.id)
        other_id = n2.id if first_pick.id == n1.id else n1.id

        # Repeated calls stay pinned to primary
        for _ in range(4):
            self.assertEqual(
                self.router.select_node(
                    "qwen-image-2.1-turbo",
                    strategy="sticky-session",
                    session_key="user-session-alpha",
                ).id,
                first_pick.id,
            )

        # Primary temporarily goes offline -> fails over to backup WITHOUT overwriting sticky binding!
        self.db.update_node(first_pick.id, status="offline")
        failover_pick = self.router.select_node(
            "qwen-image-2.1-turbo",
            strategy="sticky-session",
            session_key="user-session-alpha",
        )
        self.assertEqual(failover_pick.id, other_id)
        self.assertEqual(
            self.router.get_sticky_binding("qwen-image-2.1-turbo", "user-session-alpha"),
            first_pick.id,
        )

        # Primary recovers -> automatically snaps back to original primary!
        self.db.update_node(first_pick.id, status="online")
        recovered_pick = self.router.select_node(
            "qwen-image-2.1-turbo",
            strategy="sticky-session",
            session_key="user-session-alpha",
        )
        self.assertEqual(recovered_pick.id, first_pick.id)

        # HTTP end-to-end test via X-Routing-Group + per-group round-robin override
        grp = self.db.create_group(GroupCreate(name="rr-team", routing_strategy="round-robin"))
        self.db.update_node(n1.id, group_id=grp.id)
        self.db.update_node(n2.id, group_id=grp.id)
        r1 = self.client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "a cat"},
            headers={**self.auth_headers, "X-Routing-Group": grp.id},
        )
        r2 = self.client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "a dog"},
            headers={**self.auth_headers, "X-Routing-Group": grp.id},
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertNotEqual(r1.json()["node_id"], r2.json()["node_id"])


# ===========================================================================
# 2. Model Mapping Resolution & Advertisement
# ===========================================================================


class TestModelMappings(_Round2BaseTestCase):
    """Verify exact, prefix, wildcard, and seeded model mappings in /v1 & /v1beta."""

    def test_seeded_and_wildcard_mappings_advertised_and_routed(self) -> None:
        s_img = self._spawn_server(label="qwen-map")
        s_vid = self._spawn_server(label="h3-map")
        self._create_qwen_node("qwen-map", s_img.base_url)
        self._create_comfy_node("h3-map", s_vid.base_url)

        # Seeded rules exist and resolve cleanly
        self.assertEqual(self.router.resolve_model_alias("dall-e-3"), "qwen-image-2.1-turbo")
        self.assertEqual(self.router.resolve_model_alias("sora-2"), "minimax-h3")

        # Add wildcard + prefix rules via Admin API
        r_wc = self.client.post(
            "/admin/api/model-mappings",
            json={
                "alias": "imagen-*",
                "target_model": "qwen-image-2.1-turbo",
                "match_type": "wildcard",
                "priority": 30,
            },
        )
        self.assertEqual(r_wc.status_code, 200)
        wc_id = r_wc.json()["id"]

        r_pf = self.client.post(
            "/admin/api/model-mappings",
            json={
                "alias": "custom-vid-",
                "target_model": "minimax-h3",
                "match_type": "prefix",
                "priority": 25,
            },
        )
        self.assertEqual(r_pf.status_code, 200)

        self.assertEqual(self.router.resolve_model_alias("imagen-3.0-fast"), "qwen-image-2.1-turbo")
        self.assertEqual(self.router.resolve_model_alias("custom-vid-pro"), "minimax-h3")

        # Advertised in /v1/models
        r_v1 = self.client.get("/v1/models", headers=self.auth_headers)
        self.assertEqual(r_v1.status_code, 200)
        v1_by_id = {m["id"]: m for m in r_v1.json()["data"]}
        self.assertIn("dall-e-3", v1_by_id)
        self.assertTrue(v1_by_id["dall-e-3"]["is_alias"])
        self.assertEqual(v1_by_id["dall-e-3"]["alias_of"], "qwen-image-2.1-turbo")
        self.assertTrue(v1_by_id["dall-e-3"]["online"])
        self.assertIn("sora-2", v1_by_id)
        self.assertEqual(v1_by_id["sora-2"]["alias_of"], "minimax-h3")

        # Advertised in /v1beta/models
        r_v1b = self.client.get("/v1beta/models", headers={"x-goog-api-key": self.default_key.key})
        self.assertEqual(r_v1b.status_code, 200)
        v1b_by_name = {m["name"]: m for m in r_v1b.json()["models"]}
        self.assertIn("models/dall-e-3", v1b_by_name)
        self.assertTrue(v1b_by_name["models/dall-e-3"]["isAlias"])
        self.assertEqual(v1b_by_name["models/dall-e-3"]["aliasOf"], "qwen-image-2.1-turbo")
        self.assertIn("models/sora-2", v1b_by_name)

        # Routed through /v1/images/generations using alias & wildcard
        r_img = self.client.post(
            "/v1/images/generations",
            json={"model": "dall-e-3", "prompt": "minimalist bridge"},
            headers=self.auth_headers,
        )
        self.assertEqual(r_img.status_code, 200)
        self.assertEqual(r_img.json()["resolved_model"], "qwen-image-2.1-turbo")
        self.assertEqual(s_img.requests[-1]["body"]["model"], "qwen-image-2.1-turbo")

        r_img_wc = self.client.post(
            "/v1/images/generations",
            json={"model": "imagen-3.0-generate", "prompt": "desert dunes"},
            headers=self.auth_headers,
        )
        self.assertEqual(r_img_wc.status_code, 200)
        self.assertEqual(r_img_wc.json()["resolved_model"], "qwen-image-2.1-turbo")

        # Routed through /v1/videos/generations using sora-2
        r_vid = self.client.post(
            "/v1/videos/generations",
            json={"model": "sora-2", "prompt": "aurora timelapse"},
            headers=self.auth_headers,
        )
        self.assertEqual(r_vid.status_code, 200)
        self.assertEqual(r_vid.json()["resolved_model"], "minimax-h3")

        # Cleanup mapping via PATCH + DELETE
        self.assertEqual(
            self.client.patch(f"/admin/api/model-mappings/{wc_id}", json={"enabled": False}).status_code,
            200,
        )
        self.assertEqual(self.router.resolve_model_alias("imagen-3.0-fast"), "imagen-3.0-fast")
        self.assertEqual(self.client.delete(f"/admin/api/model-mappings/{wc_id}").status_code, 200)


# ===========================================================================
# 3. 3-State Circuit Breaker, Test-All, Reset-Circuit & Wake-on-Demand
# ===========================================================================


class TestCircuitBreakerAndWakeOnDemand(_Round2BaseTestCase):
    """Verify 3-state circuit breaker lifecycle, batch test-all, reset, and Wake-on-Demand."""

    def test_three_state_circuit_breaker_and_reset(self) -> None:
        s_bad = self._spawn_server(label="cb-bad", fail_generate=True)
        s_good = self._spawn_server(label="cb-good", fail_generate=False)
        s_hook = self._spawn_server(label="cb-hook")

        # Register webhook to observe circuit_open event
        self.db.create_webhook(
            WebhookCreate(
                name="CB Alert",
                provider="generic",
                url=f"{s_hook.base_url}/webhook",
                events=["circuit_open"],
            )
        )

        # Threshold = 2 failures to trip open
        self.db.update_settings({"circuit_failure_threshold": 2})
        n_bad = self._create_qwen_node("cb-bad", s_bad.base_url, priority=50)
        n_good = self._create_qwen_node("cb-good", s_good.base_url, priority=10)

        # Failure #1: n_bad fails -> failover succeeds on n_good; n_bad still closed (1/2)
        r1 = self.client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "fail 1"},
            headers=self.auth_headers,
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["node_id"], n_good.id)
        nb1 = self.db.get_node(n_bad.id)
        assert nb1 is not None
        self.assertEqual(nb1.consecutive_failures, 1)
        self.assertEqual(nb1.circuit_state, "closed")

        # Failure #2: n_bad fails again -> trips circuit OPEN with 30s cooldown & fires webhook!
        r2 = self.client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "fail 2"},
            headers=self.auth_headers,
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["node_id"], n_good.id)
        nb2 = self.db.get_node(n_bad.id)
        assert nb2 is not None
        self.assertEqual(nb2.circuit_state, "open")
        self.assertIsNotNone(nb2.cooldown_until)

        # While open, n_bad is immediately skipped in routing (zero requests hit s_bad!)
        req_before = len(s_bad.requests)
        r3 = self.client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "skip open"},
            headers=self.auth_headers,
        )
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.json()["node_id"], n_good.id)
        self.assertEqual(len(s_bad.requests), req_before)

        # Expire cooldown -> select_candidates transitions n_bad to half_open
        past = (datetime.now(timezone.utc) - timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.db.update_node(n_bad.id, cooldown_until=past)
        cands = self.router.select_candidates("qwen-image-2.1-turbo")
        self.assertEqual(cands[0].id, n_bad.id)
        self.assertEqual(cands[0].circuit_state, "half_open")

        # If half_open probe FAILS -> immediately re-opens with 2nd backoff tier (60s)
        r4 = self.client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "half open fail"},
            headers=self.auth_headers,
        )
        self.assertEqual(r4.status_code, 200)
        nb4 = self.db.get_node(n_bad.id)
        assert nb4 is not None
        self.assertEqual(nb4.circuit_state, "open")
        self.assertEqual(self.router._circuit_trip_counts.get(n_bad.id), 2)
        self.assertGreaterEqual(CIRCUIT_BACKOFF_SCHEDULE[1], 60)

        # Now let s_bad recover, expire cooldown -> half_open probe SUCCEEDS -> returns to CLOSED!
        s_bad.fail_generate = False
        self.db.update_node(n_bad.id, cooldown_until=past)
        r5 = self.client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "half open recover"},
            headers=self.auth_headers,
        )
        self.assertEqual(r5.status_code, 200)
        self.assertEqual(r5.json()["node_id"], n_bad.id)
        nb5 = self.db.get_node(n_bad.id)
        assert nb5 is not None
        self.assertEqual(nb5.circuit_state, "closed")
        self.assertEqual(nb5.consecutive_failures, 0)
        self.assertIsNone(nb5.cooldown_until)

        # Manual reset-circuit endpoint closes open node & restores online status
        future = (datetime.now(timezone.utc) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.db.update_node(n_bad.id, status="offline", circuit_state="open", cooldown_until=future, consecutive_failures=4)
        r_rst = self.client.post(f"/admin/api/nodes/{n_bad.id}/reset-circuit")
        self.assertEqual(r_rst.status_code, 200)
        self.assertTrue(r_rst.json()["ok"])
        self.assertEqual(r_rst.json()["node"]["circuit_state"], "closed")
        self.assertEqual(r_rst.json()["node"]["status"], "online")
        self.assertEqual(r_rst.json()["node"]["consecutive_failures"], 0)

        # Wait briefly for async webhook fire_event
        deadline = time.time() + 2.0
        while not s_hook.webhook_hits and time.time() < deadline:
            time.sleep(0.05)
        self.assertGreaterEqual(len(s_hook.webhook_hits), 1)
        self.assertEqual(s_hook.webhook_hits[0]["json"]["event"], "circuit_open")

    def test_nodes_test_all_batch_stop_and_wake_on_demand_503(self) -> None:
        s_ok = self._spawn_server(label="probe-ok", fail_health=False)
        s_down = self._spawn_server(label="probe-down", fail_health=True)
        n_ok = self._create_qwen_node("probe-ok", s_ok.base_url)
        n_down = self._create_qwen_node("probe-down", s_down.base_url)

        # Batch test-all
        r_all = self.client.post("/admin/api/nodes/test-all")
        self.assertEqual(r_all.status_code, 200)
        body = r_all.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["checked"], 2)
        self.assertEqual(body["online"], 1)
        self.assertEqual(body["offline"], 1)
        by_id = {x["node_id"]: x for x in body["results"]}
        self.assertTrue(by_id[n_ok.id]["online"])
        self.assertFalse(by_id[n_down.id]["online"])

        # Batch stop both manual nodes
        r_stop = self.client.post(
            "/admin/api/nodes/batch-stop",
            json={"node_ids": [n_ok.id, n_down.id]},
        )
        self.assertEqual(r_stop.status_code, 200)
        self.assertEqual(r_stop.json()["stopped_count"], 2)
        self.assertEqual(self.db.get_node(n_ok.id).status, "stopped")  # type: ignore[union-attr]

        # Wake-on-Demand: create a stopped Colab node with wake_on_demand=True (mock start_deploy_task!)
        wake_node = self.db.create_node(
            {
                "name": "colab-wake-l4",
                "source": "colab",
                "recipe_id": "qwen-image-2.1",
                "backend_type": "qwen_http",
                "gpu_tier": "L4",
                "status": "stopped",
                "models": ["qwen-image-2.1-turbo"],
                "wake_on_demand": True,
            }
        )
        with patch.object(self.mgr, "start_deploy_task", return_value=MagicMock()) as mock_deploy:
            r_wake = self.client.post(
                "/v1/images/generations",
                json={"model": "qwen-image-2.1-turbo", "prompt": "wake me"},
                headers=self.auth_headers,
            )
        self.assertEqual(r_wake.status_code, 503)
        mock_deploy.assert_called_once_with(wake_node.id)
        self.assertIn("retry-after", {k.lower() for k in r_wake.headers.keys()})
        wdata = r_wake.json()
        self.assertEqual(wdata["waking_node_id"], wake_node.id)
        self.assertGreaterEqual(int(wdata["retry_after"]), 60)
        self.assertEqual(wdata["error"]["code"], "node_waking")


# ===========================================================================
# 4. API Key Governance (RPM, Concurrency Slots, Expiry, CIDR IP, Quota Refund)
# ===========================================================================


class TestApiKeyGovernance(_Round2BaseTestCase):
    """Verify RPM 429, concurrency slots, expiry 403, CIDR allow_ips, and quota refund."""

    def test_rpm_limit_429_with_retry_after_and_window_slide(self) -> None:
        s_img = self._spawn_server(label="rpm-qwen")
        self._create_qwen_node("rpm-qwen", s_img.base_url)

        rpm_key = self.db.create_api_key(ApiKeyCreate(name="RPM-2", rpm_limit=2))
        headers = {"Authorization": f"Bearer {rpm_key.key}"}

        self.assertEqual(self.client.get("/v1/models", headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/v1/models", headers=headers).status_code, 200)
        r3 = self.client.get("/v1/models", headers=headers)
        self.assertEqual(r3.status_code, 429)
        self.assertIn("Retry-After", r3.headers)
        self.assertGreaterEqual(int(r3.headers["Retry-After"]), 1)
        self.assertEqual(r3.json()["error"]["code"], "rate_limit_exceeded")

        # Deterministic sliding-window check via mono_now
        rl = RateLimiter(window_seconds=60.0)
        ok1, _ = rl.check_rpm("k1", 2, now=100.0)
        ok2, _ = rl.check_rpm("k1", 2, now=110.0)
        ok3, ra3 = rl.check_rpm("k1", 2, now=120.0)
        ok4, _ = rl.check_rpm("k1", 2, now=161.0)
        self.assertTrue(ok1 and ok2 and ok4)
        self.assertFalse(ok3)
        self.assertAlmostEqual(ra3, 40.0)

    def test_key_expiration_and_cidr_ip_allowlist_with_xff(self) -> None:
        # 1. Expired key -> 403
        past = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        exp_key = self.db.create_api_key(ApiKeyCreate(name="ExpiredKey", expires_at=past))
        r_exp = self.client.get("/v1/models", headers={"Authorization": f"Bearer {exp_key.key}"})
        self.assertEqual(r_exp.status_code, 403)
        self.assertEqual(r_exp.json()["error"]["code"], "key_expired")

        # Future key -> 200
        future = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        valid_key = self.db.create_api_key(ApiKeyCreate(name="ValidFutureKey", expires_at=future))
        self.assertEqual(
            self.client.get("/v1/models", headers={"Authorization": f"Bearer {valid_key.key}"}).status_code,
            200,
        )

        # 2. CIDR + exact IP allowlist with X-Forwarded-For & X-Real-IP
        ip_key = self.db.create_api_key(
            ApiKeyCreate(name="CorpIPKey", allow_ips=["10.20.0.0/16", "198.51.100.7"])
        )
        base_hdr = {"Authorization": f"Bearer {ip_key.key}"}

        # Blocked IP -> 403
        r_blk = self.client.get(
            "/v1/models",
            headers={**base_hdr, "X-Forwarded-For": "203.0.113.9, 10.20.0.5"},
        )
        self.assertEqual(r_blk.status_code, 403)
        self.assertEqual(r_blk.json()["error"]["code"], "ip_not_allowed")

        # Allowed CIDR IP via X-Forwarded-For -> 200
        r_ok1 = self.client.get(
            "/v1/models",
            headers={**base_hdr, "X-Forwarded-For": "10.20.42.99, 172.16.0.1"},
        )
        self.assertEqual(r_ok1.status_code, 200)

        # Allowed exact IP via X-Real-IP -> 200
        r_ok2 = self.client.get(
            "/v1/models",
            headers={**base_hdr, "X-Real-IP": "198.51.100.7"},
        )
        self.assertEqual(r_ok2.status_code, 200)

        # Direct Starlette Request test for extract_client_ip (regression for board #37/#38)
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/v1/models",
            "headers": [(b"x-forwarded-for", b"10.20.8.8, 127.0.0.1")],
            "client": ("127.0.0.1", 55000),
        }
        req_obj = StarletteRequest(scope)
        self.assertEqual(extract_client_ip(req_obj), "10.20.8.8")
        self.assertTrue(is_ip_allowed("10.20.8.8", ["10.20.0.0/16"]))
        self.assertFalse(is_ip_allowed("192.168.1.5", ["10.20.0.0/16"]))

    def test_concurrency_slot_saturation_key_and_node_spillover(self) -> None:
        s1 = self._spawn_server(label="conc-1")
        s2 = self._spawn_server(label="conc-2")
        n1 = self._create_qwen_node("conc-1", s1.base_url, priority=50, max_concurrency=1)
        n2 = self._create_qwen_node("conc-2", s2.base_url, priority=10, max_concurrency=1)

        # 1. Key max_concurrency=1 saturation -> 429 + Retry-After, then releases cleanly
        ckey = self.db.create_api_key(ApiKeyCreate(name="ConcKey", max_concurrency=1))
        self.assertTrue(self.rate_limiter.try_acquire_key_slot(ckey.id, 1))
        try:
            r_sat = self.client.post(
                "/v1/images/generations",
                json={"model": "qwen-image-2.1-turbo", "prompt": "blocked by key slot"},
                headers={"Authorization": f"Bearer {ckey.key}"},
            )
            self.assertEqual(r_sat.status_code, 429)
            self.assertIn("Retry-After", r_sat.headers)
            self.assertEqual(r_sat.json()["error"]["code"], "concurrency_limit_exceeded")
        finally:
            self.rate_limiter.release_key_slot(ckey.id)

        # Once released, request succeeds and returns in_flight to 0
        r_free = self.client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "now allowed"},
            headers={"Authorization": f"Bearer {ckey.key}"},
        )
        self.assertEqual(r_free.status_code, 200)
        self.assertEqual(self.rate_limiter.get_key_in_flight(ckey.id), 0)

        # 2. Node slot spillover: saturate n1 -> spills automatically to n2
        self.assertTrue(self.rate_limiter.try_acquire_node_slot(n1.id, 1))
        try:
            r_spill = self.client.post(
                "/v1/images/generations",
                json={"model": "qwen-image-2.1-turbo", "prompt": "spill to n2"},
                headers=self.auth_headers,
            )
            self.assertEqual(r_spill.status_code, 200)
            self.assertEqual(r_spill.json()["node_id"], n2.id)

            # Saturate BOTH n1 and n2 -> 429 ConcurrencyLimitError!
            self.assertTrue(self.rate_limiter.try_acquire_node_slot(n2.id, 1))
            try:
                r_both = self.client.post(
                    "/v1/images/generations",
                    json={"model": "qwen-image-2.1-turbo", "prompt": "both full"},
                    headers=self.auth_headers,
                )
                self.assertEqual(r_both.status_code, 429)
            finally:
                self.rate_limiter.release_node_slot(n2.id)
        finally:
            self.rate_limiter.release_node_slot(n1.id)

        self.assertEqual(self.rate_limiter.get_node_in_flight(n1.id), 0)
        self.assertEqual(self.rate_limiter.get_node_in_flight(n2.id), 0)

    def test_failed_video_job_refunds_api_key_quota(self) -> None:
        s_fail = self._spawn_server(label="vid-fail", fail_video_prompt=True)
        self._create_comfy_node("vid-fail", s_fail.base_url)

        qkey = self.db.create_api_key(ApiKeyCreate(name="Quota1", quota_limit=1))
        r = self.client.post(
            "/v1/videos/generations",
            json={"model": "minimax-h3", "prompt": "will fail upstream"},
            headers={"Authorization": f"Bearer {qkey.key}"},
        )
        self.assertEqual(r.status_code, 200)
        job_id = r.json()["job_id"]

        # Poll until background video job finishes as failed
        deadline = time.time() + 5.0
        final_status = None
        while time.time() < deadline:
            st = self.client.get(
                f"/v1/videos/generations/{job_id}",
                headers={"Authorization": f"Bearer {qkey.key}"},
            )
            final_status = st.json().get("status")
            if final_status in ("failed", "completed", "cancelled"):
                break
            time.sleep(0.05)

        self.assertEqual(final_status, "failed")
        refreshed_key = self.db.get_api_key(qkey.id)
        assert refreshed_key is not None
        self.assertEqual(refreshed_key.quota_used, 0)
        self.assertEqual(refreshed_key.total_requests, 1)


# ===========================================================================
# 5. Gemini /v1beta Adapter & Pure-FastAPI MCP /mcp Server
# ===========================================================================


class TestGeminiAndMCPProtocols(_Round2BaseTestCase):
    """Verify Gemini /v1beta/* endpoints and Pure-FastAPI MCP /mcp JSON-RPC 2.0."""

    def test_gemini_v1beta_models_generate_content_edit_and_predict(self) -> None:
        s_img = self._spawn_server(label="gem-img")
        s_vid = self._spawn_server(label="gem-vid")
        self._create_qwen_node("gem-img", s_img.base_url)
        self._create_comfy_node("gem-vid", s_vid.base_url)

        # Missing auth -> 401
        self.assertEqual(self.client.get("/v1beta/models").status_code, 401)

        # 1. GET /v1beta/models via x-goog-api-key and ?key=
        r_m1 = self.client.get("/v1beta/models", headers={"x-goog-api-key": self.default_key.key})
        self.assertEqual(r_m1.status_code, 200)
        names = [m["name"] for m in r_m1.json()["models"]]
        self.assertIn("models/qwen-image-2.1-turbo", names)
        self.assertIn("models/dall-e-3", names)

        r_m2 = self.client.get(f"/v1beta/models?key={self.default_key.key}")
        self.assertEqual(r_m2.status_code, 200)
        self.assertEqual(len(r_m2.json()["models"]), len(names))

        # 2. :generateContent T2I via x-goog-api-key
        r_t2i = self.client.post(
            "/v1beta/models/dall-e-3:generateContent",
            headers={"x-goog-api-key": self.default_key.key},
            json={
                "contents": [{"role": "user", "parts": [{"text": "A neon lantern in rain"}]}],
                "generationConfig": {"aspectRatio": "16:9", "candidateCount": 1},
            },
        )
        self.assertEqual(r_t2i.status_code, 200)
        t2i_data = r_t2i.json()
        self.assertEqual(t2i_data["modelVersion"], "qwen-image-2.1-turbo")
        parts = t2i_data["candidates"][0]["content"]["parts"]
        inline_parts = [p for p in parts if "inlineData" in p]
        self.assertEqual(len(inline_parts), 1)
        self.assertEqual(inline_parts[0]["inlineData"]["mimeType"], "image/png")
        decoded = base64.b64decode(inline_parts[0]["inlineData"]["data"])
        self.assertEqual(decoded, FAKE_PNG_BYTES)
        self.assertEqual(s_img.requests[-1]["path"], "/generate")
        self.assertEqual(s_img.requests[-1]["body"]["width"], 1344)
        self.assertEqual(s_img.requests[-1]["body"]["height"], 768)

        # 3. :generateContent inlineData Edit via ?key=
        r_edit = self.client.post(
            f"/v1beta/models/qwen-image-edit-2.1:generateContent?key={self.default_key.key}",
            json={
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": "Turn the sky golden"},
                            {"inlineData": {"mimeType": "image/png", "data": FAKE_PNG_B64}},
                        ],
                    }
                ]
            },
        )
        self.assertEqual(r_edit.status_code, 200)
        self.assertEqual(r_edit.json()["colab2api"]["kind"], "image_edit")
        self.assertEqual(s_img.requests[-1]["path"], "/edit")

        # 4. :predict Imagen format via ?key=
        r_pred = self.client.post(
            f"/v1beta/models/qwen-image-2.1-turbo:predict?key={self.default_key.key}",
            json={
                "instances": [{"prompt": "Architectural concrete pavilion"}],
                "parameters": {"sampleCount": 2, "aspectRatio": "1:1"},
            },
        )
        self.assertEqual(r_pred.status_code, 200)
        preds = r_pred.json()["predictions"]
        self.assertEqual(len(preds), 2)
        self.assertEqual(preds[0]["mimeType"], "image/png")
        self.assertEqual(base64.b64decode(preds[0]["bytesBase64Encoded"]), FAKE_PNG_BYTES)
        self.assertIn("/media/", preds[0]["url"])

        # 5. :generateContent for video alias (sora-2 -> minimax-h3)
        r_vid = self.client.post(
            "/v1beta/models/sora-2:generateContent",
            headers={"x-goog-api-key": self.default_key.key},
            json={"contents": [{"role": "user", "parts": [{"text": "Mountain fog sunrise"}]}]},
        )
        self.assertEqual(r_vid.status_code, 200)
        self.assertEqual(r_vid.json()["colab2api"]["kind"], "video")
        self.assertEqual(r_vid.json()["colab2api"]["resolved_model"], "minimax-h3")

    def test_mcp_jsonrpc_full_lifecycle_and_all_7_tools(self) -> None:
        s_img = self._spawn_server(label="mcp-img")
        s_vid = self._spawn_server(label="mcp-vid")
        n_img = self._create_qwen_node("mcp-img", s_img.base_url)
        n_vid = self._create_comfy_node("mcp-vid", s_vid.base_url)
        self.db.update_account("acc-default", balance_cu=1234.5, usage_rate_cu_hr=13.5)

        # Discovery GET /mcp
        r_info = self.client.get("/mcp")
        self.assertEqual(r_info.status_code, 200)
        self.assertEqual(r_info.json()["protocol"], "mcp-streamable-http")
        self.assertEqual(len(r_info.json()["tools"]), 10)

        # Unauthenticated POST /mcp -> 401
        r_unauth = self.client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        self.assertEqual(r_unauth.status_code, 401)

        def _rpc(method: str, params: Optional[Dict[str, Any]] = None, req_id: Any = 1):
            body: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if req_id is not None:
                body["id"] = req_id
            if params is not None:
                body["params"] = params
            return self.client.post("/mcp", json=body, headers=self.auth_headers)

        # initialize
        r_init = _rpc("initialize", {"protocolVersion": "2025-03-26"}, req_id=1)
        self.assertEqual(r_init.status_code, 200)
        self.assertEqual(r_init.headers.get("MCP-Protocol-Version"), "2025-03-26")
        self.assertEqual(r_init.json()["result"]["serverInfo"]["name"], "colab2api")

        # notifications/initialized (notification -> HTTP 202)
        r_notif = _rpc("notifications/initialized", {}, req_id=None)
        self.assertEqual(r_notif.status_code, 202)

        # ping
        r_ping = _rpc("ping", req_id=2)
        self.assertEqual(r_ping.status_code, 200)
        self.assertEqual(r_ping.json()["result"], {})

        # tools/list -> all 10 tools (7 core + 3 Model Hub Gen 2 tools)
        r_tl = _rpc("tools/list", req_id=3)
        self.assertEqual(r_tl.status_code, 200)
        tool_names = [t["name"] for t in r_tl.json()["result"]["tools"]]
        expected_tools = {
            "list_models",
            "list_gpu_nodes",
            "get_cu_balance",
            "generate_image",
            "generate_video",
            "get_job_status",
            "stop_gpu_node",
            "search_model_hub",
            "estimate_model_vram",
            "deploy_hub_model",
        }
        self.assertEqual(set(tool_names), expected_tools)

        # tools/call: list_models
        r_lm = _rpc("tools/call", {"name": "list_models", "arguments": {"online_only": True}}, req_id=4)
        self.assertFalse(r_lm.json()["result"]["isError"])
        lm_struct = r_lm.json()["result"]["structuredContent"]
        self.assertGreaterEqual(lm_struct["count"], 2)

        # tools/call: list_gpu_nodes
        r_ln = _rpc("tools/call", {"name": "list_gpu_nodes", "arguments": {"status": "online"}}, req_id=5)
        self.assertFalse(r_ln.json()["result"]["isError"])
        self.assertEqual(r_ln.json()["result"]["structuredContent"]["online_count"], 2)

        # tools/call: get_cu_balance
        r_cu = _rpc("tools/call", {"name": "get_cu_balance", "arguments": {}}, req_id=6)
        self.assertFalse(r_cu.json()["result"]["isError"])
        self.assertAlmostEqual(r_cu.json()["result"]["structuredContent"]["total_balance_cu"], 1234.5)

        # tools/call: generate_image (with mapped alias dall-e-3)
        r_gi = _rpc(
            "tools/call",
            {"name": "generate_image", "arguments": {"prompt": "Geometric sculpture", "model": "dall-e-3"}},
            req_id=7,
        )
        self.assertFalse(r_gi.json()["result"]["isError"])
        gi_data = r_gi.json()["result"]["structuredContent"]
        self.assertEqual(gi_data["resolved_model"], "qwen-image-2.1-turbo")
        self.assertEqual(len(gi_data["images"]), 1)

        # tools/call: generate_video + get_job_status
        r_gv = _rpc(
            "tools/call",
            {"name": "generate_video", "arguments": {"prompt": "Ocean drone flyover", "model": "minimax-h3"}},
            req_id=8,
        )
        self.assertFalse(r_gv.json()["result"]["isError"])
        vid_job_id = r_gv.json()["result"]["structuredContent"]["job_id"]

        r_js = _rpc("tools/call", {"name": "get_job_status", "arguments": {"job_id": vid_job_id}}, req_id=9)
        self.assertFalse(r_js.json()["result"]["isError"])
        self.assertEqual(r_js.json()["result"]["structuredContent"]["id"], vid_job_id)

        # tools/call: stop_gpu_node (on manual node -> safe, zero Colab API call)
        r_stop = _rpc("tools/call", {"name": "stop_gpu_node", "arguments": {"node_id": n_img.id}}, req_id=10)
        self.assertFalse(r_stop.json()["result"]["isError"])
        self.assertEqual(r_stop.json()["result"]["structuredContent"]["status"], "stopped")
        self.assertEqual(self.db.get_node(n_img.id).status, "stopped")  # type: ignore[union-attr]

        # resources/list & resources/read
        r_rl = _rpc("resources/list", req_id=11)
        uris = [r["uri"] for r in r_rl.json()["result"]["resources"]]
        self.assertIn("colab2api://analytics/24h", uris)
        r_rr = _rpc("resources/read", {"uri": "colab2api://models"}, req_id=12)
        self.assertEqual(r_rr.status_code, 200)
        self.assertIn("models", json.loads(r_rr.json()["result"]["contents"][0]["text"]))

        # Wait briefly for background video job from generate_video to complete cleanly before tearDown
        deadline = time.time() + 4.0
        while time.time() < deadline:
            v = self.router.get_job_view(vid_job_id)
            if v and v.get("status") in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)

        # Unused n_vid sanity
        self.assertIsNotNone(self.db.get_node(n_vid.id))


# ===========================================================================
# 6. OpenAI /v1/chat/completions Incremental SSE Streaming
# ===========================================================================


class TestChatCompletionsStreamingSSE(_Round2BaseTestCase):
    """Verify true incremental SSE chunks, keepalives, and [DONE] on /v1/chat/completions."""

    def test_chat_completions_incremental_sse_image_and_video(self) -> None:
        s_img = self._spawn_server(label="sse-img", generate_delay_sec=0.35)
        s_vid = self._spawn_server(label="sse-vid", slow_video_sec=0.05)
        self._create_qwen_node("sse-img", s_img.base_url)
        self._create_comfy_node("sse-vid", s_vid.base_url)

        # 1. Image SSE stream with keepalive_sec=0.2 -> routing chunk + keepalive + progress + final + [DONE]
        r_img = self.client.post(
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "dall-e-3",
                "stream": True,
                "keepalive_sec": 0.2,
                "messages": [{"role": "user", "content": "A glass greenhouse"}],
            },
        )
        self.assertEqual(r_img.status_code, 200)
        self.assertIn("text/event-stream", r_img.headers.get("content-type", ""))
        self.assertEqual(r_img.headers.get("x-accel-buffering"), "no")

        raw_text = r_img.text
        self.assertIn(": keepalive", raw_text)
        self.assertIn("data: [DONE]", raw_text)

        data_chunks = []
        for line in raw_text.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                data_chunks.append(json.loads(line[6:]))

        # Must have >= 3 incremental chunks (routing + generating/media + final stop)
        self.assertGreaterEqual(len(data_chunks), 3)
        self.assertEqual(data_chunks[0]["object"], "chat.completion.chunk")
        self.assertEqual(data_chunks[0]["colab2api"]["stage"], "routing")
        self.assertEqual(data_chunks[0]["colab2api"]["resolved_model"], "qwen-image-2.1-turbo")
        self.assertEqual(data_chunks[-1]["choices"][0]["finish_reason"], "stop")
        combined_content = "".join(c["choices"][0]["delta"].get("content", "") for c in data_chunks)
        self.assertIn("/media/", combined_content)

        # 2. Video SSE stream with wait=True
        r_vid = self.client.post(
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "minimax-h3",
                "stream": True,
                "wait": True,
                "wait_timeout": 10,
                "messages": [{"role": "user", "content": "Fireflies in bamboo forest"}],
            },
        )
        self.assertEqual(r_vid.status_code, 200)
        self.assertIn("data: [DONE]", r_vid.text)
        vid_chunks = [
            json.loads(line[6:])
            for line in r_vid.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        stages = [c.get("colab2api", {}).get("stage") for c in vid_chunks]
        self.assertIn("routing", stages)
        self.assertIn("queued", stages)
        self.assertIn("completed", stages)


# ===========================================================================
# 7. Batch Tasks, Auto-Retry, Manual Retry, Webhooks & Analytics
# ===========================================================================


class TestBatchTasksWebhooksAndAnalytics(_Round2BaseTestCase):
    """Verify async batch task queue, retries, webhook builders/dispatch, and analytics API."""

    def test_batch_tasks_auto_retry_manual_retry_and_reconciliation(self) -> None:
        s_img = self._spawn_server(label="batch-img", fail_generate=True)
        self._create_qwen_node("batch-img", s_img.base_url)

        # 1. Submit batch of 2 prompts via Admin API
        r_batch = self.client.post(
            "/admin/api/tasks/batch",
            json={
                "task_type": "image",
                "model": "qwen-image-2.1-turbo",
                "prompts": ["first prompt", "second prompt"],
                "max_retries": 1,
                "priority": 20,
            },
        )
        self.assertEqual(r_batch.status_code, 200)
        bdata = r_batch.json()
        self.assertTrue(bdata["ok"])
        self.assertEqual(bdata["count"], 2)
        t1_id = bdata["tasks"][0]["id"]
        t2_id = bdata["tasks"][1]["id"]

        # 2. First attempt on t1 fails -> auto-requeued with retries=1
        res1 = asyncio.run(self.router.process_next_task())
        assert res1 is not None
        self.assertEqual(res1.status, "queued")
        self.assertEqual(res1.retries, 1)

        # Recover mock server -> next executions complete both tasks
        s_img.fail_generate = False
        self.router.reset_node_circuit(self.db.list_nodes()[0].id)
        done_a = asyncio.run(self.router.process_next_task())
        done_b = asyncio.run(self.router.process_next_task())
        assert done_a is not None and done_b is not None
        self.assertEqual(done_a.status, "completed")
        self.assertEqual(done_b.status, "completed")
        self.assertIsNotNone(done_a.job_id)

        # 3. Manual retry on task & on job via Admin API
        r_rt = self.client.post(f"/admin/api/tasks/{t1_id}/retry")
        self.assertEqual(r_rt.status_code, 200)
        self.assertEqual(r_rt.json()["task"]["status"], "queued")
        self.assertEqual(r_rt.json()["task"]["retries"], 0)

        r_rj = self.client.post(f"/admin/api/jobs/{done_a.job_id}/retry")
        self.assertEqual(r_rj.status_code, 200)
        self.assertEqual(r_rj.json()["kind"], "job")
        self.assertEqual(r_rj.json()["source_job_id"], done_a.job_id)

        # Cancel & list tasks
        r_cancel = self.client.post(f"/admin/api/tasks/{t1_id}/cancel")
        self.assertEqual(r_cancel.status_code, 200)
        self.assertEqual(r_cancel.json()["task"]["status"], "cancelled")

        r_list = self.client.get("/admin/api/tasks")
        self.assertEqual(r_list.status_code, 200)
        self.assertGreaterEqual(len(r_list.json()["items"]), 3)
        self.assertIn("counts", r_list.json())

        # 4. Terminal failure refunds API key quota
        qkey = self.db.create_api_key(ApiKeyCreate(name="TaskRefundKey", quota_limit=5))
        self.db.increment_api_key_usage(qkey.id)
        self.assertEqual(self.db.get_api_key(qkey.id).quota_used, 1)  # type: ignore[union-attr]
        s_img.fail_generate = True
        fail_task = self.router.submit_task(
            task_type="image",
            model="qwen-image-2.1-turbo",
            payload={"prompt": "doomed"},
            max_retries=0,
            api_key_id=qkey.id,
        )
        claimed = self.db.update_task(fail_task.id, status="running")
        assert claimed is not None
        out_fail = asyncio.run(self.router.process_task(claimed))
        self.assertEqual(out_fail.status, "failed")
        self.assertEqual(self.db.get_api_key(qkey.id).quota_used, 0)  # type: ignore[union-attr]

        # 5. Startup reconciliation of interrupted running task
        self.db.update_task(t2_id, status="running", retries=0, max_retries=2)
        rec = self.router.reconcile_interrupted_tasks()
        self.assertGreaterEqual(rec["tasks_requeued"], 1)
        self.assertEqual(self.db.get_task(t2_id).status, "queued")  # type: ignore[union-attr]

    def test_webhook_builders_hmac_and_mock_http_test_fire(self) -> None:
        ts = 1764300000
        secret = "super-secret-key"
        details = {"node_id": "node-1", "gpu_tier": "G4"}

        # 1. Feishu payload + HMAC-SHA256 sign
        f_pay, _, f_hdr = build_feishu_payload("circuit_open", "Breaker Open", details, secret=secret, timestamp=ts)
        self.assertEqual(f_pay["msg_type"], "interactive")
        self.assertEqual(f_pay["card"]["header"]["template"], "red")
        self.assertEqual(f_pay["timestamp"], str(ts))
        self.assertEqual(f_pay["sign"], compute_feishu_sign(secret, ts))
        self.assertEqual(f_hdr["X-Colab2API-Event"], "circuit_open")

        # 2. Slack Block Kit payload
        s_pay, s_raw, s_hdr = build_slack_payload("low_cu_balance", "Low CU", details, secret=secret, timestamp=ts)
        self.assertIn("blocks", s_pay)
        self.assertEqual(s_pay["blocks"][0]["type"], "header")
        self.assertEqual(s_hdr["X-Colab2API-Signature"], f"sha256={compute_hmac_sha256_hex(secret, s_raw)}")

        # 3. Discord Embeds payload
        d_pay, d_raw, d_hdr = build_discord_payload("deploy_succeeded", "Node Online", details, secret=secret, timestamp=ts)
        self.assertEqual(d_pay["username"], "Colab2API")
        self.assertEqual(d_pay["embeds"][0]["color"], 0x16A34A)
        self.assertEqual(d_hdr["X-Colab2API-Signature"], f"sha256={compute_hmac_sha256_hex(secret, d_raw)}")

        # 4. Generic JSON payload + HMAC
        g_pay, g_raw, g_hdr = build_generic_payload("task_failed", "Task Failed", details, secret=secret, timestamp=ts)
        self.assertEqual(g_pay["event"], "task_failed")
        self.assertEqual(g_pay["source"], "colab2api")
        expected_sig = hmac.new(secret.encode("utf-8"), g_raw, hashlib.sha256).hexdigest()
        self.assertEqual(g_hdr["X-Colab2API-Signature"], f"sha256={expected_sig}")
        self.assertGreaterEqual(len(WEBHOOK_EVENTS), 8)

        # 5. Live mock HTTP Webhook CRUD + Test-Fire
        s_hook = self._spawn_server(label="wh-target")
        r_create = self.client.post(
            "/admin/api/webhooks",
            json={
                "name": "Local Generic Hook",
                "provider": "generic",
                "url": f"{s_hook.base_url}/webhook",
                "secret": secret,
                "events": ["circuit_open", "deploy_failed"],
            },
        )
        self.assertEqual(r_create.status_code, 200)
        wh_id = r_create.json()["id"]

        r_test = self.client.post(f"/admin/api/webhooks/{wh_id}/test")
        self.assertEqual(r_test.status_code, 200)
        tdata = r_test.json()
        self.assertTrue(tdata["ok"])
        self.assertEqual(tdata["status_code"], 200)
        self.assertEqual(tdata["webhook"]["last_status"], 200)
        self.assertIsNotNone(tdata["webhook"]["last_triggered_at"])

        self.assertEqual(len(s_hook.webhook_hits), 1)
        hit = s_hook.webhook_hits[0]
        self.assertEqual(hit["json"]["event"], "test")
        self.assertEqual(
            hit["headers"]["x-colab2api-signature"],
            f"sha256={compute_hmac_sha256_hex(secret, hit['raw'])}",
        )

        # Update & delete webhook
        self.assertEqual(
            self.client.patch(f"/admin/api/webhooks/{wh_id}", json={"provider": "feishu"}).status_code,
            200,
        )
        self.assertEqual(self.client.delete(f"/admin/api/webhooks/{wh_id}").status_code, 200)

    def test_analytics_24h_and_7d_endpoints_and_groups_crud(self) -> None:
        s_img = self._spawn_server(label="ana-img")
        self._create_qwen_node("ana-img", s_img.base_url)
        self.db.update_account("acc-default", balance_cu=500.0, usage_rate_cu_hr=10.0)

        # Fire 2 successful requests + 1 error request + sample CU metrics
        self.assertEqual(
            self.client.post(
                "/v1/images/generations",
                json={"model": "qwen-image-2.1-turbo", "prompt": "analytics 1"},
                headers=self.auth_headers,
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.post(
                "/v1/images/generations",
                json={"model": "dall-e-3", "prompt": "analytics 2"},
                headers=self.auth_headers,
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.post(
                "/v1/images/generations",
                json={"model": "qwen-image-2.1-turbo", "prompt": ""},
                headers=self.auth_headers,
            ).status_code,
            400,
        )
        cu_sample = self.router.sample_cu_metrics_once(interval_sec=300.0)
        self.assertGreater(cu_sample["cu_burned_delta"], 0.0)

        # GET /admin/api/analytics?range=24h
        r_24 = self.client.get("/admin/api/analytics?range=24h")
        self.assertEqual(r_24.status_code, 200)
        a24 = r_24.json()
        self.assertEqual(a24["range"], "24h")
        self.assertEqual(a24["hours"], 24)
        self.assertEqual(len(a24["series"]), 24)
        self.assertGreaterEqual(a24["totals"]["total_requests"], 3)
        self.assertGreaterEqual(a24["totals"]["success_requests"], 2)
        self.assertGreaterEqual(a24["totals"]["error_requests"], 1)
        self.assertGreater(a24["totals"]["cu_burned_est"], 0.0)
        self.assertGreaterEqual(len(a24["models"]), 1)
        self.assertGreaterEqual(len(a24["nodes"]), 1)
        self.assertEqual(a24["pool"]["online_nodes"], 1)

        # GET /admin/api/analytics?range=7d
        r_7d = self.client.get("/admin/api/analytics?range=7d")
        self.assertEqual(r_7d.status_code, 200)
        self.assertEqual(r_7d.json()["hours"], 168)
        self.assertEqual(len(r_7d.json()["series"]), 168)

        # Groups Admin CRUD & default-group delete protection
        r_gl = self.client.get("/admin/api/groups")
        self.assertEqual(r_gl.status_code, 200)
        self.assertEqual(len(r_gl.json()["strategies"]), 5)
        self.assertEqual(self.client.delete("/admin/api/groups/default").status_code, 400)

        r_gc = self.client.post(
            "/admin/api/groups",
            json={"name": "vip-pool", "routing_strategy": "fill-first", "priority": 30},
        )
        self.assertEqual(r_gc.status_code, 200)
        gid = r_gc.json()["id"]
        self.assertEqual(
            self.client.patch(f"/admin/api/groups/{gid}", json={"routing_strategy": "sticky-session"}).status_code,
            200,
        )
        self.assertEqual(self.client.delete(f"/admin/api/groups/{gid}").status_code, 200)


if __name__ == "__main__":
    unittest.main()
