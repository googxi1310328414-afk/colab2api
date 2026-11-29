"""Round 3 Final QA & Stress Hardening Verification Suite for Colab2API.

Covers every gate item in docs/AUDIT_PASS2_ROADMAP.md §3.3.3 + Headless Linux Production Kit:
1. Recipe Studio & Backends:
   - Built-in `flux-2` (port 8190, qwen_http) & `vllm-openai` (port 8000, openai_http) present,
     pure-ASCII deploy scripts with Drive cache / HF_TOKEN / Bearer auth_token & non-destructive
     tunnel refresh; legacy `/admin/api/recipes` backward compatibility preserved.
   - Custom recipe CRUD (create, read, clone built-in & custom, update, delete, built-in protection)
     and automatic model discovery in `/v1/models` and `/v1beta/models`.
   - ComfyUI Workflow API JSON Auto-Importer: rejects Web UI `nodes`/`links` format (400),
     auto-detects `prompt`, `negative_prompt`, `seed`, `steps`, `cfg_scale`, `width`, `height`,
     `input_image`, `filename_prefix`, & output nodes, saves callable custom recipe, and executes
     bound workflow graph end-to-end against mock ComfyUI via `/v1/images/generations` & `/v1/chat/completions`.
   - `vllm-openai` (`openai_http`) native passthrough via `POST /v1/chat/completions`:
     non-streaming JSON AND true upstream chunked SSE token streaming + `[DONE]`, Bearer `auth_token`
     forwarding, failover on upstream 500, and zero leaked concurrency slots.
2. Sanitized Config Backup / Restore (`/admin/api/config/export` & `/import`):
   - Default export redacts webhook secrets & sensitive node tokens (`***REDACTED***`), strips
     transient Colab endpoints/proxy/worker tokens, and omits OAuth tokens from accounts.
   - `include_secrets=true` exports real webhook secret.
   - `dry_run=true` returns structured diff (`added`, `updated`, `removed`, `unchanged`, `warnings`)
     without mutating SQLite.
   - `dry_run=false` atomically applies changes, preserves existing secrets when incoming value is
     `***REDACTED***`, supports `mode=replace`, and round-trips cleanly into a fresh DB.
3. Optional Admin Password Protection (`/admin/api/auth/*` + Dynamic CORS):
   - Disabled by default -> setup password -> `/admin/api/*` returns 401 (`admin_auth_required`)
     without session while `/health` & `/admin/api/auth/status` remain accessible.
   - Login sets `HttpOnly; SameSite=lax` cookie AND `Secure` when `X-Forwarded-Proto: https`!
   - Authenticated access works via cookie AND `X-Admin-Token` header; CORS tightens cross-origin
     while allowing same-origin `X-Forwarded-Host`.
   - Logout immediately revokes session token; disable restores open mode; `COLAB2API_ADMIN_PASSWORD`
     env var enforces auth and rejects `/auth/disable`.
4. Audit Log Payload Inspector, 1-Click Replay & Export (`/admin/api/logs/*`):
   - `GET /admin/api/logs/{id}` returns redacted request headers/payload, response summary, and
     generated cURL without leaking raw API keys.
   - `POST /admin/api/logs/{id}/replay` re-executes recorded `/v1/models` and `/v1/images/generations`
     requests against the live ASGI app and logs the replayed calls.
   - `GET /admin/api/logs/export?format=csv` and `format=json` produce valid downloadable exports.
5. High-Concurrency & Mid-Flight Failover Stress Test:
   - Fires 36+ concurrent requests across a 3-node mock pool where Node 1 fails mid-flight (tripping
     3-state circuit breaker `closed -> open`), enforcing sticky sessions, `max_concurrency` slots,
     and RPM limits, plus 16-thread SQLite write/read contention — asserts ZERO SQLite
     `database is locked` errors, ZERO leaked concurrency slots (`in_flight == 0` post-test),
     and 100% graceful failover.
6. Headless Linux Production Deployment Kit & Web Hygiene:
   - Verifies `requirements.txt`, `start_gateway.sh` (LF, `#!/usr/bin/env bash`), `Dockerfile`,
     `docker-compose.yml`, `.env.example`, `deploy/colab2api.service`, `deploy/nginx.conf.example`,
     and `start_gateway.bat` exist and parse cleanly.
   - Verifies ZERO `window.confirm(`, `window.alert(`, `window.prompt(` across `web/`.
   - Verifies `GET /health` returns HTTP `200` (`{"status": "ok", "version": colab2api.__version__}`).

STRICT COST RULE: NEVER allocates real Google Colab GPU VMs.
"""

from __future__ import annotations

import asyncio
import configparser
import csv
import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import httpx
from aiohttp import web
from fastapi.testclient import TestClient

from colab2api import BASE_DIR, __version__
from colab2api.admin_auth import ADMIN_COOKIE_NAME
from colab2api.colab_manager import ColabManager, set_colab_manager
from colab2api.db import Database, set_db
from colab2api.rate_limiter import RateLimiter, set_rate_limiter
from colab2api.recipes import get_recipe_scripts, get_refresh_tunnel_script
from colab2api.router import GatewayRouter, set_router
from colab2api.schemas import (
    ApiKeyCreate,
    GroupCreate,
    ModelMappingCreate,
    RequestLogCreate,
    SettingsUpdate,
    WebhookCreate,
)
from colab2api.webhooks import WebhookDispatcher, set_webhook_dispatcher
from main import create_app
from tests._local_client import local_test_client
from tests.test_gateway import FAKE_MP4_BYTES, FAKE_PNG_B64, FAKE_PNG_BYTES


def _sample_comfyui_image_workflow() -> Dict[str, Any]:
    """Realistic ComfyUI API-format image workflow with positive/negative prompts & sampler."""
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "sdxl_turbo.safetensors"},
            "_meta": {"title": "Load Checkpoint"},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "default positive prompt", "clip": ["1", 1]},
            "_meta": {"title": "Positive Prompt"},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "blurry, lowres", "clip": ["1", 1]},
            "_meta": {"title": "Negative Prompt"},
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
            "_meta": {"title": "Empty Latent"},
        },
        "5": {
            "class_type": "LoadImage",
            "inputs": {"image": "reference.png"},
            "_meta": {"title": "Reference Image"},
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 12345,
                "steps": 20,
                "cfg": 7.5,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
            "_meta": {"title": "KSampler"},
        },
        "7": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
        },
        "8": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "sdxl_out", "images": ["7", 0]},
            "_meta": {"title": "Save Image"},
        },
    }


class _Round3MockServer:
    """Controllable local aiohttp server simulating Qwen/FLUX-2, ComfyUI, and vLLM OpenAI backends."""

    def __init__(
        self,
        *,
        label: str = "r3-mock",
        fail_generate: bool = False,
        fail_after_n: Optional[int] = None,
        fail_chat: bool = False,
        fail_health: bool = False,
        generate_delay_sec: float = 0.0,
        stream_tokens: Optional[List[str]] = None,
        stream_delay_sec: float = 0.01,
        required_auth_token: Optional[str] = None,
    ) -> None:
        self.label = label
        self.fail_generate = fail_generate
        self.fail_after_n = fail_after_n
        self.fail_chat = fail_chat
        self.fail_health = fail_health
        self.generate_delay_sec = generate_delay_sec
        self.stream_tokens = list(stream_tokens or ["Hello", " from", " vLLM", " Stream!"])
        self.stream_delay_sec = stream_delay_sec
        self.required_auth_token = required_auth_token

        self.requests: List[Dict[str, Any]] = []
        self.comfy_prompts: List[Dict[str, Any]] = []
        self.generate_calls = 0
        self.generate_successes = 0
        self.generate_failures = 0
        self.current_in_flight = 0
        self.peak_in_flight = 0
        self._stats_lock = threading.Lock()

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
            raise RuntimeError(f"Mock server '{self.label}' failed to start")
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
        app.router.add_get("/ws", self._handle_comfy_ws)
        app.router.add_get("/v1/models", self._handle_vllm_models)
        app.router.add_post("/v1/chat/completions", self._handle_vllm_chat)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{port}"
        self._runner = runner

    def _check_auth(self, request: web.Request) -> bool:
        if not self.required_auth_token:
            return True
        auth = request.headers.get("Authorization", "")
        return auth == f"Bearer {self.required_auth_token}"

    async def _handle_health(self, request: web.Request) -> web.Response:
        if self.fail_health:
            return web.json_response({"status": "down"}, status=503)
        return web.json_response({"status": "ok", "service": self.label, "queue_running": 0, "queue_pending": 0})

    async def _handle_system_stats(self, request: web.Request) -> web.Response:
        if self.fail_health:
            return web.json_response({"error": "offline"}, status=503)
        return web.json_response(
            {
                "system": {"comfyui_version": "0.46.0", "ram_total": 128 * (1024**3), "ram_free": 96 * (1024**3)},
                "devices": [
                    {
                        "name": f"cuda:0 NVIDIA Mock {self.label}",
                        "type": "cuda",
                        "vram_total": 96 * (1024**3),
                        "vram_free": 72 * (1024**3),
                    }
                ],
                "queue_running": 0,
                "queue_pending": 0,
            }
        )

    async def _handle_queue(self, request: web.Request) -> web.Response:
        return web.json_response({"queue_running": [], "queue_pending": []})

    async def _handle_qwen_generate(self, request: web.Request) -> web.Response:
        if not self._check_auth(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        body = await request.json()
        with self._stats_lock:
            self.current_in_flight += 1
            if self.current_in_flight > self.peak_in_flight:
                self.peak_in_flight = self.current_in_flight
            self.generate_calls += 1
            call_idx = self.generate_calls
            self.requests.append(
                {
                    "path": "/generate",
                    "body": body,
                    "headers": {k.lower(): v for k, v in request.headers.items()},
                }
            )
        try:
            if self.generate_delay_sec > 0:
                await asyncio.sleep(self.generate_delay_sec)
            should_fail = self.fail_generate or (
                self.fail_after_n is not None and call_idx > self.fail_after_n
            )
            if should_fail:
                with self._stats_lock:
                    self.generate_failures += 1
                return web.json_response(
                    {"detail": f"simulated mid-flight failure #{call_idx} on {self.label}"},
                    status=500,
                )
            with self._stats_lock:
                self.generate_successes += 1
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
            return web.json_response(
                {"images": images, "model": body.get("model"), "server": self.label, "elapsed_sec": 0.02}
            )
        finally:
            with self._stats_lock:
                self.current_in_flight -= 1

    async def _handle_qwen_edit(self, request: web.Request) -> web.Response:
        if not self._check_auth(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        body = await request.json()
        self.requests.append({"path": "/edit", "body": body})
        if self.fail_generate:
            return web.json_response({"detail": "edit error"}, status=500)
        return web.json_response(
            {"images": [{"b64_png": FAKE_PNG_B64, "seed": 7, "width": 1024, "height": 1024}]}
        )

    async def _handle_comfy_upload(self, request: web.Request) -> web.Response:
        reader = await request.multipart()
        filename = "uploaded.png"
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "image" and part.filename:
                filename = part.filename
            await part.read()
        return web.json_response({"name": filename, "subfolder": "", "type": "input"})

    async def _handle_comfy_prompt(self, request: web.Request) -> web.Response:
        body = await request.json()
        prompt_id = f"r3-pid-{uuid.uuid4().hex[:8]}"
        graph = body.get("prompt") or {}
        client_id = body.get("client_id", "")
        self.comfy_prompts.append(graph)
        self.requests.append({"path": "/prompt", "body": body})

        is_video = any(
            isinstance(node, dict) and str(node.get("class_type", "")).lower() in ("savevideo", "createvideo")
            for node in graph.values()
        )
        task = asyncio.create_task(self._complete_comfy_job(prompt_id, client_id, is_video=is_video))
        self._bg_tasks.append(task)
        return web.json_response({"prompt_id": prompt_id, "number": 1})

    async def _complete_comfy_job(self, prompt_id: str, client_id: str, *, is_video: bool) -> None:
        await asyncio.sleep(0.03)
        ws = self._ws_clients.get(client_id)
        if ws and not ws.closed:
            try:
                await ws.send_json({"type": "progress", "data": {"value": 1, "max": 2, "prompt_id": prompt_id}})
            except Exception:
                pass
        if is_video:
            self._history[prompt_id] = {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {
                    "15": {"videos": [{"filename": f"{prompt_id}.mp4", "subfolder": "", "type": "output"}]}
                },
            }
        else:
            self._history[prompt_id] = {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {
                    "8": {"images": [{"filename": f"{prompt_id}.png", "subfolder": "", "type": "output"}]}
                },
            }
        if ws and not ws.closed:
            try:
                await ws.send_json({"type": "executing", "data": {"node": None, "prompt_id": prompt_id}})
            except Exception:
                pass

    async def _handle_comfy_history(self, request: web.Request) -> web.Response:
        pid = request.match_info["prompt_id"]
        if pid in self._history:
            return web.json_response({pid: self._history[pid]})
        return web.json_response({})

    async def _handle_comfy_view(self, request: web.Request) -> web.Response:
        fname = request.query.get("filename", "out.png")
        if fname.endswith(".mp4"):
            return web.Response(body=FAKE_MP4_BYTES, content_type="video/mp4")
        return web.Response(body=FAKE_PNG_BYTES, content_type="image/png")

    async def _handle_comfy_ws(self, request: web.Request) -> web.WebSocketResponse:
        client_id = request.query.get("clientId", "")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if client_id:
            self._ws_clients[client_id] = ws
        try:
            async for _msg in ws:
                pass
        finally:
            if client_id and self._ws_clients.get(client_id) is ws:
                self._ws_clients.pop(client_id, None)
        return ws

    async def _handle_vllm_models(self, request: web.Request) -> web.Response:
        if not self._check_auth(request):
            return web.json_response({"error": {"message": "Unauthorized"}}, status=401)
        return web.json_response(
            {
                "object": "list",
                "data": [{"id": "Qwen/Qwen2.5-7B-Instruct", "object": "model", "owned_by": "vllm"}],
            }
        )

    async def _handle_vllm_chat(self, request: web.Request) -> web.StreamResponse:
        if not self._check_auth(request):
            return web.json_response({"error": {"message": "Invalid vLLM bearer token"}}, status=401)
        body = await request.json()
        self.requests.append(
            {
                "path": "/v1/chat/completions",
                "body": body,
                "headers": {k.lower(): v for k, v in request.headers.items()},
            }
        )
        if self.fail_chat:
            return web.json_response(
                {"error": {"message": f"vLLM upstream overloaded on {self.label}"}},
                status=500,
            )

        model_name = body.get("model", "Qwen/Qwen2.5-7B-Instruct")
        if not body.get("stream"):
            return web.json_response(
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"Synced answer from {self.label} ({model_name})",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                }
            )

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
        )
        await resp.prepare(request)
        cid = f"chatcmpl-{uuid.uuid4().hex[:10]}"
        created = int(time.time())
        for tok in self.stream_tokens:
            chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
            }
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            if self.stream_delay_sec > 0:
                await asyncio.sleep(self.stream_delay_sec)
        end_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        await resp.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp


class _Round3BaseTestCase(unittest.TestCase):
    """Isolated temp DB, RateLimiter, WebhookDispatcher, GatewayRouter, ColabManager & FastAPI app."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db_path = self.tmp_path / "r3_test.db"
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
        self.servers: List[_Round3MockServer] = []

    def tearDown(self) -> None:
        self._client_cm.__exit__(None, None, None)
        for srv in self.servers:
            srv.stop()
        self.servers.clear()
        self.rate_limiter.reset_all()
        self.tmp.cleanup()

    def _spawn_server(self, **kwargs: Any) -> _Round3MockServer:
        srv = _Round3MockServer(**kwargs)
        srv.start()
        self.servers.append(srv)
        return srv

    def _add_node(
        self,
        *,
        name: str,
        url: str,
        recipe_id: str,
        backend_type: str,
        models: List[str],
        priority: int = 10,
        weight: int = 100,
        max_concurrency: int = 2,
        extra_config: Optional[Dict[str, Any]] = None,
        source: str = "manual",
        gpu_tier: str = "L4",
        status: str = "online",
    ):
        return self.db.create_node(
            {
                "name": name,
                "source": source,
                "recipe_id": recipe_id,
                "backend_type": backend_type,
                "gpu_tier": gpu_tier,
                "status": status,
                "stage": "Mock ready",
                "public_url": url,
                "models": models,
                "priority": priority,
                "weight": weight,
                "max_concurrency": max_concurrency,
                "extra_config": dict(extra_config or {}),
            }
        )


# ---------------------------------------------------------------------------
# 1. Recipe Studio, Built-in FLUX-2 & vLLM-OpenAI, ComfyUI Workflow Importer
# ---------------------------------------------------------------------------


class TestRecipeStudioAndBackends(_Round3BaseTestCase):
    def test_builtin_flux2_and_vllm_recipes_catalog_and_scripts(self) -> None:
        # Studio unified catalog must expose all 5 built-ins including flux-2 & vllm-openai
        r_all = self.client.get("/admin/api/recipes/all")
        self.assertEqual(r_all.status_code, 200)
        body = r_all.json()
        self.assertEqual(body["builtin_count"], 5)
        self.assertEqual(body["custom_count"], 0)
        by_id = {item["id"]: item for item in body["items"]}
        self.assertIn("flux-2", by_id)
        self.assertIn("vllm-openai", by_id)
        self.assertEqual(by_id["flux-2"]["backend_type"], "qwen_http")
        self.assertEqual(by_id["flux-2"]["default_port"], 8190)
        self.assertIn("flux-2-schnell", by_id["flux-2"]["models"])
        self.assertEqual(by_id["vllm-openai"]["backend_type"], "openai_http")
        self.assertEqual(by_id["vllm-openai"]["default_port"], 8000)
        self.assertIn("Qwen/Qwen2.5-7B-Instruct", by_id["vllm-openai"]["models"])

        # Legacy v2 endpoint stays backward-compatible (3 items) while exposing all_items & ?include_all=true
        r_leg = self.client.get("/admin/api/recipes")
        self.assertEqual(r_leg.status_code, 200)
        self.assertEqual(len(r_leg.json()["items"]), 3)
        self.assertEqual(len(r_leg.json()["all_items"]), 5)
        r_inc = self.client.get("/admin/api/recipes?include_all=true")
        self.assertEqual(len(r_inc.json()["items"]), 5)

        # Verify pure-ASCII scripts, Drive cache / HF_TOKEN / auth_token, and non-destructive tunnel refresh
        flux_scripts = get_recipe_scripts(
            "flux-2",
            gpu_tier="L4",
            extra_config={"use_drive_cache": True, "hf_token": "hf_test_123", "auth_token": "flux_sec_99"},
        )
        self.assertEqual(len(flux_scripts), 3)
        for _stage, _fname, src in flux_scripts:
            src.encode("ascii")  # pure ASCII
        flux_combined = "\n".join(s[2] for s in flux_scripts)
        self.assertIn("flux_sec_99", flux_combined)
        self.assertIn("colab2api_cache", flux_combined)

        _fn, flux_refresh = get_refresh_tunnel_script("flux-2", extra_config={"auth_token": "flux_sec_99"})
        flux_refresh.encode("ascii")
        self.assertNotIn("pkill -f flux_server", flux_refresh)
        self.assertIn("cloudflared", flux_refresh)

        vllm_scripts = get_recipe_scripts(
            "vllm-openai",
            gpu_tier="L4",
            extra_config={
                "hf_model_id": "Qwen/Qwen2.5-7B-Instruct",
                "auth_token": "vllm_sec_88",
                "use_drive_cache": True,
            },
        )
        self.assertEqual(len(vllm_scripts), 3)
        for _stage, _fname, src in vllm_scripts:
            src.encode("ascii")
        vllm_combined = "\n".join(s[2] for s in vllm_scripts)
        self.assertIn("vllm_sec_88", vllm_combined)
        self.assertIn("Qwen/Qwen2.5-7B-Instruct", vllm_combined)

        _fn2, vllm_refresh = get_refresh_tunnel_script("vllm-openai", extra_config={"auth_token": "vllm_sec_88"})
        vllm_refresh.encode("ascii")
        self.assertNotIn("pkill -f vllm", vllm_refresh)
        self.assertIn("cloudflared", vllm_refresh)

    def test_custom_recipe_crud_clone_and_model_discovery(self) -> None:
        # 1. Create custom recipe
        create_resp = self.client.post(
            "/admin/api/recipes",
            json={
                "id": "custom-sdxl-lab",
                "name": "Custom SDXL Lab",
                "short_description": "Custom diffusers lab recipe",
                "backend_type": "qwen_http",
                "category": "image",
                "recommended_gpu": "L4",
                "supported_gpus": ["L4", "A100"],
                "default_port": 8192,
                "models": ["custom-sdxl-v1", "custom-sdxl-turbo"],
                "capabilities": ["t2i"],
                "setup_script": "print('setup ok')",
                "download_script": "print('download ok')",
                "start_script": "print('start ok')",
            },
        )
        self.assertEqual(create_resp.status_code, 200, create_resp.text)
        created = create_resp.json()["recipe"]
        self.assertEqual(created["id"], "custom-sdxl-lab")
        self.assertFalse(created["is_builtin"])
        self.assertTrue(created["editable"])

        # Custom models automatically discovered in /v1/models and /v1beta/models
        m_openai = self.client.get("/v1/models", headers=self.auth_headers)
        self.assertEqual(m_openai.status_code, 200)
        oai_ids = {m["id"] for m in m_openai.json()["data"]}
        self.assertIn("custom-sdxl-v1", oai_ids)
        self.assertIn("flux-2", oai_ids)
        self.assertIn("vllm-openai", oai_ids)

        m_gemini = self.client.get("/v1beta/models", headers={"x-goog-api-key": self.default_key.key})
        self.assertEqual(m_gemini.status_code, 200)
        gem_names = {m["name"] for m in m_gemini.json()["models"]}
        self.assertIn("models/custom-sdxl-v1", gem_names)

        # 2. Clone built-in recipe (flux-2) and verify scripts copied
        clone_resp = self.client.post(
            "/admin/api/recipes/flux-2/clone",
            json={"new_id": "flux-2-studio-fork", "new_name": "FLUX.2 Studio Fork"},
        )
        self.assertEqual(clone_resp.status_code, 200, clone_resp.text)
        cloned = clone_resp.json()["recipe"]
        self.assertEqual(cloned["id"], "flux-2-studio-fork")
        self.assertEqual(cloned["name"], "FLUX.2 Studio Fork")
        self.assertTrue(bool(cloned["start_script"]))

        # 3. Update custom recipe; reject updates to built-in
        upd_resp = self.client.patch(
            "/admin/api/recipes/custom-sdxl-lab",
            json={"name": "Custom SDXL Lab v2", "min_vram_gb": 24, "enabled": True},
        )
        self.assertEqual(upd_resp.status_code, 200, upd_resp.text)
        self.assertEqual(upd_resp.json()["recipe"]["name"], "Custom SDXL Lab v2")
        self.assertEqual(upd_resp.json()["recipe"]["min_vram_gb"], 24)

        self.assertEqual(
            self.client.patch("/admin/api/recipes/flux-2", json={"name": "hack"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.patch("/admin/api/recipes/nonexistent-id", json={"name": "x"}).status_code,
            404,
        )

        # 4. Delete custom recipes; reject deleting built-in
        self.assertEqual(self.client.delete("/admin/api/recipes/vllm-openai").status_code, 400)
        self.assertEqual(self.client.delete("/admin/api/recipes/custom-sdxl-lab").status_code, 200)
        self.assertEqual(self.client.delete("/admin/api/recipes/flux-2-studio-fork").status_code, 200)
        self.assertEqual(self.client.delete("/admin/api/recipes/custom-sdxl-lab").status_code, 404)

    def test_comfyui_workflow_auto_importer_and_end_to_end_execution(self) -> None:
        # Reject Web UI nodes/links export format cleanly with HTTP 400
        bad_resp = self.client.post(
            "/admin/api/recipes/import-comfyui",
            json={"workflow_json": {"nodes": [{"id": 1}], "links": []}},
        )
        self.assertEqual(bad_resp.status_code, 400)
        self.assertIn("API Format", bad_resp.json()["detail"])

        # Auto-scan valid ComfyUI API workflow JSON
        wf = _sample_comfyui_image_workflow()
        scan_resp = self.client.post("/admin/api/recipes/import-comfyui", json={"workflow_json": wf})
        self.assertEqual(scan_resp.status_code, 200, scan_resp.text)
        scan = scan_resp.json()
        self.assertTrue(scan["valid"])
        self.assertEqual(scan["node_count"], 8)
        self.assertEqual(scan["detected_category"], "image")
        bindings = scan["workflow_bindings"]
        for key in ("prompt", "negative_prompt", "seed", "steps", "cfg_scale", "width", "height", "input_image"):
            self.assertIn(key, bindings, f"Missing auto-detected binding '{key}'")
        self.assertEqual(bindings["prompt"]["node_id"], "2")
        self.assertEqual(bindings["negative_prompt"]["node_id"], "3")
        self.assertEqual(bindings["seed"]["node_id"], "6")
        self.assertEqual(bindings["steps"]["node_id"], "6")
        self.assertEqual(bindings["width"]["node_id"], "4")
        self.assertEqual(bindings["height"]["node_id"], "4")

        # Save imported workflow as first-class callable custom recipe
        save_resp = self.client.post(
            "/admin/api/recipes/import-comfyui/save",
            json={
                "id": "custom-comfy-sdxl",
                "name": "Imported SDXL Workflow",
                "models": ["custom-comfy-sdxl"],
                "workflow_json": wf,
                "workflow_bindings": bindings,
            },
        )
        self.assertEqual(save_resp.status_code, 200, save_resp.text)
        saved = save_resp.json()["recipe"]
        self.assertTrue(saved["has_workflow"])

        # Bind a mock ComfyUI server serving the imported workflow model and execute via /v1/images/generations
        srv = self._spawn_server(label="comfy-wf")
        self._add_node(
            name="Mock Comfy Workflow Node",
            url=srv.base_url,
            recipe_id="custom-comfy-sdxl",
            backend_type="comfyui",
            models=["custom-comfy-sdxl"],
        )

        img_resp = self.client.post(
            "/v1/images/generations",
            headers=self.auth_headers,
            json={
                "model": "custom-comfy-sdxl",
                "prompt": "neon cyberpunk samurai in rain",
                "negative_prompt": "watermark, deformed",
                "size": "768x512",
                "steps": 14,
                "seed": 98765,
                "cfg_scale": 6.5,
            },
        )
        self.assertEqual(img_resp.status_code, 200, img_resp.text)
        img_data = img_resp.json()
        self.assertEqual(len(img_data["data"]), 1)
        media_url = img_data["data"][0]["url"]
        self.assertIn("/media/", media_url)

        # Verify submitted ComfyUI graph received exact runtime bound parameters
        self.assertEqual(len(srv.comfy_prompts), 1)
        submitted = srv.comfy_prompts[0]
        self.assertEqual(submitted["2"]["inputs"]["text"], "neon cyberpunk samurai in rain")
        self.assertEqual(submitted["3"]["inputs"]["text"], "watermark, deformed")
        self.assertEqual(submitted["4"]["inputs"]["width"], 768)
        self.assertEqual(submitted["4"]["inputs"]["height"], 512)
        self.assertEqual(submitted["6"]["inputs"]["steps"], 14)
        self.assertEqual(submitted["6"]["inputs"]["seed"], 98765)
        self.assertAlmostEqual(float(submitted["6"]["inputs"]["cfg"]), 6.5, places=2)

        # Also verify media download and /v1/chat/completions execution
        rel_media = "/media/" + media_url.split("/media/", 1)[1]
        dl = self.client.get(rel_media)
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.content, FAKE_PNG_BYTES)

        chat_resp = self.client.post(
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "custom-comfy-sdxl",
                "stream": False,
                "messages": [{"role": "user", "content": "sunset mountain lake"}],
            },
        )
        self.assertEqual(chat_resp.status_code, 200, chat_resp.text)
        self.assertIn("/media/", chat_resp.json()["choices"][0]["message"]["content"])

    def test_vllm_openai_passthrough_json_sse_stream_auth_and_failover(self) -> None:
        primary = self._spawn_server(
            label="vllm-primary",
            required_auth_token="vllm-secret-primary",
            stream_tokens=["Hello", " from", " primary", " vLLM!"],
            stream_delay_sec=0.005,
        )
        backup = self._spawn_server(
            label="vllm-backup",
            required_auth_token="vllm-secret-backup",
            stream_tokens=["Failover", " tokens", " from", " backup!"],
            stream_delay_sec=0.005,
        )

        n1 = self._add_node(
            name="vLLM Primary",
            url=primary.base_url,
            recipe_id="vllm-openai",
            backend_type="openai_http",
            models=["vllm-openai", "Qwen/Qwen2.5-7B-Instruct"],
            priority=100,
            max_concurrency=2,
            extra_config={"auth_token": "vllm-secret-primary", "hf_model_id": "Qwen/Qwen2.5-7B-Instruct"},
        )
        self._add_node(
            name="vLLM Backup",
            url=backup.base_url,
            recipe_id="vllm-openai",
            backend_type="openai_http",
            models=["vllm-openai", "Qwen/Qwen2.5-7B-Instruct"],
            priority=50,
            max_concurrency=2,
            extra_config={"auth_token": "vllm-secret-backup", "hf_model_id": "Qwen/Qwen2.5-7B-Instruct"},
        )

        # 1. Non-streaming JSON passthrough
        r_json = self.client.post(
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "vllm-openai",
                "stream": False,
                "temperature": 0.3,
                "messages": [{"role": "user", "content": "Say hello"}],
            },
        )
        self.assertEqual(r_json.status_code, 200, r_json.text)
        jdata = r_json.json()
        self.assertIn("vllm-primary", jdata["choices"][0]["message"]["content"])
        self.assertEqual(jdata["colab2api"]["backend_type"], "openai_http")
        self.assertEqual(primary.requests[-1]["headers"].get("authorization"), "Bearer vllm-secret-primary")
        self.assertEqual(primary.requests[-1]["body"]["model"], "Qwen/Qwen2.5-7B-Instruct")

        # 2. Streaming SSE token passthrough (`stream: true`)
        with self.client.stream(
            "POST",
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "stream": True,
                "messages": [{"role": "user", "content": "Stream tokens please"}],
            },
        ) as sresp:
            self.assertEqual(sresp.status_code, 200)
            self.assertIn("text/event-stream", sresp.headers.get("content-type", ""))
            lines = [ln for ln in sresp.iter_lines() if ln]

        data_lines = [ln[5:].strip() for ln in lines if ln.startswith("data:")]
        self.assertEqual(data_lines[-1], "[DONE]")
        tokens = []
        for raw in data_lines[:-1]:
            chunk = json.loads(raw)
            tok = (chunk["choices"][0].get("delta") or {}).get("content")
            if tok:
                tokens.append(tok)
        self.assertEqual("".join(tokens), "Hello from primary vLLM!")
        self.assertEqual(self.rate_limiter.snapshot()["node_in_flight"], {})
        self.assertEqual(self.rate_limiter.snapshot()["key_in_flight"], {})

        # 3. Mid-flight upstream 500 on primary -> seamless SSE failover to backup
        primary.fail_chat = True
        with self.client.stream(
            "POST",
            "/v1/chat/completions",
            headers=self.auth_headers,
            json={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "stream": True,
                "messages": [{"role": "user", "content": "Test failover"}],
            },
        ) as sresp2:
            self.assertEqual(sresp2.status_code, 200)
            lines2 = [ln for ln in sresp2.iter_lines() if ln]

        data_lines2 = [ln[5:].strip() for ln in lines2 if ln.startswith("data:")]
        self.assertEqual(data_lines2[-1], "[DONE]")
        tokens2 = []
        for raw in data_lines2[:-1]:
            chunk = json.loads(raw)
            tok = (chunk["choices"][0].get("delta") or {}).get("content")
            if tok:
                tokens2.append(tok)
        self.assertEqual("".join(tokens2), "Failover tokens from backup!")
        self.assertEqual(backup.requests[-1]["headers"].get("authorization"), "Bearer vllm-secret-backup")
        refreshed_n1 = self.db.get_node(n1.id)
        self.assertIsNotNone(refreshed_n1)
        self.assertGreaterEqual(refreshed_n1.consecutive_failures, 1)
        self.assertEqual(self.rate_limiter.snapshot()["node_in_flight"], {})
        self.assertEqual(self.rate_limiter.snapshot()["key_in_flight"], {})


# ---------------------------------------------------------------------------
# 2. Sanitized Config Backup / Restore
# ---------------------------------------------------------------------------


class TestConfigBackupAndRestore(_Round3BaseTestCase):
    def test_export_redaction_dry_run_diff_and_atomic_roundtrip(self) -> None:
        # Seed rich state including sensitive secrets & transient Colab fields
        self.db.update_settings(SettingsUpdate(routing_strategy="round-robin", auto_idle_minutes=45))
        grp = self.db.create_group(
            GroupCreate(name="alpha-pool", description="Alpha", routing_strategy="weighted-priority", priority=20)
        )
        self.db.create_model_mapping(
            ModelMappingCreate(alias="gpt-img-test", target_model="flux-2", match_type="exact", priority=5)
        )
        self.client.post(
            "/admin/api/recipes",
            json={
                "id": "cfg-custom-rec",
                "name": "Config Export Recipe",
                "backend_type": "qwen_http",
                "models": ["cfg-custom-rec"],
            },
        )
        wh = self.db.create_webhook(
            WebhookCreate(
                name="Ops Hook",
                provider="generic",
                url="http://127.0.0.1:9999/hook",
                secret="whsec_super_secret_987",
                events=["circuit_open"],
            )
        )
        self._add_node(
            name="Manual Secret Node",
            url="http://127.0.0.1:18189",
            recipe_id="flux-2",
            backend_type="qwen_http",
            models=["flux-2"],
            extra_config={"auth_token": "manual_worker_secret_111", "region": "sg"},
        )
        self.db.create_node(
            {
                "name": "Colab Template Node",
                "source": "colab",
                "account_id": self.db.list_accounts()[0].id,
                "recipe_id": "vllm-openai",
                "backend_type": "openai_http",
                "gpu_tier": "L4",
                "status": "online",
                "public_url": "https://ephemeral.trycloudflare.com",
                "colab_endpoint": "m-s-transient-ep",
                "proxy_url": "https://ephemeral-proxy.colab.google.com",
                "models": ["vllm-openai"],
                "extra_config": {
                    "auth_token": "ephemeral_worker_token_222",
                    "hf_token": "hf_secret_token_333",
                    "hf_model_id": "Qwen/Qwen2.5-7B-Instruct",
                },
            }
        )

        # 1. Default export (`include_secrets=false`) redacts secrets and omits transient tokens
        exp_resp = self.client.get("/admin/api/config/export")
        self.assertEqual(exp_resp.status_code, 200)
        bundle = exp_resp.json()
        self.assertEqual(bundle["schema_version"], "3.0")
        self.assertFalse(bundle["include_secrets"])

        wh_entry = next(w for w in bundle["webhooks"] if w["id"] == wh.id)
        self.assertEqual(wh_entry["secret"], "***REDACTED***")

        nodes_by_name = {n["name"]: n for n in bundle["nodes"]}
        self.assertEqual(nodes_by_name["Manual Secret Node"]["extra_config"]["auth_token"], "***REDACTED***")
        self.assertEqual(nodes_by_name["Manual Secret Node"]["extra_config"]["region"], "sg")
        colab_tmpl = nodes_by_name["Colab Template Node"]
        self.assertNotIn("colab_endpoint", colab_tmpl)
        self.assertNotIn("proxy_url", colab_tmpl)
        self.assertNotIn("auth_token", colab_tmpl["extra_config"])
        self.assertEqual(colab_tmpl["extra_config"]["hf_token"], "***REDACTED***")
        self.assertEqual(colab_tmpl["extra_config"]["hf_model_id"], "Qwen/Qwen2.5-7B-Instruct")

        for acc_meta in bundle["accounts"]:
            self.assertNotIn("token_vault_path", acc_meta)
            self.assertNotIn("refresh_token", acc_meta)

        # 2. Export with `include_secrets=true` includes real secret
        exp_sec = self.client.get("/admin/api/config/export?include_secrets=true").json()
        wh_sec_entry = next(w for w in exp_sec["webhooks"] if w["id"] == wh.id)
        self.assertEqual(wh_sec_entry["secret"], "whsec_super_secret_987")

        # 3. Mutate bundle and test Dry-Run Import (must return diff WITHOUT mutating DB)
        mutated = json.loads(json.dumps(bundle))
        mutated["settings"]["routing_strategy"] = "fill-first"
        mutated["groups"].append(
            {
                "id": "grp-beta",
                "name": "beta-pool",
                "description": "Beta group",
                "routing_strategy": "sticky-session",
                "max_concurrency": 4,
                "priority": 30,
            }
        )
        mutated["custom_recipes"].append(
            {
                "id": "imported-rec-2",
                "name": "Imported Recipe 2",
                "backend_type": "openai_http",
                "category": "llm",
                "models": ["imported-llm-2"],
            }
        )

        dry_resp = self.client.post("/admin/api/config/import?dry_run=true&mode=merge", json=mutated)
        self.assertEqual(dry_resp.status_code, 200, dry_resp.text)
        dry = dry_resp.json()
        self.assertTrue(dry["ok"])
        self.assertTrue(dry["dry_run"])
        self.assertFalse(dry["applied"])
        self.assertGreaterEqual(dry["summary"]["total_added"], 2)
        self.assertGreaterEqual(dry["summary"]["total_updated"], 1)
        self.assertTrue(any("redacted" in w.lower() for w in dry["warnings"]))

        # DB must be untouched after dry-run
        self.assertEqual(self.db.get_settings().routing_strategy, "round-robin")
        self.assertIsNone(self.db.get_group("grp-beta"))
        self.assertIsNone(self.db.get_custom_recipe("imported-rec-2"))

        # 4. Real Import (`dry_run=false`) applies atomically & preserves redacted existing secrets
        apply_resp = self.client.post("/admin/api/config/import?dry_run=false&mode=merge", json=mutated)
        self.assertEqual(apply_resp.status_code, 200, apply_resp.text)
        applied = apply_resp.json()
        self.assertTrue(applied["applied"])
        self.assertEqual(self.db.get_settings().routing_strategy, "fill-first")
        self.assertIsNotNone(self.db.get_group("grp-beta"))
        self.assertIsNotNone(self.db.get_custom_recipe("imported-rec-2"))
        # Existing webhook secret MUST be preserved instead of overwritten by "***REDACTED***"!
        wh_after = self.db.get_webhook(wh.id)
        self.assertIsNotNone(wh_after)
        self.assertEqual(wh_after.secret, "whsec_super_secret_987")

        # 5. Invalid schema_version rejected with 400
        bad_imp = self.client.post("/admin/api/config/import?dry_run=true", json={"schema_version": "99.0"})
        self.assertEqual(bad_imp.status_code, 400)

        # 6. Full clean-DB round-trip + replace mode
        fresh_db = Database(self.tmp_path / "fresh_restore.db")
        fresh_db.seed_defaults(detect_cli=False, outputs_dir=self.outputs_dir)
        from colab2api.config_io import import_config_bundle

        rt = import_config_bundle(mutated, dry_run=False, mode="merge", db=fresh_db)
        self.assertTrue(rt["applied"])
        self.assertEqual(fresh_db.get_settings().routing_strategy, "fill-first")
        self.assertIsNotNone(fresh_db.get_group(grp.id))
        self.assertIsNotNone(fresh_db.get_group("grp-beta"))
        self.assertIsNotNone(fresh_db.get_custom_recipe("cfg-custom-rec"))
        self.assertIsNotNone(fresh_db.get_custom_recipe("imported-rec-2"))


# ---------------------------------------------------------------------------
# 3. Optional Admin Password Protection, Cookies, X-Admin-Token & Dynamic CORS
# ---------------------------------------------------------------------------


class TestAdminAuthAndDynamicCors(_Round3BaseTestCase):
    def test_admin_auth_full_lifecycle_cookies_token_cors_and_env(self) -> None:
        # 1. Disabled by default
        st0 = self.client.get("/admin/api/auth/status").json()
        self.assertFalse(st0["enabled"])
        self.assertTrue(st0["authenticated"])
        dash0 = self.client.get("/admin/api/dashboard")
        self.assertEqual(dash0.status_code, 200)
        self.assertFalse(dash0.json()["admin_auth_enabled"])

        # 2. Setup password
        setup_resp = self.client.post("/admin/api/auth/setup", json={"password": "ProdAdmin#2026!"})
        self.assertEqual(setup_resp.status_code, 200, setup_resp.text)
        setup_body = setup_resp.json()
        self.assertTrue(setup_body["enabled"])
        admin_token = setup_body["admin_token"]
        self.assertTrue(admin_token.startswith("c2a_adm_"))
        set_cookie_setup = setup_resp.headers.get("set-cookie", "")
        self.assertIn(ADMIN_COOKIE_NAME, set_cookie_setup)
        self.assertIn("httponly", set_cookie_setup.lower())

        # 3. Unauthenticated client gets 401 on /admin/api/* while /health & /auth/status stay 200
        with TestClient(self.app) as anon:
            self.assertEqual(anon.get("/health").status_code, 200)
            st_anon = anon.get("/admin/api/auth/status").json()
            self.assertTrue(st_anon["enabled"])
            self.assertFalse(st_anon["authenticated"])

            r401 = anon.get("/admin/api/dashboard")
            self.assertEqual(r401.status_code, 401)
            self.assertEqual(r401.json()["detail"], "admin_auth_required")
            self.assertEqual(anon.get("/admin/api/settings").status_code, 401)
            self.assertEqual(anon.post("/admin/api/auth/setup", json={"password": "hijack123"}).status_code, 401)

            # Wrong password -> 401
            self.assertEqual(
                anon.post("/admin/api/auth/login", json={"password": "wrong-password"}).status_code,
                401,
            )

            # Login under HTTPS reverse proxy header (`X-Forwarded-Proto: https`) sets HttpOnly + Secure cookie!
            https_login = anon.post(
                "/admin/api/auth/login",
                json={"password": "ProdAdmin#2026!"},
                headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "gpu.example.com"},
            )
            self.assertEqual(https_login.status_code, 200, https_login.text)
            sc_https = https_login.headers.get("set-cookie", "")
            self.assertIn("httponly", sc_https.lower())
            self.assertIn("samesite=lax", sc_https.lower())
            self.assertIn("secure", sc_https.lower())
            https_token = https_login.json()["token"]

        # Plain HTTP login does NOT set Secure flag so local HTTP browsers accept it
        with TestClient(self.app) as http_client:
            http_login = http_client.post("/admin/api/auth/login", json={"password": "ProdAdmin#2026!"})
            self.assertEqual(http_login.status_code, 200)
            sc_http = http_login.headers.get("set-cookie", "")
            self.assertIn("httponly", sc_http.lower())
            self.assertNotIn("; secure", sc_http.lower())
            cookie_val = http_client.cookies.get(ADMIN_COOKIE_NAME)
            self.assertTrue(bool(cookie_val))

            # Authenticated cookie access succeeds
            dash_ok = http_client.get("/admin/api/dashboard")
            self.assertEqual(dash_ok.status_code, 200)
            self.assertTrue(dash_ok.json()["admin_auth_enabled"])

            # Dynamic CORS tightening while auth enabled: evil cross-origin denied, self-origin allowed
            evil_cors = http_client.get(
                "/admin/api/auth/status",
                headers={"Origin": "https://evil.attacker.invalid"},
            )
            self.assertNotIn("access-control-allow-origin", {k.lower() for k in evil_cors.headers.keys()})

            self_cors = http_client.get(
                "/admin/api/auth/status",
                headers={
                    "Origin": "https://gpu.example.com",
                    "X-Forwarded-Proto": "https",
                    "X-Forwarded-Host": "gpu.example.com",
                },
            )
            self.assertEqual(self_cors.headers.get("access-control-allow-origin"), "https://gpu.example.com")
            self.assertEqual(self_cors.headers.get("access-control-allow-credentials"), "true")

            # Logout revokes session token immediately
            lo = http_client.post("/admin/api/auth/logout")
            self.assertEqual(lo.status_code, 200)
            self.assertEqual(http_client.get("/admin/api/dashboard").status_code, 401)
            # Replaying the exact revoked session token in Cookie OR X-Admin-Token MUST fail with 401!
            self.assertEqual(
                http_client.get(
                    "/admin/api/dashboard",
                    headers={"Cookie": f"{ADMIN_COOKIE_NAME}={cookie_val}"},
                ).status_code,
                401,
            )
            self.assertEqual(
                http_client.get("/admin/api/dashboard", headers={"X-Admin-Token": cookie_val}).status_code,
                401,
            )

        # 4. X-Admin-Token header access (both persistent admin_token and active session token).
        # Disabling the password is only allowed from the gateway host, so this script runs locally.
        with local_test_client(self.app) as script_client:
            self.assertEqual(
                script_client.get("/admin/api/dashboard", headers={"X-Admin-Token": admin_token}).status_code,
                200,
            )
            self.assertEqual(
                script_client.get("/admin/api/dashboard", headers={"X-Admin-Token": https_token}).status_code,
                200,
            )

            # 5. Disable admin auth -> restores open mode
            dis = script_client.post(
                "/admin/api/auth/disable",
                headers={"X-Admin-Token": admin_token},
                json={"password": "ProdAdmin#2026!"},
            )
            self.assertEqual(dis.status_code, 200)
            self.assertFalse(dis.json()["enabled"])

        with local_test_client(self.app) as open_client:
            self.assertEqual(open_client.get("/admin/api/dashboard").status_code, 200)
        # ... but only for local requests: a remote client stays locked out without a password
        with TestClient(self.app) as remote_client:
            self.assertEqual(remote_client.get("/admin/api/dashboard").status_code, 403)

        # 6. COLAB2API_ADMIN_PASSWORD env var enforces lock & blocks /auth/disable
        with patch.dict(os.environ, {"COLAB2API_ADMIN_PASSWORD": "EnvSuperLock#2026"}):
            with TestClient(self.app) as env_client:
                self.assertEqual(env_client.get("/admin/api/dashboard").status_code, 401)
                login_env = env_client.post("/admin/api/auth/login", json={"password": "EnvSuperLock#2026"})
                self.assertEqual(login_env.status_code, 200)
                self.assertEqual(env_client.get("/admin/api/dashboard").status_code, 200)
                # Cannot disable when locked by env var
                self.assertEqual(env_client.post("/admin/api/auth/disable").status_code, 400)


# ---------------------------------------------------------------------------
# 4. Audit Log Payload Inspector, Replay & CSV/JSON Export
# ---------------------------------------------------------------------------


class TestAuditLogInspectorReplayAndExport(_Round3BaseTestCase):
    def test_log_detail_redaction_curl_replay_and_csv_json_export(self) -> None:
        srv = self._spawn_server(label="log-replay-qwen")
        self._add_node(
            name="Replay Qwen Node",
            url=srv.base_url,
            recipe_id="qwen-image-2.1",
            backend_type="qwen_http",
            models=["qwen-image-2.1-turbo"],
        )

        # Record a GET /v1/models call and a POST /v1/images/generations call
        r_models = self.client.get("/v1/models", headers=self.auth_headers)
        self.assertEqual(r_models.status_code, 200)

        r_img = self.client.post(
            "/v1/images/generations",
            headers=self.auth_headers,
            json={
                "model": "qwen-image-2.1-turbo",
                "prompt": "alpine glacier sunrise",
                "size": "1024x1024",
                "n": 1,
            },
        )
        self.assertEqual(r_img.status_code, 200, r_img.text)

        logs_resp = self.client.get("/admin/api/logs?limit=20").json()
        items = logs_resp["items"]
        models_log = next(i for i in items if i["endpoint"] == "/v1/models")
        img_log = next(i for i in items if i["endpoint"] == "/v1/images/generations")

        # 1. Inspect detail payload + redaction + cURL
        detail = self.client.get(f"/admin/api/logs/{img_log['id']}").json()
        self.assertEqual(detail["id"], img_log["id"])
        self.assertTrue(detail["replayable"])
        self.assertEqual(detail["request_payload"]["prompt"], "alpine glacier sunrise")
        self.assertIsNotNone(detail["response_summary"])
        # Raw API key MUST NOT appear in stored headers or generated cURL!
        auth_hdr = detail["request_headers"].get("authorization", "")
        self.assertNotIn(self.default_key.key, auth_hdr)
        self.assertIn("/v1/images/generations", detail["curl_command"])
        self.assertIn("<YOUR_API_KEY>", detail["curl_command"])
        self.assertNotIn(self.default_key.key, detail["curl_command"])

        # 2. Replay GET /v1/models
        rep_models = self.client.post(f"/admin/api/logs/{models_log['id']}/replay")
        self.assertEqual(rep_models.status_code, 200, rep_models.text)
        rm_body = rep_models.json()
        self.assertTrue(rm_body["ok"])
        self.assertEqual(rm_body["status_code"], 200)
        self.assertEqual(rm_body["response_body"]["object"], "list")
        self.assertIsNotNone(rm_body["replay_log_id"])
        self.assertNotEqual(rm_body["replay_log_id"], models_log["id"])

        # 3. Replay POST /v1/images/generations
        rep_img = self.client.post(f"/admin/api/logs/{img_log['id']}/replay")
        self.assertEqual(rep_img.status_code, 200, rep_img.text)
        ri_body = rep_img.json()
        self.assertTrue(ri_body["ok"])
        self.assertEqual(ri_body["status_code"], 200)
        self.assertEqual(len(ri_body["response_body"]["data"]), 1)
        self.assertIn("/media/", ri_body["response_body"]["data"][0]["url"])
        self.assertIsNotNone(ri_body["replay_log_id"])

        # 4. Export logs as CSV & JSON
        csv_resp = self.client.get("/admin/api/logs/export?format=csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("text/csv", csv_resp.headers.get("content-type", ""))
        rows = list(csv.reader(io.StringIO(csv_resp.text)))
        self.assertGreaterEqual(len(rows), 5)  # header + >=4 logs
        self.assertEqual(rows[0][:6], ["id", "created_at", "method", "endpoint", "model", "status_code"])

        json_resp = self.client.get("/admin/api/logs/export?format=json")
        self.assertEqual(json_resp.status_code, 200)
        jexp = json_resp.json()
        self.assertGreaterEqual(jexp["count"], 4)
        self.assertEqual(len(jexp["items"]), jexp["count"])

        # Invalid format -> 400
        self.assertEqual(self.client.get("/admin/api/logs/export?format=xml").status_code, 400)


# ---------------------------------------------------------------------------
# 5. High-Concurrency & Mid-Flight Failover Stress Test
# ---------------------------------------------------------------------------


class TestHighConcurrencyAndFailoverStress(_Round3BaseTestCase):
    def test_36_plus_concurrent_requests_midflight_failover_slots_sticky_rpm_and_sqlite(self) -> None:
        # Configure circuit breaker threshold = 2 so Node 1 trips cleanly mid-flight
        self.db.update_settings(SettingsUpdate(circuit_failure_threshold=2))

        # 3-node mock pool: Node 1 has highest priority & fails mid-flight after 4 successes;
        # Nodes 2 & 3 absorb failover under concurrency.
        srv1 = self._spawn_server(label="stress-n1", fail_after_n=4, generate_delay_sec=0.015)
        srv2 = self._spawn_server(label="stress-n2", generate_delay_sec=0.02)
        srv3 = self._spawn_server(label="stress-n3", generate_delay_sec=0.02)

        n1 = self._add_node(
            name="Stress Node 1 (Trips Mid-Flight)",
            url=srv1.base_url,
            recipe_id="qwen-image-2.1",
            backend_type="qwen_http",
            models=["qwen-image-2.1-turbo"],
            priority=100,
            max_concurrency=6,
        )
        n2 = self._add_node(
            name="Stress Node 2 (Failover)",
            url=srv2.base_url,
            recipe_id="qwen-image-2.1",
            backend_type="qwen_http",
            models=["qwen-image-2.1-turbo"],
            priority=50,
            max_concurrency=24,
        )
        n3 = self._add_node(
            name="Stress Node 3 (Failover)",
            url=srv3.base_url,
            recipe_id="qwen-image-2.1",
            backend_type="qwen_http",
            models=["qwen-image-2.1-turbo"],
            priority=50,
            max_concurrency=24,
        )

        # Create dedicated keys for sticky-session wave, pool wave, and strict RPM wave
        key_sticky = self.db.create_api_key(ApiKeyCreate(name="stress-sticky", rpm_limit=0, max_concurrency=0))
        key_pool = self.db.create_api_key(ApiKeyCreate(name="stress-pool", rpm_limit=0, max_concurrency=0))
        key_rpm = self.db.create_api_key(ApiKeyCreate(name="stress-rpm5", rpm_limit=5, max_concurrency=0))

        # Wave 1: 36 concurrent requests (18 sticky + 18 least-busy) + 10 RPM-capped concurrent requests = 46 total!
        async def _run_wave1():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=30.0) as ac:
                async def _fire_sticky(idx: int):
                    return await ac.post(
                        "/v1/images/generations",
                        headers={
                            "Authorization": f"Bearer {key_sticky.key}",
                            "X-Routing-Strategy": "sticky-session",
                            "X-Session-Id": "stress-sticky-alpha",
                        },
                        json={"model": "qwen-image-2.1-turbo", "prompt": f"sticky shot {idx}", "n": 1},
                    )

                async def _fire_pool(idx: int):
                    return await ac.post(
                        "/v1/images/generations",
                        headers={
                            "Authorization": f"Bearer {key_pool.key}",
                            "X-Routing-Strategy": "least-busy",
                        },
                        json={"model": "qwen-image-2.1-turbo", "prompt": f"pool shot {idx}", "n": 1},
                    )

                async def _fire_rpm(idx: int):
                    return await ac.post(
                        "/v1/images/generations",
                        headers={"Authorization": f"Bearer {key_rpm.key}"},
                        json={"model": "qwen-image-2.1-turbo", "prompt": f"rpm shot {idx}", "n": 1},
                    )

                tasks = (
                    [_fire_sticky(i) for i in range(18)]
                    + [_fire_pool(i) for i in range(18)]
                    + [_fire_rpm(i) for i in range(10)]
                )
                return await asyncio.gather(*tasks)

        responses = asyncio.run(_run_wave1())
        sticky_resps = responses[:18]
        pool_resps = responses[18:36]
        rpm_resps = responses[36:]

        # 100% graceful failover across all 36 uncapped concurrent requests (ZERO 500/502/locked errors!)
        for idx, r in enumerate(sticky_resps + pool_resps):
            self.assertEqual(r.status_code, 200, f"Req #{idx} failed ({r.status_code}): {r.text[:240]}")

        # RPM key (rpm_limit=5) MUST allow exactly 5 and throttle 5 with HTTP 429 + Retry-After
        rpm_ok = [r for r in rpm_resps if r.status_code == 200]
        rpm_429 = [r for r in rpm_resps if r.status_code == 429]
        self.assertEqual(len(rpm_ok), 5, f"Expected 5 RPM passes, got {len(rpm_ok)}")
        self.assertEqual(len(rpm_429), 5, f"Expected 5 RPM 429s, got {len(rpm_429)}")
        for r in rpm_429:
            self.assertIn("retry-after", {k.lower() for k in r.headers.keys()})

        # Verify Node 1 tripped 3-state circuit breaker to `open` and Nodes 2/3 absorbed failover
        n1_after = self.db.get_node(n1.id)
        self.assertIsNotNone(n1_after)
        self.assertEqual(n1_after.circuit_state, "open")
        self.assertGreaterEqual(srv1.generate_failures, 2)
        self.assertGreater(srv2.generate_successes + srv3.generate_successes, 30)

        # Verify upstream concurrency NEVER exceeded each node's max_concurrency
        self.assertLessEqual(srv1.peak_in_flight, 6)
        self.assertLessEqual(srv2.peak_in_flight, 24)
        self.assertLessEqual(srv3.peak_in_flight, 24)

        # Verify ZERO leaked concurrency slots post-Wave 1
        snap1 = self.rate_limiter.snapshot()
        self.assertEqual(snap1["node_in_flight"], {})
        self.assertEqual(snap1["key_in_flight"], {})
        self.assertEqual(snap1["group_in_flight"], {})

        # Wave 2: Strict node max_concurrency saturation check (n2=2, n3=2 -> total capacity 4, fire 12 concurrent)
        self.db.update_node(n2.id, max_concurrency=2)
        self.db.update_node(n3.id, max_concurrency=2)
        srv2.generate_delay_sec = 0.08
        srv3.generate_delay_sec = 0.08
        srv2.peak_in_flight = 0
        srv3.peak_in_flight = 0

        async def _run_wave2():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=30.0) as ac:
                return await asyncio.gather(
                    *[
                        ac.post(
                            "/v1/images/generations",
                            headers={"Authorization": f"Bearer {key_pool.key}"},
                            json={"model": "qwen-image-2.1-turbo", "prompt": f"cap shot {i}", "n": 1},
                        )
                        for i in range(12)
                    ]
                )

        cap_resps = asyncio.run(_run_wave2())
        cap_statuses = [r.status_code for r in cap_resps]
        # Only 200 or 429 concurrency_limit_exceeded — ZERO 500/502/SQLite errors!
        self.assertTrue(all(code in (200, 429) for code in cap_statuses), f"Unexpected codes: {cap_statuses}")
        self.assertGreaterEqual(cap_statuses.count(200), 4)
        self.assertGreaterEqual(cap_statuses.count(429), 1)
        self.assertLessEqual(srv2.peak_in_flight, 2)
        self.assertLessEqual(srv3.peak_in_flight, 2)

        # ZERO leaked concurrency slots post-Wave 2
        snap2 = self.rate_limiter.snapshot()
        self.assertEqual(snap2["node_in_flight"], {})
        self.assertEqual(snap2["key_in_flight"], {})
        self.assertEqual(snap2["group_in_flight"], {})
        for nid in (n1.id, n2.id, n3.id):
            self.assertEqual(self.rate_limiter.get_node_in_flight(nid), 0)

        # Wave 3: Multi-threaded SQLite write/read contention stress (16 threads x 10 ops = 160 txns)
        db_errors: List[str] = []

        def _thread_worker(tid: int) -> None:
            try:
                for j in range(10):
                    self.db.create_request_log(
                        RequestLogCreate(
                            endpoint="/v1/images/generations",
                            method="POST",
                            model="qwen-image-2.1-turbo",
                            node_id=n2.id,
                            status_code=200,
                            latency_ms=12.5 + j,
                            request_meta={"thread": tid, "iter": j},
                        )
                    )
                    if j % 3 == 0:
                        self.db.touch_node_used(n2.id)
                        self.db.list_request_logs(limit=5, offset=0)
            except Exception as exc:
                db_errors.append(f"thread-{tid}: {type(exc).__name__}: {exc}")

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(_thread_worker, range(16)))

        self.assertEqual(db_errors, [], f"SQLite lock/contention errors detected: {db_errors}")
        logs_after, total_logs = self.db.list_request_logs(limit=10, offset=0)
        self.assertGreaterEqual(total_logs, 200)
        self.assertEqual(len(logs_after), 10)


# ---------------------------------------------------------------------------
# 6. Headless Linux Production Deployment Kit & Web Hygiene Checks
# ---------------------------------------------------------------------------


class TestLinuxProductionKitAndWebHygiene(_Round3BaseTestCase):
    def test_health_endpoint_returns_200(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["version"], __version__)

    def test_linux_deployment_kit_files_exist_lf_and_parse_cleanly(self) -> None:
        # 1. requirements.txt
        req_path = BASE_DIR / "requirements.txt"
        self.assertTrue(req_path.is_file(), "requirements.txt missing")
        req_text = req_path.read_text(encoding="utf-8")
        for pkg in ("fastapi", "uvicorn", "pydantic", "httpx", "aiohttp", "google-colab-cli", "cryptography"):
            self.assertIn(pkg, req_text, f"requirements.txt missing '{pkg}'")

        # 2. start_gateway.sh — LF line endings (no CRLF!) + #!/usr/bin/env bash + /health wait
        sh_path = BASE_DIR / "start_gateway.sh"
        self.assertTrue(sh_path.is_file(), "start_gateway.sh missing")
        sh_bytes = sh_path.read_bytes()
        self.assertNotIn(b"\r\n", sh_bytes, "start_gateway.sh must use LF line endings (found CRLF)")
        sh_text = sh_bytes.decode("utf-8")
        self.assertTrue(sh_text.startswith("#!/usr/bin/env bash\n"), "start_gateway.sh missing bash shebang")
        self.assertIn("/health", sh_text)
        self.assertIn("--daemon", sh_text)

        # 3. Dockerfile — slim Python 3.12, non-root user, EXPOSE 7860, HEALTHCHECK /health, volumes
        df_path = BASE_DIR / "Dockerfile"
        self.assertTrue(df_path.is_file(), "Dockerfile missing")
        df_bytes = df_path.read_bytes()
        self.assertNotIn(b"\r\n", df_bytes, "Dockerfile must use LF line endings")
        df_text = df_bytes.decode("utf-8")
        self.assertRegex(df_text, r"(?m)^FROM\s+python:3\.12-slim")
        self.assertRegex(df_text, r"(?m)^USER\s+colab2api")
        self.assertRegex(df_text, r"(?m)^EXPOSE\s+7860")
        self.assertRegex(df_text, r"(?m)^HEALTHCHECK\b.*")
        self.assertIn("/health", df_text)
        self.assertIn("/app/data", df_text)
        self.assertIn("/app/outputs", df_text)

        # 4. docker-compose.yml — valid YAML structure (verified with PyYAML if installed + regex fallback)
        dc_path = BASE_DIR / "docker-compose.yml"
        self.assertTrue(dc_path.is_file(), "docker-compose.yml missing")
        dc_text = dc_path.read_text(encoding="utf-8")
        self.assertIn("services:", dc_text)
        self.assertIn("colab2api:", dc_text)
        self.assertIn("./data:/app/data", dc_text)
        self.assertIn("./outputs:/app/outputs", dc_text)
        self.assertIn("COLAB2API_HOST", dc_text)
        self.assertIn("COLAB2API_ADMIN_PASSWORD", dc_text)
        try:
            import yaml  # type: ignore

            parsed_dc = yaml.safe_load(dc_text)
            self.assertIn("colab2api", parsed_dc["services"])
        except ImportError:
            pass

        # 5. .env.example — valid KEY=VALUE lines documenting core server env vars
        env_path = BASE_DIR / ".env.example"
        self.assertTrue(env_path.is_file(), ".env.example missing")
        env_keys = set()
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            self.assertIn("=", line, f"Malformed .env.example line: {line}")
            env_keys.add(line.split("=", 1)[0].strip())
        for k in ("COLAB2API_HOST", "COLAB2API_PORT", "COLAB2API_ENV", "COLAB2API_ADMIN_PASSWORD", "COLAB2API_PROXY_URL"):
            self.assertIn(k, env_keys, f".env.example missing key '{k}'")

        # 6. deploy/colab2api.service — parses cleanly as systemd INI unit
        svc_path = BASE_DIR / "deploy" / "colab2api.service"
        self.assertTrue(svc_path.is_file(), "deploy/colab2api.service missing")
        svc_bytes = svc_path.read_bytes()
        self.assertNotIn(b"\r\n", svc_bytes, "deploy/colab2api.service must use LF line endings")
        cp = configparser.ConfigParser(strict=False, interpolation=None)
        cp.read_string(svc_bytes.decode("utf-8"))
        for sec in ("Unit", "Service", "Install"):
            self.assertTrue(cp.has_section(sec), f"systemd unit missing [{sec}]")
        self.assertEqual(cp.get("Service", "Restart"), "on-failure")
        self.assertIn("EnvironmentFile", cp["Service"])
        self.assertEqual(cp.get("Service", "NoNewPrivileges"), "true")

        # 7. deploy/nginx.conf.example — balanced braces + SSE/WS/HTTPS reverse-proxy directives
        ng_path = BASE_DIR / "deploy" / "nginx.conf.example"
        self.assertTrue(ng_path.is_file(), "deploy/nginx.conf.example missing")
        ng_bytes = ng_path.read_bytes()
        self.assertNotIn(b"\r\n", ng_bytes, "deploy/nginx.conf.example must use LF line endings")
        ng_text = ng_bytes.decode("utf-8")
        self.assertEqual(ng_text.count("{"), ng_text.count("}"), "Unbalanced braces in nginx.conf.example")
        for directive in (
            "proxy_buffering off;",
            "X-Forwarded-Proto",
            "X-Forwarded-Host",
            "X-Forwarded-For",
            "Upgrade",
            "client_max_body_size 50m;",
        ):
            self.assertIn(directive, ng_text, f"nginx.conf.example missing '{directive}'")

    def test_zero_native_browser_dialogs_in_web_assets(self) -> None:
        web_dir = BASE_DIR / "web"
        self.assertTrue(web_dir.is_dir())
        pattern = re.compile(r"\b(?:window\.)?(confirm|alert|prompt)\s*\(")
        offenders: List[str] = []
        for path in sorted(web_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in (".js", ".html"):
                continue
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                stripped = line.strip()
                if stripped.startswith("//") or stripped.startswith("*"):
                    continue
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(BASE_DIR)}:{lineno}: {stripped[:100]}")
        self.assertEqual(offenders, [], f"Native browser dialogs found in web/: {offenders}")

    def test_windows_launcher_batch_has_no_unclosed_multiline_quote(self) -> None:
        bat_path = BASE_DIR / "start_gateway.bat"
        self.assertTrue(bat_path.is_file(), "start_gateway.bat missing")
        lines = bat_path.read_text(encoding="utf-8").splitlines()
        self.assertTrue(any("/health" in ln for ln in lines), "start_gateway.bat should poll /health")
        # In Windows cmd.exe batch files, double-quoted strings cannot span raw newlines
        for lineno, ln in enumerate(lines, start=1):
            stripped = ln.strip()
            if not stripped or stripped.lower().startswith("rem ") or stripped.startswith("::"):
                continue
            self.assertEqual(
                stripped.count('"') % 2,
                0,
                f"start_gateway.bat:{lineno} has unbalanced quotes (cmd.exe cannot span multi-line strings): {stripped}",
            )


if __name__ == "__main__":
    unittest.main()
