"""Stage 0 Comprehensive Automated Verification Suite for Model Hub & VRAM Guardrail.

Covers:
1. VRAM Estimator (`colab2api/vram_estimator.py`):
   - Parameter parsing (`7B`, `14B`, `70B`, `1.5B`, `8x7B`, `Qwen3-30B-A3B`, `500M`).
   - Text LLM matrix across `7B`/`14B`/`70B` x `bf16`/`fp8`/`int4`/`q4_k_m` x `max_model_len`.
   - Image Diffusers matrix (FLUX, SDXL, Qwen-Image) full vs model/sequential CPU offload.
   - Video Diffusers matrix (Wan2.1, CogVideoX, LTX-Video) across resolution & frame counts.
   - `validate_vram_guardrail()` across `safe`, `tight`, `offload_only`, `blocked`,
     plus `allow_vram_overflow=True` expert override and CPU tier handling.
2. 4-Site Model Hub (`colab2api/model_hub.py`):
   - URL & bare-ID parser (`parse_model_reference`) for HF, ModelScope, Civitai, Ollama.
   - Modality & runtime classifier (`classify_model`).
   - Mocked HTTP search & inspect for all 4 sites (exact weight byte extraction,
     no `.bin`/`.safetensors` double-counting, Civitai NSFW-safe preview filtering,
     Ollama OCI manifest layer summation).
   - Graceful degradation when 1+ sites fail/timeout during aggregated search.
3. Ephemeral Hub Runtimes (`colab2api/hub_runtimes.py` & `colab2api/recipes.py`):
   - 100% pure-ASCII (`encode("ascii")`) and valid `ast.parse()` across all 4 runtimes
     (`hub-llm-vllm`, `hub-llm-ollama`, `hub-image-diffusers`, `hub-video-diffusers`)
     for install/download/start/refresh scripts across diverse configs & GPU tiers.
   - Hardening invariants (HF_XET, atomic cloudflared, bracket-safe pkill, 0o600 tokens,
     non-destructive tunnel refresh, Colab torch preservation) & recipe isolation.
4. Admin Hub API & Mocked E2E (`routes_admin`, `colab_manager`, `comfy_client`, `router`):
   - `/admin/api/hub/search`, `/admin/api/hub/inspect`, `/admin/api/hub/estimate`.
   - `/admin/api/hub/deploy` HTTP 400 hard block (`code="vram_exceeded"`) on 70B BF16 @ T4
     with 0 nodes created; HTTP 200 with `allow_vram_overflow=True` or valid GPU;
     ephemeral node creation NEVER polluting `custom_recipes`.
   - Direct `POST /admin/api/nodes` guardrail enforcement for Hub runtimes.
   - Mocked `video_http` E2E: `/health` probe with Bearer auth, `/v1/models` & `/v1beta/models`
     advertising, `/v1/videos/generations` resolution+frame clamping against `vram_limits`,
     live progress polling, MP4 download, `/media/*` serving, and remote `/cancel/{job_id}`.
   - Mocked `qwen_http` (`hub-image-diffusers`) resolution clamping against `vram_limits`.

STRICT COST RULE: NEVER allocates real Google Colab GPU VMs.
"""

from __future__ import annotations

import ast
import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import httpx
from aiohttp import web
from fastapi.testclient import TestClient

from colab2api.colab_manager import ColabManager, set_colab_manager
from colab2api.comfy_client import fetch_node_health
from colab2api.db import Database, set_db
from colab2api.hub_runtimes import (
    HUB_RUNTIME_IDS,
    HUB_RUNTIME_SPECS,
    HUB_TOKEN_FILES,
    HUB_URL_FILES,
    get_hub_hot_restart_script,
    get_hub_refresh_tunnel_script,
    get_hub_runtime_scripts,
)
from colab2api.model_hub import (
    HUB_SOURCES,
    ModelHubService,
    classify_model,
    parse_model_reference,
)
from colab2api.rate_limiter import RateLimiter, set_rate_limiter
from colab2api.recipes import (
    RECIPES,
    get_hot_restart_script,
    get_recipe,
    get_recipe_scripts,
    get_refresh_tunnel_script,
    list_recipes,
)
from colab2api.router import GatewayRouter, clamp_generation_params_for_node, set_router
from colab2api.schemas import ApiKeyCreate, NodeCreate, NodeUpdate
from colab2api.vram_estimator import (
    COLAB_USABLE_VRAM_GB,
    GPU_MATRIX_ORDER,
    apply_safer_vram_limits,
    estimate_model_vram,
    parse_param_billions,
    validate_vram_guardrail,
)
from colab2api.webhooks import WebhookDispatcher, set_webhook_dispatcher
from main import create_app
from tests._local_client import local_test_client
from tests.test_gateway import FAKE_MP4_BYTES, FAKE_PNG_B64


# ---------------------------------------------------------------------------
# Helpers: Local aiohttp mock worker for `video_http` and `qwen_http`
# ---------------------------------------------------------------------------


class MockHubWorkerServer:
    """Thread-hosted aiohttp mock server implementing `video_http`, `qwen_http`, and `openai_http`."""

    def __init__(
        self,
        *,
        auth_token: str = "hub-secret-tok",
        slow_video: bool = False,
        oom_count: int = 0,
        degraded_mode: bool = False,
        offload_mode: str = "model",
        active_limits: Optional[Dict[str, Any]] = None,
        vram_free_gb: float = 18.0,
        vram_bump_gb: float = 0.0,
    ) -> None:
        self.auth_token = auth_token
        self.slow_video = slow_video
        self.oom_count = oom_count
        self.last_oom_at = "2026-11-29T12:00:00Z" if oom_count > 0 else None
        self.degraded_mode = degraded_mode
        self.offload_mode = offload_mode
        self.active_limits = dict(active_limits or {})
        self.vram_free_gb = float(vram_free_gb)
        self.vram_bump_gb = float(vram_bump_gb)
        self.base_url = ""
        self.generate_requests: List[Dict[str, Any]] = []
        self.chat_requests: List[Dict[str, Any]] = []
        self.cancel_requests: List[str] = []
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._runner: Optional[web.AppRunner] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._lock = threading.Lock()

    def start(self) -> str:
        self._thread = threading.Thread(target=self._run_thread, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            raise RuntimeError("MockHubWorkerServer failed to start")
        return self.base_url

    def stop(self) -> None:
        if self._loop and self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
            try:
                fut.result(timeout=5.0)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._startup())
            self._ready.set()
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _startup(self) -> None:
        app = web.Application(client_max_size=16 * 1024 * 1024)
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/system_stats", self._handle_system_stats)
        app.router.add_get("/queue", self._handle_queue)
        app.router.add_post("/generate", self._handle_generate)
        app.router.add_get("/v1/models", self._handle_v1_models)
        app.router.add_post("/v1/chat/completions", self._handle_v1_chat)
        app.router.add_get("/jobs/{job_id}", self._handle_job_status)
        app.router.add_get("/result/{job_id}", self._handle_job_result)
        app.router.add_post("/cancel/{job_id}", self._handle_job_cancel)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{port}"
        self._runner = runner

    async def _shutdown(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        if self._loop is not None:
            self._loop.stop()

    def _authorized(self, request: web.Request) -> bool:
        if not self.auth_token:
            return True
        return request.headers.get("Authorization", "") == f"Bearer {self.auth_token}"

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "service": "hub-mock-worker",
                "queue_running": 0,
                "queue_pending": 0,
                "oom_count": self.oom_count,
                "last_oom_at": self.last_oom_at,
                "degraded_mode": self.degraded_mode,
                "offload_mode": self.offload_mode,
                "active_limits": self.active_limits,
            }
        )

    async def _handle_system_stats(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        return web.json_response(
            {
                "system": {"ram_total": 53 * (1024**3), "ram_free": 40 * (1024**3)},
                "devices": [
                    {
                        "name": "cuda:0 NVIDIA L4",
                        "type": "cuda",
                        "vram_total": 22 * (1024**3),
                        "vram_free": int(max(1.0, self.vram_free_gb) * (1024**3)),
                    }
                ],
                "queue_running": 0,
                "queue_pending": 0,
                "oom_count": self.oom_count,
                "last_oom_at": self.last_oom_at,
                "degraded_mode": self.degraded_mode,
                "offload_mode": self.offload_mode,
                "active_limits": self.active_limits,
            }
        )

    async def _handle_v1_models(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        return web.json_response({"object": "list", "data": [{"id": "qwen2.5:3b", "object": "model"}]})

    async def _handle_v1_chat(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        body = await request.json()
        with self._lock:
            self.chat_requests.append(body)
            if self.vram_bump_gb > 0:
                self.vram_free_gb = max(1.0, self.vram_free_gb - self.vram_bump_gb)
        return web.json_response(
            {
                "id": "chatcmpl-smoke",
                "object": "chat.completion",
                "model": body.get("model") or "qwen2.5:3b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            }
        )

    async def _handle_queue(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        return web.json_response({"queue_running": [], "queue_pending": []})

    async def _handle_generate(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        body = await request.json()
        with self._lock:
            self.generate_requests.append(body)
            if self.vram_bump_gb > 0:
                self.vram_free_gb = max(1.0, self.vram_free_gb - self.vram_bump_gb)

        # Differentiate video_http (has frames/num_frames/fps/duration) vs qwen_http image
        is_video = any(k in body for k in ("frames", "num_frames", "fps", "duration"))
        if not is_video:
            return web.json_response(
                {
                    "images": [
                        {
                            "b64_png": FAKE_PNG_B64,
                            "seed": int(body.get("seed", 101)),
                            "width": int(body.get("width", 1024)),
                            "height": int(body.get("height", 1024)),
                        }
                    ],
                    "model": body.get("model"),
                    "elapsed_sec": 0.05,
                }
            )

        job_id = f"vidmock-{len(self.generate_requests)}"
        with self._lock:
            self.jobs[job_id] = {
                "job_id": job_id,
                "polls": 0,
                "status": "queued",
                "cancelled": False,
                "width": int(body.get("width", 640)),
                "height": int(body.get("height", 480)),
                "frames": int(body.get("frames") or body.get("num_frames") or 33),
                "fps": int(body.get("fps") or 16),
                "steps": int(body.get("steps") or 20),
                "seed": int(body.get("seed") or 42),
            }
        return web.json_response(
            {
                "job_id": job_id,
                "status": "queued",
                "stage": "queued",
                "width": self.jobs[job_id]["width"],
                "height": self.jobs[job_id]["height"],
                "frames": self.jobs[job_id]["frames"],
                "fps": self.jobs[job_id]["fps"],
                "steps": self.jobs[job_id]["steps"],
                "seed": self.jobs[job_id]["seed"],
            }
        )

    async def _handle_job_status(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        job_id = request.match_info["job_id"]
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return web.json_response({"detail": "not found"}, status=404)
            job["polls"] += 1
            if job["cancelled"]:
                return web.json_response(
                    {
                        "job_id": job_id,
                        "status": "cancelled",
                        "stage": "cancelled",
                        "step": 2,
                        "total_steps": job["steps"],
                        "progress_pct": 10.0,
                        "width": job["width"],
                        "height": job["height"],
                        "frames": job["frames"],
                        "fps": job["fps"],
                        "seed": job["seed"],
                    }
                )
            if self.slow_video:
                return web.json_response(
                    {
                        "job_id": job_id,
                        "status": "running",
                        "stage": "denoising",
                        "step": min(job["steps"] - 1, job["polls"]),
                        "total_steps": job["steps"],
                        "progress_pct": 35.0,
                        "elapsed_sec": 1.2,
                        "eta_sec": 3.0,
                        "width": job["width"],
                        "height": job["height"],
                        "frames": job["frames"],
                        "fps": job["fps"],
                        "seed": job["seed"],
                    }
                )
            if job["polls"] == 1:
                return web.json_response(
                    {
                        "job_id": job_id,
                        "status": "running",
                        "stage": "denoising",
                        "step": 10,
                        "total_steps": job["steps"],
                        "progress_pct": 50.0,
                        "elapsed_sec": 0.4,
                        "eta_sec": 0.4,
                        "width": job["width"],
                        "height": job["height"],
                        "frames": job["frames"],
                        "fps": job["fps"],
                        "seed": job["seed"],
                    }
                )
            return web.json_response(
                {
                    "job_id": job_id,
                    "status": "completed",
                    "stage": "done",
                    "step": job["steps"],
                    "total_steps": job["steps"],
                    "progress_pct": 100.0,
                    "elapsed_sec": 0.8,
                    "eta_sec": 0.0,
                    "width": job["width"],
                    "height": job["height"],
                    "frames": job["frames"],
                    "fps": job["fps"],
                    "seed": job["seed"],
                    "filename": f"{job_id}.mp4",
                    "file_size_bytes": len(FAKE_MP4_BYTES),
                }
            )

    async def _handle_job_result(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        job_id = request.match_info["job_id"]
        if job_id not in self.jobs:
            return web.json_response({"detail": "not found"}, status=404)
        return web.Response(body=FAKE_MP4_BYTES, content_type="video/mp4")

    async def _handle_job_cancel(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "unauthorized"}, status=401)
        job_id = request.match_info["job_id"]
        with self._lock:
            self.cancel_requests.append(job_id)
            if job_id in self.jobs:
                self.jobs[job_id]["cancelled"] = True
        return web.json_response({"ok": True, "job_id": job_id, "status": "cancelled"})


# ---------------------------------------------------------------------------
# 1. VRAM Estimator & Guardrail Tests
# ---------------------------------------------------------------------------


class TestVramEstimator(unittest.TestCase):
    def test_parse_param_billions_variants(self) -> None:
        self.assertEqual(parse_param_billions("Qwen/Qwen2.5-7B-Instruct"), 7.0)
        self.assertEqual(parse_param_billions("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"), 14.0)
        self.assertEqual(parse_param_billions("meta-llama/Llama-3.3-70B-Instruct"), 70.0)
        self.assertEqual(parse_param_billions("Qwen/Qwen2.5-1.5B-Instruct"), 1.5)
        self.assertEqual(parse_param_billions("Qwen/Qwen3-30B-A3B"), 30.0)
        moe = parse_param_billions("mistralai/Mixtral-8x7B-Instruct-v0.1")
        self.assertIsNotNone(moe)
        assert moe is not None
        self.assertTrue(44.0 <= moe <= 50.0)
        self.assertEqual(parse_param_billions("Qwen/Qwen2.5-500M"), 0.5)
        self.assertIsNone(parse_param_billions(""))

    def test_text_matrix_scales_precision_and_context(self) -> None:
        # 7B / 14B / 70B x bf16 / fp8 / int4
        est_7b_bf16 = estimate_model_vram(
            modality="text",
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            precision="bf16",
            context_length=8192,
            selected_gpu="L4",
        )
        est_7b_fp8 = estimate_model_vram(
            modality="text",
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            precision="fp8",
            context_length=8192,
            selected_gpu="T4",
        )
        est_7b_int4 = estimate_model_vram(
            modality="text",
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            precision="int4",
            context_length=8192,
            selected_gpu="T4",
        )
        self.assertGreater(est_7b_bf16["weights_gb"], est_7b_fp8["weights_gb"])
        self.assertGreater(est_7b_fp8["weights_gb"], est_7b_int4["weights_gb"])
        self.assertEqual(est_7b_int4["selected_assessment"]["status"], "safe")
        self.assertEqual(est_7b_bf16["selected_assessment"]["status"], "safe")
        self.assertEqual(est_7b_bf16["safe_runtime_limits"]["runtime_family"], "vllm")
        self.assertIn("gpu_memory_utilization", est_7b_bf16["safe_runtime_limits"])
        self.assertIn("max_model_len", est_7b_bf16["safe_runtime_limits"])

        # Context length scaling (4k < 8k < 32k)
        est_14b_4k = estimate_model_vram(
            modality="text",
            repo_id="Qwen/Qwen2.5-14B-Instruct",
            precision="fp8",
            context_length=4096,
            selected_gpu="L4",
        )
        est_14b_32k = estimate_model_vram(
            modality="text",
            repo_id="Qwen/Qwen2.5-14B-Instruct",
            precision="fp8",
            context_length=32768,
            selected_gpu="L4",
        )
        self.assertGreater(est_14b_32k["kv_or_activation_gb"], est_14b_4k["kv_or_activation_gb"])
        self.assertGreater(est_14b_32k["total_full_gb"], est_14b_4k["total_full_gb"])

        # 70B BF16 must be blocked on T4, L4, A100, H100, G4; 70B INT4 fits A100/G4 but blocked on T4/L4
        est_70b_bf16 = estimate_model_vram(
            modality="text",
            repo_id="meta-llama/Llama-3.3-70B-Instruct",
            precision="bf16",
            selected_gpu="T4",
        )
        by_gpu = {r["gpu_id"]: r for r in est_70b_bf16["gpu_matrix"]}
        self.assertEqual(tuple(by_gpu.keys()), GPU_MATRIX_ORDER)
        self.assertEqual(by_gpu["T4"]["status"], "blocked")
        self.assertEqual(by_gpu["L4"]["status"], "blocked")
        self.assertEqual(by_gpu["A100"]["status"], "blocked")
        self.assertEqual(by_gpu["G4"]["status"], "blocked")
        self.assertIsNotNone(est_70b_bf16["recommended_quant"])

        est_70b_int4 = estimate_model_vram(
            modality="text",
            repo_id="meta-llama/Llama-3.3-70B-Instruct",
            precision="int4",
            selected_gpu="A100",
        )
        by_gpu_int4 = {r["gpu_id"]: r for r in est_70b_int4["gpu_matrix"]}
        self.assertEqual(by_gpu_int4["T4"]["status"], "blocked")
        self.assertEqual(by_gpu_int4["L4"]["status"], "blocked")
        self.assertEqual(by_gpu_int4["A100"]["status"], "safe")
        self.assertEqual(est_70b_int4["recommended_gpu"], "A100")

        # Ollama safe limits check
        est_ollama = estimate_model_vram(
            modality="text",
            source="ollama",
            runtime_id="hub-llm-ollama",
            repo_id="qwen2.5:3b",
            param_billions=3.1,
            weight_bytes=int(1.9 * 1024**3),
            selected_gpu="T4",
        )
        self.assertEqual(est_ollama["safe_runtime_limits"]["runtime_family"], "ollama")
        self.assertEqual(est_ollama["selected_assessment"]["status"], "safe")
        self.assertEqual(est_ollama["recommended_gpu"], "T4")

    def test_image_flux_sdxl_qwen_full_vs_offload(self) -> None:
        # FLUX.1 (~23.5GB BF16): blocked on L4 if offload=none, offload_only on L4 if offload=auto
        flux_no_offload = estimate_model_vram(
            modality="image",
            repo_id="black-forest-labs/FLUX.1-schnell",
            precision="bf16",
            offload_mode="none",
            selected_gpu="L4",
        )
        flux_auto = estimate_model_vram(
            modality="image",
            repo_id="black-forest-labs/FLUX.1-schnell",
            precision="bf16",
            offload_mode="auto",
            selected_gpu="L4",
        )
        self.assertEqual(flux_no_offload["selected_assessment"]["status"], "blocked")
        self.assertEqual(flux_auto["selected_assessment"]["status"], "offload_only")
        self.assertIn(flux_auto["offload_effective"], ("model", "sequential"))
        self.assertLess(flux_auto["total_offload_gb"], flux_auto["total_full_gb"])
        self.assertEqual(flux_auto["safe_runtime_limits"]["runtime_family"], "diffusers_image")
        self.assertTrue(flux_auto["safe_runtime_limits"]["vae_tiling"])

        # SDXL (~6.9GB): safe on T4 & L4
        sdxl = estimate_model_vram(
            modality="image",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            precision="fp16",
            selected_gpu="T4",
        )
        self.assertEqual(sdxl["selected_assessment"]["status"], "safe")

        # Qwen-Image (~24GB): safe on A100, offload_only on L4
        qimg = estimate_model_vram(
            modality="image",
            repo_id="Qwen/Qwen-Image",
            precision="bf16",
            offload_mode="auto",
            selected_gpu="A100",
        )
        by_gpu = {r["gpu_id"]: r for r in qimg["gpu_matrix"]}
        self.assertEqual(by_gpu["L4"]["status"], "offload_only")
        self.assertEqual(by_gpu["A100"]["status"], "safe")

    def test_video_wan_cogvideo_ltx_resolution_and_frames(self) -> None:
        wan_small = estimate_model_vram(
            modality="video",
            repo_id="Wan-AI/Wan2.1-T2V-14B-Diffusers",
            precision="bf16",
            max_resolution=480,
            max_frames=25,
            selected_gpu="A100",
        )
        wan_large = estimate_model_vram(
            modality="video",
            repo_id="Wan-AI/Wan2.1-T2V-14B-Diffusers",
            precision="bf16",
            max_resolution=1080,
            max_frames=97,
            selected_gpu="A100",
        )
        self.assertGreater(wan_large["kv_or_activation_gb"], wan_small["kv_or_activation_gb"])
        self.assertGreater(wan_large["total_full_gb"], wan_small["total_full_gb"])
        self.assertEqual(wan_small["safe_runtime_limits"]["runtime_family"], "diffusers_video")
        self.assertGreaterEqual(wan_small["safe_runtime_limits"]["max_frames"], 9)

        cog = estimate_model_vram(
            modality="video",
            repo_id="THUDM/CogVideoX-5b",
            precision="bf16",
            selected_gpu="L4",
        )
        ltx = estimate_model_vram(
            modality="video",
            repo_id="Lightricks/LTX-Video",
            precision="bf16",
            selected_gpu="L4",
        )
        self.assertEqual(ltx["selected_assessment"]["status"], "safe")
        self.assertIn(cog["selected_assessment"]["status"], ("tight", "offload_only", "safe"))

    def test_validate_vram_guardrail_all_statuses_and_override(self) -> None:
        # 1. safe
        est_safe = estimate_model_vram(
            modality="text", repo_id="Qwen/Qwen2.5-3B", precision="bf16", selected_gpu="L4"
        )
        ok, err, det = validate_vram_guardrail(est_safe, "L4")
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertEqual(det["status"], "safe")
        self.assertEqual(det["code"], "ok")

        # 2. tight (e.g., ~10B bf16 -> weights ~19.8GB? Let's target 85-95% of L4 22GB -> ~19.8GB total)
        est_tight = estimate_model_vram(
            modality="text",
            repo_id="custom/tight-8.5b",
            weight_bytes=int(16.2 * 1024**3),
            param_billions=8.5,
            precision="bf16",
            context_length=4096,
            selected_gpu="L4",
        )
        ok_t, err_t, det_t = validate_vram_guardrail(est_tight, "L4")
        self.assertTrue(ok_t)
        self.assertIsNone(err_t)
        self.assertEqual(det_t["status"], "tight")

        # 3. offload_only (FLUX on L4 with auto offload)
        est_off = estimate_model_vram(
            modality="image",
            repo_id="black-forest-labs/FLUX.1-dev",
            precision="bf16",
            offload_mode="auto",
            selected_gpu="L4",
        )
        ok_o, err_o, det_o = validate_vram_guardrail(est_off, "L4")
        self.assertTrue(ok_o)
        self.assertIsNone(err_o)
        self.assertEqual(det_o["status"], "offload_only")

        # 4. blocked (70B BF16 on T4) + expert override
        est_blk = estimate_model_vram(
            modality="text",
            repo_id="meta-llama/Llama-3.3-70B-Instruct",
            precision="bf16",
            selected_gpu="T4",
        )
        ok_b, err_b, det_b = validate_vram_guardrail(est_blk, "T4", allow_vram_overflow=False)
        self.assertFalse(ok_b)
        self.assertIsNotNone(err_b)
        assert err_b is not None
        self.assertIn("显存预检拦截", err_b)
        self.assertEqual(det_b["code"], "vram_exceeded")
        self.assertEqual(det_b["status"], "blocked")
        self.assertFalse(det_b["override_applied"])

        ok_ovr, err_ovr, det_ovr = validate_vram_guardrail(est_blk, "T4", allow_vram_overflow=True)
        self.assertTrue(ok_ovr)
        self.assertIsNone(err_ovr)
        self.assertTrue(det_ovr["override_applied"])
        self.assertIn("warning", det_ovr)

        # 5. CPU tier blocked for image model
        ok_cpu, err_cpu, det_cpu = validate_vram_guardrail(est_off, "CPU")
        self.assertFalse(ok_cpu)
        self.assertEqual(det_cpu["status"], "blocked")
        self.assertEqual(COLAB_USABLE_VRAM_GB["T4"], 15.0)
        self.assertEqual(COLAB_USABLE_VRAM_GB["L4"], 22.0)


# ---------------------------------------------------------------------------
# 2. 4-Site Model Hub Unit Tests (Mocked HTTP + URL Parser + Graceful Degrade)
# ---------------------------------------------------------------------------


class _FakeAsyncClient:
    """Minimal async httpx client stub using an injected handler function."""

    def __init__(self, handler) -> None:
        self._handler = handler

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def get(self, url: str, params: Optional[Dict[str, Any]] = None, **kwargs: Any) -> httpx.Response:
        return self._handler("GET", url, params=params, **kwargs)

    async def put(self, url: str, json: Any = None, **kwargs: Any) -> httpx.Response:
        return self._handler("PUT", url, json_body=json, **kwargs)


class TestModelHubClient(unittest.TestCase):
    def test_parse_model_reference_all_4_sites(self) -> None:
        # Hugging Face URL + GGUF blob URL + bare repo_id
        s, rid, ex = parse_model_reference("https://huggingface.co/Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual((s, rid), ("huggingface", "Qwen/Qwen2.5-7B-Instruct"))
        self.assertEqual(ex, {})

        s2, rid2, ex2 = parse_model_reference(
            "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/blob/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
        )
        self.assertEqual((s2, rid2), ("huggingface", "bartowski/Qwen2.5-7B-Instruct-GGUF"))
        self.assertEqual(ex2.get("filename"), "Qwen2.5-7B-Instruct-Q4_K_M.gguf")

        # ModelScope URL
        sm, ridm, _ = parse_model_reference("https://www.modelscope.cn/models/Qwen/Qwen3-8B/summary")
        self.assertEqual((sm, ridm), ("modelscope", "Qwen/Qwen3-8B"))

        # Civitai model URL + version query + direct download URL
        sc, ridc, exc = parse_model_reference("https://civitai.com/models/133005/juggernaut-xl?modelVersionId=456194")
        self.assertEqual((sc, ridc), ("civitai", "133005"))
        self.assertEqual(exc.get("version_id"), "456194")

        scd, ridcd, excd = parse_model_reference("https://civitai.com/api/download/models/456194")
        self.assertEqual(scd, "civitai")
        self.assertEqual(excd.get("version_id"), "456194")
        self.assertIn("456194", ridcd)

        # Ollama URL + bare model:tag
        so, rido, _ = parse_model_reference("https://ollama.com/library/qwen3:8b")
        self.assertEqual((so, rido), ("ollama", "qwen3:8b"))
        so2, rido2, _ = parse_model_reference("qwen2.5:3b")
        self.assertEqual((so2, rido2), ("ollama", "qwen2.5:3b"))

    def test_classify_model_modalities_and_runtimes(self) -> None:
        c_vllm = classify_model(source="huggingface", repo_id="Qwen/Qwen3-8B", pipeline_tag="text-generation")
        self.assertEqual((c_vllm["modality"], c_vllm["runtime_id"], c_vllm["backend_type"]), ("text", "hub-llm-vllm", "openai_http"))

        c_ollama = classify_model(source="ollama", repo_id="qwen2.5:3b")
        self.assertEqual((c_ollama["modality"], c_ollama["runtime_id"], c_ollama["default_port"]), ("text", "hub-llm-ollama", 8193))

        c_gguf = classify_model(source="huggingface", repo_id="bartowski/Llama-3.1-8B-GGUF", is_gguf=True)
        self.assertEqual((c_gguf["modality"], c_gguf["runtime_id"]), ("text", "hub-llm-ollama"))

        c_img = classify_model(source="civitai", repo_id="133005", name="Juggernaut XL", pipeline_tag="text-to-image")
        self.assertEqual((c_img["modality"], c_img["runtime_id"], c_img["backend_type"]), ("image", "hub-image-diffusers", "qwen_http"))

        c_vid = classify_model(source="huggingface", repo_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", pipeline_tag="text-to-video")
        self.assertEqual((c_vid["modality"], c_vid["runtime_id"], c_vid["backend_type"], c_vid["default_port"]), ("video", "hub-video-diffusers", "video_http", 8192))

        # Regression #77/#79: explicit pipeline_tag="text-to-image" and -Image suffix MUST beat minimax-h3 video keyword
        c_mm_img = classify_model(source="modelscope", repo_id="MiniMax/MiniMax-H3-Image", pipeline_tag="text-to-image")
        self.assertEqual((c_mm_img["modality"], c_mm_img["runtime_id"]), ("image", "hub-image-diffusers"))
        c_mm_vid = classify_model(source="huggingface", repo_id="Comfy-Org/MiniMax-H3")
        self.assertEqual((c_mm_vid["modality"], c_mm_vid["runtime_id"]), ("video", "hub-video-diffusers"))

    def test_mocked_4_site_search_inspect_and_graceful_degradation(self) -> None:
        def fake_handler(method: str, url: str, params=None, json_body=None, **kwargs) -> httpx.Response:
            req = httpx.Request(method, url)
            if "huggingface.co/api/models/black-forest-labs/FLUX.1-schnell" in url:
                # Regression #77/#79: Diffusers subfolders + root standalone checkpoints MUST NOT double-count!
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "id": "black-forest-labs/FLUX.1-schnell",
                        "pipeline_tag": "text-to-image",
                        "tags": ["diffusers", "text-to-image", "flux"],
                        "downloads": 2000000,
                        "likes": 9000,
                        "gated": False,
                        "siblings": [
                            {"rfilename": "model_index.json", "size": 512},
                            {"rfilename": "flux1-schnell.safetensors", "size": 22 * 1024**3},
                            {"rfilename": "ae.safetensors", "size": int(0.3 * 1024**3)},
                            {"rfilename": "transformer/diffusion_pytorch_model-00001-of-00002.safetensors", "size": 12 * 1024**3},
                            {"rfilename": "transformer/diffusion_pytorch_model-00002-of-00002.safetensors", "size": 10 * 1024**3},
                            {"rfilename": "text_encoder_2/model.safetensors", "size": 9 * 1024**3},
                            {"rfilename": "vae/diffusion_pytorch_model.safetensors", "size": int(0.2 * 1024**3)},
                        ],
                    },
                )
            if "huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct" in url:
                # Include BOTH .safetensors AND .bin to verify NO double-counting!
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "id": "Qwen/Qwen2.5-7B-Instruct",
                        "pipeline_tag": "text-generation",
                        "tags": ["text-generation", "safetensors", "qwen2"],
                        "downloads": 5000000,
                        "likes": 4200,
                        "gated": False,
                        "safetensors": {"total": 7_615_000_000},
                        "config": {"architectures": ["Qwen2ForCausalLM"]},
                        "siblings": [
                            {"rfilename": "model-00001-of-00002.safetensors", "size": 7 * 1024**3},
                            {"rfilename": "model-00002-of-00002.safetensors", "size": 8 * 1024**3},
                            {"rfilename": "pytorch_model.bin", "size": 15 * 1024**3},
                            {"rfilename": "config.json", "size": 1024},
                        ],
                    },
                )
            if "huggingface.co/api/models" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json=[
                        {
                            "id": "Qwen/Qwen2.5-7B-Instruct",
                            "pipeline_tag": "text-generation",
                            "tags": ["text-generation", "qwen2"],
                            "downloads": 5000000,
                            "likes": 4200,
                            "gated": False,
                            "safetensors": {"total": 7_615_000_000},
                        }
                    ],
                )
            if "modelscope.cn/api/v1/dolphin/models" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "Data": {
                            "Model": {
                                "Models": [
                                    {
                                        "Path": "Qwen",
                                        "Name": "Qwen3-8B",
                                        "ChineseName": "通义千问 Qwen3-8B",
                                        "Description": "ModelScope live test",
                                        "Downloads": 999999,
                                        "Stars": 1234,
                                        "Tasks": [{"Name": "text-generation"}],
                                    }
                                ]
                            }
                        }
                    },
                )
            if "modelscope.cn/api/v1/models/Qwen/Qwen3-8B/repo/files" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "Data": {
                            "Files": [
                                {"Path": "model.safetensors", "Type": "blob", "Size": 16 * 1024**3},
                            ]
                        }
                    },
                )
            if "modelscope.cn/api/v1/models/Qwen/Qwen3-8B" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "Data": {
                            "Name": "Qwen3-8B",
                            "ChineseName": "通义千问 Qwen3-8B",
                            "Description": "MS inspected",
                            "Downloads": 800000,
                            "Stars": 900,
                            "Tasks": [{"Name": "text-generation"}],
                            "Architectures": ["Qwen3ForCausalLM"],
                        }
                    },
                )
            if "civitai.com/api/v1/models/133005" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "id": 133005,
                        "name": "Juggernaut XL",
                        "type": "Checkpoint",
                        "nsfw": False,
                        "tags": ["sdxl", "photorealistic"],
                        "stats": {"downloadCount": 1200000, "thumbsUpCount": 45000},
                        "creator": {"username": "KandooAI"},
                        "modelVersions": [
                            {
                                "id": 456194,
                                "baseModel": "SDXL 1.0",
                                "downloadUrl": "https://civitai.com/api/download/models/456194",
                                "files": [
                                    {
                                        "name": "juggernautXL.safetensors",
                                        "primary": True,
                                        "sizeKB": 6_900_000.0,
                                        "downloadUrl": "https://civitai.com/api/download/models/456194",
                                    }
                                ],
                                "images": [
                                    {"url": "https://img.civitai.com/nsfw.jpg", "nsfw": True, "nsfwLevel": 8},
                                    {"url": "https://img.civitai.com/sfw.jpg", "nsfw": False, "nsfwLevel": 1},
                                ],
                            }
                        ],
                    },
                )
            if "civitai.com/api/v1/models" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "items": [
                            {
                                "id": 133005,
                                "name": "Juggernaut XL",
                                "type": "Checkpoint",
                                "nsfw": False,
                                "tags": ["sdxl"],
                                "stats": {"downloadCount": 1200000, "thumbsUpCount": 45000},
                                "creator": {"username": "KandooAI"},
                                "modelVersions": [
                                    {
                                        "id": 456194,
                                        "baseModel": "SDXL 1.0",
                                        "files": [
                                            {
                                                "name": "juggernautXL.safetensors",
                                                "primary": True,
                                                "sizeKB": 6_900_000.0,
                                                "downloadUrl": "https://civitai.com/api/download/models/456194",
                                            }
                                        ],
                                    }
                                ],
                            }
                        ]
                    },
                )
            if "registry.ollama.ai/v2/library/qwen2.5/manifests/3b" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "layers": [
                            {"mediaType": "application/vnd.ollama.image.model", "size": 1_929_912_416},
                            {"mediaType": "application/vnd.ollama.image.license", "size": 11_344},
                        ]
                    },
                )
            if "ollama.com/search" in url:
                return httpx.Response(200, request=req, text='<a href="/library/qwen2.5">qwen2.5</a>')
            return httpx.Response(404, request=req, json={"detail": "unmocked"})

        hub = ModelHubService()
        with patch("colab2api.model_hub._make_hub_client", side_effect=lambda *a, **k: _FakeAsyncClient(fake_handler)):
            res_all = asyncio.run(hub.search_models(q="", source="all", modality="all", limit=24))
            self.assertGreaterEqual(res_all["total"], 4)
            for s in HUB_SOURCES:
                self.assertIn(s, res_all["sources"])
                self.assertTrue(res_all["sources"][s]["ok"])

            # Inspect HF: 7GB + 8GB = 15GB (NOT 30GB with pytorch_model.bin!)
            hf_card = asyncio.run(hub.inspect_model("https://huggingface.co/Qwen/Qwen2.5-7B-Instruct"))
            self.assertEqual(hf_card["source"], "huggingface")
            self.assertEqual(hf_card["weight_bytes"], 15 * 1024**3)
            self.assertEqual(hf_card["runtime_id"], "hub-llm-vllm")

            # Inspect HF Diffusers FLUX.1-schnell: MUST exclude root flux1-schnell.safetensors + ae.safetensors!
            flux_card = asyncio.run(hub.inspect_model("https://huggingface.co/black-forest-labs/FLUX.1-schnell", selected_gpu="L4"))
            self.assertEqual(flux_card["weight_bytes"], 31 * 1024**3 + int(0.2 * 1024**3))
            self.assertEqual(flux_card["vram_estimate"]["selected_assessment"]["status"], "offload_only")
            self.assertTrue(flux_card["vram_estimate"]["selected_assessment"]["can_deploy"])

            # Inspect ModelScope
            ms_card = asyncio.run(hub.inspect_model("https://modelscope.cn/models/Qwen/Qwen3-8B"))
            self.assertEqual(ms_card["source"], "modelscope")
            self.assertEqual(ms_card["weight_bytes"], 16 * 1024**3)

            # Inspect Civitai: SFW preview chosen over NSFW preview
            civ_card = asyncio.run(hub.inspect_model("https://civitai.com/models/133005"))
            self.assertEqual(civ_card["source"], "civitai")
            self.assertEqual(civ_card["preview_url"], "https://img.civitai.com/sfw.jpg")
            self.assertEqual(civ_card["runtime_id"], "hub-image-diffusers")
            self.assertTrue(civ_card["is_single_file"])

            # Inspect Ollama OCI manifest exact bytes
            ol_card = asyncio.run(hub.inspect_model("qwen2.5:3b"))
            self.assertEqual(ol_card["source"], "ollama")
            self.assertEqual(ol_card["weight_bytes"], 1_929_912_416)
            self.assertEqual(ol_card["runtime_id"], "hub-llm-ollama")

        # Graceful degradation when Civitai raises empty-message ReadTimeout & ModelScope times out
        def failing_handler(method: str, url: str, params=None, json_body=None, **kwargs) -> httpx.Response:
            if "civitai.com" in url:
                raise httpx.ReadTimeout("")
            if "modelscope.cn" in url:
                raise httpx.ConnectTimeout("simulated site timeout")
            return fake_handler(method, url, params=params, json_body=json_body, **kwargs)

        hub_degrade = ModelHubService()
        with patch("colab2api.model_hub._make_hub_client", side_effect=lambda *a, **k: _FakeAsyncClient(failing_handler)):
            res_deg = asyncio.run(hub_degrade.search_models(q="", source="all", modality="all", limit=24))
            self.assertGreater(res_deg["total"], 0)
            self.assertTrue(res_deg["sources"]["huggingface"]["ok"])
            self.assertTrue(res_deg["sources"]["civitai"]["fallback"])
            self.assertTrue(res_deg["sources"]["modelscope"]["fallback"])
            self.assertTrue(bool(res_deg["sources"]["civitai"]["error"]))
            self.assertIn("ReadTimeout", str(res_deg["sources"]["civitai"]["error"]))


# ---------------------------------------------------------------------------
# 3. Hub Runtime Scripts Pure-ASCII, AST, Hardening & Recipe Isolation Tests
# ---------------------------------------------------------------------------


class TestHubRuntimes(unittest.TestCase):
    def test_hub_runtimes_isolated_from_recipe_studio(self) -> None:
        listed_ids = {r.id for r in list_recipes()}
        for rid in HUB_RUNTIME_IDS:
            self.assertNotIn(rid, RECIPES)
            self.assertNotIn(rid, listed_ids)
            spec = get_recipe(rid)
            self.assertIsNotNone(spec)
            assert spec is not None
            self.assertEqual(spec.id, rid)
            self.assertIn(rid, HUB_URL_FILES)
            self.assertIn(rid, HUB_TOKEN_FILES)

    def test_all_4_hub_runtimes_pure_ascii_ast_and_hardened(self) -> None:
        configs: Dict[str, List[Dict[str, Any]]] = {
            "hub-llm-vllm": [
                {
                    "hub_source": "huggingface",
                    "hub_repo_id": "Qwen/Qwen2.5-7B-Instruct",
                    "served_model_name": "qwen2.5-7b-instruct",
                    "vram_limits": {
                        "gpu_memory_utilization": 0.86,
                        "max_model_len": 8192,
                        "enforce_eager": True,
                        "dtype": "float16",
                    },
                },
                {
                    "hub_source": "modelscope",
                    "hub_repo_id": "Qwen/Qwen3-8B",
                    "hub_token": "ms-token-abc",
                    "use_drive_cache": True,
                    "vram_limits": {"gpu_memory_utilization": 0.9, "max_model_len": 16384},
                },
            ],
            "hub-llm-ollama": [
                {
                    "hub_source": "ollama",
                    "hub_repo_id": "qwen2.5:3b",
                    "served_model_name": "qwen2.5:3b",
                    "vram_limits": {"num_ctx": 8192, "num_parallel": 1, "max_loaded_models": 1},
                },
                {
                    "hub_source": "huggingface",
                    "hub_repo_id": "bartowski/Qwen2.5-7B-Instruct-GGUF",
                    "gguf_filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
                    "is_gguf": True,
                    "use_drive_cache": True,
                    "vram_limits": {"num_ctx": 4096},
                },
            ],
            "hub-image-diffusers": [
                {
                    "hub_source": "huggingface",
                    "hub_repo_id": "black-forest-labs/FLUX.1-schnell",
                    "served_model_name": "flux.1-schnell",
                    "vram_limits": {
                        "offload_mode": "model",
                        "max_width": 1024,
                        "max_height": 1024,
                        "vae_tiling": True,
                        "vae_slicing": True,
                    },
                },
                {
                    "hub_source": "civitai",
                    "hub_repo_id": "133005",
                    "is_single_file": True,
                    "file_url": "https://civitai.com/api/download/models/456194",
                    "base_model": "SDXL 1.0",
                    "lora_url": "https://civitai.com/api/download/models/999999",
                    "hub_token": "civ-tok-123",
                },
            ],
            "hub-video-diffusers": [
                {
                    "hub_source": "huggingface",
                    "hub_repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                    "served_model_name": "wan2.1-t2v-1.3b",
                    "vram_limits": {
                        "offload_mode": "model",
                        "max_width": 640,
                        "max_height": 480,
                        "max_frames": 33,
                        "vae_tiling": True,
                        "vae_slicing": True,
                    },
                },
                {
                    "hub_source": "modelscope",
                    "hub_repo_id": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                    "use_drive_cache": True,
                },
            ],
        }

        for rid, cfg_list in configs.items():
            for cfg in cfg_list:
                scripts = get_hub_runtime_scripts(rid, gpu_tier="L4", extra_config=cfg)
                self.assertEqual(len(scripts), 3)
                stage_map = {stage: src for stage, _fname, src in scripts}
                self.assertEqual(set(stage_map.keys()), {"installing", "downloading", "starting"})
                # Also verify recipes.get_recipe_scripts routes seamlessly
                via_recipes = get_recipe_scripts(rid, gpu_tier="L4", extra_config=cfg)
                self.assertEqual(scripts, via_recipes)

                for stage, fname, src in scripts:
                    self.assertTrue(fname.endswith(".py"))
                    # Strict pure-ASCII check
                    try:
                        src.encode("ascii")
                    except UnicodeEncodeError as exc:
                        self.fail(f"{rid}/{stage} contains non-ASCII character: {exc}")
                    # Strict AST parse check
                    try:
                        ast.parse(src)
                    except SyntaxError as exc:
                        self.fail(f"{rid}/{stage} failed ast.parse: {exc}")

                # Hardening invariants
                install_src = stage_map["installing"]
                start_src = stage_map["starting"]
                self.assertIn("/tmp/cloudflared.", install_src + start_src)
                self.assertIn("0o600", start_src)
                self.assertIn(HUB_URL_FILES[rid], start_src)
                self.assertIn(HUB_TOKEN_FILES[rid], start_src)
                self.assertIn("pkill -f '[", start_src)

                # Refresh script must be pure ASCII, valid Python, and non-destructive
                ref_fname, ref_src = get_hub_refresh_tunnel_script(rid, extra_config=cfg)
                self.assertEqual((ref_fname, ref_src), get_refresh_tunnel_script(rid, extra_config=cfg))
                self.assertTrue(ref_fname.endswith(".py"))
                ref_src.encode("ascii")
                ast.parse(ref_src)
                self.assertIn(HUB_URL_FILES[rid], ref_src)
                self.assertIn("cloudflared", ref_src)
                self.assertNotIn("pkill -f '[v]llm", ref_src)
                self.assertNotIn("pkill -f '[o]llama", ref_src)
                self.assertNotIn("pkill -f '[h]ub_image_server", ref_src)
                self.assertNotIn("pkill -f '[h]ub_video_server", ref_src)


# ---------------------------------------------------------------------------
# 4. API Integration + Guardrail + Mocked `video_http` / `qwen_http` E2E
# ---------------------------------------------------------------------------


class TestModelHubApiAndVideoE2E(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "hub_test.db"
        self.outputs_dir = self.tmp_dir / "outputs"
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
        self.manager = ColabManager(db=self.db, colab_bin="colab")
        set_colab_manager(self.manager)

        self.app = create_app(
            db_path=None,
            auto_seed=False,
            detect_cli=False,
            start_background_loops=False,
        )
        self._client_cm = local_test_client(self.app)
        self.client = self._client_cm.__enter__()
        self.addCleanup(self._client_cm.__exit__, None, None, None)

        created_key = self.db.create_api_key(ApiKeyCreate(name="hub-qa-key"))
        self.api_key = created_key.key

    def tearDown(self) -> None:
        self.rate_limiter.reset_all()

    def test_hub_search_inspect_estimate_endpoints(self) -> None:
        # 1. /admin/api/hub/estimate (local, fast, no external network)
        r_est = self.client.post(
            "/admin/api/hub/estimate",
            json={
                "modality": "text",
                "source": "huggingface",
                "repo_id": "meta-llama/Llama-3.3-70B-Instruct",
                "precision": "bf16",
                "selected_gpu": "T4",
            },
        )
        self.assertEqual(r_est.status_code, 200)
        body = r_est.json()
        self.assertTrue(body["ok"])
        self.assertFalse(body["guardrail"]["ok"])
        self.assertEqual(body["guardrail"]["code"], "vram_exceeded")
        self.assertEqual(body["guardrail"]["status"], "blocked")
        self.assertEqual(len(body["gpu_matrix"]), len(GPU_MATRIX_ORDER))

        # 2. /admin/api/hub/inspect empty query -> 400
        r_bad = self.client.post("/admin/api/hub/inspect", json={})
        self.assertEqual(r_bad.status_code, 400)

        # 3. /admin/api/hub/search & /inspect with mocked ModelHubService
        fake_hub = ModelHubService()

        def fake_handler(method: str, url: str, params=None, json_body=None, **kwargs) -> httpx.Response:
            req = httpx.Request(method, url)
            if "registry.ollama.ai" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={"layers": [{"mediaType": "application/vnd.ollama.image.model", "size": 2 * 1024**3}]},
                )
            return httpx.Response(200, request=req, json=[])

        with (
            patch("colab2api.model_hub.get_model_hub", return_value=fake_hub),
            patch("colab2api.model_hub._make_hub_client", side_effect=lambda *a, **k: _FakeAsyncClient(fake_handler)),
        ):
            r_search = self.client.get("/admin/api/hub/search", params={"source": "ollama", "q": "qwen"})
            self.assertEqual(r_search.status_code, 200)
            s_data = r_search.json()
            self.assertTrue(s_data["ok"])
            self.assertGreater(s_data["total"], 0)
            self.assertIn("gpus", s_data)

            r_insp = self.client.post(
                "/admin/api/hub/inspect",
                json={"query_or_url": "qwen2.5:3b", "selected_gpu": "T4"},
            )
            self.assertEqual(r_insp.status_code, 200)
            i_data = r_insp.json()
            self.assertTrue(i_data["ok"])
            self.assertEqual(i_data["source"], "ollama")
            self.assertEqual(i_data["runtime_id"], "hub-llm-ollama")
            self.assertEqual(i_data["vram_estimate"]["selected_assessment"]["status"], "safe")

    def test_hub_deploy_hard_block_override_and_recipe_isolation(self) -> None:
        # 1. Oversized 70B BF16 on T4 -> HTTP 400 hard block, 0 nodes & 0 custom_recipes created!
        r_blk = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "huggingface",
                "repo_id": "meta-llama/Llama-3.3-70B-Instruct",
                "modality": "text",
                "gpu_tier": "T4",
                "precision": "bf16",
                "auto_deploy": False,
                "allow_vram_overflow": False,
            },
        )
        self.assertEqual(r_blk.status_code, 400)
        det = r_blk.json()["detail"]
        self.assertEqual(det["code"], "vram_exceeded")
        self.assertEqual(det["gpu_tier"], "T4")
        self.assertEqual(det["status"], "blocked")
        self.assertIn("vram_estimate", det)
        self.assertIsNotNone(det.get("recommended_quant"))
        self.assertEqual(len(self.db.list_nodes()), 0)
        self.assertEqual(len(self.db.list_custom_recipes()), 0)

        # 2. Same 70B BF16 on T4 WITH allow_vram_overflow=True -> HTTP 200 ephemeral node created
        r_ovr = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "huggingface",
                "repo_id": "meta-llama/Llama-3.3-70B-Instruct",
                "modality": "text",
                "gpu_tier": "T4",
                "precision": "bf16",
                "auto_deploy": False,
                "allow_vram_overflow": True,
            },
        )
        self.assertEqual(r_ovr.status_code, 200)
        ovr_body = r_ovr.json()
        self.assertTrue(ovr_body["ok"])
        self.assertTrue(ovr_body["guardrail"]["override_applied"])
        self.assertEqual(ovr_body["node"]["recipe_id"], "hub-llm-vllm")
        self.assertTrue(ovr_body["node"]["extra_config"]["allow_vram_overflow"])
        self.assertEqual(len(self.db.list_custom_recipes()), 0)

        # 3. Valid lightweight Ollama Hub deploy on T4 -> HTTP 200, ephemeral node, 0 custom_recipes
        r_ok = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "ollama",
                "repo_id": "qwen2.5:3b",
                "modality": "text",
                "gpu_tier": "T4",
                "weight_bytes": int(1.9 * 1024**3),
                "param_billions": 3.1,
                "auto_deploy": False,
            },
        )
        self.assertEqual(r_ok.status_code, 200)
        ok_body = r_ok.json()
        self.assertEqual(ok_body["node"]["recipe_id"], "hub-llm-ollama")
        self.assertEqual(ok_body["node"]["backend_type"], "openai_http")
        self.assertIn("vram_limits", ok_body["node"]["extra_config"])
        self.assertEqual(len(self.db.list_custom_recipes()), 0)

        # 4. Direct POST /admin/api/nodes guardrail for hub runtime
        r_direct_blk = self.client.post(
            "/admin/api/nodes",
            json={
                "name": "Direct Oversized Hub",
                "source": "colab",
                "recipe_id": "hub-llm-vllm",
                "gpu_tier": "T4",
                "auto_deploy": False,
                "extra_config": {
                    "hub_source": "huggingface",
                    "hub_repo_id": "meta-llama/Llama-3.3-70B-Instruct",
                    "precision": "bf16",
                },
            },
        )
        self.assertEqual(r_direct_blk.status_code, 400)
        self.assertEqual(r_direct_blk.json()["detail"]["code"], "vram_exceeded")

    def test_video_http_mocked_e2e_health_advertising_clamping_and_cancel(self) -> None:
        worker = MockHubWorkerServer(auth_token="vid-tok-42", slow_video=False)
        base_url = worker.start()
        try:
            node = self.db.create_node(
                {
                    "name": "Hub Wan2.1 Mock",
                    "source": "manual",
                    "recipe_id": "hub-video-diffusers",
                    "backend_type": "video_http",
                    "gpu_tier": "L4",
                    "public_url": base_url,
                    "status": "online",
                    "models": ["wan2.1-t2v-1.3b"],
                    "extra_config": {
                        "auth_token": "vid-tok-42",
                        "hub_source": "huggingface",
                        "hub_repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                        "served_model_name": "wan2.1-t2v-1.3b",
                        "vram_limits": {
                            "max_width": 640,
                            "max_height": 480,
                            "max_frames": 33,
                        },
                    },
                }
            )

            # 1. Unit check on clamp_generation_params_for_node
            cw, ch, cf, clamped = clamp_generation_params_for_node(node, width=1280, height=720, frames=97)
            self.assertTrue(clamped)
            self.assertEqual((cw, ch, cf), (640, 480, 33))

            # 2. Health probe on `video_http` with Bearer auth
            health = asyncio.run(
                fetch_node_health(
                    base_url,
                    backend_type="video_http",
                    recipe_id="hub-video-diffusers",
                    auth_token="vid-tok-42",
                )
            )
            self.assertTrue(health["online"])
            self.assertEqual(health["vram_total_gb"], 22.0)

            # 3. Model advertising in /v1/models and /v1beta/models
            headers = {"Authorization": f"Bearer {self.api_key}"}
            r_models = self.client.get("/v1/models", headers=headers)
            self.assertEqual(r_models.status_code, 200)
            m_ids = {m["id"]: m for m in r_models.json()["data"]}
            self.assertIn("wan2.1-t2v-1.3b", m_ids)

            r_gem = self.client.get("/v1beta/models", headers={"x-goog-api-key": self.api_key})
            self.assertEqual(r_gem.status_code, 200)
            gem_names = {m["name"] for m in r_gem.json()["models"]}
            self.assertIn("models/wan2.1-t2v-1.3b", gem_names)

            # 4. E2E /v1/videos/generations with oversized 1280x720 + 97 frames -> clamped!
            r_vid = self.client.post(
                "/v1/videos/generations",
                headers=headers,
                json={
                    "model": "wan2.1-t2v-1.3b",
                    "prompt": "ocean waves at golden hour",
                    "size": "1280x720",
                    "frames": 97,
                    "fps": 16,
                    "steps": 20,
                },
            )
            self.assertEqual(r_vid.status_code, 200)
            job_id = r_vid.json()["id"]

            # Poll until completed
            final_job: Dict[str, Any] = {}
            deadline = time.time() + 10.0
            while time.time() < deadline:
                rj = self.client.get(f"/v1/videos/generations/{job_id}", headers=headers)
                self.assertEqual(rj.status_code, 200)
                final_job = rj.json()
                if final_job.get("status") in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.15)

            self.assertEqual(final_job.get("status"), "completed")
            self.assertGreaterEqual(len(worker.generate_requests), 1)
            sent = worker.generate_requests[0]
            self.assertLessEqual(int(sent["width"]), 640)
            self.assertLessEqual(int(sent["height"]), 480)
            self.assertLessEqual(int(sent.get("frames") or sent.get("num_frames")), 33)

            # Media download returns MP4 bytes
            output_url = final_job.get("video_url") or final_job.get("output_url")
            self.assertTrue(output_url)
            r_mp4 = self.client.get(str(output_url))
            self.assertEqual(r_mp4.status_code, 200)
            self.assertEqual(r_mp4.content, FAKE_MP4_BYTES)

            # 5. Remote cancel propagation on slow running video_http job
            worker.slow_video = True
            r_vid2 = self.client.post(
                "/v1/videos/generations",
                headers=headers,
                json={
                    "model": "wan2.1-t2v-1.3b",
                    "prompt": "cancel me",
                    "size": "640x480",
                    "frames": 25,
                },
            )
            self.assertEqual(r_vid2.status_code, 200)
            job2_id = r_vid2.json()["id"]
            # Wait briefly for start request to reach mock worker
            deadline2 = time.time() + 5.0
            while time.time() < deadline2 and len(worker.generate_requests) < 2:
                time.sleep(0.05)
            time.sleep(0.15)

            r_cancel = self.client.post(f"/admin/api/jobs/{job2_id}/cancel")
            self.assertEqual(r_cancel.status_code, 200)
            self.assertGreaterEqual(len(worker.cancel_requests), 1)
        finally:
            worker.stop()

    def test_qwen_http_hub_image_clamping_e2e(self) -> None:
        worker = MockHubWorkerServer(auth_token="img-tok-99")
        base_url = worker.start()
        try:
            self.db.create_node(
                {
                    "name": "Hub Image Mock",
                    "source": "manual",
                    "recipe_id": "hub-image-diffusers",
                    "backend_type": "qwen_http",
                    "gpu_tier": "T4",
                    "public_url": base_url,
                    "status": "online",
                    "models": ["flux.1-schnell"],
                    "extra_config": {
                        "auth_token": "img-tok-99",
                        "served_model_name": "flux.1-schnell",
                        "vram_limits": {"max_width": 768, "max_height": 768},
                    },
                }
            )

            headers = {"Authorization": f"Bearer {self.api_key}"}
            r_img = self.client.post(
                "/v1/images/generations",
                headers=headers,
                json={
                    "model": "flux.1-schnell",
                    "prompt": "a sunlit ceramic teacup",
                    "size": "1536x1536",
                    "response_format": "b64_json",
                },
            )
            self.assertEqual(r_img.status_code, 200)
            self.assertGreaterEqual(len(worker.generate_requests), 1)
            sent = worker.generate_requests[0]
            self.assertLessEqual(int(sent["width"]), 768)
            self.assertLessEqual(int(sent["height"]), 768)
        finally:
            worker.stop()


# ---------------------------------------------------------------------------
# 5. Iteration 1 (Gen 1) Verification: Variants, Deep Compat, LoRA & Watermark
# ---------------------------------------------------------------------------


class TestModelHubGen1Features(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "hub_gen1.db"
        self.outputs_dir = self.tmp_dir / "outputs"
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
        self.manager = ColabManager(db=self.db, colab_bin="colab")
        set_colab_manager(self.manager)

        self.app = create_app(
            db_path=None,
            auto_seed=False,
            detect_cli=False,
            start_background_loops=False,
        )
        self._client_cm = local_test_client(self.app)
        self.client = self._client_cm.__enter__()
        self.addCleanup(self._client_cm.__exit__, None, None, None)

    def tearDown(self) -> None:
        self.rate_limiter.reset_all()

    def test_gen1_deep_compatibility_checks_fp8_t4_ram_gated_and_lora(self) -> None:
        # 1. FP8 on T4 (sm_75 -> fail), A100 (sm_80 -> warn), L4 (sm_89 -> pass)
        est_fp8_t4 = estimate_model_vram(
            modality="text",
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            precision="fp8",
            selected_gpu="T4",
        )
        chk_t4 = {c["code"]: c for c in est_fp8_t4["compatibility"]["checks"]}
        self.assertEqual(chk_t4["fp8_compute_cap"]["status"], "fail")
        self.assertEqual(est_fp8_t4["compatibility"]["level"], "incompatible")
        self.assertIsNotNone(chk_t4["fp8_compute_cap"].get("fix_action"))

        est_fp8_a100 = estimate_model_vram(
            modality="text",
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            precision="fp8",
            selected_gpu="A100",
        )
        chk_a100 = {c["code"]: c for c in est_fp8_a100["compatibility"]["checks"]}
        self.assertEqual(chk_a100["fp8_compute_cap"]["status"], "warn")

        est_fp8_l4 = estimate_model_vram(
            modality="text",
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            precision="fp8",
            selected_gpu="L4",
        )
        chk_l4 = {c["code"]: c for c in est_fp8_l4["compatibility"]["checks"]}
        self.assertEqual(chk_l4["fp8_compute_cap"]["status"], "pass")

        # 2. T4 BF16 auto-FP16 warning + gated auth check
        est_bf16_t4 = estimate_model_vram(
            modality="text",
            repo_id="meta-llama/Llama-3.1-8B-Instruct",
            precision="bf16",
            selected_gpu="T4",
            gated=True,
            has_token=False,
        )
        chk_bf16 = {c["code"]: c for c in est_bf16_t4["compatibility"]["checks"]}
        self.assertEqual(chk_bf16["t4_bf16_auto_fp16"]["status"], "warn")
        self.assertEqual(chk_bf16["gated_auth"]["status"], "warn")

        est_bf16_tok = estimate_model_vram(
            modality="text",
            repo_id="meta-llama/Llama-3.1-8B-Instruct",
            precision="bf16",
            selected_gpu="L4",
            gated=True,
            has_token=True,
        )
        chk_tok = {c["code"]: c for c in est_bf16_tok["compatibility"]["checks"]}
        self.assertEqual(chk_tok["gated_auth"]["status"], "pass")

        # 3. Host RAM offload fail (50GB weights on L4 with 53GB RAM -> 50 > 53*0.80=42.4GB)
        est_ram = estimate_model_vram(
            modality="image",
            repo_id="custom/huge-dit-25b",
            weight_bytes=int(48.0 * 1024**3),
            precision="bf16",
            offload_mode="auto",
            selected_gpu="L4",
        )
        chk_ram = {c["code"]: c for c in est_ram["compatibility"]["checks"]}
        self.assertEqual(chk_ram["host_ram_offload"]["status"], "fail")
        l4_row = next(r for r in est_ram["gpu_matrix"] if r["gpu_id"] == "L4")
        self.assertEqual(l4_row["status"], "blocked")

        # 4. LoRA compatibility: missing base -> fail + suggested_base_models; paired base -> pass + full base footprint!
        est_lora_missing = estimate_model_vram(
            modality="image",
            source="civitai",
            repo_id="99999",
            weight_bytes=int(180 * 1024**2),
            is_lora=True,
            base_model="SDXL 1.0",
            selected_gpu="L4",
        )
        chk_lm = {c["code"]: c for c in est_lora_missing["compatibility"]["checks"]}
        self.assertEqual(chk_lm["lora_base_model"]["status"], "fail")
        self.assertGreaterEqual(len(est_lora_missing["suggested_base_models"]), 1)

        est_lora_paired = estimate_model_vram(
            modality="image",
            source="civitai",
            repo_id="99999",
            weight_bytes=int(180 * 1024**2),
            is_lora=True,
            base_model="SDXL 1.0",
            base_model_repo="stabilityai/stable-diffusion-xl-base-1.0",
            selected_gpu="L4",
        )
        chk_lp = {c["code"]: c for c in est_lora_paired["compatibility"]["checks"]}
        self.assertEqual(chk_lp["lora_base_model"]["status"], "pass")
        # Must include SDXL base (~6.9GB) + LoRA, NOT just 0.18GB!
        self.assertGreater(est_lora_paired["weights_gb"], 5.0)

    def test_gen1_multi_variant_extractor_and_switching(self) -> None:
        def fake_handler(method: str, url: str, params=None, json_body=None, **kwargs) -> httpx.Response:
            req = httpx.Request(method, url)
            if "huggingface.co/api/models/bartowski/Qwen2.5-7B-Instruct-GGUF" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "id": "bartowski/Qwen2.5-7B-Instruct-GGUF",
                        "pipeline_tag": "text-generation",
                        "tags": ["gguf", "qwen2"],
                        "siblings": [
                            {"rfilename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf", "size": int(4.4 * 1024**3)},
                            {"rfilename": "Qwen2.5-7B-Instruct-Q5_K_M.gguf", "size": int(5.4 * 1024**3)},
                            {"rfilename": "Qwen2.5-7B-Instruct-Q8_0.gguf", "size": int(8.1 * 1024**3)},
                        ],
                    },
                )
            if "civitai.com/api/v1/models/133005" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "id": 133005,
                        "name": "Juggernaut XL",
                        "type": "Checkpoint",
                        "nsfw": False,
                        "modelVersions": [
                            {
                                "id": 1001,
                                "name": "v10 FP16",
                                "baseModel": "SDXL 1.0",
                                "files": [{"name": "jug_fp16.safetensors", "primary": True, "sizeKB": 6_900_000.0, "downloadUrl": "https://civitai.com/api/download/models/1001"}],
                            },
                            {
                                "id": 1002,
                                "name": "v9 FP8",
                                "baseModel": "SDXL 1.0",
                                "files": [{"name": "jug_fp8.safetensors", "primary": True, "sizeKB": 3_600_000.0, "downloadUrl": "https://civitai.com/api/download/models/1002"}],
                            },
                        ],
                    },
                )
            return httpx.Response(404, request=req, json={"detail": "unmocked"})

        hub = ModelHubService()
        with patch("colab2api.model_hub._make_hub_client", side_effect=lambda *a, **k: _FakeAsyncClient(fake_handler)):
            # HF GGUF variants + switching to Q8_0
            card_def = asyncio.run(hub.inspect_model("bartowski/Qwen2.5-7B-Instruct-GGUF", source="huggingface"))
            self.assertEqual(len(card_def["variants"]), 3)
            self.assertIn("Q4_K_M", card_def["gguf_filename"])

            q8_var = next(v for v in card_def["variants"] if "Q8_0" in (v.get("filename") or ""))
            card_q8 = asyncio.run(
                hub.inspect_model(
                    "bartowski/Qwen2.5-7B-Instruct-GGUF",
                    source="huggingface",
                    variant_id=q8_var["variant_id"],
                )
            )
            self.assertEqual(card_q8["selected_variant_id"], q8_var["variant_id"])
            self.assertEqual(card_q8["weight_bytes"], int(8.1 * 1024**3))
            # Regression #91/#94: exact Q8_0 GGUF bytes MUST NOT be double-scaled!
            self.assertAlmostEqual(card_q8["vram_estimate"]["weights_gb"], 8.1, delta=0.15)
            self.assertEqual(card_q8["vram_estimate"]["estimation_basis"], "exact_weight_bytes")

            # Regression #91/#94: direct estimate_model_vram without gguf_filename also infers bpp without double-scaling
            est_q8_direct = estimate_model_vram(
                modality="text",
                source="huggingface",
                runtime_id="hub-llm-ollama",
                repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF",
                weight_bytes=int(7.54 * 1024**3),
                precision="q8_0",
                selected_gpu="T4",
            )
            self.assertAlmostEqual(est_q8_direct["weights_gb"], 7.54, delta=0.1)
            self.assertEqual(est_q8_direct["estimation_basis"], "exact_weight_bytes")
            self.assertEqual(est_q8_direct["selected_assessment"]["status"], "safe")

            # Civitai version switching
            civ_def = asyncio.run(hub.inspect_model("https://civitai.com/models/133005"))
            self.assertEqual(len(civ_def["variants"]), 2)
            v2 = next(v for v in civ_def["variants"] if "1002" in str(v["variant_id"]))
            civ_v2 = asyncio.run(hub.inspect_model("https://civitai.com/models/133005", variant_id=v2["variant_id"]))
            self.assertIn("1002", str(civ_v2["file_url"]))
            self.assertLess(civ_v2["weight_bytes"], civ_def["weight_bytes"])

    def test_gen1_lora_runtime_and_t4_sm75_guards_ascii_ast(self) -> None:
        lora_cfg = {
            "hub_source": "civitai",
            "hub_repo_id": "88888",
            "is_lora": True,
            "base_model": "SDXL 1.0",
            "base_model_repo": "stabilityai/stable-diffusion-xl-base-1.0",
            "lora_scale": 0.85,
            "file_url": "https://civitai.com/api/download/models/77777",
            "served_model_name": "my-sdxl-lora",
        }
        scripts = get_hub_runtime_scripts("hub-image-diffusers", gpu_tier="T4", extra_config=lora_cfg)
        stage_map = {st: src for st, _f, src in scripts}
        for st, _f, src in scripts:
            src.encode("ascii")
            ast.parse(src)
        self.assertIn("stabilityai/stable-diffusion-xl-base-1.0", stage_map["downloading"] + stage_map["starting"])
        self.assertIn("load_lora_weights", stage_map["starting"])
        self.assertIn("get_device_capability", stage_map["starting"])

        # T4 sm_75 guard present in video & vllm runtimes too
        for rid in ("hub-video-diffusers", "hub-llm-vllm"):
            s_list = get_hub_runtime_scripts(rid, gpu_tier="T4", extra_config={"hub_repo_id": "Qwen/Qwen2.5-7B-Instruct"})
            combined = "\n".join(src for _st, _f, src in s_list)
            combined.encode("ascii")
            for _st, _f, src in s_list:
                ast.parse(src)
            self.assertIn("get_device_capability", combined)

    def test_gen1_lora_deploy_guard_and_runtime_vram_watermark_throttling(self) -> None:
        from colab2api.router import compute_node_telemetry_extras, evaluate_node_vram_watermark

        # 1. LoRA deploy WITHOUT base_model_repo -> HTTP 400 code="lora_base_required", 0 nodes created
        r_missing = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "civitai",
                "repo_id": "88888",
                "modality": "image",
                "gpu_tier": "L4",
                "is_lora": True,
                "base_model": "SDXL 1.0",
                "file_url": "https://civitai.com/api/download/models/77777",
                "auto_deploy": False,
            },
        )
        self.assertEqual(r_missing.status_code, 400)
        det = r_missing.json()["detail"]
        self.assertEqual(det["code"], "lora_base_required")
        self.assertGreaterEqual(len(det.get("suggested_base_models") or []), 1)
        self.assertEqual(len(self.db.list_nodes()), 0)

        # 2. LoRA deploy WITH base_model_repo -> HTTP 200, extra_config persisted, 0 custom_recipes
        r_paired = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "civitai",
                "repo_id": "88888",
                "modality": "image",
                "gpu_tier": "L4",
                "is_lora": True,
                "base_model": "SDXL 1.0",
                "base_model_repo": "stabilityai/stable-diffusion-xl-base-1.0",
                "lora_scale": 0.75,
                "file_url": "https://civitai.com/api/download/models/77777",
                "auto_deploy": False,
            },
        )
        self.assertEqual(r_paired.status_code, 200)
        p_node = r_paired.json()["node"]
        self.assertTrue(p_node["extra_config"]["is_lora"])
        self.assertEqual(p_node["extra_config"]["base_model_repo"], "stabilityai/stable-diffusion-xl-base-1.0")
        self.assertEqual(p_node["extra_config"]["lora_scale"], 0.75)
        self.assertEqual(len(self.db.list_custom_recipes()), 0)

        # 3. Settings vram_high_watermark_pct validation & persistence
        self.assertEqual(self.client.put("/admin/api/settings", json={"vram_high_watermark_pct": 40.0}).status_code, 400)
        self.assertEqual(self.client.put("/admin/api/settings", json={"vram_high_watermark_pct": 100.0}).status_code, 400)
        r_set = self.client.put("/admin/api/settings", json={"vram_high_watermark_pct": 90.0})
        self.assertEqual(r_set.status_code, 200)
        self.assertEqual(r_set.json()["vram_high_watermark_pct"], 90.0)

        # 4. Runtime Dynamic VRAM Watermark telemetry & concurrency clamp to 1
        wm_node = self.db.create_node(
            {
                "name": "Watermark Node",
                "source": "manual",
                "recipe_id": "hub-llm-vllm",
                "backend_type": "openai_http",
                "gpu_tier": "L4",
                "public_url": "http://127.0.0.1:9999",
                "status": "online",
                "max_concurrency": 4,
                "vram_total_gb": 22.0,
                "vram_used_gb": 10.0,
                "models": ["wm-model"],
            }
        )
        info_ok = evaluate_node_vram_watermark(wm_node, db=self.db)
        self.assertEqual(info_ok["vram_watermark_alert"], "ok")
        self.assertFalse(info_ok["vram_throttled"])
        self.assertEqual(self.router.effective_node_concurrency(wm_node), 4)

        # Push VRAM to 92% (>= 90% threshold) -> high alert + throttled to 1!
        self.db.update_node(wm_node.id, vram_used_gb=20.3)
        wm_high = self.db.get_node(wm_node.id)
        assert wm_high is not None
        extras_high = compute_node_telemetry_extras(wm_high, db=self.db)
        self.assertEqual(extras_high["vram_watermark_alert"], "high")
        self.assertTrue(extras_high["vram_throttled"])
        self.assertEqual(extras_high["effective_max_concurrency"], 1)
        self.assertEqual(self.router.effective_node_concurrency(wm_high), 1)

        # Push VRAM to 98% -> critical alert + throttled to 1!
        self.db.update_node(wm_node.id, vram_used_gb=21.6)
        wm_crit = self.db.get_node(wm_node.id)
        assert wm_crit is not None
        extras_crit = compute_node_telemetry_extras(wm_crit, db=self.db)
        self.assertEqual(extras_crit["vram_watermark_alert"], "critical")
        self.assertTrue(extras_crit["vram_throttled"])
        self.assertEqual(extras_crit["effective_max_concurrency"], 1)

        # Verify actual concurrency gate rejects 2nd in-flight request while VRAM is throttled!
        self.assertTrue(self.rate_limiter.try_acquire_node_slot(wm_crit.id, 1))
        try:
            self.assertTrue(self.router._is_node_capacity_saturated(wm_crit))
        finally:
            self.rate_limiter.release_node_slot(wm_crit.id)


# ---------------------------------------------------------------------------
# 6. Iteration 2 (Gen 2) Verification: Resource Planner, fits_gpu, Bookmarks & MCP 10 Tools
# ---------------------------------------------------------------------------


class TestModelHubGen2Features(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "hub_gen2.db"
        self.outputs_dir = self.tmp_dir / "outputs"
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
        self.manager = ColabManager(db=self.db, colab_bin="colab")
        set_colab_manager(self.manager)

        self.app = create_app(
            db_path=None,
            auto_seed=False,
            detect_cli=False,
            start_background_loops=False,
        )
        self._client_cm = local_test_client(self.app)
        self.client = self._client_cm.__enter__()
        self.addCleanup(self._client_cm.__exit__, None, None, None)

        self.api_key = self.db.create_api_key(ApiKeyCreate(name="hub-gen2-key")).key
        self.auth_headers = {"Authorization": f"Bearer {self.api_key}"}

    def tearDown(self) -> None:
        self.rate_limiter.reset_all()

    def test_gen2_resource_plan_disk_eta_cu_and_disk_exceeded_guardrail(self) -> None:
        # 1. Safe disk (7B BF16 ~15GB weights -> ~24.8GB disk <= 75% of 195GB)
        est_safe = estimate_model_vram(
            modality="text",
            source="huggingface",
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            precision="bf16",
            selected_gpu="L4",
        )
        rp = est_safe["resource_plan"]
        self.assertEqual(rp["colab_disk_usable_gb"], 195.0)
        self.assertEqual(rp["disk_status"], "safe")
        self.assertGreater(rp["estimated_download_sec"], 0)
        self.assertGreater(rp["estimated_cold_start_min"], 0)
        self.assertGreater(rp["cu_per_hr"], 0)
        self.assertGreater(rp["estimated_cu_cold_start"], 0)
        self.assertGreater(rp["estimated_cu_per_10min"], 0)
        chks_safe = {c["code"]: c for c in est_safe["compatibility"]["checks"]}
        self.assertEqual(chks_safe["disk_space"]["status"], "pass")

        # 2. Tight disk (~125GB weights -> ~162GB disk, 83% of 195GB)
        est_tight = estimate_model_vram(
            modality="text",
            source="huggingface",
            repo_id="custom/tight-disk-64b",
            weight_bytes=int(125 * 1024**3),
            param_billions=64.0,
            precision="bf16",
            selected_gpu="G4",
        )
        self.assertEqual(est_tight["resource_plan"]["disk_status"], "tight")
        chks_tight = {c["code"]: c for c in est_tight["compatibility"]["checks"]}
        self.assertEqual(chks_tight["disk_space"]["status"], "warn")

        # 3. Blocked disk (>179.4GB disk, e.g., 160GB weights -> ~206GB disk > 92% of 195GB)
        # Even if VRAM fits (e.g. image offload or huge weights), disk_exceeded MUST block!
        est_disk_blk = estimate_model_vram(
            modality="image",
            source="huggingface",
            repo_id="custom/huge-160gb-model",
            weight_bytes=int(160 * 1024**3),
            precision="bf16",
            offload_mode="sequential",
            selected_gpu="G4",
        )
        self.assertEqual(est_disk_blk["resource_plan"]["disk_status"], "blocked")
        chks_blk = {c["code"]: c for c in est_disk_blk["compatibility"]["checks"]}
        self.assertEqual(chks_blk["disk_space"]["status"], "fail")
        for row in est_disk_blk["gpu_matrix"]:
            self.assertEqual(row["status"], "blocked")
            self.assertFalse(row["can_deploy"])

        ok_blk, err_blk, det_blk = validate_vram_guardrail(est_disk_blk, "G4", allow_vram_overflow=False)
        self.assertFalse(ok_blk)
        self.assertIsNotNone(err_blk)
        self.assertIn(det_blk["code"], ("disk_exceeded", "vram_exceeded"))
        self.assertEqual(det_blk["disk_status"], "blocked")

        ok_ovr, _, det_ovr = validate_vram_guardrail(est_disk_blk, "G4", allow_vram_overflow=True)
        self.assertTrue(ok_ovr)
        self.assertTrue(det_ovr["override_applied"])

        # Deploy endpoint returns HTTP 400 with disk_exceeded/vram_exceeded & 0 nodes created
        r_dep = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "huggingface",
                "repo_id": "custom/huge-160gb-model",
                "modality": "image",
                "gpu_tier": "G4",
                "weight_bytes": int(160 * 1024**3),
                "precision": "bf16",
                "offload_mode": "sequential",
                "auto_deploy": False,
            },
        )
        self.assertEqual(r_dep.status_code, 400)
        self.assertIn(r_dep.json()["detail"]["code"], ("disk_exceeded", "vram_exceeded"))
        self.assertEqual(len(self.db.list_nodes()), 0)

    def test_gen2_fits_gpu_budget_filter_and_bookmarks_lifecycle(self) -> None:
        # 1. fits_gpu filtering on ModelHubService (Ollama curated includes 70B & 3B)
        hub = ModelHubService()
        with patch.object(hub, "_get_ollama_live_library", return_value=[]):
            res_t4 = asyncio.run(hub.search_models(q="", source="ollama", modality="all", fits_gpu="T4", limit=60))
            res_g4 = asyncio.run(hub.search_models(q="", source="ollama", modality="all", fits_gpu="G4", limit=60))
        self.assertEqual(res_t4["fits_gpu"], "T4")
        self.assertGreater(res_g4["total"], res_t4["total"])
        for card in res_t4["items"]:
            t4_row = next(r for r in card["vram_estimate"]["gpu_matrix"] if r["gpu_id"] == "T4")
            self.assertTrue(t4_row["can_deploy"], f"{card['repo_id']} should fit T4")
            self.assertIn("disk_status", card["vram_summary"])
            self.assertIn("estimated_cold_start_min", card["vram_summary"])
            self.assertIn("cu_per_hr", card["vram_summary"])

        # Also test GET /admin/api/hub/search?source=ollama&fits_gpu=T4
        with patch("colab2api.model_hub.get_model_hub", return_value=hub):
            r_srch = self.client.get("/admin/api/hub/search", params={"source": "ollama", "fits_gpu": "T4"})
            self.assertEqual(r_srch.status_code, 200)
            self.assertEqual(r_srch.json()["fits_gpu"], "T4")

        # 2. Bookmarks CRUD + Deploy History auto-recording (preserving is_starred, 0 custom_recipes pollution!)
        r_empty = self.client.get("/admin/api/hub/bookmarks")
        self.assertEqual(r_empty.status_code, 200)
        self.assertEqual(r_empty.json()["starred_count"], 0)
        self.assertEqual(r_empty.json()["recent_count"], 0)

        r_star = self.client.post(
            "/admin/api/hub/bookmarks",
            json={
                "source": "ollama",
                "repo_id": "qwen2.5:3b",
                "name": "Qwen2.5 3B",
                "modality": "text",
                "runtime_id": "hub-llm-ollama",
                "preferred_gpu": "T4",
                "precision": "q4_k_m",
                "is_starred": True,
            },
        )
        self.assertEqual(r_star.status_code, 200)
        bm = r_star.json()["bookmark"]
        bm_id = bm["id"]
        self.assertTrue(bm["is_starred"])
        self.assertEqual(bm["deploy_count"], 0)

        # Deploy twice -> increments deploy_count to 2 AND preserves is_starred=True!
        for expected_cnt in (1, 2):
            r_d = self.client.post(
                "/admin/api/hub/deploy",
                json={
                    "source": "ollama",
                    "repo_id": "qwen2.5:3b",
                    "modality": "text",
                    "gpu_tier": "T4",
                    "weight_bytes": int(1.9 * 1024**3),
                    "param_billions": 3.1,
                    "auto_deploy": False,
                },
            )
            self.assertEqual(r_d.status_code, 200)
            bm_after = r_d.json()["bookmark"]
            self.assertTrue(bm_after["is_starred"])
            self.assertEqual(bm_after["deploy_count"], expected_cnt)
            self.assertIsNotNone(bm_after["last_deployed_at"])

        # Unstar keeps deploy_count=2 & last_deployed_at
        r_unstar = self.client.post(
            "/admin/api/hub/bookmarks",
            json={"source": "ollama", "repo_id": "qwen2.5:3b", "is_starred": False},
        )
        self.assertEqual(r_unstar.status_code, 200)
        self.assertFalse(r_unstar.json()["bookmark"]["is_starred"])
        self.assertEqual(r_unstar.json()["bookmark"]["deploy_count"], 2)

        r_list = self.client.get("/admin/api/hub/bookmarks")
        self.assertEqual(r_list.json()["starred_count"], 0)
        self.assertEqual(r_list.json()["recent_count"], 1)

        # Delete bookmark -> 200, second delete -> 404; custom_recipes untouched!
        self.assertEqual(self.client.delete(f"/admin/api/hub/bookmarks/{bm_id}").status_code, 200)
        self.assertEqual(self.client.delete(f"/admin/api/hub/bookmarks/{bm_id}").status_code, 404)
        self.assertEqual(len(self.db.list_custom_recipes()), 0)

    def test_gen2_mcp_10_tools_hub_search_estimate_and_deploy_guardrails(self) -> None:
        def _rpc(method: str, params: Optional[Dict[str, Any]] = None, req_id: int = 1):
            return self.client.post(
                "/mcp",
                headers=self.auth_headers,
                json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}},
            )

        # 1. tools/list has all 10 tools
        r_list = _rpc("tools/list", req_id=1)
        self.assertEqual(r_list.status_code, 200)
        names = {t["name"] for t in r_list.json()["result"]["tools"]}
        self.assertEqual(len(names), 10)
        self.assertTrue({"search_model_hub", "estimate_model_vram", "deploy_hub_model"}.issubset(names))

        fake_hub = ModelHubService()

        def fake_handler(method: str, url: str, params=None, json_body=None, **kwargs) -> httpx.Response:
            req = httpx.Request(method, url)
            if "registry.ollama.ai" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={"layers": [{"mediaType": "application/vnd.ollama.image.model", "size": int(1.9 * 1024**3)}]},
                )
            if "huggingface.co/api/models/meta-llama/Llama-3.3-70B-Instruct" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "id": "meta-llama/Llama-3.3-70B-Instruct",
                        "pipeline_tag": "text-generation",
                        "tags": ["text-generation"],
                        "safetensors": {"total": 70_600_000_000},
                        "siblings": [{"rfilename": "model.safetensors", "size": int(138 * 1024**3)}],
                    },
                )
            return httpx.Response(200, request=req, json=[])

        with (
            patch("colab2api.model_hub.get_model_hub", return_value=fake_hub),
            patch("colab2api.model_hub._make_hub_client", side_effect=lambda *a, **k: _FakeAsyncClient(fake_handler)),
        ):
            # 2. MCP search_model_hub with fits_gpu="T4"
            r_s = _rpc(
                "tools/call",
                {"name": "search_model_hub", "arguments": {"source": "ollama", "fits_gpu": "T4", "limit": 5}},
                req_id=2,
            )
            self.assertFalse(r_s.json()["result"]["isError"])
            sc_s = r_s.json()["result"]["structuredContent"]
            self.assertEqual(sc_s["fits_gpu"], "T4")
            self.assertGreater(sc_s["total"], 0)

            # 3. MCP estimate_model_vram
            r_e = _rpc(
                "tools/call",
                {"name": "estimate_model_vram", "arguments": {"query_or_url": "qwen2.5:3b", "selected_gpu": "T4"}},
                req_id=3,
            )
            self.assertFalse(r_e.json()["result"]["isError"])
            sc_e = r_e.json()["result"]["structuredContent"]
            self.assertIn("resource_plan", sc_e)
            self.assertIn("compatibility", sc_e)
            self.assertTrue(sc_e["guardrail"]["ok"])

            # 4. MCP deploy_hub_model hard block on 70B BF16 @ T4 -> isError=True, code="vram_exceeded", 0 nodes
            r_blk = _rpc(
                "tools/call",
                {
                    "name": "deploy_hub_model",
                    "arguments": {
                        "query_or_url": "meta-llama/Llama-3.3-70B-Instruct",
                        "source": "huggingface",
                        "gpu_tier": "T4",
                        "precision": "bf16",
                        "auto_deploy": False,
                    },
                },
                req_id=4,
            )
            self.assertTrue(r_blk.json()["result"]["isError"])
            self.assertEqual(r_blk.json()["result"]["structuredContent"]["code"], "vram_exceeded")
            self.assertEqual(len(self.db.list_nodes()), 0)

            # 5. MCP deploy_hub_model valid deploy -> succeeds & redacts token/auth_token!
            r_ok = _rpc(
                "tools/call",
                {
                    "name": "deploy_hub_model",
                    "arguments": {
                        "query_or_url": "qwen2.5:3b",
                        "source": "ollama",
                        "gpu_tier": "T4",
                        "token": "hf_top_secret_token_999",
                        "auto_deploy": False,
                    },
                },
                req_id=5,
            )
            self.assertFalse(r_ok.json()["result"]["isError"])
            sc_ok = r_ok.json()["result"]["structuredContent"]
            self.assertTrue(sc_ok["ok"])
            self.assertIn("resource_plan", sc_ok)
            self.assertIn("bookmark", sc_ok)
            # Secret token MUST be redacted in MCP response!
            serialized = json.dumps(sc_ok)
            self.assertNotIn("hf_top_secret_token_999", serialized)
            self.assertEqual(len(self.db.list_custom_recipes()), 0)


# ---------------------------------------------------------------------------
# 7. Iteration 3 (Gen 3) Verification: ENOSPC, HF_ENDPOINT, OOM Self-Healing,
#    Smoke Test, Apply-Safe-Limits Hot Restart, Config Backup & PR #1 Guard
# ---------------------------------------------------------------------------


class TestModelHubGen3Features(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "hub_gen3.db"
        self.outputs_dir = self.tmp_dir / "outputs"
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
        self.manager = ColabManager(db=self.db, colab_bin="colab")
        set_colab_manager(self.manager)

        self.app = create_app(
            db_path=None,
            auto_seed=False,
            detect_cli=False,
            start_background_loops=False,
        )
        self._client_cm = local_test_client(self.app)
        self.client = self._client_cm.__enter__()
        self.addCleanup(self._client_cm.__exit__, None, None, None)

        self.api_key = self.db.create_api_key(ApiKeyCreate(name="hub-gen3-key")).key
        self.auth_headers = {"Authorization": f"Bearer {self.api_key}"}

    def tearDown(self) -> None:
        self.rate_limiter.reset_all()

    def test_gen3_enospc_guard_hf_endpoint_hot_restart_and_apply_safer_limits(self) -> None:
        # 1. apply_safer_vram_limits across all 4 runtime families
        lim_ol = apply_safer_vram_limits(
            {"vram_limits": {"num_ctx": 8192, "num_parallel": 4, "max_loaded_models": 2}},
            gpu_tier="T4",
            modality="text",
            runtime_id="hub-llm-ollama",
        )
        self.assertTrue(lim_ol["tightened"])
        self.assertLess(lim_ol["num_ctx"], 8192)
        self.assertEqual(lim_ol["num_parallel"], 1)
        self.assertEqual(lim_ol["max_loaded_models"], 1)
        self.assertGreaterEqual(len(lim_ol["changes"]), 1)

        lim_vllm = apply_safer_vram_limits(
            {"vram_limits": {"gpu_memory_utilization": 0.90, "max_model_len": 8192, "dtype": "fp8", "enforce_eager": False}},
            gpu_tier="T4",
            modality="text",
            runtime_id="hub-llm-vllm",
        )
        self.assertTrue(lim_vllm["tightened"])
        self.assertLessEqual(lim_vllm["gpu_memory_utilization"], 0.84)
        self.assertLess(lim_vllm["max_model_len"], 8192)
        self.assertTrue(lim_vllm["enforce_eager"])
        self.assertEqual(lim_vllm["dtype"], "float16")

        lim_img = apply_safer_vram_limits(
            {"vram_limits": {"offload_mode": "model", "max_width": 1024, "max_height": 1024, "vae_tiling": False}},
            gpu_tier="L4",
            modality="image",
            runtime_id="hub-image-diffusers",
        )
        self.assertTrue(lim_img["tightened"])
        self.assertEqual(lim_img["offload_mode"], "sequential")
        self.assertLess(lim_img["max_width"], 1024)
        self.assertEqual(lim_img["max_width"] % 16, 0)
        self.assertTrue(lim_img["vae_tiling"])
        self.assertTrue(lim_img["vae_slicing"])

        lim_vid = apply_safer_vram_limits(
            {"vram_limits": {"offload_mode": "model", "max_width": 832, "max_height": 480, "max_frames": 49}},
            gpu_tier="L4",
            modality="video",
            runtime_id="hub-video-diffusers",
        )
        self.assertTrue(lim_vid["tightened"])
        self.assertEqual(lim_vid["offload_mode"], "sequential")
        self.assertLess(lim_vid["max_frames"], 49)
        self.assertEqual((lim_vid["max_frames"] - 1) % 4, 0)

        # 2. All 4 Hub runtimes: ENOSPC check, HF_ENDPOINT before huggingface_hub import, hot_restart script
        for rid in HUB_RUNTIME_IDS:
            cfg = {
                "hub_source": "huggingface",
                "hub_repo_id": "Qwen/Qwen2.5-7B-Instruct" if "llm" in rid else "stabilityai/sdxl-turbo",
                "hf_endpoint": "hf-mirror.com",
                "disk_required_gb": 18.5,
            }
            scripts = get_hub_runtime_scripts(rid, gpu_tier="T4", extra_config=cfg)
            stage_map = {st: src for st, _f, src in scripts}
            for st, _f, src in scripts:
                src.encode("ascii")
                ast.parse(src)

            dl_src = stage_map["downloading"]
            self.assertIn("https://hf-mirror.com", dl_src)
            self.assertIn("HF_ENDPOINT", dl_src)
            self.assertIn("disk_usage", dl_src)
            self.assertIn("_check_disk_space_enospc", dl_src)
            if "huggingface_hub" in dl_src:
                self.assertLess(dl_src.index("HF_ENDPOINT"), dl_src.index("huggingface_hub"))

            hr_fname, hr_src = get_hub_hot_restart_script(rid, gpu_tier="T4", extra_config=cfg, auth_token="tok-hot-1")
            self.assertEqual((hr_fname, hr_src), get_hot_restart_script(rid, gpu_tier="T4", extra_config=cfg, auth_token="tok-hot-1"))
            self.assertTrue(hr_fname.endswith(".py"))
            hr_src.encode("ascii")
            ast.parse(hr_src)
            self.assertIn("0o600", hr_src)
            self.assertIn("https://hf-mirror.com", hr_src)
            self.assertIn("cloudflared", hr_src)

        # 3. Execute embedded _check_disk_space_enospc directly (pass vs ENOSPC RuntimeError)
        dl_vllm = dict((st, src) for st, _f, src in get_hub_runtime_scripts("hub-llm-vllm", gpu_tier="T4", extra_config={"hub_repo_id": "Qwen/Qwen2.5-7B-Instruct", "disk_required_gb": 20.0}))["downloading"]
        tree = ast.parse(dl_vllm)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_check_disk_space_enospc")
        mod_ast = ast.Module(body=[fn_node], type_ignores=[])
        ns: Dict[str, Any] = {"shutil": __import__("shutil"), "os": __import__("os")}
        exec(compile(mod_ast, "<enospc_test>", "exec"), ns)
        check_fn = ns["_check_disk_space_enospc"]

        fake_usage = type("Usage", (), {"total": 200 * 1024**3, "used": 100 * 1024**3, "free": 100 * 1024**3})
        with patch.object(ns["shutil"], "disk_usage", return_value=fake_usage()):
            check_fn(20.0, target_path=".")

        low_usage = type("Usage", (), {"total": 200 * 1024**3, "used": 195 * 1024**3, "free": 5 * 1024**3})
        with patch.object(ns["shutil"], "disk_usage", return_value=low_usage()):
            with self.assertRaises(RuntimeError) as ctx:
                check_fn(20.0, target_path=".")
            self.assertIn("ENOSPC", str(ctx.exception))

        # 4. Regression #113/#114: smart HF ignore_patterns skips onnx/root/fp32 duplicates & prefers variant=fp16
        img_scripts = dict(
            (st, src)
            for st, _f, src in get_hub_runtime_scripts(
                "hub-image-diffusers",
                gpu_tier="T4",
                extra_config={"hub_source": "huggingface", "hub_repo_id": "stabilityai/sdxl-turbo"},
            )
        )
        self.assertIn("_compute_hf_ignore_patterns", img_scripts["downloading"])
        self.assertIn("ignore_patterns=", img_scripts["downloading"])
        self.assertIn("_prefer_fp16_variant", img_scripts["starting"])
        # Regression #115/#116: NEVER eagerly call pipe.upcast_vae() at load time (breaks SDXL needs_upcasting!)
        self.assertNotIn("pipe.upcast_vae()", img_scripts["starting"])
        self.assertIn("force_upcast", img_scripts["starting"])
        # Regression #127/#128: Ollama installer waits on apt lock & ensures zstd idempotently across retries
        ol_install = dict(
            (st, src)
            for st, _f, src in get_hub_runtime_scripts(
                "hub-llm-ollama",
                gpu_tier="T4",
                extra_config={"hub_source": "ollama", "hub_repo_id": "qwen2.5:3b"},
            )
        )["installing"]
        self.assertIn("DPkg::Lock::Timeout", ol_install)
        self.assertIn("_ensure_zstd", ol_install)
        tree_ign = ast.parse(img_scripts["downloading"])
        ign_fn_node = next(n for n in tree_ign.body if isinstance(n, ast.FunctionDef) and n.name == "_compute_hf_ignore_patterns")
        ign_ns: Dict[str, Any] = {"os": __import__("os"), "re": __import__("re")}
        exec(compile(ast.Module(body=[ign_fn_node], type_ignores=[]), "<ign_test>", "exec"), ign_ns)
        fake_sdxl_files = [
            "model_index.json",
            "sd_xl_turbo_1.0.safetensors",
            "sd_xl_turbo_1.0_fp16.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "unet/model.onnx_data",
            "text_encoder/model.safetensors",
            "text_encoder/model.fp16.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ]
        fake_hf_mod = type("HFMod", (), {"HfApi": lambda token=None: type("Api", (), {"list_repo_files": lambda self, repo_id: fake_sdxl_files})()})
        with patch.dict("sys.modules", {"huggingface_hub": fake_hf_mod}):
            ignores = ign_ns["_compute_hf_ignore_patterns"]("stabilityai/sdxl-turbo", is_diffusers=True, prefer_fp16=True)
        self.assertIn("sd_xl_turbo_1.0.safetensors", ignores)
        self.assertIn("sd_xl_turbo_1.0_fp16.safetensors", ignores)
        self.assertIn("unet/diffusion_pytorch_model.safetensors", ignores)
        self.assertNotIn("unet/diffusion_pytorch_model.fp16.safetensors", ignores)
        self.assertIn("*.onnx_data", ignores)

        # 5. Built-in recipe scripts also propagate hf_endpoint cleanly & pure-ASCII
        builtin_scripts = get_recipe_scripts("qwen-image-2.1", gpu_tier="L4", extra_config={"hf_endpoint": "https://hf-mirror.com"})
        for st, _f, src in builtin_scripts:
            src.encode("ascii")
            ast.parse(src)
            if st in ("downloading", "starting"):
                self.assertIn("HF_ENDPOINT", src)
                self.assertIn("https://hf-mirror.com", src)

    def test_gen3_oom_telemetry_propagation_smoke_test_and_apply_safe_limits_hot_restart(self) -> None:
        worker = MockHubWorkerServer(
            auth_token="gen3-tok-77",
            oom_count=2,
            degraded_mode=True,
            offload_mode="sequential",
            active_limits={"max_width": 768, "max_height": 768, "offload_mode": "sequential"},
            vram_free_gb=16.0,
            vram_bump_gb=1.5,
        )
        base_url = worker.start()
        try:
            # Create nodes for all 3 modalities backed by MockHubWorkerServer
            n_img = self.db.create_node(
                {
                    "name": "Gen3 Image Node",
                    "source": "colab",
                    "recipe_id": "hub-image-diffusers",
                    "backend_type": "qwen_http",
                    "gpu_tier": "T4",
                    "public_url": base_url,
                    "colab_endpoint": "m-s-fake-ep-1",
                    "colab_session_name": "gen3-img-sess",
                    "status": "online",
                    "models": ["sdxl-turbo"],
                    "extra_config": {
                        "auth_token": "gen3-tok-77",
                        "hub_source": "huggingface",
                        "hub_repo_id": "stabilityai/sdxl-turbo",
                        "hub_modality": "image",
                        "served_model_name": "sdxl-turbo",
                        "vram_limits": {"offload_mode": "model", "max_width": 1024, "max_height": 1024},
                    },
                }
            )
            n_llm = self.db.create_node(
                {
                    "name": "Gen3 LLM Node",
                    "source": "manual",
                    "recipe_id": "hub-llm-ollama",
                    "backend_type": "openai_http",
                    "gpu_tier": "T4",
                    "public_url": base_url,
                    "status": "online",
                    "models": ["qwen2.5:3b"],
                    "extra_config": {"auth_token": "gen3-tok-77", "served_model_name": "qwen2.5:3b"},
                }
            )
            n_vid = self.db.create_node(
                {
                    "name": "Gen3 Video Node",
                    "source": "manual",
                    "recipe_id": "hub-video-diffusers",
                    "backend_type": "video_http",
                    "gpu_tier": "L4",
                    "public_url": base_url,
                    "status": "online",
                    "models": ["wan2.1-t2v-1.3b"],
                    "extra_config": {"auth_token": "gen3-tok-77", "served_model_name": "wan2.1-t2v-1.3b"},
                }
            )

            # 1. Health probe extracts OOM telemetry & surfaces top-level fields on /admin/api/nodes
            r_h = self.client.post(f"/admin/api/nodes/{n_img.id}/health")
            self.assertEqual(r_h.status_code, 200)
            r_nodes = self.client.get("/admin/api/nodes")
            self.assertEqual(r_nodes.status_code, 200)
            img_view = next(x for x in r_nodes.json()["items"] if x["id"] == n_img.id)
            self.assertEqual(img_view["oom_count"], 2)
            self.assertTrue(img_view["degraded_mode"])
            self.assertEqual(img_view["offload_mode"], "sequential")
            self.assertEqual(img_view["active_limits"]["max_width"], 768)
            self.assertNotIn("gen3-tok-77", json.dumps(img_view["extra_config"].get("_runtime_telemetry") or {}))
            # Verify MCP list_gpu_nodes surfaces OOM telemetry while redacting auth_token!
            r_mcp_nodes = self.client.post(
                "/mcp",
                headers=self.auth_headers,
                json={"jsonrpc": "2.0", "id": 77, "method": "tools/call", "params": {"name": "list_gpu_nodes", "arguments": {}}},
            )
            self.assertEqual(r_mcp_nodes.status_code, 200)
            mcp_text = json.dumps(r_mcp_nodes.json()["result"]["structuredContent"])
            self.assertNotIn("gen3-tok-77", mcp_text)
            self.assertIn('"degraded_mode": true', mcp_text.lower())

            # 2. POST /admin/api/nodes/{id}/smoke-test across all 3 modalities!
            r_sm_img = self.client.post(f"/admin/api/nodes/{n_img.id}/smoke-test")
            self.assertEqual(r_sm_img.status_code, 200)
            sm_img = r_sm_img.json()
            self.assertTrue(sm_img["ok"])
            self.assertEqual(sm_img["modality"], "image")
            self.assertGreaterEqual(sm_img["latency_ms"], 0)
            self.assertIsNotNone(sm_img["vram_before_gb"])
            self.assertIsNotNone(sm_img["vram_after_gb"])
            self.assertGreater(sm_img["vram_delta_gb"], 0.0)
            self.assertEqual(sm_img["oom_count"], 2)
            self.assertTrue(sm_img["degraded_mode"])
            # sdxl-turbo smoke test should use guidance_scale=0.0 & 4 steps
            self.assertEqual(worker.generate_requests[-1]["steps"], 4)
            self.assertEqual(worker.generate_requests[-1]["guidance_scale"], 0.0)

            r_sm_llm = self.client.post(f"/admin/api/nodes/{n_llm.id}/smoke-test")
            self.assertEqual(r_sm_llm.status_code, 200)
            sm_llm = r_sm_llm.json()
            self.assertTrue(sm_llm["ok"])
            self.assertEqual(sm_llm["modality"], "text")
            self.assertIn("OK", str(sm_llm.get("sample_output") or ""))

            r_sm_vid = self.client.post(f"/admin/api/nodes/{n_vid.id}/smoke-test")
            self.assertEqual(r_sm_vid.status_code, 200)
            sm_vid = r_sm_vid.json()
            self.assertTrue(sm_vid["ok"])
            self.assertEqual(sm_vid["modality"], "video")

            # Missing node -> 404; node without public_url -> 400
            self.assertEqual(self.client.post("/admin/api/nodes/nonexistent/smoke-test").status_code, 404)
            n_nourl = self.db.create_node({"name": "No URL", "source": "manual", "recipe_id": "hub-llm-ollama", "backend_type": "openai_http"})
            self.assertEqual(self.client.post(f"/admin/api/nodes/{n_nourl.id}/smoke-test").status_code, 400)

            # 3. POST /admin/api/nodes/{id}/apply-safe-limits hot-restarts ONLY worker on SAME Colab VM
            self.db.update_node(n_img.id, circuit_state="open", circuit_failures=3)
            exec_calls: List[str] = []
            assign_calls = 0
            unassign_calls = 0

            class _FakeExecResult:
                ok = True
                stdout = f"TUNNEL_URL={base_url}\n"
                stderr = ""
                traceback = ""

            def _fake_exec(node, code, **kwargs):
                exec_calls.append(code)
                return _FakeExecResult()

            def _fail_assign(*a, **k):
                nonlocal assign_calls
                assign_calls += 1
                raise AssertionError("apply-safe-limits must NOT re-provision Colab VM!")

            def _fail_unassign(*a, **k):
                nonlocal unassign_calls
                unassign_calls += 1
                raise AssertionError("apply-safe-limits must NOT unassign Colab VM!")

            acc = self.db.get_default_account()
            with (
                patch("colab2api.colab_manager.SCRIPTS_DIR", self.tmp_dir / "scripts"),
                patch.object(self.manager, "_can_use_engine", return_value=True),
                patch.object(self.db, "get_default_account", return_value=acc or type("Acc", (), {"id": "acc-default"})()),
                patch.object(self.manager.engine, "exec_code", side_effect=_fake_exec),
                patch.object(self.manager.engine, "assign_runtime", side_effect=_fail_assign),
                patch.object(self.manager.engine, "unassign_runtime", side_effect=_fail_unassign),
            ):
                r_safe = self.client.post(f"/admin/api/nodes/{n_img.id}/apply-safe-limits")
            self.assertEqual(r_safe.status_code, 200)
            s_body = r_safe.json()
            self.assertTrue(s_body["ok"])
            self.assertTrue(s_body["restarted_remote"])
            self.assertEqual(len(exec_calls), 1)
            self.assertEqual(assign_calls, 0)
            self.assertEqual(unassign_calls, 0)
            self.assertEqual(s_body["vram_limits"]["offload_mode"], "sequential")
            self.assertLess(s_body["vram_limits"]["max_width"], 1024)
            self.assertEqual(s_body["node"]["circuit_state"], "closed")
            self.assertFalse(s_body["node"]["degraded_mode"])
            self.assertEqual(s_body["node"]["oom_count"], 0)
        finally:
            worker.stop()

    def test_gen3_settings_hf_endpoint_config_io_roundtrip_and_pr1_hub_auth_guard(self) -> None:
        # 1. Settings hf_endpoint normalization & validation
        r_bad = self.client.put("/admin/api/settings", json={"hf_endpoint": "https://bad url with spaces"})
        self.assertEqual(r_bad.status_code, 400)

        r_set = self.client.put(
            "/admin/api/settings",
            json={"hf_endpoint": "hf-mirror.com/", "vram_high_watermark_pct": 88.0},
        )
        self.assertEqual(r_set.status_code, 200)
        self.assertEqual(r_set.json()["hf_endpoint"], "https://hf-mirror.com")
        self.assertEqual(r_set.json()["vram_high_watermark_pct"], 88.0)

        # 2. Seed bookmark with secret token inside config -> export strips secrets & includes hub_bookmarks!
        r_bm = self.client.post(
            "/admin/api/hub/bookmarks",
            json={
                "source": "ollama",
                "repo_id": "qwen3:4b",
                "name": "Qwen3 4B",
                "modality": "text",
                "runtime_id": "hub-llm-ollama",
                "preferred_gpu": "T4",
                "precision": "q4_k_m",
                "is_starred": True,
                "config": {"hub_token": "hf_super_secret_should_strip", "context_length": 4096},
            },
        )
        self.assertEqual(r_bm.status_code, 200)
        bm_id = r_bm.json()["bookmark"]["id"]

        r_exp = self.client.get("/admin/api/config/export")
        self.assertEqual(r_exp.status_code, 200)
        bundle = r_exp.json()
        self.assertEqual(bundle["settings"]["hf_endpoint"], "https://hf-mirror.com")
        self.assertEqual(bundle["settings"]["vram_high_watermark_pct"], 88.0)
        self.assertEqual(len(bundle.get("hub_bookmarks") or []), 1)
        self.assertNotIn("hf_super_secret_should_strip", json.dumps(bundle))

        # Wipe bookmark & reset settings, then verify dry_run + atomic restore!
        self.assertEqual(self.client.delete(f"/admin/api/hub/bookmarks/{bm_id}").status_code, 200)
        self.assertEqual(self.client.put("/admin/api/settings", json={"hf_endpoint": "", "vram_high_watermark_pct": 92.0}).status_code, 200)
        self.assertEqual(len(self.client.get("/admin/api/hub/bookmarks").json()["items"]), 0)

        r_dry = self.client.post("/admin/api/config/import", json={"bundle": bundle, "mode": "merge", "dry_run": True})
        self.assertEqual(r_dry.status_code, 200)
        self.assertTrue(r_dry.json()["dry_run"])
        self.assertEqual(len(self.client.get("/admin/api/hub/bookmarks").json()["items"]), 0)

        r_imp = self.client.post("/admin/api/config/import", json={"bundle": bundle, "mode": "merge", "dry_run": False})
        self.assertEqual(r_imp.status_code, 200)
        self.assertEqual(self.client.get("/admin/api/settings").json()["hf_endpoint"], "https://hf-mirror.com")
        self.assertEqual(self.client.get("/admin/api/settings").json()["vram_high_watermark_pct"], 88.0)
        restored_bms = self.client.get("/admin/api/hub/bookmarks").json()["items"]
        self.assertEqual(len(restored_bms), 1)
        self.assertEqual(restored_bms[0]["repo_id"], "qwen3:4b")
        self.assertTrue(restored_bms[0]["is_starred"])
        self.assertEqual(len(self.db.list_custom_recipes()), 0)

        # 3. PR #1 Security Guard on /admin/api/hub/* and Gen 3 node control endpoints:
        # Non-loopback client (default Starlette TestClient peer="testclient", Host="testserver") MUST be blocked (401/403)!
        with TestClient(self.app) as remote_client:
            for method, path, body in (
                ("GET", "/admin/api/hub/search", None),
                ("POST", "/admin/api/hub/estimate", {"modality": "text", "repo_id": "qwen2.5:3b", "selected_gpu": "T4"}),
                ("POST", "/admin/api/hub/deploy", {"source": "ollama", "repo_id": "qwen2.5:3b", "gpu_tier": "T4", "auto_deploy": False}),
                ("GET", "/admin/api/hub/bookmarks", None),
                ("POST", "/admin/api/nodes/node-x/smoke-test", {}),
                ("POST", "/admin/api/nodes/node-x/apply-safe-limits", {}),
            ):
                resp = remote_client.request(method, path, json=body) if body is not None else remote_client.request(method, path)
                self.assertIn(resp.status_code, (401, 403), f"{method} {path} should be rejected for non-loopback client, got {resp.status_code}")

    def test_hub_deploy_auto_fallback_gpus_compatible_limits_and_queue_wait(self) -> None:
        # 1. 48GB BF16 vLLM model on H100 with default auto_fallback_gpus=True -> strictly excludes OOM T4/L4,
        #    keeps only >=80GB GPUs (A100, H100, G4), populates fallback_gpus=["A100", "G4"], compatible_gpu_limits, queue_wait_minutes.
        r_vllm = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "huggingface",
                "repo_id": "Qwen/Test-24B-Instruct",
                "modality": "text",
                "runtime_id": "hub-llm-vllm",
                "gpu_tier": "H100",
                "weight_bytes": int(48.0 * 1024**3),
                "precision": "bf16",
                "offload_mode": "none",
                "queue_wait_minutes": 15,
                "auto_deploy": False,
            },
        )
        self.assertEqual(r_vllm.status_code, 200, r_vllm.text)
        node_big = r_vllm.json()["node"]
        ec_big = node_big["extra_config"]
        self.assertEqual(ec_big.get("queue_wait_minutes"), 15)
        self.assertEqual(set(ec_big.get("compatible_gpus") or []), {"A100", "H100", "G4"})
        self.assertEqual(ec_big.get("fallback_gpus"), ["A100", "G4"])
        self.assertIsInstance(ec_big.get("compatible_gpu_limits"), dict)
        self.assertIn("A100", ec_big["compatible_gpu_limits"])
        self.assertIn("G4", ec_big["compatible_gpu_limits"])

        # 2. 18GB Ollama GGUF on A100: prefers native-GPU (L4/G4/H100) ahead of offload_only T4!
        r_dep = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "huggingface",
                "repo_id": "bartowski/Test-24B-GGUF",
                "modality": "text",
                "runtime_id": "hub-llm-ollama",
                "gpu_tier": "A100",
                "weight_bytes": int(18.0 * 1024**3),
                "precision": "q4_k_m",
                "queue_wait_minutes": 15,
                "auto_deploy": False,
            },
        )
        self.assertEqual(r_dep.status_code, 200, r_dep.text)
        node = r_dep.json()["node"]
        ec = node["extra_config"]
        self.assertEqual(ec.get("queue_wait_minutes"), 15)
        self.assertIn("A100", ec.get("compatible_gpus") or [])
        self.assertEqual(ec.get("fallback_gpus"), ["L4", "G4", "H100"])
        self.assertIsInstance(ec.get("compatible_gpu_limits"), dict)
        self.assertIn("L4", ec["compatible_gpu_limits"])

        # 3. Switching gpu_tier via PATCH to a compatible GPU adapts vram_limits from compatible_gpu_limits
        target_alt = ec["fallback_gpus"][0]
        r_sw = self.client.patch(f"/admin/api/nodes/{node['id']}", json={"gpu_tier": target_alt})
        self.assertEqual(r_sw.status_code, 200, r_sw.text)
        sw_ec = r_sw.json()["extra_config"]
        self.assertEqual(r_sw.json()["gpu_tier"], target_alt)
        self.assertEqual(sw_ec["vram_limits"], ec["compatible_gpu_limits"][target_alt])

        # 4. auto_fallback_gpus=False leaves fallback_gpus unset
        r_no_fb = self.client.post(
            "/admin/api/hub/deploy",
            json={
                "source": "huggingface",
                "repo_id": "bartowski/Test-24B-GGUF",
                "modality": "text",
                "runtime_id": "hub-llm-ollama",
                "gpu_tier": "A100",
                "weight_bytes": int(18.0 * 1024**3),
                "precision": "q4_k_m",
                "auto_fallback_gpus": False,
                "auto_deploy": False,
            },
        )
        self.assertEqual(r_no_fb.status_code, 200, r_no_fb.text)
        ec2 = r_no_fb.json()["node"]["extra_config"]
        self.assertNotIn("fallback_gpus", ec2)
        self.assertIn("A100", ec2.get("compatible_gpus") or [])


if __name__ == "__main__":
    unittest.main()
