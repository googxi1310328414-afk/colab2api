"""Upstream HTTP/WebSocket clients for ComfyUI (MiniMax-H3) and Qwen-Image-2.1 worker nodes."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
import time
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import aiohttp
import httpx

from colab2api.recipes import (
    DEFAULT_GRAPH_CLASSES,
    NODE_STAGE_LABELS,
    build_minimax_h3_graph,
    snap_h3_frames,
)

USER_AGENT = "Colab2API/2.1"


def get_system_proxy() -> Optional[str]:
    """Return active system/environment HTTP proxy (Windows registry & env aware)."""
    try:
        proxies = urllib.request.getproxies()
        return proxies.get("https") or proxies.get("http") or proxies.get("all")
    except Exception:
        return None


def get_configured_proxy() -> Optional[str]:
    """Return proxy_url configured in gateway settings or COLAB2API_PROXY_URL env, if any."""
    try:
        from colab2api.db import get_db

        settings = get_db().get_settings()
        val = (settings.proxy_url or "").strip()
        if val:
            return val
    except Exception:
        pass
    env_val = (os.environ.get("COLAB2API_PROXY_URL") or "").strip()
    return env_val or None


def is_local_url(url: str) -> bool:
    """Return True if URL points to loopback / localhost."""
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").strip().lower()
        if host.startswith("::ffff:"):
            host = host[7:]
        return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.startswith("127.")
    except Exception:
        return False


def _is_colab_runtime_proxy_url(url: Optional[str]) -> bool:
    """Return True if ``url`` is a Google Colab Jupyter runtime proxy host (NOT an outbound HTTP proxy)."""
    if not url:
        return False
    try:
        host = (urllib.parse.urlparse(str(url).strip()).hostname or "").strip().lower()
        return host.endswith((".colab.dev", ".colab.googleusercontent.com", ".research.google.com"))
    except Exception:
        return False


def resolve_node_http_proxy(node: Any, db: Any = None) -> Optional[str]:
    """Return the outbound HTTP proxy URL for ``node`` (never confusing Colab's ``node.proxy_url``!)."""
    extra = getattr(node, "extra_config", None)
    if isinstance(extra, dict):
        cand = str(extra.get("proxy_url") or "").strip()
        if cand and not _is_colab_runtime_proxy_url(cand):
            return cand
    acc_id = getattr(node, "account_id", None)
    if acc_id and db is not None:
        try:
            acc = db.get_account(acc_id)
            if acc is not None:
                cand = str(getattr(acc, "proxy_url", None) or "").strip()
                if cand and not _is_colab_runtime_proxy_url(cand):
                    return cand
        except Exception:
            pass
    return None


def get_proxy_for_url(url: str, override_proxy: Optional[str] = None) -> Optional[str]:
    """Return proxy for remote URLs (override -> settings.proxy_url -> system), bypassing loopback."""
    if is_local_url(url):
        return None
    ov = (override_proxy or "").strip()
    if ov and not _is_colab_runtime_proxy_url(ov):
        return ov
    return get_configured_proxy() or get_system_proxy()


def extract_node_auth_token(
    auth_token: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Normalize explicit auth_token or extract extra_config['auth_token'] cleanly."""
    raw = auth_token
    if not raw and isinstance(extra_config, dict):
        raw = extra_config.get("auth_token")
    if not isinstance(raw, str):
        return None
    tok = raw.strip()
    if tok.lower().startswith("bearer "):
        tok = tok[7:].strip()
    return tok or None


def make_httpx_client(
    base_url: str,
    *,
    timeout: float = 60.0,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
) -> httpx.AsyncClient:
    """Create a proxy-aware httpx.AsyncClient (honoring settings.proxy_url, bypassing loopback)."""
    local = is_local_url(base_url)
    headers: Dict[str, str] = {"User-Agent": USER_AGENT}
    eff_token = extract_node_auth_token(auth_token, extra_config)
    if eff_token:
        headers["Authorization"] = f"Bearer {eff_token}"
    kwargs: Dict[str, Any] = {
        "headers": headers,
        "timeout": timeout,
        "trust_env": not local,
    }
    if not local:
        cfg_proxy = proxy_override
        if not cfg_proxy and isinstance(extra_config, dict):
            cfg_proxy = extra_config.get("proxy_url")
        proxy = get_proxy_for_url(base_url, override_proxy=cfg_proxy)
        if proxy:
            kwargs["proxy"] = proxy
    return httpx.AsyncClient(**kwargs)


def parse_size(size: Optional[str], default_w: int = 1024, default_h: int = 1024) -> Tuple[int, int]:
    """Parse 'WxH' size string into clamped (width, height)."""
    if not size:
        return default_w, default_h
    cleaned = str(size).lower().replace("×", "x").strip()
    if "x" in cleaned:
        parts = cleaned.split("x", 1)
        try:
            w = max(256, min(4096, int(parts[0].strip())))
            h = max(256, min(4096, int(parts[1].strip())))
            return w, h
        except ValueError:
            pass
    return default_w, default_h


def update_step_metrics(
    job: Dict[str, Any],
    val: int,
    mx: int,
    node_cls: str,
    step_tracker: Dict[str, Any],
) -> None:
    """Update live step progress, EMA sec/step, ETA, and stage label in-place."""
    now = time.time()
    prev_total = int(job.get("total_steps") or 0)
    prev_pct = int(job.get("progress_pct") or 0)

    # ComfyUI 0.46 emits an initial warmup progress_state(value=0, max=1) while loading weights
    # before real sampling begins; preserve the configured total_steps instead of clobbering to 0/1.
    if node_cls == "SamplerCustomAdvanced" and val == 0 and mx <= 1 and prev_total > 1:
        job["stage"] = "加载扩散权重并准备采样..."
        job["progress_pct"] = max(prev_pct, 5)
        return

    eff_mx = max(1, mx)
    job["step"] = val
    job["total_steps"] = eff_mx

    if node_cls == "SamplerCustomAdvanced" or eff_mx >= 4:
        # Map sampling progress cleanly into 10%..88% so VAE decode (92%..100%) stays monotonic
        raw_ratio = min(1.0, max(0.0, val / float(eff_mx)))
        mapped_pct = max(prev_pct, min(88, 10 + round(raw_ratio * 78))) if val > 0 else max(prev_pct, 8)
        job["progress_pct"] = mapped_pct
        if val > 0:
            prev_val = step_tracker.get("last_step", 0)
            prev_ts = step_tracker.get("last_ts")
            if prev_ts is not None and val > prev_val:
                dt = (now - prev_ts) / (val - prev_val)
                if 0.2 < dt < 300:
                    ema = step_tracker.get("sec_per_step")
                    step_tracker["sec_per_step"] = dt if ema is None else (0.65 * dt + 0.35 * ema)
            if val != prev_val:
                step_tracker["last_step"] = val
                step_tracker["last_ts"] = now

            sps = step_tracker.get("sec_per_step")
            if sps:
                job["sec_per_step"] = round(sps, 1)
                job["eta_sec"] = round(max(0, eff_mx - val) * sps, 1)
        label = NODE_STAGE_LABELS.get(node_cls, "音视频联合扩散采样")
        step_pct = min(100, round(raw_ratio * 100))
        job["stage"] = f"{label} · 第 {val}/{eff_mx} 步 ({step_pct}%)"
    else:
        pct = min(100, max(prev_pct, round((val / eff_mx) * 100)))
        job["progress_pct"] = pct
        label = NODE_STAGE_LABELS.get(node_cls, node_cls or "执行中")
        job["stage"] = f"{label} ({val}/{eff_mx})"


def _extract_runtime_oom_telemetry(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Extract Gen 3 OOM self-healing telemetry from worker /health or /system_stats JSON."""
    if not isinstance(payload, dict):
        return {}
    src = payload
    if isinstance(payload.get("telemetry"), dict) and not any(
        k in payload for k in ("oom_count", "degraded_mode", "active_limits", "offload_mode")
    ):
        src = payload["telemetry"]

    keys_present = any(
        k in src for k in ("oom_count", "last_oom_at", "degraded_mode", "offload_mode", "active_limits")
    )
    if not keys_present:
        return {}

    out: Dict[str, Any] = {"has_oom_telemetry": True}
    if "oom_count" in src and src.get("oom_count") is not None:
        try:
            out["oom_count"] = max(0, int(src["oom_count"]))
        except (TypeError, ValueError):
            out["oom_count"] = 0
    if "last_oom_at" in src:
        val = src.get("last_oom_at")
        out["last_oom_at"] = str(val).strip() if val else None
    if "degraded_mode" in src:
        out["degraded_mode"] = bool(src.get("degraded_mode"))
    if "offload_mode" in src and src.get("offload_mode") is not None:
        om = str(src.get("offload_mode") or "").strip()
        if om:
            out["offload_mode"] = om
    if isinstance(src.get("active_limits"), dict):
        out["active_limits"] = dict(src["active_limits"])
    return out


def _parse_system_stats(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize ComfyUI /system_stats or Qwen/Video/Ollama HTTP worker /system_stats response."""
    out: Dict[str, Any] = {
        "gpu_name": None,
        "vram_total_gb": 0.0,
        "vram_used_gb": 0.0,
        "vram_free_gb": 0.0,
        "ram_total_gb": 0.0,
        "ram_used_gb": 0.0,
        "comfyui_version": None,
        "pytorch_version": None,
        "queue_running": 0,
        "queue_pending": 0,
    }

    sys_info = payload.get("system")
    if isinstance(sys_info, dict):
        out["comfyui_version"] = sys_info.get("comfyui_version")
        out["pytorch_version"] = sys_info.get("pytorch_version")
        ram_tot = sys_info.get("ram_total", 0)
        ram_free = sys_info.get("ram_free", 0)
        if ram_tot:
            out["ram_total_gb"] = round(ram_tot / (1024**3), 1)
            out["ram_used_gb"] = round(max(0, ram_tot - ram_free) / (1024**3), 1)

    devs = payload.get("devices")
    if isinstance(devs, list) and devs:
        d0 = devs[0]
        raw_name = str(d0.get("name", "GPU")).strip()
        # Normalize e.g. "cuda:0 NVIDIA RTX PRO 6000 : cudaMallocAsync" -> "NVIDIA RTX PRO 6000"
        cleaned = raw_name
        if cleaned.lower().startswith("cuda:"):
            parts = cleaned.split(" ", 1)
            cleaned = parts[1].strip() if len(parts) > 1 else cleaned
        if " : " in cleaned:
            cleaned = cleaned.split(" : ", 1)[0].strip()
        out["gpu_name"] = cleaned or raw_name
        vt = d0.get("vram_total", 0)
        vf = d0.get("vram_free", 0)
        if vt:
            out["vram_total_gb"] = round(vt / (1024**3), 1)
            out["vram_free_gb"] = round(vf / (1024**3), 1)
            out["vram_used_gb"] = round(max(0, vt - vf) / (1024**3), 1)

    if out["gpu_name"] is None:
        gpu_obj = payload.get("gpu")
        if isinstance(gpu_obj, dict):
            out["gpu_name"] = gpu_obj.get("name")
            if gpu_obj.get("vram_total_gb") is not None:
                out["vram_total_gb"] = round(float(gpu_obj["vram_total_gb"]), 1)
            if gpu_obj.get("vram_used_gb") is not None:
                out["vram_used_gb"] = round(float(gpu_obj["vram_used_gb"]), 1)
            if gpu_obj.get("vram_free_gb") is not None:
                out["vram_free_gb"] = round(float(gpu_obj["vram_free_gb"]), 1)
        elif isinstance(payload.get("gpu_name"), str):
            out["gpu_name"] = payload["gpu_name"]

    for k in ("vram_total_gb", "vram_used_gb", "vram_free_gb", "ram_total_gb", "ram_used_gb"):
        if out[k] == 0.0 and payload.get(k) is not None:
            try:
                out[k] = round(float(payload[k]), 1)
            except (TypeError, ValueError):
                pass

    if out["vram_free_gb"] == 0.0 and out["vram_total_gb"] > 0.0:
        out["vram_free_gb"] = round(max(0.0, out["vram_total_gb"] - out["vram_used_gb"]), 1)

    qr = payload.get("queue_running")
    qp = payload.get("queue_pending")
    if isinstance(qr, list):
        out["queue_running"] = len(qr)
    elif isinstance(qr, int):
        out["queue_running"] = qr
    if isinstance(qp, list):
        out["queue_pending"] = len(qp)
    elif isinstance(qp, int):
        out["queue_pending"] = qp

    oom_tel = _extract_runtime_oom_telemetry(payload)
    if oom_tel:
        out.update(oom_tel)

    return out


async def fetch_node_health(
    base_url: str,
    *,
    backend_type: str = "comfyui",
    recipe_id: Optional[str] = None,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Check health & telemetry of a ComfyUI, Qwen/Diffusers Image, Video HTTP, or OpenAI HTTP node."""
    url = base_url.rstrip("/")
    t0 = time.perf_counter()
    btype = (backend_type or "comfyui").strip().lower()
    rid = (recipe_id or "").strip().lower()
    is_http_worker = btype in ("qwen_http", "video_http") or rid in (
        "qwen-image-2.1",
        "flux-2",
        "hub-image-diffusers",
        "hub-video-diffusers",
    )
    result: Dict[str, Any] = {
        "online": False,
        "latency_ms": 0,
        "gpu_name": None,
        "vram_total_gb": 0.0,
        "vram_used_gb": 0.0,
        "vram_free_gb": 0.0,
        "ram_total_gb": 0.0,
        "ram_used_gb": 0.0,
        "queue_running": 0,
        "queue_pending": 0,
        "comfyui_version": None,
        "pytorch_version": None,
        "oom_count": 0,
        "last_oom_at": None,
        "degraded_mode": False,
        "offload_mode": None,
        "active_limits": {},
        "has_oom_telemetry": False,
        "error": None,
    }
    try:
        async with make_httpx_client(
            url,
            timeout=timeout,
            auth_token=auth_token,
            proxy_override=proxy_override,
            extra_config=extra_config,
        ) as client:
            if is_http_worker:
                r_stats, r_queue = await asyncio.gather(
                    client.get(f"{url}/system_stats"),
                    client.get(f"{url}/queue"),
                    return_exceptions=True,
                )
                if isinstance(r_stats, Exception):
                    raise r_stats
                if r_stats.status_code == 200:
                    result.update(_parse_system_stats(r_stats.json()))
                    result["online"] = True
                    if not result.get("has_oom_telemetry"):
                        try:
                            r_health_tel = await client.get(f"{url}/health")
                            if r_health_tel.status_code == 200 and "application/json" in r_health_tel.headers.get("content-type", ""):
                                h_data = r_health_tel.json()
                                if isinstance(h_data, dict):
                                    tel = _extract_runtime_oom_telemetry(h_data)
                                    if tel:
                                        result.update(tel)
                        except Exception:
                            pass
                else:
                    r_health = await client.get(f"{url}/health")
                    if r_health.status_code == 200:
                        if "application/json" in r_health.headers.get("content-type", ""):
                            data = r_health.json()
                            if isinstance(data, dict):
                                result.update(_parse_system_stats(data))
                        result["online"] = True
                    else:
                        result["error"] = f"HTTP {r_health.status_code}"

                if not isinstance(r_queue, Exception) and r_queue.status_code == 200:
                    try:
                        q = r_queue.json()
                    except Exception:
                        q = None
                    if isinstance(q, dict):
                        qr = q.get("queue_running", [])
                        qp = q.get("queue_pending", [])
                        result["queue_running"] = len(qr) if isinstance(qr, list) else int(qr or 0)
                        result["queue_pending"] = len(qp) if isinstance(qp, list) else int(qp or 0)
            else:
                r_stats, r_queue = await asyncio.gather(
                    client.get(f"{url}/system_stats"),
                    client.get(f"{url}/queue"),
                    return_exceptions=True,
                )
                if isinstance(r_stats, Exception):
                    raise r_stats
                if r_stats.status_code == 200:
                    result.update(_parse_system_stats(r_stats.json()))
                    result["online"] = True
                    if btype == "openai_http" and not result.get("has_oom_telemetry"):
                        try:
                            r_health_tel = await client.get(f"{url}/health")
                            if r_health_tel.status_code == 200 and "application/json" in r_health_tel.headers.get("content-type", ""):
                                h_data = r_health_tel.json()
                                if isinstance(h_data, dict):
                                    tel = _extract_runtime_oom_telemetry(h_data)
                                    if tel:
                                        result.update(tel)
                        except Exception:
                            pass
                else:
                    r_health = await client.get(f"{url}/health")
                    if r_health.status_code == 200:
                        if "application/json" in r_health.headers.get("content-type", ""):
                            try:
                                data = r_health.json()
                                if isinstance(data, dict):
                                    result.update(_parse_system_stats(data))
                            except Exception:
                                pass
                        result["online"] = True
                    else:
                        result["error"] = f"HTTP {r_stats.status_code}"

                if not isinstance(r_queue, Exception) and r_queue.status_code == 200:
                    q = r_queue.json()
                    if isinstance(q, dict):
                        qr = q.get("queue_running", [])
                        qp = q.get("queue_pending", [])
                        result["queue_running"] = len(qr) if isinstance(qr, list) else int(qr or 0)
                        result["queue_pending"] = len(qp) if isinstance(qp, list) else int(qp or 0)
    except Exception as exc:
        result["error"] = str(exc)[:240]
    finally:
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    return result


probe_node_health = fetch_node_health


async def upload_image_to_comfy(
    base_url: str,
    filename: str,
    content: bytes,
    content_type: str = "image/png",
    *,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
) -> str:
    """Upload a reference frame to ComfyUI's /upload/image input folder."""
    url = base_url.rstrip("/")
    async with make_httpx_client(
        url,
        timeout=60.0,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        files = {"image": (filename, content, content_type or "image/png")}
        data = {"type": "input", "overwrite": "true"}
        r = await client.post(f"{url}/upload/image", files=files, data=data)
        r.raise_for_status()
        return str(r.json()["name"])


async def submit_comfy_prompt(
    base_url: str,
    graph: Dict[str, Any],
    client_id: str,
    *,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
) -> str:
    """Submit a ComfyUI prompt graph and return its prompt_id."""
    url = base_url.rstrip("/")
    async with make_httpx_client(
        url,
        timeout=30.0,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        r = await client.post(f"{url}/prompt", json={"prompt": graph, "client_id": client_id})
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI /prompt HTTP {r.status_code}: {r.text[:400]}")
        data = r.json()
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI /prompt 响应缺少 prompt_id: {str(data)[:300]}")
        return str(prompt_id)


async def interrupt_comfy(
    base_url: str,
    *,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
) -> bool:
    """Send an interrupt signal to ComfyUI."""
    url = base_url.rstrip("/")
    async with make_httpx_client(
        url,
        timeout=15.0,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        r = await client.post(f"{url}/interrupt")
        return r.status_code == 200


async def _emit(cb: Optional[Callable[[Dict[str, Any]], Any]], patch: Dict[str, Any]) -> None:
    if cb is None:
        return
    res = cb(patch)
    if inspect.isawaitable(res):
        await res


async def monitor_comfy_job(
    *,
    base_url: str,
    prompt_id: str,
    client_id: str,
    graph_classes: Dict[str, str],
    total_steps: int,
    started_at: float,
    on_progress: Optional[Callable[[Dict[str, Any]], Any]] = None,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    poll_interval: float = 1.5,
) -> Dict[str, Any]:
    """Track a ComfyUI prompt via proxy-aware WebSocket + /history polling and download output."""
    url = base_url.rstrip("/")
    eff_token = extract_node_auth_token(auth_token, extra_config)
    cfg_proxy = proxy_override or (extra_config.get("proxy_url") if isinstance(extra_config, dict) else None)
    stop_event = asyncio.Event()
    state: Dict[str, Any] = {
        "step": 0,
        "total_steps": max(1, total_steps),
        "progress_pct": 0,
        "sec_per_step": None,
        "eta_sec": None,
        "stage": "排队中 · 等待模型开始采样",
        "ws_connected": False,
        "ws_error": None,
        "error": None,
    }
    step_tracker: Dict[str, Any] = {"last_step": 0, "last_ts": None, "sec_per_step": None}

    async def ws_listener() -> None:
        ws_url = url.replace("https://", "wss://").replace("http://", "ws://") + f"/ws?clientId={client_id}"
        proxy = get_proxy_for_url(url, override_proxy=cfg_proxy)
        ws_headers: Dict[str, str] = {"User-Agent": USER_AGENT}
        if eff_token:
            ws_headers["Authorization"] = f"Bearer {eff_token}"
        while not stop_event.is_set():
            try:
                timeout = aiohttp.ClientTimeout(total=None, sock_connect=15, sock_read=60)
                async with aiohttp.ClientSession(trust_env=not is_local_url(url), timeout=timeout) as sess:
                    async with sess.ws_connect(
                        ws_url,
                        proxy=proxy,
                        headers=ws_headers,
                        heartbeat=20.0,
                    ) as ws:
                        state["ws_connected"] = True
                        state["ws_error"] = None
                        await _emit(on_progress, {"ws_connected": True})
                        async for msg in ws:
                            if stop_event.is_set():
                                break
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            try:
                                payload = json.loads(msg.data)
                            except Exception:
                                continue
                            mtype = payload.get("type")
                            mdata = payload.get("data", {})
                            if not isinstance(mdata, dict):
                                continue
                            ev_pid = mdata.get("prompt_id")
                            if ev_pid and ev_pid != prompt_id:
                                continue

                            if mtype == "progress_state":
                                nodes = mdata.get("nodes", {})
                                running_nodes = [
                                    (nid, nst)
                                    for nid, nst in nodes.items()
                                    if isinstance(nst, dict) and nst.get("state") == "running"
                                ]
                                target = None
                                for nid, nst in running_nodes:
                                    if graph_classes.get(str(nid)) == "SamplerCustomAdvanced":
                                        target = (nid, nst)
                                        break
                                if target is None and running_nodes:
                                    target = running_nodes[-1]
                                if target:
                                    nid, nst = target
                                    cls = graph_classes.get(str(nid), "")
                                    val = int(round(float(nst.get("value", 0))))
                                    mx = int(round(float(nst.get("max", state["total_steps"]) or 1)))
                                    if mx > 1 or cls == "SamplerCustomAdvanced":
                                        update_step_metrics(state, val, mx, cls, step_tracker)
                                    else:
                                        state["stage"] = NODE_STAGE_LABELS.get(cls, f"执行节点 {cls or nid}")
                                        if cls in ("VAEDecode", "VAEDecodeAudio", "CreateVideo", "SaveVideo"):
                                            state["step"] = state["total_steps"]
                                            state["progress_pct"] = 92 if cls.startswith("VAE") else 96
                                            state["eta_sec"] = None
                                    await _emit(on_progress, dict(state))

                            elif mtype == "progress":
                                val = int(round(float(mdata.get("value", 0))))
                                mx = int(round(float(mdata.get("max", state["total_steps"]) or 1)))
                                nid = str(mdata.get("node", ""))
                                cls = graph_classes.get(nid, "SamplerCustomAdvanced")
                                update_step_metrics(state, val, mx, cls, step_tracker)
                                await _emit(on_progress, dict(state))

                            elif mtype == "executing":
                                nid = mdata.get("node")
                                if nid is None:
                                    break
                                cls = graph_classes.get(str(nid), "")
                                state["stage"] = NODE_STAGE_LABELS.get(cls, f"执行节点 {cls or nid}")
                                if cls in ("VAEDecode", "VAEDecodeAudio", "CreateVideo", "SaveVideo"):
                                    state["step"] = state["total_steps"]
                                    state["progress_pct"] = 92 if cls.startswith("VAE") else 96
                                    state["eta_sec"] = None
                                await _emit(on_progress, dict(state))

                            elif mtype == "execution_start":
                                state["stage"] = "任务已开始执行"
                                await _emit(on_progress, dict(state))

                            elif mtype == "execution_interrupted":
                                state["error"] = "任务已被用户中断"
                                stop_event.set()
                                break

                            elif mtype == "execution_error":
                                state["error"] = mdata.get("exception_message") or "ComfyUI 执行出错"
                                stop_event.set()
                                break
            except Exception as exc:
                state["ws_connected"] = False
                state["ws_error"] = str(exc)[:180]
                if stop_event.is_set():
                    break
                await asyncio.sleep(2.5)

    ws_task = asyncio.create_task(ws_listener())

    try:
        async with make_httpx_client(
            url,
            timeout=180.0,
            auth_token=eff_token,
            proxy_override=cfg_proxy,
            extra_config=extra_config,
        ) as client:
            output_meta: Optional[Dict[str, Any]] = None
            while True:
                elapsed = round(time.time() - started_at, 1)
                await _emit(on_progress, {"elapsed_sec": elapsed})
                if state.get("error"):
                    raise RuntimeError(state["error"])

                try:
                    hr = await client.get(f"{url}/history/{prompt_id}", timeout=20.0)
                    if hr.status_code == 200:
                        hist = hr.json()
                        if prompt_id in hist:
                            entry = hist[prompt_id]
                            st = entry.get("status", {})
                            status_str = st.get("status_str")
                            if status_str and status_str != "success":
                                msgs = st.get("messages", [])
                                raise RuntimeError(
                                    f"ComfyUI 任务结束 ({status_str}): {json.dumps(msgs, ensure_ascii=False)[:300]}"
                                )
                            outputs = entry.get("outputs", {})
                            for node_out in outputs.values():
                                if not isinstance(node_out, dict):
                                    continue
                                for key in ("videos", "gifs", "images"):
                                    arr = node_out.get(key)
                                    if arr and isinstance(arr, list):
                                        output_meta = arr[0]
                                        break
                                if output_meta:
                                    break
                            break
                except httpx.HTTPError:
                    pass

                await asyncio.sleep(poll_interval)

            stop_event.set()
            ws_task.cancel()
            try:
                await ws_task
            except BaseException:
                pass

            if not output_meta:
                raise RuntimeError("任务已完成但未返回输出文件元数据")

            await _emit(
                on_progress,
                {
                    "status": "downloading",
                    "stage": "回传成片到本地媒体库",
                    "progress_pct": 98,
                    "eta_sec": None,
                },
            )

            params = {
                "filename": output_meta["filename"],
                "subfolder": output_meta.get("subfolder", ""),
                "type": output_meta.get("type", "output"),
            }
            vr = await client.get(f"{url}/view", params=params, timeout=180.0)
            vr.raise_for_status()

            return {
                "bytes": vr.content,
                "output_meta": output_meta,
                "elapsed_sec": round(time.time() - started_at, 1),
            }
    finally:
        stop_event.set()
        if not ws_task.done():
            ws_task.cancel()
            try:
                await ws_task
            except BaseException:
                pass


def _extract_images_from_response(resp: httpx.Response) -> List[bytes]:
    """Decode PNG/image bytes from either raw image/* response or JSON base64 payloads."""
    ctype = resp.headers.get("content-type", "").lower()
    if ctype.startswith("image/"):
        return [resp.content]

    data = resp.json()
    images: List[bytes] = []

    def _decode_b64(val: str) -> bytes:
        if "," in val and val.startswith("data:"):
            val = val.split(",", 1)[1]
        return base64.b64decode(val)

    if isinstance(data, dict):
        if isinstance(data.get("images"), list):
            for item in data["images"]:
                if isinstance(item, str):
                    images.append(_decode_b64(item))
                elif isinstance(item, dict):
                    b64 = (
                        item.get("b64_png")
                        or item.get("b64_json")
                        or item.get("image")
                        or item.get("base64")
                    )
                    if b64:
                        images.append(_decode_b64(b64))
        elif isinstance(data.get("data"), list):
            for item in data["data"]:
                if isinstance(item, dict):
                    b64 = item.get("b64_json") or item.get("b64_png") or item.get("image")
                    if b64:
                        images.append(_decode_b64(b64))
        else:
            for key in ("b64_png", "image_base64", "image_b64", "b64_json", "image"):
                if isinstance(data.get(key), str):
                    images.append(_decode_b64(data[key]))
                    break

    if not images:
        raise RuntimeError(f"Qwen 节点返回格式无法解析图像数据: {resp.text[:300]}")
    return images


async def call_qwen_generate(
    base_url: str,
    *,
    prompt: str,
    model: str = "qwen-image-2.1-turbo",
    width: int = 1024,
    height: int = 1024,
    steps: Optional[int] = None,
    seed: int = -1,
    n: int = 1,
    negative_prompt: str = "",
    cfg_scale: Optional[float] = None,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    timeout: float = 300.0,
) -> List[bytes]:
    """Invoke a Qwen-Image-2.1 worker's POST /generate endpoint and return PNG bytes list."""
    url = base_url.rstrip("/")
    is_turbo = "turbo" in model.lower()
    if steps is None:
        steps = 8 if is_turbo else 40
    if cfg_scale is None:
        cfg_scale = 1.0 if is_turbo else 4.0
    if seed < 0:
        seed = int.from_bytes(os.urandom(4), "big") % (2**31 - 1)

    count = max(1, min(4, int(n)))
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "model": model,
        "width": int(width),
        "height": int(height),
        "steps": int(steps),
        "cfg_scale": float(cfg_scale),
        "guidance_scale": float(cfg_scale),
        "seed": int(seed),
        "n": count,
        "negative_prompt": negative_prompt or "",
    }
    async with make_httpx_client(
        url,
        timeout=timeout,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        r = await client.post(f"{url}/generate", json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"Qwen /generate HTTP {r.status_code}: {r.text[:400]}")
        return _extract_images_from_response(r)


async def call_qwen_edit(
    base_url: str,
    *,
    prompt: str,
    images: List[Tuple[str, bytes, str]],
    model: str = "qwen-image-edit-2.1",
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    seed: int = -1,
    n: int = 1,
    cfg_scale: Optional[float] = None,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    timeout: float = 300.0,
) -> List[bytes]:
    """Invoke a Qwen-Image-2.1 worker's POST /edit endpoint (JSON images_b64 with multipart fallback)."""
    url = base_url.rstrip("/")
    if not images:
        raise ValueError("至少需要上传 1 张参考图片")
    is_base = (model or "").strip().lower() == "qwen-image-2.1"
    if steps is None:
        steps = 40 if is_base else 8
    if cfg_scale is None:
        cfg_scale = 4.0 if is_base else 1.0
    if seed < 0:
        seed = int.from_bytes(os.urandom(4), "big") % (2**31 - 1)

    count = max(1, min(4, int(n)))
    images_b64 = [base64.b64encode(raw).decode("ascii") for _, raw, _ in images]
    json_payload: Dict[str, Any] = {
        "prompt": prompt,
        "images_b64": images_b64,
        "model": model,
        "steps": int(steps),
        "cfg_scale": float(cfg_scale),
        "guidance_scale": float(cfg_scale),
        "seed": int(seed),
        "n": count,
    }
    if width:
        json_payload["width"] = int(width)
    if height:
        json_payload["height"] = int(height)

    async with make_httpx_client(
        url,
        timeout=timeout,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        r = await client.post(f"{url}/edit", json=json_payload)
        if r.status_code in (415, 422):
            # Fallback for external workers expecting multipart form upload
            form_data: Dict[str, Any] = {
                "prompt": prompt,
                "model": model,
                "steps": str(steps),
                "seed": str(seed),
                "n": str(count),
                "cfg_scale": str(cfg_scale),
            }
            if width:
                form_data["width"] = str(width)
            if height:
                form_data["height"] = str(height)
            multipart_files: List[Tuple[str, Tuple[str, bytes, str]]] = []
            for idx, (fname, raw_bytes, ctype) in enumerate(images):
                field = "image" if idx == 0 else f"image{idx + 1}"
                multipart_files.append(
                    (field, (fname or f"input_{idx}.png", raw_bytes, ctype or "image/png"))
                )
            r = await client.post(f"{url}/edit", data=form_data, files=multipart_files)

        if r.status_code != 200:
            raise RuntimeError(f"Qwen /edit HTTP {r.status_code}: {r.text[:400]}")
        return _extract_images_from_response(r)


# ---------------------------------------------------------------------------
# Generic Diffusers Video HTTP Worker Client (`video_http`, port 8192)
# ---------------------------------------------------------------------------


async def call_video_http_start(
    base_url: str,
    *,
    prompt: str,
    model: str = "hub-video-diffusers",
    width: int = 720,
    height: int = 480,
    frames: Optional[int] = None,
    duration: Optional[float] = None,
    fps: int = 16,
    steps: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    seed: int = -1,
    negative_prompt: str = "",
    first_frame: Optional[Tuple[str, bytes, str]] = None,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Start an async video generation job on a `video_http` worker (`POST /generate`)."""
    url = base_url.rstrip("/")
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "model": model,
        "width": int(width),
        "height": int(height),
        "fps": max(8, min(30, int(fps or 16))),
        "seed": int(seed),
        "negative_prompt": negative_prompt or "",
    }
    if frames is not None:
        payload["frames"] = int(frames)
        payload["num_frames"] = int(frames)
    if duration is not None:
        payload["duration"] = float(duration)
    if steps is not None:
        payload["steps"] = int(steps)
        payload["num_inference_steps"] = int(steps)
    if cfg_scale is not None:
        payload["cfg_scale"] = float(cfg_scale)
        payload["guidance_scale"] = float(cfg_scale)
    if first_frame is not None:
        _, raw_bytes, _ = first_frame
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        payload["first_frame_b64"] = b64
        payload["image_b64"] = b64

    async with make_httpx_client(
        url,
        timeout=timeout,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        r = await client.post(f"{url}/generate", json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"Video HTTP /generate HTTP {r.status_code}: {r.text[:400]}")
        data = r.json()
        if not isinstance(data, dict) or not data.get("job_id"):
            raise RuntimeError(f"Video HTTP /generate 响应缺少 job_id: {str(data)[:300]}")
        return data


async def call_video_http_poll(
    base_url: str,
    remote_job_id: str,
    *,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Poll status/progress of a `video_http` job (`GET /jobs/{job_id}`)."""
    url = base_url.rstrip("/")
    async with make_httpx_client(
        url,
        timeout=timeout,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        r = await client.get(f"{url}/jobs/{remote_job_id}")
        if r.status_code != 200:
            raise RuntimeError(f"Video HTTP /jobs/{remote_job_id} HTTP {r.status_code}: {r.text[:400]}")
        data = r.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"Video HTTP /jobs/{remote_job_id} 响应格式非法")
        return data


async def call_video_http_download(
    base_url: str,
    remote_job_id: str,
    *,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    timeout: float = 180.0,
) -> bytes:
    """Download completed MP4 video bytes from a `video_http` worker (`GET /result/{job_id}`)."""
    url = base_url.rstrip("/")
    async with make_httpx_client(
        url,
        timeout=timeout,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        r = await client.get(f"{url}/result/{remote_job_id}")
        if r.status_code != 200:
            raise RuntimeError(f"Video HTTP /result/{remote_job_id} HTTP {r.status_code}: {r.text[:400]}")
        return r.content


async def call_video_http_cancel(
    base_url: str,
    remote_job_id: str,
    *,
    auth_token: Optional[str] = None,
    proxy_override: Optional[str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
    timeout: float = 15.0,
) -> bool:
    """Request cancellation of a `video_http` worker job (`POST /cancel/{job_id}`)."""
    url = base_url.rstrip("/")
    async with make_httpx_client(
        url,
        timeout=timeout,
        auth_token=auth_token,
        proxy_override=proxy_override,
        extra_config=extra_config,
    ) as client:
        r = await client.post(f"{url}/cancel/{remote_job_id}")
        return r.status_code == 200
