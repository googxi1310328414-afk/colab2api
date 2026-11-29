"""Gateway Intelligence v2: 5 routing strategies, model mapping, 3-state circuit breaker,
wake-on-demand, async task queue & batch manager, CU metrics sampler, and health monitor.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import hashlib
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple, TypeVar, Union

import aiohttp
import httpx

from colab2api import OUTPUTS_DIR
from colab2api.comfy_client import (
    DEFAULT_GRAPH_CLASSES,
    build_minimax_h3_graph,
    call_qwen_edit,
    call_qwen_generate,
    call_video_http_cancel,
    call_video_http_download,
    call_video_http_poll,
    call_video_http_start,
    fetch_node_health,
    interrupt_comfy,
    is_local_url,
    monitor_comfy_job,
    parse_size,
    resolve_node_http_proxy,
    snap_h3_frames,
    submit_comfy_prompt,
    upload_image_to_comfy,
)
from colab2api.db import Database, get_db, parse_iso_dt, utc_hour_bucket, utc_now_iso
from colab2api.rate_limiter import ConcurrencyLimitError, RateLimiter, get_rate_limiter
from colab2api.schemas import (
    BatchTaskCreate,
    BatchTaskItem,
    JobRecord,
    ModelMappingRecord,
    NodeRecord,
    TaskCreate,
    TaskRecord,
)
from colab2api.webhooks import WebhookDispatcher, get_webhook_dispatcher

logger = logging.getLogger(__name__)

T = TypeVar("T")

VALID_ROUTING_STRATEGIES: Tuple[str, ...] = (
    "least-busy",
    "round-robin",
    "weighted-priority",
    "fill-first",
    "sticky-session",
)

# Exponential cooldown schedule in seconds after consecutive circuit breaker trips
CIRCUIT_BACKOFF_SCHEDULE: Tuple[int, ...] = (30, 60, 180)

# Fallback hourly CU burn estimates by GPU tier when account-level usage rate isn't split per node
GPU_ESTIMATED_CU_PER_HR: Dict[str, float] = {
    "G4": 13.5,
    "H100": 15.0,
    "A100": 11.77,
    "L4": 4.82,
    "T4": 1.96,
    "V5E1": 6.5,
    "V6E1": 8.0,
    "CPU": 0.1,
}


# ---------------------------------------------------------------------------
# Structured Gateway Errors
# ---------------------------------------------------------------------------


class NoOnlineNodeError(Exception):
    """Raised when no online GPU node can serve the requested model."""

    def __init__(
        self,
        model: str,
        *,
        recommended_recipe: Optional[str] = None,
        recommended_gpu: Optional[str] = None,
        stopped_nodes_count: int = 0,
        message: Optional[str] = None,
    ) -> None:
        self.model = model
        self.recommended_recipe = recommended_recipe
        self.recommended_gpu = recommended_gpu
        self.stopped_nodes_count = stopped_nodes_count
        if message is not None:
            msg = message
        elif recommended_recipe:
            gpu_hint = f" (推荐 GPU: {recommended_gpu})" if recommended_gpu else ""
            msg = (
                f"当前没有在线的 GPU 节点可服务模型 '{model}'。"
                f"请在「算力节点」中一键部署或启动 '{recommended_recipe}' 节点{gpu_hint}。"
            )
        else:
            msg = f"当前没有在线的 GPU 节点可服务模型 '{model}'，请先在「算力节点」中部署或挂载对应节点。"
        super().__init__(msg)
        self.message = msg

    @property
    def headers(self) -> Dict[str, str]:
        return {}

    def to_payload(self) -> Dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": "service_unavailable",
                "code": "no_online_node",
                "model": self.model,
                "recommended_recipe": self.recommended_recipe,
                "recommended_gpu": self.recommended_gpu,
                "stopped_nodes_count": self.stopped_nodes_count,
            },
            "detail": self.message,
        }


class NodeWakingError(NoOnlineNodeError):
    """Raised when no online node is ready yet, but a Wake-on-Demand node is being started."""

    def __init__(
        self,
        model: str,
        *,
        waking_node_id: str,
        waking_node_name: Optional[str] = None,
        retry_after: int = 120,
        recommended_recipe: Optional[str] = None,
        recommended_gpu: Optional[str] = None,
        stopped_nodes_count: int = 1,
    ) -> None:
        self.waking_node_id = waking_node_id
        self.waking_node_name = waking_node_name or waking_node_id
        self.retry_after = max(5, int(retry_after))
        msg = (
            f"模型 '{model}' 当前无在线节点，已自动唤醒按需节点 '{self.waking_node_name}' ({waking_node_id})，"
            f"请约 {self.retry_after} 秒后重试。"
        )
        super().__init__(
            model,
            recommended_recipe=recommended_recipe,
            recommended_gpu=recommended_gpu,
            stopped_nodes_count=stopped_nodes_count,
            message=msg,
        )

    @property
    def headers(self) -> Dict[str, str]:
        return {"Retry-After": str(self.retry_after)}

    def to_payload(self) -> Dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": "service_unavailable",
                "code": "node_waking",
                "model": self.model,
                "waking_node_id": self.waking_node_id,
                "waking_node_name": self.waking_node_name,
                "retry_after": self.retry_after,
                "recommended_recipe": self.recommended_recipe,
                "recommended_gpu": self.recommended_gpu,
                "stopped_nodes_count": self.stopped_nodes_count,
            },
            "detail": self.message,
            "waking_node_id": self.waking_node_id,
            "retry_after": self.retry_after,
        }


# ---------------------------------------------------------------------------
# Recipe & Telemetry Helpers
# ---------------------------------------------------------------------------


def _safe_recipe_lookup(model: str) -> Tuple[Optional[str], Optional[str]]:
    """Resolve (recipe_id, recommended_gpu) for a model ID using recipes.py with graceful fallback."""
    try:
        from colab2api import recipes as recipes_mod

        spec = recipes_mod.resolve_model_recipe(model)
        if spec is not None:
            if hasattr(spec, "id"):
                return spec.id, getattr(spec, "recommended_gpu", None)
            if isinstance(spec, str):
                rec = recipes_mod.get_recipe(spec)
                return spec, (rec.recommended_gpu if rec else None)
    except Exception:
        pass

    m = (model or "").lower()
    if "qwen" in m or "image" in m or "dall-e" in m or "flux" in m:
        return "qwen-image-2.1", "L4"
    if "minimax" in m or "h3" in m or "video" in m or "sora" in m or "veo" in m:
        return "minimax-h3", "G4"
    if "comfy" in m:
        return "comfyui-base", "L4"
    return None, None


def _resolve_h3_options(
    model: str,
    precision: Optional[str],
    speed: Optional[str],
) -> Tuple[str, str]:
    """Infer MiniMax-H3 precision and speed from model alias when not explicitly overridden."""
    try:
        from colab2api import recipes as recipes_mod

        if hasattr(recipes_mod, "resolve_h3_model_options"):
            return recipes_mod.resolve_h3_model_options(model, precision, speed)
    except Exception:
        pass

    m = (model or "minimax-h3").lower()
    prec = precision or ("int8" if "int8" in m else "bf16")
    spd = speed or ("turbo_4" if "turbo" in m else "turbo_8")
    return prec, spd


def clamp_generation_params_for_node(
    node: NodeRecord,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    frames: Optional[int] = None,
) -> Tuple[Optional[int], Optional[int], Optional[int], bool]:
    """Clamp requested width/height/frames against `node.extra_config['vram_limits']`."""
    extra = node.extra_config if isinstance(node.extra_config, dict) else {}
    limits = extra.get("vram_limits") if isinstance(extra.get("vram_limits"), dict) else {}
    if not limits:
        return width, height, frames, False

    clamped = False
    out_w = width
    out_h = height
    out_f = frames

    max_w_raw = limits.get("max_width")
    if out_w is not None and max_w_raw is not None:
        try:
            cap_w = max(256, int(max_w_raw))
            if int(out_w) > cap_w:
                out_w = max(256, (cap_w // 16) * 16)
                clamped = True
        except (TypeError, ValueError):
            pass

    max_h_raw = limits.get("max_height")
    if out_h is not None and max_h_raw is not None:
        try:
            cap_h = max(256, int(max_h_raw))
            if int(out_h) > cap_h:
                out_h = max(256, (cap_h // 16) * 16)
                clamped = True
        except (TypeError, ValueError):
            pass

    max_f_raw = limits.get("max_frames")
    if out_f is not None and max_f_raw is not None:
        try:
            cap_f = max(9, int(max_f_raw))
            if int(out_f) > cap_f:
                out_f = cap_f
                clamped = True
        except (TypeError, ValueError):
            pass

    return out_w, out_h, out_f, clamped


def get_vram_high_watermark_pct(db: Optional[Database] = None) -> float:
    """Return configured VRAM high watermark percentage (default 92.0)."""
    try:
        target_db = db if db is not None else get_db()
        val = getattr(target_db.get_settings(), "vram_high_watermark_pct", 92.0)
        return max(50.0, min(99.9, float(val if val is not None else 92.0)))
    except Exception:
        return 92.0


def evaluate_node_vram_watermark(
    node: NodeRecord,
    *,
    high_watermark_pct: Optional[float] = None,
    db: Optional[Database] = None,
) -> Dict[str, Any]:
    """Compute live VRAM utilization %, watermark alert (`ok|high|critical`), and effective concurrency cap."""
    wm = (
        max(50.0, min(99.9, float(high_watermark_pct)))
        if high_watermark_pct is not None
        else get_vram_high_watermark_pct(db=db)
    )
    total = float(node.vram_total_gb or 0.0)
    used = float(node.vram_used_gb or 0.0)
    util_pct = round(min(100.0, max(0.0, (used / total) * 100.0)), 1) if total > 0.0 else 0.0
    critical_threshold = min(99.0, max(96.0, wm + 4.0))

    if total <= 0.0 or util_pct < wm:
        alert = "ok"
        throttled = False
    elif util_pct >= critical_threshold:
        alert = "critical"
        throttled = True
    else:
        alert = "high"
        throttled = True

    configured_cap = int(node.max_concurrency or 0)
    effective_cap = 1 if throttled else configured_cap

    return {
        "vram_utilization_pct": util_pct,
        "vram_high_watermark_pct": wm,
        "vram_watermark_alert": alert,
        "vram_throttled": throttled,
        "effective_max_concurrency": effective_cap,
    }


def compute_node_telemetry_extras(
    node: NodeRecord,
    *,
    db: Optional[Database] = None,
) -> Dict[str, Any]:
    """Attach computed VRAM %, dynamic watermark status, idle remaining seconds, in-flight slots, and cooldown."""
    data = node.model_dump()
    wm_info = evaluate_node_vram_watermark(node, db=db)
    vram_pct = int(round(wm_info["vram_utilization_pct"])) if node.vram_total_gb > 0 else 0
    data["vram_pct"] = vram_pct
    data["vram_utilization_pct"] = wm_info["vram_utilization_pct"]
    data["vram_high_watermark_pct"] = wm_info["vram_high_watermark_pct"]
    data["vram_watermark_alert"] = wm_info["vram_watermark_alert"]
    data["vram_throttled"] = wm_info["vram_throttled"]
    data["effective_max_concurrency"] = wm_info["effective_max_concurrency"]
    extra_dict = node.extra_config if isinstance(node.extra_config, dict) else {}
    rt_tel = extra_dict.get("_runtime_telemetry") if isinstance(extra_dict.get("_runtime_telemetry"), dict) else {}
    data["oom_count"] = max(0, int(rt_tel.get("oom_count") or 0))
    data["last_oom_at"] = rt_tel.get("last_oom_at")
    data["degraded_mode"] = bool(rt_tel.get("degraded_mode", False))
    data["offload_mode"] = rt_tel.get("offload_mode") or extra_dict.get("offload_mode")
    raw_active_limits = rt_tel.get("active_limits")
    data["active_limits"] = (
        dict(raw_active_limits)
        if isinstance(raw_active_limits, dict) and raw_active_limits
        else (dict(extra_dict["vram_limits"]) if isinstance(extra_dict.get("vram_limits"), dict) else {})
    )
    in_flight = get_rate_limiter().get_node_in_flight(node.id)
    data["in_flight"] = in_flight
    data["queue_total"] = int(node.queue_running or 0) + int(node.queue_pending or 0) + in_flight

    now_utc = datetime.now(timezone.utc)
    idle_remaining_sec: Optional[int] = None
    if node.source == "colab" and node.status == "online" and node.auto_idle_minutes > 0:
        anchor = parse_iso_dt(node.last_used_at) or parse_iso_dt(node.started_at)
        if anchor is not None:
            elapsed = (now_utc - anchor).total_seconds()
            idle_remaining_sec = max(0, int(node.auto_idle_minutes * 60 - elapsed))
    data["idle_remaining_sec"] = idle_remaining_sec

    cooldown_remaining_sec: Optional[int] = None
    if node.circuit_state == "open" and node.cooldown_until:
        cd_dt = parse_iso_dt(node.cooldown_until)
        if cd_dt is not None:
            cooldown_remaining_sec = max(0, int((cd_dt - now_utc).total_seconds()))
    data["cooldown_remaining_sec"] = cooldown_remaining_sec
    return data


# ---------------------------------------------------------------------------
# GatewayRouter v2
# ---------------------------------------------------------------------------


class GatewayRouter:
    """Routes OpenAI, Gemini, MCP & Admin inference requests across healthy GPU nodes."""

    def __init__(
        self,
        db: Optional[Database] = None,
        outputs_dir: Optional[Path] = None,
        *,
        rate_limiter: Optional[RateLimiter] = None,
        webhook_dispatcher: Optional[WebhookDispatcher] = None,
        circuit_failure_threshold: Optional[int] = None,
    ) -> None:
        self._db_override = db
        self._outputs_dir = Path(outputs_dir) if outputs_dir else OUTPUTS_DIR
        self._outputs_dir.mkdir(parents=True, exist_ok=True)
        self._rate_limiter_override = rate_limiter
        self._webhook_override = webhook_dispatcher
        self._isolated_webhooks: Optional[WebhookDispatcher] = None
        self._circuit_threshold_override = circuit_failure_threshold

        # Synchronized in-memory routing / breaker / task state
        self._state_lock = threading.Lock()
        self._rr_cursors: Dict[str, int] = {}
        self._swrr_weights: Dict[str, Dict[str, int]] = {}
        self._sticky_bindings: Dict[str, Tuple[str, float]] = {}  # key -> (node_id, exp_mono)
        self._circuit_trip_counts: Dict[str, int] = {}
        self._half_open_probing: Set[str] = set()
        self._low_cu_alerted_at: Dict[str, float] = {}
        self._orphan_alerted_at: Dict[str, float] = {}

        # Live async jobs & background loops
        self._live_jobs: Dict[str, Dict[str, Any]] = {}
        self._job_tasks: Dict[str, asyncio.Task] = {}
        self._health_task: Optional[asyncio.Task] = None
        self._task_queue_task: Optional[asyncio.Task] = None
        self._cu_metrics_task: Optional[asyncio.Task] = None
        self._task_wakeup: Optional[asyncio.Event] = None
        self._task_wakeup_loop: Optional[asyncio.AbstractEventLoop] = None
        self._active_queue_workers: Set[asyncio.Task] = set()

    @property
    def db(self) -> Database:
        return self._db_override if self._db_override is not None else get_db()

    @property
    def rate_limiter(self) -> RateLimiter:
        return self._rate_limiter_override if self._rate_limiter_override is not None else get_rate_limiter()

    @property
    def webhooks(self) -> WebhookDispatcher:
        if self._webhook_override is not None:
            return self._webhook_override
        if self._db_override is not None:
            if self._isolated_webhooks is None:
                self._isolated_webhooks = WebhookDispatcher(db=self._db_override)
            return self._isolated_webhooks
        return get_webhook_dispatcher()

    @property
    def outputs_dir(self) -> Path:
        self._outputs_dir.mkdir(parents=True, exist_ok=True)
        return self._outputs_dir

    def get_node_in_flight(self, node_id: str) -> int:
        return self.rate_limiter.get_node_in_flight(node_id)

    def _signal_task_wakeup(self) -> None:
        ev = self._task_wakeup
        lp = self._task_wakeup_loop
        if ev is None or lp is None or lp.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            lp.call_soon_threadsafe(ev.set)

    # ------------------------------------------------------------------
    # Model Mapping & Alias Resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _mapping_matches(mapping: ModelMappingRecord, requested_model: str) -> Optional[str]:
        req = (requested_model or "").strip()
        req_low = req.lower()
        alias = (mapping.alias or "").strip()
        alias_low = alias.lower()
        if not req_low or not alias_low:
            return None

        mtype = (mapping.match_type or "exact").strip().lower()
        target = (mapping.target_model or "").strip()
        if not target:
            return None

        if mtype == "exact":
            return target if req_low == alias_low else None

        if mtype == "prefix":
            if not req_low.startswith(alias_low):
                return None
            suffix = req[len(alias):]
            if "{suffix}" in target:
                return target.replace("{suffix}", suffix)
            if target.endswith("*"):
                return target[:-1] + suffix
            return target

        if mtype == "wildcard":
            if fnmatch.fnmatchcase(req_low, alias_low):
                return target
            return None

        return target if req_low == alias_low else None

    def resolve_model_mapping(
        self,
        requested_model: str,
        node_id: Optional[str] = None,
    ) -> Tuple[str, Optional[ModelMappingRecord]]:
        """Resolve `requested_model` via enabled `model_mappings` (ordered by priority DESC).

        Evaluates node-specific rules first when `node_id` is supplied, then global rules.
        Supports `exact`, `prefix`, and `wildcard` (`fnmatch`) with cycle-safe chaining.
        Returns `(resolved_model_name, matched_mapping_record_or_None)`.
        """
        current = (requested_model or "").strip()
        if not current:
            return current, None

        try:
            mappings = self.db.list_model_mappings(enabled_only=True)
        except Exception:
            return current, None
        if not mappings:
            return current, None

        node_rules = [m for m in mappings if node_id and m.node_id == node_id]
        global_rules = [m for m in mappings if not m.node_id]
        ordered_rules = node_rules + global_rules

        visited: Set[str] = {current.lower()}
        last_match: Optional[ModelMappingRecord] = None
        for _ in range(3):
            matched_next: Optional[str] = None
            matched_rec: Optional[ModelMappingRecord] = None
            for rule in ordered_rules:
                candidate = self._mapping_matches(rule, current)
                if candidate is not None:
                    matched_next = candidate
                    matched_rec = rule
                    break
            if matched_next is None:
                break
            last_match = matched_rec
            if matched_next.lower() in visited:
                current = matched_next
                break
            visited.add(matched_next.lower())
            current = matched_next
        return current, last_match

    def resolve_model_alias(
        self,
        requested_model: str,
        node_id: Optional[str] = None,
    ) -> str:
        """Resolve a requested model name/alias to its target model string."""
        resolved, _ = self.resolve_model_mapping(requested_model, node_id=node_id)
        return resolved

    def list_active_model_aliases(self) -> List[Dict[str, Any]]:
        """Expose enabled global non-wildcard model mappings cleanly for `/v1/models` & `/v1beta/models`."""
        nodes = self.db.list_nodes()
        online_nodes = [n for n in nodes if n.status == "online" and n.public_url]
        mappings = self.db.list_model_mappings(enabled_only=True)

        seen: Set[str] = set()
        out: List[Dict[str, Any]] = []
        for m in mappings:
            if m.node_id:
                continue
            alias = (m.alias or "").strip()
            if not alias or any(ch in alias for ch in ("*", "?", "[")):
                continue
            if (m.match_type or "exact").lower() != "exact":
                continue
            key = alias.lower()
            if key in seen:
                continue
            seen.add(key)

            target = self.resolve_model_alias(m.target_model)
            rec_id, rec_gpu = _safe_recipe_lookup(target)
            matching = [
                n
                for n in online_nodes
                if self.node_supports_model(n, target) or self.node_supports_model(n, alias)
            ]
            kind = "workflow"
            if matching:
                mb = (matching[0].backend_type or "").lower()
                if mb == "openai_http":
                    kind = "chat"
                elif mb == "qwen_http":
                    kind = "image"
                elif mb == "video_http":
                    kind = "video"
            if kind == "workflow":
                if rec_id in ("qwen-image-2.1", "flux-2", "hub-image-diffusers"):
                    kind = "image"
                elif rec_id in ("minimax-h3", "hub-video-diffusers"):
                    kind = "video"
                elif rec_id in ("vllm-openai", "hub-llm-vllm", "hub-llm-ollama"):
                    kind = "chat"
            if "edit" in target.lower():
                kind = "image_edit"
            out.append(
                {
                    "id": alias,
                    "object": "model",
                    "created": 1735689600,
                    "owned_by": "colab2api-alias",
                    "alias_of": target,
                    "target_model": target,
                    "mapping_id": m.id,
                    "recipe_id": rec_id or "",
                    "kind": kind,
                    "description": m.notes or f"Alias -> {target}",
                    "recommended_gpu": rec_gpu or "",
                    "online": len(matching) > 0,
                    "online_nodes": len(matching),
                    "is_alias": True,
                }
            )
        return out

    def list_advertised_models(self) -> List[Dict[str, Any]]:
        """Return full deduplicated model catalog (recipes + custom node models + active aliases)."""
        nodes = self.db.list_nodes()
        online_nodes = [n for n in nodes if n.status == "online" and n.public_url]
        catalog: Dict[str, Dict[str, Any]] = {}

        try:
            from colab2api import recipes as recipes_mod

            for spec in recipes_mod.list_recipes():
                detail_map = {d.id: d for d in spec.model_details}
                for mid in spec.models:
                    info = detail_map.get(mid)
                    catalog[mid] = {
                        "id": mid,
                        "object": "model",
                        "created": 1735689600,
                        "owned_by": "colab2api",
                        "recipe_id": spec.id,
                        "backend_type": spec.backend_type,
                        "kind": info.kind if info else spec.category,
                        "description": info.description if info else spec.short_description,
                        "recommended_gpu": spec.recommended_gpu,
                        "online": False,
                        "online_nodes": 0,
                        "is_alias": False,
                    }
        except Exception:
            for mid, rid, kind, gpu in [
                ("minimax-h3", "minimax-h3", "video", "G4"),
                ("minimax-h3-bf16", "minimax-h3", "video", "G4"),
                ("minimax-h3-int8", "minimax-h3", "video", "G4"),
                ("minimax-h3-turbo", "minimax-h3", "video", "G4"),
                ("qwen-image-2.1-turbo", "qwen-image-2.1", "image", "L4"),
                ("qwen-image-2.1", "qwen-image-2.1", "image", "L4"),
                ("qwen-image-edit-2.1", "qwen-image-2.1", "image_edit", "L4"),
                ("comfyui-base", "comfyui-base", "workflow", "L4"),
            ]:
                catalog[mid] = {
                    "id": mid,
                    "object": "model",
                    "created": 1735689600,
                    "owned_by": "colab2api",
                    "recipe_id": rid,
                    "kind": kind,
                    "description": "",
                    "recommended_gpu": gpu,
                    "online": False,
                    "online_nodes": 0,
                    "is_alias": False,
                }

        for node in online_nodes:
            btype = (node.backend_type or "").lower()
            extra = node.extra_config if isinstance(node.extra_config, dict) else {}
            is_hub = bool(extra.get("hub_ephemeral") or (node.recipe_id or "").startswith("hub-"))
            node_model_ids: List[str] = [str(m).strip() for m in (node.models or []) if m and str(m).strip() != "*"]
            served_extra = str(extra.get("served_model_name") or "").strip()
            if served_extra and served_extra not in node_model_ids:
                node_model_ids.append(served_extra)

            for mid in node_model_ids:
                if mid and mid != "*" and mid not in catalog:
                    if btype == "openai_http":
                        inferred_kind = "chat"
                    elif btype == "qwen_http":
                        inferred_kind = "image_edit" if "edit" in mid.lower() else "image"
                    elif btype == "video_http":
                        inferred_kind = "video"
                    else:
                        inferred_kind = "video"
                    entry: Dict[str, Any] = {
                        "id": mid,
                        "object": "model",
                        "created": 1735689600,
                        "owned_by": "colab2api-hub" if is_hub else "colab2api",
                        "recipe_id": node.recipe_id,
                        "backend_type": node.backend_type,
                        "kind": inferred_kind,
                        "description": (
                            f"Model Hub ({extra.get('hub_source', 'hub')}) on {node.name}"
                            if is_hub
                            else f"Custom model on {node.name}"
                        ),
                        "recommended_gpu": node.gpu_tier,
                        "online": False,
                        "online_nodes": 0,
                        "is_alias": False,
                    }
                    if is_hub:
                        entry["hub_source"] = extra.get("hub_source")
                        entry["hub_repo_id"] = extra.get("hub_repo_id")
                    catalog[mid] = entry

        for mid, entry in catalog.items():
            matching = [n for n in online_nodes if self.node_supports_model(n, mid)]
            entry["online_nodes"] = len(matching)
            entry["online"] = len(matching) > 0

        for alias_entry in self.list_active_model_aliases():
            aid = alias_entry["id"]
            if aid not in catalog:
                catalog[aid] = alias_entry
            else:
                # Merge alias metadata if it overlaps
                catalog[aid]["alias_of"] = alias_entry["alias_of"]
                catalog[aid]["online_nodes"] = max(catalog[aid]["online_nodes"], alias_entry["online_nodes"])
                catalog[aid]["online"] = catalog[aid]["online"] or alias_entry["online"]

        return list(catalog.values())

    # ------------------------------------------------------------------
    # 3-State Circuit Breaker (closed -> open -> half_open -> closed/open)
    # ------------------------------------------------------------------

    def get_circuit_threshold(self) -> int:
        if self._circuit_threshold_override is not None:
            return max(1, int(self._circuit_threshold_override))
        try:
            st = self.db.get_settings()
            return max(1, int(getattr(st, "circuit_failure_threshold", 2) or 2))
        except Exception:
            return 2

    def _evaluate_node_circuit(
        self,
        node: NodeRecord,
        *,
        now: Optional[datetime] = None,
    ) -> str:
        """Evaluate circuit state; auto-transitions expired `open` nodes into `half_open`."""
        state = (node.circuit_state or "closed").strip().lower()
        if state == "closed":
            return "closed"
        if state == "half_open":
            return "half_open"
        if state == "open":
            current = now or datetime.now(timezone.utc)
            if current.tzinfo is None:
                current = current.replace(tzinfo=timezone.utc)
            cd = parse_iso_dt(node.cooldown_until)
            if cd is None or cd <= current:
                self.db.update_node(node.id, circuit_state="half_open")
                return "half_open"
            return "open"
        return "closed"

    def _claim_half_open_probe(self, node_id: str) -> bool:
        with self._state_lock:
            if node_id in self._half_open_probing:
                return False
            self._half_open_probing.add(node_id)
            return True

    def _release_half_open_probe(self, node_id: str) -> None:
        with self._state_lock:
            self._half_open_probing.discard(node_id)

    def record_node_success(
        self,
        node_id: str,
        *,
        from_health_check: bool = False,
        health_updates: Optional[Dict[str, Any]] = None,
    ) -> Optional[NodeRecord]:
        """Reset circuit breaker to `closed` on a successful runtime call or health probe."""
        with self._state_lock:
            self._half_open_probing.discard(node_id)
            self._circuit_trip_counts.pop(node_id, None)

        now_iso = utc_now_iso()
        updates: Dict[str, Any] = {
            "circuit_state": "closed",
            "cooldown_until": None,
            "consecutive_failures": 0,
            "error_message": None,
        }
        if from_health_check:
            updates["status"] = "online"
            updates["last_health_at"] = now_iso
            if health_updates:
                updates.update(health_updates)
        else:
            updates["last_used_at"] = now_iso
            node = self.db.get_node(node_id)
            if node and node.status == "offline":
                updates["status"] = "online"

        return self.db.update_node(node_id, **updates)

    def record_node_failure(
        self,
        node_id: str,
        error: str,
        *,
        from_health_check: bool = False,
        now: Optional[datetime] = None,
    ) -> Optional[NodeRecord]:
        """Record a runtime or health failure; trips 3-state circuit breaker with exponential cooldown."""
        node = self.db.get_node(node_id)
        if not node:
            return None

        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        now_iso = current.strftime("%Y-%m-%dT%H:%M:%SZ")

        prev_status = node.status
        prev_circuit = (node.circuit_state or "closed").lower()
        failures = int(node.consecutive_failures or 0) + 1
        threshold = self.get_circuit_threshold()
        should_trip = (prev_circuit == "half_open") or (failures >= threshold)

        with self._state_lock:
            self._half_open_probing.discard(node_id)
            if should_trip:
                trip_count = self._circuit_trip_counts.get(node_id, 0) + 1
                self._circuit_trip_counts[node_id] = trip_count
            else:
                trip_count = self._circuit_trip_counts.get(node_id, 0)

        updates: Dict[str, Any] = {
            "consecutive_failures": failures,
            "error_message": str(error or "Upstream failure")[:500],
        }
        if from_health_check:
            updates["last_health_at"] = now_iso

        cooldown_sec = 0
        if should_trip:
            idx = min(max(0, trip_count - 1), len(CIRCUIT_BACKOFF_SCHEDULE) - 1)
            cooldown_sec = CIRCUIT_BACKOFF_SCHEDULE[idx]
            cooldown_until = (current + timedelta(seconds=cooldown_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
            updates["circuit_state"] = "open"
            updates["cooldown_until"] = cooldown_until

        if from_health_check and failures >= 2:
            updates["status"] = "offline"

        updated = self.db.update_node(node_id, **updates)

        if should_trip:
            self.webhooks.fire_event(
                "circuit_open",
                f"节点熔断开启: {node.name}",
                {
                    "node_id": node.id,
                    "node_name": node.name,
                    "recipe_id": node.recipe_id,
                    "consecutive_failures": failures,
                    "cooldown_sec": cooldown_sec,
                    "cooldown_until": updates.get("cooldown_until"),
                    "source": "health_check" if from_health_check else "runtime",
                    "error": str(error)[:300],
                },
            )
        if from_health_check and prev_status != "offline" and updates.get("status") == "offline":
            self.webhooks.fire_event(
                "node_offline",
                f"节点离线告警: {node.name}",
                {
                    "node_id": node.id,
                    "node_name": node.name,
                    "gpu_tier": node.gpu_tier,
                    "consecutive_failures": failures,
                    "error": str(error)[:300],
                },
            )

        return updated

    def reset_node_circuit(self, node_id: str) -> NodeRecord:
        """Manually close a node's circuit breaker and clear cooldown/failure counters."""
        node = self.db.get_node(node_id)
        if not node:
            raise KeyError(f"Node '{node_id}' not found")

        with self._state_lock:
            self._half_open_probing.discard(node_id)
            self._circuit_trip_counts.pop(node_id, None)

        updates: Dict[str, Any] = {
            "circuit_state": "closed",
            "cooldown_until": None,
            "consecutive_failures": 0,
            "error_message": None,
        }
        if node.status == "offline" and node.public_url:
            updates["status"] = "online"

        updated = self.db.update_node(node_id, **updates)
        assert updated is not None
        return updated

    # ------------------------------------------------------------------
    # Node Selection & 5 Routing Strategies
    # ------------------------------------------------------------------

    @staticmethod
    def node_supports_model(node: NodeRecord, model: str) -> bool:
        req = (model or "").strip().lower()
        if not req:
            return True
        extra = node.extra_config if isinstance(node.extra_config, dict) else {}
        node_models = [m.strip().lower() for m in (node.models or []) if m and m.strip()]
        for key in ("served_model_name", "hub_repo_id"):
            val = str(extra.get(key) or "").strip().lower()
            if val and val not in node_models:
                node_models.append(val)
        if node_models:
            if "*" in node_models or req in node_models:
                return True
            if req == (node.recipe_id or "").lower():
                if (node.recipe_id or "").startswith("hub-") or any(m.startswith(req) for m in node_models):
                    return True
            return False

        # Node has no explicit model allowlist -> fall back to recipe resolution
        recipe_id, _ = _safe_recipe_lookup(req)
        return recipe_id is not None and recipe_id == node.recipe_id

    def _resolve_strategy_and_group(
        self,
        *,
        strategy: Optional[str] = None,
        group_id: Optional[str] = None,
        api_key_id: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        eff_group = group_id
        if not eff_group and api_key_id:
            try:
                key_rec = self.db.get_api_key(api_key_id)
                if key_rec and key_rec.group_id and key_rec.group_id != "default":
                    eff_group = key_rec.group_id
            except Exception:
                pass

        eff_strategy = (strategy or "").strip().lower()
        if not eff_strategy and eff_group and eff_group != "default":
            try:
                grp = self.db.get_group(eff_group)
                if grp and grp.routing_strategy:
                    eff_strategy = grp.routing_strategy.strip().lower()
            except Exception:
                pass

        if not eff_strategy:
            try:
                eff_strategy = (self.db.get_settings().routing_strategy or "least-busy").strip().lower()
            except Exception:
                eff_strategy = "least-busy"

        if eff_strategy not in VALID_ROUTING_STRATEGIES:
            eff_strategy = "least-busy"
        return eff_strategy, eff_group

    def _node_effective_load(self, node: NodeRecord) -> int:
        return (
            int(node.queue_running or 0)
            + int(node.queue_pending or 0)
            + self.get_node_in_flight(node.id)
        )

    def effective_node_concurrency(self, node: NodeRecord) -> int:
        """Return dynamic concurrency cap for `node`, clamping to 1 when VRAM hits high watermark."""
        wm_info = evaluate_node_vram_watermark(node, db=self.db)
        return int(wm_info["effective_max_concurrency"])

    def _is_node_capacity_saturated(self, node: NodeRecord, *, include_queue: bool = False) -> bool:
        cap = self.effective_node_concurrency(node)
        if cap <= 0:
            return False
        in_flight = self.get_node_in_flight(node.id)
        if include_queue:
            return (in_flight + int(node.queue_running or 0) + int(node.queue_pending or 0)) >= cap
        return in_flight >= cap

    def _order_least_busy(self, nodes: List[NodeRecord]) -> List[NodeRecord]:
        def _sort_key(n: NodeRecord) -> Tuple[int, int, int, int, int, str, str]:
            sat = 1 if self._is_node_capacity_saturated(n) else 0
            load = self._node_effective_load(n)
            return (
                sat,
                load,
                -int(n.priority or 0),
                -int(n.weight or 100),
                int(n.consecutive_failures or 0),
                n.last_used_at or "",
                n.id,
            )

        return sorted(nodes, key=_sort_key)

    def _order_round_robin(
        self,
        nodes: List[NodeRecord],
        cursor_key: str,
        *,
        advance_cursor: bool = True,
    ) -> List[NodeRecord]:
        unsat = [n for n in nodes if not self._is_node_capacity_saturated(n)]
        sat = [n for n in nodes if self._is_node_capacity_saturated(n)]
        pool = unsat if unsat else sat
        pool_sorted = sorted(pool, key=lambda n: (n.created_at or "", n.id))
        if not pool_sorted:
            return []

        with self._state_lock:
            cur = self._rr_cursors.get(cursor_key, 0)
            idx = cur % len(pool_sorted)
            if advance_cursor:
                self._rr_cursors[cursor_key] = cur + 1

        rotated = pool_sorted[idx:] + pool_sorted[:idx]
        if unsat and sat:
            rotated.extend(self._order_least_busy(sat))
        return rotated

    def _order_weighted_priority(
        self,
        nodes: List[NodeRecord],
        cursor_key: str,
        *,
        advance_cursor: bool = True,
    ) -> List[NodeRecord]:
        """Strict highest-priority tier first, then deterministic Smooth Weighted Round-Robin."""
        unsat = [n for n in nodes if not self._is_node_capacity_saturated(n)]
        sat = [n for n in nodes if self._is_node_capacity_saturated(n)]
        active_pool = unsat if unsat else sat

        tiers: Dict[int, List[NodeRecord]] = {}
        for n in active_pool:
            tiers.setdefault(int(n.priority or 0), []).append(n)

        ordered: List[NodeRecord] = []
        for prio in sorted(tiers.keys(), reverse=True):
            tier_nodes = sorted(tiers[prio], key=lambda n: (n.created_at or "", n.id))
            if len(tier_nodes) == 1:
                ordered.append(tier_nodes[0])
                continue

            tier_key = f"{cursor_key}:p{prio}"
            with self._state_lock:
                cw = dict(self._swrr_weights.get(tier_key, {}))
                active_ids = {n.id for n in tier_nodes}
                cw = {nid: w for nid, w in cw.items() if nid in active_ids}
                total_w = 0
                for n in tier_nodes:
                    w = max(1, int(n.weight or 100))
                    total_w += w
                    cw[n.id] = cw.get(n.id, 0) + w

                best = max(
                    tier_nodes,
                    key=lambda n: (cw[n.id], int(n.weight or 100), n.id),
                )
                cw[best.id] -= total_w
                if advance_cursor:
                    self._swrr_weights[tier_key] = cw

            rest = sorted(
                (n for n in tier_nodes if n.id != best.id),
                key=lambda n: (-cw.get(n.id, 0), -int(n.weight or 100), n.id),
            )
            ordered.append(best)
            ordered.extend(rest)

        if unsat and sat:
            ordered.extend(self._order_least_busy(sat))
        return ordered

    def _order_fill_first(self, nodes: List[NodeRecord]) -> List[NodeRecord]:
        """Bin-pack onto the highest-priority active warm node up to max_concurrency before spilling."""
        unsat: List[NodeRecord] = []
        sat: List[NodeRecord] = []
        for n in nodes:
            if self._is_node_capacity_saturated(n, include_queue=True):
                sat.append(n)
            else:
                unsat.append(n)

        def _unsat_key(n: NodeRecord) -> Tuple[int, int, int, int, str]:
            load = self._node_effective_load(n)
            # Prefer highest priority tier, then already-active warm node (load > 0), then higher fill
            return (
                -int(n.priority or 0),
                0 if load > 0 else 1,
                -load,
                -int(n.weight or 100),
                n.id,
            )

        unsat.sort(key=_unsat_key)
        sat.sort(key=lambda n: (self._node_effective_load(n), -int(n.priority or 0), n.id))
        return unsat + sat

    def _order_sticky_session(
        self,
        nodes: List[NodeRecord],
        *,
        binding_key: str,
        advance_cursor: bool = True,
        mono_now: Optional[float] = None,
    ) -> List[NodeRecord]:
        """Hash session_key with TTL affinity and fallback-safe stickiness.

        When the bound primary node is temporarily unavailable (offline / open circuit / saturated),
        requests fail over cleanly to a backup WITHOUT overwriting the sticky binding so traffic
        automatically snaps back once the primary recovers within TTL.
        """
        try:
            ttl = max(10, int(self.db.get_settings().sticky_session_ttl_sec or 900))
        except Exception:
            ttl = 900

        now_m = time.monotonic() if mono_now is None else float(mono_now)
        lb_order = self._order_least_busy(nodes)
        unsat = [n for n in nodes if not self._is_node_capacity_saturated(n)]
        by_id = {n.id: n for n in nodes}
        unsat_ids = {n.id for n in unsat}

        with self._state_lock:
            existing = self._sticky_bindings.get(binding_key)
            if existing is not None:
                bound_id, exp_m = existing
                if exp_m <= now_m:
                    self._sticky_bindings.pop(binding_key, None)
                    existing = None

        if existing is not None:
            bound_id, _ = existing
            if bound_id in unsat_ids:
                # Primary is healthy and has capacity -> pin primary first and refresh TTL
                if advance_cursor:
                    with self._state_lock:
                        self._sticky_bindings[binding_key] = (bound_id, now_m + ttl)
                primary = by_id[bound_id]
                return [primary] + [n for n in lb_order if n.id != bound_id]

            # Fallback-safe: if bound node still exists in DB (just offline/open/busy), preserve binding!
            if self.db.get_node(bound_id) is not None:
                return lb_order

            # Bound node was permanently deleted -> clear stale binding and pick a new primary
            with self._state_lock:
                self._sticky_bindings.pop(binding_key, None)

        pool = sorted(unsat if unsat else nodes, key=lambda n: (-int(n.priority or 0), n.id))
        if not pool:
            return []
        digest = hashlib.sha256(binding_key.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:8], "big") % len(pool)
        chosen = pool[idx]
        if advance_cursor:
            with self._state_lock:
                self._sticky_bindings[binding_key] = (chosen.id, now_m + ttl)
        return [chosen] + [n for n in lb_order if n.id != chosen.id]

    def get_sticky_binding(
        self,
        model: str,
        session_key: str,
        *,
        group_id: Optional[str] = None,
    ) -> Optional[str]:
        """Inspect currently bound primary node_id for a sticky session key (if unexpired)."""
        resolved = self.resolve_model_alias(model)
        bkey = f"{group_id or 'all'}:{resolved}:{session_key.strip()}"
        now_m = time.monotonic()
        with self._state_lock:
            entry = self._sticky_bindings.get(bkey)
            if not entry:
                return None
            node_id, exp_m = entry
            if exp_m <= now_m:
                self._sticky_bindings.pop(bkey, None)
                return None
            return node_id

    def clear_sticky_sessions(self) -> None:
        with self._state_lock:
            self._sticky_bindings.clear()

    def select_candidates(
        self,
        model: str,
        *,
        strategy: Optional[str] = None,
        group_id: Optional[str] = None,
        session_key: Optional[str] = None,
        api_key_id: Optional[str] = None,
        now: Optional[datetime] = None,
        advance_cursor: bool = True,
    ) -> List[NodeRecord]:
        """Return healthy, circuit-eligible online nodes for `model` ordered by active strategy."""
        effective_model = self.resolve_model_alias(model)
        eff_strategy, eff_group = self._resolve_strategy_and_group(
            strategy=strategy,
            group_id=group_id,
            api_key_id=api_key_id,
        )

        all_nodes = self.db.list_nodes(group_id=eff_group if (eff_group and eff_group != "default") else None)
        eligible: List[NodeRecord] = []
        for n in all_nodes:
            if n.status != "online" or not n.public_url:
                continue
            if not (self.node_supports_model(n, effective_model) or self.node_supports_model(n, model)):
                continue

            cstate = self._evaluate_node_circuit(n, now=now)
            if cstate == "open":
                continue
            if cstate == "half_open":
                with self._state_lock:
                    if n.id in self._half_open_probing:
                        continue
                # Reflect transitioned state on returned model copy
                n = n.model_copy(update={"circuit_state": "half_open"})
            eligible.append(n)

        if not eligible:
            return []

        cursor_key = f"{eff_group or 'all'}:{effective_model.lower()}"

        if eff_strategy == "round-robin":
            return self._order_round_robin(eligible, cursor_key, advance_cursor=advance_cursor)
        if eff_strategy == "weighted-priority":
            return self._order_weighted_priority(eligible, cursor_key, advance_cursor=advance_cursor)
        if eff_strategy == "fill-first":
            return self._order_fill_first(eligible)
        if eff_strategy == "sticky-session":
            eff_sess = (session_key or "").strip()
            if not eff_sess and api_key_id:
                eff_sess = f"{api_key_id}:{effective_model.lower()}"
            if eff_sess:
                bkey = f"{eff_group or 'all'}:{effective_model}:{eff_sess}"
                return self._order_sticky_session(
                    eligible,
                    binding_key=bkey,
                    advance_cursor=advance_cursor,
                )
        return self._order_least_busy(eligible)

    # ------------------------------------------------------------------
    # Wake-on-Demand & No-Online-Node Error Construction
    # ------------------------------------------------------------------

    def _find_wakeable_node(
        self,
        model: str,
        *,
        group_id: Optional[str] = None,
    ) -> Optional[NodeRecord]:
        effective_model = self.resolve_model_alias(model)
        rec_recipe, _ = _safe_recipe_lookup(effective_model)
        nodes = self.db.list_nodes(group_id=group_id if (group_id and group_id != "default") else None)

        waking_in_progress: List[NodeRecord] = []
        stopped_wakeable: List[NodeRecord] = []
        for n in nodes:
            if n.source != "colab" or not n.wake_on_demand:
                continue
            matches = (
                self.node_supports_model(n, effective_model)
                or self.node_supports_model(n, model)
                or (rec_recipe is not None and n.recipe_id == rec_recipe)
            )
            if not matches:
                continue
            if n.status in ("provisioning", "installing", "downloading", "starting"):
                waking_in_progress.append(n)
            elif n.status in ("stopped", "offline"):
                stopped_wakeable.append(n)

        if waking_in_progress:
            waking_in_progress.sort(key=lambda n: (-int(n.priority or 0), n.id))
            return waking_in_progress[0]
        if stopped_wakeable:
            stopped_wakeable.sort(key=lambda n: (-int(n.priority or 0), n.id))
            return stopped_wakeable[0]
        return None

    def raise_no_online_node(
        self,
        model: str,
        *,
        group_id: Optional[str] = None,
        trigger_wake: bool = True,
    ) -> NoOnlineNodeError:
        """Build `NodeWakingError` (starting wake-on-demand deploy) or `NoOnlineNodeError`."""
        effective_model = self.resolve_model_alias(model)
        rec_recipe, rec_gpu = _safe_recipe_lookup(effective_model)
        all_nodes = self.db.list_nodes(group_id=group_id if (group_id and group_id != "default") else None)
        stopped_count = sum(
            1
            for n in all_nodes
            if n.status != "online"
            and (
                self.node_supports_model(n, effective_model)
                or self.node_supports_model(n, model)
                or (rec_recipe and n.recipe_id == rec_recipe)
            )
        )

        if trigger_wake:
            wake_node = self._find_wakeable_node(model, group_id=group_id)
            if wake_node is not None:
                retry_after = 90 if wake_node.status in ("provisioning", "installing", "downloading", "starting") else 120
                if wake_node.status in ("stopped", "offline"):
                    try:
                        from colab2api.colab_manager import get_colab_manager

                        mgr = get_colab_manager()
                        mgr.start_deploy_task(wake_node.id)
                    except RuntimeError:
                        # No running asyncio loop (e.g. sync unit test calling select_node directly)
                        pass
                    except Exception as exc:
                        logger.warning("Wake-on-demand trigger failed for node %s: %s", wake_node.id, exc)
                return NodeWakingError(
                    model,
                    waking_node_id=wake_node.id,
                    waking_node_name=wake_node.name,
                    retry_after=retry_after,
                    recommended_recipe=rec_recipe,
                    recommended_gpu=rec_gpu,
                    stopped_nodes_count=max(1, stopped_count),
                )

        return NoOnlineNodeError(
            model,
            recommended_recipe=rec_recipe,
            recommended_gpu=rec_gpu,
            stopped_nodes_count=stopped_count,
        )

    def select_node(
        self,
        model: str,
        *,
        strategy: Optional[str] = None,
        group_id: Optional[str] = None,
        session_key: Optional[str] = None,
        api_key_id: Optional[str] = None,
    ) -> NodeRecord:
        candidates = self.select_candidates(
            model,
            strategy=strategy,
            group_id=group_id,
            session_key=session_key,
            api_key_id=api_key_id,
        )
        if not candidates:
            raise self.raise_no_online_node(model, group_id=group_id)
        return candidates[0]

    async def execute_with_failover(
        self,
        model: str,
        fn: Callable[[NodeRecord], Awaitable[T]],
        *,
        strategy: Optional[str] = None,
        group_id: Optional[str] = None,
        session_key: Optional[str] = None,
        api_key_id: Optional[str] = None,
    ) -> Tuple[NodeRecord, T]:
        """Execute an async upstream call with concurrency slots, circuit breaker & failover."""
        candidates = self.select_candidates(
            model,
            strategy=strategy,
            group_id=group_id,
            session_key=session_key,
            api_key_id=api_key_id,
        )
        if not candidates:
            raise self.raise_no_online_node(model, group_id=group_id)

        last_err: Optional[Exception] = None
        last_slot_err: Optional[ConcurrencyLimitError] = None

        for node in candidates:
            claimed_half_open = False
            if (node.circuit_state or "").lower() == "half_open":
                if not self._claim_half_open_probe(node.id):
                    continue
                claimed_half_open = True

            try:
                try:
                    eff_cap = self.effective_node_concurrency(node)
                    slot_cm = self.rate_limiter.acquire_node_slot(node.id, eff_cap)
                    async with slot_cm:
                        self.db.touch_node_used(node.id)
                        try:
                            res = await fn(node)
                            self.record_node_success(node.id)
                            claimed_half_open = False
                            return node, res
                        except (httpx.HTTPError, aiohttp.ClientError, RuntimeError, TimeoutError, OSError) as exc:
                            self.record_node_failure(node.id, str(exc), from_health_check=False)
                            claimed_half_open = False
                            last_err = exc
                            continue
                except ConcurrencyLimitError as slot_exc:
                    last_slot_err = slot_exc
                    continue
            finally:
                if claimed_half_open:
                    self._release_half_open_probe(node.id)

        if last_err is not None:
            raise last_err
        if last_slot_err is not None:
            raise last_slot_err
        raise self.raise_no_online_node(model, group_id=group_id)

    # ------------------------------------------------------------------
    # Qwen-Image-2.1 Image Generation & Editing (Synchronous HTTP)
    # ------------------------------------------------------------------

    async def generate_images(
        self,
        *,
        prompt: str,
        model: str = "qwen-image-2.1-turbo",
        size: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        seed: int = -1,
        n: int = 1,
        negative_prompt: str = "",
        cfg_scale: Optional[float] = None,
        api_key_id: Optional[str] = None,
        strategy: Optional[str] = None,
        group_id: Optional[str] = None,
        session_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Route image generation to an online Qwen-Image-2.1 node, save PNGs, and record job."""
        resolved_model = self.resolve_model_alias(model)
        if width is None or height is None:
            pw, ph = parse_size(size, 1024, 1024)
            width = width or pw
            height = height or ph
        if seed < 0:
            seed = int.from_bytes(os.urandom(4), "big") % (2**31 - 1)
        count = max(1, min(4, int(n)))
        eff_steps = steps if steps is not None else (8 if "turbo" in resolved_model.lower() else 40)

        t0 = time.perf_counter()
        job_id = uuid.uuid4().hex[:12]
        eff_dim_box: Dict[str, Any] = {"width": width, "height": height, "clamped": False}

        async def _call(node: NodeRecord) -> List[bytes]:
            upstream_model = self.resolve_model_alias(resolved_model, node_id=node.id)
            auth_token = (node.extra_config or {}).get("auth_token")
            cw, ch, _, was_clamped = clamp_generation_params_for_node(
                node,
                width=width,
                height=height,
            )
            eff_w = cw if cw is not None else width
            eff_h = ch if ch is not None else height
            eff_dim_box["width"] = eff_w
            eff_dim_box["height"] = eff_h
            eff_dim_box["clamped"] = was_clamped
            return await call_qwen_generate(
                node.public_url or "",
                prompt=prompt,
                model=upstream_model,
                width=eff_w,
                height=eff_h,
                steps=eff_steps,
                seed=seed,
                n=count,
                negative_prompt=negative_prompt,
                cfg_scale=cfg_scale,
                auth_token=auth_token,
                proxy_override=resolve_node_http_proxy(node, self.db),
                extra_config=node.extra_config,
            )

        node, raw_images = await self.execute_with_failover(
            resolved_model,
            _call,
            strategy=strategy,
            group_id=group_id,
            session_key=session_key,
            api_key_id=api_key_id,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        saved_files: List[Dict[str, Any]] = []
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        for idx, png_bytes in enumerate(raw_images):
            fname = f"{ts}_{job_id[:6]}_qwen_{idx + 1}.png"
            fpath = self.outputs_dir / fname
            fpath.write_bytes(png_bytes)
            media_url = f"/media/{fname}"
            saved_files.append(
                {
                    "filename": fname,
                    "media_url": media_url,
                    "bytes": png_bytes,
                    "file_size_mb": round(len(png_bytes) / (1024 * 1024), 3),
                }
            )

        first = saved_files[0]
        now_iso = utc_now_iso()
        meta: Dict[str, Any] = {"node_name": node.name, "n": len(saved_files)}
        if eff_dim_box["clamped"]:
            meta["vram_clamped"] = True
            meta["requested_width"] = width
            meta["requested_height"] = height
        if resolved_model != model:
            meta["requested_model"] = model
            meta["resolved_model"] = resolved_model

        job_rec = self.db.create_job(
            {
                "id": job_id,
                "job_type": "image",
                "model": resolved_model,
                "node_id": node.id,
                "api_key_id": api_key_id,
                "status": "completed",
                "stage": "图像生成完成",
                "prompt": prompt,
                "mode": "t2i",
                "width": eff_dim_box["width"],
                "height": eff_dim_box["height"],
                "step": eff_steps,
                "total_steps": eff_steps,
                "progress_pct": 100,
                "elapsed_sec": elapsed,
                "seed": seed,
                "filename": first["filename"],
                "output_url": first["media_url"],
                "image_urls": [f["media_url"] for f in saved_files],
                "file_size_mb": first["file_size_mb"],
                "meta": meta,
                "completed_at": now_iso,
            }
        )
        return {
            "job": job_rec,
            "node": node,
            "files": saved_files,
            "elapsed_sec": elapsed,
            "resolved_model": resolved_model,
        }

    async def edit_images(
        self,
        *,
        prompt: str,
        images: List[Tuple[str, bytes, str]],
        model: str = "qwen-image-edit-2.1",
        size: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        seed: int = -1,
        n: int = 1,
        cfg_scale: Optional[float] = None,
        api_key_id: Optional[str] = None,
        strategy: Optional[str] = None,
        group_id: Optional[str] = None,
        session_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Route image editing to an online Qwen-Image-2.1 node, save PNGs, and record job."""
        resolved_model = self.resolve_model_alias(model)
        if size and (width is None or height is None):
            pw, ph = parse_size(size, 1024, 1024)
            width = width or pw
            height = height or ph
        if seed < 0:
            seed = int.from_bytes(os.urandom(4), "big") % (2**31 - 1)
        count = max(1, min(4, int(n)))
        eff_steps = steps if steps is not None else (8 if "turbo" in resolved_model.lower() else 28)

        t0 = time.perf_counter()
        job_id = uuid.uuid4().hex[:12]
        eff_dim_box: Dict[str, Any] = {"width": width, "height": height, "clamped": False}

        async def _call(node: NodeRecord) -> List[bytes]:
            upstream_model = self.resolve_model_alias(resolved_model, node_id=node.id)
            auth_token = (node.extra_config or {}).get("auth_token")
            cw, ch, _, was_clamped = clamp_generation_params_for_node(
                node,
                width=width,
                height=height,
            )
            eff_dim_box["width"] = cw
            eff_dim_box["height"] = ch
            eff_dim_box["clamped"] = was_clamped
            return await call_qwen_edit(
                node.public_url or "",
                prompt=prompt,
                images=images,
                model=upstream_model,
                width=cw,
                height=ch,
                steps=eff_steps,
                seed=seed,
                n=count,
                cfg_scale=cfg_scale,
                auth_token=auth_token,
                proxy_override=resolve_node_http_proxy(node, self.db),
                extra_config=node.extra_config,
            )

        node, raw_images = await self.execute_with_failover(
            resolved_model,
            _call,
            strategy=strategy,
            group_id=group_id,
            session_key=session_key,
            api_key_id=api_key_id,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        saved_files: List[Dict[str, Any]] = []
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        for idx, png_bytes in enumerate(raw_images):
            fname = f"{ts}_{job_id[:6]}_edit_{idx + 1}.png"
            fpath = self.outputs_dir / fname
            fpath.write_bytes(png_bytes)
            media_url = f"/media/{fname}"
            saved_files.append(
                {
                    "filename": fname,
                    "media_url": media_url,
                    "bytes": png_bytes,
                    "file_size_mb": round(len(png_bytes) / (1024 * 1024), 3),
                }
            )

        first = saved_files[0]
        now_iso = utc_now_iso()
        meta: Dict[str, Any] = {"node_name": node.name, "input_images": len(images)}
        if eff_dim_box["clamped"]:
            meta["vram_clamped"] = True
        if resolved_model != model:
            meta["requested_model"] = model
            meta["resolved_model"] = resolved_model

        job_rec = self.db.create_job(
            {
                "id": job_id,
                "job_type": "image_edit",
                "model": resolved_model,
                "node_id": node.id,
                "api_key_id": api_key_id,
                "status": "completed",
                "stage": "图像编辑完成",
                "prompt": prompt,
                "mode": "i2i",
                "width": eff_dim_box["width"] or 1024,
                "height": eff_dim_box["height"] or 1024,
                "step": eff_steps,
                "total_steps": eff_steps,
                "progress_pct": 100,
                "elapsed_sec": elapsed,
                "seed": seed,
                "filename": first["filename"],
                "output_url": first["media_url"],
                "image_urls": [f["media_url"] for f in saved_files],
                "file_size_mb": first["file_size_mb"],
                "meta": meta,
                "completed_at": now_iso,
            }
        )
        return {
            "job": job_rec,
            "node": node,
            "files": saved_files,
            "elapsed_sec": elapsed,
            "resolved_model": resolved_model,
        }

    # ------------------------------------------------------------------
    # MiniMax-H3 Async Video Generation (ComfyUI + WebSocket Tracking)
    # ------------------------------------------------------------------

    async def start_video_job(
        self,
        *,
        prompt: str,
        model: str = "minimax-h3",
        mode: str = "t2v",
        precision: Optional[str] = None,
        speed: Optional[str] = None,
        width: int = 1344,
        height: int = 768,
        duration: float = 5.0,
        frames: Optional[int] = None,
        fps: int = 16,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        negative_prompt: str = "",
        seed: int = -1,
        first_frame: Optional[Tuple[str, bytes, str]] = None,
        last_frame: Optional[Tuple[str, bytes, str]] = None,
        api_key_id: Optional[str] = None,
        strategy: Optional[str] = None,
        group_id: Optional[str] = None,
        session_key: Optional[str] = None,
    ) -> Tuple[JobRecord, NodeRecord]:
        """Route & start an async video job (ComfyUI MiniMax-H3 OR Hub Diffusers `video_http`)."""
        resolved_model = self.resolve_model_alias(model)
        candidates = self.select_candidates(
            resolved_model,
            strategy=strategy,
            group_id=group_id,
            session_key=session_key,
            api_key_id=api_key_id,
        )
        if not candidates:
            raise self.raise_no_online_node(model, group_id=group_id)

        node = candidates[0]
        is_video_http = (node.backend_type or "").lower() == "video_http"
        eff_precision, eff_speed = _resolve_h3_options(resolved_model, precision, speed)
        dur = max(1.0, min(15.0, float(duration)))
        eff_fps = max(8, min(30, int(fps or 16)))

        if is_video_http:
            w = max(256, min(1280, round(int(width) / 16) * 16))
            h = max(256, min(1280, round(int(height) / 16) * 16))
            raw_frames = int(frames) if frames is not None else max(9, round(dur * eff_fps) + 1)
            cw, ch, cf, was_clamped = clamp_generation_params_for_node(
                node,
                width=w,
                height=h,
                frames=raw_frames,
            )
            w = cw if cw is not None else w
            h = ch if ch is not None else h
            eff_frames = cf if cf is not None else raw_frames
            total_steps = max(4, min(80, int(steps))) if steps is not None else 30
        else:
            w = max(320, min(1344, round(int(width) / 32) * 32))
            h = max(320, min(1344, round(int(height) / 32) * 32))
            eff_frames = int(frames) if frames is not None else snap_h3_frames(dur)
            cw, ch, cf, was_clamped = clamp_generation_params_for_node(
                node,
                width=w,
                height=h,
                frames=eff_frames,
            )
            w = cw if cw is not None else w
            h = ch if ch is not None else h
            eff_frames = cf if cf is not None else eff_frames
            total_steps = 4 if eff_speed == "turbo_4" else (8 if eff_speed == "turbo_8" else 20)

        if seed < 0:
            seed = int.from_bytes(os.urandom(6), "big") % (2**31 - 1 if is_video_http else 2**50)

        job_id = uuid.uuid4().hex[:12]
        self.db.touch_node_used(node.id)
        meta: Dict[str, Any] = {
            "node_name": node.name,
            "backend_type": node.backend_type,
        }
        if was_clamped:
            meta["vram_clamped"] = True
        if resolved_model != model:
            meta["requested_model"] = model
            meta["resolved_model"] = resolved_model

        job_rec = self.db.create_job(
            {
                "id": job_id,
                "job_type": "video",
                "model": resolved_model,
                "node_id": node.id,
                "api_key_id": api_key_id,
                "status": "queued",
                "stage": "准备任务",
                "prompt": prompt.strip(),
                "mode": mode,
                "precision": eff_precision,
                "speed": eff_speed,
                "width": w,
                "height": h,
                "duration": dur,
                "frames": eff_frames,
                "step": 0,
                "total_steps": total_steps,
                "progress_pct": 0,
                "seed": seed,
                "meta": meta,
            }
        )

        live_state = job_rec.model_dump()
        live_state["job_id"] = job_id
        live_state["ws_connected"] = False
        self._live_jobs[job_id] = live_state

        task = asyncio.create_task(
            self._run_video_job_task(
                job_id=job_id,
                candidates=candidates,
                resolved_model=resolved_model,
                prompt=prompt.strip(),
                mode=mode,
                precision=eff_precision,
                speed=eff_speed,
                width=w,
                height=h,
                duration=dur,
                frames=eff_frames,
                fps=eff_fps,
                steps=steps,
                cfg_scale=cfg_scale,
                negative_prompt=negative_prompt,
                seed=seed,
                first_frame=first_frame,
                last_frame=last_frame,
                api_key_id=api_key_id,
            )
        )
        self._job_tasks[job_id] = task
        return job_rec, node

    def _refund_job_quota_once(self, job_id: str, api_key_id: Optional[str]) -> bool:
        if not api_key_id:
            return False
        job = self.db.get_job(job_id)
        if not job:
            return False
        meta = dict(job.meta or {})
        if meta.get("quota_refunded"):
            return False
        self.db.refund_api_key_quota(api_key_id, 1)
        meta["quota_refunded"] = True
        self.db.update_job(job_id, meta=meta)
        return True

    async def _run_video_job_task(
        self,
        *,
        job_id: str,
        candidates: List[NodeRecord],
        resolved_model: str = "minimax-h3",
        prompt: str,
        mode: str,
        precision: str,
        speed: str,
        width: int,
        height: int,
        duration: float,
        frames: int,
        fps: int = 16,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        negative_prompt: str = "",
        seed: int,
        first_frame: Optional[Tuple[str, bytes, str]],
        last_frame: Optional[Tuple[str, bytes, str]],
        api_key_id: Optional[str] = None,
    ) -> None:
        started_at = time.time()
        client_id = uuid.uuid4().hex
        live = self._live_jobs.setdefault(job_id, {"id": job_id, "job_id": job_id})
        active_node: Optional[NodeRecord] = None
        active_backend = "comfyui"
        active_slot_held = False
        active_half_open_held = False
        last_db_sync = 0.0

        def _apply_progress(patch: Dict[str, Any], force_db: bool = False) -> None:
            nonlocal last_db_sync
            live.update(patch)
            live["elapsed_sec"] = round(time.time() - started_at, 1)
            now = time.time()
            if force_db or (now - last_db_sync >= 1.2):
                last_db_sync = now
                db_fields = {
                    k: v
                    for k, v in live.items()
                    if k
                    in {
                        "status",
                        "stage",
                        "node_id",
                        "width",
                        "height",
                        "frames",
                        "step",
                        "total_steps",
                        "progress_pct",
                        "sec_per_step",
                        "eta_sec",
                        "elapsed_sec",
                        "prompt_id",
                        "error",
                    }
                }
                self.db.update_job(job_id, **db_fields)

        try:
            prompt_id: Optional[str] = None
            graph_classes: Dict[str, str] = dict(DEFAULT_GRAPH_CLASSES)
            eff_steps = int(live.get("total_steps") or 8)
            eff_fps = max(8, min(30, int(fps or 16)))
            eff_frames = int(frames)
            submit_err: Optional[Exception] = None

            # Failover on submission (ComfyUI OR Hub `video_http`) with circuit breaker + node slots
            for node in candidates:
                base_url = (node.public_url or "").rstrip("/")
                auth_token = (node.extra_config or {}).get("auth_token")
                node_btype = (node.backend_type or "comfyui").strip().lower()
                claimed_ho = False
                if (node.circuit_state or "").lower() == "half_open":
                    if not self._claim_half_open_probe(node.id):
                        continue
                    claimed_ho = True

                eff_cap = self.effective_node_concurrency(node)
                if not self.rate_limiter.try_acquire_node_slot(node.id, eff_cap):
                    if claimed_ho:
                        self._release_half_open_probe(node.id)
                    submit_err = ConcurrencyLimitError(
                        f"Node '{node.id}' concurrency saturated",
                        scope="node",
                        target_id=node.id,
                        limit=eff_cap,
                        in_flight=self.rate_limiter.get_node_in_flight(node.id),
                    )
                    continue

                try:
                    cand_w, cand_h, cand_f, _ = clamp_generation_params_for_node(
                        node,
                        width=width,
                        height=height,
                        frames=frames,
                    )
                    eff_w = cand_w if cand_w is not None else width
                    eff_h = cand_h if cand_h is not None else height
                    eff_f = cand_f if cand_f is not None else frames

                    if node_btype == "video_http":
                        upstream_model = self.resolve_model_alias(resolved_model, node_id=node.id)
                        _apply_progress(
                            {
                                "status": "running",
                                "stage": f"提交视频任务到 {node.name}",
                                "node_id": node.id,
                                "width": eff_w,
                                "height": eff_h,
                                "frames": eff_f,
                            },
                            force_db=True,
                        )
                        start_res = await call_video_http_start(
                            base_url,
                            prompt=prompt,
                            model=upstream_model,
                            width=eff_w,
                            height=eff_h,
                            frames=eff_f,
                            duration=duration,
                            fps=eff_fps,
                            steps=steps,
                            cfg_scale=cfg_scale,
                            seed=seed,
                            negative_prompt=negative_prompt,
                            first_frame=first_frame,
                            auth_token=auth_token,
                            proxy_override=resolve_node_http_proxy(node, self.db),
                            extra_config=node.extra_config,
                        )
                        prompt_id = str(start_res["job_id"])
                        eff_steps = int(start_res.get("steps") or steps or eff_steps or 30)
                        eff_fps = int(start_res.get("fps") or eff_fps or 16)
                        eff_frames = int(start_res.get("frames") or eff_f)
                        active_node = node
                        active_backend = "video_http"
                        active_slot_held = True
                        active_half_open_held = claimed_ho
                        self.db.touch_node_used(node.id)
                        _apply_progress(
                            {
                                "prompt_id": prompt_id,
                                "width": int(start_res.get("width") or eff_w),
                                "height": int(start_res.get("height") or eff_h),
                                "frames": eff_frames,
                                "total_steps": eff_steps,
                                "stage": str(start_res.get("stage") or "排队中 · 等待视频引擎开始采样"),
                            },
                            force_db=True,
                        )
                        break

                    first_name: Optional[str] = None
                    last_name: Optional[str] = None
                    if first_frame or last_frame:
                        _apply_progress(
                            {
                                "status": "uploading",
                                "stage": f"上传参考关键帧到 {node.name}",
                                "node_id": node.id,
                            },
                            force_db=True,
                        )
                        if first_frame:
                            fn, raw, ct = first_frame
                            first_name = await upload_image_to_comfy(
                                base_url,
                                f"{job_id}_first_{fn}",
                                raw,
                                ct,
                                auth_token=auth_token,
                                proxy_override=resolve_node_http_proxy(node, self.db),
                                extra_config=node.extra_config,
                            )
                        if last_frame:
                            fn, raw, ct = last_frame
                            last_name = await upload_image_to_comfy(
                                base_url,
                                f"{job_id}_last_{fn}",
                                raw,
                                ct,
                                auth_token=auth_token,
                                proxy_override=resolve_node_http_proxy(node, self.db),
                                extra_config=node.extra_config,
                            )

                    graph, eff_steps = build_minimax_h3_graph(
                        prompt=prompt,
                        precision=precision,
                        speed=speed,
                        width=eff_w,
                        height=eff_h,
                        frames=eff_f,
                        seed=seed,
                        first_frame_name=first_name,
                        last_frame_name=last_name,
                        prefix=f"video/h3_{job_id[:8]}",
                    )
                    eff_frames = eff_f
                    graph_classes = {nid: n["class_type"] for nid, n in graph.items()}
                    _apply_progress(
                        {
                            "status": "running",
                            "stage": f"提交任务到 {node.name}",
                            "node_id": node.id,
                            "total_steps": eff_steps,
                        },
                        force_db=True,
                    )
                    prompt_id = await submit_comfy_prompt(
                        base_url,
                        graph,
                        client_id,
                        auth_token=auth_token,
                        proxy_override=resolve_node_http_proxy(node, self.db),
                        extra_config=node.extra_config,
                    )
                    active_node = node
                    active_backend = "comfyui"
                    active_slot_held = True
                    active_half_open_held = claimed_ho
                    self.db.touch_node_used(node.id)
                    _apply_progress(
                        {
                            "prompt_id": prompt_id,
                            "stage": "排队中 · 等待模型开始采样",
                        },
                        force_db=True,
                    )
                    break
                except Exception as exc:
                    self.rate_limiter.release_node_slot(node.id)
                    if claimed_ho:
                        self._release_half_open_probe(node.id)
                    self.record_node_failure(node.id, str(exc), from_health_check=False)
                    submit_err = exc
                    continue

            if active_node is None or prompt_id is None:
                raise submit_err or RuntimeError("无法提交任务到任何在线视频节点")

            base_url = (active_node.public_url or "").rstrip("/")
            auth_token = (active_node.extra_config or {}).get("auth_token")

            if active_backend == "video_http":
                poll_interval = 0.2 if is_local_url(base_url) else 1.5
                last_poll: Dict[str, Any] = {}
                while True:
                    poll_res = await call_video_http_poll(
                        base_url,
                        prompt_id,
                        auth_token=auth_token,
                        proxy_override=resolve_node_http_proxy(active_node, self.db),
                        extra_config=active_node.extra_config,
                    )
                    last_poll = poll_res
                    rem_status = str(poll_res.get("status") or "running").strip().lower()
                    rem_step = int(poll_res.get("step") or 0)
                    rem_total = int(poll_res.get("total_steps") or eff_steps or 1)
                    rem_pct = int(poll_res.get("progress_pct") or 0)
                    rem_stage = str(poll_res.get("stage") or rem_status)
                    _apply_progress(
                        {
                            "status": "running" if rem_status in ("queued", "running") else rem_status,
                            "stage": rem_stage,
                            "step": rem_step,
                            "total_steps": rem_total,
                            "progress_pct": min(97, rem_pct) if rem_status != "completed" else 98,
                            "eta_sec": poll_res.get("eta_sec"),
                        },
                        force_db=False,
                    )
                    if rem_status == "completed":
                        eff_steps = rem_total
                        eff_frames = int(poll_res.get("frames") or eff_frames)
                        eff_fps = int(poll_res.get("fps") or eff_fps or 16)
                        break
                    if rem_status == "failed":
                        raise RuntimeError(str(poll_res.get("error") or "Hub 视频推理失败"))
                    if rem_status == "cancelled":
                        raise RuntimeError("任务已被用户中断")
                    await asyncio.sleep(poll_interval)

                _apply_progress(
                    {
                        "status": "downloading",
                        "stage": "回传视频成片到本地媒体库",
                        "progress_pct": 98,
                        "eta_sec": None,
                    },
                    force_db=True,
                )
                video_bytes = await call_video_http_download(
                    base_url,
                    prompt_id,
                    auth_token=auth_token,
                    proxy_override=resolve_node_http_proxy(active_node, self.db),
                    extra_config=active_node.extra_config,
                )
                local_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{job_id[:6]}_hubvid_{eff_steps}s.mp4"
                local_path = self.outputs_dir / local_name
                local_path.write_bytes(video_bytes)

                elapsed = round(time.time() - started_at, 1)
                actual_dur = round(float(eff_frames) / float(max(1, eff_fps)), 2)
                file_size_mb = round(len(video_bytes) / (1024 * 1024), 2)
                media_url = f"/media/{local_name}"
                done_iso = utc_now_iso()

                final_fields = {
                    "status": "completed",
                    "stage": "成片已就绪",
                    "width": int(last_poll.get("width") or live.get("width") or width),
                    "height": int(last_poll.get("height") or live.get("height") or height),
                    "frames": eff_frames,
                    "step": eff_steps,
                    "total_steps": eff_steps,
                    "progress_pct": 100,
                    "eta_sec": 0.0,
                    "elapsed_sec": elapsed,
                    "duration": actual_dur,
                    "filename": local_name,
                    "output_url": media_url,
                    "video_url": media_url,
                    "file_size_mb": file_size_mb,
                    "error": None,
                    "completed_at": done_iso,
                }
                live.update(final_fields)
                self.db.update_job(job_id, **final_fields)
                self.record_node_success(active_node.id)
                active_half_open_held = False
            else:
                result = await monitor_comfy_job(
                    base_url=base_url,
                    prompt_id=prompt_id,
                    client_id=client_id,
                    graph_classes=graph_classes,
                    total_steps=eff_steps,
                    started_at=started_at,
                    on_progress=lambda p: _apply_progress(p, force_db=False),
                    auth_token=auth_token,
                    proxy_override=resolve_node_http_proxy(active_node, self.db),
                    extra_config=active_node.extra_config,
                )

                video_bytes = result["bytes"]
                output_meta: Dict[str, Any] = result.get("output_meta") or {}
                local_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{job_id[:6]}_{precision}_{eff_steps}s.mp4"
                local_path = self.outputs_dir / local_name
                local_path.write_bytes(video_bytes)

                elapsed = round(time.time() - started_at, 1)
                meta_info = output_meta.get("metadata") or {}
                actual_dur = round(float(meta_info.get("duration", eff_frames / 24.0)), 2)
                file_size_mb = round(len(video_bytes) / (1024 * 1024), 2)
                media_url = f"/media/{local_name}"
                done_iso = utc_now_iso()

                final_fields = {
                    "status": "completed",
                    "stage": "成片已就绪",
                    "step": eff_steps,
                    "total_steps": eff_steps,
                    "progress_pct": 100,
                    "eta_sec": 0.0,
                    "elapsed_sec": elapsed,
                    "duration": actual_dur,
                    "filename": local_name,
                    "output_url": media_url,
                    "video_url": media_url,
                    "file_size_mb": file_size_mb,
                    "error": None,
                    "completed_at": done_iso,
                }
                live.update(final_fields)
                self.db.update_job(job_id, **final_fields)
                self.record_node_success(active_node.id)
                active_half_open_held = False
        except asyncio.CancelledError:
            elapsed = round(time.time() - started_at, 1)
            live.update(
                {
                    "status": "cancelled",
                    "stage": "任务已取消",
                    "elapsed_sec": elapsed,
                }
            )
            self.db.update_job(
                job_id,
                status="cancelled",
                stage="任务已取消",
                elapsed_sec=elapsed,
            )
            self._refund_job_quota_once(job_id, api_key_id)
        except Exception as exc:
            elapsed = round(time.time() - started_at, 1)
            is_cancelled = live.get("status") == "cancelled" or "中断" in str(exc)
            final_status = "cancelled" if is_cancelled else "failed"
            final_stage = "任务已中断" if is_cancelled else "执行失败"
            if not is_cancelled and active_node is not None:
                self.record_node_failure(active_node.id, str(exc), from_health_check=False)
                active_half_open_held = False

            live.update(
                {
                    "status": final_status,
                    "stage": final_stage,
                    "error": str(exc),
                    "elapsed_sec": elapsed,
                }
            )
            self.db.update_job(
                job_id,
                status=final_status,
                stage=final_stage,
                error=str(exc),
                elapsed_sec=elapsed,
            )
            self._refund_job_quota_once(job_id, api_key_id)
            if final_status == "failed":
                self.webhooks.fire_event(
                    "task_failed",
                    f"视频生成任务失败: {job_id}",
                    {
                        "job_id": job_id,
                        "node_id": active_node.id if active_node else None,
                        "error": str(exc)[:300],
                        "elapsed_sec": elapsed,
                    },
                )
        finally:
            if active_node is not None and active_slot_held:
                self.rate_limiter.release_node_slot(active_node.id)
            if active_node is not None and active_half_open_held:
                self._release_half_open_probe(active_node.id)
            self._job_tasks.pop(job_id, None)

    def get_job_view(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return merged live in-memory telemetry + persisted SQLite job fields."""
        rec = self.db.get_job(job_id)
        live = self._live_jobs.get(job_id)
        if rec is None and live is None:
            return None
        base = rec.model_dump() if rec is not None else {}
        if live is not None:
            if base.get("status") in (None, "queued", "uploading", "running", "downloading"):
                base.update(live)
            else:
                base.setdefault("ws_connected", live.get("ws_connected", False))
        base["job_id"] = base.get("id", job_id)
        return base

    def list_jobs_view(
        self,
        *,
        job_type: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        items = self.db.list_jobs(job_type=job_type, status=status, limit=limit, offset=offset)
        out: List[Dict[str, Any]] = []
        for rec in items:
            merged = rec.model_dump()
            live = self._live_jobs.get(rec.id)
            if live and rec.status in ("queued", "uploading", "running", "downloading"):
                merged.update(live)
            merged["job_id"] = rec.id
            out.append(merged)
        return out

    async def cancel_video_job(self, job_id: str) -> Dict[str, Any]:
        """Interrupt an active video generation job on its target ComfyUI node."""
        rec = self.db.get_job(job_id)
        if not rec:
            raise KeyError(f"Job '{job_id}' not found")

        interrupted_remote = False
        if rec.node_id:
            node = self.db.get_node(rec.node_id)
            if node and node.public_url and node.backend_type == "comfyui":
                auth_token = (node.extra_config or {}).get("auth_token")
                try:
                    interrupted_remote = await interrupt_comfy(
                        node.public_url,
                        auth_token=auth_token,
                        proxy_override=resolve_node_http_proxy(node, self.db),
                        extra_config=node.extra_config,
                    )
                except Exception:
                    interrupted_remote = False
            elif node and node.public_url and node.backend_type == "video_http":
                auth_token = (node.extra_config or {}).get("auth_token")
                remote_job_id = rec.prompt_id or (self._live_jobs.get(job_id) or {}).get("prompt_id")
                if remote_job_id:
                    try:
                        interrupted_remote = await call_video_http_cancel(
                            node.public_url,
                            str(remote_job_id),
                            auth_token=auth_token,
                            proxy_override=resolve_node_http_proxy(node, self.db),
                            extra_config=node.extra_config,
                        )
                    except Exception:
                        interrupted_remote = False

        if job_id in self._live_jobs:
            self._live_jobs[job_id]["status"] = "cancelled"
            self._live_jobs[job_id]["stage"] = "任务已取消"

        task = self._job_tasks.get(job_id)
        if task and not task.done():
            task.cancel()

        self.db.update_job(job_id, status="cancelled", stage="任务已取消")
        if rec.status in ("queued", "uploading", "running", "downloading"):
            self._refund_job_quota_once(job_id, rec.api_key_id)

        return {
            "ok": True,
            "id": job_id,
            "job_id": job_id,
            "status": "cancelled",
            "interrupted_remote": interrupted_remote,
        }

    # ------------------------------------------------------------------
    # Async Task Queue & Batch Manager (backed by `tasks` table)
    # ------------------------------------------------------------------

    def submit_task(
        self,
        *,
        task_type: str,
        model: str,
        payload: Dict[str, Any],
        batch_id: Optional[str] = None,
        priority: int = 10,
        max_retries: int = 2,
        api_key_id: Optional[str] = None,
    ) -> TaskRecord:
        rec = self.db.create_task(
            TaskCreate(
                task_type=task_type,
                model=model,
                payload=payload,
                batch_id=batch_id,
                priority=priority,
                max_retries=max(0, int(max_retries)),
                api_key_id=api_key_id,
            )
        )
        self._signal_task_wakeup()
        return rec

    def submit_batch_tasks(
        self,
        req: Union[BatchTaskCreate, Dict[str, Any]],
        *,
        api_key_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist a batch of async image/video generation tasks and wake workers."""
        parsed = req if isinstance(req, BatchTaskCreate) else BatchTaskCreate.model_validate(req)
        batch_id = parsed.batch_id or f"batch-{uuid.uuid4().hex[:8]}"
        eff_key_id = api_key_id or parsed.api_key_id
        shared_params = dict(parsed.params or {})

        normalized_items: List[BatchTaskItem] = []
        for p in parsed.prompts or []:
            text = str(p or "").strip()
            if text:
                normalized_items.append(BatchTaskItem(prompt=text))
        for item in parsed.items or []:
            if item.prompt and item.prompt.strip():
                normalized_items.append(item)

        if not normalized_items:
            raise ValueError("At least one non-empty prompt or task item is required")

        created: List[TaskRecord] = []
        for item in normalized_items:
            item_type = (item.task_type or parsed.task_type or "image").strip().lower()
            item_model = (item.model or parsed.model or "qwen-image-2.1-turbo").strip()
            payload = dict(shared_params)
            for field_name in (
                "width",
                "height",
                "size",
                "steps",
                "seed",
                "n",
                "negative_prompt",
                "cfg_scale",
                "mode",
                "precision",
                "speed",
                "duration",
            ):
                val = getattr(item, field_name, None)
                if val is not None:
                    payload[field_name] = val
            if item.extra:
                payload.update(item.extra)
            payload["prompt"] = item.prompt.strip()

            task_rec = self.db.create_task(
                TaskCreate(
                    task_type=item_type,
                    model=item_model,
                    payload=payload,
                    batch_id=batch_id,
                    priority=item.priority if item.priority is not None else parsed.priority,
                    max_retries=item.max_retries if item.max_retries is not None else parsed.max_retries,
                    api_key_id=eff_key_id,
                )
            )
            created.append(task_rec)

        self._signal_task_wakeup()
        return {
            "ok": True,
            "batch_id": batch_id,
            "count": len(created),
            "tasks": [t.model_dump() for t in created],
        }

    def retry_job_or_task(self, task_or_job_id: str) -> Dict[str, Any]:
        """Re-queue an existing task OR clone a failed/completed job into a fresh queued task."""
        task = self.db.get_task(task_or_job_id)
        if task is not None:
            updated = self.db.update_task(
                task.id,
                status="queued",
                retries=0,
                error=None,
                started_at=None,
                completed_at=None,
            )
            assert updated is not None
            self._signal_task_wakeup()
            return {
                "ok": True,
                "kind": "task",
                "id": updated.id,
                "task": updated.model_dump(),
            }

        job = self.db.get_job(task_or_job_id)
        if job is not None:
            payload: Dict[str, Any] = {
                "prompt": job.prompt,
                "width": job.width,
                "height": job.height,
                "seed": job.seed if job.seed is not None else -1,
                "mode": job.mode,
                "precision": job.precision,
                "speed": job.speed,
                "retry_of_job_id": job.id,
            }
            if job.duration is not None:
                payload["duration"] = job.duration
            new_task = self.submit_task(
                task_type=job.job_type if job.job_type in ("image", "video") else "image",
                model=job.model,
                payload=payload,
                api_key_id=job.api_key_id,
            )
            return {
                "ok": True,
                "kind": "job",
                "id": new_task.id,
                "source_job_id": job.id,
                "task": new_task.model_dump(),
            }

        raise KeyError(f"Task or job '{task_or_job_id}' not found")

    async def cancel_task(self, task_id: str) -> TaskRecord:
        task = self.db.get_task(task_id)
        if not task:
            raise KeyError(f"Task '{task_id}' not found")

        if task.job_id:
            with contextlib.suppress(Exception):
                await self.cancel_video_job(task.job_id)

        updated = self.db.update_task(
            task.id,
            status="cancelled",
            completed_at=utc_now_iso(),
            error="Cancelled by operator",
        )
        assert updated is not None
        return updated

    async def process_task(self, task: TaskRecord) -> TaskRecord:
        """Execute one claimed task with automatic retry (`max_retries`), refund & webhook alert."""
        payload = dict(task.payload or {})
        prompt = str(payload.get("prompt") or "").strip()
        ttype = (task.task_type or "image").strip().lower()

        try:
            if not prompt:
                raise ValueError("Task payload missing non-empty 'prompt'")

            if ttype == "video":
                job_rec, node = await self.start_video_job(
                    prompt=prompt,
                    model=task.model,
                    mode=str(payload.get("mode") or "t2v"),
                    precision=payload.get("precision"),
                    speed=payload.get("speed"),
                    width=int(payload.get("width") or 1344),
                    height=int(payload.get("height") or 768),
                    duration=float(payload.get("duration") or 5.0),
                    seed=int(payload.get("seed", -1)),
                    api_key_id=task.api_key_id,
                    strategy=payload.get("strategy"),
                    group_id=payload.get("group_id"),
                    session_key=payload.get("session_key"),
                )
                self.db.update_task(task.id, job_id=job_rec.id, node_id=node.id)
                job_coro = self._job_tasks.get(job_rec.id)
                if job_coro is not None:
                    await job_coro
                final_job = self.db.get_job(job_rec.id)
                if final_job is None or final_job.status != "completed":
                    err_txt = (final_job.error if final_job else None) or f"Video job ended with status={final_job.status if final_job else 'unknown'}"
                    raise RuntimeError(err_txt)
            else:
                res = await self.generate_images(
                    prompt=prompt,
                    model=task.model,
                    size=payload.get("size"),
                    width=int(payload["width"]) if payload.get("width") is not None else None,
                    height=int(payload["height"]) if payload.get("height") is not None else None,
                    steps=int(payload["steps"]) if payload.get("steps") is not None else None,
                    seed=int(payload.get("seed", -1)),
                    n=int(payload.get("n", 1)),
                    negative_prompt=str(payload.get("negative_prompt") or ""),
                    cfg_scale=float(payload["cfg_scale"]) if payload.get("cfg_scale") is not None else None,
                    api_key_id=task.api_key_id,
                    strategy=payload.get("strategy"),
                    group_id=payload.get("group_id"),
                    session_key=payload.get("session_key"),
                )
                job_rec = res["job"]
                node = res["node"]
                self.db.update_task(task.id, job_id=job_rec.id, node_id=node.id)

            completed = self.db.update_task(
                task.id,
                status="completed",
                error=None,
                completed_at=utc_now_iso(),
            )
            assert completed is not None
            return completed
        except asyncio.CancelledError:
            self.db.update_task(task.id, status="cancelled", completed_at=utc_now_iso())
            raise
        except Exception as exc:
            err_msg = str(exc)[:500]
            latest = self.db.get_task(task.id) or task
            if latest.status == "cancelled":
                return latest

            if int(latest.retries or 0) < int(latest.max_retries or 0):
                next_retries = int(latest.retries or 0) + 1
                requeued = self.db.update_task(
                    task.id,
                    status="queued",
                    retries=next_retries,
                    error=f"[attempt {next_retries}/{latest.max_retries}] {err_msg}",
                    started_at=None,
                )
                assert requeued is not None
                self._signal_task_wakeup()
                return requeued

            failed = self.db.update_task(
                task.id,
                status="failed",
                error=err_msg,
                completed_at=utc_now_iso(),
            )
            # Refund API key quota on terminal task failure (avoid double-refund if video job already refunded)
            if latest.api_key_id:
                already_refunded = False
                if latest.job_id:
                    job_obj = self.db.get_job(latest.job_id)
                    if job_obj and (job_obj.meta or {}).get("quota_refunded"):
                        already_refunded = True
                if not already_refunded:
                    self.db.refund_api_key_quota(latest.api_key_id, 1)

            self.webhooks.fire_event(
                "task_failed",
                f"异步任务失败: {task.id}",
                {
                    "task_id": task.id,
                    "batch_id": task.batch_id,
                    "task_type": task.task_type,
                    "model": task.model,
                    "retries": latest.retries,
                    "max_retries": latest.max_retries,
                    "error": err_msg[:300],
                },
            )
            assert failed is not None
            return failed

    async def process_next_task(self) -> Optional[TaskRecord]:
        """Claim and execute a single queued task (returns None if queue is empty)."""
        task = self.db.claim_next_queued_task()
        if task is None:
            return None
        return await self.process_task(task)

    def reconcile_interrupted_tasks(self) -> Dict[str, int]:
        """Reconcile any tasks/jobs left running across server restart."""
        return self.db.reconcile_interrupted_tasks()

    async def task_queue_loop(
        self,
        *,
        max_workers: int = 3,
        poll_interval: float = 1.0,
    ) -> None:
        """Bounded-concurrency background worker loop for persisted `tasks` queue."""
        self.reconcile_interrupted_tasks()
        loop = asyncio.get_running_loop()
        wakeup = asyncio.Event()
        self._task_wakeup = wakeup
        self._task_wakeup_loop = loop
        sem = asyncio.Semaphore(max(1, int(max_workers)))

        async def _run_claimed(claimed: TaskRecord) -> None:
            try:
                await self.process_task(claimed)
            finally:
                sem.release()

        try:
            while True:
                await sem.acquire()
                claimed = self.db.claim_next_queued_task()
                if claimed is None:
                    sem.release()
                    wakeup.clear()
                    try:
                        await asyncio.wait_for(wakeup.wait(), timeout=poll_interval)
                    except asyncio.TimeoutError:
                        pass
                    continue

                worker = asyncio.create_task(_run_claimed(claimed), name=f"task-worker-{claimed.id}")
                self._active_queue_workers.add(worker)
                worker.add_done_callback(self._active_queue_workers.discard)
        except asyncio.CancelledError:
            for w in list(self._active_queue_workers):
                if not w.done():
                    w.cancel()
            if self._active_queue_workers:
                await asyncio.gather(*list(self._active_queue_workers), return_exceptions=True)
            self._active_queue_workers.clear()
            raise
        finally:
            if self._task_wakeup is wakeup:
                self._task_wakeup = None
                self._task_wakeup_loop = None

    # ------------------------------------------------------------------
    # Node Health Probes, Batch Test-All & Periodic CU Metrics Sampler
    # ------------------------------------------------------------------

    async def check_node_health(self, node_id: str) -> Optional[Dict[str, Any]]:
        node = self.db.get_node(node_id)
        if not node or not node.public_url:
            return None

        probed_url = node.public_url.rstrip("/")
        probe_started_at = utc_now_iso()
        auth_token = (node.extra_config or {}).get("auth_token")
        health = await fetch_node_health(
            node.public_url,
            backend_type=node.backend_type,
            recipe_id=node.recipe_id,
            auth_token=auth_token,
            proxy_override=resolve_node_http_proxy(node, self.db),
            extra_config=node.extra_config,
            timeout=10.0,
        )

        # Guard against stale probes completing while tunnel refresh / stop / redeploy / token recovery updated the node
        latest = self.db.get_node(node_id)
        latest_auth = (latest.extra_config or {}).get("auth_token") if latest is not None else None
        if (
            latest is None
            or latest.status in ("provisioning", "installing", "downloading", "starting", "stopping", "stopped")
            or (latest.public_url or "").rstrip("/") != probed_url
            or (
                not health["online"]
                and (
                    (bool(latest.last_health_at) and latest.last_health_at > probe_started_at)
                    or latest_auth != auth_token
                )
            )
        ):
            health["stale"] = True
            return health

        if health["online"]:
            h_updates: Dict[str, Any] = {
                "gpu_name": health.get("gpu_name") or latest.gpu_name,
                "vram_total_gb": health.get("vram_total_gb") or latest.vram_total_gb,
                "vram_used_gb": health.get("vram_used_gb") or 0.0,
                "ram_total_gb": health.get("ram_total_gb") or latest.ram_total_gb,
                "ram_used_gb": health.get("ram_used_gb") or 0.0,
                "queue_running": int(health.get("queue_running") or 0),
                "queue_pending": int(health.get("queue_pending") or 0),
            }
            if health.get("has_oom_telemetry"):
                merged_extra = dict(latest.extra_config or {})
                merged_extra["_runtime_telemetry"] = {
                    "oom_count": max(0, int(health.get("oom_count") or 0)),
                    "last_oom_at": health.get("last_oom_at"),
                    "degraded_mode": bool(health.get("degraded_mode", False)),
                    "offload_mode": health.get("offload_mode"),
                    "active_limits": dict(health.get("active_limits") or {}),
                    "updated_at": utc_now_iso(),
                }
                h_updates["extra_config"] = merged_extra
            self.record_node_success(
                node.id,
                from_health_check=True,
                health_updates=h_updates,
            )
        else:
            self.record_node_failure(
                node.id,
                health.get("error") or "Health probe failed",
                from_health_check=True,
            )
        return health

    async def test_all_nodes(self) -> Dict[str, Any]:
        """Batch probe all nodes that have a `public_url` and return per-node results."""
        nodes = [n for n in self.db.list_nodes() if n.public_url]
        if not nodes:
            return {"checked": 0, "online": 0, "offline": 0, "results": []}

        raw_results = await asyncio.gather(
            *(self.check_node_health(n.id) for n in nodes),
            return_exceptions=True,
        )
        items: List[Dict[str, Any]] = []
        ok_count = 0
        for node, res in zip(nodes, raw_results):
            refreshed = self.db.get_node(node.id) or node
            if isinstance(res, dict):
                is_ok = bool(res.get("online"))
                if is_ok:
                    ok_count += 1
                items.append(
                    {
                        "node_id": refreshed.id,
                        "node_name": refreshed.name,
                        "online": is_ok,
                        "status": refreshed.status,
                        "circuit_state": refreshed.circuit_state,
                        "latency_ms": res.get("latency_ms", 0),
                        "gpu_name": refreshed.gpu_name,
                        "error": res.get("error"),
                    }
                )
            else:
                items.append(
                    {
                        "node_id": refreshed.id,
                        "node_name": refreshed.name,
                        "online": False,
                        "status": refreshed.status,
                        "circuit_state": refreshed.circuit_state,
                        "latency_ms": 0,
                        "gpu_name": refreshed.gpu_name,
                        "error": str(res),
                    }
                )
        return {
            "checked": len(nodes),
            "online": ok_count,
            "offline": len(nodes) - ok_count,
            "results": items,
        }

    async def check_all_nodes_health(self) -> Dict[str, Any]:
        """Periodic health check across online/offline nodes (respecting open circuit cooldowns)."""
        now_utc = datetime.now(timezone.utc)
        candidates: List[NodeRecord] = []
        for n in self.db.list_nodes():
            if not n.public_url or n.status not in ("online", "offline"):
                continue
            cstate = self._evaluate_node_circuit(n, now=now_utc)
            if cstate == "open":
                # Skip periodic probe while cooling down; manual test_all_nodes still probes immediately
                continue
            candidates.append(n)

        if not candidates:
            return {"checked": 0, "online": 0}
        results = await asyncio.gather(
            *(self.check_node_health(n.id) for n in candidates),
            return_exceptions=True,
        )
        ok_count = sum(1 for r in results if isinstance(r, dict) and r.get("online"))
        return {"checked": len(candidates), "online": ok_count}

    def sample_cu_metrics_once(self, *, interval_sec: float = 300.0) -> Dict[str, Any]:
        """Record estimated hourly CU burn into `metrics_hourly` and fire low-CU / orphan alerts."""
        fraction_hr = max(0.0, float(interval_sec)) / 3600.0
        bucket = utc_hour_bucket()
        accounts = self.db.list_accounts()
        online_colab_nodes = [
            n for n in self.db.list_nodes(status="online") if n.source == "colab"
        ]

        # Prefer real account burn rate when reported; otherwise estimate from online Colab GPU tiers
        acc_burn_hr = sum(float(a.usage_rate_cu_hr or 0.0) for a in accounts)
        node_burn_map: Dict[str, float] = {}
        for n in online_colab_nodes:
            est_hr = GPU_ESTIMATED_CU_PER_HR.get((n.gpu_tier or "G4").upper(), 4.8)
            node_burn_map[n.id] = round(est_hr * fraction_hr, 4)

        total_burn_delta = (
            round(acc_burn_hr * fraction_hr, 4)
            if acc_burn_hr > 0
            else round(sum(node_burn_map.values()), 4)
        )

        if total_burn_delta > 0:
            self.db.record_hourly_metric(
                bucket=bucket,
                model="__all__",
                node_id="__all__",
                requests=0,
                success=0,
                errors=0,
                latency_ms=0.0,
                cu_burned_est=total_burn_delta,
            )
            for nid, ndelta in node_burn_map.items():
                if ndelta > 0:
                    self.db.record_hourly_metric(
                        bucket=bucket,
                        model="__cu__",
                        node_id=nid,
                        requests=0,
                        success=0,
                        errors=0,
                        latency_ms=0.0,
                        cu_burned_est=ndelta,
                    )

        # Deduplicated low-CU and orphan webhook alerts (at most once per 30 min per account)
        now_m = time.monotonic()
        low_cu_alerts = 0
        orphan_alerts = 0
        for acc in accounts:
            if acc.balance_cu is not None and acc.cu_alert_threshold > 0 and acc.balance_cu <= acc.cu_alert_threshold:
                last = self._low_cu_alerted_at.get(acc.id, 0.0)
                if now_m - last >= 1800.0:
                    self._low_cu_alerted_at[acc.id] = now_m
                    low_cu_alerts += 1
                    self.webhooks.fire_event(
                        "low_cu_balance",
                        f"Colab CU 余额预警: {acc.name}",
                        {
                            "account_id": acc.id,
                            "email": acc.email,
                            "balance_cu": acc.balance_cu,
                            "threshold_cu": acc.cu_alert_threshold,
                            "usage_rate_cu_hr": acc.usage_rate_cu_hr,
                        },
                    )
            if acc.orphan_sessions:
                last_o = self._orphan_alerted_at.get(acc.id, 0.0)
                if now_m - last_o >= 1800.0:
                    self._orphan_alerted_at[acc.id] = now_m
                    orphan_alerts += 1
                    self.webhooks.fire_event(
                        "orphan_detected",
                        f"检测到未纳管孤儿 Colab 实例: {acc.name}",
                        {
                            "account_id": acc.id,
                            "email": acc.email,
                            "orphan_count": len(acc.orphan_sessions),
                            "endpoints": [o.endpoint for o in acc.orphan_sessions],
                        },
                    )

        return {
            "bucket": bucket,
            "cu_burned_delta": total_burn_delta,
            "online_colab_nodes": len(online_colab_nodes),
            "low_cu_alerts": low_cu_alerts,
            "orphan_alerts": orphan_alerts,
        }

    async def cu_metrics_loop(self, interval_sec: float = 300.0) -> None:
        """Periodic background sampler recording hourly CU burn & low-CU/orphan alerts."""
        while True:
            try:
                self.sample_cu_metrics_once(interval_sec=interval_sec)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("cu_metrics_loop iteration error: %s", exc)
            await asyncio.sleep(max(30.0, float(interval_sec)))

    async def health_check_loop(self) -> None:
        """Periodic background health monitor for all online/offline nodes."""
        while True:
            interval = 15
            try:
                settings = self.db.get_settings()
                interval = max(5, int(settings.health_check_interval_sec or 15))
                await self.check_all_nodes_health()
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            await asyncio.sleep(interval)

    def start_background_tasks(
        self,
        *,
        include_task_queue: bool = True,
        include_cu_sampler: bool = True,
    ) -> None:
        if self._health_task is None or self._health_task.done():
            self._health_task = asyncio.create_task(self.health_check_loop(), name="router-health-loop")
        if include_task_queue and (self._task_queue_task is None or self._task_queue_task.done()):
            self._task_queue_task = asyncio.create_task(self.task_queue_loop(), name="router-task-queue")
        if include_cu_sampler and (self._cu_metrics_task is None or self._cu_metrics_task.done()):
            self._cu_metrics_task = asyncio.create_task(self.cu_metrics_loop(), name="router-cu-metrics")

    async def stop_background_tasks(self) -> None:
        for attr in ("_health_task", "_task_queue_task", "_cu_metrics_task"):
            task = getattr(self, attr, None)
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
            setattr(self, attr, None)
        await self.webhooks.wait_pending(timeout=3.0)


_router_instance: Optional[GatewayRouter] = None


def get_router() -> GatewayRouter:
    global _router_instance
    if _router_instance is None:
        _router_instance = GatewayRouter()
    return _router_instance


def set_router(instance: GatewayRouter) -> GatewayRouter:
    global _router_instance
    _router_instance = instance
    return instance
