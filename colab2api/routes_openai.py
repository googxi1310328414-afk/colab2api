"""OpenAI-compatible /v1/* API routes for Colab2API (Gateway v2)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import os
import secrets
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from colab2api import recipe_studio
from colab2api.comfy_client import (
    make_httpx_client,
    monitor_comfy_job,
    parse_size,
    resolve_node_http_proxy,
    submit_comfy_prompt,
    upload_image_to_comfy,
)
from colab2api.db import get_db, utc_now_iso
from colab2api.rate_limiter import (
    ConcurrencyLimitError,
    extract_client_ip,
    get_rate_limiter,
)
from colab2api.router import NoOnlineNodeError, get_router
from colab2api.schemas import ApiKeyRecord, CustomRecipeRecord, NodeRecord, RequestLogCreate

router = APIRouter(prefix="/v1", tags=["OpenAI Gateway"])

_DEFAULT_PLAYGROUND_TOKEN = secrets.token_urlsafe(32)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def get_playground_token(request: Optional[Request] = None) -> str:
    """Return the server's ephemeral session token for local Playground bypass."""
    if request is not None:
        app = getattr(request, "app", None)
        state = getattr(app, "state", None) if app is not None else None
        tok = getattr(state, "playground_token", None) if state is not None else None
        if isinstance(tok, str) and tok:
            return tok
    return _DEFAULT_PLAYGROUND_TOKEN


def is_loopback_request(request: Request) -> bool:
    """Return True only when the direct peer (and forwarded origin, if present) is loopback."""
    host = ((request.client.host if request.client else "") or "").strip().lower()
    if host.startswith("::ffff:"):
        host = host[7:]
    if host not in _LOOPBACK_HOSTS and not host.startswith("127."):
        return False

    forwarded = (request.headers.get("x-forwarded-for") or "").strip()
    if forwarded:
        first_hop = forwarded.split(",")[0].strip().lower()
        if first_hop.startswith("::ffff:"):
            first_hop = first_hop[7:]
        if first_hop not in ("127.0.0.1", "::1", "localhost") and not first_hop.startswith("127."):
            return False
    return True


def _openai_error(
    status_code: int,
    message: str,
    *,
    err_type: str = "invalid_request_error",
    code: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    err_obj: Dict[str, Any] = {
        "message": message,
        "type": err_type,
        "code": code or err_type,
    }
    if extra:
        err_obj.update(extra)
    return JSONResponse(
        status_code=status_code,
        content={"error": err_obj, "detail": message},
        headers=headers or None,
    )


def _extract_bearer_token(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok
    x_key = request.headers.get("x-api-key")
    if x_key and x_key.strip():
        return x_key.strip()
    return None


def _client_ip(request: Request) -> Optional[str]:
    ip = extract_client_ip(request.headers)
    if ip:
        return ip
    return extract_client_ip(request.client.host if request.client else None)


def _extract_routing_context(
    request: Request,
    body: Optional[Dict[str, Any]] = None,
    key_rec: Optional[ApiKeyRecord] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract optional `(strategy, group_id, session_key)` routing hints from headers/body/key."""
    body = body if isinstance(body, dict) else {}

    strategy = (
        request.headers.get("x-routing-strategy")
        or body.get("routing_strategy")
        or ""
    )
    strategy_val = str(strategy).strip().lower() or None

    group_raw = (
        request.headers.get("x-routing-group")
        or body.get("group_id")
        or (key_rec.group_id if key_rec and key_rec.group_id and key_rec.group_id != "default" else "")
    )
    group_val = str(group_raw).strip() or None

    sess_raw = (
        request.headers.get("x-session-id")
        or request.headers.get("x-colab2api-session")
        or body.get("session_id")
        or body.get("user")
        or ""
    )
    session_val = str(sess_raw).strip() or None

    return strategy_val, group_val, session_val


def resolve_public_base_url(request: Request) -> str:
    """Resolve external public base URL: explicit setting -> X-Forwarded-* -> request.base_url."""
    req_base = str(request.base_url).rstrip("/")
    try:
        configured = (get_db().get_settings().default_public_base_url or "").strip().rstrip("/")
    except Exception:
        configured = ""

    # 1. Explicit non-default setting always wins (works behind reverse proxies & custom domains)
    if configured and configured.startswith(("http://", "https://")):
        if configured != "http://127.0.0.1:7860":
            return configured

    # 2. Reverse-proxy headers (Nginx / Caddy / Cloudflare Tunnel / Traefik on Linux servers)
    xf_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    if xf_host:
        xf_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip()
        scheme = xf_proto or request.url.scheme or "http"
        return f"{scheme}://{xf_host}".rstrip("/")

    # 3. Stock default setting when accessed locally on default port or TestClient
    req_host = (request.url.hostname or "").lower()
    req_port = getattr(request.url, "port", None)
    if (
        configured
        and configured.startswith(("http://", "https://"))
        and req_host in ("127.0.0.1", "localhost", "::1", "testserver")
        and req_port in (None, 7860)
    ):
        return configured

    return req_base


def _public_base_url(request: Request) -> str:
    return resolve_public_base_url(request)


_AUDIT_SECRET_KEYS = frozenset(
    {
        "authorization",
        "api_key",
        "x-api-key",
        "x-goog-api-key",
        "x-admin-token",
        "x-playground-token",
        "cookie",
        "set-cookie",
        "password",
        "secret",
        "hf_token",
        "cloudflared_token",
        "refresh_token",
    }
)


def _sanitize_audit_value(val: Any, *, max_str: int = 1200, depth: int = 0) -> Any:
    """Recursively redact secret keys and truncate large base64/data-URI blobs for audit logs."""
    if depth > 6:
        return "[TRUNCATED_DEPTH]"
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, bytes):
        return f"[BINARY {len(val)} bytes]"
    if isinstance(val, str):
        if val.startswith("data:") and ";base64," in val and len(val) > 120:
            prefix, b64 = val.split(";base64,", 1)
            return f"{prefix};base64,[TRUNCATED {len(b64)} chars]"
        if len(val) > max_str:
            return val[:max_str] + f"... [TRUNCATED {len(val)} chars]"
        return val
    if isinstance(val, list):
        items = [_sanitize_audit_value(v, max_str=max_str, depth=depth + 1) for v in val[:24]]
        if len(val) > 24:
            items.append(f"... [{len(val) - 24} more items]")
        return items
    if isinstance(val, dict):
        out: Dict[str, Any] = {}
        for k, v in list(val.items())[:40]:
            ks = str(k)
            k_low = ks.lower()
            if k_low in _AUDIT_SECRET_KEYS or any(
                tok in k_low for tok in ("password", "secret", "refresh_token")
            ):
                out[ks] = "***REDACTED***"
            elif k_low in ("b64_json", "b64_png", "bytesbase64encoded") and isinstance(v, str) and len(v) > 80:
                out[ks] = f"[BASE64 {len(v)} chars]"
            else:
                out[ks] = _sanitize_audit_value(v, max_str=max_str, depth=depth + 1)
        return out
    return str(val)[:max_str]


def _extract_safe_audit_headers(request: Request) -> Dict[str, str]:
    safe: Dict[str, str] = {}
    for hdr in (
        "content-type",
        "accept",
        "user-agent",
        "x-routing-strategy",
        "x-routing-group",
        "x-session-id",
        "x-forwarded-proto",
        "x-forwarded-host",
    ):
        val = request.headers.get(hdr)
        if val:
            safe[hdr] = val[:240]
    auth = request.headers.get("authorization")
    if auth:
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
            masked = f"{tok[:10]}...***" if len(tok) > 12 else "***REDACTED***"
            safe["authorization"] = f"Bearer {masked}"
        else:
            safe["authorization"] = "***REDACTED***"
    elif request.headers.get("x-api-key") or request.headers.get("x-goog-api-key"):
        safe["api_key_header"] = "***REDACTED***"
    return safe


def _log_request(
    *,
    request: Request,
    t0: float,
    status_code: int,
    model: Optional[str] = None,
    key_rec: Optional[ApiKeyRecord] = None,
    node_id: Optional[str] = None,
    node_name: Optional[str] = None,
    error_detail: Optional[str] = None,
    request_meta: Optional[Dict[str, Any]] = None,
    request_payload: Optional[Dict[str, Any]] = None,
    response_summary: Optional[Dict[str, Any]] = None,
    replayable: Optional[bool] = None,
) -> None:
    try:
        meta = dict(request_meta or {})
        meta.setdefault("request_headers", _extract_safe_audit_headers(request))
        if request_payload is not None:
            meta["request_payload"] = _sanitize_audit_value(request_payload)
        if response_summary is not None:
            meta["response_summary"] = _sanitize_audit_value(response_summary)
        if replayable is not None:
            meta["replayable"] = bool(replayable)
        elif "replayable" not in meta:
            meta["replayable"] = request.method.upper() == "GET" or request_payload is not None

        db = get_db()
        db.create_request_log(
            RequestLogCreate(
                api_key_id=key_rec.id if key_rec else None,
                api_key_name=key_rec.name if key_rec else None,
                node_id=node_id,
                node_name=node_name,
                endpoint=request.url.path,
                method=request.method,
                model=model,
                status_code=status_code,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                error_detail=error_detail,
                client_ip=_client_ip(request),
                request_meta=meta,
            )
        )
    except Exception:
        pass


def _authorize_request(
    request: Request,
    *,
    model: Optional[str] = None,
    resolved_model: Optional[str] = None,
    consume_rpm: bool = True,
) -> Tuple[bool, Optional[ApiKeyRecord], Optional[JSONResponse], Optional[str], int]:
    """Authenticate /v1/* requests via API key governance (enabled, expiry, IP/CIDR, model, quota, RPM)."""
    db = get_db()
    settings = db.get_settings()
    token = _extract_bearer_token(request)

    if not settings.require_api_key:
        if token:
            rec = db.get_api_key_by_secret(token)
            return True, rec, None, None, 200
        return True, None, None, None, 200

    # Playground bypass: requires allow_playground_bypass AND a valid server-issued
    # X-Playground-Token (obtained from /admin/api/dashboard). Works for both local
    # and remote browser sessions accessing a headless Linux server, while blocking
    # bare spoofed `x-colab2api-playground: 1` requests with HTTP 401.
    is_playground = request.headers.get("x-colab2api-playground") == "1"
    if settings.allow_playground_bypass and is_playground and not token:
        provided_pg_token = (request.headers.get("x-playground-token") or "").strip()
        expected_pg_token = get_playground_token(request)
        if (
            provided_pg_token
            and expected_pg_token
            and hmac.compare_digest(provided_pg_token, expected_pg_token)
        ):
            return True, None, None, None, 200

    key_rec = db.get_api_key_by_secret(token.strip()) if token else None
    eff_resolved = resolved_model
    if model and not eff_resolved:
        try:
            eff_resolved = get_router().resolve_model_alias(model)
        except Exception:
            eff_resolved = None

    access = get_rate_limiter().check_key_access(
        key_rec,
        client_ip=_client_ip(request),
        model=model,
        resolved_model=eff_resolved,
        consume_rpm=consume_rpm,
    )
    if not access.ok:
        err_type = (
            "authentication_error"
            if access.status_code == 401
            else ("rate_limit_error" if access.status_code == 429 else "permission_error")
        )
        extra = {"retry_after": access.retry_after} if access.retry_after else None
        return (
            False,
            key_rec,
            _openai_error(
                access.status_code,
                access.error or "Unauthorized",
                err_type=err_type,
                code=access.code,
                extra=extra,
                headers=access.headers,
            ),
            access.error,
            access.status_code,
        )
    return True, key_rec, None, None, 200


def _decode_data_uri(uri: str) -> Optional[Tuple[str, bytes, str]]:
    """Decode `data:image/png;base64,...` into (filename, bytes, content_type)."""
    if not uri or not uri.startswith("data:"):
        return None
    try:
        header, b64_part = uri.split(",", 1)
        ctype = header[5:].split(";")[0] or "image/png"
        ext = ctype.split("/")[-1].replace("jpeg", "jpg")
        return f"inline.{ext}", base64.b64decode(b64_part), ctype
    except Exception:
        return None


def _is_image_model(model: str) -> bool:
    resolved = model
    try:
        resolved = get_router().resolve_model_alias(model)
    except Exception:
        resolved = model

    # 1. Active / configured node backend_type takes precedence (handles Hub models with arbitrary names)
    try:
        gw_router = get_router()
        all_nodes = get_db().list_nodes()
        online_first = sorted(all_nodes, key=lambda n: 0 if (n.status == "online" and n.public_url) else 1)
        for n in online_first:
            if gw_router.node_supports_model(n, resolved) or gw_router.node_supports_model(n, model):
                btype = (n.backend_type or "").lower()
                if btype in ("openai_http", "video_http"):
                    return False
                if btype == "qwen_http":
                    return True
                if btype == "comfyui" and (n.recipe_id or "").lower() == "minimax-h3":
                    return False
    except Exception:
        pass

    # 2. Exact recipe resolution (handles built-in, Hub runtimes, and custom workflows cleanly)
    try:
        from colab2api import recipes as recipes_mod

        spec = recipes_mod.resolve_model_recipe(resolved)
        if spec is not None:
            if spec.backend_type in ("openai_http", "video_http") or spec.category in ("llm", "video"):
                return False
            if spec.category == "image" or spec.backend_type == "qwen_http":
                return True
    except Exception:
        pass

    for candidate in (resolved, model):
        m = (candidate or "").lower()
        if any(tok in m for tok in ("vllm", "ollama", "qwen2.5", "qwen3", "llama", "deepseek", "mistral")):
            return False
        if any(
            tok in m
            for tok in (
                "minimax",
                "h3",
                "sora",
                "veo",
                "video",
                "wan2.1",
                "wan2.2",
                "wan-2",
                "cogvideo",
                "ltx-video",
                "ltxvideo",
                "hunyuanvideo",
                "t2v",
                "i2v",
            )
        ):
            return False
        if any(tok in m for tok in ("qwen-image", "qwen_image", "image", "dall-e", "flux", "imagen", "sdxl")):
            return True
    return False


def _is_openai_http_model(
    resolved_model: str,
    gw_router: Any,
    *,
    strategy: Optional[str] = None,
    group_id: Optional[str] = None,
    session_key: Optional[str] = None,
    api_key_id: Optional[str] = None,
) -> bool:
    """Return True if `resolved_model` should be proxied natively to an `openai_http` (vLLM) node."""
    try:
        candidates = gw_router.select_candidates(
            resolved_model,
            strategy=strategy,
            group_id=group_id,
            session_key=session_key,
            api_key_id=api_key_id,
            advance_cursor=False,
        )
        if candidates and (candidates[0].backend_type or "").lower() == "openai_http":
            return True
    except Exception:
        pass

    try:
        from colab2api import recipes as recipes_mod

        spec = recipes_mod.resolve_model_recipe(resolved_model)
        if spec is not None and (spec.backend_type or "").lower() == "openai_http":
            return True
    except Exception:
        pass

    # Also check if any stopped/offline openai_http node explicitly declares this model
    try:
        req = resolved_model.strip().lower()
        for n in get_db().list_nodes():
            if (n.backend_type or "").lower() == "openai_http":
                if any(str(m).strip().lower() == req for m in (n.models or [])):
                    return True
    except Exception:
        pass
    return False


def _resolve_upstream_openai_model(gw_router: Any, resolved_model: str, node: NodeRecord) -> str:
    upstream_model = gw_router.resolve_model_alias(resolved_model, node_id=node.id)
    up_low = upstream_model.strip().lower()
    extra = node.extra_config or {}
    configured = str(
        extra.get("served_model_name") or extra.get("hub_repo_id") or extra.get("hf_model_id") or ""
    ).strip()
    if up_low in ("vllm-openai", "hub-llm-vllm", "hub-llm-ollama") and configured:
        return configured
    if (
        (node.recipe_id or "").lower() in ("hub-llm-vllm", "hub-llm-ollama")
        and configured
        and up_low == str(extra.get("hub_repo_id") or "").strip().lower()
    ):
        return str(extra.get("served_model_name") or configured).strip()
    return upstream_model


def _build_upstream_openai_chat_payload(
    body: Dict[str, Any],
    *,
    upstream_model: str,
    stream: bool,
) -> Dict[str, Any]:
    passthrough_keys = (
        "messages",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "n",
        "seed",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "user",
        "logprobs",
        "top_logprobs",
        "stream_options",
        "logit_bias",
    )
    payload: Dict[str, Any] = {"model": upstream_model, "stream": bool(stream)}
    for k in passthrough_keys:
        if k in body and body[k] is not None:
            payload[k] = body[k]
    return payload


async def _execute_custom_comfyui_images(
    gw_router: Any,
    custom_recipe: CustomRecipeRecord,
    *,
    prompt: str,
    model: str,
    resolved_model: str,
    size: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    seed: int = -1,
    n: int = 1,
    negative_prompt: str = "",
    cfg_scale: Optional[float] = None,
    input_images: Optional[List[Tuple[str, bytes, str]]] = None,
    api_key_id: Optional[str] = None,
    strategy: Optional[str] = None,
    group_id: Optional[str] = None,
    session_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a custom imported ComfyUI workflow recipe that outputs images."""
    if width is None or height is None:
        pw, ph = parse_size(size, 1024, 1024)
        width = width or pw
        height = height or ph
    if seed < 0:
        seed = int.from_bytes(os.urandom(4), "big") % (2**31 - 1)
    count = max(1, min(4, int(n)))

    t0 = time.perf_counter()
    job_id = uuid.uuid4().hex[:12]

    async def _call(node: NodeRecord) -> Tuple[bytes, Dict[str, Any], int]:
        base_url = (node.public_url or "").rstrip("/")
        auth_token = (node.extra_config or {}).get("auth_token")
        bind_params: Dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "n": count,
            "batch_size": count,
            "filename_prefix": f"custom_{custom_recipe.id[:16]}_{job_id[:6]}",
        }
        if input_images:
            for idx, (fname, raw, ctype) in enumerate(input_images[:2]):
                uploaded_name = await upload_image_to_comfy(
                    base_url,
                    f"{job_id}_in{idx}_{fname}",
                    raw,
                    ctype,
                    auth_token=auth_token,
                    proxy_override=resolve_node_http_proxy(node, get_db()),
                    extra_config=node.extra_config,
                )
                bind_params["input_image" if idx == 0 else f"input_image_{idx + 1}"] = uploaded_name

        graph, resolved_steps = recipe_studio.apply_workflow_bindings(
            custom_recipe.workflow_json or "{}",
            custom_recipe.workflow_bindings,
            bind_params,
        )
        graph_classes = {nid: n_obj.get("class_type", "") for nid, n_obj in graph.items() if isinstance(n_obj, dict)}
        client_id = uuid.uuid4().hex
        prompt_id = await submit_comfy_prompt(
            base_url,
            graph,
            client_id,
            auth_token=auth_token,
            proxy_override=resolve_node_http_proxy(node, get_db()),
            extra_config=node.extra_config,
        )
        mon = await monitor_comfy_job(
            base_url=base_url,
            prompt_id=prompt_id,
            client_id=client_id,
            graph_classes=graph_classes,
            total_steps=resolved_steps,
            started_at=time.time(),
            auth_token=auth_token,
            proxy_override=resolve_node_http_proxy(node, get_db()),
            extra_config=node.extra_config,
            poll_interval=0.25,
        )
        return mon["bytes"], mon.get("output_meta") or {}, resolved_steps

    node, (img_bytes, output_meta, resolved_steps) = await gw_router.execute_with_failover(
        resolved_model,
        _call,
        strategy=strategy,
        group_id=group_id,
        session_key=session_key,
        api_key_id=api_key_id,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = ".png"
    raw_fname = str(output_meta.get("filename") or "")
    if "." in raw_fname:
        cand_ext = "." + raw_fname.rsplit(".", 1)[-1].lower()
        if cand_ext in (".png", ".jpg", ".jpeg", ".webp"):
            ext = cand_ext
    fname = f"{ts}_{job_id[:6]}_wf{ext}"
    fpath = gw_router.outputs_dir / fname
    fpath.write_bytes(img_bytes)
    media_url = f"/media/{fname}"
    file_size_mb = round(len(img_bytes) / (1024 * 1024), 3)

    saved_files = [
        {
            "filename": fname,
            "media_url": media_url,
            "bytes": img_bytes,
            "file_size_mb": file_size_mb,
        }
    ]
    now_iso = utc_now_iso()
    meta: Dict[str, Any] = {
        "node_name": node.name,
        "custom_recipe_id": custom_recipe.id,
        "n": 1,
    }
    if resolved_model != model:
        meta["requested_model"] = model
        meta["resolved_model"] = resolved_model

    job_rec = gw_router.db.create_job(
        {
            "id": job_id,
            "job_type": "image",
            "model": resolved_model,
            "node_id": node.id,
            "api_key_id": api_key_id,
            "status": "completed",
            "stage": "自定义工作流图像完成",
            "prompt": prompt,
            "mode": "workflow",
            "width": width,
            "height": height,
            "step": resolved_steps,
            "total_steps": resolved_steps,
            "progress_pct": 100,
            "elapsed_sec": elapsed,
            "seed": seed,
            "filename": fname,
            "output_url": media_url,
            "image_urls": [media_url],
            "file_size_mb": file_size_mb,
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


async def _start_custom_comfyui_video_job(
    gw_router: Any,
    custom_recipe: CustomRecipeRecord,
    *,
    prompt: str,
    model: str,
    resolved_model: str,
    mode: str = "t2v",
    width: int = 1280,
    height: int = 720,
    duration: float = 5.0,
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
) -> Tuple[Any, NodeRecord]:
    """Start an async ComfyUI video job driven by a custom imported workflow recipe."""
    candidates = gw_router.select_candidates(
        resolved_model,
        strategy=strategy,
        group_id=group_id,
        session_key=session_key,
        api_key_id=api_key_id,
    )
    if not candidates:
        raise gw_router.raise_no_online_node(model, group_id=group_id)

    node = candidates[0]
    if seed < 0:
        seed = int.from_bytes(os.urandom(6), "big") % (2**50)
    frames = max(16, int(round(float(duration) * 24.0)))
    job_id = uuid.uuid4().hex[:12]
    gw_router.db.touch_node_used(node.id)

    bind_preview: Dict[str, Any] = {
        "prompt": prompt.strip(),
        "negative_prompt": negative_prompt,
        "width": int(width),
        "height": int(height),
        "frames": frames,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "seed": seed,
        "filename_prefix": f"video/custom_{job_id[:8]}",
    }
    _, total_steps = recipe_studio.apply_workflow_bindings(
        custom_recipe.workflow_json or "{}",
        custom_recipe.workflow_bindings,
        bind_preview,
    )

    meta: Dict[str, Any] = {
        "node_name": node.name,
        "custom_recipe_id": custom_recipe.id,
    }
    if resolved_model != model:
        meta["requested_model"] = model
        meta["resolved_model"] = resolved_model

    job_rec = gw_router.db.create_job(
        {
            "id": job_id,
            "job_type": "video",
            "model": resolved_model,
            "node_id": node.id,
            "api_key_id": api_key_id,
            "status": "queued",
            "stage": "准备自定义工作流任务",
            "prompt": prompt.strip(),
            "mode": mode,
            "width": int(width),
            "height": int(height),
            "duration": float(duration),
            "frames": frames,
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
    gw_router._live_jobs[job_id] = live_state

    async def _run_custom_video() -> None:
        started_at = time.time()
        client_id = uuid.uuid4().hex
        live = gw_router._live_jobs.setdefault(job_id, {"id": job_id, "job_id": job_id})
        active_node: Optional[NodeRecord] = None
        active_slot_held = False
        try:
            prompt_id: Optional[str] = None
            graph_classes: Dict[str, str] = {}
            eff_steps = total_steps
            submit_err: Optional[Exception] = None

            for cand in candidates:
                base_url = (cand.public_url or "").rstrip("/")
                auth_token = (cand.extra_config or {}).get("auth_token")
                eff_cap = gw_router.effective_node_concurrency(cand)
                if not gw_router.rate_limiter.try_acquire_node_slot(cand.id, eff_cap):
                    continue
                try:
                    params = dict(bind_preview)
                    if first_frame:
                        fn, raw, ct = first_frame
                        params["input_image"] = await upload_image_to_comfy(
                            base_url,
                            f"{job_id}_first_{fn}",
                            raw,
                            ct,
                            auth_token=auth_token,
                            proxy_override=resolve_node_http_proxy(cand, get_db()),
                            extra_config=cand.extra_config,
                        )
                    if last_frame:
                        fn, raw, ct = last_frame
                        params["input_image_2"] = await upload_image_to_comfy(
                            base_url,
                            f"{job_id}_last_{fn}",
                            raw,
                            ct,
                            auth_token=auth_token,
                            proxy_override=resolve_node_http_proxy(cand, get_db()),
                            extra_config=cand.extra_config,
                        )
                    graph, eff_steps = recipe_studio.apply_workflow_bindings(
                        custom_recipe.workflow_json or "{}",
                        custom_recipe.workflow_bindings,
                        params,
                    )
                    graph_classes = {nid: n_obj.get("class_type", "") for nid, n_obj in graph.items() if isinstance(n_obj, dict)}
                    prompt_id = await submit_comfy_prompt(
                        base_url,
                        graph,
                        client_id,
                        auth_token=auth_token,
                        proxy_override=resolve_node_http_proxy(cand, get_db()),
                        extra_config=cand.extra_config,
                    )
                    active_node = cand
                    active_slot_held = True
                    gw_router.db.touch_node_used(cand.id)
                    live.update({"status": "running", "node_id": cand.id, "prompt_id": prompt_id, "stage": "自定义工作流采样中"})
                    gw_router.db.update_job(job_id, status="running", node_id=cand.id, prompt_id=prompt_id, stage="自定义工作流采样中")
                    break
                except Exception as exc:
                    gw_router.rate_limiter.release_node_slot(cand.id)
                    gw_router.record_node_failure(cand.id, str(exc), from_health_check=False)
                    submit_err = exc

            if active_node is None or prompt_id is None:
                raise submit_err or RuntimeError("无法提交自定义工作流到任何在线 ComfyUI 节点")

            mon = await monitor_comfy_job(
                base_url=(active_node.public_url or "").rstrip("/"),
                prompt_id=prompt_id,
                client_id=client_id,
                graph_classes=graph_classes,
                total_steps=eff_steps,
                started_at=started_at,
                auth_token=(active_node.extra_config or {}).get("auth_token"),
                proxy_override=resolve_node_http_proxy(active_node, get_db()),
                extra_config=active_node.extra_config,
                poll_interval=0.25,
            )
            vid_bytes: bytes = mon["bytes"]
            local_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{job_id[:6]}_wf.mp4"
            (gw_router.outputs_dir / local_name).write_bytes(vid_bytes)
            media_url = f"/media/{local_name}"
            elapsed = round(time.time() - started_at, 1)
            done_fields = {
                "status": "completed",
                "stage": "成片已就绪",
                "step": eff_steps,
                "total_steps": eff_steps,
                "progress_pct": 100,
                "elapsed_sec": elapsed,
                "filename": local_name,
                "output_url": media_url,
                "video_url": media_url,
                "file_size_mb": round(len(vid_bytes) / (1024 * 1024), 2),
                "error": None,
                "completed_at": utc_now_iso(),
            }
            live.update(done_fields)
            gw_router.db.update_job(job_id, **done_fields)
            gw_router.record_node_success(active_node.id)
        except asyncio.CancelledError:
            live.update({"status": "cancelled", "stage": "任务已取消"})
            gw_router.db.update_job(job_id, status="cancelled", stage="任务已取消")
            gw_router._refund_job_quota_once(job_id, api_key_id)
        except Exception as exc:
            if active_node is not None:
                gw_router.record_node_failure(active_node.id, str(exc), from_health_check=False)
            live.update({"status": "failed", "stage": "执行失败", "error": str(exc)})
            gw_router.db.update_job(job_id, status="failed", stage="执行失败", error=str(exc))
            gw_router._refund_job_quota_once(job_id, api_key_id)
        finally:
            if active_node is not None and active_slot_held:
                gw_router.rate_limiter.release_node_slot(active_node.id)
            gw_router._job_tasks.pop(job_id, None)

    gw_router._job_tasks[job_id] = asyncio.create_task(_run_custom_video())
    return job_rec, node


# ---------------------------------------------------------------------------
# GET /v1/models
# ---------------------------------------------------------------------------


@router.get("/models")
async def list_models(request: Request):
    t0 = time.perf_counter()
    ok, key_rec, err_resp, err_msg, err_status = _authorize_request(request)
    if not ok:
        _log_request(
            request=request,
            t0=t0,
            status_code=err_status,
            key_rec=key_rec,
            error_detail=err_msg,
        )
        return err_resp

    data = get_router().list_advertised_models()
    _log_request(
        request=request,
        t0=t0,
        status_code=200,
        key_rec=key_rec,
        response_summary={"object": "list", "count": len(data)},
        replayable=True,
    )
    return {"object": "list", "data": data}


# ---------------------------------------------------------------------------
# POST /v1/images/generations
# ---------------------------------------------------------------------------


@router.post("/images/generations")
async def create_image_generation(request: Request):
    t0 = time.perf_counter()
    try:
        body = await request.json()
    except Exception:
        _log_request(request=request, t0=t0, status_code=400, error_detail="Invalid JSON body")
        return _openai_error(400, "Invalid JSON request body")

    model = str(body.get("model") or "qwen-image-2.1-turbo").strip()
    gw_router = get_router()
    resolved_model = gw_router.resolve_model_alias(model)

    ok, key_rec, err_resp, err_msg, err_status = _authorize_request(
        request,
        model=model,
        resolved_model=resolved_model,
    )
    if not ok:
        _log_request(
            request=request,
            t0=t0,
            status_code=err_status,
            model=model,
            key_rec=key_rec,
            error_detail=err_msg,
        )
        return err_resp

    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        _log_request(
            request=request,
            t0=t0,
            status_code=400,
            model=model,
            key_rec=key_rec,
            error_detail="prompt is required",
        )
        return _openai_error(400, "'prompt' is required and cannot be empty")

    size = body.get("size")
    width = int(body["width"]) if body.get("width") else None
    height = int(body["height"]) if body.get("height") else None
    n = max(1, min(4, int(body.get("n", 1))))
    steps = int(body["steps"]) if body.get("steps") is not None else None
    seed = int(body.get("seed", -1))
    negative_prompt = str(body.get("negative_prompt") or "")
    cfg_scale = (
        float(body["cfg_scale"])
        if body.get("cfg_scale") is not None
        else (float(body["guidance_scale"]) if body.get("guidance_scale") is not None else None)
    )
    response_format = str(body.get("response_format") or "url").lower()
    strategy, group_id, session_key = _extract_routing_context(request, body, key_rec)

    rl = get_rate_limiter()
    custom_wf = recipe_studio.find_custom_workflow_recipe_for_model(resolved_model)
    try:
        async with rl.acquire_key_slot(
            key_rec.id if key_rec else None,
            key_rec.max_concurrency if key_rec else 0,
        ):
            if custom_wf is not None:
                result = await _execute_custom_comfyui_images(
                    gw_router,
                    custom_wf,
                    prompt=prompt,
                    model=model,
                    resolved_model=resolved_model,
                    size=size,
                    width=width,
                    height=height,
                    steps=steps,
                    seed=seed,
                    n=n,
                    negative_prompt=negative_prompt,
                    cfg_scale=cfg_scale,
                    api_key_id=key_rec.id if key_rec else None,
                    strategy=strategy,
                    group_id=group_id,
                    session_key=session_key,
                )
            else:
                result = await gw_router.generate_images(
                    prompt=prompt,
                    model=model,
                    size=size,
                    width=width,
                    height=height,
                    steps=steps,
                    seed=seed,
                    n=n,
                    negative_prompt=negative_prompt,
                    cfg_scale=cfg_scale,
                    api_key_id=key_rec.id if key_rec else None,
                    strategy=strategy,
                    group_id=group_id,
                    session_key=session_key,
                )
    except ConcurrencyLimitError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=429,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
            request_payload=body,
            response_summary={"error": exc.message},
        )
        return JSONResponse(status_code=429, content=exc.to_payload(), headers=exc.headers)
    except NoOnlineNodeError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=503,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
            request_payload=body,
            response_summary={"error": exc.message},
        )
        return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)
    except Exception as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=502,
            model=model,
            key_rec=key_rec,
            error_detail=str(exc),
            request_payload=body,
            response_summary={"error": str(exc)},
        )
        return _openai_error(502, f"上游图像生成失败: {exc}", err_type="upstream_error")

    node = result["node"]
    job = result["job"]
    base_url = _public_base_url(request)
    data_items: List[Dict[str, Any]] = []
    media_urls: List[str] = []
    for f in result["files"]:
        media_urls.append(f"{base_url}{f['media_url']}")
        if response_format == "b64_json":
            data_items.append(
                {
                    "b64_json": base64.b64encode(f["bytes"]).decode("ascii"),
                    "revised_prompt": prompt,
                }
            )
        else:
            data_items.append(
                {
                    "url": f"{base_url}{f['media_url']}",
                    "media_path": f["media_url"],
                    "revised_prompt": prompt,
                }
            )

    if key_rec:
        get_db().increment_api_key_usage(key_rec.id)
    _log_request(
        request=request,
        t0=t0,
        status_code=200,
        model=model,
        key_rec=key_rec,
        node_id=node.id,
        node_name=node.name,
        request_meta={
            "job_id": job.id,
            "n": len(data_items),
            "response_format": response_format,
            "resolved_model": result.get("resolved_model", resolved_model),
        },
        request_payload=body,
        response_summary={
            "job_id": job.id,
            "model": model,
            "resolved_model": result.get("resolved_model", resolved_model),
            "node_id": node.id,
            "count": len(data_items),
            "media_urls": media_urls,
        },
        replayable=True,
    )
    return {
        "created": int(time.time()),
        "job_id": job.id,
        "model": model,
        "resolved_model": result.get("resolved_model", resolved_model),
        "node_id": node.id,
        "data": data_items,
    }


# ---------------------------------------------------------------------------
# POST /v1/images/edits
# ---------------------------------------------------------------------------


@router.post("/images/edits")
async def create_image_edit(request: Request):
    t0 = time.perf_counter()
    form = await request.form()
    form_fields: Dict[str, Any] = {}
    try:
        model = str(form.get("model") or "qwen-image-edit-2.1").strip()
        gw_router = get_router()
        resolved_model = gw_router.resolve_model_alias(model)

        ok, key_rec, err_resp, err_msg, err_status = _authorize_request(
            request,
            model=model,
            resolved_model=resolved_model,
        )
        if not ok:
            _log_request(
                request=request,
                t0=t0,
                status_code=err_status,
                model=model,
                key_rec=key_rec,
                error_detail=err_msg,
            )
            return err_resp

        prompt = str(form.get("prompt") or "").strip()
        if not prompt:
            _log_request(
                request=request,
                t0=t0,
                status_code=400,
                model=model,
                key_rec=key_rec,
                error_detail="prompt is required",
            )
            return _openai_error(400, "'prompt' is required for image editing")

        uploaded_images: List[Tuple[str, bytes, str]] = []
        for field_name, val in form.multi_items():
            if field_name in ("image", "image[]", "images", "image2", "image3", "image4") and hasattr(val, "read"):
                raw = await val.read()
                if raw:
                    fname = getattr(val, "filename", None) or f"{field_name}.png"
                    ctype = getattr(val, "content_type", None) or "image/png"
                    uploaded_images.append((fname, raw, ctype))
            elif not hasattr(val, "read"):
                form_fields[field_name] = val

        if not uploaded_images:
            _log_request(
                request=request,
                t0=t0,
                status_code=400,
                model=model,
                key_rec=key_rec,
                error_detail="image file is required",
            )
            return _openai_error(400, "At least one 'image' multipart file is required")

        size = str(form.get("size")) if form.get("size") else None
        width = int(form["width"]) if form.get("width") else None
        height = int(form["height"]) if form.get("height") else None
        n = max(1, min(4, int(form.get("n") or 1)))
        steps = int(form["steps"]) if form.get("steps") else None
        seed = int(form.get("seed") or -1)
        response_format = str(form.get("response_format") or "url").lower()
    finally:
        await form.close()

    strategy, group_id, session_key = _extract_routing_context(request, form_fields, key_rec)
    rl = get_rate_limiter()
    try:
        async with rl.acquire_key_slot(
            key_rec.id if key_rec else None,
            key_rec.max_concurrency if key_rec else 0,
        ):
            result = await gw_router.edit_images(
                prompt=prompt,
                images=uploaded_images,
                model=model,
                size=size,
                width=width,
                height=height,
                steps=steps,
                seed=seed,
                n=n,
                api_key_id=key_rec.id if key_rec else None,
                strategy=strategy,
                group_id=group_id,
                session_key=session_key,
            )
    except ConcurrencyLimitError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=429,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
        )
        return JSONResponse(status_code=429, content=exc.to_payload(), headers=exc.headers)
    except NoOnlineNodeError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=503,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
        )
        return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)
    except Exception as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=502,
            model=model,
            key_rec=key_rec,
            error_detail=str(exc),
        )
        return _openai_error(502, f"上游图像编辑失败: {exc}", err_type="upstream_error")

    node = result["node"]
    job = result["job"]
    base_url = _public_base_url(request)
    data_items: List[Dict[str, Any]] = []
    for f in result["files"]:
        if response_format == "b64_json":
            data_items.append(
                {
                    "b64_json": base64.b64encode(f["bytes"]).decode("ascii"),
                    "revised_prompt": prompt,
                }
            )
        else:
            data_items.append(
                {
                    "url": f"{base_url}{f['media_url']}",
                    "media_path": f["media_url"],
                    "revised_prompt": prompt,
                }
            )

    if key_rec:
        get_db().increment_api_key_usage(key_rec.id)
    _log_request(
        request=request,
        t0=t0,
        status_code=200,
        model=model,
        key_rec=key_rec,
        node_id=node.id,
        node_name=node.name,
        request_meta={
            "job_id": job.id,
            "input_images": len(uploaded_images),
            "resolved_model": result.get("resolved_model", resolved_model),
        },
    )
    return {
        "created": int(time.time()),
        "job_id": job.id,
        "model": model,
        "resolved_model": result.get("resolved_model", resolved_model),
        "node_id": node.id,
        "data": data_items,
    }


# ---------------------------------------------------------------------------
# POST/GET /v1/videos/generations
# ---------------------------------------------------------------------------


@router.post("/videos/generations")
async def create_video_generation(request: Request):
    t0 = time.perf_counter()
    ctype = request.headers.get("content-type", "").lower()

    prompt = ""
    model = "minimax-h3"
    mode = "t2v"
    precision: Optional[str] = None
    speed: Optional[str] = None
    width = 1344
    height = 768
    duration = 5.0
    frames: Optional[int] = None
    fps = 16
    steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    negative_prompt = ""
    seed = -1
    first_frame: Optional[Tuple[str, bytes, str]] = None
    last_frame: Optional[Tuple[str, bytes, str]] = None
    raw_params: Dict[str, Any] = {}

    if "application/json" in ctype:
        try:
            body = await request.json()
        except Exception:
            _log_request(request=request, t0=t0, status_code=400, error_detail="Invalid JSON body")
            return _openai_error(400, "Invalid JSON request body")
        raw_params = body if isinstance(body, dict) else {}
        prompt = str(raw_params.get("prompt") or "").strip()
        model = str(raw_params.get("model") or "minimax-h3").strip()
        mode = str(raw_params.get("mode") or "t2v").strip()
        precision = str(raw_params["precision"]).strip() if raw_params.get("precision") else None
        speed = str(raw_params["speed"]).strip() if raw_params.get("speed") else None
        width = int(raw_params.get("width", 1344))
        height = int(raw_params.get("height", 768))
        duration = float(raw_params.get("duration", 5.0))
        if raw_params.get("frames") is not None:
            frames = int(raw_params["frames"])
        elif raw_params.get("num_frames") is not None:
            frames = int(raw_params["num_frames"])
        fps = int(raw_params.get("fps", 16))
        if raw_params.get("steps") is not None:
            steps = int(raw_params["steps"])
        if raw_params.get("cfg_scale") is not None:
            cfg_scale = float(raw_params["cfg_scale"])
        elif raw_params.get("guidance_scale") is not None:
            cfg_scale = float(raw_params["guidance_scale"])
        negative_prompt = str(raw_params.get("negative_prompt") or "")
        seed = int(raw_params.get("seed", -1))
        if isinstance(raw_params.get("first_frame"), str):
            first_frame = _decode_data_uri(raw_params["first_frame"])
        if isinstance(raw_params.get("last_frame"), str):
            last_frame = _decode_data_uri(raw_params["last_frame"])
    else:
        form = await request.form()
        try:
            for k, v in form.multi_items():
                if not hasattr(v, "read"):
                    raw_params[k] = v
            prompt = str(form.get("prompt") or "").strip()
            model = str(form.get("model") or "minimax-h3").strip()
            mode = str(form.get("mode") or "t2v").strip()
            precision = str(form["precision"]).strip() if form.get("precision") else None
            speed = str(form["speed"]).strip() if form.get("speed") else None
            width = int(form.get("width") or 1344)
            height = int(form.get("height") or 768)
            duration = float(form.get("duration") or 5.0)
            if form.get("frames"):
                frames = int(form["frames"])
            elif form.get("num_frames"):
                frames = int(form["num_frames"])
            if form.get("fps"):
                fps = int(form["fps"])
            if form.get("steps"):
                steps = int(form["steps"])
            if form.get("cfg_scale"):
                cfg_scale = float(form["cfg_scale"])
            elif form.get("guidance_scale"):
                cfg_scale = float(form["guidance_scale"])
            negative_prompt = str(form.get("negative_prompt") or "")
            seed = int(form.get("seed") or -1)
            ff = form.get("first_frame")
            if ff is not None and hasattr(ff, "read"):
                raw = await ff.read()
                if raw:
                    first_frame = (
                        getattr(ff, "filename", "first.png") or "first.png",
                        raw,
                        getattr(ff, "content_type", "image/png") or "image/png",
                    )
            lf = form.get("last_frame")
            if lf is not None and hasattr(lf, "read"):
                raw = await lf.read()
                if raw:
                    last_frame = (
                        getattr(lf, "filename", "last.png") or "last.png",
                        raw,
                        getattr(lf, "content_type", "image/png") or "image/png",
                    )
        finally:
            await form.close()

    gw_router = get_router()
    resolved_model = gw_router.resolve_model_alias(model)
    ok, key_rec, err_resp, err_msg, err_status = _authorize_request(
        request,
        model=model,
        resolved_model=resolved_model,
    )
    if not ok:
        _log_request(
            request=request,
            t0=t0,
            status_code=err_status,
            model=model,
            key_rec=key_rec,
            error_detail=err_msg,
        )
        return err_resp

    if not prompt:
        _log_request(
            request=request,
            t0=t0,
            status_code=400,
            model=model,
            key_rec=key_rec,
            error_detail="prompt is required",
        )
        return _openai_error(400, "'prompt' is required and cannot be empty")

    if mode == "t2v":
        first_frame = None
        last_frame = None
    elif mode == "i2v":
        last_frame = None

    strategy, group_id, session_key = _extract_routing_context(request, raw_params, key_rec)
    rl = get_rate_limiter()
    custom_wf = recipe_studio.find_custom_workflow_recipe_for_model(resolved_model)
    try:
        async with rl.acquire_key_slot(
            key_rec.id if key_rec else None,
            key_rec.max_concurrency if key_rec else 0,
        ):
            if custom_wf is not None:
                job_rec, node = await _start_custom_comfyui_video_job(
                    gw_router,
                    custom_wf,
                    prompt=prompt,
                    model=model,
                    resolved_model=resolved_model,
                    mode=mode,
                    width=width,
                    height=height,
                    duration=duration,
                    steps=int(raw_params["steps"]) if raw_params.get("steps") is not None else None,
                    cfg_scale=float(raw_params["cfg_scale"]) if raw_params.get("cfg_scale") is not None else None,
                    negative_prompt=str(raw_params.get("negative_prompt") or ""),
                    seed=seed,
                    first_frame=first_frame,
                    last_frame=last_frame,
                    api_key_id=key_rec.id if key_rec else None,
                    strategy=strategy,
                    group_id=group_id,
                    session_key=session_key,
                )
            else:
                job_rec, node = await gw_router.start_video_job(
                    prompt=prompt,
                    model=model,
                    mode=mode,
                    precision=precision,
                    speed=speed,
                    width=width,
                    height=height,
                    duration=duration,
                    frames=frames,
                    fps=fps,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    first_frame=first_frame,
                    last_frame=last_frame,
                    api_key_id=key_rec.id if key_rec else None,
                    strategy=strategy,
                    group_id=group_id,
                    session_key=session_key,
                )
            if key_rec:
                get_db().increment_api_key_usage(key_rec.id)
    except ConcurrencyLimitError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=429,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
            request_payload=raw_params,
            response_summary={"error": exc.message},
        )
        return JSONResponse(status_code=429, content=exc.to_payload(), headers=exc.headers)
    except NoOnlineNodeError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=503,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
            request_payload=raw_params,
            response_summary={"error": exc.message},
        )
        return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)
    except Exception as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=502,
            model=model,
            key_rec=key_rec,
            error_detail=str(exc),
            request_payload=raw_params,
            response_summary={"error": str(exc)},
        )
        return _openai_error(502, f"视频任务启动失败: {exc}", err_type="upstream_error")

    _log_request(
        request=request,
        t0=t0,
        status_code=200,
        model=model,
        key_rec=key_rec,
        node_id=node.id,
        node_name=node.name,
        request_meta={
            "job_id": job_rec.id,
            "mode": mode,
            "frames": job_rec.frames,
            "resolved_model": job_rec.model,
        },
        request_payload=raw_params,
        response_summary={
            "job_id": job_rec.id,
            "status": job_rec.status,
            "model": job_rec.model,
            "node_id": node.id,
            "frames": job_rec.frames,
        },
        replayable=(first_frame is None and last_frame is None),
    )
    return {
        "id": job_rec.id,
        "job_id": job_rec.id,
        "object": "video.generation",
        "status": job_rec.status,
        "stage": job_rec.stage,
        "model": job_rec.model,
        "requested_model": model,
        "resolved_model": job_rec.model,
        "node_id": node.id,
        "mode": job_rec.mode,
        "precision": job_rec.precision,
        "speed": job_rec.speed,
        "width": job_rec.width,
        "height": job_rec.height,
        "duration": job_rec.duration,
        "frames": job_rec.frames,
        "total_steps": job_rec.total_steps,
        "seed": job_rec.seed,
        "created": int(time.time()),
    }


@router.get("/videos/generations/{job_id}")
async def get_video_generation(job_id: str, request: Request):
    ok, key_rec, err_resp, _, _ = _authorize_request(request, consume_rpm=False)
    if not ok:
        return err_resp

    job = get_router().get_job_view(job_id)
    if not job:
        return _openai_error(404, f"Video generation job '{job_id}' not found", err_type="not_found_error")

    base_url = _public_base_url(request)
    vurl = job.get("video_url") or job.get("output_url")
    abs_vurl = f"{base_url}{vurl}" if (vurl and vurl.startswith("/")) else vurl

    return {
        "id": job["id"],
        "job_id": job["id"],
        "object": "video.generation",
        "status": job.get("status"),
        "stage": job.get("stage"),
        "model": job.get("model"),
        "node_id": job.get("node_id"),
        "step": job.get("step", 0),
        "total_steps": job.get("total_steps", 0),
        "progress_pct": job.get("progress_pct", 0),
        "sec_per_step": job.get("sec_per_step"),
        "eta_sec": job.get("eta_sec"),
        "elapsed_sec": job.get("elapsed_sec", 0.0),
        "frames": job.get("frames"),
        "width": job.get("width"),
        "height": job.get("height"),
        "duration": job.get("duration"),
        "seed": job.get("seed"),
        "ws_connected": job.get("ws_connected", False),
        "video_url": vurl,
        "video_full_url": abs_vurl,
        "output_url": vurl,
        "filename": job.get("filename"),
        "file_size_mb": job.get("file_size_mb"),
        "error": job.get("error"),
        "created_at": job.get("created_at"),
        "completed_at": job.get("completed_at"),
    }


@router.post("/videos/generations/{job_id}/cancel")
async def cancel_video_generation(job_id: str, request: Request):
    t0 = time.perf_counter()
    ok, key_rec, err_resp, err_msg, err_status = _authorize_request(request, consume_rpm=False)
    if not ok:
        _log_request(request=request, t0=t0, status_code=err_status, key_rec=key_rec, error_detail=err_msg)
        return err_resp

    try:
        res = await get_router().cancel_video_job(job_id)
    except KeyError:
        _log_request(request=request, t0=t0, status_code=404, key_rec=key_rec, error_detail="Job not found")
        return _openai_error(404, f"Video generation job '{job_id}' not found", err_type="not_found_error")

    _log_request(request=request, t0=t0, status_code=200, key_rec=key_rec, request_meta={"job_id": job_id})
    return res


# ---------------------------------------------------------------------------
# POST /v1/chat/completions (Multimodal Chat Adapter + True Incremental SSE)
# ---------------------------------------------------------------------------


def _extract_chat_prompt_and_images(messages: List[Dict[str, Any]]) -> Tuple[str, List[Tuple[str, bytes, str]]]:
    """Extract latest user prompt text and any inline data-URI images from OpenAI chat messages."""
    text_parts: List[str] = []
    images: List[Tuple[str, bytes, str]] = []

    user_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    target_msgs = user_msgs[-1:] if user_msgs else messages[-1:]
    for msg in target_msgs:
        content = msg.get("content")
        if isinstance(content, str):
            text_parts.append(content.strip())
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text" and isinstance(part.get("text"), str):
                    text_parts.append(part["text"].strip())
                elif ptype == "image_url":
                    img_obj = part.get("image_url")
                    uri = img_obj.get("url") if isinstance(img_obj, dict) else (img_obj if isinstance(img_obj, str) else "")
                    decoded = _decode_data_uri(uri or "")
                    if decoded:
                        images.append(decoded)

    return "\n".join(p for p in text_parts if p).strip(), images


def _chat_completion_payload(
    *,
    model: str,
    content: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    payload: Dict[str, Any] = {
        "id": cid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }
    if meta:
        payload["colab2api"] = meta
    return payload


def _sse_chunk_line(
    cid: str,
    created: int,
    model: str,
    delta: Dict[str, Any],
    *,
    finish_reason: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    chunk: Dict[str, Any] = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if meta:
        chunk["colab2api"] = meta
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


@router.post("/chat/completions")
async def create_chat_completion(request: Request):
    t0 = time.perf_counter()
    try:
        body = await request.json()
    except Exception:
        _log_request(request=request, t0=t0, status_code=400, error_detail="Invalid JSON body")
        return _openai_error(400, "Invalid JSON request body")

    model = str(body.get("model") or "qwen-image-2.1-turbo").strip()
    gw_router = get_router()
    resolved_model = gw_router.resolve_model_alias(model)

    ok, key_rec, err_resp, err_msg, err_status = _authorize_request(
        request,
        model=model,
        resolved_model=resolved_model,
    )
    if not ok:
        _log_request(
            request=request,
            t0=t0,
            status_code=err_status,
            model=model,
            key_rec=key_rec,
            error_detail=err_msg,
        )
        return err_resp

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        _log_request(
            request=request,
            t0=t0,
            status_code=400,
            model=model,
            key_rec=key_rec,
            error_detail="messages is required",
        )
        return _openai_error(400, "'messages' must be a non-empty list")

    prompt, inline_images = _extract_chat_prompt_and_images(messages)
    if not prompt:
        _log_request(
            request=request,
            t0=t0,
            status_code=400,
            model=model,
            key_rec=key_rec,
            error_detail="empty user prompt",
        )
        return _openai_error(400, "Could not extract text prompt from messages")

    stream = bool(body.get("stream", False))
    base_url = _public_base_url(request)
    strategy, group_id, session_key = _extract_routing_context(request, body, key_rec)
    rl = get_rate_limiter()

    # ------------------------------------------------------------------
    # Native `openai_http` (vLLM OpenAI) Passthrough (JSON & true SSE stream)
    # ------------------------------------------------------------------
    if _is_openai_http_model(
        resolved_model,
        gw_router,
        strategy=strategy,
        group_id=group_id,
        session_key=session_key,
        api_key_id=key_rec.id if key_rec else None,
    ):
        if stream:
            candidates = gw_router.select_candidates(
                resolved_model,
                strategy=strategy,
                group_id=group_id,
                session_key=session_key,
                api_key_id=key_rec.id if key_rec else None,
                advance_cursor=True,
            )
            if not candidates:
                exc = gw_router.raise_no_online_node(model, group_id=group_id)
                _log_request(
                    request=request,
                    t0=t0,
                    status_code=503,
                    model=model,
                    key_rec=key_rec,
                    error_detail=exc.message,
                    request_payload=body,
                    response_summary={"error": exc.message},
                )
                return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)

            key_slot_held = False
            if key_rec and int(key_rec.max_concurrency or 0) > 0:
                if not rl.try_acquire_key_slot(key_rec.id, int(key_rec.max_concurrency)):
                    slot_exc = ConcurrencyLimitError(
                        f"API key concurrency limit reached ({rl.get_key_in_flight(key_rec.id)}/{key_rec.max_concurrency})",
                        scope="api_key",
                        target_id=key_rec.id,
                        limit=int(key_rec.max_concurrency),
                        in_flight=rl.get_key_in_flight(key_rec.id),
                        retry_after=2,
                    )
                    _log_request(
                        request=request,
                        t0=t0,
                        status_code=429,
                        model=model,
                        key_rec=key_rec,
                        error_detail=slot_exc.message,
                        request_payload=body,
                        response_summary={"error": slot_exc.message},
                    )
                    return JSONResponse(status_code=429, content=slot_exc.to_payload(), headers=slot_exc.headers)
                key_slot_held = True

            # Connect to first healthy upstream candidate before flushing SSE headers
            stack = contextlib.AsyncExitStack()
            chosen_node: Optional[NodeRecord] = None
            upstream_resp: Optional[httpx.Response] = None
            chosen_upstream_model = resolved_model
            node_slot_held = False
            half_open_held = False
            last_err: Optional[Exception] = None
            last_slot_err: Optional[ConcurrencyLimitError] = None

            try:
                for cand in candidates:
                    cand_ho = False
                    if (cand.circuit_state or "").lower() == "half_open":
                        if not gw_router._claim_half_open_probe(cand.id):
                            continue
                        cand_ho = True
                    eff_cap = gw_router.effective_node_concurrency(cand)
                    if not rl.try_acquire_node_slot(cand.id, eff_cap):
                        if cand_ho:
                            gw_router._release_half_open_probe(cand.id)
                        last_slot_err = ConcurrencyLimitError(
                            f"Node '{cand.id}' concurrency saturated",
                            scope="node",
                            target_id=cand.id,
                            limit=eff_cap,
                            in_flight=rl.get_node_in_flight(cand.id),
                        )
                        continue

                    cand_stack = contextlib.AsyncExitStack()
                    try:
                        cand_url = (cand.public_url or "").rstrip("/")
                        up_model = _resolve_upstream_openai_model(gw_router, resolved_model, cand)
                        up_payload = _build_upstream_openai_chat_payload(body, upstream_model=up_model, stream=True)
                        client = await cand_stack.enter_async_context(
                            make_httpx_client(
                                cand_url,
                                timeout=300.0,
                                auth_token=(cand.extra_config or {}).get("auth_token"),
                                proxy_override=resolve_node_http_proxy(cand, get_db()),
                                extra_config=cand.extra_config,
                            )
                        )
                        resp = await cand_stack.enter_async_context(
                            client.stream("POST", f"{cand_url}/v1/chat/completions", json=up_payload)
                        )
                        if resp.status_code >= 500:
                            err_body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                            raise RuntimeError(f"vLLM upstream HTTP {resp.status_code}: {err_body}")
                        if resp.status_code >= 400:
                            err_body = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                            await cand_stack.aclose()
                            rl.release_node_slot(cand.id)
                            if cand_ho:
                                gw_router._release_half_open_probe(cand.id)
                            if key_slot_held and key_rec:
                                rl.release_key_slot(key_rec.id)
                            _log_request(
                                request=request,
                                t0=t0,
                                status_code=resp.status_code,
                                model=model,
                                key_rec=key_rec,
                                node_id=cand.id,
                                node_name=cand.name,
                                error_detail=err_body,
                                request_payload=body,
                                response_summary={"error": err_body},
                            )
                            return _openai_error(resp.status_code, err_body or f"Upstream HTTP {resp.status_code}")

                        gw_router.db.touch_node_used(cand.id)
                        stack = cand_stack
                        chosen_node = cand
                        upstream_resp = resp
                        chosen_upstream_model = up_model
                        node_slot_held = True
                        half_open_held = cand_ho
                        break
                    except Exception as exc:
                        await cand_stack.aclose()
                        rl.release_node_slot(cand.id)
                        if cand_ho:
                            gw_router._release_half_open_probe(cand.id)
                        gw_router.record_node_failure(cand.id, str(exc), from_health_check=False)
                        last_err = exc
                        continue

                if chosen_node is None or upstream_resp is None:
                    if key_slot_held and key_rec:
                        rl.release_key_slot(key_rec.id)
                    if last_err is not None:
                        _log_request(
                            request=request,
                            t0=t0,
                            status_code=502,
                            model=model,
                            key_rec=key_rec,
                            error_detail=str(last_err),
                            request_payload=body,
                            response_summary={"error": str(last_err)},
                        )
                        return _openai_error(502, f"上游 vLLM 流式调用失败: {last_err}", err_type="upstream_error")
                    if last_slot_err is not None:
                        _log_request(
                            request=request,
                            t0=t0,
                            status_code=429,
                            model=model,
                            key_rec=key_rec,
                            error_detail=last_slot_err.message,
                            request_payload=body,
                            response_summary={"error": last_slot_err.message},
                        )
                        return JSONResponse(status_code=429, content=last_slot_err.to_payload(), headers=last_slot_err.headers)
                    exc = gw_router.raise_no_online_node(model, group_id=group_id)
                    return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)
            except BaseException:
                await stack.aclose()
                if chosen_node is not None and node_slot_held:
                    rl.release_node_slot(chosen_node.id)
                if chosen_node is not None and half_open_held:
                    gw_router._release_half_open_probe(chosen_node.id)
                if key_slot_held and key_rec:
                    rl.release_key_slot(key_rec.id)
                raise

            async def _vllm_sse_passthrough():
                final_status = 200
                err_detail: Optional[str] = None
                chunk_count = 0
                preview_parts: List[str] = []
                saw_done = False
                try:
                    assert upstream_resp is not None
                    async for raw_line in upstream_resp.aiter_lines():
                        if raw_line == "":
                            continue
                        if raw_line.startswith("data:"):
                            chunk_count += 1
                            payload_str = raw_line[5:].strip()
                            if payload_str == "[DONE]":
                                saw_done = True
                                yield "data: [DONE]\n\n"
                                break
                            if len(preview_parts) < 40:
                                try:
                                    parsed_ch = json.loads(payload_str)
                                    choices = parsed_ch.get("choices") or []
                                    if choices and isinstance(choices[0], dict):
                                        delta_txt = (choices[0].get("delta") or {}).get("content")
                                        if isinstance(delta_txt, str):
                                            preview_parts.append(delta_txt)
                                except Exception:
                                    pass
                            yield f"{raw_line}\n\n"
                        elif raw_line.startswith(":"):
                            yield f"{raw_line}\n\n"
                        else:
                            yield f"data: {raw_line}\n\n"
                    if not saw_done:
                        yield "data: [DONE]\n\n"
                    gw_router.record_node_success(chosen_node.id)
                    if key_rec:
                        get_db().increment_api_key_usage(key_rec.id)
                except Exception as exc:
                    final_status = 502
                    err_detail = str(exc)
                    gw_router.record_node_failure(chosen_node.id, str(exc), from_health_check=False)
                    err_chunk = {
                        "error": {"message": str(exc), "type": "upstream_error", "code": "stream_error"}
                    }
                    yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    await stack.aclose()
                    if node_slot_held:
                        rl.release_node_slot(chosen_node.id)
                    if half_open_held:
                        gw_router._release_half_open_probe(chosen_node.id)
                    if key_slot_held and key_rec:
                        rl.release_key_slot(key_rec.id)
                    _log_request(
                        request=request,
                        t0=t0,
                        status_code=final_status,
                        model=model,
                        key_rec=key_rec,
                        node_id=chosen_node.id,
                        node_name=chosen_node.name,
                        error_detail=err_detail,
                        request_meta={
                            "stream": True,
                            "backend_type": "openai_http",
                            "resolved_model": chosen_upstream_model,
                            "chunks": chunk_count,
                        },
                        request_payload=body,
                        response_summary={
                            "stream": True,
                            "chunks": chunk_count,
                            "content_preview": "".join(preview_parts)[:400],
                            "resolved_model": chosen_upstream_model,
                            "node_id": chosen_node.id,
                            "error": err_detail,
                        },
                        replayable=True,
                    )

            return StreamingResponse(
                _vllm_sse_passthrough(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        # Non-streaming `openai_http` JSON passthrough
        try:
            async with rl.acquire_key_slot(
                key_rec.id if key_rec else None,
                key_rec.max_concurrency if key_rec else 0,
            ):
                async def _call_vllm_json(node: NodeRecord) -> Tuple[int, Dict[str, Any], str]:
                    cand_url = (node.public_url or "").rstrip("/")
                    up_model = _resolve_upstream_openai_model(gw_router, resolved_model, node)
                    up_payload = _build_upstream_openai_chat_payload(body, upstream_model=up_model, stream=False)
                    async with make_httpx_client(
                        cand_url,
                        timeout=300.0,
                        auth_token=(node.extra_config or {}).get("auth_token"),
                        proxy_override=resolve_node_http_proxy(node, get_db()),
                        extra_config=node.extra_config,
                    ) as client:
                        resp = await client.post(f"{cand_url}/v1/chat/completions", json=up_payload)
                        if resp.status_code >= 500:
                            raise RuntimeError(f"vLLM upstream HTTP {resp.status_code}: {resp.text[:400]}")
                        try:
                            data_obj = resp.json()
                        except Exception:
                            data_obj = {"error": {"message": resp.text[:400]}}
                        return resp.status_code, data_obj, up_model

                node, (up_status, up_data, up_model) = await gw_router.execute_with_failover(
                    resolved_model,
                    _call_vllm_json,
                    strategy=strategy,
                    group_id=group_id,
                    session_key=session_key,
                    api_key_id=key_rec.id if key_rec else None,
                )
        except ConcurrencyLimitError as exc:
            _log_request(
                request=request,
                t0=t0,
                status_code=429,
                model=model,
                key_rec=key_rec,
                error_detail=exc.message,
                request_payload=body,
                response_summary={"error": exc.message},
            )
            return JSONResponse(status_code=429, content=exc.to_payload(), headers=exc.headers)
        except NoOnlineNodeError as exc:
            _log_request(
                request=request,
                t0=t0,
                status_code=503,
                model=model,
                key_rec=key_rec,
                error_detail=exc.message,
                request_payload=body,
                response_summary={"error": exc.message},
            )
            return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)
        except Exception as exc:
            _log_request(
                request=request,
                t0=t0,
                status_code=502,
                model=model,
                key_rec=key_rec,
                error_detail=str(exc),
                request_payload=body,
                response_summary={"error": str(exc)},
            )
            return _openai_error(502, f"上游 vLLM 调用失败: {exc}", err_type="upstream_error")

        if 200 <= up_status < 400 and key_rec:
            get_db().increment_api_key_usage(key_rec.id)

        if isinstance(up_data, dict):
            up_data.setdefault(
                "colab2api",
                {
                    "node_id": node.id,
                    "node_name": node.name,
                    "backend_type": "openai_http",
                    "resolved_model": up_model,
                    "kind": "chat",
                },
            )
        preview = ""
        if isinstance(up_data, dict) and isinstance(up_data.get("choices"), list) and up_data["choices"]:
            msg_obj = up_data["choices"][0].get("message") or {}
            preview = str(msg_obj.get("content") or "")[:400]

        _log_request(
            request=request,
            t0=t0,
            status_code=up_status,
            model=model,
            key_rec=key_rec,
            node_id=node.id,
            node_name=node.name,
            error_detail=None if up_status < 400 else str(up_data)[:300],
            request_meta={
                "stream": False,
                "backend_type": "openai_http",
                "resolved_model": up_model,
            },
            request_payload=body,
            response_summary={
                "status_code": up_status,
                "resolved_model": up_model,
                "node_id": node.id,
                "content_preview": preview,
                "usage": up_data.get("usage") if isinstance(up_data, dict) else None,
            },
            replayable=True,
        )
        return JSONResponse(status_code=up_status, content=up_data)

    is_img = _is_image_model(resolved_model)
    custom_wf = recipe_studio.find_custom_workflow_recipe_for_model(resolved_model)

    # ------------------------------------------------------------------
    # Incremental SSE streaming path (`stream: true`)
    # ------------------------------------------------------------------
    if stream:
        # Pre-flight candidate check so 503 (or Wake-on-Demand 503) is returned before headers flush
        candidates = gw_router.select_candidates(
            resolved_model,
            strategy=strategy,
            group_id=group_id,
            session_key=session_key,
            api_key_id=key_rec.id if key_rec else None,
            advance_cursor=False,
        )
        if not candidates:
            exc = gw_router.raise_no_online_node(model, group_id=group_id)
            _log_request(
                request=request,
                t0=t0,
                status_code=503,
                model=model,
                key_rec=key_rec,
                error_detail=exc.message,
            )
            return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)

        # Acquire key concurrency slot upfront so 429 is returned immediately if saturated
        slot_acquired = False
        if key_rec and int(key_rec.max_concurrency or 0) > 0:
            if not rl.try_acquire_key_slot(key_rec.id, int(key_rec.max_concurrency)):
                slot_exc = ConcurrencyLimitError(
                    f"API key concurrency limit reached ({rl.get_key_in_flight(key_rec.id)}/{key_rec.max_concurrency})",
                    scope="api_key",
                    target_id=key_rec.id,
                    limit=int(key_rec.max_concurrency),
                    in_flight=rl.get_key_in_flight(key_rec.id),
                    retry_after=2,
                )
                _log_request(
                    request=request,
                    t0=t0,
                    status_code=429,
                    model=model,
                    key_rec=key_rec,
                    error_detail=slot_exc.message,
                )
                return JSONResponse(status_code=429, content=slot_exc.to_payload(), headers=slot_exc.headers)
            slot_acquired = True

        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        keepalive_sec = max(0.2, min(15.0, float(body.get("keepalive_sec", 3.0))))

        async def _incremental_sse():
            node = None
            meta: Dict[str, Any] = {"resolved_model": resolved_model, "stream": True}
            final_status = 200
            err_detail: Optional[str] = None
            try:
                alias_note = f" -> `{resolved_model}`" if resolved_model != model else ""
                yield _sse_chunk_line(
                    cid,
                    created,
                    model,
                    {"role": "assistant", "content": f"> [Colab2API] 正在调度 `{model}`{alias_note}...\n\n"},
                    meta={"stage": "routing", "model": model, "resolved_model": resolved_model},
                )

                if is_img:
                    if custom_wf is not None:
                        coro = _execute_custom_comfyui_images(
                            gw_router,
                            custom_wf,
                            prompt=prompt,
                            model=model,
                            resolved_model=resolved_model,
                            size=body.get("size"),
                            width=int(body["width"]) if body.get("width") else None,
                            height=int(body["height"]) if body.get("height") else None,
                            steps=int(body["steps"]) if body.get("steps") is not None else None,
                            seed=int(body.get("seed", -1)),
                            n=int(body.get("n", 1)),
                            negative_prompt=str(body.get("negative_prompt") or ""),
                            cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
                            input_images=inline_images or None,
                            api_key_id=key_rec.id if key_rec else None,
                            strategy=strategy,
                            group_id=group_id,
                            session_key=session_key,
                        )
                    elif inline_images:
                        coro = gw_router.edit_images(
                            prompt=prompt,
                            images=inline_images,
                            model=model,
                            size=body.get("size"),
                            width=int(body["width"]) if body.get("width") else None,
                            height=int(body["height"]) if body.get("height") else None,
                            steps=int(body["steps"]) if body.get("steps") is not None else None,
                            seed=int(body.get("seed", -1)),
                            n=int(body.get("n", 1)),
                            api_key_id=key_rec.id if key_rec else None,
                            strategy=strategy,
                            group_id=group_id,
                            session_key=session_key,
                        )
                    else:
                        coro = gw_router.generate_images(
                            prompt=prompt,
                            model=model,
                            size=body.get("size"),
                            width=int(body["width"]) if body.get("width") else None,
                            height=int(body["height"]) if body.get("height") else None,
                            steps=int(body["steps"]) if body.get("steps") is not None else None,
                            seed=int(body.get("seed", -1)),
                            n=int(body.get("n", 1)),
                            negative_prompt=str(body.get("negative_prompt") or ""),
                            cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
                            api_key_id=key_rec.id if key_rec else None,
                            strategy=strategy,
                            group_id=group_id,
                            session_key=session_key,
                        )

                    gen_task = asyncio.create_task(coro)
                    yield ": keepalive\n\n"
                    tick = 0
                    while not gen_task.done():
                        try:
                            await asyncio.wait_for(asyncio.shield(gen_task), timeout=keepalive_sec)
                        except asyncio.TimeoutError:
                            tick += 1
                            yield ": keepalive\n\n"
                            elapsed_s = round(time.perf_counter() - t0, 1)
                            yield _sse_chunk_line(
                                cid,
                                created,
                                model,
                                {"content": f"> 图像渲染中... ({elapsed_s}s)\n"},
                                meta={"stage": "generating", "tick": tick, "elapsed_sec": elapsed_s},
                            )
                    res = await gen_task
                    node = res["node"]
                    job = res["job"]
                    if key_rec:
                        get_db().increment_api_key_usage(key_rec.id)
                    media_urls = [f"{base_url}{f['media_url']}" for f in res["files"]]
                    md_lines = [f"![{model}]({u})\n\n[下载原图]({u})" for u in media_urls]
                    content = "\n\n".join(md_lines)
                    meta = {
                        "job_id": job.id,
                        "node_id": node.id,
                        "node_name": node.name,
                        "media_urls": media_urls,
                        "resolved_model": res.get("resolved_model", resolved_model),
                        "kind": "image",
                        "stage": "completed",
                    }
                    yield _sse_chunk_line(cid, created, model, {"content": content}, meta=meta)
                else:
                    if custom_wf is not None:
                        job_rec, node = await _start_custom_comfyui_video_job(
                            gw_router,
                            custom_wf,
                            prompt=prompt,
                            model=model,
                            resolved_model=resolved_model,
                            mode="i2v" if inline_images else str(body.get("mode") or "t2v"),
                            width=int(body.get("width", 1280)),
                            height=int(body.get("height", 720)),
                            duration=float(body.get("duration", 5.0)),
                            steps=int(body["steps"]) if body.get("steps") is not None else None,
                            cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
                            negative_prompt=str(body.get("negative_prompt") or ""),
                            seed=int(body.get("seed", -1)),
                            first_frame=inline_images[0] if inline_images else None,
                            last_frame=inline_images[1] if len(inline_images) > 1 else None,
                            api_key_id=key_rec.id if key_rec else None,
                            strategy=strategy,
                            group_id=group_id,
                            session_key=session_key,
                        )
                    else:
                        job_rec, node = await gw_router.start_video_job(
                            prompt=prompt,
                            model=model,
                            mode="i2v" if inline_images else str(body.get("mode") or "t2v"),
                            precision=body.get("precision"),
                            speed=body.get("speed"),
                            width=int(body.get("width", 1344)),
                            height=int(body.get("height", 768)),
                            duration=float(body.get("duration", 5.0)),
                            frames=int(body["frames"]) if body.get("frames") is not None else (int(body["num_frames"]) if body.get("num_frames") is not None else None),
                            fps=int(body.get("fps", 16)),
                            steps=int(body["steps"]) if body.get("steps") is not None else None,
                            cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
                            negative_prompt=str(body.get("negative_prompt") or ""),
                            seed=int(body.get("seed", -1)),
                            first_frame=inline_images[0] if inline_images else None,
                            last_frame=inline_images[1] if len(inline_images) > 1 else None,
                            api_key_id=key_rec.id if key_rec else None,
                            strategy=strategy,
                            group_id=group_id,
                            session_key=session_key,
                        )
                    if key_rec:
                        get_db().increment_api_key_usage(key_rec.id)

                    status_url = f"{base_url}/v1/videos/generations/{job_rec.id}"
                    wait_flag = bool(body.get("wait", False))
                    yield _sse_chunk_line(
                        cid,
                        created,
                        model,
                        {
                            "content": (
                                f"> 已分配节点 **{node.name}**，任务 ID: `{job_rec.id}` "
                                f"({job_rec.frames} 帧 / {job_rec.total_steps} 步)\n\n"
                            )
                        },
                        meta={
                            "stage": "queued",
                            "job_id": job_rec.id,
                            "node_id": node.id,
                            "total_steps": job_rec.total_steps,
                            "progress_pct": 0,
                        },
                    )
                    yield ": keepalive\n\n"

                    video_url: Optional[str] = None
                    if wait_flag:
                        deadline = time.time() + float(body.get("wait_timeout", 300))
                        last_sig: Tuple[Any, ...] = ()
                        idle_polls = 0
                        while time.time() < deadline:
                            view = gw_router.get_job_view(job_rec.id)
                            if view:
                                st = view.get("status")
                                stage_txt = view.get("stage") or st
                                step_val = int(view.get("step") or 0)
                                tot_steps = int(view.get("total_steps") or job_rec.total_steps or 8)
                                pct = int(view.get("progress_pct") or 0)
                                sig = (st, stage_txt, step_val, pct)
                                if st == "completed":
                                    v = view.get("video_url") or view.get("output_url")
                                    video_url = f"{base_url}{v}" if (v and v.startswith("/")) else v
                                    break
                                if st in ("failed", "cancelled"):
                                    raise RuntimeError(view.get("error") or f"Job {st}")
                                if sig != last_sig:
                                    last_sig = sig
                                    idle_polls = 0
                                    yield _sse_chunk_line(
                                        cid,
                                        created,
                                        model,
                                        {"content": f"> [{pct}%] {stage_txt} ({step_val}/{tot_steps})\n"},
                                        meta={
                                            "stage": stage_txt,
                                            "status": st,
                                            "job_id": job_rec.id,
                                            "step": step_val,
                                            "total_steps": tot_steps,
                                            "progress_pct": pct,
                                            "eta_sec": view.get("eta_sec"),
                                        },
                                    )
                                else:
                                    idle_polls += 1
                                    if idle_polls % 3 == 0:
                                        yield ": keepalive\n\n"
                            await asyncio.sleep(0.5)

                    if video_url:
                        content = (
                            f"\n视频已生成完成：\n\n[观看 / 下载 MP4 视频]({video_url})\n\n"
                            f"- 任务 ID: `{job_rec.id}`\n"
                            f"- 节点: `{node.name}`\n"
                            f"- 进度查询: [{status_url}]({status_url})"
                        )
                    else:
                        content = (
                            f"已提交视频生成任务到 **{node.name}** (`{model}`)：\n\n"
                            f"- 任务 ID: `{job_rec.id}`\n"
                            f"- 帧数 / 步数: `{job_rec.frames}` 帧 / `{job_rec.total_steps}` 步\n"
                            f"- 进度查询: [{status_url}]({status_url})"
                        )
                    meta = {
                        "job_id": job_rec.id,
                        "node_id": node.id,
                        "node_name": node.name,
                        "status_url": status_url,
                        "video_url": video_url,
                        "media_urls": [video_url] if video_url else [],
                        "resolved_model": job_rec.model,
                        "kind": "video",
                        "stage": "completed" if video_url else "submitted",
                    }
                    yield _sse_chunk_line(cid, created, model, {"content": content}, meta=meta)

                yield _sse_chunk_line(cid, created, model, {}, finish_reason="stop", meta=meta)
                yield "data: [DONE]\n\n"
            except Exception as exc:
                final_status = 503 if isinstance(exc, NoOnlineNodeError) else 502
                err_detail = str(exc)
                yield _sse_chunk_line(
                    cid,
                    created,
                    model,
                    {"content": f"\n\n> [Colab2API 错误] {exc}\n"},
                    meta={"stage": "error", "error": str(exc)},
                )
                yield _sse_chunk_line(cid, created, model, {}, finish_reason="stop")
                yield "data: [DONE]\n\n"
            finally:
                if slot_acquired and key_rec:
                    rl.release_key_slot(key_rec.id)
                _log_request(
                    request=request,
                    t0=t0,
                    status_code=final_status,
                    model=model,
                    key_rec=key_rec,
                    node_id=node.id if node else None,
                    node_name=node.name if node else None,
                    error_detail=err_detail,
                    request_meta={
                        "job_id": meta.get("job_id"),
                        "stream": True,
                        "resolved_model": resolved_model,
                    },
                    request_payload=body,
                    response_summary={
                        "job_id": meta.get("job_id"),
                        "kind": meta.get("kind"),
                        "stage": meta.get("stage"),
                        "media_urls": meta.get("media_urls", []),
                        "error": err_detail,
                    },
                    replayable=True,
                )

        return StreamingResponse(
            _incremental_sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Non-streaming JSON completion path (`stream: false`)
    # ------------------------------------------------------------------
    try:
        async with rl.acquire_key_slot(
            key_rec.id if key_rec else None,
            key_rec.max_concurrency if key_rec else 0,
        ):
            if is_img:
                if custom_wf is not None:
                    res = await _execute_custom_comfyui_images(
                        gw_router,
                        custom_wf,
                        prompt=prompt,
                        model=model,
                        resolved_model=resolved_model,
                        size=body.get("size"),
                        width=int(body["width"]) if body.get("width") else None,
                        height=int(body["height"]) if body.get("height") else None,
                        steps=int(body["steps"]) if body.get("steps") is not None else None,
                        seed=int(body.get("seed", -1)),
                        n=int(body.get("n", 1)),
                        negative_prompt=str(body.get("negative_prompt") or ""),
                        cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
                        input_images=inline_images or None,
                        api_key_id=key_rec.id if key_rec else None,
                        strategy=strategy,
                        group_id=group_id,
                        session_key=session_key,
                    )
                elif inline_images:
                    res = await gw_router.edit_images(
                        prompt=prompt,
                        images=inline_images,
                        model=model,
                        size=body.get("size"),
                        n=int(body.get("n", 1)),
                        api_key_id=key_rec.id if key_rec else None,
                        strategy=strategy,
                        group_id=group_id,
                        session_key=session_key,
                    )
                else:
                    res = await gw_router.generate_images(
                        prompt=prompt,
                        model=model,
                        size=body.get("size"),
                        n=int(body.get("n", 1)),
                        api_key_id=key_rec.id if key_rec else None,
                        strategy=strategy,
                        group_id=group_id,
                        session_key=session_key,
                    )
                node = res["node"]
                job = res["job"]
                if key_rec:
                    get_db().increment_api_key_usage(key_rec.id)
                media_urls = [f"{base_url}{f['media_url']}" for f in res["files"]]
                md_lines = [f"![{model}]({u})\n\n[下载原图]({u})" for u in media_urls]
                content = "\n\n".join(md_lines)
                meta = {
                    "job_id": job.id,
                    "node_id": node.id,
                    "media_urls": media_urls,
                    "resolved_model": res.get("resolved_model", resolved_model),
                    "kind": "image",
                }
            else:
                if custom_wf is not None:
                    job_rec, node = await _start_custom_comfyui_video_job(
                        gw_router,
                        custom_wf,
                        prompt=prompt,
                        model=model,
                        resolved_model=resolved_model,
                        mode="i2v" if inline_images else str(body.get("mode") or "t2v"),
                        width=int(body.get("width", 1280)),
                        height=int(body.get("height", 720)),
                        duration=float(body.get("duration", 5.0)),
                        steps=int(body["steps"]) if body.get("steps") is not None else None,
                        cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
                        negative_prompt=str(body.get("negative_prompt") or ""),
                        seed=int(body.get("seed", -1)),
                        first_frame=inline_images[0] if inline_images else None,
                        last_frame=inline_images[1] if len(inline_images) > 1 else None,
                        api_key_id=key_rec.id if key_rec else None,
                        strategy=strategy,
                        group_id=group_id,
                        session_key=session_key,
                    )
                else:
                    job_rec, node = await gw_router.start_video_job(
                        prompt=prompt,
                        model=model,
                        mode="i2v" if inline_images else str(body.get("mode") or "t2v"),
                        precision=body.get("precision"),
                        speed=body.get("speed"),
                        width=int(body.get("width", 1344)),
                        height=int(body.get("height", 768)),
                        duration=float(body.get("duration", 5.0)),
                        frames=int(body["frames"]) if body.get("frames") is not None else (int(body["num_frames"]) if body.get("num_frames") is not None else None),
                        fps=int(body.get("fps", 16)),
                        steps=int(body["steps"]) if body.get("steps") is not None else None,
                        cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
                        negative_prompt=str(body.get("negative_prompt") or ""),
                        seed=int(body.get("seed", -1)),
                        first_frame=inline_images[0] if inline_images else None,
                        last_frame=inline_images[1] if len(inline_images) > 1 else None,
                        api_key_id=key_rec.id if key_rec else None,
                        strategy=strategy,
                        group_id=group_id,
                        session_key=session_key,
                    )
                if key_rec:
                    get_db().increment_api_key_usage(key_rec.id)

                wait_flag = bool(body.get("wait", False))
                status_url = f"{base_url}/v1/videos/generations/{job_rec.id}"
                video_url = None
                if wait_flag:
                    deadline = time.time() + float(body.get("wait_timeout", 300))
                    while time.time() < deadline:
                        view = gw_router.get_job_view(job_rec.id)
                        if view and view.get("status") == "completed":
                            v = view.get("video_url") or view.get("output_url")
                            video_url = f"{base_url}{v}" if (v and v.startswith("/")) else v
                            break
                        if view and view.get("status") in ("failed", "cancelled"):
                            raise RuntimeError(view.get("error") or f"Job {view.get('status')}")
                        await asyncio.sleep(1.5)

                if video_url:
                    content = f"视频已生成完成：\n\n[观看 / 下载 MP4 视频]({video_url})\n\n- 任务 ID: `{job_rec.id}`\n- 节点: `{node.name}`"
                else:
                    content = (
                        f"已提交视频生成任务到 **{node.name}** (`{model}`)：\n\n"
                        f"- 任务 ID: `{job_rec.id}`\n"
                        f"- 帧数 / 步数: `{job_rec.frames}` 帧 / `{job_rec.total_steps}` 步\n"
                        f"- 进度查询: [{status_url}]({status_url})"
                    )
                meta = {
                    "job_id": job_rec.id,
                    "node_id": node.id,
                    "status_url": status_url,
                    "video_url": video_url,
                    "media_urls": [video_url] if video_url else [],
                    "resolved_model": job_rec.model,
                    "kind": "video",
                }
    except ConcurrencyLimitError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=429,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
            request_payload=body,
            response_summary={"error": exc.message},
        )
        return JSONResponse(status_code=429, content=exc.to_payload(), headers=exc.headers)
    except NoOnlineNodeError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=503,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
            request_payload=body,
            response_summary={"error": exc.message},
        )
        return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)
    except Exception as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=502,
            model=model,
            key_rec=key_rec,
            error_detail=str(exc),
            request_payload=body,
            response_summary={"error": str(exc)},
        )
        return _openai_error(502, f"模型调用失败: {exc}", err_type="upstream_error")

    _log_request(
        request=request,
        t0=t0,
        status_code=200,
        model=model,
        key_rec=key_rec,
        node_id=node.id,
        node_name=node.name,
        request_meta={
            "job_id": meta["job_id"],
            "stream": False,
            "resolved_model": meta.get("resolved_model", resolved_model),
        },
        request_payload=body,
        response_summary={
            "job_id": meta["job_id"],
            "kind": meta.get("kind"),
            "media_urls": meta.get("media_urls", []),
            "content_preview": content[:300],
        },
        replayable=True,
    )
    return _chat_completion_payload(model=model, content=content, meta=meta)
