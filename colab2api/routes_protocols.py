"""Multi-protocol gateway routes: Gemini /v1beta/* adapter + pure-FastAPI MCP /mcp server."""

from __future__ import annotations

import asyncio
import base64
import hmac
import inspect
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from colab2api import __version__
from colab2api.config_io import _sanitize_extra_config
from colab2api.db import get_db
from colab2api.rate_limiter import (
    ConcurrencyLimitError,
    get_rate_limiter,
)
from colab2api.router import NoOnlineNodeError, compute_node_telemetry_extras, get_router
from colab2api.routes_openai import (
    _client_ip,
    _extract_routing_context,
    _is_image_model,
    _log_request,
    get_playground_token,
    resolve_public_base_url,
)
from colab2api.schemas import ApiKeyRecord, HubDeployRequest

router = APIRouter(tags=["Multi-Protocol & MCP"])

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SUPPORTED_VERSIONS = ("2025-03-26", "2024-11-05")

_ASPECT_RATIO_MAP: Dict[str, Tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "3:2": (1248, 832),
    "2:3": (832, 1248),
}

_HTTP_TO_GRPC_STATUS: Dict[int, str] = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    429: "RESOURCE_EXHAUSTED",
    500: "INTERNAL",
    502: "UNAVAILABLE",
    503: "UNAVAILABLE",
}


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


# ===========================================================================
# Shared Protocol Auth Helpers
# ===========================================================================


def _extract_protocol_token(request: Request) -> Optional[str]:
    """Extract API key from x-goog-api-key, ?key=, Authorization: Bearer, or x-api-key."""
    goog_key = request.headers.get("x-goog-api-key")
    if goog_key and goog_key.strip():
        return goog_key.strip()

    q_key = request.query_params.get("key")
    if q_key and q_key.strip():
        return q_key.strip()

    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok

    x_key = request.headers.get("x-api-key")
    if x_key and x_key.strip():
        return x_key.strip()
    return None


def _gemini_error(
    status_code: int,
    message: str,
    *,
    code: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    err_obj: Dict[str, Any] = {
        "code": status_code,
        "message": message,
        "status": _HTTP_TO_GRPC_STATUS.get(status_code, "UNKNOWN"),
    }
    if code:
        err_obj["reason"] = code
    if extra:
        err_obj.update(extra)
    content: Dict[str, Any] = {"error": err_obj, "detail": message}
    if extra and "waking_node_id" in extra:
        content["waking_node_id"] = extra["waking_node_id"]
    if extra and "retry_after" in extra:
        content["retry_after"] = extra["retry_after"]
    return JSONResponse(status_code=status_code, content=content, headers=headers or None)


def _authorize_gemini(
    request: Request,
    *,
    model: Optional[str] = None,
    resolved_model: Optional[str] = None,
    consume_rpm: bool = True,
) -> Tuple[bool, Optional[ApiKeyRecord], Optional[JSONResponse], Optional[str], int]:
    db = get_db()
    settings = db.get_settings()
    token = _extract_protocol_token(request)

    if not settings.require_api_key:
        if token:
            rec = db.get_api_key_by_secret(token)
            return True, rec, None, None, 200
        return True, None, None, None, 200

    is_playground = request.headers.get("x-colab2api-playground") == "1"
    if settings.allow_playground_bypass and is_playground and not token:
        provided_pg = (request.headers.get("x-playground-token") or "").strip()
        expected_pg = get_playground_token(request)
        if provided_pg and expected_pg and hmac.compare_digest(provided_pg, expected_pg):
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
        extra = {"retry_after": access.retry_after} if access.retry_after else None
        return (
            False,
            key_rec,
            _gemini_error(
                access.status_code,
                access.error or "Unauthorized",
                code=access.code,
                extra=extra,
                headers=access.headers,
            ),
            access.error,
            access.status_code,
        )
    return True, key_rec, None, None, 200


# ===========================================================================
# Gemini /v1beta Adapter
# ===========================================================================


def _format_gemini_model(entry: Dict[str, Any]) -> Dict[str, Any]:
    mid = str(entry.get("id") or "")
    kind = str(entry.get("kind") or "")
    methods = ["generateContent", "predict"] if kind in ("image", "image_edit") else ["generateContent"]
    out: Dict[str, Any] = {
        "name": f"models/{mid}",
        "baseModelId": entry.get("alias_of") or mid,
        "version": "2.1",
        "displayName": mid,
        "description": entry.get("description") or f"Colab2API {kind or 'model'} ({mid})",
        "inputTokenLimit": 32768,
        "outputTokenLimit": 8192,
        "supportedGenerationMethods": methods,
        "kind": kind,
        "online": bool(entry.get("online", False)),
        "onlineNodes": int(entry.get("online_nodes", 0)),
        "isAlias": bool(entry.get("is_alias", False)),
    }
    if entry.get("alias_of"):
        out["aliasOf"] = entry["alias_of"]
    return out


def _extract_gemini_contents(
    contents: Any,
) -> Tuple[str, List[Tuple[str, bytes, str]]]:
    """Extract text prompt and inlineData base64 images from Gemini `contents` payload."""
    text_parts: List[str] = []
    images: List[Tuple[str, bytes, str]] = []

    if isinstance(contents, str):
        return contents.strip(), images
    if isinstance(contents, dict):
        contents = [contents]
    if not isinstance(contents, list):
        return "", images

    # Prefer latest user turn if multiple turns exist, else scan all items
    user_items = [
        item for item in contents if isinstance(item, dict) and (item.get("role") or "user") == "user"
    ]
    target_items = user_items[-1:] if user_items else contents

    for idx_item, item in enumerate(target_items):
        if isinstance(item, str):
            text_parts.append(item.strip())
            continue
        if not isinstance(item, dict):
            continue
        parts = item.get("parts")
        if isinstance(parts, str):
            text_parts.append(parts.strip())
            continue
        if not isinstance(parts, list):
            if isinstance(item.get("text"), str):
                text_parts.append(item["text"].strip())
            continue
        for idx_part, part in enumerate(parts):
            if isinstance(part, str):
                text_parts.append(part.strip())
                continue
            if not isinstance(part, dict):
                continue
            if isinstance(part.get("text"), str) and part["text"].strip():
                text_parts.append(part["text"].strip())
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict):
                b64_data = inline.get("data")
                mime = str(inline.get("mimeType") or inline.get("mime_type") or "image/png")
                if isinstance(b64_data, str) and b64_data.strip():
                    try:
                        raw = base64.b64decode(b64_data.strip())
                        ext = mime.split("/")[-1].replace("jpeg", "jpg")
                        images.append((f"gemini_{idx_item}_{idx_part}.{ext}", raw, mime))
                    except Exception:
                        pass

    return "\n".join(p for p in text_parts if p).strip(), images


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


@router.get("/v1beta/models")
async def gemini_list_models(request: Request):
    t0 = time.perf_counter()
    ok, key_rec, err_resp, err_msg, err_status = _authorize_gemini(request)
    if not ok:
        _log_request(
            request=request,
            t0=t0,
            status_code=err_status,
            key_rec=key_rec,
            error_detail=err_msg,
        )
        return err_resp

    advertised = get_router().list_advertised_models()
    models = [_format_gemini_model(entry) for entry in advertised]
    _log_request(request=request, t0=t0, status_code=200, key_rec=key_rec)
    return {"models": models}


@router.get("/v1beta/models/{model_name:path}")
async def gemini_get_model(model_name: str, request: Request):
    t0 = time.perf_counter()
    clean_name = model_name.strip()
    if clean_name.startswith("models/"):
        clean_name = clean_name[7:]

    ok, key_rec, err_resp, err_msg, err_status = _authorize_gemini(request, consume_rpm=False)
    if not ok:
        _log_request(request=request, t0=t0, status_code=err_status, key_rec=key_rec, error_detail=err_msg)
        return err_resp

    for entry in get_router().list_advertised_models():
        if str(entry.get("id", "")).lower() == clean_name.lower():
            _log_request(request=request, t0=t0, status_code=200, model=clean_name, key_rec=key_rec)
            return _format_gemini_model(entry)

    _log_request(request=request, t0=t0, status_code=404, model=clean_name, key_rec=key_rec, error_detail="Model not found")
    return _gemini_error(404, f"Model 'models/{clean_name}' not found")


async def _handle_gemini_generate_content(request: Request, model: str, body: Dict[str, Any], t0: float):
    gw_router = get_router()
    resolved_model = gw_router.resolve_model_alias(model)

    ok, key_rec, err_resp, err_msg, err_status = _authorize_gemini(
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

    prompt, inline_images = _extract_gemini_contents(body.get("contents"))
    if not prompt:
        # Also allow direct `prompt` fallback if supplied
        prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        _log_request(
            request=request,
            t0=t0,
            status_code=400,
            model=model,
            key_rec=key_rec,
            error_detail="contents prompt is required",
        )
        return _gemini_error(400, "Could not extract text prompt from 'contents'")

    gen_cfg = body.get("generationConfig") or body.get("generation_config") or {}
    if not isinstance(gen_cfg, dict):
        gen_cfg = {}

    width = int(gen_cfg["width"]) if gen_cfg.get("width") else (int(body["width"]) if body.get("width") else None)
    height = int(gen_cfg["height"]) if gen_cfg.get("height") else (int(body["height"]) if body.get("height") else None)
    aspect = str(gen_cfg.get("aspectRatio") or gen_cfg.get("aspect_ratio") or "").strip()
    if (width is None or height is None) and aspect in _ASPECT_RATIO_MAP:
        aw, ah = _ASPECT_RATIO_MAP[aspect]
        width = width or aw
        height = height or ah

    size = gen_cfg.get("size") or body.get("size")
    steps = int(gen_cfg["steps"]) if gen_cfg.get("steps") is not None else None
    seed = int(gen_cfg.get("seed", body.get("seed", -1)))
    n = max(1, min(4, int(gen_cfg.get("candidateCount", gen_cfg.get("n", 1)))))
    strategy, group_id, session_key = _extract_routing_context(request, body, key_rec)
    base_url = resolve_public_base_url(request)
    is_img = _is_image_model(resolved_model)
    rl = get_rate_limiter()

    try:
        async with rl.acquire_key_slot(
            key_rec.id if key_rec else None,
            key_rec.max_concurrency if key_rec else 0,
        ):
            if is_img:
                if inline_images:
                    res = await gw_router.edit_images(
                        prompt=prompt,
                        images=inline_images,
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
                else:
                    res = await gw_router.generate_images(
                        prompt=prompt,
                        model=model,
                        size=size,
                        width=width,
                        height=height,
                        steps=steps,
                        seed=seed,
                        n=n,
                        negative_prompt=str(gen_cfg.get("negativePrompt") or body.get("negative_prompt") or ""),
                        api_key_id=key_rec.id if key_rec else None,
                        strategy=strategy,
                        group_id=group_id,
                        session_key=session_key,
                    )
                node = res["node"]
                job = res["job"]
                if key_rec:
                    get_db().increment_api_key_usage(key_rec.id)

                parts: List[Dict[str, Any]] = []
                media_urls: List[str] = []
                for f in res["files"]:
                    full_url = f"{base_url}{f['media_url']}"
                    media_urls.append(full_url)
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": base64.b64encode(f["bytes"]).decode("ascii"),
                            }
                        }
                    )
                parts.append(
                    {
                        "text": "\n".join(f"![{model}]({u})" for u in media_urls),
                    }
                )
                meta = {
                    "job_id": job.id,
                    "node_id": node.id,
                    "requested_model": model,
                    "resolved_model": res.get("resolved_model", resolved_model),
                    "media_urls": media_urls,
                    "kind": "image_edit" if inline_images else "image",
                }
            else:
                mode = (
                    "fl2v"
                    if len(inline_images) >= 2
                    else ("i2v" if len(inline_images) == 1 else str(gen_cfg.get("mode") or body.get("mode") or "t2v"))
                )
                job_rec, node = await gw_router.start_video_job(
                    prompt=prompt,
                    model=model,
                    mode=mode,
                    precision=gen_cfg.get("precision") or body.get("precision"),
                    speed=gen_cfg.get("speed") or body.get("speed"),
                    width=width or 1344,
                    height=height or 768,
                    duration=float(gen_cfg.get("duration", body.get("duration", 5.0))),
                    seed=seed,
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
                video_url: Optional[str] = None
                if bool(gen_cfg.get("wait", body.get("wait", False))):
                    deadline = time.time() + float(gen_cfg.get("waitTimeout", body.get("wait_timeout", 300)))
                    while time.time() < deadline:
                        view = gw_router.get_job_view(job_rec.id)
                        if view and view.get("status") == "completed":
                            v = view.get("video_url") or view.get("output_url")
                            video_url = f"{base_url}{v}" if (v and v.startswith("/")) else v
                            break
                        if view and view.get("status") in ("failed", "cancelled"):
                            raise RuntimeError(view.get("error") or f"Job {view.get('status')}")
                        await asyncio.sleep(1.0)

                if video_url:
                    txt = f"Video ready: [Download MP4]({video_url})\nJob ID: `{job_rec.id}`"
                else:
                    txt = (
                        f"Video job submitted to `{node.name}` (`{job_rec.model}`).\n"
                        f"Job ID: `{job_rec.id}`\n"
                        f"Status URL: {status_url}"
                    )
                parts = [{"text": txt}]
                meta = {
                    "job_id": job_rec.id,
                    "node_id": node.id,
                    "requested_model": model,
                    "resolved_model": job_rec.model,
                    "status_url": status_url,
                    "video_url": video_url,
                    "media_urls": [video_url] if video_url else [],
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
        )
        return _gemini_error(
            429,
            exc.message,
            code=exc.code,
            extra={"retry_after": exc.retry_after},
            headers=exc.headers,
        )
    except NoOnlineNodeError as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=503,
            model=model,
            key_rec=key_rec,
            error_detail=exc.message,
        )
        payload = exc.to_payload()
        err_meta = payload.get("error") if isinstance(payload, dict) else {}
        return _gemini_error(
            503,
            exc.message,
            code=err_meta.get("code", "no_online_node"),
            extra={
                k: v
                for k, v in (err_meta or {}).items()
                if k in ("waking_node_id", "waking_node_name", "retry_after", "recommended_recipe", "recommended_gpu")
            },
            headers=exc.headers,
        )
    except Exception as exc:
        _log_request(
            request=request,
            t0=t0,
            status_code=502,
            model=model,
            key_rec=key_rec,
            error_detail=str(exc),
        )
        return _gemini_error(502, f"Upstream generation failed: {exc}")

    prompt_tokens = _estimate_tokens(prompt)
    cand_tokens = max(1, len(parts) * 64)
    _log_request(
        request=request,
        t0=t0,
        status_code=200,
        model=model,
        key_rec=key_rec,
        node_id=node.id,
        node_name=node.name,
        request_meta={
            "protocol": "gemini_generateContent",
            "job_id": meta["job_id"],
            "resolved_model": meta["resolved_model"],
        },
    )
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": parts,
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": cand_tokens,
            "totalTokenCount": prompt_tokens + cand_tokens,
        },
        "modelVersion": meta["resolved_model"],
        "colab2api": meta,
    }


async def _handle_gemini_predict(request: Request, model: str, body: Dict[str, Any], t0: float):
    gw_router = get_router()
    resolved_model = gw_router.resolve_model_alias(model)

    ok, key_rec, err_resp, err_msg, err_status = _authorize_gemini(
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

    instances = body.get("instances")
    if not isinstance(instances, list) or not instances:
        _log_request(
            request=request,
            t0=t0,
            status_code=400,
            model=model,
            key_rec=key_rec,
            error_detail="instances list is required",
        )
        return _gemini_error(400, "'instances' must be a non-empty list")

    first_inst = instances[0] if isinstance(instances[0], dict) else {"prompt": str(instances[0])}
    prompt = str(first_inst.get("prompt") or first_inst.get("text") or "").strip()
    if not prompt:
        _log_request(
            request=request,
            t0=t0,
            status_code=400,
            model=model,
            key_rec=key_rec,
            error_detail="instance prompt is required",
        )
        return _gemini_error(400, "instances[0].prompt is required")

    params = body.get("parameters") or {}
    if not isinstance(params, dict):
        params = {}

    sample_count = max(1, min(4, int(params.get("sampleCount", params.get("n", 1)))))
    width = int(params["width"]) if params.get("width") else None
    height = int(params["height"]) if params.get("height") else None
    aspect = str(params.get("aspectRatio") or "").strip()
    if (width is None or height is None) and aspect in _ASPECT_RATIO_MAP:
        aw, ah = _ASPECT_RATIO_MAP[aspect]
        width = width or aw
        height = height or ah

    steps = int(params["steps"]) if params.get("steps") is not None else None
    seed = int(params.get("seed", -1))
    negative_prompt = str(params.get("negativePrompt") or params.get("negative_prompt") or "")
    cfg_scale = float(params["guidanceScale"]) if params.get("guidanceScale") is not None else None

    edit_images: List[Tuple[str, bytes, str]] = []
    img_field = first_inst.get("image")
    if isinstance(img_field, dict) and isinstance(img_field.get("bytesBase64Encoded"), str):
        try:
            mime = str(img_field.get("mimeType") or "image/png")
            raw = base64.b64decode(img_field["bytesBase64Encoded"])
            edit_images.append(("predict_input.png", raw, mime))
        except Exception:
            pass

    strategy, group_id, session_key = _extract_routing_context(request, body, key_rec)
    base_url = resolve_public_base_url(request)
    rl = get_rate_limiter()

    try:
        async with rl.acquire_key_slot(
            key_rec.id if key_rec else None,
            key_rec.max_concurrency if key_rec else 0,
        ):
            if edit_images:
                res = await gw_router.edit_images(
                    prompt=prompt,
                    images=edit_images,
                    model=model,
                    size=params.get("size"),
                    width=width,
                    height=height,
                    steps=steps,
                    seed=seed,
                    n=sample_count,
                    cfg_scale=cfg_scale,
                    api_key_id=key_rec.id if key_rec else None,
                    strategy=strategy,
                    group_id=group_id,
                    session_key=session_key,
                )
            else:
                res = await gw_router.generate_images(
                    prompt=prompt,
                    model=model,
                    size=params.get("size"),
                    width=width,
                    height=height,
                    steps=steps,
                    seed=seed,
                    n=sample_count,
                    negative_prompt=negative_prompt,
                    cfg_scale=cfg_scale,
                    api_key_id=key_rec.id if key_rec else None,
                    strategy=strategy,
                    group_id=group_id,
                    session_key=session_key,
                )
    except ConcurrencyLimitError as exc:
        _log_request(request=request, t0=t0, status_code=429, model=model, key_rec=key_rec, error_detail=exc.message)
        return _gemini_error(
            429,
            exc.message,
            code=exc.code,
            extra={"retry_after": exc.retry_after},
            headers=exc.headers,
        )
    except NoOnlineNodeError as exc:
        _log_request(request=request, t0=t0, status_code=503, model=model, key_rec=key_rec, error_detail=exc.message)
        payload = exc.to_payload()
        err_meta = payload.get("error") if isinstance(payload, dict) else {}
        return _gemini_error(
            503,
            exc.message,
            code=err_meta.get("code", "no_online_node"),
            extra={
                k: v
                for k, v in (err_meta or {}).items()
                if k in ("waking_node_id", "waking_node_name", "retry_after", "recommended_recipe", "recommended_gpu")
            },
            headers=exc.headers,
        )
    except Exception as exc:
        _log_request(request=request, t0=t0, status_code=502, model=model, key_rec=key_rec, error_detail=str(exc))
        return _gemini_error(502, f"Imagen predict failed: {exc}")

    node = res["node"]
    job = res["job"]
    if key_rec:
        get_db().increment_api_key_usage(key_rec.id)

    predictions: List[Dict[str, Any]] = []
    for f in res["files"]:
        predictions.append(
            {
                "bytesBase64Encoded": base64.b64encode(f["bytes"]).decode("ascii"),
                "mimeType": "image/png",
                "url": f"{base_url}{f['media_url']}",
                "prompt": prompt,
            }
        )

    _log_request(
        request=request,
        t0=t0,
        status_code=200,
        model=model,
        key_rec=key_rec,
        node_id=node.id,
        node_name=node.name,
        request_meta={
            "protocol": "gemini_predict",
            "job_id": job.id,
            "n": len(predictions),
            "resolved_model": res.get("resolved_model", resolved_model),
        },
    )
    return {
        "predictions": predictions,
        "colab2api": {
            "job_id": job.id,
            "node_id": node.id,
            "model": model,
            "resolved_model": res.get("resolved_model", resolved_model),
        },
    }


@router.post("/v1beta/models/{model_and_action:path}")
async def gemini_model_action(model_and_action: str, request: Request):
    """Dispatch `/v1beta/models/{model}:generateContent` and `/v1beta/models/{model}:predict`."""
    t0 = time.perf_counter()
    raw_path = model_and_action.strip()
    if raw_path.startswith("models/"):
        raw_path = raw_path[7:]

    model, sep, action = raw_path.rpartition(":")
    if not sep or not model or action not in ("generateContent", "streamGenerateContent", "predict"):
        _log_request(request=request, t0=t0, status_code=404, error_detail=f"Unsupported Gemini action: {model_and_action}")
        return _gemini_error(
            404,
            f"Unsupported Gemini model action '{model_and_action}'. Expected ':generateContent' or ':predict'.",
        )

    try:
        body = await request.json()
    except Exception:
        _log_request(request=request, t0=t0, status_code=400, model=model, error_detail="Invalid JSON body")
        return _gemini_error(400, "Invalid JSON request body")
    if not isinstance(body, dict):
        return _gemini_error(400, "Request body must be a JSON object")

    if action == "predict":
        return await _handle_gemini_predict(request, model.strip(), body, t0)
    return await _handle_gemini_generate_content(request, model.strip(), body, t0)


# ===========================================================================
# Pure-FastAPI Streamable HTTP MCP Server (`/mcp`, JSON-RPC 2.0)
# ===========================================================================


MCP_TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "list_models",
        "description": "List all available Colab2API models, enabled model-mapping aliases, and online GPU node counts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "online_only": {
                    "type": "boolean",
                    "description": "If true, return only models with at least one online GPU node.",
                    "default": False,
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_gpu_nodes",
        "description": "Inspect the GPU node pool: live online/offline status, VRAM usage, queue depth, in-flight slots, and circuit breaker state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Optional status filter (online, offline, stopped, provisioning, error).",
                },
                "recipe_id": {
                    "type": "string",
                    "description": "Optional recipe ID filter (minimax-h3, qwen-image-2.1, comfyui-base).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_cu_balance",
        "description": "Get aggregated Google Colab compute unit (CU) balance, hourly burn rate, runway hours, and orphan session counts across accounts.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_image",
        "description": "Generate one or more PNG images using pooled Qwen-Image-2.1 (or a mapped alias like dall-e-3). Returns public media URLs and job metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text prompt describing the desired image."},
                "model": {
                    "type": "string",
                    "description": "Model ID or enabled alias (default: qwen-image-2.1-turbo).",
                    "default": "qwen-image-2.1-turbo",
                },
                "size": {"type": "string", "description": "Image size such as 1024x1024 or 1344x768."},
                "width": {"type": "integer", "description": "Explicit width in pixels."},
                "height": {"type": "integer", "description": "Explicit height in pixels."},
                "steps": {"type": "integer", "description": "Diffusion steps (default: 8 for turbo, 40 for base)."},
                "seed": {"type": "integer", "description": "Random seed (-1 for random).", "default": -1},
                "n": {"type": "integer", "description": "Number of images (1-4).", "default": 1},
                "negative_prompt": {"type": "string", "description": "Optional negative prompt."},
                "cfg_scale": {"type": "number", "description": "Optional guidance scale."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_video",
        "description": "Start an asynchronous MiniMax-H3 video + native stereo audio generation job. Returns a job_id that can be polled via get_job_status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text prompt describing the video scene and sound."},
                "model": {
                    "type": "string",
                    "description": "Video model ID or enabled alias (default: minimax-h3).",
                    "default": "minimax-h3",
                },
                "mode": {"type": "string", "description": "Generation mode (t2v).", "default": "t2v"},
                "precision": {"type": "string", "description": "Optional precision override (bf16, int8)."},
                "speed": {"type": "string", "description": "Optional speed preset (turbo_4, turbo_8, full)."},
                "width": {"type": "integer", "default": 1344},
                "height": {"type": "integer", "default": 768},
                "duration": {"type": "number", "description": "Duration in seconds (1-15).", "default": 5.0},
                "seed": {"type": "integer", "default": -1},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_job_status",
        "description": "Inspect live status, stage, step progress, ETA, and output media URL of an image or video generation job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Job ID returned by generate_video or generate_image."}
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "stop_gpu_node",
        "description": "Safely stop a running GPU node to terminate Colab compute-unit (CU) billing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "ID of the GPU node to stop."}
            },
            "required": ["node_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_model_hub",
        "description": "Search open-source AI models across HuggingFace, ModelScope, Civitai, and Ollama with pre-flight VRAM & disk summaries and optional Colab GPU budget filtering (fits_gpu).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search keywords (leave empty for curated popular models).",
                    "default": "",
                },
                "source": {
                    "type": "string",
                    "description": "Source hub filter: all, huggingface, modelscope, civitai, or ollama.",
                    "default": "all",
                },
                "modality": {
                    "type": "string",
                    "description": "Modality filter: all, text, image, or video.",
                    "default": "all",
                },
                "fits_gpu": {
                    "type": "string",
                    "description": "Optional Colab GPU budget filter (T4, L4, A100, H100, G4) keeping only deployable models.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of model cards to return (1-60).",
                    "default": 10,
                },
                "sort": {
                    "type": "string",
                    "description": "Sort order (popular, recent, downloads, likes).",
                    "default": "popular",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "estimate_model_vram",
        "description": "Inspect any HuggingFace, ModelScope, Civitai, or Ollama model URL/ID and compute its pre-flight VRAM matrix, disk/cold-start/CU resource_plan, compatibility checks, and quantization variants.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_or_url": {
                    "type": "string",
                    "description": "Model URL or repo_id (e.g. 'Qwen/Qwen2.5-7B-Instruct', 'qwen3:8b', or full hub URL).",
                },
                "source": {
                    "type": "string",
                    "description": "Optional hub source hint (huggingface, modelscope, civitai, ollama).",
                },
                "selected_gpu": {
                    "type": "string",
                    "description": "Optional target Colab GPU tier to evaluate (T4, L4, A100, H100, G4).",
                },
                "precision": {
                    "type": "string",
                    "description": "Precision / quantization preset (auto, bf16, fp16, fp8, int8, awq, int4, q4_k_m, q8_0).",
                    "default": "auto",
                },
                "offload_mode": {
                    "type": "string",
                    "description": "CPU offload mode (auto, none, model, sequential).",
                    "default": "auto",
                },
                "variant_id": {
                    "type": "string",
                    "description": "Optional variant ID (GGUF filename, Ollama tag, or Civitai version ID).",
                },
                "base_model_repo": {
                    "type": "string",
                    "description": "Optional paired base model repo_id when estimating a LoRA adapter.",
                },
                "context_length": {
                    "type": "integer",
                    "description": "Optional LLM context length for KV-cache estimation.",
                    "default": 8192,
                },
                "max_resolution": {
                    "type": "integer",
                    "description": "Optional max image/video resolution in pixels.",
                },
                "max_frames": {
                    "type": "integer",
                    "description": "Optional max video frames.",
                    "default": 49,
                },
                "token": {
                    "type": "string",
                    "description": "Optional hub access token for gated model metadata inspection.",
                },
            },
            "required": ["query_or_url"],
            "additionalProperties": False,
        },
    },
    {
        "name": "deploy_hub_model",
        "description": "Deploy an open-source model from HuggingFace, ModelScope, Civitai, or Ollama onto a Colab GPU node with strict pre-flight VRAM, Colab disk, and LoRA base-model guardrails.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_or_url": {
                    "type": "string",
                    "description": "Model URL or repo_id to deploy.",
                },
                "gpu_tier": {
                    "type": "string",
                    "description": "Target Colab GPU tier (T4, L4, A100, H100, G4).",
                },
                "source": {
                    "type": "string",
                    "description": "Optional hub source hint (huggingface, modelscope, civitai, ollama).",
                },
                "precision": {
                    "type": "string",
                    "description": "Precision / quantization preset (default: auto).",
                    "default": "auto",
                },
                "offload_mode": {
                    "type": "string",
                    "description": "CPU offload mode (auto, none, model, sequential).",
                    "default": "auto",
                },
                "variant_id": {
                    "type": "string",
                    "description": "Optional variant ID (GGUF filename, Ollama tag, or Civitai version ID).",
                },
                "base_model_repo": {
                    "type": "string",
                    "description": "Required paired base model repo_id when deploying a LoRA adapter.",
                },
                "lora_scale": {
                    "type": "number",
                    "description": "LoRA adapter weight scale (0.05-2.0, default 0.85).",
                    "default": 0.85,
                },
                "is_lora": {
                    "type": "boolean",
                    "description": "Optional explicit LoRA flag.",
                },
                "allow_vram_overflow": {
                    "type": "boolean",
                    "description": "Expert override to bypass VRAM/disk guardrail blocks (default: false).",
                    "default": False,
                },
                "auto_deploy": {
                    "type": "boolean",
                    "description": "Start Colab VM deployment immediately (default: true; false registers node only).",
                    "default": True,
                },
                "name": {
                    "type": "string",
                    "description": "Optional custom display name for the ephemeral GPU node.",
                },
                "account_id": {
                    "type": "string",
                    "description": "Optional Colab account ID to provision on.",
                },
                "served_model_name": {
                    "type": "string",
                    "description": "Optional custom model ID advertised in /v1/models.",
                },
                "context_length": {
                    "type": "integer",
                    "description": "Optional LLM context length.",
                    "default": 8192,
                },
                "max_resolution": {
                    "type": "integer",
                    "description": "Optional max image/video resolution.",
                },
                "max_frames": {
                    "type": "integer",
                    "description": "Optional max video frames.",
                    "default": 49,
                },
                "drive_cache_enabled": {
                    "type": "boolean",
                    "description": "Enable Google Drive weight caching on the remote VM.",
                    "default": False,
                },
                "auto_idle_minutes": {
                    "type": "integer",
                    "description": "Auto-idle shutdown timeout in minutes (default: 30).",
                    "default": 30,
                },
                "token": {
                    "type": "string",
                    "description": "Optional HF/Civitai token for gated downloads.",
                },
            },
            "required": ["query_or_url", "gpu_tier"],
            "additionalProperties": False,
        },
    },
]

MCP_RESOURCES_SPEC: List[Dict[str, Any]] = [
    {
        "uri": "colab2api://models",
        "name": "Model Catalog & Aliases",
        "description": "Live catalog of recipe models, custom node models, and enabled model-mapping aliases.",
        "mimeType": "application/json",
    },
    {
        "uri": "colab2api://nodes",
        "name": "GPU Pool Nodes",
        "description": "Real-time GPU node telemetry, queue depth, in-flight load, and circuit breaker states.",
        "mimeType": "application/json",
    },
    {
        "uri": "colab2api://accounts/cu",
        "name": "Colab CU Balance",
        "description": "Aggregated compute unit balance, hourly burn rate, runway, and orphan sessions.",
        "mimeType": "application/json",
    },
    {
        "uri": "colab2api://analytics/24h",
        "name": "24h Gateway Analytics",
        "description": "24-hour hourly request volume, latency, error rate, CU burn, and model distribution.",
        "mimeType": "application/json",
    },
]


def _jsonrpc_result(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _mcp_tool_ok(data: Any) -> Dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
        "structuredContent": data if isinstance(data, dict) else {"value": data},
        "isError": False,
    }


def _mcp_tool_error(message: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"error": message}
    if details:
        payload.update(details)
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "structuredContent": payload,
        "isError": True,
    }


def _compute_cu_balance_snapshot() -> Dict[str, Any]:
    accounts = get_db().list_accounts()
    total_balance = round(sum(float(a.balance_cu or 0.0) for a in accounts), 2)
    total_burn = round(sum(float(a.usage_rate_cu_hr or 0.0) for a in accounts), 2)
    orphan_count = sum(len(a.orphan_sessions or []) for a in accounts)
    runway_hours = round(total_balance / total_burn, 1) if total_burn > 0 else None
    return {
        "total_balance_cu": total_balance,
        "total_burn_rate_cu_hr": total_burn,
        "estimated_runway_hours": runway_hours,
        "orphan_sessions_count": orphan_count,
        "accounts_count": len(accounts),
        "accounts": [
            {
                "id": a.id,
                "name": a.name,
                "email": a.email,
                "status": a.status,
                "token_status": a.token_status,
                "balance_cu": a.balance_cu,
                "usage_rate_cu_hr": a.usage_rate_cu_hr,
                "active_assignments": a.active_assignments,
                "orphan_count": len(a.orphan_sessions or []),
            }
            for a in accounts
        ],
    }


def _authorize_mcp(
    request: Request,
) -> Tuple[bool, Optional[ApiKeyRecord], Optional[int], Optional[str], Dict[str, str]]:
    db = get_db()
    settings = db.get_settings()
    token = _extract_protocol_token(request)

    if not settings.require_api_key:
        rec = db.get_api_key_by_secret(token) if token else None
        return True, rec, 200, None, {}

    is_playground = request.headers.get("x-colab2api-playground") == "1"
    if settings.allow_playground_bypass and is_playground and not token:
        provided_pg = (request.headers.get("x-playground-token") or "").strip()
        expected_pg = get_playground_token(request)
        if provided_pg and expected_pg and hmac.compare_digest(provided_pg, expected_pg):
            return True, None, 200, None, {}

    key_rec = db.get_api_key_by_secret(token.strip()) if token else None
    access = get_rate_limiter().check_key_access(
        key_rec,
        client_ip=_client_ip(request),
        model=None,
        consume_rpm=True,
    )
    if not access.ok:
        return False, key_rec, access.status_code, access.error or "Unauthorized", access.headers
    return True, key_rec, 200, None, {}


def _mcp_node_view(node: Any) -> Dict[str, Any]:
    """Node telemetry for MCP callers (plain API keys): worker / HF / tunnel tokens are redacted.

    Exposing `extra_config.auth_token` would let any API key holder call a GPU worker directly through
    its public tunnel URL, bypassing the gateway's quotas and the worker auth (incl. the ComfyUI proxy).
    """
    data = compute_node_telemetry_extras(node)
    data["extra_config"] = _sanitize_extra_config(data.get("extra_config"), include_secrets=False)
    return data


async def _execute_mcp_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    *,
    request: Request,
    key_rec: Optional[ApiKeyRecord],
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """Execute one of the 10 MCP tools. Returns `(found, result_dict, model_used_or_none)`."""
    db = get_db()
    gw_router = get_router()
    rl = get_rate_limiter()
    base_url = resolve_public_base_url(request)

    if tool_name == "list_models":
        models = gw_router.list_advertised_models()
        if bool(arguments.get("online_only", False)):
            models = [m for m in models if m.get("online")]
        return True, _mcp_tool_ok({"models": models, "count": len(models)}), None

    if tool_name == "list_gpu_nodes":
        nodes = db.list_nodes(
            status=arguments.get("status") or None,
            recipe_id=arguments.get("recipe_id") or None,
        )
        items = [_mcp_node_view(n) for n in nodes]
        online_cnt = sum(1 for n in nodes if n.status == "online")
        return True, _mcp_tool_ok({"nodes": items, "count": len(items), "online_count": online_cnt}), None

    if tool_name == "get_cu_balance":
        return True, _mcp_tool_ok(_compute_cu_balance_snapshot()), None

    if tool_name == "generate_image":
        prompt = str(arguments.get("prompt") or "").strip()
        if not prompt:
            return True, _mcp_tool_error("'prompt' is required"), None
        model = str(arguments.get("model") or "qwen-image-2.1-turbo").strip()
        resolved_model = gw_router.resolve_model_alias(model)

        if key_rec is not None:
            m_check = rl.check_key_access(
                key_rec,
                client_ip=_client_ip(request),
                model=model,
                resolved_model=resolved_model,
                consume_rpm=False,
            )
            if not m_check.ok:
                return True, _mcp_tool_error(m_check.error or "Permission denied", {"code": m_check.code}), model

        try:
            async with rl.acquire_key_slot(
                key_rec.id if key_rec else None,
                key_rec.max_concurrency if key_rec else 0,
            ):
                res = await gw_router.generate_images(
                    prompt=prompt,
                    model=model,
                    size=arguments.get("size"),
                    width=int(arguments["width"]) if arguments.get("width") else None,
                    height=int(arguments["height"]) if arguments.get("height") else None,
                    steps=int(arguments["steps"]) if arguments.get("steps") is not None else None,
                    seed=int(arguments.get("seed", -1)),
                    n=max(1, min(4, int(arguments.get("n", 1)))),
                    negative_prompt=str(arguments.get("negative_prompt") or ""),
                    cfg_scale=float(arguments["cfg_scale"]) if arguments.get("cfg_scale") is not None else None,
                    api_key_id=key_rec.id if key_rec else None,
                )
        except ConcurrencyLimitError as exc:
            return True, _mcp_tool_error(exc.message, {"code": exc.code, "retry_after": exc.retry_after}), model
        except NoOnlineNodeError as exc:
            return True, _mcp_tool_error(exc.message, exc.to_payload().get("error")), model
        except Exception as exc:
            return True, _mcp_tool_error(f"Image generation failed: {exc}"), model

        node = res["node"]
        job = res["job"]
        if key_rec:
            db.increment_api_key_usage(key_rec.id)
        images_out = [
            {
                "url": f"{base_url}{f['media_url']}",
                "media_path": f["media_url"],
                "filename": f["filename"],
                "file_size_mb": f["file_size_mb"],
            }
            for f in res["files"]
        ]
        return (
            True,
            _mcp_tool_ok(
                {
                    "job_id": job.id,
                    "model": model,
                    "resolved_model": res.get("resolved_model", resolved_model),
                    "node_id": node.id,
                    "node_name": node.name,
                    "elapsed_sec": res["elapsed_sec"],
                    "images": images_out,
                }
            ),
            model,
        )

    if tool_name == "generate_video":
        prompt = str(arguments.get("prompt") or "").strip()
        if not prompt:
            return True, _mcp_tool_error("'prompt' is required"), None
        model = str(arguments.get("model") or "minimax-h3").strip()
        resolved_model = gw_router.resolve_model_alias(model)

        if key_rec is not None:
            m_check = rl.check_key_access(
                key_rec,
                client_ip=_client_ip(request),
                model=model,
                resolved_model=resolved_model,
                consume_rpm=False,
            )
            if not m_check.ok:
                return True, _mcp_tool_error(m_check.error or "Permission denied", {"code": m_check.code}), model

        try:
            async with rl.acquire_key_slot(
                key_rec.id if key_rec else None,
                key_rec.max_concurrency if key_rec else 0,
            ):
                job_rec, node = await gw_router.start_video_job(
                    prompt=prompt,
                    model=model,
                    mode=str(arguments.get("mode") or "t2v"),
                    precision=arguments.get("precision"),
                    speed=arguments.get("speed"),
                    width=int(arguments.get("width", 1344)),
                    height=int(arguments.get("height", 768)),
                    duration=float(arguments.get("duration", 5.0)),
                    seed=int(arguments.get("seed", -1)),
                    api_key_id=key_rec.id if key_rec else None,
                )
                if key_rec:
                    db.increment_api_key_usage(key_rec.id)
        except ConcurrencyLimitError as exc:
            return True, _mcp_tool_error(exc.message, {"code": exc.code, "retry_after": exc.retry_after}), model
        except NoOnlineNodeError as exc:
            return True, _mcp_tool_error(exc.message, exc.to_payload().get("error")), model
        except Exception as exc:
            return True, _mcp_tool_error(f"Video generation failed to start: {exc}"), model

        return (
            True,
            _mcp_tool_ok(
                {
                    "job_id": job_rec.id,
                    "status": job_rec.status,
                    "stage": job_rec.stage,
                    "model": model,
                    "resolved_model": job_rec.model,
                    "node_id": node.id,
                    "node_name": node.name,
                    "frames": job_rec.frames,
                    "total_steps": job_rec.total_steps,
                    "status_url": f"{base_url}/v1/videos/generations/{job_rec.id}",
                }
            ),
            model,
        )

    if tool_name == "get_job_status":
        job_id = str(arguments.get("job_id") or "").strip()
        if not job_id:
            return True, _mcp_tool_error("'job_id' is required"), None
        view = gw_router.get_job_view(job_id)
        if not view:
            return True, _mcp_tool_error(f"Job '{job_id}' not found", {"code": "not_found"}), None
        out = dict(view)
        media_rel = out.get("video_url") or out.get("output_url")
        if media_rel and str(media_rel).startswith("/"):
            out["output_full_url"] = f"{base_url}{media_rel}"
        return True, _mcp_tool_ok(out), out.get("model")

    if tool_name == "stop_gpu_node":
        node_id = str(arguments.get("node_id") or "").strip()
        if not node_id:
            return True, _mcp_tool_error("'node_id' is required"), None
        if not db.get_node(node_id):
            return True, _mcp_tool_error(f"Node '{node_id}' not found", {"code": "not_found"}), None
        try:
            from colab2api.colab_manager import get_colab_manager

            stopped = await _maybe_await(get_colab_manager().stop_node(node_id))
            refreshed = stopped if hasattr(stopped, "model_dump") else db.get_node(node_id)
            return (
                True,
                _mcp_tool_ok(
                    {
                        "ok": True,
                        "node_id": node_id,
                        "status": refreshed.status if refreshed else "stopped",
                        "node": _mcp_node_view(refreshed) if refreshed else None,
                    }
                ),
                None,
            )
        except Exception as exc:
            return True, _mcp_tool_error(f"Failed to stop GPU node '{node_id}': {exc}"), None

    if tool_name == "search_model_hub":
        from colab2api.model_hub import get_model_hub

        query = str(arguments.get("query") or arguments.get("q") or "").strip()
        source = str(arguments.get("source") or "all").strip().lower()
        modality = str(arguments.get("modality") or "all").strip().lower()
        raw_fits = str(arguments.get("fits_gpu") or "").strip().upper()
        fits_gpu = raw_fits if raw_fits and raw_fits != "ALL" else None
        try:
            limit = max(1, min(60, int(arguments.get("limit") or 10)))
        except (TypeError, ValueError):
            limit = 10
        sort = str(arguments.get("sort") or "popular").strip().lower()
        try:
            res = await get_model_hub().search_models(
                q=query,
                source=source,
                modality=modality,
                fits_gpu=fits_gpu,
                limit=limit,
                sort=sort,
            )
            return True, _mcp_tool_ok({"ok": True, **res}), None
        except Exception as exc:
            return True, _mcp_tool_error(f"Model Hub search failed: {exc}"), None

    if tool_name == "estimate_model_vram":
        from colab2api.model_hub import get_model_hub
        from colab2api.vram_estimator import validate_vram_guardrail

        query = str(
            arguments.get("query_or_url")
            or arguments.get("url")
            or arguments.get("repo_id")
            or ""
        ).strip()
        if not query:
            return True, _mcp_tool_error("'query_or_url' is required", {"code": "invalid_params"}), None

        sel_gpu = str(arguments.get("selected_gpu") or arguments.get("gpu_tier") or "").strip().upper() or None
        source_hint = str(arguments.get("source") or "").strip().lower() or None
        precision = str(arguments.get("precision") or "auto").strip() or "auto"
        offload_mode = str(arguments.get("offload_mode") or "auto").strip() or "auto"
        variant_id = str(arguments.get("variant_id") or "").strip() or None
        base_model_repo = str(arguments.get("base_model_repo") or "").strip() or None
        try:
            ctx_len = int(arguments.get("context_length") or 8192)
        except (TypeError, ValueError):
            ctx_len = 8192
        raw_res = arguments.get("max_resolution")
        max_res = int(raw_res) if raw_res is not None else None
        try:
            max_frames = int(arguments.get("max_frames") or 49)
        except (TypeError, ValueError):
            max_frames = 49
        token = str(arguments.get("token") or "").strip() or None

        try:
            card = await get_model_hub().inspect_model(
                query,
                source=source_hint,
                precision=precision,
                offload_mode=offload_mode,
                context_length=ctx_len,
                max_resolution=max_res,
                max_frames=max_frames,
                selected_gpu=sel_gpu,
                token=token,
                variant_id=variant_id,
                base_model_repo=base_model_repo,
            )
        except ValueError as exc:
            return True, _mcp_tool_error(str(exc), {"code": "invalid_params"}), query
        except Exception as exc:
            return True, _mcp_tool_error(f"Model inspection/VRAM estimation failed: {exc}"), query

        vram_est = card.get("vram_estimate") if isinstance(card.get("vram_estimate"), dict) else {}
        resource_plan = card.get("resource_plan") or vram_est.get("resource_plan")
        target_gpu = sel_gpu or str(vram_est.get("recommended_gpu") or "L4").upper()
        guard_ok, guard_err, guard_details = validate_vram_guardrail(
            vram_est,
            target_gpu,
            allow_vram_overflow=False,
        )
        return (
            True,
            _mcp_tool_ok(
                {
                    "ok": True,
                    "source": card.get("source"),
                    "repo_id": card.get("repo_id"),
                    "name": card.get("name"),
                    "modality": card.get("modality"),
                    "runtime_id": card.get("runtime_id"),
                    "is_lora": bool(card.get("is_lora", False)),
                    "base_model": card.get("base_model"),
                    "gated": bool(card.get("gated", False)),
                    "requires_token": bool(card.get("requires_token", False)),
                    "recommended_gpu": vram_est.get("recommended_gpu"),
                    "recommended_quant": vram_est.get("recommended_quant"),
                    "vram_estimate": vram_est,
                    "resource_plan": resource_plan,
                    "compatibility": card.get("compatibility") or vram_est.get("compatibility"),
                    "gpu_matrix": vram_est.get("gpu_matrix") or [],
                    "variants": card.get("variants") or [],
                    "selected_variant_id": card.get("selected_variant_id"),
                    "suggested_base_models": card.get("suggested_base_models")
                    or vram_est.get("suggested_base_models")
                    or [],
                    "guardrail": {
                        "ok": guard_ok,
                        "error": guard_err,
                        **guard_details,
                    },
                }
            ),
            str(card.get("repo_id") or query),
        )

    if tool_name == "deploy_hub_model":
        from colab2api.routes_admin import execute_hub_deploy

        raw_ref = str(
            arguments.get("query_or_url")
            or arguments.get("repo_id")
            or arguments.get("url")
            or ""
        ).strip()
        if not raw_ref:
            return True, _mcp_tool_error("'query_or_url' is required", {"code": "invalid_params"}), None

        gpu_tier = str(arguments.get("gpu_tier") or arguments.get("selected_gpu") or "").strip().upper()
        if not gpu_tier:
            return True, _mcp_tool_error("'gpu_tier' is required", {"code": "invalid_params"}), raw_ref

        source_hint = str(arguments.get("source") or "").strip().lower() or None
        req_kwargs: Dict[str, Any] = {
            "source": source_hint,
            "repo_id": raw_ref,
            "query_or_url": raw_ref,
            "gpu_tier": gpu_tier,
            "precision": str(arguments.get("precision") or "auto").strip() or "auto",
            "offload_mode": str(arguments.get("offload_mode") or "auto").strip() or "auto",
            "allow_vram_overflow": bool(arguments.get("allow_vram_overflow", False)),
            "auto_deploy": bool(arguments.get("auto_deploy", True)),
            "drive_cache_enabled": bool(arguments.get("drive_cache_enabled", False)),
        }
        for opt_key in (
            "variant_id",
            "base_model_repo",
            "name",
            "account_id",
            "served_model_name",
            "token",
        ):
            val = arguments.get(opt_key)
            if val is not None and str(val).strip():
                req_kwargs[opt_key] = str(val).strip()
        if arguments.get("is_lora") is not None:
            req_kwargs["is_lora"] = bool(arguments["is_lora"])
        if arguments.get("lora_scale") is not None:
            try:
                req_kwargs["lora_scale"] = float(arguments["lora_scale"])
            except (TypeError, ValueError):
                pass
        if arguments.get("context_length") is not None:
            try:
                req_kwargs["context_length"] = int(arguments["context_length"])
            except (TypeError, ValueError):
                pass
        if arguments.get("max_resolution") is not None:
            try:
                req_kwargs["max_resolution"] = int(arguments["max_resolution"])
            except (TypeError, ValueError):
                pass
        if arguments.get("max_frames") is not None:
            try:
                req_kwargs["max_frames"] = int(arguments["max_frames"])
            except (TypeError, ValueError):
                pass
        if arguments.get("auto_idle_minutes") is not None:
            try:
                req_kwargs["auto_idle_minutes"] = int(arguments["auto_idle_minutes"])
            except (TypeError, ValueError):
                pass

        try:
            deploy_req = HubDeployRequest(**req_kwargs)
            res = await execute_hub_deploy(deploy_req)
        except HTTPException as exc:
            if isinstance(exc.detail, dict):
                msg = str(exc.detail.get("message") or exc.detail.get("error") or "Model Hub deploy blocked")
                return True, _mcp_tool_error(msg, dict(exc.detail)), raw_ref
            return True, _mcp_tool_error(str(exc.detail or "Model Hub deploy failed"), {"status_code": exc.status_code}), raw_ref
        except Exception as exc:
            return True, _mcp_tool_error(f"Model Hub deploy failed: {exc}"), raw_ref

        # Redact any worker/hub token fields via PR #1 `_mcp_node_view` contract
        safe_res = dict(res)
        node_view = safe_res.get("node")
        if isinstance(node_view, dict):
            nid = str(node_view.get("id") or "").strip()
            rec_obj = db.get_node(nid) if nid else None
            if rec_obj is not None:
                safe_res["node"] = _mcp_node_view(rec_obj)
            elif isinstance(node_view.get("extra_config"), dict):
                safe_res["node"] = {
                    **node_view,
                    "extra_config": _sanitize_extra_config(node_view["extra_config"], include_secrets=False),
                }

        model_used = (
            (safe_res.get("node") or {}).get("extra_config", {}).get("hub_repo_id")
            if isinstance(safe_res.get("node"), dict)
            else None
        ) or raw_ref
        return True, _mcp_tool_ok(safe_res), str(model_used)

    return False, {}, None


def _read_mcp_resource(uri: str) -> Optional[Dict[str, Any]]:
    clean = (uri or "").strip()
    if clean == "colab2api://models":
        data: Any = {"models": get_router().list_advertised_models()}
    elif clean == "colab2api://nodes":
        data = {"nodes": [_mcp_node_view(n) for n in get_db().list_nodes()]}
    elif clean == "colab2api://accounts/cu":
        data = _compute_cu_balance_snapshot()
    elif clean == "colab2api://analytics/24h":
        data = get_db().get_analytics("24h")
    else:
        return None
    return {
        "contents": [
            {
                "uri": clean,
                "mimeType": "application/json",
                "text": json.dumps(data, ensure_ascii=False, indent=2),
            }
        ]
    }


async def _dispatch_mcp_rpc(
    payload: Dict[str, Any],
    *,
    request: Request,
    key_rec: Optional[ApiKeyRecord],
    t0: float,
) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC 2.0 MCP message; returns None for notification messages without id."""
    if not isinstance(payload, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: JSON-RPC payload must be an object")

    has_id = "id" in payload and payload["id"] is not None
    req_id = payload.get("id")
    if payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
        return _jsonrpc_error(req_id, -32600, "Invalid Request: expected jsonrpc='2.0' and string method")

    method = payload["method"].strip()
    params = payload.get("params") or {}
    if not isinstance(params, dict):
        return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object")

    if method == "initialize":
        req_ver = str(params.get("protocolVersion") or "").strip()
        chosen_ver = req_ver if req_ver in MCP_SUPPORTED_VERSIONS else MCP_PROTOCOL_VERSION
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": chosen_ver,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {
                    "name": "colab2api",
                    "version": __version__,
                },
                "instructions": "Use Colab2API MCP tools to search the 4-hub Model Hub, estimate VRAM/disk/CU plans, deploy guarded Colab GPU nodes, inspect nodes & CU balance, and generate images/videos.",
            },
        )

    if method in ("notifications/initialized", "notifications/cancelled") or method.startswith("notifications/"):
        if not has_id:
            return None
        return _jsonrpc_result(req_id, {})

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": MCP_TOOLS_SPEC})

    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        tool_args = params.get("arguments") or {}
        if not tool_name:
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' is required")
        if not isinstance(tool_args, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")

        found, tool_res, used_model = await _execute_mcp_tool(
            tool_name,
            tool_args,
            request=request,
            key_rec=key_rec,
        )
        if not found:
            return _jsonrpc_error(req_id, -32602, f"Unknown MCP tool: '{tool_name}'")

        _log_request(
            request=request,
            t0=t0,
            status_code=200 if not tool_res.get("isError") else 500,
            model=used_model,
            key_rec=key_rec,
            error_detail=None if not tool_res.get("isError") else f"MCP tool {tool_name} returned error",
            request_meta={"protocol": "mcp", "method": "tools/call", "tool": tool_name},
        )
        return _jsonrpc_result(req_id, tool_res)

    if method == "resources/list":
        return _jsonrpc_result(req_id, {"resources": MCP_RESOURCES_SPEC})

    if method == "resources/read":
        uri = str(params.get("uri") or "").strip()
        if not uri:
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'uri' is required")
        res_data = _read_mcp_resource(uri)
        if res_data is None:
            return _jsonrpc_error(req_id, -32002, f"Resource not found: '{uri}'")
        return _jsonrpc_result(req_id, res_data)

    return _jsonrpc_error(req_id, -32601, f"Method not found: '{method}'")


@router.get("/mcp")
async def mcp_server_info(request: Request):
    """MCP Streamable HTTP server discovery & capability overview."""
    base_url = resolve_public_base_url(request)
    settings = get_db().get_settings()
    return {
        "name": "colab2api",
        "version": __version__,
        "protocol": "mcp-streamable-http",
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "endpoint": f"{base_url}/mcp",
        "authRequired": bool(settings.require_api_key),
        "authMethods": ["Authorization: Bearer <api_key>", "x-api-key: <api_key>"],
        "methods": [
            "initialize",
            "notifications/initialized",
            "ping",
            "tools/list",
            "tools/call",
            "resources/list",
            "resources/read",
        ],
        "tools": [t["name"] for t in MCP_TOOLS_SPEC],
        "resources": [r["uri"] for r in MCP_RESOURCES_SPEC],
    }


@router.post("/mcp")
async def mcp_jsonrpc_endpoint(request: Request):
    """Pure-FastAPI JSON-RPC 2.0 Streamable HTTP MCP Server."""
    t0 = time.perf_counter()
    ok, key_rec, err_status, err_msg, err_headers = _authorize_mcp(request)
    if not ok:
        _log_request(
            request=request,
            t0=t0,
            status_code=err_status or 401,
            key_rec=key_rec,
            error_detail=err_msg,
            request_meta={"protocol": "mcp"},
        )
        return JSONResponse(
            status_code=err_status or 401,
            content=_jsonrpc_error(None, -32001, err_msg or "Unauthorized"),
            headers={**err_headers, "MCP-Protocol-Version": MCP_PROTOCOL_VERSION},
        )

    try:
        raw_body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content=_jsonrpc_error(None, -32700, "Parse error: invalid JSON"),
            headers={"MCP-Protocol-Version": MCP_PROTOCOL_VERSION},
        )

    if isinstance(raw_body, list):
        if not raw_body:
            return JSONResponse(
                status_code=400,
                content=_jsonrpc_error(None, -32600, "Invalid Request: empty batch"),
                headers={"MCP-Protocol-Version": MCP_PROTOCOL_VERSION},
            )
        responses: List[Dict[str, Any]] = []
        for item in raw_body:
            res = await _dispatch_mcp_rpc(item, request=request, key_rec=key_rec, t0=t0)
            if res is not None:
                responses.append(res)
        if not responses:
            return Response(status_code=202, headers={"MCP-Protocol-Version": MCP_PROTOCOL_VERSION})
        return JSONResponse(
            status_code=200,
            content=responses,
            headers={"MCP-Protocol-Version": MCP_PROTOCOL_VERSION},
        )

    res = await _dispatch_mcp_rpc(raw_body, request=request, key_rec=key_rec, t0=t0)
    if res is None:
        return Response(status_code=202, headers={"MCP-Protocol-Version": MCP_PROTOCOL_VERSION})
    return JSONResponse(
        status_code=200,
        content=res,
        headers={"MCP-Protocol-Version": MCP_PROTOCOL_VERSION},
    )
