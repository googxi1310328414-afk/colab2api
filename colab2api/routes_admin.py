"""Admin management & local Playground API routes (/admin/api/* and /media/*)."""

from __future__ import annotations

import asyncio
import csv
import inspect
import io
import json
import mimetypes
import shlex
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import APIRouter, Body, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from colab2api import OUTPUTS_DIR, config_io, recipe_studio
from colab2api.admin_auth import (
    ADMIN_COOKIE_NAME,
    admin_auth_disable_blocked_reason,
    clear_admin_session_cookie,
    create_session_token,
    disable_admin_auth,
    get_auth_status_payload,
    is_admin_auth_enabled,
    revoke_session_token,
    set_admin_session_cookie,
    setup_admin_password,
    verify_admin_password,
)
from colab2api.comfy_client import get_configured_proxy, get_system_proxy
from colab2api.db import get_db, utc_now_iso
from colab2api.oauth_vault import KeyringUnavailableError, get_oauth_vault
from colab2api.rate_limiter import get_rate_limiter
from colab2api.router import (
    VALID_ROUTING_STRATEGIES,
    NoOnlineNodeError,
    compute_node_telemetry_extras,
    get_router,
)
from colab2api.routes_openai import get_playground_token, resolve_public_base_url
from colab2api.schemas import (
    WEBHOOK_EVENT_TYPES,
    AccountCreate,
    AccountImportJsonRequest,
    AccountImportKeyringRequest,
    AccountUpdate,
    AdoptSessionRequest,
    ApiKeyCreate,
    ApiKeyUpdate,
    BatchStopNodesRequest,
    BatchTaskCreate,
    CustomRecipeCreate,
    CustomRecipeUpdate,
    DriveConsentRequest,
    GroupCreate,
    GroupUpdate,
    ManualNodeCreate,
    ModelMappingCreate,
    ModelMappingUpdate,
    NodeCreate,
    NodeExecRequest,
    NodeUpdate,
    OAuthCompleteRequest,
    OAuthStartRequest,
    SettingsUpdate,
    UnassignSessionRequest,
    WebhookCreate,
    WebhookUpdate,
)
from colab2api.webhooks import get_webhook_dispatcher

admin_router = APIRouter(prefix="/admin/api", tags=["Admin Console"])
media_router = APIRouter(tags=["Media"])

PROTECTED_MEDIA_PREFIXES = ("sample_h3_", "recovered_h3_", "20261128_")


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


def _serialize_node(node: Any) -> Dict[str, Any]:
    if hasattr(node, "model_dump"):
        return compute_node_telemetry_extras(node)
    return dict(node)


# ---------------------------------------------------------------------------
# Dashboard KPIs
# ---------------------------------------------------------------------------


@admin_router.get("/dashboard")
async def get_dashboard(request: Request):
    db = get_db()
    gw_router = get_router()

    accounts = db.list_accounts()
    nodes = db.list_nodes()
    stats_24h = db.get_request_stats_24h()
    recent_logs, _ = db.list_request_logs(limit=15, offset=0)
    settings = db.get_settings()

    total_balance_cu = round(sum(float(a.balance_cu or 0.0) for a in accounts), 2)
    total_burn_rate_cu_hr = round(sum(float(a.usage_rate_cu_hr or 0.0) for a in accounts), 2)
    orphan_sessions_count = sum(len(a.orphan_sessions or []) for a in accounts)
    active_cloud_assignments = sum(int(a.active_assignments or 0) for a in accounts)
    online_nodes = sum(1 for n in nodes if n.status == "online")
    idle_nodes = sum(1 for n in nodes if n.status == "idle")

    all_jobs = gw_router.list_jobs_view(limit=30)
    active_jobs = [
        j for j in all_jobs if j.get("status") in ("queued", "uploading", "running", "downloading")
    ]
    task_counts = db.count_tasks_by_status()
    open_circuits = sum(1 for n in nodes if (n.circuit_state or "closed") == "open")

    kpis = {
        "total_balance_cu": total_balance_cu,
        "total_burn_rate_cu_hr": total_burn_rate_cu_hr,
        "online_nodes": online_nodes,
        "idle_nodes": idle_nodes,
        "active_cloud_assignments": active_cloud_assignments,
        "total_nodes": len(nodes),
        "active_jobs": len(active_jobs),
        "orphan_sessions_count": orphan_sessions_count,
        "requests_24h": stats_24h["total_requests"],
        "success_rate_24h": stats_24h["success_rate"],
        "avg_latency_ms_24h": stats_24h["avg_latency_ms"],
        "open_circuits": open_circuits,
        "queued_tasks": int(task_counts.get("queued", 0)) + int(task_counts.get("running", 0)),
    }

    keyring_ok, keyring_reason = get_oauth_vault().is_keyring_available()

    return {
        "kpis": kpis,
        "accounts": [a.model_dump() for a in accounts],
        "nodes": [_serialize_node(n) for n in nodes],
        "active_jobs": active_jobs,
        "recent_logs": [r.model_dump() for r in recent_logs],
        "settings": settings.model_dump(),
        "proxy_detected": get_configured_proxy() or get_system_proxy(),
        "gateway_base_url": resolve_public_base_url(request),
        "playground_token": get_playground_token(request),
        "keyring_available": keyring_ok,
        "keyring_reason": keyring_reason,
        "admin_auth_enabled": is_admin_auth_enabled(db),
    }


@admin_router.get("/analytics")
async def get_analytics(range: str = Query("24h")):
    """Hourly time series, model breakdown, node performance, and pool KPIs (`range=24h|7d`)."""
    return get_db().get_analytics(range_str=range)


# ---------------------------------------------------------------------------
# Accounts Pool, Per-Account OAuth Vault & Orphan Sessions
# ---------------------------------------------------------------------------


async def _best_effort_sync_account(account_id: str) -> Any:
    try:
        from colab2api.colab_manager import get_colab_manager

        updated = await _maybe_await(get_colab_manager().sync_account(account_id))
        if updated is not None and hasattr(updated, "model_dump"):
            return updated
    except Exception:
        pass
    return get_db().get_account(account_id)


@admin_router.get("/accounts")
async def list_accounts():
    accounts = get_db().list_accounts()
    keyring_ok, keyring_reason = get_oauth_vault().is_keyring_available()
    return {
        "items": [a.model_dump() for a in accounts],
        "total_balance_cu": round(sum(float(a.balance_cu or 0.0) for a in accounts), 2),
        "total_burn_rate_cu_hr": round(sum(float(a.usage_rate_cu_hr or 0.0) for a in accounts), 2),
        "orphan_count": sum(len(a.orphan_sessions or []) for a in accounts),
        "keyring_available": keyring_ok,
        "keyring_reason": keyring_reason,
    }


@admin_router.post("/accounts")
async def create_account(payload: AccountCreate):
    rec = get_db().create_account(payload)
    return rec.model_dump()


@admin_router.patch("/accounts/{account_id}")
async def update_account(account_id: str, payload: AccountUpdate):
    rec = get_db().update_account(account_id, payload)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found")
    return rec.model_dump()


@admin_router.delete("/accounts/{account_id}")
async def delete_account(account_id: str):
    if not get_db().delete_account(account_id):
        raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found")
    try:
        get_oauth_vault().delete_credentials(account_id)
    except Exception:
        pass
    return {"ok": True, "deleted": account_id}


@admin_router.post("/accounts/oauth/start")
async def start_account_oauth(payload: Optional[OAuthStartRequest] = Body(default=None)):
    req = payload or OAuthStartRequest()
    vault = get_oauth_vault()
    try:
        res = await asyncio.to_thread(
            vault.start_oauth_flow,
            mode=req.mode,
            redirect_uri=req.redirect_uri,
            client_oauth_config_path=req.client_oauth_config_path,
            account_id=req.account_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"初始化 Google OAuth 授权链接失败: {exc}")
    return res


@admin_router.post("/accounts/oauth/complete")
async def complete_account_oauth(payload: OAuthCompleteRequest):
    db = get_db()
    vault = get_oauth_vault()
    eff_proxy = (payload.proxy_url or "").strip() or (db.get_settings().proxy_url or None)

    try:
        res = await asyncio.to_thread(
            vault.complete_oauth_flow,
            payload.state,
            payload.code,
            proxy_url=eff_proxy,
            account_id=payload.account_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Google OAuth 授权码交换失败: {exc}")

    email = (res.get("email") or "").strip()
    scopes = res.get("scopes") or []
    expires_at = res.get("token_expires_at")
    target_aid = res.get("account_id") or payload.account_id
    existing = db.get_account(target_aid) if target_aid else None

    if existing is not None:
        vault_path = res.get("token_vault_path") or str(
            vault.save_credentials(existing.id, res["credentials"])
        )
        upd_fields: Dict[str, Any] = {
            "auth_provider": "oauth2",
            "token_vault_path": vault_path,
            "token_expires_at": expires_at,
            "token_scopes": scopes,
            "status": "active",
            "last_error": None,
        }
        if email:
            upd_fields["email"] = email
        if payload.name and payload.name.strip():
            upd_fields["name"] = payload.name.strip()
        if payload.notes:
            upd_fields["notes"] = payload.notes
        if payload.proxy_url is not None:
            upd_fields["proxy_url"] = payload.proxy_url
        if payload.group_id:
            upd_fields["group_id"] = payload.group_id
        if payload.is_default:
            upd_fields["is_default"] = True
        acc = db.update_account(existing.id, **upd_fields)
    else:
        acc_name = (payload.name or "").strip() or (f"Colab ({email})" if email else "Colab OAuth 账号")
        acc = db.create_account(
            AccountCreate(
                name=acc_name,
                email=email or None,
                auth_provider="oauth2",
                proxy_url=payload.proxy_url,
                group_id=payload.group_id or "default",
                notes=payload.notes or "Browser Web OAuth",
                is_default=payload.is_default,
            ),
            account_id=target_aid or None,
            status="active",
            token_expires_at=expires_at,
            token_scopes=scopes,
        )
        vault_path = str(vault.save_credentials(acc.id, res["credentials"]))
        acc = db.update_account(
            acc.id,
            token_vault_path=vault_path,
            token_expires_at=expires_at,
            token_scopes=scopes,
            last_error=None,
        )

    assert acc is not None
    acc = await _best_effort_sync_account(acc.id) or acc
    acc_dict = acc.model_dump()
    return {**acc_dict, "ok": True, "account": acc_dict}


@admin_router.post("/accounts/import-keyring")
async def import_account_from_keyring(
    payload: Optional[AccountImportKeyringRequest] = Body(default=None),
):
    req = payload or AccountImportKeyringRequest()
    db = get_db()
    vault = get_oauth_vault()
    eff_proxy = (req.proxy_url or "").strip() or (db.get_settings().proxy_url or None)

    try:
        res = await asyncio.to_thread(
            vault.import_from_keyring,
            account_id=req.account_id,
            proxy_url=eff_proxy,
        )
    except KeyringUnavailableError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"从本机 Keyring 导入凭证失败: {exc}")

    email = (res.get("email") or "").strip()
    scopes = res.get("scopes") or []
    expires_at = res.get("token_expires_at")

    existing = db.get_account(req.account_id) if req.account_id else None
    if existing is None and email:
        existing = db.get_account_by_email(email)
    if existing is None:
        default_acc = db.get_account("acc-default")
        if default_acc and not default_acc.token_vault_path:
            existing = default_acc

    if existing is not None:
        vault_path = str(vault.save_credentials(existing.id, res["credentials"]))
        upd_fields: Dict[str, Any] = {
            "auth_provider": "oauth2",
            "token_vault_path": vault_path,
            "token_expires_at": expires_at,
            "token_scopes": scopes,
            "status": "active",
            "last_error": None,
        }
        if email:
            upd_fields["email"] = email
        if req.name and req.name.strip():
            upd_fields["name"] = req.name.strip()
        if req.notes:
            upd_fields["notes"] = req.notes
        if req.proxy_url is not None:
            upd_fields["proxy_url"] = req.proxy_url
        if req.is_default:
            upd_fields["is_default"] = True
        acc = db.update_account(existing.id, **upd_fields)
    else:
        acc_name = (req.name or "").strip() or (f"Keyring ({email})" if email else "本机 Keyring 账号")
        acc = db.create_account(
            AccountCreate(
                name=acc_name,
                email=email or None,
                auth_provider="oauth2",
                proxy_url=req.proxy_url,
                group_id=req.group_id or "default",
                notes=req.notes or "Imported read-only from OS keyring",
                is_default=req.is_default,
            ),
            account_id=req.account_id or None,
            status="active",
            token_expires_at=expires_at,
            token_scopes=scopes,
        )
        vault_path = str(vault.save_credentials(acc.id, res["credentials"]))
        acc = db.update_account(acc.id, token_vault_path=vault_path, last_error=None)

    assert acc is not None
    acc = await _best_effort_sync_account(acc.id) or acc
    acc_dict = acc.model_dump()
    return {**acc_dict, "ok": True, "account": acc_dict}


@admin_router.post("/accounts/import-json")
async def import_account_from_json(payload: AccountImportJsonRequest):
    db = get_db()
    vault = get_oauth_vault()
    eff_proxy = (payload.proxy_url or "").strip() or (db.get_settings().proxy_url or None)

    try:
        res = await asyncio.to_thread(
            vault.import_from_json,
            payload.credentials_json,
            account_id=payload.account_id,
            proxy_url=eff_proxy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"导入凭证 JSON 失败: {exc}")

    email = (res.get("email") or "").strip()
    scopes = res.get("scopes") or []
    expires_at = res.get("token_expires_at")
    provider = res.get("auth_provider") or payload.auth_provider or "oauth2"

    existing = db.get_account(payload.account_id) if payload.account_id else None
    if existing is not None:
        vault_path = res.get("token_vault_path") or str(
            vault.save_credentials(existing.id, res["credentials"])
        )
        upd_fields: Dict[str, Any] = {
            "auth_provider": provider,
            "token_vault_path": vault_path,
            "token_expires_at": expires_at,
            "token_scopes": scopes,
            "status": "active",
            "last_error": None,
        }
        if provider == "adc":
            upd_fields["adc_credentials_path"] = vault_path
        if email:
            upd_fields["email"] = email
        if payload.name and payload.name.strip():
            upd_fields["name"] = payload.name.strip()
        if payload.notes:
            upd_fields["notes"] = payload.notes
        if payload.proxy_url is not None:
            upd_fields["proxy_url"] = payload.proxy_url
        if payload.group_id:
            upd_fields["group_id"] = payload.group_id
        if payload.is_default:
            upd_fields["is_default"] = True
        acc = db.update_account(existing.id, **upd_fields)
    else:
        acc_name = (payload.name or "").strip() or (
            f"JSON ({email})" if email else "导入凭证账号"
        )
        acc = db.create_account(
            AccountCreate(
                name=acc_name,
                email=email or None,
                auth_provider=provider,
                proxy_url=payload.proxy_url,
                group_id=payload.group_id or "default",
                notes=payload.notes or "Imported from credentials JSON",
                is_default=payload.is_default,
            ),
            account_id=payload.account_id or None,
            status="active",
            token_expires_at=expires_at,
            token_scopes=scopes,
        )
        vault_path = str(vault.save_credentials(acc.id, res["credentials"]))
        extra_upd: Dict[str, Any] = {
            "token_vault_path": vault_path,
            "token_expires_at": expires_at,
            "token_scopes": scopes,
            "last_error": None,
        }
        if provider == "adc":
            extra_upd["adc_credentials_path"] = vault_path
        acc = db.update_account(acc.id, **extra_upd)

    assert acc is not None
    acc = await _best_effort_sync_account(acc.id) or acc
    acc_dict = acc.model_dump()
    return {**acc_dict, "ok": True, "account": acc_dict}


@admin_router.get("/accounts/{account_id}/export-json")
async def export_account_json(account_id: str):
    acc = get_db().get_account(account_id)
    if not acc:
        raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found")
    try:
        data = get_oauth_vault().export_account_json(account_id, acc)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"导出凭证 JSON 失败: {exc}")
    return JSONResponse(
        content=data,
        headers={
            "Content-Disposition": f'attachment; filename="colab2api-{account_id}.json"',
            "Cache-Control": "no-store",
        },
    )


@admin_router.post("/accounts/{account_id}/sync")
async def sync_account(account_id: str):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_account(account_id):
        raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found")
    try:
        updated = await _maybe_await(get_colab_manager().sync_account(account_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"同步账号配额失败: {exc}")
    return updated.model_dump() if hasattr(updated, "model_dump") else updated


@admin_router.post("/accounts/{account_id}/adopt")
async def adopt_orphan_session(account_id: str, payload: AdoptSessionRequest):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_account(account_id):
        raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found")
    try:
        node = await _maybe_await(get_colab_manager().adopt_orphan_session(account_id, payload))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"接管孤儿实例失败: {exc}")
    return {"ok": True, "node": _serialize_node(node)}


@admin_router.post("/accounts/{account_id}/unassign")
async def unassign_orphan_session(account_id: str, payload: UnassignSessionRequest):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_account(account_id):
        raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found")
    try:
        res = await _maybe_await(
            get_colab_manager().unassign_orphan_session(account_id, payload.endpoint)
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"释放孤儿实例失败: {exc}")
    acc = get_db().get_account(account_id)
    return {
        "ok": True,
        "endpoint": payload.endpoint,
        "result": res.model_dump() if hasattr(res, "model_dump") else res,
        "account": acc.model_dump() if acc else None,
    }


# ---------------------------------------------------------------------------
# Model Deployment Recipes Catalog
# ---------------------------------------------------------------------------


@admin_router.get("/recipes")
async def list_recipes_catalog(include_all: bool = Query(False)):
    """Legacy v2 recipe catalog (3 core recipes by default; pass `?include_all=true` or use `/recipes/all`)."""
    from colab2api import recipes as recipes_mod

    all_studio = recipe_studio.list_studio_recipes(include_disabled=False)
    items = (
        all_studio
        if include_all
        else [r.model_dump() for r in recipes_mod.list_legacy_core_recipes()]
    )
    return {
        "items": items,
        "all_items": all_studio,
        "gpus": [g.model_dump() for g in recipes_mod.list_gpus()],
    }


@admin_router.get("/recipes/all")
async def list_all_studio_recipes(include_disabled: bool = Query(True)):
    """Unified Recipe Studio catalog merging all built-in recipes + SQLite custom_recipes."""
    from colab2api import recipes as recipes_mod

    items = recipe_studio.list_studio_recipes(include_disabled=include_disabled)
    builtin_count = sum(1 for item in items if item.get("is_builtin"))
    custom_count = len(items) - builtin_count
    return {
        "items": items,
        "gpus": [g.model_dump() for g in recipes_mod.list_gpus()],
        "builtin_count": builtin_count,
        "custom_count": custom_count,
    }


@admin_router.post("/recipes/import-comfyui")
async def preview_comfyui_workflow_import(payload: Dict[str, Any] = Body(...)):
    """Analyze a ComfyUI API-format workflow JSON and suggest editable workflow_bindings."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    wf_input = payload.get("workflow_json")
    if wf_input is None:
        wf_input = payload.get("workflow")
    if wf_input is None and any(
        isinstance(v, dict) and "class_type" in v for v in payload.values()
    ):
        wf_input = payload
    if wf_input is None:
        raise HTTPException(status_code=400, detail="'workflow_json' is required")
    try:
        analysis = recipe_studio.analyze_comfyui_workflow(wf_input)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return analysis


@admin_router.post("/recipes/import-comfyui/save")
async def save_comfyui_workflow_recipe(payload: Dict[str, Any] = Body(...)):
    """Save an analyzed ComfyUI API workflow JSON as a first-class callable custom recipe."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    wf_input = payload.get("workflow_json")
    if wf_input is None:
        wf_input = payload.get("workflow")
    if wf_input is None:
        raise HTTPException(status_code=400, detail="'workflow_json' is required")

    try:
        parsed_wf = recipe_studio.parse_comfyui_workflow_json(wf_input)
        analysis = recipe_studio.analyze_comfyui_workflow(parsed_wf)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    name = str(payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="'name' is required")

    bindings = payload.get("workflow_bindings")
    if not isinstance(bindings, dict) or not bindings:
        bindings = analysis["workflow_bindings"]

    create_data: Dict[str, Any] = {
        "id": payload.get("id"),
        "name": name,
        "short_description": str(payload.get("short_description") or f"Imported ComfyUI {analysis['detected_category']} workflow"),
        "description": str(payload.get("description") or f"ComfyUI API workflow ({analysis['node_count']} nodes)"),
        "backend_type": "comfyui",
        "category": str(payload.get("category") or analysis["detected_category"]),
        "recommended_gpu": str(payload.get("recommended_gpu") or "L4"),
        "supported_gpus": payload.get("supported_gpus") or ["L4", "G4", "A100", "H100", "T4"],
        "min_vram_gb": int(payload.get("min_vram_gb") or 16),
        "disk_required_gb": int(payload.get("disk_required_gb") or 20),
        "estimated_deploy_minutes": int(payload.get("estimated_deploy_minutes") or 5),
        "estimated_cu_per_hr": float(payload.get("estimated_cu_per_hr") or 4.8),
        "default_port": int(payload.get("default_port") or 8188),
        "models": payload.get("models") or [],
        "capabilities": payload.get("capabilities") or analysis["detected_capabilities"],
        "default_config": payload.get("default_config") or {},
        "setup_script": payload.get("setup_script"),
        "download_script": payload.get("download_script"),
        "start_script": payload.get("start_script"),
        "workflow_json": json.dumps(parsed_wf, ensure_ascii=False),
        "workflow_bindings": bindings,
        "enabled": bool(payload.get("enabled", True)),
    }

    try:
        rec = recipe_studio.create_custom_recipe(create_data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    studio_dict = recipe_studio.serialize_studio_recipe(rec, is_builtin=False)
    return {
        **studio_dict,
        "ok": True,
        "recipe": studio_dict,
        "analysis": analysis,
    }


@admin_router.post("/recipes")
async def create_studio_recipe(payload: CustomRecipeCreate):
    """Create a custom recipe in Recipe Studio."""
    try:
        rec = recipe_studio.create_custom_recipe(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    studio_dict = recipe_studio.serialize_studio_recipe(rec, is_builtin=False)
    return {**studio_dict, "ok": True, "recipe": studio_dict}


@admin_router.patch("/recipes/{recipe_id}")
async def update_studio_recipe(recipe_id: str, payload: CustomRecipeUpdate):
    """Update an existing custom recipe (built-in recipes are read-only; clone first)."""
    try:
        rec = recipe_studio.update_custom_recipe(recipe_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Custom recipe '{recipe_id}' not found")
    studio_dict = recipe_studio.serialize_studio_recipe(rec, is_builtin=False)
    return {**studio_dict, "ok": True, "recipe": studio_dict}


@admin_router.post("/recipes/{recipe_id}/clone")
async def clone_studio_recipe(
    recipe_id: str,
    payload: Optional[Dict[str, Any]] = Body(default=None),
):
    """Clone any built-in or custom recipe into a new editable custom recipe."""
    body = payload if isinstance(payload, dict) else {}
    new_id = body.get("id") or body.get("new_id")
    new_name = body.get("name") or body.get("new_name")
    try:
        rec = recipe_studio.clone_recipe(recipe_id, new_id=new_id, new_name=new_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    studio_dict = recipe_studio.serialize_studio_recipe(rec, is_builtin=False)
    return {**studio_dict, "ok": True, "recipe": studio_dict}


@admin_router.delete("/recipes/{recipe_id}")
async def delete_studio_recipe(recipe_id: str):
    """Delete a custom recipe (built-in recipes cannot be deleted)."""
    try:
        deleted = recipe_studio.delete_custom_recipe(recipe_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Custom recipe '{recipe_id}' not found")
    return {"ok": True, "deleted": recipe_id}


# ---------------------------------------------------------------------------
# GPU Nodes & Channels
# ---------------------------------------------------------------------------


@admin_router.get("/nodes")
async def list_nodes(
    status: Optional[str] = Query(None),
    recipe_id: Optional[str] = Query(None),
    account_id: Optional[str] = Query(None),
    group_id: Optional[str] = Query(None),
):
    nodes = get_db().list_nodes(
        status=status,
        recipe_id=recipe_id,
        account_id=account_id,
        group_id=group_id,
    )
    return {"items": [_serialize_node(n) for n in nodes]}


@admin_router.post("/nodes")
async def create_node(payload: NodeCreate):
    from colab2api.colab_manager import get_colab_manager

    mgr = get_colab_manager()
    try:
        node = await _maybe_await(mgr.create_colab_node(payload))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"创建节点失败: {exc}")

    # ColabManager.create_colab_node already starts the async deploy task when auto_deploy=True
    out = _serialize_node(node)
    out["deploy_started"] = bool(payload.auto_deploy)
    return out


@admin_router.post("/nodes/manual")
async def create_manual_node(payload: ManualNodeCreate, probe: bool = Query(False)):
    from colab2api.colab_manager import get_colab_manager

    url = payload.public_url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="节点地址必须以 http:// 或 https:// 开头")

    try:
        node = await _maybe_await(get_colab_manager().create_manual_node(payload))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"挂载外部渠道失败: {exc}")

    if probe:
        try:
            await get_router().check_node_health(node.id)
            refreshed = get_db().get_node(node.id)
            if refreshed:
                node = refreshed
        except Exception:
            pass

    return _serialize_node(node)


@admin_router.post("/nodes/stop-all")
async def stop_all_nodes():
    from colab2api.colab_manager import get_colab_manager

    try:
        res = await _maybe_await(get_colab_manager().stop_all_nodes())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"一键停机失败: {exc}")

    if isinstance(res, dict):
        stopped_nodes = res.get("stopped_nodes") or []
        unassigned_orphans = res.get("unassigned_orphans") or []
        return {
            "ok": bool(res.get("ok", True)),
            "stopped_count": len(stopped_nodes) + len(unassigned_orphans),
            **res,
        }
    if isinstance(res, list):
        return {"ok": True, "stopped_count": len(res), "results": res}
    return {"ok": True, "stopped_count": 0, "result": res}


@admin_router.post("/nodes/test-all")
async def test_all_nodes():
    """Batch health probe across all nodes with a configured public_url."""
    res = await get_router().test_all_nodes()
    refreshed_nodes = [_serialize_node(n) for n in get_db().list_nodes()]
    return {
        "ok": True,
        **res,
        "nodes": refreshed_nodes,
    }


@admin_router.post("/nodes/batch-stop")
async def batch_stop_nodes(payload: BatchStopNodesRequest):
    """Stop a selected list of GPU nodes cleanly without touching other nodes."""
    from colab2api.colab_manager import get_colab_manager

    node_ids = [str(nid).strip() for nid in (payload.node_ids or []) if str(nid).strip()]
    if not node_ids:
        raise HTTPException(status_code=400, detail="node_ids 不能为空")

    db = get_db()
    mgr = get_colab_manager()
    stopped: List[str] = []
    failed: List[Dict[str, str]] = []

    for nid in dict.fromkeys(node_ids):
        if not db.get_node(nid):
            failed.append({"node_id": nid, "error": f"Node '{nid}' not found"})
            continue
        try:
            await _maybe_await(mgr.stop_node(nid))
            stopped.append(nid)
        except Exception as exc:
            failed.append({"node_id": nid, "error": str(exc)})

    return {
        "ok": len(failed) == 0,
        "stopped_count": len(stopped),
        "stopped": stopped,
        "failed": failed,
        "reason": payload.reason,
    }


@admin_router.patch("/nodes/{node_id}")
async def update_node(node_id: str, payload: NodeUpdate):
    updates = payload.model_dump(exclude_unset=True)
    if "base_url" in updates and "public_url" not in updates:
        updates["public_url"] = updates.pop("base_url")
    else:
        updates.pop("base_url", None)
    if "public_url" in updates and updates["public_url"]:
        cleaned_url = str(updates["public_url"]).strip().rstrip("/")
        if not cleaned_url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="节点地址必须以 http:// 或 https:// 开头")
        updates["public_url"] = cleaned_url
    updated = get_db().update_node(node_id, **updates)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    return _serialize_node(updated)


@admin_router.post("/nodes/{node_id}/deploy")
async def deploy_node(node_id: str):
    from colab2api.colab_manager import get_colab_manager

    node = get_db().get_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    if node.source != "colab":
        raise HTTPException(status_code=400, detail="外部手动渠道不支持 Colab 一键部署，请使用健康检查")
    try:
        # start_deploy_task spawns a background asyncio.Task and returns immediately; do NOT await it!
        get_colab_manager().start_deploy_task(node_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"启动部署失败: {exc}")
    refreshed = get_db().get_node(node_id) or node
    return {"ok": True, "node": _serialize_node(refreshed)}


@admin_router.post("/nodes/{node_id}/stop")
async def stop_node(node_id: str):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        node = await _maybe_await(get_colab_manager().stop_node(node_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"停机失败: {exc}")
    refreshed = node or get_db().get_node(node_id)
    return {"ok": True, "node": _serialize_node(refreshed)}


@admin_router.post("/nodes/{node_id}/refresh-tunnel")
async def refresh_node_tunnel(node_id: str):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        node = await _maybe_await(get_colab_manager().refresh_tunnel(node_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"刷新隧道失败: {exc}")
    refreshed = node if hasattr(node, "model_dump") else get_db().get_node(node_id)
    return {
        "ok": True,
        "public_url": refreshed.public_url if refreshed else None,
        "node": _serialize_node(refreshed) if refreshed else None,
    }


@admin_router.post("/nodes/{node_id}/health")
async def probe_node_health(node_id: str):
    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    health = await get_router().check_node_health(node_id)
    node = get_db().get_node(node_id)
    return {
        "ok": bool(health and health.get("online")),
        "health": health,
        "node": _serialize_node(node) if node else None,
    }


@admin_router.post("/nodes/{node_id}/reset-circuit")
async def reset_node_circuit(node_id: str):
    """Manually close a node's circuit breaker and clear cooldown/failure counters."""
    try:
        updated = get_router().reset_node_circuit(node_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    return {"ok": True, "node": _serialize_node(updated)}


@admin_router.delete("/nodes/{node_id}")
async def delete_node(node_id: str):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        deleted = await _maybe_await(get_colab_manager().delete_node(node_id))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"删除节点失败: {exc}")
    if deleted is False:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    return {"ok": True, "deleted": node_id}


@admin_router.get("/nodes/{node_id}/logs")
async def get_node_logs(node_id: str, limit: int = Query(300, ge=1, le=2000)):
    from colab2api.colab_manager import get_colab_manager

    node = get_db().get_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    raw_logs = await _maybe_await(get_colab_manager().get_node_logs(node_id, limit=limit))
    logs = [entry.model_dump() if hasattr(entry, "model_dump") else entry for entry in (raw_logs or [])]
    return {
        "node_id": node.id,
        "status": node.status,
        "stage": node.stage,
        "public_url": node.public_url,
        "error_message": node.error_message,
        "pending_drive_auth_url": node.pending_drive_auth_url,
        "logs": logs,
    }


@admin_router.get("/nodes/{node_id}/logs/stream")
async def stream_node_logs_sse(
    node_id: str,
    request: Request,
    replay: int = Query(300, ge=0, le=2000),
    max_events: Optional[int] = Query(None, ge=1, le=5000),
    once: bool = Query(False),
):
    """Live text/event-stream (SSE) broadcaster for node deploy & runtime logs."""
    from colab2api.colab_manager import get_colab_manager

    node = get_db().get_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")

    mgr = get_colab_manager()

    async def _event_gen():
        init_payload = {
            "type": "status",
            "node_id": node.id,
            "status": node.status,
            "stage": node.stage,
            "public_url": node.public_url,
            "error_message": node.error_message,
            "pending_drive_auth_url": node.pending_drive_auth_url,
        }
        yield f"event: status\ndata: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

        if once:
            history = await _maybe_await(mgr.get_node_logs(node_id, limit=replay))
            for entry in history or []:
                item = entry.model_dump() if hasattr(entry, "model_dump") else dict(entry)
                yield f"event: log\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
            return

        sent = 0
        q = mgr.subscribe_logs(node_id, replay_limit=replay)
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    entry = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if isinstance(entry, dict) and entry.get("type") == "status":
                    yield f"event: status\ndata: {json.dumps(entry, ensure_ascii=False)}\n\n"
                    continue
                item = entry.model_dump() if hasattr(entry, "model_dump") else dict(entry)
                yield f"event: log\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
                sent += 1
                if max_events is not None and sent >= max_events:
                    break
        except asyncio.CancelledError:
            return
        finally:
            mgr.unsubscribe_logs(node_id, q)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _raise_vm_op_http_error(exc: Exception, action_label: str) -> None:
    from colab2api.colab_engine import RuntimePreemptedError, SessionNotFoundError

    if isinstance(exc, (KeyError, FileNotFoundError)):
        raise HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        msg = str(exc)
        status = 413 if "exceeds maximum limit" in msg.lower() else 400
        raise HTTPException(status_code=status, detail=msg)
    if isinstance(exc, SessionNotFoundError):
        raise HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, RuntimePreemptedError):
        raise HTTPException(status_code=410, detail=str(exc))
    raise HTTPException(status_code=502, detail=f"{action_label}: {exc}")


@admin_router.post("/nodes/{node_id}/exec")
async def exec_on_node(node_id: str, payload: NodeExecRequest):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        res = await _maybe_await(
            get_colab_manager().exec_on_node(
                node_id,
                payload.code,
                shell=payload.shell,
                timeout=payload.timeout,
                env=payload.env,
            )
        )
    except Exception as exc:
        _raise_vm_op_http_error(exc, "远程执行失败")
    return res.model_dump() if hasattr(res, "model_dump") else res


@admin_router.get("/nodes/{node_id}/files")
async def list_node_files(node_id: str, path: str = Query("content")):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        entries = await _maybe_await(get_colab_manager().list_node_files(node_id, path=path))
    except Exception as exc:
        _raise_vm_op_http_error(exc, "列出远端文件失败")
    items = [e.model_dump() if hasattr(e, "model_dump") else e for e in (entries or [])]
    return {"node_id": node_id, "path": path, "items": items}


@admin_router.post("/nodes/{node_id}/files/upload")
async def upload_node_file(
    node_id: str,
    file: UploadFile = File(...),
    path: Optional[str] = Form(default=None),
    remote_path: Optional[str] = Form(default=None),
    q_path: Optional[str] = Query(default=None, alias="path"),
):
    from colab2api.colab_engine import MAX_UPLOAD_BYTES
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")

    try:
        raw_bytes = await file.read()
    finally:
        await file.close()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds maximum limit of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )

    safe_name = Path(file.filename or "upload.bin").name
    if remote_path and remote_path.strip():
        target_path = remote_path.strip()
    else:
        raw_dir = (path or q_path or "content").strip()
        if not raw_dir or raw_dir in (".", "/", "content", "/content") or raw_dir.endswith("/"):
            base_dir = raw_dir.rstrip("/") or "content"
            target_path = f"{base_dir}/{safe_name}"
        else:
            target_path = raw_dir

    try:
        res = await _maybe_await(
            get_colab_manager().upload_node_file(node_id, target_path, raw_bytes)
        )
    except Exception as exc:
        _raise_vm_op_http_error(exc, "上传远端文件失败")
    return res if isinstance(res, dict) else {"ok": True, "path": target_path, "size": len(raw_bytes)}


@admin_router.get("/nodes/{node_id}/files/download")
async def download_node_file(node_id: str, path: str = Query(..., min_length=1)):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        data, filename, mimetype = await _maybe_await(
            get_colab_manager().download_node_file(node_id, path)
        )
    except Exception as exc:
        _raise_vm_op_http_error(exc, "下载远端文件失败")
    safe_fname = Path(filename or "download.bin").name
    return Response(
        content=data,
        media_type=mimetype or "application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{safe_fname}"'},
    )


@admin_router.delete("/nodes/{node_id}/files")
async def delete_node_file(node_id: str, path: str = Query(..., min_length=1)):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        res = await _maybe_await(get_colab_manager().delete_node_file(node_id, path))
    except Exception as exc:
        _raise_vm_op_http_error(exc, "删除远端文件失败")
    return res if isinstance(res, dict) else {"ok": True, "deleted": path}


@admin_router.post("/nodes/{node_id}/restart-kernel")
async def restart_node_kernel(node_id: str):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        res = await _maybe_await(get_colab_manager().restart_node_kernel(node_id))
    except Exception as exc:
        _raise_vm_op_http_error(exc, "重启内核失败")
    return res if isinstance(res, dict) else {"ok": True, "node_id": node_id}


@admin_router.get("/nodes/{node_id}/colab-url")
async def get_node_colab_url(node_id: str):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        url = await _maybe_await(get_colab_manager().get_node_colab_url(node_id))
    except Exception as exc:
        _raise_vm_op_http_error(exc, "获取 Colab 打开链接失败")
    return {"ok": True, "node_id": node_id, "colab_url": url, "url": url}


@admin_router.get("/nodes/{node_id}/ssh-info")
async def get_node_ssh_info(
    node_id: str,
    local_port: Optional[int] = Query(default=None, ge=1024, le=65535),
):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        info = await _maybe_await(
            get_colab_manager().get_node_ssh_info(node_id, local_port=local_port)
        )
    except Exception as exc:
        _raise_vm_op_http_error(exc, "获取 SSH 隧道信息失败")
    return info.model_dump() if hasattr(info, "model_dump") else info


@admin_router.post("/nodes/{node_id}/drive-consent")
async def confirm_node_drive_consent(
    node_id: str,
    payload: Optional[DriveConsentRequest] = Body(default=None),
):
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    approved = payload.approved if payload is not None else True
    try:
        res = await _maybe_await(
            get_colab_manager().confirm_drive_consent(node_id, approved=approved)
        )
    except Exception as exc:
        _raise_vm_op_http_error(exc, "确认 Google Drive 授权失败")
    return res if isinstance(res, dict) else {"ok": True, "node_id": node_id, "approved": approved}


# ---------------------------------------------------------------------------
# API Keys Management
# ---------------------------------------------------------------------------


@admin_router.get("/keys")
async def list_api_keys():
    keys = get_db().list_api_keys()
    rl = get_rate_limiter()
    items = []
    for k in keys:
        d = k.model_dump()
        d["in_flight"] = rl.get_key_in_flight(k.id)
        items.append(d)
    return {"items": items}


@admin_router.post("/keys")
async def create_api_key(payload: ApiKeyCreate):
    rec = get_db().create_api_key(payload)
    return rec.model_dump()


@admin_router.patch("/keys/{key_id}")
async def update_api_key(key_id: str, payload: ApiKeyUpdate):
    rec = get_db().update_api_key(key_id, payload)
    if not rec:
        raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found")
    return rec.model_dump()


@admin_router.delete("/keys/{key_id}")
async def delete_api_key(key_id: str):
    if not get_db().delete_api_key(key_id):
        raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found")
    return {"ok": True, "deleted": key_id}


# ---------------------------------------------------------------------------
# Jobs & Local Playground Unified Generation
# ---------------------------------------------------------------------------


@admin_router.get("/jobs")
async def list_jobs(
    job_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    items = get_router().list_jobs_view(job_type=job_type, status=status, limit=limit, offset=offset)
    return {"items": items}


@admin_router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = get_router().get_job_view(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@admin_router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    try:
        return await get_router().cancel_video_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")


@admin_router.post("/jobs/{job_id}/retry")
async def retry_job(job_id: str):
    """Clone an existing job into a fresh queued async task."""
    try:
        return get_router().retry_job_or_task(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")


@admin_router.delete("/jobs/{job_id}")
async def delete_job(job_id: str, delete_file: bool = Query(False)):
    db = get_db()
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    if delete_file and job.filename:
        safe = Path(job.filename).name
        if not safe.startswith(PROTECTED_MEDIA_PREFIXES):
            target = get_router().outputs_dir / safe
            if target.exists():
                target.unlink(missing_ok=True)
    db.delete_job(job_id)
    return {"ok": True, "deleted": job_id}


@admin_router.post("/playground/generate")
async def playground_generate(request: Request):
    """Unified local Playground endpoint for MiniMax-H3 video and Qwen-Image-2.1 image/edit."""
    ctype = request.headers.get("content-type", "").lower()
    params: Dict[str, Any] = {}
    first_frame: Optional[Tuple[str, bytes, str]] = None
    last_frame: Optional[Tuple[str, bytes, str]] = None
    edit_images: List[Tuple[str, bytes, str]] = []

    if "application/json" in ctype:
        try:
            params = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")
    else:
        form = await request.form()
        try:
            for field_name, val in form.multi_items():
                if hasattr(val, "read"):
                    raw = await val.read()
                    if not raw:
                        continue
                    fname = getattr(val, "filename", None) or f"{field_name}.png"
                    mtype = getattr(val, "content_type", None) or "image/png"
                    if field_name == "first_frame":
                        first_frame = (fname, raw, mtype)
                    elif field_name == "last_frame":
                        last_frame = (fname, raw, mtype)
                    elif field_name in ("image", "image[]", "images", "image2", "image3", "image4"):
                        edit_images.append((fname, raw, mtype))
                else:
                    params[field_name] = val
        finally:
            await form.close()

    prompt = str(params.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt 不能为空")

    task_type = str(params.get("task_type") or "").strip().lower()
    model = str(params.get("model") or "").strip()
    if not task_type:
        ml = model.lower()
        if edit_images or "edit" in ml:
            task_type = "image_edit"
        elif any(tok in ml for tok in ("qwen-image", "qwen_image", "image", "flux", "dall-e", "imagen")):
            task_type = "image"
        else:
            spec = recipe_studio.resolve_any_model_recipe(model) if model else None
            if spec and (spec.category == "image" or spec.backend_type == "qwen_http"):
                task_type = "image"
            else:
                task_type = "video"

    if not model:
        model = (
            "qwen-image-edit-2.1"
            if task_type == "image_edit"
            else ("qwen-image-2.1-turbo" if task_type == "image" else "minimax-h3")
        )

    gw_router = get_router()
    try:
        if task_type == "image_edit":
            if not edit_images:
                raise HTTPException(status_code=400, detail="改图模式至少需要上传 1 张参考图片")
            res = await gw_router.edit_images(
                prompt=prompt,
                images=edit_images,
                model=model,
                size=str(params["size"]) if params.get("size") else None,
                width=int(params["width"]) if params.get("width") else None,
                height=int(params["height"]) if params.get("height") else None,
                steps=int(params["steps"]) if params.get("steps") else None,
                seed=int(params.get("seed", -1)),
                n=int(params.get("n", 1)),
                cfg_scale=float(params["cfg_scale"]) if params.get("cfg_scale") else None,
            )
            out = res["job"].model_dump()
            out["job_id"] = res["job"].id
            out["node_name"] = res["node"].name
            out["images"] = [
                {"url": f["media_url"], "filename": f["filename"], "file_size_mb": f["file_size_mb"]}
                for f in res["files"]
            ]
            return out

        if task_type == "image":
            res = await gw_router.generate_images(
                prompt=prompt,
                model=model,
                size=str(params["size"]) if params.get("size") else None,
                width=int(params["width"]) if params.get("width") else None,
                height=int(params["height"]) if params.get("height") else None,
                steps=int(params["steps"]) if params.get("steps") else None,
                seed=int(params.get("seed", -1)),
                n=int(params.get("n", 1)),
                negative_prompt=str(params.get("negative_prompt") or ""),
                cfg_scale=float(params["cfg_scale"]) if params.get("cfg_scale") else None,
            )
            out = res["job"].model_dump()
            out["job_id"] = res["job"].id
            out["node_name"] = res["node"].name
            out["images"] = [
                {"url": f["media_url"], "filename": f["filename"], "file_size_mb": f["file_size_mb"]}
                for f in res["files"]
            ]
            return out

        mode = str(params.get("mode") or "t2v")
        job_rec, node = await gw_router.start_video_job(
            prompt=prompt,
            model=model,
            mode=mode,
            precision=str(params["precision"]) if params.get("precision") else None,
            speed=str(params["speed"]) if params.get("speed") else None,
            width=int(params.get("width", 1344)),
            height=int(params.get("height", 768)),
            duration=float(params.get("duration", 5.0)),
            seed=int(params.get("seed", -1)),
            first_frame=first_frame if mode in ("i2v", "fl2v") else None,
            last_frame=last_frame if mode == "fl2v" else None,
        )
        out = job_rec.model_dump()
        out["job_id"] = job_rec.id
        out["node_name"] = node.name
        return out
    except NoOnlineNodeError as exc:
        return JSONResponse(status_code=503, content=exc.to_payload(), headers=exc.headers)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"生成调用失败: {exc}")


# ---------------------------------------------------------------------------
# Routing Groups, Model Mappings, Async Tasks & Webhooks (Round 2)
# ---------------------------------------------------------------------------


@admin_router.get("/groups")
async def list_groups():
    db = get_db()
    groups = db.list_groups()
    nodes = db.list_nodes()
    keys = db.list_api_keys()
    node_counts: Dict[str, int] = {}
    key_counts: Dict[str, int] = {}
    for n in nodes:
        gid = n.group_id or "default"
        node_counts[gid] = node_counts.get(gid, 0) + 1
    for k in keys:
        gid = k.group_id or "default"
        key_counts[gid] = key_counts.get(gid, 0) + 1

    items = []
    for g in groups:
        d = g.model_dump()
        d["node_count"] = node_counts.get(g.id, 0)
        d["api_key_count"] = key_counts.get(g.id, 0)
        items.append(d)
    return {
        "items": items,
        "strategies": list(VALID_ROUTING_STRATEGIES),
    }


@admin_router.post("/groups")
async def create_group(payload: GroupCreate):
    strat = (payload.routing_strategy or "least-busy").strip().lower()
    if strat not in VALID_ROUTING_STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid routing_strategy '{strat}'. Allowed: {', '.join(VALID_ROUTING_STRATEGIES)}",
        )
    db = get_db()
    if db.get_group_by_name(payload.name.strip()):
        raise HTTPException(status_code=409, detail=f"Group name '{payload.name}' already exists")
    try:
        rec = db.create_group(payload.model_copy(update={"routing_strategy": strat, "name": payload.name.strip()}))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"创建分组失败: {exc}")
    out = rec.model_dump()
    out["node_count"] = 0
    out["api_key_count"] = 0
    return out


@admin_router.patch("/groups/{group_id}")
async def update_group(group_id: str, payload: GroupUpdate):
    if payload.routing_strategy is not None:
        strat = payload.routing_strategy.strip().lower()
        if strat not in VALID_ROUTING_STRATEGIES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid routing_strategy '{strat}'. Allowed: {', '.join(VALID_ROUTING_STRATEGIES)}",
            )
        payload = payload.model_copy(update={"routing_strategy": strat})
    try:
        rec = get_db().update_group(group_id, payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"更新分组失败: {exc}")
    if not rec:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    return rec.model_dump()


@admin_router.delete("/groups/{group_id}")
async def delete_group(group_id: str):
    try:
        deleted = get_db().delete_group(group_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    return {"ok": True, "deleted": group_id}


@admin_router.get("/model-mappings")
async def list_model_mappings(enabled_only: bool = Query(False)):
    items = get_db().list_model_mappings(enabled_only=enabled_only)
    return {
        "items": [m.model_dump() for m in items],
        "match_types": ["exact", "prefix", "wildcard"],
    }


@admin_router.post("/model-mappings")
async def create_model_mapping(payload: ModelMappingCreate):
    mtype = (payload.match_type or "exact").strip().lower()
    if mtype not in ("exact", "prefix", "wildcard"):
        raise HTTPException(status_code=400, detail="match_type must be one of: exact, prefix, wildcard")
    rec = get_db().create_model_mapping(payload.model_copy(update={"match_type": mtype}))
    return rec.model_dump()


@admin_router.patch("/model-mappings/{mapping_id}")
async def update_model_mapping(mapping_id: str, payload: ModelMappingUpdate):
    if payload.match_type is not None:
        mtype = payload.match_type.strip().lower()
        if mtype not in ("exact", "prefix", "wildcard"):
            raise HTTPException(status_code=400, detail="match_type must be one of: exact, prefix, wildcard")
        payload = payload.model_copy(update={"match_type": mtype})
    rec = get_db().update_model_mapping(mapping_id, payload)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Model mapping '{mapping_id}' not found")
    return rec.model_dump()


@admin_router.delete("/model-mappings/{mapping_id}")
async def delete_model_mapping(mapping_id: str):
    if not get_db().delete_model_mapping(mapping_id):
        raise HTTPException(status_code=404, detail=f"Model mapping '{mapping_id}' not found")
    return {"ok": True, "deleted": mapping_id}


@admin_router.get("/tasks")
async def list_tasks(
    status: Optional[str] = Query(None),
    batch_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    db = get_db()
    gw_router = get_router()
    tasks = db.list_tasks(status=status, batch_id=batch_id, limit=limit, offset=offset)
    items: List[Dict[str, Any]] = []
    for t in tasks:
        d = t.model_dump()
        if t.job_id:
            jview = gw_router.get_job_view(t.job_id)
            if jview:
                d["job_status"] = jview.get("status")
                d["progress_pct"] = jview.get("progress_pct", 0)
                d["output_url"] = jview.get("video_url") or jview.get("output_url")
        items.append(d)
    counts = db.count_tasks_by_status()
    return {
        "items": items,
        "counts": counts,
        "total": sum(counts.values()) if not status and not batch_id else len(items),
    }


@admin_router.post("/tasks/batch")
async def submit_batch_tasks(payload: BatchTaskCreate):
    try:
        return get_router().submit_batch_tasks(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@admin_router.post("/tasks/{task_id}/retry")
async def retry_task(task_id: str):
    try:
        return get_router().retry_job_or_task(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")


@admin_router.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str):
    try:
        updated = await get_router().cancel_task(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
    return {"ok": True, "task": updated.model_dump()}


@admin_router.delete("/tasks/{task_id}")
async def delete_task(task_id: str):
    db = get_db()
    existing = db.get_task(task_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
    if existing.status in ("queued", "running") and existing.job_id:
        try:
            await get_router().cancel_video_job(existing.job_id)
        except Exception:
            pass
    db.delete_task(task_id)
    return {"ok": True, "deleted": task_id}


@admin_router.get("/webhooks")
async def list_webhooks():
    webhooks = get_db().list_webhooks()
    return {
        "items": [w.model_dump() for w in webhooks],
        "available_events": list(WEBHOOK_EVENT_TYPES),
        "providers": ["feishu", "slack", "discord", "generic"],
    }


@admin_router.post("/webhooks")
async def create_webhook(payload: WebhookCreate):
    prov = (payload.provider or "generic").strip().lower()
    if prov not in ("feishu", "slack", "discord", "generic"):
        raise HTTPException(status_code=400, detail="provider must be one of: feishu, slack, discord, generic")
    url = (payload.url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Webhook URL must start with http:// or https://")
    rec = get_db().create_webhook(payload.model_copy(update={"provider": prov, "url": url}))
    return rec.model_dump()


@admin_router.patch("/webhooks/{webhook_id}")
async def update_webhook(webhook_id: str, payload: WebhookUpdate):
    updates = payload.model_dump(exclude_unset=True)
    if "provider" in updates and updates["provider"] is not None:
        prov = str(updates["provider"]).strip().lower()
        if prov not in ("feishu", "slack", "discord", "generic"):
            raise HTTPException(status_code=400, detail="provider must be one of: feishu, slack, discord, generic")
        updates["provider"] = prov
    if "url" in updates and updates["url"] is not None:
        url = str(updates["url"]).strip()
        if not url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="Webhook URL must start with http:// or https://")
        updates["url"] = url
    rec = get_db().update_webhook(webhook_id, updates)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Webhook '{webhook_id}' not found")
    return rec.model_dump()


@admin_router.delete("/webhooks/{webhook_id}")
async def delete_webhook(webhook_id: str):
    if not get_db().delete_webhook(webhook_id):
        raise HTTPException(status_code=404, detail=f"Webhook '{webhook_id}' not found")
    return {"ok": True, "deleted": webhook_id}


@admin_router.post("/webhooks/{webhook_id}/test")
async def test_webhook(webhook_id: str):
    try:
        res = await get_webhook_dispatcher().test_webhook(webhook_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Webhook '{webhook_id}' not found")
    refreshed = get_db().get_webhook(webhook_id)
    return {
        **res,
        "webhook": refreshed.model_dump() if refreshed else None,
    }


# ---------------------------------------------------------------------------
# Audit Logs & Global Settings
# ---------------------------------------------------------------------------


@admin_router.get("/logs")
async def list_request_logs(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    model: Optional[str] = Query(None),
    status_code: Optional[int] = Query(None),
    api_key_id: Optional[str] = Query(None),
    node_id: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
):
    items, total = get_db().list_request_logs(
        limit=limit,
        offset=offset,
        model=model,
        status_code=status_code,
        api_key_id=api_key_id,
        node_id=node_id,
        search=search,
    )
    return {
        "items": [r.model_dump() for r in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


def _build_log_curl_command(log_rec: Any, base_url: str) -> str:
    method = (log_rec.method or "GET").upper()
    url = f"{base_url.rstrip('/')}{log_rec.endpoint}"
    meta = dict(log_rec.request_meta or {})
    payload = meta.get("request_payload")

    parts = [f"curl -X {method}", shlex.quote(url)]
    if log_rec.endpoint.startswith("/v1beta/"):
        parts.append("-H 'x-goog-api-key: <YOUR_API_KEY>'")
    else:
        parts.append("-H 'Authorization: Bearer <YOUR_API_KEY>'")

    if method in ("POST", "PUT", "PATCH") and isinstance(payload, dict):
        parts.append("-H 'Content-Type: application/json'")
        body_json = json.dumps(payload, ensure_ascii=False)
        parts.append(f"-d {shlex.quote(body_json)}")
    return " \\\n  ".join(parts)


@admin_router.get("/logs/export")
async def export_request_logs(
    format: str = Query("json"),
    limit: int = Query(1000, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    model: Optional[str] = Query(None),
    status_code: Optional[int] = Query(None),
    api_key_id: Optional[str] = Query(None),
    node_id: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
):
    """Export filtered audit logs as JSON or RFC-4180 CSV."""
    fmt = (format or "json").strip().lower()
    if fmt not in ("json", "csv"):
        raise HTTPException(status_code=400, detail="format must be 'json' or 'csv'")

    items, total = get_db().list_request_logs(
        limit=limit,
        offset=offset,
        model=model,
        status_code=status_code,
        api_key_id=api_key_id,
        node_id=node_id,
        search=search,
    )
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "created_at",
                "method",
                "endpoint",
                "model",
                "status_code",
                "latency_ms",
                "node_id",
                "node_name",
                "api_key_id",
                "api_key_name",
                "client_ip",
                "error_detail",
            ]
        )
        for r in items:
            writer.writerow(
                [
                    r.id,
                    r.created_at,
                    r.method,
                    r.endpoint,
                    r.model or "",
                    r.status_code,
                    r.latency_ms,
                    r.node_id or "",
                    r.node_name or "",
                    r.api_key_id or "",
                    r.api_key_name or "",
                    r.client_ip or "",
                    r.error_detail or "",
                ]
            )
        return Response(
            content=buf.getvalue().encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="colab2api-logs.csv"',
                "Cache-Control": "no-store",
            },
        )

    return JSONResponse(
        content={
            "exported_at": utc_now_iso(),
            "total": total,
            "count": len(items),
            "items": [r.model_dump() for r in items],
        },
        headers={
            "Content-Disposition": 'attachment; filename="colab2api-logs.json"',
            "Cache-Control": "no-store",
        },
    )


@admin_router.get("/logs/{log_id}")
async def get_request_log_detail(log_id: int, request: Request):
    """Detailed audit log view with redacted request/response payloads and generated cURL."""
    rec = get_db().get_request_log(log_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Request log '{log_id}' not found")

    meta = dict(rec.request_meta or {})
    base_url = resolve_public_base_url(request)
    is_replayable = bool(
        meta.get("replayable", rec.method.upper() == "GET" or meta.get("request_payload") is not None)
        and (rec.endpoint.startswith("/v1/") or rec.endpoint.startswith("/v1beta/"))
    )
    out = rec.model_dump()
    out.update(
        {
            "request_payload": meta.get("request_payload"),
            "request_headers": meta.get("request_headers") or {},
            "response_summary": meta.get("response_summary"),
            "replayable": is_replayable,
            "curl_command": _build_log_curl_command(rec, base_url),
        }
    )
    return out


@admin_router.post("/logs/{log_id}/replay")
async def replay_request_log(
    log_id: int,
    request: Request,
    overrides: Optional[Dict[str, Any]] = Body(default=None),
):
    """Re-execute a recorded `/v1/*` or `/v1beta/*` request against the live ASGI gateway app."""
    db = get_db()
    rec = db.get_request_log(log_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Request log '{log_id}' not found")

    endpoint = (rec.endpoint or "").strip()
    if not (endpoint.startswith("/v1/") or endpoint.startswith("/v1beta/")):
        raise HTTPException(
            status_code=400,
            detail=f"Only /v1/* and /v1beta/* endpoints can be replayed (got '{endpoint}')",
        )

    method = (rec.method or "GET").upper()
    if method not in ("GET", "POST"):
        raise HTTPException(status_code=400, detail=f"Replay supports GET/POST only (got '{method}')")

    meta = dict(rec.request_meta or {})
    ov = overrides if isinstance(overrides, dict) else {}
    req_payload = ov.get("payload") if "payload" in ov else meta.get("request_payload")

    if method == "POST" and not isinstance(req_payload, dict):
        raise HTTPException(
            status_code=400,
            detail="Recorded POST request does not have a replayable JSON payload",
        )

    # Resolve replay authentication cleanly (prefer original enabled key -> first enabled key -> playground token)
    headers: Dict[str, str] = {"X-Colab2API-Replay-Of": str(log_id)}
    replay_key = db.get_api_key(rec.api_key_id) if rec.api_key_id else None
    if replay_key is None or not replay_key.enabled:
        enabled_keys = [k for k in db.list_api_keys() if k.enabled]
        replay_key = enabled_keys[0] if enabled_keys else None

    if replay_key is not None:
        if endpoint.startswith("/v1beta/"):
            headers["x-goog-api-key"] = replay_key.key
        else:
            headers["Authorization"] = f"Bearer {replay_key.key}"
    else:
        headers["x-colab2api-playground"] = "1"
        headers["x-playground-token"] = get_playground_token(request)

    if isinstance(ov.get("headers"), dict):
        for hk, hv in ov["headers"].items():
            if hk and hv is not None and str(hk).lower() not in ("host", "content-length"):
                headers[str(hk)] = str(hv)

    base_url = resolve_public_base_url(request)
    t0 = time.perf_counter()
    transport = httpx.ASGITransport(app=request.app)
    async with httpx.AsyncClient(transport=transport, base_url=base_url, timeout=120.0) as client:
        if method == "GET":
            resp = await client.get(endpoint, headers=headers)
        else:
            resp = await client.post(endpoint, headers=headers, json=req_payload)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    ctype = (resp.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        try:
            resp_body: Any = resp.json()
        except Exception:
            resp_body = resp.text[:4000]
    else:
        resp_body = resp.text[:4000]

    latest_logs, _ = db.list_request_logs(limit=1, offset=0)
    replay_log_id = latest_logs[0].id if (latest_logs and latest_logs[0].id != log_id) else None

    return {
        "ok": 200 <= resp.status_code < 400,
        "source_log_id": log_id,
        "replay_log_id": replay_log_id,
        "method": method,
        "endpoint": endpoint,
        "status_code": resp.status_code,
        "latency_ms": elapsed_ms,
        "content_type": ctype,
        "response_body": resp_body,
    }


# ---------------------------------------------------------------------------
# Sanitized Config Backup / Restore (Round 3)
# ---------------------------------------------------------------------------


@admin_router.get("/config/export")
async def export_config(
    include_secrets: bool = Query(False),
    download: bool = Query(False),
):
    """Export sanitized versioned configuration bundle JSON (redacts secrets by default)."""
    bundle = config_io.export_config_bundle(include_secrets=include_secrets)
    headers = {"Cache-Control": "no-store"}
    if download:
        headers["Content-Disposition"] = 'attachment; filename="colab2api-config-backup.json"'
    return JSONResponse(content=bundle, headers=headers)


@admin_router.post("/config/import")
async def import_config(
    payload: Dict[str, Any] = Body(...),
    dry_run: bool = Query(True),
    mode: str = Query("merge"),
):
    """Validate, diff-preview (`dry_run=true`), or atomically apply (`dry_run=false`) a config bundle."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    # Support either raw bundle body + query params OR wrapped {"bundle": {...}, "dry_run": ..., "mode": ...}
    if "bundle" in payload and isinstance(payload["bundle"], dict):
        bundle = payload["bundle"]
        eff_dry_run = bool(payload["dry_run"]) if "dry_run" in payload else dry_run
        eff_mode = str(payload.get("mode") or mode)
    else:
        bundle = payload
        eff_dry_run = dry_run
        eff_mode = mode

    try:
        result = config_io.import_config_bundle(bundle, dry_run=eff_dry_run, mode=eff_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"导入配置失败: {exc}")
    return result


# ---------------------------------------------------------------------------
# Optional Admin Password Protection (Round 3)
# ---------------------------------------------------------------------------


@admin_router.get("/auth/status")
async def admin_auth_status(request: Request):
    """Return current admin auth protection state & whether this request is authenticated."""
    return get_auth_status_payload(request)


@admin_router.post("/auth/setup")
async def admin_auth_setup(
    request: Request,
    payload: Dict[str, Any] = Body(...),
):
    """Enable admin password protection (or rotate password when already authenticated)."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    password = str(payload.get("password") or "")
    current_password = payload.get("current_password")

    db = get_db()
    if is_admin_auth_enabled(db) and current_password is not None:
        if not verify_admin_password(str(current_password), db=db):
            raise HTTPException(status_code=401, detail="Current admin password is incorrect")

    try:
        res = setup_admin_password(password, db=db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    resp = JSONResponse(
        content={
            "ok": True,
            "enabled": True,
            "authenticated": True,
            "token": res["session_token"],
            "admin_token": res["admin_token"],
            "expires_at": res["expires_at"],
            "cookie_name": ADMIN_COOKIE_NAME,
        }
    )
    set_admin_session_cookie(resp, request, res["session_token"])
    return resp


@admin_router.post("/auth/login")
async def admin_auth_login(
    request: Request,
    payload: Dict[str, Any] = Body(...),
):
    """Verify admin password and issue HMAC-SHA256 HttpOnly session cookie + X-Admin-Token."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    db = get_db()
    if not is_admin_auth_enabled(db):
        raise HTTPException(status_code=400, detail="Admin password protection is not enabled")

    password = str(payload.get("password") or "")
    if not verify_admin_password(password, db=db):
        raise HTTPException(status_code=401, detail="Invalid admin password")

    sess_token, exp_ts = create_session_token(db)
    from datetime import datetime, timezone

    exp_iso = datetime.fromtimestamp(exp_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    resp = JSONResponse(
        content={
            "ok": True,
            "enabled": True,
            "authenticated": True,
            "token": sess_token,
            "expires_at": exp_iso,
            "cookie_name": ADMIN_COOKIE_NAME,
        }
    )
    set_admin_session_cookie(resp, request, sess_token)
    return resp


@admin_router.post("/auth/logout")
async def admin_auth_logout(request: Request):
    """Revoke active session token and clear HttpOnly session cookie."""
    cookie_val = request.cookies.get(ADMIN_COOKIE_NAME)
    if cookie_val:
        revoke_session_token(cookie_val)
    hdr_tok = (request.headers.get("x-admin-token") or "").strip()
    if hdr_tok:
        revoke_session_token(hdr_tok)

    resp = JSONResponse(
        content={
            "ok": True,
            "authenticated": not is_admin_auth_enabled(get_db()),
            "enabled": is_admin_auth_enabled(get_db()),
        }
    )
    clear_admin_session_cookie(resp, request)
    return resp


@admin_router.post("/auth/disable")
async def admin_auth_disable(
    request: Request,
    payload: Optional[Dict[str, Any]] = Body(default=None),
):
    """Disable admin password protection (requires authenticated session when enabled)."""
    db = get_db()
    body = payload if isinstance(payload, dict) else {}
    if body.get("password") is not None:
        if not verify_admin_password(str(body.get("password") or ""), db=db):
            raise HTTPException(status_code=401, detail="Invalid admin password")
    blocked_reason = admin_auth_disable_blocked_reason(request)
    if blocked_reason:
        raise HTTPException(status_code=400, detail=blocked_reason)
    try:
        disable_admin_auth(db=db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    resp = JSONResponse(content={"ok": True, "enabled": False, "authenticated": True})
    clear_admin_session_cookie(resp, request)
    return resp


@admin_router.get("/settings")
async def get_settings():
    settings = get_db().get_settings().model_dump()
    settings["detected_system_proxy"] = get_configured_proxy() or get_system_proxy()
    return settings


@admin_router.put("/settings")
async def update_settings(payload: SettingsUpdate):
    if payload.routing_strategy is not None:
        strat = payload.routing_strategy.strip().lower()
        if strat not in VALID_ROUTING_STRATEGIES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid routing_strategy '{strat}'. Allowed: {', '.join(VALID_ROUTING_STRATEGIES)}",
            )
        payload = payload.model_copy(update={"routing_strategy": strat})
    updated = get_db().update_settings(payload).model_dump()
    updated["detected_system_proxy"] = get_configured_proxy() or get_system_proxy()
    return updated


# ---------------------------------------------------------------------------
# Media Static Serving (/media/{filename} + /api/outputs/{filename} alias)
# ---------------------------------------------------------------------------


def _serve_media_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    if not safe or safe in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid filename")

    candidates = [get_router().outputs_dir / safe, OUTPUTS_DIR / safe]
    target: Optional[Path] = None
    for cand in candidates:
        if cand.exists() and cand.is_file():
            target = cand
            break
    if target is None:
        raise HTTPException(status_code=404, detail="Media file not found")

    ext = target.suffix.lower()
    mime_map = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    media_type = mime_map.get(ext) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    return FileResponse(str(target), media_type=media_type, filename=safe)


@media_router.get("/media/{filename}")
async def serve_media(filename: str):
    return _serve_media_file(filename)


@media_router.get("/api/outputs/{filename}")
async def serve_legacy_output(filename: str):
    return _serve_media_file(filename)
