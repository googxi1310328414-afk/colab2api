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
    HubBookmarkCreate,
    HubDeployRequest,
    HubEstimateRequest,
    HubInspectRequest,
    ManualNodeCreate,
    ModelMappingCreate,
    ModelMappingUpdate,
    NodeCreate,
    NodeDeployRequest,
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
# Open-Source Model Hub & Pre-Flight VRAM Guardrail (v3.1)
# ---------------------------------------------------------------------------


def _lookup_curated_hub_hints(source: str, repo_id: str) -> Dict[str, Any]:
    """Return instant zero-network curated/cached metadata hints for known models."""
    from colab2api import model_hub as hub_mod

    src = (source or "huggingface").strip().lower()
    rid_low = (repo_id or "").strip().lower()
    if not rid_low:
        return {}

    catalog_map = {
        "ollama": hub_mod.OLLAMA_CURATED_CATALOG,
        "huggingface": getattr(hub_mod, "_HF_FALLBACK_CATALOG", ()),
        "modelscope": getattr(hub_mod, "_MODELSCOPE_FALLBACK_CATALOG", ()),
        "civitai": getattr(hub_mod, "_CIVITAI_FALLBACK_CATALOG", ()),
    }
    for item in catalog_map.get(src, ()):
        if str(item.get("repo_id") or "").strip().lower() == rid_low:
            return dict(item)
    return {}


@admin_router.get("/hub/search")
async def search_model_hub(
    q: str = Query(""),
    source: str = Query("all"),
    modality: str = Query("all"),
    fits_gpu: Optional[str] = Query(None),
    limit: int = Query(48, ge=1, le=200),
    page: int = Query(1, ge=1, le=20),
    sort: str = Query("popular"),
    refresh: bool = Query(False, description="Bypass the per-site cache and circuit breaker (console refresh button)"),
):
    """Unified 4-site open-source Model Hub search (HF / ModelScope / Civitai / Ollama) with pagination & GPU filtering."""
    from colab2api import recipes as recipes_mod
    from colab2api.model_hub import get_model_hub

    res = await get_model_hub().search_models(
        q=q,
        source=source,
        modality=modality,
        fits_gpu=fits_gpu,
        limit=limit,
        page=page,
        sort=sort,
        refresh=refresh,
    )
    return {
        "ok": True,
        **res,
        "gpus": [g.model_dump() for g in recipes_mod.list_gpus()],
    }


@admin_router.post("/hub/inspect")
async def inspect_hub_model(payload: HubInspectRequest):
    """Inspect any model URL or repo_id across the 4 hubs and return metadata + VRAM matrix + resource_plan."""
    from colab2api import recipes as recipes_mod
    from colab2api.model_hub import get_model_hub

    query = (payload.query_or_url or payload.url or payload.repo_id or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="请提供模型链接 (URL) 或模型 ID (repo_id)")

    sel_gpu = (payload.selected_gpu or payload.gpu_tier or "").strip().upper() or None
    try:
        card = await get_model_hub().inspect_model(
            query,
            source=payload.source,
            precision=payload.precision,
            quantization=payload.quantization,
            offload_mode=payload.offload_mode,
            context_length=payload.context_length,
            max_resolution=payload.max_resolution,
            max_frames=payload.max_frames,
            selected_gpu=sel_gpu,
            token=payload.token,
            variant_id=payload.variant_id,
            base_model_repo=payload.base_model_repo,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"模型元数据解析失败: {exc}")

    vram_est = card.get("vram_estimate") if isinstance(card.get("vram_estimate"), dict) else {}
    resource_plan = card.get("resource_plan") or vram_est.get("resource_plan")
    bm = get_db().get_hub_bookmark_by_repo(
        str(card.get("source") or "huggingface"),
        str(card.get("repo_id") or ""),
    )

    return {
        **card,
        "ok": True,
        "model": card,
        "vram_estimate": card.get("vram_estimate"),
        "resource_plan": resource_plan,
        "compatibility": card.get("compatibility"),
        "variants": card.get("variants") or [],
        "selected_variant_id": card.get("selected_variant_id"),
        "suggested_base_models": card.get("suggested_base_models") or [],
        "bookmark": bm.model_dump() if bm else None,
        "gpus": [g.model_dump() for g in recipes_mod.list_gpus()],
    }


@admin_router.post("/hub/estimate")
async def estimate_hub_model_vram(payload: HubEstimateRequest):
    """Fast local interactive VRAM + disk/CU resource-plan re-calculation when toggling GPU/precision/offload/limits."""
    from colab2api.vram_estimator import estimate_model_vram, validate_vram_guardrail

    sel_gpu = (payload.selected_gpu or payload.gpu_tier or "").strip().upper() or None
    estimate = estimate_model_vram(
        modality=payload.modality,
        repo_id=payload.repo_id,
        name=payload.name or payload.repo_id,
        weight_bytes=payload.weight_bytes,
        param_billions=payload.param_billions,
        precision=payload.precision,
        quantization=payload.quantization,
        offload_mode=payload.offload_mode,
        context_length=payload.context_length,
        max_resolution=payload.max_resolution,
        max_frames=payload.max_frames,
        selected_gpu=sel_gpu,
        architecture=payload.architecture,
        source=payload.source,
        runtime_id=payload.runtime_id,
        gated=payload.gated,
        requires_token=payload.requires_token,
        has_token=payload.has_token,
        is_lora=payload.is_lora,
        base_model=payload.base_model,
        base_model_repo=payload.base_model_repo,
    )
    target_gpu = sel_gpu or str(estimate.get("recommended_gpu") or "L4")
    guard_ok, guard_err, guard_details = validate_vram_guardrail(
        estimate,
        target_gpu,
        allow_vram_overflow=False,
    )
    return {
        **estimate,
        "ok": True,
        "vram_estimate": estimate,
        "resource_plan": estimate.get("resource_plan"),
        "compatibility": estimate.get("compatibility"),
        "suggested_base_models": estimate.get("suggested_base_models") or [],
        "guardrail": {
            "ok": guard_ok,
            "error": guard_err,
            **guard_details,
        },
    }


async def execute_hub_deploy(payload: HubDeployRequest) -> Dict[str, Any]:
    """Shared Model Hub deployment pipeline (used by both Admin API and MCP `deploy_hub_model`)."""
    from colab2api import recipes as recipes_mod
    from colab2api.colab_manager import VramGuardrailError, get_colab_manager
    from colab2api.hub_runtimes import HUB_RUNTIME_SPECS, is_hub_runtime
    from colab2api.model_hub import (
        RUNTIME_ROUTING,
        classify_model,
        get_model_hub,
        parse_model_reference,
    )
    from colab2api.vram_estimator import (
        estimate_model_vram,
        get_suggested_base_models,
        validate_vram_guardrail,
    )

    raw_ref = (payload.repo_id or payload.query_or_url or payload.url or "").strip()
    if not raw_ref:
        raise HTTPException(status_code=400, detail="repo_id 或模型 URL 不能为空")

    try:
        eff_source, eff_repo_id, ref_extras = parse_model_reference(
            raw_ref,
            source=payload.source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if payload.account_id and not get_db().get_account(payload.account_id):
        raise HTTPException(status_code=404, detail=f"Account '{payload.account_id}' not found")

    req_variant = (payload.variant_id or "").strip() or None
    if req_variant:
        if eff_source == "ollama":
            base_name = eff_repo_id.split(":", 1)[0]
            eff_repo_id = req_variant if ":" in req_variant else f"{base_name}:{req_variant}"
        elif eff_source == "civitai":
            ref_extras["version_id"] = req_variant
        else:
            ref_extras["filename"] = req_variant

    hub = get_model_hub()
    hints = _lookup_curated_hub_hints(eff_source, eff_repo_id)

    # Reuse already-cached inspect result if present (zero network overhead)
    cached_raw = hub._cache_get(
        f"inspect_raw|{eff_source}|{eff_repo_id}|{ref_extras.get('version_id', '')}|{ref_extras.get('filename', '')}"
    )
    if isinstance(cached_raw, dict):
        hints = {**hints, **cached_raw}

    # Fast-fail when caller explicitly flags is_lora=True without base_model_repo (avoids unneeded remote inspect)
    if payload.is_lora is True and not (payload.base_model_repo or "").strip():
        base_hint = (payload.base_model or payload.architecture or "").strip() or None
        raise HTTPException(
            status_code=400,
            detail={
                "code": "lora_base_required",
                "message": "LoRA 适配器不能独立运行，请先选择或填写兼容的基座模型仓库 (base_model_repo)。",
                "base_model": base_hint,
                "suggested_base_models": get_suggested_base_models(base_hint),
            },
        )

    # For Civitai models deployed directly by ID without file_url, inspect to resolve download URL & bytes
    eff_file_url = (payload.file_url or ref_extras.get("file_url") or hints.get("file_url") or "").strip() or None
    if eff_source == "civitai" and not eff_file_url:
        try:
            inspected = await hub.inspect_model(
                eff_repo_id,
                source="civitai",
                precision=payload.precision,
                quantization=payload.quantization,
                offload_mode=payload.offload_mode,
                selected_gpu=payload.gpu_tier,
                token=payload.token,
                variant_id=req_variant,
                base_model_repo=payload.base_model_repo,
            )
            hints = {**hints, **inspected}
            eff_file_url = str(inspected.get("file_url") or "").strip() or None
        except Exception:
            pass

    eff_name = (payload.name or "").strip() or str(hints.get("name") or eff_repo_id.split("/")[-1])
    eff_weight_bytes = payload.weight_bytes if payload.weight_bytes is not None else hints.get("weight_bytes")
    eff_param_b = payload.param_billions if payload.param_billions is not None else hints.get("param_billions")
    eff_arch = (payload.architecture or payload.base_model or hints.get("architecture") or hints.get("base_model") or "").strip() or None
    eff_base_model = (payload.base_model or hints.get("base_model") or eff_arch or "").strip() or None
    eff_is_lora = (
        bool(payload.is_lora)
        if payload.is_lora is not None
        else bool(hints.get("is_lora", False))
    )
    eff_base_model_repo = (payload.base_model_repo or "").strip() or None
    try:
        eff_lora_scale = round(max(0.05, min(2.0, float(payload.lora_scale if payload.lora_scale is not None else 0.85))), 2)
    except (TypeError, ValueError):
        eff_lora_scale = 0.85

    if eff_is_lora and not eff_base_model_repo:
        suggested_bases = get_suggested_base_models(eff_base_model or eff_arch)
        raise HTTPException(
            status_code=400,
            detail={
                "code": "lora_base_required",
                "message": "LoRA 适配器不能独立运行，请先选择或填写兼容的基座模型仓库 (base_model_repo)。",
                "base_model": eff_base_model,
                "suggested_base_models": suggested_bases,
            },
        )

    eff_gguf_filename = (
        payload.gguf_filename
        or (req_variant if (req_variant and req_variant.lower().endswith(".gguf")) else None)
        or ref_extras.get("filename")
        or hints.get("gguf_filename")
        or ""
    ).strip() or None
    eff_is_gguf = (
        bool(payload.is_gguf)
        if payload.is_gguf is not None
        else bool(
            hints.get("is_gguf")
            or eff_source == "ollama"
            or "gguf" in f"{eff_repo_id} {eff_gguf_filename or ''}".lower()
        )
    )
    eff_is_single_file = (
        bool(payload.is_single_file)
        if payload.is_single_file is not None
        else bool(
            (not eff_is_lora)
            and (hints.get("is_single_file") or eff_source == "civitai" or bool(eff_file_url))
        )
    )

    classified = classify_model(
        source=eff_source,
        repo_id=eff_repo_id,
        name=eff_name,
        pipeline_tag=str(hints.get("pipeline_tag") or ""),
        tags=list(hints.get("tags") or []),
        base_model=eff_base_model or "",
        is_gguf=eff_is_gguf,
    )

    eff_runtime_id = (payload.runtime_id or "").strip()
    eff_modality = (payload.modality or "").strip().lower()
    if eff_runtime_id:
        if not is_hub_runtime(eff_runtime_id):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported Model Hub runtime_id '{eff_runtime_id}'. Allowed: {', '.join(HUB_RUNTIME_SPECS.keys())}",
            )
        if eff_modality not in ("text", "image", "video"):
            eff_modality = RUNTIME_ROUTING[eff_runtime_id][0]
    else:
        if eff_is_lora:
            eff_modality = "image"
            eff_runtime_id = "hub-image-diffusers"
        elif eff_modality in ("text", "image", "video"):
            if eff_modality == "video":
                eff_runtime_id = "hub-video-diffusers"
            elif eff_modality == "image":
                eff_runtime_id = "hub-image-diffusers"
            else:
                eff_runtime_id = "hub-llm-ollama" if eff_is_gguf else "hub-llm-vllm"
        else:
            eff_modality = classified["modality"]
            eff_runtime_id = classified["runtime_id"]

    req_gpu = (payload.gpu_tier or "").strip().upper() or None
    if req_gpu and req_gpu not in recipes_mod.GPU_CATALOG and req_gpu not in ("V5E1", "V6E1"):
        raise HTTPException(status_code=400, detail=f"不支持的 GPU 规格: '{req_gpu}'")

    eff_gated = bool(payload.gated or hints.get("gated", False))
    eff_requires_token = bool(payload.requires_token or hints.get("requires_token", False) or eff_gated)
    has_token = bool(payload.token and payload.token.strip())

    estimate = estimate_model_vram(
        modality=eff_modality,
        repo_id=eff_repo_id,
        name=eff_name,
        weight_bytes=eff_weight_bytes,
        param_billions=eff_param_b,
        precision=payload.precision,
        quantization=payload.quantization,
        offload_mode=payload.offload_mode,
        context_length=payload.context_length,
        max_resolution=payload.max_resolution,
        max_frames=payload.max_frames,
        selected_gpu=req_gpu,
        architecture=eff_arch,
        source=eff_source,
        runtime_id=eff_runtime_id,
        gated=eff_gated,
        requires_token=eff_requires_token,
        has_token=has_token,
        is_lora=eff_is_lora,
        base_model=eff_base_model,
        base_model_repo=eff_base_model_repo,
    )

    eff_gpu_tier = req_gpu or str(estimate.get("recommended_gpu") or "L4").upper()
    if req_gpu is None:
        estimate = estimate_model_vram(
            modality=eff_modality,
            repo_id=eff_repo_id,
            name=eff_name,
            weight_bytes=eff_weight_bytes,
            param_billions=eff_param_b,
            precision=payload.precision,
            quantization=payload.quantization,
            offload_mode=payload.offload_mode,
            context_length=payload.context_length,
            max_resolution=payload.max_resolution,
            max_frames=payload.max_frames,
            selected_gpu=eff_gpu_tier,
            architecture=eff_arch,
            source=eff_source,
            runtime_id=eff_runtime_id,
            gated=eff_gated,
            requires_token=eff_requires_token,
            has_token=has_token,
            is_lora=eff_is_lora,
            base_model=eff_base_model,
            base_model_repo=eff_base_model_repo,
        )

    guard_ok, guard_err, guard_details = validate_vram_guardrail(
        estimate,
        eff_gpu_tier,
        allow_vram_overflow=bool(payload.allow_vram_overflow),
    )
    if not guard_ok:
        err_code = str(guard_details.get("code") or "vram_exceeded")
        raise HTTPException(
            status_code=400,
            detail={
                "message": guard_err or "显存/磁盘预检拦截：超出目标 GPU 或 Colab 磁盘安全上限",
                "code": err_code,
                "vram_estimate": estimate,
                "resource_plan": estimate.get("resource_plan"),
                "compatibility": estimate.get("compatibility"),
                "recommended_gpu": guard_details.get("recommended_gpu") or estimate.get("recommended_gpu"),
                "recommended_quant": guard_details.get("recommended_quant") or estimate.get("recommended_quant"),
                "recommended_offload": guard_details.get("recommended_offload") or estimate.get("offload_effective"),
                "gpu_tier": eff_gpu_tier,
                "status": guard_details.get("status", "blocked"),
                "estimated_vram_gb": guard_details.get("estimated_vram_gb"),
                "usable_vram_gb": guard_details.get("usable_vram_gb"),
                "utilization_pct": guard_details.get("utilization_pct"),
                "headroom_gb": guard_details.get("headroom_gb"),
                "disk_required_gb": guard_details.get("disk_required_gb"),
                "disk_status": guard_details.get("disk_status"),
                "allow_vram_overflow": False,
            },
        )

    served_model_name = (payload.served_model_name or "").strip() or eff_repo_id
    safe_limits = dict(guard_details.get("safe_limits") or estimate.get("safe_runtime_limits") or {})
    r_plan = estimate.get("resource_plan") if isinstance(estimate.get("resource_plan"), dict) else {}
    vram_summary = {
        "weights_gb": estimate.get("weights_gb"),
        "total_full_gb": estimate.get("total_full_gb"),
        "total_offload_gb": estimate.get("total_offload_gb"),
        "effective_vram_gb": estimate.get("effective_vram_gb"),
        "disk_required_gb": estimate.get("disk_required_gb"),
        "disk_status": r_plan.get("disk_status") or guard_details.get("disk_status"),
        "disk_utilization_pct": r_plan.get("disk_utilization_pct"),
        "estimated_cold_start_min": r_plan.get("estimated_cold_start_min"),
        "cu_per_hr": r_plan.get("cu_per_hr"),
        "precision_effective": estimate.get("precision_effective"),
        "offload_effective": estimate.get("offload_effective"),
        "gpu_tier": eff_gpu_tier,
        "status": guard_details.get("status"),
        "utilization_pct": guard_details.get("utilization_pct"),
        "headroom_gb": guard_details.get("headroom_gb"),
        "recommended_gpu": estimate.get("recommended_gpu"),
        "recommended_quant": estimate.get("recommended_quant"),
    }

    extra_cfg: Dict[str, Any] = dict(payload.extra_config or {})
    extra_cfg.update(
        {
            "hub_ephemeral": True,
            "hub_source": eff_source,
            "hub_repo_id": eff_repo_id,
            "hub_model_id": f"{eff_source}:{eff_repo_id}",
            "hub_modality": eff_modality,
            "served_model_name": served_model_name,
            "precision": estimate.get("precision_effective") or payload.precision,
            "offload_mode": estimate.get("offload_effective") or payload.offload_mode,
            "vram_limits": safe_limits,
            "vram_estimate_summary": vram_summary,
            "resource_plan": r_plan,
            "compatibility": estimate.get("compatibility"),
            "allow_vram_overflow": bool(payload.allow_vram_overflow),
            "vram_guardrail_verified": True,
            "is_single_file": eff_is_single_file,
            "is_lora": eff_is_lora,
            "lora_scale": eff_lora_scale,
        }
    )
    if req_variant:
        extra_cfg["variant_id"] = req_variant
    if eff_base_model_repo:
        extra_cfg["base_model_repo"] = eff_base_model_repo
    if eff_weight_bytes is not None:
        extra_cfg["weight_bytes"] = int(eff_weight_bytes)
    if eff_param_b is not None:
        extra_cfg["param_billions"] = float(eff_param_b)
    if eff_arch:
        extra_cfg["architecture"] = eff_arch
    if eff_base_model:
        extra_cfg["base_model"] = eff_base_model
    if eff_file_url:
        extra_cfg["file_url"] = eff_file_url
    if eff_gguf_filename:
        extra_cfg["gguf_filename"] = eff_gguf_filename
    if payload.lora_url:
        extra_cfg["lora_url"] = payload.lora_url.strip()
    elif eff_is_lora and eff_file_url:
        extra_cfg["lora_url"] = eff_file_url
    if payload.lora_repo:
        extra_cfg["lora_repo"] = payload.lora_repo.strip()
    elif eff_is_lora and not eff_file_url and eff_source in ("huggingface", "modelscope"):
        extra_cfg["lora_repo"] = eff_repo_id
    if payload.token and payload.token.strip():
        tok_clean = payload.token.strip()
        extra_cfg["hub_token"] = tok_clean
        if eff_source == "huggingface":
            extra_cfg["hf_token"] = tok_clean
    # Extract VRAM-verified compatible GPUs & per-GPU safe limits from estimate matrix
    gpu_matrix = estimate.get("gpu_matrix") if isinstance(estimate.get("gpu_matrix"), list) else []
    compatible_gpus: List[str] = []
    compatible_gpu_limits: Dict[str, Any] = {}
    compatible_gpu_status: Dict[str, str] = {}
    for row in gpu_matrix:
        if not isinstance(row, dict) or not row.get("can_deploy"):
            continue
        gt = str(row.get("gpu_id") or row.get("gpu_tier") or row.get("gpu") or "").strip().upper()
        if not gt or (gt == "CPU" and eff_gpu_tier != "CPU"):
            continue
        if gt not in compatible_gpus:
            compatible_gpus.append(gt)
        compatible_gpu_status[gt] = str(row.get("status") or "safe").strip().lower()
        if isinstance(row.get("safe_limits"), dict):
            compatible_gpu_limits[gt] = dict(row["safe_limits"])
    if eff_gpu_tier and eff_gpu_tier not in compatible_gpus:
        compatible_gpus.insert(0, eff_gpu_tier)
    if compatible_gpus:
        extra_cfg["compatible_gpus"] = compatible_gpus
    if compatible_gpu_limits:
        extra_cfg["compatible_gpu_limits"] = compatible_gpu_limits

    if payload.fallback_gpus:
        clean_fb: List[str] = []
        for g in payload.fallback_gpus:
            gt = str(g or "").strip().upper()
            if gt and gt != eff_gpu_tier and gt not in clean_fb:
                clean_fb.append(gt)
        if clean_fb:
            extra_cfg["fallback_gpus"] = clean_fb
    elif payload.auto_fallback_gpus and len(compatible_gpus) > 1:
        # Auto-populate VRAM-safe fallback GPUs: prefer native GPU (safe/tight) over offload_only,
        # then rank by real-world Colab pool availability.
        avail_rank = {"L4": 0, "T4": 1, "A100": 2, "G4": 3, "H100": 4}
        auto_fbs = [g for g in compatible_gpus if g != eff_gpu_tier and g != "CPU"]
        auto_fbs.sort(
            key=lambda g: (
                1 if compatible_gpu_status.get(g) == "offload_only" else 0,
                avail_rank.get(g, 99),
            )
        )
        if auto_fbs:
            extra_cfg["fallback_gpus"] = auto_fbs[:3]

    if payload.queue_wait_minutes and int(payload.queue_wait_minutes) > 0:
        extra_cfg["queue_wait_minutes"] = max(0, min(120, int(payload.queue_wait_minutes)))
    if payload.context_length:
        extra_cfg["context_length"] = int(payload.context_length)
    if payload.max_resolution is not None:
        extra_cfg["max_resolution"] = int(payload.max_resolution)
    if payload.max_frames:
        extra_cfg["max_frames"] = int(payload.max_frames)

    node_models: List[str] = [served_model_name]
    if eff_repo_id and eff_repo_id not in node_models:
        node_models.append(eff_repo_id)

    tags: List[str] = ["model-hub", f"source:{eff_source}", f"modality:{eff_modality}"]
    if eff_is_lora:
        tags.append("lora")
    for t in payload.tags or []:
        ts = str(t or "").strip()
        if ts and ts not in tags:
            tags.append(ts)

    short_label = (payload.name or "").strip() or f"{served_model_name.split('/')[-1][:36]} ({eff_gpu_tier})"
    node_create = NodeCreate(
        name=short_label,
        account_id=payload.account_id,
        recipe_id=eff_runtime_id,
        gpu_tier=eff_gpu_tier,
        high_mem=payload.high_mem,
        auto_idle_minutes=payload.auto_idle_minutes,
        priority=payload.priority,
        weight=payload.weight,
        max_concurrency=payload.max_concurrency,
        group_id=payload.group_id,
        tags=tags,
        tunnel_mode=payload.tunnel_mode,
        drive_cache_enabled=payload.drive_cache_enabled,
        wake_on_demand=payload.wake_on_demand,
        auto_deploy=payload.auto_deploy,
        allow_vram_overflow=payload.allow_vram_overflow,
        models=node_models,
        extra_config=extra_cfg,
    )

    mgr = get_colab_manager()
    try:
        node = await _maybe_await(mgr.create_colab_node(node_create))
    except VramGuardrailError as exc:
        raise HTTPException(status_code=400, detail=exc.to_http_detail())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"创建模型广场节点失败: {exc}")

    # Auto-record/increment recent deploy history in independent `hub_bookmarks` table (preserving `is_starred`!)
    bookmark_rec = None
    try:
        bookmark_cfg: Dict[str, Any] = {
            "served_model_name": served_model_name,
            "context_length": int(payload.context_length) if payload.context_length else None,
            "max_resolution": int(payload.max_resolution) if payload.max_resolution is not None else None,
            "max_frames": int(payload.max_frames) if payload.max_frames else None,
            "is_lora": eff_is_lora,
            "base_model": eff_base_model,
            "architecture": eff_arch,
            "gguf_filename": eff_gguf_filename,
            "file_url": eff_file_url,
            "drive_cache_enabled": bool(payload.drive_cache_enabled),
            "auto_idle_minutes": int(payload.auto_idle_minutes),
        }
        bookmark_cfg = {k: v for k, v in bookmark_cfg.items() if v is not None}
        bookmark_rec = get_db().record_hub_deploy_history(
            source=eff_source,
            repo_id=eff_repo_id,
            name=eff_name,
            modality=eff_modality,
            runtime_id=eff_runtime_id,
            variant_id=req_variant,
            preferred_gpu=eff_gpu_tier,
            precision=str(estimate.get("precision_effective") or payload.precision or "auto"),
            offload_mode=str(estimate.get("offload_effective") or payload.offload_mode or "auto"),
            base_model_repo=eff_base_model_repo,
            lora_scale=eff_lora_scale,
            config=bookmark_cfg,
        )
    except Exception:
        bookmark_rec = None

    return {
        "ok": True,
        "node": _serialize_node(node),
        "vram_estimate": estimate,
        "resource_plan": r_plan,
        "compatibility": estimate.get("compatibility"),
        "bookmark": bookmark_rec.model_dump() if bookmark_rec else None,
        "guardrail": {
            "ok": True,
            **guard_details,
        },
        "deploy_started": bool(payload.auto_deploy),
    }


@admin_router.post("/hub/deploy")
async def deploy_hub_model(payload: HubDeployRequest):
    """Validate LoRA pairing & VRAM/disk guardrail, inject safe limits, and deploy an ephemeral Model Hub node."""
    return await execute_hub_deploy(payload)


@admin_router.get("/hub/bookmarks")
async def list_hub_bookmarks(
    starred_only: bool = Query(False),
    recent_only: bool = Query(False),
    limit: int = Query(100, ge=1, le=500),
):
    """List saved Model Hub starred bookmarks and recent deploy history (independent from custom_recipes)."""
    db = get_db()
    all_items = db.list_hub_bookmarks(limit=500)
    starred_count = sum(1 for b in all_items if b.is_starred)
    recent_count = sum(1 for b in all_items if (b.deploy_count or 0) > 0 or bool(b.last_deployed_at))
    if starred_only or recent_only:
        items = db.list_hub_bookmarks(
            starred_only=starred_only,
            recent_only=recent_only,
            limit=limit,
        )
    else:
        items = all_items[:limit]
    return {
        "ok": True,
        "items": [b.model_dump() for b in items],
        "starred_count": starred_count,
        "recent_count": recent_count,
        "total": len(items),
    }


@admin_router.post("/hub/bookmarks")
async def upsert_hub_bookmark(payload: HubBookmarkCreate):
    """Create, star/unstar, or update a Model Hub bookmark without touching Recipe Studio."""
    from colab2api.model_hub import parse_model_reference

    raw_repo = (payload.repo_id or "").strip()
    if not raw_repo:
        raise HTTPException(status_code=400, detail="repo_id 不能为空")

    eff_source = (payload.source or "huggingface").strip().lower() or "huggingface"
    eff_repo_id = raw_repo
    if raw_repo.startswith(("http://", "https://")):
        try:
            eff_source, eff_repo_id, _ = parse_model_reference(raw_repo, source=payload.source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    data = payload.model_dump(exclude_unset=True)
    data["source"] = eff_source
    data["repo_id"] = eff_repo_id
    if payload.is_starred is None:
        data["is_starred"] = True

    try:
        rec = get_db().upsert_hub_bookmark(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "ok": True,
        "bookmark": rec.model_dump(),
    }


@admin_router.delete("/hub/bookmarks/{bookmark_id}")
async def delete_hub_bookmark(bookmark_id: str):
    """Delete a saved Model Hub bookmark / history entry."""
    if not get_db().delete_hub_bookmark(bookmark_id):
        raise HTTPException(status_code=404, detail=f"Hub bookmark '{bookmark_id}' not found")
    return {"ok": True, "deleted": bookmark_id}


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
    from colab2api.colab_manager import VramGuardrailError, get_colab_manager

    mgr = get_colab_manager()
    try:
        node = await _maybe_await(mgr.create_colab_node(payload))
    except VramGuardrailError as exc:
        raise HTTPException(status_code=400, detail=exc.to_http_detail())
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


_VALID_NODE_GPU_TIERS = frozenset({"G4", "A100", "H100", "L4", "T4", "CPU", "V5E1", "V6E1"})


def _apply_node_gpu_and_fallback_updates(node: Any, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Validate & normalize gpu_tier/high_mem/account_id/fallback_gpus/queue_wait_minutes updates."""
    from colab2api.recipes import HIGH_MEM_UNSUPPORTED_GPUS

    changing_runtime = any(k in updates for k in ("gpu_tier", "high_mem", "account_id"))
    if changing_runtime and node.source == "colab" and (
        node.status in ("online", "provisioning", "installing", "downloading", "starting", "deploying")
        or bool(node.colab_endpoint)
    ):
        raise HTTPException(
            status_code=409,
            detail="节点当前正在运行或已绑定活跃云端实例，请先「停机释放」后再切换 GPU 规格或账号",
        )

    eff_gpu = str(updates.get("gpu_tier") or node.gpu_tier or "G4").strip().upper()
    if "gpu_tier" in updates:
        if eff_gpu not in _VALID_NODE_GPU_TIERS:
            raise HTTPException(status_code=400, detail=f"不支持的 GPU 规格: {eff_gpu}")
        updates["gpu_tier"] = eff_gpu
        # Clear stale hardware telemetry from previous GPU tier when switching
        if eff_gpu != str(node.gpu_tier or "").strip().upper():
            updates.setdefault("gpu_name", None)
            updates.setdefault("vram_total_gb", 0.0)
            updates.setdefault("vram_used_gb", 0.0)
            compat_limits = (node.extra_config or {}).get("compatible_gpu_limits")
            if isinstance(compat_limits, dict) and isinstance(compat_limits.get(eff_gpu), dict):
                merged_extra = dict(node.extra_config or {})
                if isinstance(updates.get("extra_config"), dict):
                    merged_extra.update(updates["extra_config"])
                adapted = dict(compat_limits[eff_gpu])
                merged_extra["vram_limits"] = adapted
                if adapted.get("offload_mode"):
                    merged_extra["offload_mode"] = adapted["offload_mode"]
                updates["extra_config"] = merged_extra

    if "high_mem" in updates or "gpu_tier" in updates:
        want_hm = bool(updates["high_mem"]) if "high_mem" in updates else bool(node.high_mem)
        updates["high_mem"] = bool(want_hm and eff_gpu not in HIGH_MEM_UNSUPPORTED_GPUS)

    if "account_id" in updates and updates["account_id"] is not None:
        acc_id = str(updates["account_id"]).strip() or None
        if acc_id and not get_db().get_account(acc_id):
            raise HTTPException(status_code=404, detail=f"Account '{acc_id}' not found")
        updates["account_id"] = acc_id

    if "fallback_gpus" in updates or "queue_wait_minutes" in updates:
        merged_extra = dict(node.extra_config or {})
        if isinstance(updates.get("extra_config"), dict):
            merged_extra.update(updates["extra_config"])

        if "fallback_gpus" in updates:
            raw_fb = updates.pop("fallback_gpus")
            clean_fb: List[str] = []
            if isinstance(raw_fb, list):
                for item in raw_fb:
                    cand = str(item or "").strip().upper()
                    if cand in _VALID_NODE_GPU_TIERS and cand != eff_gpu and cand not in clean_fb:
                        clean_fb.append(cand)
            if clean_fb:
                merged_extra["fallback_gpus"] = clean_fb
            else:
                merged_extra.pop("fallback_gpus", None)

        if "queue_wait_minutes" in updates:
            raw_qw = updates.pop("queue_wait_minutes")
            qw_val = max(0, min(120, int(raw_qw or 0)))
            if qw_val > 0:
                merged_extra["queue_wait_minutes"] = qw_val
            else:
                merged_extra.pop("queue_wait_minutes", None)

        updates["extra_config"] = merged_extra

    return updates


@admin_router.patch("/nodes/{node_id}")
async def update_node(node_id: str, payload: NodeUpdate):
    existing = get_db().get_node(node_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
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
    updates = _apply_node_gpu_and_fallback_updates(existing, updates)
    updated = get_db().update_node(node_id, **updates)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    return _serialize_node(updated)


@admin_router.post("/nodes/{node_id}/deploy")
async def deploy_node(
    node_id: str,
    payload: Optional[NodeDeployRequest] = Body(default=None),
):
    from colab2api.colab_manager import get_colab_manager

    node = get_db().get_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    if node.source != "colab":
        raise HTTPException(status_code=400, detail="外部手动渠道不支持 Colab 一键部署，请使用健康检查")
    if payload is not None:
        overrides = payload.model_dump(exclude_unset=True)
        if overrides:
            overrides = _apply_node_gpu_and_fallback_updates(node, overrides)
            node = get_db().update_node(node_id, **overrides) or node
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


@admin_router.post("/nodes/{node_id}/smoke-test")
async def smoke_test_node(node_id: str):
    """Run a fast modality-aware real inference self-test and report latency, VRAM delta & OOM telemetry."""
    from colab2api.comfy_client import (
        call_qwen_generate,
        fetch_node_health,
        make_httpx_client,
        resolve_node_http_proxy,
    )
    from colab2api.routes_openai import _resolve_upstream_openai_model

    db = get_db()
    node = db.get_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    if not node.public_url:
        raise HTTPException(
            status_code=400,
            detail="节点尚未上线或缺少公网隧道地址 (public_url)，无法执行推理冒烟自检",
        )

    extra = dict(node.extra_config or {})
    auth_token = extra.get("auth_token")
    proxy = resolve_node_http_proxy(node, db)
    btype = (node.backend_type or "comfyui").strip().lower()
    modality = str(extra.get("hub_modality") or "").strip().lower()
    if modality not in ("text", "image", "video"):
        if btype == "openai_http":
            modality = "text"
        elif btype == "qwen_http":
            modality = "image"
        else:
            modality = "video"

    target_model = str(
        extra.get("served_model_name")
        or (node.models[0] if node.models else "")
        or node.recipe_id
        or "default"
    ).strip()

    health_before = await fetch_node_health(
        node.public_url,
        backend_type=node.backend_type,
        recipe_id=node.recipe_id,
        auth_token=auth_token,
        proxy_override=proxy,
        extra_config=extra,
        timeout=15.0,
    )
    vram_before_gb = round(
        float(health_before.get("vram_used_gb") or node.vram_used_gb or 0.0),
        3,
    )

    ok = False
    detail = ""
    sample_output: Any = None
    t0 = time.perf_counter()

    try:
        if btype == "openai_http":
            upstream_model = _resolve_upstream_openai_model(get_router(), target_model, node)
            url = node.public_url.rstrip("/")
            async with make_httpx_client(
                url,
                timeout=90.0,
                auth_token=auth_token,
                proxy_override=proxy,
                extra_config=extra,
            ) as client:
                resp = await client.post(
                    f"{url}/v1/chat/completions",
                    json={
                        "model": upstream_model,
                        "messages": [{"role": "user", "content": "Reply OK"}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
            if resp.status_code != 200:
                raise RuntimeError(f"Upstream /v1/chat/completions HTTP {resp.status_code}: {resp.text[:240]}")
            data = resp.json()
            choices = data.get("choices") or []
            reply_text = ""
            finish_reason = None
            if choices and isinstance(choices[0], dict):
                msg_obj = choices[0].get("message") or {}
                reply_text = str(
                    msg_obj.get("content")
                    or msg_obj.get("reasoning_content")
                    or choices[0].get("text")
                    or ""
                ).strip()
                finish_reason = choices[0].get("finish_reason")
            sample_output = {
                "text": reply_text[:240],
                "finish_reason": finish_reason,
                "usage": data.get("usage"),
            }
            detail = f"LLM 推理自检通过 · 回复: {(reply_text[:80] or 'OK')}"
            ok = True
        elif btype == "qwen_http":
            ml_low = target_model.lower()
            smoke_cfg = 0.0 if any(t in ml_low for t in ("sdxl-turbo", "sd-turbo", "schnell")) else None
            imgs = await call_qwen_generate(
                node.public_url,
                prompt="A minimal white cube on a clean gray studio desk",
                model=target_model,
                width=512,
                height=512,
                steps=4,
                seed=42,
                n=1,
                cfg_scale=smoke_cfg,
                auth_token=auth_token,
                proxy_override=proxy,
                extra_config=extra,
                timeout=180.0,
            )
            if not imgs or len(imgs[0]) < 32:
                raise RuntimeError("Worker returned empty image output during smoke test")
            kb = round(len(imgs[0]) / 1024.0, 1)
            sample_output = {
                "bytes": len(imgs[0]),
                "width": 512,
                "height": 512,
                "steps": 4,
                "format": "png",
                "image_count": len(imgs),
            }
            detail = f"图像推理自检通过 · 512x512 4步 PNG ({kb} KB)"
            ok = True
        else:
            # video_http / comfyui: fast health + system_stats + queue readiness probe
            probe = await fetch_node_health(
                node.public_url,
                backend_type=node.backend_type,
                recipe_id=node.recipe_id,
                auth_token=auth_token,
                proxy_override=proxy,
                extra_config=extra,
                timeout=20.0,
            )
            if not probe.get("online"):
                raise RuntimeError(probe.get("error") or "Worker health/queue probe failed")
            sample_output = {
                "status": "ready",
                "gpu_name": probe.get("gpu_name"),
                "queue_running": int(probe.get("queue_running") or 0),
                "queue_pending": int(probe.get("queue_pending") or 0),
                "comfyui_version": probe.get("comfyui_version"),
            }
            detail = (
                f"视频/工作流节点就绪自检通过 · 队列 "
                f"{sample_output['queue_running']} 运行 / {sample_output['queue_pending']} 排队"
            )
            ok = True
    except Exception as exc:
        ok = False
        detail = f"冒烟自检失败: {exc}"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    health_after: Optional[Dict[str, Any]] = None
    try:
        health_after = await get_router().check_node_health(node_id)
    except Exception:
        health_after = None

    effective_after = health_after if isinstance(health_after, dict) else health_before
    vram_after_gb = round(
        float(effective_after.get("vram_used_gb") or vram_before_gb),
        3,
    )
    vram_delta_gb = round(vram_after_gb - vram_before_gb, 3)

    refreshed = db.get_node(node_id) or node
    serialized = _serialize_node(refreshed)
    return {
        "ok": ok,
        "node_id": node_id,
        "node_name": refreshed.name,
        "backend_type": refreshed.backend_type,
        "modality": modality,
        "model": target_model,
        "latency_ms": latency_ms,
        "vram_before_gb": vram_before_gb,
        "vram_after_gb": vram_after_gb,
        "vram_delta_gb": vram_delta_gb,
        "degraded_mode": bool(
            effective_after.get("degraded_mode")
            if effective_after.get("has_oom_telemetry")
            else serialized.get("degraded_mode", False)
        ),
        "oom_count": int(
            effective_after.get("oom_count")
            if effective_after.get("has_oom_telemetry")
            else serialized.get("oom_count", 0)
        ),
        "offload_mode": effective_after.get("offload_mode") or serialized.get("offload_mode"),
        "active_limits": (
            effective_after.get("active_limits")
            if effective_after.get("has_oom_telemetry") and effective_after.get("active_limits")
            else serialized.get("active_limits") or {}
        ),
        "detail": detail,
        "sample_output": sample_output,
        "node": serialized,
    }


@admin_router.post("/nodes/{node_id}/apply-safe-limits")
async def apply_node_safe_limits(node_id: str):
    """Apply tighter anti-OOM VRAM limits, hot-restart ONLY the remote worker on the same VM, and reset breaker."""
    from colab2api.colab_manager import get_colab_manager

    if not get_db().get_node(node_id):
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    try:
        res = await _maybe_await(get_colab_manager().apply_safe_limits(node_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"应用安全显存上限并热重启失败: {exc}")

    refreshed = res.get("node") if isinstance(res, dict) and hasattr(res.get("node"), "model_dump") else get_db().get_node(node_id)
    return {
        "ok": True,
        "node": _serialize_node(refreshed) if refreshed else None,
        "vram_limits": res.get("vram_limits") if isinstance(res, dict) else {},
        "changes": res.get("changes") if isinstance(res, dict) else [],
        "restarted_remote": bool(res.get("restarted_remote")) if isinstance(res, dict) else False,
        "public_url": refreshed.public_url if refreshed else None,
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
        gw_r = get_router()
        matched_btype = ""
        if model:
            for n in get_db().list_nodes():
                if gw_r.node_supports_model(n, model):
                    matched_btype = (n.backend_type or "").lower()
                    if n.status == "online" and n.public_url:
                        break
        if edit_images or "edit" in ml:
            task_type = "image_edit"
        elif matched_btype == "video_http":
            task_type = "video"
        elif matched_btype == "qwen_http":
            task_type = "image"
        elif any(tok in ml for tok in ("minimax", "h3", "video", "wan2", "cogvideo", "ltx")):
            task_type = "video"
        elif any(tok in ml for tok in ("qwen-image", "qwen_image", "image", "flux", "dall-e", "imagen", "sdxl")):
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
            frames=int(params["frames"]) if params.get("frames") else None,
            fps=int(params["fps"]) if params.get("fps") else 16,
            steps=int(params["steps"]) if params.get("steps") else None,
            cfg_scale=float(params["cfg_scale"]) if params.get("cfg_scale") is not None else None,
            negative_prompt=str(params.get("negative_prompt") or ""),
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
    if payload.vram_high_watermark_pct is not None:
        wm = float(payload.vram_high_watermark_pct)
        if wm < 50.0 or wm > 99.9:
            raise HTTPException(
                status_code=400,
                detail="vram_high_watermark_pct must be between 50.0 and 99.9",
            )
        payload = payload.model_copy(update={"vram_high_watermark_pct": round(wm, 1)})
    if payload.hf_endpoint is not None:
        ep = str(payload.hf_endpoint or "").strip().rstrip("/")
        if ep:
            if any(ch.isspace() for ch in ep):
                raise HTTPException(status_code=400, detail="hf_endpoint 不能包含空白字符")
            if not ep.startswith(("http://", "https://")):
                ep = "https://" + ep
        payload = payload.model_copy(update={"hf_endpoint": ep})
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
