"""Sanitized Configuration Backup & Restore with Dry-Run Diff Preview."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from colab2api.db import Database, get_db, utc_now_iso
from colab2api.schemas import GatewaySettings

CONFIG_SCHEMA_VERSION = "3.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"2.0", "2.1", "3.0"})
REDACTED_PLACEHOLDER = "***REDACTED***"

_EXTRA_CONFIG_SECRET_KEYS = frozenset(
    {
        "auth_token",
        "cloudflared_token",
        "hf_token",
        "api_key",
        "secret",
        "password",
        "token",
    }
)


def _sanitize_extra_config(
    extra: Optional[Dict[str, Any]],
    *,
    include_secrets: bool,
    strip_transient_worker_token: bool = False,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in (extra or {}).items():
        k_low = str(k).lower()
        if strip_transient_worker_token and k_low in ("auth_token", "_runtime_telemetry"):
            continue
        is_secret = k_low in _EXTRA_CONFIG_SECRET_KEYS or any(
            tok in k_low for tok in ("secret", "password", "token")
        )
        if is_secret and not include_secrets:
            if v:
                out[k] = REDACTED_PLACEHOLDER
        else:
            out[k] = v
    return out


def _merge_extra_config_preserving_redacted(
    existing: Optional[Dict[str, Any]],
    incoming: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    prev = dict(existing or {})
    merged: Dict[str, Any] = {}
    for k, v in (incoming or {}).items():
        if v == REDACTED_PLACEHOLDER:
            if k in prev:
                merged[k] = prev[k]
        else:
            merged[k] = v
    # Preserve existing node worker auth_token if omitted from template
    if "auth_token" in prev and "auth_token" not in merged:
        merged["auth_token"] = prev["auth_token"]
    return merged


def export_config_bundle(
    *,
    include_secrets: bool = False,
    db: Optional[Database] = None,
) -> Dict[str, Any]:
    """Export a sanitized, versioned JSON configuration bundle.

    - Redacts webhook `secret` and sensitive node `extra_config` tokens as `"***REDACTED***"`
      unless `include_secrets=True`.
    - Exports Colab nodes as clean deploy templates (never exporting transient runtime
      `colab_endpoint`, `proxy_url`, `proxy_token_expires_at`, or transient `auth_token`).
    - Exports account metadata ONLY (NEVER OAuth refresh tokens, access tokens, or vault JSON).
    """
    target_db = db or get_db()

    settings_dict = target_db.get_settings().model_dump()

    groups_out: List[Dict[str, Any]] = [
        {
            "id": g.id,
            "name": g.name,
            "description": g.description,
            "routing_strategy": g.routing_strategy,
            "max_concurrency": g.max_concurrency,
            "priority": g.priority,
        }
        for g in target_db.list_groups()
    ]

    mappings_out: List[Dict[str, Any]] = [
        {
            "id": m.id,
            "alias": m.alias,
            "target_model": m.target_model,
            "node_id": m.node_id,
            "match_type": m.match_type,
            "priority": m.priority,
            "enabled": bool(m.enabled),
            "notes": m.notes,
        }
        for m in target_db.list_model_mappings()
    ]

    custom_recipes_out: List[Dict[str, Any]] = [
        {
            "id": r.id,
            "name": r.name,
            "short_description": r.short_description,
            "description": r.description,
            "backend_type": r.backend_type,
            "category": r.category,
            "recommended_gpu": r.recommended_gpu,
            "supported_gpus": list(r.supported_gpus or []),
            "min_vram_gb": r.min_vram_gb,
            "disk_required_gb": r.disk_required_gb,
            "estimated_deploy_minutes": r.estimated_deploy_minutes,
            "estimated_cu_per_hr": r.estimated_cu_per_hr,
            "default_port": r.default_port,
            "models": list(r.models or []),
            "capabilities": list(r.capabilities or []),
            "default_config": dict(r.default_config or {}),
            "setup_script": r.setup_script,
            "download_script": r.download_script,
            "start_script": r.start_script,
            "workflow_json": r.workflow_json,
            "workflow_bindings": dict(r.workflow_bindings or {}),
            "enabled": bool(r.enabled),
        }
        for r in target_db.list_custom_recipes(enabled_only=False)
    ]

    webhooks_out: List[Dict[str, Any]] = []
    for w in target_db.list_webhooks(enabled_only=False):
        sec = w.secret
        if sec and not include_secrets:
            sec = REDACTED_PLACEHOLDER
        webhooks_out.append(
            {
                "id": w.id,
                "name": w.name,
                "provider": w.provider,
                "url": w.url,
                "secret": sec,
                "events": list(w.events or []),
                "enabled": bool(w.enabled),
            }
        )

    nodes_out: List[Dict[str, Any]] = []
    for n in target_db.list_nodes():
        if n.source == "manual":
            nodes_out.append(
                {
                    "id": n.id,
                    "name": n.name,
                    "source": "manual",
                    "recipe_id": n.recipe_id,
                    "backend_type": n.backend_type,
                    "gpu_tier": n.gpu_tier,
                    "public_url": n.public_url,
                    "models": list(n.models or []),
                    "priority": n.priority,
                    "weight": n.weight,
                    "max_concurrency": n.max_concurrency,
                    "group_id": n.group_id,
                    "tags": list(n.tags or []),
                    "auto_idle_minutes": n.auto_idle_minutes,
                    "wake_on_demand": bool(n.wake_on_demand),
                    "extra_config": _sanitize_extra_config(
                        n.extra_config,
                        include_secrets=include_secrets,
                        strip_transient_worker_token=False,
                    ),
                }
            )
        else:
            # Colab node template: omit transient VM endpoint, proxy URL, proxy JWT, and transient worker token
            nodes_out.append(
                {
                    "id": n.id,
                    "name": n.name,
                    "source": "colab",
                    "account_id": n.account_id,
                    "recipe_id": n.recipe_id,
                    "backend_type": n.backend_type,
                    "gpu_tier": n.gpu_tier,
                    "high_mem": bool(n.high_mem),
                    "models": list(n.models or []),
                    "priority": n.priority,
                    "weight": n.weight,
                    "max_concurrency": n.max_concurrency,
                    "group_id": n.group_id,
                    "tags": list(n.tags or []),
                    "tunnel_mode": n.tunnel_mode,
                    "drive_cache_enabled": bool(n.drive_cache_enabled),
                    "wake_on_demand": bool(n.wake_on_demand),
                    "auto_idle_minutes": n.auto_idle_minutes,
                    "extra_config": _sanitize_extra_config(
                        n.extra_config,
                        include_secrets=include_secrets,
                        strip_transient_worker_token=True,
                    ),
                }
            )

    accounts_out: List[Dict[str, Any]] = [
        {
            "id": a.id,
            "name": a.name,
            "email": a.email,
            "auth_provider": a.auth_provider,
            "proxy_url": a.proxy_url,
            "cu_alert_threshold": a.cu_alert_threshold,
            "group_id": a.group_id,
            "weight": a.weight,
            "is_default": bool(a.is_default),
            "notes": a.notes,
        }
        for a in target_db.list_accounts()
    ]

    hub_bookmarks_out: List[Dict[str, Any]] = [
        {
            "id": b.id,
            "source": b.source,
            "repo_id": b.repo_id,
            "name": b.name,
            "modality": b.modality,
            "runtime_id": b.runtime_id,
            "variant_id": b.variant_id,
            "preferred_gpu": b.preferred_gpu,
            "precision": b.precision,
            "offload_mode": b.offload_mode,
            "base_model_repo": b.base_model_repo,
            "lora_scale": b.lora_scale,
            "config": Database._sanitize_hub_bookmark_config(b.config),
            "is_starred": bool(b.is_starred),
            "deploy_count": int(b.deploy_count or 0),
            "last_deployed_at": b.last_deployed_at,
        }
        for b in target_db.list_hub_bookmarks(limit=500)
    ]

    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "exported_at": utc_now_iso(),
        "include_secrets": bool(include_secrets),
        "settings": settings_dict,
        "groups": groups_out,
        "model_mappings": mappings_out,
        "custom_recipes": custom_recipes_out,
        "webhooks": webhooks_out,
        "nodes": nodes_out,
        "accounts": accounts_out,
        "hub_bookmarks": hub_bookmarks_out,
    }


def _diff_fields(current: Dict[str, Any], incoming: Dict[str, Any], keys: Tuple[str, ...]) -> List[str]:
    changed: List[str] = []
    for k in keys:
        if k not in incoming:
            continue
        if current.get(k) != incoming.get(k):
            changed.append(k)
    return changed


def import_config_bundle(
    bundle: Dict[str, Any],
    *,
    dry_run: bool = True,
    mode: str = "merge",
    db: Optional[Database] = None,
) -> Dict[str, Any]:
    """Validate, diff-preview, and optionally atomically apply a configuration bundle."""
    if not isinstance(bundle, dict):
        raise ValueError("Configuration bundle must be a JSON object")

    schema_ver = str(bundle.get("schema_version") or "").strip()
    if not schema_ver:
        raise ValueError("Missing required 'schema_version' in configuration bundle")
    if schema_ver not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported schema_version '{schema_ver}'. Supported: {', '.join(sorted(SUPPORTED_SCHEMA_VERSIONS))}"
        )

    eff_mode = (mode or "merge").strip().lower()
    if eff_mode not in ("merge", "replace"):
        raise ValueError("mode must be 'merge' or 'replace'")

    target_db = db or get_db()

    added: List[Dict[str, Any]] = []
    updated: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    unchanged: List[Dict[str, Any]] = []
    warnings: List[str] = []

    section_counts: Dict[str, Dict[str, int]] = {
        sec: {"added": 0, "updated": 0, "removed": 0, "unchanged": 0}
        for sec in (
            "settings",
            "groups",
            "model_mappings",
            "custom_recipes",
            "webhooks",
            "nodes",
            "accounts",
            "hub_bookmarks",
        )
    }

    def _rec_add(sec: str, item_id: str, name: str) -> None:
        added.append({"section": sec, "id": item_id, "name": name})
        section_counts[sec]["added"] += 1

    def _rec_upd(sec: str, item_id: str, name: str, changes: List[str]) -> None:
        updated.append({"section": sec, "id": item_id, "name": name, "changes": changes})
        section_counts[sec]["updated"] += 1

    def _rec_rem(sec: str, item_id: str, name: str) -> None:
        removed.append({"section": sec, "id": item_id, "name": name})
        section_counts[sec]["removed"] += 1

    def _rec_same(sec: str, item_id: str, name: str) -> None:
        unchanged.append({"section": sec, "id": item_id, "name": name})
        section_counts[sec]["unchanged"] += 1

    # ---- 1. Settings diff ----
    valid_setting_keys = set(GatewaySettings.model_fields.keys())
    cur_settings = target_db.get_settings().model_dump()
    settings_updates: Dict[str, Any] = {}
    if isinstance(bundle.get("settings"), dict):
        for k, v in bundle["settings"].items():
            if k not in valid_setting_keys:
                warnings.append(f"Ignored unknown setting key '{k}'")
                continue
            if k == "proxy_url" and isinstance(v, str):
                v = v.strip() or None
            elif k == "hf_endpoint":
                ep = str(v or "").strip().rstrip("/")
                if ep and not ep.startswith(("http://", "https://")):
                    ep = "https://" + ep
                v = ep
            elif k == "vram_high_watermark_pct" and v is not None:
                try:
                    v = round(max(50.0, min(99.9, float(v))), 1)
                except (TypeError, ValueError):
                    warnings.append(f"Ignored invalid vram_high_watermark_pct '{v}'")
                    continue
            if cur_settings.get(k) != v:
                settings_updates[k] = v
                _rec_upd("settings", k, k, [k])
            else:
                _rec_same("settings", k, k)

    # ---- 2. Groups diff ----
    cur_groups = {g.id: g for g in target_db.list_groups()}
    cur_groups_by_name = {g.name: g for g in cur_groups.values()}
    inc_groups: List[Dict[str, Any]] = []
    seen_group_ids: set[str] = set()
    if isinstance(bundle.get("groups"), list):
        for item in bundle["groups"]:
            if not isinstance(item, dict) or not item.get("name"):
                warnings.append("Skipped invalid group entry missing 'name'")
                continue
            gid = str(item.get("id") or "").strip()
            gname = str(item["name"]).strip()
            existing = cur_groups.get(gid) if gid else cur_groups_by_name.get(gname)
            norm = {
                "id": existing.id if existing else (gid or f"grp-{gname.lower().replace(' ', '-')[:16]}"),
                "name": gname,
                "description": str(item.get("description") or ""),
                "routing_strategy": str(item.get("routing_strategy") or "least-busy").strip().lower(),
                "max_concurrency": max(0, int(item.get("max_concurrency") or 0)),
                "priority": int(item.get("priority", 10)),
            }
            seen_group_ids.add(norm["id"])
            inc_groups.append(norm)
            if existing is None:
                _rec_add("groups", norm["id"], gname)
            else:
                ch = _diff_fields(
                    existing.model_dump(),
                    norm,
                    ("name", "description", "routing_strategy", "max_concurrency", "priority"),
                )
                if ch:
                    _rec_upd("groups", norm["id"], gname, ch)
                else:
                    _rec_same("groups", norm["id"], gname)
        if eff_mode == "replace":
            for gid, g in cur_groups.items():
                if gid != "default" and gid not in seen_group_ids:
                    _rec_rem("groups", gid, g.name)

    # ---- 3. Model Mappings diff ----
    cur_mappings = {m.id: m for m in target_db.list_model_mappings()}
    inc_mappings: List[Dict[str, Any]] = []
    seen_mapping_ids: set[str] = set()
    if isinstance(bundle.get("model_mappings"), list):
        for item in bundle["model_mappings"]:
            if not isinstance(item, dict) or not item.get("alias") or not item.get("target_model"):
                warnings.append("Skipped invalid model_mapping entry missing 'alias' or 'target_model'")
                continue
            mid = str(item.get("id") or "").strip()
            existing = cur_mappings.get(mid) if mid else None
            if existing is None:
                for ex in cur_mappings.values():
                    if ex.alias.lower() == str(item["alias"]).strip().lower() and ex.node_id == item.get("node_id"):
                        existing = ex
                        break
            eff_id = existing.id if existing else (mid or f"map-{str(item['alias']).strip().lower()[:24]}")
            norm = {
                "id": eff_id,
                "alias": str(item["alias"]).strip(),
                "target_model": str(item["target_model"]).strip(),
                "node_id": item.get("node_id") or None,
                "match_type": str(item.get("match_type") or "exact").strip().lower(),
                "priority": int(item.get("priority", 10)),
                "enabled": bool(item.get("enabled", True)),
                "notes": str(item.get("notes") or ""),
            }
            seen_mapping_ids.add(eff_id)
            inc_mappings.append(norm)
            if existing is None:
                _rec_add("model_mappings", eff_id, f"{norm['alias']} -> {norm['target_model']}")
            else:
                ch = _diff_fields(
                    existing.model_dump(),
                    norm,
                    ("alias", "target_model", "node_id", "match_type", "priority", "enabled", "notes"),
                )
                if ch:
                    _rec_upd("model_mappings", eff_id, f"{norm['alias']} -> {norm['target_model']}", ch)
                else:
                    _rec_same("model_mappings", eff_id, f"{norm['alias']} -> {norm['target_model']}")
        if eff_mode == "replace":
            for mid, m in cur_mappings.items():
                if mid not in seen_mapping_ids:
                    _rec_rem("model_mappings", mid, f"{m.alias} -> {m.target_model}")

    # ---- 4. Custom Recipes diff ----
    cur_recipes = {r.id: r for r in target_db.list_custom_recipes(enabled_only=False)}
    inc_recipes: List[Dict[str, Any]] = []
    seen_recipe_ids: set[str] = set()
    if isinstance(bundle.get("custom_recipes"), list):
        for item in bundle["custom_recipes"]:
            if not isinstance(item, dict) or not item.get("id") or not item.get("name"):
                warnings.append("Skipped invalid custom_recipe entry missing 'id' or 'name'")
                continue
            rid = str(item["id"]).strip()
            existing = cur_recipes.get(rid)
            wf = item.get("workflow_json")
            wf_str = json.dumps(wf, ensure_ascii=False) if isinstance(wf, dict) else wf
            norm = {
                "id": rid,
                "name": str(item["name"]).strip(),
                "short_description": str(item.get("short_description") or ""),
                "description": str(item.get("description") or ""),
                "backend_type": str(item.get("backend_type") or "comfyui").strip().lower(),
                "category": str(item.get("category") or "general").strip().lower(),
                "recommended_gpu": str(item.get("recommended_gpu") or "L4").strip().upper(),
                "supported_gpus": list(item.get("supported_gpus") or []),
                "min_vram_gb": int(item.get("min_vram_gb", 16)),
                "disk_required_gb": int(item.get("disk_required_gb", 20)),
                "estimated_deploy_minutes": int(item.get("estimated_deploy_minutes", 5)),
                "estimated_cu_per_hr": float(item.get("estimated_cu_per_hr", 4.8)),
                "default_port": int(item.get("default_port", 8188)),
                "models": list(item.get("models") or [rid]),
                "capabilities": list(item.get("capabilities") or []),
                "default_config": dict(item.get("default_config") or {}),
                "setup_script": item.get("setup_script"),
                "download_script": item.get("download_script"),
                "start_script": item.get("start_script"),
                "workflow_json": wf_str,
                "workflow_bindings": dict(item.get("workflow_bindings") or {}),
                "enabled": bool(item.get("enabled", True)),
            }
            seen_recipe_ids.add(rid)
            inc_recipes.append(norm)
            if existing is None:
                _rec_add("custom_recipes", rid, norm["name"])
            else:
                ch = _diff_fields(
                    existing.model_dump(),
                    norm,
                    (
                        "name",
                        "short_description",
                        "description",
                        "backend_type",
                        "category",
                        "recommended_gpu",
                        "supported_gpus",
                        "default_port",
                        "models",
                        "capabilities",
                        "default_config",
                        "setup_script",
                        "download_script",
                        "start_script",
                        "workflow_json",
                        "workflow_bindings",
                        "enabled",
                    ),
                )
                if ch:
                    _rec_upd("custom_recipes", rid, norm["name"], ch)
                else:
                    _rec_same("custom_recipes", rid, norm["name"])
        if eff_mode == "replace":
            for rid, r in cur_recipes.items():
                if rid not in seen_recipe_ids:
                    _rec_rem("custom_recipes", rid, r.name)

    # ---- 5. Webhooks diff ----
    cur_webhooks = {w.id: w for w in target_db.list_webhooks(enabled_only=False)}
    inc_webhooks: List[Dict[str, Any]] = []
    seen_webhook_ids: set[str] = set()
    if isinstance(bundle.get("webhooks"), list):
        for item in bundle["webhooks"]:
            if not isinstance(item, dict) or not item.get("name") or not item.get("url"):
                warnings.append("Skipped invalid webhook entry missing 'name' or 'url'")
                continue
            wid = str(item.get("id") or "").strip()
            existing = cur_webhooks.get(wid) if wid else None
            eff_id = existing.id if existing else (wid or f"wh-{len(inc_webhooks) + 1}")
            raw_secret = item.get("secret")
            if raw_secret == REDACTED_PLACEHOLDER:
                if existing is not None:
                    eff_secret = existing.secret
                    warnings.append(f"Webhook '{item['name']}' secret is redacted; preserving existing secret.")
                else:
                    eff_secret = None
                    warnings.append(f"Webhook '{item['name']}' secret was redacted; imported with empty secret.")
            else:
                eff_secret = raw_secret
            norm = {
                "id": eff_id,
                "name": str(item["name"]).strip(),
                "provider": str(item.get("provider") or "generic").strip().lower(),
                "url": str(item["url"]).strip(),
                "secret": eff_secret,
                "events": [str(e).strip() for e in (item.get("events") or []) if str(e).strip()],
                "enabled": bool(item.get("enabled", True)),
            }
            seen_webhook_ids.add(eff_id)
            inc_webhooks.append(norm)
            if existing is None:
                _rec_add("webhooks", eff_id, norm["name"])
            else:
                ch = _diff_fields(
                    existing.model_dump(),
                    norm,
                    ("name", "provider", "url", "secret", "events", "enabled"),
                )
                if ch:
                    _rec_upd("webhooks", eff_id, norm["name"], ch)
                else:
                    _rec_same("webhooks", eff_id, norm["name"])
        if eff_mode == "replace":
            for wid, w in cur_webhooks.items():
                if wid not in seen_webhook_ids:
                    _rec_rem("webhooks", wid, w.name)

    # ---- 6. Nodes diff ----
    cur_nodes = {n.id: n for n in target_db.list_nodes()}
    inc_nodes: List[Dict[str, Any]] = []
    seen_node_ids: set[str] = set()
    if isinstance(bundle.get("nodes"), list):
        for item in bundle["nodes"]:
            if not isinstance(item, dict) or not item.get("name"):
                warnings.append("Skipped invalid node entry missing 'name'")
                continue
            nid = str(item.get("id") or "").strip()
            existing = cur_nodes.get(nid) if nid else None
            eff_id = existing.id if existing else (nid or f"node-imp-{len(inc_nodes) + 1}")
            src = str(item.get("source") or "colab").strip().lower()
            if src not in ("colab", "manual"):
                src = "manual"
            raw_extra = item.get("extra_config") if isinstance(item.get("extra_config"), dict) else {}
            if any(v == REDACTED_PLACEHOLDER for v in raw_extra.values()):
                warnings.append(f"Node '{item['name']}' contains redacted extra_config secrets; preserved/omitted safely.")
            eff_extra = _merge_extra_config_preserving_redacted(
                existing.extra_config if existing else None,
                raw_extra,
            )
            pub_url = item.get("public_url") if src == "manual" else (existing.public_url if existing else None)
            if isinstance(pub_url, str):
                pub_url = pub_url.strip().rstrip("/") or None
            norm = {
                "id": eff_id,
                "name": str(item["name"]).strip(),
                "source": src,
                "account_id": item.get("account_id") if src == "colab" else None,
                "recipe_id": str(item.get("recipe_id") or "minimax-h3"),
                "backend_type": str(item.get("backend_type") or "comfyui"),
                "gpu_tier": str(item.get("gpu_tier") or "L4").strip().upper(),
                "high_mem": bool(item.get("high_mem", False)) if src == "colab" else False,
                "public_url": pub_url,
                "models": list(item.get("models") or []),
                "priority": int(item.get("priority", 10)),
                "weight": int(item.get("weight", 100)),
                "max_concurrency": max(1, int(item.get("max_concurrency", 1))),
                "group_id": str(item.get("group_id") or "default"),
                "tags": list(item.get("tags") or []),
                "tunnel_mode": str(item.get("tunnel_mode") or "cloudflared_quick"),
                "drive_cache_enabled": bool(item.get("drive_cache_enabled", False)),
                "wake_on_demand": bool(item.get("wake_on_demand", False)),
                "auto_idle_minutes": int(item.get("auto_idle_minutes", 30 if src == "colab" else 0)),
                "extra_config": eff_extra,
            }
            seen_node_ids.add(eff_id)
            inc_nodes.append(norm)
            if existing is None:
                _rec_add("nodes", eff_id, norm["name"])
            else:
                ch = _diff_fields(
                    existing.model_dump(),
                    norm,
                    (
                        "name",
                        "recipe_id",
                        "backend_type",
                        "gpu_tier",
                        "high_mem",
                        "public_url",
                        "models",
                        "priority",
                        "weight",
                        "max_concurrency",
                        "group_id",
                        "tags",
                        "tunnel_mode",
                        "drive_cache_enabled",
                        "wake_on_demand",
                        "auto_idle_minutes",
                        "extra_config",
                    ),
                )
                if ch:
                    _rec_upd("nodes", eff_id, norm["name"], ch)
                else:
                    _rec_same("nodes", eff_id, norm["name"])
        if eff_mode == "replace":
            for nid, n in cur_nodes.items():
                if nid not in seen_node_ids:
                    _rec_rem("nodes", nid, n.name)

    # ---- 7. Accounts metadata diff (NEVER imports/overwrites OAuth refresh tokens) ----
    cur_accounts = {a.id: a for a in target_db.list_accounts()}
    inc_accounts: List[Dict[str, Any]] = []
    if isinstance(bundle.get("accounts"), list):
        for item in bundle["accounts"]:
            if not isinstance(item, dict) or not item.get("name"):
                warnings.append("Skipped invalid account metadata entry missing 'name'")
                continue
            aid = str(item.get("id") or "").strip()
            existing = cur_accounts.get(aid) if aid else None
            eff_id = existing.id if existing else (aid or f"acc-imp-{len(inc_accounts) + 1}")
            norm = {
                "id": eff_id,
                "name": str(item["name"]).strip(),
                "email": str(item.get("email") or "").strip(),
                "auth_provider": str(item.get("auth_provider") or "oauth2").strip().lower(),
                "proxy_url": (str(item["proxy_url"]).strip() or None) if item.get("proxy_url") else None,
                "cu_alert_threshold": float(item.get("cu_alert_threshold", 20.0)),
                "group_id": str(item.get("group_id") or "default"),
                "weight": int(item.get("weight", 100)),
                "is_default": bool(item.get("is_default", False)),
                "notes": str(item.get("notes") or ""),
            }
            inc_accounts.append(norm)
            if existing is None:
                _rec_add("accounts", eff_id, norm["name"])
                warnings.append(
                    f"Account '{norm['name']}' imported as metadata only (status=unconfigured); re-authorize via OAuth or JSON import."
                )
            else:
                ch = _diff_fields(
                    existing.model_dump(),
                    norm,
                    ("name", "email", "auth_provider", "proxy_url", "cu_alert_threshold", "group_id", "weight", "is_default", "notes"),
                )
                if ch:
                    _rec_upd("accounts", eff_id, norm["name"], ch)
                else:
                    _rec_same("accounts", eff_id, norm["name"])

    # ---- 8. Model Hub Bookmarks diff (independent table; secret-stripped) ----
    cur_bookmarks_list = target_db.list_hub_bookmarks(limit=500)
    cur_bookmarks = {b.id: b for b in cur_bookmarks_list}
    cur_bookmarks_by_repo = {(b.source.lower(), b.repo_id): b for b in cur_bookmarks_list}
    inc_bookmarks: List[Dict[str, Any]] = []
    seen_bookmark_ids: set[str] = set()
    if isinstance(bundle.get("hub_bookmarks"), list):
        for item in bundle["hub_bookmarks"]:
            if not isinstance(item, dict) or not str(item.get("repo_id") or "").strip():
                warnings.append("Skipped invalid hub_bookmark entry missing 'repo_id'")
                continue
            b_src = str(item.get("source") or "huggingface").strip().lower() or "huggingface"
            b_repo = str(item["repo_id"]).strip()
            bid = str(item.get("id") or "").strip()
            existing = cur_bookmarks.get(bid) if bid else None
            if existing is None:
                existing = cur_bookmarks_by_repo.get((b_src, b_repo))
            eff_id = existing.id if existing else (bid or f"hb-imp-{len(inc_bookmarks) + 1}")
            try:
                eff_scale = round(max(0.05, min(2.0, float(item.get("lora_scale", 0.85)))), 2)
            except (TypeError, ValueError):
                eff_scale = 0.85
            clean_cfg = Database._sanitize_hub_bookmark_config(item.get("config"))
            norm = {
                "id": eff_id,
                "source": b_src,
                "repo_id": b_repo,
                "name": str(item.get("name") or "").strip() or b_repo.split("/")[-1],
                "modality": str(item.get("modality") or "text").strip().lower() or "text",
                "runtime_id": (str(item["runtime_id"]).strip() or None) if item.get("runtime_id") else None,
                "variant_id": (str(item["variant_id"]).strip() or None) if item.get("variant_id") else None,
                "preferred_gpu": (str(item["preferred_gpu"]).strip().upper() or None) if item.get("preferred_gpu") else None,
                "precision": str(item.get("precision") or "auto").strip() or "auto",
                "offload_mode": str(item.get("offload_mode") or "auto").strip() or "auto",
                "base_model_repo": (str(item["base_model_repo"]).strip() or None) if item.get("base_model_repo") else None,
                "lora_scale": eff_scale,
                "config": clean_cfg,
                "is_starred": bool(item.get("is_starred", False)),
                "deploy_count": max(0, int(item.get("deploy_count") or 0)),
                "last_deployed_at": item.get("last_deployed_at") or None,
            }
            seen_bookmark_ids.add(eff_id)
            inc_bookmarks.append(norm)
            if existing is None:
                _rec_add("hub_bookmarks", eff_id, norm["name"])
            else:
                ch = _diff_fields(
                    existing.model_dump(),
                    norm,
                    (
                        "name",
                        "modality",
                        "runtime_id",
                        "variant_id",
                        "preferred_gpu",
                        "precision",
                        "offload_mode",
                        "base_model_repo",
                        "lora_scale",
                        "config",
                        "is_starred",
                        "deploy_count",
                        "last_deployed_at",
                    ),
                )
                if ch:
                    _rec_upd("hub_bookmarks", eff_id, norm["name"], ch)
                else:
                    _rec_same("hub_bookmarks", eff_id, norm["name"])
        if eff_mode == "replace":
            for bid, b in cur_bookmarks.items():
                if bid not in seen_bookmark_ids:
                    _rec_rem("hub_bookmarks", bid, b.name or b.repo_id)

    # ---- Atomic application when dry_run=False ----
    applied = False
    if not dry_run:
        now = utc_now_iso()
        with target_db._lock:
            with target_db._connect() as conn:
                # 1. Settings
                for k, v in settings_updates.items():
                    conn.execute(
                        """
                        INSERT INTO settings (key, value_json, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                        """,
                        (k, json.dumps(v), now),
                    )

                # 2. Groups
                if isinstance(bundle.get("groups"), list):
                    for g in inc_groups:
                        if g["id"] in cur_groups:
                            conn.execute(
                                """
                                UPDATE groups
                                SET name = ?, description = ?, routing_strategy = ?,
                                    max_concurrency = ?, priority = ?, updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    g["name"],
                                    g["description"],
                                    g["routing_strategy"],
                                    g["max_concurrency"],
                                    g["priority"],
                                    now,
                                    g["id"],
                                ),
                            )
                        else:
                            conn.execute(
                                """
                                INSERT INTO groups (
                                    id, name, description, routing_strategy, max_concurrency, priority, created_at, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    g["id"],
                                    g["name"],
                                    g["description"],
                                    g["routing_strategy"],
                                    g["max_concurrency"],
                                    g["priority"],
                                    now,
                                    now,
                                ),
                            )
                    if eff_mode == "replace":
                        for gid in cur_groups:
                            if gid != "default" and gid not in seen_group_ids:
                                conn.execute("UPDATE nodes SET group_id = 'default', updated_at = ? WHERE group_id = ?", (now, gid))
                                conn.execute("UPDATE accounts SET group_id = 'default', updated_at = ? WHERE group_id = ?", (now, gid))
                                conn.execute("UPDATE api_keys SET group_id = 'default', updated_at = ? WHERE group_id = ?", (now, gid))
                                conn.execute("DELETE FROM groups WHERE id = ?", (gid,))

                # 3. Model mappings
                if isinstance(bundle.get("model_mappings"), list):
                    for m in inc_mappings:
                        if m["id"] in cur_mappings:
                            conn.execute(
                                """
                                UPDATE model_mappings
                                SET alias = ?, target_model = ?, node_id = ?, match_type = ?,
                                    priority = ?, enabled = ?, notes = ?, updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    m["alias"],
                                    m["target_model"],
                                    m["node_id"],
                                    m["match_type"],
                                    m["priority"],
                                    1 if m["enabled"] else 0,
                                    m["notes"],
                                    now,
                                    m["id"],
                                ),
                            )
                        else:
                            conn.execute(
                                """
                                INSERT INTO model_mappings (
                                    id, alias, target_model, node_id, match_type, priority, enabled, notes, created_at, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    m["id"],
                                    m["alias"],
                                    m["target_model"],
                                    m["node_id"],
                                    m["match_type"],
                                    m["priority"],
                                    1 if m["enabled"] else 0,
                                    m["notes"],
                                    now,
                                    now,
                                ),
                            )
                    if eff_mode == "replace":
                        for mid in cur_mappings:
                            if mid not in seen_mapping_ids:
                                conn.execute("DELETE FROM model_mappings WHERE id = ?", (mid,))

                # 4. Custom recipes
                if isinstance(bundle.get("custom_recipes"), list):
                    for r in inc_recipes:
                        if r["id"] in cur_recipes:
                            conn.execute(
                                """
                                UPDATE custom_recipes
                                SET name = ?, short_description = ?, description = ?, backend_type = ?,
                                    category = ?, recommended_gpu = ?, supported_gpus_json = ?,
                                    min_vram_gb = ?, disk_required_gb = ?, estimated_deploy_minutes = ?,
                                    estimated_cu_per_hr = ?, default_port = ?, models_json = ?,
                                    capabilities_json = ?, default_config_json = ?,
                                    setup_script = ?, download_script = ?, start_script = ?,
                                    workflow_json = ?, workflow_bindings_json = ?, enabled = ?, updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    r["name"],
                                    r["short_description"],
                                    r["description"],
                                    r["backend_type"],
                                    r["category"],
                                    r["recommended_gpu"],
                                    json.dumps(r["supported_gpus"], ensure_ascii=False),
                                    r["min_vram_gb"],
                                    r["disk_required_gb"],
                                    r["estimated_deploy_minutes"],
                                    r["estimated_cu_per_hr"],
                                    r["default_port"],
                                    json.dumps(r["models"], ensure_ascii=False),
                                    json.dumps(r["capabilities"], ensure_ascii=False),
                                    json.dumps(r["default_config"], ensure_ascii=False),
                                    r["setup_script"],
                                    r["download_script"],
                                    r["start_script"],
                                    r["workflow_json"],
                                    json.dumps(r["workflow_bindings"], ensure_ascii=False),
                                    1 if r["enabled"] else 0,
                                    now,
                                    r["id"],
                                ),
                            )
                        else:
                            conn.execute(
                                """
                                INSERT INTO custom_recipes (
                                    id, name, short_description, description, backend_type, category,
                                    recommended_gpu, supported_gpus_json, min_vram_gb, disk_required_gb,
                                    estimated_deploy_minutes, estimated_cu_per_hr, default_port,
                                    models_json, capabilities_json, default_config_json,
                                    setup_script, download_script, start_script,
                                    workflow_json, workflow_bindings_json, enabled, created_at, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    r["id"],
                                    r["name"],
                                    r["short_description"],
                                    r["description"],
                                    r["backend_type"],
                                    r["category"],
                                    r["recommended_gpu"],
                                    json.dumps(r["supported_gpus"], ensure_ascii=False),
                                    r["min_vram_gb"],
                                    r["disk_required_gb"],
                                    r["estimated_deploy_minutes"],
                                    r["estimated_cu_per_hr"],
                                    r["default_port"],
                                    json.dumps(r["models"], ensure_ascii=False),
                                    json.dumps(r["capabilities"], ensure_ascii=False),
                                    json.dumps(r["default_config"], ensure_ascii=False),
                                    r["setup_script"],
                                    r["download_script"],
                                    r["start_script"],
                                    r["workflow_json"],
                                    json.dumps(r["workflow_bindings"], ensure_ascii=False),
                                    1 if r["enabled"] else 0,
                                    now,
                                    now,
                                ),
                            )
                    if eff_mode == "replace":
                        for rid in cur_recipes:
                            if rid not in seen_recipe_ids:
                                conn.execute("DELETE FROM custom_recipes WHERE id = ?", (rid,))

                # 5. Webhooks
                if isinstance(bundle.get("webhooks"), list):
                    for w in inc_webhooks:
                        if w["id"] in cur_webhooks:
                            conn.execute(
                                """
                                UPDATE webhooks
                                SET name = ?, provider = ?, url = ?, secret = ?, events_json = ?,
                                    enabled = ?, updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    w["name"],
                                    w["provider"],
                                    w["url"],
                                    w["secret"],
                                    json.dumps(w["events"], ensure_ascii=False),
                                    1 if w["enabled"] else 0,
                                    now,
                                    w["id"],
                                ),
                            )
                        else:
                            conn.execute(
                                """
                                INSERT INTO webhooks (
                                    id, name, provider, url, secret, events_json, enabled,
                                    last_status, last_error, last_triggered_at, created_at, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)
                                """,
                                (
                                    w["id"],
                                    w["name"],
                                    w["provider"],
                                    w["url"],
                                    w["secret"],
                                    json.dumps(w["events"], ensure_ascii=False),
                                    1 if w["enabled"] else 0,
                                    now,
                                    now,
                                ),
                            )
                    if eff_mode == "replace":
                        for wid in cur_webhooks:
                            if wid not in seen_webhook_ids:
                                conn.execute("DELETE FROM webhooks WHERE id = ?", (wid,))

                # 6. Nodes
                if isinstance(bundle.get("nodes"), list):
                    from colab2api import SESSIONS_DIR

                    for n in inc_nodes:
                        if n["id"] in cur_nodes:
                            conn.execute(
                                """
                                UPDATE nodes
                                SET name = ?, recipe_id = ?, backend_type = ?, gpu_tier = ?,
                                    high_mem = ?, public_url = ?, models_json = ?, priority = ?,
                                    weight = ?, max_concurrency = ?, group_id = ?, tags_json = ?,
                                    tunnel_mode = ?, drive_cache_enabled = ?, wake_on_demand = ?,
                                    auto_idle_minutes = ?, extra_config_json = ?, updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    n["name"],
                                    n["recipe_id"],
                                    n["backend_type"],
                                    n["gpu_tier"],
                                    1 if n["high_mem"] else 0,
                                    n["public_url"],
                                    json.dumps(n["models"], ensure_ascii=False),
                                    n["priority"],
                                    n["weight"],
                                    n["max_concurrency"],
                                    n["group_id"],
                                    json.dumps(n["tags"], ensure_ascii=False),
                                    n["tunnel_mode"],
                                    1 if n["drive_cache_enabled"] else 0,
                                    1 if n["wake_on_demand"] else 0,
                                    n["auto_idle_minutes"],
                                    json.dumps(n["extra_config"], ensure_ascii=False),
                                    now,
                                    n["id"],
                                ),
                            )
                        else:
                            is_manual = n["source"] == "manual"
                            status = "online" if (is_manual and n["public_url"]) else "stopped"
                            stage = "从配置导入的外部渠道" if is_manual else "从配置模板导入（未启动）"
                            conn.execute(
                                """
                                INSERT INTO nodes (
                                    id, name, source, account_id, recipe_id, backend_type, gpu_tier, high_mem,
                                    status, stage, public_url, colab_session_name, colab_config_path, colab_endpoint,
                                    models_json, priority, weight, max_concurrency, group_id, tags_json,
                                    tunnel_mode, proxy_url, proxy_token_expires_at, drive_cache_enabled,
                                    circuit_state, cooldown_until, wake_on_demand, pending_drive_auth_url,
                                    auto_idle_minutes, queue_running, queue_pending,
                                    gpu_name, vram_total_gb, vram_used_gb, ram_total_gb, ram_used_gb,
                                    consecutive_failures, error_message, extra_config_json,
                                    started_at, last_used_at, last_health_at, created_at, updated_at
                                ) VALUES (
                                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL,
                                    ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?,
                                    'closed', NULL, ?, NULL, ?, 0, 0,
                                    NULL, 0.0, 0.0, 0.0, 0.0, 0, NULL, ?,
                                    NULL, NULL, NULL, ?, ?
                                )
                                """,
                                (
                                    n["id"],
                                    n["name"],
                                    n["source"],
                                    n["account_id"],
                                    n["recipe_id"],
                                    n["backend_type"],
                                    n["gpu_tier"],
                                    1 if n["high_mem"] else 0,
                                    status,
                                    stage,
                                    n["public_url"],
                                    None if is_manual else n["id"],
                                    None if is_manual else str(SESSIONS_DIR / f"{n['id']}.json"),
                                    json.dumps(n["models"], ensure_ascii=False),
                                    n["priority"],
                                    n["weight"],
                                    n["max_concurrency"],
                                    n["group_id"],
                                    json.dumps(n["tags"], ensure_ascii=False),
                                    n["tunnel_mode"],
                                    1 if n["drive_cache_enabled"] else 0,
                                    1 if n["wake_on_demand"] else 0,
                                    n["auto_idle_minutes"],
                                    json.dumps(n["extra_config"], ensure_ascii=False),
                                    now,
                                    now,
                                ),
                            )
                    if eff_mode == "replace":
                        for nid in cur_nodes:
                            if nid not in seen_node_ids:
                                conn.execute("DELETE FROM nodes WHERE id = ?", (nid,))

                # 7. Accounts metadata
                if isinstance(bundle.get("accounts"), list):
                    for a in inc_accounts:
                        if a["is_default"]:
                            conn.execute("UPDATE accounts SET is_default = 0")
                        if a["id"] in cur_accounts:
                            conn.execute(
                                """
                                UPDATE accounts
                                SET name = ?, email = ?, auth_provider = ?, proxy_url = ?,
                                    cu_alert_threshold = ?, group_id = ?, weight = ?,
                                    is_default = ?, notes = ?, updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    a["name"],
                                    a["email"],
                                    a["auth_provider"],
                                    a["proxy_url"],
                                    a["cu_alert_threshold"],
                                    a["group_id"],
                                    a["weight"],
                                    1 if a["is_default"] else 0,
                                    a["notes"],
                                    now,
                                    a["id"],
                                ),
                            )
                        else:
                            conn.execute(
                                """
                                INSERT INTO accounts (
                                    id, name, email, auth_provider, oauth_config_path, adc_credentials_path,
                                    token_vault_path, token_expires_at, token_scopes_json, proxy_url,
                                    cu_alert_threshold, group_id, weight, cooldown_until,
                                    status, balance_cu, usage_rate_cu_hr, active_assignments, orphan_sessions_json,
                                    is_default, notes, last_error, last_synced_at, created_at, updated_at
                                ) VALUES (
                                    ?, ?, ?, ?, NULL, NULL,
                                    NULL, NULL, '[]', ?,
                                    ?, ?, ?, NULL,
                                    'unconfigured', NULL, 0.0, 0, '[]',
                                    ?, ?, NULL, NULL, ?, ?
                                )
                                """,
                                (
                                    a["id"],
                                    a["name"],
                                    a["email"],
                                    a["auth_provider"],
                                    a["proxy_url"],
                                    a["cu_alert_threshold"],
                                    a["group_id"],
                                    a["weight"],
                                    1 if a["is_default"] else 0,
                                    a["notes"],
                                    now,
                                    now,
                                ),
                            )

                # 8. Model Hub Bookmarks (independent table; never touches custom_recipes)
                if isinstance(bundle.get("hub_bookmarks"), list):
                    for b in inc_bookmarks:
                        if b["id"] in cur_bookmarks:
                            conn.execute(
                                """
                                UPDATE hub_bookmarks
                                SET name = ?, modality = ?, runtime_id = ?, variant_id = ?,
                                    preferred_gpu = ?, precision = ?, offload_mode = ?,
                                    base_model_repo = ?, lora_scale = ?, config_json = ?,
                                    is_starred = ?, deploy_count = ?, last_deployed_at = ?,
                                    updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    b["name"],
                                    b["modality"],
                                    b["runtime_id"],
                                    b["variant_id"],
                                    b["preferred_gpu"],
                                    b["precision"],
                                    b["offload_mode"],
                                    b["base_model_repo"],
                                    b["lora_scale"],
                                    json.dumps(b["config"], ensure_ascii=False),
                                    1 if b["is_starred"] else 0,
                                    b["deploy_count"],
                                    b["last_deployed_at"],
                                    now,
                                    b["id"],
                                ),
                            )
                        else:
                            conn.execute(
                                """
                                INSERT INTO hub_bookmarks (
                                    id, source, repo_id, name, modality, runtime_id, variant_id,
                                    preferred_gpu, precision, offload_mode, base_model_repo, lora_scale,
                                    config_json, is_starred, deploy_count, last_deployed_at,
                                    created_at, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    b["id"],
                                    b["source"],
                                    b["repo_id"],
                                    b["name"],
                                    b["modality"],
                                    b["runtime_id"],
                                    b["variant_id"],
                                    b["preferred_gpu"],
                                    b["precision"],
                                    b["offload_mode"],
                                    b["base_model_repo"],
                                    b["lora_scale"],
                                    json.dumps(b["config"], ensure_ascii=False),
                                    1 if b["is_starred"] else 0,
                                    b["deploy_count"],
                                    b["last_deployed_at"],
                                    now,
                                    now,
                                ),
                            )
                    if eff_mode == "replace":
                        for bid in cur_bookmarks:
                            if bid not in seen_bookmark_ids:
                                conn.execute("DELETE FROM hub_bookmarks WHERE id = ?", (bid,))
        applied = True

    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "applied": applied,
        "mode": eff_mode,
        "schema_version": schema_ver,
        "added": added,
        "updated": updated,
        "removed": removed,
        "unchanged": unchanged,
        "warnings": warnings,
        "summary": {
            "total_added": len(added),
            "total_updated": len(updated),
            "total_removed": len(removed),
            "total_unchanged": len(unchanged),
            "sections": section_counts,
        },
    }
