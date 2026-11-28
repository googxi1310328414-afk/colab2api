"""Extensible Recipe Studio: built-in + custom SQLite recipes, cloning, and ComfyUI API JSON importer."""

from __future__ import annotations

import copy
import json
import os
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

from colab2api.db import Database, get_db
from colab2api.schemas import (
    CustomRecipeCreate,
    CustomRecipeRecord,
    CustomRecipeUpdate,
    RecipeModelInfo,
    RecipeSpec,
)

# ---------------------------------------------------------------------------
# Node-type heuristics for ComfyUI API Workflow Auto-Importer
# ---------------------------------------------------------------------------

_PROMPT_CLASSES = frozenset(
    {
        "CLIPTextEncode",
        "CLIPTextEncodeFlux",
        "CLIPTextEncodeSDXL",
        "CLIPTextEncodeSDXLRefiner",
        "CLIPTextEncodeLumina2",
        "CLIPTextEncodeHunyuanDiT",
        "CLIPTextEncodePixArtAlpha",
        "MiniMaxH3ImageToVideo",
        "WanImageToVideo",
        "TextEncodeQwenImageEdit",
        "StringLiteral",
        "PrimitiveString",
        "Text Multiline",
    }
)

_SEED_CLASSES = frozenset(
    {
        "KSampler",
        "KSamplerAdvanced",
        "RandomNoise",
        "SamplerCustom",
        "SamplerCustomAdvanced",
        "Seed",
        "Seed (rgthree)",
    }
)

_STEPS_CLASSES = frozenset(
    {
        "KSampler",
        "KSamplerAdvanced",
        "BasicScheduler",
        "Flux2Scheduler",
        "FluxScheduler",
        "SDTurboScheduler",
        "KarrasScheduler",
        "AlignYourStepsScheduler",
    }
)

_CFG_CLASSES = frozenset(
    {
        "KSampler",
        "KSamplerAdvanced",
        "CFGGuider",
        "FluxGuidance",
        "DualCFGGuider",
    }
)

_LATENT_SIZE_CLASSES = frozenset(
    {
        "EmptyLatentImage",
        "EmptySD3LatentImage",
        "EmptyFlux2LatentImage",
        "EmptyMochiLatentVideo",
        "EmptyHunyuanLatentVideo",
        "EmptyLTXVLatentVideo",
        "EmptyWanLatentVideo",
        "MiniMaxH3ImageToVideo",
        "WanImageToVideo",
        "ModelSamplingFlux",
    }
)

_IMAGE_INPUT_CLASSES = frozenset(
    {
        "LoadImage",
        "LoadImageMask",
        "LoadImageFromUrl",
    }
)

_VIDEO_OUTPUT_CLASSES = frozenset(
    {
        "SaveVideo",
        "CreateVideo",
        "VHS_VideoCombine",
        "SaveAnimatedWEBP",
        "SaveAnimatedPNG",
        "SaveWEBM",
    }
)

_IMAGE_OUTPUT_CLASSES = frozenset(
    {
        "SaveImage",
        "PreviewImage",
        "SaveImageWebsocket",
    }
)

_VALID_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


def _slugify_recipe_id(raw: str, prefix: str = "custom") -> str:
    cleaned = _VALID_SLUG_RE.sub("-", (raw or "").strip().lower()).strip("-._")
    if not cleaned:
        cleaned = f"{prefix}-{uuid.uuid4().hex[:8]}"
    return cleaned[:64]


def _is_link_ref(val: Any) -> bool:
    """Return True if a ComfyUI input value is a node output wire like ['3', 0]."""
    return (
        isinstance(val, list)
        and len(val) == 2
        and isinstance(val[0], (str, int))
        and isinstance(val[1], int)
    )


def _infer_model_kind(category: str, backend_type: str, model_id: str = "") -> str:
    cat = (category or "").strip().lower()
    btype = (backend_type or "").strip().lower()
    mid = (model_id or "").strip().lower()
    if btype == "openai_http" or cat == "llm":
        return "chat"
    if cat == "video" or any(tok in mid for tok in ("video", "h3", "sora", "veo", "wan", "ltx")):
        return "video"
    if "edit" in mid:
        return "image_edit"
    if cat == "image" or btype == "qwen_http":
        return "image"
    return "workflow"


def custom_recipe_to_spec(rec: CustomRecipeRecord) -> RecipeSpec:
    """Convert a SQLite CustomRecipeRecord into a canonical RecipeSpec."""
    models = [str(m).strip() for m in (rec.models or []) if str(m).strip()]
    if not models:
        models = [rec.id]
    supported_gpus = [str(g).strip().upper() for g in (rec.supported_gpus or []) if str(g).strip()]
    if not supported_gpus:
        supported_gpus = [rec.recommended_gpu.upper() if rec.recommended_gpu else "L4"]

    details: List[RecipeModelInfo] = []
    for mid in models:
        kind = _infer_model_kind(rec.category, rec.backend_type, mid)
        details.append(
            RecipeModelInfo(
                id=mid,
                name=rec.name if len(models) == 1 else f"{rec.name} ({mid})",
                kind=kind,  # type: ignore[arg-type]
                description=rec.short_description or rec.description or f"Custom recipe '{rec.id}'",
            )
        )

    return RecipeSpec(
        id=rec.id,
        name=rec.name,
        short_description=rec.short_description or rec.name,
        description=rec.description or rec.short_description or f"Custom Colab2API recipe ({rec.backend_type})",
        backend_type=rec.backend_type or "comfyui",
        category=rec.category or "general",
        recommended_gpu=(rec.recommended_gpu or "L4").upper(),
        supported_gpus=supported_gpus,
        min_vram_gb=int(rec.min_vram_gb or 16),
        disk_required_gb=int(rec.disk_required_gb or 20),
        estimated_deploy_minutes=int(rec.estimated_deploy_minutes or 5),
        estimated_cu_per_hr=float(rec.estimated_cu_per_hr or 4.8),
        default_port=int(rec.default_port or 8188),
        models=models,
        model_details=details,
        capabilities=list(rec.capabilities or []),
        default_config=dict(rec.default_config or {}),
    )


def _builtin_recipes_dict() -> Dict[str, RecipeSpec]:
    from colab2api import recipes as recipes_mod

    return recipes_mod.RECIPES


def _safe_db(db: Optional[Database] = None) -> Optional[Database]:
    if db is not None:
        return db
    try:
        return get_db()
    except Exception:
        return None


def list_all_recipes(
    *,
    include_disabled: bool = False,
    db: Optional[Database] = None,
) -> List[RecipeSpec]:
    """Return merged built-in recipes + SQLite custom recipes as RecipeSpec objects."""
    builtins = _builtin_recipes_dict()
    merged: List[RecipeSpec] = list(builtins.values())
    seen_ids = set(builtins.keys())

    target_db = _safe_db(db)
    if target_db is not None:
        try:
            customs = target_db.list_custom_recipes(enabled_only=not include_disabled)
            for rec in customs:
                if rec.id in seen_ids:
                    continue
                seen_ids.add(rec.id)
                merged.append(custom_recipe_to_spec(rec))
        except Exception:
            pass
    return merged


def get_any_recipe(
    recipe_id: str,
    *,
    db: Optional[Database] = None,
) -> Optional[RecipeSpec]:
    """Resolve a recipe by ID across built-ins first, then SQLite custom_recipes."""
    if not recipe_id:
        return None
    builtins = _builtin_recipes_dict()
    if recipe_id in builtins:
        return builtins[recipe_id]

    target_db = _safe_db(db)
    if target_db is not None:
        try:
            rec = target_db.get_custom_recipe(recipe_id)
            if rec is not None:
                return custom_recipe_to_spec(rec)
        except Exception:
            pass
    return None


def get_custom_recipe_record(
    recipe_id: str,
    *,
    db: Optional[Database] = None,
) -> Optional[CustomRecipeRecord]:
    if not recipe_id:
        return None
    target_db = _safe_db(db)
    if target_db is None:
        return None
    try:
        return target_db.get_custom_recipe(recipe_id)
    except Exception:
        return None


def resolve_any_model_recipe(
    model_id: str,
    *,
    db: Optional[Database] = None,
) -> Optional[RecipeSpec]:
    """Resolve a model ID to either a built-in or enabled custom RecipeSpec."""
    if not model_id:
        return None
    target = model_id.strip().lower()
    builtins = _builtin_recipes_dict()

    # 1. Exact ID or model match in built-ins
    for recipe in builtins.values():
        if target == recipe.id.lower() or any(m.lower() == target for m in recipe.models):
            return recipe

    # 2. Exact ID or model match in enabled custom recipes
    target_db = _safe_db(db)
    if target_db is not None:
        try:
            for rec in target_db.list_custom_recipes(enabled_only=True):
                if target == rec.id.lower() or any(m.lower() == target for m in (rec.models or [])):
                    return custom_recipe_to_spec(rec)
        except Exception:
            pass

    # 3. Heuristic family matching for built-ins
    if "minimax" in target or "h3" in target:
        return builtins.get("minimax-h3")
    if "qwen-image" in target or "qwen_image" in target:
        return builtins.get("qwen-image-2.1")
    if "flux" in target:
        return builtins.get("flux-2")
    if "vllm" in target or any(
        tok in target for tok in ("qwen2.5", "qwen3", "llama", "deepseek", "mistral", "gemma")
    ):
        return builtins.get("vllm-openai")
    return None


def find_custom_workflow_recipe_for_model(
    model_id: str,
    *,
    db: Optional[Database] = None,
) -> Optional[CustomRecipeRecord]:
    """Return an enabled custom ComfyUI workflow recipe matching `model_id`, if any."""
    if not model_id:
        return None
    target = model_id.strip().lower()
    target_db = _safe_db(db)
    if target_db is None:
        return None
    try:
        for rec in target_db.list_custom_recipes(enabled_only=True):
            if not rec.workflow_json:
                continue
            if (rec.backend_type or "comfyui").lower() != "comfyui":
                continue
            if target == rec.id.lower() or any(m.lower() == target for m in (rec.models or [])):
                return rec
    except Exception:
        return None
    return None


def serialize_studio_recipe(
    spec_or_rec: Union[RecipeSpec, CustomRecipeRecord],
    *,
    is_builtin: bool,
) -> Dict[str, Any]:
    """Serialize either a built-in RecipeSpec or SQLite CustomRecipeRecord for Recipe Studio UI."""
    if isinstance(spec_or_rec, CustomRecipeRecord):
        spec = custom_recipe_to_spec(spec_or_rec)
        data = spec.model_dump()
        wf_parsed: Optional[Dict[str, Any]] = None
        if spec_or_rec.workflow_json:
            try:
                wf_parsed = json.loads(spec_or_rec.workflow_json)
            except Exception:
                wf_parsed = None
        data.update(
            {
                "is_builtin": False,
                "source": "custom",
                "editable": True,
                "deletable": True,
                "enabled": bool(spec_or_rec.enabled),
                "setup_script": spec_or_rec.setup_script,
                "download_script": spec_or_rec.download_script,
                "start_script": spec_or_rec.start_script,
                "workflow_json": spec_or_rec.workflow_json,
                "workflow_parsed": wf_parsed,
                "workflow_bindings": dict(spec_or_rec.workflow_bindings or {}),
                "has_workflow": bool(spec_or_rec.workflow_json),
                "created_at": spec_or_rec.created_at,
                "updated_at": spec_or_rec.updated_at,
            }
        )
        return data

    data = spec_or_rec.model_dump()
    data.update(
        {
            "is_builtin": is_builtin,
            "source": "builtin" if is_builtin else "custom",
            "editable": not is_builtin,
            "deletable": not is_builtin,
            "enabled": True,
            "setup_script": None,
            "download_script": None,
            "start_script": None,
            "workflow_json": None,
            "workflow_parsed": None,
            "workflow_bindings": {},
            "has_workflow": False,
            "created_at": None,
            "updated_at": None,
        }
    )
    return data


def list_studio_recipes(
    *,
    include_disabled: bool = True,
    db: Optional[Database] = None,
) -> List[Dict[str, Any]]:
    """Return full Recipe Studio catalog (all built-in recipes + SQLite custom_recipes)."""
    builtins = _builtin_recipes_dict()
    items: List[Dict[str, Any]] = [
        serialize_studio_recipe(spec, is_builtin=True) for spec in builtins.values()
    ]
    target_db = _safe_db(db)
    if target_db is not None:
        for rec in target_db.list_custom_recipes(enabled_only=not include_disabled):
            items.append(serialize_studio_recipe(rec, is_builtin=False))
    return items


# ---------------------------------------------------------------------------
# Custom Recipe CRUD + Cloning
# ---------------------------------------------------------------------------


def create_custom_recipe(
    data: Union[CustomRecipeCreate, Dict[str, Any]],
    *,
    db: Optional[Database] = None,
) -> CustomRecipeRecord:
    target_db = db or get_db()
    payload = data.model_dump() if isinstance(data, CustomRecipeCreate) else dict(data)
    builtins = _builtin_recipes_dict()

    name = str(payload.get("name") or "").strip()
    if not name:
        raise ValueError("Recipe 'name' is required")

    raw_id = str(payload.get("id") or "").strip()
    rid = _slugify_recipe_id(raw_id or name, prefix="custom")
    if rid in builtins:
        raise ValueError(f"Recipe ID '{rid}' conflicts with a built-in recipe")
    if target_db.get_custom_recipe(rid) is not None:
        raise ValueError(f"Custom recipe '{rid}' already exists")

    backend_type = str(payload.get("backend_type") or "comfyui").strip().lower()
    if backend_type not in ("comfyui", "qwen_http", "openai_http"):
        raise ValueError("backend_type must be one of: comfyui, qwen_http, openai_http")

    models = [str(m).strip() for m in (payload.get("models") or []) if str(m).strip()]
    if not models:
        models = [rid]

    rec_gpu = str(payload.get("recommended_gpu") or "L4").strip().upper()
    sup_gpus = [str(g).strip().upper() for g in (payload.get("supported_gpus") or []) if str(g).strip()]
    if not sup_gpus:
        sup_gpus = [rec_gpu]

    wf_raw = payload.get("workflow_json")
    bindings = dict(payload.get("workflow_bindings") or {})
    category = str(payload.get("category") or "").strip().lower()
    capabilities = [str(c).strip() for c in (payload.get("capabilities") or []) if str(c).strip()]

    if wf_raw:
        analysis = analyze_comfyui_workflow(wf_raw)
        if not bindings:
            bindings = analysis["workflow_bindings"]
        if not category:
            category = analysis["detected_category"]
        if not capabilities:
            capabilities = analysis["detected_capabilities"]
        if isinstance(wf_raw, dict):
            wf_raw = json.dumps(wf_raw, ensure_ascii=False)

    if not category:
        category = "llm" if backend_type == "openai_http" else ("image" if backend_type == "qwen_http" else "general")

    default_port = payload.get("default_port")
    if not default_port:
        default_port = 8000 if backend_type == "openai_http" else (8189 if backend_type == "qwen_http" else 8188)

    payload.update(
        {
            "id": rid,
            "name": name,
            "backend_type": backend_type,
            "category": category,
            "recommended_gpu": rec_gpu,
            "supported_gpus": sup_gpus,
            "default_port": int(default_port),
            "models": models,
            "capabilities": capabilities,
            "workflow_json": wf_raw,
            "workflow_bindings": bindings,
        }
    )
    return target_db.create_custom_recipe(payload, recipe_id=rid)


def update_custom_recipe(
    recipe_id: str,
    data: Union[CustomRecipeUpdate, Dict[str, Any]],
    *,
    db: Optional[Database] = None,
) -> Optional[CustomRecipeRecord]:
    builtins = _builtin_recipes_dict()
    if recipe_id in builtins:
        raise ValueError(f"Built-in recipe '{recipe_id}' is read-only; clone it to customize")

    target_db = db or get_db()
    payload = (
        data.model_dump(exclude_unset=True)
        if isinstance(data, CustomRecipeUpdate)
        else dict(data)
    )
    if "backend_type" in payload and payload["backend_type"] is not None:
        btype = str(payload["backend_type"]).strip().lower()
        if btype not in ("comfyui", "qwen_http", "openai_http"):
            raise ValueError("backend_type must be one of: comfyui, qwen_http, openai_http")
        payload["backend_type"] = btype
    if "recommended_gpu" in payload and payload["recommended_gpu"] is not None:
        payload["recommended_gpu"] = str(payload["recommended_gpu"]).strip().upper()
    if "supported_gpus" in payload and payload["supported_gpus"] is not None:
        payload["supported_gpus"] = [
            str(g).strip().upper() for g in payload["supported_gpus"] if str(g).strip()
        ]
    if "workflow_json" in payload and payload["workflow_json"]:
        # Validate workflow JSON if updated
        parsed = parse_comfyui_workflow_json(payload["workflow_json"])
        payload["workflow_json"] = json.dumps(parsed, ensure_ascii=False)

    return target_db.update_custom_recipe(recipe_id, payload)


def clone_recipe(
    source_recipe_id: str,
    *,
    new_id: Optional[str] = None,
    new_name: Optional[str] = None,
    db: Optional[Database] = None,
) -> CustomRecipeRecord:
    """Clone any built-in or custom recipe into a new editable custom recipe."""
    from colab2api import recipes as recipes_mod

    target_db = db or get_db()
    builtins = _builtin_recipes_dict()

    if source_recipe_id in builtins:
        spec = builtins[source_recipe_id]
        scripts_map: Dict[str, str] = {}
        try:
            for stage, _fname, src in recipes_mod.get_recipe_scripts(
                source_recipe_id,
                gpu_tier=spec.recommended_gpu,
                extra_config=dict(spec.default_config or {}),
            ):
                scripts_map[stage] = src
        except Exception:
            pass
        base_payload: Dict[str, Any] = {
            "name": (new_name or f"{spec.name} (Custom)").strip(),
            "short_description": spec.short_description,
            "description": spec.description,
            "backend_type": spec.backend_type,
            "category": spec.category,
            "recommended_gpu": spec.recommended_gpu,
            "supported_gpus": list(spec.supported_gpus),
            "min_vram_gb": spec.min_vram_gb,
            "disk_required_gb": spec.disk_required_gb,
            "estimated_deploy_minutes": spec.estimated_deploy_minutes,
            "estimated_cu_per_hr": spec.estimated_cu_per_hr,
            "default_port": spec.default_port,
            "capabilities": list(spec.capabilities),
            "default_config": dict(spec.default_config or {}),
            "setup_script": scripts_map.get("installing"),
            "download_script": scripts_map.get("downloading"),
            "start_script": scripts_map.get("starting"),
            "workflow_json": None,
            "workflow_bindings": {},
            "enabled": True,
        }
        src_models = list(spec.models)
    else:
        existing = target_db.get_custom_recipe(source_recipe_id)
        if existing is None:
            raise KeyError(f"Recipe '{source_recipe_id}' not found")
        base_payload = {
            "name": (new_name or f"{existing.name} (Copy)").strip(),
            "short_description": existing.short_description,
            "description": existing.description,
            "backend_type": existing.backend_type,
            "category": existing.category,
            "recommended_gpu": existing.recommended_gpu,
            "supported_gpus": list(existing.supported_gpus),
            "min_vram_gb": existing.min_vram_gb,
            "disk_required_gb": existing.disk_required_gb,
            "estimated_deploy_minutes": existing.estimated_deploy_minutes,
            "estimated_cu_per_hr": existing.estimated_cu_per_hr,
            "default_port": existing.default_port,
            "capabilities": list(existing.capabilities),
            "default_config": dict(existing.default_config or {}),
            "setup_script": existing.setup_script,
            "download_script": existing.download_script,
            "start_script": existing.start_script,
            "workflow_json": existing.workflow_json,
            "workflow_bindings": dict(existing.workflow_bindings or {}),
            "enabled": True,
        }
        src_models = list(existing.models or [existing.id])

    if new_id and new_id.strip():
        cand_id = _slugify_recipe_id(new_id, prefix="custom")
    else:
        base_slug = _slugify_recipe_id(f"{source_recipe_id}-custom", prefix="custom")
        cand_id = base_slug
        idx = 2
        while cand_id in builtins or target_db.get_custom_recipe(cand_id) is not None:
            cand_id = f"{base_slug}-{idx}"
            idx += 1

    base_payload["id"] = cand_id
    # Give cloned recipe its own model ID(s) so it is directly addressable without shadowing built-ins
    cloned_models = [cand_id]
    for m in src_models:
        if m != source_recipe_id and f"{m}-custom" not in cloned_models:
            cloned_models.append(f"{m}-custom")
    base_payload["models"] = cloned_models[:8]
    return create_custom_recipe(base_payload, db=target_db)


def delete_custom_recipe(
    recipe_id: str,
    *,
    db: Optional[Database] = None,
) -> bool:
    builtins = _builtin_recipes_dict()
    if recipe_id in builtins:
        raise ValueError(f"Built-in recipe '{recipe_id}' cannot be deleted")
    target_db = db or get_db()
    return target_db.delete_custom_recipe(recipe_id)


# ---------------------------------------------------------------------------
# ComfyUI Workflow API JSON Auto-Importer & Binding Engine
# ---------------------------------------------------------------------------


def parse_comfyui_workflow_json(workflow_json: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Validate and parse a ComfyUI API-format workflow JSON into a node dict."""
    if isinstance(workflow_json, str):
        raw = workflow_json.strip()
        if not raw:
            raise ValueError("workflow_json cannot be empty")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON syntax in workflow_json: {exc}") from exc
    elif isinstance(workflow_json, dict):
        parsed = workflow_json
    else:
        raise ValueError("workflow_json must be a JSON object or JSON string")

    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("workflow_json must be a non-empty JSON object")

    # Unwrap {"prompt": {...}} if someone copied a /prompt payload directly
    if (
        "prompt" in parsed
        and isinstance(parsed["prompt"], dict)
        and all(isinstance(v, dict) and "class_type" in v for v in parsed["prompt"].values())
    ):
        parsed = parsed["prompt"]

    # Detect UI-export format (has top-level "nodes": [...] and "links": [...])
    if isinstance(parsed.get("nodes"), list) and "links" in parsed:
        raise ValueError(
            "Detected ComfyUI Web UI workflow format ('nodes'/'links'). "
            "Please export using 'Save (API Format)' in ComfyUI so each node has 'class_type' and 'inputs'."
        )

    valid_nodes: Dict[str, Any] = {}
    for nid, node_obj in parsed.items():
        if not isinstance(node_obj, dict) or not isinstance(node_obj.get("class_type"), str):
            raise ValueError(
                f"Node '{nid}' is missing string 'class_type'; expected ComfyUI API format."
            )
        inputs = node_obj.get("inputs")
        if inputs is None:
            node_copy = dict(node_obj)
            node_copy["inputs"] = {}
            valid_nodes[str(nid)] = node_copy
        elif not isinstance(inputs, dict):
            raise ValueError(f"Node '{nid}' has non-object 'inputs'")
        else:
            valid_nodes[str(nid)] = node_obj

    if not valid_nodes:
        raise ValueError("No valid ComfyUI nodes found in workflow_json")
    return valid_nodes


def analyze_comfyui_workflow(workflow_json: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Scan a ComfyUI API workflow JSON and auto-detect editable parameter bindings."""
    graph = parse_comfyui_workflow_json(workflow_json)

    # First pass: inspect sampler wiring to distinguish positive vs negative CLIPTextEncode nodes
    positive_node_ids: set[str] = set()
    negative_node_ids: set[str] = set()
    for _nid, node in graph.items():
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") or {}
        if "Sampler" in cls or "Guider" in cls:
            pos = inputs.get("positive") or inputs.get("conditioning")
            neg = inputs.get("negative")
            if _is_link_ref(pos):
                positive_node_ids.add(str(pos[0]))
            if _is_link_ref(neg):
                negative_node_ids.add(str(neg[0]))

    # Follow 1-hop wrappers (e.g., FluxGuidance -> CLIPTextEncode)
    expanded_pos = set(positive_node_ids)
    for pid in list(positive_node_ids):
        pnode = graph.get(pid)
        if pnode and isinstance(pnode.get("inputs"), dict):
            cond = pnode["inputs"].get("conditioning")
            if _is_link_ref(cond):
                expanded_pos.add(str(cond[0]))
    positive_node_ids = expanded_pos

    bindings: Dict[str, Dict[str, Any]] = {}
    output_nodes: List[Dict[str, Any]] = []
    nodes_summary: List[Dict[str, Any]] = []
    warnings: List[str] = []
    image_input_count = 0

    def _node_title(node: Dict[str, Any]) -> str:
        meta = node.get("_meta")
        if isinstance(meta, dict) and isinstance(meta.get("title"), str):
            return meta["title"].strip()
        return ""

    def _sort_key(nid: str) -> Tuple[int, str]:
        return (0, f"{int(nid):08d}") if nid.isdigit() else (1, nid)

    for nid in sorted(graph.keys(), key=_sort_key):
        node = graph[nid]
        cls = str(node.get("class_type") or "")
        title = _node_title(node)
        title_low = title.lower()
        inputs = node.get("inputs") or {}

        editable_inputs = [
            {"field": k, "type": type(v).__name__, "value": v}
            for k, v in inputs.items()
            if not _is_link_ref(v)
        ]
        nodes_summary.append(
            {
                "node_id": nid,
                "class_type": cls,
                "title": title or cls,
                "editable_inputs": editable_inputs,
            }
        )

        # Output nodes detection
        if cls in _VIDEO_OUTPUT_CLASSES or ("video" in cls.lower() and "save" in cls.lower()):
            output_nodes.append({"node_id": nid, "class_type": cls, "output_kind": "video"})
            if "filename_prefix" in inputs and not _is_link_ref(inputs["filename_prefix"]):
                bindings.setdefault(
                    "filename_prefix",
                    {
                        "node_id": nid,
                        "field": "filename_prefix",
                        "class_type": cls,
                        "default": inputs["filename_prefix"],
                        "label": "Output Filename Prefix",
                    },
                )
        elif cls in _IMAGE_OUTPUT_CLASSES or ("image" in cls.lower() and "save" in cls.lower()):
            output_nodes.append({"node_id": nid, "class_type": cls, "output_kind": "image"})
            if "filename_prefix" in inputs and not _is_link_ref(inputs["filename_prefix"]):
                bindings.setdefault(
                    "filename_prefix",
                    {
                        "node_id": nid,
                        "field": "filename_prefix",
                        "class_type": cls,
                        "default": inputs["filename_prefix"],
                        "label": "Output Filename Prefix",
                    },
                )

        # Prompt / Negative Prompt detection
        if cls in _PROMPT_CLASSES or "cliptextencode" in cls.lower():
            text_field = None
            for cand in ("prompt", "text", "t5xxl", "clip_l", "string"):
                if cand in inputs and isinstance(inputs[cand], str):
                    text_field = cand
                    break
            if text_field is not None:
                is_neg = (nid in negative_node_ids) or ("negative" in title_low) or ("neg" in title_low.split())
                is_pos = (nid in positive_node_ids) or ("positive" in title_low)
                if is_neg and "negative_prompt" not in bindings:
                    bindings["negative_prompt"] = {
                        "node_id": nid,
                        "field": text_field,
                        "class_type": cls,
                        "default": inputs[text_field],
                        "label": title or f"Negative Prompt ({cls})",
                    }
                elif (is_pos or "prompt" not in bindings) and not is_neg:
                    # Prefer explicit positive over generic first CLIPTextEncode
                    if is_pos or "prompt" not in bindings:
                        bindings["prompt"] = {
                            "node_id": nid,
                            "field": text_field,
                            "class_type": cls,
                            "default": inputs[text_field],
                            "label": title or f"Prompt ({cls})",
                        }

        # Seed detection
        if cls in _SEED_CLASSES or "sampler" in cls.lower() or "noise" in cls.lower():
            for cand in ("seed", "noise_seed"):
                if cand in inputs and isinstance(inputs[cand], (int, float)) and not _is_link_ref(inputs[cand]):
                    bindings.setdefault(
                        "seed",
                        {
                            "node_id": nid,
                            "field": cand,
                            "class_type": cls,
                            "default": int(inputs[cand]),
                            "label": title or f"Seed ({cls})",
                        },
                    )
                    break

        # Steps detection
        if cls in _STEPS_CLASSES or "sampler" in cls.lower() or "scheduler" in cls.lower():
            if "steps" in inputs and isinstance(inputs["steps"], (int, float)) and not _is_link_ref(inputs["steps"]):
                bindings.setdefault(
                    "steps",
                    {
                        "node_id": nid,
                        "field": "steps",
                        "class_type": cls,
                        "default": int(inputs["steps"]),
                        "label": title or f"Steps ({cls})",
                    },
                )

        # CFG / Guidance detection
        if cls in _CFG_CLASSES or "sampler" in cls.lower() or "guider" in cls.lower() or "guidance" in cls.lower():
            for cand in ("cfg", "guidance"):
                if cand in inputs and isinstance(inputs[cand], (int, float)) and not _is_link_ref(inputs[cand]):
                    bindings.setdefault(
                        "cfg_scale",
                        {
                            "node_id": nid,
                            "field": cand,
                            "class_type": cls,
                            "default": float(inputs[cand]),
                            "label": title or f"CFG / Guidance ({cls})",
                        },
                    )
                    break

        # Width / Height / Length / Batch Size detection
        if cls in _LATENT_SIZE_CLASSES or "emptylatent" in cls.lower() or "latentvideo" in cls.lower():
            if "width" in inputs and isinstance(inputs["width"], (int, float)) and not _is_link_ref(inputs["width"]):
                bindings.setdefault(
                    "width",
                    {
                        "node_id": nid,
                        "field": "width",
                        "class_type": cls,
                        "default": int(inputs["width"]),
                        "label": title or f"Width ({cls})",
                    },
                )
            if "height" in inputs and isinstance(inputs["height"], (int, float)) and not _is_link_ref(inputs["height"]):
                bindings.setdefault(
                    "height",
                    {
                        "node_id": nid,
                        "field": "height",
                        "class_type": cls,
                        "default": int(inputs["height"]),
                        "label": title or f"Height ({cls})",
                    },
                )
            if "length" in inputs and isinstance(inputs["length"], (int, float)) and not _is_link_ref(inputs["length"]):
                bindings.setdefault(
                    "frames",
                    {
                        "node_id": nid,
                        "field": "length",
                        "class_type": cls,
                        "default": int(inputs["length"]),
                        "label": title or f"Frames ({cls})",
                    },
                )
            if "batch_size" in inputs and isinstance(inputs["batch_size"], (int, float)) and not _is_link_ref(inputs["batch_size"]):
                bindings.setdefault(
                    "batch_size",
                    {
                        "node_id": nid,
                        "field": "batch_size",
                        "class_type": cls,
                        "default": int(inputs["batch_size"]),
                        "label": title or f"Batch Size ({cls})",
                    },
                )

        # LoadImage detection
        if cls in _IMAGE_INPUT_CLASSES:
            if "image" in inputs and not _is_link_ref(inputs["image"]):
                image_input_count += 1
                bkey = "input_image" if image_input_count == 1 else f"input_image_{image_input_count}"
                bindings.setdefault(
                    bkey,
                    {
                        "node_id": nid,
                        "field": "image",
                        "class_type": cls,
                        "default": inputs["image"],
                        "label": title or f"Input Image #{image_input_count} ({cls})",
                    },
                )

    is_video = any(o["output_kind"] == "video" for o in output_nodes) or ("frames" in bindings)
    category = "video" if is_video else "image"
    if is_video:
        capabilities = ["t2v", "i2v"] if "input_image" in bindings else ["t2v"]
    else:
        capabilities = ["t2i", "i2i"] if "input_image" in bindings else ["t2i"]

    if "prompt" not in bindings:
        warnings.append("No text prompt node (e.g. CLIPTextEncode) was auto-detected; please bind 'prompt' manually.")
    if not output_nodes:
        warnings.append("No SaveImage or SaveVideo output node detected in workflow.")

    return {
        "valid": True,
        "node_count": len(graph),
        "detected_category": category,
        "detected_capabilities": capabilities,
        "output_nodes": output_nodes,
        "nodes_summary": nodes_summary,
        "workflow_bindings": bindings,
        "warnings": warnings,
    }


def _parse_binding_target(spec: Any) -> Optional[Tuple[str, str]]:
    """Extract `(node_id, field)` from either dict binding or `'node_id.field'` string."""
    if isinstance(spec, dict):
        nid = spec.get("node_id")
        field = spec.get("field") or spec.get("input") or spec.get("input_name")
        if nid is not None and field:
            return str(nid), str(field)
        return None
    if isinstance(spec, str):
        s = spec.strip()
        if "." in s:
            nid, field = s.split(".", 1)
            return nid.strip(), field.strip()
        if ":" in s:
            nid, field = s.split(":", 1)
            return nid.strip(), field.strip()
    return None


def apply_workflow_bindings(
    workflow_json: Union[str, Dict[str, Any]],
    bindings: Optional[Dict[str, Any]],
    params: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], int]:
    """Apply runtime OpenAI/API parameters into a ComfyUI API workflow graph via bindings.

    Returns `(mutated_graph, resolved_steps)`.
    """
    graph = copy.deepcopy(parse_comfyui_workflow_json(workflow_json))
    eff_bindings = dict(bindings or {})
    if not eff_bindings:
        eff_bindings = analyze_comfyui_workflow(graph).get("workflow_bindings") or {}

    raw_params = dict(params or {})

    # Normalize common parameter aliases
    if "n" in raw_params and "batch_size" not in raw_params and raw_params["n"] is not None:
        raw_params["batch_size"] = raw_params["n"]
    if "length" in raw_params and "frames" not in raw_params and raw_params["length"] is not None:
        raw_params["frames"] = raw_params["length"]
    if "guidance_scale" in raw_params and "cfg_scale" not in raw_params and raw_params["guidance_scale"] is not None:
        raw_params["cfg_scale"] = raw_params["guidance_scale"]
    if "cfg" in raw_params and "cfg_scale" not in raw_params and raw_params["cfg"] is not None:
        raw_params["cfg_scale"] = raw_params["cfg"]

    # Generate positive random seed when seed < 0 is requested
    if "seed" in eff_bindings:
        seed_val = raw_params.get("seed")
        if seed_val is not None and int(seed_val) < 0:
            raw_params["seed"] = int.from_bytes(os.urandom(6), "big") % (2**50)

    int_keys = {"seed", "steps", "width", "height", "frames", "length", "batch_size", "n"}
    float_keys = {"cfg_scale", "cfg", "guidance", "denoise"}

    for param_key, binding_spec in eff_bindings.items():
        if param_key not in raw_params or raw_params[param_key] is None:
            continue
        target = _parse_binding_target(binding_spec)
        if target is None:
            continue
        nid, field = target
        node = graph.get(nid)
        if not isinstance(node, dict):
            continue
        inputs = node.setdefault("inputs", {})
        val = raw_params[param_key]
        if param_key in int_keys:
            val = int(val)
        elif param_key in float_keys:
            val = float(val)
        inputs[field] = val

    # Resolve final step count for progress tracking
    resolved_steps = 20
    steps_target = _parse_binding_target(eff_bindings.get("steps"))
    if steps_target:
        snid, sfield = steps_target
        snode = graph.get(snid)
        if isinstance(snode, dict) and isinstance(snode.get("inputs"), dict):
            sv = snode["inputs"].get(sfield)
            if isinstance(sv, (int, float)) and sv > 0:
                resolved_steps = int(sv)
    elif raw_params.get("steps"):
        resolved_steps = max(1, int(raw_params["steps"]))

    return graph, resolved_steps
