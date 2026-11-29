"""Ephemeral Model Hub runtime specs and 100% pure-ASCII Colab remote scripts.

These 4 internal runtimes power one-click deployments from the dedicated Model Hub
(`hub-llm-vllm`, `hub-llm-ollama`, `hub-image-diffusers`, `hub-video-diffusers`)
without ever polluting `RECIPES` or `custom_recipes`.

IMPORTANT: Every generated remote Python script MUST stay 100% pure ASCII because
google-colab-cli opens `-f` script files with the host OS default encoding on Windows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from colab2api.schemas import RecipeModelInfo, RecipeSpec


# ---------------------------------------------------------------------------
# Internal Ephemeral Hub Runtime Specs & File Path Constants
# ---------------------------------------------------------------------------

HUB_RUNTIME_SPECS: Dict[str, RecipeSpec] = {
    "hub-llm-vllm": RecipeSpec(
        id="hub-llm-vllm",
        name="Hub LLM · vLLM 推理引擎",
        short_description="Model Hub 临时 vLLM OpenAI 兼容大语言模型运行时 (端口 8000)",
        description=(
            "由开源模型广场按需拉起的 vLLM OpenAI 兼容文本推理引擎，支持 Hugging Face 与 "
            "ModelScope 仓库、显存安全上限注入、SSE 原生流式输出与 Cloudflare 隧道。"
        ),
        backend_type="openai_http",
        category="llm",
        recommended_gpu="L4",
        supported_gpus=["T4", "L4", "A100", "H100", "G4"],
        min_vram_gb=16,
        disk_required_gb=30,
        estimated_deploy_minutes=5,
        estimated_cu_per_hr=4.8,
        default_port=8000,
        models=["hub-llm-vllm"],
        model_details=[
            RecipeModelInfo(
                id="hub-llm-vllm",
                name="Hub vLLM Runtime",
                kind="chat",
                description="Ephemeral Model Hub vLLM OpenAI server",
            )
        ],
        capabilities=["chat", "stream", "openai", "hub"],
        default_config={
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.88,
            "dtype": "auto",
            "tensor_parallel_size": 1,
        },
    ),
    "hub-llm-ollama": RecipeSpec(
        id="hub-llm-ollama",
        name="Hub LLM · Ollama / GGUF 引擎",
        short_description="Model Hub 临时 Ollama + Bearer 鉴权代理运行时 (端口 8193 -> 11434)",
        description=(
            "由开源模型广场按需拉起的 Ollama 推理服务，支持原生 `ollama pull` 与 "
            "HuggingFace/ModelScope `.gguf` Modelfile 导入，并在 8193 端口封装 Bearer 鉴权、"
            "`/health`、`/system_stats` 与 `/v1/*` 流式 SSE 代理。"
        ),
        backend_type="openai_http",
        category="llm",
        recommended_gpu="L4",
        supported_gpus=["T4", "L4", "A100", "H100", "G4", "CPU"],
        min_vram_gb=8,
        disk_required_gb=20,
        estimated_deploy_minutes=4,
        estimated_cu_per_hr=1.9,
        default_port=8193,
        models=["hub-llm-ollama"],
        model_details=[
            RecipeModelInfo(
                id="hub-llm-ollama",
                name="Hub Ollama Runtime",
                kind="chat",
                description="Ephemeral Model Hub Ollama + OpenAI Bearer proxy",
            )
        ],
        capabilities=["chat", "stream", "openai", "gguf", "hub"],
        default_config={
            "num_ctx": 8192,
            "num_parallel": 1,
            "max_loaded_models": 1,
        },
    ),
    "hub-image-diffusers": RecipeSpec(
        id="hub-image-diffusers",
        name="Hub Image · 通用 Diffusers 生图引擎",
        short_description="Model Hub 临时 FastAPI + Diffusers 生图/改图运行时 (端口 8191)",
        description=(
            "由开源模型广场按需拉起的通用 Diffusers 图像生成服务，兼容 HuggingFace/ModelScope "
            "Diffusers 仓库及 Civitai/HF 单文件 `.safetensors` Checkpoint + LoRA，内置显存 Offload "
            "与 OOM 自动降级重试。"
        ),
        backend_type="qwen_http",
        category="image",
        recommended_gpu="L4",
        supported_gpus=["T4", "L4", "A100", "H100", "G4"],
        min_vram_gb=16,
        disk_required_gb=30,
        estimated_deploy_minutes=5,
        estimated_cu_per_hr=4.8,
        default_port=8191,
        models=["hub-image-diffusers"],
        model_details=[
            RecipeModelInfo(
                id="hub-image-diffusers",
                name="Hub Diffusers Image Runtime",
                kind="image",
                description="Ephemeral Model Hub universal Diffusers image server",
            )
        ],
        capabilities=["t2i", "image_edit", "batch", "lora", "hub"],
        default_config={
            "offload_mode": "auto",
            "max_width": 1024,
            "max_height": 1024,
            "vae_tiling": True,
            "vae_slicing": True,
        },
    ),
    "hub-video-diffusers": RecipeSpec(
        id="hub-video-diffusers",
        name="Hub Video · 通用 Diffusers 视频引擎",
        short_description="Model Hub 临时 FastAPI + Diffusers 异步视频生成运行时 (端口 8192)",
        description=(
            "由开源模型广场按需拉起的通用 Diffusers 视频生成服务，支持 Wan2.1/2.2、CogVideoX、"
            "LTX-Video、HunyuanVideo、Mochi 等开源视频模型，提供异步任务进度查询、MP4 下载与 OOM 降级。"
        ),
        backend_type="video_http",
        category="video",
        recommended_gpu="A100",
        supported_gpus=["T4", "L4", "A100", "H100", "G4"],
        min_vram_gb=24,
        disk_required_gb=45,
        estimated_deploy_minutes=6,
        estimated_cu_per_hr=11.8,
        default_port=8192,
        models=["hub-video-diffusers"],
        model_details=[
            RecipeModelInfo(
                id="hub-video-diffusers",
                name="Hub Diffusers Video Runtime",
                kind="video",
                description="Ephemeral Model Hub universal Diffusers video server",
            )
        ],
        capabilities=["t2v", "i2v", "video", "hub"],
        default_config={
            "offload_mode": "auto",
            "max_width": 720,
            "max_height": 720,
            "max_frames": 49,
            "vae_tiling": True,
            "vae_slicing": True,
        },
    ),
}

HUB_RUNTIME_IDS: Tuple[str, ...] = tuple(HUB_RUNTIME_SPECS.keys())

HUB_URL_FILES: Dict[str, str] = {
    "hub-llm-vllm": "/content/vllm_public_url.txt",
    "hub-llm-ollama": "/content/ollama_public_url.txt",
    "hub-image-diffusers": "/content/hub_image_public_url.txt",
    "hub-video-diffusers": "/content/hub_video_public_url.txt",
}

HUB_TOKEN_FILES: Dict[str, str] = {
    "hub-llm-vllm": "/content/vllm_worker_token.txt",
    "hub-llm-ollama": "/content/ollama_worker_token.txt",
    "hub-image-diffusers": "/content/hub_image_worker_token.txt",
    "hub-video-diffusers": "/content/hub_video_worker_token.txt",
}


def is_hub_runtime(recipe_id: str) -> bool:
    return bool(recipe_id and recipe_id in HUB_RUNTIME_SPECS)


def get_hub_runtime_spec(recipe_id: str) -> Optional[RecipeSpec]:
    if not recipe_id:
        return None
    return HUB_RUNTIME_SPECS.get(recipe_id)


# ---------------------------------------------------------------------------
# Pure-ASCII Shared Remote Helpers
# ---------------------------------------------------------------------------

_RUN_HELPER_SNIPPET = """
def run(cmd, check=True, cwd=None):
    import select
    import time as _t

    print("\\n>>> " + cmd, flush=True)
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail = []
    last_emit = _t.monotonic()
    assert proc.stdout is not None
    while True:
        ready, _, _ = select.select([proc.stdout], [], [], 10.0)
        if ready:
            line = proc.stdout.readline()
            if not line:
                break
            s = line.rstrip("\\r\\n")
            if s:
                tail.append(s)
                if len(tail) > 80:
                    tail = tail[-80:]
                print(s, flush=True)
                last_emit = _t.monotonic()
        else:
            if proc.poll() is not None:
                rem = proc.stdout.read()
                if rem:
                    for s in rem.splitlines():
                        if s.strip():
                            tail.append(s)
                            print(s, flush=True)
                break
            if _t.monotonic() - last_emit >= 10.0:
                print("  ... still running ...", flush=True)
                last_emit = _t.monotonic()
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError("Command failed (%s): %s" % (rc, cmd))
    return rc
"""

_CLOUDFLARED_INSTALL_SNIPPET = """
cf_path = "/usr/local/bin/cloudflared"
cf_ok = (
    os.path.exists(cf_path)
    and os.path.getsize(cf_path) > 1_000_000
    and subprocess.run(cf_path + " --version", shell=True, capture_output=True).returncode == 0
)
if not cf_ok:
    tmp_cf = "/tmp/cloudflared.%d" % os.getpid()
    run(
        "curl -fsSL -o "
        + tmp_cf
        + " https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        + " && chmod +x "
        + tmp_cf
        + " && mv -f "
        + tmp_cf
        + " "
        + cf_path
    )
run("cloudflared --version")
"""

_SYNC_TREE_SNIPPET = """
def _sync_tree(src_root, dst_root):
    copied = 0
    for cur, dirs, files in os.walk(src_root):
        dirs[:] = [d for d in dirs if d != ".cache"]
        rel = os.path.relpath(cur, src_root)
        target_dir = dst_root if rel == "." else os.path.join(dst_root, rel)
        os.makedirs(target_dir, exist_ok=True)
        for fname in files:
            s_path = os.path.join(cur, fname)
            d_path = os.path.join(target_dir, fname)
            if os.path.exists(d_path) and os.path.getsize(d_path) == os.path.getsize(s_path):
                continue
            tmp_path = d_path + ".staging"
            shutil.copy2(s_path, tmp_path)
            os.replace(tmp_path, d_path)
            copied += 1
    return copied
"""

_ENOSPC_MSG_FMT_REPR = ascii(
    "磁盘空间不足 [ENOSPC]: /content 仅剩 %.1f GB，预计需要 %.1f GB。"
    "请清理 /content 缓存、开启 Drive 缓存或改用更小量化版本。"
)

_DISK_ENOSPC_HELPER_SNIPPET = f"""
def _check_disk_space_enospc(required_gb, target_path="/content"):
    try:
        req_gb = float(required_gb or 0.0)
    except (TypeError, ValueError):
        req_gb = 0.0
    if req_gb <= 0.0:
        return
    probe = target_path if os.path.exists(target_path) else "/"
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024.0 ** 3)
    print(
        "[disk-check] %s free=%.1f GB required=%.1f GB" % (probe, free_gb, req_gb),
        flush=True,
    )
    if free_gb < req_gb:
        msg = {_ENOSPC_MSG_FMT_REPR} % (free_gb, req_gb)
        print("[ERROR] " + msg, flush=True)
        raise RuntimeError(msg)
"""

_HF_SMART_IGNORE_SNIPPET = """
def _compute_hf_ignore_patterns(repo_id, token="", is_diffusers=False, prefer_fp16=True):
    ignore = [
        "*.onnx",
        "*.onnx_data",
        "onnx/*",
        "*/onnx/*",
        "*.pb",
        "*.msgpack",
        "*.h5",
        "*.ot",
        "*.tflite",
        "*openvino*",
        "*coreml*",
        "flax_model*",
        "*/flax_model*",
        "tf_model*",
        "*/tf_model*",
        "*.ckpt",
    ]
    base_count = len(ignore)
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=(token if token else False))
        files = list(api.list_repo_files(repo_id=repo_id))
    except Exception as exc:
        print("[hub-download] list_repo_files skipped (%s); using baseline ignore_patterns" % exc, flush=True)
        return ignore

    files_set = set(files)
    st_files = [f for f in files if f.lower().endswith(".safetensors")]
    has_model_index = "model_index.json" in files_set
    has_sub_st = any("/" in f for f in st_files)

    # 1. Per-directory .bin deduplication whenever .safetensors exist in the same folder
    dirs_with_st = set(os.path.dirname(f) for f in st_files)
    if dirs_with_st:
        for f in files:
            fl = f.lower()
            base = os.path.basename(fl)
            if os.path.dirname(f) in dirs_with_st and (fl.endswith(".bin") or fl.endswith(".bin.index.json")):
                if not base.startswith("tokenizer"):
                    ignore.append(f)

    # 2. For non-Diffusers LLM repos with root .safetensors, skip redundant original/*.pth checkpoints
    if not is_diffusers and "" in dirs_with_st:
        for f in files:
            fl = f.lower()
            if fl.startswith("original/") and fl.endswith((".pth", ".pt", ".bin")):
                ignore.append(f)

    # 3. For Diffusers repos (model_index.json + component subfolders), skip root-level duplicate checkpoints
    if (is_diffusers or has_model_index) and has_model_index and has_sub_st:
        for f in files:
            if "/" not in f and f.lower().endswith((".safetensors", ".ckpt", ".bin", ".pt", ".pth")):
                ignore.append(f)

    # 4. For Diffusers repos when prefer_fp16=True, skip redundant fp32 siblings when .fp16.safetensors exist
    if (is_diffusers or has_model_index) and prefer_fp16:
        fp16_sharded_stems = set()
        for f in st_files:
            if f.endswith(".fp16.safetensors"):
                fp32_sibling = f[: -len(".fp16.safetensors")] + ".safetensors"
                if fp32_sibling in files_set:
                    ignore.append(fp32_sibling)
        for f in files:
            if f.endswith(".fp16.safetensors.index.json"):
                stem = f[: -len(".fp16.safetensors.index.json")]
                fp32_idx = stem + ".safetensors.index.json"
                if fp32_idx in files_set:
                    ignore.append(fp32_idx)
                    fp16_sharded_stems.add(stem)
        if fp16_sharded_stems:
            for f in st_files:
                if ".fp16" in os.path.basename(f):
                    continue
                for stem in fp16_sharded_stems:
                    if f.startswith(stem + "-") and f.endswith(".safetensors"):
                        ignore.append(f)

    dedup = []
    seen = set()
    for pat in ignore:
        if pat not in seen:
            seen.add(pat)
            dedup.append(pat)
    skipped_exact = max(0, len(dedup) - base_count)
    if skipped_exact > 0:
        print(
            "[hub-download] Smart filter for %s: ignoring %d redundant/duplicate file(s)"
            % (repo_id, skipped_exact),
            flush=True,
        )
    return dedup
"""


def _extract_hub_opts(extra_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Normalize Model Hub runtime options and injected `vram_limits` from `extra_config`."""
    from colab2api.recipes import _extract_recipe_runtime_opts

    cfg = dict(extra_config or {})
    base = _extract_recipe_runtime_opts(cfg)
    limits = cfg.get("vram_limits") if isinstance(cfg.get("vram_limits"), dict) else {}

    hub_source = str(cfg.get("hub_source") or cfg.get("source") or "huggingface").strip().lower()
    repo_id = str(
        cfg.get("hub_repo_id")
        or cfg.get("repo_id")
        or cfg.get("hf_model_id")
        or cfg.get("hub_model_id")
        or ""
    ).strip()
    served_name = str(cfg.get("served_model_name") or repo_id or "hub-model").strip()
    hub_token = str(cfg.get("hub_token") or cfg.get("token") or base["hf_token"] or "").strip()

    raw_lora_scale = cfg.get("lora_scale", 0.85)
    try:
        lora_scale = max(0.05, min(2.0, float(raw_lora_scale if raw_lora_scale is not None else 0.85)))
    except (TypeError, ValueError):
        lora_scale = 0.85

    raw_hf_ep = str(cfg.get("hf_endpoint") or "").strip().rstrip("/")
    if raw_hf_ep and not (raw_hf_ep.startswith("http://") or raw_hf_ep.startswith("https://")):
        raw_hf_ep = "https://" + raw_hf_ep

    raw_disk = cfg.get("disk_required_gb")
    if raw_disk is None and isinstance(cfg.get("resource_plan"), dict):
        raw_disk = cfg["resource_plan"].get("disk_required_gb")
    if raw_disk is None and isinstance(cfg.get("vram_estimate_summary"), dict):
        raw_disk = cfg["vram_estimate_summary"].get("disk_required_gb")
    try:
        disk_required_gb = max(0.0, float(raw_disk or 0.0))
    except (TypeError, ValueError):
        disk_required_gb = 0.0

    return {
        **base,
        "hub_source": hub_source,
        "repo_id": repo_id,
        "served_model_name": served_name,
        "hub_token": hub_token,
        "hf_endpoint": raw_hf_ep,
        "disk_required_gb": round(disk_required_gb, 2),
        "file_url": str(cfg.get("file_url") or "").strip(),
        "gguf_filename": str(cfg.get("gguf_filename") or "").strip(),
        "is_single_file": bool(cfg.get("is_single_file", False)),
        "is_lora": bool(cfg.get("is_lora", False)),
        "base_model_repo": str(cfg.get("base_model_repo") or "").strip(),
        "lora_scale": round(lora_scale, 2),
        "lora_repo": str(cfg.get("lora_repo") or "").strip(),
        "lora_url": str(cfg.get("lora_url") or "").strip(),
        "base_model": str(cfg.get("base_model") or cfg.get("architecture") or "").strip(),
        "precision": str(cfg.get("precision") or cfg.get("quantization") or "auto").strip().lower(),
        "vram_limits": dict(limits),
        "raw_cfg": cfg,
    }


def _tunnel_snippet(**kwargs: Any) -> str:
    from colab2api.recipes import _build_cloudflared_tunnel_snippet

    return _build_cloudflared_tunnel_snippet(**kwargs)


# ---------------------------------------------------------------------------
# 1. Runtime: hub-llm-vllm (Port 8000, openai_http)
# ---------------------------------------------------------------------------


def _hub_vllm_setup_script(*, hub_source: str = "huggingface", quantization: str = "") -> str:
    extra_pkgs = []
    if hub_source == "modelscope":
        extra_pkgs.append("modelscope")
    if quantization in ("bitsandbytes", "int4", "int8", "nf4"):
        extra_pkgs.append("bitsandbytes")
    extra_str = (" " + " ".join(extra_pkgs)) if extra_pkgs else ""
    extra_repr = ascii(extra_str)
    return f"""import os
import subprocess
import sys

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
{_RUN_HELPER_SNIPPET}
print("=== Checking PyTorch & GPU for Hub vLLM ===", flush=True)
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name, "VRAM GB:", round(props.total_memory / (1024**3), 1), flush=True)

has_uv = subprocess.run("which uv", shell=True, capture_output=True).returncode == 0
extra_pkgs = {extra_repr}
if has_uv:
    print("Using installer: uv pip install --system (preserving Colab torch/CUDA)", flush=True)
    run(
        "uv pip install --system"
        " --upgrade-package huggingface_hub --upgrade-package hf_transfer"
        " vllm huggingface_hub hf_transfer psutil" + extra_pkgs
    )
else:
    print("Using installer: pip install -q --upgrade-strategy only-if-needed", flush=True)
    run(
        sys.executable
        + " -m pip install -q --upgrade-strategy only-if-needed"
        + " vllm huggingface_hub hf_transfer psutil" + extra_pkgs
    )
{_CLOUDFLARED_INSTALL_SNIPPET}
print("SETUP_HUB_VLLM_DONE", flush=True)
"""


def _hub_vllm_download_script(
    *,
    hub_source: str,
    repo_id: str,
    use_drive_cache: bool = False,
    hub_token: str = "",
    hf_endpoint: str = "",
    disk_required_gb: float = 0.0,
) -> str:
    source_repr = ascii(hub_source or "huggingface")
    model_repr = ascii(repo_id or "Qwen/Qwen2.5-7B-Instruct")
    use_drive_repr = repr(bool(use_drive_cache))
    token_repr = ascii(hub_token or "")
    hf_ep_repr = ascii(hf_endpoint or "")
    disk_req_val = round(max(0.0, float(disk_required_gb or 0.0)), 2)
    return f"""import os
import shutil
import subprocess
import time

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HUB_SOURCE = {source_repr}
MODEL_ID = {model_repr}
HUB_TOKEN = {token_repr}
HF_ENDPOINT = {hf_ep_repr}
DISK_REQUIRED_GB = {disk_req_val}
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    print("[hub-mirror] Using HF_ENDPOINT=" + HF_ENDPOINT, flush=True)
if HUB_TOKEN:
    os.environ["HF_TOKEN"] = HUB_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HUB_TOKEN
else:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

LOCAL_ROOT = "/content/hub_vllm_models"
USE_DRIVE_CACHE = {use_drive_repr}
DRIVE_MOUNT = "/content/drive/MyDrive"
DRIVE_CACHE_ROOT = os.path.join(DRIVE_MOUNT, "colab2api_cache", "hub-vllm")
DRIVE_READY = bool(USE_DRIVE_CACHE and os.path.isdir(DRIVE_MOUNT))

os.makedirs(LOCAL_ROOT, exist_ok=True)
slug = MODEL_ID.replace("/", "__").replace(":", "__")
local_repo = os.path.join(LOCAL_ROOT, slug)
drive_repo = os.path.join(DRIVE_CACHE_ROOT, slug)
{_SYNC_TREE_SNIPPET}
{_DISK_ENOSPC_HELPER_SNIPPET}
{_HF_SMART_IGNORE_SNIPPET}

t0 = time.time()
if os.path.isfile(os.path.join(local_repo, "config.json")):
    print("[SKIP existing] %s at %s" % (MODEL_ID, local_repo), flush=True)
elif DRIVE_READY and os.path.isfile(os.path.join(drive_repo, "config.json")):
    _check_disk_space_enospc(DISK_REQUIRED_GB)
    print("[DRIVE CACHE HIT] Staging %s -> %s ..." % (MODEL_ID, local_repo), flush=True)
    n_copied = _sync_tree(drive_repo, local_repo)
    print("[STAGED] %s (%d files in %.1fs)" % (MODEL_ID, n_copied, time.time() - t0), flush=True)
else:
    _check_disk_space_enospc(DISK_REQUIRED_GB)
    print("[DOWNLOADING] (%s) %s ..." % (HUB_SOURCE, MODEL_ID), flush=True)
    if HUB_SOURCE == "modelscope":
        from modelscope.hub.api import HubApi
        from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

        if HUB_TOKEN:
            HubApi().login(HUB_TOKEN)
        local_path = ms_snapshot_download(model_id=MODEL_ID, local_dir=local_repo)
    else:
        from huggingface_hub import snapshot_download

        ignore_pats = _compute_hf_ignore_patterns(
            MODEL_ID,
            token=HUB_TOKEN,
            is_diffusers=False,
            prefer_fp16=False,
        )
        local_path = snapshot_download(
            repo_id=MODEL_ID,
            local_dir=local_repo,
            token=(HUB_TOKEN if HUB_TOKEN else False),
            ignore_patterns=ignore_pats,
        )
    print("[OK] %s cached at %s in %.1fs" % (MODEL_ID, local_path, time.time() - t0), flush=True)
    cache_sub = os.path.join(local_repo, ".cache")
    if os.path.exists(cache_sub):
        shutil.rmtree(cache_sub, ignore_errors=True)
    if DRIVE_READY:
        try:
            os.makedirs(DRIVE_CACHE_ROOT, exist_ok=True)
            print("[DRIVE CACHE] Backing up %s to Google Drive ..." % MODEL_ID, flush=True)
            n_backed = _sync_tree(local_repo, drive_repo)
            print("[DRIVE CACHE] Synced %d files to %s" % (n_backed, drive_repo), flush=True)
        except Exception as exc:
            print("[DRIVE CACHE WARNING] Backup skipped: %s" % exc, flush=True)

r = subprocess.run("df -h /content", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("DOWNLOAD_HUB_VLLM_DONE", flush=True)
"""


def _hub_vllm_start_or_refresh_script(
    *,
    repo_id: str,
    served_model_name: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    dtype: str,
    quantization: str,
    enforce_eager: bool,
    tensor_parallel_size: int,
    cloudflared_token: str,
    custom_domain: str,
    auth_token: str,
    hub_token: str,
    hf_endpoint: str = "",
    refresh_only: bool = False,
) -> str:
    model_repr = ascii(repo_id or "Qwen/Qwen2.5-7B-Instruct")
    served_repr = ascii((served_model_name or "").strip() or (repo_id or "Qwen/Qwen2.5-7B-Instruct"))
    auth_token_repr = ascii(auth_token or "")
    hub_token_repr = ascii(hub_token or "")
    hf_ep_repr = ascii(hf_endpoint or "")
    dtype_repr = ascii(dtype or "auto")
    quant_repr = ascii(quantization or "")
    max_len = max(512, int(max_model_len or 8192))
    gpu_util = max(0.35, min(0.96, float(gpu_memory_utilization or 0.88)))
    tp_size = max(1, int(tensor_parallel_size or 1))
    eager_repr = repr(bool(enforce_eager))

    tunnel_block = _tunnel_snippet(
        port=8000,
        cf_log="/content/cloudflared_vllm.log",
        url_file="/content/vllm_public_url.txt",
        health_path="/v1/models",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker=("REFRESH_TUNNEL_DONE" if refresh_only else "START_HUB_VLLM_DONE"),
    )

    if refresh_only:
        launch_guard = """
def _is_vllm_healthy():
    try:
        headers = {"Authorization": "Bearer " + WORKER_TOKEN} if WORKER_TOKEN else {}
        req = urllib.request.Request("http://127.0.0.1:8000/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=4) as resp:
            return resp.status == 200
    except Exception:
        return False

if _is_vllm_healthy():
    print("Hub vLLM server is already healthy on 127.0.0.1:8000; keeping VRAM warm.", flush=True)
else:
    print("Hub vLLM server is not listening on 127.0.0.1:8000; booting engine ...", flush=True)
    _launch_vllm("a")
"""
    else:
        launch_guard = """
subprocess.run("pkill -f '[v]llm.entrypoints.openai.api_server' || true", shell=True)
subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(2)
_launch_vllm("w")
"""

    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.request

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

MODEL_ID = {model_repr}
SERVED_MODEL_NAME = {served_repr}
WORKER_TOKEN = {auth_token_repr}
HUB_TOKEN = {hub_token_repr}
HF_ENDPOINT = {hf_ep_repr}
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
MAX_MODEL_LEN = {max_len}
GPU_MEM_UTIL = {gpu_util}
DTYPE = {dtype_repr}
QUANTIZATION = {quant_repr}
ENFORCE_EAGER = {eager_repr}
TP_SIZE = {tp_size}
VLLM_LOG = "/content/vllm_server.log"
TOKEN_FILE = "/content/vllm_worker_token.txt"

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.isfile(TOKEN_FILE):
    if {repr(refresh_only)}:
        try:
            WORKER_TOKEN = open(TOKEN_FILE, "r", encoding="utf-8").read().strip()
        except OSError:
            pass
    else:
        try:
            os.unlink(TOKEN_FILE)
        except OSError:
            pass


def _detect_sm_major():
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return int(major), int(minor)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if out and "." in out.splitlines()[0]:
            p = out.splitlines()[0].strip().split(".")
            return int(p[0]), int(p[1])
    except Exception:
        pass
    return 8, 9


def _launch_vllm(log_mode):
    slug = MODEL_ID.replace("/", "__").replace(":", "__")
    local_repo = os.path.join("/content/hub_vllm_models", slug)
    model_arg = local_repo if os.path.isfile(os.path.join(local_repo, "config.json")) else MODEL_ID

    eff_dtype = DTYPE
    eff_quant = QUANTIZATION
    eff_eager = ENFORCE_EAGER
    sm_major, sm_minor = _detect_sm_major()
    if sm_major < 8:
        if eff_dtype.lower() in ("auto", "bfloat16", "bf16"):
            print(
                "[hub-vllm] Detected pre-Ampere GPU (sm_%d%d); forcing --dtype half instead of %s"
                % (sm_major, sm_minor, eff_dtype),
                flush=True,
            )
            eff_dtype = "half"
        if eff_quant.lower() == "fp8":
            print(
                "[hub-vllm] WARNING: sm_%d%d does not support native FP8; dropping --quantization fp8"
                % (sm_major, sm_minor),
                flush=True,
            )
            eff_quant = ""
        eff_eager = True

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--model",
        model_arg,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--dtype",
        eff_dtype,
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEM_UTIL),
        "--tensor-parallel-size",
        str(TP_SIZE),
        "--trust-remote-code",
    ]
    if eff_quant:
        cmd.extend(["--quantization", eff_quant])
        if eff_quant == "bitsandbytes":
            cmd.extend(["--load-format", "bitsandbytes"])
    if eff_eager:
        cmd.append("--enforce-eager")
    if WORKER_TOKEN:
        cmd.extend(["--api-key", WORKER_TOKEN])

    srv_env = os.environ.copy()
    if HF_ENDPOINT:
        srv_env["HF_ENDPOINT"] = HF_ENDPOINT
    if HUB_TOKEN:
        srv_env["HF_TOKEN"] = HUB_TOKEN
        srv_env["HUGGING_FACE_HUB_TOKEN"] = HUB_TOKEN
    else:
        srv_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    print("Starting Hub vLLM server: " + " ".join(cmd), flush=True)
    with open(VLLM_LOG, log_mode, encoding="utf-8") as log_f:
        subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=srv_env,
            start_new_session=True,
        )

    print("Waiting for http://127.0.0.1:8000/v1/models ...", flush=True)
    ok_local = False
    for _i in range(180):
        try:
            headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
            req = urllib.request.Request("http://127.0.0.1:8000/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=4) as resp:
                if resp.status == 200:
                    print("Local /v1/models:", resp.read().decode("utf-8")[:800], flush=True)
                    ok_local = True
                    break
        except Exception:
            if _i > 0 and _i % 10 == 0:
                print("  waiting for Hub vLLM engine (%ds)..." % (_i * 2), flush=True)
            time.sleep(2)
    if not ok_local:
        if os.path.exists(VLLM_LOG):
            print(open(VLLM_LOG, errors="replace").read()[-3000:], flush=True)
        raise RuntimeError("Hub vLLM OpenAI server failed to start")

{launch_guard}
{tunnel_block}
"""


# ---------------------------------------------------------------------------
# 2. Runtime: hub-llm-ollama (Ollama :11434 + FastAPI Bearer Proxy :8193)
# ---------------------------------------------------------------------------

HUB_OLLAMA_PROXY_SOURCE = '''"""Remote FastAPI Bearer Auth + Telemetry + SSE Proxy for Ollama (:8193 -> :11434)."""

import hmac
import json
import os
import subprocess
import time
from typing import Any, Dict, Optional

import httpx
import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
WORKER_AUTH_TOKEN = os.environ.get("COLAB2API_WORKER_TOKEN", "").strip()
OLLAMA_MODEL_NAME = os.environ.get("HUB_OLLAMA_MODEL", "").strip()
SERVED_MODEL_NAME = os.environ.get("HUB_SERVED_MODEL", OLLAMA_MODEL_NAME or "hub-llm-ollama").strip()
DEFAULT_NUM_CTX = max(512, int(os.environ.get("HUB_OLLAMA_NUM_CTX", "8192") or "8192"))
DEFAULT_NUM_PARALLEL = max(1, int(os.environ.get("HUB_OLLAMA_NUM_PARALLEL", "1") or "1"))

app = FastAPI(title="Colab2API Hub Ollama Proxy", version="3.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_queue_running = 0
_queue_pending = 0
_oom_count = 0
_last_oom_at: Optional[str] = None
_degraded_mode = False


def _active_limits_dict() -> Dict[str, Any]:
    return {
        "num_ctx": DEFAULT_NUM_CTX,
        "num_parallel": DEFAULT_NUM_PARALLEL,
        "max_loaded_models": 1,
    }


def _maybe_record_oom(status_code: int, body: bytes) -> None:
    global _oom_count, _last_oom_at, _degraded_mode
    if status_code < 500 or not body:
        return
    low = body.decode("utf-8", errors="ignore").lower()
    if any(tok in low for tok in ("out of memory", "cuda error", "oom", "not enough memory", "unable to allocate")):
        _oom_count += 1
        _last_oom_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _degraded_mode = True


@app.middleware("http")
async def _bearer_auth_guard(request: Request, call_next):
    if WORKER_AUTH_TOKEN and request.method != "OPTIONS":
        auth_header = request.headers.get("authorization", "")
        token_ok = False
        if auth_header.startswith("Bearer "):
            candidate = auth_header[7:].strip()
            token_ok = hmac.compare_digest(candidate, WORKER_AUTH_TOKEN)
        is_direct_local_health = (
            request.url.path == "/health"
            and request.method == "GET"
            and request.client is not None
            and request.client.host in ("127.0.0.1", "::1", "localhost")
            and not request.headers.get("cf-connecting-ip")
            and not request.headers.get("x-forwarded-for")
        )
        if not token_ok and not is_direct_local_health:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing worker bearer token"})
    return await call_next(request)


def _probe_gpu_devices():
    devices = []
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            devices.append(
                {
                    "name": "cuda:0 " + props.name,
                    "type": "cuda",
                    "vram_total": int(total_b),
                    "vram_free": int(free_b),
                }
            )
            return devices
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                devices.append(
                    {
                        "name": "cuda:0 " + parts[0],
                        "type": "cuda",
                        "vram_total": int(float(parts[1]) * 1024 * 1024),
                        "vram_free": int(float(parts[2]) * 1024 * 1024),
                    }
                )
    except Exception:
        pass
    return devices


def _resolve_ollama_model(req_model: Optional[str]) -> str:
    raw = (req_model or "").strip()
    if not raw or raw in (SERVED_MODEL_NAME, "hub-llm-ollama"):
        return OLLAMA_MODEL_NAME or raw
    return raw


@app.get("/health")
async def health():
    ollama_ready = False
    models = []
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.get(OLLAMA_BASE + "/api/tags")
            if r.status_code == 200:
                ollama_ready = True
                data = r.json()
                models = [m.get("name") for m in (data.get("models") or []) if isinstance(m, dict)]
    except Exception:
        pass
    return {
        "status": "ok" if ollama_ready else "degraded",
        "service": "hub-llm-ollama",
        "auth_enabled": bool(WORKER_AUTH_TOKEN),
        "ollama_ready": ollama_ready,
        "loaded_model": SERVED_MODEL_NAME,
        "ollama_model": OLLAMA_MODEL_NAME,
        "available_models": models,
        "num_ctx": DEFAULT_NUM_CTX,
        "num_parallel": DEFAULT_NUM_PARALLEL,
        "offload_mode": "auto",
        "oom_count": _oom_count,
        "last_oom_at": _last_oom_at,
        "degraded_mode": _degraded_mode,
        "active_limits": _active_limits_dict(),
        "queue_running": _queue_running,
        "queue_pending": _queue_pending,
    }


@app.get("/queue")
async def queue_info():
    return {
        "queue_running": [1] * _queue_running,
        "queue_pending": [1] * _queue_pending,
    }


@app.get("/system_stats")
async def system_stats():
    vm = psutil.virtual_memory()
    return {
        "system": {
            "service": "hub-llm-ollama",
            "ram_total": int(vm.total),
            "ram_free": int(vm.available),
        },
        "devices": _probe_gpu_devices(),
        "offload_mode": "auto",
        "oom_count": _oom_count,
        "last_oom_at": _last_oom_at,
        "degraded_mode": _degraded_mode,
        "active_limits": _active_limits_dict(),
        "queue_running": _queue_running,
        "queue_pending": _queue_pending,
    }


@app.get("/v1/models")
async def list_models():
    now_ts = int(time.time())
    items = []
    seen = set()
    if SERVED_MODEL_NAME:
        items.append({"id": SERVED_MODEL_NAME, "object": "model", "created": now_ts, "owned_by": "ollama"})
        seen.add(SERVED_MODEL_NAME)
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get(OLLAMA_BASE + "/v1/models")
            if r.status_code == 200:
                body = r.json()
                for entry in (body.get("data") or []):
                    mid = str(entry.get("id") or "")
                    if mid and mid not in seen:
                        seen.add(mid)
                        items.append(entry)
    except Exception:
        pass
    return {"object": "list", "data": items}


async def _proxy_openai_post(path: str, request: Request):
    global _queue_running
    raw_body = await request.body()
    try:
        payload: Dict[str, Any] = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    payload["model"] = _resolve_ollama_model(payload.get("model"))
    is_stream = bool(payload.get("stream", False))
    target_url = OLLAMA_BASE + path

    if is_stream:
        client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0))
        req = client.build_request("POST", target_url, json=payload)
        resp = await client.send(req, stream=True)
        if resp.status_code >= 400:
            err_body = await resp.aread()
            _maybe_record_oom(resp.status_code, err_body)
            await resp.aclose()
            await client.aclose()
            return Response(
                content=err_body,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )

        _queue_running += 1

        async def _stream_iter():
            global _queue_running
            try:
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        yield chunk
            finally:
                _queue_running = max(0, _queue_running - 1)
                await resp.aclose()
                await client.aclose()

        return StreamingResponse(
            _stream_iter(),
            status_code=resp.status_code,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    _queue_running += 1
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)) as client:
            resp = await client.post(target_url, json=payload)
            _maybe_record_oom(resp.status_code, resp.content)
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
    finally:
        _queue_running = max(0, _queue_running - 1)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await _proxy_openai_post("/v1/chat/completions", request)


@app.post("/v1/completions")
async def completions(request: Request):
    return await _proxy_openai_post("/v1/completions", request)


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    return await _proxy_openai_post("/v1/embeddings", request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8193, log_level="info")
'''


def _hub_ollama_setup_script(*, hub_source: str = "ollama") -> str:
    extra_pkgs = " modelscope" if hub_source == "modelscope" else ""
    extra_repr = ascii(extra_pkgs)
    return f"""import os
import shutil
import subprocess
import sys
import time

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
{_RUN_HELPER_SNIPPET}
print("=== Installing / verifying Ollama runtime ===", flush=True)


def _ensure_zstd():
    for attempt in range(1, 16):
        if shutil.which("zstd"):
            return
        apt_busy = (
            subprocess.run(
                "pgrep -x apt-get >/dev/null 2>&1 || pgrep -x dpkg >/dev/null 2>&1",
                shell=True,
            ).returncode
            == 0
        )
        if apt_busy:
            print(
                "[hub-ollama] Waiting for in-progress apt-get/dpkg lock (%d/15) ..." % attempt,
                flush=True,
            )
            time.sleep(5)
            continue
        run(
            "apt-get -o DPkg::Lock::Timeout=60 -o Acquire::Retries=3 update -qq"
            " && apt-get -o DPkg::Lock::Timeout=60 install -y -qq zstd pciutils",
            check=False,
        )
        if shutil.which("zstd"):
            return
        print("[hub-ollama] zstd not ready yet; retrying in 5s (%d/15) ..." % attempt, flush=True)
        time.sleep(5)
    if not shutil.which("zstd"):
        raise RuntimeError("zstd is required to install Ollama but could not be installed after waiting for apt lock")


def _ensure_ollama_installed():
    if shutil.which("ollama"):
        return
    for wait_idx in range(1, 19):
        if shutil.which("ollama"):
            return
        inst_busy = (
            subprocess.run(
                "pgrep -f '[o]llama.com/install.sh' >/dev/null 2>&1",
                shell=True,
            ).returncode
            == 0
        )
        if not inst_busy:
            break
        print(
            "[hub-ollama] Waiting for prior ollama install.sh to finish (%d/18) ..." % wait_idx,
            flush=True,
        )
        time.sleep(5)
    if shutil.which("ollama"):
        return
    _ensure_zstd()
    run("curl -fsSL https://ollama.com/install.sh | sh")


_ensure_ollama_installed()
run("ollama --version")
run("ls -la /usr/local/lib/ollama /usr/lib/ollama 2>/dev/null || true", check=False)

has_uv = subprocess.run("which uv", shell=True, capture_output=True).returncode == 0
extra_pkgs = {extra_repr}
if has_uv:
    print("Using installer: uv pip install --system (preserving Colab torch/CUDA)", flush=True)
    run(
        "uv pip install --system"
        " --upgrade-package huggingface_hub --upgrade-package hf_transfer"
        " fastapi uvicorn httpx huggingface_hub hf_transfer psutil" + extra_pkgs
    )
else:
    print("Using installer: pip install -q --upgrade-strategy only-if-needed", flush=True)
    run(
        sys.executable
        + " -m pip install -q --upgrade-strategy only-if-needed"
        + " fastapi uvicorn httpx huggingface_hub hf_transfer psutil" + extra_pkgs
    )
{_CLOUDFLARED_INSTALL_SNIPPET}
print("SETUP_HUB_OLLAMA_DONE", flush=True)
"""


def _ollama_daemon_helper_snippet(*, allow_restart: bool = False) -> str:
    restart_branch = (
        """    else:
        subprocess.run("pkill -f '[o]llama serve' || true", shell=True)
        time.sleep(1.5)"""
        if allow_restart
        else "    # Non-destructive mode: never kills an already-healthy Ollama daemon."
    )
    return f"""
def _detect_ollama_gpu_profile():
    gpu_name = ""
    compute_cap = 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if parts:
                gpu_name = parts[0]
            if len(parts) >= 2:
                try:
                    compute_cap = float(parts[1])
                except ValueError:
                    compute_cap = 0.0
    except Exception:
        pass
    name_low = gpu_name.lower()
    is_turing_or_older = bool(
        (compute_cap > 0.0 and compute_cap < 8.0)
        or any(k in name_low for k in ("t4", "p100", "v100", "k80", "p4", "m60"))
    )
    lib_dirs = []
    has_cuda_v12 = False
    for base_dir in ("/usr/local/lib/ollama", "/usr/lib/ollama"):
        if os.path.isdir(base_dir):
            try:
                entries = sorted(os.listdir(base_dir))
                lib_dirs.append(base_dir + ":" + ",".join(entries))
                if "cuda_v12" in entries:
                    has_cuda_v12 = True
            except OSError:
                pass
    return {{
        "gpu_name": gpu_name,
        "compute_cap": compute_cap,
        "is_turing_or_older": is_turing_or_older,
        "has_cuda_v12": has_cuda_v12,
        "lib_dirs": lib_dirs,
    }}


def _build_ollama_env(profile, *, force_safe=False):
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    env["OLLAMA_NUM_PARALLEL"] = str(NUM_PARALLEL)
    env["OLLAMA_CONTEXT_LENGTH"] = str(NUM_CTX)
    env["OLLAMA_KEEP_ALIVE"] = "30m"
    env["OLLAMA_VULKAN"] = "0"
    if profile.get("is_turing_or_older") or force_safe:
        # Turing (Tesla T4 sm_75) deadlocks in Ollama 0.40+ flash_attn=auto warmup.
        env["OLLAMA_FLASH_ATTENTION"] = "0"
        env["OLLAMA_KV_CACHE_TYPE"] = "f16"
        if profile.get("has_cuda_v12"):
            env["OLLAMA_LLM_LIBRARY"] = "cuda_v12"
    if force_safe:
        env["OLLAMA_NEW_ENGINE"] = "0"
    return env


def _ensure_ollama_daemon(*, force_restart=False, force_safe=False, log_path="/content/ollama_daemon.log"):
    if not force_restart:
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
                if r.status == 200:
                    print("Ollama daemon is already healthy on 127.0.0.1:11434.", flush=True)
                    return
        except Exception:
            pass
{restart_branch}

    profile = _detect_ollama_gpu_profile()
    env = _build_ollama_env(profile, force_safe=force_safe)
    print(
        "[hub-ollama] Starting ollama serve (gpu=%s cc=%.1f turing=%s fa=%s vulkan=%s lib=%s new_engine=%s libs=%s)"
        % (
            profile.get("gpu_name") or "none",
            profile.get("compute_cap") or 0.0,
            profile.get("is_turing_or_older"),
            env.get("OLLAMA_FLASH_ATTENTION", "auto"),
            env.get("OLLAMA_VULKAN", "auto"),
            env.get("OLLAMA_LLM_LIBRARY", "auto"),
            env.get("OLLAMA_NEW_ENGINE", "auto"),
            " ".join(profile.get("lib_dirs") or ["none"]),
        ),
        flush=True,
    )
    log_mode = "w" if force_restart else "a"
    with open(log_path, log_mode, encoding="utf-8") as log_f:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    for _ in range(40):
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
                if r.status == 200:
                    print("Ollama daemon listening on 127.0.0.1:11434", flush=True)
                    return
        except Exception:
            time.sleep(1)
    if os.path.exists(log_path):
        print(open(log_path, errors="replace").read()[-2500:], flush=True)
    raise RuntimeError("Ollama daemon failed to start on 127.0.0.1:11434")
"""


def _hub_ollama_download_script(
    *,
    hub_source: str,
    repo_id: str,
    served_model_name: str,
    gguf_filename: str = "",
    file_url: str = "",
    num_ctx: int = 8192,
    num_parallel: int = 1,
    use_drive_cache: bool = False,
    hub_token: str = "",
    hf_endpoint: str = "",
    disk_required_gb: float = 0.0,
) -> str:
    source_repr = ascii(hub_source or "ollama")
    repo_repr = ascii(repo_id or "qwen3:8b")
    served_repr = ascii(served_model_name or repo_id or "qwen3:8b")
    gguf_repr = ascii(gguf_filename or "")
    file_url_repr = ascii(file_url or "")
    token_repr = ascii(hub_token or "")
    hf_ep_repr = ascii(hf_endpoint or "")
    disk_req_val = round(max(0.0, float(disk_required_gb or 0.0)), 2)
    use_drive_repr = repr(bool(use_drive_cache))
    ctx_val = max(512, int(num_ctx or 8192))
    par_val = max(1, int(num_parallel or 1))
    return f"""import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.request

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HUB_SOURCE = {source_repr}
REPO_ID = {repo_repr}
SERVED_MODEL = {served_repr}
GGUF_FILENAME = {gguf_repr}
FILE_URL = {file_url_repr}
HUB_TOKEN = {token_repr}
HF_ENDPOINT = {hf_ep_repr}
DISK_REQUIRED_GB = {disk_req_val}
NUM_CTX = {ctx_val}
NUM_PARALLEL = {par_val}
USE_DRIVE_CACHE = {use_drive_repr}

if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    print("[hub-mirror] Using HF_ENDPOINT=" + HF_ENDPOINT, flush=True)
if HUB_TOKEN:
    os.environ["HF_TOKEN"] = HUB_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HUB_TOKEN
else:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
{_RUN_HELPER_SNIPPET}
{_DISK_ENOSPC_HELPER_SNIPPET}
{_ollama_daemon_helper_snippet(allow_restart=False)}

_ensure_ollama_daemon()

OLLAMA_TAG_FILE = "/content/hub_ollama_model_tag.txt"
t0 = time.time()

if HUB_SOURCE == "ollama" and not GGUF_FILENAME and not FILE_URL:
    ollama_tag = REPO_ID
    _check_disk_space_enospc(DISK_REQUIRED_GB)
    print("[OLLAMA PULL] " + ollama_tag, flush=True)
    run("ollama pull " + shlex.quote(ollama_tag))
else:
    models_dir = "/content/hub_ollama_models"
    os.makedirs(models_dir, exist_ok=True)
    drive_mount = "/content/drive/MyDrive"
    drive_cache = os.path.join(drive_mount, "colab2api_cache", "hub-ollama")
    drive_ready = bool(USE_DRIVE_CACHE and os.path.isdir(drive_mount))
    gguf_local = ""

    if HUB_SOURCE == "modelscope":
        _check_disk_space_enospc(DISK_REQUIRED_GB)
        from modelscope.hub.api import HubApi
        from modelscope.hub.file_download import model_file_download
        from modelscope.hub.snapshot_download import snapshot_download as ms_snap

        if HUB_TOKEN:
            HubApi().login(HUB_TOKEN)
        if GGUF_FILENAME:
            gguf_local = model_file_download(model_id=REPO_ID, file_path=GGUF_FILENAME, local_dir=models_dir)
        else:
            d = ms_snap(model_id=REPO_ID, local_dir=os.path.join(models_dir, REPO_ID.replace("/", "__")), allow_patterns=["*.gguf"])
            for cur, _, fs in os.walk(d):
                for fn in sorted(fs):
                    if fn.lower().endswith(".gguf") and "mmproj" not in fn.lower():
                        gguf_local = os.path.join(cur, fn)
                        break
    elif HUB_SOURCE == "huggingface":
        from huggingface_hub import HfApi, hf_hub_download

        target_file = GGUF_FILENAME
        if not target_file:
            api = HfApi(token=(HUB_TOKEN if HUB_TOKEN else False))
            repo_files = [f for f in api.list_repo_files(repo_id=REPO_ID) if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
            for pref in ("q4_k_m", "q4_0", "q5_k_m", "q8_0"):
                m = [f for f in repo_files if pref in f.lower()]
                if m:
                    target_file = m[0]
                    break
            if not target_file and repo_files:
                target_file = repo_files[0]
        if not target_file:
            raise RuntimeError("No .gguf file found in repo: " + REPO_ID)
        fname_base = os.path.basename(target_file)
        dst = os.path.join(models_dir, fname_base)
        drive_dst = os.path.join(drive_cache, fname_base)
        if os.path.isfile(dst) and os.path.getsize(dst) > 10_000_000:
            gguf_local = dst
            print("[SKIP existing] " + dst, flush=True)
        elif drive_ready and os.path.isfile(drive_dst) and os.path.getsize(drive_dst) > 10_000_000:
            _check_disk_space_enospc(DISK_REQUIRED_GB)
            print("[DRIVE CACHE HIT] Staging " + fname_base, flush=True)
            shutil.copy2(drive_dst, dst + ".staging")
            os.replace(dst + ".staging", dst)
            gguf_local = dst
        else:
            _check_disk_space_enospc(DISK_REQUIRED_GB)
            print("[DOWNLOADING GGUF] %s / %s ..." % (REPO_ID, target_file), flush=True)
            gguf_local = hf_hub_download(
                repo_id=REPO_ID,
                filename=target_file,
                local_dir=models_dir,
                token=(HUB_TOKEN if HUB_TOKEN else False),
            )
            if drive_ready and os.path.isfile(gguf_local):
                try:
                    os.makedirs(drive_cache, exist_ok=True)
                    shutil.copy2(gguf_local, drive_dst + ".part")
                    os.replace(drive_dst + ".part", drive_dst)
                except Exception as exc:
                    print("[DRIVE CACHE WARNING] " + str(exc), flush=True)
    elif FILE_URL:
        fname = os.path.basename(FILE_URL.split("?", 1)[0]) or "model.gguf"
        gguf_local = os.path.join(models_dir, fname)
        if not os.path.isfile(gguf_local):
            _check_disk_space_enospc(DISK_REQUIRED_GB)
            tmp_f = gguf_local + ".part"
            req = urllib.request.Request(FILE_URL, headers=({{"Authorization": "Bearer " + HUB_TOKEN}} if HUB_TOKEN else {{}}))
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp_f, "wb") as out_f:
                shutil.copyfileobj(r, out_f)
            os.replace(tmp_f, gguf_local)

    if not gguf_local or not os.path.isfile(gguf_local):
        raise RuntimeError("Failed to prepare GGUF file for Ollama import")

    safe_tag = re.sub(r"[^a-z0-9._-]+", "-", SERVED_MODEL.lower()).strip("-") or "hub-gguf"
    ollama_tag = safe_tag + ":latest"
    modelfile_path = "/content/HubModelfile"
    with open(modelfile_path, "w", encoding="utf-8") as mf:
        mf.write("FROM " + gguf_local + "\\n")
        mf.write("PARAMETER num_ctx " + str(NUM_CTX) + "\\n")
    print("[OLLAMA CREATE] %s from %s ..." % (ollama_tag, gguf_local), flush=True)
    run("ollama create " + shlex.quote(ollama_tag) + " -f " + shlex.quote(modelfile_path))

with open(OLLAMA_TAG_FILE, "w", encoding="utf-8") as tf:
    tf.write(ollama_tag + "\\n")

print("Hub Ollama model ready (%s) in %.1fs" % (ollama_tag, time.time() - t0), flush=True)
print("DOWNLOAD_HUB_OLLAMA_DONE", flush=True)
"""


def _hub_ollama_start_or_refresh_script(
    *,
    repo_id: str,
    served_model_name: str,
    num_ctx: int = 8192,
    num_parallel: int = 1,
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hf_endpoint: str = "",
    refresh_only: bool = False,
) -> str:
    proxy_repr = ascii(HUB_OLLAMA_PROXY_SOURCE)
    repo_repr = ascii(repo_id or "qwen3:8b")
    served_repr = ascii(served_model_name or repo_id or "qwen3:8b")
    auth_token_repr = ascii(auth_token or "")
    hf_ep_repr = ascii(hf_endpoint or "")
    ctx_val = max(512, int(num_ctx or 8192))
    par_val = max(1, int(num_parallel or 1))

    tunnel_block = _tunnel_snippet(
        port=8193,
        cf_log="/content/cloudflared_ollama.log",
        url_file="/content/ollama_public_url.txt",
        health_path="/health",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker=("REFRESH_TUNNEL_DONE" if refresh_only else "START_HUB_OLLAMA_DONE"),
    )

    if refresh_only:
        restart_proxy_block = """
_ensure_ollama_daemon(force_restart=False, force_safe=False, log_path=OLLAMA_LOG)
if _is_proxy_healthy():
    print("Hub Ollama proxy is already healthy on 127.0.0.1:8193; keeping VRAM warm.", flush=True)
else:
    print("Hub Ollama proxy is not listening on 127.0.0.1:8193; starting proxy ...", flush=True)
    _start_proxy("a")
"""
    else:
        restart_proxy_block = """
_ensure_ollama_daemon(force_restart=True, force_safe=False, log_path=OLLAMA_LOG)
_prewarm_ollama_model()
subprocess.run("pkill -f '[h]ub_ollama_proxy.py' || true", shell=True)
subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(1.5)
_start_proxy("w")
"""

    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.request

PROXY_PATH = "/content/hub_ollama_proxy.py"
PROXY_LOG = "/content/hub_ollama_proxy.log"
OLLAMA_LOG = "/content/ollama_daemon.log"
TOKEN_FILE = "/content/ollama_worker_token.txt"
TAG_FILE = "/content/hub_ollama_model_tag.txt"
WORKER_TOKEN = {auth_token_repr}
HF_ENDPOINT = {hf_ep_repr}
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
SERVED_MODEL = {served_repr}
DEFAULT_OLLAMA_MODEL = {repo_repr}
NUM_CTX = {ctx_val}
NUM_PARALLEL = {par_val}

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.isfile(TOKEN_FILE):
    if {repr(refresh_only)}:
        try:
            WORKER_TOKEN = open(TOKEN_FILE, "r", encoding="utf-8").read().strip()
        except OSError:
            pass
    else:
        try:
            os.unlink(TOKEN_FILE)
        except OSError:
            pass

OLLAMA_MODEL = DEFAULT_OLLAMA_MODEL
if os.path.isfile(TAG_FILE):
    try:
        t_val = open(TAG_FILE, "r", encoding="utf-8").read().strip()
        if t_val:
            OLLAMA_MODEL = t_val
    except OSError:
        pass
{_ollama_daemon_helper_snippet(allow_restart=not refresh_only)}


def _call_prewarm_once(timeout_sec=50):
    payload = json.dumps(
        {{
            "model": OLLAMA_MODEL,
            "prompt": "hi",
            "stream": False,
            "keep_alive": "30m",
            "options": {{"num_predict": 1, "num_ctx": NUM_CTX}},
        }}
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, round(time.time() - t0, 2), body


def _prewarm_ollama_model():
    print("[hub-ollama] Pre-warming %s (1 token, num_ctx=%d) ..." % (OLLAMA_MODEL, NUM_CTX), flush=True)
    try:
        st, dt, body = _call_prewarm_once(timeout_sec=50)
        if st == 200:
            print("[hub-ollama] Pre-warm OK in %.2fs: %s" % (dt, body[:200]), flush=True)
            return
        raise RuntimeError("Pre-warm HTTP %s: %s" % (st, body[:300]))
    except Exception as exc1:
        print("[hub-ollama] Pre-warm attempt 1 failed (%s); dumping diagnostics and retrying safe mode ..." % exc1, flush=True)
        if os.path.exists(OLLAMA_LOG):
            print("--- /content/ollama_daemon.log (tail) ---\\n" + open(OLLAMA_LOG, errors="replace").read()[-2500:], flush=True)
        subprocess.run("nvidia-smi || true", shell=True)
        _ensure_ollama_daemon(force_restart=True, force_safe=True, log_path=OLLAMA_LOG)
        try:
            st2, dt2, body2 = _call_prewarm_once(timeout_sec=50)
            if st2 == 200:
                print("[hub-ollama] Pre-warm safe-mode retry OK in %.2fs: %s" % (dt2, body2[:200]), flush=True)
                return
            raise RuntimeError("Pre-warm safe-mode HTTP %s: %s" % (st2, body2[:300]))
        except Exception as exc2:
            if os.path.exists(OLLAMA_LOG):
                print("--- /content/ollama_daemon.log (safe retry tail) ---\\n" + open(OLLAMA_LOG, errors="replace").read()[-2500:], flush=True)
            raise RuntimeError("Ollama model pre-warm failed after safe-mode retry: %s" % exc2)


def _is_proxy_healthy():
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8193/health", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def _start_proxy(log_mode):
    with open(PROXY_PATH, "w", encoding="utf-8") as f:
        f.write({proxy_repr})
    srv_env = os.environ.copy()
    srv_env["OLLAMA_BASE_URL"] = "http://127.0.0.1:11434"
    srv_env["HUB_OLLAMA_MODEL"] = OLLAMA_MODEL
    srv_env["HUB_SERVED_MODEL"] = SERVED_MODEL
    srv_env["HUB_OLLAMA_NUM_CTX"] = str(NUM_CTX)
    srv_env["HUB_OLLAMA_NUM_PARALLEL"] = str(NUM_PARALLEL)
    if HF_ENDPOINT:
        srv_env["HF_ENDPOINT"] = HF_ENDPOINT
    if WORKER_TOKEN:
        srv_env["COLAB2API_WORKER_TOKEN"] = WORKER_TOKEN
    with open(PROXY_LOG, log_mode, encoding="utf-8") as log_f:
        subprocess.Popen(
            [sys.executable, PROXY_PATH],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=srv_env,
            start_new_session=True,
        )
    ok_local = False
    for _ in range(45):
        if _is_proxy_healthy():
            ok_local = True
            break
        time.sleep(1.5)
    if not ok_local:
        if os.path.exists(PROXY_LOG):
            print(open(PROXY_LOG, errors="replace").read()[-3000:], flush=True)
        raise RuntimeError("Hub Ollama proxy server failed to start on 127.0.0.1:8193")


{restart_proxy_block}
{tunnel_block}
"""


# ---------------------------------------------------------------------------
# 3. Runtime: hub-image-diffusers (Port 8191, qwen_http compatible)
# ---------------------------------------------------------------------------

HUB_IMAGE_SERVER_SOURCE = '''"""Remote FastAPI + Diffusers universal image worker for Model Hub (:8191)."""

import asyncio
import base64
from contextlib import asynccontextmanager
import gc
import hmac
import inspect
import io
import os
import random
import time
from typing import Any, Dict, List, Optional

import psutil
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

WORKER_AUTH_TOKEN = os.environ.get("COLAB2API_WORKER_TOKEN", "").strip()
MODEL_SOURCE = os.environ.get("HUB_IMAGE_MODEL_SOURCE", "").strip()
SERVED_MODEL = os.environ.get("HUB_SERVED_MODEL", MODEL_SOURCE or "hub-image-diffusers").strip()
BASE_MODEL_HINT = os.environ.get("HUB_BASE_MODEL_HINT", "").strip().lower()
BASE_MODEL_REPO = os.environ.get("HUB_BASE_MODEL_REPO", "").strip()
LORA_PATH = os.environ.get("HUB_LORA_PATH", "").strip()
LORA_SCALE = max(0.05, min(2.0, float(os.environ.get("HUB_LORA_SCALE", "0.85") or "0.85")))
OFFLOAD_PREF = os.environ.get("HUB_OFFLOAD_MODE", "auto").strip().lower()
MAX_WIDTH = max(256, min(2048, int(os.environ.get("HUB_MAX_WIDTH", "1024") or "1024")))
MAX_HEIGHT = max(256, min(2048, int(os.environ.get("HUB_MAX_HEIGHT", "1024") or "1024")))
ENABLE_VAE_TILING = os.environ.get("HUB_VAE_TILING", "1") == "1"
ENABLE_VAE_SLICING = os.environ.get("HUB_VAE_SLICING", "1") == "1"
DTYPE_PREF = os.environ.get("HUB_DTYPE", "auto").strip().lower()

_pipe_lock = asyncio.Lock()
_pipe: Any = None
_img2img_pipe: Any = None
_pipe_offload_mode: str = "none"
_lora_loaded: bool = False
_lora_fused: bool = False
_prewarming: bool = False
_queue_running = 0
_queue_pending = 0
_active_max_width = MAX_WIDTH
_active_max_height = MAX_HEIGHT
_oom_count = 0
_last_oom_at: Optional[str] = None
_degraded_mode: bool = False


def _active_limits_dict() -> Dict[str, Any]:
    return {
        "offload_mode": _pipe_offload_mode,
        "max_width": _active_max_width,
        "max_height": _active_max_height,
        "vae_tiling": ENABLE_VAE_TILING,
        "vae_slicing": ENABLE_VAE_SLICING,
    }


def _get_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def _select_torch_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    major, minor = torch.cuda.get_device_capability(0)
    if major < 8:
        print(
            "[hub-image] Detected pre-Ampere GPU (sm_%d%d); forcing torch.float16 for T4 safety"
            % (major, minor),
            flush=True,
        )
        return torch.float16
    if DTYPE_PREF == "float16":
        return torch.float16
    if DTYPE_PREF == "bfloat16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _apply_offload_and_vae(pipe: Any, mode: str) -> str:
    if not torch.cuda.is_available():
        return "cpu"
    vram_gb = _get_vram_gb()
    chosen = mode
    if chosen == "auto":
        chosen = "none" if vram_gb >= 44.0 else "model"

    actual = "cuda"
    if chosen == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload()
        actual = "sequential"
    elif chosen == "model" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
        actual = "model"
    else:
        pipe = pipe.to("cuda")
        actual = "cuda"

    if ENABLE_VAE_TILING and hasattr(pipe, "enable_vae_tiling"):
        try:
            pipe.enable_vae_tiling()
        except Exception:
            pass
    if ENABLE_VAE_SLICING and hasattr(pipe, "enable_vae_slicing"):
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass
    return actual


def _load_single_file_pipeline(filepath: str, dtype):
    import diffusers

    hint = (BASE_MODEL_HINT + " " + os.path.basename(filepath)).lower()
    order = []
    if "flux" in hint:
        order = ["FluxPipeline", "StableDiffusionXLPipeline", "StableDiffusionPipeline"]
    elif "sd3" in hint:
        order = ["StableDiffusion3Pipeline", "StableDiffusionXLPipeline", "StableDiffusionPipeline"]
    elif any(k in hint for k in ("sd1.5", "sd 1.5", "sd_1.5", "v1-5")):
        order = ["StableDiffusionPipeline", "StableDiffusionXLPipeline"]
    else:
        order = ["StableDiffusionXLPipeline", "StableDiffusionPipeline", "FluxPipeline", "StableDiffusion3Pipeline"]

    last_exc = None
    for cls_name in order:
        cls = getattr(diffusers, cls_name, None)
        if cls is None or not hasattr(cls, "from_single_file"):
            continue
        try:
            print("[hub-image] Trying %s.from_single_file(%s) ..." % (cls_name, filepath), flush=True)
            return cls.from_single_file(filepath, torch_dtype=dtype)
        except Exception as exc:
            last_exc = exc
            print("[hub-image] %s failed: %s" % (cls_name, exc), flush=True)
    raise RuntimeError("Failed to load single-file checkpoint %s: %s" % (filepath, last_exc))


def _prefer_fp16_variant(src_dir: str, dtype) -> bool:
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if not src_dir or not os.path.isdir(src_dir):
        return False
    has_fp16 = False
    for _cur, _dirs, _files in os.walk(src_dir):
        fset = set(_files)
        for fn in _files:
            if fn.endswith(".fp16.safetensors"):
                has_fp16 = True
                fp32_sibling = fn[: -len(".fp16.safetensors")] + ".safetensors"
                if fp32_sibling not in fset:
                    return True
    return has_fp16


def _load_pipeline_sync(*, force_offload: Optional[str] = None) -> Any:
    global _pipe, _img2img_pipe, _pipe_offload_mode, _lora_loaded, _lora_fused
    target_mode = force_offload or OFFLOAD_PREF
    if _pipe is not None and (force_offload is None or _pipe_offload_mode == force_offload):
        return _pipe

    if _pipe is not None:
        del _pipe
        _pipe = None
        _img2img_pipe = None
        _pipe_offload_mode = "none"
        _lora_loaded = False
        _lora_fused = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    import diffusers

    dtype = _select_torch_dtype()
    src = MODEL_SOURCE
    if not src:
        raise RuntimeError("HUB_IMAGE_MODEL_SOURCE is not configured")

    if os.path.isfile(src):
        pipe = _load_single_file_pipeline(src, dtype)
    else:
        use_fp16_var = _prefer_fp16_variant(src, dtype)
        print(
            "[hub-image] Loading Diffusers pipeline from %s (dtype=%s, prefer_fp16_variant=%s) ..."
            % (src, dtype, use_fp16_var),
            flush=True,
        )
        load_order = [True, False] if use_fp16_var else [False, True]
        pipe = None
        last_exc = None
        for try_fp16 in load_order:
            try:
                kw: Dict[str, Any] = {"torch_dtype": dtype}
                if try_fp16:
                    kw["variant"] = "fp16"
                pipe = diffusers.DiffusionPipeline.from_pretrained(src, **kw)
                break
            except Exception as exc:
                last_exc = exc
        if pipe is None:
            print("[hub-image] DiffusionPipeline fallback after %s" % last_exc, flush=True)
            if use_fp16_var:
                try:
                    pipe = diffusers.AutoPipelineForText2Image.from_pretrained(src, torch_dtype=dtype, variant="fp16")
                except Exception:
                    pipe = diffusers.AutoPipelineForText2Image.from_pretrained(src, torch_dtype=dtype)
            else:
                pipe = diffusers.AutoPipelineForText2Image.from_pretrained(src, torch_dtype=dtype)

    if LORA_PATH and os.path.exists(LORA_PATH) and hasattr(pipe, "load_lora_weights"):
        try:
            print("[hub-image] Attaching LoRA weights: %s (scale=%.2f)" % (LORA_PATH, LORA_SCALE), flush=True)
            try:
                pipe.load_lora_weights(LORA_PATH, adapter_name="hub_lora")
                if hasattr(pipe, "set_adapters"):
                    pipe.set_adapters(["hub_lora"], adapter_weights=[LORA_SCALE])
            except TypeError:
                pipe.load_lora_weights(LORA_PATH)
            _lora_loaded = True
            if hasattr(pipe, "fuse_lora"):
                try:
                    pipe.fuse_lora(lora_scale=LORA_SCALE)
                    _lora_fused = True
                except Exception:
                    _lora_fused = False
        except Exception as exc:
            print("[hub-image] LoRA load warning: " + str(exc), flush=True)

    vae = getattr(pipe, "vae", None)
    vae_cfg = getattr(vae, "config", None)
    if dtype == torch.float16 and vae_cfg is not None and hasattr(vae_cfg, "force_upcast"):
        if not bool(getattr(vae_cfg, "force_upcast", False)):
            try:
                if hasattr(vae, "register_to_config"):
                    vae.register_to_config(force_upcast=True)
                else:
                    vae_cfg.force_upcast = True
                print("[hub-image] Enabled vae.config.force_upcast=True for fp16 VAE safety", flush=True)
            except Exception as exc:
                print("[hub-image] vae force_upcast warning: " + str(exc), flush=True)
        else:
            print("[hub-image] Preserving fp16 VAE with native vae.config.force_upcast=True", flush=True)

    _pipe_offload_mode = _apply_offload_and_vae(pipe, target_mode)
    _pipe = pipe
    print(
        "[hub-image] Pipeline ready: %s (mode=%s, lora=%s, scale=%.2f)"
        % (SERVED_MODEL, _pipe_offload_mode, _lora_loaded, LORA_SCALE),
        flush=True,
    )
    return _pipe


def _handle_oom_self_heal(cur_w: int, cur_h: int):
    global _oom_count, _last_oom_at, _degraded_mode, _active_max_width, _active_max_height, _img2img_pipe
    _oom_count += 1
    _last_oom_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _degraded_mode = True
    _img2img_pipe = None

    next_offload = "sequential"
    if _pipe_offload_mode == "cuda" and _get_vram_gb() >= 40.0:
        next_offload = "model"
    elif _pipe_offload_mode != "sequential":
        next_offload = "sequential"

    shrunk_cap_w = max(512, int(round((_active_max_width * 0.75) / 16) * 16))
    shrunk_cap_h = max(512, int(round((_active_max_height * 0.75) / 16) * 16))
    _active_max_width = min(_active_max_width, shrunk_cap_w)
    _active_max_height = min(_active_max_height, shrunk_cap_h)

    retry_w = _clamp_dim(min(cur_w, max(512, int(cur_w * 0.75))), _active_max_width)
    retry_h = _clamp_dim(min(cur_h, max(512, int(cur_h * 0.75))), _active_max_height)

    print(
        "[hub-image] CUDA OOM #%d in %s mode -> self-healing (offload=%s, active_cap=%dx%d, retry=%dx%d)"
        % (_oom_count, _pipe_offload_mode, next_offload, _active_max_width, _active_max_height, retry_w, retry_h),
        flush=True,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if _pipe_offload_mode != next_offload:
        pipe = _load_pipeline_sync(force_offload=next_offload)
    else:
        pipe = _load_pipeline_sync()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pipe, retry_w, retry_h


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.environ.get("PREWARM_HUB_IMAGE", "1") == "1" and MODEL_SOURCE:
        async def _bg_prewarm():
            global _prewarming
            _prewarming = True
            try:
                async with _pipe_lock:
                    await asyncio.to_thread(_load_pipeline_sync)
            except Exception as exc:
                print("[hub-image] Background prewarm warning:", exc, flush=True)
            finally:
                _prewarming = False

        asyncio.create_task(_bg_prewarm())
    yield


app = FastAPI(title="Colab2API Hub Image Diffusers Worker", version="3.2.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _bearer_auth_guard(request: Request, call_next):
    if WORKER_AUTH_TOKEN and request.method != "OPTIONS":
        auth_header = request.headers.get("authorization", "")
        token_ok = False
        if auth_header.startswith("Bearer "):
            candidate = auth_header[7:].strip()
            token_ok = hmac.compare_digest(candidate, WORKER_AUTH_TOKEN)
        is_direct_local_health = (
            request.url.path == "/health"
            and request.method == "GET"
            and request.client is not None
            and request.client.host in ("127.0.0.1", "::1", "localhost")
            and not request.headers.get("cf-connecting-ip")
            and not request.headers.get("x-forwarded-for")
        )
        if not token_ok and not is_direct_local_health:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing worker bearer token"})
    return await call_next(request)


def _clamp_dim(val: int, cap: int) -> int:
    c = max(256, min(cap, int(val)))
    return max(256, int(round(c / 16) * 16))


def _invoke_pipe(pipe: Any, raw_kwargs: Dict[str, Any], *, steps: Optional[int], cfg: Optional[float]):
    try:
        params = inspect.signature(pipe.__call__).parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except Exception:
        params = {}
        accepts_var_kw = True

    kwargs: Dict[str, Any] = {}
    for k, v in raw_kwargs.items():
        if v is None:
            continue
        if accepts_var_kw or k in params:
            kwargs[k] = v
    if steps is not None and (accepts_var_kw or "num_inference_steps" in params):
        kwargs["num_inference_steps"] = max(1, min(100, int(steps)))
    if cfg is not None:
        if "true_cfg_scale" in params:
            kwargs["true_cfg_scale"] = float(cfg)
        elif accepts_var_kw or "guidance_scale" in params:
            kwargs["guidance_scale"] = float(cfg)
    if _lora_loaded and not _lora_fused and (accepts_var_kw or "cross_attention_kwargs" in params):
        kwargs["cross_attention_kwargs"] = {"scale": LORA_SCALE}
    return pipe(**kwargs)


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_pil(data: str) -> Image.Image:
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGB")


class GenerateRequest(BaseModel):
    prompt: str
    model: str = SERVED_MODEL
    width: int = MAX_WIDTH
    height: int = MAX_HEIGHT
    steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    guidance_scale: Optional[float] = None
    seed: int = -1
    n: int = 1
    negative_prompt: str = ""


class EditRequest(BaseModel):
    prompt: str
    images_b64: List[str] = Field(default_factory=list)
    model: str = SERVED_MODEL
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    guidance_scale: Optional[float] = None
    strength: float = 0.75
    seed: int = -1
    n: int = 1


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "hub-image-diffusers",
        "auth_enabled": bool(WORKER_AUTH_TOKEN),
        "loaded_model": SERVED_MODEL if _pipe is not None else None,
        "base_model_repo": BASE_MODEL_REPO or None,
        "lora_loaded": _lora_loaded,
        "lora_scale": LORA_SCALE if _lora_loaded else None,
        "prewarming": _prewarming,
        "offload_mode": _pipe_offload_mode,
        "max_width": _active_max_width,
        "max_height": _active_max_height,
        "configured_max_width": MAX_WIDTH,
        "configured_max_height": MAX_HEIGHT,
        "oom_count": _oom_count,
        "last_oom_at": _last_oom_at,
        "degraded_mode": _degraded_mode,
        "active_limits": _active_limits_dict(),
        "cuda": torch.cuda.is_available(),
        "queue_running": _queue_running,
        "queue_pending": _queue_pending,
    }


@app.get("/queue")
async def queue_info():
    return {
        "queue_running": [1] * _queue_running,
        "queue_pending": [1] * _queue_pending,
    }


@app.get("/system_stats")
async def system_stats():
    vm = psutil.virtual_memory()
    devices = []
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        devices.append(
            {
                "name": "cuda:0 " + props.name,
                "type": "cuda",
                "vram_total": int(total_b),
                "vram_free": int(free_b),
            }
        )
    return {
        "system": {
            "service": "hub-image-diffusers",
            "pytorch_version": torch.__version__,
            "ram_total": int(vm.total),
            "ram_free": int(vm.available),
        },
        "devices": devices,
        "offload_mode": _pipe_offload_mode,
        "oom_count": _oom_count,
        "last_oom_at": _last_oom_at,
        "degraded_mode": _degraded_mode,
        "active_limits": _active_limits_dict(),
        "queue_running": _queue_running,
        "queue_pending": _queue_pending,
    }


@app.post("/generate")
async def generate(req: GenerateRequest):
    global _queue_running, _queue_pending
    _queue_pending += 1
    t0 = time.time()
    try:
        async with _pipe_lock:
            _queue_pending = max(0, _queue_pending - 1)
            _queue_running += 1
            try:
                def _run():
                    pipe = _load_pipeline_sync()
                    w = _clamp_dim(req.width, _active_max_width)
                    h = _clamp_dim(req.height, _active_max_height)
                    low_name = SERVED_MODEL.lower()
                    is_zero_cfg = any(k in low_name for k in ("schnell", "sdxl-turbo", "sd-turbo", "sd_turbo"))
                    is_fast = is_zero_cfg or any(k in low_name for k in ("turbo", "lightning"))
                    eff_steps = int(req.steps) if req.steps is not None else (4 if is_zero_cfg else (8 if is_fast else 25))
                    raw_cfg = req.guidance_scale if req.guidance_scale is not None else req.cfg_scale
                    eff_cfg = float(raw_cfg) if raw_cfg is not None else (0.0 if is_zero_cfg else (1.5 if is_fast else 5.0))
                    base_seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)

                    results = []
                    for idx in range(max(1, min(4, req.n))):
                        cur_seed = base_seed + idx
                        gen_dev = "cuda" if (torch.cuda.is_available() and _pipe_offload_mode == "cuda") else "cpu"
                        raw_kwargs: Dict[str, Any] = {
                            "prompt": req.prompt,
                            "width": w,
                            "height": h,
                            "generator": torch.Generator(device=gen_dev).manual_seed(cur_seed),
                        }
                        if req.negative_prompt:
                            raw_kwargs["negative_prompt"] = req.negative_prompt
                        try:
                            out = _invoke_pipe(pipe, raw_kwargs, steps=eff_steps, cfg=eff_cfg)
                        except torch.cuda.OutOfMemoryError:
                            pipe, w, h = _handle_oom_self_heal(w, h)
                            raw_kwargs["width"] = w
                            raw_kwargs["height"] = h
                            raw_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(cur_seed)
                            out = _invoke_pipe(pipe, raw_kwargs, steps=eff_steps, cfg=eff_cfg)
                        img = out.images[0]
                        results.append(
                            {
                                "b64_png": _pil_to_b64_png(img),
                                "seed": cur_seed,
                                "width": img.width,
                                "height": img.height,
                            }
                        )
                        if torch.cuda.is_available() and _pipe_offload_mode != "cuda":
                            torch.cuda.empty_cache()
                    return results

                images = await asyncio.to_thread(_run)
                return {
                    "images": images,
                    "model": req.model or SERVED_MODEL,
                    "elapsed_sec": round(time.time() - t0, 2),
                }
            finally:
                _queue_running = max(0, _queue_running - 1)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/edit")
async def edit_image(req: EditRequest):
    global _queue_running, _queue_pending, _img2img_pipe
    if not req.images_b64:
        raise HTTPException(status_code=400, detail="images_b64 is required for /edit")
    _queue_pending += 1
    t0 = time.time()
    try:
        async with _pipe_lock:
            _queue_pending = max(0, _queue_pending - 1)
            _queue_running += 1
            try:
                def _run():
                    global _img2img_pipe
                    base_pipe = _load_pipeline_sync()
                    params = inspect.signature(base_pipe.__call__).parameters
                    edit_pipe = base_pipe
                    if "image" not in params:
                        if _img2img_pipe is None:
                            import diffusers

                            _img2img_pipe = diffusers.AutoPipelineForImage2Image.from_pipe(base_pipe)
                        edit_pipe = _img2img_pipe

                    pil_images = [_b64_to_pil(b) for b in req.images_b64]
                    ref_img = pil_images[0]
                    w = _clamp_dim(req.width or ref_img.width, _active_max_width)
                    h = _clamp_dim(req.height or ref_img.height, _active_max_height)
                    ref_resized = ref_img.resize((w, h), Image.LANCZOS)
                    eff_steps = int(req.steps) if req.steps is not None else 20
                    raw_cfg = req.guidance_scale if req.guidance_scale is not None else req.cfg_scale
                    eff_cfg = float(raw_cfg) if raw_cfg is not None else 5.0
                    base_seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)

                    results = []
                    for idx in range(max(1, min(4, req.n))):
                        cur_seed = base_seed + idx
                        gen_dev = "cuda" if (torch.cuda.is_available() and _pipe_offload_mode == "cuda") else "cpu"
                        raw_kwargs: Dict[str, Any] = {
                            "prompt": req.prompt,
                            "image": ref_resized if len(pil_images) == 1 else [im.resize((w, h), Image.LANCZOS) for im in pil_images],
                            "width": w,
                            "height": h,
                            "strength": max(0.05, min(1.0, float(req.strength))),
                            "generator": torch.Generator(device=gen_dev).manual_seed(cur_seed),
                        }
                        try:
                            out = _invoke_pipe(edit_pipe, raw_kwargs, steps=eff_steps, cfg=eff_cfg)
                        except torch.cuda.OutOfMemoryError:
                            base_pipe, w, h = _handle_oom_self_heal(w, h)
                            retry_params = inspect.signature(base_pipe.__call__).parameters
                            if "image" not in retry_params:
                                import diffusers

                                _img2img_pipe = diffusers.AutoPipelineForImage2Image.from_pipe(base_pipe)
                                edit_pipe = _img2img_pipe
                            else:
                                edit_pipe = base_pipe
                            ref_resized = ref_img.resize((w, h), Image.LANCZOS)
                            raw_kwargs["image"] = (
                                ref_resized
                                if len(pil_images) == 1
                                else [im.resize((w, h), Image.LANCZOS) for im in pil_images]
                            )
                            raw_kwargs["width"] = w
                            raw_kwargs["height"] = h
                            raw_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(cur_seed)
                            out = _invoke_pipe(edit_pipe, raw_kwargs, steps=eff_steps, cfg=eff_cfg)
                        img = out.images[0]
                        results.append(
                            {
                                "b64_png": _pil_to_b64_png(img),
                                "seed": cur_seed,
                                "width": img.width,
                                "height": img.height,
                            }
                        )
                    return results

                images = await asyncio.to_thread(_run)
                return {
                    "images": images,
                    "model": req.model or SERVED_MODEL,
                    "elapsed_sec": round(time.time() - t0, 2),
                }
            finally:
                _queue_running = max(0, _queue_running - 1)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8191, log_level="info")
'''


def _hub_image_setup_script(*, hub_source: str = "huggingface", precision: str = "auto") -> str:
    extra = []
    if hub_source == "modelscope":
        extra.append("modelscope")
    if precision in ("int4", "int8", "nf4"):
        extra.append("bitsandbytes")
    extra_repr = ascii((" " + " ".join(extra)) if extra else "")
    return f"""import os
import subprocess
import sys

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
{_RUN_HELPER_SNIPPET}
print("=== Checking PyTorch & GPU for Hub Image Diffusers ===", flush=True)
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name, "VRAM GB:", round(props.total_memory / (1024**3), 1), flush=True)

has_uv = subprocess.run("which uv", shell=True, capture_output=True).returncode == 0
extra_pkgs = {extra_repr}
if has_uv:
    print("Using installer: uv pip install --system (preserving Colab torch/CUDA)", flush=True)
    run(
        "uv pip install --system"
        " --upgrade-package diffusers --upgrade-package transformers"
        " --upgrade-package accelerate --upgrade-package huggingface_hub"
        " diffusers transformers accelerate safetensors sentencepiece protobuf pillow peft"
        " fastapi uvicorn huggingface_hub hf_transfer psutil" + extra_pkgs
    )
else:
    print("Using installer: pip install -q --upgrade-strategy only-if-needed", flush=True)
    run(
        sys.executable
        + " -m pip install -q --upgrade --upgrade-strategy only-if-needed"
        + " diffusers transformers accelerate safetensors sentencepiece protobuf pillow peft"
        + " fastapi uvicorn huggingface_hub hf_transfer psutil" + extra_pkgs
    )
{_CLOUDFLARED_INSTALL_SNIPPET}
print("SETUP_HUB_IMAGE_DONE", flush=True)
"""


def _hub_image_download_script(
    *,
    hub_source: str,
    repo_id: str,
    file_url: str = "",
    is_single_file: bool = False,
    is_lora: bool = False,
    base_model_repo: str = "",
    lora_repo: str = "",
    lora_url: str = "",
    use_drive_cache: bool = False,
    hub_token: str = "",
    hf_endpoint: str = "",
    disk_required_gb: float = 0.0,
    prefer_fp16: bool = True,
) -> str:
    source_repr = ascii(hub_source or "huggingface")
    repo_repr = ascii(repo_id or "")
    file_url_repr = ascii(file_url or "")
    single_repr = repr(bool(is_single_file))
    is_lora_repr = repr(bool(is_lora))
    base_repo_repr = ascii((base_model_repo or "").strip())
    lora_repo_repr = ascii(lora_repo or "")
    lora_url_repr = ascii(lora_url or "")
    use_drive_repr = repr(bool(use_drive_cache))
    token_repr = ascii(hub_token or "")
    hf_ep_repr = ascii(hf_endpoint or "")
    disk_req_val = round(max(0.0, float(disk_required_gb or 0.0)), 2)
    prefer_fp16_repr = repr(bool(prefer_fp16))
    return f"""import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.request

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HUB_SOURCE = {source_repr}
REPO_ID = {repo_repr}
FILE_URL = {file_url_repr}
IS_SINGLE_FILE = {single_repr}
IS_LORA = {is_lora_repr}
BASE_MODEL_REPO = {base_repo_repr}
LORA_REPO = {lora_repo_repr}
LORA_URL = {lora_url_repr}
HUB_TOKEN = {token_repr}
HF_ENDPOINT = {hf_ep_repr}
DISK_REQUIRED_GB = {disk_req_val}
PREFER_FP16 = {prefer_fp16_repr}
USE_DRIVE_CACHE = {use_drive_repr}

if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    print("[hub-mirror] Using HF_ENDPOINT=" + HF_ENDPOINT, flush=True)
if HUB_TOKEN:
    os.environ["HF_TOKEN"] = HUB_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HUB_TOKEN
else:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

LOCAL_ROOT = "/content/hub_image_models"
DRIVE_MOUNT = "/content/drive/MyDrive"
DRIVE_CACHE_ROOT = os.path.join(DRIVE_MOUNT, "colab2api_cache", "hub-image")
DRIVE_READY = bool(USE_DRIVE_CACHE and os.path.isdir(DRIVE_MOUNT))
os.makedirs(LOCAL_ROOT, exist_ok=True)
{_SYNC_TREE_SNIPPET}
{_DISK_ENOSPC_HELPER_SNIPPET}
{_HF_SMART_IGNORE_SNIPPET}


def _download_http_file(url, dst_path, token="", check_disk=False):
    if os.path.isfile(dst_path) and os.path.getsize(dst_path) > 1_000_000:
        print("[SKIP existing] " + dst_path, flush=True)
        return dst_path
    if check_disk:
        _check_disk_space_enospc(DISK_REQUIRED_GB)
    final_url = url
    headers = {{"User-Agent": "Colab2API/3.2"}}
    if token:
        if "civitai.com" in url and "token=" not in url:
            sep = "&" if "?" in url else "?"
            final_url = url + sep + "token=" + token
        else:
            headers["Authorization"] = "Bearer " + token
    tmp_path = dst_path + ".part"
    print("[DOWNLOADING FILE] " + url + " -> " + dst_path, flush=True)
    req = urllib.request.Request(final_url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_path, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1024 * 1024)
    os.replace(tmp_path, dst_path)
    print("[OK] Saved %.2f GB at %s" % (os.path.getsize(dst_path) / (1024**3), dst_path), flush=True)
    return dst_path


def _download_diffusers_repo(target_repo, repo_source="huggingface", check_disk=True):
    r_slug = re.sub(r"[^a-zA-Z0-9._-]+", "__", target_repo.strip()).strip("_") or "model"
    local_repo = os.path.join(LOCAL_ROOT, r_slug)
    drive_repo = os.path.join(DRIVE_CACHE_ROOT, r_slug)
    if os.path.isfile(os.path.join(local_repo, "model_index.json")):
        print("[SKIP existing] %s at %s" % (target_repo, local_repo), flush=True)
        return local_repo
    if check_disk:
        _check_disk_space_enospc(DISK_REQUIRED_GB)
    if DRIVE_READY and os.path.isfile(os.path.join(drive_repo, "model_index.json")):
        print("[DRIVE CACHE HIT] Staging %s -> %s ..." % (target_repo, local_repo), flush=True)
        n_copied = _sync_tree(drive_repo, local_repo)
        print("[STAGED] %d files" % n_copied, flush=True)
        return local_repo
    print("[DOWNLOADING REPO] (%s) %s ..." % (repo_source, target_repo), flush=True)
    if repo_source == "modelscope":
        from modelscope.hub.api import HubApi
        from modelscope.hub.snapshot_download import snapshot_download as ms_snap

        if HUB_TOKEN:
            HubApi().login(HUB_TOKEN)
        ms_snap(model_id=target_repo, local_dir=local_repo)
    else:
        from huggingface_hub import snapshot_download

        ignore_pats = _compute_hf_ignore_patterns(
            target_repo,
            token=HUB_TOKEN,
            is_diffusers=True,
            prefer_fp16=PREFER_FP16,
        )
        snapshot_download(
            repo_id=target_repo,
            local_dir=local_repo,
            token=(HUB_TOKEN if HUB_TOKEN else False),
            ignore_patterns=ignore_pats,
        )
    cache_sub = os.path.join(local_repo, ".cache")
    if os.path.exists(cache_sub):
        shutil.rmtree(cache_sub, ignore_errors=True)
    if DRIVE_READY:
        try:
            os.makedirs(DRIVE_CACHE_ROOT, exist_ok=True)
            _sync_tree(local_repo, drive_repo)
        except Exception as exc:
            print("[DRIVE CACHE WARNING] " + str(exc), flush=True)
    return local_repo


t0 = time.time()
slug = re.sub(r"[^a-zA-Z0-9._-]+", "__", (REPO_ID or "model").strip()).strip("_") or "model"
resolved_source = ""
lora_resolved = ""

if IS_LORA:
    if not BASE_MODEL_REPO:
        raise RuntimeError("LoRA deployment requires base_model_repo to be configured")
    base_src = "modelscope" if BASE_MODEL_REPO.lower().startswith("ms:") else "huggingface"
    clean_base = BASE_MODEL_REPO.split(":", 1)[1] if ":" in BASE_MODEL_REPO else BASE_MODEL_REPO
    print("[LORA MODE] Downloading paired base model: " + clean_base, flush=True)
    resolved_source = _download_diffusers_repo(clean_base, repo_source=base_src, check_disk=True)

    lora_dir = os.path.join(LOCAL_ROOT, "loras")
    os.makedirs(lora_dir, exist_ok=True)
    eff_lora_url = LORA_URL or FILE_URL
    if eff_lora_url:
        lora_dst = os.path.join(lora_dir, slug + "_lora.safetensors")
        lora_resolved = _download_http_file(eff_lora_url, lora_dst, token=HUB_TOKEN, check_disk=False)
    else:
        eff_lora_repo = LORA_REPO or REPO_ID
        lora_local = os.path.join(lora_dir, re.sub(r"[^a-zA-Z0-9._-]+", "__", eff_lora_repo))
        if HUB_SOURCE == "modelscope":
            from modelscope.hub.snapshot_download import snapshot_download as ms_snap

            ms_snap(model_id=eff_lora_repo, local_dir=lora_local)
        else:
            from huggingface_hub import snapshot_download

            lora_ignore = _compute_hf_ignore_patterns(
                eff_lora_repo,
                token=HUB_TOKEN,
                is_diffusers=False,
                prefer_fp16=False,
            )
            snapshot_download(
                repo_id=eff_lora_repo,
                local_dir=lora_local,
                token=(HUB_TOKEN if HUB_TOKEN else False),
                ignore_patterns=lora_ignore,
            )
        lora_resolved = lora_local
elif HUB_SOURCE == "civitai" or (IS_SINGLE_FILE and FILE_URL):
    if not FILE_URL:
        raise RuntimeError("Single-file / Civitai deployment requires file_url")
    fname = slug + ".safetensors"
    dst = os.path.join(LOCAL_ROOT, fname)
    drive_dst = os.path.join(DRIVE_CACHE_ROOT, fname)
    if DRIVE_READY and os.path.isfile(drive_dst) and os.path.getsize(drive_dst) > 10_000_000 and not os.path.isfile(dst):
        _check_disk_space_enospc(DISK_REQUIRED_GB)
        print("[DRIVE CACHE HIT] Staging " + fname, flush=True)
        shutil.copy2(drive_dst, dst + ".staging")
        os.replace(dst + ".staging", dst)
    else:
        _download_http_file(FILE_URL, dst, token=HUB_TOKEN, check_disk=True)
        if DRIVE_READY and os.path.isfile(dst):
            try:
                os.makedirs(DRIVE_CACHE_ROOT, exist_ok=True)
                shutil.copy2(dst, drive_dst + ".part")
                os.replace(drive_dst + ".part", drive_dst)
            except Exception as exc:
                print("[DRIVE CACHE WARNING] " + str(exc), flush=True)
    resolved_source = dst
else:
    resolved_source = _download_diffusers_repo(REPO_ID, repo_source=HUB_SOURCE, check_disk=True)

with open("/content/hub_image_model_source.txt", "w", encoding="utf-8") as mf:
    mf.write(resolved_source + "\\n")

# Optional additional LoRA download (when primary model is not itself a LoRA)
if not lora_resolved and (LORA_URL or LORA_REPO):
    lora_dir = os.path.join(LOCAL_ROOT, "loras")
    os.makedirs(lora_dir, exist_ok=True)
    if LORA_URL:
        lora_dst = os.path.join(lora_dir, "hub_lora.safetensors")
        lora_resolved = _download_http_file(LORA_URL, lora_dst, token=HUB_TOKEN)
    elif LORA_REPO:
        from huggingface_hub import snapshot_download

        lora_local = os.path.join(lora_dir, LORA_REPO.replace("/", "__"))
        lora_ignore = _compute_hf_ignore_patterns(
            LORA_REPO,
            token=HUB_TOKEN,
            is_diffusers=False,
            prefer_fp16=False,
        )
        snapshot_download(
            repo_id=LORA_REPO,
            local_dir=lora_local,
            token=(HUB_TOKEN if HUB_TOKEN else False),
            ignore_patterns=lora_ignore,
        )
        lora_resolved = lora_local
with open("/content/hub_image_lora_path.txt", "w", encoding="utf-8") as lf:
    lf.write(lora_resolved + "\\n")

print("Hub Image model ready (%s, lora=%s) in %.1fs" % (resolved_source, lora_resolved or "none", time.time() - t0), flush=True)
r = subprocess.run("df -h /content", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("DOWNLOAD_HUB_IMAGE_DONE", flush=True)
"""


def _hub_image_start_or_refresh_script(
    *,
    repo_id: str,
    served_model_name: str,
    base_model: str = "",
    base_model_repo: str = "",
    lora_scale: float = 0.85,
    offload_mode: str = "auto",
    max_width: int = 1024,
    max_height: int = 1024,
    vae_tiling: bool = True,
    vae_slicing: bool = True,
    dtype: str = "auto",
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hub_token: str = "",
    hf_endpoint: str = "",
    refresh_only: bool = False,
) -> str:
    server_repr = ascii(HUB_IMAGE_SERVER_SOURCE)
    repo_repr = ascii(repo_id or "")
    served_repr = ascii(served_model_name or repo_id or "hub-image-diffusers")
    base_repr = ascii(base_model or "")
    base_repo_repr = ascii((base_model_repo or "").strip())
    lora_scale_val = round(max(0.05, min(2.0, float(lora_scale or 0.85))), 2)
    offload_repr = ascii(offload_mode or "auto")
    dtype_repr = ascii(dtype or "auto")
    auth_token_repr = ascii(auth_token or "")
    hub_token_repr = ascii(hub_token or "")
    hf_ep_repr = ascii(hf_endpoint or "")
    max_w = max(256, min(2048, int(max_width or 1024)))
    max_h = max(256, min(2048, int(max_height or 1024)))

    tunnel_block = _tunnel_snippet(
        port=8191,
        cf_log="/content/cloudflared_hub_image.log",
        url_file="/content/hub_image_public_url.txt",
        health_path="/health",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker=("REFRESH_TUNNEL_DONE" if refresh_only else "START_HUB_IMAGE_DONE"),
    )

    if refresh_only:
        launch_block = """
if _is_worker_healthy():
    print("Hub Image server is already healthy on 127.0.0.1:8191; keeping VRAM warm.", flush=True)
else:
    print("Hub Image server is not listening on 127.0.0.1:8191; starting worker ...", flush=True)
    _launch_worker("a")
"""
    else:
        launch_block = """
subprocess.run("pkill -f '[h]ub_image_server.py' || true", shell=True)
subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(2)
_launch_worker("w")
"""

    return f"""import os
import re
import subprocess
import sys
import time
import urllib.request

SERVER_PATH = "/content/hub_image_server.py"
SERVER_LOG = "/content/hub_image_server.log"
TOKEN_FILE = "/content/hub_image_worker_token.txt"
SOURCE_FILE = "/content/hub_image_model_source.txt"
LORA_FILE = "/content/hub_image_lora_path.txt"

WORKER_TOKEN = {auth_token_repr}
HUB_TOKEN = {hub_token_repr}
HF_ENDPOINT = {hf_ep_repr}
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
DEFAULT_REPO = {repo_repr}
SERVED_MODEL = {served_repr}
BASE_MODEL_HINT = {base_repr}
BASE_MODEL_REPO = {base_repo_repr}
LORA_SCALE = {lora_scale_val}
OFFLOAD_MODE = {offload_repr}
DTYPE_PREF = {dtype_repr}
MAX_WIDTH = {max_w}
MAX_HEIGHT = {max_h}
VAE_TILING = {repr(bool(vae_tiling))}
VAE_SLICING = {repr(bool(vae_slicing))}

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.isfile(TOKEN_FILE):
    if {repr(refresh_only)}:
        try:
            WORKER_TOKEN = open(TOKEN_FILE, "r", encoding="utf-8").read().strip()
        except OSError:
            pass
    else:
        try:
            os.unlink(TOKEN_FILE)
        except OSError:
            pass

MODEL_SOURCE = DEFAULT_REPO
if os.path.isfile(SOURCE_FILE):
    try:
        s_val = open(SOURCE_FILE, "r", encoding="utf-8").read().strip()
        if s_val:
            MODEL_SOURCE = s_val
    except OSError:
        pass

LORA_PATH = ""
if os.path.isfile(LORA_FILE):
    try:
        LORA_PATH = open(LORA_FILE, "r", encoding="utf-8").read().strip()
    except OSError:
        pass


def _is_worker_healthy():
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8191/health", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def _launch_worker(log_mode):
    with open(SERVER_PATH, "w", encoding="utf-8") as f:
        f.write({server_repr})
    srv_env = os.environ.copy()
    srv_env["HUB_IMAGE_MODEL_SOURCE"] = MODEL_SOURCE
    srv_env["HUB_SERVED_MODEL"] = SERVED_MODEL
    srv_env["HUB_BASE_MODEL_HINT"] = BASE_MODEL_HINT
    srv_env["HUB_BASE_MODEL_REPO"] = BASE_MODEL_REPO
    srv_env["HUB_LORA_PATH"] = LORA_PATH
    srv_env["HUB_LORA_SCALE"] = str(LORA_SCALE)
    srv_env["HUB_OFFLOAD_MODE"] = OFFLOAD_MODE
    srv_env["HUB_MAX_WIDTH"] = str(MAX_WIDTH)
    srv_env["HUB_MAX_HEIGHT"] = str(MAX_HEIGHT)
    srv_env["HUB_VAE_TILING"] = "1" if VAE_TILING else "0"
    srv_env["HUB_VAE_SLICING"] = "1" if VAE_SLICING else "0"
    srv_env["HUB_DTYPE"] = DTYPE_PREF
    srv_env["PREWARM_HUB_IMAGE"] = "1"
    if HF_ENDPOINT:
        srv_env["HF_ENDPOINT"] = HF_ENDPOINT
    if WORKER_TOKEN:
        srv_env["COLAB2API_WORKER_TOKEN"] = WORKER_TOKEN
    if HUB_TOKEN:
        srv_env["HF_TOKEN"] = HUB_TOKEN
        srv_env["HUGGING_FACE_HUB_TOKEN"] = HUB_TOKEN
    else:
        srv_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    with open(SERVER_LOG, log_mode, encoding="utf-8") as log_f:
        subprocess.Popen(
            [sys.executable, SERVER_PATH],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=srv_env,
            start_new_session=True,
        )
    print("Started Hub Image server, waiting for http://127.0.0.1:8191/health ...", flush=True)
    ok_local = False
    for _i in range(60):
        if _is_worker_healthy():
            ok_local = True
            break
        if _i > 0 and _i % 5 == 0:
            print("  waiting for Hub Image worker (%ds)..." % (_i * 2), flush=True)
        time.sleep(2)
    if not ok_local:
        if os.path.exists(SERVER_LOG):
            print(open(SERVER_LOG, errors="replace").read()[-3000:], flush=True)
        raise RuntimeError("Hub Image Diffusers worker server failed to start")

{launch_block}
{tunnel_block}
"""


# ---------------------------------------------------------------------------
# 4. Runtime: hub-video-diffusers (Port 8192, video_http async job protocol)
# ---------------------------------------------------------------------------

HUB_VIDEO_SERVER_SOURCE = '''"""Remote FastAPI + Diffusers async video worker for Model Hub (:8192)."""

import asyncio
import base64
from contextlib import asynccontextmanager
import gc
import hmac
import inspect
import io
import os
import random
import time
import uuid
from typing import Any, Dict, Optional

import psutil
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

WORKER_AUTH_TOKEN = os.environ.get("COLAB2API_WORKER_TOKEN", "").strip()
MODEL_SOURCE = os.environ.get("HUB_VIDEO_MODEL_SOURCE", "").strip()
SERVED_MODEL = os.environ.get("HUB_SERVED_MODEL", MODEL_SOURCE or "hub-video-diffusers").strip()
OFFLOAD_PREF = os.environ.get("HUB_OFFLOAD_MODE", "auto").strip().lower()
MAX_WIDTH = max(256, min(1280, int(os.environ.get("HUB_MAX_WIDTH", "720") or "720")))
MAX_HEIGHT = max(256, min(1280, int(os.environ.get("HUB_MAX_HEIGHT", "720") or "720")))
MAX_FRAMES = max(9, min(161, int(os.environ.get("HUB_MAX_FRAMES", "49") or "49")))
ENABLE_VAE_TILING = os.environ.get("HUB_VAE_TILING", "1") == "1"
ENABLE_VAE_SLICING = os.environ.get("HUB_VAE_SLICING", "1") == "1"
DTYPE_PREF = os.environ.get("HUB_DTYPE", "auto").strip().lower()
OUTPUTS_DIR = "/content/hub_video_outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

_pipe_lock = asyncio.Lock()
_pipe: Any = None
_pipe_offload_mode: str = "none"
_prewarming: bool = False
_queue_running = 0
_queue_pending = 0
_jobs: Dict[str, Dict[str, Any]] = {}
_active_max_width = MAX_WIDTH
_active_max_height = MAX_HEIGHT
_active_max_frames = MAX_FRAMES
_oom_count = 0
_last_oom_at: Optional[str] = None
_degraded_mode: bool = False


def _active_limits_dict() -> Dict[str, Any]:
    return {
        "offload_mode": _pipe_offload_mode,
        "max_width": _active_max_width,
        "max_height": _active_max_height,
        "max_frames": _active_max_frames,
        "vae_tiling": ENABLE_VAE_TILING,
        "vae_slicing": ENABLE_VAE_SLICING,
    }


def _get_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def _select_torch_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    major, minor = torch.cuda.get_device_capability(0)
    if major < 8:
        print(
            "[hub-video] Detected pre-Ampere GPU (sm_%d%d); forcing torch.float16 for T4 safety"
            % (major, minor),
            flush=True,
        )
        return torch.float16
    if DTYPE_PREF == "float16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _apply_offload_and_vae(pipe: Any, mode: str) -> str:
    if not torch.cuda.is_available():
        return "cpu"
    vram_gb = _get_vram_gb()
    chosen = mode
    if chosen == "auto":
        chosen = "none" if vram_gb >= 64.0 else ("model" if vram_gb >= 32.0 else "sequential")

    actual = "cuda"
    if chosen == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload()
        actual = "sequential"
    elif chosen == "model" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
        actual = "model"
    else:
        pipe = pipe.to("cuda")
        actual = "cuda"

    for attr in ("enable_vae_tiling", "enable_vae_slicing"):
        if (attr == "enable_vae_tiling" and ENABLE_VAE_TILING) or (attr == "enable_vae_slicing" and ENABLE_VAE_SLICING):
            if hasattr(pipe, attr):
                try:
                    getattr(pipe, attr)()
                except Exception:
                    pass
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, attr.replace("vae_", "")):
                try:
                    getattr(pipe.vae, attr.replace("vae_", ""))()
                except Exception:
                    pass
    return actual


def _prefer_fp16_variant(src_dir: str, dtype) -> bool:
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if not src_dir or not os.path.isdir(src_dir):
        return False
    has_fp16 = False
    for _cur, _dirs, _files in os.walk(src_dir):
        fset = set(_files)
        for fn in _files:
            if fn.endswith(".fp16.safetensors"):
                has_fp16 = True
                fp32_sibling = fn[: -len(".fp16.safetensors")] + ".safetensors"
                if fp32_sibling not in fset:
                    return True
    return has_fp16


def _load_pipeline_sync(*, force_offload: Optional[str] = None) -> Any:
    global _pipe, _pipe_offload_mode
    target_mode = force_offload or OFFLOAD_PREF
    if _pipe is not None and (force_offload is None or _pipe_offload_mode == force_offload):
        return _pipe

    if _pipe is not None:
        del _pipe
        _pipe = None
        _pipe_offload_mode = "none"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    import diffusers

    dtype = _select_torch_dtype()
    src = MODEL_SOURCE
    if not src:
        raise RuntimeError("HUB_VIDEO_MODEL_SOURCE is not configured")

    use_fp16_var = _prefer_fp16_variant(src, dtype)
    print(
        "[hub-video] Loading video pipeline from %s (dtype=%s, prefer_fp16_variant=%s) ..."
        % (src, dtype, use_fp16_var),
        flush=True,
    )
    load_order = [True, False] if use_fp16_var else [False, True]
    pipe = None
    last_exc = None
    for try_fp16 in load_order:
        try:
            kw: Dict[str, Any] = {"torch_dtype": dtype}
            if try_fp16:
                kw["variant"] = "fp16"
            pipe = diffusers.DiffusionPipeline.from_pretrained(src, **kw)
            break
        except Exception as exc:
            last_exc = exc
    if pipe is None:
        raise RuntimeError("Failed to load video pipeline %s: %s" % (src, last_exc))
    _pipe_offload_mode = _apply_offload_and_vae(pipe, target_mode)
    _pipe = pipe
    print("[hub-video] Pipeline ready: %s (%s, mode=%s)" % (SERVED_MODEL, type(pipe).__name__, _pipe_offload_mode), flush=True)
    return _pipe


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.environ.get("PREWARM_HUB_VIDEO", "1") == "1" and MODEL_SOURCE:
        async def _bg_prewarm():
            global _prewarming
            _prewarming = True
            try:
                async with _pipe_lock:
                    await asyncio.to_thread(_load_pipeline_sync)
            except Exception as exc:
                print("[hub-video] Background prewarm warning:", exc, flush=True)
            finally:
                _prewarming = False

        asyncio.create_task(_bg_prewarm())
    yield


app = FastAPI(title="Colab2API Hub Video Diffusers Worker", version="3.2.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _bearer_auth_guard(request: Request, call_next):
    if WORKER_AUTH_TOKEN and request.method != "OPTIONS":
        auth_header = request.headers.get("authorization", "")
        token_ok = False
        if auth_header.startswith("Bearer "):
            candidate = auth_header[7:].strip()
            token_ok = hmac.compare_digest(candidate, WORKER_AUTH_TOKEN)
        is_direct_local_health = (
            request.url.path == "/health"
            and request.method == "GET"
            and request.client is not None
            and request.client.host in ("127.0.0.1", "::1", "localhost")
            and not request.headers.get("cf-connecting-ip")
            and not request.headers.get("x-forwarded-for")
        )
        if not token_ok and not is_direct_local_health:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing worker bearer token"})
    return await call_next(request)


def _clamp_dim(val: int, cap: int) -> int:
    c = max(256, min(cap, int(val)))
    return max(256, int(round(c / 16) * 16))


def _clamp_frames(val: int, cap: Optional[int] = None) -> int:
    limit = _active_max_frames if cap is None else max(9, int(cap))
    c = max(9, min(limit, int(val)))
    # Align to 4k + 1 (required by Wan2.1, CogVideoX, LTX-Video)
    aligned = ((c - 1) // 4) * 4 + 1
    return max(9, min(limit, aligned))


def _handle_oom_self_heal(cur_w: int, cur_h: int, cur_frames: int):
    global _oom_count, _last_oom_at, _degraded_mode, _active_max_width, _active_max_height, _active_max_frames
    _oom_count += 1
    _last_oom_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _degraded_mode = True

    shrunk_cap_w = max(384, int(round((_active_max_width * 0.75) / 16) * 16))
    shrunk_cap_h = max(384, int(round((_active_max_height * 0.75) / 16) * 16))
    raw_cap_f = max(13, int(_active_max_frames * 0.75))
    shrunk_cap_f = max(13, ((raw_cap_f - 1) // 4) * 4 + 1)

    _active_max_width = min(_active_max_width, shrunk_cap_w)
    _active_max_height = min(_active_max_height, shrunk_cap_h)
    _active_max_frames = min(_active_max_frames, shrunk_cap_f)

    retry_w = _clamp_dim(min(cur_w, max(384, int(cur_w * 0.75))), _active_max_width)
    retry_h = _clamp_dim(min(cur_h, max(384, int(cur_h * 0.75))), _active_max_height)
    retry_f = _clamp_frames(min(cur_frames, max(13, int(cur_frames * 0.75))), _active_max_frames)

    print(
        "[hub-video] CUDA OOM #%d in %s mode -> self-healing (offload=sequential, active_cap=%dx%dx%df, retry=%dx%dx%df)"
        % (
            _oom_count,
            _pipe_offload_mode,
            _active_max_width,
            _active_max_height,
            _active_max_frames,
            retry_w,
            retry_h,
            retry_f,
        ),
        flush=True,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if _pipe_offload_mode != "sequential":
        pipe = _load_pipeline_sync(force_offload="sequential")
    else:
        pipe = _load_pipeline_sync()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pipe, retry_w, retry_h, retry_f


def _b64_to_pil(data: str) -> Image.Image:
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def _prune_old_outputs(keep: int = 20):
    try:
        entries = [
            os.path.join(OUTPUTS_DIR, fn)
            for fn in os.listdir(OUTPUTS_DIR)
            if fn.endswith(".mp4")
        ]
        if len(entries) <= keep:
            return
        entries.sort(key=lambda p: os.path.getmtime(p))
        for old in entries[:-keep]:
            try:
                os.unlink(old)
            except OSError:
                pass
    except Exception:
        pass


def _export_frames_to_mp4(frames, out_path: str, fps: int):
    try:
        from diffusers.utils import export_to_video

        export_to_video(frames, out_path, fps=fps)
        return
    except Exception:
        pass
    import imageio
    import numpy as np

    arr_frames = [np.array(f) if not isinstance(f, np.ndarray) else f for f in frames]
    imageio.mimsave(out_path, arr_frames, fps=fps)


class VideoGenerateRequest(BaseModel):
    prompt: str
    model: str = SERVED_MODEL
    width: int = MAX_WIDTH
    height: int = min(MAX_HEIGHT, 480)
    frames: Optional[int] = None
    num_frames: Optional[int] = None
    duration: Optional[float] = None
    fps: int = 16
    steps: Optional[int] = None
    num_inference_steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    guidance_scale: Optional[float] = None
    seed: int = -1
    negative_prompt: str = ""
    image_b64: Optional[str] = None
    first_frame_b64: Optional[str] = None


class _JobCancelled(Exception):
    pass


def _run_video_job_sync(job_id: str, req: VideoGenerateRequest):
    job = _jobs[job_id]
    t0 = time.time()
    job["status"] = "running"
    job["stage"] = "loading_pipeline"
    job["progress_pct"] = 5

    pipe = _load_pipeline_sync()
    if job.get("cancel_requested"):
        raise _JobCancelled()

    w = job["width"]
    h = job["height"]
    n_frames = job["frames"]
    steps = job["total_steps"]
    fps = job["fps"]
    seed = job["seed"]
    raw_cfg = req.guidance_scale if req.guidance_scale is not None else req.cfg_scale
    cfg = float(raw_cfg) if raw_cfg is not None else 5.0

    ref_b64 = req.first_frame_b64 or req.image_b64
    ref_img = _b64_to_pil(ref_b64).resize((w, h), Image.LANCZOS) if ref_b64 else None

    def _exec_once(cur_pipe, cur_w, cur_h, cur_frames):
        try:
            params = inspect.signature(cur_pipe.__call__).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except Exception:
            params = {}
            accepts_var_kw = True

        gen_dev = "cuda" if (torch.cuda.is_available() and _pipe_offload_mode == "cuda") else "cpu"
        raw_kwargs: Dict[str, Any] = {
            "prompt": req.prompt,
            "width": cur_w,
            "height": cur_h,
            "num_frames": cur_frames,
            "num_inference_steps": steps,
            "guidance_scale": cfg,
            "generator": torch.Generator(device=gen_dev).manual_seed(seed),
        }
        if req.negative_prompt:
            raw_kwargs["negative_prompt"] = req.negative_prompt
        if ref_img is not None:
            raw_kwargs["image"] = ref_img.resize((cur_w, cur_h), Image.LANCZOS)

        def _on_step_end(_pipe_obj, step_idx, _timestep, callback_kwargs):
            if job.get("cancel_requested"):
                raise _JobCancelled()
            cur_s = int(step_idx) + 1
            job["step"] = cur_s
            job["elapsed_sec"] = round(time.time() - t0, 1)
            ratio = min(1.0, max(0.0, cur_s / float(max(1, steps))))
            job["progress_pct"] = max(10, min(90, 10 + round(ratio * 80)))
            job["stage"] = "sampling %d/%d" % (cur_s, steps)
            if cur_s > 0:
                per_step = (time.time() - t0) / cur_s
                job["eta_sec"] = round(max(0, steps - cur_s) * per_step, 1)
            return callback_kwargs

        if "callback_on_step_end" in params:
            raw_kwargs["callback_on_step_end"] = _on_step_end

        kwargs = {}
        for k, v in raw_kwargs.items():
            if v is not None and (accepts_var_kw or k in params):
                kwargs[k] = v
        job["stage"] = "sampling 0/%d" % steps
        job["progress_pct"] = 10
        return cur_pipe(**kwargs)

    try:
        out = _exec_once(pipe, w, h, n_frames)
    except torch.cuda.OutOfMemoryError:
        job["stage"] = "oom_recovery_sequential_offload"
        pipe, retry_w, retry_h, retry_f = _handle_oom_self_heal(w, h, n_frames)
        job["width"], job["height"], job["frames"] = retry_w, retry_h, retry_f
        out = _exec_once(pipe, retry_w, retry_h, retry_f)

    if job.get("cancel_requested"):
        raise _JobCancelled()

    job["stage"] = "encoding_mp4"
    job["progress_pct"] = 94
    frames_out = out.frames[0] if hasattr(out, "frames") else out[0]
    filename = "hub_video_%s.mp4" % job_id
    out_path = os.path.join(OUTPUTS_DIR, filename)
    _export_frames_to_mp4(frames_out, out_path, fps=fps)
    _prune_old_outputs()

    job["filename"] = filename
    job["output_path"] = out_path
    job["file_size_bytes"] = os.path.getsize(out_path)
    job["elapsed_sec"] = round(time.time() - t0, 1)
    job["eta_sec"] = 0.0
    job["step"] = steps
    job["progress_pct"] = 100
    job["stage"] = "completed"
    job["status"] = "completed"
    if torch.cuda.is_available() and _pipe_offload_mode != "cuda":
        torch.cuda.empty_cache()


async def _execute_video_job(job_id: str, req: VideoGenerateRequest):
    global _queue_running, _queue_pending
    job = _jobs[job_id]
    try:
        async with _pipe_lock:
            _queue_pending = max(0, _queue_pending - 1)
            if job.get("cancel_requested"):
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                return
            _queue_running += 1
            try:
                await asyncio.to_thread(_run_video_job_sync, job_id, req)
            except _JobCancelled:
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
            except Exception as exc:
                job["status"] = "failed"
                job["stage"] = "failed"
                job["error"] = str(exc)[:500]
            finally:
                _queue_running = max(0, _queue_running - 1)
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)[:500]


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "hub-video-diffusers",
        "auth_enabled": bool(WORKER_AUTH_TOKEN),
        "loaded_model": SERVED_MODEL if _pipe is not None else None,
        "prewarming": _prewarming,
        "offload_mode": _pipe_offload_mode,
        "max_width": _active_max_width,
        "max_height": _active_max_height,
        "max_frames": _active_max_frames,
        "configured_max_width": MAX_WIDTH,
        "configured_max_height": MAX_HEIGHT,
        "configured_max_frames": MAX_FRAMES,
        "oom_count": _oom_count,
        "last_oom_at": _last_oom_at,
        "degraded_mode": _degraded_mode,
        "active_limits": _active_limits_dict(),
        "cuda": torch.cuda.is_available(),
        "queue_running": _queue_running,
        "queue_pending": _queue_pending,
    }


@app.get("/queue")
async def queue_info():
    return {
        "queue_running": [1] * _queue_running,
        "queue_pending": [1] * _queue_pending,
    }


@app.get("/system_stats")
async def system_stats():
    vm = psutil.virtual_memory()
    devices = []
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        devices.append(
            {
                "name": "cuda:0 " + props.name,
                "type": "cuda",
                "vram_total": int(total_b),
                "vram_free": int(free_b),
            }
        )
    return {
        "system": {
            "service": "hub-video-diffusers",
            "pytorch_version": torch.__version__,
            "ram_total": int(vm.total),
            "ram_free": int(vm.available),
        },
        "devices": devices,
        "offload_mode": _pipe_offload_mode,
        "oom_count": _oom_count,
        "last_oom_at": _last_oom_at,
        "degraded_mode": _degraded_mode,
        "active_limits": _active_limits_dict(),
        "queue_running": _queue_running,
        "queue_pending": _queue_pending,
    }


@app.post("/generate")
async def generate_video(req: VideoGenerateRequest):
    global _queue_pending
    job_id = uuid.uuid4().hex[:16]
    fps = max(8, min(30, int(req.fps or 16)))
    raw_frames = req.frames if req.frames is not None else req.num_frames
    if raw_frames is None and req.duration is not None:
        raw_frames = round(float(req.duration) * fps) + 1
    n_frames = _clamp_frames(raw_frames if raw_frames is not None else min(49, _active_max_frames))
    w = _clamp_dim(req.width, _active_max_width)
    h = _clamp_dim(req.height, _active_max_height)
    steps = max(4, min(80, int(req.steps or req.num_inference_steps or 30)))
    seed = req.seed if req.seed >= 0 else random.randint(0, 2**31 - 1)

    _jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "step": 0,
        "total_steps": steps,
        "progress_pct": 0,
        "elapsed_sec": 0.0,
        "eta_sec": None,
        "width": w,
        "height": h,
        "frames": n_frames,
        "fps": fps,
        "seed": seed,
        "filename": None,
        "output_path": None,
        "file_size_bytes": None,
        "error": None,
        "cancel_requested": False,
    }
    _queue_pending += 1
    asyncio.create_task(_execute_video_job(job_id, req))
    return {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "width": w,
        "height": h,
        "frames": n_frames,
        "fps": fps,
        "steps": steps,
        "seed": seed,
    }


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown video job_id")
    return {k: v for k, v in job.items() if k not in ("output_path", "cancel_requested")}


@app.get("/result/{job_id}")
async def get_job_result(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown video job_id")
    if job["status"] == "failed":
        raise HTTPException(status_code=500, detail=job.get("error") or "Video generation failed")
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Job not completed (status=%s)" % job["status"])
    out_path = job.get("output_path")
    if not out_path or not os.path.isfile(out_path):
        raise HTTPException(status_code=404, detail="Generated MP4 file missing")
    return FileResponse(out_path, media_type="video/mp4", filename=job.get("filename") or (job_id + ".mp4"))


@app.post("/cancel/{job_id}")
async def cancel_job(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown video job_id")
    job["cancel_requested"] = True
    if job["status"] == "queued":
        job["status"] = "cancelled"
        job["stage"] = "cancelled"
    return {"ok": True, "job_id": job_id, "status": job["status"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8192, log_level="info")
'''


def _hub_video_setup_script(*, hub_source: str = "huggingface") -> str:
    extra_repr = ascii(" modelscope" if hub_source == "modelscope" else "")
    return f"""import os
import subprocess
import sys

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
{_RUN_HELPER_SNIPPET}
print("=== Checking PyTorch & GPU for Hub Video Diffusers ===", flush=True)
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name, "VRAM GB:", round(props.total_memory / (1024**3), 1), flush=True)

has_uv = subprocess.run("which uv", shell=True, capture_output=True).returncode == 0
extra_pkgs = {extra_repr}
if has_uv:
    print("Using installer: uv pip install --system (preserving Colab torch/CUDA)", flush=True)
    run(
        "uv pip install --system"
        " --upgrade-package diffusers --upgrade-package transformers"
        " --upgrade-package accelerate --upgrade-package huggingface_hub"
        " diffusers transformers accelerate safetensors sentencepiece protobuf pillow"
        " imageio imageio-ffmpeg ftfy einops fastapi uvicorn huggingface_hub hf_transfer psutil"
        + extra_pkgs
    )
else:
    print("Using installer: pip install -q --upgrade-strategy only-if-needed", flush=True)
    run(
        sys.executable
        + " -m pip install -q --upgrade --upgrade-strategy only-if-needed"
        + " diffusers transformers accelerate safetensors sentencepiece protobuf pillow"
        + " imageio imageio-ffmpeg ftfy einops fastapi uvicorn huggingface_hub hf_transfer psutil"
        + extra_pkgs
    )
{_CLOUDFLARED_INSTALL_SNIPPET}
print("SETUP_HUB_VIDEO_DONE", flush=True)
"""


def _hub_video_download_script(
    *,
    hub_source: str,
    repo_id: str,
    use_drive_cache: bool = False,
    hub_token: str = "",
    hf_endpoint: str = "",
    disk_required_gb: float = 0.0,
    prefer_fp16: bool = True,
) -> str:
    source_repr = ascii(hub_source or "huggingface")
    repo_repr = ascii(repo_id or "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    use_drive_repr = repr(bool(use_drive_cache))
    token_repr = ascii(hub_token or "")
    hf_ep_repr = ascii(hf_endpoint or "")
    disk_req_val = round(max(0.0, float(disk_required_gb or 0.0)), 2)
    prefer_fp16_repr = repr(bool(prefer_fp16))
    return f"""import os
import re
import shutil
import subprocess
import time

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HUB_SOURCE = {source_repr}
REPO_ID = {repo_repr}
HUB_TOKEN = {token_repr}
HF_ENDPOINT = {hf_ep_repr}
DISK_REQUIRED_GB = {disk_req_val}
PREFER_FP16 = {prefer_fp16_repr}
USE_DRIVE_CACHE = {use_drive_repr}

if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    print("[hub-mirror] Using HF_ENDPOINT=" + HF_ENDPOINT, flush=True)
if HUB_TOKEN:
    os.environ["HF_TOKEN"] = HUB_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HUB_TOKEN
else:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

LOCAL_ROOT = "/content/hub_video_models"
DRIVE_MOUNT = "/content/drive/MyDrive"
DRIVE_CACHE_ROOT = os.path.join(DRIVE_MOUNT, "colab2api_cache", "hub-video")
DRIVE_READY = bool(USE_DRIVE_CACHE and os.path.isdir(DRIVE_MOUNT))
os.makedirs(LOCAL_ROOT, exist_ok=True)
{_SYNC_TREE_SNIPPET}
{_DISK_ENOSPC_HELPER_SNIPPET}
{_HF_SMART_IGNORE_SNIPPET}

t0 = time.time()
slug = re.sub(r"[^a-zA-Z0-9._-]+", "__", REPO_ID.strip()).strip("_") or "video_model"
local_repo = os.path.join(LOCAL_ROOT, slug)
drive_repo = os.path.join(DRIVE_CACHE_ROOT, slug)

if os.path.isfile(os.path.join(local_repo, "model_index.json")):
    print("[SKIP existing] %s at %s" % (REPO_ID, local_repo), flush=True)
elif DRIVE_READY and os.path.isfile(os.path.join(drive_repo, "model_index.json")):
    _check_disk_space_enospc(DISK_REQUIRED_GB)
    print("[DRIVE CACHE HIT] Staging %s -> %s ..." % (REPO_ID, local_repo), flush=True)
    n_copied = _sync_tree(drive_repo, local_repo)
    print("[STAGED] %d files in %.1fs" % (n_copied, time.time() - t0), flush=True)
else:
    _check_disk_space_enospc(DISK_REQUIRED_GB)
    print("[DOWNLOADING VIDEO REPO] (%s) %s ..." % (HUB_SOURCE, REPO_ID), flush=True)
    if HUB_SOURCE == "modelscope":
        from modelscope.hub.api import HubApi
        from modelscope.hub.snapshot_download import snapshot_download as ms_snap

        if HUB_TOKEN:
            HubApi().login(HUB_TOKEN)
        ms_snap(model_id=REPO_ID, local_dir=local_repo)
    else:
        from huggingface_hub import snapshot_download

        ignore_pats = _compute_hf_ignore_patterns(
            REPO_ID,
            token=HUB_TOKEN,
            is_diffusers=True,
            prefer_fp16=PREFER_FP16,
        )
        snapshot_download(
            repo_id=REPO_ID,
            local_dir=local_repo,
            token=(HUB_TOKEN if HUB_TOKEN else False),
            ignore_patterns=ignore_pats,
        )
    cache_sub = os.path.join(local_repo, ".cache")
    if os.path.exists(cache_sub):
        shutil.rmtree(cache_sub, ignore_errors=True)
    if DRIVE_READY:
        try:
            os.makedirs(DRIVE_CACHE_ROOT, exist_ok=True)
            _sync_tree(local_repo, drive_repo)
        except Exception as exc:
            print("[DRIVE CACHE WARNING] " + str(exc), flush=True)

with open("/content/hub_video_model_source.txt", "w", encoding="utf-8") as mf:
    mf.write(local_repo + "\\n")

print("Hub Video model ready (%s) in %.1fs" % (local_repo, time.time() - t0), flush=True)
r = subprocess.run("df -h /content", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("DOWNLOAD_HUB_VIDEO_DONE", flush=True)
"""


def _hub_video_start_or_refresh_script(
    *,
    repo_id: str,
    served_model_name: str,
    offload_mode: str = "auto",
    max_width: int = 720,
    max_height: int = 720,
    max_frames: int = 49,
    vae_tiling: bool = True,
    vae_slicing: bool = True,
    dtype: str = "auto",
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hub_token: str = "",
    hf_endpoint: str = "",
    refresh_only: bool = False,
) -> str:
    server_repr = ascii(HUB_VIDEO_SERVER_SOURCE)
    repo_repr = ascii(repo_id or "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    served_repr = ascii(served_model_name or repo_id or "hub-video-diffusers")
    offload_repr = ascii(offload_mode or "auto")
    dtype_repr = ascii(dtype or "auto")
    auth_token_repr = ascii(auth_token or "")
    hub_token_repr = ascii(hub_token or "")
    hf_ep_repr = ascii(hf_endpoint or "")
    max_w = max(256, min(1280, int(max_width or 720)))
    max_h = max(256, min(1280, int(max_height or 720)))
    max_f = max(9, min(161, int(max_frames or 49)))

    tunnel_block = _tunnel_snippet(
        port=8192,
        cf_log="/content/cloudflared_hub_video.log",
        url_file="/content/hub_video_public_url.txt",
        health_path="/health",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker=("REFRESH_TUNNEL_DONE" if refresh_only else "START_HUB_VIDEO_DONE"),
    )

    if refresh_only:
        launch_block = """
if _is_worker_healthy():
    print("Hub Video server is already healthy on 127.0.0.1:8192; keeping VRAM warm.", flush=True)
else:
    print("Hub Video server is not listening on 127.0.0.1:8192; starting worker ...", flush=True)
    _launch_worker("a")
"""
    else:
        launch_block = """
subprocess.run("pkill -f '[h]ub_video_server.py' || true", shell=True)
subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(2)
_launch_worker("w")
"""

    return f"""import os
import re
import subprocess
import sys
import time
import urllib.request

SERVER_PATH = "/content/hub_video_server.py"
SERVER_LOG = "/content/hub_video_server.log"
TOKEN_FILE = "/content/hub_video_worker_token.txt"
SOURCE_FILE = "/content/hub_video_model_source.txt"

WORKER_TOKEN = {auth_token_repr}
HUB_TOKEN = {hub_token_repr}
HF_ENDPOINT = {hf_ep_repr}
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
DEFAULT_REPO = {repo_repr}
SERVED_MODEL = {served_repr}
OFFLOAD_MODE = {offload_repr}
DTYPE_PREF = {dtype_repr}
MAX_WIDTH = {max_w}
MAX_HEIGHT = {max_h}
MAX_FRAMES = {max_f}
VAE_TILING = {repr(bool(vae_tiling))}
VAE_SLICING = {repr(bool(vae_slicing))}

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.isfile(TOKEN_FILE):
    if {repr(refresh_only)}:
        try:
            WORKER_TOKEN = open(TOKEN_FILE, "r", encoding="utf-8").read().strip()
        except OSError:
            pass
    else:
        try:
            os.unlink(TOKEN_FILE)
        except OSError:
            pass

MODEL_SOURCE = DEFAULT_REPO
if os.path.isfile(SOURCE_FILE):
    try:
        s_val = open(SOURCE_FILE, "r", encoding="utf-8").read().strip()
        if s_val:
            MODEL_SOURCE = s_val
    except OSError:
        pass


def _is_worker_healthy():
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8192/health", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def _launch_worker(log_mode):
    with open(SERVER_PATH, "w", encoding="utf-8") as f:
        f.write({server_repr})
    srv_env = os.environ.copy()
    srv_env["HUB_VIDEO_MODEL_SOURCE"] = MODEL_SOURCE
    srv_env["HUB_SERVED_MODEL"] = SERVED_MODEL
    srv_env["HUB_OFFLOAD_MODE"] = OFFLOAD_MODE
    srv_env["HUB_MAX_WIDTH"] = str(MAX_WIDTH)
    srv_env["HUB_MAX_HEIGHT"] = str(MAX_HEIGHT)
    srv_env["HUB_MAX_FRAMES"] = str(MAX_FRAMES)
    srv_env["HUB_VAE_TILING"] = "1" if VAE_TILING else "0"
    srv_env["HUB_VAE_SLICING"] = "1" if VAE_SLICING else "0"
    srv_env["HUB_DTYPE"] = DTYPE_PREF
    srv_env["PREWARM_HUB_VIDEO"] = "1"
    if HF_ENDPOINT:
        srv_env["HF_ENDPOINT"] = HF_ENDPOINT
    if WORKER_TOKEN:
        srv_env["COLAB2API_WORKER_TOKEN"] = WORKER_TOKEN
    if HUB_TOKEN:
        srv_env["HF_TOKEN"] = HUB_TOKEN
        srv_env["HUGGING_FACE_HUB_TOKEN"] = HUB_TOKEN
    else:
        srv_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    with open(SERVER_LOG, log_mode, encoding="utf-8") as log_f:
        subprocess.Popen(
            [sys.executable, SERVER_PATH],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=srv_env,
            start_new_session=True,
        )
    print("Started Hub Video server, waiting for http://127.0.0.1:8192/health ...", flush=True)
    ok_local = False
    for _i in range(60):
        if _is_worker_healthy():
            ok_local = True
            break
        if _i > 0 and _i % 5 == 0:
            print("  waiting for Hub Video worker (%ds)..." % (_i * 2), flush=True)
        time.sleep(2)
    if not ok_local:
        if os.path.exists(SERVER_LOG):
            print(open(SERVER_LOG, errors="replace").read()[-3000:], flush=True)
        raise RuntimeError("Hub Video Diffusers worker server failed to start")

{launch_block}
{tunnel_block}
"""


# ---------------------------------------------------------------------------
# Public Script Dispatchers
# ---------------------------------------------------------------------------


def get_hub_runtime_scripts(
    recipe_id: str,
    *,
    gpu_tier: str = "L4",
    extra_config: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, str, str]]:
    """Return ordered `(stage, filename, pure_ascii_script)` steps for a Hub runtime."""
    opts = _extract_hub_opts(extra_config)
    limits = opts["vram_limits"]
    cfg = opts["raw_cfg"]
    tier = (gpu_tier or "L4").upper()

    if recipe_id == "hub-llm-vllm":
        repo_id = opts["repo_id"] or "Qwen/Qwen2.5-7B-Instruct"
        max_len = int(limits.get("max_model_len") or cfg.get("max_model_len") or 8192)
        gpu_util = float(limits.get("gpu_memory_utilization") or cfg.get("gpu_memory_utilization") or 0.88)
        dtype = str(limits.get("dtype") or cfg.get("dtype") or ("float16" if tier == "T4" else "auto"))
        quant = str(limits.get("quantization") or cfg.get("quantization") or "").strip()
        if quant in ("auto", "none", "bf16", "fp16", "fp32"):
            quant = ""
        enforce_eager = bool(limits.get("enforce_eager", cfg.get("enforce_eager", tier == "T4")))
        tp_size = int(limits.get("tensor_parallel_size") or cfg.get("tensor_parallel_size") or 1)
        return [
            ("installing", "setup_hub_vllm.py", _hub_vllm_setup_script(hub_source=opts["hub_source"], quantization=quant)),
            (
                "downloading",
                "download_hub_vllm.py",
                _hub_vllm_download_script(
                    hub_source=opts["hub_source"],
                    repo_id=repo_id,
                    use_drive_cache=opts["use_drive_cache"],
                    hub_token=opts["hub_token"],
                    hf_endpoint=opts["hf_endpoint"],
                    disk_required_gb=opts["disk_required_gb"],
                ),
            ),
            (
                "starting",
                "start_hub_vllm.py",
                _hub_vllm_start_or_refresh_script(
                    repo_id=repo_id,
                    served_model_name=opts["served_model_name"],
                    max_model_len=max_len,
                    gpu_memory_utilization=gpu_util,
                    dtype=dtype,
                    quantization=quant,
                    enforce_eager=enforce_eager,
                    tensor_parallel_size=tp_size,
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                    hub_token=opts["hub_token"],
                    hf_endpoint=opts["hf_endpoint"],
                    refresh_only=False,
                ),
            ),
        ]

    if recipe_id == "hub-llm-ollama":
        repo_id = opts["repo_id"] or "qwen3:8b"
        num_ctx = int(limits.get("num_ctx") or cfg.get("context_length") or cfg.get("num_ctx") or 8192)
        num_parallel = int(limits.get("num_parallel") or cfg.get("num_parallel") or 1)
        return [
            ("installing", "setup_hub_ollama.py", _hub_ollama_setup_script(hub_source=opts["hub_source"])),
            (
                "downloading",
                "download_hub_ollama.py",
                _hub_ollama_download_script(
                    hub_source=opts["hub_source"],
                    repo_id=repo_id,
                    served_model_name=opts["served_model_name"],
                    gguf_filename=opts["gguf_filename"],
                    file_url=opts["file_url"],
                    num_ctx=num_ctx,
                    num_parallel=num_parallel,
                    use_drive_cache=opts["use_drive_cache"],
                    hub_token=opts["hub_token"],
                    hf_endpoint=opts["hf_endpoint"],
                    disk_required_gb=opts["disk_required_gb"],
                ),
            ),
            (
                "starting",
                "start_hub_ollama.py",
                _hub_ollama_start_or_refresh_script(
                    repo_id=repo_id,
                    served_model_name=opts["served_model_name"],
                    num_ctx=num_ctx,
                    num_parallel=num_parallel,
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                    hf_endpoint=opts["hf_endpoint"],
                    refresh_only=False,
                ),
            ),
        ]

    if recipe_id == "hub-image-diffusers":
        repo_id = opts["repo_id"] or "stabilityai/stable-diffusion-xl-base-1.0"
        offload = str(limits.get("offload_mode") or cfg.get("offload_mode") or "auto")
        max_w = int(limits.get("max_width") or cfg.get("max_resolution") or 1024)
        max_h = int(limits.get("max_height") or cfg.get("max_resolution") or 1024)
        vae_tiling = bool(limits.get("vae_tiling", True))
        vae_slicing = bool(limits.get("vae_slicing", True))
        dtype = str(limits.get("dtype") or ("float16" if tier == "T4" else "bfloat16"))
        return [
            (
                "installing",
                "setup_hub_image.py",
                _hub_image_setup_script(hub_source=opts["hub_source"], precision=opts["precision"]),
            ),
            (
                "downloading",
                "download_hub_image.py",
                _hub_image_download_script(
                    hub_source=opts["hub_source"],
                    repo_id=repo_id,
                    file_url=opts["file_url"],
                    is_single_file=opts["is_single_file"],
                    is_lora=opts["is_lora"],
                    base_model_repo=opts["base_model_repo"],
                    lora_repo=opts["lora_repo"],
                    lora_url=opts["lora_url"],
                    use_drive_cache=opts["use_drive_cache"],
                    hub_token=opts["hub_token"],
                    hf_endpoint=opts["hf_endpoint"],
                    disk_required_gb=opts["disk_required_gb"],
                    prefer_fp16=(opts["precision"] != "fp32" and dtype.lower() != "float32"),
                ),
            ),
            (
                "starting",
                "start_hub_image.py",
                _hub_image_start_or_refresh_script(
                    repo_id=repo_id,
                    served_model_name=opts["served_model_name"],
                    base_model=opts["base_model"],
                    base_model_repo=opts["base_model_repo"],
                    lora_scale=opts["lora_scale"],
                    offload_mode=offload,
                    max_width=max_w,
                    max_height=max_h,
                    vae_tiling=vae_tiling,
                    vae_slicing=vae_slicing,
                    dtype=dtype,
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                    hub_token=opts["hub_token"],
                    hf_endpoint=opts["hf_endpoint"],
                    refresh_only=False,
                ),
            ),
        ]

    if recipe_id == "hub-video-diffusers":
        repo_id = opts["repo_id"] or "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        offload = str(limits.get("offload_mode") or cfg.get("offload_mode") or "auto")
        max_w = int(limits.get("max_width") or cfg.get("max_resolution") or 720)
        max_h = int(limits.get("max_height") or cfg.get("max_resolution") or 720)
        max_f = int(limits.get("max_frames") or cfg.get("max_frames") or 49)
        vae_tiling = bool(limits.get("vae_tiling", True))
        vae_slicing = bool(limits.get("vae_slicing", True))
        dtype = str(limits.get("dtype") or ("float16" if tier == "T4" else "bfloat16"))
        return [
            ("installing", "setup_hub_video.py", _hub_video_setup_script(hub_source=opts["hub_source"])),
            (
                "downloading",
                "download_hub_video.py",
                _hub_video_download_script(
                    hub_source=opts["hub_source"],
                    repo_id=repo_id,
                    use_drive_cache=opts["use_drive_cache"],
                    hub_token=opts["hub_token"],
                    hf_endpoint=opts["hf_endpoint"],
                    disk_required_gb=opts["disk_required_gb"],
                    prefer_fp16=(opts["precision"] != "fp32" and dtype.lower() != "float32"),
                ),
            ),
            (
                "starting",
                "start_hub_video.py",
                _hub_video_start_or_refresh_script(
                    repo_id=repo_id,
                    served_model_name=opts["served_model_name"],
                    offload_mode=offload,
                    max_width=max_w,
                    max_height=max_h,
                    max_frames=max_f,
                    vae_tiling=vae_tiling,
                    vae_slicing=vae_slicing,
                    dtype=dtype,
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                    hub_token=opts["hub_token"],
                    hf_endpoint=opts["hf_endpoint"],
                    refresh_only=False,
                ),
            ),
        ]

    raise ValueError(f"Unknown Hub runtime_id: {recipe_id!r}")


def get_hub_refresh_tunnel_script(
    recipe_id: str,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Return non-destructive `(filename, pure_ascii_script)` that refreshes ONLY cloudflared."""
    opts = _extract_hub_opts(extra_config)
    limits = opts["vram_limits"]
    cfg = opts["raw_cfg"]

    if recipe_id == "hub-llm-vllm":
        quant = str(limits.get("quantization") or cfg.get("quantization") or "").strip()
        if quant in ("auto", "none", "bf16", "fp16", "fp32"):
            quant = ""
        return (
            "refresh_hub_vllm_tunnel.py",
            _hub_vllm_start_or_refresh_script(
                repo_id=opts["repo_id"] or "Qwen/Qwen2.5-7B-Instruct",
                served_model_name=opts["served_model_name"],
                max_model_len=int(limits.get("max_model_len") or cfg.get("max_model_len") or 8192),
                gpu_memory_utilization=float(limits.get("gpu_memory_utilization") or cfg.get("gpu_memory_utilization") or 0.88),
                dtype=str(limits.get("dtype") or cfg.get("dtype") or "auto"),
                quantization=quant,
                enforce_eager=bool(limits.get("enforce_eager", cfg.get("enforce_eager", False))),
                tensor_parallel_size=int(limits.get("tensor_parallel_size") or cfg.get("tensor_parallel_size") or 1),
                cloudflared_token=opts["cloudflared_token"],
                custom_domain=opts["custom_domain"],
                auth_token=opts["auth_token"],
                hub_token=opts["hub_token"],
                hf_endpoint=opts["hf_endpoint"],
                refresh_only=True,
            ),
        )

    if recipe_id == "hub-llm-ollama":
        return (
            "refresh_hub_ollama_tunnel.py",
            _hub_ollama_start_or_refresh_script(
                repo_id=opts["repo_id"] or "qwen3:8b",
                served_model_name=opts["served_model_name"],
                num_ctx=int(limits.get("num_ctx") or cfg.get("num_ctx") or 8192),
                num_parallel=int(limits.get("num_parallel") or cfg.get("num_parallel") or 1),
                cloudflared_token=opts["cloudflared_token"],
                custom_domain=opts["custom_domain"],
                auth_token=opts["auth_token"],
                hf_endpoint=opts["hf_endpoint"],
                refresh_only=True,
            ),
        )

    if recipe_id == "hub-image-diffusers":
        return (
            "refresh_hub_image_tunnel.py",
            _hub_image_start_or_refresh_script(
                repo_id=opts["repo_id"] or "stabilityai/stable-diffusion-xl-base-1.0",
                served_model_name=opts["served_model_name"],
                base_model=opts["base_model"],
                base_model_repo=opts["base_model_repo"],
                lora_scale=opts["lora_scale"],
                offload_mode=str(limits.get("offload_mode") or cfg.get("offload_mode") or "auto"),
                max_width=int(limits.get("max_width") or cfg.get("max_resolution") or 1024),
                max_height=int(limits.get("max_height") or cfg.get("max_resolution") or 1024),
                vae_tiling=bool(limits.get("vae_tiling", True)),
                vae_slicing=bool(limits.get("vae_slicing", True)),
                dtype=str(limits.get("dtype") or "bfloat16"),
                cloudflared_token=opts["cloudflared_token"],
                custom_domain=opts["custom_domain"],
                auth_token=opts["auth_token"],
                hub_token=opts["hub_token"],
                hf_endpoint=opts["hf_endpoint"],
                refresh_only=True,
            ),
        )

    if recipe_id == "hub-video-diffusers":
        return (
            "refresh_hub_video_tunnel.py",
            _hub_video_start_or_refresh_script(
                repo_id=opts["repo_id"] or "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                served_model_name=opts["served_model_name"],
                offload_mode=str(limits.get("offload_mode") or cfg.get("offload_mode") or "auto"),
                max_width=int(limits.get("max_width") or cfg.get("max_resolution") or 720),
                max_height=int(limits.get("max_height") or cfg.get("max_resolution") or 720),
                max_frames=int(limits.get("max_frames") or cfg.get("max_frames") or 49),
                vae_tiling=bool(limits.get("vae_tiling", True)),
                vae_slicing=bool(limits.get("vae_slicing", True)),
                dtype=str(limits.get("dtype") or "bfloat16"),
                cloudflared_token=opts["cloudflared_token"],
                custom_domain=opts["custom_domain"],
                auth_token=opts["auth_token"],
                hub_token=opts["hub_token"],
                hf_endpoint=opts["hf_endpoint"],
                refresh_only=True,
            ),
        )

    raise ValueError(f"Unknown Hub runtime_id: {recipe_id!r}")


def get_hub_hot_restart_script(
    recipe_id: str,
    *,
    gpu_tier: str = "L4",
    extra_config: Optional[Dict[str, Any]] = None,
    auth_token: Optional[str] = None,
) -> Tuple[str, str]:
    """Return `(filename, pure_ascii_script)` that hot-restarts ONLY worker + tunnel with updated vram_limits."""
    cfg = dict(extra_config or {})
    if auth_token and not cfg.get("auth_token"):
        cfg["auth_token"] = auth_token
    steps = get_hub_runtime_scripts(recipe_id, gpu_tier=gpu_tier, extra_config=cfg)
    for stage, fname, script in steps:
        if stage == "starting":
            return fname, script
    raise ValueError(f"Hub runtime {recipe_id!r} has no starting step")
