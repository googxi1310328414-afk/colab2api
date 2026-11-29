"""Colab GPU VRAM pre-flight estimator and anti-OOM hard-block guardrail."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from colab2api.recipes import GPU_CATALOG


# Real usable VRAM on Google Colab accelerators (accounts for CUDA context & driver reserve).
COLAB_USABLE_VRAM_GB: Dict[str, float] = {
    "T4": 15.0,
    "L4": 22.0,
    "A100": 79.0,
    "H100": 79.0,
    "G4": 95.0,
    "CPU": 0.0,
}

# Standard free local NVMe/SSD space under `/content` on Google Colab runtimes.
COLAB_DISK_USABLE_GB: float = 195.0

# Realistic sustained download throughput (MB/s) on Colab VMs by Model Hub source.
SOURCE_DOWNLOAD_MB_S: Dict[str, float] = {
    "huggingface": 180.0,
    "modelscope": 180.0,
    "ollama": 90.0,
    "civitai": 65.0,
}

# CUDA SM compute capability per Colab GPU tier (FP8 native requires >= 8.9; BF16 native requires >= 8.0).
GPU_COMPUTE_CAPABILITY: Dict[str, float] = {
    "T4": 7.5,
    "A100": 8.0,
    "L4": 8.9,
    "H100": 9.0,
    "G4": 12.0,
    "CPU": 0.0,
}

# Curated open-source base model pairings for LoRA adapters (SDXL / Flux / SD1.5 / Pony / Illustrious / SD3.5).
LORA_BASE_MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "name": "SDXL Base 1.0 (官方 6.9GB)",
        "base_family": "SDXL 1.0",
        "source": "huggingface",
        "gated": False,
        "approx_gb": 6.9,
    },
    {
        "repo_id": "RunDiffusion/Juggernaut-XL-v9",
        "name": "Juggernaut XL v9 (写实 SDXL 6.6GB)",
        "base_family": "SDXL 1.0",
        "source": "huggingface",
        "gated": False,
        "approx_gb": 6.6,
    },
    {
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "name": "FLUX.1-schnell (Apache 2.0 4步 31.4GB)",
        "base_family": "Flux.1 S",
        "source": "huggingface",
        "gated": False,
        "approx_gb": 31.4,
    },
    {
        "repo_id": "black-forest-labs/FLUX.1-dev",
        "name": "FLUX.1-dev (官方精绘 · 需 HF Token)",
        "base_family": "Flux.1 D",
        "source": "huggingface",
        "gated": True,
        "approx_gb": 31.4,
    },
    {
        "repo_id": "sd-legacy/stable-diffusion-v1-5",
        "name": "Stable Diffusion 1.5 (轻量 2.4GB)",
        "base_family": "SD 1.5",
        "source": "huggingface",
        "gated": False,
        "approx_gb": 2.4,
    },
    {
        "repo_id": "AstraliteHeart/pony-diffusion-v6",
        "name": "Pony Diffusion V6 XL (6.9GB)",
        "base_family": "Pony",
        "source": "huggingface",
        "gated": False,
        "approx_gb": 6.9,
    },
    {
        "repo_id": "OnomaAIResearch/Illustrious-xl-early-release-v0",
        "name": "Illustrious XL v0.1 (6.9GB)",
        "base_family": "Illustrious",
        "source": "huggingface",
        "gated": False,
        "approx_gb": 6.9,
    },
    {
        "repo_id": "stabilityai/stable-diffusion-3.5-medium",
        "name": "SD 3.5 Medium (10.5GB · 需 HF Token)",
        "base_family": "SD 3.5",
        "source": "huggingface",
        "gated": True,
        "approx_gb": 10.5,
    },
]


def get_suggested_base_models(base_model: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return curated base model pairings ordered by best match to `base_model` family."""
    hint = (base_model or "").strip().lower()

    def _score(entry: Dict[str, Any]) -> int:
        fam = str(entry.get("base_family") or "").lower()
        rid = str(entry.get("repo_id") or "").lower()
        if not hint:
            return 1 if "sdxl" in fam else 2
        if "flux" in hint:
            if "flux.1 d" in hint or "dev" in hint:
                return 0 if "flux.1-dev" in rid else (1 if "flux" in fam else 5)
            return 0 if "flux.1-schnell" in rid else (1 if "flux" in fam else 5)
        if "pony" in hint:
            return 0 if "pony" in fam else (1 if "sdxl" in fam else 5)
        if "illustrious" in hint or "noobai" in hint:
            return 0 if "illustrious" in fam else (1 if "sdxl" in fam else 5)
        if "sd 1.5" in hint or "sd1.5" in hint or "sd15" in hint or "v1-5" in hint:
            return 0 if "sd 1.5" in fam else 5
        if "sd 3" in hint or "sd3" in hint:
            return 0 if "sd 3" in fam else 5
        if "sdxl" in hint or "xl" in hint:
            return 0 if "sdxl" in fam else 5
        return 2

    ranked = sorted(LORA_BASE_MODEL_CATALOG, key=_score)
    return [dict(item) for item in ranked]

# Canonical evaluation order from cheapest/smallest GPU to largest flagship GPU.
GPU_MATRIX_ORDER: Tuple[str, ...] = ("T4", "L4", "A100", "H100", "G4")

# Bytes per parameter (including quantization scales / block metadata overhead).
PRECISION_BYTES_PER_PARAM: Dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.06,
    "int8": 1.08,
    "q8_0": 1.10,
    "q6_k": 0.84,
    "q5_k_m": 0.72,
    "q4_k_m": 0.60,
    "int4": 0.60,
    "awq": 0.58,
    "gptq": 0.58,
    "nf4": 0.60,
    "nvfp4": 0.56,
    "q3_k_m": 0.48,
    "q2_k": 0.38,
}

VALID_PRECISIONS = frozenset({"auto", *PRECISION_BYTES_PER_PARAM.keys()})
VALID_OFFLOAD_MODES = frozenset({"auto", "none", "model", "sequential"})
VALID_MODALITIES = frozenset({"text", "image", "video"})

# Fallback base weight sizes (in GB at BF16/FP16) when neither weight_bytes nor param count is known.
_IMAGE_FAMILY_BF16_GB: Tuple[Tuple[str, float], ...] = (
    ("flux.2", 32.0),
    ("flux2", 32.0),
    ("flux-2", 32.0),
    ("qwen-image", 24.0),
    ("qwen_image", 24.0),
    ("flux", 23.5),
    ("sd3.5-large", 17.5),
    ("sd3.5-medium", 10.5),
    ("sd3", 16.0),
    ("hunyuan-dit", 11.0),
    ("kolors", 12.0),
    ("z-image", 12.0),
    ("auraflow", 14.0),
    ("aura-flow", 14.0),
    ("pixart", 8.5),
    ("sana", 7.5),
    ("sdxl", 6.9),
    ("pony", 6.9),
    ("illustrious", 6.9),
    ("juggernaut", 6.9),
    ("realvis", 6.9),
    ("dreamshaper", 6.9),
    ("playground-v2", 6.9),
    ("sd-1.5", 2.4),
    ("sd1.5", 2.4),
    ("sd_1.5", 2.4),
    ("stable-diffusion-v1", 2.4),
    ("realisticvision", 2.4),
)

_VIDEO_FAMILY_BF16_GB: Tuple[Tuple[str, float], ...] = (
    ("minimax", 38.0),
    ("wan2.2", 28.0),
    ("wan-2.2", 28.0),
    ("wan2.1", 28.0),
    ("wan-2.1", 28.0),
    ("hunyuanvideo", 26.0),
    ("hunyuan-video", 26.0),
    ("mochi", 22.0),
    ("skyreels", 26.0),
    ("cogvideox-5b", 14.5),
    ("cogvideox-2b", 7.5),
    ("cogvideo", 14.0),
    ("ltx-video", 8.5),
    ("ltxvideo", 8.5),
    ("svd", 9.5),
    ("stable-video", 9.5),
    ("allegro", 12.0),
    ("pyramid-flow", 10.0),
)

_TEXT_FAMILY_PARAMS_B: Tuple[Tuple[str, float], ...] = (
    ("deepseek-v3", 671.0),
    ("deepseek-r1", 8.0),
    ("llama-3.3", 70.0),
    ("llama3.3", 70.0),
    ("llama-3.2", 3.0),
    ("llama3.2", 3.0),
    ("llama-3.1", 8.0),
    ("llama3.1", 8.0),
    ("llama-3", 8.0),
    ("llama3", 8.0),
    ("mixtral", 46.7),
    ("mistral-small", 24.0),
    ("mistral-large", 123.0),
    ("mistral", 7.2),
    ("qwen3", 8.0),
    ("qwen2.5", 7.6),
    ("gemma3", 12.0),
    ("gemma-3", 12.0),
    ("gemma-2", 9.0),
    ("gemma2", 9.0),
    ("phi-4", 14.0),
    ("phi4", 14.0),
    ("phi-3", 3.8),
    ("glm-4", 9.0),
    ("nomic-embed", 0.14),
    ("bge-m3", 0.57),
    ("bge-large", 0.34),
)

# Regex patterns for parameter count extraction (order matters).
_RE_MOE_EXPERTS = re.compile(r"(?<![a-z0-9])(\d{1,2})\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?![a-z0-9])")
_RE_ACTIVE_SUFFIX = re.compile(r"[-_ ]+[aA]\d+(?:\.\d+)?[bB](?![a-z0-9])")
_RE_SCOUT_STYLE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*[bB][-_ ]+(\d{1,3})[eE](?![a-z0-9])")
_RE_BILLIONS = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*[bB](?![a-z0-9])")
_RE_MILLIONS = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*[mM](?![a-z0-9])")


def parse_param_billions(text: Optional[str]) -> Optional[float]:
    """Extract total model parameter count (in billions) from repo ID or model name.

    Handles dense sizes (`7B`, `14B`, `1.5B`, `500M`), MoE (`8x7B` -> ~46.7B),
    and active-parameter suffixes (`Qwen3-30B-A3B` -> 30.0B, NOT 3B).
    """
    if not text:
        return None
    raw = str(text).strip()
    if not raw:
        return None

    # Remove active-parameter suffix like "-A3B" or "-A37B" so total parameter count wins.
    cleaned = _RE_ACTIVE_SUFFIX.sub("", raw)

    # MoE format: 8x7B, 8x22B
    m_moe = _RE_MOE_EXPERTS.search(cleaned)
    if m_moe:
        n_exp = int(m_moe.group(1))
        per_b = float(m_moe.group(2))
        if 2 <= n_exp <= 64 and 0.1 <= per_b <= 200.0:
            # Shared attention/embeddings reduce raw product by ~16% (e.g. 8x7B = 46.7B).
            return round(n_exp * per_b * 0.835, 2)

    # Llama-4 style: 17B-16E -> ~17 * 16 * 0.40 = 109B
    m_scout = _RE_SCOUT_STYLE.search(cleaned)
    if m_scout:
        active_b = float(m_scout.group(1))
        experts = int(m_scout.group(2))
        if experts >= 4 and active_b >= 1.0:
            return round(active_b * (1.0 + (experts - 1) * 0.36), 1)

    # Dense billions: 7B, 14B, 32B, 70B, 1.5B, 0.5B
    matches_b = _RE_BILLIONS.findall(cleaned)
    if matches_b:
        vals = [float(v) for v in matches_b if 0.05 <= float(v) <= 2000.0]
        if vals:
            return round(max(vals), 2)

    # Dense millions: 500M, 350M, 800M (ignore tiny numbers like 1m/2m context tokens)
    matches_m = _RE_MILLIONS.findall(cleaned)
    if matches_m:
        vals_m = [float(v) for v in matches_m if 50.0 <= float(v) <= 999.0]
        if vals_m:
            return round(max(vals_m) / 1000.0, 3)

    return None


def detect_precision_from_name(
    text: Optional[str],
    *,
    source: str = "huggingface",
    is_gguf: bool = False,
    fallback_gguf: bool = True,
) -> Optional[str]:
    """Infer native weight precision/quantization from repo name, tags, or filename.

    When `fallback_gguf=False`, only explicit quantization tags (`q4_k_m`, `q8_0`, `fp8`,
    `bf16`, etc.) match — allowing callers with exact `weight_bytes` + `param_billions`
    to infer the actual quantization from bytes-per-parameter before falling back to `q4_k_m`.
    """
    low = (text or "").lower()

    # Specific quant tags first (longest/most specific match first).
    ordered_hints: Tuple[Tuple[Tuple[str, ...], str], ...] = (
        (("q4_k_m", "q4_k_s", "q4_0", "iq4_xs", "iq4_nl"), "q4_k_m"),
        (("q5_k_m", "q5_k_s", "q5_0"), "q5_k_m"),
        (("q6_k",), "q6_k"),
        (("q8_0", "q8_k"), "q8_0"),
        (("q3_k_m", "q3_k_s", "q3_k_l"), "q3_k_m"),
        (("q2_k",), "q2_k"),
        (("nvfp4", "fp4"), "nvfp4"),
        (("awq",), "awq"),
        (("gptq",), "gptq"),
        (("bnb-4bit", "bnb_4bit", "4bit", "int4", "nf4", "w4a16"), "int4"),
        (("fp8", "float8", "e4m3", "f8_e4m3"), "fp8"),
        (("int8", "8bit", "w8a8", "w8a16"), "int8"),
        (("bf16", "bfloat16"), "bf16"),
        (("fp16", "float16", "f16"), "fp16"),
        (("fp32", "float32", "f32"), "fp32"),
    )
    for tokens, prec in ordered_hints:
        for tok in tokens:
            if tok in low:
                return prec

    if fallback_gguf and (is_gguf or "gguf" in low or source == "ollama"):
        return "q4_k_m"
    return None


def normalize_precision(precision: Optional[str], quantization: Optional[str] = None) -> str:
    """Resolve user-supplied `precision` and alias `quantization` into a canonical precision key."""
    cand_q = (quantization or "").strip().lower()
    cand_p = (precision or "auto").strip().lower()

    aliases = {
        "none": "auto",
        "default": "auto",
        "bfloat16": "bf16",
        "float16": "fp16",
        "half": "fp16",
        "float32": "fp32",
        "float8": "fp8",
        "8bit": "int8",
        "4bit": "int4",
        "bitsandbytes": "int4",
        "bnb": "int4",
    }
    cand_q = aliases.get(cand_q, cand_q)
    cand_p = aliases.get(cand_p, cand_p)

    # Explicit quantization overrides precision="auto"
    if cand_q and cand_q != "auto" and cand_q in PRECISION_BYTES_PER_PARAM:
        return cand_q
    if cand_p in VALID_PRECISIONS:
        return cand_p
    return "auto"


def _snap_dim(val: int, *, low: int = 256, high: int = 2048, step: int = 16) -> int:
    clamped = max(low, min(high, int(val)))
    return max(low, int(round(clamped / step) * step))


def _infer_base_bf16_gb(
    modality: str,
    combined_name: str,
    param_billions: Optional[float],
) -> Tuple[float, Optional[float], str]:
    """Return `(bf16_weights_gb, effective_param_billions, estimation_basis)`."""
    low = combined_name.lower()

    if param_billions is not None and param_billions > 0:
        # 1B params * 2 bytes = 1.8626 GiB; use conservative 1.98 GB/B to include embeddings/buffers.
        return round(param_billions * 1.98, 2), float(param_billions), "param_count"

    if modality == "image":
        for key, gb in _IMAGE_FAMILY_BF16_GB:
            if key in low:
                return gb, round(gb / 2.0, 2), f"family:{key}"
        return 8.0, 4.0, "modality_default"

    if modality == "video":
        for key, gb in _VIDEO_FAMILY_BF16_GB:
            if key in low:
                return gb, round(gb / 2.0, 2), f"family:{key}"
        return 16.0, 8.0, "modality_default"

    # text
    for key, pb in _TEXT_FAMILY_PARAMS_B:
        if key in low:
            return round(pb * 1.98, 2), pb, f"family:{key}"
    return round(7.0 * 1.98, 2), 7.0, "modality_default"


def _build_safe_limits(
    *,
    modality: str,
    gpu_id: str,
    usable_vram_gb: float,
    status: str,
    headroom_gb: float,
    recommended_offload: str,
    precision_effective: str,
    context_length: int,
    max_resolution: int,
    max_frames: int,
    is_ollama_runtime: bool,
) -> Dict[str, Any]:
    """Generate concrete anti-OOM runtime limits for the target GPU & modality."""
    tier = gpu_id.upper()
    dtype_pref = "float16" if tier == "T4" else ("auto" if modality == "text" else "bfloat16")

    if modality == "text":
        if is_ollama_runtime:
            if tier == "CPU":
                num_ctx = min(context_length, 4096)
                num_parallel = 1
            elif status == "safe" and headroom_gb >= 12.0:
                num_ctx = min(context_length, 32768)
                num_parallel = 2
            elif status == "safe":
                num_ctx = min(context_length, 16384)
                num_parallel = 1
            elif status in ("tight", "offload_only"):
                num_ctx = min(context_length, 4096)
                num_parallel = 1
            else:
                num_ctx = min(context_length, 2048)
                num_parallel = 1
            return {
                "runtime_family": "ollama",
                "num_ctx": int(max(512, num_ctx)),
                "num_parallel": int(num_parallel),
                "max_loaded_models": 1,
                "offload_mode": recommended_offload,
            }

        # vLLM safe limits
        if status == "safe":
            gpu_util = 0.86 if tier in ("T4", "L4") else 0.90
            eff_max_len = min(context_length, 8192 if tier == "T4" else (16384 if tier == "L4" else 65536))
            enforce_eager = tier == "T4" or headroom_gb < 3.5
        elif status == "tight":
            gpu_util = 0.90 if tier in ("T4", "L4") else 0.92
            eff_max_len = min(context_length, 4096 if tier in ("T4", "L4") else 16384)
            enforce_eager = True
        else:
            gpu_util = 0.92
            eff_max_len = min(context_length, 4096)
            enforce_eager = True

        vllm_quant: Optional[str] = None
        if precision_effective in ("awq", "gptq", "fp8"):
            vllm_quant = precision_effective
        elif precision_effective in ("int4", "nf4"):
            vllm_quant = "bitsandbytes"
        elif precision_effective == "int8":
            vllm_quant = "bitsandbytes"

        return {
            "runtime_family": "vllm",
            "gpu_memory_utilization": round(gpu_util, 2),
            "max_model_len": int(max(512, eff_max_len)),
            "enforce_eager": bool(enforce_eager),
            "dtype": dtype_pref,
            "quantization": vllm_quant,
            "tensor_parallel_size": 1,
        }

    if modality == "image":
        if tier == "T4":
            cap_res = min(max_resolution, 1024 if status in ("safe", "tight") else 768)
        elif tier == "L4":
            cap_res = min(max_resolution, 1536 if status == "safe" else 1024)
        else:
            cap_res = min(max_resolution, 2048 if status == "safe" else 1536)
        cap_res = _snap_dim(cap_res, low=512, high=2048, step=16)
        return {
            "runtime_family": "diffusers_image",
            "offload_mode": recommended_offload,
            "max_width": cap_res,
            "max_height": cap_res,
            "vae_tiling": True,
            "vae_slicing": bool(status != "safe" or usable_vram_gb <= 24.0),
            "dtype": dtype_pref,
        }

    # video modality
    if tier == "T4":
        cap_res = _snap_dim(min(max_resolution, 512), low=256, high=512, step=16)
        cap_frames = max(9, min(max_frames, 25))
    elif tier == "L4":
        cap_res = _snap_dim(min(max_resolution, 720 if status == "safe" else 640), low=256, high=768, step=16)
        cap_frames = max(9, min(max_frames, 49 if status in ("safe", "tight") else 33))
    else:
        cap_res = _snap_dim(min(max_resolution, 1280 if status == "safe" else 832), low=256, high=1280, step=16)
        cap_frames = max(9, min(max_frames, 129 if status == "safe" else 81))

    return {
        "runtime_family": "diffusers_video",
        "offload_mode": recommended_offload,
        "max_width": cap_res,
        "max_height": cap_res,
        "max_frames": int(cap_frames),
        "vae_tiling": True,
        "vae_slicing": True,
        "dtype": dtype_pref,
    }


def _evaluate_gpu_tier(
    *,
    gpu_id: str,
    modality: str,
    weights_gb: float,
    total_full_gb: float,
    model_offload_gb: float,
    sequential_offload_gb: float,
    supports_cpu_offload: bool,
    requested_offload: str,
    precision_effective: str,
    context_length: int,
    max_resolution: int,
    max_frames: int,
    is_ollama_runtime: bool,
) -> Dict[str, Any]:
    """Compute fit status, utilization, headroom, and concrete safe limits for one GPU tier."""
    tier = gpu_id.upper()
    opt = GPU_CATALOG.get(tier)
    total_vram = float(opt.vram_gb if opt else 0)
    usable_vram = float(COLAB_USABLE_VRAM_GB.get(tier, round(total_vram * 0.93, 1)))
    ram_gb = float(opt.ram_gb if opt else 13)
    cu_hr = float(opt.estimated_cu_per_hr if opt else 0.0)
    gpu_name = opt.name if opt else tier
    supports_high_mem = bool(opt.supports_high_mem) if opt else False

    # Special handling for CPU runtime
    if tier == "CPU" or usable_vram <= 0.0:
        if modality == "text" and is_ollama_runtime and weights_gb <= 8.5:
            status = "tight"
            can_deploy = True
            rec_offload = "sequential"
            eff_gb = round(weights_gb + 1.0, 2)
            reason = f"CPU 模式仅支持轻量 Ollama GGUF（约需 {eff_gb:.1f} GB 内存），生成速度较慢"
        else:
            status = "blocked"
            can_deploy = False
            rec_offload = "none"
            eff_gb = round(total_full_gb, 2)
            reason = "该模型需要 CUDA GPU 显存，CPU 运行时不支持部署"
        safe_limits = _build_safe_limits(
            modality=modality,
            gpu_id="CPU",
            usable_vram_gb=0.0,
            status=status,
            headroom_gb=0.0,
            recommended_offload=rec_offload,
            precision_effective=precision_effective,
            context_length=context_length,
            max_resolution=max_resolution,
            max_frames=max_frames,
            is_ollama_runtime=is_ollama_runtime,
        )
        return {
            "gpu_id": "CPU",
            "gpu_name": gpu_name,
            "vram_gb": 0,
            "usable_vram_gb": 0.0,
            "ram_gb": int(ram_gb),
            "estimated_cu_per_hr": cu_hr,
            "supports_high_mem": supports_high_mem,
            "estimated_vram_gb": eff_gb,
            "utilization_pct": 100.0 if status == "blocked" else 0.0,
            "headroom_gb": 0.0,
            "status": status,
            "can_deploy": can_deploy,
            "reason": reason,
            "recommended_offload": rec_offload,
            "safe_limits": safe_limits,
        }

    # Evaluate requested offload mode vs usable VRAM
    safe_cap = usable_vram * 0.82
    tight_cap = usable_vram * 0.96
    offload_cap = usable_vram * 0.94
    ram_ok_for_offload = weights_gb <= (ram_gb * 0.80)

    status = "blocked"
    can_deploy = False
    rec_offload = "none"
    eff_gb = total_full_gb
    reason = ""

    if requested_offload == "none":
        eff_gb = total_full_gb
        rec_offload = "none"
        if total_full_gb <= safe_cap:
            status = "safe"
            can_deploy = True
            reason = f"显存充足（全量常驻约 {total_full_gb:.1f} GB / 可用 {usable_vram:.1f} GB）"
        elif total_full_gb <= tight_cap:
            status = "tight"
            can_deploy = True
            reason = f"显存较紧凑（全量约 {total_full_gb:.1f} GB / 可用 {usable_vram:.1f} GB），已收紧运行上限"
        else:
            status = "blocked"
            can_deploy = False
            reason = (
                f"关闭 Offload 时需约 {total_full_gb:.1f} GB 显存，超出 {tier} 可用上限 {usable_vram:.1f} GB"
            )
    elif requested_offload == "model":
        if not supports_cpu_offload:
            eff_gb = total_full_gb
            rec_offload = "none"
            if total_full_gb <= safe_cap:
                status = "safe"
                can_deploy = True
                reason = f"该引擎不支持 CPU Offload，但全量常驻约 {total_full_gb:.1f} GB 可安全运行"
            elif total_full_gb <= tight_cap:
                status = "tight"
                can_deploy = True
                reason = f"该引擎不支持 CPU Offload，全量约 {total_full_gb:.1f} GB 较紧凑"
            else:
                status = "blocked"
                can_deploy = False
                reason = (
                    f"vLLM 不支持 CPU Offload，需约 {total_full_gb:.1f} GB > {tier} 可用 {usable_vram:.1f} GB"
                )
        else:
            eff_gb = model_offload_gb
            rec_offload = "model"
            if not ram_ok_for_offload:
                status = "blocked"
                can_deploy = False
                reason = f"权重约 {weights_gb:.1f} GB 超出 {tier} 主机内存安全承载上限 ({ram_gb:.0f} GB RAM)"
            elif eff_gb <= offload_cap:
                status = "safe" if total_full_gb <= safe_cap else "offload_only"
                can_deploy = True
                reason = f"启用 Model CPU Offload 约需 {eff_gb:.1f} GB / 可用 {usable_vram:.1f} GB"
            else:
                status = "blocked"
                can_deploy = False
                reason = (
                    f"Model Offload 仍需约 {eff_gb:.1f} GB 显存，超出 {tier} 可用 {usable_vram:.1f} GB（可尝试 sequential 或升级 GPU）"
                )
    elif requested_offload == "sequential":
        if not supports_cpu_offload:
            eff_gb = total_full_gb
            rec_offload = "none"
            if total_full_gb <= safe_cap:
                status = "safe"
                can_deploy = True
                reason = f"该引擎不支持 Sequential Offload，全量约 {total_full_gb:.1f} GB 可直接运行"
            elif total_full_gb <= tight_cap:
                status = "tight"
                can_deploy = True
                reason = f"该引擎不支持 Sequential Offload，全量约 {total_full_gb:.1f} GB 较紧凑"
            else:
                status = "blocked"
                can_deploy = False
                reason = (
                    f"vLLM 不支持逐层 CPU Offload，需约 {total_full_gb:.1f} GB > {tier} 可用 {usable_vram:.1f} GB"
                )
        else:
            eff_gb = sequential_offload_gb
            rec_offload = "sequential"
            if not ram_ok_for_offload:
                status = "blocked"
                can_deploy = False
                reason = f"权重约 {weights_gb:.1f} GB 超出 {tier} 主机内存上限 ({ram_gb:.0f} GB RAM)"
            elif eff_gb <= offload_cap:
                status = "safe" if total_full_gb <= safe_cap else "offload_only"
                can_deploy = True
                reason = f"启用逐层 Sequential CPU Offload 约需 {eff_gb:.1f} GB / 可用 {usable_vram:.1f} GB（速度较慢）"
            else:
                status = "blocked"
                can_deploy = False
                reason = (
                    f"即使启用 Sequential Offload 仍需约 {eff_gb:.1f} GB > {tier} 可用 {usable_vram:.1f} GB"
                )
    else:
        # offload_mode == "auto"
        if total_full_gb <= safe_cap:
            status = "safe"
            can_deploy = True
            rec_offload = "none"
            eff_gb = total_full_gb
            reason = f"显存充足 · 全量常驻约 {total_full_gb:.1f} GB / 可用 {usable_vram:.1f} GB"
        elif total_full_gb <= tight_cap:
            status = "tight"
            can_deploy = True
            rec_offload = "none"
            eff_gb = total_full_gb
            reason = f"显存紧凑 · 全量约 {total_full_gb:.1f} GB / 可用 {usable_vram:.1f} GB（已自动收紧运行上限）"
        elif supports_cpu_offload and ram_ok_for_offload and model_offload_gb <= offload_cap:
            status = "offload_only"
            can_deploy = True
            rec_offload = "model"
            eff_gb = model_offload_gb
            reason = f"需启用 Model Offload · 约 {model_offload_gb:.1f} GB / 可用 {usable_vram:.1f} GB（全量需 {total_full_gb:.1f} GB）"
        elif supports_cpu_offload and ram_ok_for_offload and sequential_offload_gb <= offload_cap:
            status = "offload_only"
            can_deploy = True
            rec_offload = "sequential"
            eff_gb = sequential_offload_gb
            reason = f"需启用 Sequential Offload · 约 {sequential_offload_gb:.1f} GB / 可用 {usable_vram:.1f} GB（逐层调度速度偏慢）"
        else:
            status = "blocked"
            can_deploy = False
            rec_offload = "sequential" if supports_cpu_offload else "none"
            eff_gb = sequential_offload_gb if supports_cpu_offload else total_full_gb
            if supports_cpu_offload and not ram_ok_for_offload:
                reason = (
                    f"权重约 {weights_gb:.1f} GB 超出 {tier} 显存 ({usable_vram:.1f} GB) 与主机内存 ({ram_gb:.0f} GB)"
                )
            else:
                reason = (
                    f"预估峰值显存 {eff_gb:.1f} GB 超出 {tier} 可用上限 {usable_vram:.1f} GB，强行部署极易 OOM"
                )

    eff_gb = round(max(0.5, eff_gb), 2)
    util_pct = round(min(250.0, (eff_gb / usable_vram) * 100.0), 1)
    headroom_gb = round(usable_vram - eff_gb, 2)

    safe_limits = _build_safe_limits(
        modality=modality,
        gpu_id=tier,
        usable_vram_gb=usable_vram,
        status=status,
        headroom_gb=headroom_gb,
        recommended_offload=rec_offload,
        precision_effective=precision_effective,
        context_length=context_length,
        max_resolution=max_resolution,
        max_frames=max_frames,
        is_ollama_runtime=is_ollama_runtime,
    )

    return {
        "gpu_id": tier,
        "gpu_name": gpu_name,
        "vram_gb": int(total_vram),
        "usable_vram_gb": usable_vram,
        "ram_gb": int(ram_gb),
        "estimated_cu_per_hr": cu_hr,
        "supports_high_mem": supports_high_mem,
        "estimated_vram_gb": eff_gb,
        "utilization_pct": util_pct,
        "headroom_gb": headroom_gb,
        "status": status,
        "can_deploy": can_deploy,
        "reason": reason,
        "recommended_offload": rec_offload,
        "safe_limits": safe_limits,
    }


def _pick_recommended_gpu(gpu_matrix: List[Dict[str, Any]]) -> str:
    """Select the most cost-effective compatible GPU tier from the evaluated matrix."""
    for target_status in ("safe", "tight", "offload_only"):
        for row in gpu_matrix:
            if row["status"] == target_status and row["can_deploy"]:
                return str(row["gpu_id"])
    return "G4"


def _suggest_quantization(
    *,
    modality: str,
    target_usable_gb: float,
    bf16_weights_gb: float,
    kv_or_activation_gb: float,
    overhead_gb: float,
    precision_effective: str,
    is_ollama_runtime: bool,
) -> Optional[str]:
    """Recommend a lower-bit precision when current settings do not comfortably fit target GPU."""
    cur_bpp = PRECISION_BYTES_PER_PARAM.get(precision_effective, 2.0)
    candidates = (
        ("q8_0", "q5_k_m", "q4_k_m")
        if is_ollama_runtime
        else (("fp8", "int8", "awq", "int4") if modality == "text" else ("fp8", "int8", "int4"))
    )
    for cand in candidates:
        cand_bpp = PRECISION_BYTES_PER_PARAM[cand]
        if cand_bpp >= cur_bpp - 0.05:
            continue
        cand_weights = bf16_weights_gb * (cand_bpp / 2.0)
        cand_total = cand_weights + kv_or_activation_gb + overhead_gb
        if cand_total <= target_usable_gb * 0.92:
            return cand
    # Even 4-bit may be recommended as the lowest viable step if currently BF16/FP16
    if cur_bpp > 1.0:
        return "q4_k_m" if is_ollama_runtime else ("awq" if modality == "text" else "fp8")
    return None


def compute_resource_plan(
    *,
    weights_gb: float,
    disk_required_gb: float,
    target_gpu: str,
    modality: str = "text",
    source: str = "huggingface",
    is_ollama_runtime: bool = False,
) -> Dict[str, Any]:
    """Compute Colab disk headroom, download/cold-start ETA, and Compute Unit (CU) cost estimate."""
    tier = (target_gpu or "L4").strip().upper()
    src = (source or "huggingface").strip().lower()
    mod = (modality or "text").strip().lower()

    usable_disk = float(COLAB_DISK_USABLE_GB)
    disk_req = round(max(4.0, float(disk_required_gb)), 1)
    disk_util_pct = round((disk_req / usable_disk) * 100.0, 1)
    if disk_util_pct <= 75.0:
        disk_status = "safe"
    elif disk_util_pct <= 92.0:
        disk_status = "tight"
    else:
        disk_status = "blocked"

    mb_per_sec = float(SOURCE_DOWNLOAD_MB_S.get(src, 150.0))
    est_dl_sec = max(5, int(round((max(0.2, float(weights_gb)) * 1024.0) / mb_per_sec)))

    if mod == "text":
        base_setup_warmup_sec = 65 if is_ollama_runtime else 155
    elif mod == "video":
        base_setup_warmup_sec = 140
    else:
        base_setup_warmup_sec = 115

    est_cold_sec = base_setup_warmup_sec + est_dl_sec
    est_cold_min = round(est_cold_sec / 60.0, 1)

    opt = GPU_CATALOG.get(tier)
    cu_per_hr = round(float(opt.estimated_cu_per_hr if opt else 0.0), 2)
    est_cu_cold = round(cu_per_hr * (est_cold_sec / 3600.0), 3)
    est_cu_10m = round(cu_per_hr / 6.0, 2)

    return {
        "disk_required_gb": disk_req,
        "colab_disk_usable_gb": usable_disk,
        "disk_utilization_pct": disk_util_pct,
        "disk_status": disk_status,
        "download_mb_per_sec": mb_per_sec,
        "estimated_download_sec": est_dl_sec,
        "estimated_cold_start_sec": est_cold_sec,
        "estimated_cold_start_min": est_cold_min,
        "target_gpu": tier,
        "cu_per_hr": cu_per_hr,
        "estimated_cu_cold_start": est_cu_cold,
        "estimated_cu_per_hour": cu_per_hr,
        "estimated_cu_per_10min": est_cu_10m,
    }


def check_model_compatibility(
    *,
    gpu_tier: str,
    modality: str,
    precision_effective: str,
    weights_gb: float,
    offload_effective: str,
    supports_cpu_offload: bool = True,
    gated: bool = False,
    requires_token: bool = False,
    has_token: bool = False,
    is_lora: bool = False,
    base_model: Optional[str] = None,
    base_model_repo: Optional[str] = None,
    architecture: Optional[str] = None,
    runtime_id: Optional[str] = None,
    source: str = "huggingface",
    disk_required_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Run deep pre-flight compatibility checks (compute cap, BF16/FP8, host RAM, auth, LoRA pairing)."""
    tier = (gpu_tier or "L4").strip().upper()
    mod = (modality or "text").strip().lower()
    prec = (precision_effective or "bf16").strip().lower()
    offload = (offload_effective or "none").strip().lower()
    opt = GPU_CATALOG.get(tier)
    ram_gb = float(opt.ram_gb if opt else 53)
    cc = float(GPU_COMPUTE_CAPABILITY.get(tier, 8.9))

    checks: List[Dict[str, Any]] = []

    # 1. FP8 Compute Capability Check (sm_89+ required for native FP8 Tensor Cores: L4 / H100 / G4)
    if prec == "fp8":
        if tier == "T4" or (cc > 0.0 and cc < 8.0):
            fix_prec = "awq" if mod == "text" else "fp16"
            checks.append(
                {
                    "code": "fp8_compute_cap",
                    "status": "fail",
                    "title": f"{tier} (sm_{int(cc * 10)}) 不支持原生 FP8",
                    "detail": (
                        f"FP8 推理需要 Ada / Hopper / Blackwell 架构 (sm_89+: L4 / H100 / G4)，"
                        f"{tier} (Turing sm_75) 无法运行 FP8 算子。"
                    ),
                    "fix_hint": f"切换至 {fix_prec.upper()} 精度，或升级至 L4 / H100 / G4 GPU",
                    "fix_action": {"precision": fix_prec},
                }
            )
        elif tier == "A100" or (8.0 <= cc < 8.9):
            fix_prec = "bf16" if weights_gb * 2.0 <= 68.0 else ("awq" if mod == "text" else "fp16")
            checks.append(
                {
                    "code": "fp8_compute_cap",
                    "status": "warn",
                    "title": "A100 (sm_80) 无原生 FP8 Tensor Core",
                    "detail": "A100 需通过软件反量化 (W8A16/Marlin) 模拟 FP8，吞吐低于 L4 / H100 / G4。",
                    "fix_hint": f"建议改用 {fix_prec.upper()} 精度，或切换至 L4 / H100 / G4",
                    "fix_action": {"precision": fix_prec},
                }
            )
        else:
            checks.append(
                {
                    "code": "fp8_compute_cap",
                    "status": "pass",
                    "title": f"{tier} 支持原生 FP8 硬件加速",
                    "detail": f"{tier} (sm_{int(cc * 10)}) 具备原生 FP8 Tensor Core，可高效运行 FP8 权重。",
                    "fix_hint": None,
                    "fix_action": None,
                }
            )

    # 2. T4 (sm_75) BF16 -> Auto FP16 Guard
    if tier == "T4" and prec == "bf16":
        checks.append(
            {
                "code": "t4_bf16_auto_fp16",
                "status": "warn",
                "title": "T4 (sm_75) 缺少原生 BF16 · 将自动降级 FP16",
                "detail": (
                    "Tesla T4 (Turing) 不支持硬件 BF16；Hub 运行时已启用自动保护，"
                    "启动时将自动强制转为 float16 / --dtype half 避免崩溃。"
                ),
                "fix_hint": "可直接切换为 FP16 或 4-bit 量化版本以获得更稳定的 T4 性能",
                "fix_action": {"precision": "fp16"},
            }
        )

    # 3. Host RAM Offload Safety Check (Colab T4=51GB, L4=53GB, A100/H100=167GB, G4=176GB)
    if offload in ("model", "sequential") and supports_cpu_offload and tier != "CPU":
        safe_ram_gb = round(ram_gb * 0.80, 1)
        if weights_gb > safe_ram_gb:
            checks.append(
                {
                    "code": "host_ram_offload",
                    "status": "fail",
                    "title": f"主机内存不足以承载 CPU Offload ({weights_gb:.1f} GB > {safe_ram_gb:.1f} GB)",
                    "detail": (
                        f"开启 {offload} Offload 需将完整权重驻留在主机内存中，"
                        f"当前 {tier} 仅提供 {ram_gb:.0f} GB RAM（80% 安全阈值 {safe_ram_gb:.1f} GB），极易触发系统 OOM Kill。"
                    ),
                    "fix_hint": "升级至大内存 A100 (167GB) / G4 (176GB) 或切换至更小量化版本",
                    "fix_action": {"gpu_tier": "A100"},
                }
            )
        elif weights_gb > ram_gb * 0.65:
            checks.append(
                {
                    "code": "host_ram_offload",
                    "status": "warn",
                    "title": f"CPU Offload 主机内存占用较高 ({weights_gb:.1f} / {ram_gb:.0f} GB RAM)",
                    "detail": f"{tier} 主机内存尚可容纳权重，但建议开启低并发并避免同时缓存多模型。",
                    "fix_hint": None,
                    "fix_action": None,
                }
            )
        else:
            checks.append(
                {
                    "code": "host_ram_offload",
                    "status": "pass",
                    "title": f"CPU Offload 主机内存充足 ({weights_gb:.1f} / {ram_gb:.0f} GB RAM)",
                    "detail": f"{tier} 主机内存安全阈值 {safe_ram_gb:.1f} GB，可稳定承载 {offload} Offload。",
                    "fix_hint": None,
                    "fix_action": None,
                }
            )

    # 4. Gated / Auth Token Reminder
    if gated or requires_token:
        if has_token:
            checks.append(
                {
                    "code": "gated_auth",
                    "status": "pass",
                    "title": "门控仓库访问 Token 已填写",
                    "detail": "部署脚本将注入此令牌用于拉取门控权重（不会写入持久化日志）。",
                    "fix_hint": None,
                    "fix_action": None,
                }
            )
        else:
            checks.append(
                {
                    "code": "gated_auth",
                    "status": "warn",
                    "title": "门控模型需要访问 Token",
                    "detail": f"该 {source} 模型为 Gated / 需授权仓库，请先在原站同意协议并填写访问 Token。",
                    "fix_hint": "请在部署弹窗的「仓库 / 站点 Token」字段填入令牌",
                    "fix_action": {"focus": "token"},
                }
            )

    # 5. LoRA Base-Model Pairing Check
    suggested_bases: List[Dict[str, Any]] = []
    if is_lora:
        suggested_bases = get_suggested_base_models(base_model or architecture)
        cleaned_base = (base_model_repo or "").strip()
        if cleaned_base:
            checks.append(
                {
                    "code": "lora_base_model",
                    "status": "pass",
                    "title": f"LoRA 基座模型已配对：{cleaned_base}",
                    "detail": "部署时将先加载基座 Diffusers 管道，再自动下载并按设定强度挂载此 LoRA 适配器。",
                    "fix_hint": None,
                    "fix_action": None,
                }
            )
        else:
            top_repo = suggested_bases[0]["repo_id"] if suggested_bases else "stabilityai/stable-diffusion-xl-base-1.0"
            checks.append(
                {
                    "code": "lora_base_model",
                    "status": "fail",
                    "title": "LoRA 适配器必须配对基座模型",
                    "detail": (
                        f"当前选中条目为 LoRA（适配家族：{base_model or 'SDXL / Flux'}），不能单独运行。"
                        f"请先选择或输入兼容的基座模型仓库后再部署。"
                    ),
                    "fix_hint": f"点击一键配对推荐基座：{top_repo}",
                    "fix_action": {"base_model_repo": top_repo},
                }
            )

    # 6. Colab Local SSD Disk Space Check (/content ~195GB usable)
    eff_disk_gb = (
        round(float(disk_required_gb), 1)
        if disk_required_gb is not None
        else round(max(4.0, float(weights_gb) * 1.25 + 6.0), 1)
    )
    disk_pct = round((eff_disk_gb / COLAB_DISK_USABLE_GB) * 100.0, 1)
    if disk_pct > 92.0:
        fix_q = "q4_k_m" if (source == "ollama" or runtime_id == "hub-llm-ollama") else ("awq" if mod == "text" else "fp8")
        checks.append(
            {
                "code": "disk_space",
                "status": "fail",
                "title": f"预计磁盘占用超限 ({eff_disk_gb:.1f} GB / {COLAB_DISK_USABLE_GB:.0f} GB · {disk_pct:.0f}%)",
                "detail": (
                    f"Colab /content 本地 SSD 可用空间约 {COLAB_DISK_USABLE_GB:.0f} GB，"
                    f"该模型下载及解包预计占用 {eff_disk_gb:.1f} GB（>{COLAB_DISK_USABLE_GB * 0.92:.0f} GB 硬上限），极易写满磁盘导致部署失败。"
                ),
                "fix_hint": f"切换至 {fix_q.upper()} 量化版本以大幅减小权重体积",
                "fix_action": {"precision": fix_q},
            }
        )
    elif disk_pct > 75.0:
        checks.append(
            {
                "code": "disk_space",
                "status": "warn",
                "title": f"Colab 磁盘占用较紧张 ({eff_disk_gb:.1f} / {COLAB_DISK_USABLE_GB:.0f} GB · {disk_pct:.0f}%)",
                "detail": "权重与缓存体积较大，建议避免同时保留多个本地模型或改用量化版本。",
                "fix_hint": None,
                "fix_action": None,
            }
        )
    else:
        checks.append(
            {
                "code": "disk_space",
                "status": "pass",
                "title": f"Colab 磁盘空间充足 ({eff_disk_gb:.1f} / {COLAB_DISK_USABLE_GB:.0f} GB)",
                "detail": f"预计占用 /content 本地 SSD 空间的 {disk_pct:.0f}%，下载与解包余量充足。",
                "fix_hint": None,
                "fix_action": None,
            }
        )

    if any(c["status"] == "fail" for c in checks):
        level = "incompatible"
    elif any(c["status"] == "warn" for c in checks):
        level = "warning"
    else:
        level = "compatible"

    return {
        "level": level,
        "checks": checks,
        "suggested_base_models": suggested_bases,
    }


def estimate_model_vram(
    *,
    modality: str = "text",
    repo_id: str = "",
    name: str = "",
    weight_bytes: Optional[int] = None,
    param_billions: Optional[float] = None,
    precision: str = "auto",
    quantization: Optional[str] = None,
    offload_mode: str = "auto",
    context_length: int = 8192,
    max_resolution: Optional[int] = None,
    max_frames: int = 49,
    selected_gpu: Optional[str] = None,
    architecture: Optional[str] = None,
    source: str = "huggingface",
    runtime_id: Optional[str] = None,
    gated: bool = False,
    requires_token: bool = False,
    has_token: bool = False,
    is_lora: bool = False,
    base_model: Optional[str] = None,
    base_model_repo: Optional[str] = None,
    variant_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Estimate VRAM, disk footprint, Colab GPU compatibility matrix, pre-flight checks, and safe runtime limits."""
    mod = (modality or "text").strip().lower()
    if mod not in VALID_MODALITIES:
        mod = "text"
    src = (source or "huggingface").strip().lower()
    combined_name = " ".join(
        p for p in (repo_id, name, variant_filename or "", architecture or "", base_model or "") if p
    ).strip()
    is_gguf = ("gguf" in combined_name.lower()) or src == "ollama" or runtime_id == "hub-llm-ollama"
    is_ollama_runtime = (mod == "text") and (is_gguf or runtime_id == "hub-llm-ollama")

    req_offload = (offload_mode or "auto").strip().lower()
    if req_offload not in VALID_OFFLOAD_MODES:
        req_offload = "auto"

    ctx_len = max(512, min(131072, int(context_length or 8192)))
    default_res = 720 if mod == "video" else 1024
    max_res = _snap_dim(
        int(max_resolution) if max_resolution is not None else default_res,
        low=256,
        high=2048 if mod == "image" else 1280,
        step=16,
    )
    frames_cap = max(9, min(161, int(max_frames or 49)))

    # 1. Precision & parameter count resolution
    requested_prec = normalize_precision(precision, quantization)
    explicit_native_prec = detect_precision_from_name(
        combined_name,
        source=src,
        is_gguf=is_gguf,
        fallback_gguf=False,
    )
    parsed_params = (
        float(param_billions)
        if (param_billions is not None and float(param_billions) > 0)
        else parse_param_billions(combined_name)
    )

    native_prec = explicit_native_prec or ("q4_k_m" if is_ollama_runtime else "bf16")
    precision_effective = native_prec if requested_prec == "auto" else requested_prec
    eff_bpp = PRECISION_BYTES_PER_PARAM.get(precision_effective, 2.0)
    native_bpp = PRECISION_BYTES_PER_PARAM.get(native_prec, 2.0)

    # 2. Weight size calculation (exact bytes when available, with dynamic precision rescaling;
    #    for LoRA adapters, include the paired base model footprint!)
    estimation_basis = "exact_weight_bytes"
    if is_lora:
        base_hint = " ".join(p for p in (base_model_repo or "", base_model or "", architecture or "") if p).strip()
        base_bf16_gb, base_params_b, _ = _infer_base_bf16_gb(mod if mod != "text" else "image", base_hint, None)
        lora_gb = (float(weight_bytes) / float(1024**3)) if (weight_bytes and int(weight_bytes) > 0) else 0.35
        lora_gb = min(4.0, max(0.05, lora_gb))
        bf16_weights_gb = round(base_bf16_gb + lora_gb, 2)
        weights_gb = base_bf16_gb * (eff_bpp / 2.0) + lora_gb
        eff_params_b = base_params_b or round(base_bf16_gb / 2.0, 2)
        estimation_basis = "lora_plus_base_model"
    elif weight_bytes is not None and int(weight_bytes) > 0:
        raw_gb = float(weight_bytes) / float(1024**3)
        # If both exact bytes and param_billions exist and no explicit quant tag was in the name,
        # deduce native bpp accurately before falling back to generic GGUF Q4_K_M / BF16.
        if parsed_params and parsed_params > 0 and explicit_native_prec is None:
            inferred_bpp = raw_gb / parsed_params
            if 0.30 <= inferred_bpp <= 4.50:
                native_bpp = inferred_bpp
                if inferred_bpp <= 0.43:
                    native_prec = "q2_k"
                elif inferred_bpp <= 0.53:
                    native_prec = "q3_k_m"
                elif inferred_bpp <= 0.68:
                    native_prec = "q4_k_m" if is_ollama_runtime else "int4"
                elif inferred_bpp <= 0.78:
                    native_prec = "q5_k_m"
                elif inferred_bpp <= 0.95:
                    native_prec = "q6_k"
                elif inferred_bpp <= 1.25:
                    native_prec = "q8_0" if is_ollama_runtime else "fp8"
                elif inferred_bpp <= 2.40:
                    native_prec = "bf16"
                else:
                    native_prec = "fp32"
                if requested_prec == "auto":
                    precision_effective = native_prec
                    eff_bpp = native_bpp

        if (
            requested_prec == "auto"
            or requested_prec == native_prec
            or abs(eff_bpp - native_bpp) < 0.08
        ):
            weights_gb = raw_gb
        else:
            weights_gb = raw_gb * (eff_bpp / max(0.35, native_bpp))
            estimation_basis = "exact_bytes_rescaled"

        bf16_weights_gb = raw_gb * (2.0 / max(0.35, native_bpp))
        eff_params_b = parsed_params if (parsed_params and parsed_params > 0) else round(bf16_weights_gb / 1.98, 2)
    else:
        bf16_weights_gb, eff_params_b, estimation_basis = _infer_base_bf16_gb(
            mod, combined_name, parsed_params
        )
        weights_gb = bf16_weights_gb * (eff_bpp / 2.0)

    weights_gb = round(max(0.2, weights_gb), 2)
    bf16_weights_gb = round(max(0.2, bf16_weights_gb), 2)
    eff_params_b = round(max(0.1, float(eff_params_b or 7.0)), 2)

    # 3. KV cache / activation workspace & runtime overhead
    if mod == "text":
        # Modern GQA KV cache estimation (scales linearly with context length & model scale).
        kv_base_8k = max(0.4, min(11.0, eff_params_b * 0.14))
        kv_scale = ctx_len / 8192.0
        if is_ollama_runtime:
            kv_or_activation_gb = round(kv_base_8k * kv_scale * 0.85, 2)
            overhead_gb = round(0.95 + min(0.8, weights_gb * 0.025), 2)
        else:
            kv_or_activation_gb = round(kv_base_8k * kv_scale, 2)
            overhead_gb = round(1.8 + min(1.8, weights_gb * 0.04), 2)
        total_full_gb = round(weights_gb + kv_or_activation_gb + overhead_gb, 2)

        if is_ollama_runtime:
            # llama.cpp supports partial GPU/CPU layer offload (kept conservative to avoid thrashing)
            supports_cpu_offload = True
            model_offload_gb = round(weights_gb * 0.68 + kv_or_activation_gb + 1.0, 2)
            sequential_offload_gb = round(weights_gb * 0.50 + kv_or_activation_gb + 1.0, 2)
        else:
            # vLLM requires model weights resident on GPU
            supports_cpu_offload = False
            model_offload_gb = total_full_gb
            sequential_offload_gb = total_full_gb
    elif mod == "image":
        res_factor = (max_res / 1024.0) ** 2
        heavy_dit_extra = 0.7 if bf16_weights_gb >= 15.0 else 0.0
        kv_or_activation_gb = round(max(1.2, 2.2 * res_factor + heavy_dit_extra), 2)
        overhead_gb = 1.4
        total_full_gb = round(weights_gb + kv_or_activation_gb + overhead_gb, 2)
        supports_cpu_offload = True
        # Model CPU offload keeps only the active largest module (e.g. DiT or T5) on GPU
        model_offload_gb = round(
            min(total_full_gb, weights_gb * 0.68 + kv_or_activation_gb * 0.88 + 1.35),
            2,
        )
        # Sequential CPU offload streams submodules layer-by-layer
        sequential_offload_gb = round(
            min(model_offload_gb, max(4.2, min(weights_gb * 0.30, 9.8) + kv_or_activation_gb * 0.75 + 1.2)),
            2,
        )
    else:
        # video modality
        vid_factor = ((max_res / 720.0) ** 2) * (frames_cap / 49.0)
        kv_or_activation_gb = round(max(2.4, 4.2 * vid_factor), 2)
        overhead_gb = 1.8
        total_full_gb = round(weights_gb + kv_or_activation_gb + overhead_gb, 2)
        supports_cpu_offload = True
        model_offload_gb = round(
            min(total_full_gb, weights_gb * 0.66 + kv_or_activation_gb * 0.90 + 1.6),
            2,
        )
        sequential_offload_gb = round(
            min(model_offload_gb, max(6.2, min(weights_gb * 0.42, 16.5) + kv_or_activation_gb * 0.85 + 1.6)),
            2,
        )

    total_offload_gb = sequential_offload_gb if supports_cpu_offload else total_full_gb
    disk_required_gb = round(max(4.0, weights_gb * 1.25 + 6.0), 1)

    # 4. Build Colab GPU compatibility matrix
    gpu_matrix: List[Dict[str, Any]] = []
    for tier in GPU_MATRIX_ORDER:
        gpu_matrix.append(
            _evaluate_gpu_tier(
                gpu_id=tier,
                modality=mod,
                weights_gb=weights_gb,
                total_full_gb=total_full_gb,
                model_offload_gb=model_offload_gb,
                sequential_offload_gb=sequential_offload_gb,
                supports_cpu_offload=supports_cpu_offload,
                requested_offload=req_offload,
                precision_effective=precision_effective,
                context_length=ctx_len,
                max_resolution=max_res,
                max_frames=frames_cap,
                is_ollama_runtime=is_ollama_runtime,
            )
        )

    recommended_gpu = _pick_recommended_gpu(gpu_matrix)

    # 5. Selected GPU assessment (if requested)
    selected_assessment: Optional[Dict[str, Any]] = None
    sel_tier = (selected_gpu or "").strip().upper()
    if sel_tier:
        for row in gpu_matrix:
            if row["gpu_id"] == sel_tier:
                selected_assessment = dict(row)
                break
        if selected_assessment is None:
            selected_assessment = _evaluate_gpu_tier(
                gpu_id=sel_tier,
                modality=mod,
                weights_gb=weights_gb,
                total_full_gb=total_full_gb,
                model_offload_gb=model_offload_gb,
                sequential_offload_gb=sequential_offload_gb,
                supports_cpu_offload=supports_cpu_offload,
                requested_offload=req_offload,
                precision_effective=precision_effective,
                context_length=ctx_len,
                max_resolution=max_res,
                max_frames=frames_cap,
                is_ollama_runtime=is_ollama_runtime,
            )

    # Enforce disk-full hard block across gpu_matrix when disk_required_gb > 92% of Colab SSD
    disk_blocked = (disk_required_gb / COLAB_DISK_USABLE_GB) * 100.0 > 92.0
    if disk_blocked:
        disk_msg = (
            f"预计磁盘占用 {disk_required_gb:.1f} GB 超出 Colab /content 空间上限 ({COLAB_DISK_USABLE_GB:.0f} GB)"
        )
        for row in gpu_matrix:
            if row["status"] != "blocked":
                row["status"] = "blocked"
                row["can_deploy"] = False
                row["reason"] = disk_msg
            else:
                row["reason"] = f"{row['reason']}；且{disk_msg}"
        if selected_assessment is not None:
            if selected_assessment["status"] != "blocked":
                selected_assessment["status"] = "blocked"
                selected_assessment["can_deploy"] = False
                selected_assessment["reason"] = disk_msg
            else:
                selected_assessment["reason"] = f"{selected_assessment['reason']}；且{disk_msg}"

    anchor_row = selected_assessment or next(
        (r for r in gpu_matrix if r["gpu_id"] == recommended_gpu),
        gpu_matrix[1],
    )
    effective_vram_gb = float(anchor_row["estimated_vram_gb"])
    offload_effective = str(anchor_row["recommended_offload"])
    safe_runtime_limits = dict(anchor_row["safe_limits"])

    resource_plan = compute_resource_plan(
        weights_gb=weights_gb,
        disk_required_gb=disk_required_gb,
        target_gpu=str(anchor_row["gpu_id"]),
        modality=mod,
        source=src,
        is_ollama_runtime=is_ollama_runtime,
    )

    # 6. Quantization recommendation & user-facing warnings
    recommended_quant: Optional[str] = None
    if anchor_row["status"] in ("blocked", "tight", "offload_only"):
        recommended_quant = _suggest_quantization(
            modality=mod,
            target_usable_gb=float(anchor_row["usable_vram_gb"] or 22.0),
            bf16_weights_gb=bf16_weights_gb,
            kv_or_activation_gb=kv_or_activation_gb,
            overhead_gb=overhead_gb,
            precision_effective=precision_effective,
            is_ollama_runtime=is_ollama_runtime,
        )

    warnings: List[str] = []
    if anchor_row["status"] == "blocked":
        warnings.append(anchor_row["reason"])
    elif anchor_row["status"] == "tight":
        warnings.append(
            f"{anchor_row['gpu_id']} 显存利用率达 {anchor_row['utilization_pct']:.0f}%，系统将自动注入安全上限防止 OOM。"
        )
    elif anchor_row["status"] == "offload_only":
        warnings.append(
            f"{anchor_row['gpu_id']} 将启用 {offload_effective} CPU Offload 运行，推理速度会低于全量常驻。"
        )

    if sel_tier == "T4" and precision_effective == "bf16":
        warnings.append("T4 (Turing) 不支持原生 BF16 Tensor Core，运行时将自动回退至 FP16。")
    if mod == "text" and not is_ollama_runtime and req_offload in ("model", "sequential"):
        warnings.append("vLLM 引擎不支持 Diffusers 风格 CPU Offload；如需更低显存请改用量化版或 Ollama GGUF。")
    if disk_blocked:
        warnings.append(
            f"预计需约 {disk_required_gb:.1f} GB 磁盘空间，超出 Colab /content ({COLAB_DISK_USABLE_GB:.0f} GB) 安全承载上限。"
        )
    elif disk_required_gb >= 65.0:
        warnings.append(f"预计需约 {disk_required_gb:.0f} GB 磁盘空间，请确认 Colab /content 剩余空间充足或开启 Drive 缓存。")
    if all(not r["can_deploy"] for r in gpu_matrix):
        warnings.append("当前精度下所有单卡 Colab GPU（含 G4 96GB）均不足，建议切换至 FP8 / INT4 / AWQ / Q4_K_M 量化版本。")

    compatibility = check_model_compatibility(
        gpu_tier=str(anchor_row["gpu_id"]),
        modality=mod,
        precision_effective=precision_effective,
        weights_gb=weights_gb,
        offload_effective=offload_effective,
        supports_cpu_offload=supports_cpu_offload,
        gated=gated,
        requires_token=requires_token,
        has_token=has_token,
        is_lora=is_lora,
        base_model=base_model,
        base_model_repo=base_model_repo,
        architecture=architecture,
        runtime_id=runtime_id,
        source=src,
        disk_required_gb=disk_required_gb,
    )

    return {
        "modality": mod,
        "source": src,
        "repo_id": repo_id,
        "name": name or repo_id,
        "param_billions": eff_params_b,
        "estimation_basis": estimation_basis,
        "precision_requested": requested_prec,
        "precision_effective": precision_effective,
        "offload_requested": req_offload,
        "offload_effective": offload_effective,
        "supports_cpu_offload": supports_cpu_offload,
        "context_length": ctx_len if mod == "text" else None,
        "max_resolution": max_res if mod in ("image", "video") else None,
        "max_frames": frames_cap if mod == "video" else None,
        "weights_gb": weights_gb,
        "kv_or_activation_gb": kv_or_activation_gb,
        "overhead_gb": overhead_gb,
        "total_full_gb": total_full_gb,
        "model_offload_gb": model_offload_gb,
        "sequential_offload_gb": sequential_offload_gb,
        "total_offload_gb": total_offload_gb,
        "effective_vram_gb": effective_vram_gb,
        "disk_required_gb": disk_required_gb,
        "resource_plan": resource_plan,
        "gpu_matrix": gpu_matrix,
        "recommended_gpu": recommended_gpu,
        "recommended_quant": recommended_quant,
        "selected_assessment": selected_assessment,
        "safe_runtime_limits": safe_runtime_limits,
        "warnings": warnings,
        "compatibility": compatibility,
        "suggested_base_models": list(compatibility.get("suggested_base_models") or []),
    }


def validate_vram_guardrail(
    estimate: Dict[str, Any],
    gpu_tier: str,
    *,
    allow_vram_overflow: bool = False,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Enforce hard-block VRAM guardrail before provisioning a Colab GPU node.

    Returns `(ok, error_message, details)`. When `status == "blocked"` and
    `allow_vram_overflow` is False, returns `ok=False` with an actionable Chinese
    diagnostic message and recommended GPU/quantization remediation.
    """
    tier = (gpu_tier or "L4").strip().upper()
    matrix = estimate.get("gpu_matrix") or []
    assessment: Optional[Dict[str, Any]] = None

    selected = estimate.get("selected_assessment")
    if isinstance(selected, dict) and str(selected.get("gpu_id") or "").upper() == tier:
        assessment = selected
    else:
        for row in matrix:
            if isinstance(row, dict) and str(row.get("gpu_id") or "").upper() == tier:
                assessment = row
                break

    if assessment is None:
        # Re-evaluate on the fly for non-matrix tiers (e.g. CPU)
        fresh = estimate_model_vram(
            modality=str(estimate.get("modality") or "text"),
            repo_id=str(estimate.get("repo_id") or ""),
            name=str(estimate.get("name") or ""),
            param_billions=estimate.get("param_billions"),
            precision=str(estimate.get("precision_effective") or "auto"),
            offload_mode=str(estimate.get("offload_requested") or "auto"),
            context_length=int(estimate.get("context_length") or 8192),
            max_resolution=estimate.get("max_resolution"),
            max_frames=int(estimate.get("max_frames") or 49),
            selected_gpu=tier,
            source=str(estimate.get("source") or "huggingface"),
        )
        assessment = fresh.get("selected_assessment") or {}

    status = str(assessment.get("status") or "blocked")
    est_gb = float(assessment.get("estimated_vram_gb") or estimate.get("effective_vram_gb") or 0.0)
    usable_gb = float(assessment.get("usable_vram_gb") or COLAB_USABLE_VRAM_GB.get(tier, 0.0))
    rec_gpu = str(estimate.get("recommended_gpu") or "G4")
    rec_quant = estimate.get("recommended_quant")
    rec_offload = str(assessment.get("recommended_offload") or estimate.get("offload_effective") or "none")
    safe_limits = dict(assessment.get("safe_limits") or estimate.get("safe_runtime_limits") or {})
    r_plan = estimate.get("resource_plan") if isinstance(estimate.get("resource_plan"), dict) else {}
    disk_status = str(r_plan.get("disk_status") or "safe")
    disk_req_gb = float(r_plan.get("disk_required_gb") or estimate.get("disk_required_gb") or 0.0)
    is_disk_blocked = disk_status == "blocked"
    is_vram_exceeded = est_gb > usable_gb * 0.96 if usable_gb > 0 else (status == "blocked")
    effective_blocked = status == "blocked" or is_disk_blocked

    block_code = "ok"
    if effective_blocked:
        block_code = "disk_exceeded" if (is_disk_blocked and not is_vram_exceeded) else "vram_exceeded"

    details: Dict[str, Any] = {
        "code": block_code,
        "gpu_tier": tier,
        "status": "blocked" if effective_blocked else status,
        "estimated_vram_gb": est_gb,
        "usable_vram_gb": usable_gb,
        "utilization_pct": float(assessment.get("utilization_pct") or 0.0),
        "headroom_gb": float(assessment.get("headroom_gb") or 0.0),
        "disk_required_gb": disk_req_gb,
        "disk_status": disk_status,
        "recommended_gpu": rec_gpu,
        "recommended_quant": rec_quant,
        "recommended_offload": rec_offload,
        "allow_vram_overflow": bool(allow_vram_overflow),
        "override_applied": False,
        "safe_limits": safe_limits,
    }

    if effective_blocked and not allow_vram_overflow:
        hints: List[str] = []
        if not is_disk_blocked and rec_gpu and rec_gpu != tier and any(
            str(r.get("gpu_id")).upper() == rec_gpu and r.get("can_deploy") for r in matrix
        ):
            hints.append(f"切换至推荐 GPU ({rec_gpu})")
        if rec_quant:
            hints.append(f"改用 {str(rec_quant).upper()} 量化版本")
        if not is_disk_blocked and estimate.get("supports_cpu_offload") and estimate.get("offload_requested") == "none":
            hints.append("开启 CPU Offload (auto / sequential)")
        hint_str = "，或".join(hints) if hints else "降低分辨率/上下文长度或勾选「专家强制覆盖」"
        if is_disk_blocked and not is_vram_exceeded:
            err = (
                f"磁盘预检拦截：{estimate.get('name') or estimate.get('repo_id') or '该模型'} "
                f"预计需约 {disk_req_gb:.1f} GB 磁盘空间，超出 Colab /content 可用上限 ({COLAB_DISK_USABLE_GB:.0f} GB)。"
                f"建议：{hint_str}。"
            )
        else:
            err = (
                f"显存预检拦截：{estimate.get('name') or estimate.get('repo_id') or '该模型'} "
                f"预估需约 {est_gb:.1f} GB 显存，超出 {tier} 可用显存上限 ({usable_gb:.1f} GB)。"
                f"建议：{hint_str}。"
            )
        return False, err, details

    if effective_blocked and allow_vram_overflow:
        details["override_applied"] = True
        details["warning"] = (
            f"已启用专家强制覆盖 (allow_vram_overflow=True)：预估显存 {est_gb:.1f} GB / 磁盘 {disk_req_gb:.1f} GB 存在超限风险。"
        )
        return True, None, details

    return True, None, details


def apply_safer_vram_limits(
    extra_config: Optional[Dict[str, Any]],
    gpu_tier: str = "L4",
    modality: str = "text",
    runtime_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute strictly tighter, safer anti-OOM runtime limits for hot worker restart on the same Colab VM."""
    cfg = dict(extra_config or {})
    cur = dict(cfg.get("vram_limits") or {}) if isinstance(cfg.get("vram_limits"), dict) else {}
    tier = (gpu_tier or "L4").strip().upper()
    rid = (runtime_id or cfg.get("hub_runtime_id") or cfg.get("runtime_id") or "").strip().lower()
    fam = str(cur.get("runtime_family") or "").strip().lower()
    mod = (modality or cfg.get("hub_modality") or "text").strip().lower()

    if not fam:
        if rid == "hub-llm-ollama" or cfg.get("hub_source") == "ollama":
            fam = "ollama"
        elif rid in ("hub-llm-vllm", "vllm-openai") or mod in ("text", "llm", "chat"):
            fam = "vllm"
        elif rid == "hub-video-diffusers" or mod == "video":
            fam = "diffusers_video"
        else:
            fam = "diffusers_image"

    changes: List[str] = []

    if fam == "ollama":
        cur_ctx = int(cur.get("num_ctx") or cfg.get("num_ctx") or cfg.get("context_length") or 8192)
        if cur_ctx > 2048:
            new_ctx = max(1024, int((cur_ctx // 2) // 512) * 512)
        else:
            new_ctx = max(1024, cur_ctx - 512)
        if new_ctx != cur_ctx:
            changes.append(f"num_ctx {cur_ctx} -> {new_ctx}")
        cur_par = int(cur.get("num_parallel") or cfg.get("num_parallel") or 1)
        if cur_par > 1:
            changes.append(f"num_parallel {cur_par} -> 1")
        new_offload = "sequential" if tier == "T4" else "model"
        return {
            "runtime_family": "ollama",
            "num_ctx": int(new_ctx),
            "num_parallel": 1,
            "max_loaded_models": 1,
            "offload_mode": new_offload,
            "tightened": True,
            "changes": changes or [f"num_ctx clamped at {new_ctx}, num_parallel=1"],
        }

    if fam == "vllm":
        cur_util = float(cur.get("gpu_memory_utilization") or cfg.get("gpu_memory_utilization") or 0.90)
        new_util = round(max(0.70, min(cur_util - 0.06, 0.84)), 2)
        if new_util < cur_util:
            changes.append(f"gpu_memory_utilization {cur_util:.2f} -> {new_util:.2f}")
        cur_len = int(cur.get("max_model_len") or cfg.get("max_model_len") or cfg.get("context_length") or 8192)
        if cur_len > 2048:
            new_len = max(1024, int((cur_len // 2) // 512) * 512)
        else:
            new_len = max(1024, cur_len - 512)
        if new_len != cur_len:
            changes.append(f"max_model_len {cur_len} -> {new_len}")
        if not bool(cur.get("enforce_eager", False)):
            changes.append("enforce_eager -> True")
        dtype = "float16" if tier == "T4" else str(cur.get("dtype") or cfg.get("dtype") or "auto")
        quant = cur.get("quantization") or cfg.get("quantization")
        if tier == "T4" and str(quant or "").lower() == "fp8":
            quant = None
            changes.append("dropped unsupported fp8 on T4")
        return {
            "runtime_family": "vllm",
            "gpu_memory_utilization": new_util,
            "max_model_len": int(new_len),
            "enforce_eager": True,
            "dtype": dtype,
            "quantization": quant,
            "tensor_parallel_size": 1,
            "tightened": True,
            "changes": changes or [f"gpu_memory_utilization={new_util}, max_model_len={new_len}, enforce_eager=True"],
        }

    if fam == "diffusers_video":
        cur_off = str(cur.get("offload_mode") or cfg.get("offload_mode") or "auto").strip().lower()
        new_off = "sequential" if cur_off in ("model", "sequential", "auto") else "model"
        if tier in ("T4", "L4"):
            new_off = "sequential"
        if new_off != cur_off:
            changes.append(f"offload_mode {cur_off} -> {new_off}")
        cur_w = int(cur.get("max_width") or cfg.get("max_resolution") or 720)
        cur_h = int(cur.get("max_height") or cfg.get("max_resolution") or 720)
        new_w = _snap_dim(max(384, int(cur_w * 0.75)), low=256, high=1280, step=16)
        new_h = _snap_dim(max(384, int(cur_h * 0.75)), low=256, high=1280, step=16)
        if cur_w > 384 and new_w >= cur_w:
            new_w = _snap_dim(cur_w - 64, low=256, high=1280, step=16)
        if cur_h > 384 and new_h >= cur_h:
            new_h = _snap_dim(cur_h - 64, low=256, high=1280, step=16)
        if new_w != cur_w or new_h != cur_h:
            changes.append(f"max_res {cur_w}x{cur_h} -> {new_w}x{new_h}")
        cur_f = int(cur.get("max_frames") or cfg.get("max_frames") or 49)
        raw_f = max(13, int(cur_f * 0.75))
        new_f = max(13, ((raw_f - 1) // 4) * 4 + 1)
        if cur_f > 13 and new_f >= cur_f:
            new_f = max(13, cur_f - 4)
        if new_f != cur_f:
            changes.append(f"max_frames {cur_f} -> {new_f}")
        dtype = "float16" if tier == "T4" else str(cur.get("dtype") or "bfloat16")
        return {
            "runtime_family": "diffusers_video",
            "offload_mode": new_off,
            "max_width": new_w,
            "max_height": new_h,
            "max_frames": int(new_f),
            "vae_tiling": True,
            "vae_slicing": True,
            "dtype": dtype,
            "tightened": True,
            "changes": changes or [f"offload={new_off}, {new_w}x{new_h}x{new_f}f, vae_tiling+slicing"],
        }

    # diffusers_image
    cur_off = str(cur.get("offload_mode") or cfg.get("offload_mode") or "auto").strip().lower()
    if cur_off in ("none", "cuda"):
        new_off = "model" if tier in ("A100", "H100", "G4") else "sequential"
    else:
        new_off = "sequential"
    if new_off != cur_off:
        changes.append(f"offload_mode {cur_off} -> {new_off}")
    cur_w = int(cur.get("max_width") or cfg.get("max_resolution") or 1024)
    cur_h = int(cur.get("max_height") or cfg.get("max_resolution") or 1024)
    new_w = _snap_dim(max(512, int(cur_w * 0.75)), low=512, high=2048, step=16)
    new_h = _snap_dim(max(512, int(cur_h * 0.75)), low=512, high=2048, step=16)
    if cur_w > 512 and new_w >= cur_w:
        new_w = _snap_dim(cur_w - 64, low=512, high=2048, step=16)
    if cur_h > 512 and new_h >= cur_h:
        new_h = _snap_dim(cur_h - 64, low=512, high=2048, step=16)
    if new_w != cur_w or new_h != cur_h:
        changes.append(f"max_res {cur_w}x{cur_h} -> {new_w}x{new_h}")
    dtype = "float16" if tier == "T4" else str(cur.get("dtype") or "bfloat16")
    return {
        "runtime_family": "diffusers_image",
        "offload_mode": new_off,
        "max_width": new_w,
        "max_height": new_h,
        "vae_tiling": True,
        "vae_slicing": True,
        "dtype": dtype,
        "tightened": True,
        "changes": changes or [f"offload={new_off}, {new_w}x{new_h}, vae_tiling+slicing"],
    }
