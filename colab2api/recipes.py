"""Model recipes, GPU catalog, ComfyUI/Qwen payload builders, and remote Colab scripts."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from colab2api.schemas import GpuOption, RecipeModelInfo, RecipeSpec


# Accelerators that only offer a single high-RAM machine shape on Colab.
# Passing `--high-mem` (`shape=hm`) to Colab for G4, L4, H100, or TPUs causes HTTP 400!
HIGH_MEM_UNSUPPORTED_GPUS = frozenset({"G4", "L4", "H100", "V5E1", "V6E1"})


GPU_CATALOG: Dict[str, GpuOption] = {
    "G4": GpuOption(
        id="G4",
        name="NVIDIA RTX PRO 6000 (G4 · 96GB)",
        vram_gb=96,
        ram_gb=176,
        estimated_cu_per_hr=13.5,
        supports_high_mem=False,
        description="Blackwell 96GB 显存 · MiniMax-H3 BF16 全精度与高并发旗舰首选（单规格自带大内存）",
    ),
    "L4": GpuOption(
        id="L4",
        name="NVIDIA L4 (24GB)",
        vram_gb=24,
        ram_gb=53,
        estimated_cu_per_hr=4.8,
        supports_high_mem=False,
        description="高性价比 24GB 显存 · Qwen-Image-2.1-Turbo 8步极速生图/改图推荐",
    ),
    "A100": GpuOption(
        id="A100",
        name="NVIDIA A100 (80GB)",
        vram_gb=80,
        ram_gb=167,
        estimated_cu_per_hr=11.8,
        supports_high_mem=True,
        description="80GB HBM2e · 适合大模型高分辨率推理",
    ),
    "H100": GpuOption(
        id="H100",
        name="NVIDIA H100 (80GB)",
        vram_gb=80,
        ram_gb=167,
        estimated_cu_per_hr=15.0,
        supports_high_mem=False,
        description="Hopper 旗舰 80GB · 极致采样吞吐（单规格自带大内存）",
    ),
    "T4": GpuOption(
        id="T4",
        name="NVIDIA T4 (16GB)",
        vram_gb=16,
        ram_gb=51,
        estimated_cu_per_hr=1.9,
        supports_high_mem=True,
        description="经济型 16GB 显存 · 适合轻量 ComfyUI 工作流与调试",
    ),
    "CPU": GpuOption(
        id="CPU",
        name="CPU Runtime",
        vram_gb=0,
        ram_gb=13,
        estimated_cu_per_hr=0.1,
        supports_high_mem=True,
        description="纯 CPU 运行时 · 仅用于低成本验证与轻量脚本",
    ),
}


RECIPES: Dict[str, RecipeSpec] = {
    "minimax-h3": RecipeSpec(
        id="minimax-h3",
        name="MiniMax-H3 音视频同生",
        short_description="ComfyUI + MiniMax-H3 BF16/INT8 + 32kHz 立体声 + Turbo 4/8步 LoRA",
        description=(
            "一键部署最新 ComfyUI 与 Comfy-Org/MiniMax-H3 完整模型套件（BF16 与 INT8 ConvRot 扩散权重、"
            "Qwen3-VL-32B NVFP4 文本编码器、FP16/INT8 视频 VAE、FP32 立体声音频 VAE 及 4步/8步 Turbo LoRA），"
            "自动配置 Cloudflare Tunnel。支持文生视频(T2V)、首帧图生(I2V)、首尾帧过渡(FL2V)与同步立体声原声。"
        ),
        backend_type="comfyui",
        category="video",
        recommended_gpu="G4",
        supported_gpus=["G4", "H100", "A100"],
        min_vram_gb=48,
        disk_required_gb=85,
        estimated_deploy_minutes=7,
        estimated_cu_per_hr=13.5,
        default_port=8188,
        models=[
            "minimax-h3",
            "minimax-h3-bf16",
            "minimax-h3-int8",
            "minimax-h3-turbo",
        ],
        model_details=[
            RecipeModelInfo(
                id="minimax-h3",
                name="MiniMax-H3 (默认 BF16 · 8步 Turbo)",
                kind="video",
                description="画质与速度均衡的默认音视频生成别名",
            ),
            RecipeModelInfo(
                id="minimax-h3-bf16",
                name="MiniMax-H3 BF16 全精度",
                kind="video",
                description="37.5GB 无损剪枝 BF16 权重 + FP16 视频 VAE",
            ),
            RecipeModelInfo(
                id="minimax-h3-int8",
                name="MiniMax-H3 INT8 ConvRot",
                kind="video",
                description="19.5GB INT8 量化加速权重，更低显存占用",
            ),
            RecipeModelInfo(
                id="minimax-h3-turbo",
                name="MiniMax-H3 Turbo 4步极速",
                kind="video",
                description="4步 Turbo LoRA 快速预览音视频成片",
            ),
        ],
        capabilities=["t2v", "i2v", "fl2v", "audio"],
        default_config={
            "include_bf16": True,
            "include_int8": True,
        },
    ),
    "qwen-image-2.1": RecipeSpec(
        id="qwen-image-2.1",
        name="Qwen-Image-2.1 统一生图+改图",
        short_description="Diffusers 原生高速推理 · Turbo 8步文生图 + 多图指令编辑",
        description=(
            "一键部署原生 FastAPI + Diffusers (QwenImage21Pipeline) 图像推理服务，零 ComfyUI 自定义节点依赖，"
            "支持批量出图与指令级图像编辑。自动按 GPU 显存匹配 BF16/FP8 与 Offload 策略（L4 24GB 即可畅跑，"
            "G4 96GB 全量常驻极速出图），默认预载 Qwen/Qwen-Image-2.1-Turbo (8步 CFG=1.0)。"
        ),
        backend_type="qwen_http",
        category="image",
        recommended_gpu="L4",
        supported_gpus=["L4", "G4", "A100", "H100"],
        min_vram_gb=24,
        disk_required_gb=45,
        estimated_deploy_minutes=5,
        estimated_cu_per_hr=4.8,
        default_port=8189,
        models=[
            "qwen-image-2.1-turbo",
            "qwen-image-2.1",
            "qwen-image-edit-2.1",
        ],
        model_details=[
            RecipeModelInfo(
                id="qwen-image-2.1-turbo",
                name="Qwen-Image-2.1-Turbo (8步极速)",
                kind="image",
                description="8步 CFG=1.0 极速文生图，支持中英文字体精准渲染与高分辨率出图",
            ),
            RecipeModelInfo(
                id="qwen-image-2.1",
                name="Qwen-Image-2.1 (40步精绘)",
                kind="image",
                description="40步高细节原版权重，适合商业级精绘与复杂构图",
            ),
            RecipeModelInfo(
                id="qwen-image-edit-2.1",
                name="Qwen-Image-Edit-2.1 (统一改图)",
                kind="image_edit",
                description="基于参考图与自然语言指令的局部/全局图像编辑与风格重绘",
            ),
        ],
        capabilities=["t2i", "image_edit", "batch"],
        default_config={
            "download_base_model": False,
            "default_precision": "auto",
        },
    ),
    "comfyui-base": RecipeSpec(
        id="comfyui-base",
        name="ComfyUI 基础环境",
        short_description="纯净最新版 ComfyUI + Cloudflare Tunnel，自定义工作流专用",
        description=(
            "快速启动最新 Comfy-Org/ComfyUI 服务并保留 Colab 原生 CUDA PyTorch，自动安装 hf_transfer "
            "与 Cloudflare 隧道，无额外大模型下载等待，适合自行上传模型或接入外部工作流。"
        ),
        backend_type="comfyui",
        category="general",
        recommended_gpu="L4",
        supported_gpus=["T4", "L4", "A100", "G4", "H100", "CPU"],
        min_vram_gb=12,
        disk_required_gb=12,
        estimated_deploy_minutes=2,
        estimated_cu_per_hr=4.8,
        default_port=8188,
        models=["comfyui-base"],
        model_details=[
            RecipeModelInfo(
                id="comfyui-base",
                name="ComfyUI Base Server",
                kind="workflow",
                description="纯净 ComfyUI HTTP/WS 节点",
            ),
        ],
        capabilities=["comfyui"],
        default_config={},
    ),
    "flux-2": RecipeSpec(
        id="flux-2",
        name="FLUX.2 旗舰图像生成",
        short_description="Diffusers FLUX.2-dev / FLUX.2-schnell 原生高速生图 · 支持 Drive 缓存与 HF_TOKEN",
        description=(
            "一键部署原生 FastAPI + Diffusers FLUX.2 图像推理服务（兼容 /health、/system_stats、/generate "
            "及 Bearer Worker Token 认证），支持 Google Drive 权重分阶段缓存与 HF_TOKEN 门控仓库拉取。"
            "自动按显存选择全量常驻或 CPU Offload（L4 24GB 即可运行，A100/G4/H100 极速出图）。"
        ),
        backend_type="qwen_http",
        category="image",
        recommended_gpu="L4",
        supported_gpus=["L4", "A100", "G4", "H100"],
        min_vram_gb=24,
        disk_required_gb=35,
        estimated_deploy_minutes=6,
        estimated_cu_per_hr=4.8,
        default_port=8190,
        models=[
            "flux-2",
            "flux-2-dev",
            "flux-2-schnell",
        ],
        model_details=[
            RecipeModelInfo(
                id="flux-2",
                name="FLUX.2 (默认 FLUX.2-dev)",
                kind="image",
                description="FLUX.2 默认文生图模型别名（28步高画质）",
            ),
            RecipeModelInfo(
                id="flux-2-dev",
                name="FLUX.2-dev (28步精绘)",
                kind="image",
                description="Black Forest Labs FLUX.2-dev 高细节写实与复杂光影文生图",
            ),
            RecipeModelInfo(
                id="flux-2-schnell",
                name="FLUX.2-schnell (4步极速)",
                kind="image",
                description="FLUX.2-schnell 4步蒸馏极速出图，适合高并发草图与预览",
            ),
        ],
        capabilities=["t2i", "batch"],
        default_config={
            "hf_repo_dev": "black-forest-labs/FLUX.2-dev",
            "hf_repo_schnell": "black-forest-labs/FLUX.2-schnell",
            "download_schnell": False,
            "default_precision": "auto",
        },
    ),
    "vllm-openai": RecipeSpec(
        id="vllm-openai",
        name="vLLM OpenAI 大语言模型",
        short_description="原生 vLLM OpenAI 兼容服务器 · 任意 HuggingFace LLM + 真实 SSE Token 流式透传",
        description=(
            "一键在 Colab L4/A100/G4/H100 上启动 vLLM OpenAI 兼容推理引擎（端口 8000），"
            "自动配置 Cloudflare HTTPS 隧道与 --api-key Bearer 鉴权，直接暴露 /v1/models 与 "
            "/v1/chat/completions，并由网关原生透传非流式 JSON 与真实上游 SSE Token 流。"
        ),
        backend_type="openai_http",
        category="llm",
        recommended_gpu="L4",
        supported_gpus=["L4", "A100", "G4", "H100"],
        min_vram_gb=24,
        disk_required_gb=30,
        estimated_deploy_minutes=5,
        estimated_cu_per_hr=4.8,
        default_port=8000,
        models=[
            "vllm-openai",
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen3-8B",
        ],
        model_details=[
            RecipeModelInfo(
                id="vllm-openai",
                name="vLLM OpenAI (默认 LLM 别名)",
                kind="chat",
                description="路由至在线 vLLM OpenAI 节点所加载的默认大语言模型",
            ),
            RecipeModelInfo(
                id="Qwen/Qwen2.5-7B-Instruct",
                name="Qwen2.5-7B-Instruct",
                kind="chat",
                description="阿里通义千问 7B 指令微调模型（L4 24GB 流畅运行）",
            ),
            RecipeModelInfo(
                id="Qwen/Qwen3-8B",
                name="Qwen3-8B",
                kind="chat",
                description="Qwen3 8B 推理与对话模型（L4/A100/G4 推荐）",
            ),
        ],
        capabilities=["chat", "stream", "openai"],
        default_config={
            "hf_model_id": "Qwen/Qwen2.5-7B-Instruct",
            "served_model_name": "",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.90,
            "dtype": "auto",
            "tensor_parallel_size": 1,
        },
    ),
}

# Preserved for legacy v2 GET /admin/api/recipes compatibility
LEGACY_CORE_RECIPE_IDS: Tuple[str, ...] = ("minimax-h3", "qwen-image-2.1", "comfyui-base")


def list_builtin_recipes() -> List[RecipeSpec]:
    return list(RECIPES.values())


def list_legacy_core_recipes() -> List[RecipeSpec]:
    return [RECIPES[rid] for rid in LEGACY_CORE_RECIPE_IDS if rid in RECIPES]


def list_recipes(*, include_custom: bool = True, include_disabled: bool = False) -> List[RecipeSpec]:
    """Return built-in recipes seamlessly merged with enabled SQLite custom recipes."""
    if include_custom:
        try:
            from colab2api import recipe_studio

            return recipe_studio.list_all_recipes(include_disabled=include_disabled)
        except Exception:
            pass
    return list(RECIPES.values())


def get_recipe(recipe_id: str) -> Optional[RecipeSpec]:
    """Resolve a built-in, internal Hub runtime, OR custom SQLite recipe by ID."""
    if not recipe_id:
        return None
    if recipe_id in RECIPES:
        return RECIPES[recipe_id]
    try:
        from colab2api import hub_runtimes

        hub_spec = hub_runtimes.get_hub_runtime_spec(recipe_id)
        if hub_spec is not None:
            return hub_spec
    except Exception:
        pass
    try:
        from colab2api import recipe_studio

        return recipe_studio.get_any_recipe(recipe_id)
    except Exception:
        return None


def list_gpus() -> List[GpuOption]:
    return list(GPU_CATALOG.values())


def get_gpu_option(gpu_tier: str) -> Optional[GpuOption]:
    if not gpu_tier:
        return None
    return GPU_CATALOG.get(gpu_tier.upper())


def resolve_model_recipe(model_id: str) -> Optional[RecipeSpec]:
    """Resolve a model ID across built-in recipes AND enabled SQLite custom recipes."""
    if not model_id:
        return None
    try:
        from colab2api import recipe_studio

        found = recipe_studio.resolve_any_model_recipe(model_id)
        if found is not None:
            return found
    except Exception:
        pass
    target = model_id.strip().lower()
    for recipe in RECIPES.values():
        if target == recipe.id.lower() or any(m.lower() == target for m in recipe.models):
            return recipe
    if "minimax" in target or "h3" in target:
        return RECIPES["minimax-h3"]
    if "qwen-image" in target or "qwen_image" in target:
        return RECIPES["qwen-image-2.1"]
    if "flux" in target:
        return RECIPES["flux-2"]
    if "vllm" in target:
        return RECIPES["vllm-openai"]
    try:
        from colab2api import hub_runtimes

        hub_spec = hub_runtimes.get_hub_runtime_spec(target)
        if hub_spec is not None:
            return hub_spec
    except Exception:
        pass
    return None


def get_all_catalog_models() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for recipe in list_recipes():
        for m in recipe.model_details:
            items.append(
                {
                    "id": m.id,
                    "name": m.name,
                    "kind": m.kind,
                    "description": m.description,
                    "recipe_id": recipe.id,
                    "backend_type": recipe.backend_type,
                    "recommended_gpu": recipe.recommended_gpu,
                }
            )
    return items


# ---------------------------------------------------------------------------
# MiniMax-H3 ComfyUI Node Graph & Helpers (proven from existing studio app)
# ---------------------------------------------------------------------------

NODE_STAGE_LABELS: Dict[str, str] = {
    "UNETLoader": "加载 MiniMax-H3 扩散模型",
    "LoraLoaderModelOnly": "加载 Turbo 加速 LoRA",
    "CLIPLoader": "加载 Qwen3-VL-32B 编码器",
    "VAELoader": "加载视频/音频 VAE",
    "LoadImage": "载入参考关键帧",
    "MiniMaxH3ImageToVideo": "编码提示词与画面条件",
    "RandomNoise": "初始化随机噪声",
    "BasicGuider": "构建条件引导器",
    "KSamplerSelect": "初始化采样器",
    "BasicScheduler": "生成时间步调度",
    "SamplerCustomAdvanced": "音视频联合扩散采样",
    "VAEDecode": "解码视频帧序列",
    "VAEDecodeAudio": "解码 32kHz 立体声原声",
    "CreateVideo": "封装 H.264 + AAC 音视频",
    "SaveVideo": "写入成片文件",
}

DEFAULT_GRAPH_CLASSES: Dict[str, str] = {
    "1": "UNETLoader",
    "2": "LoraLoaderModelOnly",
    "3": "CLIPLoader",
    "4": "VAELoader",
    "5": "VAELoader",
    "6": "MiniMaxH3ImageToVideo",
    "7": "RandomNoise",
    "8": "BasicGuider",
    "9": "KSamplerSelect",
    "10": "BasicScheduler",
    "11": "SamplerCustomAdvanced",
    "12": "VAEDecode",
    "13": "VAEDecodeAudio",
    "14": "CreateVideo",
    "15": "SaveVideo",
    "20": "LoadImage",
    "21": "LoadImage",
}


def snap_h3_frames(duration_sec: float) -> int:
    """Snap duration (seconds at 24fps) to MiniMax-H3's required `17k + 5` frame count."""
    clamped = max(1.0, min(15.0, float(duration_sec)))
    raw = max(5, round(clamped * 24.0))
    return raw + (5 - (raw % 17)) % 17


def resolve_h3_model_options(
    model: str,
    precision: Optional[str] = None,
    speed: Optional[str] = None,
) -> Tuple[str, str]:
    """Infer MiniMax-H3 `(precision, speed)` from OpenAI model alias with explicit overrides."""
    m = (model or "minimax-h3").strip().lower()
    inferred_precision = "int8" if "int8" in m else "bf16"
    if "turbo" in m:
        inferred_speed = "turbo_4"
    elif "native" in m or "20" in m:
        inferred_speed = "native_20"
    else:
        inferred_speed = "turbo_8"

    final_precision = precision if precision in ("bf16", "int8") else inferred_precision
    final_speed = speed if speed in ("turbo_4", "turbo_8", "native_20") else inferred_speed
    return final_precision, final_speed


def build_minimax_h3_graph(
    *,
    prompt: str,
    precision: str = "bf16",
    speed: str = "turbo_8",
    width: int = 1344,
    height: int = 768,
    frames: int = 124,
    seed: int = -1,
    first_frame_name: Optional[str] = None,
    last_frame_name: Optional[str] = None,
    prefix: str = "video/colab2api_h3",
) -> Tuple[Dict[str, Any], int]:
    """Build the proven ComfyUI API prompt graph for MiniMax-H3 (T2V / I2V / FL2V)."""
    width = max(320, min(1344, round(int(width) / 32) * 32))
    height = max(320, min(1344, round(int(height) / 32) * 32))
    if seed < 0:
        seed = int.from_bytes(os.urandom(6), "big") % (2**50)

    unet_name = (
        "minimax_h3_fl2va_pruned_bf16.safetensors"
        if precision == "bf16"
        else "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    )
    video_vae = (
        "minimax_h3_video_vae_fp16.safetensors"
        if precision == "bf16"
        else "minimax_h3_video_vae_int8_convrot.safetensors"
    )

    graph: Dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "type": "minimax",
                "device": "default",
            },
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae}},
        "5": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"},
        },
    }

    if speed == "turbo_4":
        steps = 4
        graph["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                "strength_model": 1.0,
            },
        }
        model_ref = ["2", 0]
    elif speed == "turbo_8":
        steps = 8
        graph["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
                "strength_model": 1.0,
            },
        }
        model_ref = ["2", 0]
    else:
        steps = 20
        model_ref = ["1", 0]

    h3_inputs: Dict[str, Any] = {
        "clip": ["3", 0],
        "vae": ["4", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": int(frames),
    }

    if first_frame_name:
        graph["20"] = {"class_type": "LoadImage", "inputs": {"image": first_frame_name}}
        h3_inputs["first_frame"] = ["20", 0]
    if last_frame_name:
        graph["21"] = {"class_type": "LoadImage", "inputs": {"image": last_frame_name}}
        h3_inputs["last_frame"] = ["21", 0]

    graph["6"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": h3_inputs}
    graph["7"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    graph["8"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": model_ref, "conditioning": ["6", 0]},
    }
    graph["9"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}
    graph["10"] = {
        "class_type": "BasicScheduler",
        "inputs": {"model": model_ref, "scheduler": "simple", "steps": steps, "denoise": 1.0},
    }
    graph["11"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["7", 0],
            "guider": ["8", 0],
            "sampler": ["9", 0],
            "sigmas": ["10", 0],
            "latent_image": ["6", 1],
        },
    }
    graph["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}}
    graph["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}}
    graph["14"] = {
        "class_type": "CreateVideo",
        "inputs": {"images": ["12", 0], "audio": ["13", 0], "fps": 24.0},
    }
    graph["15"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["14", 0],
            "filename_prefix": prefix,
            "format": "auto",
            "codec": "auto",
        },
    }
    return graph, steps


# ---------------------------------------------------------------------------
# Qwen-Image-2.1 Request Payload Helpers
# ---------------------------------------------------------------------------


def parse_image_size(size: Optional[str], default: Tuple[int, int] = (1024, 1024)) -> Tuple[int, int]:
    """Parse OpenAI size strings like '1024x1024' or '1344x768' into valid multiples of 16."""
    if not size:
        return default
    m = re.match(r"^\s*(\d+)\s*[xX*]\s*(\d+)\s*$", str(size))
    if not m:
        return default
    w = max(256, min(2048, round(int(m.group(1)) / 16) * 16))
    h = max(256, min(2048, round(int(m.group(2)) / 16) * 16))
    return w, h


def build_qwen_generate_payload(
    *,
    prompt: str,
    model: str = "qwen-image-2.1-turbo",
    width: int = 1024,
    height: int = 1024,
    steps: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    seed: int = -1,
    n: int = 1,
    negative_prompt: str = "",
) -> Dict[str, Any]:
    is_base = (model or "").strip().lower() == "qwen-image-2.1"
    resolved_steps = int(steps) if steps is not None else (40 if is_base else 8)
    resolved_cfg = float(cfg_scale) if cfg_scale is not None else (4.0 if is_base else 1.0)
    return {
        "prompt": prompt,
        "model": model or "qwen-image-2.1-turbo",
        "width": max(256, min(2048, round(int(width) / 16) * 16)),
        "height": max(256, min(2048, round(int(height) / 16) * 16)),
        "steps": max(1, min(80, resolved_steps)),
        "cfg_scale": resolved_cfg,
        "seed": int(seed),
        "n": max(1, min(4, int(n))),
        "negative_prompt": negative_prompt or "",
    }


def build_qwen_edit_payload(
    *,
    prompt: str,
    images_b64: List[str],
    model: str = "qwen-image-edit-2.1",
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    seed: int = -1,
    n: int = 1,
) -> Dict[str, Any]:
    is_base = (model or "").strip().lower() == "qwen-image-2.1"
    resolved_steps = int(steps) if steps is not None else (40 if is_base else 8)
    resolved_cfg = float(cfg_scale) if cfg_scale is not None else (4.0 if is_base else 1.0)
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "images_b64": list(images_b64),
        "model": model or "qwen-image-edit-2.1",
        "steps": max(1, min(80, resolved_steps)),
        "cfg_scale": resolved_cfg,
        "seed": int(seed),
        "n": max(1, min(4, int(n))),
    }
    if width is not None:
        payload["width"] = max(256, min(2048, round(int(width) / 16) * 16))
    if height is not None:
        payload["height"] = max(256, min(2048, round(int(height) / 16) * 16))
    return payload


# ---------------------------------------------------------------------------
# Pure-ASCII Remote Python Scripts (executed via `colab exec -f <script>`)
# IMPORTANT: Scripts MUST stay pure ASCII because google-colab-cli 0.8.0 opens
# `-f` files using the host OS default encoding (cp936/gbk on Windows)!
# ---------------------------------------------------------------------------


def _comfyui_setup_script(*, include_minimax_templates: bool) -> str:
    templates_block = ""
    if include_minimax_templates:
        templates_block = """
wf_dir = os.path.join(comfy_dir, "user", "default", "workflows")
os.makedirs(wf_dir, exist_ok=True)
for rel in [
    "templates/video_minimax_h3_t2v.json",
    "templates/video_minimax_h3_i2v.json",
    "templates/video_minimax_h3_r2v.json",
]:
    fname = os.path.basename(rel)
    url = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/" + rel
    dst = os.path.join(wf_dir, fname)
    try:
        urllib.request.urlretrieve(url, dst)
        print("Saved workflow template:", dst, flush=True)
    except Exception as exc:
        print("Warning: template fetch failed:", fname, exc, flush=True)
"""
    return f"""import os
import subprocess
import sys
import urllib.request

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"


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


print("=== Checking pre-installed CUDA/PyTorch environment ===", flush=True)
for pkg in ["torch", "torchvision", "torchaudio", "triton", "comfy_kitchen", "hf_transfer"]:
    try:
        m = __import__(pkg)
        print("  %s: %s" % (pkg, getattr(m, "__version__", "installed")), flush=True)
    except ImportError:
        print("  %s: NOT INSTALLED" % pkg, flush=True)

comfy_dir = "/content/ComfyUI"
if not os.path.exists(comfy_dir):
    run("git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git " + comfy_dir)
else:
    run("git pull --ff-only", cwd=comfy_dir, check=False)

run("git log -1 --oneline", cwd=comfy_dir)

req_in = os.path.join(comfy_dir, "requirements.txt")
req_filtered = "/content/comfy_reqs_no_torch.txt"
with open(req_in, "r", encoding="utf-8") as f:
    lines = f.readlines()
filtered = []
for line in lines:
    s = line.strip().lower()
    if s.startswith(("torch", "torchvision", "torchaudio")) and not s.startswith("torchsde"):
        print("  [preserve colab torch] " + line.strip(), flush=True)
        continue
    filtered.append(line)
with open(req_filtered, "w", encoding="utf-8") as f:
    f.writelines(filtered)

has_uv = subprocess.run("which uv", shell=True, capture_output=True).returncode == 0
installer = "uv pip install --system" if has_uv else (sys.executable + " -m pip install -q")
print("Using installer:", installer, flush=True)

run(installer + " -r " + req_filtered)
run(installer + " hf_transfer huggingface_hub comfy-kitchen")

for pkg in ["torchvision", "torchaudio"]:
    try:
        __import__(pkg)
    except ImportError:
        run(installer + " --index-url https://download.pytorch.org/whl/cu130 " + pkg)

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
{templates_block}
print("SETUP_COMFYUI_DONE", flush=True)
"""


def _normalize_custom_domain(domain: Optional[str]) -> str:
    raw = (domain or "").strip().rstrip("/")
    if not raw:
        return ""
    if not raw.startswith(("http://", "https://")):
        return "https://" + raw
    return raw


def _extract_recipe_runtime_opts(extra_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = extra_config or {}
    return {
        "use_drive_cache": bool(cfg.get("use_drive_cache", cfg.get("drive_cache_enabled", False))),
        "hf_token": str(cfg.get("hf_token") or "").strip(),
        "auth_token": str(cfg.get("auth_token") or "").strip(),
        "cloudflared_token": str(cfg.get("cloudflared_token") or "").strip(),
        "custom_domain": _normalize_custom_domain(cfg.get("custom_domain")),
    }


def _build_cloudflared_tunnel_snippet(
    *,
    port: int,
    cf_log: str,
    url_file: str,
    health_path: str,
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    done_marker: str = "TUNNEL_DONE",
) -> str:
    """Return pure-ASCII Python snippet that restarts ONLY cloudflared and emits PUBLIC_URL."""
    cf_token_repr = repr(cloudflared_token)
    custom_domain_repr = repr(custom_domain)
    auth_token_repr = repr(auth_token)
    cf_log_repr = repr(cf_log)
    url_file_repr = repr(url_file)
    health_path_repr = repr(health_path)
    done_marker_repr = repr(done_marker)
    return f"""CF_LOG = {cf_log_repr}
URL_FILE = {url_file_repr}
HEALTH_PATH = {health_path_repr}
CF_TOKEN = {cf_token_repr}
CUSTOM_DOMAIN = {custom_domain_repr}
WORKER_AUTH_TOKEN = {auth_token_repr}
if not WORKER_AUTH_TOKEN and globals().get("WORKER_TOKEN"):
    WORKER_AUTH_TOKEN = str(globals().get("WORKER_TOKEN") or "").strip()

def _http_probe(target_url, timeout=4):
    headers = {{}}
    if WORKER_AUTH_TOKEN:
        headers["Authorization"] = "Bearer " + WORKER_AUTH_TOKEN
    req = urllib.request.Request(target_url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")

subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(1.5)

public_url = None
if CF_TOKEN:
    print("Starting Named Cloudflare Tunnel ...", flush=True)
    cf_env = os.environ.copy()
    cf_env["TUNNEL_TOKEN"] = CF_TOKEN
    with open(CF_LOG, "w", encoding="utf-8") as cf_out:
        subprocess.Popen(
            ["/usr/local/bin/cloudflared", "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN],
            stdout=cf_out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=cf_env,
            start_new_session=True,
        )
    for _ in range(25):
        if os.path.exists(CF_LOG):
            txt = open(CF_LOG, encoding="utf-8", errors="replace").read()
            if "Registered tunnel connection" in txt or "Connection" in txt:
                break
        time.sleep(1)
    public_url = CUSTOM_DOMAIN or None
    if not public_url:
        raise RuntimeError("Named Cloudflare Tunnel requires extra_config.custom_domain")
else:
    with open(CF_LOG, "w", encoding="utf-8") as cf_out:
        subprocess.Popen(
            [
                "/usr/local/bin/cloudflared",
                "tunnel",
                "--url",
                "http://127.0.0.1:{port}",
                "--no-autoupdate",
            ],
            stdout=cf_out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    print("Waiting for Cloudflare Quick Tunnel URL ...", flush=True)
    for _ in range(35):
        if os.path.exists(CF_LOG):
            txt = open(CF_LOG, encoding="utf-8", errors="replace").read()
            m = re.search(r"https://[a-zA-Z0-9\\-]+\\.trycloudflare\\.com", txt)
            if m:
                public_url = m.group(0)
                break
        time.sleep(1)

print("PUBLIC_URL: " + str(public_url), flush=True)
if not public_url:
    if os.path.exists(CF_LOG):
        print(open(CF_LOG, errors="replace").read()[-2000:], flush=True)
    raise RuntimeError("Failed to obtain Cloudflare tunnel URL")

with open(URL_FILE, "w", encoding="utf-8") as f:
    f.write(public_url + "\\n")

ok_pub = False
for _ in range(15):
    try:
        st, _ = _http_probe(public_url + HEALTH_PATH, timeout=5)
        if st == 200:
            ok_pub = True
            break
    except Exception:
        time.sleep(2)
print("PUBLIC_TUNNEL_HEALTH: " + ("OK (HTTP 200)" if ok_pub else "PENDING"), flush=True)
print({done_marker_repr}, flush=True)
"""


def _minimax_h3_download_script(
    *,
    include_bf16: bool = True,
    include_int8: bool = True,
    use_drive_cache: bool = False,
    hf_token: str = "",
) -> str:
    files_list: List[Tuple[str, str]] = []
    if include_int8:
        files_list.append(("diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"))
        files_list.append(("vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    if include_bf16:
        files_list.append(("diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors", "diffusion_models"))
        files_list.append(("vae/minimax_h3_video_vae_fp16.safetensors", "vae"))
    files_list.extend(
        [
            ("text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders"),
            ("vae/minimax_h3_audio_vae_fp32.safetensors", "vae"),
            ("loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "loras"),
            ("loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", "loras"),
        ]
    )
    files_repr = repr(files_list)
    use_drive_repr = repr(bool(use_drive_cache))
    hf_token_repr = repr(hf_token or "")
    return f"""import os
import shutil
import subprocess
import time

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HF_TOKEN = {hf_token_repr}
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
else:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from huggingface_hub import hf_hub_download

REPO_ID = "Comfy-Org/MiniMax-H3"
MODELS_ROOT = "/content/ComfyUI/models"
USE_DRIVE_CACHE = {use_drive_repr}
DRIVE_MOUNT = "/content/drive/MyDrive"
DRIVE_CACHE_ROOT = os.path.join(DRIVE_MOUNT, "colab2api_cache", "minimax-h3")
DRIVE_READY = bool(USE_DRIVE_CACHE and os.path.isdir(DRIVE_MOUNT))
if USE_DRIVE_CACHE and not DRIVE_READY:
    print("[DRIVE CACHE] /content/drive/MyDrive not mounted; using local /content SSD.", flush=True)
elif DRIVE_READY:
    os.makedirs(DRIVE_CACHE_ROOT, exist_ok=True)
    print("[DRIVE CACHE] Enabled staged cache at " + DRIVE_CACHE_ROOT, flush=True)

FILES = {files_repr}

t_all = time.time()
for repo_file, subdir in FILES:
    target_dir = os.path.join(MODELS_ROOT, subdir)
    os.makedirs(target_dir, exist_ok=True)
    fname = os.path.basename(repo_file)
    dst = os.path.join(target_dir, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 100_000_000:
        print("[SKIP existing] %s (%.2f GB)" % (dst, os.path.getsize(dst) / (1024**3)), flush=True)
        continue

    drive_subdir = os.path.join(DRIVE_CACHE_ROOT, subdir)
    drive_file = os.path.join(drive_subdir, fname)
    if DRIVE_READY and os.path.exists(drive_file) and os.path.getsize(drive_file) > 100_000_000:
        t0 = time.time()
        print("[DRIVE CACHE HIT] Staging %s -> local NVMe ..." % fname, flush=True)
        tmp_dst = dst + ".staging"
        shutil.copy2(drive_file, tmp_dst)
        os.replace(tmp_dst, dst)
        sz = os.path.getsize(dst) / (1024**3)
        dt = max(time.time() - t0, 0.1)
        print("[STAGED] %s (%.2f GB in %.1fs, %.1f MB/s)" % (dst, sz, dt, sz * 1024 / dt), flush=True)
        continue

    t0 = time.time()
    print("[DOWNLOADING] " + repo_file + " ...", flush=True)
    hf_hub_download(
        repo_id=REPO_ID,
        filename=repo_file,
        token=(HF_TOKEN if HF_TOKEN else False),
        local_dir=MODELS_ROOT,
    )
    sz = os.path.getsize(dst) / (1024**3)
    dt = max(time.time() - t0, 0.1)
    print("[OK] %s (%.2f GB in %.1fs, %.1f MB/s)" % (dst, sz, dt, sz * 1024 / dt), flush=True)

    if DRIVE_READY:
        try:
            os.makedirs(drive_subdir, exist_ok=True)
            tmp_drive = drive_file + ".part"
            print("[DRIVE CACHE] Backing up %s to Google Drive ..." % fname, flush=True)
            shutil.copy2(dst, tmp_drive)
            os.replace(tmp_drive, drive_file)
            print("[DRIVE CACHE] Saved " + drive_file, flush=True)
        except Exception as exc:
            print("[DRIVE CACHE WARNING] Backup skipped for %s: %s" % (fname, exc), flush=True)

cache_dir = os.path.join(MODELS_ROOT, ".cache")
if os.path.exists(cache_dir):
    shutil.rmtree(cache_dir, ignore_errors=True)

print("\\nAll MiniMax-H3 models ready in %.1fs!" % (time.time() - t_all), flush=True)
r = subprocess.run("df -h /content", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("DOWNLOAD_MODELS_DONE", flush=True)
"""


# ComfyUI has no authentication of its own. Built-in ComfyUI recipes therefore run it on loopback only
# (COMFYUI_INTERNAL_PORT) and put the Colab2API auth proxy on COMFYUI_PUBLIC_PORT, the port the Cloudflare
# tunnel and the SSH fallback point at, so every request needs the node's worker token.
COMFYUI_PUBLIC_PORT = 8188
COMFYUI_INTERNAL_PORT = 8187

COMFYUI_AUTH_PROXY_SOURCE = r'''"""Colab2API auth proxy: bearer-token gate in front of a loopback-only ComfyUI (HTTP + WebSocket).

Every request must carry the node's worker token, either as `Authorization: Bearer <token>` (what the
gateway sends) or as the HttpOnly cookie set by opening `/?c2a_token=<token>` once in a browser.
"""
import asyncio
import hmac
import os
from http.cookies import SimpleCookie

from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar, TCPConnector, WSMsgType, web
from multidict import CIMultiDict

LISTEN_HOST = os.environ.get("C2A_PROXY_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("C2A_PROXY_PORT", "8188"))
UPSTREAM = os.environ.get("C2A_UPSTREAM", "http://127.0.0.1:8187").rstrip("/")
TOKEN = os.environ.get("COLAB2API_WORKER_TOKEN", "").strip()
MAX_BODY = int(os.environ.get("C2A_PROXY_MAX_BODY", str(1024 * 1024 * 1024)))
COOKIE_NAME = "c2a_comfy_token"
QUERY_PARAM = "c2a_token"
SESSION_KEY = web.AppKey("session", ClientSession) if hasattr(web, "AppKey") else "session"

HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
REQUEST_SKIP = HOP_BY_HOP | {"host", "content-length", "authorization"}
UNAUTHORIZED_TEXT = (
    "401 Unauthorized: this ComfyUI is protected by Colab2API.\n"
    "Send 'Authorization: Bearer <token>', or open this URL once in a browser with ?c2a_token=<token>.\n"
    "The token is the node's extra_config.auth_token (also in /content/comfyui_worker_token.txt on the VM).\n"
)


def _token_ok(candidate):
    return bool(candidate) and hmac.compare_digest(candidate.encode("utf-8"), TOKEN.encode("utf-8"))


def _presented_token(request):
    auth = request.headers.get("Authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return request.cookies.get(COOKIE_NAME, "")


def _unauthorized():
    return web.Response(status=401, text=UNAUTHORIZED_TEXT, headers={"WWW-Authenticate": 'Bearer realm="colab2api"'})


def _bad_gateway(exc):
    return web.Response(status=502, text="502 Bad Gateway: ComfyUI is not reachable (%s)\n" % type(exc).__name__)


def _is_https(request):
    proto = request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower()
    return proto == "https" or request.secure


def _upstream_path(request):
    url = request.rel_url
    if QUERY_PARAM in url.query:
        url = url.with_query([(k, v) for k, v in url.query.items() if k != QUERY_PARAM])
    return str(url)


def _strip_auth_cookie(value):
    jar = SimpleCookie()
    try:
        jar.load(value)
    except Exception:
        return value
    if COOKIE_NAME not in jar:
        return value
    return "; ".join(name + "=" + morsel.coded_value for name, morsel in jar.items() if name != COOKIE_NAME)


def _forward_headers(request, websocket=False):
    out = CIMultiDict()
    for name, value in request.headers.items():
        low = name.lower()
        if low in REQUEST_SKIP or (websocket and low.startswith("sec-websocket-")):
            continue
        if low == "cookie":
            value = _strip_auth_cookie(value)
            if not value:
                continue
        out.add(name, value)
    return out


async def _proxy_http(request):
    body = await request.read() if request.body_exists else None
    try:
        upstream = await request.app[SESSION_KEY].request(
            request.method,
            UPSTREAM + _upstream_path(request),
            headers=_forward_headers(request),
            data=body,
            allow_redirects=False,
        )
    except (ClientError, asyncio.TimeoutError, OSError) as exc:
        return _bad_gateway(exc)
    try:
        resp = web.StreamResponse(status=upstream.status, reason=upstream.reason)
        for name, value in upstream.headers.items():
            if name.lower() not in HOP_BY_HOP:
                resp.headers.add(name, value)
        await resp.prepare(request)
        async for chunk in upstream.content.iter_chunked(65536):
            await resp.write(chunk)
        await resp.write_eof()
        return resp
    finally:
        upstream.release()


async def _pump(src, dst):
    try:
        async for msg in src:
            if msg.type == WSMsgType.TEXT:
                await dst.send_str(msg.data)
            elif msg.type == WSMsgType.BINARY:
                await dst.send_bytes(msg.data)
            elif msg.type == WSMsgType.ERROR:
                break
    except Exception:
        pass


async def _proxy_websocket(request):
    protocols = [p.strip() for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",") if p.strip()]
    target = UPSTREAM.replace("https://", "wss://", 1).replace("http://", "ws://", 1) + _upstream_path(request)
    try:
        upstream = await request.app[SESSION_KEY].ws_connect(
            target,
            headers=_forward_headers(request, websocket=True),
            protocols=protocols,
            max_msg_size=0,
        )
    except (ClientError, asyncio.TimeoutError, OSError) as exc:
        return _bad_gateway(exc)
    downstream = web.WebSocketResponse(protocols=protocols, max_msg_size=0)
    try:
        await downstream.prepare(request)
    except Exception:
        await upstream.close()
        raise
    tasks = [asyncio.ensure_future(_pump(downstream, upstream)), asyncio.ensure_future(_pump(upstream, downstream))]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await upstream.close()
        await downstream.close()
    return downstream


async def handle(request):
    if TOKEN:
        query_token = request.query.get(QUERY_PARAM)
        if query_token is not None and request.method in ("GET", "HEAD"):
            if not _token_ok(query_token):
                return _unauthorized()
            resp = web.Response(status=302, headers={"Location": _upstream_path(request)})
            resp.set_cookie(
                COOKIE_NAME,
                TOKEN,
                max_age=7 * 24 * 3600,
                path="/",
                httponly=True,
                samesite="Lax",
                secure=_is_https(request),
            )
            return resp
        preflight = request.method == "OPTIONS" and "Access-Control-Request-Method" in request.headers
        if not preflight and not _token_ok(_presented_token(request)):
            return _unauthorized()
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return await _proxy_websocket(request)
    return await _proxy_http(request)


async def _on_startup(app):
    app[SESSION_KEY] = ClientSession(
        timeout=ClientTimeout(total=None, sock_connect=10),
        auto_decompress=False,
        cookie_jar=DummyCookieJar(),
        skip_auto_headers=("Accept-Encoding", "User-Agent"),
        connector=TCPConnector(limit=0),
    )


async def _on_cleanup(app):
    await app[SESSION_KEY].close()


def main():
    app = web.Application(client_max_size=MAX_BODY)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle)
    mode = "Bearer token required" if TOKEN else "WARNING: no worker token, authentication disabled"
    print("Colab2API ComfyUI auth proxy on %s:%d -> %s (%s)" % (LISTEN_HOST, LISTEN_PORT, UPSTREAM, mode), flush=True)
    web.run_app(app, host=LISTEN_HOST, port=LISTEN_PORT, access_log=None, print=None)


if __name__ == "__main__":
    main()
'''


def _comfyui_runtime_prelude(auth_token: str = "") -> str:
    """Colab-side helpers shared by ComfyUI start/refresh scripts: worker token file, loopback ComfyUI, auth proxy.

    Needs `json`, `os`, `subprocess`, `sys`, `time`, `urllib.error` and `urllib.request` imported first.
    """
    proxy_repr = repr(COMFYUI_AUTH_PROXY_SOURCE)
    auth_token_repr = repr(auth_token or "")
    return f"""COMFY_DIR = "/content/ComfyUI"
COMFY_LOG = "/content/comfyui.log"
COMFY_PUBLIC_PORT = {COMFYUI_PUBLIC_PORT}
COMFY_INTERNAL_PORT = {COMFYUI_INTERNAL_PORT}
PROXY_PATH = "/content/colab2api_comfy_proxy.py"
PROXY_LOG = "/content/comfyui_proxy.log"
TOKEN_FILE = "/content/comfyui_worker_token.txt"
PROXY_SOURCE = {proxy_repr}
WORKER_TOKEN = {auth_token_repr}

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.isfile(TOKEN_FILE):
    try:
        WORKER_TOKEN = open(TOKEN_FILE, "r", encoding="utf-8").read().strip()
    except OSError:
        pass


def _comfy_http_status(port, token=None, timeout=3):
    headers = {{"Authorization": "Bearer " + token}} if token else {{}}
    req = urllib.request.Request("http://127.0.0.1:%d/system_stats" % port, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except Exception:
        return None, b""


def _internal_comfy_stats():
    status, body = _comfy_http_status(COMFY_INTERNAL_PORT)
    if status != 200:
        return None
    try:
        return json.loads(body.decode("utf-8", errors="replace"))
    except ValueError:
        return {{}}


def _start_internal_comfy(log_mode):
    with open(COMFY_LOG, log_mode, encoding="utf-8") as log_f:
        subprocess.Popen(
            [
                sys.executable,
                os.path.join(COMFY_DIR, "main.py"),
                "--listen",
                "127.0.0.1",
                "--port",
                str(COMFY_INTERNAL_PORT),
                "--enable-cors-header",
            ],
            cwd=COMFY_DIR,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )


def _wait_internal_comfy(attempts=90):
    for _ in range(attempts):
        stats = _internal_comfy_stats()
        if stats is not None:
            return stats
        time.sleep(2)
    return None


def _proxy_healthy():
    status, _ = _comfy_http_status(COMFY_PUBLIC_PORT, token=WORKER_TOKEN or None)
    return status == 200


def _start_auth_proxy():
    subprocess.run("pkill -f '[c]olab2api_comfy_proxy.py' || true", shell=True)
    time.sleep(1)
    with open(PROXY_PATH, "w", encoding="utf-8") as pf:
        pf.write(PROXY_SOURCE)
    proxy_env = os.environ.copy()
    proxy_env.update(
        {{
            "COLAB2API_WORKER_TOKEN": WORKER_TOKEN,
            "C2A_PROXY_HOST": "0.0.0.0",
            "C2A_PROXY_PORT": str(COMFY_PUBLIC_PORT),
            "C2A_UPSTREAM": "http://127.0.0.1:%d" % COMFY_INTERNAL_PORT,
        }}
    )
    with open(PROXY_LOG, "a", encoding="utf-8") as log_f:
        subprocess.Popen(
            [sys.executable, PROXY_PATH],
            env=proxy_env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    for _ in range(30):
        if _proxy_healthy():
            return True
        time.sleep(1)
    if os.path.exists(PROXY_LOG):
        print(open(PROXY_LOG, errors="replace").read()[-2000:], flush=True)
    return False


def _report_proxy_mode():
    if not WORKER_TOKEN:
        print("COMFY_AUTH_PROXY: WARNING - no worker token configured; ComfyUI is reachable without authentication.", flush=True)
        return
    status, _ = _comfy_http_status(COMFY_PUBLIC_PORT)
    if status == 401:
        print("COMFY_AUTH_PROXY: enforced (requests without the worker token get HTTP 401)", flush=True)
    else:
        print("COMFY_AUTH_PROXY: WARNING - unauthenticated probe returned " + str(status), flush=True)
"""


def _comfyui_start_script(
    *,
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
) -> str:
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=COMFYUI_PUBLIC_PORT,
        cf_log="/content/cloudflared.log",
        url_file="/content/comfyui_public_url.txt",
        health_path="/system_stats",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="START_COMFYUI_DONE",
    )
    prelude = _comfyui_runtime_prelude(auth_token)
    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

{prelude}
subprocess.run("pkill -f '[C]omfyUI/main.py' || true", shell=True)
# Older deployments ran ComfyUI itself on the public port without authentication.
subprocess.run("pkill -f '[m]ain.py --listen 0.0.0.0 --port 8188' || true", shell=True)
subprocess.run("pkill -f '[c]olab2api_comfy_proxy.py' || true", shell=True)
subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(2)

_start_internal_comfy("w")
print("Started ComfyUI on 127.0.0.1:%d (loopback only), waiting for /system_stats ..." % COMFY_INTERNAL_PORT, flush=True)
stats = _wait_internal_comfy()
if stats is None:
    print("ERROR: ComfyUI did not become ready!", flush=True)
    if os.path.exists(COMFY_LOG):
        print(open(COMFY_LOG, errors="replace").read()[-3000:], flush=True)
    raise RuntimeError("ComfyUI failed to start")

if not _start_auth_proxy():
    raise RuntimeError("Colab2API ComfyUI auth proxy failed to start on port %d" % COMFY_PUBLIC_PORT)
_report_proxy_mode()

print("=== ComfyUI /system_stats ===", flush=True)
print(json.dumps(stats, indent=2), flush=True)

{tunnel_block}
"""


def _comfyui_refresh_tunnel_script(
    *,
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
) -> str:
    """Non-destructive tunnel refresh for ComfyUI: NEVER kills a healthy ComfyUI process."""
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=COMFYUI_PUBLIC_PORT,
        cf_log="/content/cloudflared.log",
        url_file="/content/comfyui_public_url.txt",
        health_path="/system_stats",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="REFRESH_TUNNEL_DONE",
    )
    prelude = _comfyui_runtime_prelude(auth_token)
    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

{prelude}
if _internal_comfy_stats() is not None:
    print("ComfyUI is already healthy on 127.0.0.1:%d; keeping VRAM weights warm." % COMFY_INTERNAL_PORT, flush=True)
    if not _proxy_healthy():
        print("Auth proxy is not answering on port %d; restarting it ..." % COMFY_PUBLIC_PORT, flush=True)
        if not _start_auth_proxy():
            raise RuntimeError("Colab2API ComfyUI auth proxy failed to start during tunnel refresh")
    _report_proxy_mode()
elif _comfy_http_status(COMFY_PUBLIC_PORT)[0] == 200:
    # Deployed before the auth proxy existed: ComfyUI itself answers on the public port without auth.
    print(
        "WARNING: legacy layout - ComfyUI serves port %d directly WITHOUT authentication. Keeping it to preserve "
        "loaded weights; redeploy this node to put it behind the Colab2API auth proxy." % COMFY_PUBLIC_PORT,
        flush=True,
    )
else:
    print("ComfyUI is not running; starting it on 127.0.0.1:%d behind the auth proxy ..." % COMFY_INTERNAL_PORT, flush=True)
    _start_internal_comfy("a")
    if _wait_internal_comfy() is None:
        if os.path.exists(COMFY_LOG):
            print(open(COMFY_LOG, errors="replace").read()[-3000:], flush=True)
        raise RuntimeError("ComfyUI failed to become ready during tunnel refresh")
    if not _start_auth_proxy():
        raise RuntimeError("Colab2API ComfyUI auth proxy failed to start during tunnel refresh")
    _report_proxy_mode()

{tunnel_block}
"""


def _qwen_image_setup_script() -> str:
    return """import os
import subprocess
import sys

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"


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


print("=== Checking pre-installed PyTorch & GPU ===", flush=True)
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name, "VRAM GB:", round(props.total_memory / (1024**3), 1), flush=True)

has_uv = subprocess.run("which uv", shell=True, capture_output=True).returncode == 0
if has_uv:
    print("Using installer: uv pip install --system (preserving Colab torch/CUDA)", flush=True)
    run(
        "uv pip install --system"
        " --upgrade-package diffusers --upgrade-package transformers"
        " --upgrade-package accelerate --upgrade-package huggingface_hub"
        " git+https://github.com/huggingface/diffusers.git"
        " transformers accelerate safetensors pillow fastapi uvicorn huggingface_hub psutil"
    )
else:
    print("Using installer: pip install -q --upgrade-strategy only-if-needed", flush=True)
    run(
        sys.executable
        + " -m pip install -q --upgrade --upgrade-strategy only-if-needed"
        + " git+https://github.com/huggingface/diffusers.git"
        + " transformers accelerate safetensors pillow fastapi uvicorn huggingface_hub psutil"
    )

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
print("SETUP_QWEN_IMAGE_DONE", flush=True)
"""


def _qwen_image_download_script(
    *,
    download_base_model: bool = False,
    use_drive_cache: bool = False,
    hf_token: str = "",
) -> str:
    repos = ["Qwen/Qwen-Image-2.1-Turbo"]
    if download_base_model:
        repos.append("Qwen/Qwen-Image-2.1")
    repos_repr = repr(repos)
    use_drive_repr = repr(bool(use_drive_cache))
    hf_token_repr = repr(hf_token or "")
    return f"""import os
import shutil
import subprocess
import time

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HF_TOKEN = {hf_token_repr}
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
else:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from huggingface_hub import snapshot_download

REPOS = {repos_repr}
LOCAL_MODELS_ROOT = "/content/qwen_models"
USE_DRIVE_CACHE = {use_drive_repr}
DRIVE_MOUNT = "/content/drive/MyDrive"
DRIVE_CACHE_ROOT = os.path.join(DRIVE_MOUNT, "colab2api_cache", "qwen-image-2.1")
DRIVE_READY = bool(USE_DRIVE_CACHE and os.path.isdir(DRIVE_MOUNT))

os.makedirs(LOCAL_MODELS_ROOT, exist_ok=True)
if USE_DRIVE_CACHE and not DRIVE_READY:
    print("[DRIVE CACHE] /content/drive/MyDrive not mounted; using local /content SSD.", flush=True)
elif DRIVE_READY:
    os.makedirs(DRIVE_CACHE_ROOT, exist_ok=True)
    print("[DRIVE CACHE] Enabled staged cache at " + DRIVE_CACHE_ROOT, flush=True)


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


t_all = time.time()
for repo_id in REPOS:
    slug = repo_id.replace("/", "__")
    local_repo = os.path.join(LOCAL_MODELS_ROOT, slug)
    drive_repo = os.path.join(DRIVE_CACHE_ROOT, slug)
    t0 = time.time()

    if os.path.isfile(os.path.join(local_repo, "model_index.json")):
        print("[SKIP existing] %s at %s" % (repo_id, local_repo), flush=True)
        continue

    if DRIVE_READY and os.path.isfile(os.path.join(drive_repo, "model_index.json")):
        print("[DRIVE CACHE HIT] Staging %s -> %s ..." % (repo_id, local_repo), flush=True)
        n_copied = _sync_tree(drive_repo, local_repo)
        print("[STAGED] %s (%d files in %.1fs)" % (repo_id, n_copied, time.time() - t0), flush=True)
        continue

    print("[DOWNLOADING] " + repo_id + " ...", flush=True)
    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_repo,
        token=(HF_TOKEN if HF_TOKEN else False),
    )
    print("[OK] %s cached at %s in %.1fs" % (repo_id, local_path, time.time() - t0), flush=True)

    cache_sub = os.path.join(local_repo, ".cache")
    if os.path.exists(cache_sub):
        shutil.rmtree(cache_sub, ignore_errors=True)

    if DRIVE_READY:
        try:
            print("[DRIVE CACHE] Backing up %s to Google Drive ..." % repo_id, flush=True)
            n_backed = _sync_tree(local_repo, drive_repo)
            print("[DRIVE CACHE] Synced %d files to %s" % (n_backed, drive_repo), flush=True)
        except Exception as exc:
            print("[DRIVE CACHE WARNING] Backup skipped for %s: %s" % (repo_id, exc), flush=True)

print("\\nQwen-Image-2.1 cache ready in %.1fs!" % (time.time() - t_all), flush=True)
r = subprocess.run("df -h /content", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("DOWNLOAD_QWEN_IMAGE_DONE", flush=True)
"""


QWEN_IMAGE_SERVER_SOURCE = '''"""Remote FastAPI + Diffusers worker server for Qwen-Image-2.1 (T2I & Image Editing)."""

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
LOCAL_MODELS_ROOT = "/content/qwen_models"

MODEL_REPO_MAP = {
    "qwen-image-2.1-turbo": "Qwen/Qwen-Image-2.1-Turbo",
    "qwen-image-edit-2.1": "Qwen/Qwen-Image-2.1-Turbo",
    "qwen-image-2.1": "Qwen/Qwen-Image-2.1",
}

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.environ.get("PREWARM_QWEN", "1") == "1":
        async def _bg_prewarm():
            global _prewarming
            _prewarming = True
            try:
                async with _pipe_lock:
                    await asyncio.to_thread(_load_pipeline_sync, "Qwen/Qwen-Image-2.1-Turbo")
            except Exception as exc:
                print("[worker] Background prewarm warning:", exc, flush=True)
            finally:
                _prewarming = False

        asyncio.create_task(_bg_prewarm())
    yield


app = FastAPI(title="Colab2API Qwen-Image-2.1 Worker", version="1.2.0", lifespan=_lifespan)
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


_pipe_lock = asyncio.Lock()
_loaded_repo: Optional[str] = None
_pipe: Any = None
_pipe_offload_mode: str = "none"
_prewarming: bool = False
_queue_running = 0
_queue_pending = 0


def _get_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def _resolve_model_source(repo_id: str) -> str:
    slug = repo_id.replace("/", "__")
    local_dir = os.path.join(LOCAL_MODELS_ROOT, slug)
    if os.path.isfile(os.path.join(local_dir, "model_index.json")):
        return local_dir
    return repo_id


def _load_pipeline_sync(repo_id: str, *, force_sequential: bool = False) -> Any:
    global _pipe, _loaded_repo, _pipe_offload_mode
    if _pipe is not None and _loaded_repo == repo_id and (not force_sequential or _pipe_offload_mode == "sequential"):
        return _pipe

    if _pipe is not None:
        del _pipe
        _pipe = None
        _pipe_offload_mode = "none"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    import diffusers

    pipe_cls = getattr(diffusers, "QwenImage21Pipeline", None) or getattr(
        diffusers, "DiffusionPipeline"
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    source = _resolve_model_source(repo_id)
    print("[worker] Loading pipeline %s from %s (%s) ..." % (repo_id, source, pipe_cls.__name__), flush=True)
    pipe = pipe_cls.from_pretrained(source, torch_dtype=dtype)

    vram_gb = _get_vram_gb()
    if torch.cuda.is_available():
        if force_sequential and hasattr(pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
            _pipe_offload_mode = "sequential"
        elif vram_gb >= 44.0:
            pipe = pipe.to("cuda")
            _pipe_offload_mode = "cuda"
        else:
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                _pipe_offload_mode = "model_offload"
            elif hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
                _pipe_offload_mode = "sequential"
            else:
                pipe = pipe.to("cuda")
                _pipe_offload_mode = "cuda"
        if hasattr(pipe, "enable_vae_tiling"):
            try:
                pipe.enable_vae_tiling()
            except Exception:
                pass
        if hasattr(pipe, "enable_vae_slicing"):
            try:
                pipe.enable_vae_slicing()
            except Exception:
                pass

    _pipe = pipe
    _loaded_repo = repo_id
    print(
        "[worker] Pipeline ready: %s (VRAM=%.1fGB, mode=%s)" % (repo_id, vram_gb, _pipe_offload_mode),
        flush=True,
    )
    return _pipe


def _invoke_qwen_pipe(pipe: Any, raw_kwargs: Dict[str, Any], *, is_turbo: bool, steps: Optional[int], cfg_scale: Optional[float]) -> Any:
    """Filter kwargs against actual QwenImage21Pipeline.__call__ signature safely."""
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

    # Respect built-in 8-step turbo sample_sigmas unless custom step count was requested
    if steps is not None and (not is_turbo or int(steps) != 8):
        if accepts_var_kw or "num_inference_steps" in params:
            kwargs["num_inference_steps"] = int(steps)

    if cfg_scale is not None:
        if "true_cfg_scale" in params:
            kwargs["true_cfg_scale"] = float(cfg_scale)
        elif "guidance_scale" in params:
            kwargs["guidance_scale"] = float(cfg_scale)

    return pipe(**kwargs)


class GenerateRequest(BaseModel):
    prompt: str
    model: str = "qwen-image-2.1-turbo"
    width: int = 1024
    height: int = 1024
    steps: int = 8
    cfg_scale: float = 1.0
    seed: int = -1
    n: int = 1
    negative_prompt: str = ""


class EditRequest(BaseModel):
    prompt: str
    images_b64: List[str] = Field(default_factory=list)
    model: str = "qwen-image-edit-2.1"
    width: Optional[int] = None
    height: Optional[int] = None
    steps: int = 8
    cfg_scale: float = 1.0
    seed: int = -1
    n: int = 1


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_pil(data: str) -> Image.Image:
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGB")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "qwen-image-2.1",
        "auth_enabled": bool(WORKER_AUTH_TOKEN),
        "loaded_model": _loaded_repo,
        "prewarming": _prewarming,
        "offload_mode": _pipe_offload_mode,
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
            "service": "qwen-image-2.1",
            "pytorch_version": torch.__version__,
            "ram_total": int(vm.total),
            "ram_free": int(vm.available),
        },
        "devices": devices,
        "queue_running": _queue_running,
        "queue_pending": _queue_pending,
    }


@app.post("/generate")
async def generate(req: GenerateRequest):
    global _queue_running, _queue_pending
    repo_id = MODEL_REPO_MAP.get(req.model.strip().lower(), "Qwen/Qwen-Image-2.1-Turbo")
    _queue_pending += 1
    t0 = time.time()
    try:
        async with _pipe_lock:
            _queue_pending = max(0, _queue_pending - 1)
            _queue_running += 1
            try:
                def _run():
                    pipe = _load_pipeline_sync(repo_id)
                    is_turbo = "turbo" in repo_id.lower()
                    base_seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)
                    results = []
                    for idx in range(max(1, min(4, req.n))):
                        cur_seed = base_seed + idx
                        gen_dev = "cuda" if (torch.cuda.is_available() and _pipe_offload_mode == "cuda") else "cpu"
                        generator = torch.Generator(device=gen_dev).manual_seed(cur_seed)
                        raw_kwargs: Dict[str, Any] = {
                            "prompt": req.prompt,
                            "width": req.width,
                            "height": req.height,
                            "generator": generator,
                        }
                        if req.negative_prompt:
                            raw_kwargs["negative_prompt"] = req.negative_prompt
                        try:
                            out = _invoke_qwen_pipe(pipe, raw_kwargs, is_turbo=is_turbo, steps=req.steps, cfg_scale=req.cfg_scale)
                        except torch.cuda.OutOfMemoryError:
                            print("[worker] CUDA OOM in %s mode; retrying with sequential CPU offload..." % _pipe_offload_mode, flush=True)
                            pipe = _load_pipeline_sync(repo_id, force_sequential=True)
                            raw_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(cur_seed)
                            out = _invoke_qwen_pipe(pipe, raw_kwargs, is_turbo=is_turbo, steps=req.steps, cfg_scale=req.cfg_scale)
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
                    "model": req.model,
                    "repo_id": repo_id,
                    "elapsed_sec": round(time.time() - t0, 2),
                }
            finally:
                _queue_running = max(0, _queue_running - 1)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/edit")
async def edit_image(req: EditRequest):
    global _queue_running, _queue_pending
    if not req.images_b64:
        raise HTTPException(status_code=400, detail="images_b64 is required for /edit")
    repo_id = MODEL_REPO_MAP.get(req.model.strip().lower(), "Qwen/Qwen-Image-2.1-Turbo")
    _queue_pending += 1
    t0 = time.time()
    try:
        async with _pipe_lock:
            _queue_pending = max(0, _queue_pending - 1)
            _queue_running += 1
            try:
                def _run():
                    pipe = _load_pipeline_sync(repo_id)
                    is_turbo = "turbo" in repo_id.lower()
                    pil_images = [_b64_to_pil(b) for b in req.images_b64]
                    base_seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)
                    results = []
                    for idx in range(max(1, min(4, req.n))):
                        cur_seed = base_seed + idx
                        gen_dev = "cuda" if (torch.cuda.is_available() and _pipe_offload_mode == "cuda") else "cpu"
                        generator = torch.Generator(device=gen_dev).manual_seed(cur_seed)
                        raw_kwargs: Dict[str, Any] = {
                            "prompt": req.prompt,
                            "image": pil_images[0] if len(pil_images) == 1 else pil_images,
                            "generator": generator,
                            "use_kv_cache": True,
                        }
                        if req.width:
                            raw_kwargs["width"] = req.width
                        if req.height:
                            raw_kwargs["height"] = req.height
                        try:
                            out = _invoke_qwen_pipe(pipe, raw_kwargs, is_turbo=is_turbo, steps=req.steps, cfg_scale=req.cfg_scale)
                        except torch.cuda.OutOfMemoryError:
                            print("[worker] CUDA OOM during edit in %s mode; retrying with sequential CPU offload..." % _pipe_offload_mode, flush=True)
                            pipe = _load_pipeline_sync(repo_id, force_sequential=True)
                            raw_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(cur_seed)
                            out = _invoke_qwen_pipe(pipe, raw_kwargs, is_turbo=is_turbo, steps=req.steps, cfg_scale=req.cfg_scale)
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
                    "model": req.model,
                    "repo_id": repo_id,
                    "elapsed_sec": round(time.time() - t0, 2),
                }
            finally:
                _queue_running = max(0, _queue_running - 1)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8189, log_level="info")
'''


def _qwen_image_start_script(
    *,
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hf_token: str = "",
) -> str:
    server_repr = repr(QWEN_IMAGE_SERVER_SOURCE)
    auth_token_repr = repr(auth_token or "")
    hf_token_repr = repr(hf_token or "")
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=8189,
        cf_log="/content/cloudflared_qwen.log",
        url_file="/content/qwen_public_url.txt",
        health_path="/health",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="START_QWEN_IMAGE_DONE",
    )
    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.request

SERVER_PATH = "/content/qwen_image_server.py"
SERVER_LOG = "/content/qwen_server.log"
TOKEN_FILE = "/content/qwen_worker_token.txt"
WORKER_TOKEN = {auth_token_repr}
HF_TOKEN = {hf_token_repr}

print("Writing Qwen-Image-2.1 worker server to " + SERVER_PATH + " ...", flush=True)
with open(SERVER_PATH, "w", encoding="utf-8") as f:
    f.write({server_repr})

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.exists(TOKEN_FILE):
    try:
        os.unlink(TOKEN_FILE)
    except OSError:
        pass

subprocess.run("pkill -f '[q]wen_image_server.py' || true", shell=True)
subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(2)

srv_env = os.environ.copy()
if WORKER_TOKEN:
    srv_env["COLAB2API_WORKER_TOKEN"] = WORKER_TOKEN
if HF_TOKEN:
    srv_env["HF_TOKEN"] = HF_TOKEN
    srv_env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

with open(SERVER_LOG, "w", encoding="utf-8") as log_f:
    subprocess.Popen(
        [sys.executable, SERVER_PATH],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=srv_env,
        start_new_session=True,
    )
print("Started Qwen-Image-2.1 server, waiting for http://127.0.0.1:8189/health ...", flush=True)

ok_local = False
for _i in range(60):
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8189/health", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                print("Local health:", resp.read().decode("utf-8"), flush=True)
                ok_local = True
                break
    except Exception:
        if _i > 0 and _i % 5 == 0:
            print("  waiting for local Qwen worker (%ds)..." % (_i * 2), flush=True)
        time.sleep(2)

if not ok_local:
    if os.path.exists(SERVER_LOG):
        print(open(SERVER_LOG, errors="replace").read()[-3000:], flush=True)
    raise RuntimeError("Qwen-Image-2.1 worker server failed to start")

{tunnel_block}
"""


def _qwen_image_refresh_tunnel_script(
    *,
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hf_token: str = "",
) -> str:
    """Non-destructive tunnel refresh for Qwen-Image-2.1: NEVER kills a healthy worker process."""
    server_repr = repr(QWEN_IMAGE_SERVER_SOURCE)
    auth_token_repr = repr(auth_token or "")
    hf_token_repr = repr(hf_token or "")
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=8189,
        cf_log="/content/cloudflared_qwen.log",
        url_file="/content/qwen_public_url.txt",
        health_path="/health",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="REFRESH_TUNNEL_DONE",
    )
    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.request

SERVER_PATH = "/content/qwen_image_server.py"
SERVER_LOG = "/content/qwen_server.log"
TOKEN_FILE = "/content/qwen_worker_token.txt"
WORKER_TOKEN = {auth_token_repr}
HF_TOKEN = {hf_token_repr}

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.isfile(TOKEN_FILE):
    try:
        WORKER_TOKEN = open(TOKEN_FILE, "r", encoding="utf-8").read().strip()
    except OSError:
        pass


def _is_qwen_healthy():
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8189/health", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


if _is_qwen_healthy():
    print("Qwen-Image-2.1 server is already healthy on 127.0.0.1:8189; keeping VRAM weights warm.", flush=True)
else:
    print("Qwen-Image-2.1 server is not listening on 127.0.0.1:8189; starting worker ...", flush=True)
    if not os.path.exists(SERVER_PATH):
        with open(SERVER_PATH, "w", encoding="utf-8") as f:
            f.write({server_repr})
    srv_env = os.environ.copy()
    if WORKER_TOKEN:
        srv_env["COLAB2API_WORKER_TOKEN"] = WORKER_TOKEN
    if HF_TOKEN:
        srv_env["HF_TOKEN"] = HF_TOKEN
        srv_env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    with open(SERVER_LOG, "a", encoding="utf-8") as log_f:
        subprocess.Popen(
            [sys.executable, SERVER_PATH],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=srv_env,
            start_new_session=True,
        )
    ready = False
    for _ in range(60):
        if _is_qwen_healthy():
            ready = True
            break
        time.sleep(2)
    if not ready:
        if os.path.exists(SERVER_LOG):
            print(open(SERVER_LOG, errors="replace").read()[-3000:], flush=True)
        raise RuntimeError("Qwen-Image-2.1 worker server failed to become ready during tunnel refresh")

{tunnel_block}
"""


def _flux2_setup_script() -> str:
    return """import os
import subprocess
import sys

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"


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


print("=== Checking PyTorch & GPU for FLUX.2 ===", flush=True)
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name, "VRAM GB:", round(props.total_memory / (1024**3), 1), flush=True)

has_uv = subprocess.run("which uv", shell=True, capture_output=True).returncode == 0
if has_uv:
    print("Using installer: uv pip install --system (preserving Colab torch/CUDA)", flush=True)
    run(
        "uv pip install --system"
        " --upgrade-package diffusers --upgrade-package transformers"
        " --upgrade-package accelerate --upgrade-package huggingface_hub"
        " git+https://github.com/huggingface/diffusers.git"
        " transformers accelerate safetensors sentencepiece protobuf pillow"
        " fastapi uvicorn huggingface_hub psutil"
    )
else:
    print("Using installer: pip install -q --upgrade-strategy only-if-needed", flush=True)
    run(
        sys.executable
        + " -m pip install -q --upgrade --upgrade-strategy only-if-needed"
        + " git+https://github.com/huggingface/diffusers.git"
        + " transformers accelerate safetensors sentencepiece protobuf pillow"
        + " fastapi uvicorn huggingface_hub psutil"
    )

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
print("SETUP_FLUX2_DONE", flush=True)
"""


def _flux2_download_script(
    *,
    hf_repo_dev: str = "black-forest-labs/FLUX.2-dev",
    hf_repo_schnell: str = "black-forest-labs/FLUX.2-schnell",
    download_schnell: bool = False,
    use_drive_cache: bool = False,
    hf_token: str = "",
) -> str:
    repos = [hf_repo_dev or "black-forest-labs/FLUX.2-dev"]
    if download_schnell and hf_repo_schnell:
        repos.append(hf_repo_schnell)
    repos_repr = repr(repos)
    use_drive_repr = repr(bool(use_drive_cache))
    hf_token_repr = repr(hf_token or "")
    return f"""import os
import shutil
import subprocess
import time

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HF_TOKEN = {hf_token_repr}
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
else:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from huggingface_hub import snapshot_download

REPOS = {repos_repr}
LOCAL_MODELS_ROOT = "/content/flux2_models"
USE_DRIVE_CACHE = {use_drive_repr}
DRIVE_MOUNT = "/content/drive/MyDrive"
DRIVE_CACHE_ROOT = os.path.join(DRIVE_MOUNT, "colab2api_cache", "flux-2")
DRIVE_READY = bool(USE_DRIVE_CACHE and os.path.isdir(DRIVE_MOUNT))

os.makedirs(LOCAL_MODELS_ROOT, exist_ok=True)
if USE_DRIVE_CACHE and not DRIVE_READY:
    print("[DRIVE CACHE] /content/drive/MyDrive not mounted; using local /content SSD.", flush=True)
elif DRIVE_READY:
    os.makedirs(DRIVE_CACHE_ROOT, exist_ok=True)
    print("[DRIVE CACHE] Enabled staged cache at " + DRIVE_CACHE_ROOT, flush=True)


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


t_all = time.time()
for repo_id in REPOS:
    slug = repo_id.replace("/", "__")
    local_repo = os.path.join(LOCAL_MODELS_ROOT, slug)
    drive_repo = os.path.join(DRIVE_CACHE_ROOT, slug)
    t0 = time.time()

    if os.path.isfile(os.path.join(local_repo, "model_index.json")):
        print("[SKIP existing] %s at %s" % (repo_id, local_repo), flush=True)
        continue

    if DRIVE_READY and os.path.isfile(os.path.join(drive_repo, "model_index.json")):
        print("[DRIVE CACHE HIT] Staging %s -> %s ..." % (repo_id, local_repo), flush=True)
        n_copied = _sync_tree(drive_repo, local_repo)
        print("[STAGED] %s (%d files in %.1fs)" % (repo_id, n_copied, time.time() - t0), flush=True)
        continue

    print("[DOWNLOADING] " + repo_id + " ...", flush=True)
    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_repo,
        token=(HF_TOKEN if HF_TOKEN else False),
    )
    print("[OK] %s cached at %s in %.1fs" % (repo_id, local_path, time.time() - t0), flush=True)

    cache_sub = os.path.join(local_repo, ".cache")
    if os.path.exists(cache_sub):
        shutil.rmtree(cache_sub, ignore_errors=True)

    if DRIVE_READY:
        try:
            print("[DRIVE CACHE] Backing up %s to Google Drive ..." % repo_id, flush=True)
            n_backed = _sync_tree(local_repo, drive_repo)
            print("[DRIVE CACHE] Synced %d files to %s" % (n_backed, drive_repo), flush=True)
        except Exception as exc:
            print("[DRIVE CACHE WARNING] Backup skipped for %s: %s" % (repo_id, exc), flush=True)

print("\\nFLUX.2 cache ready in %.1fs!" % (time.time() - t_all), flush=True)
r = subprocess.run("df -h /content", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("DOWNLOAD_FLUX2_DONE", flush=True)
"""


FLUX2_SERVER_SOURCE = '''"""Remote FastAPI + Diffusers worker server for FLUX.2 (dev & schnell)."""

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
from pydantic import BaseModel

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

WORKER_AUTH_TOKEN = os.environ.get("COLAB2API_WORKER_TOKEN", "").strip()
LOCAL_MODELS_ROOT = "/content/flux2_models"
HF_REPO_DEV = os.environ.get("FLUX2_REPO_DEV", "black-forest-labs/FLUX.2-dev").strip()
HF_REPO_SCHNELL = os.environ.get("FLUX2_REPO_SCHNELL", "black-forest-labs/FLUX.2-schnell").strip()

MODEL_REPO_MAP = {
    "flux-2": HF_REPO_DEV,
    "flux-2-dev": HF_REPO_DEV,
    "flux-2-schnell": HF_REPO_SCHNELL,
}

app = FastAPI(title="Colab2API FLUX.2 Worker", version="3.0.0")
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


_pipe_lock = asyncio.Lock()
_loaded_repo: Optional[str] = None
_pipe: Any = None
_queue_running = 0
_queue_pending = 0


def _get_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def _resolve_model_source(repo_id: str) -> str:
    slug = repo_id.replace("/", "__")
    local_dir = os.path.join(LOCAL_MODELS_ROOT, slug)
    if os.path.isfile(os.path.join(local_dir, "model_index.json")):
        return local_dir
    return repo_id


def _load_pipeline_sync(repo_id: str) -> Any:
    global _pipe, _loaded_repo
    if _pipe is not None and _loaded_repo == repo_id:
        return _pipe

    if _pipe is not None:
        del _pipe
        _pipe = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    import diffusers

    pipe_cls = (
        getattr(diffusers, "Flux2Pipeline", None)
        or getattr(diffusers, "FluxPipeline", None)
        or getattr(diffusers, "DiffusionPipeline")
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    source = _resolve_model_source(repo_id)
    print("[flux2] Loading pipeline %s from %s (%s) ..." % (repo_id, source, pipe_cls.__name__), flush=True)
    pipe = pipe_cls.from_pretrained(source, torch_dtype=dtype)

    vram_gb = _get_vram_gb()
    if torch.cuda.is_available():
        if vram_gb >= 44.0:
            pipe = pipe.to("cuda")
        elif hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")
        if hasattr(pipe, "enable_vae_tiling"):
            try:
                pipe.enable_vae_tiling()
            except Exception:
                pass

    _pipe = pipe
    _loaded_repo = repo_id
    print("[flux2] Pipeline ready: %s (VRAM=%.1fGB)" % (repo_id, vram_gb), flush=True)
    return _pipe


class GenerateRequest(BaseModel):
    prompt: str
    model: str = "flux-2-dev"
    width: int = 1024
    height: int = 1024
    steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    guidance_scale: Optional[float] = None
    seed: int = -1
    n: int = 1
    negative_prompt: str = ""


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "flux-2",
        "auth_enabled": bool(WORKER_AUTH_TOKEN),
        "loaded_model": _loaded_repo,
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
            "service": "flux-2",
            "pytorch_version": torch.__version__,
            "ram_total": int(vm.total),
            "ram_free": int(vm.available),
        },
        "devices": devices,
        "queue_running": _queue_running,
        "queue_pending": _queue_pending,
    }


@app.post("/generate")
async def generate(req: GenerateRequest):
    global _queue_running, _queue_pending
    model_low = (req.model or "flux-2-dev").strip().lower()
    repo_id = MODEL_REPO_MAP.get(model_low, HF_REPO_DEV)
    is_schnell = "schnell" in model_low
    eff_steps = int(req.steps) if req.steps is not None else (4 if is_schnell else 28)
    raw_cfg = req.guidance_scale if req.guidance_scale is not None else req.cfg_scale
    eff_cfg = float(raw_cfg) if raw_cfg is not None else (0.0 if is_schnell else 3.5)

    _queue_pending += 1
    t0 = time.time()
    try:
        async with _pipe_lock:
            _queue_pending = max(0, _queue_pending - 1)
            _queue_running += 1
            try:
                def _run():
                    pipe = _load_pipeline_sync(repo_id)
                    base_seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)
                    results = []
                    for idx in range(max(1, min(4, req.n))):
                        cur_seed = base_seed + idx
                        gen_dev = "cuda" if torch.cuda.is_available() else "cpu"
                        generator = torch.Generator(device=gen_dev).manual_seed(cur_seed)
                        kwargs: Dict[str, Any] = {
                            "prompt": req.prompt,
                            "width": req.width,
                            "height": req.height,
                            "num_inference_steps": eff_steps,
                            "guidance_scale": eff_cfg,
                            "generator": generator,
                        }
                        out = pipe(**kwargs)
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
                    "model": req.model,
                    "repo_id": repo_id,
                    "elapsed_sec": round(time.time() - t0, 2),
                }
            finally:
                _queue_running = max(0, _queue_running - 1)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    if os.environ.get("PREWARM_FLUX2", "0") == "1":
        try:
            _load_pipeline_sync(HF_REPO_DEV)
        except Exception as exc:
            print("[flux2] Prewarm warning:", exc, flush=True)
    uvicorn.run(app, host="0.0.0.0", port=8190, log_level="info")
'''


def _flux2_start_script(
    *,
    hf_repo_dev: str = "black-forest-labs/FLUX.2-dev",
    hf_repo_schnell: str = "black-forest-labs/FLUX.2-schnell",
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hf_token: str = "",
) -> str:
    server_repr = repr(FLUX2_SERVER_SOURCE)
    auth_token_repr = repr(auth_token or "")
    hf_token_repr = repr(hf_token or "")
    repo_dev_repr = repr(hf_repo_dev or "black-forest-labs/FLUX.2-dev")
    repo_schnell_repr = repr(hf_repo_schnell or "black-forest-labs/FLUX.2-schnell")
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=8190,
        cf_log="/content/cloudflared_flux2.log",
        url_file="/content/flux2_public_url.txt",
        health_path="/health",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="START_FLUX2_DONE",
    )
    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.request

SERVER_PATH = "/content/flux2_server.py"
SERVER_LOG = "/content/flux2_server.log"
TOKEN_FILE = "/content/flux2_worker_token.txt"
WORKER_TOKEN = {auth_token_repr}
HF_TOKEN = {hf_token_repr}
HF_REPO_DEV = {repo_dev_repr}
HF_REPO_SCHNELL = {repo_schnell_repr}

with open(SERVER_PATH, "w", encoding="utf-8") as f:
    f.write({server_repr})

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.exists(TOKEN_FILE):
    try:
        os.unlink(TOKEN_FILE)
    except OSError:
        pass

subprocess.run("pkill -f '[f]lux2_server.py' || true", shell=True)
subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(2)

srv_env = os.environ.copy()
srv_env["FLUX2_REPO_DEV"] = HF_REPO_DEV
srv_env["FLUX2_REPO_SCHNELL"] = HF_REPO_SCHNELL
if WORKER_TOKEN:
    srv_env["COLAB2API_WORKER_TOKEN"] = WORKER_TOKEN
if HF_TOKEN:
    srv_env["HF_TOKEN"] = HF_TOKEN
    srv_env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

with open(SERVER_LOG, "w", encoding="utf-8") as log_f:
    subprocess.Popen(
        [sys.executable, SERVER_PATH],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=srv_env,
        start_new_session=True,
    )
print("Started FLUX.2 server, waiting for http://127.0.0.1:8190/health ...", flush=True)

ok_local = False
for _ in range(60):
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8190/health", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                print("Local health:", resp.read().decode("utf-8"), flush=True)
                ok_local = True
                break
    except Exception:
        time.sleep(2)

if not ok_local:
    if os.path.exists(SERVER_LOG):
        print(open(SERVER_LOG, errors="replace").read()[-3000:], flush=True)
    raise RuntimeError("FLUX.2 worker server failed to start")

{tunnel_block}
"""


def _flux2_refresh_tunnel_script(
    *,
    hf_repo_dev: str = "black-forest-labs/FLUX.2-dev",
    hf_repo_schnell: str = "black-forest-labs/FLUX.2-schnell",
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hf_token: str = "",
) -> str:
    """Non-destructive tunnel refresh for FLUX.2: NEVER kills a healthy worker process."""
    server_repr = repr(FLUX2_SERVER_SOURCE)
    auth_token_repr = repr(auth_token or "")
    hf_token_repr = repr(hf_token or "")
    repo_dev_repr = repr(hf_repo_dev or "black-forest-labs/FLUX.2-dev")
    repo_schnell_repr = repr(hf_repo_schnell or "black-forest-labs/FLUX.2-schnell")
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=8190,
        cf_log="/content/cloudflared_flux2.log",
        url_file="/content/flux2_public_url.txt",
        health_path="/health",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="REFRESH_TUNNEL_DONE",
    )
    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.request

SERVER_PATH = "/content/flux2_server.py"
SERVER_LOG = "/content/flux2_server.log"
TOKEN_FILE = "/content/flux2_worker_token.txt"
WORKER_TOKEN = {auth_token_repr}
HF_TOKEN = {hf_token_repr}
HF_REPO_DEV = {repo_dev_repr}
HF_REPO_SCHNELL = {repo_schnell_repr}

if WORKER_TOKEN:
    with open(TOKEN_FILE, "w", encoding="utf-8") as tf:
        tf.write(WORKER_TOKEN + "\\n")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
elif os.path.isfile(TOKEN_FILE):
    try:
        WORKER_TOKEN = open(TOKEN_FILE, "r", encoding="utf-8").read().strip()
    except OSError:
        pass


def _is_flux2_healthy():
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8190/health", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


if _is_flux2_healthy():
    print("FLUX.2 server is already healthy on 127.0.0.1:8190; keeping VRAM weights warm.", flush=True)
else:
    print("FLUX.2 server is not listening on 127.0.0.1:8190; starting worker ...", flush=True)
    if not os.path.exists(SERVER_PATH):
        with open(SERVER_PATH, "w", encoding="utf-8") as f:
            f.write({server_repr})
    srv_env = os.environ.copy()
    srv_env["FLUX2_REPO_DEV"] = HF_REPO_DEV
    srv_env["FLUX2_REPO_SCHNELL"] = HF_REPO_SCHNELL
    if WORKER_TOKEN:
        srv_env["COLAB2API_WORKER_TOKEN"] = WORKER_TOKEN
    if HF_TOKEN:
        srv_env["HF_TOKEN"] = HF_TOKEN
        srv_env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    with open(SERVER_LOG, "a", encoding="utf-8") as log_f:
        subprocess.Popen(
            [sys.executable, SERVER_PATH],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=srv_env,
            start_new_session=True,
        )
    ready = False
    for _ in range(60):
        if _is_flux2_healthy():
            ready = True
            break
        time.sleep(2)
    if not ready:
        if os.path.exists(SERVER_LOG):
            print(open(SERVER_LOG, errors="replace").read()[-3000:], flush=True)
        raise RuntimeError("FLUX.2 worker server failed to become ready during tunnel refresh")

{tunnel_block}
"""


# ---------------------------------------------------------------------------
# vLLM OpenAI-Compatible Server Scripts (Pure ASCII, Port 8000)
# ---------------------------------------------------------------------------


def _vllm_setup_script() -> str:
    return """import os
import subprocess
import sys

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"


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


print("=== Checking PyTorch & GPU for vLLM ===", flush=True)
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name, "VRAM GB:", round(props.total_memory / (1024**3), 1), flush=True)

has_uv = subprocess.run("which uv", shell=True, capture_output=True).returncode == 0
installer = "uv pip install --system" if has_uv else (sys.executable + " -m pip install -q")
print("Using installer:", installer, flush=True)

run(installer + " vllm huggingface_hub hf_transfer psutil")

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
print("SETUP_VLLM_DONE", flush=True)
"""


def _vllm_download_script(
    *,
    hf_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    use_drive_cache: bool = False,
    hf_token: str = "",
) -> str:
    model_repr = repr(hf_model_id or "Qwen/Qwen2.5-7B-Instruct")
    use_drive_repr = repr(bool(use_drive_cache))
    hf_token_repr = repr(hf_token or "")
    return f"""import os
import shutil
import subprocess
import time

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HF_TOKEN = {hf_token_repr}
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
else:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from huggingface_hub import snapshot_download

MODEL_ID = {model_repr}
LOCAL_ROOT = "/content/vllm_models"
USE_DRIVE_CACHE = {use_drive_repr}
DRIVE_MOUNT = "/content/drive/MyDrive"
DRIVE_CACHE_ROOT = os.path.join(DRIVE_MOUNT, "colab2api_cache", "vllm-openai")
DRIVE_READY = bool(USE_DRIVE_CACHE and os.path.isdir(DRIVE_MOUNT))

os.makedirs(LOCAL_ROOT, exist_ok=True)
slug = MODEL_ID.replace("/", "__")
local_repo = os.path.join(LOCAL_ROOT, slug)
drive_repo = os.path.join(DRIVE_CACHE_ROOT, slug)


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


t0 = time.time()
if os.path.isfile(os.path.join(local_repo, "config.json")):
    print("[SKIP existing] %s at %s" % (MODEL_ID, local_repo), flush=True)
elif DRIVE_READY and os.path.isfile(os.path.join(drive_repo, "config.json")):
    print("[DRIVE CACHE HIT] Staging %s -> %s ..." % (MODEL_ID, local_repo), flush=True)
    n_copied = _sync_tree(drive_repo, local_repo)
    print("[STAGED] %s (%d files in %.1fs)" % (MODEL_ID, n_copied, time.time() - t0), flush=True)
else:
    print("[DOWNLOADING] " + MODEL_ID + " ...", flush=True)
    local_path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=local_repo,
        token=(HF_TOKEN if HF_TOKEN else False),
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
print("DOWNLOAD_VLLM_DONE", flush=True)
"""


def _vllm_start_script(
    *,
    hf_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    served_model_name: str = "",
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    dtype: str = "auto",
    tensor_parallel_size: int = 1,
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hf_token: str = "",
) -> str:
    model_repr = repr(hf_model_id or "Qwen/Qwen2.5-7B-Instruct")
    served_repr = repr((served_model_name or "").strip() or (hf_model_id or "Qwen/Qwen2.5-7B-Instruct"))
    auth_token_repr = repr(auth_token or "")
    hf_token_repr = repr(hf_token or "")
    dtype_repr = repr(dtype or "auto")
    max_len = max(512, int(max_model_len or 8192))
    gpu_util = max(0.3, min(0.98, float(gpu_memory_utilization or 0.90)))
    tp_size = max(1, int(tensor_parallel_size or 1))
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=8000,
        cf_log="/content/cloudflared_vllm.log",
        url_file="/content/vllm_public_url.txt",
        health_path="/v1/models",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="START_VLLM_DONE",
    )
    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.request

MODEL_ID = {model_repr}
SERVED_MODEL_NAME = {served_repr}
WORKER_TOKEN = {auth_token_repr}
HF_TOKEN = {hf_token_repr}
MAX_MODEL_LEN = {max_len}
GPU_MEM_UTIL = {gpu_util}
DTYPE = {dtype_repr}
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
elif os.path.exists(TOKEN_FILE):
    try:
        os.unlink(TOKEN_FILE)
    except OSError:
        pass

slug = MODEL_ID.replace("/", "__")
local_repo = os.path.join("/content/vllm_models", slug)
model_arg = local_repo if os.path.isfile(os.path.join(local_repo, "config.json")) else MODEL_ID

subprocess.run("pkill -f '[v]llm.entrypoints.openai.api_server' || true", shell=True)
subprocess.run("pkill -f '[c]loudflared tunnel' || true", shell=True)
time.sleep(2)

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
    DTYPE,
    "--max-model-len",
    str(MAX_MODEL_LEN),
    "--gpu-memory-utilization",
    str(GPU_MEM_UTIL),
    "--tensor-parallel-size",
    str(TP_SIZE),
]
if WORKER_TOKEN:
    cmd.extend(["--api-key", WORKER_TOKEN])

srv_env = os.environ.copy()
if HF_TOKEN:
    srv_env["HF_TOKEN"] = HF_TOKEN
    srv_env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

print("Starting vLLM OpenAI server: " + " ".join(cmd), flush=True)
with open(VLLM_LOG, "w", encoding="utf-8") as log_f:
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
for _ in range(150):
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8000/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=4) as resp:
            if resp.status == 200:
                print("Local /v1/models:", resp.read().decode("utf-8")[:1000], flush=True)
                ok_local = True
                break
    except Exception:
        time.sleep(2)

if not ok_local:
    if os.path.exists(VLLM_LOG):
        print(open(VLLM_LOG, errors="replace").read()[-3000:], flush=True)
    raise RuntimeError("vLLM OpenAI server failed to start")

{tunnel_block}
"""


def _vllm_refresh_tunnel_script(
    *,
    hf_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    served_model_name: str = "",
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    dtype: str = "auto",
    tensor_parallel_size: int = 1,
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
    hf_token: str = "",
) -> str:
    """Non-destructive tunnel refresh for vLLM: NEVER kills a healthy vLLM engine."""
    model_repr = repr(hf_model_id or "Qwen/Qwen2.5-7B-Instruct")
    served_repr = repr((served_model_name or "").strip() or (hf_model_id or "Qwen/Qwen2.5-7B-Instruct"))
    auth_token_repr = repr(auth_token or "")
    hf_token_repr = repr(hf_token or "")
    dtype_repr = repr(dtype or "auto")
    max_len = max(512, int(max_model_len or 8192))
    gpu_util = max(0.3, min(0.98, float(gpu_memory_utilization or 0.90)))
    tp_size = max(1, int(tensor_parallel_size or 1))
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=8000,
        cf_log="/content/cloudflared_vllm.log",
        url_file="/content/vllm_public_url.txt",
        health_path="/v1/models",
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="REFRESH_TUNNEL_DONE",
    )
    return f"""import json
import os
import re
import subprocess
import sys
import time
import urllib.request

MODEL_ID = {model_repr}
SERVED_MODEL_NAME = {served_repr}
WORKER_TOKEN = {auth_token_repr}
HF_TOKEN = {hf_token_repr}
MAX_MODEL_LEN = {max_len}
GPU_MEM_UTIL = {gpu_util}
DTYPE = {dtype_repr}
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
    try:
        WORKER_TOKEN = open(TOKEN_FILE, "r", encoding="utf-8").read().strip()
    except OSError:
        pass


def _is_vllm_healthy():
    try:
        headers = {{"Authorization": "Bearer " + WORKER_TOKEN}} if WORKER_TOKEN else {{}}
        req = urllib.request.Request("http://127.0.0.1:8000/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=4) as resp:
            return resp.status == 200
    except Exception:
        return False


if _is_vllm_healthy():
    print("vLLM OpenAI server is already healthy on 127.0.0.1:8000; keeping VRAM KV cache warm.", flush=True)
else:
    print("vLLM OpenAI server is not listening on 127.0.0.1:8000; starting server ...", flush=True)
    slug = MODEL_ID.replace("/", "__")
    local_repo = os.path.join("/content/vllm_models", slug)
    model_arg = local_repo if os.path.isfile(os.path.join(local_repo, "config.json")) else MODEL_ID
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
        DTYPE,
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEM_UTIL),
        "--tensor-parallel-size",
        str(TP_SIZE),
    ]
    if WORKER_TOKEN:
        cmd.extend(["--api-key", WORKER_TOKEN])
    srv_env = os.environ.copy()
    if HF_TOKEN:
        srv_env["HF_TOKEN"] = HF_TOKEN
        srv_env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    with open(VLLM_LOG, "a", encoding="utf-8") as log_f:
        subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=srv_env,
            start_new_session=True,
        )
    ready = False
    for _ in range(150):
        if _is_vllm_healthy():
            ready = True
            break
        time.sleep(2)
    if not ready:
        if os.path.exists(VLLM_LOG):
            print(open(VLLM_LOG, errors="replace").read()[-3000:], flush=True)
        raise RuntimeError("vLLM OpenAI server failed to become ready during tunnel refresh")

{tunnel_block}
"""


def _generic_custom_refresh_tunnel_script(
    *,
    port: int,
    health_path: str = "/health",
    cloudflared_token: str = "",
    custom_domain: str = "",
    auth_token: str = "",
) -> str:
    """Non-destructive tunnel refresh for custom recipes on arbitrary port."""
    tunnel_block = _build_cloudflared_tunnel_snippet(
        port=int(port or 8188),
        cf_log="/content/cloudflared_custom.log",
        url_file="/content/custom_public_url.txt",
        health_path=health_path,
        cloudflared_token=cloudflared_token,
        custom_domain=custom_domain,
        auth_token=auth_token,
        done_marker="REFRESH_TUNNEL_DONE",
    )
    return f"""import os
import re
import subprocess
import time
import urllib.request

print("Refreshing Cloudflare tunnel non-destructively on port {int(port or 8188)} ...", flush=True)
{tunnel_block}
"""


def _normalize_hf_endpoint(raw: Any) -> str:
    ep = str(raw or "").strip().rstrip("/")
    if not ep:
        return ""
    if not ep.startswith(("http://", "https://")):
        ep = "https://" + ep
    return ep


def _inject_hf_endpoint_prefix(script: str, hf_endpoint: str) -> str:
    """Safely inject `os.environ['HF_ENDPOINT']` at the top of non-Hub recipe scripts (pure ASCII)."""
    ep = _normalize_hf_endpoint(hf_endpoint)
    if not ep or not script or 'os.environ["HF_ENDPOINT"]' in script or "os.environ['HF_ENDPOINT']" in script:
        return script
    inject_lines = [
        "import os as _c2a_os",
        f"_c2a_os.environ['HF_ENDPOINT'] = {ascii(ep)}",
    ]
    lines = script.splitlines(keepends=True)
    insert_idx = 0
    # Preserve leading shebang, encoding comments, docstrings, or `from __future__` imports
    while insert_idx < len(lines):
        stripped = lines[insert_idx].strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("from __future__ "):
            insert_idx += 1
            continue
        break
    prefix = "\n".join(inject_lines) + "\n"
    return "".join(lines[:insert_idx]) + prefix + "".join(lines[insert_idx:])


def get_recipe_scripts(
    recipe_id: str,
    *,
    gpu_tier: str = "G4",
    extra_config: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, str, str]]:
    """Return ordered `(stage, filename, script_source)` steps for deploying a recipe."""
    cfg = extra_config or {}
    hf_ep = _normalize_hf_endpoint(cfg.get("hf_endpoint"))
    steps = _build_recipe_scripts(recipe_id, gpu_tier=gpu_tier, extra_config=cfg)
    if not hf_ep:
        return steps
    out: List[Tuple[str, str, str]] = []
    for stage, fname, src in steps:
        if stage in ("downloading", "starting"):
            src = _inject_hf_endpoint_prefix(src, hf_ep)
        out.append((stage, fname, src))
    return out


def _build_recipe_scripts(
    recipe_id: str,
    *,
    gpu_tier: str = "G4",
    extra_config: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, str, str]]:
    """Internal builder for recipe deployment scripts."""
    cfg = extra_config or {}
    opts = _extract_recipe_runtime_opts(cfg)
    tier = (gpu_tier or "G4").upper()

    if recipe_id == "minimax-h3":
        include_bf16 = bool(cfg.get("include_bf16", tier in ("G4", "A100", "H100")))
        include_int8 = bool(cfg.get("include_int8", True))
        return [
            ("installing", "setup_minimax_h3.py", _comfyui_setup_script(include_minimax_templates=True)),
            (
                "downloading",
                "download_minimax_h3.py",
                _minimax_h3_download_script(
                    include_bf16=include_bf16,
                    include_int8=include_int8,
                    use_drive_cache=opts["use_drive_cache"],
                    hf_token=opts["hf_token"],
                ),
            ),
            (
                "starting",
                "start_minimax_h3.py",
                _comfyui_start_script(
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                ),
            ),
        ]

    if recipe_id == "qwen-image-2.1":
        download_base = bool(cfg.get("download_base_model", False))
        return [
            ("installing", "setup_qwen_image.py", _qwen_image_setup_script()),
            (
                "downloading",
                "download_qwen_image.py",
                _qwen_image_download_script(
                    download_base_model=download_base,
                    use_drive_cache=opts["use_drive_cache"],
                    hf_token=opts["hf_token"],
                ),
            ),
            (
                "starting",
                "start_qwen_image.py",
                _qwen_image_start_script(
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                    hf_token=opts["hf_token"],
                ),
            ),
        ]

    if recipe_id == "comfyui-base":
        return [
            ("installing", "setup_comfyui_base.py", _comfyui_setup_script(include_minimax_templates=False)),
            (
                "starting",
                "start_comfyui_base.py",
                _comfyui_start_script(
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                ),
            ),
        ]

    if recipe_id == "flux-2":
        hf_repo_dev = str(cfg.get("hf_repo_dev") or "black-forest-labs/FLUX.2-dev").strip()
        hf_repo_schnell = str(cfg.get("hf_repo_schnell") or "black-forest-labs/FLUX.2-schnell").strip()
        download_schnell = bool(cfg.get("download_schnell", False))
        return [
            ("installing", "setup_flux2.py", _flux2_setup_script()),
            (
                "downloading",
                "download_flux2.py",
                _flux2_download_script(
                    hf_repo_dev=hf_repo_dev,
                    hf_repo_schnell=hf_repo_schnell,
                    download_schnell=download_schnell,
                    use_drive_cache=opts["use_drive_cache"],
                    hf_token=opts["hf_token"],
                ),
            ),
            (
                "starting",
                "start_flux2.py",
                _flux2_start_script(
                    hf_repo_dev=hf_repo_dev,
                    hf_repo_schnell=hf_repo_schnell,
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                    hf_token=opts["hf_token"],
                ),
            ),
        ]

    if recipe_id == "vllm-openai":
        hf_model_id = str(cfg.get("hf_model_id") or "Qwen/Qwen2.5-7B-Instruct").strip()
        served_model_name = str(cfg.get("served_model_name") or "").strip()
        max_model_len = int(cfg.get("max_model_len") or 8192)
        gpu_util = float(cfg.get("gpu_memory_utilization") or 0.90)
        dtype = str(cfg.get("dtype") or "auto").strip()
        tp_size = int(cfg.get("tensor_parallel_size") or 1)
        return [
            ("installing", "setup_vllm_openai.py", _vllm_setup_script()),
            (
                "downloading",
                "download_vllm_openai.py",
                _vllm_download_script(
                    hf_model_id=hf_model_id,
                    use_drive_cache=opts["use_drive_cache"],
                    hf_token=opts["hf_token"],
                ),
            ),
            (
                "starting",
                "start_vllm_openai.py",
                _vllm_start_script(
                    hf_model_id=hf_model_id,
                    served_model_name=served_model_name,
                    max_model_len=max_model_len,
                    gpu_memory_utilization=gpu_util,
                    dtype=dtype,
                    tensor_parallel_size=tp_size,
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                    hf_token=opts["hf_token"],
                ),
            ),
        ]

    # Internal Model Hub ephemeral runtimes (never exposed in RECIPES / custom_recipes)
    try:
        from colab2api import hub_runtimes

        if hub_runtimes.is_hub_runtime(recipe_id):
            return hub_runtimes.get_hub_runtime_scripts(
                recipe_id,
                gpu_tier=tier,
                extra_config=cfg,
            )
    except Exception:
        pass

    # Check custom recipes in SQLite Recipe Studio
    try:
        from colab2api import recipe_studio

        custom = recipe_studio.get_custom_recipe_record(recipe_id)
    except Exception:
        custom = None

    if custom is not None:
        merged_cfg = {**dict(custom.default_config or {}), **cfg}
        c_opts = _extract_recipe_runtime_opts(merged_cfg)
        slug = re.sub(r"[^a-z0-9_]+", "_", custom.id.lower()).strip("_") or "custom"
        steps: List[Tuple[str, str, str]] = []

        if custom.setup_script and custom.setup_script.strip():
            steps.append(("installing", f"setup_{slug}.py", custom.setup_script))
        elif custom.backend_type == "openai_http":
            steps.append(("installing", f"setup_{slug}.py", _vllm_setup_script()))
        elif custom.backend_type == "qwen_http":
            steps.append(("installing", f"setup_{slug}.py", _qwen_image_setup_script()))
        else:
            steps.append(("installing", f"setup_{slug}.py", _comfyui_setup_script(include_minimax_templates=False)))

        if custom.download_script and custom.download_script.strip():
            steps.append(("downloading", f"download_{slug}.py", custom.download_script))

        if custom.start_script and custom.start_script.strip():
            steps.append(("starting", f"start_{slug}.py", custom.start_script))
        elif custom.backend_type == "openai_http":
            steps.append(
                (
                    "starting",
                    f"start_{slug}.py",
                    _vllm_start_script(
                        hf_model_id=str(merged_cfg.get("hf_model_id") or (custom.models[0] if custom.models else "Qwen/Qwen2.5-7B-Instruct")),
                        served_model_name=str(merged_cfg.get("served_model_name") or ""),
                        max_model_len=int(merged_cfg.get("max_model_len") or 8192),
                        gpu_memory_utilization=float(merged_cfg.get("gpu_memory_utilization") or 0.90),
                        cloudflared_token=c_opts["cloudflared_token"],
                        custom_domain=c_opts["custom_domain"],
                        auth_token=c_opts["auth_token"],
                        hf_token=c_opts["hf_token"],
                    ),
                )
            )
        elif custom.backend_type == "qwen_http":
            steps.append(
                (
                    "starting",
                    f"start_{slug}.py",
                    _qwen_image_start_script(
                        cloudflared_token=c_opts["cloudflared_token"],
                        custom_domain=c_opts["custom_domain"],
                        auth_token=c_opts["auth_token"],
                        hf_token=c_opts["hf_token"],
                    ),
                )
            )
        else:
            steps.append(
                (
                    "starting",
                    f"start_{slug}.py",
                    _comfyui_start_script(
                        cloudflared_token=c_opts["cloudflared_token"],
                        custom_domain=c_opts["custom_domain"],
                        auth_token=c_opts["auth_token"],
                    ),
                )
            )
        return steps

    raise ValueError(f"Unknown recipe_id: {recipe_id!r}")


def get_refresh_tunnel_script(
    recipe_id: str,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Return non-destructive `(filename, script_source)` that restarts ONLY cloudflared.

    Never kills an already-healthy ComfyUI, Qwen-Image-2.1, FLUX.2, or vLLM worker process
    (preserving loaded GPU weights in VRAM). Only boots the worker if 127.0.0.1:<port>
    is not currently responding.
    """
    cfg = extra_config or {}
    opts = _extract_recipe_runtime_opts(cfg)
    if recipe_id == "qwen-image-2.1":
        return (
            "refresh_qwen_tunnel.py",
            _qwen_image_refresh_tunnel_script(
                cloudflared_token=opts["cloudflared_token"],
                custom_domain=opts["custom_domain"],
                auth_token=opts["auth_token"],
                hf_token=opts["hf_token"],
            ),
        )
    if recipe_id == "flux-2":
        return (
            "refresh_flux2_tunnel.py",
            _flux2_refresh_tunnel_script(
                hf_repo_dev=str(cfg.get("hf_repo_dev") or "black-forest-labs/FLUX.2-dev").strip(),
                hf_repo_schnell=str(cfg.get("hf_repo_schnell") or "black-forest-labs/FLUX.2-schnell").strip(),
                cloudflared_token=opts["cloudflared_token"],
                custom_domain=opts["custom_domain"],
                auth_token=opts["auth_token"],
                hf_token=opts["hf_token"],
            ),
        )
    if recipe_id == "vllm-openai":
        return (
            "refresh_vllm_tunnel.py",
            _vllm_refresh_tunnel_script(
                hf_model_id=str(cfg.get("hf_model_id") or "Qwen/Qwen2.5-7B-Instruct").strip(),
                served_model_name=str(cfg.get("served_model_name") or "").strip(),
                max_model_len=int(cfg.get("max_model_len") or 8192),
                gpu_memory_utilization=float(cfg.get("gpu_memory_utilization") or 0.90),
                dtype=str(cfg.get("dtype") or "auto").strip(),
                tensor_parallel_size=int(cfg.get("tensor_parallel_size") or 1),
                cloudflared_token=opts["cloudflared_token"],
                custom_domain=opts["custom_domain"],
                auth_token=opts["auth_token"],
                hf_token=opts["hf_token"],
            ),
        )

    # Internal Model Hub ephemeral runtimes
    try:
        from colab2api import hub_runtimes

        if hub_runtimes.is_hub_runtime(recipe_id):
            return hub_runtimes.get_hub_refresh_tunnel_script(recipe_id, extra_config=cfg)
    except Exception:
        pass

    # Check custom recipes for custom port / backend
    try:
        from colab2api import recipe_studio

        custom = recipe_studio.get_custom_recipe_record(recipe_id)
    except Exception:
        custom = None

    if custom is not None:
        if custom.backend_type == "openai_http":
            return (
                "refresh_vllm_tunnel.py",
                _vllm_refresh_tunnel_script(
                    hf_model_id=str(cfg.get("hf_model_id") or (custom.default_config or {}).get("hf_model_id") or "Qwen/Qwen2.5-7B-Instruct"),
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                    hf_token=opts["hf_token"],
                ),
            )
        if custom.backend_type == "comfyui" and int(custom.default_port or 8188) == 8188:
            return (
                "refresh_comfyui_tunnel.py",
                _comfyui_refresh_tunnel_script(
                    cloudflared_token=opts["cloudflared_token"],
                    custom_domain=opts["custom_domain"],
                    auth_token=opts["auth_token"],
                ),
            )
        return (
            "refresh_custom_tunnel.py",
            _generic_custom_refresh_tunnel_script(
                port=int(custom.default_port or 8188),
                health_path="/system_stats" if custom.backend_type == "comfyui" else "/health",
                cloudflared_token=opts["cloudflared_token"],
                custom_domain=opts["custom_domain"],
                auth_token=opts["auth_token"],
            ),
        )

    return (
        "refresh_comfyui_tunnel.py",
        _comfyui_refresh_tunnel_script(
            cloudflared_token=opts["cloudflared_token"],
            custom_domain=opts["custom_domain"],
            auth_token=opts["auth_token"],
        ),
    )


def get_hot_restart_script(
    recipe_id: str,
    *,
    gpu_tier: str = "L4",
    extra_config: Optional[Dict[str, Any]] = None,
    auth_token: Optional[str] = None,
) -> Tuple[str, str]:
    """Return `(filename, script_source)` to hot-restart ONLY the remote worker + tunnel on the same Colab VM."""
    cfg = dict(extra_config or {})
    if auth_token and not cfg.get("auth_token"):
        cfg["auth_token"] = auth_token
    tier = (gpu_tier or "L4").strip().upper()
    try:
        from colab2api import hub_runtimes

        if hub_runtimes.is_hub_runtime(recipe_id):
            return hub_runtimes.get_hub_hot_restart_script(
                recipe_id,
                gpu_tier=tier,
                extra_config=cfg,
                auth_token=auth_token or cfg.get("auth_token"),
            )
    except Exception:
        pass

    steps = get_recipe_scripts(recipe_id, gpu_tier=tier, extra_config=cfg)
    for stage, fname, src in reversed(steps):
        if stage == "starting":
            return f"hot_restart_{fname}", src
    return get_refresh_tunnel_script(recipe_id, extra_config=cfg)
