"""Unified 4-site open-source Model Hub client (Hugging Face, ModelScope, Civitai, Ollama)."""

from __future__ import annotations

import asyncio
import os
import random
import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from colab2api import __version__
from colab2api.vram_estimator import (
    detect_precision_from_name,
    estimate_model_vram,
    parse_param_billions,
)


HUB_SOURCES: Tuple[str, ...] = ("huggingface", "modelscope", "civitai", "ollama")
HUB_USER_AGENT = f"Colab2API-ModelHub/{__version__}"

RUNTIME_ROUTING: Dict[str, Tuple[str, str, int]] = {
    "hub-llm-vllm": ("text", "openai_http", 8000),
    "hub-llm-ollama": ("text", "openai_http", 8193),
    "hub-image-diffusers": ("image", "qwen_http", 8191),
    "hub-video-diffusers": ("video", "video_http", 8192),
}

_VIDEO_PIPELINE_TAGS = frozenset({"text-to-video", "image-to-video", "video-to-video"})
_IMAGE_PIPELINE_TAGS = frozenset(
    {
        "text-to-image",
        "image-to-image",
        "inpainting",
        "unconditional-image-generation",
    }
)
_VIDEO_KEYWORDS = (
    "text-to-video",
    "image-to-video",
    "wan2.1",
    "wan2.2",
    "wan-2.1",
    "wan-2.2",
    "wan_2.1",
    "wanpipeline",
    "cogvideo",
    "ltx-video",
    "ltxvideo",
    "ltxpipeline",
    "hunyuanvideo",
    "hunyuan-video",
    "mochi-1",
    "mochipipeline",
    "skyreels",
    "animatediff",
    "stable-video",
    "allegro",
    "pyramid-flow",
    "minimax-h3",
    "i2v",
    "t2v",
)
_IMAGE_KEYWORDS = (
    "text-to-image",
    "image-to-image",
    "flux.1",
    "flux.2",
    "flux-1",
    "flux-2",
    "flux1",
    "flux2",
    "sdxl",
    "stable-diffusion",
    "sd3",
    "qwen-image",
    "qwen_image",
    "kolors",
    "pixart",
    "sana",
    "z-image",
    "auraflow",
    "aura-flow",
    "kandinsky",
    "playground-v2",
    "pony-diffusion",
    "illustrious",
    "juggernaut",
    "dreamshaper",
    "realvis",
    "realistic-vision",
    "controlnet",
    "diffusers",
)

# Priority order when picking a single default GGUF quantization from a multi-quant repo.
_GGUF_QUANT_PREFERENCE: Tuple[str, ...] = (
    "q4_k_m",
    "q4_k_s",
    "q4_0",
    "q5_k_m",
    "q5_k_s",
    "q6_k",
    "q8_0",
    "iq4_xs",
    "q3_k_m",
)

# ---------------------------------------------------------------------------
# Curated Popular Catalogs (used natively for Ollama + resilient fallback)
# ---------------------------------------------------------------------------

OLLAMA_CURATED_CATALOG: List[Dict[str, Any]] = [
    {
        "repo_id": "qwen3:4b",
        "name": "Qwen3 4B",
        "author": "Alibaba Qwen",
        "description": "通义千问 Qwen3 4B 轻量推理模型（Q4_K_M 约 2.5GB，T4 极速低成本）",
        "param_billions": 4.0,
        "weight_bytes": int(2.5 * 1024**3),
        "downloads": 3100000,
        "likes": 7400,
        "tags": ["ollama", "gguf", "qwen3", "reasoning", "lightweight"],
    },
    {
        "repo_id": "qwen3:8b",
        "name": "Qwen3 8B",
        "author": "Alibaba Qwen",
        "description": "新一代通义千问 8B 推理与对话模型（支持思考模式，Q4_K_M 约 5.2GB，T4/L4 畅跑）",
        "param_billions": 8.2,
        "weight_bytes": int(5.2 * 1024**3),
        "downloads": 4200000,
        "likes": 9500,
        "tags": ["ollama", "gguf", "qwen3", "reasoning", "chat"],
    },
    {
        "repo_id": "qwen3:14b",
        "name": "Qwen3 14B",
        "author": "Alibaba Qwen",
        "description": "通义千问 Qwen3 14B 均衡主力模型（Q4_K_M 约 9.3GB，L4 24GB 理想选择）",
        "param_billions": 14.8,
        "weight_bytes": int(9.3 * 1024**3),
        "downloads": 2800000,
        "likes": 7100,
        "tags": ["ollama", "gguf", "qwen3", "reasoning", "chat"],
    },
    {
        "repo_id": "qwen3:32b",
        "name": "Qwen3 32B",
        "author": "Alibaba Qwen",
        "description": "通义千问 Qwen3 32B 旗舰单卡模型（Q4_K_M 约 20GB，A100/G4 极速推理）",
        "param_billions": 32.8,
        "weight_bytes": int(20.2 * 1024**3),
        "downloads": 2100000,
        "likes": 6400,
        "tags": ["ollama", "gguf", "qwen3", "reasoning", "chat"],
    },
    {
        "repo_id": "qwen2.5:3b",
        "name": "Qwen2.5 3B",
        "author": "Alibaba Qwen",
        "description": "超轻量 Qwen2.5 3B 多语言对话模型（Q4_K_M 约 1.9GB，T4 秒级响应）",
        "param_billions": 3.1,
        "weight_bytes": int(1.9 * 1024**3),
        "downloads": 9400000,
        "likes": 9800,
        "tags": ["ollama", "gguf", "qwen2.5", "chat", "lightweight"],
    },
    {
        "repo_id": "qwen2.5:7b",
        "name": "Qwen2.5 7B",
        "author": "Alibaba Qwen",
        "description": "经典高性价比 7B 多语言对话与结构化输出模型（Q4_K_M 约 4.7GB）",
        "param_billions": 7.6,
        "weight_bytes": int(4.7 * 1024**3),
        "downloads": 11500000,
        "likes": 12000,
        "tags": ["ollama", "gguf", "qwen2.5", "chat"],
    },
    {
        "repo_id": "qwen2.5-coder:7b",
        "name": "Qwen2.5-Coder 7B",
        "author": "Alibaba Qwen",
        "description": "专注代码生成、补全与调试的 7B 编程模型（Q4_K_M 约 4.7GB）",
        "param_billions": 7.6,
        "weight_bytes": int(4.7 * 1024**3),
        "downloads": 6400000,
        "likes": 8800,
        "tags": ["ollama", "gguf", "code", "qwen2.5"],
    },
    {
        "repo_id": "qwen2.5-coder:32b",
        "name": "Qwen2.5-Coder 32B",
        "author": "Alibaba Qwen",
        "description": "32B 旗舰开源代码模型，媲美闭源编程助手（Q4_K_M 约 19.8GB）",
        "param_billions": 32.8,
        "weight_bytes": int(19.8 * 1024**3),
        "downloads": 3900000,
        "likes": 7800,
        "tags": ["ollama", "gguf", "code", "qwen2.5"],
    },
    {
        "repo_id": "deepseek-r1:7b",
        "name": "DeepSeek-R1 7B",
        "author": "DeepSeek",
        "description": "DeepSeek-R1 蒸馏 7B 深度推理模型（Q4_K_M 约 4.7GB，T4/L4 轻松运行）",
        "param_billions": 7.6,
        "weight_bytes": int(4.7 * 1024**3),
        "downloads": 18200000,
        "likes": 19000,
        "tags": ["ollama", "gguf", "deepseek", "reasoning"],
    },
    {
        "repo_id": "deepseek-r1:14b",
        "name": "DeepSeek-R1 14B",
        "author": "DeepSeek",
        "description": "DeepSeek-R1 Qwen-14B 蒸馏强推理模型（Q4_K_M 约 9.0GB）",
        "param_billions": 14.8,
        "weight_bytes": int(9.0 * 1024**3),
        "downloads": 9800000,
        "likes": 14500,
        "tags": ["ollama", "gguf", "deepseek", "reasoning"],
    },
    {
        "repo_id": "deepseek-r1:32b",
        "name": "DeepSeek-R1 32B",
        "author": "DeepSeek",
        "description": "DeepSeek-R1 Qwen-32B 高精度长思维链模型（Q4_K_M 约 19.9GB）",
        "param_billions": 32.8,
        "weight_bytes": int(19.9 * 1024**3),
        "downloads": 7600000,
        "likes": 13200,
        "tags": ["ollama", "gguf", "deepseek", "reasoning"],
    },
    {
        "repo_id": "deepseek-r1:70b",
        "name": "DeepSeek-R1 70B",
        "author": "DeepSeek",
        "description": "DeepSeek-R1 Llama-70B 旗舰推理蒸馏版（Q4_K_M 约 42.5GB，推荐 A100/G4）",
        "param_billions": 70.6,
        "weight_bytes": int(42.5 * 1024**3),
        "downloads": 4100000,
        "likes": 9900,
        "tags": ["ollama", "gguf", "deepseek", "reasoning"],
    },
    {
        "repo_id": "llama3.3:70b",
        "name": "Llama 3.3 70B",
        "author": "Meta",
        "description": "Meta Llama 3.3 70B 多语言指令旗舰（Q4_K_M 约 42.5GB，推荐 A100/G4）",
        "param_billions": 70.6,
        "weight_bytes": int(42.5 * 1024**3),
        "downloads": 8900000,
        "likes": 15000,
        "tags": ["ollama", "gguf", "llama3", "chat"],
    },
    {
        "repo_id": "llama3.1:8b",
        "name": "Llama 3.1 8B",
        "author": "Meta",
        "description": "Meta Llama 3.1 8B 128K 长上下文经典模型（Q4_K_M 约 4.9GB）",
        "param_billions": 8.0,
        "weight_bytes": int(4.9 * 1024**3),
        "downloads": 24000000,
        "likes": 21000,
        "tags": ["ollama", "gguf", "llama3", "chat"],
    },
    {
        "repo_id": "llama3.2:3b",
        "name": "Llama 3.2 3B",
        "author": "Meta",
        "description": "超轻量 3B 对话与工具调用模型（Q4_K_M 约 2.0GB，T4 极速低成本）",
        "param_billions": 3.2,
        "weight_bytes": int(2.0 * 1024**3),
        "downloads": 16500000,
        "likes": 13500,
        "tags": ["ollama", "gguf", "llama3", "lightweight"],
    },
    {
        "repo_id": "gemma3:12b",
        "name": "Gemma 3 12B",
        "author": "Google",
        "description": "Google Gemma 3 12B 开源多模态/对话模型（Q4_K_M 约 8.1GB）",
        "param_billions": 12.2,
        "weight_bytes": int(8.1 * 1024**3),
        "downloads": 5400000,
        "likes": 9100,
        "tags": ["ollama", "gguf", "gemma3", "chat"],
    },
    {
        "repo_id": "gemma3:27b",
        "name": "Gemma 3 27B",
        "author": "Google",
        "description": "Google Gemma 3 27B 高质量单卡旗舰（Q4_K_M 约 17.4GB，L4/A100 适用）",
        "param_billions": 27.4,
        "weight_bytes": int(17.4 * 1024**3),
        "downloads": 3600000,
        "likes": 7800,
        "tags": ["ollama", "gguf", "gemma3", "chat"],
    },
    {
        "repo_id": "mistral:7b",
        "name": "Mistral 7B",
        "author": "Mistral AI",
        "description": "Mistral 7B Instruct 高效英文与代码模型（Q4_K_M 约 4.1GB）",
        "param_billions": 7.2,
        "weight_bytes": int(4.1 * 1024**3),
        "downloads": 15200000,
        "likes": 11400,
        "tags": ["ollama", "gguf", "mistral", "chat"],
    },
    {
        "repo_id": "phi4:14b",
        "name": "Phi-4 14B",
        "author": "Microsoft",
        "description": "Microsoft Phi-4 14B 高密度数理与代码推理模型（Q4_K_M 约 9.1GB）",
        "param_billions": 14.7,
        "weight_bytes": int(9.1 * 1024**3),
        "downloads": 4700000,
        "likes": 8200,
        "tags": ["ollama", "gguf", "phi4", "reasoning"],
    },
    {
        "repo_id": "nomic-embed-text:latest",
        "name": "Nomic Embed Text",
        "author": "Nomic AI",
        "description": "高性价比长上下文文本向量 Embedding 模型（约 274MB）",
        "param_billions": 0.14,
        "weight_bytes": int(0.28 * 1024**3),
        "downloads": 14100000,
        "likes": 8900,
        "tags": ["ollama", "gguf", "embedding"],
    },
    {
        "repo_id": "qwen3:0.6b",
        "name": "Qwen3 0.6B",
        "author": "Alibaba Qwen",
        "description": "超微型 Qwen3 0.6B 端侧极速思考模型（约 520MB，任意 GPU 秒级冷启）",
        "param_billions": 0.6,
        "weight_bytes": int(0.52 * 1024**3),
        "downloads": 1850000,
        "likes": 5100,
        "tags": ["ollama", "gguf", "qwen3", "lightweight"],
    },
    {
        "repo_id": "qwen3:1.7b",
        "name": "Qwen3 1.7B",
        "author": "Alibaba Qwen",
        "description": "轻量 Qwen3 1.7B 推理模型（约 1.4GB，T4 极速低延迟）",
        "param_billions": 1.7,
        "weight_bytes": int(1.4 * 1024**3),
        "downloads": 2150000,
        "likes": 5600,
        "tags": ["ollama", "gguf", "qwen3", "lightweight"],
    },
    {
        "repo_id": "qwen3:30b-a3b",
        "name": "Qwen3 30B-A3B MoE",
        "author": "Alibaba Qwen",
        "description": "Qwen3 30B 稀疏混合专家模型（仅激活 3B 参数，Q4 约 18.6GB，L4/A100 高速推理）",
        "param_billions": 30.5,
        "weight_bytes": int(18.6 * 1024**3),
        "downloads": 2650000,
        "likes": 8400,
        "tags": ["ollama", "gguf", "qwen3", "moe", "reasoning"],
    },
    {
        "repo_id": "qwen2.5:1.5b",
        "name": "Qwen2.5 1.5B",
        "author": "Alibaba Qwen",
        "description": "轻量 Qwen2.5 1.5B 多语言助手（约 986MB，极低显存消耗）",
        "param_billions": 1.5,
        "weight_bytes": int(0.99 * 1024**3),
        "downloads": 5100000,
        "likes": 6200,
        "tags": ["ollama", "gguf", "qwen2.5", "lightweight"],
    },
    {
        "repo_id": "qwen2.5:14b",
        "name": "Qwen2.5 14B",
        "author": "Alibaba Qwen",
        "description": "Qwen2.5 14B 中型全能对话与结构化指令模型（Q4_K_M 约 9.0GB，L4 畅跑）",
        "param_billions": 14.8,
        "weight_bytes": int(9.0 * 1024**3),
        "downloads": 6200000,
        "likes": 8700,
        "tags": ["ollama", "gguf", "qwen2.5", "chat"],
    },
    {
        "repo_id": "qwen2.5:32b",
        "name": "Qwen2.5 32B",
        "author": "Alibaba Qwen",
        "description": "Qwen2.5 32B 高精度长文本中文旗舰（Q4_K_M 约 19.8GB）",
        "param_billions": 32.8,
        "weight_bytes": int(19.8 * 1024**3),
        "downloads": 4300000,
        "likes": 7900,
        "tags": ["ollama", "gguf", "qwen2.5", "chat"],
    },
    {
        "repo_id": "qwen2.5-coder:14b",
        "name": "Qwen2.5-Coder 14B",
        "author": "Alibaba Qwen",
        "description": "高性价比 14B 代码生成与重构模型（Q4_K_M 约 9.0GB，L4 推荐）",
        "param_billions": 14.8,
        "weight_bytes": int(9.0 * 1024**3),
        "downloads": 4100000,
        "likes": 7300,
        "tags": ["ollama", "gguf", "code", "qwen2.5"],
    },
    {
        "repo_id": "deepseek-r1:1.5b",
        "name": "DeepSeek-R1 1.5B",
        "author": "DeepSeek",
        "description": "DeepSeek-R1 1.5B 轻量思维链推理模型（约 1.1GB，T4 秒级响应）",
        "param_billions": 1.5,
        "weight_bytes": int(1.1 * 1024**3),
        "downloads": 11200000,
        "likes": 12600,
        "tags": ["ollama", "gguf", "deepseek", "reasoning", "lightweight"],
    },
    {
        "repo_id": "deepseek-r1:8b",
        "name": "DeepSeek-R1 8B",
        "author": "DeepSeek",
        "description": "DeepSeek-R1 Llama-8B 蒸馏推理模型（Q4_K_M 约 4.9GB，T4/L4 畅跑）",
        "param_billions": 8.0,
        "weight_bytes": int(4.9 * 1024**3),
        "downloads": 14800000,
        "likes": 15900,
        "tags": ["ollama", "gguf", "deepseek", "reasoning"],
    },
    {
        "repo_id": "gemma3:1b",
        "name": "Gemma 3 1B",
        "author": "Google",
        "description": "Google Gemma 3 1B 超轻量端侧对话模型（约 815MB）",
        "param_billions": 1.0,
        "weight_bytes": int(0.82 * 1024**3),
        "downloads": 3800000,
        "likes": 6900,
        "tags": ["ollama", "gguf", "gemma3", "lightweight"],
    },
    {
        "repo_id": "gemma3:4b",
        "name": "Gemma 3 4B",
        "author": "Google",
        "description": "Google Gemma 3 4B 图文多模态理解与对话模型（约 3.3GB，T4 畅跑）",
        "param_billions": 4.3,
        "weight_bytes": int(3.3 * 1024**3),
        "downloads": 6100000,
        "likes": 8800,
        "tags": ["ollama", "gguf", "gemma3", "vision"],
    },
    {
        "repo_id": "mistral-nemo:12b",
        "name": "Mistral Nemo 12B",
        "author": "Mistral AI",
        "description": "Mistral 与 NVIDIA 联合训练 12B 128K 长上下文模型（约 7.1GB）",
        "param_billions": 12.2,
        "weight_bytes": int(7.1 * 1024**3),
        "downloads": 5300000,
        "likes": 7600,
        "tags": ["ollama", "gguf", "mistral", "chat"],
    },
    {
        "repo_id": "mistral-small3.1:24b",
        "name": "Mistral Small 3.1 24B",
        "author": "Mistral AI",
        "description": "Mistral Small 3.1 24B 视觉与函数调用主力模型（约 15.0GB，L4 24GB 适用）",
        "param_billions": 24.0,
        "weight_bytes": int(15.0 * 1024**3),
        "downloads": 2700000,
        "likes": 6500,
        "tags": ["ollama", "gguf", "mistral", "tools", "vision"],
    },
    {
        "repo_id": "phi4-mini:3.8b",
        "name": "Phi-4 Mini 3.8B",
        "author": "Microsoft",
        "description": "Microsoft Phi-4 Mini 3.8B 轻量推理与工具调用模型（约 2.5GB）",
        "param_billions": 3.8,
        "weight_bytes": int(2.5 * 1024**3),
        "downloads": 2900000,
        "likes": 5900,
        "tags": ["ollama", "gguf", "phi4", "lightweight"],
    },
    {
        "repo_id": "glm4:9b",
        "name": "GLM-4 9B",
        "author": "Zhipu AI",
        "description": "智谱清言 GLM-4 9B 中文长上下文与工具调用模型（约 5.5GB）",
        "param_billions": 9.4,
        "weight_bytes": int(5.5 * 1024**3),
        "downloads": 2400000,
        "likes": 6100,
        "tags": ["ollama", "gguf", "glm4", "chinese"],
    },
    {
        "repo_id": "bge-m3:latest",
        "name": "BGE-M3 Embedding",
        "author": "BAAI",
        "description": "智源研究院 BGE-M3 多语言密集/稀疏检索向量模型（约 1.2GB）",
        "param_billions": 0.56,
        "weight_bytes": int(1.2 * 1024**3),
        "downloads": 6800000,
        "likes": 7700,
        "tags": ["ollama", "gguf", "embedding", "multilingual"],
    },
]

_HF_FALLBACK_CATALOG: List[Dict[str, Any]] = [
    {
        "repo_id": "Qwen/Qwen3-8B",
        "name": "Qwen3-8B",
        "author": "Qwen",
        "description": "通义千问 Qwen3-8B BF16 开源大语言模型（vLLM 原生流式输出）",
        "pipeline_tag": "text-generation",
        "param_billions": 8.2,
        "weight_bytes": int(16.4 * 1024**3),
        "downloads": 3200000,
        "likes": 4500,
        "gated": False,
        "tags": ["text-generation", "qwen3", "safetensors"],
    },
    {
        "repo_id": "Qwen/Qwen3-14B",
        "name": "Qwen3-14B",
        "author": "Qwen",
        "description": "通义千问 Qwen3-14B 旗舰思考与指令模型（推荐 FP8/INT4 或 A100/G4）",
        "pipeline_tag": "text-generation",
        "param_billions": 14.8,
        "weight_bytes": int(29.6 * 1024**3),
        "downloads": 2450000,
        "likes": 3800,
        "gated": False,
        "tags": ["text-generation", "qwen3", "safetensors"],
    },
    {
        "repo_id": "Qwen/Qwen3-32B",
        "name": "Qwen3-32B",
        "author": "Qwen",
        "description": "通义千问 Qwen3-32B 单卡旗舰开源模型（推荐 A100 80GB / G4 96GB）",
        "pipeline_tag": "text-generation",
        "param_billions": 32.8,
        "weight_bytes": int(65.5 * 1024**3),
        "downloads": 1900000,
        "likes": 4100,
        "gated": False,
        "tags": ["text-generation", "qwen3", "safetensors"],
    },
    {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "name": "Qwen2.5-7B-Instruct",
        "author": "Qwen",
        "description": "Qwen2.5 7B 指令对话模型（L4 24GB 极速常驻）",
        "pipeline_tag": "text-generation",
        "param_billions": 7.6,
        "weight_bytes": int(15.2 * 1024**3),
        "downloads": 8900000,
        "likes": 6200,
        "gated": False,
        "tags": ["text-generation", "qwen2.5", "safetensors"],
    },
    {
        "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "name": "Qwen2.5-Coder-7B-Instruct",
        "author": "Qwen",
        "description": "Qwen2.5 7B 专业编程指令模型（vLLM 原生高速代码补全）",
        "pipeline_tag": "text-generation",
        "param_billions": 7.6,
        "weight_bytes": int(15.2 * 1024**3),
        "downloads": 3600000,
        "likes": 4300,
        "gated": False,
        "tags": ["text-generation", "qwen2.5", "code"],
    },
    {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "name": "DeepSeek-R1-Distill-Qwen-14B",
        "author": "deepseek-ai",
        "description": "DeepSeek-R1 14B 深度思考推理模型（推荐 A100/G4 或 FP8/AWQ）",
        "pipeline_tag": "text-generation",
        "param_billions": 14.8,
        "weight_bytes": int(29.5 * 1024**3),
        "downloads": 4100000,
        "likes": 7100,
        "gated": False,
        "tags": ["text-generation", "deepseek", "reasoning"],
    },
    {
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "name": "Llama-3.1-8B-Instruct",
        "author": "meta-llama",
        "description": "Meta Llama 3.1 8B 128K 指令模型（需 HF Token 授权）",
        "pipeline_tag": "text-generation",
        "param_billions": 8.0,
        "weight_bytes": int(16.0 * 1024**3),
        "downloads": 9800000,
        "likes": 8900,
        "gated": True,
        "tags": ["text-generation", "llama3", "safetensors"],
    },
    {
        "repo_id": "google/gemma-3-12b-it",
        "name": "Gemma-3-12B-IT",
        "author": "google",
        "description": "Google Gemma 3 12B 指令与多模态模型（L4 FP8 / A100 BF16）",
        "pipeline_tag": "text-generation",
        "param_billions": 12.2,
        "weight_bytes": int(24.4 * 1024**3),
        "downloads": 2700000,
        "likes": 4900,
        "gated": True,
        "tags": ["text-generation", "gemma3", "safetensors"],
    },
    {
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "name": "FLUX.1-schnell",
        "author": "black-forest-labs",
        "description": "Apache 2.0 4步极速高质量文生图模型（Diffusers 原生支持）",
        "pipeline_tag": "text-to-image",
        "param_billions": 12.0,
        "weight_bytes": int(23.8 * 1024**3),
        "downloads": 6100000,
        "likes": 9400,
        "gated": False,
        "tags": ["diffusers", "text-to-image", "flux"],
    },
    {
        "repo_id": "black-forest-labs/FLUX.1-dev",
        "name": "FLUX.1-dev",
        "author": "black-forest-labs",
        "description": "FLUX.1 旗舰 12B 开源文生图基座（超高细节与构图表现，需 HF Token）",
        "pipeline_tag": "text-to-image",
        "param_billions": 12.0,
        "weight_bytes": int(23.8 * 1024**3),
        "downloads": 7400000,
        "likes": 12100,
        "gated": True,
        "tags": ["diffusers", "text-to-image", "flux"],
    },
    {
        "repo_id": "stabilityai/sdxl-turbo",
        "name": "SDXL Turbo",
        "author": "stabilityai",
        "description": "1-4 步实时极速 SDXL 文生图模型（仅 6.8GB，T4 秒级出图）",
        "pipeline_tag": "text-to-image",
        "param_billions": 3.5,
        "weight_bytes": int(6.8 * 1024**3),
        "downloads": 9200000,
        "likes": 8500,
        "gated": False,
        "tags": ["diffusers", "text-to-image", "sdxl", "turbo"],
    },
    {
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "name": "SDXL Base 1.0",
        "author": "stabilityai",
        "description": "经典 SDXL 1024px 文生图基座（T4/L4 全量流畅运行）",
        "pipeline_tag": "text-to-image",
        "param_billions": 3.5,
        "weight_bytes": int(6.9 * 1024**3),
        "downloads": 12400000,
        "likes": 11200,
        "gated": False,
        "tags": ["diffusers", "text-to-image", "sdxl"],
    },
    {
        "repo_id": "Qwen/Qwen-Image",
        "name": "Qwen-Image",
        "author": "Qwen",
        "description": "通义千问 20B 精准中英文字体排版文生图大模型（L4 Offload / A100 全量）",
        "pipeline_tag": "text-to-image",
        "param_billions": 20.0,
        "weight_bytes": int(24.0 * 1024**3),
        "downloads": 1850000,
        "likes": 5900,
        "gated": False,
        "tags": ["diffusers", "text-to-image", "qwen-image"],
    },
    {
        "repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "name": "Wan2.1-T2V-1.3B",
        "author": "Wan-AI",
        "description": "通义万相 2.1 轻量 1.3B 文生视频模型（L4 24GB 即可流畅出片）",
        "pipeline_tag": "text-to-video",
        "param_billions": 1.3,
        "weight_bytes": int(6.6 * 1024**3),
        "downloads": 1950000,
        "likes": 5300,
        "gated": False,
        "tags": ["diffusers", "text-to-video", "wan2.1"],
    },
    {
        "repo_id": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "name": "Wan2.1-T2V-14B",
        "author": "Wan-AI",
        "description": "通义万相 2.1 旗舰 14B 电影级文生视频模型（推荐 A100/H100/G4）",
        "pipeline_tag": "text-to-video",
        "param_billions": 14.0,
        "weight_bytes": int(28.5 * 1024**3),
        "downloads": 2400000,
        "likes": 6800,
        "gated": False,
        "tags": ["diffusers", "text-to-video", "wan2.1"],
    },
    {
        "repo_id": "Lightricks/LTX-Video",
        "name": "LTX-Video",
        "author": "Lightricks",
        "description": "实时级高效 DiT 文生/图生视频模型（L4/A100 高速生成）",
        "pipeline_tag": "text-to-video",
        "param_billions": 2.0,
        "weight_bytes": int(8.6 * 1024**3),
        "downloads": 1600000,
        "likes": 4200,
        "gated": False,
        "tags": ["diffusers", "text-to-video", "ltx-video"],
    },
    {
        "repo_id": "THUDM/CogVideoX-5b",
        "name": "CogVideoX-5B",
        "author": "THUDM",
        "description": "智谱 CogVideoX 5B 高质量长镜头开源文生视频模型",
        "pipeline_tag": "text-to-video",
        "param_billions": 5.0,
        "weight_bytes": int(14.5 * 1024**3),
        "downloads": 1420000,
        "likes": 3900,
        "gated": False,
        "tags": ["diffusers", "text-to-video", "cogvideo"],
    },
    {
        "repo_id": "tencent/HunyuanVideo",
        "name": "HunyuanVideo",
        "author": "tencent",
        "description": "腾讯混元 13B 电影级开源文生视频大模型（推荐 A100/H100/G4）",
        "pipeline_tag": "text-to-video",
        "param_billions": 13.0,
        "weight_bytes": int(26.0 * 1024**3),
        "downloads": 1280000,
        "likes": 5100,
        "gated": False,
        "tags": ["diffusers", "text-to-video", "hunyuanvideo"],
    },
]

_MODELSCOPE_FALLBACK_CATALOG: List[Dict[str, Any]] = [
    {
        "repo_id": "Qwen/Qwen3-8B",
        "name": "Qwen3-8B (魔搭镜像)",
        "author": "Qwen",
        "description": "魔搭社区官方镜像 · 通义千问 Qwen3-8B，国内/高速拉取",
        "pipeline_tag": "text-generation",
        "param_billions": 8.2,
        "weight_bytes": int(16.4 * 1024**3),
        "downloads": 1850000,
        "likes": 3900,
        "tags": ["modelscope", "qwen3", "text-generation"],
    },
    {
        "repo_id": "Qwen/Qwen3-14B",
        "name": "Qwen3-14B (魔搭)",
        "author": "Qwen",
        "description": "魔搭社区官方 Qwen3-14B，支持思考/非思考双模式",
        "pipeline_tag": "text-generation",
        "param_billions": 14.8,
        "weight_bytes": int(29.6 * 1024**3),
        "downloads": 1420000,
        "likes": 3400,
        "tags": ["modelscope", "qwen3", "text-generation"],
    },
    {
        "repo_id": "Qwen/Qwen3-32B",
        "name": "Qwen3-32B (魔搭)",
        "author": "Qwen",
        "description": "魔搭社区官方 Qwen3-32B 旗舰开源模型，A100/G4 极速部署",
        "pipeline_tag": "text-generation",
        "param_billions": 32.8,
        "weight_bytes": int(65.5 * 1024**3),
        "downloads": 1180000,
        "likes": 3100,
        "tags": ["modelscope", "qwen3", "text-generation"],
    },
    {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "name": "Qwen2.5-7B-Instruct (魔搭)",
        "author": "Qwen",
        "description": "魔搭官方 Qwen2.5 7B 指令对话模型，支持 vLLM 一键启动",
        "pipeline_tag": "text-generation",
        "param_billions": 7.6,
        "weight_bytes": int(15.2 * 1024**3),
        "downloads": 4600000,
        "likes": 5100,
        "tags": ["modelscope", "qwen2.5", "text-generation"],
    },
    {
        "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "name": "Qwen2.5-Coder-7B (魔搭)",
        "author": "Qwen",
        "description": "魔搭官方 7B 编程与代码补全指令模型，L4 24GB 流畅常驻",
        "pipeline_tag": "text-generation",
        "param_billions": 7.6,
        "weight_bytes": int(15.2 * 1024**3),
        "downloads": 2150000,
        "likes": 3700,
        "tags": ["modelscope", "qwen2.5", "code", "text-generation"],
    },
    {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "name": "DeepSeek-R1-Distill-Qwen-7B (魔搭)",
        "author": "deepseek-ai",
        "description": "DeepSeek-R1 7B 蒸馏版，L4 24GB 原生 BF16 畅跑",
        "pipeline_tag": "text-generation",
        "param_billions": 7.6,
        "weight_bytes": int(15.2 * 1024**3),
        "downloads": 3100000,
        "likes": 4800,
        "tags": ["modelscope", "deepseek", "reasoning"],
    },
    {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "name": "DeepSeek-R1-Distill-Qwen-14B (魔搭)",
        "author": "deepseek-ai",
        "description": "DeepSeek-R1 14B 强推理蒸馏版，魔搭高速拉取",
        "pipeline_tag": "text-generation",
        "param_billions": 14.8,
        "weight_bytes": int(29.5 * 1024**3),
        "downloads": 2600000,
        "likes": 4400,
        "tags": ["modelscope", "deepseek", "reasoning"],
    },
    {
        "repo_id": "AI-ModelScope/FLUX.1-schnell",
        "name": "FLUX.1-schnell (魔搭镜像)",
        "author": "AI-ModelScope",
        "description": "魔搭社区免门控 FLUX.1-schnell 4步极速文生图 Diffusers 仓库",
        "pipeline_tag": "text-to-image",
        "param_billions": 12.0,
        "weight_bytes": int(23.8 * 1024**3),
        "downloads": 1450000,
        "likes": 3600,
        "tags": ["modelscope", "diffusers", "text-to-image", "flux"],
    },
    {
        "repo_id": "Qwen/Qwen-Image",
        "name": "Qwen-Image (魔搭)",
        "author": "Qwen",
        "description": "通义千问原生中英文精准文字渲染文生图大模型",
        "pipeline_tag": "text-to-image",
        "param_billions": 20.0,
        "weight_bytes": int(24.0 * 1024**3),
        "downloads": 980000,
        "likes": 4100,
        "tags": ["modelscope", "diffusers", "text-to-image", "qwen-image"],
    },
    {
        "repo_id": "AI-ModelScope/stable-diffusion-xl-base-1.0",
        "name": "SDXL Base 1.0 (魔搭)",
        "author": "AI-ModelScope",
        "description": "魔搭镜像 SDXL 1.0 经典 1024px 文生图基座（T4/L4 全量畅跑）",
        "pipeline_tag": "text-to-image",
        "param_billions": 3.5,
        "weight_bytes": int(6.9 * 1024**3),
        "downloads": 2350000,
        "likes": 3200,
        "tags": ["modelscope", "diffusers", "text-to-image", "sdxl"],
    },
    {
        "repo_id": "AI-ModelScope/sdxl-turbo",
        "name": "SDXL Turbo (魔搭)",
        "author": "AI-ModelScope",
        "description": "魔搭镜像 1-4 步极速出图 SDXL Turbo（T4 16GB 秒级生成）",
        "pipeline_tag": "text-to-image",
        "param_billions": 3.5,
        "weight_bytes": int(6.8 * 1024**3),
        "downloads": 1680000,
        "likes": 2800,
        "tags": ["modelscope", "diffusers", "text-to-image", "sdxl", "turbo"],
    },
    {
        "repo_id": "Wan-AI/Wan2.1-T2V-1.3B",
        "name": "Wan2.1-T2V-1.3B (魔搭)",
        "author": "Wan-AI",
        "description": "通义万相 2.1 1.3B 轻量级文生视频，魔搭官方仓库",
        "pipeline_tag": "text-to-video",
        "param_billions": 1.3,
        "weight_bytes": int(6.6 * 1024**3),
        "downloads": 1120000,
        "likes": 3300,
        "tags": ["modelscope", "diffusers", "text-to-video", "wan2.1"],
    },
    {
        "repo_id": "Wan-AI/Wan2.1-T2V-14B",
        "name": "Wan2.1-T2V-14B (魔搭)",
        "author": "Wan-AI",
        "description": "通义万相 2.1 旗舰 14B 文生视频大模型（A100/H100/G4 推荐）",
        "pipeline_tag": "text-to-video",
        "param_billions": 14.0,
        "weight_bytes": int(28.5 * 1024**3),
        "downloads": 1350000,
        "likes": 3900,
        "tags": ["modelscope", "diffusers", "text-to-video", "wan2.1"],
    },
    {
        "repo_id": "ZhipuAI/CogVideoX-5b",
        "name": "CogVideoX-5B (魔搭)",
        "author": "ZhipuAI",
        "description": "智谱清言 CogVideoX 5B 开源文生视频大模型",
        "pipeline_tag": "text-to-video",
        "param_billions": 5.0,
        "weight_bytes": int(14.5 * 1024**3),
        "downloads": 890000,
        "likes": 2900,
        "tags": ["modelscope", "diffusers", "text-to-video", "cogvideo"],
    },
    {
        "repo_id": "AI-ModelScope/LTX-Video",
        "name": "LTX-Video (魔搭)",
        "author": "AI-ModelScope",
        "description": "魔搭镜像 LTX-Video 实时 DiT 文生/图生视频模型（L4 畅跑）",
        "pipeline_tag": "text-to-video",
        "param_billions": 2.0,
        "weight_bytes": int(8.6 * 1024**3),
        "downloads": 720000,
        "likes": 2400,
        "tags": ["modelscope", "diffusers", "text-to-video", "ltx-video"],
    },
]

_CIVITAI_FALLBACK_CATALOG: List[Dict[str, Any]] = [
    {
        "repo_id": "133005",
        "name": "Juggernaut XL",
        "author": "KandooAI",
        "description": "Civitai 顶级写实与电影感 SDXL Checkpoint（单文件 safetensors，T4/L4 畅跑）",
        "pipeline_tag": "text-to-image",
        "base_model": "SDXL 1.0",
        "weight_bytes": int(6.62 * 1024**3),
        "downloads": 1850000,
        "likes": 46000,
        "file_url": "https://civitai.com/api/download/models/782002",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "sdxl", "photorealistic"],
    },
    {
        "repo_id": "139562",
        "name": "RealVisXL V5.0",
        "author": "SG_161222",
        "description": "高写实人像与自然光影 SDXL Checkpoint（单文件 safetensors 6.5GB）",
        "pipeline_tag": "text-to-image",
        "base_model": "SDXL 1.0",
        "weight_bytes": int(6.46 * 1024**3),
        "downloads": 1320000,
        "likes": 31000,
        "file_url": "https://civitai.com/api/download/models/789646",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "sdxl", "realistic"],
    },
    {
        "repo_id": "112902",
        "name": "DreamShaper XL",
        "author": "Lykon",
        "description": "全能插画/奇幻/写实 SDXL Lightning/Turbo 极速出图模型",
        "pipeline_tag": "text-to-image",
        "base_model": "SDXL 1.0",
        "weight_bytes": int(6.46 * 1024**3),
        "downloads": 1540000,
        "likes": 38000,
        "file_url": "https://civitai.com/api/download/models/351306",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "sdxl", "turbo"],
    },
    {
        "repo_id": "101055",
        "name": "Pony Diffusion V6 XL",
        "author": "AstraliteHeart",
        "description": "二次元与风格化顶级 SDXL 基座（单文件 safetensors 6.5GB，T4/L4 畅跑）",
        "pipeline_tag": "text-to-image",
        "base_model": "Pony",
        "weight_bytes": int(6.46 * 1024**3),
        "downloads": 2950000,
        "likes": 71000,
        "file_url": "https://civitai.com/api/download/models/290640",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "sdxl", "pony", "anime"],
    },
    {
        "repo_id": "827184",
        "name": "WAI-NSFW-illustrious-SDXL",
        "author": "WAI0731",
        "description": "Civitai 超高人气 Illustrious SDXL 二次元插画与角色精绘模型（6.5GB）",
        "pipeline_tag": "text-to-image",
        "base_model": "Illustrious",
        "weight_bytes": int(6.46 * 1024**3),
        "downloads": 1480000,
        "likes": 54000,
        "file_url": "https://civitai.com/api/download/models/1410435",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "illustrious", "anime"],
    },
    {
        "repo_id": "618692",
        "name": "FLUX.1 D (Civitai Mirror)",
        "author": "BlackForestLabs",
        "description": "FLUX.1-dev 单文件 Checkpoint 镜像（FP8/BF16 可选，L4 Offload 或 A100/G4 全量）",
        "pipeline_tag": "text-to-image",
        "base_model": "Flux.1 D",
        "weight_bytes": int(11.9 * 1024**3),
        "downloads": 1180000,
        "likes": 29000,
        "file_url": "https://civitai.com/api/download/models/691639",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "flux", "fp8"],
    },
    {
        "repo_id": "640247",
        "name": "FLUX.1 Schnell FP8",
        "author": "BlackForestLabs",
        "description": "FLUX.1-schnell 4 步极速单文件 FP8 权重（11.4GB，L4 高速推理）",
        "pipeline_tag": "text-to-image",
        "base_model": "Flux.1 S",
        "weight_bytes": int(11.4 * 1024**3),
        "downloads": 920000,
        "likes": 21500,
        "file_url": "https://civitai.com/api/download/models/716422",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "flux", "fp8", "schnell"],
    },
    {
        "repo_id": "4201",
        "name": "Realistic Vision V6.0 B1",
        "author": "SG_161222",
        "description": "经典轻量 SD 1.5 写实大模型（仅 2.1GB，T4 极速低显存出图）",
        "pipeline_tag": "text-to-image",
        "base_model": "SD 1.5",
        "weight_bytes": int(2.13 * 1024**3),
        "downloads": 4200000,
        "likes": 62000,
        "file_url": "https://civitai.com/api/download/models/501240",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "sd1.5", "realistic"],
    },
    {
        "repo_id": "4384",
        "name": "DreamShaper 8",
        "author": "Lykon",
        "description": "高人气轻量 SD 1.5 通用奇幻与插画大模型（2.0GB，T4 秒出）",
        "pipeline_tag": "text-to-image",
        "base_model": "SD 1.5",
        "weight_bytes": int(2.0 * 1024**3),
        "downloads": 3850000,
        "likes": 58000,
        "file_url": "https://civitai.com/api/download/models/128713",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "sd1.5", "fantasy"],
    },
    {
        "repo_id": "257749",
        "name": "Pony Realism",
        "author": "Lylia",
        "description": "基于 Pony XL 微调的高质感写实摄影 Checkpoint（6.5GB，T4/L4 适用）",
        "pipeline_tag": "text-to-image",
        "base_model": "Pony",
        "weight_bytes": int(6.46 * 1024**3),
        "downloads": 1120000,
        "likes": 34000,
        "file_url": "https://civitai.com/api/download/models/914390",
        "is_lora": False,
        "tags": ["civitai", "checkpoint", "pony", "realistic"],
    },
    {
        "repo_id": "1307155",
        "name": "Wan 2.1 Video (Civitai)",
        "author": "WanVideo",
        "description": "Civitai 热门 Wan 2.1 开源视频生成权重（支持 T2V / I2V，推荐 L4 Offload 或 A100/G4）",
        "pipeline_tag": "text-to-video",
        "base_model": "Wan Video",
        "weight_bytes": int(14.2 * 1024**3),
        "downloads": 410000,
        "likes": 12400,
        "file_url": "https://civitai.com/api/download/models/1475095",
        "is_lora": False,
        "tags": ["civitai", "video", "wan2.1", "text-to-video"],
    },
    {
        "repo_id": "1159337",
        "name": "Hunyuan Video FP8 (Civitai)",
        "author": "HunyuanCommunity",
        "description": "腾讯混元视频 FP8 轻量权重镜像（约 12.6GB，L4 Offload / A100 全量运行）",
        "pipeline_tag": "text-to-video",
        "base_model": "Hunyuan Video",
        "weight_bytes": int(12.6 * 1024**3),
        "downloads": 320000,
        "likes": 9600,
        "file_url": "https://civitai.com/api/download/models/1305421",
        "is_lora": False,
        "tags": ["civitai", "video", "hunyuanvideo", "fp8", "text-to-video"],
    },
]


# ---------------------------------------------------------------------------
# Proxy Helper & Classification & URL Parsing
# ---------------------------------------------------------------------------


def _resolve_proxy(url: str) -> Optional[str]:
    try:
        from colab2api.comfy_client import get_proxy_for_url

        return get_proxy_for_url(url)
    except Exception:
        return None


def _format_exc(exc: Exception, limit: int = 180) -> str:
    """Format an exception cleanly, falling back to its class name when `str(exc)` is empty."""
    msg = str(exc).strip()
    if not msg:
        return exc.__class__.__name__[:limit]
    return msg[:limit]


def _make_hub_client(url: str, *, headers: Optional[Dict[str, str]] = None, timeout: float = 10.0) -> httpx.AsyncClient:
    merged_headers = {
        "User-Agent": HUB_USER_AGENT,
        "Accept": "application/json",
        # Explicitly prefer gzip/deflate over brotli (`br`) to avoid Cloudflare/Civitai brotli stream errors.
        "Accept-Encoding": "gzip, deflate",
    }
    if headers:
        merged_headers.update(headers)
    proxy = _resolve_proxy(url)
    kwargs: Dict[str, Any] = {
        "headers": merged_headers,
        "timeout": httpx.Timeout(connect=8.0, read=timeout, write=8.0, pool=8.0),
        "follow_redirects": True,
        "trust_env": True,
    }
    if proxy:
        kwargs["proxy"] = proxy
    return httpx.AsyncClient(**kwargs)


# Lightweight HF `expand[]` fields (~50 KB / ~0.6s for 100 models vs 6 MB / 23s with `full=true`).
_HF_EXPAND_FIELDS: Tuple[str, ...] = (
    "downloads",
    "likes",
    "pipeline_tag",
    "tags",
    "gated",
    "safetensors",
    "lastModified",
)


def _parse_link_next(link_header: Optional[str]) -> Optional[str]:
    """Extract `rel="next"` URL from a standard HTTP `Link` pagination header."""
    if not link_header:
        return None
    m = re.search(r'<([^>]+)>\s*;\s*rel="next"', link_header)
    return m.group(1).strip() if m else None


def _parse_ollama_library_html(html: str) -> List[Dict[str, Any]]:
    """Parse official models from `https://ollama.com/library` HTML (250+ live models)."""
    if not html or "/library/" not in html:
        return []
    blocks = re.findall(r'<li\b[^>]*>.*?</li>', html, re.S)
    results: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for block in blocks:
        m_slug = re.search(r'href="/library/([a-zA-Z0-9._-]+)"', block)
        if not m_slug:
            continue
        slug = m_slug.group(1).strip()
        slug_low = slug.lower()
        if not slug or slug_low in seen:
            continue
        seen.add(slug_low)

        m_desc = re.search(r"<p\b[^>]*>(.*?)</p>", block, re.S)
        desc = re.sub(r"<[^>]+>", "", m_desc.group(1)).strip() if m_desc else ""
        desc = re.sub(r"\s+", " ", desc)

        spans = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s)).strip()
            for s in re.findall(r"<span\b[^>]*>(.*?)</span>", block, re.S)
        ]
        sizes: List[str] = []
        caps: List[str] = []
        pulls = 0
        for sp in spans:
            sp_low = sp.lower()
            if re.fullmatch(r"\d+(?:\.\d+)?[bm](?:-a\d+(?:\.\d+)?b)?|\d+x\d+(?:\.\d+)?b", sp_low):
                sizes.append(sp_low)
            elif sp_low in ("tools", "vision", "thinking", "embedding", "code"):
                caps.append(sp_low)
            elif "pull" in sp_low:
                m_p = re.search(r"([\d.]+)\s*([kmb]?)", sp_low)
                if m_p:
                    val = float(m_p.group(1))
                    unit = m_p.group(2)
                    mult = 1_000_000_000 if unit == "b" else 1_000_000 if unit == "m" else 1_000 if unit == "k" else 1
                    pulls = int(val * mult)

        # Pick an accessible default size tag (prefer 7b/8b/4b/3b/14b, else first size, else latest)
        chosen_tag = "latest"
        param_b: Optional[float] = None
        if sizes:
            pref = next((sz for sz in sizes if sz in ("8b", "7b", "4b", "3b", "9b", "12b", "14b")), sizes[0])
            chosen_tag = pref
            param_b = parse_param_billions(pref)

        tags = ["ollama", "gguf", slug_low] + caps[:4] + sizes[:3]
        results.append(
            {
                "repo_id": f"{slug}:{chosen_tag}",
                "slug": slug,
                "name": slug,
                "author": "Ollama Library",
                "description": desc or f"Ollama 官方模型库 · {slug}（支持 {', '.join(sizes[:5]) or 'latest'}）",
                "param_billions": param_b,
                "downloads": pulls,
                "likes": max(0, pulls // 1000) if pulls else 0,
                "tags": list(dict.fromkeys(tags)),
            }
        )
    return results


# Transient upstream failures worth retrying: rate limits, gateway errors and Cloudflare 52x (Civitai).
_HUB_RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524})
_HUB_RETRY_EXCEPTIONS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError)
_HUB_RETRY_ATTEMPTS = 3
_HUB_RETRY_BACKOFF_SEC = 0.4
_HUB_RETRY_AFTER_CAP_SEC = 4.0


def _retry_backoff_delay(attempt: int) -> float:
    """Exponential backoff with jitter: ~0.4s, ~0.8s, ... (scaled by `_HUB_RETRY_BACKOFF_SEC`)."""
    return _HUB_RETRY_BACKOFF_SEC * (2 ** max(0, attempt - 1)) * (1.0 + random.random() * 0.25)


def _retry_after_delay(resp: httpx.Response) -> Optional[float]:
    raw = (resp.headers.get("retry-after") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else None
    except ValueError:
        return None  # HTTP-date form: fall back to the regular backoff


class _RetryingHubClient:
    """Async client wrapper whose GET/PUT retry transient failures (timeouts, resets, 429, 5xx).

    The four sites are slow or flaky from many networks (ModelScope regularly takes several seconds,
    Civitai sits behind Cloudflare, Hugging Face is often reached through a local proxy), so a single
    hiccup used to drop a whole site to the curated fallback. Connect timeouts get one retry only:
    a blocked host rarely recovers within seconds and every attempt costs the full connect timeout.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def __aenter__(self) -> "_RetryingHubClient":
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._inner.__aexit__(exc_type, exc, tb)

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._send("get", url, **kwargs)

    async def put(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._send("put", url, **kwargs)

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        attempts = max(1, int(_HUB_RETRY_ATTEMPTS))
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = await getattr(self._inner, method)(url, **kwargs)
            except _HUB_RETRY_EXCEPTIONS as exc:
                limit = min(attempts, 2) if isinstance(exc, httpx.ConnectTimeout) else attempts
                if attempt >= limit:
                    raise
                await asyncio.sleep(_retry_backoff_delay(attempt))
                continue
            if resp.status_code in _HUB_RETRY_STATUSES and attempt < attempts:
                wait = _retry_after_delay(resp)
                await asyncio.sleep(min(wait, _HUB_RETRY_AFTER_CAP_SEC) if wait is not None else _retry_backoff_delay(attempt))
                continue
            return resp


def _hub_client(url: str, *, headers: Optional[Dict[str, str]] = None, timeout: float = 10.0) -> _RetryingHubClient:
    """Hub HTTP client with transient-failure retries (what every site connector should use)."""
    return _RetryingHubClient(_make_hub_client(url, headers=headers, timeout=timeout))


_TEXT_PIPELINE_TAGS = frozenset(
    {
        "text-generation",
        "conversational",
        "image-text-to-text",
        "feature-extraction",
    }
)

_HF_DEFAULT_GENERATIVE_TAGS = frozenset(
    {
        "text-generation",
        "conversational",
        "image-text-to-text",
        "text-to-image",
        "image-to-image",
        "text-to-video",
        "image-to-video",
        "video-to-video",
    }
)


def classify_model(
    *,
    source: str,
    repo_id: str = "",
    name: str = "",
    pipeline_tag: str = "",
    tags: Optional[Sequence[str]] = None,
    files: Optional[Sequence[str]] = None,
    base_model: str = "",
    is_gguf: bool = False,
) -> Dict[str, Any]:
    """Classify any open-source model into `(modality, runtime_id, backend_type, default_port)`."""
    src = (source or "huggingface").strip().lower()
    ptag = (pipeline_tag or "").strip().lower()
    tag_list = [str(t).strip().lower() for t in (tags or []) if t]
    file_list = [str(f).strip().lower() for f in (files or []) if f]
    haystack = " ".join([repo_id, name, ptag, base_model, " ".join(tag_list)]).lower()
    id_and_name = f"{repo_id} {name}".lower()

    detected_gguf = bool(
        is_gguf
        or src == "ollama"
        or "gguf" in haystack
        or any(f.endswith(".gguf") for f in file_list)
    )
    has_model_index = any(f.endswith("model_index.json") for f in file_list)

    # 1. Authoritative pipeline_tag always takes precedence over name-substring heuristics!
    if ptag in _VIDEO_PIPELINE_TAGS:
        return {
            "modality": "video",
            "runtime_id": "hub-video-diffusers",
            "backend_type": "video_http",
            "default_port": 8192,
            "is_gguf": False,
        }
    if ptag in _IMAGE_PIPELINE_TAGS:
        return {
            "modality": "image",
            "runtime_id": "hub-image-diffusers",
            "backend_type": "qwen_http",
            "default_port": 8191,
            "is_gguf": False,
        }
    if ptag in _TEXT_PIPELINE_TAGS:
        if detected_gguf:
            return {
                "modality": "text",
                "runtime_id": "hub-llm-ollama",
                "backend_type": "openai_http",
                "default_port": 8193,
                "is_gguf": True,
            }
        return {
            "modality": "text",
            "runtime_id": "hub-llm-vllm",
            "backend_type": "openai_http",
            "default_port": 8000,
            "is_gguf": False,
        }

    # 2. Keyword & structural fallback when pipeline_tag is missing or generic
    is_explicit_image_name = ("-image" in id_and_name) or ("_image" in id_and_name)
    if not is_explicit_image_name and any(kw in haystack for kw in _VIDEO_KEYWORDS):
        return {
            "modality": "video",
            "runtime_id": "hub-video-diffusers",
            "backend_type": "video_http",
            "default_port": 8192,
            "is_gguf": False,
        }

    if src == "civitai" or has_model_index or is_explicit_image_name or any(kw in haystack for kw in _IMAGE_KEYWORDS):
        return {
            "modality": "image",
            "runtime_id": "hub-image-diffusers",
            "backend_type": "qwen_http",
            "default_port": 8191,
            "is_gguf": False,
        }

    # 3. Default Text / LLM (Ollama vs vLLM)
    if detected_gguf:
        return {
            "modality": "text",
            "runtime_id": "hub-llm-ollama",
            "backend_type": "openai_http",
            "default_port": 8193,
            "is_gguf": True,
        }

    return {
        "modality": "text",
        "runtime_id": "hub-llm-vllm",
        "backend_type": "openai_http",
        "default_port": 8000,
        "is_gguf": False,
    }


def parse_model_reference(
    query_or_url: str,
    *,
    source: Optional[str] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """Parse an arbitrary URL, prefixed ID, `owner/repo`, or `model:tag` into `(source, repo_id, extras)`."""
    raw = (query_or_url or "").strip()
    if not raw:
        raise ValueError("Model URL or repo_id cannot be empty")

    hint_src = (source or "").strip().lower()
    if hint_src in ("hf", "huggingface"):
        hint_src = "huggingface"
    elif hint_src in ("ms", "modelscope"):
        hint_src = "modelscope"
    elif hint_src not in HUB_SOURCES:
        hint_src = ""

    extras: Dict[str, Any] = {}

    # Full URL parsing
    if raw.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(raw)
        host = (parsed.hostname or "").lower()
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        qs = urllib.parse.parse_qs(parsed.query)

        if "huggingface.co" in host or "hf-mirror.com" in host or "hf.co" in host:
            # e.g. /owner/repo or /owner/repo/blob/main/file.gguf or /models/owner/repo
            if parts and parts[0] == "models" and len(parts) >= 3:
                parts = parts[1:]
            if len(parts) >= 2:
                repo_id = f"{parts[0]}/{parts[1]}"
                if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
                    extras["filename"] = "/".join(parts[4:])
                return "huggingface", repo_id, extras
            raise ValueError(f"Unrecognized Hugging Face URL: {raw}")

        if "modelscope.cn" in host:
            # e.g. /models/owner/repo or /models/owner/repo/files
            if len(parts) >= 3 and parts[0] == "models":
                repo_id = f"{parts[1]}/{parts[2]}"
                return "modelscope", repo_id, extras
            if len(parts) >= 2:
                return "modelscope", f"{parts[0]}/{parts[1]}", extras
            raise ValueError(f"Unrecognized ModelScope URL: {raw}")

        if "civitai.com" in host:
            # /models/12345(/slug)?modelVersionId=67890 OR /api/download/models/67890
            if len(parts) >= 4 and parts[0] == "api" and parts[1] == "download" and parts[2] == "models":
                ver_id = parts[3]
                extras["version_id"] = ver_id
                extras["file_url"] = raw
                return "civitai", f"version:{ver_id}", extras
            if len(parts) >= 2 and parts[0] == "models" and parts[1].isdigit():
                model_id = parts[1]
                if "modelVersionId" in qs and qs["modelVersionId"]:
                    extras["version_id"] = qs["modelVersionId"][0]
                return "civitai", model_id, extras
            raise ValueError(f"Unrecognized Civitai URL: {raw}")

        if "ollama.com" in host or "ollama.ai" in host:
            # /library/qwen3:14b or /owner/model:tag
            if len(parts) >= 2 and parts[0] == "library":
                tag = parts[1]
                if ":" not in tag:
                    tag = f"{tag}:latest"
                return "ollama", tag, extras
            if len(parts) >= 1:
                tag = "/".join(parts[:2])
                if ":" not in tag:
                    tag = f"{tag}:latest"
                return "ollama", tag, extras
            raise ValueError(f"Unrecognized Ollama URL: {raw}")

        # Direct .safetensors / .gguf download URL
        fname = parts[-1] if parts else "model.safetensors"
        extras["file_url"] = raw
        extras["filename"] = fname
        if fname.lower().endswith(".gguf"):
            return "huggingface", fname, extras
        return (hint_src or "civitai"), fname, extras

    # Explicit source prefix: hf:..., ms:..., civitai:..., ollama:...
    prefix_match = re.match(r"^(huggingface|hf|modelscope|ms|civitai|ollama):(.+)$", raw, re.IGNORECASE)
    if prefix_match:
        p_src = prefix_match.group(1).lower()
        rest = prefix_match.group(2).strip()
        if p_src in ("hf", "huggingface"):
            return "huggingface", rest, extras
        if p_src in ("ms", "modelscope"):
            return "modelscope", rest, extras
        if p_src == "civitai":
            return "civitai", rest, extras
        if p_src == "ollama":
            return "ollama", (rest if ":" in rest else f"{rest}:latest"), extras

    # Bare numeric ID -> Civitai if hinted or purely numeric
    if raw.isdigit() and hint_src in ("civitai", ""):
        return "civitai", raw, extras

    # Bare model:tag (no slash, has colon) -> Ollama
    if "/" not in raw and ":" in raw and hint_src in ("", "ollama"):
        return "ollama", raw, extras

    # Bare single token when hinted ollama or matching Ollama curated catalog
    if "/" not in raw:
        low = raw.lower()
        if hint_src == "ollama" or any(
            item["repo_id"].split(":")[0].lower() == low for item in OLLAMA_CURATED_CATALOG
        ):
            return "ollama", f"{raw}:latest", extras

    return (hint_src or "huggingface"), raw, extras


def _select_weight_bytes_from_files(
    files: List[Dict[str, Any]],
    *,
    preferred_filename: Optional[str] = None,
) -> Tuple[Optional[int], List[Dict[str, Any]], Optional[str], bool, bool]:
    """Compute exact weight bytes from repo file entries without double-counting `.bin` vs `.safetensors`
    or summing multiple `.gguf` quantization variants.

    Returns `(weight_bytes, weight_files, gguf_filename, is_gguf, is_single_file)`.
    """
    cleaned: List[Dict[str, Any]] = []
    for entry in files:
        path = str(entry.get("path") or entry.get("rfilename") or entry.get("Name") or "").strip()
        if not path:
            continue
        low = path.lower()
        size = int(entry.get("size") or entry.get("Size") or 0)
        if not size and isinstance(entry.get("lfs"), dict):
            size = int(entry["lfs"].get("size") or 0)
        ext = "." + low.rsplit(".", 1)[-1] if "." in low else ""
        cleaned.append({"path": path, "size": size, "ext": ext})

    if not cleaned:
        return None, [], None, False, False

    def _is_ignored_weight(p: str) -> bool:
        low = p.lower()
        return any(
            tok in low
            for tok in (
                "optimizer",
                "training_args",
                "flax_model",
                "tf_model",
                "rust_model",
                "coreml/",
                "onnx/",
                "openvino/",
            )
        )

    st_files = [f for f in cleaned if f["ext"] == ".safetensors" and not _is_ignored_weight(f["path"])]
    gguf_files = [f for f in cleaned if f["ext"] == ".gguf" and not _is_ignored_weight(f["path"])]
    bin_files = [
        f
        for f in cleaned
        if f["ext"] in (".bin", ".pt", ".pth", ".ckpt")
        and not _is_ignored_weight(f["path"])
        and "tokenizer" not in f["path"].lower()
    ]

    # Case 1: Specific filename requested by user URL
    if preferred_filename:
        pref_low = preferred_filename.lower()
        for f in cleaned:
            if f["path"].lower() == pref_low or f["path"].lower().endswith("/" + pref_low):
                is_gguf = f["ext"] == ".gguf"
                return (
                    f["size"] if f["size"] > 0 else None,
                    [f],
                    f["path"] if is_gguf else None,
                    is_gguf,
                    f["ext"] in (".safetensors", ".ckpt"),
                )

    # Case 2: GGUF repo (pick ONE optimal quantization variant instead of summing 20 variants!)
    if gguf_files and not st_files:
        non_mmproj = [f for f in gguf_files if "mmproj" not in f["path"].lower()]
        mmproj_files = [f for f in gguf_files if "mmproj" in f["path"].lower()]
        pool = non_mmproj or gguf_files

        chosen: Optional[Dict[str, Any]] = None
        for q_pref in _GGUF_QUANT_PREFERENCE:
            matches = [f for f in pool if q_pref in f["path"].lower()]
            if matches:
                # Handle multi-part split GGUF like Q4_K_M-00001-of-00003.gguf
                part_match = re.search(r"-0000\d+-of-000\d+\.gguf$", matches[0]["path"].lower())
                if part_match:
                    prefix = re.sub(r"-0000\d+-of-000\d+\.gguf$", "", matches[0]["path"].lower())
                    parts = [f for f in pool if f["path"].lower().startswith(prefix)]
                    total_sz = sum(f["size"] for f in parts) + sum(f["size"] for f in mmproj_files[:1])
                    return (
                        total_sz if total_sz > 0 else None,
                        gguf_files[:24],
                        parts[0]["path"],
                        True,
                        False,
                    )
                chosen = matches[0]
                break
        if chosen is None:
            pool_sorted = sorted(pool, key=lambda x: (x["size"] if x["size"] > 0 else 10**18))
            chosen = pool_sorted[0]
        total_sz = chosen["size"] + (mmproj_files[0]["size"] if mmproj_files else 0)
        return (
            total_sz if total_sz > 0 else None,
            gguf_files[:24],
            chosen["path"],
            True,
            False,
        )

    # Case 3: Safetensors (avoid double-counting original/ or consolidated/ or root standalone checkpoints alongside diffusers shards)
    if st_files:
        non_orig = [
            f
            for f in st_files
            if not f["path"].lower().startswith(("original/", "consolidated/", "split_files/"))
        ]
        selected = non_orig if non_orig else st_files

        has_model_index = any(f["path"].lower().endswith("model_index.json") for f in cleaned)
        diffusers_prefixes = (
            "transformer/",
            "unet/",
            "vae/",
            "text_encoder/",
            "text_encoder_2/",
            "text_encoder_3/",
            "image_encoder/",
            "prior/",
            "decoder/",
        )
        has_diffusers_subfolders = any(
            f["path"].lower().startswith(diffusers_prefixes) for f in selected
        )
        if has_diffusers_subfolders or (has_model_index and any("/" in f["path"] for f in selected)):
            subfolder_only = [f for f in selected if "/" in f["path"]]
            if subfolder_only:
                selected = subfolder_only

        # If both fp16 and fp32 variants exist in diffusers repo (e.g. `.fp16.safetensors` + `.safetensors`),
        # prefer default non-fp16 unless ONLY fp16 exists, avoiding 2x double counting!
        has_std = any(".fp16." not in f["path"].lower() and ".fp8." not in f["path"].lower() for f in selected)
        if has_std:
            dedup = [
                f
                for f in selected
                if ".fp16." not in f["path"].lower()
                and ".fp8." not in f["path"].lower()
                and ".bf16." not in f["path"].lower()
            ]
            if dedup:
                selected = dedup

        has_config = any(f["path"].lower().endswith("config.json") for f in cleaned)
        is_single_file = len(selected) == 1 and not has_model_index and not has_config
        total_sz = sum(f["size"] for f in selected)
        return (
            total_sz if total_sz > 0 else None,
            selected[:32],
            None,
            False,
            is_single_file,
        )

    # Case 4: Fallback to .bin / .ckpt ONLY when no safetensors/gguf exist
    if bin_files:
        total_sz = sum(f["size"] for f in bin_files)
        has_model_index = any(f["path"].lower().endswith("model_index.json") for f in cleaned)
        has_config = any(f["path"].lower().endswith("config.json") for f in cleaned)
        is_single = len(bin_files) == 1 and not has_model_index and not has_config
        return (
            total_sz if total_sz > 0 else None,
            bin_files[:32],
            None,
            False,
            is_single,
        )

    return None, [], None, False, False


def _score_variant_fit(
    *,
    modality: str,
    source: str,
    runtime_id: str,
    repo_id: str,
    name: str,
    weight_bytes: Optional[int],
    param_billions: Optional[float],
    quant: str,
    base_model: Optional[str] = None,
    is_lora: bool = False,
) -> Dict[str, Any]:
    """Quickly score a single model variant across Colab GPU tiers."""
    est = estimate_model_vram(
        modality=modality,
        repo_id=repo_id,
        name=name,
        weight_bytes=weight_bytes,
        param_billions=param_billions,
        precision=quant or "auto",
        source=source,
        runtime_id=runtime_id,
        architecture=base_model or "",
        is_lora=is_lora,
        base_model=base_model,
    )
    by_gpu = {r["gpu_id"]: r for r in est["gpu_matrix"]}
    fits = [r["gpu_id"] for r in est["gpu_matrix"] if r.get("can_deploy")]
    return {
        "recommended_gpu": est["recommended_gpu"],
        "t4_status": by_gpu.get("T4", {}).get("status", "blocked"),
        "l4_status": by_gpu.get("L4", {}).get("status", "blocked"),
        "fits_gpus": fits,
        "weight_gb": round(weight_bytes / (1024**3), 2) if (weight_bytes and weight_bytes > 0) else est["weights_gb"],
    }


def _extract_gguf_variants(
    raw_files: List[Dict[str, Any]],
    *,
    source: str,
    repo_id: str,
    name: str,
    selected_filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build per-quantization variant descriptors for HF / ModelScope GGUF repositories."""
    entries: List[Dict[str, Any]] = []
    mmproj_bytes = 0
    for f in raw_files:
        path = str(f.get("path") or f.get("rfilename") or f.get("Name") or "").strip()
        if not path or not path.lower().endswith(".gguf"):
            continue
        sz = int(f.get("size") or f.get("Size") or 0)
        if not sz and isinstance(f.get("lfs"), dict):
            sz = int(f["lfs"].get("size") or 0)
        if "mmproj" in path.lower():
            if not mmproj_bytes or (sz > 0 and sz < mmproj_bytes):
                mmproj_bytes = sz
            continue
        entries.append({"path": path, "size": sz})

    if not entries:
        return []

    # Collapse multi-part split GGUF shards (`-00001-of-00003.gguf`) into a single logical variant
    grouped: Dict[str, Dict[str, Any]] = {}
    for ent in entries:
        p = ent["path"]
        key = re.sub(r"-0000\d+-of-000\d+\.gguf$", ".gguf", p, flags=re.IGNORECASE)
        if key not in grouped:
            grouped[key] = {"primary_path": p, "size": ent["size"], "parts": 1}
        else:
            grouped[key]["size"] += ent["size"]
            grouped[key]["parts"] += 1
            if "-00001-of-" in p.lower():
                grouped[key]["primary_path"] = p

    pref_rank = {q: idx for idx, q in enumerate(_GGUF_QUANT_PREFERENCE)}
    variants: List[Dict[str, Any]] = []
    for _, grp in grouped.items():
        fpath = grp["primary_path"]
        total_bytes = int(grp["size"] + mmproj_bytes) if grp["size"] > 0 else None
        quant = detect_precision_from_name(fpath, source=source, is_gguf=True) or "q4_k_m"
        # Extract friendly quant display label (e.g. Q4_K_M, IQ4_XS, Q8_0)
        q_match = re.search(
            r"(i?q\d(?:_[a-z0-9]+)*|f16|bf16|fp16|fp8)",
            os.path.basename(fpath),
            flags=re.IGNORECASE,
        )
        q_label = q_match.group(1).upper() if q_match else quant.upper()
        if source == "modelscope":
            file_url = f"https://modelscope.cn/models/{repo_id}/resolve/master/{fpath}"
        else:
            file_url = f"https://huggingface.co/{repo_id}/resolve/main/{fpath}"

        fit = _score_variant_fit(
            modality="text",
            source=source,
            runtime_id="hub-llm-ollama",
            repo_id=repo_id,
            name=f"{name} {fpath}",
            weight_bytes=total_bytes,
            param_billions=parse_param_billions(f"{repo_id} {name}"),
            quant=quant,
        )
        is_sel = bool(selected_filename and fpath.lower() == selected_filename.lower())
        w_gb = fit["weight_gb"]
        label = f"{q_label} · {w_gb:.2f} GB" + (" (推荐)" if quant == "q4_k_m" else "")
        variants.append(
            {
                "variant_id": fpath,
                "label": label,
                "quant": quant,
                "filename": fpath,
                "file_url": file_url,
                "weight_bytes": total_bytes,
                "weight_gb": w_gb,
                "base_model": None,
                "is_default": is_sel,
                "recommended_gpu": fit["recommended_gpu"],
                "t4_status": fit["t4_status"],
                "l4_status": fit["l4_status"],
                "fits_gpus": fit["fits_gpus"],
            }
        )

    variants.sort(
        key=lambda v: (
            0 if v["is_default"] else 1,
            pref_rank.get(v["quant"], 99),
            v["weight_bytes"] or 10**18,
        )
    )
    if variants and not any(v["is_default"] for v in variants):
        variants[0]["is_default"] = True
    return variants[:24]


def _extract_ollama_variants(
    model_name: str,
    current_tag: str,
    *,
    current_weight_bytes: Optional[int] = None,
    live_tags: Optional[List[Tuple[str, Optional[int]]]] = None,
) -> List[Dict[str, Any]]:
    """Build selectable Ollama size/quant tag variants for a model family."""
    base = model_name.strip()
    full_current = f"{base}:{current_tag}"
    seen: Dict[str, Optional[int]] = {}

    # 1. Curated catalog entries in the same model family
    for item in OLLAMA_CURATED_CATALOG:
        rid = str(item.get("repo_id") or "")
        if rid.split(":")[0].lower() == base.lower():
            seen[rid] = int(item.get("weight_bytes") or 0) or None

    # 2. Any live-scraped sibling tags from ollama.com/library/<name>/tags
    for tag_ref, sz in (live_tags or []):
        if tag_ref not in seen or (sz and not seen[tag_ref]):
            seen[tag_ref] = sz

    # 3. Always include the currently inspected tag with exact manifest bytes
    seen[full_current] = current_weight_bytes or seen.get(full_current)

    variants: List[Dict[str, Any]] = []
    for tag_ref, w_bytes in seen.items():
        quant = detect_precision_from_name(tag_ref, source="ollama", is_gguf=True) or "q4_k_m"
        pb = parse_param_billions(tag_ref)
        fit = _score_variant_fit(
            modality="text",
            source="ollama",
            runtime_id="hub-llm-ollama",
            repo_id=tag_ref,
            name=tag_ref,
            weight_bytes=w_bytes,
            param_billions=pb,
            quant=quant,
        )
        w_gb = fit["weight_gb"]
        is_sel = tag_ref.lower() == full_current.lower()
        tag_part = tag_ref.split(":", 1)[1] if ":" in tag_ref else "latest"
        variants.append(
            {
                "variant_id": tag_ref,
                "label": f"{tag_part} · {quant.upper()} · {w_gb:.2f} GB",
                "quant": quant,
                "filename": None,
                "file_url": None,
                "weight_bytes": w_bytes,
                "weight_gb": w_gb,
                "base_model": None,
                "is_default": is_sel,
                "recommended_gpu": fit["recommended_gpu"],
                "t4_status": fit["t4_status"],
                "l4_status": fit["l4_status"],
                "fits_gpus": fit["fits_gpus"],
            }
        )

    variants.sort(key=lambda v: (0 if v["is_default"] else 1, v["weight_gb"] or 999.0, v["variant_id"]))
    return variants[:16]


def _extract_civitai_variants(
    item: Dict[str, Any],
    *,
    chosen_version_id: Optional[str] = None,
    is_lora: bool = False,
) -> List[Dict[str, Any]]:
    """Build per-version / per-precision variant descriptors from Civitai `modelVersions`."""
    mid = str(item.get("id") or "")
    name = str(item.get("name") or f"Civitai #{mid}")
    versions = item.get("modelVersions") or []
    if not isinstance(versions, list):
        return []

    variants: List[Dict[str, Any]] = []
    for v_idx, ver in enumerate(versions[:16]):
        if not isinstance(ver, dict):
            continue
        vid = str(ver.get("id") or "")
        if not vid:
            continue
        v_name = str(ver.get("name") or f"v{v_idx + 1}").strip()
        base_model = str(ver.get("baseModel") or "").strip()
        v_files = [f for f in (ver.get("files") or []) if isinstance(f, dict)]
        st_files = [
            f for f in v_files if str(f.get("name") or "").lower().endswith((".safetensors", ".ckpt"))
        ] or v_files[:1]

        for f_idx, f_obj in enumerate(st_files[:3]):
            fname = str(f_obj.get("name") or f"version_{vid}.safetensors")
            sz_kb = float(f_obj.get("sizeKB") or 0.0)
            w_bytes = int(sz_kb * 1024) if sz_kb > 0 else None
            meta = f_obj.get("metadata") if isinstance(f_obj.get("metadata"), dict) else {}
            fp_hint = str(meta.get("fp") or "").strip().lower()
            quant = (
                fp_hint
                if fp_hint in ("fp16", "fp8", "bf16", "fp32")
                else (detect_precision_from_name(fname, source="civitai") or "fp16")
            )
            file_url = str(f_obj.get("downloadUrl") or ver.get("downloadUrl") or "").strip() or None
            is_primary_file = bool(f_obj.get("primary")) or f_idx == 0
            variant_id = vid if is_primary_file else f"{vid}:{f_obj.get('id') or f_idx}"

            fit = _score_variant_fit(
                modality="image",
                source="civitai",
                runtime_id="hub-image-diffusers",
                repo_id=mid,
                name=f"{name} {v_name}",
                weight_bytes=w_bytes,
                param_billions=None,
                quant=quant,
                base_model=base_model,
                is_lora=is_lora,
            )
            w_gb = round(w_bytes / (1024**3), 2) if (w_bytes and w_bytes > 0) else fit["weight_gb"]
            is_sel = bool(
                (chosen_version_id and str(chosen_version_id) in (variant_id, vid) and is_primary_file)
                or (not chosen_version_id and v_idx == 0 and is_primary_file)
            )
            bm_tag = f" · {base_model}" if base_model else ""
            variants.append(
                {
                    "variant_id": variant_id,
                    "label": f"{v_name} ({quant.upper()}{bm_tag}) · {w_gb:.2f} GB",
                    "quant": quant,
                    "filename": fname,
                    "file_url": file_url,
                    "weight_bytes": w_bytes,
                    "weight_gb": w_gb,
                    "base_model": base_model or None,
                    "is_default": is_sel,
                    "recommended_gpu": fit["recommended_gpu"],
                    "t4_status": fit["t4_status"],
                    "l4_status": fit["l4_status"],
                    "fits_gpus": fit["fits_gpus"],
                }
            )

    if variants and not any(v["is_default"] for v in variants):
        variants[0]["is_default"] = True
    return variants[:20]


def _build_card(
    *,
    source: str,
    repo_id: str,
    name: str,
    author: str = "",
    description: str = "",
    pipeline_tag: str = "",
    architecture: str = "",
    tags: Optional[List[str]] = None,
    gated: bool = False,
    has_token: bool = False,
    downloads: int = 0,
    likes: int = 0,
    param_billions: Optional[float] = None,
    weight_bytes: Optional[int] = None,
    precision: str = "auto",
    is_gguf: bool = False,
    is_single_file: bool = False,
    is_lora: bool = False,
    base_model: Optional[str] = None,
    base_model_repo: Optional[str] = None,
    file_url: Optional[str] = None,
    gguf_filename: Optional[str] = None,
    files: Optional[List[Dict[str, Any]]] = None,
    variants: Optional[List[Dict[str, Any]]] = None,
    selected_variant_id: Optional[str] = None,
    url: str = "",
    preview_url: Optional[str] = None,
    updated_at: Optional[str] = None,
    selected_gpu: Optional[str] = None,
    offload_mode: str = "auto",
    context_length: int = 8192,
    max_resolution: Optional[int] = None,
    max_frames: int = 49,
) -> Dict[str, Any]:
    """Assemble a canonical Hub model card enriched with classification, variants & VRAM pre-flight estimate."""
    file_paths = [str(f.get("path") or "") for f in (files or [])]
    cls = classify_model(
        source=source,
        repo_id=repo_id,
        name=name,
        pipeline_tag=pipeline_tag,
        tags=tags,
        files=file_paths,
        base_model=base_model or "",
        is_gguf=is_gguf,
    )
    modality = cls["modality"]
    runtime_id = cls["runtime_id"]
    backend_type = cls["backend_type"]
    default_port = cls["default_port"]
    eff_is_gguf = bool(is_gguf or cls["is_gguf"])

    # Detect HF/ModelScope image LoRA repos automatically
    tag_lows = {str(t).lower() for t in (tags or [])}
    eff_is_lora = bool(
        is_lora
        or (
            modality == "image"
            and (
                "lora" in tag_lows
                or any("pytorch_lora_weights" in p.lower() for p in file_paths)
            )
        )
    )

    eff_params = param_billions if (param_billions and param_billions > 0) else parse_param_billions(f"{repo_id} {name}")
    detected_prec = (
        precision
        if precision and precision != "auto"
        else (
            detect_precision_from_name(
                f"{repo_id} {name} {gguf_filename or ''}",
                source=source,
                is_gguf=eff_is_gguf,
            )
            or ("q4_k_m" if eff_is_gguf else "auto")
        )
    )

    vram_est = estimate_model_vram(
        modality=modality,
        repo_id=repo_id,
        name=name,
        weight_bytes=weight_bytes,
        param_billions=eff_params,
        precision=detected_prec,
        offload_mode=offload_mode,
        context_length=context_length,
        max_resolution=max_resolution,
        max_frames=max_frames,
        selected_gpu=selected_gpu,
        architecture=architecture or base_model or "",
        source=source,
        runtime_id=runtime_id,
        gated=bool(gated),
        requires_token=bool(gated),
        has_token=bool(has_token),
        is_lora=eff_is_lora,
        base_model=base_model,
        base_model_repo=base_model_repo,
        variant_filename=gguf_filename or selected_variant_id,
    )

    matrix_by_gpu = {row["gpu_id"]: row for row in vram_est["gpu_matrix"]}
    r_plan = vram_est.get("resource_plan") or {}
    vram_summary = {
        "weights_gb": vram_est["weights_gb"],
        "total_full_gb": vram_est["total_full_gb"],
        "total_offload_gb": vram_est["total_offload_gb"],
        "effective_vram_gb": vram_est["effective_vram_gb"],
        "disk_required_gb": vram_est["disk_required_gb"],
        "disk_status": r_plan.get("disk_status", "safe"),
        "disk_utilization_pct": r_plan.get("disk_utilization_pct", 0.0),
        "estimated_download_sec": r_plan.get("estimated_download_sec", 0),
        "estimated_cold_start_min": r_plan.get("estimated_cold_start_min", 2.0),
        "cu_per_hr": r_plan.get("cu_per_hr", 0.0),
        "precision_effective": vram_est["precision_effective"],
        "recommended_gpu": vram_est["recommended_gpu"],
        "recommended_quant": vram_est["recommended_quant"],
        "t4_status": matrix_by_gpu.get("T4", {}).get("status", "blocked"),
        "l4_status": matrix_by_gpu.get("L4", {}).get("status", "blocked"),
        "a100_status": matrix_by_gpu.get("A100", {}).get("status", "blocked"),
        "h100_status": matrix_by_gpu.get("H100", {}).get("status", "blocked"),
        "g4_status": matrix_by_gpu.get("G4", {}).get("status", "blocked"),
    }

    # Build a clean served_model_name for OpenAI `/v1/models`
    if source == "civitai":
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", (name or repo_id).strip()).strip("-").lower()
        served_name = f"civitai/{slug or repo_id}"
    else:
        served_name = repo_id

    variant_list = list(variants or [])
    eff_selected_var = selected_variant_id
    if not eff_selected_var and variant_list:
        def_v = next((v for v in variant_list if v.get("is_default")), variant_list[0])
        eff_selected_var = def_v.get("variant_id")

    return {
        "id": f"{source}:{repo_id}",
        "source": source,
        "repo_id": repo_id,
        "name": name or repo_id,
        "author": author or (repo_id.split("/")[0] if "/" in repo_id else source),
        "description": (description or "").strip()[:360],
        "modality": modality,
        "runtime_id": runtime_id,
        "backend_type": backend_type,
        "default_port": default_port,
        "served_model_name": served_name,
        "pipeline_tag": pipeline_tag,
        "architecture": architecture or base_model or "",
        "tags": list(tags or [])[:12],
        "gated": bool(gated),
        "requires_token": bool(gated),
        "downloads": int(downloads or 0),
        "likes": int(likes or 0),
        "param_billions": vram_est["param_billions"],
        "weight_bytes": int(weight_bytes) if (weight_bytes and weight_bytes > 0) else None,
        "weight_gb": round(weight_bytes / (1024**3), 2) if (weight_bytes and weight_bytes > 0) else vram_est["weights_gb"],
        "precision": vram_est["precision_effective"],
        "is_gguf": eff_is_gguf,
        "is_single_file": bool(is_single_file),
        "is_lora": eff_is_lora,
        "base_model": base_model,
        "base_model_repo": base_model_repo,
        "suggested_base_models": list(vram_est.get("suggested_base_models") or []),
        "file_url": file_url,
        "gguf_filename": gguf_filename,
        "files": list(files or [])[:24],
        "variants": variant_list,
        "selected_variant_id": eff_selected_var,
        "url": url,
        "preview_url": preview_url,
        "updated_at": updated_at,
        "vram_estimate": vram_est,
        "vram_summary": vram_summary,
        "resource_plan": r_plan,
        "compatibility": vram_est["compatibility"],
    }


def _matches_query(card_dict: Dict[str, Any], query: str, modality: str) -> bool:
    if modality and modality != "all" and card_dict.get("modality") != modality:
        return False
    if not query:
        return True
    tokens = [t for t in re.split(r"[\s/_-]+", query.lower()) if t]
    hay = " ".join(
        [
            str(card_dict.get("repo_id") or ""),
            str(card_dict.get("name") or ""),
            str(card_dict.get("author") or ""),
            str(card_dict.get("description") or ""),
            str(card_dict.get("base_model") or ""),
            " ".join(str(t) for t in (card_dict.get("tags") or [])),
        ]
    ).lower()
    return all(tok in hay for tok in tokens)


# ---------------------------------------------------------------------------
# Curated Fallback Cards (used when a site is unreachable and nothing better is cached)
# ---------------------------------------------------------------------------


def _hf_fallback_cards(query: str, modality: str, limit: int) -> List[Dict[str, Any]]:
    cards = [
        _build_card(
            source="huggingface",
            repo_id=item["repo_id"],
            name=item["name"],
            author=item["author"],
            description=item["description"],
            pipeline_tag=item["pipeline_tag"],
            tags=item["tags"],
            gated=item.get("gated", False),
            downloads=item["downloads"],
            likes=item["likes"],
            param_billions=item["param_billions"],
            weight_bytes=item["weight_bytes"],
            url=f"https://huggingface.co/{item['repo_id']}",
        )
        for item in _HF_FALLBACK_CATALOG
    ]
    return [c for c in cards if _matches_query(c, query, modality)][:limit]


def _modelscope_fallback_cards(query: str, modality: str, limit: int) -> List[Dict[str, Any]]:
    cards = [
        _build_card(
            source="modelscope",
            repo_id=item["repo_id"],
            name=item["name"],
            author=item["author"],
            description=item["description"],
            pipeline_tag=item["pipeline_tag"],
            tags=item["tags"],
            downloads=item["downloads"],
            likes=item["likes"],
            param_billions=item["param_billions"],
            weight_bytes=item["weight_bytes"],
            url=f"https://modelscope.cn/models/{item['repo_id']}",
        )
        for item in _MODELSCOPE_FALLBACK_CATALOG
    ]
    return [c for c in cards if _matches_query(c, query, modality)][:limit]


def _civitai_fallback_cards(query: str, modality: str, limit: int) -> List[Dict[str, Any]]:
    if modality == "text":
        return []
    cards = [
        _build_card(
            source="civitai",
            repo_id=item["repo_id"],
            name=item["name"],
            author=item["author"],
            description=item["description"],
            pipeline_tag=item.get("pipeline_tag", "text-to-image"),
            base_model=item["base_model"],
            tags=item["tags"],
            downloads=item["downloads"],
            likes=item["likes"],
            weight_bytes=item["weight_bytes"],
            is_single_file=not item["is_lora"],
            is_lora=item["is_lora"],
            file_url=item["file_url"],
            url=f"https://civitai.com/models/{item['repo_id']}",
        )
        for item in _CIVITAI_FALLBACK_CATALOG
    ]
    return [c for c in cards if _matches_query(c, query, modality)][:limit]


def _ollama_curated_cards(query: str, modality: str) -> List[Dict[str, Any]]:
    if modality in ("image", "video"):
        return []
    cards: List[Dict[str, Any]] = []
    for item in OLLAMA_CURATED_CATALOG:
        card = _build_card(
            source="ollama",
            repo_id=item["repo_id"],
            name=item["name"],
            author=item["author"],
            description=item["description"],
            pipeline_tag="text-generation",
            tags=item["tags"],
            downloads=item["downloads"],
            likes=item["likes"],
            param_billions=item["param_billions"],
            weight_bytes=item["weight_bytes"],
            precision="q4_k_m",
            is_gguf=True,
            url=f"https://ollama.com/library/{item['repo_id'].split(':')[0]}",
        )
        if _matches_query(card, query, modality):
            cards.append(card)
    return cards


def _site_fallback_cards(site: str, query: str, modality: str, limit: int) -> List[Dict[str, Any]]:
    if site == "huggingface":
        return _hf_fallback_cards(query, modality, limit)
    if site == "modelscope":
        return _modelscope_fallback_cards(query, modality, limit)
    if site == "civitai":
        return _civitai_fallback_cards(query, modality, limit)
    return _ollama_curated_cards(query, modality)[:limit]


# ---------------------------------------------------------------------------
# ModelHubService
# ---------------------------------------------------------------------------

# Per-site circuit breaker: after this many consecutive failed fetches (each already retried), skip the
# site for a cool-down that doubles per further failure, so a blocked host doesn't stall every search.
_SITE_BREAKER_THRESHOLD = 2
_SITE_BREAKER_BASE_SEC = 30.0
_SITE_BREAKER_MAX_SEC = 300.0

# ModelScope task names per Hub modality (multiple values are OR-ed by the dolphin search API).
_MODELSCOPE_TASK_FILTERS: Dict[str, Tuple[str, ...]] = {
    "text": ("text-generation", "image-text-to-text"),
    "image": ("text-to-image-synthesis", "image-to-image"),
    "video": ("text-to-video-synthesis", "image-to-video"),
}
_MODELSCOPE_GENERATIVE_TASKS: Tuple[str, ...] = tuple(
    task for tasks in _MODELSCOPE_TASK_FILTERS.values() for task in tasks
)


class ModelHubService:
    """Async multi-site open-source Model Hub client with TTL caching and graceful isolation.

    Search results are cached per site, and only when the live fetch succeeded: a site that failed is
    retried on the next search instead of being pinned to its curated fallback for the whole TTL. When a
    live fetch fails, the last good result for the same query (up to `stale_ttl_sec` old) is served and
    marked `stale`. Each site gets `site_deadline_sec` per search; a slower fetch keeps running in the
    background (shared by identical concurrent searches) and fills the cache for the next request.
    """

    def __init__(
        self,
        *,
        cache_ttl_sec: int = 300,
        max_cache_entries: int = 256,
        stale_ttl_sec: int = 6 * 3600,
        site_deadline_sec: float = 12.0,
    ) -> None:
        self._cache_ttl = max(10, int(cache_ttl_sec))
        self._max_entries = max(32, int(max_cache_entries))
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._stale_ttl = max(self._cache_ttl, int(stale_ttl_sec))
        self._site_deadline = max(0.05, float(site_deadline_sec))
        self._site_results: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._site_page_meta: Dict[str, Dict[str, Any]] = {}
        self._hf_next_urls: Dict[Tuple[str, str, str, int], str] = {}
        self._civitai_cursors: Dict[Tuple[str, str, str, int], str] = {}
        self._ollama_library_cache: Optional[Tuple[float, List[Dict[str, Any]]]] = None
        self._inflight: Dict[str, Tuple[Any, "asyncio.Task[Any]"]] = {}
        self._site_failures: Dict[str, int] = {}
        self._site_open_until: Dict[str, float] = {}

    def clear_cache(self) -> None:
        self._cache.clear()
        self._site_results.clear()
        self._site_page_meta.clear()
        self._hf_next_urls.clear()
        self._civitai_cursors.clear()
        self._ollama_library_cache = None
        self._site_failures.clear()
        self._site_open_until.clear()

    # ------------------------------------------------------------------
    # Per-site search result cache, single-flight fetches & circuit breaker
    # ------------------------------------------------------------------

    def _site_result_get(self, key: str, max_age: float) -> Optional[Tuple[float, List[Dict[str, Any]]]]:
        entry = self._site_results.get(key)
        if entry is None:
            return None
        if time.monotonic() - entry[0] > max_age:
            if max_age >= self._stale_ttl:
                self._site_results.pop(key, None)
            return None
        return entry

    def _site_result_set(self, key: str, items: List[Dict[str, Any]]) -> None:
        if key not in self._site_results and len(self._site_results) >= self._max_entries:
            oldest = sorted(self._site_results.items(), key=lambda kv: kv[1][0])[: max(1, self._max_entries // 4)]
            for k, _ in oldest:
                self._site_results.pop(k, None)
        self._site_results[key] = (time.monotonic(), list(items))

    def _site_breaker_remaining(self, site: str) -> float:
        return max(0.0, self._site_open_until.get(site, 0.0) - time.monotonic())

    def _record_site_outcome(self, site: str, ok: bool) -> None:
        if ok:
            self._site_failures.pop(site, None)
            self._site_open_until.pop(site, None)
            return
        failures = self._site_failures.get(site, 0) + 1
        self._site_failures[site] = failures
        if failures >= _SITE_BREAKER_THRESHOLD:
            cool_down = min(
                _SITE_BREAKER_MAX_SEC,
                _SITE_BREAKER_BASE_SEC * (2 ** (failures - _SITE_BREAKER_THRESHOLD)),
            )
            self._site_open_until[site] = time.monotonic() + cool_down

    def _site_fetch_task(self, key: str, site: str, start_fetch: Any) -> "asyncio.Task[Any]":
        """Start (or join) the live fetch for `key`, so identical concurrent searches share one request."""
        loop = asyncio.get_running_loop()
        entry = self._inflight.get(key)
        if entry is not None and entry[0] is loop and not entry[1].done():
            return entry[1]

        async def _fetch_and_record() -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
            try:
                items, fb, err = await start_fetch()
            except Exception:
                self._record_site_outcome(site, False)
                raise
            ok = (not fb) and err is None
            if ok:
                self._site_result_set(key, items)
            self._record_site_outcome(site, ok)
            return items, fb, err

        task = loop.create_task(_fetch_and_record())
        self._inflight[key] = (loop, task)

        def _forget(done: "asyncio.Task[Any]") -> None:
            current = self._inflight.get(key)
            if current is not None and current[1] is done:
                self._inflight.pop(key, None)
            if not done.cancelled():
                done.exception()  # mark retrieved: failures are reported through the awaiting search

        task.add_done_callback(_forget)
        return task

    def _cache_get(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if not entry:
            return None
        expires_at, val = entry
        if time.monotonic() >= expires_at:
            self._cache.pop(key, None)
            return None
        return val

    def _cache_set(self, key: str, val: Any) -> None:
        if len(self._cache) >= self._max_entries:
            oldest = sorted(self._cache.items(), key=lambda kv: kv[1][0])[: max(1, self._max_entries // 4)]
            for k, _ in oldest:
                self._cache.pop(k, None)
        self._cache[key] = (time.monotonic() + self._cache_ttl, val)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def search_models(
        self,
        *,
        q: str = "",
        source: str = "all",
        modality: str = "all",
        fits_gpu: Optional[str] = None,
        limit: int = 48,
        page: int = 1,
        sort: str = "popular",
        refresh: bool = False,
    ) -> Dict[str, Any]:
        """Search across one or all 4 open-source model hubs with pagination & GPU budget filtering.

        `refresh=True` skips the fresh cache and the per-site circuit breaker (the console's refresh
        button), so a site that just recovered shows live results immediately.
        """
        query = (q or "").strip()
        src_clean = (source or "all").strip().lower()
        mod_clean = (modality or "all").strip().lower()
        if mod_clean not in ("all", "text", "image", "video"):
            mod_clean = "all"
        raw_fits = (fits_gpu or "").strip().upper()
        fits_gpu_clean: Optional[str] = raw_fits if raw_fits in ("T4", "L4", "A100", "H100", "G4") else None
        eff_limit = max(1, min(200, int(limit or 48)))
        eff_page = max(1, min(20, int(page or 1)))
        sort_clean = (sort or "popular").strip().lower()
        upstream_sort = "likes" if sort_clean == "likes" else "popular"

        def _site_unsupported_note(site: str) -> Optional[str]:
            if site == "civitai" and mod_clean == "text":
                return "Civitai 专注图像与视频模型"
            if site == "ollama" and mod_clean in ("image", "video"):
                return "Ollama 模型库专注文本 LLM"
            return None

        if src_clean == "all":
            target_sources = list(HUB_SOURCES)
            active_count = max(1, sum(1 for s in target_sources if _site_unsupported_note(s) is None))
            per_site_limit = max(12, min(60, (eff_limit + active_count - 1) // active_count + 4))
        elif src_clean in HUB_SOURCES:
            target_sources = [src_clean]
            per_site_limit = eff_limit
        else:
            target_sources = list(HUB_SOURCES)
            active_count = max(1, sum(1 for s in target_sources if _site_unsupported_note(s) is None))
            per_site_limit = max(12, (eff_limit + active_count - 1) // active_count + 4)

        # Fetch a generous reusable pool per site so tab switches (all -> single site) deliver a full 48-card page!
        pool_limit = min(96, max(per_site_limit * 2 if fits_gpu_clean else per_site_limit, 48))

        def _card_fits_gpu(card: Dict[str, Any], target_gpu: str) -> bool:
            matrix = (card.get("vram_estimate") or {}).get("gpu_matrix") or []
            for row in matrix:
                if str(row.get("gpu_id") or "").upper() == target_gpu:
                    return bool(row.get("can_deploy"))
            return False

        def _start_fetch(site: str, cache_key: str) -> Any:
            if site == "huggingface":
                return self._search_huggingface(query, mod_clean, pool_limit, upstream_sort, page=eff_page, meta_key=cache_key)
            if site == "modelscope":
                return self._search_modelscope(query, mod_clean, pool_limit, upstream_sort, page=eff_page, meta_key=cache_key)
            if site == "civitai":
                return self._search_civitai(query, mod_clean, pool_limit, upstream_sort, page=eff_page, meta_key=cache_key)
            return self._search_ollama(query, mod_clean, pool_limit, page=eff_page, meta_key=cache_key, refresh=refresh)

        async def _run_site(site: str) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
            t0 = time.perf_counter()
            unsup_note = _site_unsupported_note(site)
            if unsup_note is not None:
                return site, [], {
                    "ok": True,
                    "count": 0,
                    "latency_ms": 0,
                    "fallback": False,
                    "error": None,
                    "cached": False,
                    "stale": False,
                    "pending": False,
                    "unsupported_modality": True,
                    "note": unsup_note,
                    "has_more": False,
                }

            key = f"site|{site}|{query.lower()}|{mod_clean}|{upstream_sort}|p{eff_page}"

            def _status(items: List[Dict[str, Any]], **meta: Any) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
                if fits_gpu_clean:
                    picked = [c for c in items if _card_fits_gpu(c, fits_gpu_clean)][:per_site_limit]
                else:
                    picked = list(items[:per_site_limit])
                page_meta = self._site_page_meta.get(key) or {}
                has_more = bool(page_meta.get("has_more")) or (len(items) > len(picked) and not fits_gpu_clean)
                status: Dict[str, Any] = {
                    "ok": False,
                    "count": len(picked),
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "fallback": False,
                    "error": None,
                    "cached": False,
                    "stale": False,
                    "pending": False,
                    "has_more": has_more,
                }
                if page_meta.get("total_available"):
                    status["total_available"] = int(page_meta["total_available"])
                status.update(meta)
                return site, picked, status

            def _degraded(
                error: str,
                *,
                fallback_items: Optional[List[Dict[str, Any]]] = None,
                pending: bool = False,
            ) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
                # Prefer the last good live result for this exact query over the curated catalog.
                stale = self._site_result_get(key, self._stale_ttl)
                if stale is not None:
                    age_sec = int(time.monotonic() - stale[0])
                    return _status(stale[1], stale=True, stale_age_sec=age_sec, error=error, pending=pending)
                if fallback_items is None:
                    fallback_items = _site_fallback_cards(site, query, mod_clean, pool_limit) if eff_page == 1 else []
                elif eff_page > 1:
                    fallback_items = []
                return _status(fallback_items, fallback=True, error=error, pending=pending, has_more=False)

            if not refresh:
                fresh = self._site_result_get(key, self._cache_ttl)
                if fresh is not None:
                    return _status(fresh[1], ok=True, cached=True)
                cool_down = self._site_breaker_remaining(site)
                if cool_down > 0:
                    return _degraded(
                        f"该站点最近连续请求失败，已暂停实时请求约 {int(cool_down) + 1}s（点击刷新可立即重试）"
                    )

            try:
                task = self._site_fetch_task(key, site, lambda: _start_fetch(site, key))
                items, fb, err = await asyncio.wait_for(asyncio.shield(task), timeout=self._site_deadline)
            except asyncio.TimeoutError:
                return _degraded(
                    f"站点响应超过 {self._site_deadline:g}s，仍在后台加载，稍后自动刷新即可看到实时结果",
                    pending=True,
                )
            except Exception as exc:
                return _degraded(_format_exc(exc, 200))
            if fb or err is not None:
                return _degraded(err or "unknown error", fallback_items=items)
            return _status(items, ok=True)

        raw_results = await asyncio.gather(*(_run_site(s) for s in target_sources), return_exceptions=True)

        sources_status: Dict[str, Dict[str, Any]] = {}
        buckets: List[List[Dict[str, Any]]] = []
        for entry in raw_results:
            if isinstance(entry, Exception):
                continue
            site, items, meta = entry
            sources_status[site] = meta
            if items:
                buckets.append(items)

        # Interleave results across sites when source=="all" so all 4 hubs appear above the fold.
        merged: List[Dict[str, Any]] = []
        seen_ids = set()
        if len(buckets) > 1:
            max_len = max(len(b) for b in buckets)
            for idx in range(max_len):
                for b in buckets:
                    if idx < len(b):
                        card = b[idx]
                        if card["id"] not in seen_ids:
                            seen_ids.add(card["id"])
                            merged.append(card)
                            if len(merged) >= eff_limit:
                                break
                if len(merged) >= eff_limit:
                    break
        elif buckets:
            for card in buckets[0]:
                if card["id"] not in seen_ids:
                    seen_ids.add(card["id"])
                    merged.append(card)
                    if len(merged) >= eff_limit:
                        break

        if sort_clean == "likes":
            merged.sort(key=lambda c: int(c.get("likes") or 0), reverse=True)
        elif sort_clean == "vram_asc":
            merged.sort(key=lambda c: float(c.get("vram_summary", {}).get("effective_vram_gb") or 999.0))

        any_has_more = any(
            bool(st.get("has_more")) and not st.get("unsupported_modality")
            for st in sources_status.values()
        )

        payload = {
            "query": query,
            "source": src_clean,
            "modality": mod_clean,
            "fits_gpu": fits_gpu_clean,
            "sort": sort_clean,
            "page": eff_page,
            "limit": eff_limit,
            "total": len(merged),
            "has_more": any_has_more,
            "items": merged,
            "sources": sources_status,
        }
        return payload

    async def inspect_model(
        self,
        query_or_url: str,
        *,
        source: Optional[str] = None,
        precision: str = "auto",
        quantization: Optional[str] = None,
        offload_mode: str = "auto",
        context_length: int = 8192,
        max_resolution: Optional[int] = None,
        max_frames: int = 49,
        selected_gpu: Optional[str] = None,
        token: Optional[str] = None,
        variant_id: Optional[str] = None,
        base_model_repo: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Inspect any model URL or repo ID across the 4 hubs and return full metadata, variants & VRAM matrix."""
        resolved_src, repo_id, extras = parse_model_reference(query_or_url, source=source)
        req_variant = (variant_id or "").strip() or None

        # Normalize variant_id into source-specific target selector before fetching
        if req_variant:
            if resolved_src == "ollama":
                base_name = repo_id.split(":", 1)[0]
                repo_id = req_variant if ":" in req_variant else f"{base_name}:{req_variant}"
            elif resolved_src == "civitai":
                extras["version_id"] = req_variant
            else:
                extras["filename"] = req_variant

        cache_key = f"inspect_raw|{resolved_src}|{repo_id}|{extras.get('version_id', '')}|{extras.get('filename', '')}"
        raw_meta = self._cache_get(cache_key)
        live_error: Optional[str] = None
        partial_meta = False

        if raw_meta is None:
            try:
                if resolved_src == "huggingface":
                    raw_meta = await self._inspect_huggingface(
                        repo_id,
                        preferred_filename=extras.get("filename"),
                        token=token,
                    )
                elif resolved_src == "modelscope":
                    raw_meta = await self._inspect_modelscope(
                        repo_id,
                        preferred_filename=extras.get("filename"),
                        token=token,
                    )
                elif resolved_src == "civitai":
                    raw_meta = await self._inspect_civitai(
                        repo_id,
                        version_id=extras.get("version_id"),
                        file_url=extras.get("file_url"),
                        token=token,
                    )
                else:
                    raw_meta = await self._inspect_ollama(repo_id)
                raw_meta = dict(raw_meta)
                partial_meta = bool(raw_meta.pop("_partial", False))
                if not partial_meta:
                    self._cache_set(cache_key, raw_meta)
            except Exception as exc:
                live_error = _format_exc(exc, 240)
                raw_meta = self._fallback_inspect_meta(resolved_src, repo_id, extras)

        # Apply explicit variant_id overrides from raw_meta["variants"] if present
        variants_list = [dict(v) for v in (raw_meta.get("variants") or []) if isinstance(v, dict)]
        chosen_variant: Optional[Dict[str, Any]] = None
        if variants_list:
            if req_variant:
                for v in variants_list:
                    vid = str(v.get("variant_id") or "")
                    vfn = str(v.get("filename") or "")
                    if req_variant.lower() in (vid.lower(), vfn.lower()) or vid.split(":", 1)[0] == req_variant:
                        chosen_variant = v
                        break
            if chosen_variant is None:
                chosen_variant = next((v for v in variants_list if v.get("is_default")), variants_list[0])
            for v in variants_list:
                v["is_default"] = bool(chosen_variant is not None and v.get("variant_id") == chosen_variant.get("variant_id"))

        eff_weight_bytes = raw_meta.get("weight_bytes")
        eff_file_url = raw_meta.get("file_url") or extras.get("file_url")
        eff_gguf_fname = raw_meta.get("gguf_filename") or extras.get("filename")
        eff_base_model = raw_meta.get("base_model")
        eff_prec = quantization if (quantization and quantization != "auto") else precision
        eff_selected_var = chosen_variant.get("variant_id") if chosen_variant else req_variant

        if chosen_variant is not None and req_variant is not None:
            if chosen_variant.get("weight_bytes"):
                eff_weight_bytes = int(chosen_variant["weight_bytes"])
            if chosen_variant.get("file_url"):
                eff_file_url = chosen_variant["file_url"]
            if chosen_variant.get("filename") and str(chosen_variant["filename"]).lower().endswith(".gguf"):
                eff_gguf_fname = chosen_variant["filename"]
            if chosen_variant.get("base_model"):
                eff_base_model = chosen_variant["base_model"]
            if (not eff_prec or eff_prec == "auto") and chosen_variant.get("quant"):
                eff_prec = str(chosen_variant["quant"])

        card = _build_card(
            source=resolved_src,
            repo_id=str(raw_meta.get("repo_id") or repo_id),
            name=str(raw_meta.get("name") or repo_id),
            author=str(raw_meta.get("author") or ""),
            description=str(raw_meta.get("description") or ""),
            pipeline_tag=str(raw_meta.get("pipeline_tag") or ""),
            architecture=str(raw_meta.get("architecture") or ""),
            tags=list(raw_meta.get("tags") or []),
            gated=bool(raw_meta.get("gated", False)),
            has_token=bool(token and token.strip()),
            downloads=int(raw_meta.get("downloads") or 0),
            likes=int(raw_meta.get("likes") or 0),
            param_billions=raw_meta.get("param_billions"),
            weight_bytes=eff_weight_bytes,
            precision=eff_prec or "auto",
            is_gguf=bool(raw_meta.get("is_gguf", False)),
            is_single_file=bool(raw_meta.get("is_single_file", False)),
            is_lora=bool(raw_meta.get("is_lora", False)),
            base_model=eff_base_model,
            base_model_repo=(base_model_repo or "").strip() or None,
            file_url=eff_file_url,
            gguf_filename=eff_gguf_fname,
            files=list(raw_meta.get("files") or []),
            variants=variants_list,
            selected_variant_id=eff_selected_var,
            url=str(raw_meta.get("url") or ""),
            preview_url=raw_meta.get("preview_url"),
            updated_at=raw_meta.get("updated_at"),
            selected_gpu=selected_gpu,
            offload_mode=offload_mode,
            context_length=context_length,
            max_resolution=max_resolution,
            max_frames=max_frames,
        )
        if live_error:
            card["inspect_warning"] = f"远端元数据拉取受限，已基于名称与启发式规则估算：{live_error}"
        elif partial_meta:
            card["inspect_warning"] = "模型文件列表暂时获取失败，权重大小按启发式估算；稍后重新检查即可获得精确值。"
        return card

    # ------------------------------------------------------------------
    # Hugging Face Connector
    # ------------------------------------------------------------------

    async def _search_huggingface(
        self,
        query: str,
        modality: str,
        limit: int,
        sort: str,
        *,
        page: int = 1,
        meta_key: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        base_url = "https://huggingface.co/api/models"
        cursor_key = (query.lower(), modality, sort, page)
        next_cursor_key = (query.lower(), modality, sort, page + 1)

        if page > 1:
            saved_url = self._hf_next_urls.get(cursor_key)
            if not saved_url:
                if meta_key:
                    self._site_page_meta[meta_key] = {"has_more": False}
                return [], False, None
            req_url = saved_url
            params_arg: Any = None
        else:
            # Lightweight `expand[]` (~50 KB / ~0.6-1.5s for 100 models vs 6 MB / 23s with `full=true`).
            # Default empty browse uses `trendingScore` (64+ deployable LLM/Image/Video models per 100 rows
            # vs ~20 with raw `downloads` which is dominated by embeddings/classifiers).
            if not query and modality == "all":
                req_limit = min(max(limit * 2, 100), 150)
                hf_sort = "likes" if sort == "likes" else "trendingScore"
            else:
                req_limit = min(max(limit, 60), 100)
                hf_sort = "likes" if sort == "likes" else "downloads"

            params_list: List[Tuple[str, str]] = [
                ("limit", str(req_limit)),
                ("direction", "-1"),
                ("sort", hf_sort),
            ]
            for field in _HF_EXPAND_FIELDS:
                params_list.append(("expand[]", field))
            if query:
                params_list.append(("search", query))
            if modality == "text":
                params_list.append(("filter", "text-generation"))
            elif modality == "image":
                params_list.append(("filter", "text-to-image"))
            elif modality == "video":
                params_list.append(("filter", "text-to-video"))
            req_url = base_url
            params_arg = params_list

        try:
            async with _hub_client(req_url, timeout=12.0) as client:
                resp = await client.get(req_url, params=params_arg)
                resp.raise_for_status()
                rows = resp.json()
            if not isinstance(rows, list):
                raise RuntimeError("Unexpected Hugging Face response shape")

            next_url = _parse_link_next(resp.headers.get("link"))
            if next_url:
                self._hf_next_urls[next_cursor_key] = next_url
            if meta_key:
                self._site_page_meta[meta_key] = {"has_more": bool(next_url)}

            cards: List[Dict[str, Any]] = []
            for item in rows:
                if not isinstance(item, dict):
                    continue
                rid = str(item.get("id") or item.get("modelId") or "").strip()
                if not rid:
                    continue
                ptag = str(item.get("pipeline_tag") or "").strip()
                tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
                # On default browse (empty query, all modalities), keep only generative LLM/Image/Video repos
                if not query and modality == "all":
                    rid_low = rid.lower()
                    if (
                        ptag.lower() not in _HF_DEFAULT_GENERATIVE_TAGS
                        or "coreml" in rid_low
                        or "whisperkit" in rid_low
                    ):
                        continue
                st_info = item.get("safetensors")
                param_b: Optional[float] = None
                if isinstance(st_info, dict) and st_info.get("total"):
                    try:
                        param_b = round(float(st_info["total"]) / 1e9, 3)
                    except (TypeError, ValueError):
                        param_b = None
                siblings = item.get("siblings") or []
                w_bytes, w_files, gguf_fname, is_gguf, is_single = _select_weight_bytes_from_files(
                    siblings if isinstance(siblings, list) else []
                )
                card = _build_card(
                    source="huggingface",
                    repo_id=rid,
                    name=rid.split("/")[-1],
                    author=rid.split("/")[0] if "/" in rid else "huggingface",
                    description=f"Hugging Face · {ptag or 'open-source model'}",
                    pipeline_tag=ptag,
                    tags=tags,
                    gated=bool(item.get("gated", False)),
                    downloads=int(item.get("downloads") or 0),
                    likes=int(item.get("likes") or 0),
                    param_billions=param_b,
                    weight_bytes=w_bytes,
                    is_gguf=is_gguf,
                    is_single_file=is_single,
                    gguf_filename=gguf_fname,
                    files=w_files,
                    url=f"https://huggingface.co/{rid}",
                    updated_at=item.get("lastModified"),
                )
                if modality != "all" and card["modality"] != modality:
                    continue
                cards.append(card)
                if len(cards) >= limit:
                    break
            return cards, False, None
        except Exception as exc:
            return (_hf_fallback_cards(query, modality, limit) if page == 1 else []), True, _format_exc(exc, 180)

    async def _inspect_huggingface(
        self,
        repo_id: str,
        *,
        preferred_filename: Optional[str] = None,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_id = repo_id.strip().strip("/")
        url = f"https://huggingface.co/api/models/{clean_id}"
        headers = {"Authorization": f"Bearer {token.strip()}"} if (token and token.strip()) else None
        async with _hub_client(url, headers=headers, timeout=10.0) as client:
            resp = await client.get(url, params={"blobs": "true"})
            resp.raise_for_status()
            data = resp.json()

        if not isinstance(data, dict):
            raise RuntimeError("Invalid HF inspect payload")

        siblings = data.get("siblings") or []
        w_bytes, w_files, gguf_fname, is_gguf, is_single = _select_weight_bytes_from_files(
            siblings if isinstance(siblings, list) else [],
            preferred_filename=preferred_filename,
        )
        st_info = data.get("safetensors")
        param_b: Optional[float] = None
        if isinstance(st_info, dict) and st_info.get("total"):
            try:
                param_b = round(float(st_info["total"]) / 1e9, 3)
            except (TypeError, ValueError):
                param_b = None

        cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
        archs = cfg.get("architectures") if isinstance(cfg.get("architectures"), list) else []
        arch_str = str(archs[0]) if archs else str(cfg.get("model_type") or "")
        ptag = str(data.get("pipeline_tag") or "").strip()
        tags = [str(t) for t in (data.get("tags") or []) if isinstance(t, str)]
        file_url: Optional[str] = None
        if is_single and w_files:
            file_url = f"https://huggingface.co/{clean_id}/resolve/main/{w_files[0]['path']}"
        elif is_gguf and gguf_fname:
            file_url = f"https://huggingface.co/{clean_id}/resolve/main/{gguf_fname}"

        variants: List[Dict[str, Any]] = []
        if is_gguf and isinstance(siblings, list):
            variants = _extract_gguf_variants(
                siblings,
                source="huggingface",
                repo_id=clean_id,
                name=clean_id.split("/")[-1],
                selected_filename=gguf_fname,
            )

        return {
            "repo_id": clean_id,
            "name": clean_id.split("/")[-1],
            "author": clean_id.split("/")[0] if "/" in clean_id else "huggingface",
            "description": f"Hugging Face · {ptag or arch_str or 'open-source repository'}",
            "pipeline_tag": ptag,
            "architecture": arch_str,
            "tags": tags,
            "gated": bool(data.get("gated", False)),
            "downloads": int(data.get("downloads") or 0),
            "likes": int(data.get("likes") or 0),
            "param_billions": param_b,
            "weight_bytes": w_bytes,
            "is_gguf": is_gguf,
            "is_single_file": is_single,
            "gguf_filename": gguf_fname,
            "file_url": file_url,
            "files": w_files,
            "variants": variants,
            "url": f"https://huggingface.co/{clean_id}",
            "updated_at": data.get("lastModified"),
        }

    # ------------------------------------------------------------------
    # ModelScope Connector
    # ------------------------------------------------------------------

    async def _search_modelscope(
        self,
        query: str,
        modality: str,
        limit: int,
        sort: str,
        *,
        page: int = 1,
        meta_key: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        url = "https://modelscope.cn/api/v1/dolphin/models"
        page_size = min(max(limit, 36), 48)
        eff_page = max(1, int(page))
        payload: Dict[str, Any] = {
            "PageSize": page_size,
            "PageNumber": eff_page,
            "SortBy": "Default",
            "Target": "",
            "SingleCriterion": [],
            "Name": query,
        }
        # Filter by task on the server: filtering one unfiltered page client-side left image/video
        # searches with 0-1 results. Default browse sticks to the generative tasks the Hub can deploy.
        task_filter = _MODELSCOPE_TASK_FILTERS.get(modality)
        if task_filter is None and modality == "all" and not query:
            task_filter = _MODELSCOPE_GENERATIVE_TASKS
        if task_filter:
            payload["Criterion"] = [
                {"category": "tasks", "predicate": "contains", "values": list(task_filter), "sub_values": []}
            ]
        try:
            async with _hub_client(
                url,
                headers={"Referer": "https://modelscope.cn/models"},
                timeout=10.0,
            ) as client:
                resp = await client.put(url, json=payload)
                if resp.status_code >= 400:
                    # Secondary GET endpoint fallback
                    resp = await client.get(
                        "https://modelscope.cn/api/v1/models",
                        params={"Name": query, "PageSize": page_size, "PageNumber": eff_page},
                    )
                resp.raise_for_status()
                body = resp.json()

            data_obj = body.get("Data") if isinstance(body, dict) else None
            models_raw = []
            total_count = 0
            if isinstance(data_obj, dict):
                model_obj = data_obj.get("Model") if isinstance(data_obj.get("Model"), dict) else {}
                models_raw = model_obj.get("Models") or data_obj.get("Models") or []
                total_count = int(model_obj.get("TotalCount") or data_obj.get("TotalCount") or 0)
            elif isinstance(data_obj, list):
                models_raw = data_obj

            if not isinstance(models_raw, list) or (not models_raw and not query and eff_page == 1):
                raise RuntimeError("ModelScope returned empty/shifted catalog schema")

            if meta_key:
                has_more = (
                    (eff_page * page_size < total_count)
                    if total_count > 0
                    else (len(models_raw) >= page_size)
                )
                self._site_page_meta[meta_key] = {
                    "has_more": bool(has_more),
                    "total_available": total_count or None,
                }

            cards: List[Dict[str, Any]] = []
            for item in models_raw:
                if not isinstance(item, dict):
                    continue
                path_owner = str(item.get("Path") or item.get("Namespace") or "").strip()
                m_name = str(item.get("Name") or "").strip()
                rid = f"{path_owner}/{m_name}" if (path_owner and m_name) else (m_name or path_owner)
                if not rid or "/" not in rid:
                    continue
                chinese_name = str(item.get("ChineseName") or "").strip()
                desc = str(item.get("Description") or chinese_name or "ModelScope 魔搭开源模型").strip()
                tasks = item.get("Tasks") or []
                ptag = ""
                tags: List[str] = ["modelscope"]
                if isinstance(tasks, list):
                    for t in tasks:
                        if isinstance(t, dict) and t.get("Name"):
                            tname = str(t["Name"]).lower()
                            tags.append(tname)
                            if not ptag:
                                ptag = tname
                        elif isinstance(t, str):
                            tags.append(t.lower())
                            if not ptag:
                                ptag = t.lower()
                # Normalize ModelScope task names
                if "text-to-video" in ptag or "video" in ptag:
                    ptag = "text-to-video"
                elif "text-to-image" in ptag or "image-generation" in ptag:
                    ptag = "text-to-image"
                elif "text-generation" in ptag or "chat" in ptag:
                    ptag = "text-generation"

                card = _build_card(
                    source="modelscope",
                    repo_id=rid,
                    name=chinese_name or m_name,
                    author=path_owner,
                    description=desc,
                    pipeline_tag=ptag,
                    tags=tags,
                    downloads=int(item.get("Downloads") or 0),
                    likes=int(item.get("Stars") or item.get("Likes") or 0),
                    url=f"https://modelscope.cn/models/{rid}",
                )
                if modality != "all" and card["modality"] != modality:
                    continue
                cards.append(card)
                if len(cards) >= limit:
                    break
            return cards, False, None
        except Exception as exc:
            filtered = _modelscope_fallback_cards(query, modality, limit) if eff_page == 1 else []
            return filtered, True, _format_exc(exc, 180)

    async def _inspect_modelscope(
        self,
        repo_id: str,
        *,
        preferred_filename: Optional[str] = None,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_id = repo_id.strip().strip("/")
        url = f"https://modelscope.cn/api/v1/models/{clean_id}"
        headers = {"Authorization": f"Bearer {token.strip()}"} if (token and token.strip()) else None
        async with _hub_client(url, headers=headers, timeout=9.0) as client:
            r_meta = await client.get(url)
            r_meta.raise_for_status()
            meta_body = r_meta.json()
            data = meta_body.get("Data") if isinstance(meta_body, dict) else {}
            if not isinstance(data, dict):
                data = {}

            files_list: List[Dict[str, Any]] = []
            # A transient failure here (timeout, 429/5xx after retries) must not be cached for the whole
            # TTL: the weights would silently read as unknown and VRAM estimates would flip between views.
            files_partial = True
            try:
                r_files = await client.get(
                    f"{url}/repo/files",
                    params={"Revision": "master", "Recursive": "True"},
                )
                if r_files.status_code == 200:
                    f_body = r_files.json()
                    f_data = f_body.get("Data") if isinstance(f_body, dict) else {}
                    raw_files = f_data.get("Files") if isinstance(f_data, dict) else []
                    if isinstance(raw_files, list):
                        for entry in raw_files:
                            if isinstance(entry, dict) and entry.get("Type") != "tree":
                                files_list.append(
                                    {
                                        "path": entry.get("Path") or entry.get("Name") or "",
                                        "size": int(entry.get("Size") or 0),
                                    }
                                )
                    files_partial = False
                elif r_files.status_code in (401, 403, 404):
                    files_partial = False  # deterministic answer (private/gated/missing), fine to cache
            except Exception:
                pass

        w_bytes, w_files, gguf_fname, is_gguf, is_single = _select_weight_bytes_from_files(
            files_list,
            preferred_filename=preferred_filename,
        )
        tasks = data.get("Tasks") or []
        ptag = ""
        tags = ["modelscope"]
        if isinstance(tasks, list):
            for t in tasks:
                if isinstance(t, dict) and t.get("Name"):
                    tlow = str(t["Name"]).lower()
                    tags.append(tlow)
                    if not ptag:
                        ptag = tlow

        archs = data.get("Architectures") if isinstance(data.get("Architectures"), list) else []
        arch_str = str(archs[0]) if archs else ""
        variants: List[Dict[str, Any]] = []
        if is_gguf and files_list:
            variants = _extract_gguf_variants(
                files_list,
                source="modelscope",
                repo_id=clean_id,
                name=str(data.get("ChineseName") or data.get("Name") or clean_id.split("/")[-1]),
                selected_filename=gguf_fname,
            )

        return {
            "repo_id": clean_id,
            "name": str(data.get("ChineseName") or data.get("Name") or clean_id.split("/")[-1]),
            "author": clean_id.split("/")[0] if "/" in clean_id else "modelscope",
            "description": str(data.get("Description") or "ModelScope 魔搭开源模型"),
            "pipeline_tag": ptag,
            "architecture": arch_str,
            "tags": tags,
            "downloads": int(data.get("Downloads") or 0),
            "likes": int(data.get("Stars") or 0),
            "weight_bytes": w_bytes,
            "is_gguf": is_gguf,
            "is_single_file": is_single,
            "gguf_filename": gguf_fname,
            "files": w_files,
            "variants": variants,
            "url": f"https://modelscope.cn/models/{clean_id}",
            "_partial": files_partial,
        }

    # ------------------------------------------------------------------
    # Civitai Connector
    # ------------------------------------------------------------------

    def _parse_civitai_model_obj(
        self,
        item: Dict[str, Any],
        *,
        target_version_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        mid = str(item.get("id") or "").strip()
        if not mid:
            return None
        mtype = str(item.get("type") or "Checkpoint")
        is_lora = mtype.upper() in ("LORA", "LOCON", "DORA")
        versions = item.get("modelVersions") or []
        chosen_ver: Optional[Dict[str, Any]] = None
        target_vid_base = str(target_version_id or "").split(":", 1)[0] if target_version_id else ""
        if isinstance(versions, list) and versions:
            if target_vid_base:
                for v in versions:
                    if isinstance(v, dict) and str(v.get("id") or "") == target_vid_base:
                        chosen_ver = v
                        break
            if chosen_ver is None:
                chosen_ver = versions[0] if isinstance(versions[0], dict) else None

        variants = _extract_civitai_variants(
            item,
            chosen_version_id=target_version_id or (str(chosen_ver.get("id")) if isinstance(chosen_ver, dict) and chosen_ver.get("id") else None),
            is_lora=is_lora,
        )

        base_model = str((chosen_ver or {}).get("baseModel") or "")
        file_url: Optional[str] = None
        weight_bytes: Optional[int] = None
        w_files: List[Dict[str, Any]] = []
        if isinstance(chosen_ver, dict):
            v_files = chosen_ver.get("files") or []
            primary_file = None
            for f in v_files:
                if not isinstance(f, dict):
                    continue
                fname = str(f.get("name") or "")
                sz_kb = float(f.get("sizeKB") or 0.0)
                sz_bytes = int(sz_kb * 1024)
                w_files.append(
                    {
                        "path": fname,
                        "size": sz_bytes,
                        "ext": "." + fname.rsplit(".", 1)[-1].lower() if "." in fname else "",
                    }
                )
                if f.get("primary") or (primary_file is None and fname.lower().endswith(".safetensors")):
                    primary_file = f
            if primary_file is None and v_files and isinstance(v_files[0], dict):
                primary_file = v_files[0]
            if isinstance(primary_file, dict):
                sz_kb = float(primary_file.get("sizeKB") or 0.0)
                if sz_kb > 0:
                    weight_bytes = int(sz_kb * 1024)
                file_url = primary_file.get("downloadUrl") or chosen_ver.get("downloadUrl")
            else:
                file_url = chosen_ver.get("downloadUrl")

        preview_url: Optional[str] = None
        if isinstance(chosen_ver, dict):
            for img in (chosen_ver.get("images") or []):
                if not isinstance(img, dict):
                    continue
                nsfw_lvl = int(img.get("nsfwLevel") or 1)
                if img.get("nsfw") in (True, "X", "Mature") or nsfw_lvl > 2:
                    continue
                if img.get("url"):
                    preview_url = str(img["url"])
                    break

        stats = item.get("stats") if isinstance(item.get("stats"), dict) else {}
        creator = item.get("creator") if isinstance(item.get("creator"), dict) else {}
        tags = ["civitai", mtype.lower()] + [
            str(t) for t in (item.get("tags") or []) if isinstance(t, str)
        ][:8]
        if base_model:
            tags.append(base_model.lower())

        raw_desc = str(item.get("description") or "")
        clean_desc = re.sub(r"<[^>]+>", " ", raw_desc)
        clean_desc = re.sub(r"\s+", " ", clean_desc).strip()

        base_low = base_model.lower()
        name_low = str(item.get("name") or "").lower()
        is_video_civitai = any(
            tok in base_low or tok in name_low
            for tok in ("wan video", "wan2", "hunyuan video", "ltxv", "ltx-video", "cogvideo", "mochi", "svd")
        )

        return {
            "repo_id": mid,
            "name": str(item.get("name") or f"Civitai #{mid}"),
            "author": str(creator.get("username") or "civitai"),
            "description": clean_desc or f"Civitai {mtype} ({base_model or 'SDXL'})",
            "pipeline_tag": "text-to-video" if is_video_civitai else "text-to-image",
            "architecture": base_model,
            "base_model": base_model,
            "tags": tags,
            "downloads": int(stats.get("downloadCount") or 0),
            "likes": int(stats.get("thumbsUpCount") or stats.get("favoriteCount") or 0),
            "weight_bytes": weight_bytes,
            "is_single_file": not is_lora,
            "is_lora": is_lora,
            "file_url": file_url,
            "files": w_files,
            "variants": variants,
            "url": f"https://civitai.com/models/{mid}",
            "preview_url": preview_url,
        }

    async def _search_civitai(
        self,
        query: str,
        modality: str,
        limit: int,
        sort: str,
        *,
        page: int = 1,
        meta_key: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        if modality == "text":
            return [], False, None

        url = "https://civitai.com/api/v1/models"
        eff_page = max(1, int(page))
        cursor_key = (query.lower(), modality, sort, eff_page)
        next_cursor_key = (query.lower(), modality, sort, eff_page + 1)

        if eff_page > 1 and cursor_key not in self._civitai_cursors:
            if meta_key:
                self._site_page_meta[meta_key] = {"has_more": False}
            return [], False, None

        # `primaryFileOnly=true` + `period=Month` on default browse turns 50s AllTime scans into ~2s HTTP 200!
        civitai_limit = min(max(limit, 20), 30)
        params: Dict[str, Any] = {
            "limit": civitai_limit,
            "nsfw": "false",
            "primaryFileOnly": "true",
            "sort": "Highest Rated" if sort == "likes" else "Most Downloaded",
        }
        if query:
            params["query"] = query
        elif modality == "video":
            params["query"] = "wan"
        else:
            params["types"] = "Checkpoint"
            params["period"] = "Month"

        if eff_page > 1:
            params["cursor"] = self._civitai_cursors[cursor_key]

        try:
            async with _hub_client(url, timeout=14.0) as client:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                body = resp.json()

            items_raw = body.get("items") if isinstance(body, dict) else []
            if not isinstance(items_raw, list):
                raise RuntimeError("Unexpected Civitai response format")

            meta_obj = body.get("metadata") if isinstance(body, dict) and isinstance(body.get("metadata"), dict) else {}
            next_cursor = str(meta_obj.get("nextCursor") or "").strip() or None
            if next_cursor:
                self._civitai_cursors[next_cursor_key] = next_cursor
            if meta_key:
                self._site_page_meta[meta_key] = {"has_more": bool(next_cursor)}

            cards: List[Dict[str, Any]] = []
            for item in items_raw:
                if not isinstance(item, dict) or item.get("nsfw") is True:
                    continue
                parsed = self._parse_civitai_model_obj(item)
                if not parsed:
                    continue
                card = _build_card(source="civitai", **parsed)
                if modality != "all" and card["modality"] != modality:
                    continue
                cards.append(card)
                if len(cards) >= limit:
                    break
            return cards, False, None
        except Exception as exc:
            return (_civitai_fallback_cards(query, modality, limit) if eff_page == 1 else []), True, _format_exc(exc, 180)

    async def _inspect_civitai(
        self,
        repo_id: str,
        *,
        version_id: Optional[str] = None,
        file_url: Optional[str] = None,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        headers = {"Authorization": f"Bearer {token.strip()}"} if (token and token.strip()) else None
        if repo_id.startswith("version:") or (version_id and not repo_id.isdigit()):
            vid = version_id or repo_id.split(":", 1)[1]
            v_url = f"https://civitai.com/api/v1/model-versions/{vid}"
            async with _hub_client(v_url, headers=headers, timeout=15.0) as client:
                r_ver = await client.get(v_url)
                r_ver.raise_for_status()
                v_data = r_ver.json()
            model_id = str(v_data.get("modelId") or "")
            if model_id.isdigit():
                repo_id = model_id
                version_id = vid
            else:
                v_files = v_data.get("files") or []
                sz = int(float(v_files[0].get("sizeKB") or 0) * 1024) if v_files else None
                return {
                    "repo_id": f"version:{vid}",
                    "name": str(v_data.get("name") or f"Civitai Version #{vid}"),
                    "author": "civitai",
                    "description": f"Civitai Checkpoint ({v_data.get('baseModel') or 'SDXL'})",
                    "pipeline_tag": "text-to-image",
                    "base_model": str(v_data.get("baseModel") or "SDXL 1.0"),
                    "weight_bytes": sz,
                    "is_single_file": True,
                    "file_url": file_url or v_data.get("downloadUrl"),
                    "url": f"https://civitai.com/api/download/models/{vid}",
                }

        url = f"https://civitai.com/api/v1/models/{repo_id}"
        async with _hub_client(url, headers=headers, timeout=15.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            body = resp.json()

        parsed = self._parse_civitai_model_obj(body, target_version_id=version_id)
        if not parsed:
            raise RuntimeError(f"Unable to parse Civitai model {repo_id}")
        if file_url and not parsed.get("file_url"):
            parsed["file_url"] = file_url
        return parsed

    # ------------------------------------------------------------------
    # Ollama Connector
    # ------------------------------------------------------------------

    async def _get_ollama_live_library(self, *, refresh: bool = False) -> List[Dict[str, Any]]:
        """Fetch & cache the full official Ollama library index (250+ live models); non-fatal on outage."""
        now = time.monotonic()
        if not refresh and self._ollama_library_cache is not None:
            fetched_at, cached_rows = self._ollama_library_cache
            if now - fetched_at < 1800:
                return cached_rows

        library_url = "https://ollama.com/library"
        try:
            async with _hub_client(
                library_url,
                headers={"Accept": "text/html,application/xhtml+xml"},
                timeout=8.0,
            ) as client:
                resp = await client.get(library_url, params={"sort": "popular"})
                if resp.status_code == 200:
                    parsed = _parse_ollama_library_html(resp.text)
                    if parsed:
                        self._ollama_library_cache = (now, parsed)
                        return parsed
        except Exception:
            pass
        if self._ollama_library_cache is not None:
            return self._ollama_library_cache[1]
        return []

    async def _search_ollama(
        self,
        query: str,
        modality: str,
        limit: int,
        *,
        page: int = 1,
        meta_key: Optional[str] = None,
        refresh: bool = False,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        if modality in ("image", "video"):
            return [], False, None

        eff_page = max(1, int(page))
        cards: List[Dict[str, Any]] = _ollama_curated_cards(query, modality)
        seen_repos = {str(c["repo_id"]).split(":")[0].lower() for c in cards}

        # Enrich with the full 250+ live official Ollama library catalog (cached 30 min)
        live_rows = await self._get_ollama_live_library(refresh=refresh and eff_page == 1)
        for row in live_rows:
            slug_low = str(row.get("slug") or "").lower()
            if not slug_low or slug_low in seen_repos:
                continue
            card = _build_card(
                source="ollama",
                repo_id=str(row["repo_id"]),
                name=str(row["name"]),
                author=str(row.get("author") or "Ollama Library"),
                description=str(row.get("description") or f"Ollama 官方模型库 · {row['name']}"),
                pipeline_tag="text-generation",
                tags=list(row.get("tags") or ["ollama", "gguf"]),
                downloads=int(row.get("downloads") or 0),
                likes=int(row.get("likes") or 0),
                param_billions=row.get("param_billions"),
                precision="q4_k_m",
                is_gguf=True,
                url=f"https://ollama.com/library/{row['slug']}",
            )
            if _matches_query(card, query, modality):
                seen_repos.add(slug_low)
                cards.append(card)

        # If user searched for a community model not in curated or official library, also query ollama.com/search
        live_err: Optional[str] = None
        if query and eff_page == 1 and len(cards) < limit:
            search_url = "https://ollama.com/search"
            try:
                async with _hub_client(
                    search_url,
                    headers={"Accept": "text/html,application/xhtml+xml"},
                    timeout=7.0,
                ) as client:
                    resp = await client.get(search_url, params={"q": query})
                    if resp.status_code == 200:
                        slugs = re.findall(r'href="/library/([a-zA-Z0-9._-]+)"', resp.text)
                        for slug in dict.fromkeys(slugs):
                            if slug.lower() in seen_repos:
                                continue
                            seen_repos.add(slug.lower())
                            tag = f"{slug}:latest"
                            cards.append(
                                _build_card(
                                    source="ollama",
                                    repo_id=tag,
                                    name=slug,
                                    author="Ollama Library",
                                    description=f"Ollama 官方模型库 · {slug}（默认 Q4_K_M 量化）",
                                    pipeline_tag="text-generation",
                                    tags=["ollama", "gguf", slug.lower()],
                                    precision="q4_k_m",
                                    is_gguf=True,
                                    url=f"https://ollama.com/library/{slug}",
                                )
                            )
                            if len(cards) >= limit:
                                break
            except Exception as exc:
                live_err = _format_exc(exc, 160)

        page_stride = 48
        start = (eff_page - 1) * page_stride
        page_slice = cards[start : start + max(limit, page_stride)]
        if meta_key:
            self._site_page_meta[meta_key] = {
                "has_more": (start + len(page_slice)) < len(cards),
                "total_available": len(cards),
            }

        return page_slice[:limit], bool(live_err and not page_slice and eff_page == 1), (live_err if not page_slice and eff_page == 1 else None)

    async def _inspect_ollama(self, repo_id: str) -> Dict[str, Any]:
        clean = repo_id.strip()
        if ":" in clean:
            model_name, tag = clean.split(":", 1)
        else:
            model_name, tag = clean, "latest"
        full_ref = f"{model_name}:{tag}"

        # Check curated catalog first for rich description/likes
        curated = next(
            (c for c in OLLAMA_CURATED_CATALOG if c["repo_id"].lower() == full_ref.lower()),
            None,
        )

        # Fetch exact OCI manifest layer sizes from registry.ollama.ai
        weight_bytes: Optional[int] = curated["weight_bytes"] if curated else None
        namespace = model_name if "/" in model_name else f"library/{model_name}"
        manifest_url = f"https://registry.ollama.ai/v2/{namespace}/manifests/{tag}"
        try:
            async with _hub_client(
                manifest_url,
                headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
                timeout=8.0,
            ) as client:
                resp = await client.get(manifest_url)
                if resp.status_code == 200:
                    manifest = resp.json()
                    layers = manifest.get("layers") or []
                    model_bytes = 0
                    all_bytes = 0
                    for layer in layers:
                        if not isinstance(layer, dict):
                            continue
                        sz = int(layer.get("size") or 0)
                        all_bytes += sz
                        media = str(layer.get("mediaType") or "").lower()
                        if "model" in media or "projector" in media:
                            model_bytes += sz
                    exact = model_bytes or all_bytes
                    if exact > 0:
                        weight_bytes = exact
        except Exception:
            if curated is None:
                raise

        # Best-effort live tag discovery from ollama.com/library/<name>/tags (non-fatal)
        live_tags: List[Tuple[str, Optional[int]]] = []
        if "/" not in model_name:
            tags_url = f"https://ollama.com/library/{model_name}/tags"
            try:
                async with _hub_client(
                    tags_url,
                    headers={"Accept": "text/html,application/xhtml+xml"},
                    timeout=5.0,
                ) as client:
                    r_tags = await client.get(tags_url)
                    if r_tags.status_code == 200:
                        pattern = re.compile(
                            rf"/library/{re.escape(model_name)}:([a-zA-Z0-9._-]+)",
                            re.IGNORECASE,
                        )
                        found_tags = list(dict.fromkeys(pattern.findall(r_tags.text)))
                        # Prioritize concise size/quant tags (e.g. 3b, 4b, 7b, 8b, 14b, 32b, q4_k_m, q8_0)
                        for t_slug in found_tags[:12]:
                            live_tags.append((f"{model_name}:{t_slug}", None))
            except Exception:
                pass

        variants = _extract_ollama_variants(
            model_name,
            tag,
            current_weight_bytes=weight_bytes,
            live_tags=live_tags,
        )

        return {
            "repo_id": full_ref,
            "name": curated["name"] if curated else full_ref,
            "author": curated["author"] if curated else "Ollama Library",
            "description": (
                curated["description"]
                if curated
                else f"Ollama Registry 模型 · {full_ref}（自动拉取并封装 OpenAI Bearer 代理）"
            ),
            "pipeline_tag": "text-generation",
            "tags": list(curated["tags"]) if curated else ["ollama", "gguf", model_name.lower()],
            "downloads": curated["downloads"] if curated else 0,
            "likes": curated["likes"] if curated else 0,
            "param_billions": (curated["param_billions"] if curated else parse_param_billions(full_ref)),
            "weight_bytes": weight_bytes,
            "is_gguf": True,
            "variants": variants,
            "url": f"https://ollama.com/library/{model_name}",
        }

    # ------------------------------------------------------------------
    # Graceful Offline/Error Fallback Metadata
    # ------------------------------------------------------------------

    def _fallback_inspect_meta(
        self,
        source: str,
        repo_id: str,
        extras: Dict[str, Any],
    ) -> Dict[str, Any]:
        for catalog in (
            OLLAMA_CURATED_CATALOG if source == "ollama" else (),
            _HF_FALLBACK_CATALOG if source == "huggingface" else (),
            _MODELSCOPE_FALLBACK_CATALOG if source == "modelscope" else (),
            _CIVITAI_FALLBACK_CATALOG if source == "civitai" else (),
        ):
            for item in catalog:
                if str(item.get("repo_id") or "").lower() == repo_id.lower():
                    res = dict(item)
                    if source == "ollama":
                        m_name, m_tag = (repo_id.split(":", 1) if ":" in repo_id else (repo_id, "latest"))
                        res["variants"] = _extract_ollama_variants(
                            m_name,
                            m_tag,
                            current_weight_bytes=res.get("weight_bytes"),
                        )
                    elif source == "civitai" and res.get("file_url"):
                        w_bytes = res.get("weight_bytes")
                        fit = _score_variant_fit(
                            modality="image",
                            source="civitai",
                            runtime_id="hub-image-diffusers",
                            repo_id=repo_id,
                            name=str(res.get("name") or repo_id),
                            weight_bytes=w_bytes,
                            param_billions=None,
                            quant="fp16",
                            base_model=res.get("base_model"),
                            is_lora=bool(res.get("is_lora", False)),
                        )
                        w_gb = round(w_bytes / (1024**3), 2) if w_bytes else fit["weight_gb"]
                        res["variants"] = [
                            {
                                "variant_id": str(res["file_url"]).rstrip("/").split("/")[-1],
                                "label": f"Default (FP16 · {res.get('base_model') or 'SDXL'}) · {w_gb:.2f} GB",
                                "quant": "fp16",
                                "filename": f"{repo_id}.safetensors",
                                "file_url": res["file_url"],
                                "weight_bytes": w_bytes,
                                "weight_gb": w_gb,
                                "base_model": res.get("base_model"),
                                "is_default": True,
                                "recommended_gpu": fit["recommended_gpu"],
                                "t4_status": fit["t4_status"],
                                "l4_status": fit["l4_status"],
                                "fits_gpus": fit["fits_gpus"],
                            }
                        ]
                    return res

        fname = str(extras.get("filename") or "")
        is_gguf = source == "ollama" or "gguf" in f"{repo_id} {fname}".lower()
        base_url_map = {
            "huggingface": f"https://huggingface.co/{repo_id}",
            "modelscope": f"https://modelscope.cn/models/{repo_id}",
            "civitai": f"https://civitai.com/models/{repo_id}",
            "ollama": f"https://ollama.com/library/{repo_id.split(':')[0]}",
        }
        return {
            "repo_id": repo_id,
            "name": repo_id.split("/")[-1],
            "author": repo_id.split("/")[0] if "/" in repo_id else source,
            "description": f"{source} 模型 · {repo_id}",
            "pipeline_tag": "text-to-image" if source == "civitai" else "",
            "tags": [source],
            "param_billions": parse_param_billions(f"{repo_id} {fname}"),
            "weight_bytes": None,
            "is_gguf": is_gguf,
            "is_single_file": source == "civitai" or fname.lower().endswith((".safetensors", ".ckpt")),
            "file_url": extras.get("file_url"),
            "gguf_filename": fname if is_gguf and fname else None,
            "url": base_url_map.get(source, ""),
        }


_MODEL_HUB_SINGLETON: Optional[ModelHubService] = None


def get_model_hub() -> ModelHubService:
    """Return process-wide singleton `ModelHubService` instance."""
    global _MODEL_HUB_SINGLETON
    if _MODEL_HUB_SINGLETON is None:
        _MODEL_HUB_SINGLETON = ModelHubService()
    return _MODEL_HUB_SINGLETON
