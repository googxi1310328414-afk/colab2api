# Model Hub & VRAM Pre-Flight Guardrail Design Specification

- **Date:** 2026-11-29
- **Project:** Colab2API
- **Status:** Stage 0 Base Plan + Iterations 1, 2, 3 (Gen 3 of 3) Implemented
- **Target Surface:** Linux production servers (with clean Windows developer host compatibility)

---

## 1. Product Goal & Architectural Boundary

Provide a dedicated **开源模型广场 (Model Hub)** experience in Colab2API where operators can discover, inspect, VRAM-check, and one-click deploy open-source **Text (LLM)**, **Image**, and **Video** models from **Hugging Face**, **ModelScope (魔搭)**, **Civitai**, and **Ollama** directly onto Google Colab GPUs (`T4`, `L4`, `A100`, `H100`, `G4`).

### Strict Separation of Concerns
1. **Dedicated UI Surface:** `开源模型广场` (`#view-model-hub`) is a standalone sidebar entry under `控制台 · CONTROL`, completely decoupled from `配方市场` (`Recipe Studio`).
2. **Ephemeral Node Deployment:** Deploying from Model Hub creates an ephemeral `NodeRecord` directly via `ColabManager.create_node(...)` with Hub metadata and `vram_limits` persisted in `node.extra_config`. It **NEVER** mutates `RECIPES` or inserts rows into `custom_recipes`.
3. **Hard-Block Pre-Flight VRAM Guardrail:** Before provisioning any Colab GPU VM, both the UI and backend (`POST /admin/api/hub/deploy`) run deterministic VRAM estimation across Colab GPU tiers. Oversized combinations (`status == "blocked"`) are rejected with HTTP `400` (`code="vram_exceeded"`) unless the operator explicitly opts into `allow_vram_overflow=True`.

---

## 2. Stage 0: Base Plan Foundation Architecture

```mermaid
flowchart LR
    UI["Web Console: 开源模型广场 (#view-model-hub)"]
    API["Admin API: /admin/api/hub/{search,inspect,estimate,deploy}"]
    HUB["colab2api/model_hub.py (HF / ModelScope / Civitai / Ollama)"]
    VRAM["colab2api/vram_estimator.py (Matrix + Hard-Block Guardrail)"]
    RT["colab2api/hub_runtimes.py (4 Pure-ASCII Ephemeral Runtimes)"]
    CM["ColabManager + ColabEngine"]
    GW["Gateway Router + Comfy/HTTP Clients + Parameter Clamping"]

    UI --> API
    API --> HUB
    API --> VRAM
    HUB --> VRAM
    API --> CM
    CM --> RT
    CM --> GW
```

### 2.1 VRAM Estimator & Guardrail (`colab2api/vram_estimator.py`)
- **Colab Usable VRAM Baselines** (accounting for CUDA context & Colab driver reservation):
  - `T4`: 16 GB total / **15.0 GB** usable (Turing; FP16 preferred over BF16)
  - `L4`: 24 GB total / **22.0 GB** usable (`supports_high_mem=False`)
  - `A100`: 80 GB total / **79.0 GB** usable
  - `H100`: 80 GB total / **79.0 GB** usable (`supports_high_mem=False`)
  - `G4`: 96 GB total / **95.0 GB** usable (`supports_high_mem=False`)
  - `CPU`: 0 GB VRAM / 13 GB RAM
- **Estimation Pipeline (`estimate_model_vram`)**:
  - Parses parameter count (`7B`, `14B`, `32B`, `70B`, `8x7B`, `30B-A3B`, `1.5B`, `500M`) and/or uses exact `weight_bytes` (with precision rescaling when user switches target precision).
  - Computes `weights_gb`, `kv_or_activation_gb`, `overhead_gb`, `total_full_gb`, `model_offload_gb`, `sequential_offload_gb`, `total_offload_gb`, `effective_vram_gb`, and `disk_required_gb`.
  - Evaluates every Colab GPU tier into `gpu_matrix` with `status` in `safe | tight | offload_only | blocked`, `utilization_pct`, `headroom_gb`, `can_deploy`, `recommended_offload`, and concrete `safe_limits`.
  - Generates top-level `recommended_gpu`, `recommended_quant`, `selected_assessment`, `warnings`, and `safe_runtime_limits`.
- **Hard-Block Guardrail (`validate_vram_guardrail`)**:
  - Returns `(ok, error_message, details)`.
  - Blocks (`ok=False`) when selected GPU `status == "blocked"` and `not allow_vram_overflow`, providing actionable Chinese diagnostics + `recommended_gpu` + `recommended_quant`.

### 2.2 4-Site Open-Source Model Hub (`colab2api/model_hub.py`)
- **`ModelHubService` (`get_model_hub()`)**:
  - **Hugging Face (`huggingface`)**: Live `/api/models` search + `/api/models/{repo_id}?blobs=true` inspection. Avoids `.bin` vs `.safetensors` double-counting and selects the best single `.gguf` quant rather than summing all quant variants.
  - **ModelScope (`modelscope`)**: Live ModelScope search/detail/file inspection with resilient curated fallback if rate-limited or schema-shifted.
  - **Civitai (`civitai`)**: Live `/api/v1/models` and `/api/v1/models/{id}` checkpoint/LoRA search & inspection (`nsfw=false` default, `.safetensors` exact bytes, `baseModel`, download URL, preview image) with curated fallback.
  - **Ollama (`ollama`)**: Popular model catalog + live `ollama.com/search` + OCI registry manifest `registry.ollama.ai/v2/library/{name}/manifests/{tag}` exact byte inspection.
- **Arbitrary URL / Repo ID Parser (`parse_model_reference` / `inspect_model`)**: Accepts full URLs from all 4 platforms, prefixed IDs (`hf:`, `ms:`, `civitai:`, `ollama:`), bare `owner/repo`, and `model:tag`.
- **Auto Classification**: Maps every model to `(modality, runtime_id, backend_type, default_port)`:
  - Text (vLLM): `("text", "hub-llm-vllm", "openai_http", 8000)`
  - Text (Ollama / GGUF): `("text", "hub-llm-ollama", "openai_http", 8193)`
  - Image (Diffusers / Single-file): `("image", "hub-image-diffusers", "qwen_http", 8191)`
  - Video (Diffusers): `("video", "hub-video-diffusers", "video_http", 8192)`
- **Resilience**: `httpx.AsyncClient` respecting gateway proxy (`get_proxy_for_url`) with loopback bypass and short timeouts, plus:
  - transient-failure retries (`_RetryingHubClient`): timeouts, network/proxy errors, `429` (honoring `Retry-After`, capped) and `5xx`/Cloudflare `52x` get up to 3 attempts with jittered backoff; connect timeouts get a single retry;
  - per-site caching of **successful** live results only (5 min), so a failed site is retried on the next search instead of being pinned to its curated fallback; when a live fetch fails, the last good result for the same query (up to 6 h old) is served and flagged `stale`;
  - single-flight fetches (identical concurrent searches share one request), a 12 s per-site deadline after which the search answers with `pending` while the fetch finishes in the background and fills the cache, and a per-site circuit breaker (2 consecutive failures → 30 s cool-down, doubling up to 5 min);
  - `GET /admin/api/hub/search?refresh=1` (the console refresh button) bypasses the fresh cache and the breaker;
  - ModelScope modality filters are sent server-side (`Criterion` on `tasks`), and inspections whose file listing failed transiently are not cached;
  - per-site error isolation so 1 slow/unreachable site never breaks the other 3.

### 2.3 Ephemeral Hub Runtimes (`colab2api/hub_runtimes.py`)
All generated remote scripts are strictly **100% pure ASCII**, verified via `src.encode("ascii")` and `ast.parse(src)`, and preserve `recipes.py` production hardening (`HF_XET_HIGH_PERFORMANCE=1`, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, atomic `/tmp/cloudflared.<pid>` -> `mv -f`, bracket-safe `pkill -f '[x]...'`, 10s heartbeat `run()`, `0o600` token files, Colab native `torch` preservation, non-destructive tunnel refresh).

| Runtime ID | Backend Type | Port | Public URL File | Token File (`0o600`) | Capabilities |
|---|---|---|---|---|---|
| `hub-llm-vllm` | `openai_http` | `8000` | `/content/vllm_public_url.txt` | `/content/vllm_worker_token.txt` | HF/ModelScope LLM, vLLM `--max-model-len`, `--gpu-memory-utilization`, `--quantization`, `--enforce-eager` |
| `hub-llm-ollama` | `openai_http` | `8193` (proxies `:11434`) | `/content/ollama_public_url.txt` | `/content/ollama_worker_token.txt` | `ollama pull` + HF/ModelScope `.gguf` Modelfile import, FastAPI Bearer proxy + SSE streaming + `/system_stats` |
| `hub-image-diffusers` | `qwen_http` | `8191` | `/content/hub_image_public_url.txt` | `/content/hub_image_worker_token.txt` | Diffusers repo + Civitai/HF single-file `.safetensors` + LoRA, `/generate`, `/edit`, OOM offload downgrade |
| `hub-video-diffusers` | `video_http` | `8192` | `/content/hub_video_public_url.txt` | `/content/hub_video_worker_token.txt` | Wan2.1/2.2, CogVideoX, LTX-Video, HunyuanVideo, Mochi, async `/generate` -> `/jobs/{id}` -> `/result/{id}` + `/cancel/{id}` |

### 2.4 Admin API & Gateway Integration
- `GET /admin/api/hub/search` — Multi-site search with modality & site filters and per-site health status.
- `POST /admin/api/hub/inspect` — URL/repo inspection returning canonical metadata + VRAM matrix.
- `POST /admin/api/hub/estimate` — Low-latency interactive VRAM recalculation on parameter changes.
- `POST /admin/api/hub/deploy` — Enforces `validate_vram_guardrail(...)`, injects `safe_runtime_limits` into `extra_config["vram_limits"]`, creates ephemeral node, triggers deploy.
- Gateway clamps `width`/`height` (`qwen_http`, `video_http`) and `frames` (`video_http`) against `node.extra_config["vram_limits"]`.
- `colab_engine.py` probes all 4 Hub URL & token files during orphan session adoption.

---

## 3. Planned Expansive Iterations (Post-Stage 0)

### Iteration 1 (Gen 1 — Implemented): Smart Variant/Quant Picker, Deep Compatibility Pre-Flight, LoRA Base-Model Auto-Pairing & Dynamic VRAM Watermark Protection
- **Multi-Variant / Quantization Extractor (`model_hub.py`)**:
  - `inspect_model(..., variant_id=None, base_model_repo=None)` populates `variants: List[Dict]` on `HubModelCard` (`variant_id, label, quant, filename, file_url, weight_bytes, weight_gb, base_model, is_default, recommended_gpu, t4_status, l4_status, fits_gpus`) for HF/ModelScope GGUF repos, Ollama family tags, and Civitai `modelVersions`.
  - Selecting `variant_id` dynamically recalculates exact `weight_bytes`, `precision`, `file_url`, `gguf_filename`, and `vram_estimate`.
- **Deep Compatibility Pre-Flight (`vram_estimator.py`)**:
  - `check_model_compatibility(...)` runs inside `estimate_model_vram()` returning `compatibility: {level: "compatible"|"warning"|"incompatible", checks: [{code, status, title, detail, fix_hint, fix_action}], suggested_base_models}` covering:
    * `fp8_compute_cap` (FP8 requires sm_89+ `L4`/`H100`/`G4`; `fail` on `T4`, `warn` on `A100`).
    * `t4_bf16_auto_fp16` (`T4` sm_75 lacks native BF16; runtime auto-casts to `float16` / `--dtype half`).
    * `host_ram_offload` (hard-checks `weights_gb <= ram_gb * 0.80` for Colab RAM limits `T4=51GB, L4=53GB, A100/H100=167GB, G4=176GB`).
    * `gated_auth` (gated/token reminder).
    * `lora_base_model` (`fail` when `is_lora=True` without `base_model_repo`, with curated `suggested_base_models` for SDXL / Flux.1 / SD 1.5 / Pony / Illustrious / SD 3.5; VRAM estimator accounts for `base_model + LoRA`).
- **LoRA Stacking & T4 `float16` Auto-Safe Guard (`hub_runtimes.py`)**:
  - `hub-image-diffusers` pairs `base_model_repo` + LoRA weights with configurable `lora_scale` (default `0.85`, fused or scaled via `cross_attention_kwargs`).
  - `hub-image-diffusers`, `hub-video-diffusers`, and `hub-llm-vllm` detect `torch.cuda.get_device_capability(0)[0] < 8` (`sm_75`) and automatically enforce `torch.float16` / `--dtype half` (and drop `--quantization fp8` on T4).
- **Dynamic VRAM Watermark Protection (Gateway Integration & UI)**:
  - `vram_high_watermark_pct` (default `92.0`) on `GatewaySettings`, exposing `vram_utilization_pct` & `vram_watermark_alert` (`ok|high|critical`) and dynamically clamping effective node concurrency to `1` under high VRAM pressure.

### Iteration 2 (Gen 2 — Implemented): Disk/Download/CU Resource Planner, GPU-Budget Filtering, Persistent Bookmarks & History, MCP Hub Tools & Tri-Modal Playground
- **Disk Space, Cold-Start ETA & CU Cost Planner (`vram_estimator.py`)**:
  - `COLAB_DISK_USABLE_GB = 195.0` (`/content` local SSD baseline) + `compute_resource_plan(...)` attached to `estimate_model_vram()` as `resource_plan`: `disk_required_gb`, `colab_disk_usable_gb`, `disk_utilization_pct`, `disk_status` (`safe` <=75%, `tight` <=92%, `blocked` >92%), `estimated_download_sec`, `estimated_cold_start_min`, `target_gpu`, `cu_per_hr`, `estimated_cu_cold_start`, `estimated_cu_per_hour`, `estimated_cu_per_10min`.
  - Adds `disk_space` check into `compatibility["checks"]` (`pass`/`warn`/`fail`) and enforces disk-full blocking across `gpu_matrix` and `validate_vram_guardrail()` (`code="disk_exceeded"` unless `allow_vram_overflow=True`).
- **GPU Budget Filtering (`model_hub.py`)**:
  - `search_models(..., fits_gpu=None)` (`T4|L4|A100|H100|G4`) filters candidates strictly to `can_deploy == True` on that GPU tier and enriches every `HubModelCard.vram_summary` with `disk_status`, `disk_utilization_pct`, `estimated_cold_start_min`, `estimated_download_sec`, and `cu_per_hr`.
- **Persistent Hub Bookmarks & Deploy History + MCP 10-Tool Expansion + Tri-Modal Studio Playground (Integration & Frontend)**:
  - Independent `hub_bookmarks` SQLite table (0 pollution of `custom_recipes`), `/admin/api/hub/bookmarks` CRUD, 3 new MCP tools (`search_model_hub`, `estimate_model_vram`, `deploy_hub_model`), GPU budget chips, Bookmarks/Recent strip, Resource Plan panel in `#modalHubDeploy`, and LLM SSE Chat + `video_http` Video tabs in Studio Playground.

### Iteration 3 (Gen 3 — Implemented): Production Hardening, Self-Healing OOM Telemetry, Remote ENOSPC Guard, `HF_ENDPOINT` Mirror & Hot Safe-Limit Re-Apply
- **Remote Disk ENOSPC Pre-Check (`hub_runtimes.py`)**:
  - All 4 Hub download scripts (`hub-llm-vllm`, `hub-llm-ollama`, `hub-image-diffusers`, `hub-video-diffusers`) run `_check_disk_space_enospc(DISK_REQUIRED_GB)` via `shutil.disk_usage('/content')` before downloading or Drive-staging (skipped when already cached locally), failing fast with a Chinese `[ENOSPC]` error encoded strictly via pure-ASCII `ascii(...)` literals.
  - `disk_required_gb` is resolved automatically from `extra_config["disk_required_gb"]`, `extra_config["resource_plan"]["disk_required_gb"]`, or `extra_config["vram_estimate_summary"]["disk_required_gb"]`.
- **`HF_ENDPOINT` Mirror Acceleration (`hub_runtimes.py` & `GatewaySettings`)**:
  - `extra_config["hf_endpoint"]` (auto-prefixed with `https://` if scheme omitted, defaulted from `GatewaySettings.hf_endpoint`) is injected into `os.environ["HF_ENDPOINT"]` **before** importing `huggingface_hub` in all 4 download scripts and forwarded into all spawned worker process environments (`vLLM`, `Ollama` proxy, `Image`, `Video`).
- **Self-Healing Runtime OOM Telemetry & T4 SDXL Float16 Fix (`hub_runtimes.py`)**:
  - `hub-image-diffusers` (`:8191`) and `hub-video-diffusers` (`:8192`) track `oom_count`, `last_oom_at` (UTC ISO8601), `degraded_mode` (`bool`), `offload_mode`, and `active_limits`. On `torch.cuda.OutOfMemoryError`, workers escalate offload (`cuda -> model -> sequential`), shrink active resolution/frames caps by 25% (aligned to 16 / `4k+1`), run `gc.collect()` + `torch.cuda.empty_cache()`, record telemetry, and automatically retry.
  - `hub-llm-ollama` (`:8193`) tracks OOM upstream failures and exposes the same unified telemetry fields (`oom_count`, `last_oom_at`, `degraded_mode`, `offload_mode`, `active_limits`) on **both** `GET /health` and `GET /system_stats` across all Hub workers.
  - `hub-image-diffusers` ensures `vae.config.force_upcast=True` (without eager `pipe.upcast_vae()` at load time, preserving Diffusers' native `needs_upcasting` path so VAE + latents upcast together cleanly in `torch.float16` on Tesla T4 `sm_75`), passes smart `ignore_patterns` to HF `snapshot_download()` (skipping `.onnx`/`.onnx_data`, root checkpoint duplicates, and redundant fp32 siblings), auto-selects `variant="fp16"` when fp16 weights exist, and defaults `sdxl-turbo`/`sd-turbo`/`schnell` to `steps=4, guidance_scale=0.0`.
- **One-Click Safe-Limit Tightening & Hot Worker Restart (`vram_estimator.py` & `hub_runtimes.py`)**:
  - `apply_safer_vram_limits(extra_config, gpu_tier, modality, runtime_id) -> Dict` calculates strictly tighter anti-OOM limits per runtime family (`ollama`, `vllm`, `diffusers_image`, `diffusers_video`) with `tightened=True` and human-readable `changes`.
  - `get_hub_hot_restart_script(recipe_id, *, gpu_tier, extra_config, auth_token=None)` returns the pure-ASCII worker+tunnel hot-restart script so `POST /admin/api/nodes/{node_id}/apply-safe-limits` reapplies tighter limits on the **same** live Colab VM without re-installing packages or re-downloading weights.
- **Integration, Backup & Security Alignment (Integration / Frontend / QA)**:
  - `POST /admin/api/nodes/{node_id}/smoke-test` (tri-modal quick probe), `POST /admin/api/nodes/{node_id}/apply-safe-limits`, `GatewaySettings.hf_endpoint` + `config_io.py` export/import of `hub_bookmarks`, `hf_endpoint`, and `vram_high_watermark_pct`, OOM/Degraded pills & quick actions in Nodes/Hub UI, and full alignment with PR #1 local-host / admin-token security hardening.
