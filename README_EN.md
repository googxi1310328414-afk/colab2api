<div align="center">

# Colab2API

**Turn multiple Google Colab GPUs into one local AI gateway — deploy open-source models in one click.**

[![Release](https://img.shields.io/badge/Release-v3.1.0-0ea5e9?style=flat-square&logo=github)](https://github.com/googxi1310328414-afk/colab2api/releases)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Protocols](https://img.shields.io/badge/Protocols-OpenAI%20%2Fv1%20%C2%B7%20Gemini%20%2Fv1beta%20%C2%B7%20MCP%20%2Fmcp-10b981?style=flat-square)](#-one-line-multi-protocol-integration)
[![GPU Tiers](https://img.shields.io/badge/GPU-G4%2096GB%20%7C%20H100%20%7C%20A100%20%7C%20L4%20%7C%20T4-76b900?style=flat-square&logo=nvidia&logoColor=white)](#-visual-tour)
[![Deploy](https://img.shields.io/badge/Deploy-Docker%20%C2%B7%20Linux%20%C2%B7%20Windows-2496ed?style=flat-square&logo=docker&logoColor=white)](#-30-second-quick-start)
[![License](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](./LICENSE)

[简体中文](./README.md) · **English** · [Visual Tour](#-visual-tour) · [Quick Start](#-30-second-quick-start) · [Protocols](#-one-line-multi-protocol-integration)

<br/>

<img src="./docs/images/hero-en.jpg" alt="Colab2API Overview" width="100%" />

</div>

---

## ✨ Visual Tour

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/01-dashboard-dark.jpg" alt="Live Dashboard & 4 Zero-CDN Charts" width="100%" />
      <br/><strong>Live Overview &amp; 4 Zero-CDN Charts</strong><br/>Monitor 24h/7d traffic, latency, CU burn, and model mix offline with zero external assets.
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/02-model-hub.jpg" alt="4-Site Open-Source Model Hub" width="100%" />
      <br/><strong>4-Site Open-Source Model Hub</strong><br/>Browse Hugging Face, ModelScope, Civitai, and Ollama with pagination, URL inspection, and VRAM filters.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/03-vram-matrix.jpg" alt="5-GPU Anti-OOM VRAM Matrix" width="100%" />
      <br/><strong>5-GPU Anti-OOM VRAM Matrix</strong><br/>Pre-checks T4–G4 VRAM and 195 GB SSD headroom, hard-blocking overflows and building safe fallbacks.
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/04-nodes-pool.jpg" alt="Multi-GPU Pool & 503 Auto-Queue" width="100%" />
      <br/><strong>Multi-GPU Pool &amp; 503 Auto-Queue</strong><br/>Round-robin GPU sweeps, peak-hour auto-queuing, and VRAM-safe tier switching on stopped or failed nodes.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/05-deploy-wizard.jpg" alt="One-Click Deploy Wizard" width="100%" />
      <br/><strong>One-Click Deploy Wizard</strong><br/>Pick a recipe, GPU tier, Drive weight cache, and auto-queue policy to launch cloud runtimes effortlessly.
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/06-workbench-drawer.jpg" alt="3-Tab Node Workbench Drawer" width="100%" />
      <br/><strong>3-Tab Node Workbench Drawer</strong><br/>Live SSE logs, remote Bash/Python shell, file explorer, smoke test, and in-place OOM hot-restart.
    </td>
  </tr>
</table>

---

## 🎨 Tri-Modal Studio & Operations Loop

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/07-playground-video.jpg" alt="Tri-Modal Playground: Video & Audio Generation" width="100%" />
      <br/><strong>Audio-Video Playground</strong><br/>Run MiniMax-H3 and Wan / CogVideoX / LTX-Video with live job telemetry and inline playback.
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/08-playground-image.jpg" alt="Tri-Modal Playground: Image Generation & Editing" width="100%" />
      <br/><strong>HD Image Gen, Multi-Image Edit &amp; Batch Compare</strong><br/>Generate, edit with multi-image references, and compare Qwen-Image-2.1 or FLUX.2 outputs side by side.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/09-recipe-studio.jpg" alt="Recipe Studio & ComfyUI Workflow Importer" width="100%" />
      <br/><strong>Recipe Studio &amp; ComfyUI JSON Importer</strong><br/>Paste any ComfyUI API workflow JSON to auto-bind parameters and publish it directly under <code>/v1/*</code>.
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/10-accounts-vault.jpg" alt="Headless Multi-Account OAuth Vault" width="100%" />
      <br/><strong>Headless OAuth Vault &amp; Leak Protection</strong><br/>Isolated per-account JSON vaults need no desktop keyring, and orphan <code>[?]</code> VMs are caught before wasting CU.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/11-routing-protocols.jpg" alt="OpenAI / Gemini / MCP Multi-Protocol Access" width="100%" />
      <br/><strong>OpenAI / Gemini / MCP Ready</strong><br/>5 routing strategies, alias redirects, and 10 MCP tools with copy-ready snippets for every client.
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/12-light-theme.jpg" alt="Mineral Light and Obsidian Dark Dual Themes" width="100%" />
      <br/><strong>Mineral Light &amp; Obsidian Dark Themes</strong><br/>Zero-build Precision Studio console with instant theme toggle and a <code>Ctrl/Cmd+K</code> command palette.
    </td>
  </tr>
</table>

---

## 🚀 30-Second Quick Start

### Option 1: Docker Compose (Recommended)

```bash
git clone https://github.com/googxi1310328414-afk/colab2api.git
cd colab2api
cp .env.example .env
# Set COLAB2API_ADMIN_PASSWORD in .env on exposed servers (or check `docker compose logs` for the auto-generated one)
docker compose up -d --build
curl -fsS http://127.0.0.1:7860/health
```

> Prebuilt multi-arch images (`linux/amd64` + `linux/arm64`) are published to GHCR: `docker pull ghcr.io/googxi1310328414-afk/colab2api:3.1.0`. Persistent state lives in `./data` (SQLite DB, isolated OAuth vaults, SSH keys) and `./outputs` (generated MP4 / PNG files).

### Option 2: Native Linux / Windows Launchers

- **Linux / macOS**: Run `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && cp .env.example .env && chmod +x start_gateway.sh`, then launch [`./start_gateway.sh`](./start_gateway.sh) (`./start_gateway.sh --host 0.0.0.0 --port 7860` foreground, or `--daemon` / `--status` / `--stop`).
- **Windows**: Double-click [`start_gateway.bat`](./start_gateway.bat) — auto-detects Python, verifies dependencies, waits for `GET /health == 200`, and opens the console.

### 3-Step Headless Google Colab OAuth

Every account is stored in its own `data/credentials/<account_id>.json` (`0600`) with zero desktop keyring dependency:

1. Open **Accounts** → **Connect Colab Account** → click **Generate Google Auth URL** (PKCE remote redirect works identically on VPS, Docker, and LAN servers).
2. Approve Colab access in your local browser and copy the returned authorization code.
3. Paste the code into Step 2 and click **Complete Auth & Sync Quota** (or upload an authorized-user JSON / mount an ADC path).

---

## 🔌 One-Line Multi-Protocol Integration

| Protocol | Core Endpoints | Works With |
| :--- | :--- | :--- |
| **OpenAI** `/v1` | `GET /v1/models` · `POST /v1/images/{generations,edits}` · `POST /v1/videos/generations` · `POST /v1/chat/completions` (SSE) | OpenAI SDK · Cherry Studio · New API · NextChat |
| **Gemini** `/v1beta` | `GET /v1beta/models` · `:generateContent` · `:predict` (`x-goog-api-key` / `?key=` / `Bearer`) | Gemini REST & SDK clients |
| **Native MCP** `/mcp` | Pure-FastAPI Streamable HTTP JSON-RPC 2.0 exposing **10 tools** (incl. Model Hub search, VRAM check & deploy) | Claude Desktop · Cursor · Antigravity |

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7860/v1", api_key="sk-colab2api-default-...")

# 1. Generate an image via Qwen-Image-2.1-Turbo, FLUX.2, or a Hub image node
img = client.images.generate(
    model="qwen-image-2.1-turbo",
    prompt="Minimalist architectural concrete studio in alpine mist, medium format",
    size="1344x768",
)
print(img.data[0].url)

# 2. Stream LLM tokens from a vLLM / Ollama Colab node
for chunk in client.chat.completions.create(
    model="vllm-openai",
    messages=[{"role": "user", "content": "Explain speculative decoding in three sentences."}],
    stream=True,
):
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

<details>
<summary>Expand Gemini REST, MCP JSON, and New API / Cherry Studio snippets</summary>

#### Gemini `/v1beta` REST

```bash
curl -X POST "https://gpu.example.com/v1beta/models/qwen-image-2.1-turbo:generateContent" \
  -H "x-goog-api-key: sk-colab2api-default-..." \
  -H "Content-Type: application/json" \
  -d '{"contents":[{"role":"user","parts":[{"text":"Precision anodized synthesizer macro, studio lighting"}]}]}'
```

#### Streamable HTTP MCP (`/mcp`)

```json
{
  "mcpServers": {
    "colab2api": {
      "type": "streamable-http",
      "url": "https://gpu.example.com/mcp",
      "headers": {
        "Authorization": "Bearer sk-colab2api-default-..."
      }
    }
  }
}
```

#### New API / Cherry Studio Upstream Channel

- **Channel Type**: OpenAI-Compatible (Custom / OpenAI)
- **Base URL**: `https://<your-domain-or-ip>:7860/v1`
- **API Key**: Any `sk-colab2api-...` key created in **Tokens & Access**
- **Models**: Auto-fetch from `/v1/models` (includes built-in, custom, Hub, and alias-mapped models)

</details>

---

## 📚 Deep Dive & Technical Reference

<details>
<summary>🔥 Peak-Hour 503 Auto-Queue, Round-Robin Sweeps &amp; Anti-OOM Guardrails (v3.1+)</summary>

- **Round-Robin Multi-GPU Sweeps**: During Google Colab 503 congestion, Sweep 1 probes every fallback GPU tier in order instead of stalling 65–115s on an exhausted primary GPU, and rotates `nbh` after confirming no VM was assigned to escape congested partitions.
- **Auto-Queue Waiting (`queue_wait_minutes`, 0–120 min)**: Enable automatic queueing in the Deploy Wizard, Model Hub modal, or Node Settings to keep cycling across candidate GPUs with a live countdown until capacity opens (cancellable anytime).
- **VRAM-Safe Model Hub Auto-Fallback (`auto_fallback_gpus`)**: Hub deployments automatically assemble fallback chains exclusively from VRAM-compatible (`safe` / `tight`) GPUs; whenever a deployment falls back (e.g. `A100 → L4`) or you switch GPU tiers on a stopped/failed node, the gateway swaps in that GPU's exact `compatible_gpu_limits` & offload mode automatically.
- **High-Scale 4-Site Hub with Pagination**: Live search across Hugging Face (fast lightweight `expand[]`), ModelScope (server-side task filters), Civitai (cursor pagination), and Ollama (live catalog) at 48 models/page with request coalescing, backoff retries, never caching degraded failures, and global `HF_ENDPOINT` mirror injection.
- **Anti-OOM, Disk & Self-Healing**: GGUF / FP8 / INT4 / Ollama tag variant picker, 195 GB Colab SSD & remote `ENOSPC` pre-check, deep pre-flight (`fp8_compute_cap`, `t4_bf16_auto_fp16`, `host_ram_offload`, `gated_auth`, `lora_base_model`), hard overflow block (`allow_vram_overflow=true` expert override), runtime VRAM high-watermark concurrency clamping (default `92%` → `1`), modality-aware **Smoke Test** (`POST /admin/api/nodes/{id}/smoke-test`), and 1-click **Apply Safe Limits & Hot-Restart** (`POST /admin/api/nodes/{id}/apply-safe-limits`) on the same live VM.

</details>

<details>
<summary>🧩 Built-in Recipes, Hub Ephemeral Runtimes &amp; All 10 MCP Tools</summary>

#### Built-in Recipes & Hub Ephemeral Runtimes

| Recipe / Runtime | Modality | Highlights |
| :--- | :--- | :--- |
| `minimax-h3` | Video + Audio | ComfyUI + `Comfy-Org/MiniMax-H3` (BF16 / INT8, 32kHz stereo audio, T2V / I2V / FL2V, 4/8-step Turbo LoRA + 20-step native) |
| `qwen-image-2.1` | Image | Native FastAPI + Diffusers (`Turbo` 8-step & 40-step) unified text-to-image, multi-image instruction editing, `n=1..4` batch |
| `flux-2` | Image | High-fidelity FLUX.2 (`flux-2` / `flux-2-dev` / `flux-2-schnell`) with Google Drive staged weight cache & `HF_TOKEN` |
| `vllm-openai` | Text LLM | Launches vLLM OpenAI-compatible server on `L4 / A100 / G4 / H100` with true upstream SSE token streaming |
| `comfyui-base` | Workflow | Clean ComfyUI + token-gated reverse proxy + Cloudflare Tunnel; pairs with ComfyUI API JSON auto-importer |
| `hub-llm-vllm` / `hub-llm-ollama` | Hub LLM | Ephemeral Hub nodes: vLLM SSE or GGUF / Ollama quantized LLMs (T4 16GB friendly) |
| `hub-image-diffusers` | Hub Image | Diffusers auto FP16/BF16, CPU offload, and **LoRA base-model auto-pairing** |
| `hub-video-diffusers` | Hub Video | `video_http` for Wan / CogVideoX / LTX-Video / HunyuanVideo with gateway resolution & frame clamping |

#### 10 MCP Tools Exposed on `/mcp`

`list_models` · `list_gpu_nodes` · `get_cu_balance` · `generate_image` · `generate_video` · `get_job_status` · `stop_gpu_node` · `search_model_hub` · `estimate_model_vram` · `deploy_hub_model`

</details>

<details>
<summary>🧭 5 Routing Strategies, Circuit Breakers &amp; CU Billing Protection</summary>

- **5 Routing Strategies**: `least-busy`, `round-robin`, `weighted-priority` (strict tier + intra-tier weight), `fill-first` (CU bin-packing), and `sticky-session` (fallback-safe affinity).
- **Model Aliases & Redirects**: Exact, prefix, and wildcard mappings (built-in defaults: `dall-e-3 → qwen-image-2.1-turbo`, `sora-2 → minimax-h3`).
- **Reliability & Key Governance**: 3-state circuit breaker (`closed` / `open` / `half_open`), batch health checks, optional Wake-on-Demand, per-key sliding-window RPM (`429 + Retry-After`), key & node concurrency locks, expiration, CIDR IP allowlist, and automatic quota refund on failure.
- **Batch Queue, Webhooks & Config Backup**: Bounded-concurrency async task queue with retries; Feishu / Slack / Discord / Generic HMAC webhooks; Audit Log Payload Inspector + cURL builder + 1-click replay; sanitized JSON backup/restore (incl. `hub_bookmarks` & `hf_endpoint`) with dry-run diff preview.
- **CU & Tunnel Self-Healing**: Live Compute Unit telemetry, Orphan `[?]` session detection/adoption/shutdown, per-node Auto-Idle Shutdown Watchdog, Emergency Stop All, ~1h Colab proxy JWT auto-refresh, lossless tunnel refresh (restarts `cloudflared` only without killing models), and cross-platform Ed25519 SSH-over-WS fallback.

</details>

<details>
<summary>🛡️ Security Model, Admin Lock &amp; Token-Gated ComfyUI Proxy</summary>

- **Local dev (`127.0.0.1`, no password)**: Admin Console works passwordless **only for direct host requests**; remote clients, reverse-proxy headers (`X-Forwarded-*`, `X-Real-IP`, `Forwarded`), DNS-rebinding `Host` headers, and cross-site `Origin`s receive `403`.
- **Exposed gateways (`0.0.0.0` or `COLAB2API_ENV=production`)**: Never run passwordless. If `COLAB2API_ADMIN_PASSWORD` is empty, a random strong password is generated on first boot and **printed once to logs** (`docker compose logs colab2api`, `journalctl -u colab2api`, or `data/colab2api.log`). Only its `scrypt` hash is stored; setting `COLAB2API_ADMIN_PASSWORD` always overrides it, and disabling auth is refused on exposed gateways.
- **Sessions & CORS**: All `/admin/api/*` requests require the signed `HttpOnly` cookie (`Secure` behind HTTPS proxies) or `X-Admin-Token`, and CORS tightens automatically. Set `COLAB2API_INSECURE_NO_ADMIN_AUTH=1` **only** when an external auth gate (Cloudflare Access, oauth2-proxy) already protects the gateway.
- **Token-Gated ComfyUI**: Built-in ComfyUI recipes (`minimax-h3`, `comfyui-base`, imported workflows) bind ComfyUI to `127.0.0.1:8187` behind a token-checking reverse proxy on `:8188` (gateway sends `Authorization: Bearer <token>` automatically). To open the ComfyUI UI directly in a browser, visit `<tunnel-url>/?c2a_token=<token>` once (`extra_config.auth_token`, also in `/content/comfyui_worker_token.txt` on the VM).

</details>

<details>
<summary>⚙️ Production Deployment (systemd + Nginx HTTPS) &amp; Environment Variables</summary>

#### `systemd` Service + Nginx HTTPS Reverse Proxy

```bash
sudo useradd --system --create-home --shell /usr/sbin/nologin colab2api
sudo mkdir -p /opt/colab2api && sudo cp -r . /opt/colab2api
sudo chown -R colab2api:colab2api /opt/colab2api
sudo -u colab2api python3 -m venv /opt/colab2api/.venv
sudo -u colab2api /opt/colab2api/.venv/bin/pip install -r /opt/colab2api/requirements.txt
sudo -u colab2api cp /opt/colab2api/.env.example /opt/colab2api/.env

sudo cp deploy/colab2api.service /etc/systemd/system/colab2api.service
sudo systemctl daemon-reload && sudo systemctl enable --now colab2api
```

Configure Nginx HTTPS in front of `127.0.0.1:7860` using [`deploy/nginx.conf.example`](./deploy/nginx.conf.example) (`proxy_buffering off` for SSE live logs & vLLM streaming, WebSocket upgrade, `X-Forwarded-Proto https`, `client_max_body_size 50m`); see [`deploy/colab2api.service`](./deploy/colab2api.service) for the hardened systemd unit.

#### Environment Variables (Template: [`.env.example`](./.env.example))

| Variable | Description |
| :--- | :--- |
| `COLAB2API_HOST` / `COLAB2API_PORT` | Bind host & port (default `0.0.0.0:7860`) |
| `COLAB2API_ENV` | `production` tightens CORS and enforces Admin Password protection |
| `COLAB2API_ADMIN_PASSWORD` | Admin password (auto-generated & logged once if omitted on exposed gateways) |
| `COLAB2API_ALLOWED_HOSTS` | Optional comma-separated `Host` allowlist (e.g. `gpu.example.com,*.corp.example`) |
| `COLAB2API_ALLOWED_ORIGINS` | Optional comma-separated allowed CORS origins behind a reverse proxy |
| `COLAB2API_PUBLIC_BASE_URL` | External public URL for media links & snippets (auto-detected via `X-Forwarded-*` if blank) |
| `COLAB2API_PROXY_URL` | Optional outbound HTTP/HTTPS proxy for Colab API & tunnels (`127.0.0.1` always bypasses) |
| `COLAB2API_INSECURE_NO_ADMIN_AUTH` | Set `1` to disable built-in Admin Auth **only** behind an external auth gate |
| `HF_TOKEN` | Default Hugging Face token (also configurable per node; set `HF_ENDPOINT` mirror in Gateway Settings) |

</details>

<details>
<summary>🏗️ Architecture &amp; Zero-Billing Automated Tests</summary>

```text
colab2api/
├── main.py                         # FastAPI entrypoint, AdminAuth & DynamicCORS middleware, /health
├── start_gateway.sh / .bat         # Linux/macOS (incl. --daemon) & Windows smart launchers
├── Dockerfile / docker-compose.yml # Python 3.12 Slim non-root container & persistent volumes
├── deploy/                         # colab2api.service (systemd) & nginx.conf.example
├── colab2api/
│   ├── db.py / schemas.py          # SQLite WAL + additive migrations + Pydantic v2 models
│   ├── oauth_vault.py              # Isolated per-account OAuth JSON vaults & PKCE web auth
│   ├── colab_engine.py             # Native Colab SDK, 503 round-robin auto-queue, JWT refresh, shell/files
│   ├── colab_manager.py            # Deploy orchestrator, SSE log broadcaster, idle watchdog, VRAM fallback adapter
│   ├── model_hub.py / hub_runtimes.py # 4-site paginated Model Hub & ephemeral tri-modal runtimes
│   ├── vram_estimator.py           # 5-GPU VRAM/disk/ETA/CU estimator, pre-flight & safe-limit scaler
│   ├── recipes.py / recipe_studio.py  # Built-in recipes, custom scripts & ComfyUI workflow JSON importer
│   ├── router.py / rate_limiter.py # 5 strategies, aliases, 3-state circuit breaker, slots & batch queue
│   ├── routes_openai.py            # /v1/* gateway, vLLM/Ollama SSE passthrough, video_http & custom workflows
│   ├── routes_protocols.py         # Gemini /v1beta/* adapter & Streamable HTTP /mcp (10 tools)
│   ├── routes_admin.py / admin_auth.py # Admin APIs, smoke-test, safe-limit hot-restart, scrypt auth
│   └── config_io.py / webhooks.py / ssh_bridge.py # Backup/restore, webhooks & SSH-over-WS bridge
├── web/                            # Zero-build, zero-CDN Dual Light/Dark Precision Studio SPA
└── tests/                          # Regression, security, Model Hub & stress suites (100% mocked, 0 CU)
```

Run the full automated test suite (100% mocked, zero billable Colab calls):

```bash
python -W error::ResourceWarning -m unittest discover -s tests -v
```

</details>

---

## 📄 License

Released under the [MIT License](./LICENSE). Please follow Google Colab's Terms of Service and use the built-in Auto-Idle Shutdown and Emergency Stop All controls to avoid unintended Compute Unit usage.
