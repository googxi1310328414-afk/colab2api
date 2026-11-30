<div align="center">

# Colab2API

**把多台 Google Colab GPU 变成本地统一 AI 网关，开源模型一键上云。**

[![Release](https://img.shields.io/badge/Release-v3.1.0-0ea5e9?style=flat-square&logo=github)](https://github.com/googxi1310328414-afk/colab2api/releases)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Protocols](https://img.shields.io/badge/Protocols-OpenAI%20%2Fv1%20%C2%B7%20Gemini%20%2Fv1beta%20%C2%B7%20MCP%20%2Fmcp-10b981?style=flat-square)](#-多协议一行接入)
[![GPU Tiers](https://img.shields.io/badge/GPU-G4%2096GB%20%7C%20H100%20%7C%20A100%20%7C%20L4%20%7C%20T4-76b900?style=flat-square&logo=nvidia&logoColor=white)](#-一眼看懂核心界面)
[![Deploy](https://img.shields.io/badge/Deploy-Docker%20%C2%B7%20Linux%20%C2%B7%20Windows-2496ed?style=flat-square&logo=docker&logoColor=white)](#-30-秒快速启动)
[![License](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](./LICENSE)

**简体中文** · [English](./README_EN.md) · [功能一览](#-一眼看懂核心界面) · [快速开始](#-30-秒快速启动) · [协议接入](#-多协议一行接入)

<br/>

<img src="./docs/images/hero-zh.jpg" alt="Colab2API 总览" width="100%" />

</div>

---

## ✨ 一眼看懂核心界面

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/01-dashboard-dark.jpg" alt="总览监控与 4 张零 CDN 实时图表" width="100%" />
      <br/><strong>总览监控与 4 张零 CDN 实时图表</strong><br/>24h/7d 流量、延迟、CU 消耗与模型分布一屏掌握，内网离线秒开。
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/02-model-hub.jpg" alt="四站点开源模型广场" width="100%" />
      <br/><strong>四站点开源模型广场（Model Hub）</strong><br/>直连 HF / 魔搭 / Civitai / Ollama，支持分页检索、链接解析与显存筛选。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/03-vram-matrix.jpg" alt="5 档 Colab GPU 防 OOM 显存矩阵" width="100%" />
      <br/><strong>5 档 GPU 防 OOM 显存矩阵</strong><br/>部署前核算 T4–G4 显存与 195 GB 磁盘，超限硬拦截并生成安全备选链。
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/04-nodes-pool.jpg" alt="多卡 GPU 算力池与 503 自动抢卡排队" width="100%" />
      <br/><strong>多卡算力池 &amp; 503 自动抢卡排队</strong><br/>高峰期多卡轮询 + 自动排队抢卡，停机或失败节点可直接显存安全切卡重跑。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/05-deploy-wizard.jpg" alt="一键部署向导" width="100%" />
      <br/><strong>一键部署向导</strong><br/>选配方、配 GPU、挂 Google Drive 权重缓存与抢卡策略，一键拉起云端节点。
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/06-workbench-drawer.jpg" alt="三标签页节点远程工作台" width="100%" />
      <br/><strong>三标签页节点远程工作台</strong><br/>集成实时 SSE 日志、Bash/Python 终端、文件管理、冒烟自检与 OOM 原地热重启。
    </td>
  </tr>
</table>

---

## 🎨 三模态工坊与运维闭环

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/07-playground-video.jpg" alt="三模态演练场：音视频生成" width="100%" />
      <br/><strong>音视频联合生成演练场</strong><br/>原生支持 MiniMax-H3 与 Wan / CogVideoX / LTX-Video，实时进度监控即刻预览。
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/08-playground-image.jpg" alt="三模态演练场：高清生图与多图改图" width="100%" />
      <br/><strong>高清生图、多图改图与批量对比</strong><br/>内置 Qwen-Image-2.1 与 FLUX.2，支持多图指令编辑、批量抽卡与前后对比滑块。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/09-recipe-studio.jpg" alt="配方市场与 ComfyUI 工作流自动导入" width="100%" />
      <br/><strong>配方市场 &amp; ComfyUI 工作流导入</strong><br/>粘贴任意 ComfyUI API JSON 自动识别参数，零代码发布成标准 <code>/v1/*</code> 模型。
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/10-accounts-vault.jpg" alt="无头多账号 OAuth 保险库与游离实例防漏计费" width="100%" />
      <br/><strong>无头多账号保险库与防漏计费</strong><br/>独立文件凭证库免桌面 Keyring，自动捕获游离 <code>[?]</code> 云端实例防止算力偷跑。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./docs/images/11-routing-protocols.jpg" alt="OpenAI / Gemini / MCP 多协议接入" width="100%" />
      <br/><strong>OpenAI / Gemini / MCP 一键接入</strong><br/>5 种调度策略、别名映射与 10 个 MCP 工具，复制代码片段即连任意客户端。
    </td>
    <td width="50%" valign="top">
      <img src="./docs/images/12-light-theme.jpg" alt="Mineral Light 亮色与 Obsidian Dark 暗色双主题" width="100%" />
      <br/><strong>亮 / 暗双主题零构建控制台</strong><br/>Mineral Light 与 Obsidian Dark 无缝切换，内置 <code>Ctrl/Cmd+K</code> 全局命令面板。
    </td>
  </tr>
</table>

---

## 🚀 30 秒快速启动

### 方式一：Docker Compose（推荐）

```bash
git clone https://github.com/googxi1310328414-afk/colab2api.git
cd colab2api
cp .env.example .env
# 公网/内网部署建议在 .env 设置 COLAB2API_ADMIN_PASSWORD；留空则首次启动自动生成并打印在日志中
docker compose up -d --build
curl -fsS http://127.0.0.1:7860/health
```

> 也可直接拉取预构建多架构镜像（`linux/amd64` + `linux/arm64`）：`docker pull ghcr.io/googxi1310328414-afk/colab2api:3.1.0`。持久化数据自动保存在 `./data`（SQLite、隔离 OAuth 凭证库、SSH 密钥）与 `./outputs`（生成的 MP4 / PNG）。

### 方式二：Linux / Windows 原生一键启动

- **Linux / macOS**：执行 `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && cp .env.example .env && chmod +x start_gateway.sh`，随后运行 [`./start_gateway.sh`](./start_gateway.sh)（前台：`./start_gateway.sh --host 0.0.0.0 --port 7860`；守护：`./start_gateway.sh --daemon`，配合 `--status` / `--stop` 管理）。
- **Windows 本地**：直接双击 [`start_gateway.bat`](./start_gateway.bat)（自动探测 Python 环境、等待 `/health` 返回 `200` 后自动打开浏览器）。

### 无头服务器 3 步接入 Google Colab 账号

完全不依赖桌面环境或系统 Keyring，凭证隔离存放在 `data/credentials/<account_id>.json`（`0600`）：

1. 打开控制台 → **账号池（Accounts）** → **+ 接入 Colab 账号** → 点击 **生成 Google 授权链接**（PKCE 远程回调，VPS / Docker 通用）。
2. 在本机浏览器打开链接并批准授权，复制 Google 返回的授权码。
3. 粘贴回控制台 Step 2 点击 **完成授权并同步配额**（也支持直接上传凭证 JSON 或挂载服务器 ADC 路径）。

---

## 🔌 多协议一行接入

| 协议入口 | 核心端点 | 适用客户端 |
| :--- | :--- | :--- |
| **OpenAI 兼容** `/v1` | `GET /v1/models` · `POST /v1/images/{generations,edits}` · `POST /v1/videos/generations` · `POST /v1/chat/completions`（SSE 流式） | OpenAI SDK · Cherry Studio · New API · NextChat |
| **Gemini 兼容** `/v1beta` | `GET /v1beta/models` · `:generateContent` · `:predict`（支持 `x-goog-api-key` / `?key=` / `Bearer`） | Gemini REST / SDK 客户端 |
| **原生 MCP** `/mcp` | 纯 FastAPI Streamable HTTP JSON-RPC 2.0，内置 **10 个工具**（含模型广场检索、显存评估与一键部署） | Claude Desktop · Cursor · Antigravity |

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7860/v1", api_key="sk-colab2api-default-...")

# 1. 文生图（Qwen-Image-2.1-Turbo / FLUX.2 / Model Hub 图像节点）
img = client.images.generate(
    model="qwen-image-2.1-turbo",
    prompt="极简主义清水混凝土工作室，高山晨雾，中画幅胶片质感",
    size="1344x768",
)
print(img.data[0].url)

# 2. 流式对话（vLLM / Ollama Colab 节点实时 SSE 透传）
for chunk in client.chat.completions.create(
    model="vllm-openai",
    messages=[{"role": "user", "content": "用三句话讲清楚 Speculative Decoding。"}],
    stream=True,
):
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

<details>
<summary>展开查看 Gemini REST / MCP 配置 / New API 与 Cherry Studio 接入示例</summary>

#### Gemini `/v1beta` REST

```bash
curl -X POST "https://gpu.example.com/v1beta/models/qwen-image-2.1-turbo:generateContent" \
  -H "x-goog-api-key: sk-colab2api-default-..." \
  -H "Content-Type: application/json" \
  -d '{"contents":[{"role":"user","parts":[{"text":"阳极氧化铝合金合成器微距特写，柔和棚拍光"}]}]}'
```

#### Streamable HTTP MCP（`/mcp`）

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

#### New API / Cherry Studio 上游渠道

- **渠道类型**：OpenAI 兼容（Custom / OpenAI）
- **Base URL**：`https://<你的域名或IP>:7860/v1`
- **API Key**：在控制台「令牌与接入」中创建的 `sk-colab2api-...` 令牌
- **模型列表**：点击自动拉取 `/v1/models`（自动包含全部内置、自定义、模型广场与别名映射模型）

</details>

---

## 📚 进阶文档与技术细节

<details>
<summary>🔥 Colab 高峰期 503 抢卡、自动排队与防 OOM 显存保护（v3.1+）</summary>

- **多卡轮询扫描（Round-Robin GPU Sweeps）**：遇 Google 机房 503 高峰时，首轮即顺序探测首选 GPU 与备选链（不再在已耗尽的首选机型上空等 65–115 秒）；确认未分配实例后自动轮换 `nbh` 避开拥塞分区。
- **自动抢卡排队（`queue_wait_minutes`，0–120 分钟）**：可在部署向导、模型广场弹窗与节点设置中开启排队等待，按多卡轮询持续重试并实时展示倒计时与当前探测机型，随时可取消。
- **Model Hub 显存安全自动备选链（`auto_fallback_gpus`）**：部署时默认仅将显存评估矩阵中兼容（`safe` / `tight`）的 GPU 自动加入降级链；一旦降级到其他卡型（如 `A100 → L4`）或在停机/失败节点上手动切换 GPU 规格，网关自动切换为该卡型对应的 `compatible_gpu_limits` 安全显存上限与 Offload 策略。
- **四站点高容量检索与分页**：模型广场支持 Hugging Face（轻量 `expand[]` 极速拉取）、ModelScope 魔搭（服务端任务过滤）、Civitai（游标分页）与 Ollama 实时库，默认每页 48 个支持翻页；上游超时/429/5xx 自动退避重试与请求合并，不缓存退化失败结果，并支持全局 `HF_ENDPOINT` 镜像加速。
- **多层显存/磁盘护栏与原地热重启**：支持 GGUF / FP8 / INT4 / Ollama Tag 版本选择、195 GB Colab SSD & 远端 `ENOSPC` 预检、深度兼容性检查（`fp8_compute_cap`、`t4_bf16_auto_fp16`、`host_ram_offload`、`gated_auth`、`lora_base_model`）、显存超限硬拦截（需专家勾选 `allow_vram_overflow=true`）、运行时显存高水位限流（默认 `92%` 自动将并发钳制为 `1`）、模态自适应冒烟自检（`POST /admin/api/nodes/{id}/smoke-test`），以及 OOM 触发后一键 **应用安全上限并原地热重启**（`POST /admin/api/nodes/{id}/apply-safe-limits`，不重开 VM）。

</details>

<details>
<summary>🧩 内置配方清单、三模态广场运行时 &amp; MCP 10 工具全表</summary>

#### 内置配方与模型广场临时运行时

| 配方 / 运行时 | 模态 | 核心能力 |
| :--- | :--- | :--- |
| `minimax-h3` | 视频 + 音频 | ComfyUI + `Comfy-Org/MiniMax-H3`（BF16 / INT8，32kHz 立体声，T2V / I2V / FL2V，4/8 步 Turbo LoRA + 20 步原生） |
| `qwen-image-2.1` | 图像 | 原生 FastAPI + Diffusers（`Turbo` 8 步 & 标准 40 步），统一支持文生图、多图指令编辑与 `n=1..4` 批量 |
| `flux-2` | 图像 | FLUX.2 高画质生图（`flux-2` / `flux-2-dev` / `flux-2-schnell`），支持 Drive 权重缓存与 `HF_TOKEN` |
| `vllm-openai` | 文本 LLM | 在 `L4 / A100 / G4 / H100` 拉起 vLLM OpenAI 兼容服务，真实 SSE 流式透传 |
| `comfyui-base` | 工作流 | 纯净最新版 ComfyUI + 鉴权反代 + Cloudflare Tunnel，支持 ComfyUI API JSON 一键导入 |
| `hub-llm-vllm` / `hub-llm-ollama` | 广场 LLM | 广场直建临时节点：vLLM SSE 或 GGUF / Ollama 量化部署（对 `T4 16GB` 友好） |
| `hub-image-diffusers` | 广场图像 | Diffusers 自动 FP16/BF16、CPU Offload 与 **LoRA 底座模型自动配对** |
| `hub-video-diffusers` | 广场视频 | `video_http` 支持 Wan / CogVideoX / LTX-Video / HunyuanVideo，网关层自动钳制安全分辨率与帧数 |

#### MCP `/mcp` 暴露的 10 个工具

`list_models` · `list_gpu_nodes` · `get_cu_balance` · `generate_image` · `generate_video` · `get_job_status` · `stop_gpu_node` · `search_model_hub` · `estimate_model_vram` · `deploy_hub_model`

</details>

<details>
<summary>🧭 5 种企业级路由策略、熔断器与防漏计费治理</summary>

- **5 种路由调度策略**：`least-busy`（最小负载优先）、`round-robin`（轮询均衡）、`weighted-priority`（严格优先级分层 + 同层加权）、`fill-first`（紧凑装箱省 CU）、`sticky-session`（带故障回退保护的会话粘性亲和）。
- **模型别名映射**：支持精确、前缀与通配符重定向（默认内置 `dall-e-3 → qwen-image-2.1-turbo`、`sora-2 → minimax-h3`）。
- **熔断与令牌治理**：三态指数退避熔断器（`closed / open / half_open`）、批量测活与按需唤醒（Wake-on-Demand）；每令牌支持滑动窗口 RPM（`429 + Retry-After`）、令牌与节点双层并发锁、过期时间、CIDR IP 白名单与失败退配额。
- **异步批量队列 & 告警**：受控并发任务队列 + 自动重试；支持飞书 / Slack / Discord / 通用 HMAC 签名告警；审计日志 Payload 检视、cURL 生成、一键重放与脱敏配置备份（含 `hub_bookmarks` 与 `hf_endpoint`，支持 `dry_run` 差异预览）。
- **CU 与隧道自愈**：实时 CU 余额与小时消耗遥测、游离 `[?]` 云端会话自动发现与接管/停机、节点闲置自动停机看门狗、一键紧急全停（Stop All）、Colab 代理 JWT ~1h 自动续期、无损隧道刷新（仅重启 `cloudflared` 不杀模型不丢显存），以及跨平台 Ed25519 SSH-over-WS 备用通道。

</details>

<details>
<summary>🛡️ 安全模型、管理员登录锁与 ComfyUI 反代鉴权</summary>

- **本机开发（绑定 `127.0.0.1` 且未设密码）**：免密可用，但仅接受本机直接请求；来自远端、携带反代头（`X-Forwarded-*` / `X-Real-IP` / `Forwarded`）、DNS Rebinding `Host` 或跨站 `Origin` 的请求一律返回 `403`。
- **对外暴露网关（`0.0.0.0` 或 `COLAB2API_ENV=production`）**：严禁无密码运行。若 `COLAB2API_ADMIN_PASSWORD` 留空，首次启动将自动生成随机强密码并**仅在日志中打印一次**（`docker compose logs colab2api` / `journalctl -u colab2api` / `data/colab2api.log`），数据库只保存 `scrypt` 哈希；环境变量设置始终优先，且对外网关不允许关闭密码。
- **会话与 CORS**：开启后所有 `/admin/api/*` 均需签名 `HttpOnly` Cookie（HTTPS 反代下自动标记 `Secure`）或 `X-Admin-Token`，同时自动收紧 CORS；如需前置外部鉴权（Cloudflare Access / oauth2-proxy），可显式设置 `COLAB2API_INSECURE_NO_ADMIN_AUTH=1`。
- **内置 ComfyUI 节点鉴权**：`minimax-h3` / `comfyui-base` / 导入工作流仅在 VM 内监听 `127.0.0.1:8187`，由 `:8188` 鉴权反代统一暴露给 Cloudflare 隧道与 SSH 通道（网关自动附带 `Authorization: Bearer <token>`）；在浏览器直接打开 ComfyUI 页面前先访问一次 `<隧道地址>/?c2a_token=<token>`（token 位于节点 `extra_config.auth_token` 及 VM `/content/comfyui_worker_token.txt`）。

</details>

<details>
<summary>⚙️ 生产部署（systemd + Nginx HTTPS）与完整环境变量</summary>

#### `systemd` 守护进程 + Nginx HTTPS 反向代理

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

反代配置请直接使用 [`deploy/nginx.conf.example`](./deploy/nginx.conf.example)（已配好 SSE 实时日志与 vLLM 流式所需的 `proxy_buffering off`、WebSocket Upgrade、`X-Forwarded-Proto https` 与 `client_max_body_size 50m`），systemd 单元文件见 [`deploy/colab2api.service`](./deploy/colab2api.service)。

#### 环境变量说明（完整模板见 [`.env.example`](./.env.example)）

| 变量名 | 说明 |
| :--- | :--- |
| `COLAB2API_HOST` / `COLAB2API_PORT` | 监听地址与端口（默认 `0.0.0.0:7860`） |
| `COLAB2API_ENV` | 运行模式：`production` 默认收紧 CORS 并强制开启管理员登录锁 |
| `COLAB2API_ADMIN_PASSWORD` | 管理员登录密码（留空且对外暴露时首次启动自动生成并打印一次） |
| `COLAB2API_ALLOWED_HOSTS` | 可选 `Host` 白名单（如 `gpu.example.com,*.corp.example`），回环与公网域名始终放行 |
| `COLAB2API_ALLOWED_ORIGINS` | 可选 CORS 允许来源白名单（逗号分隔） |
| `COLAB2API_PUBLIC_BASE_URL` | 对外公网访问地址（留空则自动读取反代 `X-Forwarded-*`） |
| `COLAB2API_PROXY_URL` | 出站 HTTP/HTTPS 代理（访问 Google Colab API 与隧道，`127.0.0.1` 自动直连） |
| `COLAB2API_INSECURE_NO_ADMIN_AUTH` | 设为 `1` 显式关闭管理鉴权（**仅限**前置 Cloudflare Access / oauth2-proxy 等外部网关时） |
| `HF_TOKEN` | 默认 Hugging Face Token（亦可在部署向导或控制台按节点配置；`HF_ENDPOINT` 镜像可在控制台设置） |

</details>

<details>
<summary>🏗️ 项目架构与零计费自动化测试</summary>

```text
colab2api/
├── main.py                         # FastAPI 入口、AdminAuth 与动态 CORS 中间件、/health
├── start_gateway.sh / .bat         # Linux/macOS（含 --daemon）与 Windows 智能启动脚本
├── Dockerfile / docker-compose.yml # Python 3.12 Slim 非 root 容器与持久化编排
├── deploy/                         # colab2api.service（systemd）与 nginx.conf.example
├── colab2api/
│   ├── db.py / schemas.py          # SQLite WAL + Schema 增量迁移 + Pydantic v2
│   ├── oauth_vault.py              # 隔离文件式多账号 OAuth 凭证库 & PKCE 网页授权
│   ├── colab_engine.py             # 原生 Colab SDK、503 轮询抢卡排队、JWT 续期、终端/文件
│   ├── colab_manager.py            # 部署编排、SSE 日志广播、闲置看门狗、显存安全降级适配
│   ├── model_hub.py / hub_runtimes.py # 四站点实时模型广场（分页）与三模态临时运行时
│   ├── vram_estimator.py           # 5 档显存/磁盘/冷启动/CU 评估、兼容预检与安全上限缩放
│   ├── recipes.py / recipe_studio.py  # 内置配方、自定义脚本 & ComfyUI 工作流 JSON 导入器
│   ├── router.py / rate_limiter.py # 5 种路由策略、别名映射、三态熔断器、限流槽位与批量队列
│   ├── routes_openai.py            # /v1/* 网关、vLLM/Ollama SSE 透传、video_http 与工作流执行
│   ├── routes_protocols.py         # Gemini /v1beta/* 适配 & Streamable HTTP /mcp（10 工具）
│   ├── routes_admin.py / admin_auth.py # 管理台 API、冒烟自检、原地热重启、scrypt 登录锁
│   └── config_io.py / webhooks.py / ssh_bridge.py # 脱敏备份恢复、Webhook 告警与 SSH-over-WS
├── web/                            # 零构建、零 CDN 亮/暗双主题 Precision Studio SPA
└── tests/                          # 自动化回归、安全、模型广场与压测套件（全程 Mock 零计费）
```

运行全部自动化测试（全程 Mock，不消耗任何 Colab 算力）：

```bash
python -W error::ResourceWarning -m unittest discover -s tests -v
```

</details>

---

## 📄 开源协议

基于 [MIT License](./LICENSE) 开源。使用 Google Colab 算力时请遵守 Google Colab 服务条款，并在不使用节点时善用内置的「闲置自动停机」与「一键紧急全停」功能避免不必要的计算单元消耗。
