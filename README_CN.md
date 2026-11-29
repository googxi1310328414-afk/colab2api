# Colab2API

> [English](./README.md) | **简体中文**

**面向 Linux 服务器与无头环境的一键式 Google Colab 算力池与多协议 AI 管理网关（`OpenAI /v1` · `Gemini /v1beta` · `MCP /mcp`）**

对标 `sub2api / new-api / CLIProxyAPI` 的交互与网关治理理念，将多个 Google Colab GPU 运行时（`G4` RTX PRO 6000 96GB、`L4` 24GB、`A100` 80GB、`H100` 80GB、`T4` 16GB）以及任意外部 ComfyUI / Diffusers / vLLM / Ollama 节点统一编排到同一套生产级 API 网关背后——内置独立四站点**开源模型广场（Model Hub）**与防 OOM / 磁盘护栏及自愈体系、独立文件式多账号 OAuth2 凭证库、5 种路由调度策略、三态熔断器、可扩展配方市场 + ComfyUI 工作流 JSON 自动导入器、可选管理员密码保护，以及亮/暗双主题零构建 Web 控制台。

---

## 核心特性

### 1. 开源模型广场（Open-Source Model Hub · 独立视图）
- **四站点实时检索 & 链接直达解析**：内置 **Hugging Face**、**ModelScope 魔搭**、**Civitai**、**Ollama** 四大开源模型站点检索，支持粘贴任意模型链接或仓库 ID 即时解析（`POST /admin/api/hub/inspect`）、按目标 GPU 显存预算筛选（`fits_gpu`），以及独立收藏夹 `hub_bookmarks`（随配置备份一起导入导出，部署直建临时节点，绝不污染配方市场）。
- **三模态云端推理引擎**：
  - **文本 LLM**：`hub-llm-vllm`（vLLM OpenAI SSE 真流式）与 `hub-llm-ollama`（GGUF 量化模型，对 `T4 16GB` 友好）。
  - **图像 Image**：`hub-image-diffusers`（Diffusers 自动 FP16/BF16、CPU Offload 与 **LoRA 底座模型自动配对**）。
  - **视频 Video**：`hub-video-diffusers`（`video_http` 支持 Wan / CogVideoX / LTX-Video / HunyuanVideo，网关层自动钳制安全分辨率与帧数）。
- **多层防 OOM、磁盘护栏与推理自愈**：
  - **5 档 Colab GPU 显存兼容矩阵**（`T4` / `L4` / `A100` / `H100` / `G4`）、智能版本/量化选择器（GGUF / FP8 / INT4 / Ollama Tag），显存超限硬拦截（需专家显式勾选 `allow_vram_overflow` 才允许强行覆盖）。
  - **深度兼容性预检**（`fp8_compute_cap`、`t4_bf16_auto_fp16`、`host_ram_offload`、`disk_space`、`gated_auth`、`lora_base_model`）、195 GB Colab SSD 容量与远端 `ENOSPC` 预检、冷启动耗时与 CU 成本预估条，以及全局 **`HF_ENDPOINT`** 镜像加速配置。
  - **运行时显存高水位限流**（`vram_high_watermark_pct`，默认 `92%` 自动将节点有效并发钳制为 `1`）、按模态自适应的**推理冒烟自检**（`POST /admin/api/nodes/{id}/smoke-test`，实测延迟与 VRAM 增量），以及 Worker **OOM 自愈降级**遥测 + 一键**应用安全显存上限并热重启**（`POST /admin/api/nodes/{id}/apply-safe-limits`，同一台 Colab VM 原地热重启不重开机器）。

### 2. 内置与自定义模型配方（Recipe Studio）
- **`minimax-h3`**：ComfyUI + `Comfy-Org/MiniMax-H3`（BF16 无损剪枝 / cu130 INT8 音视频联合生成 + 32kHz 原生立体声，支持文生 / 首帧图生 / 首尾帧过渡、4 步与 8 步 Turbo LoRA 及原生 20 步）。
- **`qwen-image-2.1`**：原生 FastAPI + Diffusers（`Qwen/Qwen-Image-2.1-Turbo` 8 步与 `Qwen/Qwen-Image-2.1` 40 步），统一支持文生图、多图参考指令改图与 `n=1..4` 批量生成。
- **`flux-2`**：FLUX.2 高画质生图配方（`flux-2` / `flux-2-dev` / `flux-2-schnell`），支持 Google Drive 权重暂存缓存与 `HF_TOKEN` 注入。
- **`vllm-openai`**：在 Colab `L4 / A100 / G4 / H100` 一键拉起 vLLM OpenAI 兼容推理服务，通过 `POST /v1/chat/completions` 实现上游真实 SSE 流式 Token 透传。
- **`comfyui-base`**：任意 GPU 上的纯净最新版 ComfyUI + Cloudflare Tunnel 基础环境。
- **自定义配方 & ComfyUI 工作流 JSON 自动导入器**：支持克隆/编辑任意配方脚本，或直接上传/粘贴 ComfyUI API 格式工作流 JSON，自动扫描并绑定 `prompt / negative_prompt / seed / steps / cfg / width / height / image` 参数，一键发布为标准 `/v1/*` 可调用模型。

### 3. 多协议 AI 网关
- **OpenAI 兼容接口（`/v1/*`）**：`GET /v1/models`、`POST /v1/images/generations`、`POST /v1/images/edits`、`POST /v1/videos/generations`、`GET /v1/videos/generations/{job_id}`、`POST /v1/chat/completions`（支持流式 SSE 增量进度与 vLLM / Ollama 真流式透传）。
- **Gemini 兼容适配器（`/v1beta/*`）**：`GET /v1beta/models`、`POST /v1beta/models/{model}:generateContent`、`POST /v1beta/models/{model}:predict`（支持 `x-goog-api-key`、`?key=` 或 `Bearer` 鉴权）。
- **原生 Streamable HTTP MCP 服务器（`/mcp`）**：纯 FastAPI 零额外依赖实现的 JSON-RPC 2.0 MCP 服务，暴露 **10 个工具**（`list_models`、`list_gpu_nodes`、`get_cu_balance`、`generate_image`、`generate_video`、`get_job_status`、`stop_gpu_node`、`search_model_hub`、`estimate_model_vram`、`deploy_hub_model`），可直接接入 Claude Desktop、Cursor 与 Antigravity。

### 4. 企业级调度、可靠性与防漏计费保护
- **5 种路由调度策略**：`least-busy`（最小负载优先）、`round-robin`（轮询均衡）、`weighted-priority`（严格优先级分层 + 同层加权）、`fill-first`（紧凑装箱省 CU）、`sticky-session`（带故障回退保护的会话粘性亲和）。
- **模型别名映射与重定向**：支持精确、前缀与通配符规则（默认内置 `dall-e-3 → qwen-image-2.1-turbo`、`sora-2 → minimax-h3`）。
- **三态熔断器与令牌治理**：`closed / open / half_open` 指数退避熔断、批量一键测活、可选 Wake-on-Demand 按需唤醒；支持每令牌滑动窗口 RPM（`429 + Retry-After`）、令牌与节点双层并发槽位锁、有效期、CIDR IP 白名单（兼容反代 `X-Forwarded-For`）、失败任务自动退配额。
- **异步批量任务 & Webhook 告警**：受控并发任务队列、自动重试与批量提交；支持飞书 / Slack / Discord / 通用 HMAC 签名告警。
- **算力与连接自愈**：实时计算单元（CU）与小时消耗监控、游离 `[?]` 云端实例自动发现（一键接管或立即停机）、节点级闲置自动停机看门狗、一键紧急全停（Stop All）、Colab 代理 JWT ~1h 自动续期、无损隧道刷新（仅重启 `cloudflared`，不杀模型不丢显存），以及跨平台 Ed25519 SSH-over-WS 备用隧道。

### 5. Precision Studio Web 管理控制台
- 零构建、零 CDN 依赖，内网/离线环境同样完整可用。
- 支持 **Mineral Light（亮色）** 与 **Obsidian Precision Dark（暗色）** 双主题切换、`Ctrl/Cmd+K` 全局命令面板、4 张零 CDN SVG 实时统计图表（24h/7d 流量、延迟、CU 消耗、模型分布）。
- **3 标签页节点工作台抽屉**：实时 SSE 部署日志流 + 远程 Bash/Python 终端 + 远程 `/content` 文件浏览器（上传/下载/删除/日志快览），内置一键**推理冒烟自检**与 **OOM 自愈安全上限热重启**。
- **三模态演练场与完整运维工具链**：视频生成监视器（MiniMax-H3 + Hub Video）+ 图像生图改图前后对比滑块 + **LLM 流式对话（SSE Chat）** + Raw API/MCP 调试器；审计日志滑出式 Payload 检视/cURL 生成/一键重放/导出、脱敏配置备份恢复（含 `hub_bookmarks` 与 `hf_endpoint`，带 `dry_run` 差异预览），以及可选 `scrypt + HttpOnly` 管理员密码锁。

---

## Linux 服务器生产部署

### 方式一：Docker Compose（推荐）

```bash
git clone https://github.com/googxi1310328414-afk/colab2api.git
cd colab2api
cp .env.example .env

# 强烈建议在公网或局域网服务器上设置管理员密码：
# 编辑 .env 设置 COLAB2API_ADMIN_PASSWORD=<强密码>
# （留空则首次启动时自动生成随机密码，用 `docker compose logs colab2api` 查看）
docker compose up -d --build

# 验证网关健康状态
curl -fsS http://127.0.0.1:7860/health
```

持久化数据保存在 `./data`（SQLite 数据库、按账号隔离的 OAuth 凭证库 JSON、Ed25519 SSH 备用密钥）和 `./outputs`（生成的 MP4 / PNG 媒体文件）。

### 方式二：Linux 原生运行 + `start_gateway.sh`

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
cp .env.example .env

chmod +x start_gateway.sh

# 前台运行（自动探测端口并等待 GET /health 返回 200）
./start_gateway.sh --host 0.0.0.0 --port 7860

# 后台守护模式（日志写入 data/colab2api.log，PID 写入 data/colab2api.pid）
./start_gateway.sh --daemon --port 7860
./start_gateway.sh --status
./start_gateway.sh --stop
```

### 方式三：`systemd` 守护进程 + Nginx HTTPS 反向代理

```bash
sudo useradd --system --create-home --shell /usr/sbin/nologin colab2api
sudo mkdir -p /opt/colab2api
sudo cp -r . /opt/colab2api
sudo chown -R colab2api:colab2api /opt/colab2api

sudo -u colab2api python3 -m venv /opt/colab2api/.venv
sudo -u colab2api /opt/colab2api/.venv/bin/pip install -r /opt/colab2api/requirements.txt
sudo -u colab2api cp /opt/colab2api/.env.example /opt/colab2api/.env

sudo cp deploy/colab2api.service /etc/systemd/system/colab2api.service
sudo systemctl daemon-reload
sudo systemctl enable --now colab2api
sudo systemctl status colab2api
```

随后参考 [`deploy/nginx.conf.example`](deploy/nginx.conf.example) 配置 Nginx HTTPS 反代到 `127.0.0.1:7860`（已配好 SSE 实时日志与 vLLM 流式所需的 `proxy_buffering off`、WebSocket Upgrade、`X-Forwarded-Proto https` 以及 `client_max_body_size 50m`）。

### 方式四：Windows 本地快速启动

直接双击 [`start_gateway.bat`](start_gateway.bat)（自动探测 `.venv` / Miniconda / PATH 中的 Python，校验核心依赖与端口占用，等待 `GET /health` 返回 `200` 后再自动打开浏览器）。

---

## 无头 Linux 服务器多账号 OAuth 接入

Colab2API 将每个 Google Colab 账号保存在独立的凭证文件（`data/credentials/<account_id>.json`，POSIX `0600` 权限），完全不依赖桌面环境或系统 Keyring：

1. 打开 Web 控制台 → **账号池（Accounts）** → **+ 接入 Colab 账号**。
2. 点击 **生成 Google 授权链接**（采用 Google Cloud SDK 远程回调模式 + PKCE 保护，在无头 VPS、Docker 与内网服务器上均可直接使用）。
3. 在你本机浏览器中打开该链接并同意 Colab 授权，复制 Google 返回的授权码，粘贴回控制台 Step 2，点击 **完成授权并同步配额** 即可。
4. 同时也支持直接**上传凭证 JSON**、挂载服务器 **ADC 文件路径**，或在本地桌面环境从系统 Keyring 一键迁移导入。

---

## 安全与管理员登录锁

- 本地开发（监听 `127.0.0.1`、未设密码）时控制台免密可用，但**只接受网关本机的直接访问**。来自其他机器的请求、带反向代理头（`X-Forwarded-*`、`X-Real-IP`、`Forwarded`）的请求、DNS rebinding 形式的 `Host`，以及跨站 `Origin`，一律返回 `403`。所以别的机器、或者你浏览的某个网页，都无法使用或抢先设置控制台。
- **对外暴露的网关**（监听 `0.0.0.0` 等非回环地址，或 `COLAB2API_ENV=production`，即 Docker / systemd 的默认配置）不会在无密码状态下运行：如果 `COLAB2API_ADMIN_PASSWORD` 为空，首次启动时会自动生成随机密码，并**在日志中打印一次**（`docker compose logs colab2api`、`journalctl -u colab2api` 或 `data/colab2api.log`）。数据库只保存它的 scrypt 哈希；设置 `COLAB2API_ADMIN_PASSWORD` 后始终以环境变量为准。
- 设置或修改密码（二选一）：在 `.env` 中配置 `COLAB2API_ADMIN_PASSWORD=<强密码>`；或进入 Web 控制台 → **日志与设置（Logs & Settings）** → **控制台安全锁** 在线设置。对外暴露的网关不允许关闭密码。
- 开启后，所有 `/admin/api/*` 管理接口均需携带签名 `HttpOnly` Cookie（在 HTTPS 反代下自动附带 `Secure` 属性）或自动化脚本使用的 `X-Admin-Token` 请求头；同时 CORS 会自动收紧，不再使用通配符放行。
- 可选 `COLAB2API_ALLOWED_HOSTS=gpu.example.com,*.corp.example`：拒绝其他 `Host` 头（回环地址和 `COLAB2API_PUBLIC_BASE_URL` 的域名始终放行）。
- 仅当网关前面已有外部鉴权（Cloudflare Access、oauth2-proxy 等）时，才可设置 `COLAB2API_INSECURE_NO_ADMIN_AUTH=1`，让管理 API 对所有客户端免密开放。
- 内置 ComfyUI 配方（`minimax-h3`、`comfyui-base`、导入的工作流）只让 ComfyUI 监听 `127.0.0.1:8187`，前面由一个校验 token 的反代占用 `:8188`（Cloudflare 隧道和 SSH 备用通道都指向这个端口）。请求必须携带节点的 worker token（`Authorization: Bearer ...`，网关会自动带上）；如需在浏览器里打开 ComfyUI 界面，先访问一次 `<隧道地址>/?c2a_token=<token>`（token 即节点的 `extra_config.auth_token`，也保存在 VM 的 `/content/comfyui_worker_token.txt`）。此前已部署的节点在重新部署前保持原有布局。

---

## 客户端接入示例

### OpenAI Python SDK（生图、视频与 vLLM 流式对话）

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://gpu.example.com/v1",
    api_key="sk-colab2api-default-...",
)

# 1. 调用 Qwen-Image-2.1-Turbo 或 FLUX.2 生图
img = client.images.generate(
    model="qwen-image-2.1-turbo",
    prompt="极简主义清水混凝土工作室，高山晨雾，中画幅电影胶片质感",
    size="1344x768",
)
print(img.data[0].url)

# 2. 流式调用部署在 Colab 上的 vllm-openai 大模型节点
stream = client.chat.completions.create(
    model="vllm-openai",
    messages=[{"role": "user", "content": "简明扼要地解释什么是 Speculative Decoding。"}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

### Gemini `/v1beta` REST 接入

```bash
curl -X POST "https://gpu.example.com/v1beta/models/qwen-image-2.1-turbo:generateContent" \
  -H "x-goog-api-key: sk-colab2api-default-..." \
  -H "Content-Type: application/json" \
  -d '{"contents":[{"role":"user","parts":[{"text":"阳极氧化铝合金合成器微距特写，柔和棚拍光"}]}]}'
```

### MCP 服务器接入（`/mcp` — Claude Desktop / Cursor / Antigravity）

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

### New API / Cherry Studio 上游渠道接入
- **渠道类型**：OpenAI 兼容（Custom / OpenAI）
- **Base URL**：`https://<你的域名或IP>:7860/v1`
- **API Key**：在 Colab2API「令牌与接入」中创建的 `sk-colab2api-...` 令牌
- **模型列表**：点击自动拉取 `/v1/models`（包含所有内置、自定义与别名映射模型）

---

## 项目目录结构

```text
colab2api/
├── main.py                         # FastAPI 入口、AdminAuth 与动态 CORS 中间件、/health
├── start_gateway.sh                # Linux/macOS 启动脚本（前台与 --daemon 守护模式）
├── start_gateway.bat               # Windows 智能启动脚本（Python 探测 + /health 就绪等待）
├── Dockerfile                      # Python 3.12 Slim 非 root 容器镜像 + HEALTHCHECK
├── docker-compose.yml              # 生产编排文件（持久化挂载 ./data 与 ./outputs）
├── requirements.txt                # Linux 服务器精简 Python 依赖清单
├── .env.example                    # 环境变量配置模板
├── deploy/
│   ├── colab2api.service           # systemd 安全加固服务配置
│   └── nginx.conf.example          # Nginx HTTPS 反代示例（SSE / WebSocket 调优）
├── colab2api/
│   ├── db.py / schemas.py          # SQLite WAL + Schema v2 增量迁移 + Pydantic v2 模型
│   ├── oauth_vault.py              # 独立文件式多账号 OAuth 凭证库与 PKCE 网页授权
│   ├── colab_engine.py             # Python 原生 Colab SDK、JWT 续期、Drive Hook、远程终端/文件
│   ├── ssh_bridge.py               # 跨平台 SSH-over-WS ProxyCommand 桥接工具
│   ├── colab_manager.py            # 节点部署编排器、实时 SSE 日志广播与闲置自动停机看门狗
│   ├── recipes.py                  # 内置配方（MiniMax-H3、Qwen-Image-2.1、FLUX.2、vLLM、ComfyUI）
│   ├── recipe_studio.py            # 自定义配方增删改查、克隆与 ComfyUI 工作流 JSON 自动导入器
│   ├── vram_estimator.py           # 三模态显存/磁盘/冷启动/CU 评估、兼容预检与安全上限缩放器
│   ├── model_hub.py                # 四站点开源模型实时检索与 URL 解析（HF / 魔搭 / Civitai / Ollama）
│   ├── hub_runtimes.py             # 三模态临时模型广场运行时（vLLM / Ollama / Diffusers 图像与视频）
│   ├── router.py / rate_limiter.py # 5 种路由策略、模型映射、三态熔断器、限流槽位与任务队列
│   ├── routes_openai.py            # /v1/* 网关、vLLM SSE 真流式透传、video_http 与自定义工作流执行
│   ├── routes_protocols.py         # Gemini /v1beta/* 适配与纯 FastAPI Streamable HTTP /mcp（10 工具）
│   ├── routes_admin.py             # 管理台 API、模型广场接口、冒烟自检、安全上限热重启与鉴权
│   ├── config_io.py                # 脱敏配置导出（含模型广场收藏与 HF_ENDPOINT）与 dry-run 差异预览导入
│   ├── admin_auth.py               # scrypt + HMAC HttpOnly 会话 / X-Admin-Token 与动态 CORS
│   └── webhooks.py                 # 飞书 / Slack / Discord / 通用 HMAC 异步告警分发器
├── web/
│   ├── index.html / styles.css / app.js # 零构建亮/暗双主题 Precision Studio SPA
│   └── js/
│       ├── charts.js               # 零 CDN 主题自适应 SVG 监控图表
│       ├── vm_drawer.js            # 3 标签页远程工作台（SSE 日志 / 终端 / 文件 + 冒烟自检 / OOM 自愈）
│       ├── model_hub.js            # 独立四站点开源模型广场与防 OOM 显存评估部署弹窗
│       ├── routing_views.js        # 路由与映射、批量任务队列与 Webhook 告警界面
│       ├── recipe_studio.js        # 配方市场、ComfyUI 导入器、配置备份与管理登录页
│       ├── command_palette.js      # Ctrl/Cmd+K 全局命令面板与统一确认弹窗
│       └── log_inspector.js        # 审计日志 Payload 检视器、cURL 生成、重放与导出
└── tests/                          # 完整自动化回归、安全默认项、模型广场与高并发压测套件（全程 Mock 零计费）
```

---

## 运行自动化测试（全程 Mock，不消耗任何 Colab 算力）

```bash
python -W error::ResourceWarning -m unittest discover -s tests -v
```

## 开源协议

基于 [MIT License](./LICENSE) 开源。使用 Google Colab 算力时请遵守 Google Colab 服务条款，并在不使用节点时利用内置的「闲置自动停机」或「紧急全停」功能避免不必要的计算单元消耗。
