/* ==========================================================================
   Colab2API · Frontend Control Console (Zero-Build ES Module)
   Owns: Dashboard (+ Zero-CDN SVG Analytics), Nodes (+ Test All, Circuit
         Breaker, Multi-Select Batch Stop, 3-Tab Workbench Drawer),
         Accounts & Orphans, Routing & Mappings, Task Queue & Batch,
         Webhooks, API Keys & Multi-Protocol Docs (OpenAI / Gemini / MCP),
         Dual-Mode Playground (H3 + Qwen-Image-2.1), Audit Logs & Settings.
   ========================================================================== */

import { renderAllAnalyticsCharts } from "./js/charts.js?v=3.1.1";
import { createWorkbenchDrawer } from "./js/vm_drawer.js?v=3.1.1";
import {
  createRoutingViewsController,
  buildGeminiSnippet,
  buildMcpSnippet,
} from "./js/routing_views.js?v=3.1.1";
import { createCommandPalette, confirmActionModal } from "./js/command_palette.js?v=3.1.1";
import { createRecipeStudioController } from "./js/recipe_studio.js?v=3.1.1";
import { createLogInspectorController } from "./js/log_inspector.js?v=3.1.1";
import { createModelHubController } from "./js/model_hub.js?v=3.1.1";

// Synchronized with colab2api/recipes.py GPU_CATALOG ground truth
const FALLBACK_GPUS = [
  { id: "G4", name: "NVIDIA RTX PRO 6000 (G4 · 96GB)", vram_gb: 96, ram_gb: 176, estimated_cu_per_hr: 13.5, supports_high_mem: false, description: "Blackwell 96GB 显存 · MiniMax-H3 BF16 全精度与高并发旗舰首选" },
  { id: "L4", name: "NVIDIA L4 (24GB)", vram_gb: 24, ram_gb: 53, estimated_cu_per_hr: 4.8, supports_high_mem: false, description: "高性价比 24GB 显存 · Qwen-Image-2.1 / FLUX.2 / vLLM 推荐" },
  { id: "A100", name: "NVIDIA A100 (80GB)", vram_gb: 80, ram_gb: 167, estimated_cu_per_hr: 11.8, supports_high_mem: true, description: "80GB HBM2e · 适合大模型高分辨率推理" },
  { id: "H100", name: "NVIDIA H100 (80GB)", vram_gb: 80, ram_gb: 167, estimated_cu_per_hr: 15.0, supports_high_mem: false, description: "Hopper 旗舰 80GB · 极致采样吞吐（单规格自带大内存）" },
  { id: "T4", name: "NVIDIA T4 (16GB)", vram_gb: 16, ram_gb: 51, estimated_cu_per_hr: 1.9, supports_high_mem: true, description: "经济型 16GB 显存 · 适合轻量 ComfyUI 工作流与调试" },
  { id: "CPU", name: "CPU Runtime", vram_gb: 0, ram_gb: 13, estimated_cu_per_hr: 0.1, supports_high_mem: true, description: "纯 CPU 运行时 · 仅用于低成本验证与轻量脚本" },
];

const FALLBACK_RECIPES = [
  {
    id: "minimax-h3",
    name: "MiniMax-H3 音视频同生",
    short_description: "ComfyUI + MiniMax-H3 BF16/INT8 + 32kHz 立体声 + Turbo 4/8步 LoRA",
    recommended_gpu: "G4",
    min_vram_gb: 48,
    estimated_cu_per_hr: 13.5,
    backend_type: "comfyui",
    category: "video",
    default_port: 8188,
    is_builtin: true,
    models: ["minimax-h3", "minimax-h3-bf16", "minimax-h3-int8", "minimax-h3-turbo"],
  },
  {
    id: "qwen-image-2.1",
    name: "Qwen-Image-2.1 生图/改图",
    short_description: "Turbo 8步极速生图与多图指令编辑，原生中英文排版",
    recommended_gpu: "L4",
    min_vram_gb: 24,
    estimated_cu_per_hr: 4.8,
    backend_type: "qwen_http",
    category: "image",
    default_port: 8189,
    is_builtin: true,
    models: ["qwen-image-2.1-turbo", "qwen-image-2.1", "qwen-image-edit-2.1"],
  },
  {
    id: "flux-2",
    name: "FLUX.2 高画质图像生成",
    short_description: "Diffusers FLUX.2 / Schnell 高清文生图，支持 Drive 权重缓存与 HF_TOKEN",
    recommended_gpu: "L4",
    min_vram_gb: 24,
    estimated_cu_per_hr: 4.8,
    backend_type: "qwen_http",
    category: "image",
    default_port: 8190,
    is_builtin: true,
    models: ["flux-2", "flux-2-dev", "flux-2-schnell"],
  },
  {
    id: "vllm-openai",
    name: "vLLM OpenAI LLM 推理服务",
    short_description: "启动 vLLM OpenAI 兼容服务器，通过 /v1/chat/completions 原生 SSE 流式输出",
    recommended_gpu: "L4",
    min_vram_gb: 24,
    estimated_cu_per_hr: 4.8,
    backend_type: "openai_http",
    category: "llm",
    default_port: 8000,
    is_builtin: true,
    models: ["vllm-openai", "Qwen/Qwen2.5-7B-Instruct"],
  },
  {
    id: "comfyui-base",
    name: "ComfyUI 基础环境",
    short_description: "纯净最新 ComfyUI + Cloudflare 公网隧道，按需自由扩展",
    recommended_gpu: "L4",
    min_vram_gb: 16,
    estimated_cu_per_hr: 4.8,
    backend_type: "comfyui",
    category: "general",
    default_port: 8188,
    is_builtin: true,
    models: ["comfyui-base"],
  },
];

const VIEW_META = {
  dashboard: { title: "总览 Dashboard", sub: "实时计算单元、SVG 遥测图表、GPU 节点池与多协议路由监控" },
  nodes: { title: "算力节点 Nodes", sub: "一键编排 Google Colab GPU 实例、熔断保护与 3 标签工程工作台" },
  recipes: { title: "配方市场 Recipe Studio", sub: "内置旗舰配方（FLUX.2 / vLLM）、自定义脚本与 ComfyUI Workflow JSON 导入" },
  "model-hub": { title: "开源模型广场 Model Hub", sub: "直连 Hugging Face / ModelScope / Civitai / Ollama，实时显存评估与防 OOM 一键部署" },
  accounts: { title: "账号池 Accounts", sub: "多账号独立 OAuth 保险库与云端游离会话防漏保护" },
  routing: { title: "路由与映射 Routing & Mappings", sub: "5 种智能负载均衡策略、渠道分组与模型别名重定向" },
  tasks: { title: "任务队列 Task Queue & Batch", sub: "异步生成队列、多提示词批量提交、自动重试与配额退还" },
  webhooks: { title: "告警通知 Webhooks", sub: "飞书 / Slack / Discord / Generic 运维与计费异常实时推送" },
  keys: { title: "令牌与接入 Keys & Docs", sub: "令牌限速治理与 OpenAI / Gemini / MCP 一键复制接入配置" },
  playground: { title: "在线演练场 Playground", sub: "MiniMax-H3 / Hub 音视频、图像生成改图、LLM 流式对话与 Raw API / MCP 实时调试" },
  logs: { title: "日志与设置 Logs & Settings", sub: "审计日志 Payload 检查器/重放、配置导入导出与控制台管理员安全锁" },
};

const H3_PRESETS = {
  ocean: "Cinematic drone shot over ocean waves crashing onto sunlit basalt cliffs at golden hour, realistic 35mm film grain. Audio: crisp ocean surf and gentle sea breeze.",
  cyber: "航拍雨夜东京霓虹街头，湿润沥青路面反射暖橙与青蓝霓虹灯影，镜头贴地平稳推进，一辆复古银色跑车驶过水洼溅起水花，35mm电影胶片颗粒质感。音频：绵密雨声、低沉引擎轰鸣与车轮压过积水的清脆水声。",
  tea: "静谧中式竹林茶室，清晨薄雾穿过木格窗格，琥珀色热茶从紫砂壶缓缓注入白瓷杯，茶雾袅袅升起，浅景深电影光影。音频：清脆流水倒茶声、微风拂过竹叶与远处清幽古琴。",
};

const QWEN_PRESETS = {
  industrial: '工业设计棚拍特写，一台阳极氧化铝与磨砂黑玻璃材质的桌面音频合成器，精密旋钮与微弱琥珀色 LED 刻度灯，顶部印有清晰锐利的白色丝印文字 "COLAB2API"，柔光箱侧逆光，85mm 定焦微距，超高清晰度。',
  poster: '极简瑞士国际主义设计风格展览海报，清爽矿石灰背景，大号粗黑中文标题「云端算力工坊」，副标题「2026 开放生成式媒体网关」，几何钴蓝色网格与精细等宽参数标注，印刷级锐度。',
  arch: "Architectural daylight photograph of a cantilevered concrete and glass studio overlooking alpine mist, crisp shadows, medium format Hasselblad color science, natural atmosphere.",
  edit_sunset: "保持画面主体与构图不变，将整体光线调整为温暖的黄金时刻日落逆光，天空加入柔和的琥珀色云层与自然空气透视。",
};

const CHAT_PRESETS = {
  intro: "请用 2 句话简洁介绍你的身份、专长以及部署在 Colab2API 云端 GPU 网关上的优势。",
  code: "用 Python 写一个支持指数退避重试的 async httpx 请求包装函数，带完整类型标注与简洁注释。",
  translate: "请将以下术语准确翻译为中文并各附一句技术解释：KV Cache, Flash Attention, Sequential CPU Offload, Speculative Decoding。",
};

const STATUS_LABELS = {
  online: { text: "在线", cls: "pill-online" },
  provisioning: { text: "分配 GPU 中", cls: "pill-deploying" },
  installing: { text: "安装环境中", cls: "pill-deploying" },
  downloading: { text: "拉取权重中", cls: "pill-deploying" },
  starting: { text: "启动隧道中", cls: "pill-deploying" },
  stopping: { text: "停机释放中", cls: "pill-deploying" },
  stopped: { text: "已停机", cls: "pill-stopped" },
  idle: { text: "待机", cls: "pill-idle" },
  offline: { text: "离线", cls: "pill-error" },
  error: { text: "异常", cls: "pill-error" },
};

const HIGH_MEM_UNSUPPORTED_GPUS = new Set(["G4", "L4", "H100", "V5E1", "V6E1"]);

const TOKEN_STATUS_LABELS = {
  valid: { text: "凭证有效", cls: "pill-online" },
  expiring_soon: { text: "即将过期", cls: "pill-busy" },
  expired: { text: "已过期", cls: "pill-error" },
  reauth_required: { text: "需重新授权", cls: "pill-error" },
  unlinked: { text: "未绑定凭证", cls: "pill-idle" },
};

const DEPLOY_STAGES = ["provisioning", "installing", "downloading", "starting", "online"];
const DEPLOYING_SET = new Set(["provisioning", "installing", "downloading", "starting"]);

const state = {
  activeView: "dashboard",
  dashboard: null,
  playgroundToken: null,
  keyringAvailable: true,
  keyringReason: null,
  accounts: [],
  nodes: [],
  recipes: FALLBACK_RECIPES,
  gpus: FALLBACK_GPUS,
  keys: [],
  revealedKeyIds: new Set(),
  jobs: [],
  logs: [],
  modelsCatalog: [],
  settings: null,
  nodeFilter: "all",
  selectedNodeIds: new Set(),
  nodeSmokeResults: new Map(),

  // Analytics charts
  analyticsRange: "24h",
  analytics: null,

  // Account onboarding modal
  accountModalTab: "oauth",
  oauthFlow: null,

  // Deploy wizard
  wizardRecipeId: "minimax-h3",
  wizardGpuTier: "G4",
  wizardFallbackTouched: false,

  // Adopt modal
  adoptContext: null,

  // SSH info modal
  sshInfo: null,

  // Docs
  docTab: "python",

  // Playground
  pgStudio: "minimax",
  h3: {
    mode: "t2v",
    precision: "bf16",
    speed: "turbo_8",
    currentClip: null,
    activeJobId: null,
  },
  qwen: {
    mode: "generate",
    model: "qwen-image-2.1-turbo",
    size: "1024x1024",
    n: 1,
    currentImage: null,
    batchImages: [],
    compareMode: false,
    lastEditSourceUrl: null,
    editSourceMap: new Map(),
    generating: false,
  },
  chat: {
    messages: [],
    streaming: false,
    abortController: null,
    lastReply: "",
  },

  // Theme & Anti-Flicker Render Signatures
  theme: "light",
  lastDashNodesSig: "",
  lastDashLogsSig: "",
  lastNodesSig: "",
};

// ==========================================================================
// DOM & UTILITIES
// ==========================================================================
const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "").replace(/[&<>"']/g, (m) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[m]));
}

function getOriginUrl() {
  const winOrigin =
    typeof window !== "undefined" &&
    window.location &&
    window.location.origin &&
    window.location.origin !== "null"
      ? window.location.origin.replace(/\/+$/, "")
      : "";
  const configured = state.dashboard?.gateway_base_url;
  if (configured && /^https?:\/\//i.test(configured)) {
    const clean = configured.replace(/\/+$/, "");
    // Prefer explicit non-loopback configured public URL (e.g. behind Nginx/Caddy);
    // otherwise stay dynamic on window.location.origin so host/port always match.
    const isLoopback = /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/i.test(clean);
    if (!isLoopback || !winOrigin) {
      return clean;
    }
  }
  return winOrigin;
}

function getBaseUrl() {
  const origin = getOriginUrl();
  return origin ? `${origin}/v1` : "/v1";
}

let workbenchDrawer = null;
let routingViews = null;
let commandPalette = null;
let recipeStudio = null;
let logInspector = null;
let modelHub = null;

// ==========================================================================
// DUAL THEME CONTROLLER (Mineral Light Studio <-> Obsidian Precision Dark)
// ==========================================================================
function getTheme() {
  try {
    const saved = localStorage.getItem("colab2api_theme");
    if (saved === "dark" || saved === "light") return saved;
  } catch (_) {}
  return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
}

function applyTheme(theme, persist = true) {
  const next = theme === "dark" ? "dark" : "light";
  state.theme = next;
  document.documentElement.setAttribute("data-theme", next);
  if (persist) {
    try {
      localStorage.setItem("colab2api_theme", next);
    } catch (_) {}
  }
  const lbl = $("themeToggleLabel");
  if (lbl) lbl.textContent = next === "dark" ? "亮色" : "暗色";
  const btn = $("btnThemeToggle");
  if (btn) {
    btn.setAttribute("aria-pressed", next === "dark" ? "true" : "false");
    btn.title = next === "dark" ? "切换至 Mineral Light 明亮主题" : "切换至 Obsidian Dark 深色主题";
  }
  // Re-render SVG charts cleanly so theme palette is instantly reflected
  if (state.activeView === "dashboard" && $("chartTrafficCard")) {
    renderAnalyticsCharts();
  }
}

function toggleTheme() {
  const next = state.theme === "dark" ? "light" : "dark";
  applyTheme(next, true);
  toast(next === "dark" ? "已切换至 Obsidian Dark 深色主题" : "已切换至 Mineral Light 明亮主题", "info");
}

function isUiOverlayActive() {
  if (document.querySelector(".modal-backdrop.open")) return true;
  if (workbenchDrawer?.isOpen()) return true;
  if (logInspector?.isOpen()) return true;
  if (commandPalette?.isOpen()) return true;
  if (recipeStudio?.isLoginGateOpen()) return true;
  const active = document.activeElement;
  if (active && ["INPUT", "TEXTAREA", "SELECT"].includes(active.tagName)) return true;
  return false;
}

function getPlaygroundHeaders(extra = {}) {
  const headers = { "x-colab2api-playground": "1", ...extra };
  if (state.playgroundToken) {
    headers["X-Playground-Token"] = state.playgroundToken;
  }
  return headers;
}

function basenameOfPath(p) {
  if (!p) return "";
  const parts = String(p).split(/[\\/]/);
  return parts[parts.length - 1] || p;
}

function tokenStatusPillHtml(status) {
  const info = TOKEN_STATUS_LABELS[status] || { text: status || "未知", cls: "pill-idle" };
  return `<span class="status-pill ${info.cls}">${escapeHtml(info.text)}</span>`;
}

function isoToDatetimeLocal(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function datetimeLocalToIso(val) {
  if (!val) return null;
  const d = new Date(val);
  if (Number.isNaN(d.getTime())) return null;
  return d.toISOString().replace(/\.\d{3}Z$/, "Z");
}

function toast(message, kind = "info") {
  const stack = $("toastStack");
  if (!stack) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transform = "translateY(6px)";
    el.style.transition = "opacity 0.2s, transform 0.2s";
    setTimeout(() => el.remove(), 220);
  }, 3200);
}

async function copyText(text, label = "已复制到剪贴板") {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    toast(label, "ok");
    return true;
  } catch (err) {
    toast(`复制失败：${err.message}`, "err");
    return false;
  }
}

function extractList(data, ...keys) {
  if (Array.isArray(data)) return data;
  if (!data || typeof data !== "object") return [];
  for (const k of keys) {
    if (Array.isArray(data[k])) return data[k];
  }
  return [];
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const ct = res.headers.get("content-type") || "";
  let body = null;
  if (ct.includes("application/json")) {
    body = await res.json().catch(() => null);
  } else {
    body = await res.text().catch(() => "");
  }
  if (!res.ok) {
    const detail =
      (body && typeof body === "object" && (body.detail || body.error?.message || body.message)) ||
      (typeof body === "string" && body.slice(0, 200)) ||
      `HTTP ${res.status}`;
    if (
      res.status === 401 &&
      typeof url === "string" &&
      url.startsWith("/admin/api") &&
      String(detail).includes("admin_auth_required")
    ) {
      recipeStudio?.showAdminLoginGate("管理员密码保护已启用，请登录后继续管理控制台。");
    } else if (
      res.status === 403 &&
      typeof url === "string" &&
      url.startsWith("/admin/api") &&
      body &&
      typeof body === "object" &&
      body.error === "admin_auth_not_configured"
    ) {
      recipeStudio?.showAdminLoginGate(
        typeof detail === "string" ? detail : "未设置管理员密码，管理 API 目前只接受网关本机直连。",
        { localOnlyBlocked: true }
      );
    }
    const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    err.status = res.status;
    err.body = body;
    throw err;
  }
  return body;
}

function fmtNum(val, digits = 2, fallback = "--") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return fallback;
  return Number(val).toFixed(digits);
}

function fmtTime(iso) {
  if (!iso) return "--";
  const d = new Date(iso.includes("T") ? iso : iso.replace(" ", "T"));
  if (Number.isNaN(d.getTime())) return String(iso);
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function computeIdleCountdown(node) {
  if (!node.auto_idle_minutes || node.auto_idle_minutes <= 0) return "自动停机已关闭";
  if (typeof node.idle_remaining_sec === "number") {
    const remMin = Math.max(0, Math.ceil(node.idle_remaining_sec / 60));
    return remMin <= 0 ? "即将触发闲置停机" : `约 ${remMin} 分钟后闲置停机`;
  }
  if (node.status !== "online") return `闲置 ${node.auto_idle_minutes}m 自动停机`;
  const ref = node.last_used_at || node.started_at || node.updated_at;
  if (!ref) return `闲置 ${node.auto_idle_minutes}m 自动停机`;
  const ts = Date.parse(ref.endsWith("Z") || ref.includes("+") ? ref : ref.replace(" ", "T") + "Z");
  if (Number.isNaN(ts)) return `闲置 ${node.auto_idle_minutes}m 自动停机`;
  const elapsedMin = (Date.now() - ts) / 60000;
  const rem = Math.max(0, Math.round(node.auto_idle_minutes - elapsedMin));
  return rem <= 0 ? "即将触发闲置停机" : `约 ${rem} 分钟后闲置停机`;
}

function maskKey(secret) {
  if (!secret || secret.length < 16) return secret || "";
  return `${secret.slice(0, 14)}••••${secret.slice(-4)}`;
}

function statusPillHtml(status) {
  const info = STATUS_LABELS[status] || { text: status || "未知", cls: "pill-idle" };
  return `<span class="status-pill ${info.cls}">${escapeHtml(info.text)}</span>`;
}

function getAllOrphans() {
  const out = [];
  for (const acc of state.accounts) {
    const list = Array.isArray(acc.orphan_sessions) ? acc.orphan_sessions : [];
    for (const s of list) {
      if (s && s.is_orphan !== false) {
        out.push({ ...s, account_id: s.account_id || acc.id, account_email: acc.email || acc.name });
      }
    }
  }
  return out;
}

// ==========================================================================
// NAVIGATION & MODALS
// ==========================================================================
function switchView(view) {
  if (!VIEW_META[view]) return;
  if (state.activeView === "playground" && view !== "playground") {
    stopH3Scope();
  }
  state.activeView = view;

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  document.querySelectorAll(".view-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.dataset.view === view);
  });

  $("viewTitle").textContent = VIEW_META[view].title;
  $("viewSubtitle").textContent = VIEW_META[view].sub;

  // Close mobile sidebar if open
  $("sidebar").classList.remove("open");
  $("sidebarScrim").classList.remove("open");

  // Trigger contextual refresh
  if (view === "dashboard") { loadDashboard(); loadAnalytics(); }
  else if (view === "nodes") loadNodes();
  else if (view === "recipes") recipeStudio?.loadAllRecipes();
  else if (view === "model-hub") modelHub?.onViewActivated();
  else if (view === "accounts") loadAccounts();
  else if (view === "routing") { loadSettings(); routingViews?.loadRoutingView(); }
  else if (view === "tasks") routingViews?.loadTasksView();
  else if (view === "webhooks") routingViews?.loadWebhooksView();
  else if (view === "keys") { loadKeys(); loadModelsCatalog(); }
  else if (view === "playground") { loadNodes(); loadJobs(); renderRawKeyOptions(); }
  else if (view === "logs") {
    logInspector?.loadLogs(false);
    loadSettings();
    recipeStudio?.loadAdminAuthStatus();
  }
}

function openModal(id) {
  const el = $(id);
  if (el) el.classList.add("open");
}

function closeAllModals() {
  document.querySelectorAll(".modal-backdrop.open").forEach((m) => m.classList.remove("open"));
}

// ==========================================================================
// DATA LOADERS
// ==========================================================================
function syncDynamicRecipeSelects() {
  const enabledRecipes = (state.recipes || []).filter((r) => r.enabled !== false);
  const badge = $("navRecipesBadge");
  if (badge) badge.textContent = String((state.recipes || []).length);

  ["manualRecipe", "adoptRecipe"].forEach((selId) => {
    const sel = $(selId);
    if (!sel || !enabledRecipes.length) return;
    const prev = sel.value;
    sel.innerHTML = enabledRecipes
      .map((r) => `<option value="${escapeHtml(r.id)}">${escapeHtml(r.name || r.id)} (${escapeHtml(r.backend_type || "comfyui")})</option>`)
      .join("");
    if (prev && enabledRecipes.some((r) => r.id === prev)) {
      sel.value = prev;
    }
  });
}

async function loadRecipesAndGpus() {
  try {
    let data;
    try {
      data = await apiFetch("/admin/api/recipes/all");
    } catch (err) {
      if (err.status === 401) throw err;
      data = await apiFetch("/admin/api/recipes?include_all=true");
    }
    const recipes = extractList(data, "items", "all_items", "recipes");
    if (recipes.length) state.recipes = recipes;
    const gpus = extractList(data, "gpus", "gpu_options");
    if (gpus.length) state.gpus = gpus;
    syncDynamicRecipeSelects();
  } catch (_) {
    // Keep clean fallback catalog
  }
}

async function loadDashboard() {
  try {
    const d = await apiFetch("/admin/api/dashboard");
    state.dashboard = d;
    if (d.playground_token) state.playgroundToken = d.playground_token;
    if (typeof d.keyring_available === "boolean") state.keyringAvailable = d.keyring_available;
    if (d.keyring_reason !== undefined) state.keyringReason = d.keyring_reason;
    if (Array.isArray(d.nodes)) state.nodes = d.nodes;
    if (Array.isArray(d.accounts)) state.accounts = d.accounts;
    const baseEl = $("sidebarBaseUrl");
    if (baseEl) baseEl.textContent = getBaseUrl();
    setGatewayHealth(true);
    renderTopTelemetry();
    renderDashboard();
    updatePlaygroundNodeBanner();
    renderDocSnippet();
  } catch (_) {
    setGatewayHealth(false);
  }
}

async function loadAnalytics(range = state.analyticsRange) {
  state.analyticsRange = range === "7d" ? "7d" : "24h";
  try {
    const data = await apiFetch(`/admin/api/analytics?range=${encodeURIComponent(state.analyticsRange)}`);
    state.analytics = data;
  } catch (_) {
    // Keep last known or render clean empty-state grid
  }
  renderAnalyticsCharts();
}

function renderAnalyticsCharts() {
  const containers = {
    traffic: $("chartTrafficCard"),
    latency: $("chartLatencyCard"),
    cu: $("chartCuCard"),
    models: $("chartModelsCard"),
  };
  if (!containers.traffic) return;
  const m = computeSummaryMetrics();
  renderAllAnalyticsCharts(containers, state.analytics, state.analyticsRange, {
    totalCu: m.totalCu,
    burnRate: m.burnRate,
    onlineNodes: m.onlineNodes,
    totalNodes: m.totalNodes,
    nodes: state.nodes,
    modelsCatalog: state.modelsCatalog,
  });
}

async function loadNodes() {
  try {
    const data = await apiFetch("/admin/api/nodes");
    state.nodes = extractList(data, "nodes", "items");
    renderNodes();
    renderTopTelemetry();
    updatePlaygroundNodeBanner();
    const activeWb = workbenchDrawer?.getActiveNodeId?.();
    if (activeWb) {
      const cur = state.nodes.find((n) => n.id === activeWb);
      if (cur) workbenchDrawer.refreshNodeMeta(cur);
    }
  } catch (err) {
    toast(`加载节点列表失败：${err.message}`, "err");
  }
}

async function loadAccounts() {
  try {
    const data = await apiFetch("/admin/api/accounts");
    if (typeof data?.keyring_available === "boolean") state.keyringAvailable = data.keyring_available;
    if (data?.keyring_reason !== undefined) state.keyringReason = data.keyring_reason;
    state.accounts = extractList(data, "accounts", "items");
    renderAccounts();
    renderTopTelemetry();
  } catch (err) {
    toast(`加载账号失败：${err.message}`, "err");
  }
}

async function loadKeys() {
  try {
    const data = await apiFetch("/admin/api/keys");
    state.keys = extractList(data, "keys", "items");
    renderKeys();
    renderDocKeyOptions();
    renderDocSnippet();
  } catch (err) {
    toast(`加载 API 令牌失败：${err.message}`, "err");
  }
}

async function loadModelsCatalog() {
  try {
    if (!state.playgroundToken) {
      await loadDashboard();
    }
    const data = await apiFetch("/v1/models", {
      headers: getPlaygroundHeaders(),
    });
    state.modelsCatalog = extractList(data, "data", "models", "items");
    renderDocModelsTable();
  } catch (_) {}
}

async function loadJobs(autoSelectVideo = false) {
  try {
    const data = await apiFetch("/admin/api/jobs");
    state.jobs = extractList(data, "jobs", "items");
    renderH3Reel(autoSelectVideo);
    renderQwenGallery();

    // Auto-attach active running video job
    if (!state.h3.activeJobId) {
      const running = state.jobs.find(
        (j) => (j.job_type || "video") === "video" && ["queued", "uploading", "running", "downloading"].includes(j.status)
      );
      if (running) attachH3RunningJob(running.id || running.job_id);
    }
  } catch (_) {}
}

async function loadLogs() {
  try {
    const statusFilter = $("logStatusFilter").value;
    const search = $("logSearchInput").value.trim();
    const qs = new URLSearchParams({ limit: "150" });
    if (search) qs.set("search", search);
    const data = await apiFetch(`/admin/api/logs?${qs.toString()}`);
    let items = extractList(data, "logs", "items");
    if (statusFilter === "ok") {
      items = items.filter((r) => r.status_code >= 200 && r.status_code < 400);
    } else if (statusFilter === "err") {
      items = items.filter((r) => r.status_code >= 400);
    }
    state.logs = items;
    renderLogsTable();
  } catch (err) {
    toast(`加载调用日志失败：${err.message}`, "err");
  }
}

async function loadSettings() {
  try {
    const data = await apiFetch("/admin/api/settings");
    state.settings = data?.settings || data;
    renderSettings();
  } catch (_) {}
}

function setGatewayHealth(ok) {
  const dot = $("gwHealthDot");
  const txt = $("gwHealthText");
  if (!dot || !txt) return;
  dot.className = `status-dot ${ok ? "dot-online" : "dot-danger"}`;
  txt.textContent = ok ? "网关在线" : "连接重试中";
}

// ==========================================================================
// RENDER: TOP TELEMETRY & DASHBOARD
// ==========================================================================
function computeSummaryMetrics() {
  const d = state.dashboard || {};
  const k = d.kpis || d;
  const accounts = state.accounts || [];
  const nodes = state.nodes || [];

  const hasAnyBalance =
    k.total_balance_cu !== undefined ||
    k.total_cu_balance !== undefined ||
    accounts.some((a) => a.balance_cu !== null && a.balance_cu !== undefined);
  const totalCu =
    k.total_balance_cu ??
    k.total_cu_balance ??
    accounts.reduce((sum, a) => sum + (Number(a.balance_cu) || 0), 0);

  const burnRate =
    k.total_burn_rate_cu_hr ??
    k.total_usage_rate_cu_hr ??
    accounts.reduce((sum, a) => sum + (Number(a.usage_rate_cu_hr) || 0), 0);

  const onlineNodes = k.online_nodes ?? nodes.filter((n) => n.status === "online").length;
  const idleNodes = k.idle_nodes ?? nodes.filter((n) => n.status === "idle").length;
  const activeCloudVms =
    k.active_cloud_assignments ??
    accounts.reduce((sum, a) => sum + (Number(a.active_assignments) || 0), 0);
  const totalNodes = k.total_nodes ?? nodes.length;
  const req24h = k.requests_24h ?? d.stats_24h?.total_requests ?? 0;
  const successRate = k.success_rate_24h ?? d.stats_24h?.success_rate ?? null;
  const avgLatency = k.avg_latency_ms_24h ?? d.stats_24h?.avg_latency_ms ?? null;
  const activeJobs =
    typeof k.active_jobs === "number"
      ? k.active_jobs
      : Array.isArray(d.active_jobs)
      ? d.active_jobs.length
      : state.jobs.filter((j) => ["queued", "uploading", "running", "downloading"].includes(j.status)).length;
  const orphans = getAllOrphans();

  return {
    totalCu: hasAnyBalance ? Number(totalCu) : null,
    burnRate: Number(burnRate) || 0,
    onlineNodes: Number(onlineNodes) || 0,
    idleNodes: Number(idleNodes) || 0,
    activeCloudVms: Number(activeCloudVms) || 0,
    totalNodes: Number(totalNodes) || 0,
    req24h: Number(req24h) || 0,
    successRate: successRate !== null && successRate !== undefined ? Number(successRate) : null,
    avgLatency: avgLatency !== null && avgLatency !== undefined ? Number(avgLatency) : null,
    activeJobs: Number(activeJobs) || 0,
    orphans,
  };
}

function renderTopTelemetry() {
  const m = computeSummaryMetrics();
  $("topCuBalance").textContent = m.totalCu !== null ? `${fmtNum(m.totalCu, 1)} CU` : "-- CU";
  $("topBurnRate").textContent = `${fmtNum(m.burnRate, 2)} CU/hr`;
  $("topNodesOnline").textContent =
    m.activeCloudVms > m.onlineNodes
      ? `${m.onlineNodes} / ${m.totalNodes} (云端 ${m.activeCloudVms})`
      : `${m.onlineNodes} / ${m.totalNodes}`;

  const burning = m.burnRate > 0.001;
  $("topCuMeter").classList.toggle("burning", burning);

  const navBadge = $("navOnlineBadge");
  navBadge.textContent = String(m.onlineNodes);
  navBadge.classList.toggle("has-online", m.onlineNodes > 0);

  const orphanBadge = $("navOrphanBadge");
  if (m.orphans.length > 0) {
    orphanBadge.textContent = String(m.orphans.length);
    orphanBadge.classList.remove("hidden");
  } else {
    orphanBadge.classList.add("hidden");
  }

  const tasksBadge = $("navActiveTasksBadge");
  if (tasksBadge) {
    const queuedTasks = Number(state.dashboard?.kpis?.queued_tasks || 0);
    const totalPending = m.activeJobs + queuedTasks;
    if (totalPending > 0) {
      tasksBadge.textContent = String(totalPending);
      tasksBadge.classList.remove("hidden");
    } else {
      tasksBadge.classList.add("hidden");
    }
  }
}

function renderDashboard() {
  const m = computeSummaryMetrics();

  // Keep Dashboard SVG Analytics synchronized with live KPI / node state
  renderAnalyticsCharts();

  // KPI Strip
  $("kpiBalance").innerHTML = `${m.totalCu !== null ? fmtNum(m.totalCu, 2) : "--"} <small>CU</small>`;
  const defaultAcc = state.accounts.find((a) => a.is_default) || state.accounts[0];
  $("kpiBalanceSub").textContent = state.accounts.length
    ? `${state.accounts.length} 个账号 · ${defaultAcc?.email || defaultAcc?.name || "已配置"}`
    : "尚未配置 Colab 账号";

  $("kpiBurnRate").innerHTML = `${fmtNum(m.burnRate, 2)} <small>CU/hr</small>`;
  const burning = m.burnRate > 0.001;
  $("kpiBurnCell").classList.toggle("cell-burning", burning);
  const burnPill = $("kpiBurnStatus");
  if (burning) {
    burnPill.textContent = "计费运行中";
    burnPill.className = "status-pill pill-busy";
    const hrsLeft = m.totalCu !== null && m.burnRate > 0 ? `约可运行 ${(m.totalCu / m.burnRate).toFixed(1)} 小时` : "正在消耗计算单元";
    $("kpiBurnSub").textContent = `${hrsLeft} · 注意闲置关机`;
  } else {
    burnPill.textContent = "零计费待机";
    burnPill.className = "status-pill pill-online";
    $("kpiBurnSub").textContent = "当前无计费中的 Colab 实例";
  }

  $("kpiOnlineNodes").innerHTML = `${m.onlineNodes} <small>/ ${m.totalNodes}</small>`;
  const manualCount = state.nodes.filter((n) => n.source === "manual").length;
  const cloudPart = m.activeCloudVms > 0 ? `云端存活 ${m.activeCloudVms} 台 · ` : "";
  const idlePart = m.idleNodes > 0 ? `待续跑 ${m.idleNodes} · ` : "";
  $("kpiNodesSub").textContent = `${cloudPart}${idlePart}活跃任务 ${m.activeJobs} · 外部渠道 ${manualCount}`;

  $("kpiReqCount").innerHTML = `${m.req24h} <small>req</small>`;
  const rateStr = m.successRate !== null ? `${fmtNum(m.successRate, 1)}%` : "--%";
  const latStr = m.avgLatency !== null ? `${Math.round(m.avgLatency)} ms` : "-- ms";
  $("kpiReqSub").textContent = `成功率 ${rateStr} · 平均延迟 ${latStr}`;

  // Orphan banner
  const orphanBanner = $("dashOrphanBanner");
  if (m.orphans.length > 0) {
    orphanBanner.classList.remove("hidden");
    const hw = m.orphans.map((o) => o.hardware_label || o.accelerator || "GPU").join("、");
    $("dashOrphanText").textContent = `发现 ${m.orphans.length} 个未纳管的云端 Colab 实例（${hw}），可能正在持续消耗计算单元。`;
  } else {
    orphanBanner.classList.add("hidden");
  }

  // Active Nodes panel (diff-guarded to eliminate 8s hover/focus flicker)
  const dashNodes = $("dashNodesList");
  const interestingNodes = state.nodes.filter((n) => n.status === "online" || DEPLOYING_SET.has(n.status));
  const listToShow = interestingNodes.length ? interestingNodes : state.nodes.slice(0, 4);
  const dashNodesSig = JSON.stringify(
    listToShow.map((n) => [
      n.id, n.name, n.status, n.vram_used_gb, n.vram_total_gb,
      n.vram_utilization_pct, n.vram_watermark_alert,
      n.oom_count, n.degraded_mode, n.offload_mode,
      n.queue_running, n.queue_pending, n.auto_idle_minutes,
    ])
  );
  if (dashNodesSig !== state.lastDashNodesSig || !dashNodes.children.length) {
    state.lastDashNodesSig = dashNodesSig;
    if (!listToShow.length) {
      dashNodes.innerHTML = `
        <div class="empty-block">
          <h3>当前没有托管中的 GPU 节点</h3>
          <p>点击下方按钮一键在 Google Colab 上部署 MiniMax-H3、Qwen-Image-2.1、FLUX.2 或 vLLM，或直接接入已有的外部服务地址。</p>
          <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;">
            <button type="button" class="btn btn-sm btn-primary" data-dash-deploy="minimax-h3">一键部署 MiniMax-H3</button>
            <button type="button" class="btn btn-sm btn-secondary" data-dash-deploy="qwen-image-2.1">一键部署 Qwen-Image-2.1</button>
          </div>
        </div>`;
      dashNodes.querySelectorAll("[data-dash-deploy]").forEach((b) => {
        b.addEventListener("click", () => openDeployWizard(b.dataset.dashDeploy));
      });
    } else {
      dashNodes.innerHTML = listToShow.map((n) => renderDashNodeItem(n)).join("");
      bindNodeCardActions(dashNodes);
    }
  }

  // Recent Logs panel (diff-guarded + clickable to open Audit Log Inspector)
  const recentLogs = extractList(state.dashboard, "recent_logs");
  const feed = $("dashRecentLogs");
  const dashLogsSig = JSON.stringify(
    recentLogs.slice(0, 10).map((l) => [l.id, l.status_code, l.latency_ms, l.created_at])
  );
  if (dashLogsSig !== state.lastDashLogsSig || !feed.children.length) {
    state.lastDashLogsSig = dashLogsSig;
    if (!recentLogs.length) {
      feed.innerHTML = `<div class="empty-block">暂无 API 调用记录<br/><span class="field-hint">前往「令牌与接入」复制代码或使用「在线演练场」发起请求。</span></div>`;
    } else {
      feed.innerHTML = recentLogs.slice(0, 10).map((log) => {
        const ok = log.status_code >= 200 && log.status_code < 400;
        return `
          <div class="log-feed-item log-row-clickable" data-dash-inspect="${escapeHtml(log.id)}" role="button" tabindex="0">
            <div class="log-feed-main">
              <div class="log-feed-path mono">${escapeHtml(log.method || "POST")} ${escapeHtml(log.endpoint || "")}</div>
              <div class="log-feed-sub mono">${escapeHtml(fmtTime(log.created_at))} · ${escapeHtml(log.model || "gateway")} · ${escapeHtml(log.node_name || log.node_id || "-")}</div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;">
              <span class="field-hint mono">${Math.round(log.latency_ms || 0)}ms</span>
              <span class="status-pill ${ok ? "pill-online" : "pill-error"}">${log.status_code}</span>
            </div>
          </div>`;
      }).join("");
      feed.querySelectorAll("[data-dash-inspect]").forEach((row) => {
        const trigger = () => logInspector?.openInspector(Number(row.dataset.dashInspect));
        row.addEventListener("click", trigger);
        row.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            trigger();
          }
        });
      });
    }
  }
}

function vramWatermarkPillHtml(node) {
  const alert = String(node?.vram_watermark_alert || "ok").toLowerCase();
  const throttled = Boolean(node?.vram_throttled);
  if (alert !== "high" && alert !== "critical" && !throttled) return "";
  const pct =
    typeof node?.vram_utilization_pct === "number"
      ? `${Math.round(node.vram_utilization_pct)}%`
      : node?.vram_total_gb > 0
      ? `${Math.round((node.vram_used_gb / node.vram_total_gb) * 100)}%`
      : "";
  const cls = alert === "critical" ? "pill-error" : "pill-busy";
  const tip = `当前实时显存占用 ${pct || "高水位"}，路由层已自动将该节点有效并发限制为 ${node?.effective_max_concurrency ?? 1} 以防止 OOM`;
  return `<span class="status-pill ${cls}" title="${escapeHtml(tip)}">显存高水位 (自动限并发=1)</span>`;
}

function getNodeOomTelemetry(node) {
  const rt = node?.extra_config?._runtime_telemetry || {};
  const oomCount = Number(node?.oom_count ?? rt.oom_count ?? 0) || 0;
  const degraded = Boolean(node?.degraded_mode ?? rt.degraded_mode);
  const offloadMode = String(
    node?.offload_mode || rt.offload_mode || node?.extra_config?.vram_limits?.offload_mode || ""
  );
  const activeLimits = node?.active_limits || rt.active_limits || node?.extra_config?.vram_limits || null;
  const lastOomAt = node?.last_oom_at || rt.last_oom_at || null;
  return {
    oomCount,
    degraded,
    offloadMode,
    activeLimits,
    lastOomAt,
    isOomDegraded: degraded || oomCount > 0,
  };
}

function formatVramLimitsBrief(limits, { skipOffload = false } = {}) {
  if (!limits || typeof limits !== "object") return "";
  const bits = [];
  if (!skipOffload && limits.offload_mode) bits.push(`offload=${limits.offload_mode}`);
  if (limits.max_model_len) bits.push(`ctx=${limits.max_model_len}`);
  else if (limits.num_ctx) bits.push(`num_ctx=${limits.num_ctx}`);
  if (limits.max_width && limits.max_height) {
    bits.push(`res=${limits.max_width}×${limits.max_height}`);
  } else if (limits.max_resolution) {
    bits.push(`res=${limits.max_resolution}`);
  }
  if (limits.max_frames) bits.push(`frames=${limits.max_frames}`);
  if (limits.gpu_memory_utilization !== undefined && limits.gpu_memory_utilization !== null) {
    bits.push(`gpu_util=${limits.gpu_memory_utilization}`);
  }
  if (limits.num_parallel !== undefined && limits.num_parallel !== null) {
    bits.push(`parallel=${limits.num_parallel}`);
  }
  if (limits.dtype) bits.push(`dtype=${limits.dtype}`);
  return bits.join(" · ");
}

function oomDegradedPillHtml(node) {
  const { oomCount, offloadMode, activeLimits, isOomDegraded } = getNodeOomTelemetry(node);
  if (!isOomDegraded) return "";
  const cls = oomCount > 0 ? "pill-error" : "pill-busy";
  const label = oomCount > 0 ? `OOM 自愈降级 (${oomCount}次)` : "OOM 自愈降级";
  const limText = formatVramLimitsBrief(activeLimits, { skipOffload: Boolean(offloadMode) });
  const tip = [
    "Worker 检测到 CUDA OOM 并触发自愈降级",
    offloadMode ? `Offload: ${offloadMode}` : "",
    limText ? `当前上限: ${limText}` : "",
    "可点击「应用安全显存上限并热重启」固化更安全参数",
  ].filter(Boolean).join(" · ");
  return `<span class="status-pill ${cls}" title="${escapeHtml(tip)}">${escapeHtml(label)}</span>`;
}

function formatSmokeDetail(res) {
  const ok = Boolean(res?.ok);
  const parts = [];
  if (typeof res?.detail === "string" && res.detail.trim()) {
    parts.push(res.detail.trim());
  }
  const sample = res?.sample_output;
  if (typeof sample === "string" && sample.trim()) {
    if (!parts.some((p) => p.includes(sample.trim()))) parts.push(sample.trim());
  } else if (sample && typeof sample === "object") {
    if (typeof sample.text === "string" && sample.text.trim()) {
      const txt = sample.text.trim().replace(/\s+/g, " ").slice(0, 80);
      if (!parts.some((p) => p.includes(txt))) parts.push(`输出: "${txt}"`);
    } else if (sample.width && sample.height) {
      const kb = sample.bytes ? ` · ${(Number(sample.bytes) / 1024).toFixed(1)} KB` : "";
      const dims = `${sample.width}×${sample.height}${kb}`;
      if (!parts.some((p) => p.includes(`${sample.width}x${sample.height}`) || p.includes(`${sample.width}×${sample.height}`))) {
        parts.push(dims);
      }
    } else if (sample.gpu_name || sample.status) {
      const bits = [
        sample.status ? `status=${sample.status}` : "",
        sample.gpu_name ? String(sample.gpu_name) : "",
        sample.queue_running != null ? `队列 ${sample.queue_running}/${sample.queue_pending ?? 0}` : "",
      ].filter(Boolean);
      if (bits.length && !parts.length) parts.push(bits.join(" · "));
    }
  }
  return parts.join(" · ") || (ok ? "推理链路正常" : "推理冒烟自检失败");
}

function renderNodeSmokeBannerHtml(nodeId) {
  const res = state.nodeSmokeResults.get(nodeId);
  if (!res) return "";
  const ok = Boolean(res.ok);
  const lat =
    res.latency_ms !== undefined && res.latency_ms !== null && !Number.isNaN(Number(res.latency_ms))
      ? `${Math.round(Number(res.latency_ms))} ms`
      : "-- ms";
  const hasBefore = res.vram_before_gb !== undefined && res.vram_before_gb !== null;
  const hasAfter = res.vram_after_gb !== undefined && res.vram_after_gb !== null;
  let vramPart = "";
  if (hasBefore && hasAfter) {
    const delta =
      res.vram_delta_gb !== undefined && res.vram_delta_gb !== null
        ? Number(res.vram_delta_gb)
        : Number(res.vram_after_gb) - Number(res.vram_before_gb);
    const sign = delta >= 0 ? "+" : "";
    vramPart = `VRAM ${fmtNum(res.vram_before_gb, 2)} → ${fmtNum(res.vram_after_gb, 2)} GB (${sign}${fmtNum(delta, 2)} GB)`;
  } else if (res.vram_delta_gb !== undefined && res.vram_delta_gb !== null) {
    const d = Number(res.vram_delta_gb);
    vramPart = `VRAM Δ ${d >= 0 ? "+" : ""}${fmtNum(d, 2)} GB`;
  }
  const modelTag = res.model || res.modality || "";
  const detail = formatSmokeDetail(res);
  return `
    <div class="node-smoke-banner ${ok ? "is-pass" : "is-fail"}">
      <div class="node-smoke-head">
        <div class="node-smoke-verdict mono">
          <span class="status-pill ${ok ? "pill-online" : "pill-error"}">${ok ? "PASS" : "FAIL"}</span>
          <span>${escapeHtml(lat)}</span>
          ${vramPart ? `<span>· ${escapeHtml(vramPart)}</span>` : ""}
          ${modelTag ? `<span class="node-smoke-model">${escapeHtml(modelTag)}</span>` : ""}
        </div>
        <button type="button" class="btn-icon-xs" data-action="dismiss-smoke" data-id="${escapeHtml(nodeId)}" aria-label="收起自检结果">×</button>
      </div>
      ${detail ? `<div class="node-smoke-detail mono">${escapeHtml(detail.slice(0, 220))}</div>` : ""}
    </div>`;
}

function renderDashNodeItem(n) {
  const vramPct =
    typeof n.vram_utilization_pct === "number"
      ? Math.min(100, Math.round(n.vram_utilization_pct))
      : n.vram_total_gb > 0
      ? Math.min(100, Math.round((n.vram_used_gb / n.vram_total_gb) * 100))
      : 0;
  const wmAlert = String(n.vram_watermark_alert || "ok").toLowerCase();
  const barCls = wmAlert === "critical" ? "critical" : (wmAlert === "high" || vramPct > 85 ? "high" : "");
  const modelsHtml = (n.models || []).slice(0, 3).map((m) => `<span class="model-chip">${escapeHtml(m)}</span>`).join("");
  const studioTarget =
    n.recipe_id === "qwen-image-2.1" || n.backend_type === "qwen_http"
      ? "qwen"
      : n.backend_type === "openai_http"
      ? "chat"
      : "minimax";
  return `
    <div class="dash-node-item">
      <div class="node-card-top">
        <div>
          <div class="node-title-row">
            <span class="node-name">${escapeHtml(n.name)}</span>
            ${statusPillHtml(n.status)}
            ${vramWatermarkPillHtml(n)}
            ${oomDegradedPillHtml(n)}
            <span class="source-tag">${n.source === "manual" ? "外部渠道" : "Colab"}</span>
          </div>
          <div class="node-meta-line mono">
            <span>${escapeHtml(n.gpu_name || n.gpu_tier || "GPU")}</span>
            <span>队列 ${n.queue_running || 0}/${n.queue_pending || 0}</span>
            <span>${escapeHtml(computeIdleCountdown(n))}</span>
          </div>
        </div>
        <div class="node-actions-group">
          ${n.status === "online" ? `<button type="button" class="btn btn-xs btn-secondary" data-action="playground" data-studio="${studioTarget}">演练场</button>` : ""}
          <button type="button" class="btn btn-xs btn-ghost" data-action="logs" data-id="${escapeHtml(n.id)}">日志</button>
          ${n.source === "colab" && n.status !== "stopped" ? `<button type="button" class="btn btn-xs btn-danger-outline" data-action="stop" data-id="${escapeHtml(n.id)}">停机</button>` : ""}
        </div>
      </div>
      ${modelsHtml ? `<div class="model-chips">${modelsHtml}</div>` : ""}
      ${n.vram_total_gb > 0 ? `
        <div class="vram-telemetry">
          <div class="vram-row mono">
            <span>显存占用</span>
            <span>${fmtNum(n.vram_used_gb, 1)} / ${fmtNum(n.vram_total_gb, 1)} GB (${vramPct}%)</span>
          </div>
          <div class="progress-track"><div class="progress-fill ${barCls}" style="width:${vramPct}%"></div></div>
        </div>` : ""}
    </div>`;
}

// ==========================================================================
// RENDER: NODES VIEW & 3-TAB NODE WORKBENCH DRAWER
// ==========================================================================
function circuitPillHtml(node) {
  const st = String(node.circuit_state || "closed").toLowerCase();
  if (st === "open") {
    const cd = node.cooldown_until ? ` · 冷却至 ${fmtTime(node.cooldown_until)}` : "";
    return `<span class="status-pill pill-error" title="熔断器已开启${escapeHtml(cd)}">熔断: open</span>`;
  }
  if (st === "half_open") {
    return `<span class="status-pill pill-busy" title="冷却结束，等待单次探测恢复">熔断: half_open</span>`;
  }
  return `<span class="status-pill pill-online" title="熔断器闭合，允许路由">熔断: closed</span>`;
}

function updateNodesBatchBar() {
  const bar = $("nodesBatchBar");
  const cntEl = $("nodesSelectedCount");
  if (!bar || !cntEl) return;
  const existingIds = new Set((state.nodes || []).map((n) => n.id));
  for (const id of [...state.selectedNodeIds]) {
    if (!existingIds.has(id)) state.selectedNodeIds.delete(id);
  }
  const count = state.selectedNodeIds.size;
  cntEl.textContent = String(count);
  bar.classList.toggle("hidden", count === 0);
}

function getSafeAltGpusForNode(n) {
  const curTier = String(n?.gpu_tier || "G4").toUpperCase();
  const availOrder = ["L4", "T4", "A100", "G4", "H100"];
  const rank = (g) => {
    const idx = availOrder.indexOf(g);
    return idx >= 0 ? idx : 99;
  };
  // 1. Prefer backend VRAM-verified compatible_gpus (Model Hub nodes)
  const compat = n?.extra_config?.compatible_gpus;
  if (Array.isArray(compat) && compat.length) {
    return compat
      .map((g) => String(g).toUpperCase())
      .filter((g) => g && g !== curTier && g !== "CPU")
      .sort((a, b) => rank(a) - rank(b))
      .slice(0, 3);
  }
  // 2. Legacy Model Hub nodes without compatible_gpus: infer safe floor from effective_vram_gb
  const effVram = Number(n?.extra_config?.vram_estimate_summary?.effective_vram_gb || 0);
  if (n?.extra_config?.hub_source && effVram > 0) {
    const floorList =
      effVram > 78
        ? ["G4"]
        : effVram > 22
        ? ["A100", "G4", "H100"]
        : effVram > 14
        ? ["L4", "A100", "G4", "H100"]
        : ["L4", "T4", "A100", "G4", "H100"];
    return floorList.filter((g) => g !== curTier).slice(0, 3);
  }
  // 3. Built-in / custom recipes
  const rec = state.recipes.find((r) => r.id === n?.recipe_id);
  const pool =
    Array.isArray(rec?.supported_gpus) && rec.supported_gpus.length
      ? rec.supported_gpus
      : ["L4", "A100", "T4", "G4", "H100"];
  return pool
    .map((g) => String(g).toUpperCase())
    .filter((g) => g && g !== curTier && g !== "CPU")
    .sort((a, b) => rank(a) - rank(b))
    .slice(0, 3);
}

function renderNodes(force = false) {
  const container = $("nodesContainer");
  let list = state.nodes || [];

  if (state.nodeFilter === "online") {
    list = list.filter((n) => n.status === "online");
  } else if (state.nodeFilter === "deploying") {
    list = list.filter((n) => DEPLOYING_SET.has(n.status));
  } else if (state.nodeFilter === "stopped") {
    list = list.filter((n) => ["stopped", "idle", "offline", "error"].includes(n.status));
  }

  updateNodesBatchBar();

  const nodesSig = JSON.stringify({
    f: state.nodeFilter,
    sel: [...state.selectedNodeIds].sort(),
    rows: list.map((n) => {
      const smoke = state.nodeSmokeResults.get(n.id);
      return [
        n.id, n.name, n.status, n.circuit_state, n.stage, n.public_url,
        n.vram_used_gb, n.vram_total_gb, n.vram_utilization_pct, n.vram_watermark_alert,
        n.vram_throttled, n.effective_max_concurrency,
        n.oom_count, n.degraded_mode, n.offload_mode,
        n.queue_running, n.queue_pending,
        n.error_message, n.pending_drive_auth_url, n.priority, n.weight,
        n.max_concurrency, n.group_id, n.wake_on_demand, n.auto_idle_minutes,
        smoke ? [smoke.ok, smoke.latency_ms, smoke.vram_after_gb, smoke.detail] : null,
      ];
    }),
  });
  if (!force && nodesSig === state.lastNodesSig && container.children.length > 0) {
    return;
  }
  state.lastNodesSig = nodesSig;

  if (!list.length) {
    container.innerHTML = `
      <div class="panel" style="grid-column: 1 / -1;">
        <div class="empty-block">
          <h3>暂无符合筛选条件的算力节点</h3>
          <p>点击「一键部署节点」自动分配 Google Colab GPU 并拉起模型，或通过「手动添加外部渠道」接入已有服务。</p>
          <div style="display:flex;gap:8px;justify-content:center;">
            <button type="button" class="btn btn-sm btn-primary" id="btnEmptyNodesDeploy">+ 一键部署节点</button>
            <button type="button" class="btn btn-sm btn-secondary" id="btnEmptyNodesManual">手动添加外部渠道</button>
          </div>
        </div>
      </div>`;
    $("btnEmptyNodesDeploy")?.addEventListener("click", () => openDeployWizard());
    $("btnEmptyNodesManual")?.addEventListener("click", () => openManualModal());
    return;
  }

  container.innerHTML = list.map((n) => {
    const isOnline = n.status === "online";
    const isDeploying = DEPLOYING_SET.has(n.status);
    const isError = n.status === "error" || n.status === "offline";
    const isSelected = state.selectedNodeIds.has(n.id);
    const circuitState = String(n.circuit_state || "closed").toLowerCase();
    const needsCircuitReset = circuitState !== "closed" || (n.consecutive_failures || 0) > 0;
    const cardStateCls = [
      isOnline ? "is-online" : isDeploying ? "is-deploying" : isError ? "is-error" : "",
      isSelected ? "is-selected" : "",
    ].filter(Boolean).join(" ");
    const vramPct =
      typeof n.vram_utilization_pct === "number"
        ? Math.min(100, Math.round(n.vram_utilization_pct))
        : n.vram_total_gb > 0
        ? Math.min(100, Math.round((n.vram_used_gb / n.vram_total_gb) * 100))
        : 0;
    const wmAlert = String(n.vram_watermark_alert || "ok").toLowerCase();
    const isHighWatermark = Boolean(n.vram_throttled) || wmAlert === "high" || wmAlert === "critical";
    const effConc = n.effective_max_concurrency ?? (isHighWatermark ? 1 : (n.max_concurrency ?? 1));
    const barCls = wmAlert === "critical" ? "critical" : (isHighWatermark || vramPct > 85 ? "high" : "");
    const acc = state.accounts.find((a) => a.id === n.account_id);
    const modelsHtml = (n.models || []).map((m) => `<span class="model-chip">${escapeHtml(m)}</span>`).join("");
    const tagsList = Array.isArray(n.tags) ? n.tags : [];
    const fbGpus = Array.isArray(n.extra_config?.fallback_gpus) ? n.extra_config.fallback_gpus : [];
    const hubSource = n.extra_config?.hub_source;
    const hubRepoId = n.extra_config?.hub_repo_id || n.extra_config?.hub_model_id;
    const loraBase = n.extra_config?.is_lora ? n.extra_config?.base_model_repo : "";
    const tagsHtml = [
      hubSource
        ? `<span class="tag-chip tag-drive" title="${escapeHtml(hubRepoId || "")}">Model Hub · ${escapeHtml(hubSource)}</span>`
        : "",
      loraBase
        ? `<span class="tag-chip" title="LoRA scale ${escapeHtml(n.extra_config?.lora_scale ?? 0.85)}">LoRA 底座: ${escapeHtml(loraBase)}</span>`
        : "",
      n.extra_config?.allow_vram_overflow
        ? `<span class="tag-chip tag-wake">专家覆盖显存</span>`
        : "",
      n.source === "colab" && n.colab_endpoint && n.status !== "stopped"
        ? `<span class="tag-chip tag-wake">云端实例存活: ${escapeHtml(n.colab_endpoint)}</span>`
        : "",
      n.drive_cache_enabled ? `<span class="tag-chip tag-drive">Drive 缓存</span>` : "",
      fbGpus.length ? `<span class="tag-chip">503 自动降级: ${escapeHtml(fbGpus.join(" → "))}</span>` : "",
      Number(n.extra_config?.queue_wait_minutes || 0) > 0
        ? `<span class="tag-chip tag-wake">自动抢卡排队: ${Number(n.extra_config.queue_wait_minutes)} 分钟</span>`
        : "",
      n.wake_on_demand ? `<span class="tag-chip tag-wake">按需唤醒 Wake-on-Demand</span>` : "",
      n.tunnel_mode === "cloudflared_named" ? `<span class="tag-chip">Named Tunnel</span>` : "",
      ...tagsList.map((t) => `<span class="tag-chip">#${escapeHtml(t)}</span>`),
    ].filter(Boolean).join("");
    const hasActiveColab = n.source === "colab" && (Boolean(n.colab_endpoint) || isOnline || isDeploying);
    const oomInfo = getNodeOomTelemetry(n);
    const canApplySafeLimits = hasActiveColab || (n.source === "colab" && oomInfo.isOomDegraded);
    const safeLimitsBrief = formatVramLimitsBrief(oomInfo.activeLimits, { skipOffload: Boolean(oomInfo.offloadMode) });
    const canSmokeTest = isOnline || Boolean(n.public_url);
    const smokeBannerHtml = renderNodeSmokeBannerHtml(n.id);

    return `
      <article class="node-card ${cardStateCls}">
        <div class="node-card-top">
          <div>
            <div class="node-title-row">
              <input type="checkbox" class="node-select-chk" data-node-select="${escapeHtml(n.id)}" ${isSelected ? "checked" : ""} aria-label="勾选节点 ${escapeHtml(n.name)}" />
              <span class="node-name">${escapeHtml(n.name)}</span>
              ${statusPillHtml(n.status)}
              ${circuitPillHtml(n)}
              ${vramWatermarkPillHtml(n)}
              ${oomDegradedPillHtml(n)}
              <span class="source-tag">${n.source === "manual" ? "外部渠道" : "Colab 托管"}</span>
            </div>
            <div class="node-meta-line mono">
              <span>配方: ${escapeHtml(n.recipe_id)}</span>
              <span>GPU: ${escapeHtml(n.gpu_name || n.gpu_tier)}</span>
              <span>分组: ${escapeHtml(n.group_id || "default")}</span>
              ${acc ? `<span>账号: ${escapeHtml(acc.email || acc.name)}</span>` : ""}
            </div>
          </div>
        </div>

        ${n.stage && isDeploying ? `<div class="info-note mono">当前阶段：${escapeHtml(n.stage)}</div>` : ""}
        ${n.pending_drive_auth_url ? `
          <div class="drive-consent-box">
            <div><strong>Google Drive 挂载等待授权</strong> · 完成授权后继续部署</div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <a class="btn btn-xs btn-secondary" href="${escapeHtml(n.pending_drive_auth_url)}" target="_blank" rel="noopener">打开授权页</a>
              <button type="button" class="btn btn-xs btn-primary" data-action="drive-consent" data-id="${escapeHtml(n.id)}">我已授权，继续</button>
            </div>
          </div>` : ""}
        ${oomInfo.isOomDegraded ? `
          <div class="node-oom-banner">
            <div class="node-oom-copy">
              <strong>Worker 已触发 OOM 自愈降级${oomInfo.oomCount > 0 ? `（累计 ${oomInfo.oomCount} 次）` : ""}</strong>
              <span class="mono">${escapeHtml([oomInfo.offloadMode ? `Offload: ${oomInfo.offloadMode}` : "", safeLimitsBrief].filter(Boolean).join(" · ") || "建议收紧安全显存上限并热重启以稳定推理")}</span>
            </div>
          </div>` : ""}
        ${n.error_message && isError ? `<div class="inline-error">${escapeHtml(n.error_message)}</div>` : ""}
        ${(() => {
          if (!isError || n.source !== "colab" || hasActiveColab) return "";
          if (!/503|繁忙|超时|满载|unavailable/i.test(n.error_message || "")) return "";
          const alts = getSafeAltGpusForNode(n);
          return `<div class="model-chips" style="margin-top:6px;align-items:center;">
            <span class="field-hint">503 应对方案:</span>
            <button type="button" class="btn btn-xs btn-primary" data-action="deploy-queue" data-id="${escapeHtml(n.id)}" data-minutes="15">自动抢卡排队 (15分钟)</button>
            ${alts.map((g) => `<button type="button" class="btn btn-xs btn-secondary" data-action="deploy-alt-gpu" data-id="${escapeHtml(n.id)}" data-gpu="${escapeHtml(g)}">改用 ${escapeHtml(g)} 部署</button>`).join("")}
          </div>`;
        })()}

        <div class="model-chips">${modelsHtml || `<span class="field-hint">未绑定模型别名</span>`}</div>
        ${tagsHtml ? `<div class="model-chips">${tagsHtml}</div>` : ""}

        <div class="tunnel-row">
          <span class="tunnel-url mono">${n.public_url ? escapeHtml(n.public_url) : "隧道尚未就绪"}</span>
          ${n.public_url ? `<button type="button" class="btn btn-xs btn-ghost" data-action="copy-url" data-url="${escapeHtml(n.public_url)}">复制</button>` : ""}
        </div>

        <div class="vram-telemetry">
          <div class="vram-row mono">
            <span>VRAM ${n.vram_total_gb > 0 ? `${fmtNum(n.vram_used_gb, 1)} / ${fmtNum(n.vram_total_gb, 1)} GB (${vramPct}%)` : "-- / -- GB"}</span>
            <span>队列 ${n.queue_running || 0} 运行 / ${n.queue_pending || 0} 排队 · 并发 ${isHighWatermark ? `${effConc} (原 ${n.max_concurrency ?? 1})` : effConc}</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill ${barCls}" style="width:${vramPct}%"></div>
          </div>
          <div class="vram-row">
            <span class="field-hint">${escapeHtml(computeIdleCountdown(n))}</span>
            <span class="field-hint mono">优先级 ${n.priority ?? 10} · 权重 ${n.weight ?? 100}</span>
          </div>
        </div>

        ${smokeBannerHtml}

        <div class="node-card-actions">
          <div class="node-actions-group">
            ${n.source === "colab" && ["stopped", "idle", "error", "offline"].includes(n.status)
              ? `<button type="button" class="btn btn-xs btn-primary" data-action="deploy" data-id="${escapeHtml(n.id)}">${n.colab_endpoint ? "继续部署 / 复用实例" : "启动 / 部署"}</button>`
              : ""}
            <button type="button" class="btn btn-xs btn-secondary" data-action="logs" data-id="${escapeHtml(n.id)}">工作台</button>
            <button type="button" class="btn btn-xs btn-ghost" data-action="terminal" data-id="${escapeHtml(n.id)}">终端</button>
            <button type="button" class="btn btn-xs btn-ghost" data-action="files" data-id="${escapeHtml(n.id)}">文件</button>
            <button type="button" class="btn btn-xs btn-ghost" data-action="edit-node" data-id="${escapeHtml(n.id)}">编辑</button>
            ${needsCircuitReset
              ? `<button type="button" class="btn btn-xs btn-primary" data-action="reset-circuit" data-id="${escapeHtml(n.id)}">重置熔断</button>`
              : ""}
            ${canSmokeTest
              ? `<button type="button" class="btn btn-xs btn-secondary" data-action="smoke-test" data-id="${escapeHtml(n.id)}">推理冒烟自检</button>`
              : ""}
            ${canApplySafeLimits
              ? `<button type="button" class="btn btn-xs ${oomInfo.isOomDegraded || isHighWatermark ? "btn-primary" : "btn-ghost"}" data-action="apply-safe-limits" data-id="${escapeHtml(n.id)}">应用安全显存上限并热重启</button>`
              : ""}
            ${n.public_url
              ? `<button type="button" class="btn btn-xs btn-ghost" data-action="probe" data-id="${escapeHtml(n.id)}">检测连通</button>`
              : ""}
            ${n.source === "colab" && isOnline
              ? `<button type="button" class="btn btn-xs btn-ghost" data-action="refresh-tunnel" data-id="${escapeHtml(n.id)}">刷新隧道</button>`
              : ""}
            ${hasActiveColab
              ? `<button type="button" class="btn btn-xs btn-ghost" data-action="open-colab" data-id="${escapeHtml(n.id)}">Colab 打开</button>`
              : ""}
            ${hasActiveColab
              ? `<button type="button" class="btn btn-xs btn-ghost" data-action="restart-kernel" data-id="${escapeHtml(n.id)}">重启内核</button>`
              : ""}
            ${n.source === "colab"
              ? `<button type="button" class="btn btn-xs btn-ghost" data-action="ssh-info" data-id="${escapeHtml(n.id)}">SSH 隧道</button>`
              : ""}
          </div>
          <div class="node-actions-group">
            ${n.source === "colab" && n.status !== "stopped"
              ? `<button type="button" class="btn btn-xs btn-danger-outline" data-action="stop" data-id="${escapeHtml(n.id)}">停机释放</button>`
              : ""}
            <button type="button" class="btn btn-xs btn-ghost" data-action="delete" data-id="${escapeHtml(n.id)}">删除</button>
          </div>
        </div>
      </article>`;
  }).join("");

  container.querySelectorAll("[data-node-select]").forEach((chk) => {
    chk.addEventListener("change", () => {
      const id = chk.dataset.nodeSelect;
      if (chk.checked) state.selectedNodeIds.add(id);
      else state.selectedNodeIds.delete(id);
      chk.closest(".node-card")?.classList.toggle("is-selected", chk.checked);
      updateNodesBatchBar();
    });
  });

  bindNodeCardActions(container);
}

function bindNodeCardActions(root) {
  root.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.action;
      const id = btn.dataset.id;

      if (action === "copy-url") {
        copyText(btn.dataset.url, "已复制公网隧道地址");
        return;
      }
      if (action === "playground") {
        switchPlaygroundStudio(btn.dataset.studio || "minimax");
        switchView("playground");
        return;
      }
      if (action === "logs") {
        openLogDrawer(id, "logs");
        return;
      }
      if (action === "terminal") {
        openLogDrawer(id, "terminal");
        return;
      }
      if (action === "files") {
        openLogDrawer(id, "files");
        return;
      }
      if (action === "reset-circuit") {
        btn.disabled = true;
        try {
          await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/reset-circuit`, { method: "POST" });
          toast("节点熔断器已重置为 closed", "ok");
          await Promise.all([loadNodes(), loadDashboard()]);
        } catch (err) {
          toast(`重置熔断失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
        return;
      }
      if (action === "edit-node") {
        openEditNodeModal(id);
        return;
      }
      if (action === "open-colab") {
        btn.disabled = true;
        try {
          const res = await apiFetch(`/admin/api/nodes/${id}/colab-url`);
          const url = res?.colab_url || res?.url;
          if (!url) throw new Error("该节点尚未分配 Colab 后端链接");
          window.open(url, "_blank", "noopener,noreferrer");
        } catch (err) {
          toast(`获取 Colab 链接失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
        return;
      }
      if (action === "restart-kernel") {
        const ok = await window.confirmActionModal({
          title: "重启 Colab 实例内核",
          message: "确认重启该 Colab 实例内核？（不会销毁虚拟机或已下载权重）",
          confirmText: "确认重启",
          danger: false,
        });
        if (!ok) return;
        btn.disabled = true;
        try {
          await apiFetch(`/admin/api/nodes/${id}/restart-kernel`, { method: "POST" });
          toast("已发送重启内核指令", "ok");
          await loadNodes();
        } catch (err) {
          toast(`重启内核失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
        return;
      }
      if (action === "ssh-info") {
        openSshInfoModal(id);
        return;
      }
      if (action === "drive-consent") {
        btn.disabled = true;
        try {
          await apiFetch(`/admin/api/nodes/${id}/drive-consent`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ approved: true }),
          });
          toast("已通知部署器继续挂载 Google Drive", "ok");
          await loadNodes();
        } catch (err) {
          toast(`确认 Drive 授权失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
        return;
      }
      if (action === "deploy" || action === "deploy-alt-gpu" || action === "deploy-queue") {
        btn.disabled = true;
        try {
          const nodeObj = state.nodes.find((x) => x.id === id);
          let bodyObj = null;
          let toastMsg = "已启动后台一键部署任务";
          if (action === "deploy-alt-gpu") {
            const altGpu = (btn.dataset.gpu || "").trim().toUpperCase();
            if (altGpu) {
              bodyObj = { gpu_tier: altGpu };
              toastMsg = `已切换为 ${altGpu} 并启动后台部署任务`;
            }
          } else if (action === "deploy-queue") {
            const mins = Math.max(5, parseInt(btn.dataset.minutes || "15", 10) || 15);
            bodyObj = { queue_wait_minutes: mins };
            const existingFb = Array.isArray(nodeObj?.extra_config?.fallback_gpus)
              ? nodeObj.extra_config.fallback_gpus
              : [];
            if (!existingFb.length && nodeObj) {
              const safeAlts = getSafeAltGpusForNode(nodeObj);
              if (safeAlts.length) bodyObj.fallback_gpus = safeAlts;
            }
            const fbTip = bodyObj.fallback_gpus?.length ? `（含备选 ${bodyObj.fallback_gpus.join("/")}）` : "";
            toastMsg = `已启动自动抢卡排队模式（最长 ${mins} 分钟${fbTip}）`;
          }
          const fetchOpts = bodyObj
            ? {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(bodyObj),
              }
            : { method: "POST" };
          await apiFetch(`/admin/api/nodes/${id}/deploy`, fetchOpts);
          toast(toastMsg, "ok");
          await loadNodes();
          openLogDrawer(id);
        } catch (err) {
          toast(`启动部署失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
        return;
      }
      if (action === "dismiss-smoke") {
        state.nodeSmokeResults.delete(id);
        workbenchDrawer?.syncSmokeResult?.(id, null);
        renderNodes(true);
        return;
      }
      if (action === "smoke-test") {
        const origLabel = btn.textContent;
        btn.disabled = true;
        btn.textContent = "自检中…";
        try {
          const res = await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/smoke-test`, { method: "POST" });
          state.nodeSmokeResults.set(id, res);
          workbenchDrawer?.syncSmokeResult?.(id, res);
          const lat = res?.latency_ms != null ? `${Math.round(Number(res.latency_ms))}ms` : "";
          const delta =
            res?.vram_delta_gb != null
              ? ` · VRAM ${Number(res.vram_delta_gb) >= 0 ? "+" : ""}${fmtNum(res.vram_delta_gb, 2)} GB`
              : "";
          toast(
            res?.ok
              ? `推理冒烟自检通过${lat ? ` (${lat}${delta})` : ""}`
              : `推理冒烟自检失败：${res?.detail || "上游推理异常"}`,
            res?.ok ? "ok" : "warn"
          );
          await Promise.all([loadNodes(), loadDashboard()]);
          renderNodes(true);
        } catch (err) {
          const failRes = { ok: false, node_id: id, detail: err.message || String(err) };
          state.nodeSmokeResults.set(id, failRes);
          workbenchDrawer?.syncSmokeResult?.(id, failRes);
          renderNodes(true);
          toast(`推理冒烟自检失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
          btn.textContent = origLabel;
        }
        return;
      }
      if (action === "apply-safe-limits") {
        const targetNode = state.nodes.find((x) => x.id === id);
        const ok = await window.confirmActionModal({
          title: "应用安全显存上限并热重启 Worker",
          message: `确认为节点「${targetNode?.name || id}」自动收紧显存安全上限（升级 CPU Offload / 收紧上下文或分辨率帧数），并在同一台 Colab VM 上热重启推理服务与隧道（不重开 VM、不删除权重）？`,
          confirmText: "应用并热重启",
          danger: false,
        });
        if (!ok) return;
        const origLabel = btn.textContent;
        btn.disabled = true;
        btn.textContent = "热重启中…";
        try {
          const res = await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/apply-safe-limits`, { method: "POST" });
          const changesList = Array.isArray(res?.changes) ? res.changes.filter(Boolean) : [];
          const brief = changesList.length
            ? changesList.slice(0, 3).join("；")
            : formatVramLimitsBrief(res?.vram_limits || res?.applied_limits);
          const actionMsg = res?.restarted_remote === false ? "已保存安全显存上限（下次启动生效）" : "已应用安全显存上限并热重启 Worker";
          toast(brief ? `${actionMsg}：${brief}` : actionMsg, "ok");
          await Promise.all([loadNodes(), loadDashboard()]);
          openLogDrawer(id, "logs");
        } catch (err) {
          toast(`应用安全显存上限失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
          btn.textContent = origLabel;
        }
        return;
      }
      if (action === "probe") {
        btn.disabled = true;
        btn.textContent = "检测中…";
        try {
          const res = await apiFetch(`/admin/api/nodes/${id}/health`, { method: "POST" });
          toast(res?.ok ? "节点连通正常，显存遥测已更新" : "节点当前不可达", res?.ok ? "ok" : "warn");
          await Promise.all([loadNodes(), loadDashboard()]);
        } catch (err) {
          toast(`健康检测失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
          btn.textContent = "检测连通";
        }
        return;
      }
      if (action === "refresh-tunnel") {
        btn.disabled = true;
        btn.textContent = "刷新中…";
        try {
          await apiFetch(`/admin/api/nodes/${id}/refresh-tunnel`, { method: "POST" });
          toast("已触发隧道刷新", "ok");
          await loadNodes();
        } catch (err) {
          toast(`刷新隧道失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
          btn.textContent = "刷新隧道";
        }
        return;
      }
      if (action === "stop") {
        const ok = await window.confirmActionModal({
          title: "停机释放 Colab GPU",
          message: "确认立即停机并释放该 Colab GPU 实例以停止 Compute Units 计费？",
          confirmText: "确认停机释放",
          danger: true,
        });
        if (!ok) return;
        btn.disabled = true;
        try {
          await apiFetch(`/admin/api/nodes/${id}/stop`, { method: "POST" });
          toast("节点已停机释放", "ok");
          await Promise.all([loadNodes(), loadDashboard()]);
        } catch (err) {
          toast(`停机失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
        return;
      }
      if (action === "delete") {
        const ok = await window.confirmActionModal({
          title: "删除算力节点",
          message: "确认删除此节点记录？（如为运行中 Colab 实例将先尝试释放）",
          confirmText: "确认删除",
          danger: true,
        });
        if (!ok) return;
        btn.disabled = true;
        try {
          await apiFetch(`/admin/api/nodes/${id}`, { method: "DELETE" });
          toast("节点已删除", "ok");
          if (workbenchDrawer?.getActiveNodeId() === id) closeLogDrawer();
          await Promise.all([loadNodes(), loadDashboard()]);
        } catch (err) {
          toast(`删除失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
      }
    });
  });
}

// Edit Node & SSH Fallback Tunnel Modals
function openEditNodeModal(nodeId) {
  const n = state.nodes.find((x) => x.id === nodeId);
  if (!n) return;
  $("editNodeId").value = n.id;
  $("editNodeName").value = n.name || "";
  $("editNodeGroupId").value = n.group_id || "default";
  $("editNodeUrl").value = n.public_url || "";
  $("editNodePriority").value = String(n.priority ?? 10);
  $("editNodeWeight").value = String(n.weight ?? 100);
  $("editNodeConcurrency").value = String(n.max_concurrency ?? 1);
  $("editNodeAutoIdle").value = String(n.auto_idle_minutes ?? 30);
  $("editNodeTags").value = Array.isArray(n.tags) ? n.tags.join(", ") : "";
  const wakeChk = $("editNodeWakeOnDemand");
  wakeChk.checked = Boolean(n.wake_on_demand);
  $("editNodeWakeLabel").textContent = wakeChk.checked ? "开启" : "关闭";

  const isColab = n.source === "colab";
  const hwRow = $("editNodeColabHardwareRow");
  const fbField = $("editNodeFallbackField");
  if (hwRow) hwRow.classList.toggle("hidden", !isColab);
  if (fbField) fbField.classList.toggle("hidden", !isColab);
  if (isColab) {
    const gpuSel = $("editNodeGpuTier");
    const accSel = $("editNodeAccountId");
    const fbInput = $("editNodeFallbackGpus");
    const qwSel = $("editNodeQueueWait");
    const lockHint = $("editNodeGpuLockHint");
    const isLocked = n.status === "online" || DEPLOYING_SET.has(n.status) || Boolean(n.colab_endpoint);
    if (gpuSel) {
      gpuSel.value = String(n.gpu_tier || "G4").toUpperCase();
      gpuSel.disabled = isLocked;
    }
    if (accSel) {
      accSel.innerHTML = [
        `<option value="">默认账号</option>`,
        ...state.accounts.map((a) => {
          const bal = a.balance_cu !== null && a.balance_cu !== undefined ? `（${fmtNum(a.balance_cu, 1)} CU）` : "";
          return `<option value="${escapeHtml(a.id)}">${escapeHtml(a.email || a.name)}${bal}</option>`;
        }),
      ].join("");
      accSel.value = n.account_id || "";
      accSel.disabled = isLocked;
    }
    if (fbInput) {
      const fbs = Array.isArray(n.extra_config?.fallback_gpus) ? n.extra_config.fallback_gpus : [];
      fbInput.value = fbs.join(", ");
    }
    if (qwSel) {
      const qwVal = String(Math.max(0, Number(n.extra_config?.queue_wait_minutes || 0)));
      qwSel.value = [...qwSel.options].some((o) => o.value === qwVal) ? qwVal : "0";
    }
    if (lockHint) {
      lockHint.textContent = isLocked
        ? "当前节点正在运行或绑定活跃云端实例，GPU 规格与绑定账号已锁定（请先停机释放后再切换）。"
        : "停机或部署失败状态下可直接切换 GPU 规格 / 绑定账号 / 503 降级备选链与抢卡排队时长，保存后点击「启动 / 部署」生效。";
    }
  }
  openModal("editNodeModal");
}

async function openSshInfoModal(nodeId) {
  const n = state.nodes.find((x) => x.id === nodeId);
  $("sshNodeMeta").textContent = n ? `${n.name} (${n.recipe_id} · ${n.gpu_tier})` : nodeId;
  $("sshProxyTtl").textContent = "加载中…";
  $("sshKeyType").textContent = "ssh-ed25519";
  $("sshPortMap").textContent = "--";
  $("sshCmdBox").textContent = "正在生成 Ed25519 SSH 隧道配置…";
  $("sshConfigBox").textContent = "--";
  $("sshNotesBox").textContent = "正在查询 Colab 运行时代理信息…";
  $("btnSshOpenColab").classList.add("hidden");
  openModal("sshInfoModal");

  try {
    const info = await apiFetch(`/admin/api/nodes/${nodeId}/ssh-info`);
    state.sshInfo = info;
    const ttl = typeof info.proxy_token_ttl_sec === "number"
      ? `${Math.max(0, Math.floor(info.proxy_token_ttl_sec / 60))} 分钟`
      : (info.proxy_token_expires_at ? fmtTime(info.proxy_token_expires_at) : "未激活 / 待部署");
    $("sshProxyTtl").textContent = ttl;
    $("sshKeyType").textContent = info.pubkey_type || "ssh-ed25519";
    $("sshPortMap").textContent = `127.0.0.1:${info.local_port || 18188} → :${info.remote_port || 8188}`;
    $("sshCmdBox").textContent = info.ssh_command || "当前节点尚未就绪，部署完成后即可生成 SSH 隧道命令。";
    $("sshConfigBox").textContent = info.ssh_config_snippet || info.bridge_command || "--";
    $("sshNotesBox").textContent = info.notes || "Colab 仅接受 ssh-ed25519 / ecdsa 公钥（拒绝 RSA），并自动使用跨平台二进制安全桥接。";
    if (info.colab_url) {
      $("btnSshOpenColab").href = info.colab_url;
      $("btnSshOpenColab").classList.remove("hidden");
    }
  } catch (err) {
    $("sshCmdBox").textContent = `获取 SSH 隧道信息失败：${err.message}`;
    $("sshConfigBox").textContent = "--";
  }
}

// Unified 3-Tab Node Workbench Drawer Delegation (owned by web/js/vm_drawer.js)
function openLogDrawer(nodeId, initialTab = "logs") {
  workbenchDrawer?.open(nodeId, initialTab);
}

function closeLogDrawer(hideDom = true) {
  workbenchDrawer?.close(hideDom);
}

// ==========================================================================
// ONE-CLICK DEPLOY WIZARD & MANUAL CHANNEL MODAL
// ==========================================================================
function openDeployWizard(preselectRecipe = null, preselectAccountId = null) {
  if (preselectRecipe) state.wizardRecipeId = preselectRecipe;
  const recipe = state.recipes.find((r) => r.id === state.wizardRecipeId) || state.recipes[0];
  if (recipe) state.wizardGpuTier = recipe.recommended_gpu || "G4";

  // Populate accounts
  const sel = $("deployAccountSelect");
  if (!state.accounts.length) {
    sel.innerHTML = `<option value="">默认本机 Colab CLI 凭证</option>`;
  } else {
    sel.innerHTML = state.accounts
      .map((a) => {
        const bal = a.balance_cu !== null && a.balance_cu !== undefined ? `${fmtNum(a.balance_cu, 1)} CU` : "余额未知";
        const selected = preselectAccountId ? a.id === preselectAccountId : a.is_default;
        return `<option value="${escapeHtml(a.id)}" ${selected ? "selected" : ""}>${escapeHtml(a.email || a.name)}（余额 ${bal}）</option>`;
      })
      .join("");
  }

  // Default auto-idle from gateway settings
  if (state.settings && state.settings.default_auto_idle_minutes !== undefined) {
    const val = String(state.settings.default_auto_idle_minutes);
    const idleSel = $("deployAutoIdle");
    if ([...idleSel.options].some((o) => o.value === val)) idleSel.value = val;
  }

  // Reset Round 1 deploy options cleanly
  $("deployDriveCache").checked = false;
  $("deployDriveCacheLabel").textContent = "关闭";
  if ($("deployQueueWait")) $("deployQueueWait").value = "0";
  $("deployHfToken").value = "";
  $("deployTunnelMode").value = "cloudflared_quick";
  $("deployNamedTunnelFields").classList.add("hidden");
  $("deployCfToken").value = "";
  $("deployCustomDomain").value = "";
  $("deployHighMem").checked = false;
  state.wizardFallbackTouched = false;

  renderDeployWizardCards();
  syncDeployFallbackState(true);
  updateDeployAccountHint();
  updateDeployDefaultName();
  openModal("deployModal");
}

function updateDeployAccountHint() {
  const hint = $("deployAccountConcurrencyHint");
  const sel = $("deployAccountSelect");
  if (!hint || !sel) return;
  const acc = state.accounts.find((a) => a.id === sel.value);
  const active = Number(acc?.active_assignments || 0);
  if (active >= 1) {
    hint.textContent = `提示：当前所选账号已有 ${active} 台云端运行中实例。Google Colab 在机房繁忙时常将单账号高阶 GPU（G4/A100/H100）并发限制为 1 台（可能返回 HTTP 503）；如需多卡并发，建议在「账号池」接入第二个 Google 账号，或先停机现有实例。`;
    hint.classList.remove("hidden");
  } else {
    hint.classList.add("hidden");
  }
}

function computeFallbackGpus(recipeId, primaryGpu) {
  const primary = String(primaryGpu || "G4").toUpperCase();
  const rec = state.recipes.find((r) => r.id === recipeId);
  const supported = Array.isArray(rec?.supported_gpus) && rec.supported_gpus.length
    ? rec.supported_gpus.map((g) => String(g).toUpperCase())
    : ["A100", "G4", "H100", "L4"];
  // Prefer A100 then L4 before H100 from scarce G4 so L4-capable recipes never drop L4!
  const preferredOrder = primary === "G4"
    ? ["A100", "L4", "H100", "T4"]
    : primary === "T4"
    ? ["L4", "A100", "G4", "H100"]
    : ["A100", "L4", "G4", "H100", "T4"];
  const allowed = new Set(supported.filter((g) => g !== primary && g !== "CPU"));
  const ordered = preferredOrder.filter((g) => allowed.has(g));
  for (const g of allowed) {
    if (!ordered.includes(g)) ordered.push(g);
  }
  return ordered.slice(0, 3);
}

function syncDeployFallbackState(autoChooseDefault = false) {
  const chk = $("deployGpuFallback");
  const lbl = $("deployGpuFallbackLabel");
  const hint = $("deployGpuFallbackHint");
  const row = $("deployGpuFallbackRow");
  if (!chk) return;
  const gpuId = String(state.wizardGpuTier || "G4").toUpperCase();
  const cands = computeFallbackGpus(state.wizardRecipeId, gpuId);
  if (!cands.length) {
    chk.checked = false;
    chk.disabled = true;
    row?.classList.add("is-disabled");
    lbl.textContent = "无备选";
    hint.textContent = "当前配方无其他兼容 GPU 备选规格。";
    return;
  }
  chk.disabled = false;
  row?.classList.remove("is-disabled");
  const curGpu = state.gpus.find((g) => String(g.id).toUpperCase() === gpuId);
  const firstCand = state.gpus.find((g) => String(g.id).toUpperCase() === cands[0]);
  if (autoChooseDefault) {
    // Auto-enable when first fallback is cheaper or equal CU/hr (e.g. G4 13.5 -> A100 11.8)
    chk.checked = Boolean(
      curGpu && firstCand && Number(firstCand.estimated_cu_per_hr) <= Number(curGpu.estimated_cu_per_hr)
    );
  }
  const chainText = cands
    .map((id) => {
      const g = state.gpus.find((x) => String(x.id).toUpperCase() === id);
      return g ? `${id} (~${fmtNum(g.estimated_cu_per_hr, 1)} CU/hr)` : id;
    })
    .join(" → ");
  lbl.textContent = chk.checked ? "已开启" : "关闭";
  hint.textContent = `当 ${gpuId} 遇到 Google 机房临时满载 (HTTP 503) 时，自动按序尝试：${chainText}。`;
}

function syncDeployHighMemState() {
  const gpuId = String(state.wizardGpuTier || "").toUpperCase();
  const activeGpu = state.gpus.find((g) => String(g.id).toUpperCase() === gpuId);
  const unsupported =
    HIGH_MEM_UNSUPPORTED_GPUS.has(gpuId) || (activeGpu && activeGpu.supports_high_mem === false);

  const chk = $("deployHighMem");
  const row = $("deployHighMemRow");
  const sw = $("deployHighMemSwitch");
  const lbl = $("deployHighMemLabel");
  const hint = $("deployHighMemHint");
  if (!chk) return;

  if (unsupported) {
    chk.checked = false;
    chk.disabled = true;
    row?.classList.add("is-disabled");
    sw?.classList.add("is-disabled");
    lbl.textContent = "不可用";
    hint.textContent = `${gpuId} 仅提供单一高内存规格，Google Colab 后端拒绝 --high-mem 参数（HTTP 400），已自动锁定禁用。`;
  } else {
    chk.disabled = false;
    row?.classList.remove("is-disabled");
    sw?.classList.remove("is-disabled");
    lbl.textContent = chk.checked ? "已开启" : "关闭";
    hint.textContent = `${gpuId} 支持 --high-mem 高内存形态，可按需开启以增大主机 RAM。`;
  }
}

function renderDeployWizardCards() {
  const recipeBox = $("deployRecipeCards");
  const deployableRecipes = (state.recipes || []).filter((r) => r.enabled !== false);
  recipeBox.innerHTML = deployableRecipes
    .map((r) => {
      const sel = r.id === state.wizardRecipeId ? "selected" : "";
      return `
        <button type="button" class="recipe-card ${sel}" data-recipe-id="${escapeHtml(r.id)}">
          <div class="recipe-card-title">${escapeHtml(r.name)}</div>
          <div class="recipe-card-desc">${escapeHtml(r.short_description || r.description || "")}</div>
          <div class="recipe-card-meta">推荐 ${escapeHtml(r.recommended_gpu)} · ≥${r.min_vram_gb || 16}GB VRAM</div>
        </button>`;
    })
    .join("");

  recipeBox.querySelectorAll(".recipe-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.wizardRecipeId = card.dataset.recipeId;
      const rec = state.recipes.find((x) => x.id === state.wizardRecipeId);
      if (rec && rec.recommended_gpu) state.wizardGpuTier = rec.recommended_gpu;
      renderDeployWizardCards();
      updateDeployDefaultName();
    });
  });

  const activeRecipe = state.recipes.find((x) => x.id === state.wizardRecipeId) || state.recipes[0];
  const recGpu = activeRecipe?.recommended_gpu || "G4";
  $("deployGpuAdvice").textContent = `${activeRecipe?.name || ""} 推荐 ${recGpu}（至少 ${activeRecipe?.min_vram_gb || 16}GB 显存）`;

  const gpuBox = $("deployGpuCards");
  gpuBox.innerHTML = state.gpus
    .filter((g) => g.id !== "CPU")
    .map((g) => {
      const sel = g.id === state.wizardGpuTier ? "selected" : "";
      const isRec = g.id === recGpu;
      return `
        <button type="button" class="gpu-card ${sel}" data-gpu-id="${escapeHtml(g.id)}">
          <div class="gpu-card-top">
            <span class="gpu-tier">${escapeHtml(g.id)}</span>
            ${isRec ? `<span class="gpu-rec-tag">推荐</span>` : ""}
          </div>
          <div class="gpu-model">${escapeHtml(g.name)}</div>
          <div class="gpu-rate">~${fmtNum(g.estimated_cu_per_hr, 1)} CU/hr</div>
        </button>`;
    })
    .join("");

  gpuBox.querySelectorAll(".gpu-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.wizardGpuTier = card.dataset.gpuId;
      renderDeployWizardCards();
      updateDeployDefaultName();
    });
  });

  const activeGpu = state.gpus.find((g) => g.id === state.wizardGpuTier);
  $("deployCostEstimate").textContent = activeGpu
    ? `约 ${fmtNum(activeGpu.estimated_cu_per_hr, 1)} CU/hr（${activeGpu.vram_gb}GB VRAM）`
    : "-- CU/hr";
  syncDeployHighMemState();
  syncDeployFallbackState(!state.wizardFallbackTouched);
}

function updateDeployDefaultName() {
  const idx = state.nodes.length + 1;
  $("deployNodeName").value = `${state.wizardRecipeId}-${state.wizardGpuTier.toLowerCase()}-${String(idx).padStart(2, "0")}`;
}

function openManualModal(preselectRecipe = null) {
  if (preselectRecipe) $("manualRecipe").value = preselectRecipe;
  $("manualName").value = "";
  $("manualUrl").value = "";
  $("manualModels").value = "";
  $("manualGpu").value = "";
  openModal("manualNodeModal");
}

// ==========================================================================
// RENDER: ACCOUNTS, OAUTH VAULT MODAL & ORPHAN SESSIONS DETECTOR
// ==========================================================================
function switchAccountModalTab(tab) {
  state.accountModalTab = tab;
  $("accountModalTabs")?.querySelectorAll(".modal-tab").forEach((btn) => {
    const active = btn.dataset.accTab === tab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll("[data-acc-pane]").forEach((pane) => {
    pane.classList.toggle("hidden", pane.dataset.accPane !== tab);
  });
}

function openAccountModal(targetAccountId = "", initialTab = "oauth") {
  state.oauthFlow = null;
  $("oauthTargetAccountId").value = targetAccountId || "";

  const banner = $("oauthReauthBanner");
  if (targetAccountId) {
    const acc = state.accounts.find((a) => a.id === targetAccountId);
    banner.textContent = `正在为现有账号「${acc?.email || acc?.name || targetAccountId}」重新授权并刷新独立保险库凭证。`;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }

  // Reset OAuth tab
  $("oauthAuthLink").classList.add("hidden");
  $("oauthAuthLink").href = "#";
  $("btnOAuthCopyUrl").classList.add("hidden");
  $("oauthUrlPreview").classList.add("hidden");
  $("oauthUrlPreview").textContent = "";
  $("oauthCodeInput").value = "";
  $("oauthAccNameInput").value = "";
  $("oauthProxyInput").value = "";

  // Reset JSON / ADC tab
  $("accJsonNameInput").value = "";
  $("accJsonFileInput").value = "";
  $("accJsonContentInput").value = "";
  $("accJsonProxyInput").value = "";
  $("accAdcNameInput").value = "";
  $("accAdcEmailInput").value = "";
  $("accAdcPathInput").value = "";

  // Reset Keyring tab & show live host status
  $("keyringAccNameInput").value = "";
  $("keyringProxyInput").value = "";
  const krNote = $("keyringStatusNote");
  const krBtn = $("btnImportKeyringAccount");
  if (state.keyringAvailable) {
    krNote.textContent = "已检测到本机 OS Keyring 可用，可只读导入已登录的 google-colab-cli 凭证到独立 JSON 保险库。";
    krNote.className = "info-note";
    krBtn.disabled = false;
  } else {
    krNote.textContent = state.keyringReason || "当前无头 Linux 主机未启用 OS Keyring 后端，请优先使用「浏览器 OAuth 一键授权」或「上传凭证 JSON」。";
    krNote.className = "inline-error";
    krBtn.disabled = false;
  }

  switchAccountModalTab(initialTab);
  openModal("accountModal");
}

function renderAccounts() {
  const container = $("accountsContainer");
  if (!state.accounts.length) {
    container.innerHTML = `
      <div class="panel" style="grid-column: 1 / -1;">
        <div class="empty-block">
          <h3>尚未接入 Google Colab 账号</h3>
          <p>点击右上角「接入 Colab 账号」，通过浏览器 2 步 OAuth 授权或凭证 JSON 上传即可立即接入。</p>
        </div>
      </div>`;
  } else {
    container.innerHTML = state.accounts.map((acc) => {
      const burn = Number(acc.usage_rate_cu_hr) || 0;
      const tokStatus = acc.token_status || "unlinked";
      const hasVault = Boolean(acc.token_vault_path);
      const needsReauth = ["reauth_required", "expired", "unlinked"].includes(tokStatus);
      const vaultLabel = acc.token_vault_path
        ? basenameOfPath(acc.token_vault_path)
        : (acc.adc_credentials_path ? `ADC:${basenameOfPath(acc.adc_credentials_path)}` : "未绑定保险库文件");
      return `
        <article class="account-card">
          <div class="node-card-top">
            <div>
              <div class="node-title-row">
                <span class="node-name">${escapeHtml(acc.email || acc.name)}</span>
                ${acc.is_default ? `<span class="status-pill pill-cobalt">默认账号</span>` : ""}
                ${tokenStatusPillHtml(tokStatus)}
                ${statusPillHtml(acc.status === "active" ? "online" : acc.status)}
              </div>
              <div class="node-meta-line mono">
                <span>${escapeHtml(acc.name)}</span>
                <span>认证: ${escapeHtml(acc.auth_provider || "oauth2")}</span>
                ${acc.token_expires_at ? `<span>到期: ${escapeHtml(fmtTime(acc.token_expires_at))}</span>` : ""}
              </div>
            </div>
          </div>

          <div class="account-metrics">
            <div>
              <div class="acc-metric-label">剩余计算单元</div>
              <div class="acc-metric-val mono">${acc.balance_cu !== null && acc.balance_cu !== undefined ? fmtNum(acc.balance_cu, 2) : "--"} <small>CU</small></div>
            </div>
            <div>
              <div class="acc-metric-label">当前消耗速率</div>
              <div class="acc-metric-val mono" style="${burn > 0 ? "color:#B45309;" : ""}">${fmtNum(burn, 2)} <small>/hr</small></div>
            </div>
            <div>
              <div class="acc-metric-label">云端活跃实例</div>
              <div class="acc-metric-val mono">${acc.active_assignments ?? 0}</div>
            </div>
          </div>

          ${acc.last_error ? `<div class="inline-error">${escapeHtml(acc.last_error)}</div>` : ""}

          <div class="node-meta-line mono">
            <span>保险库: ${escapeHtml(vaultLabel)}</span>
            <span>同步: ${escapeHtml(fmtTime(acc.last_synced_at))}</span>
          </div>

          <div class="node-card-actions">
            <div class="node-actions-group">
              <button type="button" class="btn btn-xs btn-secondary" data-acc-action="sync" data-id="${escapeHtml(acc.id)}">刷新配额</button>
              <button type="button" class="btn btn-xs btn-primary" data-acc-action="deploy" data-id="${escapeHtml(acc.id)}">从此账号部署</button>
              ${needsReauth ? `<button type="button" class="btn btn-xs btn-ghost" data-acc-action="reauth" data-id="${escapeHtml(acc.id)}">OAuth 授权</button>` : ""}
              ${hasVault ? `<button type="button" class="btn btn-xs btn-ghost" data-acc-action="export" data-id="${escapeHtml(acc.id)}">导出 JSON</button>` : ""}
            </div>
            ${!acc.is_default ? `<button type="button" class="btn btn-xs btn-ghost" data-acc-action="delete" data-id="${escapeHtml(acc.id)}">移除</button>` : ""}
          </div>
        </article>`;
    }).join("");

    container.querySelectorAll("[data-acc-action]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const act = btn.dataset.accAction;
        const id = btn.dataset.id;
        if (act === "deploy") {
          openDeployWizard(null, id);
          return;
        }
        if (act === "reauth") {
          openAccountModal(id, "oauth");
          return;
        }
        if (act === "export") {
          try {
            const data = await apiFetch(`/admin/api/accounts/${id}/export-json`);
            const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `colab2api-${id}.json`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            toast("已导出独立账号凭证 JSON", "ok");
          } catch (err) {
            toast(`导出失败：${err.message}`, "err");
          }
          return;
        }
        if (act === "sync") {
          btn.disabled = true;
          btn.textContent = "同步中…";
          try {
            await apiFetch(`/admin/api/accounts/${id}/sync`, { method: "POST" });
            toast("账号配额与云端会话已同步", "ok");
            await Promise.all([loadAccounts(), loadDashboard()]);
          } catch (err) {
            toast(`同步失败：${err.message}`, "err");
          } finally {
            btn.disabled = false;
            btn.textContent = "刷新配额";
          }
          return;
        }
        if (act === "delete") {
          const ok = await window.confirmActionModal({
            title: "移除 Colab 账号",
            message: "确认移除此账号配置？（仅删除独立保险库文件，不触碰系统 Keyring）",
            confirmText: "确认移除",
            danger: true,
          });
          if (!ok) return;
          try {
            await apiFetch(`/admin/api/accounts/${id}`, { method: "DELETE" });
            toast("账号配置已移除", "ok");
            await loadAccounts();
          } catch (err) {
            toast(`移除失败：${err.message}`, "err");
          }
        }
      });
    });
  }

  // Render Orphan Sessions Detector
  const orphans = getAllOrphans();
  const pill = $("orphanCountPill");
  pill.textContent = `${orphans.length} 个游离实例`;
  pill.className = `status-pill ${orphans.length ? "pill-error" : "pill-online"}`;

  const box = $("orphansContainer");
  if (!orphans.length) {
    box.innerHTML = `
      <div class="empty-inline ok">
        <span class="status-dot dot-online"></span>
        未检测到未纳管的云端 Colab GPU 实例，所有算力处于受控状态。
      </div>`;
  } else {
    box.innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>账号</th>
              <th>Server Endpoint (<code>[?]</code>)</th>
              <th>硬件规格</th>
              <th>形态</th>
              <th class="text-right">操作</th>
            </tr>
          </thead>
          <tbody>
            ${orphans.map((o) => `
              <tr>
                <td>${escapeHtml(o.account_email)}</td>
                <td class="mono">${escapeHtml(o.endpoint)}</td>
                <td class="mono"><strong>${escapeHtml(o.hardware_label || o.accelerator)}</strong></td>
                <td class="mono">${escapeHtml(o.machine_shape || "STANDARD")}</td>
                <td class="text-right">
                  <div style="display:inline-flex;gap:6px;">
                    <button type="button" class="btn btn-xs btn-primary" data-orphan-adopt="${escapeHtml(o.endpoint)}" data-account="${escapeHtml(o.account_id)}" data-hw="${escapeHtml(o.hardware_label || o.accelerator)}">一键接管</button>
                    <button type="button" class="btn btn-xs btn-danger" data-orphan-stop="${escapeHtml(o.endpoint)}" data-account="${escapeHtml(o.account_id)}">立即释放停机</button>
                  </div>
                </td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>`;

    box.querySelectorAll("[data-orphan-adopt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.adoptContext = {
          accountId: btn.dataset.account,
          endpoint: btn.dataset.orphanAdopt,
          hw: btn.dataset.hw,
        };
        $("adoptSessionSummary").textContent = `Endpoint: ${btn.dataset.orphanAdopt} | Hardware: ${btn.dataset.hw}`;
        $("adoptNodeName").value = `adopted-${(btn.dataset.hw || "gpu").toLowerCase()}-${btn.dataset.orphanAdopt.slice(-6)}`;
        openModal("adoptModal");
      });
    });

    box.querySelectorAll("[data-orphan-stop]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const ep = btn.dataset.orphanStop;
        const accId = btn.dataset.account;
        const ok = await window.confirmActionModal({
          title: "释放云端游离实例",
          message: `确认立即释放云端游离实例 ${ep} 并停止计费？`,
          confirmText: "立即释放",
          danger: true,
        });
        if (!ok) return;
        btn.disabled = true;
        try {
          await apiFetch(`/admin/api/accounts/${accId}/unassign`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ endpoint: ep }),
          });
          toast("已释放云端游离实例", "ok");
          await Promise.all([loadAccounts(), loadDashboard()]);
        } catch (err) {
          toast(`释放失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
      });
    });
  }
}

// ==========================================================================
// RENDER: API KEYS & INTERACTIVE SDK CODE DOCS
// ==========================================================================
function openEditKeyModal(keyId) {
  const k = state.keys.find((x) => x.id === keyId);
  if (!k) return;
  $("editKeyId").value = k.id;
  $("editKeyName").value = k.name || "";
  $("editKeyGroupId").value = k.group_id || "default";
  $("editKeyQuota").value = String(k.quota_limit && k.quota_limit > 0 ? k.quota_limit : 0);
  $("editKeyModels").value = Array.isArray(k.allowed_models) && k.allowed_models.length ? k.allowed_models.join(", ") : "*";
  $("editKeyRpm").value = String(k.rpm_limit || 0);
  $("editKeyConcurrency").value = String(k.max_concurrency || 0);
  $("editKeyExpiresAt").value = isoToDatetimeLocal(k.expires_at);
  $("editKeyAllowIps").value = Array.isArray(k.allow_ips) ? k.allow_ips.join(", ") : "";
  $("editKeyNotes").value = k.notes || "";
  openModal("editKeyModal");
}

function renderKeys() {
  const tbody = $("keysTableBody");
  if (!state.keys.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="table-empty">暂无 API 令牌，请点击右上角「创建新令牌」。</td></tr>`;
    return;
  }

  tbody.innerHTML = state.keys.map((k) => {
    const revealed = state.revealedKeyIds.has(k.id);
    const models = Array.isArray(k.allowed_models) && k.allowed_models.length ? k.allowed_models.join(", ") : "* (全部模型)";
    const quotaText = k.quota_limit && k.quota_limit > 0 ? `${k.quota_used || 0} / ${k.quota_limit}` : `${k.total_requests || k.quota_used || 0} / 不限`;
    const isExpired = k.expires_at ? Date.parse(k.expires_at) < Date.now() : false;
    const ipList = Array.isArray(k.allow_ips) ? k.allow_ips : [];
    const govBadges = [
      k.rpm_limit > 0
        ? `<span class="tag-chip">RPM ${k.rpm_limit}</span>`
        : `<span class="tag-chip">RPM 不限</span>`,
      k.max_concurrency > 0
        ? `<span class="tag-chip">并发 ${k.in_flight ? `${k.in_flight}/` : ""}${k.max_concurrency}</span>`
        : k.in_flight > 0
        ? `<span class="tag-chip tag-wake">活跃并发 ${k.in_flight}</span>`
        : `<span class="tag-chip">并发不限</span>`,
      k.expires_at
        ? `<span class="tag-chip ${isExpired ? "tag-danger" : "tag-wake"}">${isExpired ? "已过期" : `至 ${escapeHtml(fmtTime(k.expires_at))}`}</span>`
        : `<span class="tag-chip tag-drive">永不过期</span>`,
      ipList.length
        ? `<span class="tag-chip" title="${escapeHtml(ipList.join(", "))}">IP 白名单 (${ipList.length})</span>`
        : "",
      k.group_id && k.group_id !== "default"
        ? `<span class="tag-chip">分组 ${escapeHtml(k.group_id)}</span>`
        : "",
    ].filter(Boolean).join("");
    return `
      <tr>
        <td>
          <strong>${escapeHtml(k.name)}</strong>
          <div class="field-hint mono">${k.last_used_at ? `最近使用 ${fmtTime(k.last_used_at)}` : "尚未使用"}</div>
          ${govBadges ? `<div class="key-gov-badges">${govBadges}</div>` : ""}
        </td>
        <td>
          <div class="key-secret-cell">
            <code class="key-code mono">${escapeHtml(revealed ? k.key : maskKey(k.key))}</code>
            <button type="button" class="btn btn-xs btn-ghost" data-key-action="reveal" data-id="${escapeHtml(k.id)}">${revealed ? "隐藏" : "显示"}</button>
            <button type="button" class="btn btn-xs btn-secondary" data-key-action="copy" data-secret="${escapeHtml(k.key)}">复制</button>
          </div>
        </td>
        <td class="mono" style="font-size:11.5px;">${escapeHtml(models)}</td>
        <td class="mono">${escapeHtml(quotaText)}</td>
        <td>
          <label class="switch">
            <input type="checkbox" data-key-toggle="${escapeHtml(k.id)}" ${k.enabled ? "checked" : ""} />
            <span class="switch-track"></span>
            <span class="switch-label">${k.enabled ? "启用" : "停用"}</span>
          </label>
        </td>
        <td class="text-right">
          <div style="display:inline-flex;gap:6px;justify-content:flex-end;">
            <button type="button" class="btn btn-xs btn-ghost" data-key-action="edit" data-id="${escapeHtml(k.id)}">编辑</button>
            <button type="button" class="btn btn-xs btn-danger-outline" data-key-action="delete" data-id="${escapeHtml(k.id)}">撤销删除</button>
          </div>
        </td>
      </tr>`;
  }).join("");

  tbody.querySelectorAll("[data-key-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const act = btn.dataset.keyAction;
      if (act === "copy") {
        copyText(btn.dataset.secret, "API 令牌已复制");
      } else if (act === "reveal") {
        const id = btn.dataset.id;
        if (state.revealedKeyIds.has(id)) state.revealedKeyIds.delete(id);
        else state.revealedKeyIds.add(id);
        renderKeys();
      } else if (act === "edit") {
        openEditKeyModal(btn.dataset.id);
      } else if (act === "delete") {
        const ok = await window.confirmActionModal({
          title: "撤销 API 令牌",
          message: "确认撤销并永久删除该 API 令牌？依赖该密钥的客户端将立即失效。",
          confirmText: "确认撤销",
          danger: true,
        });
        if (!ok) return;
        try {
          await apiFetch(`/admin/api/keys/${btn.dataset.id}`, { method: "DELETE" });
          toast("API 令牌已撤销", "ok");
          await loadKeys();
        } catch (err) {
          toast(`删除失败：${err.message}`, "err");
        }
      }
    });
  });

  tbody.querySelectorAll("[data-key-toggle]").forEach((chk) => {
    chk.addEventListener("change", async () => {
      const id = chk.dataset.keyToggle;
      try {
        await apiFetch(`/admin/api/keys/${id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: chk.checked }),
        });
        toast(chk.checked ? "令牌已启用" : "令牌已停用", "ok");
        await loadKeys();
      } catch (err) {
        chk.checked = !chk.checked;
        toast(`更新状态失败：${err.message}`, "err");
      }
    });
  });
}

function renderDocKeyOptions() {
  const sel = $("docKeySelect");
  const prev = sel.value;
  if (!state.keys.length) {
    sel.innerHTML = `<option value="sk-colab2api-your-key">sk-colab2api-your-key</option>`;
    return;
  }
  sel.innerHTML = state.keys
    .map((k) => `<option value="${escapeHtml(k.key)}">${escapeHtml(k.name)} (${escapeHtml(k.key_prefix || k.key.slice(0, 14))})</option>`)
    .join("");
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  } else {
    const enabled = state.keys.find((k) => k.enabled) || state.keys[0];
    if (enabled) sel.value = enabled.key;
  }
}

function generateSnippet() {
  const origin = getOriginUrl();
  const baseUrl = getBaseUrl();
  const apiKey = $("docKeySelect").value || "sk-colab2api-your-key";
  const model = $("docModelSelect").value || "qwen-image-2.1-turbo";
  const isVideo = model.startsWith("minimax") || model.startsWith("sora");

  if (state.docTab === "gemini") {
    return buildGeminiSnippet(origin, apiKey, model);
  }
  if (state.docTab === "mcp") {
    return buildMcpSnippet(origin, apiKey);
  }

  if (state.docTab === "python") {
    if (isVideo) {
      return `import time, httpx

BASE_URL = "${baseUrl}"
API_KEY = "${apiKey}"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}

# 1. 提交 MiniMax-H3 视频+原生立体声生成任务
resp = httpx.post(
    f"{BASE_URL}/videos/generations",
    headers=HEADERS,
    json={
        "model": "${model}",
        "prompt": "Cinematic drone shot over ocean waves at golden hour. Audio: crisp ocean surf.",
        "mode": "t2v",
        "precision": "bf16",
        "speed": "turbo_8",
        "width": 1344,
        "height": 768,
        "duration": 5.0,
    },
    timeout=60,
).json()
job_id = resp["job_id"]
print("已提交任务:", job_id)

# 2. 轮询渲染进度并获取 MP4 地址
while True:
    st = httpx.get(f"{BASE_URL}/videos/generations/{job_id}", headers=HEADERS).json()
    print(f"{st['status']} | {st.get('progress_pct', 0)}% | {st.get('stage', '')}")
    if st["status"] in ("completed", "failed", "cancelled"):
        print("结果:", st.get("video_url") or st.get("error"))
        break
    time.sleep(2)`;
    }
    return `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="${apiKey}",
)

# 1. 标准 OpenAI Images API 文生图（自动路由到在线 Qwen-Image-2.1 节点）
img = client.images.generate(
    model="${model}",
    prompt="A precision anodized aluminum synthesizer on a minimalist desk, studio macro lighting",
    size="1024x1024",
    response_format="url",
)
print("生成图片地址:", img.data[0].url)

# 2. 也支持通过 Chat Completions 接入（适配 Cherry Studio / OpenWebUI / New API）
chat = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "画一张未来主义风格的城市建筑摄影海报"}],
)
print(chat.choices[0].message.content)`;
  }

  if (state.docTab === "curl") {
    return `# 1) 文生图 (Qwen-Image-2.1-Turbo 8步极速)
curl -X POST "${baseUrl}/images/generations" \\
  -H "Authorization: Bearer ${apiKey}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "qwen-image-2.1-turbo",
    "prompt": "Minimalist studio photography of ceramic tea set, warm morning light",
    "size": "1024x1024",
    "response_format": "url"
  }'

# 2) 指令改图 (Multipart Image Edit)
curl -X POST "${baseUrl}/images/edits" \\
  -H "Authorization: Bearer ${apiKey}" \\
  -F "model=qwen-image-edit-2.1" \\
  -F "image=@input.png" \\
  -F "prompt=将背景替换为雪山日落并增强胶片质感" \\
  -F "size=1024x1024"

# 3) MiniMax-H3 音视频生成（异步提交 + 进度查询）
curl -X POST "${baseUrl}/videos/generations" \\
  -H "Authorization: Bearer ${apiKey}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "minimax-h3-turbo",
    "prompt": "雨夜东京街头跑车驶过水洼。音频：雨声与低沉引擎声。",
    "width": 1344,
    "height": 768,
    "duration": 5.0
  }'`;
  }

  // New API / Cherry Studio
  return `# =====================================================================
# New API / One-API / Sub2API / Cherry Studio 上游渠道配置参数
# =====================================================================
渠道类型 (Channel Type):  OpenAI (Custom / OpenAI Compatible)
代理地址 (Base URL):      ${baseUrl}
密钥 (API Key):           ${apiKey}
支持模型 (Models):        qwen-image-2.1-turbo,qwen-image-2.1,qwen-image-edit-2.1,minimax-h3,minimax-h3-bf16,minimax-h3-int8,minimax-h3-turbo

# JSON 格式导入参考（如 Cherry Studio / OpenWebUI Custom Provider）
{
  "provider": "Colab2API",
  "type": "openai",
  "baseURL": "${baseUrl}",
  "apiKey": "${apiKey}",
  "models": [
    "qwen-image-2.1-turbo",
    "qwen-image-2.1",
    "qwen-image-edit-2.1",
    "minimax-h3",
    "minimax-h3-turbo"
  ]
}`;
}

function renderDocSnippet() {
  const isModelsTab = state.docTab === "models";
  $("docCodePanel").classList.toggle("hidden", isModelsTab);
  $("docModelsPanel").classList.toggle("hidden", !isModelsTab);
  $("btnCopySnippet").classList.toggle("hidden", isModelsTab);
  if (!isModelsTab) {
    $("docCodeSurface").textContent = generateSnippet();
  }
}

function renderDocModelsTable() {
  const tbody = $("docModelsTableBody");
  const rows = state.modelsCatalog || [];
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="4" class="table-empty">暂无目录数据</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((m) => {
    const id = m.id || "";
    const online = Boolean(m.online);
    const aliasBadge = m.is_alias && m.alias_of
      ? ` <span class="tag-chip">别名 → ${escapeHtml(m.alias_of)}</span>`
      : "";
    const targetRef = m.alias_of || id;
    const endpoint = targetRef.includes("edit")
      ? "POST /v1/images/edits · /v1beta:generateContent"
      : m.recipe_id === "hub-llm-vllm" || m.recipe_id === "hub-llm-ollama" || targetRef.startsWith("vllm") || m.recipe_id === "vllm-openai"
      ? "POST /v1/chat/completions (SSE Stream)"
      : m.recipe_id === "hub-video-diffusers" || targetRef.startsWith("minimax")
      ? "POST /v1/videos/generations · /v1beta:generateContent"
      : m.recipe_id === "hub-image-diffusers" || targetRef.startsWith("qwen") || targetRef.startsWith("flux")
      ? "POST /v1/images/generations · /v1beta:predict"
      : "POST /v1/images/generations · /v1/chat/completions";
    return `
      <tr>
        <td class="mono"><strong>${escapeHtml(id)}</strong>${aliasBadge}</td>
        <td class="mono">${escapeHtml(m.recipe_id || m.owned_by || "colab2api")}</td>
        <td><span class="status-pill ${online ? "pill-online" : "pill-stopped"}">${online ? "在线可路由" : "待部署节点"}</span></td>
        <td class="mono" style="font-size:11.5px;">${escapeHtml(endpoint)}</td>
      </tr>`;
  }).join("");
}

// ==========================================================================
// PLAYGROUND: TRI-MODE (MINIMAX-H3 + QWEN-IMAGE-2.1 + RAW API / MCP TESTER)
// ==========================================================================
const RAW_TESTER_PRESETS = {
  v1_models: { method: "GET", path: "/v1/models", body: "" },
  v1_chat: {
    method: "POST",
    path: "/v1/chat/completions",
    body: JSON.stringify(
      {
        model: "vllm-openai",
        messages: [{ role: "user", content: "Hello from Colab2API Raw API Tester!" }],
        stream: false,
      },
      null,
      2
    ),
  },
  v1_image: {
    method: "POST",
    path: "/v1/images/generations",
    body: JSON.stringify(
      {
        model: "qwen-image-2.1-turbo",
        prompt: "Minimalist studio photograph of anodized aluminum control deck, 85mm macro",
        size: "1024x1024",
        n: 1,
        response_format: "url",
      },
      null,
      2
    ),
  },
  v1beta_models: { method: "GET", path: "/v1beta/models", body: "" },
  v1beta_gen: {
    method: "POST",
    path: "/v1beta/models/qwen-image-2.1-turbo:generateContent",
    body: JSON.stringify(
      {
        contents: [
          {
            role: "user",
            parts: [{ text: "Architectural concrete pavilion in alpine mist at dawn" }],
          },
        ],
      },
      null,
      2
    ),
  },
  mcp_tools: {
    method: "POST",
    path: "/mcp",
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }, null, 2),
  },
  mcp_cu: {
    method: "POST",
    path: "/mcp",
    body: JSON.stringify(
      { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "get_cu_balance", arguments: {} } },
      null,
      2
    ),
  },
};

function renderRawKeyOptions() {
  const sel = $("rawApiKeySelect");
  if (!sel) return;
  const prev = sel.value;
  const opts = [`<option value="__playground__">本地 Playground Token (环回免密调试)</option>`];
  for (const k of state.keys || []) {
    if (!k.enabled) continue;
    opts.push(`<option value="${escapeHtml(k.key)}">${escapeHtml(k.name)} (${escapeHtml(k.key_prefix || k.key.slice(0, 14))})</option>`);
  }
  sel.innerHTML = opts.join("");
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  } else if (state.keys.some((k) => k.enabled)) {
    sel.value = state.keys.find((k) => k.enabled).key;
  }
}

function switchPlaygroundStudio(studio) {
  if (studio !== "minimax") stopH3Scope();
  state.pgStudio = studio;
  $("pgStudioSwitcher").querySelectorAll(".studio-tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.studio === studio);
  });
  $("pgStudioMinimax").classList.toggle("hidden", studio !== "minimax");
  $("pgStudioQwen").classList.toggle("hidden", studio !== "qwen");
  $("pgStudioChat")?.classList.toggle("hidden", studio !== "chat");
  $("pgStudioRaw")?.classList.toggle("hidden", studio !== "raw");
  if (studio === "raw") renderRawKeyOptions();
  if (studio === "chat") renderChatModelOptions();
  if (studio === "minimax") renderVideoPlaygroundModels();
  updatePlaygroundNodeBanner();
}

function findMatchingOnlineNodes(studio) {
  if (studio === "chat") {
    return (state.nodes || []).filter((n) => {
      if (n.status !== "online") return false;
      if (n.backend_type === "openai_http") return true;
      return ["vllm-openai", "hub-llm-vllm", "hub-llm-ollama"].includes(n.recipe_id);
    });
  }
  if (studio === "qwen") {
    return (state.nodes || []).filter((n) => {
      if (n.status !== "online") return false;
      if (n.recipe_id === "qwen-image-2.1" || n.backend_type === "qwen_http") return true;
      return (n.models || []).some((m) => m.startsWith("qwen") || m.startsWith("flux"));
    });
  }
  return (state.nodes || []).filter((n) => {
    if (n.status !== "online") return false;
    if (
      n.recipe_id === "minimax-h3" ||
      n.recipe_id === "hub-video-diffusers" ||
      n.backend_type === "video_http"
    ) {
      return true;
    }
    return (n.models || []).some((m) => m.startsWith("minimax"));
  });
}

function renderVideoPlaygroundModels() {
  const sel = $("h3VideoModelSelect");
  const hint = $("h3VideoModelHint");
  if (!sel) return;
  const prev = sel.value;
  const opts = [
    `<option value="__minimax_auto__">minimax-h3 (MiniMax-H3 随精度自动选择)</option>`,
  ];
  const seen = new Set(["minimax-h3", "minimax-h3-bf16", "minimax-h3-int8", "minimax-h3-turbo"]);
  let hubVideoCount = 0;

  for (const n of state.nodes || []) {
    if (n.status !== "online") continue;
    const isVideoHttp = n.backend_type === "video_http" || n.recipe_id === "hub-video-diffusers";
    if (!isVideoHttp) continue;
    const models = Array.isArray(n.models) && n.models.length ? n.models : [n.extra_config?.hub_repo_id || n.name];
    for (const m of models) {
      if (!m || seen.has(m)) continue;
      seen.add(m);
      hubVideoCount++;
      opts.push(
        `<option value="${escapeHtml(m)}">${escapeHtml(m)} (Hub Video · ${escapeHtml(n.gpu_tier || "GPU")})</option>`
      );
    }
  }
  sel.innerHTML = opts.join("");
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
  if (hint) {
    hint.textContent = hubVideoCount > 0 ? `含 ${hubVideoCount} 个在线 Hub 视频模型` : "自动匹配在线视频节点";
  }
}

function renderChatModelOptions() {
  const sel = $("chatModelSelect");
  const cntHint = $("chatOnlineCountHint");
  if (!sel) return;
  const prev = sel.value;
  const onlineLlmNodes = findMatchingOnlineNodes("chat");
  const seen = new Set();
  const opts = [];

  for (const n of onlineLlmNodes) {
    const models = Array.isArray(n.models) && n.models.length
      ? n.models
      : [n.extra_config?.served_model_name || n.extra_config?.hub_repo_id || n.recipe_id || "vllm-openai"];
    const eng = n.recipe_id === "hub-llm-ollama" ? "Ollama" : "vLLM";
    for (const m of models) {
      if (!m || seen.has(m)) continue;
      seen.add(m);
      opts.push(
        `<option value="${escapeHtml(m)}">${escapeHtml(m)} (${eng} · ${escapeHtml(n.gpu_tier || "GPU")} 在线)</option>`
      );
    }
  }

  if (!opts.length) {
    opts.push(`<option value="vllm-openai">vllm-openai (暂无在线 LLM 节点)</option>`);
  }
  sel.innerHTML = opts.join("");
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
  if (cntHint) {
    cntHint.textContent = `${onlineLlmNodes.length} 个在线 LLM 节点`;
  }
}

function updatePlaygroundNodeBanner() {
  const studio = state.pgStudio;
  const dot = $("pgNodeDot");
  const label = $("pgNodeLabel");
  const banner = $("pgNoNodeBanner");

  renderVideoPlaygroundModels();
  renderChatModelOptions();

  if (studio === "raw") {
    dot.className = "status-dot dot-cobalt";
    label.textContent = `网关实时调试就绪 (${getOriginUrl() || "local"})`;
    banner.classList.add("hidden");
    return;
  }

  const matches = findMatchingOnlineNodes(studio);

  if (matches.length > 0) {
    const n = matches[0];
    dot.className = "status-dot dot-online";
    const vram = n.vram_total_gb > 0 ? ` · ${fmtNum(n.vram_used_gb, 1)}/${fmtNum(n.vram_total_gb, 0)}GB` : "";
    label.textContent = `已就绪: ${n.name} (${n.gpu_name || n.gpu_tier}${vram})`;
    banner.classList.add("hidden");
  } else {
    dot.className = "status-dot dot-amber";
    const needLabel =
      studio === "qwen"
        ? "图像生成"
        : studio === "chat"
        ? "文本对话 LLM (vLLM / Ollama)"
        : "音视频生成";
    label.textContent = `暂无在线 ${needLabel} 节点`;
    $("pgNoNodeTitle").textContent = `当前没有在线的 ${needLabel} 算力节点`;
    $("pgNoNodeDesc").textContent =
      studio === "qwen"
        ? "推荐使用 L4 (24GB) 或 G4 (96GB) 一键部署 Qwen-Image-2.1，或前往「开源模型广场」一键部署 Diffusers 图像模型。"
        : studio === "chat"
        ? "可点击右侧按钮部署 vLLM 节点，或前往「开源模型广场」一键部署 HuggingFace / ModelScope / Ollama 开源大语言模型。"
        : "下方本地片库中的历史视频仍可直接播放与下载。如需生成新视频，请一键部署 MiniMax-H3 或前往「开源模型广场」部署 Diffusers Video 模型。";
    banner.classList.remove("hidden");
  }
}

function setChatError(msg) {
  const el = $("chatErrorBanner");
  if (!el) return;
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.classList.remove("hidden");
    el.textContent = msg;
  }
}

function renderChatMessages() {
  const bay = $("chatMessagesBay");
  const copyBtn = $("btnChatCopyLast");
  if (!bay) return;

  const msgs = state.chat.messages;
  if (copyBtn) {
    copyBtn.disabled = !state.chat.lastReply;
  }

  if (!msgs.length) {
    bay.innerHTML = `
      <div class="empty-block">
        <h3>文本对话演练场待命</h3>
        <p>通过 <code>POST /v1/chat/completions</code>（<code>stream: true</code>）直连已部署的 <code>vLLM</code> / <code>Ollama</code> 节点并实时流式渲染输出。</p>
      </div>`;
    return;
  }

  bay.innerHTML = msgs
    .map((m) => {
      const isUser = m.role === "user";
      const roleLabel = isUser ? "USER" : `ASSISTANT · ${m.model || "LLM"}`;
      const meta = m.meta ? `<span class="chat-msg-meta mono">${escapeHtml(m.meta)}</span>` : "";
      const reasoningHtml = m.reasoning
        ? `<details class="chat-reasoning"><summary class="mono">思考过程 (Reasoning)</summary><div class="chat-reasoning-body">${escapeHtml(m.reasoning)}</div></details>`
        : "";
      const bodyHtml = m.content
        ? escapeHtml(m.content)
        : m.streaming
        ? `<span class="field-hint mono">正在等待首 Token…</span>`
        : `<span class="field-hint">(空回复)</span>`;
      return `
        <div class="chat-msg ${isUser ? "is-user" : "is-assistant"}">
          <div class="chat-msg-head">
            <span class="chat-msg-role mono">${escapeHtml(roleLabel)}</span>
            ${meta}
          </div>
          ${reasoningHtml}
          <div class="chat-msg-body">${bodyHtml}${m.streaming ? `<span class="chat-cursor" aria-hidden="true"></span>` : ""}</div>
        </div>`;
    })
    .join("");
  bay.scrollTop = bay.scrollHeight;
}

async function sendChatMessage() {
  if (state.chat.streaming) return;
  setChatError("");

  const inp = $("chatUserInput");
  const userText = (inp?.value || "").trim();
  if (!userText) {
    setChatError("请输入对话内容");
    inp?.focus();
    return;
  }

  const model = ($("chatModelSelect")?.value || "vllm-openai").trim();
  const sysPrompt = ($("chatSystemPrompt")?.value || "").trim();
  const temperature = parseFloat($("chatTempSlider")?.value || "0.7");
  const maxTokens = parseInt($("chatMaxTokens")?.value || "1024", 10) || 1024;

  state.chat.messages.push({ role: "user", content: userText, model });
  if (inp) inp.value = "";

  const apiMessages = [];
  if (sysPrompt) apiMessages.push({ role: "system", content: sysPrompt });
  for (const m of state.chat.messages) {
    if (m.role === "user" || (m.role === "assistant" && m.content)) {
      apiMessages.push({ role: m.role, content: m.content });
    }
  }

  const assistantMsg = { role: "assistant", content: "", reasoning: "", model, streaming: true, meta: "" };
  state.chat.messages.push(assistantMsg);
  state.chat.streaming = true;

  const ctrl = new AbortController();
  state.chat.abortController = ctrl;

  const sendBtn = $("btnChatSend");
  const stopBtn = $("btnChatStop");
  const stPill = $("chatStreamStatus");
  const metaEl = $("chatStreamMeta");
  if (sendBtn) sendBtn.disabled = true;
  if (stopBtn) stopBtn.classList.remove("hidden");
  if (stPill) {
    stPill.textContent = "流式输出中…";
    stPill.className = "status-pill pill-busy mono";
  }
  renderChatMessages();

  const t0 = performance.now();
  let chunkCount = 0;

  try {
    if (!state.playgroundToken) {
      await loadDashboard();
    }
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: getPlaygroundHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        model,
        messages: apiMessages,
        stream: true,
        temperature: Number.isFinite(temperature) ? temperature : 0.7,
        max_tokens: maxTokens,
      }),
      signal: ctrl.signal,
    });

    if (!resp.ok) {
      const errTxt = await resp.text().catch(() => `HTTP ${resp.status}`);
      let detail = errTxt;
      try {
        const j = JSON.parse(errTxt);
        detail = j?.error?.message || j?.detail || errTxt;
      } catch (_) {}
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }

    const ct = (resp.headers.get("content-type") || "").toLowerCase();
    if (ct.includes("application/json") || !resp.body) {
      const data = await resp.json();
      const content = data?.choices?.[0]?.message?.content || "";
      assistantMsg.content = typeof content === "string" ? content : JSON.stringify(content);
      chunkCount = 1;
    } else {
      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      let done = false;

      while (!done) {
        const { value, done: streamDone } = await reader.read();
        if (streamDone) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split(/\r?\n/);
        buf = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line || line.startsWith(":")) continue;
          if (!line.startsWith("data:")) continue;
          const payloadStr = line.slice(5).trim();
          if (payloadStr === "[DONE]") {
            done = true;
            break;
          }
          try {
            const evt = JSON.parse(payloadStr);
            const delta = evt?.choices?.[0]?.delta || evt?.choices?.[0]?.message || {};
            if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
              assistantMsg.reasoning += delta.reasoning_content;
              chunkCount++;
            }
            if (typeof delta.content === "string" && delta.content) {
              assistantMsg.content += delta.content;
              chunkCount++;
            }
            renderChatMessages();
            if (metaEl) {
              const sec = ((performance.now() - t0) / 1000).toFixed(1);
              metaEl.textContent = `${model} · ${chunkCount} chunks · ${sec}s`;
            }
          } catch (_) {
            // Skip malformed SSE heartbeat frames cleanly
          }
        }
      }
    }

    const elapsedMs = Math.round(performance.now() - t0);
    assistantMsg.meta = `${chunkCount} chunks · ${(elapsedMs / 1000).toFixed(2)}s`;
    if (assistantMsg.content) state.chat.lastReply = assistantMsg.content;
    if (stPill) {
      stPill.textContent = "流式完成";
      stPill.className = "status-pill pill-online mono";
    }
    if (metaEl) metaEl.textContent = `${model} · ${chunkCount} chunks · ${elapsedMs} ms`;
  } catch (err) {
    if (err.name === "AbortError") {
      assistantMsg.meta = "已手动停止";
      if (assistantMsg.content) state.chat.lastReply = assistantMsg.content;
      if (stPill) {
        stPill.textContent = "已中断";
        stPill.className = "status-pill pill-idle mono";
      }
    } else {
      const msg = err.message || String(err);
      setChatError(`对话请求失败：${msg}`);
      if (!assistantMsg.content) {
        assistantMsg.content = `[错误] ${msg}`;
      }
      if (stPill) {
        stPill.textContent = "请求失败";
        stPill.className = "status-pill pill-error mono";
      }
    }
  } finally {
    assistantMsg.streaming = false;
    state.chat.streaming = false;
    state.chat.abortController = null;
    if (sendBtn) sendBtn.disabled = false;
    if (stopBtn) stopBtn.classList.add("hidden");
    renderChatMessages();
  }
}

// H3 Frame-grid helpers
function snapH3Frames(sec) {
  const raw = Math.max(5, Math.round(sec * 24));
  return raw + ((5 - (raw % 17)) % 17);
}

function formatTimecode(frames) {
  const sec = Math.floor(frames / 24);
  const rem = frames % 24;
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(Math.floor(sec / 60))}:${pad(sec % 60)}:${pad(rem)}`;
}

function updateH3DurationDisplay() {
  const val = parseFloat($("h3DurationSlider").value);
  const frames = snapH3Frames(val);
  $("h3TcReadout").textContent = formatTimecode(frames);
  $("h3FrameBadge").textContent = `${frames} 帧 · ${(frames / 24).toFixed(2)}s`;
}

// WebAudio 32kHz Stereo Scope (play-gated to avoid idle requestAnimationFrame leak)
let audioCtx = null;
let audioAnalyser = null;
let audioConnected = false;
let audioScopeRaf = null;

function initH3AudioScope() {
  const video = $("h3Player");
  if (!video) return;
  if (!audioConnected) {
    try {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = audioCtx.createMediaElementSource(video);
      audioAnalyser = audioCtx.createAnalyser();
      audioAnalyser.fftSize = 64;
      src.connect(audioAnalyser);
      audioAnalyser.connect(audioCtx.destination);
      audioConnected = true;
    } catch (_) {
      return;
    }
  }
  drawH3Scope();
}

function stopH3Scope() {
  if (audioScopeRaf !== null) {
    cancelAnimationFrame(audioScopeRaf);
    audioScopeRaf = null;
  }
}

function drawH3Scope() {
  if (audioScopeRaf !== null) return;
  const canvas = $("h3AudioScope");
  const video = $("h3Player");
  if (!canvas || !video) return;
  const ctx = canvas.getContext("2d");
  const data = new Uint8Array(audioAnalyser ? audioAnalyser.frequencyBinCount : 32);
  function loop() {
    if (
      video.paused ||
      video.ended ||
      state.activeView !== "playground" ||
      state.pgStudio !== "minimax"
    ) {
      audioScopeRaf = null;
      return;
    }
    audioScopeRaf = requestAnimationFrame(loop);
    ctx.fillStyle = "#0E1218";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (!audioAnalyser) return;
    audioAnalyser.getByteFrequencyData(data);
    const barW = 4;
    const gap = 2;
    const count = Math.floor(canvas.width / (barW + gap));
    for (let i = 0; i < count; i++) {
      const v = data[i % data.length] / 255;
      const h = Math.max(2, Math.round(v * (canvas.height - 4)));
      ctx.fillStyle = v > 0.72 ? "#F59E0B" : "#10B981";
      ctx.fillRect(i * (barW + gap) + 1, canvas.height - h - 2, barW, h);
    }
  }
  loop();
}

function bindDropzone(dropId, inputId, clearId) {
  const dz = $(dropId);
  const inp = $(inputId);
  const clr = $(clearId);
  if (!dz || !inp || !clr) return;

  function showFile(file) {
    let img = dz.querySelector("img");
    if (!img) {
      img = document.createElement("img");
      dz.appendChild(img);
    }
    img.src = URL.createObjectURL(file);
    dz.classList.add("has-image");
  }

  inp.addEventListener("change", () => {
    if (inp.files && inp.files[0]) showFile(inp.files[0]);
  });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); });
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer?.files?.[0];
    if (f && f.type.startsWith("image/")) {
      const dt = new DataTransfer();
      dt.items.add(f);
      inp.files = dt.files;
      showFile(f);
    }
  });
  clr.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    inp.value = "";
    const img = dz.querySelector("img");
    if (img) img.remove();
    dz.classList.remove("has-image");
  });
}

function getVideoUrl(clip) {
  return clip.video_url || clip.output_url || (clip.filename ? `/media/${clip.filename}` : "");
}

function applyH3Preview(clip) {
  state.h3.currentClip = clip;
  const player = $("h3Player");
  const empty = $("h3EmptyMonitor");
  const specs = $("h3ClipSpecs");
  const dl = $("btnH3Download");
  const reuse = $("btnH3Reuse");

  if (!clip) {
    player.classList.add("hidden");
    empty.classList.remove("hidden");
    specs.innerHTML = "<span>尚未选择成片</span>";
    dl.href = "#";
    reuse.disabled = true;
    return;
  }

  const url = getVideoUrl(clip);
  empty.classList.add("hidden");
  player.classList.remove("hidden");
  if (player.getAttribute("src") !== url) {
    player.src = url;
  }
  const prec = (clip.precision || "bf16").toUpperCase();
  const steps = clip.total_steps || clip.steps || 8;
  specs.innerHTML = `
    <span>${clip.width || 1344}×${clip.height || 768}</span>
    <span>${clip.frames || "--"}f (${clip.duration ? Number(clip.duration).toFixed(2) : "--"}s)</span>
    <span>${escapeHtml(prec)} · ${steps}步</span>
    ${clip.elapsed_sec ? `<span>耗时 ${Number(clip.elapsed_sec).toFixed(1)}s</span>` : ""}
    ${clip.file_size_mb ? `<span>${clip.file_size_mb} MB</span>` : ""}
  `;
  dl.href = url;
  dl.download = clip.filename || "minimax_h3.mp4";
  reuse.disabled = false;
}

function selectH3Clip(clip) {
  applyH3Preview(clip);
  renderH3Reel(false);
}

function renderH3Reel(autoSelectFirst = false) {
  const videos = state.jobs.filter(
    (j) => (j.job_type || "video") === "video" && j.status === "completed" && getVideoUrl(j)
  );
  $("h3ReelCount").textContent = `${videos.length} 条成片`;
  const strip = $("h3ReelStrip");

  if (!videos.length) {
    strip.innerHTML = `<div class="field-hint" style="padding:10px 4px;">暂无本地视频成片记录</div>`;
    if (autoSelectFirst || state.h3.currentClip) applyH3Preview(null);
    return;
  }

  const curIdExisting = state.h3.currentClip?.id || state.h3.currentClip?.job_id;
  const curStillExists = curIdExisting && videos.some((v) => (v.id || v.job_id) === curIdExisting);
  if (autoSelectFirst || !curStillExists) {
    applyH3Preview(videos[0]);
  }

  strip.innerHTML = "";
  for (const item of videos) {
    const itemId = item.id || item.job_id;
    const curId = state.h3.currentClip?.id || state.h3.currentClip?.job_id;
    const card = document.createElement("div");
    card.className = `reel-card ${curId === itemId ? "active" : ""}`;
    card.innerHTML = `
      <button type="button" class="reel-del" title="删除">×</button>
      <div class="reel-prompt">${escapeHtml(item.prompt || item.filename || itemId)}</div>
      <div class="reel-meta mono">
        <span class="reel-tag">${escapeHtml((item.precision || "bf16").toUpperCase())} · ${item.total_steps || item.steps || 8}步</span>
        <span>${item.width || 1344}×${item.height || 768} · ${item.duration ? Number(item.duration).toFixed(1) : "--"}s</span>
      </div>`;
    card.addEventListener("click", () => selectH3Clip(item));
    card.querySelector(".reel-del").addEventListener("click", async (e) => {
      e.stopPropagation();
      const ok = await window.confirmActionModal({
        title: "删除本地视频记录",
        message: "确认删除这条本地成片记录？",
        confirmText: "确认删除",
        danger: true,
      });
      if (!ok) return;
      try {
        await apiFetch(`/admin/api/jobs/${itemId}`, { method: "DELETE" });
        if (curId === itemId) state.h3.currentClip = null;
        await loadJobs(true);
      } catch (err) {
        toast(`删除失败：${err.message}`, "err");
      }
    });
    strip.appendChild(card);
  }
}

function formatEta(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return "";
  const s = Math.max(0, Math.round(Number(sec)));
  if (s < 60) return `预计剩余 ${s}s`;
  return `预计剩余 ${Math.floor(s / 60)}分${String(s % 60).padStart(2, "0")}秒`;
}

function setH3Error(msg) {
  const el = $("h3ErrorBanner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.classList.remove("hidden");
    el.textContent = msg;
  }
}

async function attachH3RunningJob(jobId) {
  if (!jobId || state.h3.activeJobId === jobId) return;
  state.h3.activeJobId = jobId;
  const btn = $("btnH3Generate");
  const overlay = $("h3RenderOverlay");
  btn.disabled = true;
  btn.textContent = "渲染进行中…";
  overlay.classList.add("active");
  try {
    await trackH3Job(jobId);
  } catch (err) {
    setH3Error(err.message || String(err));
    overlay.classList.remove("active");
  } finally {
    state.h3.activeJobId = null;
    btn.disabled = false;
    btn.textContent = "开始生成音视频";
  }
}

async function trackH3Job(jobId) {
  const overlay = $("h3RenderOverlay");
  while (true) {
    const j = await apiFetch(`/admin/api/jobs/${jobId}`);
    $("h3RenderStage").textContent = j.stage || j.status || "处理中…";
    $("h3RenderSteps").textContent = `STEP ${j.step || 0} / ${j.total_steps || 8}`;
    $("h3RenderElapsed").textContent = `已用 ${(Number(j.elapsed_sec) || 0).toFixed(1)}s`;
    const sp = j.sec_per_step ? `${j.sec_per_step}s/步` : "";
    const eta = formatEta(j.eta_sec);
    $("h3RenderEta").textContent = [sp, eta].filter(Boolean).join(" · ");

    let pct = typeof j.progress_pct === "number" && j.progress_pct > 0 ? j.progress_pct : 6;
    if (j.status === "uploading") pct = 8;
    else if (j.status === "downloading") pct = 98;
    else if (j.status === "completed") pct = 100;
    $("h3RenderPct").textContent = `${pct}%`;
    $("h3RenderFill").style.width = `${pct}%`;

    if (j.status === "completed") {
      overlay.classList.remove("active");
      toast("MiniMax-H3 音视频生成完成", "ok");
      await loadJobs(true);
      $("h3Player").play().catch(() => {});
      return;
    }
    if (j.status === "failed" || j.status === "cancelled") {
      overlay.classList.remove("active");
      throw new Error(j.error || (j.status === "cancelled" ? "渲染已中断" : "生成失败"));
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
}

// Qwen-Image-2.1 Gallery & Preview
function getImageUrl(job) {
  return (
    job.output_url ||
    (Array.isArray(job.image_urls) && job.image_urls[0]) ||
    (Array.isArray(job.images) && job.images[0]?.url) ||
    (job.filename ? `/media/${job.filename}` : "")
  );
}

function updateQwenCompareSplit(pct) {
  const v = Math.max(0, Math.min(100, Number(pct) || 50));
  const clip = $("qwenCompareAfterClip");
  const div = $("qwenCompareDivider");
  const slider = $("qwenCompareSlider");
  if (clip) clip.style.clipPath = `inset(0 0 0 ${v}%)`;
  if (div) div.style.left = `${v}%`;
  if (slider && String(slider.value) !== String(v)) slider.value = String(v);
}

function applyQwenDisplayMode(beforeUrl, afterUrl) {
  const img = $("qwenPreviewImg");
  const cmpWrap = $("qwenCompareWrap");
  const toggleBtn = $("btnQwenCompareToggle");
  const canCompare = Boolean(beforeUrl && afterUrl);

  if (toggleBtn) {
    toggleBtn.classList.toggle("hidden", !canCompare);
    toggleBtn.textContent = state.qwen.compareMode ? "单图视图" : "分屏对比";
  }

  if (canCompare && state.qwen.compareMode && cmpWrap) {
    img.classList.add("hidden");
    cmpWrap.classList.remove("hidden");
    $("qwenCompareBefore").src = beforeUrl;
    $("qwenCompareAfter").src = afterUrl;
    updateQwenCompareSplit($("qwenCompareSlider")?.value || 50);
  } else {
    cmpWrap?.classList.add("hidden");
    if (afterUrl) {
      img.classList.remove("hidden");
      img.src = afterUrl;
    }
  }
}

function renderQwenBatchGrid(imagesList, activeUrl) {
  const panel = $("qwenBatchResultsPanel");
  const grid = $("qwenBatchGrid");
  const cntEl = $("qwenBatchCount");
  if (!panel || !grid) return;

  const list = Array.isArray(imagesList) ? imagesList.filter(Boolean) : [];
  if (list.length <= 1) {
    panel.classList.add("hidden");
    return;
  }

  panel.classList.remove("hidden");
  if (cntEl) cntEl.textContent = `${list.length} 张候选`;
  grid.innerHTML = list
    .map((entry, idx) => {
      const url = typeof entry === "string" ? entry : entry.url;
      const fname = typeof entry === "string" ? `qwen_batch_${idx + 1}.png` : (entry.filename || `qwen_batch_${idx + 1}.png`);
      return `
        <button type="button" class="batch-thumb-card ${url === activeUrl ? "active" : ""}" data-batch-url="${escapeHtml(url)}" data-batch-file="${escapeHtml(fname)}" title="查看第 ${idx + 1} 张候选">
          <img src="${escapeHtml(url)}" alt="候选图 #${idx + 1}" />
          <span class="batch-thumb-idx mono">#${idx + 1}</span>
        </button>`;
    })
    .join("");

  grid.querySelectorAll("[data-batch-url]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const url = btn.dataset.batchUrl;
      const fname = btn.dataset.batchFile || "qwen_image.png";
      grid.querySelectorAll("[data-batch-url]").forEach((b) => b.classList.toggle("active", b === btn));
      const cur = state.qwen.currentImage;
      const curId = cur?.id || cur?.job_id;
      const beforeUrl = (curId && state.qwen.editSourceMap.get(curId)) || null;
      applyQwenDisplayMode(beforeUrl, url);
      $("btnQwenDownload").href = url;
      $("btnQwenDownload").download = fname;
    });
  });
}

function applyQwenPreview(job) {
  state.qwen.currentImage = job;
  const img = $("qwenPreviewImg");
  const empty = $("qwenEmptyMonitor");
  const specs = $("qwenImageSpecs");
  const dl = $("btnQwenDownload");
  const reuse = $("btnQwenReuse");
  const toEdit = $("btnQwenToEdit");

  if (!job) {
    state.qwen.batchImages = [];
    state.qwen.compareMode = false;
    img.classList.add("hidden");
    img.removeAttribute("src");
    $("qwenCompareWrap")?.classList.add("hidden");
    $("btnQwenCompareToggle")?.classList.add("hidden");
    $("qwenBatchResultsPanel")?.classList.add("hidden");
    empty.classList.remove("hidden");
    specs.innerHTML = "<span>尚未生成图像</span>";
    dl.href = "#";
    dl.removeAttribute("download");
    reuse.disabled = true;
    toEdit.disabled = true;
    return;
  }

  const url = getImageUrl(job);
  const jobId = job.id || job.job_id;
  const beforeUrl = (jobId && state.qwen.editSourceMap.get(jobId)) || (job.job_type === "image_edit" ? state.qwen.lastEditSourceUrl : null);
  const batchImgs =
    (Array.isArray(job.images) && job.images.length ? job.images : null) ||
    (Array.isArray(job.image_urls) && job.image_urls.length ? job.image_urls : null) ||
    [];
  state.qwen.batchImages = batchImgs;
  if (!beforeUrl) state.qwen.compareMode = false;

  empty.classList.add("hidden");
  applyQwenDisplayMode(beforeUrl, url);
  renderQwenBatchGrid(batchImgs, url);

  specs.innerHTML = `
    <span>${escapeHtml(job.model || "qwen-image-2.1-turbo")}</span>
    <span>${job.width || 1024}×${job.height || 1024}</span>
    <span>${job.total_steps || job.steps || 8}步</span>
    ${batchImgs.length > 1 ? `<span>批量 ${batchImgs.length} 张</span>` : ""}
    ${job.elapsed_sec ? `<span>耗时 ${Number(job.elapsed_sec).toFixed(1)}s</span>` : ""}
    ${job.seed !== null && job.seed !== undefined ? `<span>Seed ${job.seed}</span>` : ""}
  `;
  dl.href = url;
  dl.download = job.filename || "qwen_image.png";
  reuse.disabled = false;
  toEdit.disabled = false;
}

function selectQwenImage(job) {
  applyQwenPreview(job);
  renderQwenGallery();
}

function renderQwenGallery() {
  const images = state.jobs.filter(
    (j) => (j.job_type === "image" || j.job_type === "image_edit") && j.status === "completed" && getImageUrl(j)
  );
  $("qwenGalleryCount").textContent = `${images.length} 张图片`;
  const strip = $("qwenGalleryStrip");

  if (!images.length) {
    strip.innerHTML = `<div class="field-hint" style="padding:10px 4px;">暂无本地图片记录，生成后将自动保存至此处</div>`;
    applyQwenPreview(null);
    return;
  }

  const curIdExisting = state.qwen.currentImage?.id || state.qwen.currentImage?.job_id;
  const curMatch = curIdExisting ? images.find((im) => (im.id || im.job_id) === curIdExisting) : null;
  if (!curMatch) {
    applyQwenPreview(images[0]);
  }

  strip.innerHTML = "";
  for (const item of images) {
    const id = item.id || item.job_id;
    const curId = state.qwen.currentImage?.id || state.qwen.currentImage?.job_id;
    const url = getImageUrl(item);
    const card = document.createElement("div");
    card.className = `reel-card ${curId === id ? "active" : ""}`;
    card.innerHTML = `
      <button type="button" class="reel-del" title="删除">×</button>
      <img class="reel-thumb" src="${escapeHtml(url)}" alt="" loading="lazy" />
      <div class="reel-prompt">${escapeHtml(item.prompt || item.filename || id)}</div>
      <div class="reel-meta mono">
        <span class="reel-tag">${item.job_type === "image_edit" ? "EDIT" : "T2I"}</span>
        <span>${item.width || 1024}×${item.height || 1024}</span>
      </div>`;
    card.addEventListener("click", () => selectQwenImage(item));
    card.querySelector(".reel-del").addEventListener("click", async (e) => {
      e.stopPropagation();
      const ok = await window.confirmActionModal({
        title: "删除本地图片记录",
        message: "确认删除这张本地图片记录？",
        confirmText: "确认删除",
        danger: true,
      });
      if (!ok) return;
      try {
        await apiFetch(`/admin/api/jobs/${id}`, { method: "DELETE" });
        if (curId === id) state.qwen.currentImage = null;
        await loadJobs();
      } catch (err) {
        toast(`删除失败：${err.message}`, "err");
      }
    });
    strip.appendChild(card);
  }
}

function setQwenError(msg) {
  const el = $("qwenErrorBanner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.classList.remove("hidden");
    el.textContent = msg;
  }
}

// ==========================================================================
// RENDER: LOGS & SETTINGS
// ==========================================================================
function renderLogsTable() {
  const tbody = $("logsTableBody");
  if (!state.logs.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="table-empty">暂无匹配的 API 审计日志</td></tr>`;
    return;
  }
  tbody.innerHTML = state.logs.map((log) => {
    const ok = log.status_code >= 200 && log.status_code < 400;
    return `
      <tr>
        <td class="mono" style="white-space:nowrap;">${escapeHtml(fmtTime(log.created_at))}</td>
        <td>${escapeHtml(log.api_key_name || (log.api_key_id ? log.api_key_id : "Playground / 免鉴权"))}</td>
        <td class="mono">
          <div><strong>${escapeHtml(log.method || "POST")} ${escapeHtml(log.endpoint || "")}</strong></div>
          <div class="field-hint">${escapeHtml(log.model || "-")}</div>
        </td>
        <td class="mono">${escapeHtml(log.node_name || log.node_id || "-")}</td>
        <td><span class="status-pill ${ok ? "pill-online" : "pill-error"}">${log.status_code}</span></td>
        <td class="mono">${Math.round(log.latency_ms || 0)} ms</td>
        <td style="max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(log.error_detail || "")}">
          ${log.error_detail ? `<span class="text-danger">${escapeHtml(log.error_detail)}</span>` : `<span class="field-hint">OK</span>`}
        </td>
      </tr>`;
  }).join("");
}

function renderSettings() {
  const s = state.settings;
  if (!s) return;
  const idleSel = $("settingAutoIdle");
  const idleVal = String(s.default_auto_idle_minutes ?? 30);
  if ([...idleSel.options].some((o) => o.value === idleVal)) {
    idleSel.value = idleVal;
  }
  const reqChk = $("settingRequireKey");
  reqChk.checked = Boolean(s.require_api_key);
  $("settingRequireKeyLabel").textContent = reqChk.checked ? "已开启" : "已关闭（允许匿名 /v1）";
  $("settingHealthInterval").value = String(s.health_check_interval_sec ?? 15);
  if ($("settingVramWatermark")) {
    $("settingVramWatermark").value = String(Math.round(Number(s.vram_high_watermark_pct ?? 92)));
  }
  if ($("settingHfEndpoint")) {
    $("settingHfEndpoint").value = s.hf_endpoint || "";
  }
  if ($("settingProxyUrl")) $("settingProxyUrl").value = s.proxy_url || "";
  if ($("settingPublicBaseUrl")) $("settingPublicBaseUrl").value = s.default_public_base_url || "";
  const proxyVal = s.proxy_url || s.detected_system_proxy || state.dashboard?.proxy_detected;
  $("settingProxyStatus").textContent = proxyVal ? `生效代理: ${proxyVal}` : "直连（未配置上游代理）";
}

// ==========================================================================
// EVENT WIRING
// ==========================================================================
function wireEvents() {
  // Navigation
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jump));
  });

  // Mobile sidebar
  $("btnMobileMenu").addEventListener("click", () => {
    $("sidebar").classList.toggle("open");
    $("sidebarScrim").classList.toggle("open");
  });
  $("sidebarScrim").addEventListener("click", () => {
    $("sidebar").classList.remove("open");
    $("sidebarScrim").classList.remove("open");
  });

  // Base URL copy
  $("sidebarBaseUrl").textContent = getBaseUrl();
  $("gwPortTag").textContent = `:${window.location.port || (window.location.protocol === "https:" ? "443" : "80")}`;
  $("btnCopyBaseUrl").addEventListener("click", () => copyText(getBaseUrl(), "已复制 OpenAI Base URL"));

  // Theme toggle & Command Palette topbar button
  $("btnThemeToggle")?.addEventListener("click", toggleTheme);
  $("btnOpenCmdPalette")?.addEventListener("click", () => commandPalette?.open());

  // Top & Dashboard actions
  $("btnTopDeploy").addEventListener("click", () => openDeployWizard());
  $("btnNodesDeploy").addEventListener("click", () => openDeployWizard());
  $("btnDashManualNode").addEventListener("click", () => openManualModal());
  $("btnOpenManualModal").addEventListener("click", () => openManualModal());
  $("btnDashRefresh").addEventListener("click", () =>
    Promise.all([loadDashboard(), loadAnalytics(), loadNodes(), loadAccounts()])
  );
  $("btnRefreshNodes").addEventListener("click", loadNodes);
  $("btnGoOrphans").addEventListener("click", () => switchView("accounts"));

  // Dashboard Analytics 24h / 7d Range Toggle
  $("analyticsRangePills")?.querySelectorAll("[data-range]").forEach((pill) => {
    pill.addEventListener("click", () => {
      $("analyticsRangePills").querySelectorAll("[data-range]").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      loadAnalytics(pill.dataset.range || "24h");
    });
  });

  // Nodes "Test All" & Multi-Select Batch Stop
  $("btnTestAllNodes")?.addEventListener("click", async () => {
    const btn = $("btnTestAllNodes");
    btn.disabled = true;
    btn.textContent = "测活中…";
    try {
      const res = await apiFetch("/admin/api/nodes/test-all", { method: "POST" });
      const results = extractList(res, "results", "items");
      const onlineCnt = res?.online ?? res?.online_count ?? results.filter((r) => r.online || r.ok).length;
      const totalCnt = res?.checked ?? res?.tested_count ?? res?.total ?? results.length;
      toast(`批量测活完成：${onlineCnt} / ${totalCnt} 个节点在线健康`, onlineCnt > 0 ? "ok" : "warn");
      await Promise.all([loadNodes(), loadDashboard()]);
    } catch (err) {
      toast(`批量测活失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "一键全部测活";
    }
  });

  $("btnNodesSelectAll")?.addEventListener("click", () => {
    (state.nodes || []).forEach((n) => state.selectedNodeIds.add(n.id));
    renderNodes();
  });

  $("btnNodesClearSel")?.addEventListener("click", () => {
    state.selectedNodeIds.clear();
    renderNodes();
  });

  $("btnNodesBatchStop")?.addEventListener("click", async () => {
    const ids = [...state.selectedNodeIds];
    if (!ids.length) return;
    const ok = await window.confirmActionModal({
      title: "批量停机释放算力节点",
      message: `确认批量停机释放已勾选的 ${ids.length} 个算力节点以停止计费？`,
      confirmText: "确认批量停机",
      danger: true,
    });
    if (!ok) return;
    const btn = $("btnNodesBatchStop");
    btn.disabled = true;
    try {
      const res = await apiFetch("/admin/api/nodes/batch-stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node_ids: ids }),
      });
      const stoppedCnt = res?.stopped_count ?? res?.stopped?.length ?? ids.length;
      state.selectedNodeIds.clear();
      toast(`已批量停机释放 ${stoppedCnt} 个节点`, "ok");
      await Promise.all([loadNodes(), loadDashboard()]);
    } catch (err) {
      toast(`批量停机失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  document.querySelectorAll("[data-quick-deploy]").forEach((b) => {
    b.addEventListener("click", () => openDeployWizard(b.dataset.quickDeploy));
  });

  // Emergency Stop All
  const openStopAll = () => {
    const activeColab = state.nodes.filter((n) => n.source === "colab" && n.status !== "stopped").length;
    const orphanCount = getAllOrphans().length;
    $("stopAllSummary").textContent = `当前托管活跃 Colab 节点：${activeColab} 个，云端游离会话：${orphanCount} 个。本地 outputs/ 媒体文件不受影响。`;
    openModal("stopAllModal");
  };
  $("btnTopStopAll").addEventListener("click", openStopAll);
  $("btnDashStopAll").addEventListener("click", openStopAll);

  $("btnConfirmStopAll").addEventListener("click", async () => {
    const btn = $("btnConfirmStopAll");
    btn.disabled = true;
    btn.textContent = "正在释放全部实例…";
    try {
      await apiFetch("/admin/api/nodes/stop-all", { method: "POST" });
      toast("已下发全部 Colab 实例停机释放指令", "ok");
      closeAllModals();
      await Promise.all([loadDashboard(), loadNodes(), loadAccounts()]);
    } catch (err) {
      toast(`紧急全停失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "确认全部停机释放";
    }
  });

  // Modal close handlers
  document.querySelectorAll("[data-close-modal]").forEach((b) => b.addEventListener("click", closeAllModals));
  document.querySelectorAll(".modal-backdrop").forEach((bg) => {
    bg.addEventListener("click", (e) => { if (e.target === bg) closeAllModals(); });
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (commandPalette?.isOpen()) {
        commandPalette.close();
        return;
      }
      if (logInspector?.isOpen()) {
        logInspector.closeInspector();
        return;
      }
      closeAllModals();
      closeLogDrawer();
    }
  });

  // Node filters
  $("nodeFilterPills").querySelectorAll(".filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      $("nodeFilterPills").querySelectorAll(".filter-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.nodeFilter = pill.dataset.filter;
      renderNodes();
    });
  });

  // Deploy Wizard option toggles
  $("deployAccountSelect")?.addEventListener("change", () => updateDeployAccountHint());
  $("deployDriveCache").addEventListener("change", (e) => {
    $("deployDriveCacheLabel").textContent = e.target.checked ? "已开启" : "关闭";
  });
  $("deployHighMem").addEventListener("change", (e) => {
    if (!e.target.disabled) {
      $("deployHighMemLabel").textContent = e.target.checked ? "已开启" : "关闭";
    }
  });
  $("deployGpuFallback")?.addEventListener("change", (e) => {
    if (!e.target.disabled) {
      state.wizardFallbackTouched = true;
      $("deployGpuFallbackLabel").textContent = e.target.checked ? "已开启" : "关闭";
    }
  });
  $("deployTunnelMode").addEventListener("change", (e) => {
    $("deployNamedTunnelFields").classList.toggle("hidden", e.target.value !== "cloudflared_named");
  });

  // Deploy Wizard Submit
  $("btnConfirmDeploy").addEventListener("click", async () => {
    const btn = $("btnConfirmDeploy");
    btn.disabled = true;
    btn.textContent = "正在提交部署…";
    try {
      const gpuId = String(state.wizardGpuTier || "G4").toUpperCase();
      const useDriveCache = $("deployDriveCache").checked;
      const highMem = !HIGH_MEM_UNSUPPORTED_GPUS.has(gpuId) && !$("deployHighMem").disabled && $("deployHighMem").checked;
      const useFallback = Boolean($("deployGpuFallback") && !$("deployGpuFallback").disabled && $("deployGpuFallback").checked);
      const fallbackGpus = useFallback ? computeFallbackGpus(state.wizardRecipeId, gpuId) : [];
      const queueWaitMinutes = Math.max(0, parseInt($("deployQueueWait")?.value || "0", 10) || 0);
      const hfToken = $("deployHfToken").value.trim();
      const tunnelMode = $("deployTunnelMode").value || "cloudflared_quick";
      const cfToken = $("deployCfToken").value.trim();
      const customDomain = $("deployCustomDomain").value.trim().replace(/\/+$/, "");

      if (tunnelMode === "cloudflared_named" && !cfToken) {
        toast("Named Cloudflare Tunnel 模式请填写 Cloudflare Tunnel Token", "warn");
        return;
      }

      const extra_config = { use_drive_cache: useDriveCache };
      if (fallbackGpus.length) extra_config.fallback_gpus = fallbackGpus;
      if (queueWaitMinutes > 0) extra_config.queue_wait_minutes = queueWaitMinutes;
      if (hfToken) extra_config.hf_token = hfToken;
      if (tunnelMode === "cloudflared_named") {
        extra_config.cloudflared_token = cfToken;
        if (customDomain) extra_config.custom_domain = customDomain;
      }

      const payload = {
        name: $("deployNodeName").value.trim() || undefined,
        account_id: $("deployAccountSelect").value || undefined,
        recipe_id: state.wizardRecipeId,
        gpu_tier: gpuId,
        high_mem: highMem,
        auto_idle_minutes: parseInt($("deployAutoIdle").value, 10) || 0,
        drive_cache_enabled: useDriveCache,
        tunnel_mode: tunnelMode,
        auto_deploy: true,
        extra_config,
      };
      const res = await apiFetch("/admin/api/nodes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const node = res?.node || res;
      closeAllModals();
      toast(`节点 ${node?.name || ""} 已开始后台部署`, "ok");
      switchView("nodes");
      await loadNodes();
      if (node?.id) openLogDrawer(node.id);
    } catch (err) {
      toast(`创建部署失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "一键启动并部署";
    }
  });

  // Edit Node Modal
  $("editNodeWakeOnDemand").addEventListener("change", (e) => {
    $("editNodeWakeLabel").textContent = e.target.checked ? "开启" : "关闭";
  });
  $("btnConfirmEditNode").addEventListener("click", async () => {
    const id = $("editNodeId").value;
    if (!id) return;
    const btn = $("btnConfirmEditNode");
    btn.disabled = true;
    try {
      const urlVal = $("editNodeUrl").value.trim();
      const tagsRaw = $("editNodeTags").value.trim();
      const tags = tagsRaw ? tagsRaw.split(",").map((t) => t.trim()).filter(Boolean) : [];
      const payload = {
        name: $("editNodeName").value.trim() || undefined,
        group_id: $("editNodeGroupId").value.trim() || "default",
        priority: parseInt($("editNodePriority").value || "10", 10),
        weight: Math.max(1, parseInt($("editNodeWeight").value || "100", 10)),
        max_concurrency: Math.max(1, parseInt($("editNodeConcurrency").value || "1", 10)),
        auto_idle_minutes: Math.max(0, parseInt($("editNodeAutoIdle").value || "0", 10)),
        wake_on_demand: $("editNodeWakeOnDemand").checked,
        tags,
      };
      const curNode = state.nodes.find((x) => x.id === id);
      if (curNode?.source === "colab") {
        const gpuSel = $("editNodeGpuTier");
        const accSel = $("editNodeAccountId");
        const fbInput = $("editNodeFallbackGpus");
        if (gpuSel && !gpuSel.disabled && gpuSel.value) {
          payload.gpu_tier = gpuSel.value;
        }
        if (accSel && !accSel.disabled) {
          payload.account_id = accSel.value || null;
        }
        if (fbInput) {
          const fbRaw = fbInput.value.trim();
          payload.fallback_gpus = fbRaw
            ? fbRaw.split(/[,\s→>]+/).map((g) => g.trim().toUpperCase()).filter(Boolean)
            : [];
        }
        const qwSel = $("editNodeQueueWait");
        if (qwSel) {
          payload.queue_wait_minutes = Math.max(0, parseInt(qwSel.value || "0", 10) || 0);
        }
      }
      if (urlVal) payload.public_url = urlVal;
      await apiFetch(`/admin/api/nodes/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      closeAllModals();
      toast("节点配置已更新", "ok");
      await Promise.all([loadNodes(), loadDashboard()]);
    } catch (err) {
      toast(`保存节点配置失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  // SSH Info Modal copy actions
  $("btnCopySshCmd").addEventListener("click", () => copyText($("sshCmdBox").textContent, "SSH 端口转发命令已复制"));
  $("btnCopySshConfig").addEventListener("click", () => copyText($("sshConfigBox").textContent, "SSH Config 配置片段已复制"));

  // Manual External Channel Submit
  $("btnConfirmManualNode").addEventListener("click", async () => {
    const name = $("manualName").value.trim();
    const public_url = $("manualUrl").value.trim();
    const recipe_id = $("manualRecipe").value;
    const modelsRaw = $("manualModels").value.trim();
    const gpu_tier = $("manualGpu").value.trim() || "G4";
    if (!name || !public_url) {
      toast("请填写渠道名称与上游服务地址", "warn");
      return;
    }
    const btn = $("btnConfirmManualNode");
    btn.disabled = true;
    try {
      const models = modelsRaw ? modelsRaw.split(",").map((x) => x.trim()).filter(Boolean) : undefined;
      await apiFetch("/admin/api/nodes/manual?probe=true", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, public_url, recipe_id, gpu_tier, models }),
      });
      closeAllModals();
      toast("外部渠道已添加并开始健康检测", "ok");
      await Promise.all([loadNodes(), loadDashboard()]);
    } catch (err) {
      toast(`添加外部渠道失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  // Node Workbench Drawer controls are wired by web/js/vm_drawer.js

  // Accounts actions & 3-tab Vault Onboarding Modal
  $("btnOpenAccountModal").addEventListener("click", () => openAccountModal("", "oauth"));
  $("accountModalTabs").querySelectorAll(".modal-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchAccountModalTab(tab.dataset.accTab));
  });

  $("btnOAuthStart").addEventListener("click", async () => {
    const btn = $("btnOAuthStart");
    btn.disabled = true;
    btn.textContent = "正在生成授权链接…";
    try {
      const targetId = $("oauthTargetAccountId").value.trim() || undefined;
      const res = await apiFetch("/admin/api/accounts/oauth/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "remote", account_id: targetId }),
      });
      state.oauthFlow = res;
      const link = $("oauthAuthLink");
      link.href = res.auth_url;
      link.classList.remove("hidden");
      $("btnOAuthCopyUrl").classList.remove("hidden");
      const preview = $("oauthUrlPreview");
      preview.textContent = res.auth_url;
      preview.classList.remove("hidden");
      toast("Google OAuth 授权链接已生成，请打开并复制授权码", "ok");
    } catch (err) {
      toast(`生成 OAuth 链接失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "重新生成授权链接";
    }
  });

  $("btnOAuthCopyUrl").addEventListener("click", () => {
    if (state.oauthFlow?.auth_url) {
      copyText(state.oauthFlow.auth_url, "Google OAuth 授权链接已复制");
    }
  });

  $("btnOAuthComplete").addEventListener("click", async () => {
    if (!state.oauthFlow?.state) {
      toast("请先点击第 1 步「生成 Google 授权链接」", "warn");
      return;
    }
    const code = $("oauthCodeInput").value.trim();
    if (!code) {
      toast("请粘贴 Google 返回的授权码（或回调地址）", "warn");
      return;
    }
    const btn = $("btnOAuthComplete");
    btn.disabled = true;
    btn.textContent = "正在交换令牌并同步…";
    try {
      const targetId = $("oauthTargetAccountId").value.trim() || undefined;
      await apiFetch("/admin/api/accounts/oauth/complete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          state: state.oauthFlow.state,
          code,
          account_id: targetId,
          name: $("oauthAccNameInput").value.trim() || undefined,
          proxy_url: $("oauthProxyInput").value.trim() || undefined,
        }),
      });
      state.oauthFlow = null;
      closeAllModals();
      toast("Google OAuth 授权成功，凭证已写入独立保险库", "ok");
      await Promise.all([loadAccounts(), loadDashboard()]);
    } catch (err) {
      toast(`OAuth 授权失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "完成授权并同步配额";
    }
  });

  $("accJsonFileInput").addEventListener("change", () => {
    const f = $("accJsonFileInput").files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      $("accJsonContentInput").value = String(reader.result || "");
      if (!$("accJsonNameInput").value.trim()) {
        $("accJsonNameInput").value = f.name.replace(/\.json$/i, "");
      }
    };
    reader.readAsText(f);
  });

  $("btnImportJsonAccount").addEventListener("click", async () => {
    const raw = $("accJsonContentInput").value.trim();
    if (!raw) {
      toast("请选择或粘贴凭证 JSON 内容", "warn");
      return;
    }
    const btn = $("btnImportJsonAccount");
    btn.disabled = true;
    try {
      const targetId = $("oauthTargetAccountId").value.trim() || undefined;
      await apiFetch("/admin/api/accounts/import-json", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: $("accJsonNameInput").value.trim() || undefined,
          account_id: targetId,
          credentials_json: raw,
          proxy_url: $("accJsonProxyInput").value.trim() || undefined,
        }),
      });
      closeAllModals();
      toast("凭证 JSON 已导入到独立保险库", "ok");
      await Promise.all([loadAccounts(), loadDashboard()]);
    } catch (err) {
      toast(`导入凭证 JSON 失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  $("btnCreateAdcAccount").addEventListener("click", async () => {
    const name = $("accAdcNameInput").value.trim();
    const adcPath = $("accAdcPathInput").value.trim();
    if (!name || !adcPath) {
      toast("请填写账号标签与 ADC JSON 文件路径", "warn");
      return;
    }
    const btn = $("btnCreateAdcAccount");
    btn.disabled = true;
    try {
      const res = await apiFetch("/admin/api/accounts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          email: $("accAdcEmailInput").value.trim() || undefined,
          auth_provider: "adc",
          adc_credentials_path: adcPath,
          proxy_url: $("accJsonProxyInput").value.trim() || undefined,
        }),
      });
      const acc = res?.account || res;
      if (acc?.id) {
        await apiFetch(`/admin/api/accounts/${acc.id}/sync`, { method: "POST" }).catch(() => {});
      }
      closeAllModals();
      toast("ADC 账号已添加", "ok");
      await Promise.all([loadAccounts(), loadDashboard()]);
    } catch (err) {
      toast(`保存 ADC 账号失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  $("btnImportKeyringAccount").addEventListener("click", async () => {
    const btn = $("btnImportKeyringAccount");
    btn.disabled = true;
    btn.textContent = "正在导入…";
    try {
      const targetId = $("oauthTargetAccountId").value.trim() || undefined;
      await apiFetch("/admin/api/accounts/import-keyring", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          account_id: targetId,
          name: $("keyringAccNameInput").value.trim() || undefined,
          proxy_url: $("keyringProxyInput").value.trim() || undefined,
        }),
      });
      closeAllModals();
      toast("已从本机 Keyring 只读导入到独立保险库", "ok");
      await Promise.all([loadAccounts(), loadDashboard()]);
    } catch (err) {
      toast(`Keyring 导入失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "一键导入 Keyring 凭证";
    }
  });

  $("btnSyncAllAccounts").addEventListener("click", async () => {
    const btn = $("btnSyncAllAccounts");
    btn.disabled = true;
    btn.textContent = "同步中…";
    try {
      for (const acc of state.accounts) {
        await apiFetch(`/admin/api/accounts/${acc.id}/sync`, { method: "POST" });
      }
      toast("全部账号配额与会话已刷新", "ok");
      await Promise.all([loadAccounts(), loadDashboard()]);
    } catch (err) {
      toast(`同步失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "刷新全部配额与会话";
    }
  });

  // Adopt Orphan Session Submit
  $("btnConfirmAdopt").addEventListener("click", async () => {
    const ctx = state.adoptContext;
    if (!ctx) return;
    const btn = $("btnConfirmAdopt");
    btn.disabled = true;
    try {
      await apiFetch(`/admin/api/accounts/${ctx.accountId}/adopt`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          endpoint: ctx.endpoint,
          name: $("adoptNodeName").value.trim() || undefined,
          recipe_id: $("adoptRecipe").value,
          auto_idle_minutes: parseInt($("adoptAutoIdle").value, 10) || 0,
        }),
      });
      closeAllModals();
      toast("云端会话已成功纳管到节点列表", "ok");
      await Promise.all([loadAccounts(), loadNodes(), loadDashboard()]);
    } catch (err) {
      toast(`接管失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  // API Keys & Docs
  $("btnOpenKeyModal").addEventListener("click", () => {
    $("keyNameInput").value = "";
    $("keyQuotaInput").value = "0";
    $("keyModelsInput").value = "*";
    $("keyRpmInput").value = "0";
    $("keyConcurrencyInput").value = "0";
    $("keyExpiresInput").value = "";
    $("keyAllowIpsInput").value = "";
    openModal("keyModal");
  });

  $("btnConfirmKey").addEventListener("click", async () => {
    const name = $("keyNameInput").value.trim();
    if (!name) { toast("请输入令牌名称", "warn"); return; }
    const quota = parseInt($("keyQuotaInput").value || "0", 10);
    const rpm = Math.max(0, parseInt($("keyRpmInput").value || "0", 10));
    const maxConc = Math.max(0, parseInt($("keyConcurrencyInput").value || "0", 10));
    const expiresAt = datetimeLocalToIso($("keyExpiresInput").value);
    const ipsRaw = $("keyAllowIpsInput").value.trim();
    const allow_ips = ipsRaw ? ipsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [];
    const modelsRaw = $("keyModelsInput").value.trim();
    const allowed_models = !modelsRaw || modelsRaw === "*"
      ? []
      : modelsRaw.split(",").map((s) => s.trim()).filter(Boolean);
    const btn = $("btnConfirmKey");
    btn.disabled = true;
    try {
      const res = await apiFetch("/admin/api/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          quota_limit: quota > 0 ? quota : null,
          allowed_models,
          rpm_limit: rpm,
          max_concurrency: maxConc,
          expires_at: expiresAt,
          allow_ips,
        }),
      });
      const created = res?.api_key || res?.key_record || res;
      if (created?.id) state.revealedKeyIds.add(created.id);
      closeAllModals();
      toast("新 API 令牌已创建", "ok");
      await loadKeys();
    } catch (err) {
      toast(`创建令牌失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  $("btnConfirmEditKey").addEventListener("click", async () => {
    const id = $("editKeyId").value;
    if (!id) return;
    const name = $("editKeyName").value.trim();
    if (!name) { toast("令牌名称不能为空", "warn"); return; }
    const quota = parseInt($("editKeyQuota").value || "0", 10);
    const rpm = Math.max(0, parseInt($("editKeyRpm").value || "0", 10));
    const maxConc = Math.max(0, parseInt($("editKeyConcurrency").value || "0", 10));
    const expiresAt = datetimeLocalToIso($("editKeyExpiresAt").value);
    const ipsRaw = $("editKeyAllowIps").value.trim();
    const allow_ips = ipsRaw ? ipsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [];
    const modelsRaw = $("editKeyModels").value.trim();
    const allowed_models = !modelsRaw || modelsRaw === "*"
      ? []
      : modelsRaw.split(",").map((s) => s.trim()).filter(Boolean);
    const btn = $("btnConfirmEditKey");
    btn.disabled = true;
    try {
      await apiFetch(`/admin/api/keys/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          group_id: $("editKeyGroupId").value.trim() || "default",
          quota_limit: quota > 0 ? quota : null,
          allowed_models,
          rpm_limit: rpm,
          max_concurrency: maxConc,
          expires_at: expiresAt,
          allow_ips,
          notes: $("editKeyNotes").value.trim(),
        }),
      });
      closeAllModals();
      toast("API 令牌治理策略已更新", "ok");
      await loadKeys();
    } catch (err) {
      toast(`更新令牌失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  $("docKeySelect").addEventListener("change", renderDocSnippet);
  $("docModelSelect").addEventListener("change", renderDocSnippet);
  $("docCodeTabs").querySelectorAll(".code-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $("docCodeTabs").querySelectorAll(".code-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      state.docTab = tab.dataset.tab;
      if (state.docTab === "models") loadModelsCatalog();
      renderDocSnippet();
    });
  });
  $("btnCopySnippet").addEventListener("click", () => copyText($("docCodeSurface").textContent, "接入代码已复制"));

  // Playground Studio Switcher & Empty-Node CTA
  $("pgStudioSwitcher").querySelectorAll(".studio-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchPlaygroundStudio(tab.dataset.studio));
  });
  $("btnPgDeployNeeded").addEventListener("click", () => {
    if (state.pgStudio === "chat") {
      switchView("model-hub");
      return;
    }
    openDeployWizard(state.pgStudio === "qwen" ? "qwen-image-2.1" : "minimax-h3");
  });
  $("btnPgManualNeeded").addEventListener("click", () => {
    openManualModal(
      state.pgStudio === "qwen"
        ? "qwen-image-2.1"
        : state.pgStudio === "chat"
        ? "vllm-openai"
        : "minimax-h3"
    );
  });

  // LLM Streaming Chat Controls
  $("chatTempSlider")?.addEventListener("input", (e) => {
    if ($("chatTempVal")) $("chatTempVal").textContent = Number(e.target.value || 0.7).toFixed(1);
  });
  document.querySelectorAll("[data-chat-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const inp = $("chatUserInput");
      if (inp) {
        inp.value = CHAT_PRESETS[chip.dataset.chatPreset] || "";
        inp.focus();
      }
    });
  });
  $("btnChatSend")?.addEventListener("click", sendChatMessage);
  $("btnChatStop")?.addEventListener("click", () => {
    state.chat.abortController?.abort();
  });
  $("btnChatClear")?.addEventListener("click", () => {
    if (state.chat.streaming) state.chat.abortController?.abort();
    state.chat.messages = [];
    state.chat.lastReply = "";
    setChatError("");
    if ($("chatStreamStatus")) {
      $("chatStreamStatus").textContent = "就绪";
      $("chatStreamStatus").className = "status-pill pill-idle mono";
    }
    if ($("chatStreamMeta")) {
      $("chatStreamMeta").textContent = "POST /v1/chat/completions · stream=true";
    }
    renderChatMessages();
  });
  $("btnChatCopyLast")?.addEventListener("click", () => {
    if (state.chat.lastReply) copyText(state.chat.lastReply, "已复制最后一条助手回复");
  });
  $("chatUserInput")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendChatMessage();
    }
  });

  // MiniMax-H3 Controls
  $("h3ModeTabs").querySelectorAll(".seg-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("h3ModeTabs").querySelectorAll(".seg-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.h3.mode = btn.dataset.mode;
      const field = $("h3FramesField");
      const row = $("h3FramesRow");
      const last = $("h3DropLast");
      if (state.h3.mode === "t2v") {
        field.classList.add("hidden");
      } else if (state.h3.mode === "i2v") {
        field.classList.remove("hidden");
        row.classList.add("single");
        last.classList.add("hidden");
      } else {
        field.classList.remove("hidden");
        row.classList.remove("single");
        last.classList.remove("hidden");
      }
    });
  });

  document.querySelectorAll("[data-h3-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("h3Prompt").value = H3_PRESETS[chip.dataset.h3Preset] || "";
    });
  });

  $("h3PrecisionGroup").querySelectorAll(".opt-card").forEach((c) => {
    c.addEventListener("click", () => {
      $("h3PrecisionGroup").querySelectorAll(".opt-card").forEach((x) => x.classList.remove("active"));
      c.classList.add("active");
      state.h3.precision = c.dataset.val;
    });
  });

  $("h3SpeedGroup").querySelectorAll(".opt-card").forEach((c) => {
    c.addEventListener("click", () => {
      $("h3SpeedGroup").querySelectorAll(".opt-card").forEach((x) => x.classList.remove("active"));
      c.classList.add("active");
      state.h3.speed = c.dataset.val;
    });
  });

  $("h3DurationSlider").addEventListener("input", updateH3DurationDisplay);
  $("btnH3RandSeed").addEventListener("click", () => { $("h3Seed").value = "-1"; });
  bindDropzone("h3DropFirst", "h3FileFirst", "h3ClearFirst");
  bindDropzone("h3DropLast", "h3FileLast", "h3ClearLast");

  $("h3Player").addEventListener("play", () => {
    initH3AudioScope();
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
  });
  $("h3Player").addEventListener("pause", stopH3Scope);
  $("h3Player").addEventListener("ended", stopH3Scope);

  $("btnH3Reuse").addEventListener("click", () => {
    const c = state.h3.currentClip;
    if (!c) return;
    $("h3Prompt").value = c.prompt || "";
    if (c.seed !== null && c.seed !== undefined) $("h3Seed").value = String(c.seed);
    toast("已将成片提示词与种子填入左侧控制台", "ok");
  });

  $("btnH3Generate").addEventListener("click", async () => {
    setH3Error("");
    const prompt = $("h3Prompt").value.trim();
    if (!prompt) { setH3Error("请输入画面与音频描述"); return; }

    const [w, h] = $("h3Resolution").value.split("x").map(Number);
    const dur = parseFloat($("h3DurationSlider").value);
    const seed = parseInt($("h3Seed").value || "-1", 10);
    const f1 = $("h3FileFirst").files[0];
    const f2 = $("h3FileLast").files[0];
    if (state.h3.mode !== "t2v" && !f1) {
      setH3Error("图生或首尾帧模式请至少上传一张首帧图片");
      return;
    }

    const selectedVidModel = $("h3VideoModelSelect")?.value || "__minimax_auto__";
    const resolvedVidModel =
      selectedVidModel === "__minimax_auto__"
        ? state.h3.precision === "int8"
          ? "minimax-h3-int8"
          : "minimax-h3"
        : selectedVidModel;

    const fd = new FormData();
    fd.append("task_type", "video");
    fd.append("model", resolvedVidModel);
    fd.append("prompt", prompt);
    fd.append("mode", state.h3.mode);
    fd.append("precision", state.h3.precision);
    fd.append("speed", state.h3.speed);
    fd.append("width", String(w));
    fd.append("height", String(h));
    fd.append("duration", String(dur));
    fd.append("seed", String(Number.isNaN(seed) ? -1 : seed));
    if (f1 && state.h3.mode !== "t2v") fd.append("first_frame", f1);
    if (f2 && state.h3.mode === "fl2v") fd.append("last_frame", f2);

    const btn = $("btnH3Generate");
    const overlay = $("h3RenderOverlay");
    btn.disabled = true;
    btn.textContent = "渲染进行中…";
    overlay.classList.add("active");
    $("h3RenderStage").textContent = "正在路由至在线 MiniMax-H3 节点…";
    $("h3RenderFill").style.width = "6%";

    try {
      const job = await apiFetch("/admin/api/playground/generate", {
        method: "POST",
        headers: state.playgroundToken ? { "X-Playground-Token": state.playgroundToken } : {},
        body: fd,
      });
      const jobId = job.job_id || job.id;
      if (!jobId) throw new Error("后端未返回任务 ID");
      state.h3.activeJobId = jobId;
      await trackH3Job(jobId);
    } catch (err) {
      setH3Error(err.message || String(err));
      overlay.classList.remove("active");
    } finally {
      state.h3.activeJobId = null;
      btn.disabled = false;
      btn.textContent = "开始生成音视频";
    }
  });

  $("btnH3Cancel").addEventListener("click", async () => {
    const id = state.h3.activeJobId;
    if (!id) return;
    const b = $("btnH3Cancel");
    b.disabled = true;
    b.textContent = "正在中断…";
    try {
      await apiFetch(`/admin/api/jobs/${id}/cancel`, { method: "POST" });
      toast("已发送中断信号", "warn");
    } catch (_) {} finally {
      setTimeout(() => { b.disabled = false; b.textContent = "中断当前渲染"; }, 1800);
    }
  });

  // Qwen-Image-2.1 Controls
  $("qwenModeTabs").querySelectorAll(".seg-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("qwenModeTabs").querySelectorAll(".seg-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.qwen.mode = btn.dataset.mode;
      const isEdit = state.qwen.mode === "edit";
      $("qwenImagesField").classList.toggle("hidden", !isEdit);
      $("btnQwenGenerate").textContent = isEdit ? "开始指令改图" : "开始生成图像";
    });
  });

  document.querySelectorAll("[data-qwen-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("qwenPrompt").value = QWEN_PRESETS[chip.dataset.qwenPreset] || "";
    });
  });

  $("qwenVariantGroup").querySelectorAll(".opt-card").forEach((c) => {
    c.addEventListener("click", () => {
      $("qwenVariantGroup").querySelectorAll(".opt-card").forEach((x) => x.classList.remove("active"));
      c.classList.add("active");
      state.qwen.model = c.dataset.val;
      if (c.dataset.steps) $("qwenSteps").value = c.dataset.steps;
    });
  });

  $("qwenSizeGroup").querySelectorAll(".opt-card").forEach((c) => {
    c.addEventListener("click", () => {
      $("qwenSizeGroup").querySelectorAll(".opt-card").forEach((x) => x.classList.remove("active"));
      c.classList.add("active");
      state.qwen.size = c.dataset.val;
    });
  });

  // Batch n=1..4 selector
  $("qwenBatchGroup")?.querySelectorAll(".batch-n-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("qwenBatchGroup").querySelectorAll(".batch-n-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.qwen.n = Math.max(1, Math.min(4, parseInt(btn.dataset.n || "1", 10) || 1));
    });
  });

  // Before / After split comparison slider & toggle
  $("qwenCompareSlider")?.addEventListener("input", (e) => {
    updateQwenCompareSplit(e.target.value);
  });
  $("btnQwenCompareToggle")?.addEventListener("click", () => {
    state.qwen.compareMode = !state.qwen.compareMode;
    const cur = state.qwen.currentImage;
    const curId = cur?.id || cur?.job_id;
    const beforeUrl = (curId && state.qwen.editSourceMap.get(curId)) || state.qwen.lastEditSourceUrl;
    const afterUrl = cur ? getImageUrl(cur) : "";
    applyQwenDisplayMode(beforeUrl, afterUrl);
  });

  $("btnQwenRandSeed").addEventListener("click", () => { $("qwenSeed").value = "-1"; });
  bindDropzone("qwenDropMain", "qwenFileMain", "qwenClearMain");
  bindDropzone("qwenDropRef", "qwenFileRef", "qwenClearRef");
  $("qwenFileMain")?.addEventListener("change", () => {
    const f = $("qwenFileMain").files?.[0];
    if (f) {
      state.qwen.lastEditSourceUrl = URL.createObjectURL(f);
    }
  });

  $("btnQwenReuse").addEventListener("click", () => {
    const cur = state.qwen.currentImage;
    if (!cur) return;
    $("qwenPrompt").value = cur.prompt || "";
    if (cur.seed !== null && cur.seed !== undefined) $("qwenSeed").value = String(cur.seed);
    toast("已复用图像提示词与种子", "ok");
  });

  $("btnQwenToEdit").addEventListener("click", async () => {
    const cur = state.qwen.currentImage;
    const url = cur ? getImageUrl(cur) : "";
    if (!url) return;
    try {
      const resp = await fetch(url);
      const blob = await resp.blob();
      const file = new File([blob], cur.filename || "source.png", { type: blob.type || "image/png" });
      const dt = new DataTransfer();
      dt.items.add(file);
      const inp = $("qwenFileMain");
      inp.files = dt.files;
      inp.dispatchEvent(new Event("change"));
      $("qwenModeTabs").querySelector('[data-mode="edit"]').click();
      toast("已将当前图片装入改图底图", "ok");
    } catch (err) {
      toast(`装入底图失败：${err.message}`, "err");
    }
  });

  $("btnQwenGenerate").addEventListener("click", async () => {
    setQwenError("");
    const prompt = $("qwenPrompt").value.trim();
    if (!prompt) { setQwenError("请输入画面描述或改图指令"); return; }

    const isEdit = state.qwen.mode === "edit";
    const mainFile = $("qwenFileMain").files[0];
    const refFile = $("qwenFileRef").files[0];
    if (isEdit && !mainFile) {
      setQwenError("指令改图模式请先上传一张原图");
      return;
    }

    const [w, h] = state.qwen.size.split("x").map(Number);
    const steps = parseInt($("qwenSteps").value || "8", 10);
    const seed = parseInt($("qwenSeed").value || "-1", 10);
    const batchN = Math.max(1, Math.min(4, Number(state.qwen.n) || 1));
    let editSourceSnapshot = null;
    if (isEdit && mainFile) {
      editSourceSnapshot = state.qwen.lastEditSourceUrl || URL.createObjectURL(mainFile);
      state.qwen.lastEditSourceUrl = editSourceSnapshot;
    }

    const fd = new FormData();
    fd.append("task_type", isEdit ? "image_edit" : "image");
    fd.append("model", isEdit ? "qwen-image-edit-2.1" : state.qwen.model);
    fd.append("prompt", prompt);
    fd.append("size", state.qwen.size);
    fd.append("width", String(w));
    fd.append("height", String(h));
    fd.append("steps", String(steps));
    fd.append("n", String(batchN));
    fd.append("seed", String(Number.isNaN(seed) ? -1 : seed));
    if (isEdit && mainFile) fd.append("image", mainFile);
    if (isEdit && refFile) fd.append("image2", refFile);

    const btn = $("btnQwenGenerate");
    const overlay = $("qwenRenderOverlay");
    btn.disabled = true;
    overlay.classList.add("active");
    $("qwenRenderStage").textContent = isEdit
      ? "正在执行 Qwen-Image-2.1 指令改图…"
      : `正在生成 Qwen-Image-2.1 高清图像（${batchN} 张）…`;

    try {
      const res = await apiFetch("/admin/api/playground/generate", {
        method: "POST",
        headers: state.playgroundToken ? { "X-Playground-Token": state.playgroundToken } : {},
        body: fd,
      });
      const job = res?.job || res;
      if (isEdit && editSourceSnapshot && job) {
        const jid = job.id || job.job_id;
        if (jid) state.qwen.editSourceMap.set(jid, editSourceSnapshot);
        state.qwen.compareMode = true;
      } else {
        state.qwen.compareMode = false;
      }
      toast(isEdit ? "指令改图完成（已自动开启分屏对比）" : `图像生成完成（${res?.images?.length || batchN} 张）`, "ok");
      await loadJobs();
      if (job && (job.output_url || job.image_urls?.length || job.images?.length || job.filename)) {
        selectQwenImage(job);
      }
    } catch (err) {
      setQwenError(err.message || String(err));
    } finally {
      overlay.classList.remove("active");
      btn.disabled = false;
    }
  });

  // Raw API / MCP Tester
  $("rawPresetBar")?.querySelectorAll("[data-raw-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const preset = RAW_TESTER_PRESETS[chip.dataset.rawPreset];
      if (!preset) return;
      if ($("rawMethodSelect")) $("rawMethodSelect").value = preset.method;
      if ($("rawPathInput")) $("rawPathInput").value = preset.path;
      if ($("rawBodyInput")) $("rawBodyInput").value = preset.body;
    });
  });

  $("btnRawFormat")?.addEventListener("click", () => {
    const inp = $("rawBodyInput");
    if (!inp || !inp.value.trim()) return;
    try {
      inp.value = JSON.stringify(JSON.parse(inp.value), null, 2);
      toast("JSON 已格式化", "ok");
    } catch (err) {
      toast(`JSON 格式错误：${err.message}`, "err");
    }
  });

  $("btnRawSend")?.addEventListener("click", async () => {
    const method = ($("rawMethodSelect")?.value || "POST").toUpperCase();
    const rawPath = ($("rawPathInput")?.value || "/v1/models").trim();
    const path = rawPath.startsWith("/") || /^https?:\/\//i.test(rawPath) ? rawPath : `/${rawPath}`;
    const bodyText = ($("rawBodyInput")?.value || "").trim();
    const authChoice = $("rawApiKeySelect")?.value || "__playground__";

    const headers = {};
    if (authChoice === "__playground__") {
      Object.assign(headers, getPlaygroundHeaders());
    } else if (path.startsWith("/v1beta/")) {
      headers["x-goog-api-key"] = authChoice;
    } else {
      headers["Authorization"] = `Bearer ${authChoice}`;
    }

    const fetchOpts = { method, headers };
    if (method !== "GET" && bodyText) {
      try {
        JSON.parse(bodyText);
      } catch (err) {
        toast(`请求体不是合法 JSON：${err.message}`, "err");
        return;
      }
      headers["Content-Type"] = "application/json";
      fetchOpts.body = bodyText;
    }

    const btn = $("btnRawSend");
    const stPill = $("rawRespStatus");
    const latEl = $("rawRespLatency");
    const outEl = $("rawRespBody");
    btn.disabled = true;
    btn.textContent = "发送中…";
    if (stPill) {
      stPill.textContent = "请求中…";
      stPill.className = "status-pill pill-busy mono";
    }
    const t0 = performance.now();
    try {
      const resp = await fetch(path, fetchOpts);
      const elapsed = Math.round(performance.now() - t0);
      const rawText = await resp.text();
      let formatted = rawText;
      try {
        formatted = JSON.stringify(JSON.parse(rawText), null, 2);
      } catch (_) {}
      if (stPill) {
        stPill.textContent = `HTTP ${resp.status}`;
        stPill.className = `status-pill ${resp.ok ? "pill-online" : "pill-error"} mono`;
      }
      if (latEl) latEl.textContent = `${elapsed} ms`;
      if (outEl) outEl.textContent = formatted || "(空响应)";
    } catch (err) {
      const elapsed = Math.round(performance.now() - t0);
      if (stPill) {
        stPill.textContent = "网络错误";
        stPill.className = "status-pill pill-error mono";
      }
      if (latEl) latEl.textContent = `${elapsed} ms`;
      if (outEl) outEl.textContent = err.message || String(err);
    } finally {
      btn.disabled = false;
      btn.textContent = "发送实时请求 (Send Request)";
    }
  });

  $("btnRawCopyResp")?.addEventListener("click", () => {
    copyText($("rawRespBody")?.textContent || "", "响应内容已复制");
  });

  $("btnRawCopyCurl")?.addEventListener("click", () => {
    const method = ($("rawMethodSelect")?.value || "POST").toUpperCase();
    const rawPath = ($("rawPathInput")?.value || "/v1/models").trim();
    const path = rawPath.startsWith("/") ? `${getOriginUrl()}${rawPath}` : rawPath;
    const authChoice = $("rawApiKeySelect")?.value || "__playground__";
    const keyVal = authChoice === "__playground__" ? "<YOUR_API_KEY>" : authChoice;
    const bodyText = ($("rawBodyInput")?.value || "").trim();
    const parts = [`curl -X ${method} "${path}"`];
    if (rawPath.startsWith("/v1beta/")) parts.push(`  -H "x-goog-api-key: ${keyVal}"`);
    else parts.push(`  -H "Authorization: Bearer ${keyVal}"`);
    if (method !== "GET" && bodyText) {
      parts.push(`  -H "Content-Type: application/json"`);
      parts.push(`  -d '${bodyText.replace(/'/g, "'\\''")}'`);
    }
    copyText(parts.join(" \\\n"), "cURL 请求命令已复制");
  });

  // Logs filters are wired by web/js/log_inspector.js; keep global Settings handler here

  $("settingRequireKey").addEventListener("change", (e) => {
    $("settingRequireKeyLabel").textContent = e.target.checked ? "已开启" : "已关闭（允许匿名 /v1）";
  });

  $("btnSaveSettings").addEventListener("click", async () => {
    const btn = $("btnSaveSettings");
    btn.disabled = true;
    try {
      const proxyInput = ($("settingProxyUrl")?.value || "").trim();
      const publicBaseInput = ($("settingPublicBaseUrl")?.value || "").trim().replace(/\/+$/, "");
      const hfEndpointInput = ($("settingHfEndpoint")?.value || "").trim().replace(/\/+$/, "");
      const watermarkVal = parseFloat($("settingVramWatermark")?.value || "92");
      const payload = {
        default_auto_idle_minutes: parseInt($("settingAutoIdle").value, 10) || 0,
        require_api_key: $("settingRequireKey").checked,
        health_check_interval_sec: Math.max(5, parseInt($("settingHealthInterval").value || "15", 10)),
        vram_high_watermark_pct: Number.isFinite(watermarkVal) ? Math.min(99, Math.max(50, watermarkVal)) : 92,
        hf_endpoint: hfEndpointInput,
        proxy_url: proxyInput || null,
        default_public_base_url: publicBaseInput || getOriginUrl(),
      };
      const res = await apiFetch("/admin/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.settings = res?.settings || res;
      renderSettings();
      routingViews?.renderRoutingStrategyCards();
      await loadDashboard();
      toast("网关全局设置已保存", "ok");
    } catch (err) {
      toast(`保存设置失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });
}

// ==========================================================================
// BOOTSTRAP
// ==========================================================================
async function stopNodeById(nodeId) {
  const n = state.nodes.find((x) => x.id === nodeId);
  const ok = await window.confirmActionModal({
    title: "停机释放 Colab GPU",
    message: `确认立即停机并释放节点「${n?.name || nodeId}」以停止计费？`,
    confirmText: "确认停机释放",
    danger: true,
  });
  if (!ok) return;
  try {
    await apiFetch(`/admin/api/nodes/${encodeURIComponent(nodeId)}/stop`, { method: "POST" });
    toast("节点已停机释放", "ok");
    await Promise.all([loadNodes(), loadDashboard()]);
  } catch (err) {
    toast(`停机失败：${err.message}`, "err");
  }
}

async function loadInitialConsoleData() {
  await Promise.all([
    loadRecipesAndGpus(),
    recipeStudio.loadAllRecipes(true),
    loadDashboard(),
    loadAnalytics(),
    loadAccounts(),
    loadNodes(),
    loadKeys(),
    loadJobs(true),
    loadSettings(),
    logInspector.loadLogs(false, true),
  ]);
  loadModelsCatalog();
  renderRawKeyOptions();
}

async function boot() {
  // Ensure confirmActionModal is registered globally & saved theme applied immediately
  window.confirmActionModal = confirmActionModal;
  applyTheme(getTheme(), false);

  workbenchDrawer = createWorkbenchDrawer({
    apiFetch,
    toast,
    copyText,
    escapeHtml,
    fmtTime,
    fmtNum,
    statusLabels: STATUS_LABELS,
    getNodeById: (id) => state.nodes.find((n) => n.id === id),
    getSmokeResult: (id) => state.nodeSmokeResults.get(id) || null,
    setSmokeResult: (id, res) => {
      if (!id) return;
      if (res) state.nodeSmokeResults.set(id, res);
      else state.nodeSmokeResults.delete(id);
      renderNodes(true);
    },
    onNodeChanged: async () => {
      await Promise.all([loadNodes(), loadDashboard()]);
    },
  });

  routingViews = createRoutingViewsController({
    apiFetch,
    extractList,
    toast,
    escapeHtml,
    fmtTime,
    openModal,
    closeAllModals,
    getState: () => state,
    onSettingsUpdated: (nextSettings) => {
      if (nextSettings) {
        state.settings = nextSettings;
        renderSettings();
      }
    },
    onModelsCatalogStale: () => {
      loadModelsCatalog();
    },
  });

  recipeStudio = createRecipeStudioController({
    apiFetch,
    extractList,
    toast,
    escapeHtml,
    openModal,
    closeAllModals,
    openDeployWizard,
    onRecipesChanged: (allRecipes) => {
      if (Array.isArray(allRecipes) && allRecipes.length) {
        state.recipes = allRecipes;
        syncDynamicRecipeSelects();
      }
    },
    onConfigImported: async () => {
      await Promise.all([
        loadSettings(),
        loadNodes(),
        loadDashboard(),
        loadModelsCatalog(),
        routingViews?.loadRoutingView(),
        routingViews?.loadWebhooksView(),
      ]);
    },
    onAuthUnlocked: async () => {
      await loadInitialConsoleData();
    },
  });

  logInspector = createLogInspectorController({
    apiFetch,
    extractList,
    toast,
    copyText,
    escapeHtml,
    fmtTime,
    getState: () => state,
    getOriginUrl,
    onLogsUpdated: (items) => {
      state.logs = items;
    },
  });

  modelHub = createModelHubController({
    apiFetch,
    toast,
    escapeHtml,
    fmtNum,
    openModal,
    closeAllModals,
    getState: () => state,
    highMemUnsupportedGpus: HIGH_MEM_UNSUPPORTED_GPUS,
    ensureAccountsLoaded: async () => {
      if (!state.accounts.length) {
        await loadAccounts();
      }
    },
    onNodeDeployed: async (node) => {
      await Promise.all([loadNodes(), loadDashboard(), loadModelsCatalog()]);
      if (node && node.id) {
        openLogDrawer(node.id, "logs");
      }
    },
  });

  commandPalette = createCommandPalette({
    switchView,
    openDeployWizard,
    openManualModal,
    openAccountModal,
    openRecipeModal: (rec) => recipeStudio?.openRecipeEditorModal(rec),
    openComfyImporter: () => recipeStudio?.openComfyImporterModal(),
    openWorkbench: (id, tab) => openLogDrawer(id, tab),
    stopNode: (id) => stopNodeById(id),
    openStopAll: () => $("btnTopStopAll")?.click(),
    toggleTheme,
    getTheme: () => state.theme,
    exportSanitizedConfig: () => recipeStudio?.exportConfigBackup(false),
    getState: () => state,
  });

  wireEvents();
  updateH3DurationDisplay();
  renderDocSnippet();
  renderAnalyticsCharts();
  syncDynamicRecipeSelects();

  const auth = await recipeStudio.loadAdminAuthStatus();
  if (auth.authenticated || (!auth.enabled && !auth.local_only)) {
    await loadInitialConsoleData();
  }

  // Periodic background telemetry refresh (8s) — skips when modal/drawer/input active to eliminate flicker
  setInterval(() => {
    if (document.hidden || isUiOverlayActive()) return;
    loadDashboard();
    if (state.activeView === "dashboard") loadAnalytics();
    if (state.activeView === "nodes") loadNodes();
    if (state.activeView === "tasks") routingViews?.loadTasksView();
    if (state.activeView === "logs") logInspector?.loadLogs(false, true);
  }, 8000);
}

boot();
