/* ==========================================================================
   Colab2API · Command Palette (Ctrl/Cmd+K) & Styled Async Confirm Modal
   Replaces all blocking browser confirm/alert/prompt dialogs cleanly.
   ========================================================================== */

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (m) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[m]));
}

// ==========================================================================
// 1. REUSABLE STYLED ASYNC CONFIRMATION MODAL
// ==========================================================================
let confirmModalEl = null;
let pendingResolve = null;

function ensureConfirmModalDom() {
  if (confirmModalEl && document.body.contains(confirmModalEl)) {
    return confirmModalEl;
  }
  const backdrop = document.createElement("div");
  backdrop.id = "c2aConfirmBackdrop";
  backdrop.className = "modal-backdrop confirm-backdrop";
  backdrop.innerHTML = `
    <div class="modal modal-sm confirm-dialog" role="alertdialog" aria-modal="true" aria-labelledby="c2aConfirmTitle" aria-describedby="c2aConfirmMessage">
      <div class="modal-head confirm-head">
        <div class="confirm-head-left">
          <span class="confirm-icon" id="c2aConfirmIcon" aria-hidden="true">!</span>
          <h2 id="c2aConfirmTitle">确认操作</h2>
        </div>
        <button type="button" class="btn-icon" id="c2aConfirmClose" aria-label="关闭">×</button>
      </div>
      <div class="modal-body">
        <p class="confirm-text" id="c2aConfirmMessage"></p>
      </div>
      <div class="modal-foot">
        <span class="field-hint mono">ESC 取消 · ENTER 确认</span>
        <div class="modal-foot-btns">
          <button type="button" class="btn btn-ghost" id="c2aConfirmCancel">取消</button>
          <button type="button" class="btn btn-primary" id="c2aConfirmOk">确认</button>
        </div>
      </div>
    </div>`;
  document.body.appendChild(backdrop);

  const finish = (val) => {
    backdrop.classList.remove("open");
    const res = pendingResolve;
    pendingResolve = null;
    if (typeof res === "function") res(Boolean(val));
  };

  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) finish(false);
  });
  backdrop.querySelector("#c2aConfirmClose").addEventListener("click", () => finish(false));
  backdrop.querySelector("#c2aConfirmCancel").addEventListener("click", () => finish(false));
  backdrop.querySelector("#c2aConfirmOk").addEventListener("click", () => finish(true));

  document.addEventListener("keydown", (e) => {
    if (!backdrop.classList.contains("open")) return;
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      finish(false);
    } else if (e.key === "Enter") {
      const active = document.activeElement;
      if (active && active.id === "c2aConfirmCancel") return;
      e.preventDefault();
      e.stopPropagation();
      finish(true);
    }
  }, true);

  confirmModalEl = backdrop;
  return backdrop;
}

/**
 * Styled non-blocking replacement for browser confirmation dialogs.
 * @param {string | {title?: string, message?: string, confirmText?: string, cancelText?: string, danger?: boolean}} opts
 * @returns {Promise<boolean>}
 */
export function confirmActionModal(opts = {}) {
  const cfg = typeof opts === "string" ? { message: opts } : (opts || {});
  const backdrop = ensureConfirmModalDom();

  // If a previous confirm dialog was somehow still open, cancel it cleanly
  if (typeof pendingResolve === "function") {
    const prev = pendingResolve;
    pendingResolve = null;
    prev(false);
  }

  const isDanger = Boolean(cfg.danger);
  const titleEl = backdrop.querySelector("#c2aConfirmTitle");
  const msgEl = backdrop.querySelector("#c2aConfirmMessage");
  const okBtn = backdrop.querySelector("#c2aConfirmOk");
  const cancelBtn = backdrop.querySelector("#c2aConfirmCancel");
  const iconEl = backdrop.querySelector("#c2aConfirmIcon");
  const dialogEl = backdrop.querySelector(".confirm-dialog");

  titleEl.textContent = cfg.title || (isDanger ? "确认危险操作" : "确认操作");
  titleEl.classList.toggle("text-danger", isDanger);
  msgEl.textContent = cfg.message || "确定要执行此操作吗？";
  okBtn.textContent = cfg.confirmText || (isDanger ? "确认执行" : "确认");
  cancelBtn.textContent = cfg.cancelText || "取消";
  okBtn.className = `btn ${isDanger ? "btn-danger" : "btn-primary"}`;
  iconEl.textContent = isDanger ? "!" : "?";
  dialogEl.classList.toggle("is-danger", isDanger);

  backdrop.classList.add("open");
  requestAnimationFrame(() => {
    (isDanger ? cancelBtn : okBtn).focus();
  });

  return new Promise((resolve) => {
    pendingResolve = resolve;
  });
}

// Mount globally so every module under web/ can invoke window.confirmActionModal()
if (typeof window !== "undefined") {
  window.confirmActionModal = confirmActionModal;
}

// ==========================================================================
// 2. FUZZY SEARCH COMMAND PALETTE (Ctrl/Cmd + K)
// ==========================================================================
function fuzzyScore(query, text) {
  const q = String(query || "").trim().toLowerCase();
  if (!q) return 1;
  const hay = String(text || "").toLowerCase();
  if (!hay) return 0;

  // Exact substring match ranks highest
  const exactIdx = hay.indexOf(q);
  if (exactIdx >= 0) {
    return 100 - Math.min(exactIdx, 40) + (q.length / Math.max(1, hay.length)) * 20;
  }

  // Multi-token match (space-separated tokens)
  const tokens = q.split(/\s+/).filter(Boolean);
  if (tokens.length > 1 && tokens.every((t) => hay.includes(t))) {
    return 75;
  }

  // Subsequence fuzzy match
  let qi = 0;
  let streak = 0;
  let score = 0;
  for (let i = 0; i < hay.length && qi < q.length; i++) {
    if (hay[i] === q[qi]) {
      qi++;
      streak++;
      score += 2 + streak;
    } else {
      streak = 0;
    }
  }
  return qi === q.length ? score : 0;
}

export function createCommandPalette(deps) {
  const {
    switchView,
    openDeployWizard,
    openManualModal,
    openAccountModal,
    openRecipeModal,
    openComfyImporter,
    openWorkbench,
    stopNode,
    openStopAll,
    toggleTheme,
    getTheme,
    exportSanitizedConfig,
    getState,
  } = deps;

  let backdrop = null;
  let inputEl = null;
  let listEl = null;
  let countEl = null;
  let isOpen = false;
  let activeIndex = 0;
  let filteredItems = [];

  function ensurePaletteDom() {
    if (backdrop && document.body.contains(backdrop)) return;
    backdrop = document.createElement("div");
    backdrop.id = "cmdPaletteBackdrop";
    backdrop.className = "cmd-palette-backdrop";
    backdrop.innerHTML = `
      <div class="cmd-palette" role="dialog" aria-modal="true" aria-label="快速命令面板">
        <div class="cmd-palette-search">
          <svg class="cmd-search-icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8">
            <circle cx="9" cy="9" r="5.8"/>
            <path d="M13.5 13.5L17 17"/>
          </svg>
          <input type="text" id="cmdPaletteInput" class="cmd-palette-input" placeholder="输入命令、视图、配方名或节点名称…（例如 dark, flux, vllm, logs, stop）" autocomplete="off" spellcheck="false" />
          <kbd class="cmd-kbd mono">ESC</kbd>
        </div>
        <div class="cmd-palette-list" id="cmdPaletteList" role="listbox"></div>
        <div class="cmd-palette-foot mono">
          <span id="cmdPaletteCount">0 条命令</span>
          <span class="cmd-foot-hints">↑↓ 移动 · ENTER 执行 · ESC 关闭</span>
        </div>
      </div>`;
    document.body.appendChild(backdrop);

    inputEl = backdrop.querySelector("#cmdPaletteInput");
    listEl = backdrop.querySelector("#cmdPaletteList");
    countEl = backdrop.querySelector("#cmdPaletteCount");

    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) close();
    });

    inputEl.addEventListener("input", () => {
      activeIndex = 0;
      renderList();
    });

    inputEl.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (filteredItems.length) {
          activeIndex = (activeIndex + 1) % filteredItems.length;
          updateActiveHighlight();
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (filteredItems.length) {
          activeIndex = (activeIndex - 1 + filteredItems.length) % filteredItems.length;
          updateActiveHighlight();
        }
      } else if (e.key === "Enter") {
        e.preventDefault();
        executeAt(activeIndex);
      } else if (e.key === "Escape") {
        e.preventDefault();
        close();
      }
    });
  }

  function buildCatalog() {
    const st = getState ? getState() : {};
    const recipes = Array.isArray(st.recipes) ? st.recipes : [];
    const nodes = Array.isArray(st.nodes) ? st.nodes : [];
    const curTheme = getTheme ? getTheme() : "light";

    const items = [
      // Views
      { group: "视图跳转 · Navigation", title: "总览 Dashboard", sub: "CU 算力遥测、SVG 监控图表与近期流量", keywords: "dashboard home overview kpi charts 总览 首页 图表", badge: "VIEW", run: () => switchView("dashboard") },
      { group: "视图跳转 · Navigation", title: "算力节点 Nodes", sub: "管理 Colab GPU 实例、熔断状态与工程工作台", keywords: "nodes gpu pool vm instances 算力 节点", badge: "VIEW", run: () => switchView("nodes") },
      { group: "视图跳转 · Navigation", title: "配方市场 Recipe Studio", sub: "内置 flux-2 / vllm-openai、自定义配方与 ComfyUI 导入", keywords: "recipes studio market flux vllm comfyui workflow 配方 市场", badge: "VIEW", run: () => switchView("recipes") },
      { group: "视图跳转 · Navigation", title: "开源模型广场 Model Hub", sub: "直连 HuggingFace / ModelScope / Civitai / Ollama，显存评估与一键部署", keywords: "hub model hub huggingface modelscope civitai ollama vram oom 开源 模型 广场 显存", badge: "VIEW", run: () => switchView("model-hub") },
      { group: "视图跳转 · Navigation", title: "账号池 Accounts", sub: "多账号 OAuth 保险库与云端游离实例检测", keywords: "accounts oauth vault orphan cu 账号 游离", badge: "VIEW", run: () => switchView("accounts") },
      { group: "视图跳转 · Navigation", title: "路由与映射 Routing & Mappings", sub: "5 种调度策略、渠道分组与模型别名重定向", keywords: "routing strategy mappings alias groups 路由 映射 分组", badge: "VIEW", run: () => switchView("routing") },
      { group: "视图跳转 · Navigation", title: "任务队列 Task Queue", sub: "异步队列监控与多提示词批量提交", keywords: "tasks queue batch jobs retry 任务 队列 批量", badge: "VIEW", run: () => switchView("tasks") },
      { group: "视图跳转 · Navigation", title: "告警通知 Webhooks", sub: "飞书 / Slack / Discord / Generic 推送规则", keywords: "webhooks alerts feishu slack discord 告警 通知", badge: "VIEW", run: () => switchView("webhooks") },
      { group: "视图跳转 · Navigation", title: "令牌与接入 API Keys & Docs", sub: "sk-colab2api 令牌治理与 OpenAI / Gemini / MCP 文档", keywords: "keys token api docs openai gemini mcp 令牌 文档", badge: "VIEW", run: () => switchView("keys") },
      { group: "视图跳转 · Navigation", title: "在线演练场 Playground", sub: "MiniMax-H3 音视频、Qwen-Image 改图/批量与 Raw API / MCP 调试", keywords: "playground studio minimax qwen edit raw mcp tester 演练场 调试", badge: "VIEW", run: () => switchView("playground") },
      { group: "视图跳转 · Navigation", title: "日志与设置 Logs & Settings", sub: "审计日志检查器/重放、配置导入导出与管理员密码锁", keywords: "logs audit inspector replay settings backup admin auth 日志 设置 备份 密码", badge: "VIEW", run: () => switchView("logs") },

      // Quick Actions
      {
        group: "系统与运维 · System Actions",
        title: curTheme === "dark" ? "切换至 Mineral Light 明亮主题" : "切换至 Obsidian Dark 深色主题",
        sub: `当前主题：${curTheme === "dark" ? "Obsidian Precision Dark" : "Mineral Light Studio"}（持久化保存）`,
        keywords: "theme dark light mode toggle appearance 主题 深色 浅色 暗黑 明亮",
        badge: curTheme === "dark" ? "LIGHT" : "DARK",
        run: () => toggleTheme && toggleTheme(),
      },
      {
        group: "系统与运维 · System Actions",
        title: "粘贴链接 / Repo ID 解析评估显存",
        sub: "打开开源模型广场并聚焦直连解析框（支持 HF / ModelScope / Civitai / Ollama）",
        keywords: "inspect url repo id vram estimate model hub 解析 链接 显存 评估",
        badge: "HUB",
        run: () => {
          switchView("model-hub");
          setTimeout(() => document.getElementById("hubInspectInput")?.focus(), 40);
        },
      },
      {
        group: "系统与运维 · System Actions",
        title: "导入 ComfyUI Workflow JSON",
        sub: "自动扫描节点参数并注册为可调用 /v1/* 模型",
        keywords: "comfyui import workflow json bind recipe 导入 工作流",
        badge: "STUDIO",
        run: () => {
          switchView("recipes");
          if (openComfyImporter) openComfyImporter();
        },
      },
      {
        group: "系统与运维 · System Actions",
        title: "新建自定义模型配方",
        sub: "自定义 Git/HF 安装脚本、端口与暴露模型",
        keywords: "new custom recipe create 新建 自定义 配方",
        badge: "STUDIO",
        run: () => {
          switchView("recipes");
          if (openRecipeModal) openRecipeModal(null);
        },
      },
      {
        group: "系统与运维 · System Actions",
        title: "导出脱敏配置备份 JSON",
        sub: "一键下载 settings / mappings / custom_recipes / webhooks（自动脱敏密钥）",
        keywords: "export config backup json download 导出 配置 备份",
        badge: "BACKUP",
        run: () => exportSanitizedConfig && exportSanitizedConfig(),
      },
      {
        group: "系统与运维 · System Actions",
        title: "接入新的 Google Colab 账号 (OAuth)",
        sub: "打开 3 标签账号向导（浏览器 2 步 OAuth / JSON / Keyring）",
        keywords: "add account oauth login google colab 接入 账号",
        badge: "ACCOUNT",
        run: () => openAccountModal && openAccountModal("", "oauth"),
      },
      {
        group: "系统与运维 · System Actions",
        title: "手动添加外部算力渠道",
        sub: "将已有 ComfyUI / Qwen / FLUX / vLLM 服务地址加入路由池",
        keywords: "manual node external channel 手动 外部 渠道",
        badge: "NODE",
        run: () => openManualModal && openManualModal(),
      },
      {
        group: "系统与运维 · System Actions",
        title: "紧急全停 Emergency Stop All",
        sub: "立即释放全部运行中的 Colab GPU 实例以停止 CU 计费",
        keywords: "stop all emergency kill billing cu 紧急 全停 停机",
        badge: "DANGER",
        danger: true,
        run: () => openStopAll && openStopAll(),
      },
    ];

    // Quick-Deploy Recipes
    for (const r of recipes) {
      if (r.enabled === false) continue;
      items.push({
        group: "快速部署配方 · Quick Deploy",
        title: `部署 ${r.name || r.id}`,
        sub: `${r.id} · 推荐 ${r.recommended_gpu || "L4"} · ${(r.models || []).slice(0, 3).join(", ") || r.backend_type || ""}`,
        keywords: `deploy ${r.id} ${r.name} ${r.recommended_gpu} ${r.backend_type} ${(r.models || []).join(" ")} 部署`,
        badge: r.recommended_gpu || "DEPLOY",
        run: () => openDeployWizard && openDeployWizard(r.id),
      });
    }

    // Active / Known Nodes
    for (const n of nodes) {
      items.push({
        group: "算力节点 · Nodes",
        title: `打开工作台：${n.name || n.id}`,
        sub: `${n.status || "unknown"} · ${n.recipe_id || ""} · ${n.gpu_name || n.gpu_tier || ""} · SSE 日志 / 终端 / 文件`,
        keywords: `node workbench logs terminal files ${n.id} ${n.name} ${n.recipe_id} ${n.status} 节点 日志 终端`,
        badge: String(n.status || "NODE").toUpperCase(),
        run: () => {
          switchView("nodes");
          if (openWorkbench) openWorkbench(n.id, "logs");
        },
      });
      if (n.source === "colab" && n.status !== "stopped") {
        items.push({
          group: "算力节点 · Nodes",
          title: `停机释放节点：${n.name || n.id}`,
          sub: `释放 ${n.gpu_tier || "GPU"} 实例停止计费 (${n.id})`,
          keywords: `stop node release ${n.id} ${n.name} 停机 释放`,
          badge: "STOP",
          danger: true,
          run: () => stopNode && stopNode(n.id),
        });
      }
    }

    return items;
  }

  function renderList() {
    if (!listEl || !inputEl) return;
    const query = inputEl.value.trim();
    const catalog = buildCatalog();

    filteredItems = catalog
      .map((item) => {
        const hay = `${item.title} ${item.sub} ${item.group} ${item.keywords || ""}`;
        const score = fuzzyScore(query, hay);
        return { item, score };
      })
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 36)
      .map((x) => x.item);

    if (activeIndex >= filteredItems.length) activeIndex = 0;
    if (countEl) countEl.textContent = `${filteredItems.length} 条匹配命令`;

    if (!filteredItems.length) {
      listEl.innerHTML = `<div class="cmd-empty">未找到匹配「${esc(query)}」的命令，可尝试输入 view、flux、vllm、dark、backup 或节点名。</div>`;
      return;
    }

    let html = "";
    let lastGroup = "";
    filteredItems.forEach((item, idx) => {
      if (!query && item.group !== lastGroup) {
        lastGroup = item.group;
        html += `<div class="cmd-group-label mono">${esc(item.group)}</div>`;
      }
      html += `
        <button type="button" class="cmd-item ${idx === activeIndex ? "active" : ""} ${item.danger ? "is-danger" : ""}" data-cmd-idx="${idx}" role="option" aria-selected="${idx === activeIndex ? "true" : "false"}">
          <div class="cmd-item-main">
            <div class="cmd-item-title">${esc(item.title)}</div>
            <div class="cmd-item-sub">${esc(item.sub)}</div>
          </div>
          <span class="cmd-item-badge mono ${item.danger ? "is-danger" : ""}">${esc(item.badge || "RUN")}</span>
        </button>`;
    });
    listEl.innerHTML = html;

    listEl.querySelectorAll("[data-cmd-idx]").forEach((btn) => {
      btn.addEventListener("mouseenter", () => {
        activeIndex = Number(btn.dataset.cmdIdx);
        updateActiveHighlight(false);
      });
      btn.addEventListener("click", () => {
        executeAt(Number(btn.dataset.cmdIdx));
      });
    });
  }

  function updateActiveHighlight(scrollIntoView = true) {
    if (!listEl) return;
    listEl.querySelectorAll("[data-cmd-idx]").forEach((btn) => {
      const active = Number(btn.dataset.cmdIdx) === activeIndex;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
      if (active && scrollIntoView) {
        btn.scrollIntoView({ block: "nearest" });
      }
    });
  }

  function executeAt(idx) {
    const entry = filteredItems[idx];
    if (!entry) return;
    close();
    try {
      entry.run();
    } catch (err) {
      console.error("Command palette action error:", err);
    }
  }

  function open() {
    ensurePaletteDom();
    isOpen = true;
    activeIndex = 0;
    inputEl.value = "";
    backdrop.classList.add("open");
    renderList();
    requestAnimationFrame(() => inputEl.focus());
  }

  function close() {
    if (!backdrop) return;
    isOpen = false;
    backdrop.classList.remove("open");
  }

  function toggle() {
    if (isOpen) close();
    else open();
  }

  // Global Ctrl+K / Cmd+K hotkey
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && String(e.key || "").toLowerCase() === "k") {
      e.preventDefault();
      toggle();
    }
  });

  return {
    open,
    close,
    toggle,
    isOpen: () => isOpen,
  };
}
