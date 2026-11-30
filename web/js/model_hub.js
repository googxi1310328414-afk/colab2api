/* ==========================================================================
   Colab2API · Open-Source Model Hub (开源模型广场) & VRAM Guardrail Controller
   Dedicated view (#view-model-hub) separate from Recipe Studio.
   Stage 0 + Gen 1:
   - 4-site search (Hugging Face / ModelScope / Civitai / Ollama) + live status
   - Direct URL / Repo ID parser & exact weight inspection
   - Smart Variant / Quantization Picker (HF/MS GGUF, Ollama tags, Civitai versions)
   - Deep Compatibility Pre-Flight Panel (FP8/T4 BF16/Host RAM/Gated/LoRA) + 1-click fix
   - LoRA Base-Model Auto-Pairing Panel (suggested bases + custom repo + lora_scale)
   - Real-time Colab GPU VRAM Compatibility Matrix + Hard-Block Anti-OOM + Expert Override
   - Direct ephemeral Colab GPU node deployment (never writes to custom_recipes)
   ========================================================================== */

const SOURCE_META = {
  huggingface: { label: "Hugging Face", short: "HF", cls: "src-huggingface" },
  modelscope: { label: "ModelScope 魔搭", short: "魔搭", cls: "src-modelscope" },
  civitai: { label: "Civitai", short: "Civitai", cls: "src-civitai" },
  ollama: { label: "Ollama", short: "Ollama", cls: "src-ollama" },
};

const MODALITY_META = {
  text: { label: "文本 LLM", cls: "pill-cobalt" },
  image: { label: "图像 Image", cls: "pill-online" },
  video: { label: "视频 Video", cls: "pill-busy" },
};

const RUNTIME_META = {
  "hub-llm-vllm": "vLLM",
  "hub-llm-ollama": "Ollama",
  "hub-image-diffusers": "Diffusers Image",
  "hub-video-diffusers": "Diffusers Video",
};

const GPU_STATUS_META = {
  safe: { label: "安全", cls: "pill-online" },
  tight: { label: "紧凑", cls: "pill-busy" },
  offload_only: { label: "需 Offload", cls: "pill-cobalt" },
  blocked: { label: "显存不足", cls: "pill-error" },
};

const COMPAT_LEVEL_META = {
  compatible: { label: "预检全部通过", cls: "pill-online" },
  warning: { label: "存在兼容提醒", cls: "pill-busy" },
  incompatible: { label: "存在不兼容阻断", cls: "pill-error" },
};

const CHECK_STATUS_META = {
  pass: { label: "通过", cls: "pill-online" },
  warn: { label: "提醒", cls: "pill-busy" },
  fail: { label: "不兼容", cls: "pill-error" },
};

const DISK_STATUS_META = {
  safe: { label: "磁盘充足", cls: "pill-online" },
  tight: { label: "磁盘紧张", cls: "pill-busy" },
  blocked: { label: "磁盘不足", cls: "pill-error" },
};

function fmtDurationSec(sec) {
  const s = Math.round(Number(sec) || 0);
  if (s <= 0) return "--";
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem ? `${m}m ${rem}s` : `${m}m`;
}

const BASIS_LABELS = {
  exact_files: "精确文件字节",
  weight_bytes: "精确权重大小",
  param_billions: "参数规模估算",
  name_heuristic: "名称启发估算",
  default_heuristic: "默认规格估算",
};

const GPU_ORDER = ["T4", "L4", "A100", "H100", "G4"];
const GPU_DEFAULT_VRAM = { T4: 16, L4: 24, A100: 80, H100: 80, G4: 96 };
const GPU_DEFAULT_USABLE = { T4: 15.0, L4: 22.0, A100: 79.0, H100: 79.0, G4: 95.0 };
const GPU_DEFAULT_CU = { T4: 1.9, L4: 4.8, A100: 11.8, H100: 15.0, G4: 13.5 };

const PRECISION_OPTIONS = {
  text_vllm: [
    { val: "auto", label: "auto（自动推荐）" },
    { val: "bf16", label: "bf16（全精度）" },
    { val: "fp16", label: "fp16" },
    { val: "fp8", label: "fp8（8-bit 浮点）" },
    { val: "int8", label: "int8（8-bit 量化）" },
    { val: "int4", label: "int4（4-bit 量化）" },
    { val: "awq", label: "awq（4-bit AWQ）" },
    { val: "gptq", label: "gptq（4-bit GPTQ）" },
  ],
  text_ollama: [
    { val: "auto", label: "auto（按标签默认）" },
    { val: "q4_k_m", label: "q4_k_m（4-bit GGUF 推荐）" },
    { val: "q5_k_m", label: "q5_k_m（5-bit GGUF）" },
    { val: "q8_0", label: "q8_0（8-bit GGUF）" },
    { val: "int4", label: "int4（低显存 4-bit）" },
    { val: "fp16", label: "fp16（半精度）" },
  ],
  image: [
    { val: "auto", label: "auto（自动推荐）" },
    { val: "bf16", label: "bf16（高画质推荐）" },
    { val: "fp16", label: "fp16" },
    { val: "fp8", label: "fp8（省显存推荐）" },
    { val: "int8", label: "int8" },
    { val: "int4", label: "int4（极限省显存）" },
  ],
  video: [
    { val: "auto", label: "auto（自动推荐）" },
    { val: "bf16", label: "bf16（原生画质）" },
    { val: "fp16", label: "fp16" },
    { val: "fp8", label: "fp8（省显存）" },
    { val: "int8", label: "int8（省显存）" },
    { val: "int4", label: "int4（极限量化）" },
  ],
};

function fmtBytes(bytes) {
  const b = Number(bytes);
  if (!Number.isFinite(b) || b <= 0) return "";
  if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(1)} GB`;
  if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(0)} MB`;
  return `${(b / 1024).toFixed(0)} KB`;
}

function fmtCompact(num) {
  const n = Number(num);
  if (!Number.isFinite(n) || n <= 0) return "";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(Math.round(n));
}

function fmtGb(val, digits = 1) {
  const n = Number(val);
  if (!Number.isFinite(n) || n < 0) return "-- GB";
  return `${n.toFixed(digits)} GB`;
}

function normalizeModality(val) {
  const s = String(val || "text").toLowerCase();
  if (s.includes("video") || s === "t2v" || s === "i2v") return "video";
  if (s.includes("image") || s === "t2i" || s === "diffusion") return "image";
  return "text";
}

function inferRuntimeId(model) {
  const explicit = model?.runtime_id || model?.recommended_runtime;
  if (explicit && RUNTIME_META[explicit]) return explicit;
  const src = String(model?.source || "").toLowerCase();
  const mod = normalizeModality(model?.modality);
  if (src === "ollama") return "hub-llm-ollama";
  if (mod === "video") return "hub-video-diffusers";
  if (mod === "image") return "hub-image-diffusers";
  return "hub-llm-vllm";
}

function slugifyHubNodeName(repoId, gpuTier) {
  const clean = String(repoId || "model")
    .split("/")
    .pop()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 26);
  const gpu = String(gpuTier || "l4").toLowerCase();
  const suffix = Date.now().toString(36).slice(-3);
  return `hub-${clean || "model"}-${gpu}-${suffix}`;
}

function normalizeGpuMatrix(rawMatrix) {
  const byId = new Map();
  if (Array.isArray(rawMatrix)) {
    for (const row of rawMatrix) {
      if (!row || typeof row !== "object") continue;
      const gid = String(row.gpu_id || row.gpu_tier || row.id || "").toUpperCase();
      if (gid) byId.set(gid, { ...row, gpu_id: gid });
    }
  } else if (rawMatrix && typeof rawMatrix === "object") {
    for (const [k, row] of Object.entries(rawMatrix)) {
      if (!row || typeof row !== "object") continue;
      const gid = String(row.gpu_id || row.gpu_tier || k).toUpperCase();
      if (gid) byId.set(gid, { ...row, gpu_id: gid });
    }
  }

  const ordered = [];
  for (const gid of GPU_ORDER) {
    if (byId.has(gid)) ordered.push(byId.get(gid));
  }
  for (const [gid, row] of byId.entries()) {
    if (!GPU_ORDER.includes(gid) && gid !== "CPU") ordered.push(row);
  }
  return ordered;
}

function formatFixActionLabel(action) {
  if (!action || typeof action !== "object") return "一键修复";
  if (action.precision) return `一键切换 ${String(action.precision).toUpperCase()}`;
  if (action.gpu_tier) return `切换至 ${String(action.gpu_tier).toUpperCase()}`;
  if (action.offload_mode) return `切换 Offload: ${action.offload_mode}`;
  if (action.focus === "token") return "前往填写 Token";
  if (action.base_model_repo) return "一键配对推荐底座";
  return "一键应用修复";
}

function pickQuickVariants(variants, selectedId) {
  if (!Array.isArray(variants) || !variants.length) return [];
  const chosen = [];
  const seen = new Set();
  const add = (v) => {
    if (!v || seen.has(v.variant_id) || chosen.length >= 6) return;
    seen.add(v.variant_id);
    chosen.push(v);
  };

  add(variants.find((v) => v.variant_id === selectedId));
  add(variants.find((v) => v.is_default));

  const preferredQuants = ["q4_k_m", "q5_k_m", "q8_0", "fp8", "fp16", "bf16"];
  for (const q of preferredQuants) {
    add(variants.find((v) => String(v.quant || "").toLowerCase() === q));
  }
  for (const v of variants) {
    if (chosen.length >= 6) break;
    add(v);
  }
  return chosen;
}

export function createModelHubController(deps) {
  const {
    apiFetch,
    toast,
    escapeHtml,
    fmtNum,
    openModal,
    closeAllModals,
    getState,
    highMemUnsupportedGpus,
    ensureAccountsLoaded,
    onNodeDeployed,
  } = deps;

  const $ = (id) => document.getElementById(id);

  const mh = {
    loadedOnce: false,
    source: "all",
    modality: "all",
    fitsGpu: "",
    sort: "popular",
    query: "",
    page: 1,
    pageSize: 48,
    hasMore: false,
    loadingMore: false,
    items: [],
    gpus: [],
    sourceStatuses: {},
    searching: false,
    searchSeq: 0,
    searchAbortCtrl: null,
    pendingTimer: null,

    // Gen 2: Bookmarks & Recent History
    bookmarks: [],
    bookmarksStarredCount: 0,
    bookmarksRecentCount: 0,
    bookmarkTab: "all",

    // Active deploy modal context
    deploy: {
      model: null,
      estimate: null,
      guardrail: null,
      compatibility: null,
      resourcePlan: null,
      variants: [],
      selectedVariantId: null,
      suggestedBaseModels: [],
      selectedGpu: "L4",
      preserveSavedConfig: false,
      nodeNameTouched: false,
      servedNameTouched: false,
      estimateTimer: null,
      estimateSeq: 0,
      variantSeq: 0,
      estimating: false,
      submitting: false,
    },
  };

  function getGpuMeta(gpuId) {
    const id = String(gpuId || "").toUpperCase();
    const gpus = mh.gpus.length ? mh.gpus : getState?.()?.gpus || [];
    const found = gpus.find((g) => String(g.id).toUpperCase() === id);
    return {
      id,
      name: found?.name || id,
      vram_gb: found?.vram_gb ?? GPU_DEFAULT_VRAM[id] ?? 24,
      usable_vram_gb: GPU_DEFAULT_USABLE[id] ?? (found?.vram_gb ? found.vram_gb * 0.94 : 22),
      estimated_cu_per_hr: found?.estimated_cu_per_hr ?? GPU_DEFAULT_CU[id] ?? 4.8,
      supports_high_mem:
        found && typeof found.supports_high_mem === "boolean"
          ? found.supports_high_mem
          : !(highMemUnsupportedGpus && highMemUnsupportedGpus.has(id)),
    };
  }

  // ========================================================================
  // 1. 4-SITE SEARCH & PER-SITE LIVE STATUS TELEMETRY
  // ========================================================================
  function formatHubAge(seconds) {
    const sec = Math.max(0, Math.round(seconds));
    if (sec < 60) return `${sec} 秒`;
    if (sec < 3600) return `${Math.round(sec / 60)} 分钟`;
    return `${(sec / 3600).toFixed(1)} 小时`;
  }

  function updateSiteStatusIndicators(statusesMap) {
    const map = statusesMap && typeof statusesMap === "object" ? statusesMap : {};
    mh.sourceStatuses = map;

    const degradedMessages = [];
    for (const site of ["huggingface", "modelscope", "civitai", "ollama"]) {
      const dot = $(`hubSiteDot-${site}`);
      const info = map[site];
      if (!dot) continue;
      if (!info) {
        dot.className = "status-dot";
        dot.title = `${SOURCE_META[site].label}: 本次未查询`;
        continue;
      }

      const isObj = typeof info === "object" && info !== null;
      const ok = isObj ? info.ok !== false : String(info).toLowerCase() === "ok";
      const isFallback = isObj ? Boolean(info.fallback) : false;
      const isStale = isObj ? Boolean(info.stale) : false;
      const isPending = isObj ? Boolean(info.pending) : false;
      const isCached = isObj ? Boolean(info.cached) : false;
      const isUnsupported = isObj ? Boolean(info.unsupported_modality) : false;
      const errMsg = isObj ? info.error || info.message || info.note || "" : "";
      const count = isObj && typeof info.count === "number" ? info.count : null;
      const totalAvail = isObj && typeof info.total_available === "number" && info.total_available > 0 ? info.total_available : null;
      const ms = isObj && typeof info.latency_ms === "number" ? `${Math.round(info.latency_ms)}ms` : "";
      const label = SOURCE_META[site].label;
      const countText = count !== null ? ` (${count} 项${totalAvail ? ` / 库内约 ${totalAvail.toLocaleString()} 模型` : ""})` : "";
      const pendingText = isPending ? "，后台仍在加载，稍后自动刷新" : "";

      // Unsupported modality pairs (e.g., Civitai + Text, Ollama + Image/Video) are expected & non-error.
      if (isUnsupported) {
        dot.className = "status-dot";
        dot.title = `${label}: ${info.note || "不包含当前筛选模态"}`;
      } else if (isStale) {
        const ageText = formatHubAge(Number(info.stale_age_sec || 0));
        dot.className = "status-dot dot-amber";
        dot.title = `${label}: 实时请求失败，暂用 ${ageText}前的结果${countText}${errMsg ? ` · ${errMsg}` : ""}`;
        degradedMessages.push(`${label}: 暂用 ${ageText}前的结果${pendingText}（${errMsg || "实时请求失败"}）`);
      } else if (isFallback) {
        dot.className = "status-dot dot-amber";
        dot.title = `${label}: 已回退精选目录${countText}${errMsg ? ` · ${errMsg}` : ""}`;
        degradedMessages.push(`${label}: ${errMsg || "已自动回退至内置精选目录"}${pendingText}`);
      } else if (!ok) {
        dot.className = "status-dot dot-danger";
        dot.title = `${label}: 请求失败${errMsg ? ` (${errMsg})` : ""}`;
        degradedMessages.push(`${label}: ${errMsg || "暂时不可达"}`);
      } else {
        dot.className = "status-dot dot-online";
        dot.title = `${label}: 实时在线${countText}${isCached ? " · 5 分钟内缓存" : ms ? ` · ${ms}` : ""}`;
      }
    }

    const notice = $("hubSiteStatusNotice");
    const noticeText = $("hubSiteStatusNoticeText");
    if (notice && noticeText) {
      if (degradedMessages.length) {
        noticeText.innerHTML = `
          <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;width:100%;">
            <div><strong>站点源状态提示：</strong><span>${escapeHtml(degradedMessages.join(" ｜ "))}</span></div>
            <button type="button" class="btn btn-xs btn-secondary" id="btnHubNoticeForceRetry">重试实时拉取</button>
          </div>`;
        notice.classList.remove("hidden");
        $("btnHubNoticeForceRetry")?.addEventListener("click", () => loadHubSearch(false, { refresh: true }));
      } else {
        notice.classList.add("hidden");
      }
    }
  }

  function renderSearchSkeleton() {
    const grid = $("hubModelsGrid");
    if (!grid) return;
    grid.innerHTML = Array.from({ length: 6 })
      .map(
        () => `
        <div class="hub-skeleton-card" aria-hidden="true">
          <div class="hub-skel-line w-40"></div>
          <div class="hub-skel-line w-75"></div>
          <div class="hub-skel-line w-100"></div>
          <div class="hub-skel-line w-40"></div>
        </div>`
      )
      .join("");
    const loadMoreBar = $("hubLoadMoreBar");
    if (loadMoreBar) loadMoreBar.classList.add("hidden");
  }

  // A site slower than the server-side per-site deadline keeps loading in the background; re-query
  // quietly (answered from the freshly filled cache) so its live results show up on their own.
  const HUB_PENDING_RELOAD_DELAY_MS = 4000;
  const HUB_PENDING_RELOAD_MAX = 2;

  function scheduleHubPendingReload(seq, sources, autoReloads) {
    if (mh.pendingTimer) {
      clearTimeout(mh.pendingTimer);
      mh.pendingTimer = null;
    }
    const pending = Object.values(sources || {}).some((s) => s && typeof s === "object" && s.pending);
    if (!pending || autoReloads >= HUB_PENDING_RELOAD_MAX) return;
    mh.pendingTimer = setTimeout(() => {
      mh.pendingTimer = null;
      if (seq !== mh.searchSeq || mh.page > 1) return; // another search or pagination started meanwhile
      loadHubSearch(true, { autoReloads: autoReloads + 1 });
    }, HUB_PENDING_RELOAD_DELAY_MS);
  }

  function renderLoadMoreBar() {
    const bar = $("hubLoadMoreBar");
    const info = $("hubLoadMoreInfo");
    const btn = $("btnHubLoadMore");
    if (!bar || !info || !btn) return;

    if (!mh.items.length) {
      bar.classList.add("hidden");
      return;
    }

    if (mh.hasMore || mh.loadingMore) {
      bar.classList.remove("hidden");
      info.textContent = `当前已加载 ${mh.items.length} 个模型（第 ${mh.page} 页 · 每页 ${mh.pageSize} 个）`;
      btn.disabled = mh.loadingMore;
      btn.classList.remove("hidden");
      btn.textContent = mh.loadingMore ? "正在加载更多模型…" : `加载更多模型 (+${mh.pageSize})`;
    } else if (mh.page > 1) {
      bar.classList.remove("hidden");
      info.textContent = `已加载当前条件下的全部 ${mh.items.length} 个模型`;
      btn.classList.add("hidden");
    } else {
      bar.classList.add("hidden");
    }
  }

  async function loadHubSearch(silent = false, opts = {}) {
    const isAppend = Boolean(opts?.append);
    const isRefresh = Boolean(opts?.refresh);
    const autoReloads = Number(opts?.autoReloads || 0);

    if (isAppend) {
      if (mh.loadingMore || mh.searching || !mh.hasMore) return;
    } else {
      if (mh.pendingTimer) {
        clearTimeout(mh.pendingTimer);
        mh.pendingTimer = null;
      }
      // Cancel any previous in-flight page-1 fetch so rapid tab/filter switches never flood the proxy.
      if (mh.searchAbortCtrl) {
        try { mh.searchAbortCtrl.abort(); } catch (_) {}
      }
    }

    const ctrl = typeof AbortController === "function" ? new AbortController() : null;
    mh.searchAbortCtrl = ctrl;

    const seq = ++mh.searchSeq;
    const targetPage = isAppend ? mh.page + 1 : 1;
    if (isAppend) {
      mh.loadingMore = true;
      renderLoadMoreBar();
    } else {
      mh.searching = true;
      mh.page = 1;
      if (!mh.items.length || !silent) {
        renderSearchSkeleton();
      }
    }
    const summaryEl = $("hubResultSummary");
    if (summaryEl && !isAppend) {
      summaryEl.textContent = isRefresh ? "正在强制拉取实时数据…" : "检索中…";
    }

    try {
      const qs = new URLSearchParams({
        source: mh.source,
        modality: mh.modality,
        sort: mh.sort,
        limit: String(mh.pageSize || 48),
        page: String(targetPage),
      });
      if (mh.query.trim()) qs.set("q", mh.query.trim());
      if (mh.fitsGpu) qs.set("fits_gpu", mh.fitsGpu);
      if (isRefresh) qs.set("refresh", "1");

      const fetchOpts = ctrl ? { signal: ctrl.signal } : {};
      const data = await apiFetch(`/admin/api/hub/search?${qs.toString()}`, fetchOpts);
      if (seq !== mh.searchSeq) return;

      mh.loadedOnce = true;
      if (Array.isArray(data?.gpus) && data.gpus.length) {
        mh.gpus = data.gpus;
      }
      const items = Array.isArray(data?.items)
        ? data.items
        : Array.isArray(data?.models)
        ? data.models
        : Array.isArray(data)
        ? data
        : [];

      if (isAppend) {
        const seen = new Set(mh.items.map((c) => c.id || `${c.source}:${c.repo_id}`));
        let added = 0;
        for (const item of items) {
          const cid = item.id || `${item.source}:${item.repo_id}`;
          if (!seen.has(cid)) {
            seen.add(cid);
            mh.items.push(item);
            added += 1;
          }
        }
        mh.page = targetPage;
        mh.hasMore = Boolean(data?.has_more) && added > 0;
      } else {
        mh.items = items;
        mh.page = 1;
        mh.hasMore = Boolean(data?.has_more);
      }

      updateSiteStatusIndicators(data?.sources || {});
      renderHubGrid();
      if (!isAppend) {
        scheduleHubPendingReload(seq, data?.sources || {}, autoReloads);
      }
    } catch (err) {
      if (err?.name === "AbortError" || seq !== mh.searchSeq) return;
      if (isAppend) {
        if (err.status !== 401) {
          toast(`加载更多模型失败：${err.message}`, "err");
        }
      } else {
        if (summaryEl) summaryEl.textContent = "检索失败";
        if (!silent && err.status !== 401) {
          toast(`加载开源模型广场失败：${err.message}`, "err");
        }
        const grid = $("hubModelsGrid");
        if (grid) {
          grid.innerHTML = `
            <div class="panel" style="grid-column: 1 / -1;">
              <div class="empty-block">
                <h3>开源模型广场暂时加载失败</h3>
                <p>${escapeHtml(err.message || "网络异常或后端服务未就绪")}</p>
                <div style="margin-top:10px;">
                  <button type="button" class="btn btn-sm btn-primary" id="btnHubRetryLoad">重试加载</button>
                </div>
              </div>
            </div>`;
          $("btnHubRetryLoad")?.addEventListener("click", () => loadHubSearch(false, { refresh: true }));
        }
      }
    } finally {
      if (seq === mh.searchSeq) {
        mh.searching = false;
        mh.loadingMore = false;
        if (mh.searchAbortCtrl === ctrl) mh.searchAbortCtrl = null;
        renderLoadMoreBar();
      }
    }
  }

  function renderHubGrid() {
    const grid = $("hubModelsGrid");
    const summaryEl = $("hubResultSummary");
    if (!grid) return;

    const srcLabel = mh.source === "all" ? "全部 4 站点" : SOURCE_META[mh.source]?.label || mh.source;
    const modLabel = mh.modality === "all" ? "全模态" : MODALITY_META[mh.modality]?.label || mh.modality;
    const gpuLabel = mh.fitsGpu ? ` · 适配 ${mh.fitsGpu}` : "";
    const moreHint = mh.hasMore ? "（可加载更多）" : "";
    if (summaryEl) {
      summaryEl.textContent = `已展示 ${mh.items.length} 个模型${moreHint} · ${srcLabel} · ${modLabel}${gpuLabel}`;
    }

    if (!mh.items.length) {
      const unsupInfo = mh.source !== "all" ? mh.sourceStatuses?.[mh.source] : null;
      const isUnsupported = Boolean(unsupInfo?.unsupported_modality);
      const emptyTitle = isUnsupported
        ? `${SOURCE_META[mh.source]?.label || mh.source} 不包含当前筛选模态`
        : "未找到匹配的开源模型";
      const emptyDesc = isUnsupported
        ? `${unsupInfo?.note || "该站点专注特定模态模型"}。可点击下方按钮切回「全模态」或查看「全部站点」。`
        : "可切换站点/模态/GPU 预算筛选条件、更换关键词，或在上方「直连解析」输入框直接粘贴 HuggingFace / ModelScope / Civitai / Ollama 模型链接或 ID。";
      grid.innerHTML = `
        <div class="panel" style="grid-column: 1 / -1;">
          <div class="empty-block">
            <h3>${escapeHtml(emptyTitle)}</h3>
            <p>${escapeHtml(emptyDesc)}</p>
            <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:10px;">
              ${isUnsupported ? `<button type="button" class="btn btn-sm btn-primary" id="btnHubSwitchAllModality">切回全模态</button>` : ""}
              <button type="button" class="btn btn-sm btn-secondary" id="btnHubResetFilters">重置筛选</button>
              <button type="button" class="btn btn-sm btn-ghost" id="btnHubFocusInspect">直接粘贴模型链接</button>
            </div>
          </div>
        </div>`;
      $("btnHubSwitchAllModality")?.addEventListener("click", () => {
        mh.modality = "all";
        syncToolbarActiveStates();
        loadHubSearch(false);
      });
      $("btnHubResetFilters")?.addEventListener("click", () => {
        mh.source = "all";
        mh.modality = "all";
        mh.fitsGpu = "";
        mh.query = "";
        if ($("hubSearchInput")) $("hubSearchInput").value = "";
        syncToolbarActiveStates();
        loadHubSearch(false);
      });
      $("btnHubFocusInspect")?.addEventListener("click", () => {
        $("hubInspectInput")?.focus();
      });
      renderLoadMoreBar();
      return;
    }

    grid.innerHTML = mh.items
      .map((item, idx) => {
        const srcKey = String(item.source || "huggingface").toLowerCase();
        const srcInfo = SOURCE_META[srcKey] || { label: srcKey, cls: "" };
        const modKey = normalizeModality(item.modality);
        const modInfo = MODALITY_META[modKey] || MODALITY_META.text;
        const runtimeId = inferRuntimeId(item);
        const runtimeLabel = RUNTIME_META[runtimeId] || runtimeId;
        const est = item.vram_estimate || null;
        const vsum = item.vram_summary || null;

        const sizeParts = [];
        if (item.param_billions && Number(item.param_billions) > 0) {
          const pb = Number(item.param_billions);
          sizeParts.push(`${pb >= 10 ? pb.toFixed(0) : pb.toFixed(1)}B`);
        }
        const weightStr =
          item.weight_gb && Number(item.weight_gb) > 0
            ? `${Number(item.weight_gb).toFixed(1)} GB`
            : fmtBytes(item.weight_bytes);
        if (weightStr) sizeParts.push(weightStr);
        const sizeLabel = sizeParts.length ? sizeParts.join(" · ") : "自动估算规格";

        const fullGb = est?.total_full_gb ?? vsum?.total_full_gb;
        const offloadGb = est?.total_offload_gb ?? vsum?.total_offload_gb;
        const recGpu = est?.recommended_gpu || vsum?.recommended_gpu || "";
        const recGpuMeta = recGpu ? getGpuMeta(recGpu) : null;
        const matrix = normalizeGpuMatrix(est?.gpu_matrix);
        const recRow = recGpu ? matrix.find((r) => r.gpu_id === String(recGpu).toUpperCase()) : null;
        const recStatusFromSum =
          recGpu && vsum ? vsum[`${String(recGpu).toLowerCase()}_status`] : null;
        const effectiveRecStatus = recRow?.status || recStatusFromSum || "";
        const recChipCls = !recGpu
          ? "is-blocked"
          : effectiveRecStatus === "tight" || effectiveRecStatus === "offload_only"
          ? "is-tight"
          : "";

        const vramBadgesHtml = [];
        if (Number.isFinite(Number(fullGb)) && Number(fullGb) > 0) {
          vramBadgesHtml.push(`<span class="tag-chip">Full ~${Number(fullGb).toFixed(1)} GB</span>`);
        }
        if (
          Number.isFinite(Number(offloadGb)) &&
          Number(offloadGb) > 0 &&
          (!Number.isFinite(Number(fullGb)) || Math.abs(Number(fullGb) - Number(offloadGb)) >= 0.8)
        ) {
          vramBadgesHtml.push(`<span class="tag-chip tag-drive">Offload ~${Number(offloadGb).toFixed(1)} GB</span>`);
        }
        if (vsum?.precision_effective || est?.precision_effective) {
          const pe = String(vsum?.precision_effective || est?.precision_effective).toUpperCase();
          vramBadgesHtml.push(`<span class="tag-chip">${escapeHtml(pe)}</span>`);
        }
        const coldMin = vsum?.estimated_cold_start_min ?? item.resource_plan?.estimated_cold_start_min;
        if (Number.isFinite(Number(coldMin)) && Number(coldMin) > 0) {
          vramBadgesHtml.push(`<span class="tag-chip">冷启 ~${Number(coldMin).toFixed(1)}m</span>`);
        }
        if ((vsum?.disk_status || item.resource_plan?.disk_status) === "blocked") {
          vramBadgesHtml.push(`<span class="status-pill pill-error">磁盘超限</span>`);
        }
        if (!vramBadgesHtml.length) {
          vramBadgesHtml.push(`<span class="tag-chip">点击精确评估显存</span>`);
        }

        const statsParts = [];
        const dl = fmtCompact(item.downloads);
        const lk = fmtCompact(item.likes);
        if (dl) statsParts.push(`↓ ${dl}`);
        if (lk) statsParts.push(`♥ ${lk}`);
        if (item.base_model) statsParts.push(String(item.base_model));

        const extUrl = item.url || "";
        const needsToken = Boolean(item.gated || item.requires_token);
        const isStarred = Boolean(findBookmark(srcKey, item.repo_id || item.id)?.is_starred);
        const extraBadges = [
          item.is_gguf ? `<span class="tag-chip">GGUF</span>` : "",
          item.is_lora ? `<span class="tag-chip tag-wake">LoRA</span>` : "",
          needsToken
            ? `<span class="status-pill pill-busy" title="该模型在源站需要访问令牌 (Token)">需 Token</span>`
            : "",
        ].filter(Boolean).join("");

        return `
          <article class="hub-model-card" data-hub-idx="${idx}">
            <div class="hub-card-top">
              <div class="hub-card-badges">
                <span class="hub-source-pill ${srcInfo.cls}">${escapeHtml(srcInfo.label)}</span>
                <span class="status-pill ${modInfo.cls}">${escapeHtml(modInfo.label)}</span>
                <span class="tag-chip">${escapeHtml(runtimeLabel)}</span>
                ${extraBadges}
              </div>
              <button
                type="button"
                class="hub-card-star-btn ${isStarred ? "is-starred" : ""}"
                data-hub-star-idx="${idx}"
                title="${isStarred ? "取消收藏" : "收藏到个人模型库"}"
                aria-pressed="${isStarred ? "true" : "false"}"
              >${isStarred ? "★" : "☆"}</button>
            </div>

            <div class="hub-card-heading">
              <div class="hub-card-title">${escapeHtml(item.name || item.repo_id || "Unnamed Model")}</div>
              <div class="hub-card-repo mono">${escapeHtml(item.repo_id || item.id || "")}</div>
            </div>

            ${item.description ? `<p class="hub-card-desc">${escapeHtml(item.description)}</p>` : ""}

            <div class="hub-card-vram-panel mono">
              <div class="hub-card-vram-row">
                <span>规模: <strong>${escapeHtml(sizeLabel)}</strong></span>
                <span class="hub-rec-gpu-chip ${recChipCls}">
                  ${recGpu ? `推荐 ${escapeHtml(recGpu)} ${recGpuMeta?.vram_gb || ""}GB` : "需量化/超单卡"}
                </span>
              </div>
              <div class="hub-vram-chips">
                ${vramBadgesHtml.join("")}
              </div>
            </div>

            <div class="hub-card-actions">
              <div class="hub-card-meta-foot mono">
                ${statsParts.length ? `<span>${escapeHtml(statsParts.join(" · "))}</span>` : `<span>${escapeHtml(item.architecture || item.pipeline_tag || modKey)}</span>`}
                ${extUrl ? `<a class="btn btn-xs btn-ghost" href="${escapeHtml(extUrl)}" target="_blank" rel="noopener">源站 ↗</a>` : ""}
              </div>
              <button type="button" class="btn btn-xs btn-primary" data-hub-open-deploy="${idx}">
                评估显存 &amp; 一键部署
              </button>
            </div>
          </article>`;
      })
      .join("");

    grid.querySelectorAll("[data-hub-open-deploy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = mh.items[Number(btn.dataset.hubOpenDeploy)];
        if (item) openDeployForModel(item, true);
      });
    });

    grid.querySelectorAll("[data-hub-star-idx]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const item = mh.items[Number(btn.dataset.hubStarIdx)];
        if (item) toggleBookmarkStar(item, null);
      });
    });

    renderLoadMoreBar();
  }

  function syncToolbarActiveStates() {
    $("hubSourceTabs")?.querySelectorAll("[data-hub-source]").forEach((tab) => {
      const active = tab.dataset.hubSource === mh.source;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });
    $("hubModalityPills")?.querySelectorAll("[data-hub-modality]").forEach((pill) => {
      pill.classList.toggle("active", pill.dataset.hubModality === mh.modality);
    });
    $("hubGpuBudgetPills")?.querySelectorAll("[data-hub-fits-gpu]").forEach((chip) => {
      chip.classList.toggle("active", (chip.dataset.hubFitsGpu || "") === mh.fitsGpu);
    });
  }

  // ========================================================================
  // 1B. GEN 2: BOOKMARKS & RECENT DEPLOY HISTORY (INDEPENDENT hub_bookmarks)
  // ========================================================================
  function findBookmark(source, repoId) {
    const s = String(source || "").toLowerCase();
    const r = String(repoId || "").toLowerCase();
    if (!r) return null;
    return (
      mh.bookmarks.find(
        (b) => String(b.source || "").toLowerCase() === s && String(b.repo_id || "").toLowerCase() === r
      ) || null
    );
  }

  function syncModalStarButton() {
    const btn = $("btnHubModalStar");
    const icon = $("hubModalStarIcon");
    const lbl = $("hubModalStarLabel");
    if (!btn || !mh.deploy.model) return;
    const bm = findBookmark(mh.deploy.model.source, mh.deploy.model.repo_id || mh.deploy.model.id);
    const starred = Boolean(bm?.is_starred);
    btn.classList.toggle("is-starred", starred);
    btn.setAttribute("aria-pressed", starred ? "true" : "false");
    if (icon) icon.textContent = starred ? "★" : "☆";
    if (lbl) lbl.textContent = starred ? "已收藏" : "收藏配置";
  }

  async function loadBookmarks(silent = true) {
    try {
      const data = await apiFetch("/admin/api/hub/bookmarks");
      const items = Array.isArray(data?.items)
        ? data.items
        : Array.isArray(data?.bookmarks)
        ? data.bookmarks
        : Array.isArray(data)
        ? data
        : [];
      mh.bookmarks = items;
      mh.bookmarksStarredCount =
        typeof data?.starred_count === "number"
          ? data.starred_count
          : items.filter((b) => b.is_starred).length;
      mh.bookmarksRecentCount =
        typeof data?.recent_count === "number"
          ? data.recent_count
          : items.filter((b) => Number(b.deploy_count || 0) > 0 || Boolean(b.last_deployed_at)).length;

      renderBookmarksStrip();
      syncModalStarButton();
      if (mh.items.length) renderHubGrid();
    } catch (err) {
      if (!silent && err.status !== 401) {
        toast(`加载收藏记录失败：${err.message}`, "err");
      }
    }
  }

  function renderBookmarksStrip() {
    const sumEl = $("hubBookmarksSummary");
    const listEl = $("hubBookmarksList");
    if (sumEl) {
      sumEl.textContent = `★ ${mh.bookmarksStarredCount} 收藏 · ${mh.bookmarksRecentCount} 最近部署`;
    }
    if (!listEl) return;

    const filtered = mh.bookmarks.filter((b) => {
      if (mh.bookmarkTab === "starred") return Boolean(b.is_starred);
      if (mh.bookmarkTab === "recent") return Number(b.deploy_count || 0) > 0 || Boolean(b.last_deployed_at);
      return true;
    });

    if (!filtered.length) {
      listEl.innerHTML = `<div class="field-hint">${
        mh.bookmarkTab === "starred"
          ? "暂无收藏模型；点击模型卡片或部署弹窗右上角的「☆」即可一键收藏配置。"
          : mh.bookmarkTab === "recent"
          ? "暂无最近部署记录；从广场成功部署后将自动记录历史（不写入配方市场）。"
          : "暂无收藏或最近部署记录；点击任意模型卡片上的「☆」即可收藏，部署后自动记录历史。"
      }</div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map((bm) => {
        const srcKey = String(bm.source || "huggingface").toLowerCase();
        const srcInfo = SOURCE_META[srcKey] || { label: srcKey, cls: "" };
        const modKey = normalizeModality(bm.modality);
        const modInfo = MODALITY_META[modKey] || MODALITY_META.text;
        const specs = [
          bm.preferred_gpu ? `<span class="tag-chip">${escapeHtml(bm.preferred_gpu)}</span>` : "",
          bm.precision && bm.precision !== "auto" ? `<span class="tag-chip">${escapeHtml(String(bm.precision).toUpperCase())}</span>` : "",
          bm.offload_mode && bm.offload_mode !== "auto" ? `<span class="tag-chip">Offload:${escapeHtml(bm.offload_mode)}</span>` : "",
          bm.variant_id ? `<span class="tag-chip" title="${escapeHtml(bm.variant_id)}">变体已存</span>` : "",
          Number(bm.deploy_count || 0) > 0 ? `<span class="tag-chip tag-drive">已部署 ${bm.deploy_count} 次</span>` : "",
        ].filter(Boolean).join("");

        return `
          <div class="hub-bm-card" data-bm-id="${escapeHtml(bm.id)}">
            <div class="hub-bm-top">
              <div style="min-width:0;">
                <div class="hub-bm-title">${escapeHtml(bm.name || bm.repo_id)}</div>
                <div class="hub-bm-repo mono">${escapeHtml(bm.repo_id || "")}</div>
              </div>
              <button
                type="button"
                class="hub-card-star-btn ${bm.is_starred ? "is-starred" : ""}"
                data-bm-star="${escapeHtml(bm.id)}"
                title="${bm.is_starred ? "取消收藏" : "加星收藏"}"
              >${bm.is_starred ? "★" : "☆"}</button>
            </div>
            <div class="hub-bm-specs mono">
              <span class="hub-source-pill ${srcInfo.cls}">${escapeHtml(srcInfo.short || srcInfo.label)}</span>
              <span class="status-pill ${modInfo.cls}">${escapeHtml(modInfo.label)}</span>
              ${specs}
            </div>
            <div class="hub-bm-actions">
              <button type="button" class="btn btn-xs btn-ghost" data-bm-del="${escapeHtml(bm.id)}">移除</button>
              <button type="button" class="btn btn-xs btn-primary" data-bm-open="${escapeHtml(bm.id)}">恢复配置并部署</button>
            </div>
          </div>`;
      })
      .join("");

    listEl.querySelectorAll("[data-bm-open]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const bm = mh.bookmarks.find((x) => String(x.id) === String(btn.dataset.bmOpen));
        if (bm) openFromBookmark(bm);
      });
    });

    listEl.querySelectorAll("[data-bm-star]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const bm = mh.bookmarks.find((x) => String(x.id) === String(btn.dataset.bmStar));
        if (bm) toggleBookmarkStar(bm, bm);
      });
    });

    listEl.querySelectorAll("[data-bm-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.bmDel;
        try {
          await apiFetch(`/admin/api/hub/bookmarks/${encodeURIComponent(id)}`, { method: "DELETE" });
          toast("已移除该收藏/历史记录", "ok");
          await loadBookmarks(true);
        } catch (err) {
          toast(`移除记录失败：${err.message}`, "err");
        }
      });
    });
  }

  async function toggleBookmarkStar(model, explicitCfg = null) {
    if (!model) return;
    const source = String(model.source || "huggingface").toLowerCase();
    const repoId = String(model.repo_id || model.id || "").trim();
    if (!repoId) return;

    const existing = findBookmark(source, repoId);
    const nextStar = !Boolean(existing?.is_starred);
    const modality = normalizeModality(model.modality);
    const runtimeId = explicitCfg?.runtime_id || inferRuntimeId(model);
    const prefGpu =
      explicitCfg?.preferred_gpu ||
      model.vram_estimate?.recommended_gpu ||
      model.vram_summary?.recommended_gpu ||
      "L4";

    const rawScale = Number(explicitCfg?.lora_scale);
    const loraScale = Number.isFinite(rawScale) && rawScale > 0 ? rawScale : 0.85;
    const cfgObj =
      (explicitCfg?.config && typeof explicitCfg.config === "object" && explicitCfg.config) ||
      (explicitCfg?.config_json && typeof explicitCfg.config_json === "object" && explicitCfg.config_json) ||
      (existing?.config && typeof existing.config === "object" && existing.config) || {
        is_lora: Boolean(model.is_lora),
        url: model.url || null,
      };

    const payload = {
      source,
      repo_id: repoId,
      name: model.name || repoId,
      modality,
      runtime_id: runtimeId,
      variant_id: explicitCfg?.variant_id || model.selected_variant_id || null,
      preferred_gpu: prefGpu,
      precision: explicitCfg?.precision || model.precision || "auto",
      offload_mode: explicitCfg?.offload_mode || "auto",
      base_model_repo: explicitCfg?.base_model_repo || model.base_model_repo || null,
      lora_scale: loraScale,
      config: cfgObj,
      is_starred: nextStar,
    };

    try {
      await apiFetch("/admin/api/hub/bookmarks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      toast(nextStar ? `已收藏「${model.name || repoId}」` : `已取消收藏「${model.name || repoId}」`, "ok");
      await loadBookmarks(true);
    } catch (err) {
      toast(`保存收藏失败：${err.message}`, "err");
    }
  }

  async function openFromBookmark(bm) {
    const cfg =
      (bm.config && typeof bm.config === "object" && bm.config) ||
      (bm.config_json && typeof bm.config_json === "object" && bm.config_json) ||
      {};
    const seedModel = {
      source: bm.source || "huggingface",
      repo_id: bm.repo_id,
      name: bm.name || bm.repo_id,
      modality: normalizeModality(bm.modality),
      runtime_id: bm.runtime_id || undefined,
      selected_variant_id: bm.variant_id || null,
      precision: bm.precision || "auto",
      base_model_repo: bm.base_model_repo || null,
      is_lora: Boolean(cfg.is_lora || bm.base_model_repo),
      url: cfg.url || undefined,
      served_model_name: cfg.served_model_name || undefined,
    };
    const savedOverrides = {
      preferred_gpu: bm.preferred_gpu || null,
      precision: bm.precision || "auto",
      offload_mode: bm.offload_mode || "auto",
      variant_id: bm.variant_id || null,
      base_model_repo: bm.base_model_repo || "",
      lora_scale: bm.lora_scale ?? 0.85,
      context_length: cfg.context_length || null,
      max_resolution: cfg.max_resolution || null,
      max_frames: cfg.max_frames || null,
    };
    await openDeployForModel(seedModel, true, savedOverrides);
  }

  // ========================================================================
  // 2. DIRECT URL / REPO ID INSPECTOR
  // ========================================================================
  async function runDirectInspect(rawInput = null, forcedSource = null) {
    const inp = $("hubInspectInput");
    const errEl = $("hubInspectError");
    if (errEl) {
      errEl.textContent = "";
      errEl.classList.add("hidden");
    }

    const queryText = String(rawInput !== null ? rawInput : inp?.value || "").trim();
    if (!queryText) {
      if (errEl) {
        errEl.textContent = "请先粘贴 HuggingFace / ModelScope / Civitai / Ollama 链接或模型 ID。";
        errEl.classList.remove("hidden");
      }
      inp?.focus();
      return;
    }
    if (inp && rawInput !== null) inp.value = queryText;

    const srcChoice = forcedSource || $("hubInspectSource")?.value || "auto";
    const btn = $("btnHubInspect");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "解析中…";
    }

    try {
      const payload = {
        query_or_url: queryText,
      };
      if (srcChoice && srcChoice !== "auto") {
        payload.source = srcChoice;
      }

      const res = await apiFetch("/admin/api/hub/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (Array.isArray(res?.gpus) && res.gpus.length) {
        mh.gpus = res.gpus;
      }
      const model = res?.model || res;
      const estimate = res?.vram_estimate || model?.vram_estimate || null;
      if (!model || !(model.repo_id || model.name || model.id)) {
        throw new Error("未能从该链接或 ID 解析出有效模型元数据");
      }
      if (model.inspect_warning) {
        toast(`解析提示：${model.inspect_warning}`, "warn");
      }
      await openDeployForModel({ ...model, vram_estimate: estimate }, false);
    } catch (err) {
      const msg = err.message || "解析模型失败";
      if (errEl) {
        errEl.textContent = `解析失败：${msg}`;
        errEl.classList.remove("hidden");
      }
      toast(`解析模型失败：${msg}`, "err");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "解析并评估显存";
      }
    }
  }

  // ========================================================================
  // 3. INTERACTIVE VRAM ESTIMATION & ONE-CLICK DEPLOY MODAL (#modalHubDeploy)
  // ========================================================================
  function ensurePrecisionOptionExists(val) {
    const sel = $("hubPrecisionSelect");
    const v = String(val || "").toLowerCase();
    if (!sel || !v) return;
    if (![...sel.options].some((o) => o.value === v)) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = `${v}（变体量化）`;
      sel.appendChild(opt);
    }
  }

  function populatePrecisionOptions(modality, runtimeId, preferredVal = "auto") {
    const sel = $("hubPrecisionSelect");
    if (!sel) return;
    let key = "text_vllm";
    if (modality === "image") key = "image";
    else if (modality === "video") key = "video";
    else if (runtimeId === "hub-llm-ollama") key = "text_ollama";

    const opts = PRECISION_OPTIONS[key] || PRECISION_OPTIONS.text_vllm;
    sel.innerHTML = opts
      .map((o) => `<option value="${escapeHtml(o.val)}">${escapeHtml(o.label)}</option>`)
      .join("");

    const pref = String(preferredVal || "auto").toLowerCase();
    if (pref && pref !== "auto") {
      ensurePrecisionOptionExists(pref);
      sel.value = pref;
    } else {
      sel.value = "auto";
    }
  }

  function syncModalityControls(modality, runtimeId) {
    const mod = normalizeModality(modality);
    $("hubCapTextGroup")?.classList.toggle("hidden", mod !== "text");
    $("hubCapImageGroup")?.classList.toggle("hidden", mod !== "image");
    $("hubCapVideoGroup")?.classList.toggle("hidden", mod !== "video");

    const rtSel = $("hubRuntimeSelect");
    if (rtSel) {
      const isText = mod === "text";
      for (const opt of rtSel.options) {
        if (opt.value === "hub-llm-vllm" || opt.value === "hub-llm-ollama") {
          opt.disabled = !isText;
        } else if (opt.value === "hub-image-diffusers") {
          opt.disabled = mod !== "image";
        } else if (opt.value === "hub-video-diffusers") {
          opt.disabled = mod !== "video";
        }
      }
      if (runtimeId && [...rtSel.options].some((o) => o.value === runtimeId && !o.disabled)) {
        rtSel.value = runtimeId;
      } else {
        rtSel.value =
          mod === "video"
            ? "hub-video-diffusers"
            : mod === "image"
            ? "hub-image-diffusers"
            : "hub-llm-vllm";
      }
    }

    const badge = $("hubRuntimeBadge");
    if (badge) {
      const activeRt = $("hubRuntimeSelect")?.value || runtimeId;
      badge.textContent = `Engine: ${RUNTIME_META[activeRt] || activeRt}`;
    }
  }

  function getServedModelInputEl(modality) {
    const mod = normalizeModality(modality);
    if (mod === "image") return $("hubServedModelNameImg");
    if (mod === "video") return $("hubServedModelNameVid");
    return $("hubServedModelName");
  }

  function setServedModelInputs(val) {
    ["hubServedModelName", "hubServedModelNameImg", "hubServedModelNameVid"].forEach((id) => {
      if ($(id)) $(id).value = val || "";
    });
  }

  function populateAccountSelect() {
    const sel = $("hubDeployAccount");
    if (!sel) return;
    const accounts = getState?.()?.accounts || [];
    if (!accounts.length) {
      sel.innerHTML = `<option value="">默认本机 Colab CLI 凭证</option>`;
    } else {
      sel.innerHTML = accounts
        .map((a) => {
          const bal =
            a.balance_cu !== null && a.balance_cu !== undefined
              ? `${fmtNum(a.balance_cu, 1)} CU`
              : "余额未知";
          return `<option value="${escapeHtml(a.id)}" ${a.is_default ? "selected" : ""}>${escapeHtml(
            a.email || a.name
          )}（余额 ${bal}）</option>`;
        })
        .join("");
    }
    updateHubAccountConcurrencyHint();
  }

  function updateHubAccountConcurrencyHint() {
    const hint = $("hubAccountConcurrencyHint");
    const sel = $("hubDeployAccount");
    if (!hint || !sel) return;
    const accounts = getState?.()?.accounts || [];
    const acc = accounts.find((a) => a.id === sel.value);
    const active = Number(acc?.active_assignments || 0);
    if (active >= 1) {
      hint.textContent = `并发提示：当前账号已有 ${active} 台云端运行中 Colab 实例。Google Colab 常将单账号高阶 GPU 并发限制为 1 台（可能触发 HTTP 503），建议先停机旧实例或切换至第二个账号。`;
      hint.classList.remove("hidden");
    } else {
      hint.classList.add("hidden");
    }
  }

  function syncHubHighMemState() {
    const gpuId = String(mh.deploy.selectedGpu || "L4").toUpperCase();
    const matrix = normalizeGpuMatrix(mh.deploy.estimate?.gpu_matrix);
    const matrixRow = matrix.find((r) => r.gpu_id === gpuId);
    const meta = getGpuMeta(gpuId);
    const unsupported =
      (highMemUnsupportedGpus && highMemUnsupportedGpus.has(gpuId)) ||
      (matrixRow && matrixRow.supports_high_mem === false) ||
      meta.supports_high_mem === false;

    const chk = $("hubDeployHighMem");
    const row = $("hubDeployHighMemRow");
    const sw = $("hubDeployHighMemSwitch");
    const lbl = $("hubDeployHighMemLabel");
    const hint = $("hubDeployHighMemHint");
    if (!chk) return;

    if (unsupported) {
      chk.checked = false;
      chk.disabled = true;
      row?.classList.add("is-disabled");
      sw?.classList.add("is-disabled");
      if (lbl) lbl.textContent = "不可用";
      if (hint) {
        hint.textContent = `${gpuId} 仅提供单一高内存规格，Google Colab 后端拒绝 --high-mem（HTTP 400），已自动锁定禁用。`;
      }
    } else {
      chk.disabled = false;
      row?.classList.remove("is-disabled");
      sw?.classList.remove("is-disabled");
      if (lbl) lbl.textContent = chk.checked ? "已开启" : "关闭";
      if (hint) {
        hint.textContent = `${gpuId} 支持 --high-mem 扩展主机 RAM，适合 CPU Offload 或大模型权重加载。`;
      }
    }
  }

  function syncTokenProminence(model) {
    const row = $("hubDeployTokenRow");
    const lbl = $("hubDeployTokenLabel");
    const pill = $("hubTokenRequiredPill");
    const inp = $("hubDeployToken");
    const hint = $("hubDeployTokenHint");
    if (!row) return;

    const src = String(model?.source || "huggingface").toLowerCase();
    const gated = Boolean(model?.gated || model?.requires_token);
    const prominent = gated || src === "civitai" || src === "modelscope";
    row.classList.toggle("is-prominent", prominent);

    if (src === "civitai") {
      if (lbl) lbl.textContent = "Civitai API Key（可选 / 受限模型必填）";
      if (inp) inp.placeholder = "粘贴 Civitai API Key（部分 Checkpoint 需要登录下载）";
      if (hint) hint.textContent = "用于下载需要认证的 Civitai 权重，仅用于本次临时节点部署。";
    } else if (src === "modelscope") {
      if (lbl) lbl.textContent = "ModelScope 魔搭 SDK Token（可选 / 私有或受限仓库）";
      if (inp) inp.placeholder = "粘贴 ModelScope Access Token（公开仓库可留空）";
      if (hint) hint.textContent = "公开魔搭仓库可直接拉取；受限模型需填写个人 SDK Token。";
    } else if (src === "ollama") {
      if (lbl) lbl.textContent = "仓库访问 Token（Ollama 公开库通常无需填写）";
      if (inp) inp.placeholder = "留空即可直接 ollama pull";
      if (hint) hint.textContent = "Ollama 官方模型库免 Token 拉取。";
    } else {
      if (lbl) {
        lbl.textContent = gated
          ? "HuggingFace Token (HF_TOKEN · 受限模型必需)"
          : "HuggingFace Token (HF_TOKEN，可选)";
      }
      if (inp) {
        inp.placeholder = gated
          ? "hf_...（当前模型为 Gated 仓库，请填写已同意协议的 HF_TOKEN）"
          : "hf_...（用于受限模型或 Xet 加速下载）";
      }
      if (hint) {
        hint.textContent = gated
          ? "检测到该模型为 Hugging Face Gated 受限模型，未填写 HF_TOKEN 将导致拉取 401/403。"
          : "仅透传至当前临时节点权重拉取脚本，不落盘至配方市场。";
      }
    }

    if (pill) {
      if (gated) {
        pill.textContent = "受限模型 · 请填写 Token";
        pill.classList.remove("hidden");
      } else if (src === "civitai") {
        pill.textContent = "Civitai 建议填写 API Key";
        pill.classList.remove("hidden");
      } else {
        pill.classList.add("hidden");
      }
    }
  }

  // ========================================================================
  // 3B. GEN 1: VARIANT PICKER, COMPATIBILITY PRE-FLIGHT & LORA PAIRING
  // ========================================================================
  function renderVariantPicker() {
    const sec = $("hubVariantSection");
    const sel = $("hubVariantSelect");
    const pillsBox = $("hubVariantQuickPills");
    const sumEl = $("hubVariantSummary");
    if (!sec || !sel) return;

    const variants = Array.isArray(mh.deploy.variants) ? mh.deploy.variants : [];
    if (!variants.length) {
      sec.classList.add("hidden");
      return;
    }

    sec.classList.remove("hidden");
    const activeId =
      mh.deploy.selectedVariantId ||
      mh.deploy.model?.selected_variant_id ||
      (variants.find((v) => v.is_default) || variants[0])?.variant_id ||
      "";
    mh.deploy.selectedVariantId = activeId;

    const hasSizeInText = (txt) => /\b\d+(?:\.\d+)?\s*(?:gb|mb|kb|g)\b/i.test(String(txt || ""));

    sel.innerHTML = variants
      .map((v) => {
        const sizeStr =
          v.weight_gb && Number(v.weight_gb) > 0
            ? `${Number(v.weight_gb).toFixed(2)} GB`
            : fmtBytes(v.weight_bytes) || "-- GB";
        const fits = Array.isArray(v.fits_gpus) && v.fits_gpus.length
          ? `适配 ${v.fits_gpus.join("/")}`
          : v.recommended_gpu
          ? `推荐 ${v.recommended_gpu}`
          : "超单卡";
        const title = String(v.label || v.quant || v.filename || v.variant_id || "");
        const titleLower = title.toLowerCase();
        const parts = [title];
        if (sizeStr && !hasSizeInText(title)) {
          parts.push(sizeStr);
        }
        if (v.base_model && !titleLower.includes(String(v.base_model).toLowerCase())) {
          parts.push(String(v.base_model));
        }
        parts.push(fits);
        return `<option value="${escapeHtml(v.variant_id)}" ${
          v.variant_id === activeId ? "selected" : ""
        }>${escapeHtml(parts.join(" · "))}</option>`;
      })
      .join("");
    sel.value = activeId;

    const activeVar = variants.find((v) => v.variant_id === activeId) || variants[0];
    if (sumEl) {
      const sz =
        activeVar?.weight_gb && Number(activeVar.weight_gb) > 0
          ? `${Number(activeVar.weight_gb).toFixed(2)} GB`
          : fmtBytes(activeVar?.weight_bytes) || "";
      const activeTitle = String(activeVar?.quant || activeVar?.label || activeId || "");
      const szSuffix = sz && !hasSizeInText(activeTitle) ? ` (${sz})` : "";
      sumEl.textContent = `共 ${variants.length} 个变体 · 当前 ${activeTitle}${szSuffix}`;
    }

    if (pillsBox) {
      const quick = pickQuickVariants(variants, activeId);
      pillsBox.innerHTML = quick
        .map((v) => {
          const isAct = v.variant_id === activeId;
          const tag = v.quant ? String(v.quant).toUpperCase() : String(v.label || v.variant_id || "");
          const sz =
            v.weight_gb && Number(v.weight_gb) > 0
              ? `${Number(v.weight_gb).toFixed(1)}G`
              : fmtBytes(v.weight_bytes);
          const showSz = Boolean(sz && !hasSizeInText(tag));
          const minGpu = Array.isArray(v.fits_gpus) && v.fits_gpus.length ? `${v.fits_gpus[0]}+` : "";
          return `
            <button
              type="button"
              class="hub-variant-pill mono ${isAct ? "active" : ""}"
              data-hub-variant="${escapeHtml(v.variant_id)}"
              title="${escapeHtml(v.filename || v.label || v.variant_id)}"
            >
              <span>${escapeHtml(tag)}</span>
              ${showSz ? `<span class="hub-variant-pill-size">${escapeHtml(sz)}</span>` : ""}
              ${minGpu ? `<span class="tag-chip">${escapeHtml(minGpu)}</span>` : ""}
            </button>`;
        })
        .join("");

      pillsBox.querySelectorAll("[data-hub-variant]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const vid = btn.dataset.hubVariant;
          if (vid && vid !== mh.deploy.selectedVariantId) {
            selectVariant(vid);
          }
        });
      });
    }
  }

  async function selectVariant(variantId) {
    const model = mh.deploy.model;
    if (!model || !variantId) return;
    const vSeq = ++mh.deploy.variantSeq;
    mh.deploy.selectedVariantId = variantId;
    renderVariantPicker();

    const statusEl = $("hubEstimateStatus");
    if (statusEl) statusEl.textContent = "正在切换变体并重新评估显存…";

    const modality = normalizeModality(model.modality);
    const payload = {
      query_or_url: model.repo_id || model.url,
      repo_id: model.repo_id,
      source: model.source,
      variant_id: variantId,
      selected_gpu: mh.deploy.selectedGpu,
      gpu_tier: mh.deploy.selectedGpu,
      offload_mode: $("hubOffloadSelect")?.value || "auto",
    };
    const baseRepo = ($("hubLoraBaseRepo")?.value || "").trim();
    if (baseRepo) payload.base_model_repo = baseRepo;
    const tok = ($("hubDeployToken")?.value || "").trim();
    if (tok) payload.token = tok;
    if (modality === "text") {
      payload.context_length = parseInt($("hubMaxModelLen")?.value || "8192", 10) || 8192;
    } else if (modality === "image") {
      payload.max_resolution = parseInt($("hubImageMaxRes")?.value || "1024", 10) || 1024;
    } else if (modality === "video") {
      payload.max_resolution = parseInt($("hubVideoMaxRes")?.value || "720", 10) || 720;
      payload.max_frames = parseInt($("hubVideoMaxFrames")?.value || "49", 10) || 49;
    }

    try {
      const res = await apiFetch("/admin/api/hub/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (vSeq !== mh.deploy.variantSeq) return;

      const freshModel = res?.model || res;
      const freshEst = res?.vram_estimate || freshModel?.vram_estimate || null;
      if (freshModel) {
        const nextMod = normalizeModality(freshModel.modality || modality);
        const nextRt = inferRuntimeId(freshModel);
        mh.deploy.model = {
          ...mh.deploy.model,
          ...freshModel,
          modality: nextMod,
          runtime_id: nextRt,
        };
        if (Array.isArray(freshModel.variants) && freshModel.variants.length) {
          mh.deploy.variants = freshModel.variants;
        }
        mh.deploy.selectedVariantId = freshModel.selected_variant_id || variantId;
        if (Array.isArray(freshModel.suggested_base_models)) {
          mh.deploy.suggestedBaseModels = freshModel.suggested_base_models;
        }
        if (freshModel.precision && freshModel.precision !== "auto") {
          populatePrecisionOptions(nextMod, nextRt, freshModel.precision);
        }
        if (!mh.deploy.servedNameTouched && (freshModel.served_model_name || freshModel.repo_id)) {
          setServedModelInputs(freshModel.served_model_name || freshModel.repo_id);
        }
        if (!mh.deploy.nodeNameTouched && $("hubDeployNodeName")) {
          $("hubDeployNodeName").value = slugifyHubNodeName(
            freshModel.repo_id || freshModel.name,
            mh.deploy.selectedGpu
          );
        }
      }
      if (freshEst) {
        mh.deploy.estimate = freshEst;
        mh.deploy.compatibility =
          freshEst.compatibility || res?.compatibility || freshModel?.compatibility || null;
        mh.deploy.resourcePlan =
          res?.resource_plan || freshEst.resource_plan || freshModel?.resource_plan || null;
        if (Array.isArray(freshEst.suggested_base_models) && freshEst.suggested_base_models.length) {
          mh.deploy.suggestedBaseModels = freshEst.suggested_base_models;
        }
      }
      mh.deploy.guardrail = null;

      renderModalHeader(mh.deploy.model);
      syncModalStarButton();
      renderVariantPicker();
      renderLoraPairingPanel();
      syncTokenProminence(mh.deploy.model);
      syncHubHighMemState();
      renderVramAssessment();

      const activeVar = mh.deploy.variants.find((v) => v.variant_id === mh.deploy.selectedVariantId);
      const toastName = String(activeVar?.label || activeVar?.quant || variantId || "");
      const hasSz = /\b\d+(?:\.\d+)?\s*(?:gb|mb|kb|g)\b/i.test(toastName);
      const sz = !hasSz && activeVar?.weight_gb ? ` (${Number(activeVar.weight_gb).toFixed(2)} GB)` : "";
      if (statusEl) statusEl.textContent = "变体显存评估已更新";
      toast(`已切换至变体 ${toastName}${sz}`, "ok");
    } catch (err) {
      if (vSeq !== mh.deploy.variantSeq) return;
      if (statusEl) statusEl.textContent = `切换变体失败: ${err.message}`;
      toast(`切换变体失败：${err.message}`, "err");
    }
  }

  function renderLoraPairingPanel() {
    const sec = $("hubLoraPairingSection");
    const chipsBox = $("hubLoraSuggestedChips");
    const inp = $("hubLoraBaseRepo");
    const pill = $("hubLoraRequiredPill");
    if (!sec) return;

    const isLora = Boolean(mh.deploy.model?.is_lora);
    if (!isLora) {
      sec.classList.add("hidden");
      return;
    }

    sec.classList.remove("hidden");
    const currentBase = (inp?.value || "").trim();
    sec.classList.toggle("is-missing", !currentBase);

    if (pill) {
      if (currentBase) {
        pill.textContent = "已配对底座";
        pill.className = "status-pill pill-online mono";
      } else {
        pill.textContent = "必选底座";
        pill.className = "status-pill pill-error mono";
      }
    }

    const suggestions =
      (Array.isArray(mh.deploy.suggestedBaseModels) && mh.deploy.suggestedBaseModels.length
        ? mh.deploy.suggestedBaseModels
        : mh.deploy.compatibility?.suggested_base_models ||
          mh.deploy.estimate?.suggested_base_models ||
          mh.deploy.model?.suggested_base_models) || [];

    if (chipsBox) {
      if (!suggestions.length) {
        chipsBox.innerHTML = `<div class="field-hint">请在下框输入兼容该 LoRA 的基础模型 Repo ID（如 <code>stabilityai/stable-diffusion-xl-base-1.0</code>）。</div>`;
      } else {
        chipsBox.innerHTML = suggestions
          .map((item) => {
            const active = currentBase && currentBase === item.repo_id;
            return `
              <button
                type="button"
                class="hub-lora-chip ${active ? "active" : ""}"
                data-lora-base="${escapeHtml(item.repo_id)}"
              >
                <span class="hub-lora-chip-name">${escapeHtml(item.name || item.repo_id)}</span>
                <span class="hub-lora-chip-meta mono">${escapeHtml(item.base_family || "Base")} · ~${escapeHtml(item.approx_gb || "--")}GB${item.gated ? " · 需 Token" : ""}</span>
              </button>`;
          })
          .join("");

        chipsBox.querySelectorAll("[data-lora-base]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const repo = btn.dataset.loraBase || "";
            if (inp) inp.value = repo;
            if (mh.deploy.model) mh.deploy.model.base_model_repo = repo;
            renderLoraPairingPanel();
            runLiveEstimate();
            toast(`已配对 LoRA 底座模型：${repo}`, "ok");
          });
        });
      }
    }
  }

  function renderCompatibilityPanel() {
    const panel = $("hubCompatPanel");
    const pill = $("hubCompatLevelPill");
    const listEl = $("hubCompatChecksList");
    if (!panel || !listEl) return;

    const compat =
      mh.deploy.compatibility ||
      mh.deploy.estimate?.compatibility ||
      mh.deploy.model?.compatibility ||
      null;
    const checks = Array.isArray(compat?.checks) ? compat.checks : [];

    if (!checks.length) {
      panel.classList.add("hidden");
      return;
    }

    panel.classList.remove("hidden");
    const level = String(compat.level || "compatible").toLowerCase();
    const lvInfo = COMPAT_LEVEL_META[level] || COMPAT_LEVEL_META.compatible;
    if (pill) {
      pill.textContent = lvInfo.label;
      pill.className = `status-pill ${lvInfo.cls} mono`;
    }

    listEl.innerHTML = checks
      .map((chk, idx) => {
        const st = String(chk.status || "pass").toLowerCase();
        const stInfo = CHECK_STATUS_META[st] || CHECK_STATUS_META.pass;
        const hasFix = Boolean(chk.fix_action && st !== "pass");
        const fixLabel = hasFix ? formatFixActionLabel(chk.fix_action) : "";
        return `
          <div class="hub-compat-row st-${escapeHtml(st)}" data-compat-code="${escapeHtml(chk.code || "")}">
            <div class="hub-compat-row-main">
              <div class="hub-compat-row-top">
                <span class="status-pill ${stInfo.cls}">${escapeHtml(stInfo.label)}</span>
                <span class="hub-compat-row-title">${escapeHtml(chk.title || chk.code || "兼容性检查")}</span>
              </div>
              ${chk.detail ? `<div class="hub-compat-row-detail">${escapeHtml(chk.detail)}</div>` : ""}
              ${chk.fix_hint && st !== "pass" ? `<div class="hub-compat-row-hint">建议：${escapeHtml(chk.fix_hint)}</div>` : ""}
            </div>
            ${
              hasFix
                ? `<button type="button" class="btn btn-xs ${st === "fail" ? "btn-primary" : "btn-secondary"} hub-compat-fix-btn" data-compat-fix-idx="${idx}">${escapeHtml(fixLabel)}</button>`
                : ""
            }
          </div>`;
      })
      .join("");

    listEl.querySelectorAll("[data-compat-fix-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const chk = checks[Number(btn.dataset.compatFixIdx)];
        if (chk?.fix_action) applyCompatibilityFix(chk.fix_action);
      });
    });
  }

  function applyCompatibilityFix(action) {
    if (!action || typeof action !== "object") return;
    let shouldReestimate = false;

    if (action.precision) {
      const targetPrec = String(action.precision).toLowerCase();
      ensurePrecisionOptionExists(targetPrec);
      if ($("hubPrecisionSelect")) {
        $("hubPrecisionSelect").value = targetPrec;
        shouldReestimate = true;
      }
    }

    if (action.gpu_tier) {
      mh.deploy.selectedGpu = String(action.gpu_tier).toUpperCase();
      if (!mh.deploy.nodeNameTouched && $("hubDeployNodeName") && mh.deploy.model) {
        $("hubDeployNodeName").value = slugifyHubNodeName(
          mh.deploy.model.repo_id || mh.deploy.model.name,
          mh.deploy.selectedGpu
        );
      }
      syncHubHighMemState();
      shouldReestimate = true;
    }

    if (action.offload_mode && $("hubOffloadSelect")) {
      $("hubOffloadSelect").value = String(action.offload_mode).toLowerCase();
      shouldReestimate = true;
    }

    if (action.base_model_repo) {
      if ($("hubLoraBaseRepo")) $("hubLoraBaseRepo").value = action.base_model_repo;
      if (mh.deploy.model) mh.deploy.model.base_model_repo = action.base_model_repo;
      renderLoraPairingPanel();
      shouldReestimate = true;
    }

    if (action.focus === "token") {
      const row = $("hubDeployTokenRow");
      const inp = $("hubDeployToken");
      row?.scrollIntoView({ behavior: "smooth", block: "center" });
      row?.classList.add("is-pulse");
      setTimeout(() => row?.classList.remove("is-pulse"), 1400);
      setTimeout(() => inp?.focus(), 180);
      toast("请在下方输入对应的仓库访问 Token / API Key", "info");
    }

    if (shouldReestimate) {
      mh.deploy.guardrail = null;
      renderVramAssessment();
      runLiveEstimate();
      toast("已应用兼容性一键修复，正在重新评估显存…", "ok");
    }
  }

  function readCurrentEstimateInputs() {
    const model = mh.deploy.model || {};
    const modality = normalizeModality(model.modality);
    const runtimeId = $("hubRuntimeSelect")?.value || inferRuntimeId(model);
    const precision = $("hubPrecisionSelect")?.value || "auto";
    const offloadMode = $("hubOffloadSelect")?.value || "auto";
    const baseRepo = ($("hubLoraBaseRepo")?.value || "").trim() || model.base_model_repo || "";

    const payload = {
      modality,
      source: model.source || "huggingface",
      repo_id: model.repo_id || model.id || "",
      name: model.name || model.repo_id || "",
      runtime_id: runtimeId,
      selected_gpu: mh.deploy.selectedGpu,
      gpu_tier: mh.deploy.selectedGpu,
      precision,
      offload_mode: offloadMode,
      gated: Boolean(model.gated),
      requires_token: Boolean(model.requires_token),
      has_token: Boolean(($("hubDeployToken")?.value || "").trim()),
      is_lora: Boolean(model.is_lora),
    };

    if (precision !== "auto") {
      payload.quantization = precision;
    }
    if (mh.deploy.selectedVariantId) {
      payload.variant_id = mh.deploy.selectedVariantId;
    }
    if (model.base_model) {
      payload.base_model = model.base_model;
    }
    if (baseRepo) {
      payload.base_model_repo = baseRepo;
    }
    if (model.is_lora) {
      const sc = parseFloat($("hubLoraScale")?.value || "0.85");
      payload.lora_scale = Number.isFinite(sc) ? sc : 0.85;
    }
    if (model.weight_bytes && Number(model.weight_bytes) > 0) {
      payload.weight_bytes = Math.round(Number(model.weight_bytes));
    }
    if (model.param_billions && Number(model.param_billions) > 0) {
      payload.param_billions = Number(model.param_billions);
    }
    if (model.architecture) {
      payload.architecture = model.architecture;
    }

    if (modality === "text") {
      payload.context_length = parseInt($("hubMaxModelLen")?.value || "8192", 10) || 8192;
    } else if (modality === "image") {
      payload.max_resolution = parseInt($("hubImageMaxRes")?.value || "1024", 10) || 1024;
    } else if (modality === "video") {
      payload.max_resolution = parseInt($("hubVideoMaxRes")?.value || "720", 10) || 720;
      payload.max_frames = parseInt($("hubVideoMaxFrames")?.value || "49", 10) || 49;
    }

    return payload;
  }

  function renderModalHeader(model) {
    const modality = normalizeModality(model.modality);
    const runtimeId = $("hubRuntimeSelect")?.value || inferRuntimeId(model);
    const srcKey = String(model.source || "huggingface").toLowerCase();
    const srcInfo = SOURCE_META[srcKey] || { label: srcKey, cls: "" };
    const modInfo = MODALITY_META[modality] || MODALITY_META.text;
    const needsToken = Boolean(model.gated || model.requires_token);

    if ($("hubDeployTitle")) {
      $("hubDeployTitle").textContent = model.name || model.repo_id || "模型显存评估与部署";
    }
    if ($("hubDeployBadges")) {
      $("hubDeployBadges").innerHTML = [
        `<span class="hub-source-pill ${srcInfo.cls}">${escapeHtml(srcInfo.label)}</span>`,
        `<span class="status-pill ${modInfo.cls}">${escapeHtml(modInfo.label)}</span>`,
        `<span class="tag-chip">${escapeHtml(RUNTIME_META[runtimeId] || runtimeId)}</span>`,
        model.is_gguf ? `<span class="tag-chip">GGUF</span>` : "",
        model.is_lora ? `<span class="tag-chip tag-wake">LoRA</span>` : "",
        needsToken ? `<span class="status-pill pill-busy">需 Token</span>` : "",
      ].filter(Boolean).join("");
    }
    const sizeBits = [];
    if (model.repo_id) sizeBits.push(model.repo_id);
    if (model.param_billions) sizeBits.push(`${Number(model.param_billions)}B`);
    const wb =
      model.weight_gb && Number(model.weight_gb) > 0
        ? `${Number(model.weight_gb).toFixed(2)} GB`
        : fmtBytes(model.weight_bytes);
    if (wb) sizeBits.push(`权重 ${wb}`);
    if (model.base_model) sizeBits.push(`底座 ${model.base_model}`);
    if ($("hubDeploySub")) {
      $("hubDeploySub").textContent = sizeBits.join(" · ") || "--";
    }
  }

  async function openDeployForModel(model, fetchFullInspect = false, savedOverrides = null) {
    if (ensureAccountsLoaded) {
      try { await ensureAccountsLoaded(); } catch (_) {}
    }

    const modality = normalizeModality(model.modality);
    const runtimeId = inferRuntimeId(model);

    mh.deploy.model = { ...model, modality, runtime_id: runtimeId };
    mh.deploy.estimate = model.vram_estimate || null;
    mh.deploy.guardrail = null;
    mh.deploy.compatibility =
      model.compatibility || model.vram_estimate?.compatibility || null;
    mh.deploy.resourcePlan =
      model.resource_plan || model.vram_estimate?.resource_plan || null;
    mh.deploy.variants = Array.isArray(model.variants) ? model.variants : [];
    mh.deploy.selectedVariantId =
      savedOverrides?.variant_id || model.selected_variant_id || null;
    mh.deploy.suggestedBaseModels = Array.isArray(model.suggested_base_models)
      ? model.suggested_base_models
      : Array.isArray(model.vram_estimate?.suggested_base_models)
      ? model.vram_estimate.suggested_base_models
      : [];
    mh.deploy.preserveSavedConfig = Boolean(savedOverrides);
    mh.deploy.nodeNameTouched = false;
    mh.deploy.servedNameTouched = false;
    mh.deploy.submitting = false;

    const recGpu =
      savedOverrides?.preferred_gpu ||
      mh.deploy.estimate?.recommended_gpu ||
      model.vram_summary?.recommended_gpu ||
      (mh.fitsGpu || (modality === "video" ? "A100" : "L4"));
    mh.deploy.selectedGpu = GPU_ORDER.includes(String(recGpu).toUpperCase())
      ? String(recGpu).toUpperCase()
      : "L4";

    // Reset controls
    populateAccountSelect();
    syncModalityControls(modality, runtimeId);
    populatePrecisionOptions(
      modality,
      runtimeId,
      savedOverrides?.precision || model.precision || "auto"
    );
    if ($("hubOffloadSelect")) $("hubOffloadSelect").value = savedOverrides?.offload_mode || "auto";
    if ($("hubMaxModelLen")) $("hubMaxModelLen").value = String(savedOverrides?.context_length || "8192");
    if ($("hubImageMaxRes")) $("hubImageMaxRes").value = String(savedOverrides?.max_resolution || "1024");
    if ($("hubVideoMaxRes")) $("hubVideoMaxRes").value = String(savedOverrides?.max_resolution || "720");
    if ($("hubVideoMaxFrames")) $("hubVideoMaxFrames").value = String(savedOverrides?.max_frames || "49");

    const servedVal = model.served_model_name || model.repo_id || model.name || "";
    setServedModelInputs(servedVal);

    if ($("hubDeployNodeName")) {
      $("hubDeployNodeName").value = slugifyHubNodeName(model.repo_id || model.name, mh.deploy.selectedGpu);
    }

    const defIdle = getState?.()?.settings?.default_auto_idle_minutes;
    if (defIdle !== undefined && $("hubDeployAutoIdle")) {
      const val = String(defIdle);
      if ([...$("hubDeployAutoIdle").options].some((o) => o.value === val)) {
        $("hubDeployAutoIdle").value = val;
      }
    }

    if ($("hubLoraBaseRepo")) {
      $("hubLoraBaseRepo").value = savedOverrides?.base_model_repo || model.base_model_repo || "";
    }
    const initScale = Number(savedOverrides?.lora_scale ?? 0.85);
    const scaleStr = Number.isFinite(initScale) ? initScale.toFixed(2) : "0.85";
    if ($("hubLoraScale")) $("hubLoraScale").value = scaleStr;
    if ($("hubLoraScaleVal")) $("hubLoraScaleVal").textContent = scaleStr;

    if ($("hubDeployToken")) $("hubDeployToken").value = "";
    if ($("hubDeployAutoFallback")) $("hubDeployAutoFallback").checked = true;
    if ($("hubDeployAutoFallbackLabel")) $("hubDeployAutoFallbackLabel").textContent = "已开启";
    if ($("hubDeployQueueWait")) $("hubDeployQueueWait").value = "0";
    if ($("hubDeployDriveCache")) $("hubDeployDriveCache").checked = false;
    if ($("hubDeployDriveCacheLabel")) $("hubDeployDriveCacheLabel").textContent = "关闭";
    if ($("hubDeployHighMem")) $("hubDeployHighMem").checked = false;
    if ($("hubAllowVramOverflow")) $("hubAllowVramOverflow").checked = false;
    if ($("hubExpertOverrideDetails")) $("hubExpertOverrideDetails").open = false;

    renderModalHeader(mh.deploy.model);
    syncModalStarButton();
    renderVariantPicker();
    renderLoraPairingPanel();
    syncTokenProminence(mh.deploy.model);
    syncHubHighMemState();
    renderVramAssessment();
    openModal("modalHubDeploy");

    if (fetchFullInspect && model.repo_id) {
      await hydrateInspectAndEstimate();
    } else {
      await runLiveEstimate();
    }
  }

  async function hydrateInspectAndEstimate() {
    const model = mh.deploy.model;
    if (!model) return;
    const statusEl = $("hubEstimateStatus");
    if (statusEl) statusEl.textContent = "正在拉取源站精确权重与变体列表…";

    try {
      const inspectPayload = {
        query_or_url: model.repo_id || model.url,
        repo_id: model.repo_id,
        source: model.source,
        selected_gpu: mh.deploy.selectedGpu,
      };
      if (mh.deploy.selectedVariantId) inspectPayload.variant_id = mh.deploy.selectedVariantId;
      const baseRepoVal = ($("hubLoraBaseRepo")?.value || "").trim();
      if (baseRepoVal) inspectPayload.base_model_repo = baseRepoVal;

      const res = await apiFetch("/admin/api/hub/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(inspectPayload),
      });
      if (Array.isArray(res?.gpus) && res.gpus.length) {
        mh.gpus = res.gpus;
      }
      if (res?.bookmark && res.bookmark.id) {
        const idx = mh.bookmarks.findIndex((b) => String(b.id) === String(res.bookmark.id));
        if (idx >= 0) mh.bookmarks[idx] = res.bookmark;
        else mh.bookmarks.unshift(res.bookmark);
      }
      const freshModel = res?.model || null;
      const freshEst = res?.vram_estimate || freshModel?.vram_estimate || null;
      if (freshModel && mh.deploy.model?.repo_id === model.repo_id) {
        const nextMod = normalizeModality(freshModel.modality || mh.deploy.model.modality);
        const nextRt = inferRuntimeId(freshModel);
        mh.deploy.model = {
          ...mh.deploy.model,
          ...freshModel,
          repo_id: freshModel.repo_id || mh.deploy.model.repo_id,
          modality: nextMod,
          runtime_id: nextRt,
        };
        const nextVariants = Array.isArray(res?.variants)
          ? res.variants
          : Array.isArray(freshModel.variants)
          ? freshModel.variants
          : null;
        if (nextVariants) {
          mh.deploy.variants = nextVariants;
        }
        mh.deploy.selectedVariantId =
          res?.selected_variant_id ||
          freshModel.selected_variant_id ||
          mh.deploy.selectedVariantId;
        const nextSugBases = Array.isArray(res?.suggested_base_models)
          ? res.suggested_base_models
          : Array.isArray(freshModel.suggested_base_models)
          ? freshModel.suggested_base_models
          : null;
        if (nextSugBases) {
          mh.deploy.suggestedBaseModels = nextSugBases;
        }
        if (freshModel.base_model_repo && $("hubLoraBaseRepo") && !$("hubLoraBaseRepo").value.trim()) {
          $("hubLoraBaseRepo").value = freshModel.base_model_repo;
        }
        syncModalityControls(nextMod, nextRt);
        if (!mh.deploy.preserveSavedConfig) {
          populatePrecisionOptions(nextMod, nextRt, freshModel.precision || $("hubPrecisionSelect")?.value || "auto");
        }
        renderModalHeader(mh.deploy.model);
        syncModalStarButton();
        renderVariantPicker();
        renderLoraPairingPanel();
        syncTokenProminence(mh.deploy.model);
      }
      if (freshEst) {
        mh.deploy.estimate = freshEst;
        mh.deploy.compatibility =
          freshEst.compatibility || res?.compatibility || freshModel?.compatibility || null;
        mh.deploy.resourcePlan =
          res?.resource_plan || freshEst.resource_plan || freshModel?.resource_plan || null;
        if (Array.isArray(freshEst.suggested_base_models) && freshEst.suggested_base_models.length) {
          mh.deploy.suggestedBaseModels = freshEst.suggested_base_models;
          renderLoraPairingPanel();
        }
        if (
          !mh.deploy.preserveSavedConfig &&
          freshEst.recommended_gpu &&
          GPU_ORDER.includes(String(freshEst.recommended_gpu).toUpperCase())
        ) {
          mh.deploy.selectedGpu = String(freshEst.recommended_gpu).toUpperCase();
          if (!mh.deploy.nodeNameTouched && $("hubDeployNodeName")) {
            $("hubDeployNodeName").value = slugifyHubNodeName(
              mh.deploy.model.repo_id || mh.deploy.model.name,
              mh.deploy.selectedGpu
            );
          }
          syncHubHighMemState();
        }
        renderVramAssessment();
      }
    } catch (_) {
      // Fall through cleanly to /estimate with card metadata
    }
    await runLiveEstimate();
  }

  function scheduleEstimate(delayMs = 180) {
    if (mh.deploy.estimateTimer) clearTimeout(mh.deploy.estimateTimer);
    mh.deploy.estimateTimer = setTimeout(() => {
      mh.deploy.estimateTimer = null;
      runLiveEstimate();
    }, delayMs);
  }

  async function runLiveEstimate() {
    if (!mh.deploy.model) return;
    const seq = ++mh.deploy.estimateSeq;
    mh.deploy.estimating = true;
    const statusEl = $("hubEstimateStatus");
    if (statusEl) statusEl.textContent = "实时评估显存与兼容性中…";

    try {
      const payload = readCurrentEstimateInputs();
      const res = await apiFetch("/admin/api/hub/estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (seq !== mh.deploy.estimateSeq) return;
      mh.deploy.estimate = res?.vram_estimate || res;
      mh.deploy.guardrail = res?.guardrail || null;
      mh.deploy.compatibility =
        res?.compatibility || mh.deploy.estimate?.compatibility || mh.deploy.compatibility;
      mh.deploy.resourcePlan =
        res?.resource_plan || mh.deploy.estimate?.resource_plan || mh.deploy.resourcePlan;
      const sugBases =
        res?.suggested_base_models ||
        mh.deploy.compatibility?.suggested_base_models ||
        mh.deploy.estimate?.suggested_base_models;
      if (Array.isArray(sugBases) && sugBases.length) {
        mh.deploy.suggestedBaseModels = sugBases;
      }
      const basis = BASIS_LABELS[mh.deploy.estimate?.estimation_basis] || "实时估算";
      if (statusEl) statusEl.textContent = `已同步 · 依据：${basis}`;
      syncHubHighMemState();
      renderLoraPairingPanel();
      renderVramAssessment();
    } catch (err) {
      if (seq !== mh.deploy.estimateSeq) return;
      if (statusEl) statusEl.textContent = `评估异常: ${err.message}`;
    } finally {
      if (seq === mh.deploy.estimateSeq) mh.deploy.estimating = false;
    }
  }

  function renderResourcePlan() {
    const panel = $("hubResourcePlanPanel");
    if (!panel) return;
    const rp =
      mh.deploy.resourcePlan ||
      mh.deploy.estimate?.resource_plan ||
      mh.deploy.model?.resource_plan ||
      null;
    if (!rp || typeof rp !== "object") {
      panel.classList.add("hidden");
      return;
    }

    panel.classList.remove("hidden");
    const diskReq = Number(rp.disk_required_gb || 0);
    const diskUsable = Number(rp.colab_disk_usable_gb || 195);
    const diskPct = Number.isFinite(Number(rp.disk_utilization_pct))
      ? Number(rp.disk_utilization_pct)
      : diskUsable > 0
      ? (diskReq / diskUsable) * 100
      : 0;
    const diskSt = String(rp.disk_status || "safe").toLowerCase();
    const diskInfo = DISK_STATUS_META[diskSt] || DISK_STATUS_META.safe;

    if ($("hubRpDiskStatus")) {
      $("hubRpDiskStatus").textContent = diskInfo.label;
      $("hubRpDiskStatus").className = `status-pill ${diskInfo.cls} mono`;
    }
    if ($("hubRpDiskText")) {
      $("hubRpDiskText").textContent = `${diskReq.toFixed(1)} / ${diskUsable.toFixed(0)} GB (${Math.round(diskPct)}%)`;
    }
    if ($("hubRpDiskBar")) {
      $("hubRpDiskBar").style.width = `${Math.max(0, Math.min(100, Math.round(diskPct)))}%`;
      $("hubRpDiskBar").className = `hub-vram-bar-fill st-${diskSt}`;
    }

    if ($("hubRpColdStart")) {
      $("hubRpColdStart").textContent = `~${Number(rp.estimated_cold_start_min || 0).toFixed(1)} 分钟`;
    }
    if ($("hubRpDownloadSub")) {
      const dlSec = fmtDurationSec(rp.estimated_download_sec);
      const mbps = Math.round(Number(rp.download_mb_per_sec || 100));
      $("hubRpDownloadSub").textContent = `权重拉取约 ${dlSec} (${mbps} MB/s)`;
    }

    if ($("hubRpCuCost")) {
      const rate = Number(rp.estimated_cu_per_hour ?? rp.cu_per_hr ?? 0);
      $("hubRpCuCost").textContent = `${rate.toFixed(1)} CU/hr (${rp.target_gpu || mh.deploy.selectedGpu})`;
    }
    if ($("hubRpCuBreakdown")) {
      const cs = Number(rp.estimated_cu_cold_start || 0).toFixed(2);
      const t10 = Number(rp.estimated_cu_per_10min || 0).toFixed(2);
      $("hubRpCuBreakdown").textContent = `冷启 ~${cs} CU · 10分钟 ~${t10} CU`;
    }
  }

  function renderVramAssessment() {
    const est = mh.deploy.estimate;
    const guard = mh.deploy.guardrail;
    const selGpu = String(mh.deploy.selectedGpu || "L4").toUpperCase();
    const matrix = normalizeGpuMatrix(est?.gpu_matrix);
    const selRow =
      matrix.find((r) => r.gpu_id === selGpu) ||
      (est?.selected_assessment && typeof est.selected_assessment === "object"
        ? est.selected_assessment
        : null);
    const gpuMeta = getGpuMeta(selGpu);
    const activeCuRate = selRow?.estimated_cu_per_hr ?? gpuMeta.estimated_cu_per_hr;
    const activeVramGb = selRow?.vram_gb ?? gpuMeta.vram_gb;

    // 1) Top 4-Stat Breakdown Strip
    const weightsGb = est?.weights_gb;
    const runtimeExtraGb =
      Number(est?.kv_or_activation_gb || 0) + Number(est?.overhead_gb || 0);
    const effGb = selRow?.estimated_vram_gb ?? est?.effective_vram_gb ?? est?.total_full_gb;
    const fullGb = est?.total_full_gb;
    const offloadGb = est?.total_offload_gb;

    if ($("hubStatWeights")) {
      $("hubStatWeights").textContent =
        weightsGb !== undefined
          ? `${fmtGb(weightsGb)} (${String(est?.precision_effective || $("hubPrecisionSelect")?.value || "auto").toUpperCase()})`
          : "-- GB";
    }
    if ($("hubStatRuntime")) {
      $("hubStatRuntime").textContent = est ? fmtGb(runtimeExtraGb) : "-- GB";
    }
    if ($("hubStatEffective")) {
      let effText = est ? fmtGb(effGb) : "-- GB";
      if (
        Number.isFinite(Number(fullGb)) &&
        Number.isFinite(Number(offloadGb)) &&
        Math.abs(Number(fullGb) - Number(offloadGb)) >= 0.8
      ) {
        effText = `${Number(effGb).toFixed(1)} GB (Full ${Number(fullGb).toFixed(1)} / Offload ${Number(offloadGb).toFixed(1)})`;
      }
      $("hubStatEffective").textContent = effText;
      $("hubStatEffective").title = effText;
    }
    if ($("hubStatDiskRec")) {
      const disk = est?.disk_required_gb ? `磁盘 ~${Number(est.disk_required_gb).toFixed(0)}GB` : "磁盘 --";
      const rec = est?.recommended_gpu ? `推荐 ${est.recommended_gpu}` : "超单卡";
      $("hubStatDiskRec").textContent = est ? `${disk} · ${rec}` : "--";
    }

    // 1B) Gen 2 Resource Plan Strip (Disk · Cold-Start ETA · CU Cost)
    renderResourcePlan();

    // 2) GPU Compatibility Matrix (5 Colab GPUs)
    const matrixBox = $("hubGpuMatrix");
    if (matrixBox) {
      const rows = matrix.length
        ? matrix
        : GPU_ORDER.map((gid) => {
            const m = getGpuMeta(gid);
            return {
              gpu_id: gid,
              vram_gb: m.vram_gb,
              usable_vram_gb: m.usable_vram_gb,
              estimated_cu_per_hr: m.estimated_cu_per_hr,
              utilization_pct: 0,
              headroom_gb: m.usable_vram_gb,
              status: "safe",
              can_deploy: true,
              estimated_vram_gb: null,
            };
          });

      const recGpu = String(est?.recommended_gpu || "").toUpperCase();
      matrixBox.innerHTML = rows
        .map((row) => {
          const gid = String(row.gpu_id).toUpperCase();
          const meta = getGpuMeta(gid);
          const status = String(row.status || "safe").toLowerCase();
          const stInfo = GPU_STATUS_META[status] || GPU_STATUS_META.safe;
          const usable = Number(row.usable_vram_gb || meta.usable_vram_gb || meta.vram_gb || 24);
          const reqVram = Number(
            row.estimated_vram_gb ?? row.effective_vram_gb ?? effGb ?? 0
          );
          const utilPct = Number.isFinite(Number(row.utilization_pct))
            ? Number(row.utilization_pct)
            : usable > 0
            ? (reqVram / usable) * 100
            : 0;
          const barWidth = Math.max(0, Math.min(100, Math.round(utilPct)));
          const headroomGb = Number.isFinite(Number(row.headroom_gb))
            ? Number(row.headroom_gb)
            : usable - reqVram;
          const headroomPct = usable > 0 ? Math.round((headroomGb / usable) * 100) : 0;
          const cuRate = row.estimated_cu_per_hr ?? meta.estimated_cu_per_hr;
          const isSelected = gid === selGpu;
          const isRec = recGpu && gid === recGpu;
          const isBlocked = status === "blocked" || row.can_deploy === false;

          const usageLabel = est
            ? `${reqVram.toFixed(1)} / ${usable.toFixed(1)} GB`
            : `-- / ${usable.toFixed(0)} GB`;
          const headroomLabel = !est
            ? "等待评估"
            : headroomGb >= 0
            ? `余量 +${headroomGb.toFixed(1)} GB (${Math.max(0, headroomPct)}%)`
            : `超出 ${Math.abs(headroomGb).toFixed(1)} GB (${Math.round(utilPct)}%)`;

          return `
            <button
              type="button"
              class="hub-gpu-card ${isSelected ? "selected" : ""} ${isBlocked ? "is-blocked" : ""}"
              data-hub-gpu="${escapeHtml(gid)}"
              aria-pressed="${isSelected ? "true" : "false"}"
            >
              <div class="hub-gpu-head">
                <span class="hub-gpu-name">${escapeHtml(gid)}</span>
                <span class="hub-gpu-cap mono">${escapeHtml(row.vram_gb || meta.vram_gb)}GB</span>
              </div>
              <div class="hub-gpu-pill-row">
                <span class="status-pill ${stInfo.cls}">${escapeHtml(stInfo.label)}</span>
                ${isRec ? `<span class="gpu-rec-tag">推荐</span>` : ""}
              </div>
              <div class="hub-vram-bar-track">
                <div class="hub-vram-bar-fill st-${escapeHtml(status)}" style="width:${barWidth}%"></div>
              </div>
              <div class="hub-gpu-usage mono">${escapeHtml(usageLabel)}</div>
              <div class="hub-gpu-headroom mono">${escapeHtml(headroomLabel)}</div>
              <div class="hub-gpu-rate mono">~${fmtNum(cuRate, 1)} CU/hr</div>
            </button>`;
        })
        .join("");

      matrixBox.querySelectorAll("[data-hub-gpu]").forEach((card) => {
        card.addEventListener("click", () => {
          mh.deploy.selectedGpu = card.dataset.hubGpu;
          if (!mh.deploy.nodeNameTouched && $("hubDeployNodeName") && mh.deploy.model) {
            $("hubDeployNodeName").value = slugifyHubNodeName(
              mh.deploy.model.repo_id || mh.deploy.model.name,
              mh.deploy.selectedGpu
            );
          }
          mh.deploy.guardrail = null;
          syncHubHighMemState();
          renderVramAssessment();
          scheduleEstimate(80);
        });
      });
    }

    // 3) Evaluate selected GPU guardrail status
    const guardMatchesGpu =
      guard && String(guard.gpu_tier || "").toUpperCase() === selGpu;
    const selStatus = String(
      (guardMatchesGpu && guard.status) || selRow?.status || "safe"
    ).toLowerCase();
    const isBlocked = Boolean(
      est &&
        (selStatus === "blocked" ||
          selRow?.can_deploy === false ||
          (guardMatchesGpu && guard.ok === false))
    );
    const isCaution = Boolean(
      est &&
        !isBlocked &&
        (selStatus === "tight" ||
          selStatus === "offload_only" ||
          (est.warnings && est.warnings.length))
    );

    const banner = $("hubVramGuardBanner");
    const titleEl = $("hubVramGuardTitle");
    const msgEl = $("hubVramGuardMessage");
    const warnListEl = $("hubVramWarningsList");
    const btnRecGpu = $("btnHubSwitchRecGpu");
    const btnRecQuant = $("btnHubSwitchRecQuant");

    const recGpu = String(
      (guardMatchesGpu && guard.recommended_gpu) || est?.recommended_gpu || ""
    ).toUpperCase();
    const recQuant = String(
      (guardMatchesGpu && guard.recommended_quant) || est?.recommended_quant || ""
    ).toLowerCase();
    const recOffload =
      (guardMatchesGpu && guard.recommended_offload) ||
      selRow?.recommended_offload ||
      est?.offload_effective ||
      "";

    if (banner) {
      const isDiskBlocked =
        (guardMatchesGpu && guard.code === "disk_exceeded") ||
        (mh.deploy.resourcePlan?.disk_status || est?.resource_plan?.disk_status) === "blocked";
      if (isBlocked) {
        banner.classList.remove("hidden", "is-caution");
        if (titleEl) {
          titleEl.textContent = isDiskBlocked
            ? `磁盘容量拦截：Colab /content SSD 空间不足，无法安全下载`
            : `防 OOM 硬拦截：当前 ${selGpu} 显存不足，无法安全启动`;
        }
        if (msgEl) {
          msgEl.textContent =
            (guardMatchesGpu && guard.error) ||
            selRow?.reason ||
            `所选模型在当前精度下所需显存超出 ${selGpu} 可用容量，强行启动极易引发 CUDA OOM 并浪费 Compute Units。`;
        }
      } else if (isCaution) {
        banner.classList.remove("hidden");
        banner.classList.add("is-caution");
        if (titleEl) {
          titleEl.textContent =
            selStatus === "offload_only"
              ? `需要 CPU Offload：将在 ${selGpu} 上自动启用显存卸载保护`
              : `显存余量紧凑：已自动配置 ${selGpu} 防 OOM 限幅`;
        }
        if (msgEl) {
          msgEl.textContent =
            selRow?.reason ||
            "当前配置可运行但余量较紧，网关与远端 Worker 将强制限制分辨率/上下文长度以防 OOM。";
        }
      } else {
        banner.classList.add("hidden");
      }

      const warnings = Array.isArray(est?.warnings) ? est.warnings.filter(Boolean) : [];
      if (warnListEl) {
        if (warnings.length) {
          warnListEl.innerHTML = warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("");
          warnListEl.classList.remove("hidden");
        } else {
          warnListEl.innerHTML = "";
          warnListEl.classList.add("hidden");
        }
      }

      if (btnRecGpu) {
        const showGpuBtn = Boolean(recGpu && recGpu !== selGpu);
        btnRecGpu.classList.toggle("hidden", !showGpuBtn);
        if (showGpuBtn) btnRecGpu.textContent = `切换至推荐 GPU (${recGpu})`;
      }

      if (btnRecQuant) {
        const curPrec = ($("hubPrecisionSelect")?.value || "auto").toLowerCase();
        const curOff = ($("hubOffloadSelect")?.value || "auto").toLowerCase();
        const canSuggestQuant =
          isBlocked &&
          ((recQuant && recQuant !== curPrec) ||
            (recOffload && recOffload !== "none" && recOffload !== curOff) ||
            curPrec === "bf16" ||
            curPrec === "fp16" ||
            curPrec === "auto");
        btnRecQuant.classList.toggle("hidden", !canSuggestQuant);
        if (canSuggestQuant) {
          const hintTag = recQuant
            ? recQuant.toUpperCase()
            : recOffload && recOffload !== "none"
            ? `Offload:${recOffload}`
            : "INT4 / Offload";
          btnRecQuant.textContent = `切换至推荐量化或 Offload (${hintTag})`;
        }
      }
    }

    // 4) Compatibility Pre-Flight Panel (Gen 1)
    renderCompatibilityPanel();

    // 5) Safe Runtime Limits Preview Box
    const limitsBox = $("hubSafeLimitsBox");
    const limits =
      (guardMatchesGpu && guard.safe_limits) ||
      selRow?.safe_limits ||
      est?.safe_runtime_limits ||
      null;
    if (limitsBox) {
      if (limits && typeof limits === "object" && Object.keys(limits).length) {
        const kv = Object.entries(limits)
          .filter(([, v]) => v !== null && v !== undefined && v !== "")
          .map(([k, v]) => `${k}=${typeof v === "boolean" ? (v ? "true" : "false") : v}`);
        limitsBox.textContent = `自动防 OOM 限幅参数 (${selGpu}): ${kv.join(" · ")}`;
      } else {
        limitsBox.textContent = "自动防 OOM 运行参数将在评估后生成…";
      }
    }

    // 5b) Dynamic VRAM-Safe Auto-Fallback Chain Hint
    const fbHintEl = $("hubDeployAutoFallbackHint");
    const fbChk = $("hubDeployAutoFallback");
    const fbLbl = $("hubDeployAutoFallbackLabel");
    if (fbHintEl && matrix.length) {
      const availOrder = ["L4", "T4", "A100", "G4", "H100"];
      const statusMap = new Map();
      for (const r of matrix) {
        if (r && r.can_deploy) {
          const gid = String(r.gpu_id || r.gpu_tier || "").toUpperCase();
          if (gid) statusMap.set(gid, String(r.status || "safe").toLowerCase());
        }
      }
      const compatAlts = matrix
        .filter((r) => r && r.can_deploy)
        .map((r) => String(r.gpu_id || r.gpu_tier || "").toUpperCase())
        .filter((g) => g && g !== selGpu && g !== "CPU")
        .sort((a, b) => {
          const oa = statusMap.get(a) === "offload_only" ? 1 : 0;
          const ob = statusMap.get(b) === "offload_only" ? 1 : 0;
          if (oa !== ob) return oa - ob;
          const ia = availOrder.indexOf(a);
          const ib = availOrder.indexOf(b);
          return (ia >= 0 ? ia : 99) - (ib >= 0 ? ib : 99);
        })
        .slice(0, 3);
      if (compatAlts.length) {
        if (fbChk) {
          if (fbChk.disabled) fbChk.checked = true;
          fbChk.disabled = false;
        }
        if (fbLbl) fbLbl.textContent = fbChk?.checked ? "已开启" : "关闭";
        fbHintEl.textContent = `当 ${selGpu} 遇 Google 机房 503 满载时，自动按序轮询显存兼容备选 GPU：${compatAlts.join(" → ")}，并自动切换对应显存防 OOM 限幅。`;
      } else {
        if (fbChk) {
          fbChk.disabled = true;
          fbChk.checked = false;
        }
        if (fbLbl) fbLbl.textContent = "无备选";
        fbHintEl.textContent = `当前模型在当前精度下仅 ${selGpu} 可运行，无其他显存兼容备选 GPU；如遇 503 建议开启「自动抢卡排队」或切换量化。`;
      }
    }

    // 6) Footer Cost Estimate & Hard-Block Deploy Button State
    const allowOverride = Boolean($("hubAllowVramOverflow")?.checked);
    const missingLoraBase =
      Boolean(mh.deploy.model?.is_lora) && !($("hubLoraBaseRepo")?.value || "").trim();
    const deployBtn = $("btnHubConfirmDeploy");
    const verdictEl = $("hubDeployVramVerdict");
    const costEl = $("hubDeployCostEstimate");

    if (costEl) {
      costEl.textContent = `约 ${fmtNum(activeCuRate, 1)} CU/hr（${selGpu} ${activeVramGb}GB）`;
    }

    if (verdictEl) {
      if (missingLoraBase) {
        verdictEl.textContent = "LoRA 模型必须先配对底座模型 (base_model_repo) 后才可部署";
      } else if (!est) {
        verdictEl.textContent = "正在评估显存兼容性…";
      } else if (isBlocked && !allowOverride) {
        verdictEl.textContent = `${selGpu} 显存不足（已拦截 · 请切换 GPU/量化或勾选专家强制覆盖）`;
      } else if (isBlocked && allowOverride) {
        verdictEl.textContent = `${selGpu} 显存超限 · 专家强制覆盖已启用`;
      } else {
        const stInfo = GPU_STATUS_META[selStatus] || GPU_STATUS_META.safe;
        verdictEl.textContent = `${selGpu} 显存状态：${stInfo.label} · 直接创建临时节点`;
      }
    }

    if (deployBtn && !mh.deploy.submitting) {
      if (missingLoraBase) {
        deployBtn.disabled = true;
        deployBtn.className = "btn btn-primary";
        deployBtn.textContent = "请先配对 LoRA 底座模型";
      } else if (isBlocked && !allowOverride) {
        deployBtn.disabled = true;
        deployBtn.className = "btn btn-primary";
        deployBtn.textContent = "显存不足 · 已拦截部署";
      } else if (isBlocked && allowOverride) {
        deployBtn.disabled = false;
        deployBtn.className = "btn btn-danger";
        deployBtn.textContent = "强制一键部署（忽略显存告警）";
      } else {
        deployBtn.disabled = false;
        deployBtn.className = "btn btn-primary";
        deployBtn.textContent = "立即一键部署";
      }
    }
  }

  function applyRecommendedQuantOrOffload() {
    const est = mh.deploy.estimate || {};
    const guard = mh.deploy.guardrail || {};
    const modality = normalizeModality(mh.deploy.model?.modality);
    const precSel = $("hubPrecisionSelect");
    const offSel = $("hubOffloadSelect");

    let changed = false;
    const recQuant = String(guard.recommended_quant || est.recommended_quant || "").toLowerCase();
    if (precSel) {
      if (recQuant && [...precSel.options].some((o) => o.value === recQuant) && precSel.value !== recQuant) {
        precSel.value = recQuant;
        changed = true;
      } else if (precSel.value !== "int4" && precSel.value !== "q4_k_m") {
        const fallbackQ =
          $("hubRuntimeSelect")?.value === "hub-llm-ollama" ? "q4_k_m" : "int4";
        if ([...precSel.options].some((o) => o.value === fallbackQ)) {
          precSel.value = fallbackQ;
          changed = true;
        }
      }
    }

    if (offSel && (modality === "image" || modality === "video" || !changed)) {
      const recOff = String(guard.recommended_offload || "").toLowerCase();
      const targetOff =
        recOff && ["model", "sequential"].includes(recOff)
          ? recOff
          : modality === "video"
          ? "sequential"
          : "model";
      if (offSel.value !== targetOff) {
        offSel.value = targetOff;
        changed = true;
      }
    }

    if (modality === "text" && $("hubMaxModelLen") && Number($("hubMaxModelLen").value) > 4096) {
      $("hubMaxModelLen").value = "4096";
    } else if (modality === "video" && $("hubVideoMaxFrames") && Number($("hubVideoMaxFrames").value) > 33) {
      $("hubVideoMaxFrames").value = "33";
    }

    toast("已应用推荐量化与 CPU Offload 策略，正在重新评估显存…", "info");
    runLiveEstimate();
  }

  async function submitHubDeploy() {
    const model = mh.deploy.model;
    if (!model || mh.deploy.submitting) return;

    const modality = normalizeModality(model.modality);
    const runtimeId = $("hubRuntimeSelect")?.value || inferRuntimeId(model);
    const precision = $("hubPrecisionSelect")?.value || "auto";
    const offloadMode = $("hubOffloadSelect")?.value || "auto";
    const gpuTier = String(mh.deploy.selectedGpu || "L4").toUpperCase();
    const allowOverflow = Boolean($("hubAllowVramOverflow")?.checked);

    const isLora = Boolean(model.is_lora);
    const baseModelRepo = ($("hubLoraBaseRepo")?.value || "").trim() || model.base_model_repo || "";
    const loraScale = parseFloat($("hubLoraScale")?.value || "0.85");

    if (isLora && !baseModelRepo) {
      toast("LoRA 模型必须先选择或填写底座模型 Repo ID", "warn");
      $("hubLoraPairingSection")?.scrollIntoView({ behavior: "smooth", block: "center" });
      $("hubLoraBaseRepo")?.focus();
      return;
    }

    const servedInput = getServedModelInputEl(modality);
    const servedModelName =
      (servedInput?.value || "").trim() || model.served_model_name || model.repo_id || model.name;
    const nodeName =
      ($("hubDeployNodeName")?.value || "").trim() ||
      slugifyHubNodeName(model.repo_id || model.name, gpuTier);
    const accountId = $("hubDeployAccount")?.value || null;
    const token = ($("hubDeployToken")?.value || "").trim() || null;
    const driveCacheEnabled = Boolean($("hubDeployDriveCache")?.checked);
    const highMem =
      Boolean($("hubDeployHighMem")?.checked) &&
      !($("hubDeployHighMem")?.disabled);
    const autoIdleMinutes = parseInt($("hubDeployAutoIdle")?.value || "30", 10);
    const autoFallbackGpus = Boolean(
      $("hubDeployAutoFallback") && !$("hubDeployAutoFallback").disabled && $("hubDeployAutoFallback").checked
    );
    const queueWaitMinutes = Math.max(0, parseInt($("hubDeployQueueWait")?.value || "0", 10) || 0);

    const payload = {
      source: model.source || "huggingface",
      repo_id: model.repo_id || model.id || servedModelName,
      name: nodeName,
      modality,
      runtime_id: runtimeId,
      gpu_tier: gpuTier,
      high_mem: highMem,
      precision,
      offload_mode: offloadMode,
      allow_vram_overflow: allowOverflow,
      auto_deploy: true,
      auto_fallback_gpus: autoFallbackGpus,
      queue_wait_minutes: queueWaitMinutes,
      drive_cache_enabled: driveCacheEnabled,
      auto_idle_minutes: Number.isNaN(autoIdleMinutes) ? 30 : autoIdleMinutes,
      served_model_name: servedModelName,
      gated: Boolean(model.gated),
      requires_token: Boolean(model.requires_token),
    };

    if (accountId) payload.account_id = accountId;
    if (precision !== "auto") payload.quantization = precision;
    if (mh.deploy.selectedVariantId) payload.variant_id = mh.deploy.selectedVariantId;
    if (token) payload.token = token;
    if (model.url) payload.url = model.url;
    if (model.file_url) payload.file_url = model.file_url;
    if (model.weight_bytes && Number(model.weight_bytes) > 0) {
      payload.weight_bytes = Math.round(Number(model.weight_bytes));
    }
    if (model.param_billions && Number(model.param_billions) > 0) {
      payload.param_billions = Number(model.param_billions);
    }
    if (model.architecture) payload.architecture = model.architecture;
    if (model.base_model) payload.base_model = model.base_model;
    if (typeof model.is_gguf === "boolean") payload.is_gguf = model.is_gguf;
    if (typeof model.is_single_file === "boolean") payload.is_single_file = model.is_single_file;
    if (model.gguf_filename) payload.gguf_filename = model.gguf_filename;
    if (isLora) {
      payload.is_lora = true;
      payload.base_model_repo = baseModelRepo;
      payload.lora_scale = Number.isFinite(loraScale) ? loraScale : 0.85;
      if (model.file_url) payload.lora_url = model.file_url;
      if (model.repo_id) payload.lora_repo = model.repo_id;
    }

    if (modality === "text") {
      payload.context_length = parseInt($("hubMaxModelLen")?.value || "8192", 10) || 8192;
    } else if (modality === "image") {
      payload.max_resolution = parseInt($("hubImageMaxRes")?.value || "1024", 10) || 1024;
    } else if (modality === "video") {
      payload.max_resolution = parseInt($("hubVideoMaxRes")?.value || "720", 10) || 720;
      payload.max_frames = parseInt($("hubVideoMaxFrames")?.value || "49", 10) || 49;
    }

    const btn = $("btnHubConfirmDeploy");
    mh.deploy.submitting = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "正在创建并部署…";
    }

    try {
      const res = await apiFetch("/admin/api/hub/deploy", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const node = res?.node || res;
      closeAllModals();
      toast(`已创建临时节点「${node?.name || nodeName}」并开始部署`, "ok");
      loadBookmarks(true);
      if (onNodeDeployed) {
        await onNodeDeployed(node);
      }
    } catch (err) {
      const detail = err?.body?.detail;
      if (err.status === 400 && detail && typeof detail === "object") {
        if (detail.code === "lora_base_required") {
          if (Array.isArray(detail.suggested_base_models)) {
            mh.deploy.suggestedBaseModels = detail.suggested_base_models;
          }
          renderLoraPairingPanel();
          $("hubLoraPairingSection")?.scrollIntoView({ behavior: "smooth", block: "center" });
          $("hubLoraBaseRepo")?.focus();
          toast(detail.message || "LoRA 模型必须先指定底座模型 Repo ID", "err");
          renderVramAssessment();
          return;
        }
        if (detail.vram_estimate) {
          mh.deploy.estimate = detail.vram_estimate;
          if (detail.vram_estimate.compatibility) {
            mh.deploy.compatibility = detail.vram_estimate.compatibility;
          }
          if (detail.vram_estimate.resource_plan) {
            mh.deploy.resourcePlan = detail.vram_estimate.resource_plan;
          }
        }
        if (detail.resource_plan) {
          mh.deploy.resourcePlan = detail.resource_plan;
        }
        mh.deploy.guardrail = {
          ok: false,
          error: detail.message || detail.reason,
          code: detail.code,
          gpu_tier: detail.gpu_tier || gpuTier,
          status: detail.status || "blocked",
          recommended_gpu: detail.recommended_gpu,
          recommended_quant: detail.recommended_quant,
          recommended_offload: detail.recommended_offload,
        };
        const msg = detail.message || detail.reason || "所选 GPU 显存不足，后端已硬拦截此次部署";
        toast(msg, "err");
        renderVramAssessment();
      } else {
        toast(`部署失败：${err.message}`, "err");
      }
    } finally {
      mh.deploy.submitting = false;
      renderVramAssessment();
    }
  }

  // ========================================================================
  // 4. EVENT WIRING
  // ========================================================================
  function bindEvents() {
    // 4-Site Tabs
    $("hubSourceTabs")?.querySelectorAll("[data-hub-source]").forEach((tab) => {
      tab.addEventListener("click", () => {
        mh.source = tab.dataset.hubSource || "all";
        syncToolbarActiveStates();
        loadHubSearch(false);
      });
    });

    // Modality Filter Pills
    $("hubModalityPills")?.querySelectorAll("[data-hub-modality]").forEach((pill) => {
      pill.addEventListener("click", () => {
        mh.modality = pill.dataset.hubModality || "all";
        syncToolbarActiveStates();
        loadHubSearch(false);
      });
    });

    // Gen 2: GPU Budget Filter Chips (fits_gpu)
    $("hubGpuBudgetPills")?.querySelectorAll("[data-hub-fits-gpu]").forEach((chip) => {
      chip.addEventListener("click", () => {
        mh.fitsGpu = chip.dataset.hubFitsGpu || "";
        syncToolbarActiveStates();
        loadHubSearch(false);
      });
    });

    // Gen 2: Bookmarks & Recent History Tabs + Refresh + Modal Star Button
    $("hubBookmarkTabPills")?.querySelectorAll("[data-bm-tab]").forEach((pill) => {
      pill.addEventListener("click", () => {
        mh.bookmarkTab = pill.dataset.bmTab || "all";
        $("hubBookmarkTabPills").querySelectorAll("[data-bm-tab]").forEach((p) => {
          p.classList.toggle("active", p.dataset.bmTab === mh.bookmarkTab);
        });
        renderBookmarksStrip();
      });
    });
    $("btnHubRefreshBookmarks")?.addEventListener("click", () => loadBookmarks(false));
    $("btnHubModalStar")?.addEventListener("click", () => {
      if (!mh.deploy.model) return;
      const mod = normalizeModality(mh.deploy.model.modality);
      const servedInput = getServedModelInputEl(mod);
      toggleBookmarkStar(mh.deploy.model, {
        runtime_id: $("hubRuntimeSelect")?.value || inferRuntimeId(mh.deploy.model),
        variant_id: mh.deploy.selectedVariantId || null,
        preferred_gpu: mh.deploy.selectedGpu,
        precision: $("hubPrecisionSelect")?.value || "auto",
        offload_mode: $("hubOffloadSelect")?.value || "auto",
        base_model_repo: ($("hubLoraBaseRepo")?.value || "").trim() || null,
        lora_scale: parseFloat($("hubLoraScale")?.value || "0.85") || 0.85,
        config: {
          is_lora: Boolean(mh.deploy.model.is_lora),
          url: mh.deploy.model.url || null,
          served_model_name: (servedInput?.value || "").trim() || null,
          context_length: mod === "text" ? parseInt($("hubMaxModelLen")?.value || "8192", 10) : null,
          max_resolution:
            mod === "image"
              ? parseInt($("hubImageMaxRes")?.value || "1024", 10)
              : mod === "video"
              ? parseInt($("hubVideoMaxRes")?.value || "720", 10)
              : null,
          max_frames: mod === "video" ? parseInt($("hubVideoMaxFrames")?.value || "49", 10) : null,
        },
      });
    });

    // Live Search & Sort
    const triggerSearch = () => {
      mh.query = ($("hubSearchInput")?.value || "").trim();
      loadHubSearch(false);
    };
    $("btnHubSearch")?.addEventListener("click", triggerSearch);
    $("btnHubRefresh")?.addEventListener("click", () => loadHubSearch(false, { refresh: true }));
    $("hubSearchInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        triggerSearch();
      }
    });
    $("hubSortSelect")?.addEventListener("change", (e) => {
      mh.sort = e.target.value || "popular";
      loadHubSearch(false);
    });
    $("hubPageSizeSelect")?.addEventListener("change", (e) => {
      const sz = parseInt(e.target.value || "48", 10);
      mh.pageSize = Number.isFinite(sz) && sz >= 12 ? sz : 48;
      loadHubSearch(false);
    });
    $("btnHubLoadMore")?.addEventListener("click", () => loadHubSearch(true, { append: true }));

    // Direct URL / Repo ID Parser Bar
    $("btnHubInspect")?.addEventListener("click", () => runDirectInspect());
    $("hubInspectInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        runDirectInspect();
      }
    });
    document.querySelectorAll("[data-hub-example]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const example = chip.dataset.hubExample || "";
        const src = chip.dataset.hubExampleSource || "auto";
        if ($("hubInspectSource")) $("hubInspectSource").value = src;
        runDirectInspect(example, src);
      });
    });

    // Gen 1: Variant Picker Dropdown
    $("hubVariantSelect")?.addEventListener("change", (e) => {
      const vid = e.target.value;
      if (vid && vid !== mh.deploy.selectedVariantId) {
        selectVariant(vid);
      }
    });

    // Gen 1: LoRA Base Model & Scale Controls
    $("hubLoraBaseRepo")?.addEventListener("input", () => {
      if (mh.deploy.model) {
        mh.deploy.model.base_model_repo = ($("hubLoraBaseRepo").value || "").trim();
      }
      renderLoraPairingPanel();
      renderVramAssessment();
      scheduleEstimate(280);
    });
    $("hubLoraScale")?.addEventListener("input", (e) => {
      if ($("hubLoraScaleVal")) {
        $("hubLoraScaleVal").textContent = Number(e.target.value || 0.85).toFixed(2);
      }
    });

    // Modal Controls
    $("hubDeployAccount")?.addEventListener("change", updateHubAccountConcurrencyHint);
    $("hubDeployNodeName")?.addEventListener("input", () => {
      mh.deploy.nodeNameTouched = true;
    });
    ["hubServedModelName", "hubServedModelNameImg", "hubServedModelNameVid"].forEach((id) => {
      $(id)?.addEventListener("input", () => {
        mh.deploy.servedNameTouched = true;
      });
    });
    $("hubDeployToken")?.addEventListener("input", () => {
      if (mh.deploy.model && (mh.deploy.model.gated || mh.deploy.model.requires_token)) {
        scheduleEstimate(300);
      }
    });
    $("hubDeployAutoFallback")?.addEventListener("change", (e) => {
      if ($("hubDeployAutoFallbackLabel")) {
        $("hubDeployAutoFallbackLabel").textContent = e.target.checked ? "已开启" : "关闭";
      }
    });
    $("hubDeployDriveCache")?.addEventListener("change", (e) => {
      if ($("hubDeployDriveCacheLabel")) {
        $("hubDeployDriveCacheLabel").textContent = e.target.checked ? "已开启" : "关闭";
      }
    });
    $("hubDeployHighMem")?.addEventListener("change", () => syncHubHighMemState());

    $("hubRuntimeSelect")?.addEventListener("change", () => {
      const rt = $("hubRuntimeSelect").value;
      const mod = normalizeModality(mh.deploy.model?.modality);
      if ($("hubRuntimeBadge")) {
        $("hubRuntimeBadge").textContent = `Engine: ${RUNTIME_META[rt] || rt}`;
      }
      if (mh.deploy.model) renderModalHeader(mh.deploy.model);
      populatePrecisionOptions(mod, rt, $("hubPrecisionSelect")?.value || "auto");
      scheduleEstimate(120);
    });

    [
      "hubPrecisionSelect",
      "hubOffloadSelect",
      "hubMaxModelLen",
      "hubImageMaxRes",
      "hubVideoMaxRes",
      "hubVideoMaxFrames",
    ].forEach((id) => {
      $(id)?.addEventListener("change", () => scheduleEstimate(150));
    });

    $("btnHubSwitchRecGpu")?.addEventListener("click", () => {
      const recGpu = mh.deploy.guardrail?.recommended_gpu || mh.deploy.estimate?.recommended_gpu;
      if (!recGpu) return;
      mh.deploy.selectedGpu = String(recGpu).toUpperCase();
      mh.deploy.guardrail = null;
      if (!mh.deploy.nodeNameTouched && $("hubDeployNodeName") && mh.deploy.model) {
        $("hubDeployNodeName").value = slugifyHubNodeName(
          mh.deploy.model.repo_id || mh.deploy.model.name,
          mh.deploy.selectedGpu
        );
      }
      syncHubHighMemState();
      renderVramAssessment();
      runLiveEstimate();
      toast(`已切换至推荐 GPU: ${mh.deploy.selectedGpu}`, "ok");
    });

    $("btnHubSwitchRecQuant")?.addEventListener("click", applyRecommendedQuantOrOffload);

    $("hubAllowVramOverflow")?.addEventListener("change", () => {
      renderVramAssessment();
    });

    $("btnHubConfirmDeploy")?.addEventListener("click", submitHubDeploy);
  }

  bindEvents();

  return {
    onViewActivated() {
      if (!mh.loadedOnce && !mh.searching) {
        loadHubSearch(false);
      }
      loadBookmarks(true);
    },
    refresh: () => {
      loadHubSearch(false);
      loadBookmarks(true);
    },
    inspect: (query, source = "auto") => runDirectInspect(query, source),
  };
}
