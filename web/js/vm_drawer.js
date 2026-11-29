/* ==========================================================================
   Colab2API · Unified 3-Tab Node Workbench Drawer (Round 2)
     Tab 1: 实时部署日志 (Live SSE Console — auto-reconnect, level filter,
            pause scroll, copy/clear)
     Tab 2: 远程终端 (VM Terminal — Bash/Python switch, Up/Down history,
            ANSI-clean monospace output, Restart Kernel, Open in Colab,
            Drive Consent)
     Tab 3: 远程文件浏览器 (File Explorer — /content breadcrumb browser,
            upload <=25MB, download, delete, 1-click log quick-preview)
   ========================================================================== */

const DEPLOY_STAGES = ["provisioning", "installing", "downloading", "starting", "online"];
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const PREVIEWABLE_EXTS = new Set([
  "log", "txt", "json", "py", "sh", "yaml", "yml", "toml", "ini", "cfg", "md", "csv", "env", "conf",
]);

/** Strip ANSI escape sequences cleanly for crisp monospace display. */
export function stripAnsi(text) {
  return String(text ?? "")
    .replace(/\u001B\[[0-9;?]*[ -/]*[@-~]/g, "")
    .replace(/\u001B\][^\u0007]*(?:\u0007|\u001B\\)/g, "")
    .replace(/\r\n/g, "\n");
}

function fmtFileSize(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) return "--";
  const b = Number(bytes);
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MB`;
  return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function normalizeLogLevel(lv) {
  const s = String(lv || "info").toLowerCase();
  if (s === "err" || s === "error" || s === "critical" || s === "fatal") return "error";
  if (s === "warn" || s === "warning") return "warn";
  return "info";
}

function normalizeRemotePath(p) {
  const cleaned = String(p || "content").trim().replace(/^\/+/, "").replace(/\/+$/, "");
  return cleaned || "content";
}

function isPreviewableFile(name) {
  const lower = String(name || "").toLowerCase();
  if (lower.endsWith(".log") || lower.includes("log")) return true;
  const idx = lower.lastIndexOf(".");
  if (idx < 0) return true; // extensionless config/text files
  return PREVIEWABLE_EXTS.has(lower.slice(idx + 1));
}

export function createWorkbenchDrawer(deps) {
  const {
    apiFetch,
    toast,
    copyText,
    escapeHtml,
    fmtTime,
    fmtNum,
    statusLabels,
    getNodeById,
    getSmokeResult,
    setSmokeResult,
    onNodeChanged,
  } = deps;

  const $ = (id) => document.getElementById(id);
  const fmtN = fmtNum || ((v, d = 2) => (v == null || Number.isNaN(Number(v)) ? "--" : Number(v).toFixed(d)));

  const wb = {
    nodeId: null,
    activeTab: "logs",
    runningSmoke: false,
    runningSafeLimits: false,

    // Tab 1: Live SSE logs
    eventSource: null,
    reconnectTimer: null,
    reconnectDelayMs: 1500,
    metaTimer: null,
    nodeMissing: false,
    logEntries: [], // { ts, level, stage, message }
    seenLogKeys: new Set(),
    logFilterLevel: "all",
    logSearch: "",
    autoScroll: true,

    // Tab 2: Remote Terminal
    shellMode: "bash", // "bash" | "python"
    runningExec: false,
    cmdHistoryByNode: new Map(),
    historyIndex: -1,
    historyDraft: "",
    termBlocksByNode: new Map(),

    // Tab 3: File Explorer
    currentPath: "content",
    fileItems: [],
    filesLoadedForNode: null,
    previewPath: null,
    previewContent: "",
  };

  function getHistory(nodeId) {
    if (!wb.cmdHistoryByNode.has(nodeId)) {
      wb.cmdHistoryByNode.set(nodeId, []);
    }
    return wb.cmdHistoryByNode.get(nodeId);
  }

  function getTermBlocks(nodeId) {
    if (!wb.termBlocksByNode.has(nodeId)) {
      wb.termBlocksByNode.set(nodeId, []);
    }
    return wb.termBlocksByNode.get(nodeId);
  }

  function setSsePill(text, cls) {
    const pill = $("drawerSsePill");
    if (!pill) return;
    pill.textContent = text;
    pill.className = `status-pill ${cls}`;
  }

  function formatLimitsBrief(limits, { skipOffload = false } = {}) {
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

  function renderSmokeResultBar(res) {
    const bar = $("drawerSmokeResultBar");
    if (!bar) return;
    if (!res) {
      bar.classList.add("hidden");
      bar.classList.remove("is-pass", "is-fail");
      return;
    }
    const ok = Boolean(res.ok);
    const lat =
      res.latency_ms !== undefined && res.latency_ms !== null && !Number.isNaN(Number(res.latency_ms))
        ? `${Math.round(Number(res.latency_ms))} ms`
        : "-- ms";
    let vramPart = "";
    if (res.vram_before_gb != null && res.vram_after_gb != null) {
      const delta =
        res.vram_delta_gb != null
          ? Number(res.vram_delta_gb)
          : Number(res.vram_after_gb) - Number(res.vram_before_gb);
      vramPart = `VRAM ${fmtN(res.vram_before_gb, 2)} → ${fmtN(res.vram_after_gb, 2)} GB (${delta >= 0 ? "+" : ""}${fmtN(delta, 2)} GB)`;
    } else if (res.vram_delta_gb != null) {
      const d = Number(res.vram_delta_gb);
      vramPart = `VRAM Δ ${d >= 0 ? "+" : ""}${fmtN(d, 2)} GB`;
    }
    const modelTag = res.model || res.modality || "";
    const headParts = [ok ? "PASS" : "FAIL", lat, vramPart, modelTag].filter(Boolean);
    const detail = formatSmokeDetail(res);

    bar.classList.remove("hidden", "is-pass", "is-fail");
    bar.classList.add(ok ? "is-pass" : "is-fail");
    if ($("drawerSmokeHead")) $("drawerSmokeHead").textContent = headParts.join(" · ");
    if ($("drawerSmokeDetail")) $("drawerSmokeDetail").textContent = detail.slice(0, 220);
  }

  function applyNodeMeta(node) {
    if (!node) return;
    if ($("drawerNodeName")) {
      $("drawerNodeName").textContent = node.name || node.id || "节点工作台";
    }
    const st = statusLabels[node.status] || { text: node.status || "--", cls: "pill-idle" };
    const stEl = $("drawerNodeStatus");
    if (stEl) {
      stEl.textContent = st.text;
      stEl.className = `status-pill ${st.cls}`;
    }

    const cbEl = $("drawerCircuitPill");
    if (cbEl) {
      const cb = node.circuit_state || "closed";
      if (cb === "open") {
        cbEl.textContent = "熔断开启";
        cbEl.className = "status-pill pill-error";
      } else if (cb === "half_open") {
        cbEl.textContent = "半开探测";
        cbEl.className = "status-pill pill-busy";
      } else {
        cbEl.textContent = "熔断正常";
        cbEl.className = "status-pill pill-online";
      }
    }

    const rt = node.extra_config?._runtime_telemetry || {};
    const oomCount = Number(node.oom_count ?? rt.oom_count ?? 0) || 0;
    const degraded = Boolean(node.degraded_mode ?? rt.degraded_mode);
    const isOomDegraded = degraded || oomCount > 0;
    const offloadMode = String(
      node.offload_mode || rt.offload_mode || node.extra_config?.vram_limits?.offload_mode || ""
    );
    const activeLimits = node.active_limits || rt.active_limits || node.extra_config?.vram_limits || null;
    const wmAlert = String(node.vram_watermark_alert || "ok").toLowerCase();
    const isHighWatermark = Boolean(node.vram_throttled) || wmAlert === "high" || wmAlert === "critical";

    const oomPill = $("drawerOomPill");
    if (oomPill) {
      if (isOomDegraded) {
        oomPill.textContent = oomCount > 0 ? `OOM 自愈降级 (${oomCount}次)` : "OOM 自愈降级";
        oomPill.className = `status-pill ${oomCount > 0 ? "pill-error" : "pill-busy"}`;
      } else {
        oomPill.className = "status-pill pill-error hidden";
      }
    }

    const opsBar = $("drawerOpsBar");
    if (opsBar) opsBar.classList.toggle("is-degraded", isOomDegraded);
    const oomDetailEl = $("drawerOomDetail");
    if (oomDetailEl) {
      if (isOomDegraded) {
        const brief = formatLimitsBrief(activeLimits, { skipOffload: Boolean(offloadMode) });
        oomDetailEl.textContent = [
          `OOM 自愈降级${oomCount > 0 ? ` (${oomCount}次)` : ""}`,
          offloadMode ? `offload=${offloadMode}` : "",
          brief,
        ].filter(Boolean).join(" · ");
      } else if (isHighWatermark) {
        const pct = typeof node.vram_utilization_pct === "number" ? `${Math.round(node.vram_utilization_pct)}%` : "高水位";
        oomDetailEl.textContent = `显存高水位 (${pct} · 自动限并发=1)`;
      } else {
        oomDetailEl.textContent = "推理冒烟探测与显存自愈";
      }
    }

    if ($("drawerNodeMeta")) {
      $("drawerNodeMeta").textContent = `${node.recipe_id || ""} · ${node.gpu_name || node.gpu_tier || ""} · ${node.source === "manual" ? "外部渠道" : "Colab 托管"} · ${node.stage || node.status || ""}`;
    }

    const idx = DEPLOY_STAGES.indexOf(node.status);
    $("drawerSteps")?.querySelectorAll(".step-pill").forEach((pill) => {
      const sIdx = DEPLOY_STAGES.indexOf(pill.dataset.step);
      pill.classList.remove("done", "current");
      if (node.status === "online") {
        pill.classList.add("done");
      } else if (idx >= 0) {
        if (sIdx < idx) pill.classList.add("done");
        else if (sIdx === idx) pill.classList.add("current");
      }
    });

    const tBar = $("drawerTunnelBar");
    if (tBar) {
      if (node.public_url) {
        tBar.classList.remove("hidden");
        $("drawerTunnelUrl").textContent = node.public_url;
      } else {
        tBar.classList.add("hidden");
      }
    }

    const dBar = $("drawerDriveConsentBar");
    if (dBar) {
      if (node.pending_drive_auth_url) {
        dBar.classList.remove("hidden");
        $("btnDrawerDriveAuthLink").href = node.pending_drive_auth_url;
      } else {
        dBar.classList.add("hidden");
      }
    }

    const eBar = $("drawerErrorBar");
    if (eBar) {
      const isErr = (node.status === "error" || node.status === "offline") && Boolean(node.error_message);
      if (isErr) {
        eBar.classList.remove("hidden");
        const eTxt = $("drawerErrorText");
        if (eTxt) eTxt.textContent = node.error_message;
        $("btnDrawerRetryDeploy")?.classList.toggle("hidden", node.source === "manual");
      } else {
        eBar.classList.add("hidden");
      }
    }

    // Show subtle guidance & disable Colab-only remote VM actions on external manual channels
    const isManual = node.source === "manual";
    $("wbTermManualNotice")?.classList.toggle("hidden", !isManual);
    $("wbFilesManualNotice")?.classList.toggle("hidden", !isManual);
    $("btnDrawerStopNode")?.classList.toggle("hidden", isManual || node.status === "stopped");

    const smokeBtn = $("btnDrawerSmokeTest");
    if (smokeBtn && !wb.runningSmoke) {
      smokeBtn.disabled = !(node.status === "online" || Boolean(node.public_url));
    }
    const safeBtn = $("btnDrawerApplySafeLimits");
    if (safeBtn && !wb.runningSafeLimits) {
      const canHotRestart = !isManual && (Boolean(node.colab_endpoint) || node.status !== "stopped");
      safeBtn.disabled = !canHotRestart;
      safeBtn.classList.toggle("btn-primary", canHotRestart && (isOomDegraded || isHighWatermark));
      safeBtn.classList.toggle("btn-ghost-dark", !(canHotRestart && (isOomDegraded || isHighWatermark)));
    }

    [
      "btnWbFileUpload",
      "btnWbFilesUp",
      "btnWbFilesRefresh",
      "btnWbTermRun",
      "btnWbRestartKernel",
      "btnWbOpenColab",
      "btnWbDriveConsent",
    ].forEach((btnId) => {
      const el = $(btnId);
      if (el) el.disabled = isManual;
    });
    const termInp = $("wbTermInput");
    if (termInp) termInp.disabled = isManual;
    document.querySelectorAll("[data-wb-quick-cmd], [data-wb-quick-preview]").forEach((el) => {
      el.disabled = isManual;
    });
  }

  function isCurrentNodeManual() {
    if (!wb.nodeId) return false;
    return getNodeById(wb.nodeId)?.source === "manual";
  }

  // ========================================================================
  // TAB SWITCHING
  // ========================================================================
  function switchTab(tab) {
    if (!["logs", "terminal", "files"].includes(tab)) tab = "logs";
    wb.activeTab = tab;

    $("workbenchTabs")?.querySelectorAll(".wb-tab").forEach((btn) => {
      const active = btn.dataset.wbTab === tab;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    document.querySelectorAll("[data-wb-pane]").forEach((pane) => {
      pane.classList.toggle("hidden", pane.dataset.wbPane !== tab);
    });

    if (tab === "terminal") {
      renderTerminalTranscript();
      setTimeout(() => $("wbTermInput")?.focus(), 40);
    } else if (tab === "files" && wb.nodeId) {
      if (wb.filesLoadedForNode !== wb.nodeId) {
        loadRemoteFiles(wb.currentPath);
      }
    }
  }

  // ========================================================================
  // TAB 1: LIVE SSE DEPLOY LOG CONSOLE
  // ========================================================================
  function parseEntry(e) {
    if (typeof e === "string") {
      const lower = e.toLowerCase();
      const lv = lower.includes("[error]") || lower.includes("traceback")
        ? "error"
        : lower.includes("[warn")
        ? "warn"
        : "info";
      return { ts: "", level: lv, stage: "", message: stripAnsi(e) };
    }
    return {
      ts: e.ts || "",
      level: normalizeLogLevel(e.level),
      stage: e.stage || "",
      message: stripAnsi(e.message ?? ""),
    };
  }

  function formatEntryPlain(entry) {
    const ts = entry.ts ? `[${fmtTime(entry.ts)}] ` : "";
    const lv = `[${entry.level.toUpperCase()}] `;
    const stg = entry.stage ? `(${entry.stage}) ` : "";
    return `${ts}${lv}${stg}${entry.message}`;
  }

  function getFilteredLogs() {
    const lv = wb.logFilterLevel;
    const q = wb.logSearch.trim().toLowerCase();
    return wb.logEntries.filter((e) => {
      if (lv !== "all" && e.level !== lv) return false;
      if (q) {
        const hay = `${e.stage} ${e.message}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderLogs() {
    const term = $("drawerTerminal");
    if (!term) return;
    const filtered = getFilteredLogs();
    const countEl = $("wbLogCount");
    if (countEl) {
      countEl.textContent = `${filtered.length} / ${wb.logEntries.length} 行`;
    }
    if (!filtered.length) {
      term.innerHTML = `<div class="wb-log-empty">${
        wb.logEntries.length
          ? "当前筛选条件下无匹配日志行。"
          : "暂无日志输出，等待部署器或节点写入事件…"
      }</div>`;
      return;
    }

    term.innerHTML = filtered
      .map((e) => {
        const tsHtml = e.ts ? `<span class="log-ts">${escapeHtml(fmtTime(e.ts))}</span>` : "";
        const stgHtml = e.stage ? `<span class="log-stg">[${escapeHtml(e.stage)}]</span>` : "";
        return `<div class="wb-log-line lv-${escapeHtml(e.level)}">${tsHtml}<span class="log-lv lv-${escapeHtml(e.level)}">${escapeHtml(e.level.toUpperCase())}</span>${stgHtml}<span class="log-msg">${escapeHtml(e.message)}</span></div>`;
      })
      .join("");

    if (wb.autoScroll) {
      term.scrollTop = term.scrollHeight;
    }
  }

  function logEntryKey(entry) {
    return `${entry.ts}|${entry.level}|${entry.stage}|${entry.message}`;
  }

  function trimLogBuffer() {
    if (wb.logEntries.length > 2000) {
      wb.logEntries = wb.logEntries.slice(-1500);
      wb.seenLogKeys = new Set(wb.logEntries.map(logEntryKey));
    }
  }

  function pushLogEntry(raw) {
    const parsed = parseEntry(raw);
    if (!parsed.message && !parsed.stage) return;
    const key = logEntryKey(parsed);
    if (wb.seenLogKeys.has(key)) {
      return;
    }
    wb.seenLogKeys.add(key);
    wb.logEntries.push(parsed);
    trimLogBuffer();
    renderLogs();
  }

  function stopSseOnly() {
    if (wb.reconnectTimer) {
      clearTimeout(wb.reconnectTimer);
      wb.reconnectTimer = null;
    }
    if (wb.eventSource) {
      try { wb.eventSource.close(); } catch (_) {}
      wb.eventSource = null;
    }
  }

  function connectSse(nodeId) {
    stopSseOnly();
    if (wb.nodeId !== nodeId || wb.nodeMissing) return;

    if (typeof window.EventSource !== "function") {
      setSsePill("轮询模式", "pill-idle");
      return;
    }

    setSsePill("SSE 连接中", "pill-busy");
    try {
      const es = new EventSource(`/admin/api/nodes/${encodeURIComponent(nodeId)}/logs/stream`);
      wb.eventSource = es;

      const onLogEvent = (ev) => {
        if (wb.nodeId !== nodeId) return;
        wb.reconnectDelayMs = 1500;
        setSsePill("SSE 实时流", "pill-online");
        let parsed = ev.data;
        try { parsed = JSON.parse(ev.data); } catch (_) {}
        if (parsed && typeof parsed === "object" && parsed.type === "status") {
          const cur = getNodeById(nodeId) || { id: nodeId };
          applyNodeMeta({ ...cur, ...parsed });
          return;
        }
        pushLogEntry(parsed);
      };

      es.addEventListener("open", () => {
        if (wb.nodeId !== nodeId) return;
        wb.reconnectDelayMs = 1500;
        setSsePill("SSE 实时流", "pill-online");
      });
      es.addEventListener("log", onLogEvent);
      es.addEventListener("message", onLogEvent);
      es.addEventListener("status", (ev) => {
        if (wb.nodeId !== nodeId) return;
        try {
          const info = JSON.parse(ev.data);
          const cur = getNodeById(nodeId) || { id: nodeId };
          applyNodeMeta({ ...cur, ...info });
        } catch (_) {}
      });
      es.onerror = () => {
        if (wb.nodeId !== nodeId) return;
        stopSseOnly();
        if (wb.nodeMissing) {
          setSsePill("节点已删除", "pill-idle");
          return;
        }
        setSsePill("重连中…", "pill-busy");
        const delay = wb.reconnectDelayMs;
        wb.reconnectDelayMs = Math.min(10000, Math.round(wb.reconnectDelayMs * 1.6));
        wb.reconnectTimer = setTimeout(() => {
          if (wb.nodeId === nodeId && !wb.nodeMissing) connectSse(nodeId);
        }, delay);
      };
    } catch (_) {
      setSsePill("轮询模式", "pill-idle");
    }
  }

  async function fetchSnapshot(includeLogs = true) {
    const id = wb.nodeId;
    if (!id) return;
    try {
      const url = includeLogs
        ? `/admin/api/nodes/${encodeURIComponent(id)}/logs`
        : `/admin/api/nodes/${encodeURIComponent(id)}/logs?limit=1`;
      const data = await apiFetch(url);
      if (wb.nodeId !== id) return;
      const cached = getNodeById(id) || {};
      applyNodeMeta({
        ...cached,
        ...(data?.node || {}),
        id: data?.node_id || cached.id || id,
        status: data?.status || data?.node?.status || cached.status,
        stage: data?.stage ?? data?.node?.stage ?? cached.stage,
        public_url: data?.public_url ?? data?.node?.public_url ?? cached.public_url,
        error_message: data?.error_message ?? data?.node?.error_message ?? cached.error_message,
        pending_drive_auth_url:
          data?.pending_drive_auth_url ?? data?.node?.pending_drive_auth_url ?? cached.pending_drive_auth_url,
      });
      if (includeLogs) {
        const entries = Array.isArray(data?.logs) ? data.logs : [];
        if (entries.length) {
          const merged = [];
          const seen = new Set();
          for (const raw of entries) {
            const p = parseEntry(raw);
            if (!p.message && !p.stage) continue;
            const k = logEntryKey(p);
            if (!seen.has(k)) {
              seen.add(k);
              merged.push(p);
            }
          }
          for (const existing of wb.logEntries) {
            const k = logEntryKey(existing);
            if (!seen.has(k)) {
              seen.add(k);
              merged.push(existing);
            }
          }
          wb.logEntries = merged;
          wb.seenLogKeys = seen;
          trimLogBuffer();
        }
        renderLogs();
      }
    } catch (err) {
      const msg = String(err?.message || "");
      if (err?.status === 404 || msg.includes("404") || /not found/i.test(msg)) {
        wb.nodeMissing = true;
        stopSseOnly();
        if (wb.metaTimer) {
          clearInterval(wb.metaTimer);
          wb.metaTimer = null;
        }
        setSsePill("节点已删除", "pill-idle");
      }
      if (includeLogs && !wb.logEntries.length) {
        const term = $("drawerTerminal");
        if (term) term.innerHTML = `<div class="wb-log-empty text-danger">日志拉取失败：${escapeHtml(msg)}</div>`;
      }
    }
  }

  // ========================================================================
  // TAB 2: REMOTE VM TERMINAL
  // ========================================================================
  function setShellMode(mode) {
    wb.shellMode = mode === "python" ? "python" : "bash";
    $("wbShellModeTabs")?.querySelectorAll(".wb-mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.shellMode === wb.shellMode);
    });
    const sigil = $("wbTermSigil");
    if (sigil) sigil.textContent = wb.shellMode === "python" ? ">>>" : "$";
    const inp = $("wbTermInput");
    if (inp) {
      inp.placeholder =
        wb.shellMode === "python"
          ? "输入 Python 代码（Enter 执行，Shift+Enter 换行，↑/↓ 翻历史）"
          : "输入 Bash 命令，例如 nvidia-smi 或 df -h（↑/↓ 翻历史）";
    }
  }

  function renderTerminalTranscript() {
    const out = $("wbTermOutput");
    if (!out || !wb.nodeId) return;
    const blocks = getTermBlocks(wb.nodeId);
    if (!blocks.length) {
      out.innerHTML = `
        <div class="wb-term-welcome mono">
          <div>Colab2API Remote VM Console · 已就绪</div>
          <div class="wb-term-hint">支持 Bash 与 Python 模式在远端 Jupyter 内核执行命令，自动清洗 ANSI 序列并保留历史记录（↑ / ↓）。</div>
        </div>`;
      return;
    }

    out.innerHTML = blocks
      .map((blk) => {
        const ok = blk.pending ? null : blk.ok && blk.exitCode === 0;
        const badge = blk.pending
          ? `<span class="status-pill pill-busy">执行中…</span>`
          : `<span class="status-pill ${ok ? "pill-online" : "pill-error"}">exit ${blk.exitCode}</span>`;
        const ms = blk.elapsedMs !== null && blk.elapsedMs !== undefined ? `${Math.round(blk.elapsedMs)}ms` : "";
        return `
          <div class="wb-term-block">
            <div class="wb-term-cmd-head mono">
              <span class="wb-term-sigil-tag">${blk.shell ? "$" : ">>>"}</span>
              <code class="wb-term-cmd-text">${escapeHtml(blk.code)}</code>
              <span class="wb-term-meta">${ms ? `${escapeHtml(ms)} ` : ""}${badge}</span>
            </div>
            ${blk.stdout ? `<pre class="wb-term-stdout mono">${escapeHtml(blk.stdout)}</pre>` : ""}
            ${blk.stderr ? `<pre class="wb-term-stderr mono">${escapeHtml(blk.stderr)}</pre>` : ""}
            ${blk.traceback ? `<pre class="wb-term-stderr mono">${escapeHtml(blk.traceback)}</pre>` : ""}
            ${!blk.pending && !blk.stdout && !blk.stderr && !blk.traceback ? `<div class="wb-term-empty-out mono">(无输出)</div>` : ""}
          </div>`;
      })
      .join("");
    out.scrollTop = out.scrollHeight;
  }

  async function executeTerminalCommand(rawCode, forceShell = null) {
    const id = wb.nodeId;
    const code = String(rawCode || "").trim();
    if (!id || !code || wb.runningExec) return;
    if (isCurrentNodeManual()) {
      toast("外部手动渠道未绑定 Colab 会话，暂不支持远程终端执行", "warn");
      return;
    }

    const isShell = forceShell !== null ? Boolean(forceShell) : wb.shellMode === "bash";
    const timeout = parseInt($("wbTermTimeout")?.value || "120", 10) || 120;

    // Record command history
    const hist = getHistory(id);
    if (hist[hist.length - 1] !== code) {
      hist.push(code);
      if (hist.length > 100) hist.shift();
    }
    wb.historyIndex = hist.length;
    wb.historyDraft = "";

    const blocks = getTermBlocks(id);
    const block = {
      code,
      shell: isShell,
      pending: true,
      ok: true,
      exitCode: 0,
      stdout: "",
      stderr: "",
      traceback: "",
      elapsedMs: null,
    };
    blocks.push(block);
    if (blocks.length > 60) blocks.shift();

    wb.runningExec = true;
    const runBtn = $("btnWbTermRun");
    if (runBtn) {
      runBtn.disabled = true;
      runBtn.textContent = "执行中…";
    }
    renderTerminalTranscript();

    try {
      const res = await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/exec`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code, shell: isShell, timeout }),
      });
      block.pending = false;
      block.ok = res?.ok !== false;
      block.exitCode = typeof res?.exit_code === "number" ? res.exit_code : block.ok ? 0 : 1;
      block.stdout = stripAnsi(res?.stdout || "");
      block.stderr = stripAnsi(res?.stderr || "");
      block.traceback = stripAnsi(res?.traceback || "");
      block.elapsedMs = res?.elapsed_ms ?? null;
    } catch (err) {
      block.pending = false;
      block.ok = false;
      block.exitCode = err.status || 1;
      block.stderr = stripAnsi(err.message || "远端执行失败");
    } finally {
      wb.runningExec = false;
      if (runBtn) {
        runBtn.disabled = false;
        runBtn.textContent = "执行";
      }
      renderTerminalTranscript();
    }
  }

  // ========================================================================
  // TAB 3: REMOTE FILE EXPLORER
  // ========================================================================
  function renderBreadcrumbs() {
    const bc = $("wbFilesBreadcrumbs");
    if (!bc) return;
    const norm = normalizeRemotePath(wb.currentPath);
    const parts = norm.split("/").filter(Boolean);
    let acc = "";
    const html = parts
      .map((part, i) => {
        acc = acc ? `${acc}/${part}` : part;
        const isLast = i === parts.length - 1;
        return `${i > 0 ? `<span class="wb-bc-sep">/</span>` : `<span class="wb-bc-sep">/</span>`}<button type="button" class="wb-bc-btn ${isLast ? "active" : ""}" data-nav-path="${escapeHtml(acc)}">${escapeHtml(part)}</button>`;
      })
      .join("");
    bc.innerHTML = html;
    bc.querySelectorAll("[data-nav-path]").forEach((btn) => {
      btn.addEventListener("click", () => loadRemoteFiles(btn.dataset.navPath));
    });
  }

  async function loadRemoteFiles(path = "content") {
    const id = wb.nodeId;
    if (!id) return;
    const norm = normalizeRemotePath(path);
    wb.currentPath = norm;
    renderBreadcrumbs();

    const tbody = $("wbFilesTableBody");
    if (isCurrentNodeManual()) {
      wb.filesLoadedForNode = id;
      wb.fileItems = [];
      if (tbody) {
        tbody.innerHTML = `<tr><td colspan="4" class="wb-files-empty">外部手动渠道未绑定 Colab 会话，暂不支持远端文件浏览</td></tr>`;
      }
      return;
    }

    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="4" class="wb-files-empty">正在读取 /${escapeHtml(norm)} …</td></tr>`;
    }

    try {
      const data = await apiFetch(
        `/admin/api/nodes/${encodeURIComponent(id)}/files?path=${encodeURIComponent(norm)}`
      );
      if (wb.nodeId !== id) return;
      wb.filesLoadedForNode = id;
      const items = Array.isArray(data?.items) ? data.items : [];
      items.sort((a, b) => {
        const aDir = a.type === "directory" ? 0 : 1;
        const bDir = b.type === "directory" ? 0 : 1;
        if (aDir !== bDir) return aDir - bDir;
        return String(a.name || "").localeCompare(String(b.name || ""));
      });
      wb.fileItems = items;
      renderFilesTable();
    } catch (err) {
      if (tbody) {
        tbody.innerHTML = `<tr><td colspan="4" class="wb-files-empty wb-files-err">无法读取远端目录：${escapeHtml(err.message)}</td></tr>`;
      }
    }
  }

  function renderFilesTable() {
    const tbody = $("wbFilesTableBody");
    if (!tbody) return;
    if (!wb.fileItems.length) {
      tbody.innerHTML = `<tr><td colspan="4" class="wb-files-empty">该目录为空（/${escapeHtml(wb.currentPath)}）</td></tr>`;
      return;
    }

    tbody.innerHTML = wb.fileItems
      .map((item) => {
        const isDir = item.type === "directory";
        const itemPath = normalizeRemotePath(item.path || `${wb.currentPath}/${item.name}`);
        const dlUrl = `/admin/api/nodes/${encodeURIComponent(wb.nodeId)}/files/download?path=${encodeURIComponent(itemPath)}`;
        const canPreview = !isDir && isPreviewableFile(item.name);
        return `
          <tr>
            <td>
              <div class="wb-file-name-cell">
                <span class="wb-file-icon ${isDir ? "is-dir" : ""}">${isDir ? "📁" : "📄"}</span>
                ${
                  isDir
                    ? `<button type="button" class="wb-file-link mono" data-file-open="${escapeHtml(itemPath)}">${escapeHtml(item.name)}/</button>`
                    : `<span class="mono wb-file-text">${escapeHtml(item.name)}</span>`
                }
              </div>
            </td>
            <td class="mono wb-file-dim">${isDir ? "--" : fmtFileSize(item.size)}</td>
            <td class="mono wb-file-dim">${item.last_modified ? escapeHtml(fmtTime(item.last_modified)) : "--"}</td>
            <td class="text-right">
              <div class="wb-file-actions">
                ${
                  canPreview
                    ? `<button type="button" class="btn btn-xs btn-ghost-dark" data-file-preview="${escapeHtml(itemPath)}">预览</button>`
                    : ""
                }
                ${
                  !isDir
                    ? `<a class="btn btn-xs btn-ghost-dark" href="${escapeHtml(dlUrl)}" download="${escapeHtml(item.name)}">下载</a>`
                    : ""
                }
                <button type="button" class="btn btn-xs btn-danger-outline" data-file-delete="${escapeHtml(itemPath)}" data-file-name="${escapeHtml(item.name)}">删除</button>
              </div>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-file-open]").forEach((btn) => {
      btn.addEventListener("click", () => loadRemoteFiles(btn.dataset.fileOpen));
    });
    tbody.querySelectorAll("[data-file-preview]").forEach((btn) => {
      btn.addEventListener("click", () => previewRemoteFile(btn.dataset.filePreview));
    });
    tbody.querySelectorAll("[data-file-delete]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const target = btn.dataset.fileDelete;
        const name = btn.dataset.fileName || target;
        const ok = await window.confirmActionModal({
          title: "删除远端文件",
          message: `确认永久删除远端文件 /${target}？（此操作不可恢复）`,
          confirmText: "确认删除",
          danger: true,
        });
        if (!ok) return;
        btn.disabled = true;
        try {
          await apiFetch(
            `/admin/api/nodes/${encodeURIComponent(wb.nodeId)}/files?path=${encodeURIComponent(target)}`,
            { method: "DELETE" }
          );
          toast(`已删除 ${name}`, "ok");
          if (wb.previewPath === target) closeFilePreview();
          await loadRemoteFiles(wb.currentPath);
        } catch (err) {
          toast(`删除失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
      });
    });
  }

  async function previewRemoteFile(remotePath) {
    const id = wb.nodeId;
    if (!id) return;
    if (isCurrentNodeManual()) {
      toast("外部手动渠道暂不支持远端文件预览", "warn");
      return;
    }
    const norm = normalizeRemotePath(remotePath);
    wb.previewPath = norm;

    const pane = $("wbFilePreviewPane");
    const titleEl = $("wbPreviewFileName");
    const bodyEl = $("wbPreviewContent");
    const dlEl = $("btnWbPreviewDownload");
    if (!pane || !bodyEl) return;

    pane.classList.remove("hidden");
    if (titleEl) titleEl.textContent = `/${norm}`;
    if (dlEl) {
      dlEl.href = `/admin/api/nodes/${encodeURIComponent(id)}/files/download?path=${encodeURIComponent(norm)}`;
      dlEl.download = norm.split("/").pop() || "file.log";
    }
    bodyEl.textContent = `正在加载 /${norm} …`;

    try {
      const res = await fetch(
        `/admin/api/nodes/${encodeURIComponent(id)}/files/download?path=${encodeURIComponent(norm)}`
      );
      if (!res.ok) {
        const errTxt = await res.text().catch(() => `HTTP ${res.status}`);
        let msg = errTxt;
        try {
          const j = JSON.parse(errTxt);
          msg = j.detail || errTxt;
        } catch (_) {}
        throw new Error(msg);
      }
      const text = stripAnsi(await res.text());
      wb.previewContent = text;
      const maxChars = 120000;
      bodyEl.textContent =
        text.length > maxChars
          ? `... (已截断前部内容，仅展示最后 ${maxChars} 字符) ...\n\n${text.slice(-maxChars)}`
          : text || "(空文件)";
      bodyEl.scrollTop = bodyEl.scrollHeight;
    } catch (err) {
      wb.previewContent = "";
      bodyEl.textContent = `预览失败：${err.message}`;
    }
  }

  function closeFilePreview() {
    wb.previewPath = null;
    wb.previewContent = "";
    $("wbFilePreviewPane")?.classList.add("hidden");
  }

  async function handleFileUpload(file) {
    const id = wb.nodeId;
    if (!id || !file) return;
    if (isCurrentNodeManual()) {
      toast("外部手动渠道暂不支持远端文件上传", "warn");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      toast(`文件超出 25MB 限制（当前 ${fmtFileSize(file.size)}）`, "err");
      return;
    }
    const fd = new FormData();
    fd.append("file", file);
    fd.append("path", `${normalizeRemotePath(wb.currentPath)}/`);
    const btn = $("btnWbFileUpload");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "上传中…";
    }
    try {
      await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/files/upload`, {
        method: "POST",
        body: fd,
      });
      toast(`已上传 ${file.name} 至 /${wb.currentPath}`, "ok");
      await loadRemoteFiles(wb.currentPath);
    } catch (err) {
      toast(`上传失败：${err.message}`, "err");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "上传文件 (≤25MB)";
      }
    }
  }

  // ========================================================================
  // OPEN / CLOSE & EVENT WIRING
  // ========================================================================
  function open(nodeId, initialTab = "logs") {
    close(false);
    wb.nodeId = nodeId;
    wb.nodeMissing = false;
    wb.logEntries = [];
    wb.seenLogKeys = new Set();
    wb.reconnectDelayMs = 1500;
    wb.currentPath = "content";
    wb.filesLoadedForNode = null;
    closeFilePreview();

    const cached = getNodeById(nodeId);
    if (cached) applyNodeMeta(cached);
    renderSmokeResultBar(getSmokeResult ? getSmokeResult(nodeId) : null);

    const hist = getHistory(nodeId);
    wb.historyIndex = hist.length;

    $("logDrawerBackdrop")?.classList.add("open");
    $("logDrawer")?.classList.add("open");

    switchTab(initialTab);
    renderLogs();
    fetchSnapshot(true);
    connectSse(nodeId);
    // SSE pushes live `status` events directly; only poll fallback snapshot when SSE is not open.
    wb.metaTimer = setInterval(() => {
      const sseOpen = wb.eventSource && wb.eventSource.readyState === window.EventSource.OPEN;
      if (!sseOpen) fetchSnapshot(false);
    }, 8000);
  }

  function close(hideDom = true) {
    wb.nodeId = null;
    stopSseOnly();
    if (wb.metaTimer) {
      clearInterval(wb.metaTimer);
      wb.metaTimer = null;
    }
    if (hideDom) {
      $("logDrawerBackdrop")?.classList.remove("open");
      $("logDrawer")?.classList.remove("open");
    }
  }

  function wireOnce() {
    $("logDrawerBackdrop")?.addEventListener("click", () => close(true));
    $("btnDrawerClose")?.addEventListener("click", () => close(true));

    // Tab switcher
    $("workbenchTabs")?.querySelectorAll(".wb-tab").forEach((tab) => {
      tab.addEventListener("click", () => switchTab(tab.dataset.wbTab));
    });

    // Header copy tunnel & Drive consent
    $("btnDrawerCopyTunnel")?.addEventListener("click", () => {
      copyText($("drawerTunnelUrl")?.textContent || "", "隧道 URL 已复制");
    });

    $("btnDrawerDriveConsentConfirm")?.addEventListener("click", async () => {
      const id = wb.nodeId;
      if (!id) return;
      const btn = $("btnDrawerDriveConsentConfirm");
      btn.disabled = true;
      try {
        await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/drive-consent`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ approved: true }),
        });
        toast("已确认 Drive 授权，部署器继续执行", "ok");
        $("drawerDriveConsentBar")?.classList.add("hidden");
        if (onNodeChanged) await onNodeChanged();
      } catch (err) {
        toast(`确认 Drive 授权失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });

    $("btnDrawerRetryDeploy")?.addEventListener("click", async () => {
      const id = wb.nodeId;
      if (!id) return;
      const btn = $("btnDrawerRetryDeploy");
      btn.disabled = true;
      btn.textContent = "重新提交中…";
      try {
        await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/deploy`, { method: "POST" });
        wb.logEntries = [];
        wb.seenLogKeys.clear();
        renderLogs();
        $("drawerErrorBar")?.classList.add("hidden");
        toast("已重新启动一键部署任务", "ok");
        if (onNodeChanged) await onNodeChanged();
        await fetchSnapshot(true);
      } catch (err) {
        toast(`重新部署失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "重新部署";
      }
    });

    $("btnDrawerDismissSmoke")?.addEventListener("click", () => {
      renderSmokeResultBar(null);
      if (wb.nodeId && setSmokeResult) setSmokeResult(wb.nodeId, null);
    });

    $("btnDrawerSmokeTest")?.addEventListener("click", async () => {
      const id = wb.nodeId;
      if (!id || wb.runningSmoke) return;
      const btn = $("btnDrawerSmokeTest");
      wb.runningSmoke = true;
      if (btn) {
        btn.disabled = true;
        btn.textContent = "自检中…";
      }
      try {
        const res = await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/smoke-test`, { method: "POST" });
        if (wb.nodeId === id) renderSmokeResultBar(res);
        if (setSmokeResult) setSmokeResult(id, res);
        const lat = res?.latency_ms != null ? `${Math.round(Number(res.latency_ms))}ms` : "";
        const delta =
          res?.vram_delta_gb != null
            ? ` · VRAM ${Number(res.vram_delta_gb) >= 0 ? "+" : ""}${fmtN(res.vram_delta_gb, 2)} GB`
            : "";
        toast(
          res?.ok
            ? `推理冒烟自检通过${lat ? ` (${lat}${delta})` : ""}`
            : `推理冒烟自检失败：${res?.detail || "上游推理异常"}`,
          res?.ok ? "ok" : "warn"
        );
        if (onNodeChanged) await onNodeChanged();
        await fetchSnapshot(false);
      } catch (err) {
        const failRes = { ok: false, node_id: id, detail: err.message || String(err) };
        if (wb.nodeId === id) renderSmokeResultBar(failRes);
        if (setSmokeResult) setSmokeResult(id, failRes);
        toast(`推理冒烟自检失败：${err.message}`, "err");
      } finally {
        wb.runningSmoke = false;
        if (btn) btn.textContent = "推理冒烟自检";
        const cur = wb.nodeId ? getNodeById(wb.nodeId) : null;
        if (cur) applyNodeMeta(cur);
      }
    });

    $("btnDrawerApplySafeLimits")?.addEventListener("click", async () => {
      const id = wb.nodeId;
      if (!id || wb.runningSafeLimits) return;
      const node = getNodeById(id);
      if (node?.source === "manual") {
        toast("外部手动渠道不支持远程安全上限热重启", "warn");
        return;
      }
      const ok = await window.confirmActionModal({
        title: "应用安全显存上限并热重启 Worker",
        message: `确认为节点「${node?.name || id}」自动收紧显存安全上限（升级 CPU Offload / 收紧上下文或分辨率帧数），并在当前同一台 Colab VM 上热重启推理服务与隧道（不重开 VM、不删除权重）？`,
        confirmText: "应用并热重启",
        danger: false,
      });
      if (!ok) return;
      const btn = $("btnDrawerApplySafeLimits");
      wb.runningSafeLimits = true;
      if (btn) {
        btn.disabled = true;
        btn.textContent = "热重启中…";
      }
      try {
        const res = await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/apply-safe-limits`, { method: "POST" });
        const changesList = Array.isArray(res?.changes) ? res.changes.filter(Boolean) : [];
        const brief = changesList.length
          ? changesList.slice(0, 3).join("；")
          : formatLimitsBrief(res?.vram_limits || res?.applied_limits);
        const actionMsg = res?.restarted_remote === false ? "已保存安全显存上限（下次启动生效）" : "已应用安全显存上限并热重启 Worker";
        toast(brief ? `${actionMsg}：${brief}` : actionMsg, "ok");
        if (wb.activeTab !== "logs") switchTab("logs");
        if (onNodeChanged) await onNodeChanged();
        await fetchSnapshot(true);
      } catch (err) {
        toast(`应用安全显存上限失败：${err.message}`, "err");
      } finally {
        wb.runningSafeLimits = false;
        if (btn) btn.textContent = "应用安全显存上限并热重启";
        const cur = wb.nodeId ? getNodeById(wb.nodeId) : null;
        if (cur) applyNodeMeta(cur);
      }
    });

    // Tab 1: SSE Log filters & actions
    $("wbLogLevelPills")?.querySelectorAll("[data-log-level]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("wbLogLevelPills").querySelectorAll("[data-log-level]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        wb.logFilterLevel = btn.dataset.logLevel || "all";
        renderLogs();
      });
    });

    $("wbLogSearchInput")?.addEventListener("input", (e) => {
      wb.logSearch = e.target.value || "";
      renderLogs();
    });

    $("btnWbPauseScroll")?.addEventListener("click", () => {
      wb.autoScroll = !wb.autoScroll;
      const btn = $("btnWbPauseScroll");
      if (btn) {
        btn.textContent = wb.autoScroll ? "暂停滚动" : "恢复滚动";
        btn.classList.toggle("active", !wb.autoScroll);
      }
      if (wb.autoScroll) {
        const term = $("drawerTerminal");
        if (term) term.scrollTop = term.scrollHeight;
      }
    });

    $("btnDrawerCopyLogs")?.addEventListener("click", () => {
      const text = getFilteredLogs().map(formatEntryPlain).join("\n");
      copyText(text || "", "部署日志已复制");
    });

    $("btnWbClearLogs")?.addEventListener("click", () => {
      wb.logEntries = [];
      wb.seenLogKeys.clear();
      renderLogs();
    });

    $("btnDrawerRefresh")?.addEventListener("click", () => fetchSnapshot(true));

    $("btnDrawerStopNode")?.addEventListener("click", async () => {
      const id = wb.nodeId;
      if (!id) return;
      const ok = await window.confirmActionModal({
        title: "停机并释放 Colab 实例",
        message: "确认立即停机并释放该 Colab GPU 实例以停止 Compute Units 计费？",
        confirmText: "确认停机释放",
        danger: true,
      });
      if (!ok) return;
      try {
        await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/stop`, { method: "POST" });
        toast("已发送停机释放指令", "ok");
        if (onNodeChanged) await onNodeChanged();
        await fetchSnapshot(true);
      } catch (err) {
        toast(`停机失败：${err.message}`, "err");
      }
    });

    // Tab 2: VM Terminal controls
    $("wbShellModeTabs")?.querySelectorAll(".wb-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setShellMode(btn.dataset.shellMode));
    });

    $("btnWbTermRun")?.addEventListener("click", () => {
      const inp = $("wbTermInput");
      if (!inp) return;
      const code = inp.value;
      if (!code.trim()) return;
      inp.value = "";
      executeTerminalCommand(code);
    });

    $("btnWbTermClear")?.addEventListener("click", () => {
      if (!wb.nodeId) return;
      wb.termBlocksByNode.set(wb.nodeId, []);
      renderTerminalTranscript();
    });

    $("wbTermInput")?.addEventListener("keydown", (e) => {
      const inp = e.currentTarget;
      const id = wb.nodeId;
      if (!id) return;
      const hist = getHistory(id);

      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const code = inp.value;
        if (code.trim()) {
          inp.value = "";
          executeTerminalCommand(code);
        }
        return;
      }

      if (e.key === "ArrowUp" && !e.shiftKey) {
        if (!hist.length) return;
        const atStart = inp.selectionStart === 0 || !inp.value.includes("\n");
        if (!atStart) return;
        e.preventDefault();
        if (wb.historyIndex >= hist.length) {
          wb.historyDraft = inp.value;
        }
        wb.historyIndex = Math.max(0, wb.historyIndex - 1);
        inp.value = hist[wb.historyIndex] ?? "";
        inp.setSelectionRange(inp.value.length, inp.value.length);
        return;
      }

      if (e.key === "ArrowDown" && !e.shiftKey) {
        if (!hist.length) return;
        const atEnd = inp.selectionStart === inp.value.length || !inp.value.includes("\n");
        if (!atEnd) return;
        e.preventDefault();
        if (wb.historyIndex < hist.length - 1) {
          wb.historyIndex += 1;
          inp.value = hist[wb.historyIndex] ?? "";
        } else {
          wb.historyIndex = hist.length;
          inp.value = wb.historyDraft;
        }
        inp.setSelectionRange(inp.value.length, inp.value.length);
      }
    });

    document.querySelectorAll("[data-wb-quick-cmd]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setShellMode("bash");
        executeTerminalCommand(btn.dataset.wbQuickCmd, true);
      });
    });

    $("btnWbRestartKernel")?.addEventListener("click", async () => {
      const id = wb.nodeId;
      if (!id) return;
      const ok = await window.confirmActionModal({
        title: "重启 Jupyter 内核",
        message: "确认重启该节点的 Jupyter 内核？（不会释放 GPU 实例或删除已下载权重）",
        confirmText: "确认重启",
        danger: false,
      });
      if (!ok) return;
      const btn = $("btnWbRestartKernel");
      btn.disabled = true;
      try {
        await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/restart-kernel`, { method: "POST" });
        toast("内核重启指令已下发", "ok");
        if (onNodeChanged) await onNodeChanged();
      } catch (err) {
        toast(`重启内核失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });

    $("btnWbOpenColab")?.addEventListener("click", async () => {
      const id = wb.nodeId;
      if (!id) return;
      const btn = $("btnWbOpenColab");
      btn.disabled = true;
      try {
        const res = await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/colab-url`);
        const url = res?.colab_url || res?.url;
        if (!url) throw new Error("该节点尚未分配 Colab 后端会话");
        window.open(url, "_blank", "noopener,noreferrer");
      } catch (err) {
        toast(`获取 Colab 链接失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });

    $("btnWbDriveConsent")?.addEventListener("click", async () => {
      const id = wb.nodeId;
      if (!id) return;
      const node = getNodeById(id);
      if (node?.pending_drive_auth_url) {
        window.open(node.pending_drive_auth_url, "_blank", "noopener,noreferrer");
      }
      const btn = $("btnWbDriveConsent");
      btn.disabled = true;
      try {
        await apiFetch(`/admin/api/nodes/${encodeURIComponent(id)}/drive-consent`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ approved: true }),
        });
        toast("已发送 Google Drive 授权确认", "ok");
        if (onNodeChanged) await onNodeChanged();
      } catch (err) {
        toast(`Drive 授权操作失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });

    // Tab 3: File Explorer controls
    $("btnWbFilesUp")?.addEventListener("click", () => {
      const parts = normalizeRemotePath(wb.currentPath).split("/").filter(Boolean);
      if (parts.length <= 1) {
        loadRemoteFiles("content");
      } else {
        parts.pop();
        loadRemoteFiles(parts.join("/"));
      }
    });

    $("btnWbFilesRefresh")?.addEventListener("click", () => loadRemoteFiles(wb.currentPath));

    $("btnWbFileUpload")?.addEventListener("click", () => {
      $("wbFileUploadInput")?.click();
    });

    $("wbFileUploadInput")?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      e.target.value = "";
      if (f) handleFileUpload(f);
    });

    document.querySelectorAll("[data-wb-quick-preview]").forEach((btn) => {
      btn.addEventListener("click", () => {
        previewRemoteFile(btn.dataset.wbQuickPreview);
      });
    });

    $("btnWbPreviewCopy")?.addEventListener("click", () => {
      copyText(wb.previewContent || "", "文件内容已复制");
    });

    $("btnWbPreviewClose")?.addEventListener("click", closeFilePreview);
  }

  wireOnce();

  return {
    open,
    close,
    switchTab,
    isOpen: () => wb.nodeId !== null,
    getActiveNodeId: () => wb.nodeId,
    refreshNodeMeta: (node) => {
      if (node && node.id === wb.nodeId) applyNodeMeta(node);
    },
    syncSmokeResult: (nodeId, res) => {
      if (nodeId && nodeId === wb.nodeId) renderSmokeResultBar(res);
    },
  };
}
