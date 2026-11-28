/* ==========================================================================
   Colab2API · Audit Log Payload Inspector, Replay, Filtering & Export (Round 3)
   - Model / API Key / Node / Status filters + server pagination
   - Slide-over Inspector Drawer: redacted request/response JSON, latency,
     copyable cURL, and 1-click Replay Request (POST /admin/api/logs/{id}/replay)
   - 1-click JSON & CSV audit log export
   ========================================================================== */

function prettyJson(val) {
  if (val === null || val === undefined || val === "") return "(无记录)";
  if (typeof val === "string") {
    try {
      return JSON.stringify(JSON.parse(val), null, 2);
    } catch (_) {
      return val;
    }
  }
  try {
    return JSON.stringify(val, null, 2);
  } catch (_) {
    return String(val);
  }
}

export function createLogInspectorController(deps) {
  const {
    apiFetch,
    extractList,
    toast,
    copyText,
    escapeHtml,
    fmtTime,
    getState,
    getOriginUrl,
    onLogsUpdated,
  } = deps;

  const $ = (id) => document.getElementById(id);

  const li = {
    items: [],
    total: 0,
    limit: 50,
    offset: 0,
    statusFilter: "",
    modelFilter: "",
    keyFilter: "",
    nodeFilter: "",
    search: "",
    activeLogId: null,
    activeDetail: null,
    lastSig: "",
    replaying: false,
  };

  function buildFilterQuery(includePaging = true) {
    const qs = new URLSearchParams();
    if (includePaging) {
      qs.set("limit", String(li.limit));
      qs.set("offset", String(li.offset));
    }
    if (li.modelFilter) qs.set("model", li.modelFilter);
    if (li.keyFilter) qs.set("api_key_id", li.keyFilter);
    if (li.nodeFilter) qs.set("node_id", li.nodeFilter);
    if (li.search) qs.set("search", li.search);
    return qs;
  }

  function populateFilterDropdowns() {
    const st = getState();
    const modelSel = $("logModelFilter");
    if (modelSel) {
      const prev = modelSel.value;
      const seen = new Set();
      (st.modelsCatalog || []).forEach((m) => { if (m?.id) seen.add(m.id); });
      (st.recipes || []).forEach((r) => (r.models || []).forEach((m) => seen.add(m)));
      (li.items || []).forEach((r) => { if (r.model) seen.add(r.model); });
      const opts = [...seen].sort();
      modelSel.innerHTML = `<option value="">全部模型</option>` + opts.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
      if (prev && opts.includes(prev)) modelSel.value = prev;
    }

    const keySel = $("logKeyFilter");
    if (keySel) {
      const prev = keySel.value;
      const keys = st.keys || [];
      keySel.innerHTML =
        `<option value="">全部令牌</option>` +
        keys.map((k) => `<option value="${escapeHtml(k.id)}">${escapeHtml(k.name)} (${escapeHtml(k.key_prefix || k.id)})</option>`).join("");
      if (prev && keys.some((k) => k.id === prev)) keySel.value = prev;
    }

    const nodeSel = $("logNodeFilter");
    if (nodeSel) {
      const prev = nodeSel.value;
      const nodes = st.nodes || [];
      nodeSel.innerHTML =
        `<option value="">全部节点</option>` +
        nodes.map((n) => `<option value="${escapeHtml(n.id)}">${escapeHtml(n.name)} (${escapeHtml(n.recipe_id)})</option>`).join("");
      if (prev && nodes.some((n) => n.id === prev)) nodeSel.value = prev;
    }
  }

  async function loadLogs(resetPage = false, silent = false) {
    if (resetPage) li.offset = 0;
    li.statusFilter = $("logStatusFilter")?.value || "";
    li.modelFilter = $("logModelFilter")?.value || "";
    li.keyFilter = $("logKeyFilter")?.value || "";
    li.nodeFilter = $("logNodeFilter")?.value || "";
    li.search = ($("logSearchInput")?.value || "").trim();

    try {
      const qs = buildFilterQuery(true);
      const data = await apiFetch(`/admin/api/logs?${qs.toString()}`);
      let items = extractList(data, "items", "logs");
      li.total = typeof data?.total === "number" ? data.total : items.length;
      if (li.statusFilter === "ok") {
        items = items.filter((r) => r.status_code >= 200 && r.status_code < 400);
      } else if (li.statusFilter === "err") {
        items = items.filter((r) => r.status_code >= 400);
      }
      li.items = items;
      populateFilterDropdowns();
      renderLogsTable();
      renderPagination();
      if (onLogsUpdated) onLogsUpdated(items);
    } catch (err) {
      if (!silent) toast(`加载调用日志失败：${err.message}`, "err");
    }
  }

  function renderPagination() {
    const infoEl = $("logsPaginationInfo");
    const prevBtn = $("btnLogsPrevPage");
    const nextBtn = $("btnLogsNextPage");
    if (!infoEl) return;
    const total = li.total || li.items.length;
    const start = total > 0 ? li.offset + 1 : 0;
    const end = Math.min(total, li.offset + li.items.length);
    infoEl.textContent = total > 0 ? `第 ${start}–${end} 条 / 共 ${total} 条` : "共 0 条记录";
    if (prevBtn) prevBtn.disabled = li.offset <= 0;
    if (nextBtn) nextBtn.disabled = li.offset + li.limit >= total;
  }

  function renderLogsTable() {
    const tbody = $("logsTableBody");
    if (!tbody) return;

    const sig = JSON.stringify(
      li.items.map((r) => [r.id, r.status_code, r.latency_ms, r.error_detail, r.created_at])
    );
    if (sig === li.lastSig && tbody.children.length > 0) return;
    li.lastSig = sig;

    if (!li.items.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="table-empty">暂无匹配的 API 审计日志（点击任意日志行可打开 Payload 检查器与一键重放）</td></tr>`;
      return;
    }

    tbody.innerHTML = li.items
      .map((log) => {
        const ok = log.status_code >= 200 && log.status_code < 400;
        const selectedCls = li.activeLogId === log.id ? "is-inspected" : "";
        return `
          <tr class="log-row-clickable ${selectedCls}" data-inspect-log="${escapeHtml(log.id)}" tabindex="0" role="button" aria-label="检查日志 #${escapeHtml(log.id)}">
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
              <div class="log-tail-cell">
                <span>${log.error_detail ? `<span class="text-danger">${escapeHtml(log.error_detail)}</span>` : `<span class="field-hint">OK</span>`}</span>
                <span class="log-inspect-cue mono">检查 →</span>
              </div>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-inspect-log]").forEach((row) => {
      const trigger = () => openInspector(Number(row.dataset.inspectLog));
      row.addEventListener("click", trigger);
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          trigger();
        }
      });
    });
  }

  function buildFallbackCurl(log) {
    const origin = getOriginUrl ? getOriginUrl() : window.location.origin;
    const method = (log.method || "POST").toUpperCase();
    const endpoint = log.endpoint || "/v1/models";
    const url = endpoint.startsWith("http") ? endpoint : `${origin}${endpoint}`;
    const payload = log.request_payload ?? log.request_meta?.request_payload ?? null;
    const lines = [
      `curl -X ${method} "${url}"`,
      `  -H "Authorization: Bearer <YOUR_API_KEY>"`,
    ];
    if (payload && method !== "GET") {
      lines.push(`  -H "Content-Type: application/json"`);
      const bodyStr = typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
      lines.push(`  -d '${bodyStr.replace(/'/g, "'\\''")}'`);
    }
    return lines.join(" \\\n");
  }

  function renderInspectorDetail(detail) {
    const log = detail?.log || detail || {};
    const ok = (log.status_code || 0) >= 200 && (log.status_code || 0) < 400;

    if ($("inspectorTitle")) {
      $("inspectorTitle").textContent = `日志 #${log.id ?? li.activeLogId ?? "--"} · ${log.method || "POST"} ${log.endpoint || ""}`;
    }
    const statusPill = $("inspectorStatusPill");
    if (statusPill) {
      statusPill.textContent = `HTTP ${log.status_code ?? "--"}`;
      statusPill.className = `status-pill ${ok ? "pill-online" : "pill-error"}`;
    }
    if ($("inspectorMetaLine")) {
      $("inspectorMetaLine").textContent = `${fmtTime(log.created_at)} · ${Math.round(log.latency_ms || 0)} ms · ${log.client_ip || "127.0.0.1"}`;
    }

    if ($("inspectorSummaryGrid")) {
      $("inspectorSummaryGrid").innerHTML = `
        <div class="insp-stat"><span>模型 Model</span><strong class="mono">${escapeHtml(log.model || "-")}</strong></div>
        <div class="insp-stat"><span>路由节点 Node</span><strong class="mono">${escapeHtml(log.node_name || log.node_id || "-")}</strong></div>
        <div class="insp-stat"><span>API 令牌 Key</span><strong class="mono">${escapeHtml(log.api_key_name || log.api_key_id || "Playground")}</strong></div>
        <div class="insp-stat"><span>延迟 Latency</span><strong class="mono">${Math.round(log.latency_ms || 0)} ms</strong></div>`;
    }

    const reqPayload =
      detail?.request_payload ??
      log.request_payload ??
      log.request_meta?.request_payload ??
      log.request_meta?.payload ??
      log.request_meta ??
      null;
    const respSummary =
      detail?.response_summary ??
      log.response_summary ??
      log.request_meta?.response_summary ??
      (log.error_detail ? { error: log.error_detail } : null);
    const curlStr = detail?.curl || detail?.curl_command || buildFallbackCurl({ ...log, request_payload: reqPayload });

    if ($("inspectorReqBody")) $("inspectorReqBody").textContent = prettyJson(reqPayload);
    if ($("inspectorRespBody")) $("inspectorRespBody").textContent = prettyJson(respSummary);
    if ($("inspectorCurlBox")) $("inspectorCurlBox").textContent = curlStr;

    const errEl = $("inspectorErrorBox");
    if (errEl) {
      if (log.error_detail) {
        errEl.textContent = log.error_detail;
        errEl.classList.remove("hidden");
      } else {
        errEl.classList.add("hidden");
      }
    }

    const replayBtn = $("btnInspectorReplay");
    if (replayBtn) {
      const ep = String(log.endpoint || "");
      const canReplay = detail?.replayable !== false && (ep.startsWith("/v1") || ep.startsWith("/mcp"));
      replayBtn.disabled = !canReplay || li.replaying;
      replayBtn.title = canReplay ? "向当前实时网关重新发送该请求" : "仅支持重放 /v1/*、/v1beta/* 或 /mcp 请求";
    }
  }

  async function openInspector(logId) {
    if (!logId && logId !== 0) return;
    li.activeLogId = logId;
    li.activeDetail = null;

    $("logInspectorBackdrop")?.classList.add("open");
    $("logInspectorDrawer")?.classList.add("open");
    $("inspectorReplayResult")?.classList.add("hidden");

    // Paint cached row immediately for zero-lag opening
    const cached = li.items.find((x) => Number(x.id) === Number(logId));
    if (cached) renderInspectorDetail(cached);

    try {
      const detail = await apiFetch(`/admin/api/logs/${encodeURIComponent(logId)}`);
      if (Number(li.activeLogId) !== Number(logId)) return;
      li.activeDetail = detail;
      renderInspectorDetail(detail);
    } catch (err) {
      if (!cached) {
        toast(`读取日志详情失败：${err.message}`, "err");
      }
    }
  }

  function closeInspector() {
    li.activeLogId = null;
    li.activeDetail = null;
    $("logInspectorBackdrop")?.classList.remove("open");
    $("logInspectorDrawer")?.classList.remove("open");
  }

  async function replayActiveLog() {
    if (li.activeLogId === null || li.replaying) return;
    li.replaying = true;
    const btn = $("btnInspectorReplay");
    const box = $("inspectorReplayResult");
    const badge = $("inspectorReplayStatus");
    const pre = $("inspectorReplayBody");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "重放中…";
    }
    try {
      const res = await apiFetch(`/admin/api/logs/${encodeURIComponent(li.activeLogId)}/replay`, {
        method: "POST",
      });
      const code = res?.status_code ?? (res?.ok ? 200 : 500);
      const ok = code >= 200 && code < 400;
      const lat = typeof res?.latency_ms === "number" ? ` · ${Math.round(res.latency_ms)} ms` : "";
      if (box) box.classList.remove("hidden");
      if (badge) {
        badge.textContent = `重放结果 HTTP ${code}${lat}`;
        badge.className = `status-pill ${ok ? "pill-online" : "pill-error"}`;
      }
      if (pre) {
        pre.textContent = prettyJson(res?.response_body ?? res?.response ?? res?.body ?? res);
      }
      toast(`请求已重放（HTTP ${code}）`, ok ? "ok" : "warn");
      li.lastSig = "";
      await loadLogs(false, true);
    } catch (err) {
      if (box) box.classList.remove("hidden");
      if (badge) {
        badge.textContent = `重放异常 HTTP ${err.status || "ERR"}`;
        badge.className = "status-pill pill-error";
      }
      if (pre) pre.textContent = err.message || String(err);
      toast(`重放请求失败：${err.message}`, "err");
    } finally {
      li.replaying = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "一键重放 (Replay)";
      }
    }
  }

  async function exportLogs(format = "json") {
    const fmt = format === "csv" ? "csv" : "json";
    const qs = buildFilterQuery(false);
    qs.set("format", fmt);
    const url = `/admin/api/logs/export?${qs.toString()}`;
    try {
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objUrl;
      a.download = `colab2api-audit-logs.${fmt}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 1000);
      toast(`已导出审计日志 (${fmt.toUpperCase()})`, "ok");
    } catch (err) {
      // Graceful client-side export fallback from current loaded page
      if (!li.items.length) {
        toast(`导出日志失败：${err.message}`, "err");
        return;
      }
      let content = "";
      let mime = "application/json";
      if (fmt === "csv") {
        mime = "text/csv;charset=utf-8";
        const header = ["id", "created_at", "method", "endpoint", "model", "node_name", "status_code", "latency_ms", "error_detail"];
        const rows = li.items.map((r) =>
          header.map((k) => `"${String(r[k] ?? "").replace(/"/g, '""')}"`).join(",")
        );
        content = [header.join(","), ...rows].join("\n");
      } else {
        content = JSON.stringify({ items: li.items, total: li.total }, null, 2);
      }
      const blob = new Blob([content], { type: mime });
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objUrl;
      a.download = `colab2api-audit-logs.${fmt}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 1000);
      toast(`已导出当前日志视图 (${fmt.toUpperCase()})`, "ok");
    }
  }

  function wireOnce() {
    $("btnRefreshLogs")?.addEventListener("click", () => {
      li.lastSig = "";
      loadLogs(false);
    });
    $("logStatusFilter")?.addEventListener("change", () => loadLogs(true));
    $("logModelFilter")?.addEventListener("change", () => loadLogs(true));
    $("logKeyFilter")?.addEventListener("change", () => loadLogs(true));
    $("logNodeFilter")?.addEventListener("change", () => loadLogs(true));
    $("logSearchInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") loadLogs(true);
    });
    $("btnLogsPrevPage")?.addEventListener("click", () => {
      li.offset = Math.max(0, li.offset - li.limit);
      li.lastSig = "";
      loadLogs(false);
    });
    $("btnLogsNextPage")?.addEventListener("click", () => {
      if (li.offset + li.limit < li.total) {
        li.offset += li.limit;
        li.lastSig = "";
        loadLogs(false);
      }
    });
    $("btnExportLogsJson")?.addEventListener("click", () => exportLogs("json"));
    $("btnExportLogsCsv")?.addEventListener("click", () => exportLogs("csv"));

    // Inspector drawer actions
    $("logInspectorBackdrop")?.addEventListener("click", closeInspector);
    $("btnInspectorClose")?.addEventListener("click", closeInspector);
    $("btnInspectorCopyCurl")?.addEventListener("click", () => {
      copyText($("inspectorCurlBox")?.textContent || "", "cURL 命令已复制");
    });
    $("btnInspectorCopyReq")?.addEventListener("click", () => {
      copyText($("inspectorReqBody")?.textContent || "", "请求 Payload 已复制");
    });
    $("btnInspectorReplay")?.addEventListener("click", replayActiveLog);
  }

  wireOnce();

  return {
    loadLogs,
    openInspector,
    closeInspector,
    isOpen: () => li.activeLogId !== null,
    refreshFilterOptions: populateFilterDropdowns,
  };
}
