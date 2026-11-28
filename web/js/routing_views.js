/* ==========================================================================
   Colab2API · Routing, Model Mappings, Channel Groups, Task Queue & Webhooks
   (Round 2 Operational Views + Gemini /v1beta & MCP /mcp Docs Generators)
   ========================================================================== */

export const ROUTING_STRATEGIES = [
  {
    id: "least-busy",
    name: "最小负载优先",
    code: "least-busy",
    tag: "默认推荐",
    desc: "按节点当前排队数与在途并发数最低优先调度，同负载按优先级与权重排序。",
  },
  {
    id: "round-robin",
    name: "轮询均衡",
    code: "round-robin",
    tag: "公平分发",
    desc: "原子递增游标依次轮转所有健康节点，适合同规格多卡池均匀摊分请求。",
  },
  {
    id: "weighted-priority",
    name: "优先级分层加权",
    code: "weighted-priority",
    tag: "New-API 风格",
    desc: "严格优先选择最高 Priority 层级的健康节点，同层级内按 Weight 权重比例分发。",
  },
  {
    id: "fill-first",
    name: "紧凑装箱省 CU",
    code: "fill-first",
    tag: "CU 优化",
    desc: "优先塞满高优先级热节点的并发槽位再溢出到备用节点，让其余实例尽快闲置停机省 CU。",
  },
  {
    id: "sticky-session",
    name: "会话粘性亲和",
    code: "sticky-session",
    tag: "Sub2API 风格",
    desc: "按 X-Session-Id / user / Key+Model 绑定同一热节点，支持安全故障回退而不破坏主绑定。",
  },
];

export const WEBHOOK_PROVIDERS = {
  feishu: {
    label: "飞书 Feishu",
    pill: "pill-cobalt",
    placeholder: "https://open.feishu.cn/open-apis/bot/v2/hook/xxxxxxxx",
    secretHint: "可选：填写飞书机器人签名校验密钥（自动计算 timestamp + HMAC-SHA256 sign）",
  },
  slack: {
    label: "Slack",
    pill: "pill-online",
    placeholder: "https://hooks.slack.com/services/T000/B000/XXXX",
    secretHint: "可选：填写自定义校验密钥（附加在请求签名头中）",
  },
  discord: {
    label: "Discord",
    pill: "pill-busy",
    placeholder: "https://discord.com/api/webhooks/123456789/xxxxxxxx",
    secretHint: "可选：Discord Webhook 默认通过 URL 令牌鉴权，留空即可",
  },
  generic: {
    label: "通用 Generic JSON",
    pill: "pill-idle",
    placeholder: "https://ops.example.com/hooks/colab2api",
    secretHint: "可选：配置后请求头将携带 X-Colab2API-Signature: sha256=...",
  },
};

export const WEBHOOK_EVENTS = [
  { id: "deploy_succeeded", label: "节点部署成功", severity: "info" },
  { id: "deploy_failed", label: "节点部署失败", severity: "alert" },
  { id: "node_offline", label: "节点健康离线", severity: "alert" },
  { id: "circuit_open", label: "熔断器开启 (Open)", severity: "alert" },
  { id: "low_cu_balance", label: "CU 余额低于阈值", severity: "alert" },
  { id: "orphan_detected", label: "发现云端游离实例", severity: "alert" },
  { id: "auto_idle_stopped", label: "闲置自动停机", severity: "info" },
  { id: "task_failed", label: "异步任务失败", severity: "alert" },
];

const TASK_STATUS_META = {
  queued: { text: "排队中", cls: "pill-idle" },
  pending: { text: "排队中", cls: "pill-idle" },
  uploading: { text: "上传素材", cls: "pill-busy" },
  running: { text: "执行中", cls: "pill-busy" },
  downloading: { text: "回传结果", cls: "pill-busy" },
  completed: { text: "已完成", cls: "pill-online" },
  succeeded: { text: "已完成", cls: "pill-online" },
  failed: { text: "已失败", cls: "pill-error" },
  cancelled: { text: "已取消", cls: "pill-stopped" },
};

const MATCH_TYPE_LABELS = {
  exact: "精确匹配 (exact)",
  prefix: "前缀匹配 (prefix)",
  wildcard: "通配符 (wildcard)",
};

/**
 * Build Gemini /v1beta copyable snippet using dynamic origin (NEVER hardcoded 127.0.0.1).
 */
export function buildGeminiSnippet(origin, apiKey, model) {
  const cleanOrigin = (origin || "").replace(/\/+$/, "");
  const v1beta = `${cleanOrigin}/v1beta`;
  const targetModel = model || "qwen-image-2.1-turbo";
  const isEdit = targetModel.includes("edit");

  return `# =====================================================================
# Google Gemini /v1beta 兼容接入（支持 x-goog-api-key / ?key= / Bearer）
# =====================================================================

# 1) 查看在线模型与别名映射目录 (GET /v1beta/models)
curl -s "${v1beta}/models" \\
  -H "x-goog-api-key: ${apiKey}"

# 2) Gemini :generateContent（文生图 / 指令改图 / 音视频路由）
curl -X POST "${v1beta}/models/${targetModel}:generateContent" \\
  -H "x-goog-api-key: ${apiKey}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "contents": [
      {
        "role": "user",
        "parts": [
          {"text": "${isEdit ? "把背景替换为雪山日出，保留主体人物细节" : "Minimalist anodized aluminum synthesizer on studio desk, 85mm macro"}"}
        ]
      }
    ]
  }'

# 3) Imagen :predict 兼容格式（返回 predictions[].bytesBase64Encoded）
curl -X POST "${v1beta}/models/qwen-image-2.1-turbo:predict" \\
  -H "x-goog-api-key: ${apiKey}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "instances": [{"prompt": "Architectural daylight photo of concrete studio in alpine mist"}],
    "parameters": {"sampleCount": 1, "aspectRatio": "1:1"}
  }'

# 4) Python httpx 示例（支持带 inlineData 的多模态改图）
# import base64, httpx
# resp = httpx.post(
#     "${v1beta}/models/qwen-image-edit-2.1:generateContent",
#     headers={"x-goog-api-key": "${apiKey}"},
#     json={
#         "contents": [{
#             "role": "user",
#             "parts": [
#                 {"text": "切换为黄金时刻逆光质感"},
#                 {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(open("input.png", "rb").read()).decode()}},
#             ],
#         }]
#     },
#     timeout=120,
# ).json()
# print(resp["candidates"][0]["content"]["parts"])`;
}

/**
 * Build MCP /mcp Streamable HTTP copyable config for Claude Desktop / Cursor / Antigravity.
 */
export function buildMcpSnippet(origin, apiKey) {
  const cleanOrigin = (origin || "").replace(/\/+$/, "");
  const mcpUrl = `${cleanOrigin}/mcp`;

  return `// =====================================================================
// Streamable HTTP MCP Server 配置（Claude Desktop / Cursor / Antigravity）
// Endpoint: ${mcpUrl}
// 内置 7 个工具: list_models, list_gpu_nodes, get_cu_balance,
//               generate_image, generate_video, get_job_status, stop_gpu_node
// =====================================================================
{
  "mcpServers": {
    "colab2api": {
      "type": "streamable-http",
      "url": "${mcpUrl}",
      "headers": {
        "Authorization": "Bearer ${apiKey}"
      }
    }
  }
}

// ---------------------------------------------------------------------
// cURL 快速探测 MCP JSON-RPC 2.0（initialize / tools/list / tools/call）
// ---------------------------------------------------------------------
// curl -X POST "${mcpUrl}" \\
//   -H "Authorization: Bearer ${apiKey}" \\
//   -H "Content-Type: application/json" \\
//   -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
//
// curl -X POST "${mcpUrl}" \\
//   -H "Authorization: Bearer ${apiKey}" \\
//   -H "Content-Type: application/json" \\
//   -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"get_cu_balance","arguments":{}}}'`;
}

export function createRoutingViewsController(deps) {
  const {
    apiFetch,
    extractList,
    toast,
    escapeHtml,
    fmtTime,
    openModal,
    closeAllModals,
    getState,
    onSettingsUpdated,
    onModelsCatalogStale,
  } = deps;

  const $ = (id) => document.getElementById(id);

  const rv = {
    groups: [],
    mappings: [],
    tasks: [],
    webhooks: [],
    taskFilterStatus: "all",
    taskFilterType: "all",
    batchTaskType: "image",
  };

  // ========================================================================
  // VIEW A: ROUTING STRATEGY, MODEL MAPPINGS & CHANNEL GROUPS
  // ========================================================================
  async function loadRoutingView() {
    await Promise.all([loadGroups(), loadMappings()]);
    renderRoutingStrategyCards();
  }

  async function loadGroups() {
    try {
      const data = await apiFetch("/admin/api/groups");
      rv.groups = extractList(data, "items", "groups");
      renderGroupsTable();
    } catch (err) {
      toast(`加载渠道分组失败：${err.message}`, "err");
    }
  }

  async function loadMappings() {
    try {
      const data = await apiFetch("/admin/api/model-mappings");
      rv.mappings = extractList(data, "items", "mappings", "model_mappings");
      renderMappingsTable();
    } catch (err) {
      toast(`加载模型映射失败：${err.message}`, "err");
    }
  }

  function renderRoutingStrategyCards() {
    const grid = $("routingStrategyGrid");
    if (!grid) return;
    const active = getState().settings?.routing_strategy || "least-busy";
    const activeBadge = $("routingCurrentStrategyPill");
    if (activeBadge) activeBadge.textContent = active;

    grid.innerHTML = ROUTING_STRATEGIES.map((st) => {
      const isActive = st.id === active;
      return `
        <button type="button" class="strategy-card ${isActive ? "active" : ""}" data-strategy-id="${escapeHtml(st.id)}">
          <div class="strategy-card-top">
            <span class="strategy-name">${escapeHtml(st.name)}</span>
            <span class="strategy-tag mono">${isActive ? "生效中" : escapeHtml(st.tag)}</span>
          </div>
          <div class="strategy-code mono">${escapeHtml(st.code)}</div>
          <p class="strategy-desc">${escapeHtml(st.desc)}</p>
        </button>`;
    }).join("");

    grid.querySelectorAll("[data-strategy-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const nextStrategy = btn.dataset.strategyId;
        if (!nextStrategy || nextStrategy === (getState().settings?.routing_strategy || "least-busy")) {
          return;
        }
        btn.disabled = true;
        try {
          const res = await apiFetch("/admin/api/settings", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ routing_strategy: nextStrategy }),
          });
          if (onSettingsUpdated) onSettingsUpdated(res?.settings || res);
          renderRoutingStrategyCards();
          toast(`全局路由策略已切换为 ${nextStrategy}`, "ok");
        } catch (err) {
          toast(`切换路由策略失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
      });
    });
  }

  function renderMappingsTable() {
    const tbody = $("mappingsTableBody");
    if (!tbody) return;
    const countEl = $("mappingsCountPill");
    if (countEl) {
      const enabledCount = rv.mappings.filter((m) => m.enabled).length;
      countEl.textContent = `${enabledCount} / ${rv.mappings.length} 条启用`;
    }

    if (!rv.mappings.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="table-empty">暂无模型映射规则，点击右上角「新增映射规则」添加如 <code>dall-e-3 → qwen-image-2.1-turbo</code>。</td></tr>`;
      return;
    }

    const nodes = getState().nodes || [];
    tbody.innerHTML = rv.mappings
      .map((m) => {
        const nodeObj = m.node_id ? nodes.find((n) => n.id === m.node_id) : null;
        const scopeText = m.node_id ? (nodeObj?.name || m.node_id) : "全局池";
        return `
          <tr>
            <td class="mono"><strong>${escapeHtml(m.alias)}</strong>${m.notes ? `<div class="field-hint">${escapeHtml(m.notes)}</div>` : ""}</td>
            <td><span class="tag-chip">${escapeHtml(MATCH_TYPE_LABELS[m.match_type] || m.match_type || "exact")}</span></td>
            <td class="mono"><span class="mapping-arrow">→</span> <strong>${escapeHtml(m.target_model)}</strong></td>
            <td class="mono">${escapeHtml(scopeText)}</td>
            <td class="mono">${m.priority ?? 10}</td>
            <td>
              <label class="switch">
                <input type="checkbox" data-mapping-toggle="${escapeHtml(m.id)}" ${m.enabled ? "checked" : ""} />
                <span class="switch-track"></span>
                <span class="switch-label">${m.enabled ? "启用" : "停用"}</span>
              </label>
            </td>
            <td class="text-right">
              <div style="display:inline-flex;gap:6px;justify-content:flex-end;">
                <button type="button" class="btn btn-xs btn-ghost" data-mapping-edit="${escapeHtml(m.id)}">编辑</button>
                <button type="button" class="btn btn-xs btn-danger-outline" data-mapping-del="${escapeHtml(m.id)}">删除</button>
              </div>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-mapping-toggle]").forEach((chk) => {
      chk.addEventListener("change", async () => {
        const id = chk.dataset.mappingToggle;
        try {
          await apiFetch(`/admin/api/model-mappings/${encodeURIComponent(id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: chk.checked }),
          });
          toast(chk.checked ? "映射规则已启用" : "映射规则已停用", "ok");
          await loadMappings();
          if (onModelsCatalogStale) onModelsCatalogStale();
        } catch (err) {
          chk.checked = !chk.checked;
          toast(`更新映射状态失败：${err.message}`, "err");
        }
      });
    });

    tbody.querySelectorAll("[data-mapping-edit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rec = rv.mappings.find((x) => x.id === btn.dataset.mappingEdit);
        if (rec) openMappingModal(rec);
      });
    });

    tbody.querySelectorAll("[data-mapping-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.mappingDel;
        const ok = await window.confirmActionModal({
          title: "删除模型映射规则",
          message: "确认删除此模型映射规则？删除后客户端将不再按该别名重定向。",
          confirmText: "确认删除",
          danger: true,
        });
        if (!ok) return;
        try {
          await apiFetch(`/admin/api/model-mappings/${encodeURIComponent(id)}`, { method: "DELETE" });
          toast("映射规则已删除", "ok");
          await loadMappings();
          if (onModelsCatalogStale) onModelsCatalogStale();
        } catch (err) {
          toast(`删除失败：${err.message}`, "err");
        }
      });
    });
  }

  function populateMappingNodeOptions(selectedNodeId = "") {
    const sel = $("mappingNodeSelect");
    if (!sel) return;
    const nodes = getState().nodes || [];
    sel.innerHTML =
      `<option value="">全局路由池（所有在线节点）</option>` +
      nodes
        .map(
          (n) =>
            `<option value="${escapeHtml(n.id)}" ${n.id === selectedNodeId ? "selected" : ""}>${escapeHtml(n.name)} (${escapeHtml(n.recipe_id)})</option>`
        )
        .join("");
  }

  function openMappingModal(record = null) {
    $("mappingModalTitle").textContent = record ? "编辑模型映射规则" : "新增模型映射 / 重定向规则";
    $("mappingEditId").value = record?.id || "";
    $("mappingAliasInput").value = record?.alias || "";
    $("mappingTargetInput").value = record?.target_model || "qwen-image-2.1-turbo";
    $("mappingMatchType").value = record?.match_type || "exact";
    $("mappingPriorityInput").value = String(record?.priority ?? 10);
    $("mappingEnabledInput").checked = record ? Boolean(record.enabled) : true;
    $("mappingNotesInput").value = record?.notes || "";
    populateMappingNodeOptions(record?.node_id || "");
    openModal("mappingModal");
  }

  function renderGroupsTable() {
    const tbody = $("groupsTableBody");
    if (!tbody) return;
    if (!rv.groups.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="table-empty">暂无渠道分组</td></tr>`;
      return;
    }

    const nodes = getState().nodes || [];
    tbody.innerHTML = rv.groups
      .map((g) => {
        const memberCount =
          typeof g.node_count === "number"
            ? g.node_count
            : nodes.filter((n) => (n.group_id || "default") === g.id || n.group_id === g.name).length;
        const keyCountText = typeof g.api_key_count === "number" ? ` · ${g.api_key_count} 令牌` : "";
        const isDefault = g.id === "default" || g.name === "default";
        return `
          <tr>
            <td>
              <strong>${escapeHtml(g.name)}</strong>
              ${isDefault ? `<span class="status-pill pill-cobalt" style="margin-left:6px;">默认</span>` : ""}
              <div class="field-hint">${escapeHtml(g.description || "无描述")}</div>
            </td>
            <td class="mono"><span class="tag-chip">${escapeHtml(g.routing_strategy || "least-busy")}</span></td>
            <td class="mono">${g.max_concurrency > 0 ? g.max_concurrency : "不限"}</td>
            <td class="mono">${g.priority ?? 10}</td>
            <td class="mono">${memberCount} 节点${keyCountText}</td>
            <td class="text-right">
              <div style="display:inline-flex;gap:6px;justify-content:flex-end;">
                <button type="button" class="btn btn-xs btn-ghost" data-group-edit="${escapeHtml(g.id)}">编辑</button>
                ${
                  !isDefault
                    ? `<button type="button" class="btn btn-xs btn-danger-outline" data-group-del="${escapeHtml(g.id)}">删除</button>`
                    : ""
                }
              </div>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-group-edit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rec = rv.groups.find((x) => x.id === btn.dataset.groupEdit);
        if (rec) openGroupModal(rec);
      });
    });

    tbody.querySelectorAll("[data-group-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.groupDel;
        const ok = await window.confirmActionModal({
          title: "删除渠道分组",
          message: "确认删除此渠道分组？该分组下的节点与令牌需重新归属。",
          confirmText: "确认删除",
          danger: true,
        });
        if (!ok) return;
        try {
          await apiFetch(`/admin/api/groups/${encodeURIComponent(id)}`, { method: "DELETE" });
          toast("渠道分组已删除", "ok");
          await loadGroups();
        } catch (err) {
          toast(`删除分组失败：${err.message}`, "err");
        }
      });
    });
  }

  function openGroupModal(record = null) {
    $("groupModalTitle").textContent = record ? "编辑渠道分组" : "创建渠道分组";
    $("groupEditId").value = record?.id || "";
    $("groupNameInput").value = record?.name || "";
    $("groupNameInput").disabled = record?.id === "default";
    $("groupStrategySelect").value = record?.routing_strategy || "least-busy";
    $("groupConcurrencyInput").value = String(record?.max_concurrency ?? 0);
    $("groupPriorityInput").value = String(record?.priority ?? 10);
    $("groupDescInput").value = record?.description || "";
    openModal("groupModal");
  }

  // ========================================================================
  // VIEW B: TASK QUEUE & BATCH SUBMIT
  // ========================================================================
  async function loadTasksView() {
    try {
      const [tasksRes, jobsRes] = await Promise.all([
        apiFetch("/admin/api/tasks?limit=200").catch(() => ({ items: [] })),
        apiFetch("/admin/api/jobs?limit=150").catch(() => ({ items: [] })),
      ]);
      const tasksList = extractList(tasksRes, "items", "tasks");
      const jobsList = extractList(jobsRes, "items", "jobs");

      // Merge tasks + jobs cleanly without duplicating tasks that already link a job_id
      const linkedJobIds = new Set(tasksList.map((t) => t.job_id).filter(Boolean));
      const unified = [];

      for (const t of tasksList) {
        const linkedJob = t.job_id ? jobsList.find((j) => (j.id || j.job_id) === t.job_id) : null;
        unified.push({
          kind: "task",
          id: t.id,
          jobId: t.job_id || null,
          batchId: t.batch_id || null,
          taskType: t.task_type || linkedJob?.job_type || "image",
          model: t.model || linkedJob?.model || "-",
          prompt: t.payload?.prompt || linkedJob?.prompt || "",
          status: t.status || t.job_status || linkedJob?.status || "queued",
          progressPct:
            typeof t.progress_pct === "number"
              ? t.progress_pct
              : linkedJob?.progress_pct ?? (t.status === "completed" ? 100 : 0),
          retries: t.retries ?? 0,
          maxRetries: t.max_retries ?? 2,
          nodeId: t.node_id || linkedJob?.node_id || null,
          error: t.error || linkedJob?.error || null,
          outputUrl:
            t.output_url ||
            linkedJob?.video_url ||
            linkedJob?.output_url ||
            (linkedJob?.filename ? `/media/${linkedJob.filename}` : null),
          createdAt: t.created_at || linkedJob?.created_at || "",
        });
      }

      for (const j of jobsList) {
        const jid = j.id || j.job_id;
        if (!jid || linkedJobIds.has(jid)) continue;
        unified.push({
          kind: "job",
          id: jid,
          jobId: jid,
          batchId: null,
          taskType: j.job_type || "video",
          model: j.model || "-",
          prompt: j.prompt || j.filename || "",
          status: j.status || "completed",
          progressPct: j.progress_pct ?? (j.status === "completed" ? 100 : 0),
          retries: 0,
          maxRetries: 0,
          nodeId: j.node_id || null,
          error: j.error || null,
          outputUrl: j.video_url || j.output_url || (j.filename ? `/media/${j.filename}` : null),
          createdAt: j.created_at || "",
        });
      }

      unified.sort((a, b) => String(b.createdAt).localeCompare(String(a.createdAt)));
      rv.tasks = unified;
      renderTasksTable();
    } catch (err) {
      toast(`加载任务队列失败：${err.message}`, "err");
    }
  }

  function renderTasksTable() {
    const tbody = $("tasksTableBody");
    if (!tbody) return;

    const all = rv.tasks || [];
    const activeCnt = all.filter((t) => ["queued", "pending", "uploading", "running", "downloading"].includes(t.status)).length;
    const failedCnt = all.filter((t) => t.status === "failed").length;
    const doneCnt = all.filter((t) => ["completed", "succeeded"].includes(t.status)).length;

    if ($("tasksSummaryPill")) {
      $("tasksSummaryPill").textContent = `活跃 ${activeCnt} · 完成 ${doneCnt} · 失败 ${failedCnt}`;
    }

    let list = all;
    if (rv.taskFilterStatus !== "all") {
      if (rv.taskFilterStatus === "active") {
        list = list.filter((t) => ["queued", "pending", "uploading", "running", "downloading"].includes(t.status));
      } else {
        list = list.filter((t) => t.status === rv.taskFilterStatus);
      }
    }
    if (rv.taskFilterType !== "all") {
      list = list.filter((t) => t.taskType === rv.taskFilterType);
    }

    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="table-empty">暂无符合条件的队列任务，点击右上角「批量提交任务」发起多提示词批处理。</td></tr>`;
      return;
    }

    const nodes = getState().nodes || [];
    tbody.innerHTML = list
      .slice(0, 120)
      .map((item) => {
        const stMeta = TASK_STATUS_META[item.status] || { text: item.status, cls: "pill-idle" };
        const isActive = ["queued", "pending", "uploading", "running", "downloading"].includes(item.status);
        const canRetry = ["failed", "cancelled"].includes(item.status);
        const nodeObj = item.nodeId ? nodes.find((n) => n.id === item.nodeId) : null;
        const promptPreview = item.prompt.length > 72 ? `${item.prompt.slice(0, 72)}…` : item.prompt || "--";
        return `
          <tr>
            <td class="mono" style="white-space:nowrap;">
              <div><strong>${escapeHtml(item.id.slice(0, 14))}</strong></div>
              <div class="field-hint">${item.batchId ? `Batch ${escapeHtml(item.batchId.slice(0, 10))}` : item.kind === "task" ? "Queue Task" : "Direct Job"}</div>
            </td>
            <td>
              <span class="tag-chip">${escapeHtml(item.taskType)}</span>
              <div class="mono" style="font-size:11.5px;margin-top:2px;">${escapeHtml(item.model)}</div>
            </td>
            <td style="max-width:280px;">
              <div class="task-prompt-cell" title="${escapeHtml(item.prompt)}">${escapeHtml(promptPreview)}</div>
              ${item.error ? `<div class="text-danger" style="font-size:11px;margin-top:2px;" title="${escapeHtml(item.error)}">${escapeHtml(item.error.slice(0, 80))}</div>` : ""}
            </td>
            <td>
              <span class="status-pill ${stMeta.cls}">${escapeHtml(stMeta.text)}</span>
              ${isActive && item.progressPct > 0 ? `<div class="field-hint mono">${item.progressPct}%</div>` : ""}
            </td>
            <td class="mono">${item.kind === "task" ? `${item.retries} / ${item.maxRetries}` : "--"}</td>
            <td class="mono" style="white-space:nowrap;">
              <div>${escapeHtml(nodeObj?.name || item.nodeId || "-")}</div>
              <div class="field-hint">${escapeHtml(fmtTime(item.createdAt))}</div>
            </td>
            <td class="text-right">
              <div style="display:inline-flex;gap:5px;justify-content:flex-end;flex-wrap:wrap;">
                ${item.outputUrl ? `<a class="btn btn-xs btn-secondary" href="${escapeHtml(item.outputUrl)}" target="_blank" rel="noopener">查看</a>` : ""}
                ${canRetry ? `<button type="button" class="btn btn-xs btn-primary" data-task-retry="${escapeHtml(item.id)}" data-task-kind="${escapeHtml(item.kind)}">重试</button>` : ""}
                ${isActive ? `<button type="button" class="btn btn-xs btn-danger-outline" data-task-cancel="${escapeHtml(item.id)}" data-task-kind="${escapeHtml(item.kind)}" data-job-id="${escapeHtml(item.jobId || "")}">取消</button>` : ""}
                ${!isActive && item.kind === "task" ? `<button type="button" class="btn btn-xs btn-ghost" data-task-del="${escapeHtml(item.id)}">移除</button>` : ""}
              </div>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-task-retry]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.taskRetry;
        const kind = btn.dataset.taskKind;
        btn.disabled = true;
        try {
          const path =
            kind === "task"
              ? `/admin/api/tasks/${encodeURIComponent(id)}/retry`
              : `/admin/api/jobs/${encodeURIComponent(id)}/retry`;
          await apiFetch(path, { method: "POST" });
          toast("已重新入队执行任务", "ok");
          await loadTasksView();
        } catch (err) {
          toast(`重试失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
      });
    });

    tbody.querySelectorAll("[data-task-cancel]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.taskCancel;
        const kind = btn.dataset.taskKind;
        btn.disabled = true;
        try {
          if (kind === "job") {
            await apiFetch(`/admin/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });
          } else {
            await apiFetch(`/admin/api/tasks/${encodeURIComponent(id)}/cancel`, { method: "POST" });
          }
          toast("任务已取消", "warn");
          await loadTasksView();
        } catch (err) {
          toast(`取消任务失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
      });
    });

    tbody.querySelectorAll("[data-task-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.taskDel;
        btn.disabled = true;
        try {
          await apiFetch(`/admin/api/tasks/${encodeURIComponent(id)}`, { method: "DELETE" });
          toast("已移除任务记录", "ok");
          await loadTasksView();
        } catch (err) {
          toast(`移除失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
        }
      });
    });
  }

  function syncBatchModalFields() {
    const isVideo = rv.batchTaskType === "video";
    $("batchTypeTabs")?.querySelectorAll(".seg-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.batchType === rv.batchTaskType);
    });
    $("batchImageFields")?.classList.toggle("hidden", isVideo);
    $("batchVideoFields")?.classList.toggle("hidden", !isVideo);
    const modelSel = $("batchModelSelect");
    if (modelSel) {
      modelSel.innerHTML = isVideo
        ? `
          <option value="minimax-h3">minimax-h3 (BF16 音视频)</option>
          <option value="minimax-h3-turbo">minimax-h3-turbo (8步极速)</option>
          <option value="minimax-h3-int8">minimax-h3-int8 (INT8 极速)</option>
          <option value="sora-2">sora-2 (别名重定向)</option>`
        : `
          <option value="qwen-image-2.1-turbo">qwen-image-2.1-turbo (8步极速)</option>
          <option value="qwen-image-2.1">qwen-image-2.1 (40步精绘)</option>
          <option value="dall-e-3">dall-e-3 (别名重定向)</option>`;
    }
    updateBatchPromptCount();
  }

  function updateBatchPromptCount() {
    const raw = $("batchPromptsInput")?.value || "";
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const el = $("batchPromptCountHint");
    if (el) el.textContent = `已识别 ${lines.length} 条提示词（每行一条）`;
  }

  function openBatchModal() {
    rv.batchTaskType = "image";
    $("batchPromptsInput").value = "";
    $("batchPriorityInput").value = "10";
    $("batchMaxRetriesInput").value = "2";
    syncBatchModalFields();
    openModal("batchTaskModal");
  }

  // ========================================================================
  // VIEW C: WEBHOOK ALERTS
  // ========================================================================
  async function loadWebhooksView() {
    try {
      const data = await apiFetch("/admin/api/webhooks");
      rv.webhooks = extractList(data, "items", "webhooks");
      renderWebhooksList();
    } catch (err) {
      toast(`加载告警通知配置失败：${err.message}`, "err");
    }
  }

  function maskWebhookUrl(url) {
    if (!url) return "";
    if (url.length <= 48) return url;
    return `${url.slice(0, 32)}••••${url.slice(-10)}`;
  }

  function renderWebhooksList() {
    const container = $("webhooksContainer");
    if (!container) return;

    if (!rv.webhooks.length) {
      container.innerHTML = `
        <div class="panel" style="grid-column: 1 / -1;">
          <div class="empty-block">
            <h3>尚未配置告警通知 Webhook</h3>
            <p>支持飞书 (Feishu)、Slack、Discord 与通用 HMAC-SHA256 Webhook，在节点部署失败、熔断开启、游离实例或 CU 余额过低时第一时间推送告警。</p>
            <button type="button" class="btn btn-sm btn-primary" id="btnEmptyAddWebhook">+ 添加通知渠道</button>
          </div>
        </div>`;
      $("btnEmptyAddWebhook")?.addEventListener("click", () => openWebhookModal(null));
      return;
    }

    container.innerHTML = rv.webhooks
      .map((wh) => {
        const meta = WEBHOOK_PROVIDERS[wh.provider] || WEBHOOK_PROVIDERS.generic;
        const events = Array.isArray(wh.events) ? wh.events : [];
        const eventsHtml = events.length
          ? events.map((ev) => `<span class="tag-chip">${escapeHtml(ev)}</span>`).join("")
          : `<span class="field-hint">订阅全部事件</span>`;
        const lastOk = wh.last_status && wh.last_status >= 200 && wh.last_status < 300;
        const lastBadge = wh.last_status
          ? `<span class="status-pill ${lastOk ? "pill-online" : "pill-error"}">HTTP ${wh.last_status}</span>`
          : `<span class="status-pill pill-idle">尚未触发</span>`;

        return `
          <article class="webhook-card">
            <div class="node-card-top">
              <div>
                <div class="node-title-row">
                  <span class="node-name">${escapeHtml(wh.name)}</span>
                  <span class="status-pill ${meta.pill}">${escapeHtml(meta.label)}</span>
                  ${lastBadge}
                </div>
                <div class="node-meta-line mono">
                  <span title="${escapeHtml(wh.url)}">${escapeHtml(maskWebhookUrl(wh.url))}</span>
                  ${wh.secret ? `<span>HMAC 签名已配置</span>` : ""}
                </div>
              </div>
              <label class="switch">
                <input type="checkbox" data-wh-toggle="${escapeHtml(wh.id)}" ${wh.enabled ? "checked" : ""} />
                <span class="switch-track"></span>
              </label>
            </div>

            <div class="model-chips">${eventsHtml}</div>

            ${wh.last_error ? `<div class="inline-error mono">${escapeHtml(wh.last_error)}</div>` : ""}

            <div class="node-card-actions">
              <div class="field-hint mono">
                ${wh.last_triggered_at ? `最近推送 ${escapeHtml(fmtTime(wh.last_triggered_at))}` : "点击右侧发送测试通知验证连通性"}
              </div>
              <div class="node-actions-group">
                <button type="button" class="btn btn-xs btn-secondary" data-wh-test="${escapeHtml(wh.id)}">发送测试通知</button>
                <button type="button" class="btn btn-xs btn-ghost" data-wh-edit="${escapeHtml(wh.id)}">编辑</button>
                <button type="button" class="btn btn-xs btn-danger-outline" data-wh-del="${escapeHtml(wh.id)}">删除</button>
              </div>
            </div>
          </article>`;
      })
      .join("");

    container.querySelectorAll("[data-wh-toggle]").forEach((chk) => {
      chk.addEventListener("change", async () => {
        const id = chk.dataset.whToggle;
        try {
          await apiFetch(`/admin/api/webhooks/${encodeURIComponent(id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: chk.checked }),
          });
          toast(chk.checked ? "通知渠道已启用" : "通知渠道已暂停", "ok");
          await loadWebhooksView();
        } catch (err) {
          chk.checked = !chk.checked;
          toast(`更新状态失败：${err.message}`, "err");
        }
      });
    });

    container.querySelectorAll("[data-wh-test]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.whTest;
        btn.disabled = true;
        const old = btn.textContent;
        btn.textContent = "发送中…";
        try {
          const res = await apiFetch(`/admin/api/webhooks/${encodeURIComponent(id)}/test`, {
            method: "POST",
          });
          const status = res?.status_code ?? res?.status ?? (res?.ok ? 200 : 0);
          const lat = typeof res?.latency_ms === "number" ? ` · ${Math.round(res.latency_ms)}ms` : "";
          if (res?.ok === false) {
            toast(`测试通知返回失败 (HTTP ${status || "ERR"}${lat}): ${res?.error || "未知错误"}`, "err");
          } else {
            toast(`测试通知已送达 · HTTP ${status || 200}${lat}`, "ok");
          }
          await loadWebhooksView();
        } catch (err) {
          toast(`发送测试通知失败：${err.message}`, "err");
        } finally {
          btn.disabled = false;
          btn.textContent = old;
        }
      });
    });

    container.querySelectorAll("[data-wh-edit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rec = rv.webhooks.find((x) => x.id === btn.dataset.whEdit);
        if (rec) openWebhookModal(rec);
      });
    });

    container.querySelectorAll("[data-wh-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.whDel;
        const ok = await window.confirmActionModal({
          title: "删除告警通知渠道",
          message: "确认删除此 Webhook 告警通知渠道？",
          confirmText: "确认删除",
          danger: true,
        });
        if (!ok) return;
        try {
          await apiFetch(`/admin/api/webhooks/${encodeURIComponent(id)}`, { method: "DELETE" });
          toast("通知渠道已删除", "ok");
          await loadWebhooksView();
        } catch (err) {
          toast(`删除失败：${err.message}`, "err");
        }
      });
    });
  }

  function syncWebhookProviderHints() {
    const provider = $("webhookProviderSelect")?.value || "feishu";
    const meta = WEBHOOK_PROVIDERS[provider] || WEBHOOK_PROVIDERS.generic;
    if ($("webhookUrlInput")) $("webhookUrlInput").placeholder = meta.placeholder;
    if ($("webhookSecretHint")) $("webhookSecretHint").textContent = meta.secretHint;
  }

  function renderWebhookEventCheckboxes(selectedEvents = []) {
    const box = $("webhookEventsGrid");
    if (!box) return;
    const set = new Set(selectedEvents);
    box.innerHTML = WEBHOOK_EVENTS.map(
      (ev) => `
        <label class="wh-event-chk">
          <input type="checkbox" value="${escapeHtml(ev.id)}" ${set.has(ev.id) ? "checked" : ""} />
          <span class="wh-event-label">${escapeHtml(ev.label)}</span>
          <span class="wh-event-code mono">${escapeHtml(ev.id)}</span>
        </label>`
    ).join("");
  }

  function openWebhookModal(record = null) {
    $("webhookModalTitle").textContent = record ? "编辑告警通知渠道" : "添加告警通知渠道 (Webhook)";
    $("webhookEditId").value = record?.id || "";
    $("webhookNameInput").value = record?.name || "";
    $("webhookProviderSelect").value = record?.provider || "feishu";
    $("webhookUrlInput").value = record?.url || "";
    $("webhookSecretInput").value = record?.secret || "";
    $("webhookEnabledInput").checked = record ? Boolean(record.enabled) : true;
    const defaultEvents = record
      ? record.events || []
      : ["deploy_failed", "circuit_open", "low_cu_balance", "orphan_detected", "auto_idle_stopped"];
    renderWebhookEventCheckboxes(defaultEvents);
    syncWebhookProviderHints();
    openModal("webhookModal");
  }

  // ========================================================================
  // WIRE EVENTS ONCE
  // ========================================================================
  function wireOnce() {
    // Routing & Mappings
    $("btnOpenMappingModal")?.addEventListener("click", () => openMappingModal(null));
    $("btnOpenGroupModal")?.addEventListener("click", () => openGroupModal(null));
    $("btnRefreshRouting")?.addEventListener("click", loadRoutingView);

    $("btnConfirmMapping")?.addEventListener("click", async () => {
      const editId = $("mappingEditId").value.trim();
      const alias = $("mappingAliasInput").value.trim();
      const target_model = $("mappingTargetInput").value.trim();
      if (!alias || !target_model) {
        toast("请填写请求别名与目标模型 ID", "warn");
        return;
      }
      const payload = {
        alias,
        target_model,
        match_type: $("mappingMatchType").value || "exact",
        node_id: $("mappingNodeSelect").value || null,
        priority: parseInt($("mappingPriorityInput").value || "10", 10),
        enabled: $("mappingEnabledInput").checked,
        notes: $("mappingNotesInput").value.trim(),
      };
      const btn = $("btnConfirmMapping");
      btn.disabled = true;
      try {
        if (editId) {
          await apiFetch(`/admin/api/model-mappings/${encodeURIComponent(editId)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          toast("模型映射规则已更新", "ok");
        } else {
          await apiFetch("/admin/api/model-mappings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          toast("模型映射规则已创建", "ok");
        }
        closeAllModals();
        await loadMappings();
        if (onModelsCatalogStale) onModelsCatalogStale();
      } catch (err) {
        toast(`保存映射规则失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });

    $("btnConfirmGroup")?.addEventListener("click", async () => {
      const editId = $("groupEditId").value.trim();
      const name = $("groupNameInput").value.trim();
      if (!name) {
        toast("请填写分组名称", "warn");
        return;
      }
      const payload = {
        name,
        routing_strategy: $("groupStrategySelect").value || "least-busy",
        max_concurrency: Math.max(0, parseInt($("groupConcurrencyInput").value || "0", 10)),
        priority: parseInt($("groupPriorityInput").value || "10", 10),
        description: $("groupDescInput").value.trim(),
      };
      const btn = $("btnConfirmGroup");
      btn.disabled = true;
      try {
        if (editId) {
          await apiFetch(`/admin/api/groups/${encodeURIComponent(editId)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          toast("渠道分组已更新", "ok");
        } else {
          await apiFetch("/admin/api/groups", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          toast("渠道分组已创建", "ok");
        }
        closeAllModals();
        await loadGroups();
      } catch (err) {
        toast(`保存分组失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });

    // Task Queue & Batch Submit
    $("taskStatusFilterPills")?.querySelectorAll(".filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        $("taskStatusFilterPills").querySelectorAll(".filter-pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        rv.taskFilterStatus = pill.dataset.taskStatus || "all";
        renderTasksTable();
      });
    });

    $("taskTypeFilter")?.addEventListener("change", (e) => {
      rv.taskFilterType = e.target.value || "all";
      renderTasksTable();
    });

    $("btnRefreshTasks")?.addEventListener("click", loadTasksView);
    $("btnOpenBatchModal")?.addEventListener("click", openBatchModal);

    $("batchTypeTabs")?.querySelectorAll(".seg-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        rv.batchTaskType = btn.dataset.batchType === "video" ? "video" : "image";
        syncBatchModalFields();
      });
    });

    $("batchPromptsInput")?.addEventListener("input", updateBatchPromptCount);

    $("btnConfirmBatchSubmit")?.addEventListener("click", async () => {
      const lines = ($("batchPromptsInput")?.value || "")
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
      if (!lines.length) {
        toast("请至少输入一条提示词（每行一条）", "warn");
        return;
      }
      const isVideo = rv.batchTaskType === "video";
      const model = $("batchModelSelect")?.value || (isVideo ? "minimax-h3" : "qwen-image-2.1-turbo");
      const priority = parseInt($("batchPriorityInput")?.value || "10", 10);
      const max_retries = Math.max(0, parseInt($("batchMaxRetriesInput")?.value || "2", 10));

      const params = isVideo
        ? {
            mode: "t2v",
            precision: $("batchVideoPrecision")?.value || "bf16",
            speed: $("batchVideoSpeed")?.value || "turbo_8",
            duration: parseFloat($("batchVideoDuration")?.value || "5"),
            width: parseInt(($("batchVideoResolution")?.value || "1344x768").split("x")[0], 10),
            height: parseInt(($("batchVideoResolution")?.value || "1344x768").split("x")[1], 10),
          }
        : {
            size: $("batchImageSize")?.value || "1024x1024",
            steps: parseInt($("batchImageSteps")?.value || "8", 10),
          };

      const btn = $("btnConfirmBatchSubmit");
      btn.disabled = true;
      btn.textContent = "正在入队…";
      try {
        const res = await apiFetch("/admin/api/tasks/batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            task_type: rv.batchTaskType,
            model,
            prompts: lines,
            params,
            priority,
            max_retries,
          }),
        });
        const count = res?.count ?? res?.tasks?.length ?? lines.length;
        closeAllModals();
        toast(`已批量入队 ${count} 个${isVideo ? "音视频" : "图像"}任务`, "ok");
        await loadTasksView();
      } catch (err) {
        toast(`批量提交失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "确认批量提交";
      }
    });

    // Webhooks
    $("btnOpenWebhookModal")?.addEventListener("click", () => openWebhookModal(null));
    $("btnRefreshWebhooks")?.addEventListener("click", loadWebhooksView);
    $("webhookProviderSelect")?.addEventListener("change", syncWebhookProviderHints);

    $("btnWebhookSelectAllEvents")?.addEventListener("click", () => {
      $("webhookEventsGrid")?.querySelectorAll("input[type=checkbox]").forEach((c) => { c.checked = true; });
    });
    $("btnWebhookSelectAlertEvents")?.addEventListener("click", () => {
      const alerts = new Set(WEBHOOK_EVENTS.filter((e) => e.severity === "alert").map((e) => e.id));
      $("webhookEventsGrid")?.querySelectorAll("input[type=checkbox]").forEach((c) => {
        c.checked = alerts.has(c.value);
      });
    });

    $("btnConfirmWebhook")?.addEventListener("click", async () => {
      const editId = $("webhookEditId").value.trim();
      const name = $("webhookNameInput").value.trim();
      const url = $("webhookUrlInput").value.trim();
      if (!name || !url) {
        toast("请填写通知渠道名称与 Webhook URL", "warn");
        return;
      }
      const events = [...($("webhookEventsGrid")?.querySelectorAll("input[type=checkbox]:checked") || [])].map(
        (c) => c.value
      );
      const payload = {
        name,
        provider: $("webhookProviderSelect").value || "generic",
        url,
        secret: $("webhookSecretInput").value.trim() || null,
        events,
        enabled: $("webhookEnabledInput").checked,
      };
      const btn = $("btnConfirmWebhook");
      btn.disabled = true;
      try {
        if (editId) {
          await apiFetch(`/admin/api/webhooks/${encodeURIComponent(editId)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          toast("告警通知渠道已更新", "ok");
        } else {
          await apiFetch("/admin/api/webhooks", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          toast("告警通知渠道已创建", "ok");
        }
        closeAllModals();
        await loadWebhooksView();
      } catch (err) {
        toast(`保存通知渠道失败：${err.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });
  }

  wireOnce();

  return {
    loadRoutingView,
    loadGroups,
    loadMappings,
    renderRoutingStrategyCards,
    loadTasksView,
    loadWebhooksView,
    getGroups: () => rv.groups,
    getMappings: () => rv.mappings,
  };
}
