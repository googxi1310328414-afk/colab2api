/* ==========================================================================
   Colab2API · Recipe Studio, ComfyUI Workflow Importer, Config Backup/Restore
   & Optional Admin Password Security Gate (Round 3)
   ========================================================================== */

const SAMPLE_COMFY_WORKFLOW = {
  "3": {
    "class_type": "KSampler",
    "inputs": {
      "seed": 42,
      "steps": 20,
      "cfg": 7.0,
      "sampler_name": "euler",
      "scheduler": "normal",
      "denoise": 1.0,
      "model": ["4", 0],
      "positive": ["6", 0],
      "negative": ["7", 0],
      "latent_image": ["5", 0],
    },
  },
  "4": {
    "class_type": "CheckpointLoaderSimple",
    "inputs": { "ckpt_name": "sdxl_base_1.0.safetensors" },
  },
  "5": {
    "class_type": "EmptyLatentImage",
    "inputs": { "width": 1024, "height": 1024, "batch_size": 1 },
  },
  "6": {
    "class_type": "CLIPTextEncode",
    "inputs": { "text": "Minimalist studio photography, architectural concrete", "clip": ["4", 1] },
  },
  "7": {
    "class_type": "CLIPTextEncode",
    "inputs": { "text": "blurry, low quality, watermark", "clip": ["4", 1] },
  },
  "8": {
    "class_type": "VAEDecode",
    "inputs": { "samples": ["3", 0], "vae": ["4", 2] },
  },
  "9": {
    "class_type": "SaveImage",
    "inputs": { "filename_prefix": "colab2api_custom", "images": ["8", 0] },
  },
};

const CATEGORY_LABELS = {
  video: "音视频 Video",
  image: "图像 Image",
  llm: "大模型 LLM",
  general: "通用 General",
};

const BACKEND_LABELS = {
  comfyui: "ComfyUI",
  qwen_http: "Diffusers HTTP",
  flux_http: "FLUX.2 HTTP",
  openai_http: "vLLM OpenAI HTTP",
};

export function createRecipeStudioController(deps) {
  const {
    apiFetch,
    extractList,
    toast,
    escapeHtml,
    openModal,
    closeAllModals,
    openDeployWizard,
    onRecipesChanged,
    onConfigImported,
    onAuthUnlocked,
  } = deps;

  const $ = (id) => document.getElementById(id);

  const rs = {
    recipes: [],
    categoryFilter: "all",
    search: "",
    // ComfyUI importer state
    scannedWorkflow: null,
    scannedBindings: {},
    scannedNodes: [],
    // Config backup/restore
    pendingImportBundle: null,
    // Admin auth state
    authStatus: { enabled: false, authenticated: true, local_only: false },
  };

  // ========================================================================
  // 1. RECIPE STUDIO CATALOG & CRUD
  // ========================================================================
  async function loadAllRecipes(silent = false) {
    try {
      let data;
      try {
        data = await apiFetch("/admin/api/recipes/all");
      } catch (err) {
        if (err.status === 401) throw err;
        data = await apiFetch("/admin/api/recipes");
      }
      const list = extractList(data, "items", "recipes");
      if (list.length) {
        rs.recipes = list;
        if (onRecipesChanged) onRecipesChanged(list);
      }
      renderRecipeStudio();
      return rs.recipes;
    } catch (err) {
      if (!silent && err.status !== 401) {
        toast(`加载配方目录失败：${err.message}`, "err");
      }
      return rs.recipes;
    }
  }

  function isBuiltInRecipe(r) {
    if (typeof r.is_builtin === "boolean") return r.is_builtin;
    if (typeof r.builtin === "boolean") return r.builtin;
    if (r.source === "custom") return false;
    if (r.source === "builtin") return true;
    return ["minimax-h3", "qwen-image-2.1", "flux-2", "vllm-openai", "comfyui-base"].includes(r.id);
  }

  function renderRecipeStudio() {
    const grid = $("recipeStudioGrid");
    const badge = $("navRecipesBadge");
    if (badge) badge.textContent = String(rs.recipes.length);
    if (!grid) return;

    const q = rs.search.trim().toLowerCase();
    const list = rs.recipes.filter((r) => {
      const builtIn = isBuiltInRecipe(r);
      if (rs.categoryFilter === "custom" && builtIn) return false;
      if (rs.categoryFilter !== "all" && rs.categoryFilter !== "custom") {
        const cat = String(r.category || "general").toLowerCase();
        if (cat !== rs.categoryFilter) return false;
      }
      if (q) {
        const hay = `${r.id} ${r.name} ${r.short_description || ""} ${r.description || ""} ${r.backend_type || ""} ${(r.models || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const summaryEl = $("recipeStudioSummary");
    if (summaryEl) {
      const customCnt = rs.recipes.filter((r) => !isBuiltInRecipe(r)).length;
      summaryEl.textContent = `共 ${rs.recipes.length} 个配方 · ${rs.recipes.length - customCnt} 内置 · ${customCnt} 自定义`;
    }

    if (!list.length) {
      grid.innerHTML = `
        <div class="panel" style="grid-column: 1 / -1;">
          <div class="empty-block">
            <h3>暂无匹配的模型配方</h3>
            <p>可清除筛选条件，或点击右上角「新建自定义配方」/「导入 ComfyUI Workflow JSON」快速扩展模型库。</p>
          </div>
        </div>`;
      return;
    }

    grid.innerHTML = list
      .map((r) => {
        const builtIn = isBuiltInRecipe(r);
        const hasWorkflow = Boolean(r.workflow_json || (r.workflow_bindings && Object.keys(r.workflow_bindings).length));
        const models = Array.isArray(r.models) ? r.models : [];
        const modelsHtml = models.map((m) => `<span class="model-chip">${escapeHtml(m)}</span>`).join("");
        const backendLabel = BACKEND_LABELS[r.backend_type] || r.backend_type || "comfyui";
        const catLabel = CATEGORY_LABELS[String(r.category || "general").toLowerCase()] || r.category || "General";
        const disabledCls = r.enabled === false ? "is-disabled-recipe" : "";

        return `
          <article class="studio-recipe-card ${disabledCls}">
            <div class="node-card-top">
              <div>
                <div class="node-title-row">
                  <span class="node-name">${escapeHtml(r.name || r.id)}</span>
                  <span class="status-pill ${builtIn ? "pill-cobalt" : "pill-online"}">${builtIn ? "内置 Built-in" : "自定义 Custom"}</span>
                  ${hasWorkflow ? `<span class="tag-chip tag-drive">ComfyUI Workflow</span>` : ""}
                  ${r.enabled === false ? `<span class="status-pill pill-stopped">已停用</span>` : ""}
                </div>
                <div class="node-meta-line mono">
                  <span>ID: ${escapeHtml(r.id)}</span>
                  <span>引擎: ${escapeHtml(backendLabel)}</span>
                  <span>分类: ${escapeHtml(catLabel)}</span>
                  <span>端口 :${escapeHtml(r.default_port || 8188)}</span>
                </div>
              </div>
              ${
                !builtIn
                  ? `<label class="switch" title="启停自定义配方">
                      <input type="checkbox" data-recipe-toggle="${escapeHtml(r.id)}" ${r.enabled !== false ? "checked" : ""} />
                      <span class="switch-track"></span>
                    </label>`
                  : ""
              }
            </div>

            <p class="studio-recipe-desc">${escapeHtml(r.short_description || r.description || "无配方描述")}</p>

            <div class="studio-recipe-specs mono">
              <span>推荐 GPU: <strong>${escapeHtml(r.recommended_gpu || "L4")}</strong></span>
              <span>显存 ≥ ${escapeHtml(r.min_vram_gb || 16)} GB</span>
              <span>约 ${Number(r.estimated_cu_per_hr || 4.8).toFixed(1)} CU/hr</span>
              <span>部署 ~${escapeHtml(r.estimated_deploy_minutes || 5)}m</span>
            </div>

            <div class="model-chips">
              ${modelsHtml || `<span class="field-hint">未指定暴露模型 ID</span>`}
            </div>

            <div class="node-card-actions">
              <div class="node-actions-group">
                <button type="button" class="btn btn-xs btn-primary" data-rs-deploy="${escapeHtml(r.id)}" ${r.enabled === false ? "disabled" : ""}>一键部署</button>
                <button type="button" class="btn btn-xs btn-secondary" data-rs-clone="${escapeHtml(r.id)}">克隆编辑</button>
                ${!builtIn ? `<button type="button" class="btn btn-xs btn-ghost" data-rs-edit="${escapeHtml(r.id)}">编辑</button>` : ""}
              </div>
              <div class="node-actions-group">
                ${!builtIn ? `<button type="button" class="btn btn-xs btn-danger-outline" data-rs-delete="${escapeHtml(r.id)}">删除</button>` : ""}
              </div>
            </div>
          </article>`;
      })
      .join("");

    grid.querySelectorAll("[data-rs-deploy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (openDeployWizard) openDeployWizard(btn.dataset.rsDeploy);
      });
    });

    grid.querySelectorAll("[data-rs-clone]").forEach((btn) => {
      btn.addEventListener("click", () => cloneRecipe(btn.dataset.rsClone));
    });

    grid.querySelectorAll("[data-rs-edit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rec = rs.recipes.find((x) => x.id === btn.dataset.rsEdit);
        if (rec) openRecipeEditorModal(rec);
      });
    });

    grid.querySelectorAll("[data-recipe-toggle]").forEach((chk) => {
      chk.addEventListener("change", async () => {
        const id = chk.dataset.recipeToggle;
        try {
          await apiFetch(`/admin/api/recipes/${encodeURIComponent(id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: chk.checked }),
          });
          toast(chk.checked ? "自定义配方已启用" : "自定义配方已停用", "ok");
          await loadAllRecipes(true);
        } catch (err) {
          chk.checked = !chk.checked;
          toast(`切换配方状态失败：${err.message}`, "err");
        }
      });
    });

    grid.querySelectorAll("[data-rs-delete]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.rsDelete;
        const ok = await window.confirmActionModal({
          title: "删除自定义配方",
          message: `确认永久删除自定义配方「${id}」？（已部署节点不会自动停机）`,
          confirmText: "确认删除",
          danger: true,
        });
        if (!ok) return;
        try {
          await apiFetch(`/admin/api/recipes/${encodeURIComponent(id)}`, { method: "DELETE" });
          toast(`已删除配方 ${id}`, "ok");
          await loadAllRecipes(true);
        } catch (err) {
          toast(`删除配方失败：${err.message}`, "err");
        }
      });
    });
  }

  async function cloneRecipe(sourceId) {
    try {
      const res = await apiFetch(`/admin/api/recipes/${encodeURIComponent(sourceId)}/clone`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const cloned = res?.recipe || res;
      toast(`已克隆配方为 ${cloned?.id || "新副本"}`, "ok");
      await loadAllRecipes(true);
      if (cloned && cloned.id) {
        const fresh = rs.recipes.find((x) => x.id === cloned.id) || cloned;
        openRecipeEditorModal(fresh);
      }
    } catch (err) {
      toast(`克隆配方失败：${err.message}`, "err");
    }
  }

  function openRecipeEditorModal(record = null) {
    const isEdit = Boolean(record && record.id);
    $("recipeModalTitle").textContent = isEdit ? `编辑自定义配方：${record.id}` : "新建自定义模型配方";
    $("recipeEditMode").value = isEdit ? "edit" : "create";
    $("recipeIdInput").value = record?.id || "";
    $("recipeIdInput").disabled = isEdit;
    $("recipeNameInput").value = record?.name || "";
    $("recipeShortDescInput").value = record?.short_description || "";
    $("recipeCategorySelect").value = record?.category || "image";
    $("recipeBackendSelect").value = record?.backend_type || "comfyui";
    $("recipeGpuSelect").value = record?.recommended_gpu || "L4";
    $("recipePortInput").value = String(record?.default_port ?? 8188);
    $("recipeMinVramInput").value = String(record?.min_vram_gb ?? 16);
    $("recipeModelsInput").value = Array.isArray(record?.models) ? record.models.join(", ") : "";
    $("recipeDefaultConfigInput").value = record?.default_config && Object.keys(record.default_config).length
      ? JSON.stringify(record.default_config, null, 2)
      : "{}";
    $("recipeSetupScriptInput").value = record?.setup_script || "";
    $("recipeDownloadScriptInput").value = record?.download_script || "";
    $("recipeStartScriptInput").value = record?.start_script || "";
    $("recipeEnabledInput").checked = record ? record.enabled !== false : true;
    openModal("recipeEditorModal");
  }

  async function saveRecipeFromModal() {
    const mode = $("recipeEditMode").value;
    const id = $("recipeIdInput").value.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "");
    const name = $("recipeNameInput").value.trim();
    if (!name) {
      toast("请填写配方名称", "warn");
      return;
    }

    let defaultConfig = {};
    const cfgRaw = $("recipeDefaultConfigInput").value.trim();
    if (cfgRaw) {
      try {
        defaultConfig = JSON.parse(cfgRaw);
      } catch (err) {
        toast(`默认配置 JSON 格式有误：${err.message}`, "err");
        return;
      }
    }

    const modelsRaw = $("recipeModelsInput").value.trim();
    const models = modelsRaw ? modelsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [id || "custom-model"];
    const gpu = $("recipeGpuSelect").value || "L4";

    const payload = {
      name,
      short_description: $("recipeShortDescInput").value.trim(),
      description: $("recipeShortDescInput").value.trim(),
      category: $("recipeCategorySelect").value || "general",
      backend_type: $("recipeBackendSelect").value || "comfyui",
      recommended_gpu: gpu,
      supported_gpus: [gpu, "L4", "A100", "G4"].filter((v, i, a) => a.indexOf(v) === i),
      default_port: parseInt($("recipePortInput").value || "8188", 10) || 8188,
      min_vram_gb: parseInt($("recipeMinVramInput").value || "16", 10) || 16,
      models,
      default_config: defaultConfig,
      setup_script: $("recipeSetupScriptInput").value || null,
      download_script: $("recipeDownloadScriptInput").value || null,
      start_script: $("recipeStartScriptInput").value || null,
      enabled: $("recipeEnabledInput").checked,
    };
    if (mode !== "edit" && id) payload.id = id;

    const btn = $("btnConfirmRecipeSave");
    btn.disabled = true;
    try {
      if (mode === "edit") {
        await apiFetch(`/admin/api/recipes/${encodeURIComponent(id)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        toast(`配方 ${id} 已更新`, "ok");
      } else {
        await apiFetch("/admin/api/recipes", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        toast("自定义配方已创建", "ok");
      }
      closeAllModals();
      await loadAllRecipes(true);
    } catch (err) {
      toast(`保存配方失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  }

  // ========================================================================
  // 2. COMFYUI WORKFLOW JSON AUTO-IMPORTER
  // ========================================================================
  function openComfyImporterModal() {
    rs.scannedWorkflow = null;
    rs.scannedBindings = {};
    rs.scannedNodes = [];
    if ($("comfyJsonFileInput")) $("comfyJsonFileInput").value = "";
    if ($("comfyJsonTextarea")) $("comfyJsonTextarea").value = "";
    if ($("comfyRecipeIdInput")) $("comfyRecipeIdInput").value = "";
    if ($("comfyRecipeNameInput")) $("comfyRecipeNameInput").value = "";
    if ($("comfyModelsInput")) $("comfyModelsInput").value = "";
    if ($("comfyBindingsBox")) {
      $("comfyBindingsBox").innerHTML = `<div class="field-hint">粘贴或上传 ComfyUI API 格式 JSON 后，点击「自动扫描节点参数」自动识别 Prompt / Seed / Steps / 分辨率绑定。</div>`;
    }
    if ($("btnSaveComfyRecipe")) $("btnSaveComfyRecipe").disabled = true;
    openModal("comfyImporterModal");
  }

  function renderDetectedBindings(bindings, nodesInfo = [], warnings = [], nodeCount = 0) {
    const box = $("comfyBindingsBox");
    if (!box) return;
    const keys = ["prompt", "negative_prompt", "seed", "steps", "cfg_scale", "width", "height", "batch_size", "input_image", "frames"];
    const mergedKeys = [...new Set([...keys, ...Object.keys(bindings || {})])];

    const warnHtml = Array.isArray(warnings) && warnings.length
      ? `<div class="inline-error" style="margin-bottom:10px;">${warnings.map((w) => escapeHtml(w)).join("；")}</div>`
      : "";

    const rowsHtml = mergedKeys
      .map((param) => {
        const b = bindings?.[param] || null;
        const nodeId = typeof b === "object" && b !== null ? (b.node_id ?? b.node ?? "") : (typeof b === "string" ? b : "");
        const fieldName = typeof b === "object" && b !== null ? (b.field ?? b.input_key ?? b.input ?? "") : "";
        const classType = typeof b === "object" && b !== null ? (b.class_type || "") : "";
        return `
          <tr>
            <td class="mono"><strong>${escapeHtml(param)}</strong></td>
            <td><input type="text" class="input-sm mono" data-bind-param="${escapeHtml(param)}" data-bind-field="node_id" value="${escapeHtml(nodeId)}" placeholder="节点 ID" style="width:92px;" /></td>
            <td><input type="text" class="input-sm mono" data-bind-param="${escapeHtml(param)}" data-bind-field="field" value="${escapeHtml(fieldName)}" placeholder="input 字段名" style="width:130px;" /></td>
            <td class="mono field-hint">${escapeHtml(classType || (nodeId ? "已匹配" : "未绑定"))}</td>
          </tr>`;
      })
      .join("");

    const totalNodes = nodeCount || (Array.isArray(nodesInfo) ? nodesInfo.length : 0);
    const summary = totalNodes ? `<div class="info-note mono" style="margin-bottom:10px;">已扫描 ${totalNodes} 个 ComfyUI 节点 · 自动识别 ${Object.keys(bindings || {}).length} 项参数绑定</div>` : "";

    box.innerHTML = `
      ${warnHtml}
      ${summary}
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>网关参数</th>
              <th>节点 ID</th>
              <th>输入键名 (field)</th>
              <th>识别节点类型</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>`;
  }

  async function scanComfyWorkflow() {
    const raw = ($("comfyJsonTextarea")?.value || "").trim();
    if (!raw) {
      toast("请先粘贴或上传 ComfyUI API Workflow JSON", "warn");
      return;
    }
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      toast(`JSON 解析失败：${err.message}`, "err");
      return;
    }

    const btn = $("btnScanComfyJson");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "扫描中…";
    }
    try {
      const res = await apiFetch("/admin/api/recipes/import-comfyui", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workflow_json: parsed }),
      });
      rs.scannedWorkflow = parsed;
      rs.scannedBindings = res?.workflow_bindings || res?.bindings || res?.suggested_bindings || {};
      rs.scannedNodes = res?.nodes_summary || res?.nodes || res?.detected_nodes || Object.keys(parsed);
      renderDetectedBindings(rs.scannedBindings, rs.scannedNodes, res?.warnings || [], res?.node_count || 0);
      const detectedCat = res?.detected_category || res?.category || res?.suggested_category;
      if ($("comfyCategorySelect") && detectedCat && ["image", "video"].includes(detectedCat)) {
        $("comfyCategorySelect").value = detectedCat;
      }
      if ($("comfyRecipeNameInput") && !$("comfyRecipeNameInput").value.trim()) {
        $("comfyRecipeNameInput").value = "我的 ComfyUI 自定义工作流";
      }
      if ($("comfyRecipeIdInput") && !$("comfyRecipeIdInput").value.trim()) {
        const slug = `comfy-wf-${Date.now().toString(36).slice(-4)}`;
        $("comfyRecipeIdInput").value = slug;
        if ($("comfyModelsInput") && !$("comfyModelsInput").value.trim()) {
          $("comfyModelsInput").value = slug;
        }
      }
      if ($("btnSaveComfyRecipe")) $("btnSaveComfyRecipe").disabled = false;
      toast(`自动识别 ${Object.keys(rs.scannedBindings).length} 项参数绑定，可微调后保存`, "ok");
    } catch (err) {
      toast(`扫描 ComfyUI 工作流失败：${err.message}`, "err");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "自动扫描节点参数";
      }
    }
  }

  function collectEditedBindings() {
    const out = {};
    const box = $("comfyBindingsBox");
    if (!box) return out;
    const rows = {};
    box.querySelectorAll("[data-bind-param]").forEach((inp) => {
      const p = inp.dataset.bindParam;
      const f = inp.dataset.bindField;
      if (!rows[p]) rows[p] = {};
      rows[p][f] = inp.value.trim();
    });
    for (const [param, val] of Object.entries(rows)) {
      if (val.node_id && val.field) {
        out[param] = {
          node_id: val.node_id,
          field: val.field,
        };
      }
    }
    return out;
  }

  async function saveComfyWorkflowRecipe() {
    if (!rs.scannedWorkflow) {
      toast("请先扫描 ComfyUI Workflow JSON", "warn");
      return;
    }
    const name = ($("comfyRecipeNameInput")?.value || "").trim();
    const id = ($("comfyRecipeIdInput")?.value || "").trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "-");
    if (!name) {
      toast("请填写工作流配方名称", "warn");
      return;
    }
    const modelsRaw = ($("comfyModelsInput")?.value || "").trim();
    const models = modelsRaw ? modelsRaw.split(",").map((s) => s.trim()).filter(Boolean) : [id || "comfy-custom"];
    const bindings = collectEditedBindings();

    const btn = $("btnSaveComfyRecipe");
    btn.disabled = true;
    try {
      await apiFetch("/admin/api/recipes/import-comfyui/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          id: id || undefined,
          name,
          short_description: `ComfyUI Workflow 导入配方 (${Object.keys(bindings).length} 项绑定参数)`,
          category: $("comfyCategorySelect")?.value || "image",
          recommended_gpu: $("comfyGpuSelect")?.value || "L4",
          models,
          workflow_json: rs.scannedWorkflow,
          workflow_bindings: bindings,
          enabled: true,
        }),
      });
      closeAllModals();
      toast(`已保存 ComfyUI 配方「${name}」，现可通过 /v1/* 模型直接调用`, "ok");
      await loadAllRecipes(true);
    } catch (err) {
      toast(`保存 ComfyUI 工作流配方失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  }

  // ========================================================================
  // 3. SANITIZED CONFIG BACKUP / RESTORE (WITH DRY-RUN DIFF PREVIEW)
  // ========================================================================
  async function exportConfigBackup(includeSecrets = false) {
    try {
      const data = await apiFetch(`/admin/api/config/export?include_secrets=${includeSecrets ? "true" : "false"}`);
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const stamp = new Date().toISOString().slice(0, 10);
      a.download = `colab2api-config-${stamp}${includeSecrets ? "-with-secrets" : "-sanitized"}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      toast(includeSecrets ? "已导出完整配置 JSON（含密钥，请妥善保管）" : "已导出脱敏配置 JSON", "ok");
    } catch (err) {
      toast(`导出配置失败：${err.message}`, "err");
    }
  }

  function renderDiffPreview(diff) {
    const box = $("configDiffPreview");
    if (!box) return;
    box.classList.remove("hidden");

    const formatItem = (item) => {
      if (typeof item === "string") return item;
      if (item && typeof item === "object") {
        const sec = item.section ? `[${item.section}] ` : "";
        const label = item.name || item.id || JSON.stringify(item);
        const ch = Array.isArray(item.changes) && item.changes.length ? ` (${item.changes.join(", ")})` : "";
        return `${sec}${label}${ch}`;
      }
      return String(item);
    };

    const normalizeSection = (val) => {
      if (Array.isArray(val)) return val.map(formatItem);
      if (val && typeof val === "object") {
        const out = [];
        for (const [k, v] of Object.entries(val)) {
          if (Array.isArray(v)) v.forEach((item) => out.push(`[${k}] ${formatItem(item)}`));
          else if (typeof v === "number" && v > 0) out.push(`[${k}] ${v} 项`);
          else if (v) out.push(`[${k}] ${String(v)}`);
        }
        return out;
      }
      return [];
    };

    const added = normalizeSection(diff?.added);
    const updated = normalizeSection(diff?.updated);
    const removed = normalizeSection(diff?.removed);
    const unchanged = normalizeSection(diff?.unchanged);
    const warnings = Array.isArray(diff?.warnings) ? diff.warnings : [];

    box.innerHTML = `
      <div class="diff-summary-head">
        <strong>变更差异预览 (Dry-Run Diff)</strong>
        <div class="diff-pills mono">
          <span class="status-pill pill-online">+${added.length} 新增</span>
          <span class="status-pill pill-cobalt">~${updated.length} 更新</span>
          ${removed.length ? `<span class="status-pill pill-error">-${removed.length} 移除</span>` : ""}
          <span class="status-pill pill-idle">${unchanged.length} 未变</span>
          ${warnings.length ? `<span class="status-pill pill-busy">${warnings.length} 提示</span>` : ""}
        </div>
      </div>
      ${warnings.length ? `<div class="diff-warnings">${warnings.map((w) => `<div>⚠ ${escapeHtml(w)}</div>`).join("")}</div>` : ""}
      <div class="diff-cols mono">
        <div class="diff-col">
          <div class="diff-col-title is-add">新增 (added)</div>
          ${added.length ? added.map((x) => `<div class="diff-line">+ ${escapeHtml(x)}</div>`).join("") : `<div class="field-hint">无新增项</div>`}
        </div>
        <div class="diff-col">
          <div class="diff-col-title is-upd">更新 (updated)${removed.length ? " / 移除" : ""}</div>
          ${updated.map((x) => `<div class="diff-line">~ ${escapeHtml(x)}</div>`).join("")}
          ${removed.map((x) => `<div class="diff-line text-danger">- ${escapeHtml(x)}</div>`).join("")}
          ${!updated.length && !removed.length ? `<div class="field-hint">无变更项</div>` : ""}
        </div>
      </div>`;
  }

  async function runConfigImport(dryRun = true) {
    const raw = ($("configImportJsonInput")?.value || "").trim();
    if (!raw) {
      toast("请先上传或粘贴配置备份 JSON", "warn");
      return;
    }
    let bundle;
    try {
      bundle = JSON.parse(raw);
    } catch (err) {
      toast(`配置 JSON 解析失败：${err.message}`, "err");
      return;
    }

    const mode = $("configImportMode")?.value || "merge";
    if (!dryRun) {
      const ok = await window.confirmActionModal({
        title: mode === "replace" ? "确认覆盖导入配置？" : "确认合并导入配置？",
        message:
          mode === "replace"
            ? "Replace 模式将覆盖现有分组、映射、自定义配方与通知渠道配置，是否继续？"
            : "Merge 模式将把备份中的设置、映射与自定义配方合并写入当前数据库，是否继续？",
        confirmText: "确认应用导入",
        danger: mode === "replace",
      });
      if (!ok) return;
    }

    const btn = dryRun ? $("btnConfigDryRun") : $("btnConfigApplyImport");
    if (btn) btn.disabled = true;
    try {
      const res = await apiFetch(
        `/admin/api/config/import?dry_run=${dryRun ? "true" : "false"}&mode=${encodeURIComponent(mode)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(bundle),
        }
      );
      rs.pendingImportBundle = bundle;
      renderDiffPreview(res);
      if (dryRun) {
        if ($("btnConfigApplyImport")) $("btnConfigApplyImport").disabled = false;
        toast("Dry-Run 差异预览已生成，数据库尚未修改", "ok");
      } else {
        toast("配置备份已成功导入并生效", "ok");
        await loadAllRecipes(true);
        if (onConfigImported) await onConfigImported();
      }
    } catch (err) {
      toast(`${dryRun ? "差异预览" : "导入配置"}失败：${err.message}`, "err");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  // ========================================================================
  // 4. OPTIONAL ADMIN PASSWORD PROTECTION & FULL-SCREEN LOGIN OVERLAY
  // ========================================================================
  async function loadAdminAuthStatus() {
    try {
      const status = await apiFetch("/admin/api/auth/status");
      rs.authStatus = {
        enabled: Boolean(status?.enabled),
        authenticated: status?.authenticated !== false,
        env_locked: Boolean(status?.env_locked || status?.env_managed || status?.from_env),
        local_only: Boolean(status?.local_only),
        https_detected: Boolean(status?.https_detected),
      };
      renderAdminAuthCard();
      if (rs.authStatus.enabled && !rs.authStatus.authenticated) {
        showAdminLoginGate("管理员密码保护已启用，请登录后继续管理控制台。");
      } else if (rs.authStatus.local_only && !rs.authStatus.authenticated) {
        showAdminLoginGate(
          "未设置管理员密码，管理 API 目前只接受网关本机直连。请设置 COLAB2API_ADMIN_PASSWORD 后重启，或在网关本机打开控制台设置密码。",
          { localOnlyBlocked: true }
        );
      } else {
        hideAdminLoginGate();
      }
      return rs.authStatus;
    } catch (_) {
      return rs.authStatus;
    }
  }

  function renderAdminAuthCard() {
    const pill = $("adminAuthStatusPill");
    const hint = $("adminAuthStatusDesc");
    const disableBtn = $("btnAdminAuthDisable");
    const logoutBtn = $("btnAdminAuthLogout");
    const setupBtn = $("btnAdminAuthSetup");
    const enabled = Boolean(rs.authStatus.enabled);

    if (pill) {
      pill.textContent = enabled
        ? "已保护 · 密码锁定"
        : (rs.authStatus.local_only ? "未启用 · 仅本机免密" : "未启用 · 开放模式");
      pill.className = `status-pill ${enabled ? "pill-online" : "pill-idle"}`;
    }
    if (hint) {
      hint.textContent = enabled
        ? (rs.authStatus.env_locked
            ? "当前由环境变量 COLAB2API_ADMIN_PASSWORD 强制保护；所有 /admin/api/* 均要求会话 Cookie 或 X-Admin-Token。"
            : "所有 /admin/api/* 管理接口均受 HttpOnly 签名会话 Cookie 或 X-Admin-Token 保护。")
        : (rs.authStatus.local_only
            ? "当前未设密码，管理 API 仅接受网关本机直连（远程与反代请求会被拒绝）；如需远程管理，请先设置管理员密码。"
            : "默认免密方便本地零门槛启动；部署到公网或团队 Linux 服务器时，强烈建议立即设置管理密码。");
    }
    if (setupBtn) setupBtn.textContent = enabled ? "更新管理密码" : "启用管理密码保护";
    if (disableBtn) {
      disableBtn.classList.toggle("hidden", !enabled);
      disableBtn.disabled = Boolean(rs.authStatus.env_locked);
      disableBtn.title = rs.authStatus.env_locked ? "由环境变量 COLAB2API_ADMIN_PASSWORD 强制启用，请移除环境变量后重启" : "";
    }
    if (logoutBtn) logoutBtn.classList.toggle("hidden", !enabled);
  }

  function showAdminLoginGate(message = "", opts = {}) {
    const overlay = $("adminLoginOverlay");
    if (!overlay) return;
    const localBlocked = Boolean(opts?.localOnlyBlocked);
    overlay.classList.add("open");
    const inputEl = $("adminLoginPasswordInput");
    const btnEl = $("btnAdminLoginSubmit");
    if (inputEl) {
      inputEl.disabled = localBlocked;
      const field = inputEl.closest(".form-field");
      if (field) field.classList.toggle("hidden", localBlocked);
    }
    if (btnEl) {
      btnEl.disabled = localBlocked;
      btnEl.classList.toggle("hidden", localBlocked);
    }
    const errEl = $("adminLoginError");
    if (errEl) {
      if (message) {
        errEl.textContent = message;
        errEl.classList.remove("hidden");
      } else {
        errEl.classList.add("hidden");
      }
    }
    if (!localBlocked) {
      requestAnimationFrame(() => $("adminLoginPasswordInput")?.focus());
    }
  }

  function hideAdminLoginGate() {
    const overlay = $("adminLoginOverlay");
    if (!overlay) return;
    overlay.classList.remove("open");
    const inputEl = $("adminLoginPasswordInput");
    const btnEl = $("btnAdminLoginSubmit");
    if (inputEl) {
      inputEl.value = "";
      inputEl.disabled = false;
      const field = inputEl.closest(".form-field");
      if (field) field.classList.remove("hidden");
    }
    if (btnEl) {
      btnEl.disabled = false;
      btnEl.classList.remove("hidden");
    }
    $("adminLoginError")?.classList.add("hidden");
  }

  async function submitAdminLogin() {
    const pwd = ($("adminLoginPasswordInput")?.value || "").trim();
    if (!pwd) {
      showAdminLoginGate("请输入管理员密码");
      return;
    }
    const btn = $("btnAdminLoginSubmit");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "验证中…";
    }
    try {
      await apiFetch("/admin/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password: pwd }),
      });
      rs.authStatus.enabled = true;
      rs.authStatus.authenticated = true;
      hideAdminLoginGate();
      renderAdminAuthCard();
      toast("管理员登录成功", "ok");
      if (onAuthUnlocked) await onAuthUnlocked();
    } catch (err) {
      showAdminLoginGate(err.message || "密码错误，请重试");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "解锁控制台";
      }
    }
  }

  async function setupAdminPassword() {
    const pwd = ($("adminNewPasswordInput")?.value || "").trim();
    const confirmPwd = ($("adminConfirmPasswordInput")?.value || "").trim();
    if (pwd.length < 6) {
      toast("管理员密码长度至少需要 6 位字符", "warn");
      return;
    }
    if (pwd !== confirmPwd) {
      toast("两次输入的密码不一致", "warn");
      return;
    }
    const btn = $("btnAdminAuthSetup");
    btn.disabled = true;
    try {
      const res = await apiFetch("/admin/api/auth/setup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password: pwd }),
      });
      $("adminNewPasswordInput").value = "";
      $("adminConfirmPasswordInput").value = "";
      const tokBox = $("adminTokenRevealBox");
      if (tokBox && res?.admin_token) {
        tokBox.textContent = `自动化脚本 X-Admin-Token（请立即妥善保存）: ${res.admin_token}`;
        tokBox.classList.remove("hidden");
      }
      toast("管理员密码保护已启用并自动保持当前会话登录", "ok");
      await loadAdminAuthStatus();
    } catch (err) {
      toast(`设置管理员密码失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  }

  async function disableAdminPassword() {
    const ok = await window.confirmActionModal({
      title: "关闭管理员密码保护",
      message: "确认关闭管理员密码锁并恢复开放模式？（如部署在公网服务器存在安全风险）",
      confirmText: "确认关闭保护",
      danger: true,
    });
    if (!ok) return;
    try {
      await apiFetch("/admin/api/auth/disable", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      toast("已关闭管理员密码保护（恢复开放模式）", "warn");
      await loadAdminAuthStatus();
    } catch (err) {
      toast(`关闭密码保护失败：${err.message}`, "err");
    }
  }

  async function logoutAdmin() {
    try {
      await apiFetch("/admin/api/auth/logout", { method: "POST" });
      rs.authStatus.authenticated = false;
      renderAdminAuthCard();
      showAdminLoginGate("您已退出登录，请输入管理员密码重新进入。");
    } catch (err) {
      toast(`退出登录失败：${err.message}`, "err");
    }
  }

  // ========================================================================
  // EVENT WIRING
  // ========================================================================
  function wireOnce() {
    // Recipe Studio Filters & Modals
    $("recipeCategoryPills")?.querySelectorAll(".filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        $("recipeCategoryPills").querySelectorAll(".filter-pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        rs.categoryFilter = pill.dataset.recipeCat || "all";
        renderRecipeStudio();
      });
    });
    $("recipeSearchInput")?.addEventListener("input", (e) => {
      rs.search = e.target.value || "";
      renderRecipeStudio();
    });
    $("btnRefreshRecipes")?.addEventListener("click", () => loadAllRecipes());
    $("btnOpenNewRecipeModal")?.addEventListener("click", () => openRecipeEditorModal(null));
    $("btnConfirmRecipeSave")?.addEventListener("click", saveRecipeFromModal);

    // ComfyUI Workflow Importer
    $("btnOpenComfyImporter")?.addEventListener("click", openComfyImporterModal);
    $("btnLoadSampleComfyJson")?.addEventListener("click", () => {
      if ($("comfyJsonTextarea")) {
        $("comfyJsonTextarea").value = JSON.stringify(SAMPLE_COMFY_WORKFLOW, null, 2);
      }
      scanComfyWorkflow();
    });
    $("comfyJsonFileInput")?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => {
        if ($("comfyJsonTextarea")) $("comfyJsonTextarea").value = String(reader.result || "");
        if ($("comfyRecipeNameInput") && !$("comfyRecipeNameInput").value.trim()) {
          $("comfyRecipeNameInput").value = f.name.replace(/\.json$/i, "");
        }
        scanComfyWorkflow();
      };
      reader.readAsText(f);
    });
    $("btnScanComfyJson")?.addEventListener("click", scanComfyWorkflow);
    $("btnSaveComfyRecipe")?.addEventListener("click", saveComfyWorkflowRecipe);

    // Config Backup / Restore
    $("btnConfigExport")?.addEventListener("click", () => {
      const inc = Boolean($("configExportIncludeSecrets")?.checked);
      exportConfigBackup(inc);
    });
    $("configImportFileInput")?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => {
        if ($("configImportJsonInput")) $("configImportJsonInput").value = String(reader.result || "");
        runConfigImport(true);
      };
      reader.readAsText(f);
    });
    $("btnConfigDryRun")?.addEventListener("click", () => runConfigImport(true));
    $("btnConfigApplyImport")?.addEventListener("click", () => runConfigImport(false));

    // Admin Auth Card & Login Gate
    $("btnAdminAuthSetup")?.addEventListener("click", setupAdminPassword);
    $("btnAdminAuthDisable")?.addEventListener("click", disableAdminPassword);
    $("btnAdminAuthLogout")?.addEventListener("click", logoutAdmin);
    $("btnAdminLoginSubmit")?.addEventListener("click", submitAdminLogin);
    $("adminLoginPasswordInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        submitAdminLogin();
      }
    });
  }

  wireOnce();

  return {
    loadAllRecipes,
    openRecipeEditorModal,
    openComfyImporterModal,
    exportConfigBackup,
    loadAdminAuthStatus,
    showAdminLoginGate,
    hideAdminLoginGate,
    isLoginGateOpen: () => Boolean($("adminLoginOverlay")?.classList.contains("open")),
    getRecipes: () => rs.recipes,
  };
}
