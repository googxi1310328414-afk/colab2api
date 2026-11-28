/* ==========================================================================
   Colab2API · Zero-CDN Architectural SVG Analytics Charts (Round 2)
   Renders 4 precision telemetry charts on the Dashboard:
     1. 24h / 7d Traffic & Error Dual-Series Area/Line Chart
     2. Latency Trend Sparkline
     3. CU Burn & Pool Capacity Gauge + Hourly Burn Bars
     4. Model Distribution Horizontal Bar Chart
   Zero external chart libraries — pure inline SVG + interactive hover readout.
   ========================================================================== */

const MODEL_BAR_COLORS = [
  "var(--signal-cobalt, #1D4ED8)", // Signal Cobalt
  "var(--status-online, #059669)", // Emerald Online
  "var(--burn-amber, #D97706)", // Kilowatt Amber
  "#6366F1", // Precision Indigo
  "#14B8A6", // Slate Teal
  "#8B5CF6", // Deep Violet
  "#64748B", // Mineral Slate
];

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (m) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[m]));
}

function num(v, fallback = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function fmtCompact(v) {
  const n = num(v, 0);
  if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(Math.round(n));
}

function fmtBucketLabel(bucket, range) {
  if (!bucket) return "";
  const raw = String(bucket);
  // Matches ISO-like "2026-11-28T14:00:00Z" or "2026-11-28 14:00" or "2026-11-28T14"
  const m = raw.match(/(\d{4})-(\d{2})-(\d{2})[T\s](\d{2})/);
  if (m) {
    return range === "7d" ? `${m[2]}-${m[3]}` : `${m[4]}:00`;
  }
  const d = raw.match(/(\d{4})-(\d{2})-(\d{2})/);
  if (d) return `${d[2]}-${d[3]}`;
  return raw.slice(-5);
}

function fmtBucketFull(bucket) {
  if (!bucket) return "--";
  const raw = String(bucket);
  const m = raw.match(/(\d{4})-(\d{2})-(\d{2})[T\s](\d{2})(?::(\d{2}))?/);
  if (m) return `${m[2]}-${m[3]} ${m[4]}:${m[5] || "00"}`;
  return raw;
}

/**
 * Normalize various possible backend analytics payload shapes into one canonical model.
 */
export function normalizeAnalyticsPayload(raw, range = "24h") {
  const data = raw && typeof raw === "object" ? raw : {};
  const rawSeries =
    (Array.isArray(data.series) && data.series) ||
    (Array.isArray(data.hourly) && data.hourly) ||
    (Array.isArray(data.timeline) && data.timeline) ||
    (Array.isArray(data.buckets) && data.buckets) ||
    [];

  const series = rawSeries.map((pt) => {
    const total = num(pt.total_requests ?? pt.requests ?? pt.total ?? 0);
    const errors = num(pt.error_requests ?? pt.errors ?? 0);
    const success = num(
      pt.success_requests ?? pt.success ?? Math.max(0, total - errors)
    );
    let avgLat = pt.avg_latency_ms ?? pt.latency_ms ?? null;
    if (avgLat === null && pt.total_latency_ms !== undefined && total > 0) {
      avgLat = num(pt.total_latency_ms) / total;
    }
    return {
      bucket: pt.bucket || pt.ts || pt.hour || pt.label || "",
      label: pt.label || fmtBucketLabel(pt.bucket || pt.ts || pt.hour || "", range),
      fullLabel: fmtBucketFull(pt.bucket || pt.ts || pt.hour || pt.label || ""),
      total,
      success,
      errors,
      avgLatencyMs: avgLat !== null && avgLat !== undefined ? Math.max(0, num(avgLat)) : 0,
      cuBurned: Math.max(0, num(pt.cu_burned_est ?? pt.cu_burned ?? pt.cu ?? 0)),
    };
  });

  // Fallback synthetic empty 24h / 7d time axis so baseline grids still show crisp clock ticks
  const displaySeries = series.length ? series : buildEmptyAxisSeries(range);

  const rawModels =
    (Array.isArray(data.models) && data.models) ||
    (Array.isArray(data.model_breakdown) && data.model_breakdown) ||
    (Array.isArray(data.by_model) && data.by_model) ||
    [];

  const models = rawModels
    .map((m) => ({
      model: String(m.model || m.id || m.name || "unknown"),
      total: num(m.total_requests ?? m.requests ?? m.count ?? 0),
      success: num(m.success_requests ?? m.success ?? 0),
      errors: num(m.error_requests ?? m.errors ?? 0),
      avgLatencyMs: num(m.avg_latency_ms ?? m.latency_ms ?? 0),
    }))
    .filter((m) => m.model && m.model !== "__all__")
    .sort((a, b) => b.total - a.total);

  const rawNodes =
    (Array.isArray(data.nodes) && data.nodes) ||
    (Array.isArray(data.node_performance) && data.node_performance) ||
    (Array.isArray(data.by_node) && data.by_node) ||
    [];

  const totalsRaw = data.totals || data.summary || {};
  const sumReq = series.reduce((a, b) => a + b.total, 0);
  const sumErr = series.reduce((a, b) => a + b.errors, 0);
  const sumOk = series.reduce((a, b) => a + b.success, 0);
  const sumCu = series.reduce((a, b) => a + b.cuBurned, 0);
  const latSamples = series.filter((s) => s.total > 0 && s.avgLatencyMs > 0);
  const weightedLat =
    sumReq > 0
      ? series.reduce((a, b) => a + b.avgLatencyMs * b.total, 0) / sumReq
      : latSamples.length
      ? latSamples.reduce((a, b) => a + b.avgLatencyMs, 0) / latSamples.length
      : 0;

  const totals = {
    totalRequests: num(totalsRaw.total_requests ?? totalsRaw.requests ?? sumReq),
    successRequests: num(totalsRaw.success_requests ?? sumOk),
    errorRequests: num(totalsRaw.error_requests ?? totalsRaw.errors ?? sumErr),
    successRate:
      totalsRaw.success_rate !== undefined && totalsRaw.success_rate !== null
        ? num(totalsRaw.success_rate)
        : sumReq > 0
        ? (sumOk / sumReq) * 100
        : null,
    avgLatencyMs:
      totalsRaw.avg_latency_ms !== undefined && totalsRaw.avg_latency_ms !== null
        ? num(totalsRaw.avg_latency_ms)
        : weightedLat,
    totalCuBurned: num(totalsRaw.total_cu_burned ?? totalsRaw.cu_burned_est ?? sumCu),
  };

  return {
    range: data.range || range,
    series: displaySeries,
    hasTraffic: totals.totalRequests > 0 || series.some((s) => s.total > 0),
    models,
    nodes: rawNodes,
    pool: data.pool && typeof data.pool === "object" ? data.pool : {},
    totals,
  };
}

function buildEmptyAxisSeries(range) {
  const now = new Date();
  const points = [];
  if (range === "7d") {
    for (let i = 6; i >= 0; i--) {
      const d = new Date(now.getTime() - i * 86400 * 1000);
      const mm = String(d.getMonth() + 1).padStart(2, "0");
      const dd = String(d.getDate()).padStart(2, "0");
      points.push({
        bucket: `${d.getFullYear()}-${mm}-${dd}`,
        label: `${mm}-${dd}`,
        fullLabel: `${mm}-${dd}`,
        total: 0,
        success: 0,
        errors: 0,
        avgLatencyMs: 0,
        cuBurned: 0,
      });
    }
  } else {
    for (let i = 23; i >= 0; i--) {
      const d = new Date(now.getTime() - i * 3600 * 1000);
      const hh = String(d.getHours()).padStart(2, "0");
      const mm = String(d.getMonth() + 1).padStart(2, "0");
      const dd = String(d.getDate()).padStart(2, "0");
      points.push({
        bucket: `${d.getFullYear()}-${mm}-${dd}T${hh}:00:00Z`,
        label: `${hh}:00`,
        fullLabel: `${mm}-${dd} ${hh}:00`,
        total: 0,
        success: 0,
        errors: 0,
        avgLatencyMs: 0,
        cuBurned: 0,
      });
    }
  }
  return points;
}

function attachSvgHoverTooltip(wrapper, selector, formatter) {
  const tip = wrapper.querySelector(".chart-tooltip");
  if (!tip) return;
  const targets = wrapper.querySelectorAll(selector);
  targets.forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const idx = Number(el.dataset.idx);
      const html = formatter(idx);
      if (!html) return;
      tip.innerHTML = html;
      tip.classList.add("visible");
      const rect = wrapper.getBoundingClientRect();
      const elRect = el.getBoundingClientRect();
      const centerX = elRect.left - rect.left + elRect.width / 2;
      const clampedX = Math.max(82, Math.min(rect.width - 82, centerX));
      tip.style.left = `${clampedX}px`;
      el.classList.add("is-hovered");
    });
    el.addEventListener("mouseleave", () => {
      tip.classList.remove("visible");
      el.classList.remove("is-hovered");
    });
  });
}

// ==========================================================================
// 1. TRAFFIC & ERROR DUAL-SERIES AREA / LINE CHART
// ==========================================================================
export function renderTrafficErrorChart(container, analytics) {
  if (!container) return;
  const { series, range, hasTraffic, totals } = analytics;

  const W = 560;
  const H = 192;
  const pad = { top: 18, right: 16, bottom: 28, left: 38 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxVal = Math.max(4, ...series.map((s) => Math.max(s.total, s.errors)));
  const niceMax = Math.ceil(maxVal / 4) * 4;
  const n = Math.max(1, series.length);
  const stepX = n > 1 ? plotW / (n - 1) : plotW;

  const xOf = (i) => pad.left + (n > 1 ? i * stepX : plotW / 2);
  const yOf = (val) => pad.top + plotH - (Math.min(val, niceMax) / niceMax) * plotH;

  // Horizontal gridlines (4 levels)
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => ({
    val: Math.round(niceMax * f),
    y: pad.top + plotH * (1 - f),
  }));

  const gridLines = yTicks
    .map(
      (t) => `
      <line x1="${pad.left}" y1="${t.y.toFixed(1)}" x2="${W - pad.right}" y2="${t.y.toFixed(1)}"
            stroke="var(--chart-grid, #DCE1E8)" stroke-width="1" ${t.val > 0 ? 'stroke-dasharray="3 3"' : ""} />
      <text x="${pad.left - 7}" y="${(t.y + 3.5).toFixed(1)}" text-anchor="end"
            fill="var(--chart-axis, #737E91)" font-family="var(--font-mono)" font-size="9.5">${fmtCompact(t.val)}</text>`
    )
    .join("");

  // X-axis tick labels (~6 ticks cleanly spaced)
  const labelStride = Math.max(1, Math.ceil(n / 6));
  const xLabels = series
    .map((pt, i) => {
      if (i !== 0 && i !== n - 1 && i % labelStride !== 0) return "";
      return `<text x="${xOf(i).toFixed(1)}" y="${H - 8}" text-anchor="middle"
                    fill="var(--chart-axis, #737E91)" font-family="var(--font-mono)" font-size="9.5">${esc(pt.label)}</text>`;
    })
    .join("");

  // Build paths
  const totalPts = series.map((pt, i) => `${xOf(i).toFixed(1)},${yOf(pt.total).toFixed(1)}`);
  const errPts = series.map((pt, i) => `${xOf(i).toFixed(1)},${yOf(pt.errors).toFixed(1)}`);

  const areaPath =
    series.length > 1
      ? `M ${xOf(0).toFixed(1)},${(pad.top + plotH).toFixed(1)} L ${totalPts.join(" L ")} L ${xOf(n - 1).toFixed(1)},${(pad.top + plotH).toFixed(1)} Z`
      : "";

  const totalLine = series.length > 1 ? `<polyline fill="none" stroke="var(--signal-cobalt, #1D4ED8)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${totalPts.join(" ")}" />` : "";
  const errLine = series.length > 1 ? `<polyline fill="none" stroke="var(--status-danger, #DC2626)" stroke-width="1.6" stroke-dasharray="4 2.5" stroke-linejoin="round" points="${errPts.join(" ")}" />` : "";

  const dots = series
    .map((pt, i) => {
      const cx = xOf(i).toFixed(1);
      let out = "";
      if (pt.total > 0) {
        out += `<circle cx="${cx}" cy="${yOf(pt.total).toFixed(1)}" r="2.6" fill="var(--chart-dot-bg, #FFFFFF)" stroke="var(--signal-cobalt, #1D4ED8)" stroke-width="1.8" />`;
      }
      if (pt.errors > 0) {
        out += `<circle cx="${cx}" cy="${yOf(pt.errors).toFixed(1)}" r="2.8" fill="var(--status-danger, #DC2626)" stroke="var(--chart-dot-bg, #FFFFFF)" stroke-width="1.2" />`;
      }
      return out;
    })
    .join("");

  // Interactive hover bands
  const bandW = n > 1 ? Math.max(10, plotW / n) : plotW;
  const hoverBands = series
    .map((pt, i) => {
      const cx = xOf(i);
      const rx = Math.max(pad.left, cx - bandW / 2);
      const rw = Math.min(W - pad.right - rx, bandW);
      return `
        <g class="chart-hover-col" data-idx="${i}">
          <line class="chart-crosshair" x1="${cx.toFixed(1)}" y1="${pad.top}" x2="${cx.toFixed(1)}" y2="${pad.top + plotH}" stroke="var(--chart-crosshair, #94A3B8)" stroke-width="1" stroke-dasharray="2 2" />
          <rect x="${rx.toFixed(1)}" y="${pad.top}" width="${Math.max(4, rw).toFixed(1)}" height="${plotH}" fill="transparent" />
        </g>`;
    })
    .join("");

  const emptyCallout = !hasTraffic
    ? `
      <g>
        <rect x="${W / 2 - 148}" y="${pad.top + plotH / 2 - 18}" width="296" height="32" rx="4"
              fill="var(--chart-empty-bg, #F7F8FA)" stroke="var(--chart-grid, #DCE1E8)" stroke-width="1" />
        <text x="${W / 2}" y="${pad.top + plotH / 2 + 2}" text-anchor="middle"
              fill="var(--chart-empty-ink, #4B5565)" font-family="var(--font-body)" font-size="11.5">
          暂无 ${range === "7d" ? "7 天" : "24 小时"} API 流量 · 网关待命中
        </text>
      </g>`
    : "";

  container.innerHTML = `
    <div class="chart-card-head">
      <div>
        <div class="chart-title">请求吞吐与异常趋势</div>
        <div class="chart-sub mono">${range === "7d" ? "7D BUCKETS" : "24H HOURLY"} · TOTAL ${fmtCompact(totals.totalRequests)} · ERR ${fmtCompact(totals.errorRequests)}</div>
      </div>
      <div class="chart-legend mono">
        <span class="legend-item"><i class="legend-swatch" style="background:var(--signal-cobalt, #1D4ED8)"></i>总请求</span>
        <span class="legend-item"><i class="legend-swatch swatch-dash" style="background:var(--status-danger, #DC2626)"></i>异常</span>
      </div>
    </div>
    <div class="chart-svg-wrap">
      <svg viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="API 流量与错误双序列折线图">
        <defs>
          <linearGradient id="c2aTrafficFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" style="stop-color:var(--signal-cobalt, #1D4ED8);stop-opacity:0.22" />
            <stop offset="100%" style="stop-color:var(--signal-cobalt, #1D4ED8);stop-opacity:0.01" />
          </linearGradient>
        </defs>
        ${gridLines}
        ${xLabels}
        ${hasTraffic && areaPath ? `<path d="${areaPath}" fill="url(#c2aTrafficFill)" />` : ""}
        ${totalLine}
        ${errLine}
        ${dots}
        ${emptyCallout}
        ${hoverBands}
      </svg>
      <div class="chart-tooltip mono"></div>
    </div>`;

  attachSvgHoverTooltip(container, ".chart-hover-col", (idx) => {
    const pt = series[idx];
    if (!pt) return "";
    return `
      <div class="tt-time">${esc(pt.fullLabel)}</div>
      <div class="tt-row"><span>总请求</span><strong>${pt.total}</strong></div>
      <div class="tt-row"><span>成功</span><strong style="color:#34D399">${pt.success}</strong></div>
      <div class="tt-row"><span>异常</span><strong style="color:${pt.errors > 0 ? "#F87171" : "#94A3B8"}">${pt.errors}</strong></div>`;
  });
}

// ==========================================================================
// 2. LATENCY TREND SPARKLINE
// ==========================================================================
export function renderLatencySparkline(container, analytics) {
  if (!container) return;
  const { series, totals } = analytics;

  const samples = series.filter((s) => s.avgLatencyMs > 0);
  const hasLat = samples.length > 0;
  const peakMs = hasLat ? Math.max(...samples.map((s) => s.avgLatencyMs)) : 0;
  const minMs = hasLat ? Math.min(...samples.map((s) => s.avgLatencyMs)) : 0;
  const avgMs = totals.avgLatencyMs > 0 ? totals.avgLatencyMs : hasLat ? samples.reduce((a, b) => a + b.avgLatencyMs, 0) / samples.length : 0;

  const W = 560;
  const H = 192;
  const pad = { top: 20, right: 16, bottom: 28, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxY = Math.max(100, Math.ceil((peakMs * 1.18) / 100) * 100);
  const n = Math.max(1, series.length);
  const stepX = n > 1 ? plotW / (n - 1) : plotW;
  const xOf = (i) => pad.left + (n > 1 ? i * stepX : plotW / 2);
  const yOf = (val) => pad.top + plotH - (Math.min(val, maxY) / maxY) * plotH;

  const strokeColor = avgMs > 4000 ? "var(--burn-amber, #D97706)" : "var(--status-online, #059669)";

  const yTicks = [0, 0.5, 1].map((f) => ({
    val: Math.round(maxY * f),
    y: pad.top + plotH * (1 - f),
  }));

  const gridLines = yTicks
    .map(
      (t) => `
      <line x1="${pad.left}" y1="${t.y.toFixed(1)}" x2="${W - pad.right}" y2="${t.y.toFixed(1)}"
            stroke="var(--chart-grid, #DCE1E8)" stroke-width="1" ${t.val > 0 ? 'stroke-dasharray="3 3"' : ""} />
      <text x="${pad.left - 7}" y="${(t.y + 3.5).toFixed(1)}" text-anchor="end"
            fill="var(--chart-axis, #737E91)" font-family="var(--font-mono)" font-size="9.5">${t.val}ms</text>`
    )
    .join("");

  const labelStride = Math.max(1, Math.ceil(n / 6));
  const xLabels = series
    .map((pt, i) => {
      if (i !== 0 && i !== n - 1 && i % labelStride !== 0) return "";
      return `<text x="${xOf(i).toFixed(1)}" y="${H - 8}" text-anchor="middle"
                    fill="var(--chart-axis, #737E91)" font-family="var(--font-mono)" font-size="9.5">${esc(pt.label)}</text>`;
    })
    .join("");

  const pts = series.map((pt, i) => `${xOf(i).toFixed(1)},${yOf(pt.avgLatencyMs).toFixed(1)}`);
  const areaPath =
    series.length > 1
      ? `M ${xOf(0).toFixed(1)},${(pad.top + plotH).toFixed(1)} L ${pts.join(" L ")} L ${xOf(n - 1).toFixed(1)},${(pad.top + plotH).toFixed(1)} Z`
      : "";

  const avgRefLine =
    hasLat && avgMs > 0
      ? `
        <line x1="${pad.left}" y1="${yOf(avgMs).toFixed(1)}" x2="${W - pad.right}" y2="${yOf(avgMs).toFixed(1)}"
              stroke="var(--signal-cobalt, #1D4ED8)" stroke-width="1" stroke-dasharray="5 3" opacity="0.78" />
        <text x="${W - pad.right - 2}" y="${Math.max(pad.top + 10, yOf(avgMs) - 4).toFixed(1)}" text-anchor="end"
              fill="var(--signal-cobalt, #1D4ED8)" font-family="var(--font-mono)" font-size="9">AVG ${Math.round(avgMs)}ms</text>`
      : "";

  let peakDot = "";
  if (hasLat) {
    const peakIdx = series.findIndex((s) => s.avgLatencyMs === peakMs);
    if (peakIdx >= 0) {
      peakDot = `<circle cx="${xOf(peakIdx).toFixed(1)}" cy="${yOf(peakMs).toFixed(1)}" r="3.4" fill="var(--burn-amber-bright, #F59E0B)" stroke="var(--chart-dot-bg, #FFFFFF)" stroke-width="1.5" />`;
    }
  }

  const bandW = n > 1 ? Math.max(10, plotW / n) : plotW;
  const hoverBands = series
    .map((pt, i) => {
      const cx = xOf(i);
      const rx = Math.max(pad.left, cx - bandW / 2);
      const rw = Math.min(W - pad.right - rx, bandW);
      return `
        <g class="chart-hover-col" data-idx="${i}">
          <line class="chart-crosshair" x1="${cx.toFixed(1)}" y1="${pad.top}" x2="${cx.toFixed(1)}" y2="${pad.top + plotH}" stroke="var(--chart-crosshair, #94A3B8)" stroke-width="1" stroke-dasharray="2 2" />
          <rect x="${rx.toFixed(1)}" y="${pad.top}" width="${Math.max(4, rw).toFixed(1)}" height="${plotH}" fill="transparent" />
        </g>`;
    })
    .join("");

  const emptyCallout = !hasLat
    ? `
      <g>
        <rect x="${W / 2 - 134}" y="${pad.top + plotH / 2 - 18}" width="268" height="32" rx="4"
              fill="var(--chart-empty-bg, #F7F8FA)" stroke="var(--chart-grid, #DCE1E8)" stroke-width="1" />
        <text x="${W / 2}" y="${pad.top + plotH / 2 + 2}" text-anchor="middle"
              fill="var(--chart-empty-ink, #4B5565)" font-family="var(--font-body)" font-size="11.5">
          暂无耗时样本 · 等待首次推理响应
        </text>
      </g>`
    : "";

  container.innerHTML = `
    <div class="chart-card-head">
      <div>
        <div class="chart-title">响应延迟趋势 Sparkline</div>
        <div class="chart-sub mono">END-TO-END LATENCY (MS)</div>
      </div>
      <div class="chart-stat-chips mono">
        <span class="stat-chip">AVG <strong>${hasLat ? `${Math.round(avgMs)}ms` : "--"}</strong></span>
        <span class="stat-chip">MIN <strong>${hasLat ? `${Math.round(minMs)}ms` : "--"}</strong></span>
        <span class="stat-chip">PEAK <strong>${hasLat ? `${Math.round(peakMs)}ms` : "--"}</strong></span>
      </div>
    </div>
    <div class="chart-svg-wrap">
      <svg viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="延迟趋势图">
        <defs>
          <linearGradient id="c2aLatFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" style="stop-color:${strokeColor};stop-opacity:0.22" />
            <stop offset="100%" style="stop-color:${strokeColor};stop-opacity:0.01" />
          </linearGradient>
        </defs>
        ${gridLines}
        ${xLabels}
        ${hasLat && areaPath ? `<path d="${areaPath}" fill="url(#c2aLatFill)" />` : ""}
        ${series.length > 1 ? `<polyline fill="none" stroke="${strokeColor}" stroke-width="2" stroke-linejoin="round" points="${pts.join(" ")}" />` : ""}
        ${avgRefLine}
        ${peakDot}
        ${emptyCallout}
        ${hoverBands}
      </svg>
      <div class="chart-tooltip mono"></div>
    </div>`;

  attachSvgHoverTooltip(container, ".chart-hover-col", (idx) => {
    const pt = series[idx];
    if (!pt) return "";
    return `
      <div class="tt-time">${esc(pt.fullLabel)}</div>
      <div class="tt-row"><span>平均延迟</span><strong>${pt.avgLatencyMs > 0 ? `${Math.round(pt.avgLatencyMs)} ms` : "--"}</strong></div>
      <div class="tt-row"><span>样本数</span><strong>${pt.total} req</strong></div>`;
  });
}

// ==========================================================================
// 3. CU BURN & POOL CAPACITY GAUGE + MINI BAR SPARKCHART
// ==========================================================================
export function renderCuCapacityGauge(container, analytics, context = {}) {
  if (!container) return;
  const { series, totals, pool = {} } = analytics;
  const rawBal = context.totalCu ?? pool.total_balance_cu;
  const totalBalance = rawBal !== null && rawBal !== undefined ? num(rawBal, 0) : null;
  const burnRate = Math.max(0, num(context.burnRate ?? pool.total_burn_rate_cu_hr, 0));
  const onlineNodes = Math.max(0, num(context.onlineNodes ?? pool.online_nodes, 0));
  const totalNodes = Math.max(0, num(context.totalNodes ?? pool.total_nodes, 0));
  const nodes = Array.isArray(context.nodes) ? context.nodes : [];

  const vramTotal = nodes.reduce((a, n) => a + (n.status === "online" ? num(n.vram_total_gb, 0) : 0), 0);
  const vramUsed = nodes.reduce((a, n) => a + (n.status === "online" ? num(n.vram_used_gb, 0) : 0), 0);
  const vramPct = vramTotal > 0 ? Math.min(100, Math.round((vramUsed / vramTotal) * 100)) : 0;
  const nodePct = totalNodes > 0 ? Math.min(100, Math.round((onlineNodes / totalNodes) * 100)) : 0;
  const openBreakers = pool.open_circuits ?? nodes.filter((n) => n.circuit_state === "open").length;

  // Gauge arc geometry (180 deg semicircular dial)
  const r = 68;
  const cx = 96;
  const cy = 94;
  const arcLen = Math.PI * r; // ~213.6
  // Map burn rate onto 0..35 CU/hr visual scale (or 0 when standby)
  const burnRatio = burnRate <= 0.001 ? 0 : Math.min(1, Math.max(0.08, burnRate / 35));
  const dashOffset = arcLen * (1 - burnRatio);
  const runwayHrs = totalBalance !== null && burnRate > 0.001 ? totalBalance / burnRate : null;
  const arcColor =
    burnRate <= 0.001
      ? "var(--status-online, #059669)"
      : runwayHrs !== null && runwayHrs < 2
      ? "var(--status-danger, #DC2626)"
      : "var(--burn-amber-bright, #F59E0B)";

  // Mini hourly CU burn bars
  const cuValues = series.map((s) => s.cuBurned);
  const maxCu = Math.max(0.5, ...cuValues);
  const hasCuHistory = cuValues.some((v) => v > 0);
  const barW = 240;
  const barH = 44;
  const bw = Math.max(3, (barW - 8) / Math.max(1, cuValues.length) - 2);
  const cuBarsSvg = cuValues
    .map((v, i) => {
      const h = hasCuHistory ? Math.max(2, (v / maxCu) * (barH - 8)) : 3;
      const x = 4 + i * ((barW - 8) / Math.max(1, cuValues.length));
      const y = barH - 4 - h;
      const fill = v > 0 ? "var(--burn-amber-bright, #F59E0B)" : "var(--chart-bar-empty, #DCE1E8)";
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="${fill}" />`;
    })
    .join("");

  container.innerHTML = `
    <div class="chart-card-head">
      <div>
        <div class="chart-title">CU 算力消耗与资源池负载</div>
        <div class="chart-sub mono">COMPUTE UNITS &amp; POOL CAPACITY</div>
      </div>
      <span class="status-pill ${burnRate > 0.001 ? "pill-busy" : "pill-online"}">
        ${burnRate > 0.001 ? "计费运行" : "零计费待机"}
      </span>
    </div>
    <div class="cu-gauge-layout">
      <div class="cu-gauge-dial">
        <svg viewBox="0 0 192 118" class="cu-gauge-svg" role="img" aria-label="CU 消耗速率仪表盘">
          <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}"
                fill="none" stroke="var(--chart-gauge-track, #E8ECF2)" stroke-width="12" stroke-linecap="round" />
          <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}"
                fill="none" stroke="${arcColor}" stroke-width="12" stroke-linecap="round"
                stroke-dasharray="${arcLen.toFixed(1)}" stroke-dashoffset="${dashOffset.toFixed(1)}" />
          <text x="${cx}" y="${cy - 18}" text-anchor="middle" fill="var(--chart-text, #111827)"
                font-family="var(--font-display)" font-size="22" font-weight="700">${burnRate.toFixed(2)}</text>
          <text x="${cx}" y="${cy - 2}" text-anchor="middle" fill="var(--chart-axis, #737E91)"
                font-family="var(--font-mono)" font-size="9.5">CU / HOUR</text>
          <text x="${cx}" y="${cy + 16}" text-anchor="middle" fill="${runwayHrs !== null && runwayHrs < 3 ? "var(--status-danger, #DC2626)" : "var(--chart-empty-ink, #4B5565)"}"
                font-family="var(--font-mono)" font-size="10">
            ${runwayHrs !== null ? `续航 ~${runwayHrs.toFixed(1)}h` : totalBalance !== null ? `余额 ${totalBalance.toFixed(1)} CU` : "待同步余额"}
          </text>
        </svg>
      </div>
      <div class="cu-capacity-bars">
        <div class="cap-meter-row">
          <div class="cap-meter-head mono">
            <span>在线 GPU 节点</span>
            <strong>${onlineNodes} / ${totalNodes}${openBreakers > 0 ? ` · ${openBreakers} 熔断` : ""}</strong>
          </div>
          <div class="progress-track">
            <div class="progress-fill" style="width:${nodePct}%"></div>
          </div>
        </div>
        <div class="cap-meter-row">
          <div class="cap-meter-head mono">
            <span>在线显存占用</span>
            <strong>${vramTotal > 0 ? `${vramUsed.toFixed(1)} / ${vramTotal.toFixed(0)} GB (${vramPct}%)` : "0 / 0 GB"}</strong>
          </div>
          <div class="progress-track">
            <div class="progress-fill ${vramPct > 85 ? "high" : ""}" style="width:${vramPct}%"></div>
          </div>
        </div>
        <div class="cap-meter-row">
          <div class="cap-meter-head mono">
            <span>周期累计 CU 估算</span>
            <strong>${totals.totalCuBurned.toFixed(2)} CU</strong>
          </div>
          <svg viewBox="0 0 ${barW} ${barH}" class="cu-mini-bars" role="img" aria-label="分时段 CU 消耗柱状图">
            ${cuBarsSvg}
          </svg>
        </div>
      </div>
    </div>`;
}

// ==========================================================================
// 4. MODEL DISTRIBUTION HORIZONTAL BAR CHART
// ==========================================================================
export function renderModelDistributionChart(container, analytics, context = {}) {
  if (!container) return;
  const { models } = analytics;
  const catalog = Array.isArray(context.modelsCatalog) ? context.modelsCatalog : [];
  const hasReal = models.length > 0 && models.some((m) => m.total > 0);

  let rows = [];
  if (hasReal) {
    rows = models.slice(0, 6);
  } else {
    // Graceful architectural standby list using live catalog / default model families
    const fallbackNames = catalog.length
      ? catalog.slice(0, 5).map((m) => m.id || m.name).filter(Boolean)
      : ["qwen-image-2.1-turbo", "minimax-h3", "qwen-image-edit-2.1", "dall-e-3", "sora-2"];
    rows = fallbackNames.map((name) => ({ model: name, total: 0, success: 0, errors: 0, avgLatencyMs: 0 }));
  }

  const grandTotal = rows.reduce((a, b) => a + b.total, 0);
  const maxCount = Math.max(1, ...rows.map((r) => r.total));

  const rowH = 30;
  const W = 560;
  const H = Math.max(166, rows.length * rowH + 18);
  const labelW = 168;
  const rightW = 92;
  const barMaxW = W - labelW - rightW - 16;

  const barsSvg = rows
    .map((r, i) => {
      const y = 10 + i * rowH;
      const pct = grandTotal > 0 ? Math.round((r.total / grandTotal) * 100) : 0;
      const fillW = hasReal ? Math.max(6, (r.total / maxCount) * barMaxW) : 0;
      const color = MODEL_BAR_COLORS[i % MODEL_BAR_COLORS.length];
      const shortName = r.model.length > 22 ? `${r.model.slice(0, 20)}…` : r.model;
      return `
        <g class="model-bar-row" data-idx="${i}">
          <text x="${labelW - 10}" y="${y + 14}" text-anchor="end"
                fill="var(--chart-text, #111827)" font-family="var(--font-mono)" font-size="11">${esc(shortName)}</text>
          <rect x="${labelW}" y="${y + 4}" width="${barMaxW}" height="14" rx="3" fill="var(--chart-track, #EEF1F6)" />
          ${
            fillW > 0
              ? `<rect x="${labelW}" y="${y + 4}" width="${fillW.toFixed(1)}" height="14" rx="3" fill="${color}" />`
              : ""
          }
          <text x="${W - 8}" y="${y + 14.5}" text-anchor="end"
                fill="${hasReal ? "var(--chart-text, #111827)" : "var(--chart-axis, #737E91)"}" font-family="var(--font-mono)" font-size="10.5">
            ${hasReal ? `${fmtCompact(r.total)} (${pct}%)` : "0 req"}
          </text>
        </g>`;
    })
    .join("");

  container.innerHTML = `
    <div class="chart-card-head">
      <div>
        <div class="chart-title">模型调用分布</div>
        <div class="chart-sub mono">${hasReal ? `TOP ${rows.length} MODELS · ${fmtCompact(grandTotal)} REQ` : "STANDBY CATALOG · 暂无分布数据"}</div>
      </div>
      <span class="status-pill ${hasReal ? "pill-cobalt" : "pill-idle"}">${hasReal ? `${rows.length} 模型活跃` : "等待调用"}</span>
    </div>
    <div class="chart-svg-wrap">
      <svg viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="模型分布水平柱状图">
        ${barsSvg}
      </svg>
      <div class="chart-tooltip mono"></div>
    </div>`;

  if (hasReal) {
    attachSvgHoverTooltip(container, ".model-bar-row", (idx) => {
      const r = rows[idx];
      if (!r) return "";
      const pct = grandTotal > 0 ? ((r.total / grandTotal) * 100).toFixed(1) : "0.0";
      return `
        <div class="tt-time">${esc(r.model)}</div>
        <div class="tt-row"><span>调用量</span><strong>${r.total} (${pct}%)</strong></div>
        <div class="tt-row"><span>失败</span><strong style="color:${r.errors > 0 ? "#F87171" : "#34D399"}">${r.errors}</strong></div>
        ${r.avgLatencyMs > 0 ? `<div class="tt-row"><span>平均延迟</span><strong>${Math.round(r.avgLatencyMs)} ms</strong></div>` : ""}`;
    });
  }
}

/**
 * Render all 4 Dashboard SVG analytics charts into their host containers.
 */
export function renderAllAnalyticsCharts(containers, rawAnalytics, range = "24h", context = {}) {
  const normalized = normalizeAnalyticsPayload(rawAnalytics, range);
  renderTrafficErrorChart(containers.traffic, normalized);
  renderLatencySparkline(containers.latency, normalized);
  renderCuCapacityGauge(containers.cu, normalized, context);
  renderModelDistributionChart(containers.models, normalized, context);
  return normalized;
}
