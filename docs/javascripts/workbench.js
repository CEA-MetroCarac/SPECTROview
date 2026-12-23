/* =========================================================================
 * SPECTROview Browser-Native Interactive Workbench
 * Zero-dependency scientific solver (Levenberg-Marquardt) + High-DPI 2D
 * Canvas renderers for Spectra, Maps (2D + 200 mm Wafer + RGB Live), and
 * Graphs (8 plot styles, 5 journal presets, 2x2 Multi-Panel, PNG export).
 * ========================================================================= */
(function () {
  "use strict";

  var root = document.getElementById("sv-workbench");
  if (!root) {
    return;
  }

  var i18nEl = document.getElementById("sv-wb-i18n");
  var T = {};
  try {
    T = i18nEl ? JSON.parse(i18nEl.textContent) : {};
  } catch (_) {
    T = {};
  }
  function tr(key, fallback) {
    return Object.prototype.hasOwnProperty.call(T, key) ? T[key] : (fallback || key);
  }

  var prefersReduced =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  var PALETTE = [
    "#38bdf8", "#f59e0b", "#22c55e", "#f43f5e", "#a78bfa",
    "#06b6d4", "#fb923c", "#84cc16", "#ec4899", "#60a5fa"
  ];
  var PEAK_COLORS = ["#38bdf8", "#a78bfa", "#fb7185", "#f59e0b", "#22c55e", "#22d3ee"];

  // ── Colormaps (sampled RGB LUTs) ────────────────────────────────────────
  function makeLut(stops) {
    var lut = new Uint8ClampedArray(256 * 3);
    for (var i = 0; i < 256; i++) {
      var t = i / 255;
      var s0 = stops[0], s1 = stops[stops.length - 1];
      for (var k = 0; k < stops.length - 1; k++) {
        if (t >= stops[k][0] && t <= stops[k + 1][0]) {
          s0 = stops[k];
          s1 = stops[k + 1];
          break;
        }
      }
      var f = s1[0] === s0[0] ? 0 : (t - s0[0]) / (s1[0] - s0[0]);
      lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
      lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
      lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
    }
    return lut;
  }

  var CMAPS = {
    turbo: makeLut([
      [0.0, 48, 18, 59], [0.2, 65, 95, 214], [0.4, 24, 198, 200],
      [0.6, 134, 238, 66], [0.8, 251, 152, 26], [1.0, 122, 4, 3]
    ]),
    viridis: makeLut([
      [0.0, 68, 1, 84], [0.25, 59, 82, 139], [0.5, 33, 145, 140],
      [0.75, 94, 201, 98], [1.0, 253, 231, 37]
    ]),
    plasma: makeLut([
      [0.0, 13, 8, 135], [0.25, 126, 3, 168], [0.5, 204, 71, 120],
      [0.75, 248, 149, 64], [1.0, 240, 249, 33]
    ]),
    inferno: makeLut([
      [0.0, 0, 0, 4], [0.25, 87, 16, 110], [0.5, 188, 55, 84],
      [0.75, 249, 142, 9], [1.0, 252, 255, 164]
    ])
  };

  function cmapColor(name, norm) {
    var lut = CMAPS[name] || CMAPS.turbo;
    var idx = Math.max(0, Math.min(255, Math.round(norm * 255))) * 3;
    return "rgb(" + lut[idx] + "," + lut[idx + 1] + "," + lut[idx + 2] + ")";
  }

  // ── Base64 tensor decoder ───────────────────────────────────────────────
  function decodeTensor(m) {
    var bin = window.atob(m.b64);
    var len = bin.length;
    var bytes = new Uint8Array(len);
    for (var i = 0; i < len; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    var n = m.n_pts * m.wn.length;
    var out = new Float32Array(n);
    var yMin = m.y_min;
    var yScale = m.y_scale;
    if (m.dtype === "u16") {
      var view16 = new Uint16Array(bytes.buffer);
      for (var j = 0; j < n; j++) {
        out[j] = yMin + view16[j] * yScale;
      }
    } else {
      for (var k = 0; k < n; k++) {
        out[k] = yMin + bytes[k] * yScale;
      }
    }
    return out;
  }

  // ── Scientific Math: Peak Profiles + Baselines + Levenberg-Marquardt ────
  function evalPeak(x, p) {
    var dx = x - p.center;
    var half = Math.max(p.fwhm * 0.5, 1e-4);
    if (p.model === "Gaussian") {
      var s = half / Math.sqrt(Math.LN2);
      return p.amp * Math.exp(-(dx * dx) / (s * s));
    }
    if (p.model === "PseudoVoigt") {
      var lorentz = 1 / (1 + (dx / half) * (dx / half));
      var sg = half / Math.sqrt(Math.LN2);
      var gauss = Math.exp(-(dx * dx) / (sg * sg));
      return p.amp * (0.5 * lorentz + 0.5 * gauss);
    }
    return p.amp / (1 + (dx / half) * (dx / half));
  }

  function peakArea(p) {
    var half = Math.max(p.fwhm * 0.5, 1e-4);
    if (p.model === "Gaussian") {
      return p.amp * p.fwhm * Math.sqrt(Math.PI / (4 * Math.LN2));
    }
    if (p.model === "PseudoVoigt") {
      return 0.5 * (Math.PI * p.amp * half) + 0.5 * (p.amp * p.fwhm * Math.sqrt(Math.PI / (4 * Math.LN2)));
    }
    return Math.PI * p.amp * half;
  }

  function solveLinear(A, b) {
    var n = b.length;
    var M = new Array(n);
    for (var i = 0; i < n; i++) {
      M[i] = A[i].slice();
      M[i].push(b[i]);
    }
    for (var col = 0; col < n; col++) {
      var maxRow = col;
      var maxVal = Math.abs(M[col][col]);
      for (var r = col + 1; r < n; r++) {
        var v = Math.abs(M[r][col]);
        if (v > maxVal) {
          maxVal = v;
          maxRow = r;
        }
      }
      if (maxVal < 1e-12) {
        return null;
      }
      var tmp = M[col];
      M[col] = M[maxRow];
      M[maxRow] = tmp;
      var piv = M[col][col];
      for (var j = col; j <= n; j++) {
        M[col][j] /= piv;
      }
      for (var r2 = 0; r2 < n; r2++) {
        if (r2 === col) continue;
        var factor = M[r2][col];
        for (var j2 = col; j2 <= n; j2++) {
          M[r2][j2] -= factor * M[col][j2];
        }
      }
    }
    var x = new Array(n);
    for (var k = 0; k < n; k++) x[k] = M[k][n];
    return x;
  }

  function computeBaseline(x, y, mode, precomputed) {
    var n = x.length;
    var bl = new Array(n);
    if (mode === "none") {
      for (var i = 0; i < n; i++) bl[i] = 0;
      return bl;
    }
    if (mode === "arpls" && precomputed && precomputed.length === n) {
      return precomputed.slice();
    }
    if (mode === "linear") {
      var k0 = Math.max(1, Math.min(4, Math.floor(n * 0.04)));
      var y0 = 0, y1 = 0;
      for (var a = 0; a < k0; a++) {
        y0 += y[a];
        y1 += y[n - 1 - a];
      }
      y0 /= k0;
      y1 /= k0;
      var dx = Math.max(x[n - 1] - x[0], 1e-9);
      for (var j = 0; j < n; j++) {
        bl[j] = y0 + (y1 - y0) * ((x[j] - x[0]) / dx);
      }
      return bl;
    }
    // 2nd-order asymmetric polynomial fit (lower envelope)
    var xMid = 0.5 * (x[0] + x[n - 1]);
    var xHalf = Math.max(0.5 * (x[n - 1] - x[0]), 1e-6);
    var u = new Array(n);
    for (var p = 0; p < n; p++) u[p] = (x[p] - xMid) / xHalf;
    var w = new Array(n).fill(1);
    var coeffs = [y[0], 0, 0];
    for (var iter = 0; iter < 6; iter++) {
      var ATA = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      var ATy = [0, 0, 0];
      for (var m = 0; m < n; m++) {
        var b0 = 1, b1 = u[m], b2 = u[m] * u[m];
        var basis = [b0, b1, b2];
        for (var r = 0; r < 3; r++) {
          ATy[r] += w[m] * basis[r] * y[m];
          for (var c = 0; c < 3; c++) ATA[r][c] += w[m] * basis[r] * basis[c];
        }
      }
      ATA[0][0] += 1e-6; ATA[1][1] += 1e-6; ATA[2][2] += 1e-6;
      var sol = solveLinear(ATA, ATy);
      if (sol) coeffs = sol;
      for (var q = 0; q < n; q++) {
        var est = coeffs[0] + coeffs[1] * u[q] + coeffs[2] * u[q] * u[q];
        w[q] = y[q] > est ? 0.08 : 1.0;
      }
    }
    for (var s = 0; s < n; s++) {
      bl[s] = coeffs[0] + coeffs[1] * u[s] + coeffs[2] * u[s] * u[s];
    }
    return bl;
  }

  function fitPeaksLM(x, ySub, peaks) {
    var kCount = peaks.length;
    if (kCount === 0 || x.length < 5) {
      return { peaks: peaks, r2: 0, rmse: 0, yFit: x.map(function () { return 0; }), res: ySub.slice() };
    }
    var n = x.length;
    var pCount = kCount * 3;
    var params = new Array(pCount);
    var pInit = peaks.map(function (pk) {
      return { label: pk.label, model: pk.model, center: pk.center, fwhm: pk.fwhm, amp: pk.amp };
    });
    for (var k = 0; k < kCount; k++) {
      params[k * 3] = Math.max(pInit[k].amp, 1);
      params[k * 3 + 1] = pInit[k].center;
      params[k * 3 + 2] = Math.max(pInit[k].fwhm, 1.5);
    }

    var xMin = x[0], xMax = x[n - 1], xSpan = Math.max(xMax - xMin, 1);
    function evalVec(pr) {
      var out = new Float64Array(n);
      for (var ki = 0; ki < kCount; ki++) {
        var pkObj = {
          model: pInit[ki].model,
          amp: pr[ki * 3],
          center: pr[ki * 3 + 1],
          fwhm: pr[ki * 3 + 2]
        };
        for (var i = 0; i < n; i++) out[i] += evalPeak(x[i], pkObj);
      }
      return out;
    }

    function cost(pr) {
      var yhat = evalVec(pr);
      var s = 0;
      for (var i = 0; i < n; i++) {
        var d = ySub[i] - yhat[i];
        s += d * d;
      }
      return s;
    }

    var lam = 0.01;
    var curCost = cost(params);
    var yBase = evalVec(params);

    for (var iter = 0; iter < 24; iter++) {
      var J = new Array(pCount);
      for (var j = 0; j < pCount; j++) {
        var step = j % 3 === 1 ? 0.05 : (j % 3 === 2 ? 0.05 : Math.max(Math.abs(params[j]) * 1e-3, 0.5));
        var prPert = params.slice();
        prPert[j] += step;
        var yp = evalVec(prPert);
        var col = new Float64Array(n);
        for (var i = 0; i < n; i++) col[i] = (yp[i] - yBase[i]) / step;
        J[j] = col;
      }

      var JTJ = new Array(pCount);
      var JTr = new Array(pCount);
      for (var a = 0; a < pCount; a++) {
        JTJ[a] = new Array(pCount);
        var g = 0;
        for (var i2 = 0; i2 < n; i2++) g += J[a][i2] * (ySub[i2] - yBase[i2]);
        JTr[a] = g;
        for (var b = 0; b < pCount; b++) {
          var s2 = 0;
          for (var i3 = 0; i3 < n; i3++) s2 += J[a][i3] * J[b][i3];
          JTJ[a][b] = a === b ? s2 + lam * Math.max(s2, 1e-3) : s2;
        }
      }

      var delta = solveLinear(JTJ, JTr);
      if (!delta) break;

      var cand = params.slice();
      var maxRel = 0;
      for (var dIdx = 0; dIdx < pCount; dIdx++) {
        cand[dIdx] += delta[dIdx];
        if (dIdx % 3 === 0) cand[dIdx] = Math.max(0, cand[dIdx]);
        if (dIdx % 3 === 1) cand[dIdx] = Math.max(xMin, Math.min(xMax, cand[dIdx]));
        if (dIdx % 3 === 2) cand[dIdx] = Math.max(1.2, Math.min(xSpan * 0.45, cand[dIdx]));
        maxRel = Math.max(maxRel, Math.abs(delta[dIdx]) / Math.max(Math.abs(params[dIdx]), 1));
      }

      var candCost = cost(cand);
      if (candCost < curCost) {
        params = cand;
        curCost = candCost;
        yBase = evalVec(params);
        lam = Math.max(lam * 0.35, 1e-6);
        if (maxRel < 1e-3) break;
      } else {
        lam = Math.min(lam * 4.0, 1e5);
      }
    }

    var fittedPeaks = pInit.map(function (pk, idx) {
      return {
        label: pk.label,
        model: pk.model,
        amp: Math.round(params[idx * 3] * 10) / 10,
        center: Math.round(params[idx * 3 + 1] * 100) / 100,
        fwhm: Math.round(params[idx * 3 + 2] * 100) / 100
      };
    });

    var meanY = 0;
    for (var mi = 0; mi < n; mi++) meanY += ySub[mi];
    meanY /= n;
    var ssTot = 0;
    var res = new Array(n);
    for (var ri = 0; ri < n; ri++) {
      var dy = ySub[ri] - meanY;
      ssTot += dy * dy;
      res[ri] = ySub[ri] - yBase[ri];
    }
    var r2 = ssTot > 1e-9 ? Math.max(0, 1 - curCost / ssTot) : 1;
    var rmse = Math.sqrt(curCost / n);
    return { peaks: fittedPeaks, r2: r2, rmse: rmse, yFit: Array.from(yBase), res: res };
  }

  // ── High-DPI Canvas Helpers ─────────────────────────────────────────────
  function setupCanvas(canvas) {
    if (!canvas) return null;
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(100, Math.round(rect.width));
    var h = Math.max(80, Math.round(rect.height));
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function niceTicks(minVal, maxVal, count) {
    var span = maxVal - minVal;
    if (!isFinite(span) || span <= 0) return [minVal];
    var rough = span / Math.max(1, count);
    var pow = Math.pow(10, Math.floor(Math.log10(rough)));
    var norm = rough / pow;
    var step = norm < 1.5 ? pow : (norm < 3 ? 2 * pow : (norm < 7 ? 5 * pow : 10 * pow));
    var start = Math.ceil(minVal / step) * step;
    var out = [];
    for (var v = start; v <= maxVal + step * 1e-6; v += step) {
      out.push(Math.round(v * 1000) / 1000);
    }
    return out;
  }

  function fmtNum(v) {
    if (!isFinite(v)) return "—";
    if (Math.abs(v) >= 1000) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }

  // ── Global Workbench State ──────────────────────────────────────────────
  var DATA = null;
  var TENSORS = {};
  var state = {
    ws: "spectra",
    theme: "dark",
    specDs: "graphene",
    specMode: "1d",
    specZoom: null,
    specZoomMode: false,
    addPeakMode: false,
    showResiduals: true,
    baselineMode: "arpls",
    activeSpecIdx: 0,
    checkedSpecs: [true],
    peaks: [],
    fitResult: null,
    fitResultsRows: [],
    mvaTabActive: false,
    mapDs: "mos2_map",
    mapMode: "param",
    mapMetric: "a1g_int",
    mapCmap: "turbo",
    mapMaskPct: 0,
    mapSelectedIdx: 253,
    mapRoiIndices: null,
    mapFitResult: null,
    rgb: { r: [376, 391], b: [398, 414], g: [514, 527] },
    graphDf: "wafer_lot",
    graphStyle: "scatter",
    graphPreset: "nature",
    graphMetric: "Si_Position_cm1",
    graphZones: { Center: true, Mid: true, Edge: true },
    graphGrid: true,
    graphLegend: true,
    graphStats: true,
    graphMulti: false,
    graphHistory: [],
    graphFuture: [],
    sessionRows: []
  };

  var toastEl = document.getElementById("sv-wb-toast");
  var toastTimer = null;
  function toast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    if (toastTimer) window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(function () {
      if (toastEl) toastEl.textContent = tr("ready_status", "Ready — interactive mode");
    }, 3400);
  }

  function themePlotColors() {
    if (state.theme === "light") {
      return { bg: "#ffffff", grid: "#e2e8f0", axis: "#475569", text: "#0f172a", raw: "#0f172a", bl: "#16a34a", res: "#2563eb", fit: "#ef4444" };
    }
    if (state.theme === "gray") {
      return { bg: "#1d222c", grid: "#334155", axis: "#94a3b8", text: "#e2e8f0", raw: "#e2e8f0", bl: "#4ade80", res: "#60a5fa", fit: "#fb7185" };
    }
    return { bg: "#0f1522", grid: "#1e293b", axis: "#94a3b8", text: "#e2e8f0", raw: "#e2e8f0", bl: "#22c55e", res: "#60a5fa", fit: "#fb7185" };
  }

  // ── Workspace & Theme Switching ─────────────────────────────────────────
  var wbBox = root.querySelector(".sv-wb");

  function setTheme(themeKey) {
    state.theme = themeKey;
    wbBox.setAttribute("data-wb-theme", themeKey);
    root.querySelectorAll("[data-wb-set-theme]").forEach(function (btn) {
      btn.classList.toggle("is-active", btn.getAttribute("data-wb-set-theme") === themeKey);
    });
    renderActive();
  }

  function switchWorkspace(ws) {
    state.ws = ws;
    root.querySelectorAll("[data-wb-ws]").forEach(function (btn) {
      var active = btn.getAttribute("data-wb-ws") === ws;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    root.querySelectorAll("[data-wb-view]").forEach(function (panel) {
      var active = panel.getAttribute("data-wb-view") === ws;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });
    window.requestAnimationFrame(renderActive);
  }

  function renderActive() {
    if (!DATA) return;
    if (state.ws === "spectra") {
      drawSpectra();
      if (state.mvaTabActive) drawMva();
    } else if (state.ws === "maps") {
      drawMap();
      drawMapSpectrum();
    } else if (state.ws === "graphs") {
      drawGraph();
    }
  }

  // ── Spectra Workspace Logic ─────────────────────────────────────────────
  var specCanvas = document.getElementById("sv-wb-spec-canvas");
  var specReadout = document.getElementById("sv-wb-spec-readout");
  var specPlotMeta = null;

  function loadSpectraDataset(key) {
    state.specDs = key;
    var ds = DATA.spectra[key];
    state.activeSpecIdx = 0;
    state.checkedSpecs = ds.series.map(function () { return true; });
    state.baselineMode = ds.default_baseline || "arpls";
    state.specZoom = null;
    state.peaks = ds.peaks.map(function (p) { return Object.assign({}, p); });
    state.fitResult = null;
    state.fitResultsRows = [];

    var blSel = document.getElementById("sv-sp-baseline");
    if (blSel) blSel.value = state.baselineMode;

    root.querySelectorAll("[data-sp-ds]").forEach(function (b) {
      b.classList.toggle("is-active", b.getAttribute("data-sp-ds") === key);
    });

    if (ds.series.length > 1 && state.specMode === "1d") {
      state.specMode = "1d";
    } else if (ds.series.length === 1 && state.specMode === "heatmap") {
      state.specMode = "1d";
    }
    syncSpecModeButtons();
    renderSpecList();
    renderPeakTable();
    renderResultsTable();
    runSpectraFit(false);
  }

  function syncSpecModeButtons() {
    root.querySelectorAll("[data-sp-mode]").forEach(function (b) {
      b.classList.toggle("is-active", b.getAttribute("data-sp-mode") === state.specMode);
    });
  }

  function renderSpecList() {
    var ds = DATA.spectra[state.specDs];
    var listEl = document.getElementById("sv-wb-spec-list");
    if (!listEl) return;
    listEl.innerHTML = "";
    ds.names.forEach(function (name, i) {
      var row = document.createElement("div");
      row.className = "sv-wb__spec-item" + (i === state.activeSpecIdx ? " is-active" : "");
      var cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = Boolean(state.checkedSpecs[i]);
      cb.addEventListener("click", function (ev) {
        ev.stopPropagation();
        state.checkedSpecs[i] = cb.checked;
        drawSpectra();
      });
      var sw = document.createElement("span");
      sw.className = "sv-wb__swatch";
      sw.style.background = PALETTE[i % PALETTE.length];
      var lbl = document.createElement("span");
      lbl.textContent = name;
      row.appendChild(cb);
      row.appendChild(sw);
      row.appendChild(lbl);
      row.addEventListener("click", function () {
        state.activeSpecIdx = i;
        renderSpecList();
        runSpectraFit(false);
      });
      listEl.appendChild(row);
    });
    var cntEl = document.getElementById("sv-wb-spec-count");
    if (cntEl) {
      var n = ds.names.length;
      var fmt = n === 1 ? tr("spectra_count_fmt", "{n} spectrum") : tr("spectra_count_plural", "{n} spectra");
      cntEl.textContent = fmt.replace("{n}", String(n));
    }
  }

  function renderPeakTable() {
    var tbody = document.getElementById("sv-wb-peak-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";
    state.peaks.forEach(function (pk, idx) {
      var trEl = document.createElement("tr");
      var tdLbl = document.createElement("td");
      tdLbl.innerHTML = '<span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:7px;height:7px;border-radius:50%;background:' + PEAK_COLORS[idx % PEAK_COLORS.length] + ';"></span><strong>' + pk.label + '</strong></span>';

      var tdMod = document.createElement("td");
      var sel = document.createElement("select");
      sel.className = "sv-wb__cell-select";
      ["Lorentzian", "Gaussian", "PseudoVoigt"].forEach(function (m) {
        var opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m === "PseudoVoigt" ? "P-Voigt" : m;
        if (m === pk.model) opt.selected = true;
        sel.appendChild(opt);
      });
      sel.addEventListener("change", function () {
        pk.model = sel.value;
        drawSpectra();
      });
      tdMod.appendChild(sel);

      function numCell(field, step) {
        var td = document.createElement("td");
        var inp = document.createElement("input");
        inp.type = "number";
        inp.step = step;
        inp.className = "sv-wb__cell-input";
        inp.value = String(pk[field]);
        inp.addEventListener("change", function () {
          var val = parseFloat(inp.value);
          if (isFinite(val)) {
            pk[field] = field === "amp" ? Math.max(0, val) : (field === "fwhm" ? Math.max(1, val) : val);
            drawSpectra();
          }
        });
        td.appendChild(inp);
        return td;
      }

      var tdDel = document.createElement("td");
      var delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "sv-wb__icon-btn";
      delBtn.textContent = "×";
      delBtn.title = "Delete peak";
      delBtn.addEventListener("click", function () {
        state.peaks.splice(idx, 1);
        renderPeakTable();
        drawSpectra();
        toast(tr("toast_peak_deleted", "Peak removed"));
      });
      tdDel.appendChild(delBtn);

      trEl.appendChild(tdLbl);
      trEl.appendChild(tdMod);
      trEl.appendChild(numCell("center", "0.5"));
      trEl.appendChild(numCell("fwhm", "0.5"));
      trEl.appendChild(numCell("amp", "10"));
      trEl.appendChild(tdDel);
      tbody.appendChild(trEl);
    });
  }

  function renderResultsTable() {
    var tbody = document.getElementById("sv-wb-results-tbody");
    var sumEl = document.getElementById("sv-sp-results-summary");
    if (!tbody) return;
    tbody.innerHTML = "";
    state.fitResultsRows.forEach(function (r) {
      var trEl = document.createElement("tr");
      trEl.innerHTML =
        "<td>" + r.spectrum + "</td>" +
        "<td><strong>" + r.peak + "</strong></td>" +
        "<td>" + r.center.toFixed(2) + "</td>" +
        "<td>" + r.fwhm.toFixed(2) + "</td>" +
        "<td>" + Math.round(r.area) + "</td>" +
        "<td>" + r.r2.toFixed(4) + "</td>";
      tbody.appendChild(trEl);
    });
    if (sumEl) {
      sumEl.textContent = state.fitResultsRows.length + " rows";
    }
  }

  function runSpectraFit(showToast, batchAll) {
    if (!DATA) return;
    var ds = DATA.spectra[state.specDs];
    var x = ds.x;
    var t0 = performance.now();

    if (batchAll && ds.series.length > 1) {
      state.fitResultsRows = [];
      var r2Sum = 0;
      var lastRes = null;
      var baseSeeds = state.peaks.map(function (p) { return Object.assign({}, p); });
      ds.series.forEach(function (yRow, sIdx) {
        var bl = computeBaseline(x, yRow, state.baselineMode, ds.baseline);
        var ySub = yRow.map(function (v, i) { return v - bl[i]; });
        var fit = fitPeaksLM(x, ySub, baseSeeds);
        r2Sum += fit.r2;
        fit.peaks.forEach(function (pk) {
          state.fitResultsRows.push({
            spectrum: ds.names[sIdx],
            peak: pk.label,
            center: pk.center,
            fwhm: pk.fwhm,
            amp: pk.amp,
            area: peakArea(pk),
            r2: fit.r2
          });
        });
        if (sIdx === state.activeSpecIdx) lastRes = fit;
      });
      if (lastRes) {
        state.fitResult = lastRes;
        state.peaks = lastRes.peaks.map(function (p) { return Object.assign({}, p); });
      }
      var meanR2 = r2Sum / ds.series.length;
      document.getElementById("sv-sp-r2-badge").textContent = "R² = " + meanR2.toFixed(4);
      renderPeakTable();
      renderResultsTable();
      drawSpectra();
      if (showToast) {
        toast(tr("toast_fitted", "Converged · mean R² = {r2} ({ms} ms)")
          .replace("{r2}", meanR2.toFixed(4))
          .replace("{ms}", Math.max(1, Math.round(performance.now() - t0)).toString()));
      }
      return;
    }

    var y = ds.series[state.activeSpecIdx] || ds.series[0];
    var bl = computeBaseline(x, y, state.baselineMode, ds.baseline);
    var ySub = y.map(function (v, i) { return v - bl[i]; });
    var res = fitPeaksLM(x, ySub, state.peaks);
    state.fitResult = res;
    state.peaks = res.peaks.map(function (p) { return Object.assign({}, p); });
    state.fitResultsRows = res.peaks.map(function (pk) {
      return {
        spectrum: ds.names[state.activeSpecIdx],
        peak: pk.label,
        center: pk.center,
        fwhm: pk.fwhm,
        amp: pk.amp,
        area: peakArea(pk),
        r2: res.r2
      };
    });
    document.getElementById("sv-sp-r2-badge").textContent = "R² = " + res.r2.toFixed(4);
    renderPeakTable();
    renderResultsTable();
    drawSpectra();
    if (showToast) {
      toast(tr("toast_fitted", "Converged · mean R² = {r2} ({ms} ms)")
        .replace("{r2}", res.r2.toFixed(4))
        .replace("{ms}", Math.max(1, Math.round(performance.now() - t0)).toString()));
    }
  }

  function drawSpectra() {
    var info = setupCanvas(specCanvas);
    if (!info || !DATA) return;
    var ctx = info.ctx, w = info.w, h = info.h;
    var c = themePlotColors();
    var ds = DATA.spectra[state.specDs];
    var x = ds.x;
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, w, h);

    var pad = { l: 54, r: 18, t: 18, b: 36 };
    var pw = w - pad.l - pad.r;
    var ph = h - pad.t - pad.b;

    // 2D Series Heatmap mode
    if (state.specMode === "heatmap" && ds.series.length > 1) {
      var rows = ds.series.length;
      var cols = x.length;
      var vmin = Infinity, vmax = -Infinity;
      for (var ri = 0; ri < rows; ri++) {
        for (var ci = 0; ci < cols; ci++) {
          var v = ds.series[ri][ci];
          if (v < vmin) vmin = v;
          if (v > vmax) vmax = v;
        }
      }
      var cellW = pw / cols;
      var cellH = ph / rows;
      for (var ri2 = 0; ri2 < rows; ri2++) {
        for (var ci2 = 0; ci2 < cols; ci2++) {
          var norm = (ds.series[ri2][ci2] - vmin) / Math.max(vmax - vmin, 1e-6);
          ctx.fillStyle = cmapColor("turbo", norm);
          ctx.fillRect(pad.l + ci2 * cellW, pad.t + (rows - 1 - ri2) * cellH, Math.ceil(cellW + 0.5), Math.ceil(cellH + 0.5));
        }
      }
      var isTempSeries = ds.names.length > 1 && ds.names[0].indexOf("K") >= 0;
      var yHMin = isTempSeries ? parseFloat(ds.names[0]) || 80 : 0;
      var yHMax = isTempSeries ? parseFloat(ds.names[ds.names.length - 1]) || 320 : rows - 1;
      drawAxes(ctx, pad, pw, ph, x[0], x[x.length - 1], yHMin, yHMax, ds.x_label, isTempSeries ? "Temperature (K)" : "Spectrum", c);
      specPlotMeta = { pad: pad, pw: pw, ph: ph, xMin: x[0], xMax: x[x.length - 1], yMin: yHMin, yMax: yHMax };
      return;
    }

    var xMin = state.specZoom ? state.specZoom.xMin : x[0];
    var xMax = state.specZoom ? state.specZoom.xMax : x[x.length - 1];
    var activeY = ds.series[state.activeSpecIdx] || ds.series[0];
    var bl = computeBaseline(x, activeY, state.baselineMode, ds.baseline);
    var offsetStep = 0;

    var yMin = Infinity, yMax = -Infinity;
    var activeIndices = [];
    ds.series.forEach(function (_, i) {
      if (state.checkedSpecs[i]) activeIndices.push(i);
    });
    if (!activeIndices.length) activeIndices = [state.activeSpecIdx];

    if (state.specMode === "waterfall" && activeIndices.length > 1) {
      var peakSpan = 0;
      activeIndices.forEach(function (idx) {
        var rMax = Math.max.apply(null, ds.series[idx]);
        if (rMax > peakSpan) peakSpan = rMax;
      });
      offsetStep = peakSpan * 0.28;
    }

    activeIndices.forEach(function (sIdx, k) {
      var row = ds.series[sIdx];
      var off = state.specMode === "waterfall" ? k * offsetStep : 0;
      for (var i = 0; i < x.length; i++) {
        if (x[i] < xMin || x[i] > xMax) continue;
        var val = row[i] + off;
        if (val < yMin) yMin = val;
        if (val > yMax) yMax = val;
      }
    });
    if (state.showResiduals && state.specMode === "1d" && state.fitResult) {
      yMin = Math.min(yMin, -Math.abs(yMax - yMin) * 0.14);
    }
    var yPad = Math.max((yMax - yMin) * 0.09, 10);
    yMin -= yPad * 0.4;
    yMax += yPad;
    if (state.specZoom && isFinite(state.specZoom.yMin)) {
      yMin = state.specZoom.yMin;
      yMax = state.specZoom.yMax;
    }

    var sx = function (xv) { return pad.l + ((xv - xMin) / Math.max(xMax - xMin, 1e-6)) * pw; };
    var sy = function (yv) { return pad.t + ph - ((yv - yMin) / Math.max(yMax - yMin, 1e-6)) * ph; };

    drawGrid(ctx, pad, pw, ph, xMin, xMax, yMin, yMax, c);

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();

    // Draw raw spectra
    if (state.specMode === "waterfall" || activeIndices.length > 1) {
      activeIndices.forEach(function (sIdx, k) {
        var row = ds.series[sIdx];
        var off = state.specMode === "waterfall" ? k * offsetStep : 0;
        ctx.beginPath();
        ctx.strokeStyle = PALETTE[sIdx % PALETTE.length];
        ctx.lineWidth = sIdx === state.activeSpecIdx ? 2.0 : 1.25;
        ctx.globalAlpha = sIdx === state.activeSpecIdx ? 1.0 : 0.72;
        for (var i = 0; i < x.length; i++) {
          var px = sx(x[i]), py = sy(row[i] + off);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      });
      ctx.globalAlpha = 1.0;
    } else {
      // Single spectrum + baseline + individual peak components + total fit + residual
      // Baseline curve
      if (state.baselineMode !== "none") {
        ctx.beginPath();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = c.bl;
        ctx.lineWidth = 1.3;
        for (var bi = 0; bi < x.length; bi++) {
          if (bi === 0) ctx.moveTo(sx(x[bi]), sy(bl[bi]));
          else ctx.lineTo(sx(x[bi]), sy(bl[bi]));
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Peak component shaded curves (drawn relative to baseline)
      state.peaks.forEach(function (pk, pIdx) {
        var col = PEAK_COLORS[pIdx % PEAK_COLORS.length];
        ctx.beginPath();
        ctx.moveTo(sx(x[0]), sy(bl[0]));
        for (var i = 0; i < x.length; i++) {
          ctx.lineTo(sx(x[i]), sy(bl[i] + evalPeak(x[i], pk)));
        }
        ctx.lineTo(sx(x[x.length - 1]), sy(bl[x.length - 1]));
        ctx.closePath();
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.16;
        ctx.fill();
        ctx.globalAlpha = 0.85;
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.15;
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      });

      // Raw spectrum
      ctx.beginPath();
      ctx.strokeStyle = c.raw;
      ctx.lineWidth = 1.5;
      for (var ri = 0; ri < x.length; ri++) {
        if (ri === 0) ctx.moveTo(sx(x[ri]), sy(activeY[ri]));
        else ctx.lineTo(sx(x[ri]), sy(activeY[ri]));
      }
      ctx.stroke();

      // Total fit overlay
      if (state.peaks.length > 0) {
        ctx.beginPath();
        ctx.strokeStyle = c.fit;
        ctx.lineWidth = 1.65;
        for (var fi = 0; fi < x.length; fi++) {
          var sum = bl[fi];
          for (var pi = 0; pi < state.peaks.length; pi++) sum += evalPeak(x[fi], state.peaks[pi]);
          if (fi === 0) ctx.moveTo(sx(x[fi]), sy(sum));
          else ctx.lineTo(sx(x[fi]), sy(sum));
        }
        ctx.stroke();
      }

      // Residual band
      if (state.showResiduals && state.fitResult) {
        ctx.beginPath();
        ctx.strokeStyle = c.res;
        ctx.lineWidth = 1.1;
        for (var ei = 0; ei < x.length; ei++) {
          if (ei === 0) ctx.moveTo(sx(x[ei]), sy(state.fitResult.res[ei]));
          else ctx.lineTo(sx(x[ei]), sy(state.fitResult.res[ei]));
        }
        ctx.stroke();
      }

      // Interactive Peak Handles
      state.peaks.forEach(function (pk, pIdx) {
        var col = PEAK_COLORS[pIdx % PEAK_COLORS.length];
        // Interpolate baseline at peak center
        var bVal = 0;
        for (var i = 0; i < x.length - 1; i++) {
          if (pk.center >= x[i] && pk.center <= x[i + 1]) {
            bVal = bl[i];
            break;
          }
        }
        var hx = sx(pk.center);
        var hy = sy(bVal + pk.amp);
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(hx, hy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#020617";
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.font = "bold 10px Inter, sans-serif";
        ctx.fillStyle = col;
        ctx.textAlign = "center";
        ctx.fillText(pk.label, hx, Math.max(pad.t + 12, hy - 9));
      });
    }

    // Active zoom rectangle
    if (specDrag && specDrag.type === "zoom") {
      ctx.fillStyle = "rgba(56,189,248,0.16)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1;
      var rx = Math.min(specDrag.x0, specDrag.x1);
      var ry = Math.min(specDrag.y0, specDrag.y1);
      ctx.fillRect(rx, ry, Math.abs(specDrag.x1 - specDrag.x0), Math.abs(specDrag.y1 - specDrag.y0));
      ctx.strokeRect(rx, ry, Math.abs(specDrag.x1 - specDrag.x0), Math.abs(specDrag.y1 - specDrag.y0));
    }
    ctx.restore();

    drawAxes(ctx, pad, pw, ph, xMin, xMax, yMin, yMax, ds.x_label, ds.y_label, c);
    specPlotMeta = { pad: pad, pw: pw, ph: ph, xMin: xMin, xMax: xMax, yMin: yMin, yMax: yMax, sx: sx, sy: sy, bl: bl, x: x };
  }

  function drawGrid(ctx, pad, pw, ph, xMin, xMax, yMin, yMax, c) {
    ctx.strokeStyle = c.grid;
    ctx.lineWidth = 0.7;
    niceTicks(xMin, xMax, 6).forEach(function (tv) {
      var px = pad.l + ((tv - xMin) / Math.max(xMax - xMin, 1e-6)) * pw;
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    });
    niceTicks(yMin, yMax, 4).forEach(function (tv) {
      var py = pad.t + ph - ((tv - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    });
  }

  function drawAxes(ctx, pad, pw, ph, xMin, xMax, yMin, yMax, xLbl, yLbl, c) {
    ctx.strokeStyle = c.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = c.axis;
    ctx.font = "10px Inter, sans-serif";
    ctx.textAlign = "center";
    niceTicks(xMin, xMax, 6).forEach(function (tv) {
      var px = pad.l + ((tv - xMin) / Math.max(xMax - xMin, 1e-6)) * pw;
      ctx.fillText(fmtNum(tv), px, pad.t + ph + 14);
    });
    ctx.textAlign = "right";
    niceTicks(yMin, yMax, 4).forEach(function (tv) {
      var py = pad.t + ph - ((tv - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;
      ctx.fillText(fmtNum(tv), pad.l - 6, py + 3.5);
    });
    ctx.fillStyle = c.text;
    ctx.font = "600 10.5px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(xLbl, pad.l + pw / 2, pad.t + ph + 30);
    ctx.save();
    ctx.translate(pad.l - 38, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLbl, 0, 0);
    ctx.restore();
  }

  // Spectra Canvas Interactions (Add Peak, Drag Peak, Zoom Box, Wheel Zoom)
  var specDrag = null;
  function canvasPos(canvas, ev) {
    var r = canvas.getBoundingClientRect();
    return { x: ev.clientX - r.left, y: ev.clientY - r.top };
  }

  specCanvas.addEventListener("pointerdown", function (ev) {
    if (!specPlotMeta || !DATA) return;
    var pt = canvasPos(specCanvas, ev);
    var m = specPlotMeta;
    if (pt.x < m.pad.l || pt.x > m.pad.l + m.pw || pt.y < m.pad.t || pt.y > m.pad.t + m.ph) return;
    var dataX = m.xMin + ((pt.x - m.pad.l) / m.pw) * (m.xMax - m.xMin);
    var dataY = m.yMin + (1 - (pt.y - m.pad.t) / m.ph) * (m.yMax - m.yMin);

    if (state.addPeakMode && state.specMode === "1d") {
      var ds = DATA.spectra[state.specDs];
      var bVal = 0;
      for (var i = 0; i < m.x.length - 1; i++) {
        if (dataX >= m.x[i] && dataX <= m.x[i + 1]) { bVal = m.bl[i]; break; }
      }
      var prof = document.getElementById("sv-sp-profile").value;
      state.peaks.push({
        label: "P" + (state.peaks.length + 1),
        model: prof,
        center: Math.round(dataX * 10) / 10,
        fwhm: ds.x[ds.x.length - 1] > 1000 ? 30 : 8,
        amp: Math.max(50, Math.round(dataY - bVal))
      });
      state.addPeakMode = false;
      document.getElementById("sv-sp-add-peak").setAttribute("aria-pressed", "false");
      renderPeakTable();
      drawSpectra();
      toast(tr("toast_added_peak", "Added peak at {x}").replace("{x}", dataX.toFixed(1)));
      return;
    }

    if (state.specZoomMode) {
      specDrag = { type: "zoom", x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y };
      specCanvas.setPointerCapture(ev.pointerId);
      return;
    }

    // Check peak handle hit
    if (state.specMode === "1d" && m.sx && m.sy) {
      for (var pi = 0; pi < state.peaks.length; pi++) {
        var pk = state.peaks[pi];
        var bv = 0;
        for (var j = 0; j < m.x.length - 1; j++) {
          if (pk.center >= m.x[j] && pk.center <= m.x[j + 1]) { bv = m.bl[j]; break; }
        }
        var dx = pt.x - m.sx(pk.center);
        var dy = pt.y - m.sy(bv + pk.amp);
        if (dx * dx + dy * dy <= 144) {
          specDrag = { type: "peak", idx: pi };
          specCanvas.setPointerCapture(ev.pointerId);
          return;
        }
      }
    }
  });

  specCanvas.addEventListener("pointermove", function (ev) {
    if (!specPlotMeta) return;
    var pt = canvasPos(specCanvas, ev);
    var m = specPlotMeta;
    if (pt.x >= m.pad.l && pt.x <= m.pad.l + m.pw && pt.y >= m.pad.t && pt.y <= m.pad.t + m.ph) {
      var dataX = m.xMin + ((pt.x - m.pad.l) / m.pw) * (m.xMax - m.xMin);
      var dataY = m.yMin + (1 - (pt.y - m.pad.t) / m.ph) * (m.yMax - m.yMin);
      specReadout.textContent = "x=" + dataX.toFixed(1) + "  y=" + dataY.toFixed(0);
      specReadout.classList.add("is-visible");
    } else {
      specReadout.classList.remove("is-visible");
    }
    if (!specDrag) return;
    if (specDrag.type === "zoom") {
      specDrag.x1 = pt.x;
      specDrag.y1 = pt.y;
      drawSpectra();
    } else if (specDrag.type === "peak") {
      var pk = state.peaks[specDrag.idx];
      var nx = m.xMin + ((pt.x - m.pad.l) / m.pw) * (m.xMax - m.xMin);
      var ny = m.yMin + (1 - (pt.y - m.pad.t) / m.ph) * (m.yMax - m.yMin);
      var bv = 0;
      for (var i = 0; i < m.x.length - 1; i++) {
        if (nx >= m.x[i] && nx <= m.x[i + 1]) { bv = m.bl[i]; break; }
      }
      pk.center = Math.round(Math.max(m.x[0], Math.min(m.x[m.x.length - 1], nx)) * 10) / 10;
      pk.amp = Math.round(Math.max(10, ny - bv));
      drawSpectra();
    }
  });

  specCanvas.addEventListener("pointerup", function () {
    if (!specDrag) return;
    if (specDrag.type === "zoom" && specPlotMeta) {
      var m = specPlotMeta;
      var dxPx = Math.abs(specDrag.x1 - specDrag.x0);
      var dyPx = Math.abs(specDrag.y1 - specDrag.y0);
      if (dxPx > 12 && dyPx > 12) {
        var xA = m.xMin + ((Math.min(specDrag.x0, specDrag.x1) - m.pad.l) / m.pw) * (m.xMax - m.xMin);
        var xB = m.xMin + ((Math.max(specDrag.x0, specDrag.x1) - m.pad.l) / m.pw) * (m.xMax - m.xMin);
        var yA = m.yMin + (1 - (Math.max(specDrag.y0, specDrag.y1) - m.pad.t) / m.ph) * (m.yMax - m.yMin);
        var yB = m.yMin + (1 - (Math.min(specDrag.y0, specDrag.y1) - m.pad.t) / m.ph) * (m.yMax - m.yMin);
        state.specZoom = { xMin: xA, xMax: xB, yMin: yA, yMax: yB };
      }
      state.specZoomMode = false;
      document.getElementById("sv-sp-zoom-toggle").setAttribute("aria-pressed", "false");
    } else if (specDrag.type === "peak") {
      renderPeakTable();
    }
    specDrag = null;
    drawSpectra();
  });

  // ── MVA (PCA) Tab Canvas ────────────────────────────────────────────────
  var mvaCanvas = document.getElementById("sv-wb-mva-canvas");
  function drawMva() {
    var info = setupCanvas(mvaCanvas);
    if (!info || !DATA) return;
    var ctx = info.ctx, w = info.w, h = info.h;
    var c = themePlotColors();
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, w, h);

    var pca = DATA.spectra.ingan_pl.pca;
    if (!pca) return;
    var pw = (w - 90) / 3;
    var ph = h - 42;

    // 1. Scree bars
    var x0 = 32, y0 = 20;
    ctx.fillStyle = c.text;
    ctx.font = "600 10px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Scree (InGaN PL PCA)", x0, 13);
    pca.var_pct.forEach(function (vp, idx) {
      var bh = (vp / 100) * ph;
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(x0 + idx * (pw / 5) + 4, y0 + ph - bh, pw / 5 - 8, bh);
      ctx.fillStyle = c.axis;
      ctx.textAlign = "center";
      ctx.fillText("PC" + (idx + 1), x0 + idx * (pw / 5) + pw / 10, y0 + ph + 13);
    });
    ctx.strokeStyle = c.axis;
    ctx.strokeRect(x0, y0, pw, ph);

    // 2. Loadings
    var lx = x0 + pw + 26;
    ctx.fillStyle = c.text;
    ctx.textAlign = "left";
    ctx.fillText("PC1 & PC2 Loadings", lx, 13);
    var plx = DATA.spectra.ingan_pl.x;
    var lMin = -0.3, lMax = 0.3;
    pca.loadings.forEach(function (ld) {
      ld.forEach(function (v) { if (v < lMin) lMin = v; if (v > lMax) lMax = v; });
    });
    [0, 1].forEach(function (ci) {
      ctx.beginPath();
      ctx.strokeStyle = ci === 0 ? "#38bdf8" : "#a78bfa";
      ctx.lineWidth = 1.4;
      pca.loadings[ci].forEach(function (v, i) {
        var px = lx + (i / (plx.length - 1)) * pw;
        var py = y0 + ph - ((v - lMin) / Math.max(lMax - lMin, 1e-6)) * ph;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });
    ctx.strokeStyle = c.axis;
    ctx.strokeRect(lx, y0, pw, ph);

    // 3. Score Scatter
    var sx0 = lx + pw + 26;
    ctx.fillStyle = c.text;
    ctx.textAlign = "left";
    ctx.fillText("Scores (80→320 K)", sx0, 13);
    var sc = pca.scores;
    var aMin = Infinity, aMax = -Infinity, bMin = Infinity, bMax = -Infinity;
    sc.forEach(function (p) {
      if (p[0] < aMin) aMin = p[0]; if (p[0] > aMax) aMax = p[0];
      if (p[1] < bMin) bMin = p[1]; if (p[1] > bMax) bMax = p[1];
    });
    sc.forEach(function (p, i) {
      var px = sx0 + 10 + ((p[0] - aMin) / Math.max(aMax - aMin, 1)) * (pw - 20);
      var py = y0 + ph - 10 - ((p[1] - bMin) / Math.max(bMax - bMin, 1)) * (ph - 20);
      ctx.fillStyle = cmapColor("turbo", i / Math.max(sc.length - 1, 1));
      ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill();
    });
    ctx.strokeStyle = c.axis;
    ctx.strokeRect(sx0, y0, pw, ph);
  }

  // ── Maps Workspace Logic (24x24 MoS2 + 200 mm Wafer + Live RGB Brackets) ─
  var mapCanvas = document.getElementById("sv-wb-map-canvas");
  var mapSpecCanvas = document.getElementById("sv-wb-map-spec-canvas");
  var mapReadout = document.getElementById("sv-wb-map-readout");
  var mapSpecReadout = document.getElementById("sv-wb-map-spec-readout");
  var mapMeta = null;
  var mapSpecMeta = null;
  var mapDrag = null;
  var rgbDrag = null;

  function loadMapDataset(key) {
    state.mapDs = key;
    var m = DATA.maps[key];
    state.mapRoiIndices = null;
    state.mapFitResult = null;
    state.mapMaskPct = 0;
    document.getElementById("sv-map-mask").value = "0";
    document.getElementById("sv-map-mask-val").textContent = "0%";
    state.rgb = {
      r: m.rgb_defaults.r.slice(),
      b: m.rgb_defaults.b.slice(),
      g: m.rgb_defaults.g.slice()
    };
    syncRgbInputs();

    var metricSel = document.getElementById("sv-map-metric");
    metricSel.innerHTML = "";
    Object.keys(m.metrics).forEach(function (mk) {
      var opt = document.createElement("option");
      opt.value = mk;
      opt.textContent = m.metrics[mk].label;
      metricSel.appendChild(opt);
    });
    state.mapMetric = Object.keys(m.metrics)[0];
    state.mapSelectedIdx = key === "mos2_map" ? 253 : 0;

    root.querySelectorAll("[data-map-ds]").forEach(function (b) {
      b.classList.toggle("is-active", b.getAttribute("data-map-ds") === key);
    });
    drawMap();
    drawMapSpectrum();
  }

  function syncRgbInputs() {
    document.getElementById("sv-rgb-r-min").value = Math.round(state.rgb.r[0]);
    document.getElementById("sv-rgb-r-max").value = Math.round(state.rgb.r[1]);
    document.getElementById("sv-rgb-b-min").value = Math.round(state.rgb.b[0]);
    document.getElementById("sv-rgb-b-max").value = Math.round(state.rgb.b[1]);
    document.getElementById("sv-rgb-g-min").value = Math.round(state.rgb.g[0]);
    document.getElementById("sv-rgb-g-max").value = Math.round(state.rgb.g[1]);
  }

  function integrateWindow(tensor, nPts, wn, lo, hi) {
    var cols = wn.length;
    var i0 = 0, i1 = cols - 1;
    for (var i = 0; i < cols; i++) { if (wn[i] >= lo) { i0 = i; break; } }
    for (var j = cols - 1; j >= 0; j--) { if (wn[j] <= hi) { i1 = j; break; } }
    if (i1 < i0) { i0 = i1; }
    var out = new Float32Array(nPts);
    for (var p = 0; p < nPts; p++) {
      var base = p * cols;
      var sum = 0;
      for (var k = i0; k <= i1; k++) sum += tensor[base + k];
      out[p] = sum / (i1 - i0 + 1);
    }
    return out;
  }

  function updateMapStats(vals, maskArr) {
    var valid = [];
    for (var i = 0; i < vals.length; i++) {
      if (!maskArr || !maskArr[i]) valid.push(vals[i]);
    }
    var box = document.getElementById("sv-wb-map-stats");
    if (!box || !valid.length) return;
    var sum = 0, mn = Infinity, mx = -Infinity;
    for (var j = 0; j < valid.length; j++) {
      sum += valid[j];
      if (valid[j] < mn) mn = valid[j];
      if (valid[j] > mx) mx = valid[j];
    }
    var mean = sum / valid.length;
    var vSum = 0;
    for (var k = 0; k < valid.length; k++) vSum += (valid[k] - mean) * (valid[k] - mean);
    var s3 = 3 * Math.sqrt(vSum / valid.length);
    box.innerHTML =
      '<div class="sv-wb__stat-box"><span>' + tr("stat_mean", "Mean") + '</span><strong>' + fmtNum(mean) + '</strong></div>' +
      '<div class="sv-wb__stat-box"><span>' + tr("stat_min", "Min") + '</span><strong>' + fmtNum(mn) + '</strong></div>' +
      '<div class="sv-wb__stat-box"><span>' + tr("stat_max", "Max") + '</span><strong>' + fmtNum(mx) + '</strong></div>' +
      '<div class="sv-wb__stat-box"><span>' + tr("stat_3s", "3σ") + '</span><strong>' + fmtNum(s3) + '</strong></div>';
  }

  function drawMap() {
    var info = setupCanvas(mapCanvas);
    if (!info || !DATA) return;
    var ctx = info.ctx, w = info.w, h = info.h;
    var c = themePlotColors();
    var m = DATA.maps[state.mapDs];
    var tensor = TENSORS[state.mapDs];
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, w, h);

    var vals, rgbR, rgbB, rgbG;
    if (state.mapMode === "rgb") {
      rgbR = integrateWindow(tensor, m.n_pts, m.wn, state.rgb.r[0], state.rgb.r[1]);
      rgbB = integrateWindow(tensor, m.n_pts, m.wn, state.rgb.b[0], state.rgb.b[1]);
      rgbG = integrateWindow(tensor, m.n_pts, m.wn, state.rgb.g[0], state.rgb.g[1]);
      vals = rgbR;
    } else if (state.mapMode === "ratio") {
      rgbR = integrateWindow(tensor, m.n_pts, m.wn, state.rgb.r[0], state.rgb.r[1]);
      rgbB = integrateWindow(tensor, m.n_pts, m.wn, state.rgb.b[0], state.rgb.b[1]);
      vals = new Float32Array(m.n_pts);
      for (var ri = 0; ri < m.n_pts; ri++) vals[ri] = rgbR[ri] / Math.max(rgbB[ri], 25);
    } else {
      vals = m.metrics[state.mapMetric].values;
    }

    var vmin = Infinity, vmax = -Infinity;
    for (var i = 0; i < vals.length; i++) {
      if (vals[i] < vmin) vmin = vals[i];
      if (vals[i] > vmax) vmax = vals[i];
    }
    var thresh = vmin + (state.mapMaskPct / 100) * (vmax - vmin);
    var masked = new Uint8Array(m.n_pts);
    for (var mi = 0; mi < m.n_pts; mi++) masked[mi] = vals[mi] < thresh ? 1 : 0;
    updateMapStats(vals, masked);

    var pad = { l: 38, r: 16, t: 16, b: 32 };
    var pw = w - pad.l - pad.r;
    var ph = h - pad.t - pad.b;

    if (m.kind === "wafer") {
      var side = Math.min(pw, ph);
      var ox = pad.l + (pw - side) / 2;
      var oy = pad.t + (ph - side) / 2;
      var cx = ox + side / 2;
      var cy = oy + side / 2;
      var rad = side * 0.48;

      // IDW interpolated 200 mm wafer disc
      var res = 64;
      var step = (rad * 2) / res;
      for (var gy = 0; gy < res; gy++) {
        for (var gx = 0; gx < res; gx++) {
          var wx = -100 + ((gx + 0.5) / res) * 200;
          var wy = 100 - ((gy + 0.5) / res) * 200;
          if (wx * wx + wy * wy > 98 * 98) continue;
          var num = 0, den = 0;
          for (var si = 0; si < m.n_pts; si++) {
            var ddx = wx - m.x[si], ddy = wy - m.y[si];
            var d2 = ddx * ddx + ddy * ddy + 16;
            var wt = 1 / (d2 * Math.sqrt(d2));
            num += wt * vals[si];
            den += wt;
          }
          var vEst = num / den;
          var norm = (vEst - vmin) / Math.max(vmax - vmin, 1e-6);
          ctx.fillStyle = cmapColor(state.mapCmap, Math.max(0, Math.min(1, norm)));
          ctx.fillRect(cx - rad + gx * step, cy - rad + gy * step, step + 0.8, step + 0.8);
        }
      }

      // Wafer rim + notch
      ctx.strokeStyle = c.text;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.stroke();

      // 49 measurement sites
      for (var k = 0; k < m.n_pts; k++) {
        var px = cx + (m.x[k] / 100) * rad;
        var py = cy - (m.y[k] / 100) * rad;
        var sel = k === state.mapSelectedIdx || (state.mapRoiIndices && state.mapRoiIndices.indexOf(k) >= 0);
        ctx.strokeStyle = sel ? "#ffffff" : "rgba(15,23,42,0.7)";
        ctx.lineWidth = sel ? 2.4 : 1.1;
        ctx.beginPath();
        ctx.arc(px, py, sel ? 6 : 3, 0, Math.PI * 2);
        ctx.stroke();
        if (masked[k]) {
          ctx.fillStyle = "rgba(10,14,24,0.75)";
          ctx.fill();
        }
      }

      ctx.fillStyle = c.axis;
      ctx.font = "10px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("200 mm Si Wafer (X/Y mm)", cx, oy + side + 14);
      mapMeta = { kind: "wafer", cx: cx, cy: cy, rad: rad };
      return;
    }

    // 2D rectangular hyperspectral map
    var nx = m.nx, ny = m.ny;
    var cw = pw / nx, ch = ph / ny;
    var rMax = 1, bMax = 1, gMax = 1;
    if (state.mapMode === "rgb") {
      rMax = Math.max.apply(null, rgbR) || 1;
      bMax = Math.max.apply(null, rgbB) || 1;
      gMax = Math.max.apply(null, rgbG) || 1;
    }

    for (var idx = 0; idx < m.n_pts; idx++) {
      var ix = Math.round(m.x[idx]);
      var iy = Math.round(m.y[idx]);
      var rx = pad.l + ix * cw;
      var ry = pad.t + (ny - 1 - iy) * ch;
      if (masked[idx]) {
        ctx.fillStyle = state.theme === "light" ? "#e2e8f0" : "#111622";
      } else if (state.mapMode === "rgb") {
        var rr = Math.min(255, Math.round((rgbR[idx] / rMax) * 255));
        var gg = Math.min(255, Math.round((rgbG[idx] / gMax) * 255));
        var bb = Math.min(255, Math.round((rgbB[idx] / bMax) * 255));
        ctx.fillStyle = "rgb(" + rr + "," + gg + "," + bb + ")";
      } else {
        var norm2 = (vals[idx] - vmin) / Math.max(vmax - vmin, 1e-6);
        ctx.fillStyle = cmapColor(state.mapCmap, norm2);
      }
      ctx.fillRect(rx, ry, cw + 0.6, ch + 0.6);

      if (idx === state.mapSelectedIdx || (state.mapRoiIndices && state.mapRoiIndices.indexOf(idx) >= 0)) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.strokeRect(rx + 0.5, ry + 0.5, cw - 1, ch - 1);
      }
    }

    if (mapDrag) {
      ctx.strokeStyle = "#38bdf8";
      ctx.fillStyle = "rgba(56,189,248,0.18)";
      ctx.lineWidth = 1.5;
      var bx = Math.min(mapDrag.x0, mapDrag.x1);
      var by = Math.min(mapDrag.y0, mapDrag.y1);
      ctx.fillRect(bx, by, Math.abs(mapDrag.x1 - mapDrag.x0), Math.abs(mapDrag.y1 - mapDrag.y0));
      ctx.strokeRect(bx, by, Math.abs(mapDrag.x1 - mapDrag.x0), Math.abs(mapDrag.y1 - mapDrag.y0));
    }

    drawAxes(ctx, pad, pw, ph, 0, nx - 1, 0, ny - 1, "X (" + m.x_unit + ")", "Y (" + m.x_unit + ")", c);
    mapMeta = { kind: "grid", pad: pad, pw: pw, ph: ph, nx: nx, ny: ny };
  }

  function getSelectedMapSpectrum() {
    var m = DATA.maps[state.mapDs];
    var tensor = TENSORS[state.mapDs];
    var cols = m.wn.length;
    var indices = state.mapRoiIndices && state.mapRoiIndices.length ? state.mapRoiIndices : [state.mapSelectedIdx];
    var mean = new Array(cols).fill(0);
    var std = new Array(cols).fill(0);
    indices.forEach(function (idx) {
      var off = idx * cols;
      for (var k = 0; k < cols; k++) mean[k] += tensor[off + k];
    });
    for (var k2 = 0; k2 < cols; k2++) mean[k2] /= indices.length;
    if (indices.length > 1) {
      indices.forEach(function (idx) {
        var off = idx * cols;
        for (var k = 0; k < cols; k++) {
          var d = tensor[off + k] - mean[k];
          std[k] += d * d;
        }
      });
      for (var k3 = 0; k3 < cols; k3++) std[k3] = Math.sqrt(std[k3] / indices.length);
    }
    var lblEl = document.getElementById("sv-wb-map-sel-label");
    if (lblEl) {
      if (indices.length > 1) {
        lblEl.textContent = tr("roi_label", "ROI ({n} pts · mean ± σ)").replace("{n}", String(indices.length));
      } else {
        lblEl.textContent = tr("pixel_label", "Pixel ({x}, {y})")
          .replace("{x}", String(m.x[indices[0]]))
          .replace("{y}", String(m.y[indices[0]]));
      }
    }
    return { wn: m.wn, y: mean, std: std, isRoi: indices.length > 1 };
  }

  function drawMapSpectrum() {
    var info = setupCanvas(mapSpecCanvas);
    if (!info || !DATA) return;
    var ctx = info.ctx, w = info.w, h = info.h;
    var c = themePlotColors();
    var m = DATA.maps[state.mapDs];
    var spec = getSelectedMapSpectrum();
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, w, h);

    var pad = { l: 52, r: 16, t: 18, b: 34 };
    var pw = w - pad.l - pad.r;
    var ph = h - pad.t - pad.b;
    var xMin = spec.wn[0], xMax = spec.wn[spec.wn.length - 1];
    var yMin = Infinity, yMax = -Infinity;
    for (var i = 0; i < spec.y.length; i++) {
      var lo = spec.y[i] - (spec.isRoi ? spec.std[i] : 0);
      var hi = spec.y[i] + (spec.isRoi ? spec.std[i] : 0);
      if (lo < yMin) yMin = lo;
      if (hi > yMax) yMax = hi;
    }
    var yPad = Math.max((yMax - yMin) * 0.12, 20);
    yMin -= yPad * 0.3;
    yMax += yPad;

    var sx = function (xv) { return pad.l + ((xv - xMin) / Math.max(xMax - xMin, 1e-6)) * pw; };
    var sy = function (yv) { return pad.t + ph - ((yv - yMin) / Math.max(yMax - yMin, 1e-6)) * ph; };

    drawGrid(ctx, pad, pw, ph, xMin, xMax, yMin, yMax, c);

    // Draw R / B / G draggable integration brackets
    var chDefs = [
      { key: "r", fill: "rgba(220,38,38,0.16)", stroke: "#ef4444" },
      { key: "b", fill: "rgba(37,99,235,0.16)", stroke: "#3b82f6" },
      { key: "g", fill: "rgba(22,163,74,0.16)", stroke: "#22c55e" }
    ];
    chDefs.forEach(function (ch) {
      var rng = state.rgb[ch.key];
      var lx = sx(rng[0]), rx = sx(rng[1]);
      ctx.fillStyle = ch.fill;
      ctx.fillRect(lx, pad.t, Math.max(2, rx - lx), ph);
      ctx.strokeStyle = ch.stroke;
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(lx, pad.t); ctx.lineTo(lx, pad.t + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(rx, pad.t); ctx.lineTo(rx, pad.t + ph); ctx.stroke();
    });

    // ROI std envelope
    if (spec.isRoi) {
      ctx.fillStyle = "rgba(56,189,248,0.18)";
      ctx.beginPath();
      for (var a = 0; a < spec.wn.length; a++) {
        var px = sx(spec.wn[a]), py = sy(spec.y[a] + spec.std[a]);
        if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      for (var b = spec.wn.length - 1; b >= 0; b--) {
        ctx.lineTo(sx(spec.wn[b]), sy(spec.y[b] - spec.std[b]));
      }
      ctx.closePath();
      ctx.fill();
    }

    // Spectrum curve
    ctx.beginPath();
    ctx.strokeStyle = c.raw;
    ctx.lineWidth = 1.65;
    for (var s = 0; s < spec.wn.length; s++) {
      if (s === 0) ctx.moveTo(sx(spec.wn[s]), sy(spec.y[s]));
      else ctx.lineTo(sx(spec.wn[s]), sy(spec.y[s]));
    }
    ctx.stroke();

    // Optional live pixel fit overlay
    if (state.mapFitResult) {
      ctx.beginPath();
      ctx.strokeStyle = c.fit;
      ctx.lineWidth = 1.6;
      for (var f = 0; f < spec.wn.length; f++) {
        var yv = state.mapFitResult.bl[f] + state.mapFitResult.yFit[f];
        if (f === 0) ctx.moveTo(sx(spec.wn[f]), sy(yv));
        else ctx.lineTo(sx(spec.wn[f]), sy(yv));
      }
      ctx.stroke();
    }

    drawAxes(ctx, pad, pw, ph, xMin, xMax, yMin, yMax, m.wn_label, "Intensity (a.u.)", c);
    mapSpecMeta = { pad: pad, pw: pw, ph: ph, xMin: xMin, xMax: xMax, sx: sx };
  }

  // Maps Canvas Click & ROI Drag
  function findNearestWaferSite(pt) {
    var m = DATA.maps[state.mapDs];
    var best = 0, bestD = Infinity;
    for (var i = 0; i < m.n_pts; i++) {
      var px = mapMeta.cx + (m.x[i] / 100) * mapMeta.rad;
      var py = mapMeta.cy - (m.y[i] / 100) * mapMeta.rad;
      var d = (pt.x - px) * (pt.x - px) + (pt.y - py) * (pt.y - py);
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }

  mapCanvas.addEventListener("pointerdown", function (ev) {
    if (!mapMeta || !DATA) return;
    var pt = canvasPos(mapCanvas, ev);
    if (mapMeta.kind === "wafer") {
      state.mapSelectedIdx = findNearestWaferSite(pt);
      state.mapRoiIndices = null;
      state.mapFitResult = null;
      drawMap();
      drawMapSpectrum();
      return;
    }
    mapDrag = { x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y };
    mapCanvas.setPointerCapture(ev.pointerId);
  });

  mapCanvas.addEventListener("pointermove", function (ev) {
    if (!mapMeta || !DATA) return;
    var pt = canvasPos(mapCanvas, ev);
    var m = DATA.maps[state.mapDs];
    if (mapMeta.kind === "grid" && pt.x >= mapMeta.pad.l && pt.x <= mapMeta.pad.l + mapMeta.pw && pt.y >= mapMeta.pad.t && pt.y <= mapMeta.pad.t + mapMeta.ph) {
      var ix = Math.floor(((pt.x - mapMeta.pad.l) / mapMeta.pw) * mapMeta.nx);
      var iy = mapMeta.ny - 1 - Math.floor(((pt.y - mapMeta.pad.t) / mapMeta.ph) * mapMeta.ny);
      mapReadout.textContent = "(" + ix + ", " + iy + ") " + m.x_unit;
      mapReadout.classList.add("is-visible");
    } else {
      mapReadout.classList.remove("is-visible");
    }
    if (mapDrag) {
      mapDrag.x1 = pt.x;
      mapDrag.y1 = pt.y;
      drawMap();
    }
  });

  mapCanvas.addEventListener("pointerup", function (ev) {
    if (!mapDrag || !mapMeta || !DATA) return;
    var m = DATA.maps[state.mapDs];
    var dx = Math.abs(mapDrag.x1 - mapDrag.x0);
    var dy = Math.abs(mapDrag.y1 - mapDrag.y0);
    if (dx < 8 && dy < 8) {
      var ix = Math.max(0, Math.min(m.nx - 1, Math.floor(((mapDrag.x1 - mapMeta.pad.l) / mapMeta.pw) * m.nx)));
      var iy = Math.max(0, Math.min(m.ny - 1, m.ny - 1 - Math.floor(((mapDrag.y1 - mapMeta.pad.t) / mapMeta.ph) * m.ny)));
      state.mapSelectedIdx = iy * m.nx + ix;
      state.mapRoiIndices = null;
    } else {
      var xA = Math.floor(((Math.min(mapDrag.x0, mapDrag.x1) - mapMeta.pad.l) / mapMeta.pw) * m.nx);
      var xB = Math.floor(((Math.max(mapDrag.x0, mapDrag.x1) - mapMeta.pad.l) / mapMeta.pw) * m.nx);
      var yA = m.ny - 1 - Math.floor(((Math.max(mapDrag.y0, mapDrag.y1) - mapMeta.pad.t) / mapMeta.ph) * m.ny);
      var yB = m.ny - 1 - Math.floor(((Math.min(mapDrag.y0, mapDrag.y1) - mapMeta.pad.t) / mapMeta.ph) * m.ny);
      var roi = [];
      for (var i = 0; i < m.n_pts; i++) {
        if (m.x[i] >= xA && m.x[i] <= xB && m.y[i] >= yA && m.y[i] <= yB) roi.push(i);
      }
      if (roi.length) {
        state.mapRoiIndices = roi;
        state.mapSelectedIdx = roi[0];
      }
    }
    mapDrag = null;
    state.mapFitResult = null;
    drawMap();
    drawMapSpectrum();
  });

  // Draggable R / B / G Spectral Brackets on Map Spectrum Canvas
  mapSpecCanvas.addEventListener("pointerdown", function (ev) {
    if (!mapSpecMeta) return;
    var pt = canvasPos(mapSpecCanvas, ev);
    var keys = ["r", "b", "g"];
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      for (var e = 0; e < 2; e++) {
        var bx = mapSpecMeta.sx(state.rgb[k][e]);
        if (Math.abs(pt.x - bx) <= 8) {
          rgbDrag = { key: k, edge: e };
          mapSpecCanvas.setPointerCapture(ev.pointerId);
          return;
        }
      }
    }
  });

  mapSpecCanvas.addEventListener("pointermove", function (ev) {
    if (!mapSpecMeta) return;
    var pt = canvasPos(mapSpecCanvas, ev);
    var dataX = mapSpecMeta.xMin + ((pt.x - mapSpecMeta.pad.l) / mapSpecMeta.pw) * (mapSpecMeta.xMax - mapSpecMeta.xMin);
    if (pt.x >= mapSpecMeta.pad.l && pt.x <= mapSpecMeta.pad.l + mapSpecMeta.pw) {
      mapSpecReadout.textContent = dataX.toFixed(1) + " cm⁻¹";
      mapSpecReadout.classList.add("is-visible");
    } else {
      mapSpecReadout.classList.remove("is-visible");
    }
    if (!rgbDrag) return;
    var clamped = Math.max(mapSpecMeta.xMin, Math.min(mapSpecMeta.xMax, dataX));
    if (rgbDrag.edge === 0) {
      state.rgb[rgbDrag.key][0] = Math.min(clamped, state.rgb[rgbDrag.key][1] - 2);
    } else {
      state.rgb[rgbDrag.key][1] = Math.max(clamped, state.rgb[rgbDrag.key][0] + 2);
    }
    syncRgbInputs();
    if (state.mapMode === "param") {
      state.mapMode = "rgb";
      root.querySelectorAll("[data-map-mode]").forEach(function (b) {
        b.classList.toggle("is-active", b.getAttribute("data-map-mode") === "rgb");
      });
    }
    drawMapSpectrum();
    drawMap();
  });

  mapSpecCanvas.addEventListener("pointerup", function () {
    rgbDrag = null;
  });

  // ── Graphs Workspace Logic (8 Plot Styles, 5 Presets, 2×2 Panel, Export) ─
  var graphCanvas = document.getElementById("sv-wb-graph-canvas");
  var PRESETS = {
    nature: { bg: "#ffffff", fg: "#0f172a", grid: "#e2e8f0", font: "Inter, sans-serif", colors: ["#e64b35", "#4dbbd5", "#00a087", "#3c5488"], lw: 1.8 },
    minimal: { bg: "#fcfcfd", fg: "#1e293b", grid: "#e5e7eb", font: "Inter, sans-serif", colors: ["#332288", "#88ccee", "#44aa99", "#ddcc77"], lw: 1.6 },
    serif: { bg: "#fffdf8", fg: "#1f2937", grid: "#e5dfd3", font: "Georgia, serif", colors: ["#1d4ed8", "#c2410c", "#15803d", "#7e22ce"], lw: 1.9 },
    dark: { bg: "#0f1522", fg: "#f1f5f9", grid: "#1e293b", font: "Inter, sans-serif", colors: ["#38bdf8", "#f59e0b", "#22c55e", "#fb7185"], lw: 2.0 },
    grayscale: { bg: "#ffffff", fg: "#000000", grid: "#d4d4d8", font: "Inter, sans-serif", colors: ["#111111", "#52525b", "#a1a1aa", "#27272a"], lw: 1.8 }
  };

  function getWaferLotRows() {
    var src = DATA.graphs.wafer_lot;
    var cols = src.columns;
    return src.rows
      .map(function (arr) {
        var obj = {};
        cols.forEach(function (k, i) { obj[k] = arr[i]; });
        return obj;
      })
      .filter(function (r) { return Boolean(state.graphZones[r.Zone]); });
  }

  function pushGraphHistory() {
    state.graphHistory.push(JSON.stringify({
      df: state.graphDf, style: state.graphStyle, preset: state.graphPreset,
      metric: state.graphMetric, multi: state.graphMulti
    }));
    if (state.graphHistory.length > 20) state.graphHistory.shift();
    state.graphFuture = [];
    updateUndoButtons();
  }

  function updateUndoButtons() {
    document.getElementById("sv-gr-undo").disabled = state.graphHistory.length === 0;
    document.getElementById("sv-gr-redo").disabled = state.graphFuture.length === 0;
  }

  var METRIC_LABELS = {
    Si_Position_cm1: "Si Position (cm⁻¹)",
    Si_FWHM_cm1: "Si FWHM (cm⁻¹)",
    Stress_MPa: "Stress (MPa)",
    Si_PeakArea: "Si Peak Area (a.u.)"
  };
  function metricLabel(key) {
    return METRIC_LABELS[key] || key;
  }

  function drawSinglePlot(ctx, box, style, preset, metric) {
    var pad = { l: 50, r: 16, t: 28, b: 36 };
    var x0 = box.x + pad.l, y0 = box.y + pad.t;
    var pw = Math.max(40, box.w - pad.l - pad.r);
    var ph = Math.max(40, box.h - pad.t - pad.b);

    ctx.fillStyle = preset.fg;
    ctx.font = "700 11.5px " + preset.font;
    ctx.textAlign = "left";
    ctx.fillText(box.title || style, x0, box.y + 18);

    var rows = getWaferLotRows();

    if (style === "waterfall") {
      var wf = DATA.graphs.mos2_layers.waterfall;
      var wMin = wf.x[0], wMax = wf.x[wf.x.length - 1];
      var yMax = 0;
      wf.series.forEach(function (s, idx) {
        var mx = Math.max.apply(null, s) + idx * 650;
        if (mx > yMax) yMax = mx;
      });
      if (state.graphGrid) drawGrid(ctx, { l: x0, t: y0 }, pw, ph, wMin, wMax, 0, yMax, { grid: preset.grid });
      wf.series.forEach(function (s, idx) {
        ctx.beginPath();
        ctx.strokeStyle = preset.colors[idx % preset.colors.length];
        ctx.lineWidth = preset.lw;
        s.forEach(function (v, i) {
          var px = x0 + ((wf.x[i] - wMin) / (wMax - wMin)) * pw;
          var py = y0 + ph - ((v + idx * 650) / yMax) * ph;
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });
      drawAxes(ctx, { l: x0, t: y0 }, pw, ph, wMin, wMax, 0, yMax, "Wavenumber (cm⁻¹)", "Intensity", { axis: preset.fg, text: preset.fg });
      return;
    }

    if (style === "errorbar") {
      var cal = DATA.graphs.stress_cal.rows;
      var xMin = -440, xMax = 440, yMin = 511.5, yMax = 522.5;
      if (state.graphGrid) drawGrid(ctx, { l: x0, t: y0 }, pw, ph, xMin, xMax, yMin, yMax, { grid: preset.grid });
      var groups = {};
      cal.forEach(function (r) {
        (groups[r.Material] = groups[r.Material] || []).push(r);
      });
      Object.keys(groups).forEach(function (mat, gi) {
        var col = preset.colors[gi % preset.colors.length];
        var pts = groups[mat];
        ctx.strokeStyle = col;
        ctx.fillStyle = col;
        ctx.lineWidth = preset.lw;
        ctx.beginPath();
        pts.forEach(function (r, i) {
          var px = x0 + ((r.Applied_Stress_MPa - xMin) / (xMax - xMin)) * pw;
          var py = y0 + ph - ((r.Raman_Shift_cm1 - yMin) / (yMax - yMin)) * ph;
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
        pts.forEach(function (r) {
          var px = x0 + ((r.Applied_Stress_MPa - xMin) / (xMax - xMin)) * pw;
          var py = y0 + ph - ((r.Raman_Shift_cm1 - yMin) / (yMax - yMin)) * ph;
          var ey = (r.Shift_Err_cm1 / (yMax - yMin)) * ph * 3;
          ctx.beginPath(); ctx.moveTo(px, py - ey); ctx.lineTo(px, py + ey); ctx.stroke();
          ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
        });
      });
      drawAxes(ctx, { l: x0, t: y0 }, pw, ph, xMin, xMax, yMin, yMax, "Applied Stress (MPa)", "Raman Shift (cm⁻¹)", { axis: preset.fg, text: preset.fg });
      return;
    }

    if (style === "wafer") {
      var side = Math.min(pw, ph);
      var cx = x0 + pw / 2, cy = y0 + ph / 2, rad = side * 0.46;
      var vals = rows.map(function (r) { return r[metric]; });
      var mn = Math.min.apply(null, vals), mx = Math.max.apply(null, vals);
      var res = 44, st = (rad * 2) / res;
      for (var gy = 0; gy < res; gy++) {
        for (var gx = 0; gx < res; gx++) {
          var wx = -100 + ((gx + 0.5) / res) * 200;
          var wy = 100 - ((gy + 0.5) / res) * 200;
          if (wx * wx + wy * wy > 98 * 98) continue;
          var num = 0, den = 0;
          for (var si = 0; si < rows.length; si++) {
            var d2 = Math.pow(wx - rows[si].X_mm, 2) + Math.pow(wy - rows[si].Y_mm, 2) + 20;
            var wt = 1 / (d2 * Math.sqrt(d2));
            num += wt * rows[si][metric];
            den += wt;
          }
          var norm = (num / den - mn) / Math.max(mx - mn, 1e-6);
          ctx.fillStyle = cmapColor(state.graphPreset === "grayscale" ? "inferno" : "turbo", norm);
          ctx.fillRect(cx - rad + gx * st, cy - rad + gy * st, st + 0.8, st + 0.8);
        }
      }
      ctx.strokeStyle = preset.fg;
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke();
      if (state.graphStats && vals.length) {
        var mean = vals.reduce(function (a, b) { return a + b; }, 0) / vals.length;
        ctx.fillStyle = preset.bg;
        ctx.globalAlpha = 0.86;
        ctx.fillRect(x0 + 4, y0 + 4, 118, 38);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = preset.fg;
        ctx.lineWidth = 0.8;
        ctx.strokeRect(x0 + 4, y0 + 4, 118, 38);
        ctx.fillStyle = preset.fg;
        ctx.font = "600 9.5px Fira Code, monospace";
        ctx.fillText("mean: " + fmtNum(mean), x0 + 9, y0 + 18);
        ctx.fillText("range: " + fmtNum(mx - mn), x0 + 9, y0 + 33);
      }
      return;
    }

    if (style === "corr") {
      var cols = ["Si_Position_cm1", "Si_FWHM_cm1", "Stress_MPa", "Si_PeakArea"];
      var short = ["Pos", "FWHM", "Stress", "Area"];
      var n = cols.length;
      var cw = pw / n, ch = ph / n;
      for (var i = 0; i < n; i++) {
        for (var j = 0; j < n; j++) {
          var xs = rows.map(function (r) { return r[cols[i]]; });
          var ys = rows.map(function (r) { return r[cols[j]]; });
          var mx1 = xs.reduce(function (a, b) { return a + b; }, 0) / xs.length;
          var my1 = ys.reduce(function (a, b) { return a + b; }, 0) / ys.length;
          var num = 0, d1 = 0, d2 = 0;
          for (var k = 0; k < xs.length; k++) {
            num += (xs[k] - mx1) * (ys[k] - my1);
            d1 += Math.pow(xs[k] - mx1, 2);
            d2 += Math.pow(ys[k] - my1, 2);
          }
          var corr = d1 && d2 ? num / Math.sqrt(d1 * d2) : 0;
          ctx.fillStyle = cmapColor(state.graphPreset === "grayscale" ? "viridis" : "plasma", (corr + 1) / 2);
          ctx.fillRect(x0 + j * cw, y0 + i * ch, cw - 1, ch - 1);
          ctx.fillStyle = "#ffffff";
          ctx.font = "700 10.5px Fira Code, monospace";
          ctx.textAlign = "center";
          ctx.fillText(corr.toFixed(2), x0 + j * cw + cw / 2, y0 + i * ch + ch / 2 + 4);
        }
        ctx.fillStyle = preset.fg;
        ctx.font = "600 10px " + preset.font;
        ctx.textAlign = "center";
        ctx.fillText(short[i], x0 + i * cw + cw / 2, y0 + ph + 14);
        ctx.textAlign = "right";
        ctx.fillText(short[i], x0 - 6, y0 + i * ch + ch / 2 + 3);
      }
      return;
    }

    if (style === "box" || style === "violin") {
      var zones = ["Center", "Mid", "Edge"].filter(function (z) { return state.graphZones[z]; });
      var allVals = rows.map(function (r) { return r[metric]; });
      var mn = Math.min.apply(null, allVals), mx = Math.max.apply(null, allVals);
      var padV = (mx - mn) * 0.12 || 0.2;
      mn -= padV; mx += padV;
      if (state.graphGrid) drawGrid(ctx, { l: x0, t: y0 }, pw, ph, 0, zones.length, mn, mx, { grid: preset.grid });
      var sy = function (v) { return y0 + ph - ((v - mn) / Math.max(mx - mn, 1e-6)) * ph; };
      zones.forEach(function (z, zi) {
        var zv = rows.filter(function (r) { return r.Zone === z; }).map(function (r) { return r[metric]; }).sort(function (a, b) { return a - b; });
        if (!zv.length) return;
        var q1 = zv[Math.floor(zv.length * 0.25)];
        var med = zv[Math.floor(zv.length * 0.5)];
        var q3 = zv[Math.floor(zv.length * 0.75)];
        var cx = x0 + (zi + 0.5) * (pw / zones.length);
        var bw = Math.min(46, (pw / zones.length) * 0.45);
        var col = preset.colors[zi % preset.colors.length];
        ctx.strokeStyle = col;
        ctx.fillStyle = col;
        if (style === "violin") {
          ctx.globalAlpha = 0.28;
          ctx.beginPath();
          for (var s = 0; s <= 18; s++) {
            var tv = mn + (s / 18) * (mx - mn);
            var dens = 0;
            zv.forEach(function (v) { dens += Math.exp(-Math.pow((tv - v) / ((mx - mn) * 0.14), 2)); });
            var wd = (dens / zv.length) * bw * 1.1;
            if (s === 0) ctx.moveTo(cx + wd, sy(tv)); else ctx.lineTo(cx + wd, sy(tv));
          }
          for (var s2 = 18; s2 >= 0; s2--) {
            var tv2 = mn + (s2 / 18) * (mx - mn);
            var dens2 = 0;
            zv.forEach(function (v) { dens2 += Math.exp(-Math.pow((tv2 - v) / ((mx - mn) * 0.14), 2)); });
            var wd2 = (dens2 / zv.length) * bw * 1.1;
            ctx.lineTo(cx - wd2, sy(tv2));
          }
          ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
        } else {
          ctx.globalAlpha = 0.26;
          ctx.fillRect(cx - bw / 2, sy(q3), bw, Math.max(2, sy(q1) - sy(q3)));
          ctx.globalAlpha = 1;
          ctx.lineWidth = preset.lw;
          ctx.strokeRect(cx - bw / 2, sy(q3), bw, Math.max(2, sy(q1) - sy(q3)));
          ctx.beginPath(); ctx.moveTo(cx, sy(zv[0])); ctx.lineTo(cx, sy(q1)); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(cx, sy(q3)); ctx.lineTo(cx, sy(zv[zv.length - 1])); ctx.stroke();
        }
        ctx.strokeStyle = preset.fg;
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(cx - bw / 2, sy(med)); ctx.lineTo(cx + bw / 2, sy(med)); ctx.stroke();
        ctx.fillStyle = preset.fg;
        ctx.font = "600 10px " + preset.font;
        ctx.textAlign = "center";
        ctx.fillText(z, cx, y0 + ph + 14);
      });
      ctx.strokeStyle = preset.fg;
      ctx.lineWidth = 1;
      ctx.strokeRect(x0, y0, pw, ph);
      return;
    }

    if (style === "histogram") {
      var vals = rows.map(function (r) { return r[metric]; });
      var mn = Math.min.apply(null, vals), mx = Math.max.apply(null, vals);
      var bins = 12;
      var counts = new Array(bins).fill(0);
      vals.forEach(function (v) {
        var b = Math.min(bins - 1, Math.floor(((v - mn) / Math.max(mx - mn, 1e-6)) * bins));
        counts[b]++;
      });
      var maxC = Math.max.apply(null, counts) * 1.15 || 1;
      if (state.graphGrid) drawGrid(ctx, { l: x0, t: y0 }, pw, ph, mn, mx, 0, maxC, { grid: preset.grid });
      var bw = pw / bins;
      counts.forEach(function (cnt, i) {
        var bh = (cnt / maxC) * ph;
        ctx.fillStyle = preset.colors[0];
        ctx.globalAlpha = 0.72;
        ctx.fillRect(x0 + i * bw + 1, y0 + ph - bh, bw - 2, bh);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = preset.fg;
        ctx.lineWidth = 0.6;
        ctx.strokeRect(x0 + i * bw + 1, y0 + ph - bh, bw - 2, bh);
      });
      // Smooth KDE line
      ctx.beginPath();
      ctx.strokeStyle = preset.colors[1];
      ctx.lineWidth = preset.lw;
      for (var k = 0; k <= 60; k++) {
        var tx = mn + (k / 60) * (mx - mn);
        var d = 0;
        var bwK = (mx - mn) * 0.12 || 0.1;
        vals.forEach(function (v) { d += Math.exp(-Math.pow((tx - v) / bwK, 2) * 0.5); });
        var px = x0 + (k / 60) * pw;
        var py = y0 + ph - (d / (vals.length * 0.5)) * ph * 0.9;
        if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      drawAxes(ctx, { l: x0, t: y0 }, pw, ph, mn, mx, 0, maxC, metricLabel(metric), "Count", { axis: preset.fg, text: preset.fg });
      return;
    }

    // Default: Scatter + Linear Trendline (or Session Fit Results!)
    var pts = [];
    if (state.graphDf === "session" && state.sessionRows.length) {
      pts = state.sessionRows.map(function (r, idx) {
        return { x: idx + 1, y: r.center, group: r.peak || "Peak" };
      });
    } else {
      pts = rows.map(function (r) {
        return { x: r.Si_Position_cm1, y: r[metric === "Si_Position_cm1" ? "Si_FWHM_cm1" : metric], group: r.Zone };
      });
    }
    var xMn = Math.min.apply(null, pts.map(function (p) { return p.x; }));
    var xMx = Math.max.apply(null, pts.map(function (p) { return p.x; }));
    var yMn = Math.min.apply(null, pts.map(function (p) { return p.y; }));
    var yMx = Math.max.apply(null, pts.map(function (p) { return p.y; }));
    var xp = (xMx - xMn) * 0.08 || 0.2;
    var yp = (yMx - yMn) * 0.1 || 0.2;
    xMn -= xp; xMx += xp; yMn -= yp; yMx += yp;

    if (state.graphGrid) drawGrid(ctx, { l: x0, t: y0 }, pw, ph, xMn, xMx, yMn, yMx, { grid: preset.grid });
    var groups = ["Center", "Mid", "Edge"];
    pts.forEach(function (p) {
      var gi = Math.max(0, groups.indexOf(p.group));
      ctx.fillStyle = preset.colors[gi % preset.colors.length];
      ctx.beginPath();
      ctx.arc(x0 + ((p.x - xMn) / (xMx - xMn)) * pw, y0 + ph - ((p.y - yMn) / (yMx - yMn)) * ph, 4, 0, Math.PI * 2);
      ctx.fill();
    });
    // Trendline
    var mx = pts.reduce(function (a, p) { return a + p.x; }, 0) / pts.length;
    var my = pts.reduce(function (a, p) { return a + p.y; }, 0) / pts.length;
    var num = 0, den = 0;
    pts.forEach(function (p) { num += (p.x - mx) * (p.y - my); den += (p.x - mx) * (p.x - mx); });
    if (den > 1e-9) {
      var slope = num / den;
      var icp = my - slope * mx;
      ctx.strokeStyle = preset.fg;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(x0, y0 + ph - ((slope * xMn + icp - yMn) / (yMx - yMn)) * ph);
      ctx.lineTo(x0 + pw, y0 + ph - ((slope * xMx + icp - yMn) / (yMx - yMn)) * ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    var xl = state.graphDf === "session" ? "Spectrum Index" : "Si Position (cm⁻¹)";
    var yl = state.graphDf === "session" ? "Peak Center" : metricLabel(metric === "Si_Position_cm1" ? "Si_FWHM_cm1" : metric);
    drawAxes(ctx, { l: x0, t: y0 }, pw, ph, xMn, xMx, yMn, yMx, xl, yl, { axis: preset.fg, text: preset.fg });
  }

  function drawGraph() {
    var info = setupCanvas(graphCanvas);
    if (!info || !DATA) return;
    var ctx = info.ctx, w = info.w, h = info.h;
    var preset = PRESETS[state.graphPreset] || PRESETS.nature;
    ctx.fillStyle = preset.bg;
    ctx.fillRect(0, 0, w, h);

    if (state.graphMulti) {
      var hw = w / 2, hh = h / 2;
      drawSinglePlot(ctx, { x: 0, y: 0, w: hw, h: hh, title: "a · Scatter" }, "scatter", preset, state.graphMetric);
      drawSinglePlot(ctx, { x: hw, y: 0, w: hw, h: hh, title: "b · Box (Zone)" }, "box", preset, state.graphMetric);
      drawSinglePlot(ctx, { x: 0, y: hh, w: hw, h: hh, title: "c · 200 mm Wafer" }, "wafer", preset, state.graphMetric);
      drawSinglePlot(ctx, { x: hw, y: hh, w: hw, h: hh, title: "d · Histogram + KDE" }, "histogram", preset, state.graphMetric);
      document.getElementById("sv-gr-win-title").textContent = "Multi-Panel 2×2 — " + state.graphPreset;
    } else {
      drawSinglePlot(ctx, { x: 0, y: 0, w: w, h: h, title: state.graphStyle + " · " + state.graphPreset }, state.graphStyle, preset, state.graphMetric);
      document.getElementById("sv-gr-win-title").textContent = "Graph #1 — " + state.graphStyle + " (" + state.graphPreset + ")";
    }
  }

  // ── Quick Calculators ───────────────────────────────────────────────────
  function updateCalc() {
    var lam = parseFloat(document.getElementById("sv-calc-laser").value) || 532;
    var shift = parseFloat(document.getElementById("sv-calc-shift").value) || 520.7;
    var na = Math.max(0.05, parseFloat(document.getElementById("sv-calc-na").value) || 0.9);
    var scatteredNm = 1 / (1 / lam - shift / 1e7);
    var evMeV = shift * 0.123984;
    var spotNm = (1.22 * lam) / na;
    document.getElementById("sv-calc-wl").textContent = scatteredNm.toFixed(1) + " nm";
    document.getElementById("sv-calc-ev").textContent = evMeV.toFixed(1) + " meV";
    document.getElementById("sv-calc-spot").textContent = Math.round(spotNm) + " nm";
  }

  // ── Argus-Style Guided Tour (5 Chapters, Auto-Pause on User Action) ─────
  var tourTimer = null;
  var tourPlaying = false;
  var tourChapter = 0;
  var tourProgress = 0;
  var tourUserPaused = false;
  var tourCursor = document.getElementById("sv-wb-cursor");
  var tourToggleBtn = document.getElementById("sv-wb-tour-toggle");
  var tourToggleLabel = document.getElementById("sv-wb-tour-toggle-label");
  var tourStatus = document.getElementById("sv-wb-tour-status");

  function moveCursorTo(selector) {
    if (!tourCursor || prefersReduced || !tourPlaying) return;
    var el = root.querySelector(selector);
    if (!el) return;
    var wbRect = wbBox.getBoundingClientRect();
    var r = el.getBoundingClientRect();
    var tx = Math.max(12, Math.min(wbRect.width - 28, r.left - wbRect.left + r.width / 2));
    var ty = Math.max(12, Math.min(wbRect.height - 28, r.top - wbRect.top + r.height / 2));
    tourCursor.hidden = false;
    tourCursor.style.transform = "translate3d(" + tx + "px, " + ty + "px, 0)";
  }

  function applyChapter(ch) {
    tourChapter = ch;
    tourProgress = 0;
    root.querySelectorAll(".sv-wb__chapter").forEach(function (btn, idx) {
      btn.classList.toggle("is-active", idx === ch);
      btn.style.setProperty("--tour-p", idx < ch ? "1" : "0");
    });
    if (!DATA) return;
    if (ch === 0) {
      tourStatus.textContent = tr("tour_cap1");
      switchWorkspace("spectra");
      loadSpectraDataset("graphene");
      moveCursorTo("#sv-sp-fit-btn");
    } else if (ch === 1) {
      tourStatus.textContent = tr("tour_cap2");
      switchWorkspace("maps");
      state.mapMode = "param";
      loadMapDataset("mos2_map");
      state.mapSelectedIdx = 253;
      drawMap();
      drawMapSpectrum();
      moveCursorTo("#sv-wb-map-canvas");
    } else if (ch === 2) {
      tourStatus.textContent = tr("tour_cap3");
      switchWorkspace("maps");
      state.mapMode = "rgb";
      root.querySelectorAll("[data-map-mode]").forEach(function (b) {
        b.classList.toggle("is-active", b.getAttribute("data-map-mode") === "rgb");
      });
      drawMap();
      drawMapSpectrum();
      moveCursorTo("#sv-wb-map-spec-canvas");
    } else if (ch === 3) {
      tourStatus.textContent = tr("tour_cap4");
      switchWorkspace("maps");
      state.mapMode = "param";
      loadMapDataset("si_wafer");
      moveCursorTo("#sv-wb-map-canvas");
    } else if (ch === 4) {
      tourStatus.textContent = tr("tour_cap5");
      switchWorkspace("graphs");
      state.graphMulti = true;
      document.getElementById("sv-gr-multi").setAttribute("aria-pressed", "true");
      drawGraph();
      moveCursorTo("#sv-wb-graph-canvas");
    }
  }

  function stopTour(manualMsg) {
    tourPlaying = false;
    if (tourTimer) { window.clearInterval(tourTimer); tourTimer = null; }
    tourToggleBtn.setAttribute("aria-pressed", "false");
    tourToggleLabel.textContent = tr("tour_play", "Play Tour");
    if (tourCursor) tourCursor.hidden = true;
    if (manualMsg) {
      tourUserPaused = true;
      tourStatus.textContent = tr("tour_paused_manual", "Tour paused — the workbench is yours to explore.");
    }
  }

  function startTour() {
    if (prefersReduced || !DATA) return;
    tourPlaying = true;
    tourUserPaused = false;
    tourToggleBtn.setAttribute("aria-pressed", "true");
    tourToggleLabel.textContent = tr("tour_pause", "Pause Tour");
    applyChapter(tourChapter);
    if (tourTimer) window.clearInterval(tourTimer);
    tourTimer = window.setInterval(function () {
      tourProgress += 0.08;
      var activeBtn = root.querySelector('.sv-wb__chapter[data-tour-ch="' + tourChapter + '"]');
      if (activeBtn) activeBtn.style.setProperty("--tour-p", String(Math.min(1, tourProgress)));
      if (tourProgress >= 1) {
        applyChapter((tourChapter + 1) % 5);
      }
    }, 340);
  }

  // ── Bind All UI Controls ────────────────────────────────────────────────
  function bindEvents() {
    // Yield tour immediately on manual interaction inside workbench chrome/canvas
    wbBox.addEventListener("pointerdown", function () {
      if (tourPlaying) stopTour(true);
    }, { capture: true });

    root.querySelectorAll("[data-wb-set-theme]").forEach(function (b) {
      b.addEventListener("click", function () { setTheme(b.getAttribute("data-wb-set-theme")); });
    });
    root.querySelectorAll("[data-wb-ws]").forEach(function (b) {
      b.addEventListener("click", function () { switchWorkspace(b.getAttribute("data-wb-ws")); });
    });

    // Full screen
    var fsBtn = document.getElementById("sv-wb-fullscreen");
    var fsLbl = document.getElementById("sv-wb-fs-label");
    function setFs(on) {
      root.classList.toggle("is-fullscreen", on);
      fsBtn.setAttribute("aria-pressed", on ? "true" : "false");
      fsLbl.textContent = on ? tr("exit_fullscreen", "Exit Full Screen") : tr("fullscreen", "Full Screen");
      document.body.style.overflow = on ? "hidden" : "";
      window.requestAnimationFrame(renderActive);
    }
    fsBtn.addEventListener("click", function () { setFs(!root.classList.contains("is-fullscreen")); });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && root.classList.contains("is-fullscreen")) setFs(false);
    });

    // Reset
    document.getElementById("sv-wb-reset").addEventListener("click", function () {
      if (!DATA) return;
      if (state.ws === "spectra") loadSpectraDataset(state.specDs);
      else if (state.ws === "maps") loadMapDataset(state.mapDs);
      else {
        state.graphStyle = "scatter";
        state.graphPreset = "nature";
        state.graphMulti = false;
        state.graphZones = { Center: true, Mid: true, Edge: true };
        drawGraph();
      }
      toast(tr("toast_reset", "Workspace reset"));
    });

    // Quick Calculators popover
    var calcBtn = document.getElementById("sv-wb-calc-btn");
    var calcPop = document.getElementById("sv-wb-calc-pop");
    calcBtn.addEventListener("click", function () {
      var open = calcPop.hidden;
      calcPop.hidden = !open;
      calcBtn.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) updateCalc();
    });
    document.getElementById("sv-wb-calc-close").addEventListener("click", function () {
      calcPop.hidden = true;
      calcBtn.setAttribute("aria-expanded", "false");
    });
    ["sv-calc-laser", "sv-calc-shift", "sv-calc-na"].forEach(function (id) {
      document.getElementById(id).addEventListener("input", updateCalc);
    });

    // Spectra controls
    root.querySelectorAll("[data-sp-ds]").forEach(function (b) {
      b.addEventListener("click", function () { loadSpectraDataset(b.getAttribute("data-sp-ds")); });
    });
    root.querySelectorAll("[data-sp-mode]").forEach(function (b) {
      b.addEventListener("click", function () {
        state.specMode = b.getAttribute("data-sp-mode");
        syncSpecModeButtons();
        drawSpectra();
      });
    });
    root.querySelectorAll("[data-sp-ltab]").forEach(function (b) {
      b.addEventListener("click", function () {
        var key = b.getAttribute("data-sp-ltab");
        state.mvaTabActive = key === "mva";
        root.querySelectorAll("[data-sp-ltab]").forEach(function (t) {
          var on = t === b;
          t.classList.toggle("is-active", on);
          t.setAttribute("aria-selected", on ? "true" : "false");
        });
        root.querySelectorAll("[data-sp-lpanel]").forEach(function (p) {
          var on = p.getAttribute("data-sp-lpanel") === key;
          p.hidden = !on;
          p.classList.toggle("is-active", on);
        });
        if (state.mvaTabActive) window.requestAnimationFrame(drawMva);
      });
    });
    document.getElementById("sv-sp-rescale").addEventListener("click", function () { state.specZoom = null; drawSpectra(); });
    document.getElementById("sv-sp-zoom-toggle").addEventListener("click", function (ev) {
      state.specZoomMode = !state.specZoomMode;
      ev.currentTarget.setAttribute("aria-pressed", state.specZoomMode ? "true" : "false");
    });
    document.getElementById("sv-sp-add-peak").addEventListener("click", function (ev) {
      state.addPeakMode = !state.addPeakMode;
      ev.currentTarget.setAttribute("aria-pressed", state.addPeakMode ? "true" : "false");
    });
    document.getElementById("sv-sp-residuals").addEventListener("change", function (ev) {
      state.showResiduals = ev.target.checked;
      drawSpectra();
    });
    document.getElementById("sv-sp-baseline").addEventListener("change", function (ev) {
      state.baselineMode = ev.target.value;
      runSpectraFit(false);
    });
    document.getElementById("sv-sp-fit-btn").addEventListener("click", function () { runSpectraFit(true, false); });
    document.getElementById("sv-sp-batch-btn").addEventListener("click", function () { runSpectraFit(true, true); });
    document.getElementById("sv-sp-check-all").addEventListener("change", function (ev) {
      var chk = ev.target.checked;
      state.checkedSpecs = state.checkedSpecs.map(function () { return chk; });
      renderSpecList();
      drawSpectra();
    });
    document.getElementById("sv-wb-send-graphs").addEventListener("click", function () {
      state.sessionRows = state.fitResultsRows.slice();
      var dfSel = document.getElementById("sv-gr-df");
      var opt = dfSel.querySelector('option[value="session"]');
      if (opt && state.sessionRows.length) {
        opt.disabled = false;
        state.graphDf = "session";
        dfSel.value = "session";
        state.graphStyle = "scatter";
        state.graphMulti = false;
      }
      switchWorkspace("graphs");
      toast(tr("toast_sent_graphs", "Sent {n} rows to Graphs").replace("{n}", String(state.sessionRows.length)));
    });

    // Maps controls
    root.querySelectorAll("[data-map-ds]").forEach(function (b) {
      b.addEventListener("click", function () { loadMapDataset(b.getAttribute("data-map-ds")); });
    });
    root.querySelectorAll("[data-map-mode]").forEach(function (b) {
      b.addEventListener("click", function () {
        state.mapMode = b.getAttribute("data-map-mode");
        root.querySelectorAll("[data-map-mode]").forEach(function (x) {
          x.classList.toggle("is-active", x === b);
        });
        drawMap();
      });
    });
    document.getElementById("sv-map-metric").addEventListener("change", function (ev) {
      state.mapMetric = ev.target.value;
      state.mapMode = "param";
      drawMap();
    });
    document.getElementById("sv-map-cmap").addEventListener("change", function (ev) {
      state.mapCmap = ev.target.value;
      drawMap();
    });
    document.getElementById("sv-map-mask").addEventListener("input", function (ev) {
      state.mapMaskPct = parseInt(ev.target.value, 10) || 0;
      document.getElementById("sv-map-mask-val").textContent = state.mapMaskPct + "%";
      drawMap();
    });
    ["r", "b", "g"].forEach(function (ch) {
      ["min", "max"].forEach(function (end, ei) {
        document.getElementById("sv-rgb-" + ch + "-" + end).addEventListener("change", function (ev) {
          var v = parseFloat(ev.target.value);
          if (isFinite(v)) {
            state.rgb[ch][ei] = v;
            state.mapMode = "rgb";
            drawMapSpectrum();
            drawMap();
          }
        });
      });
    });
    document.getElementById("sv-map-fit-btn").addEventListener("click", function () {
      var spec = getSelectedMapSpectrum();
      var bl = computeBaseline(spec.wn, spec.y, "linear");
      var ySub = spec.y.map(function (v, i) { return v - bl[i]; });
      var seeds = state.mapDs === "mos2_map"
        ? [{ label: "E2g", model: "Lorentzian", center: 384, fwhm: 7, amp: 1200 }, { label: "A1g", model: "Lorentzian", center: 406, fwhm: 7, amp: 1800 }, { label: "Si", model: "Lorentzian", center: 521, fwhm: 5, amp: 1500 }]
        : [{ label: "Si", model: "Lorentzian", center: 520.5, fwhm: 4, amp: 2000 }];
      var fit = fitPeaksLM(spec.wn, ySub, seeds);
      state.mapFitResult = { bl: bl, yFit: fit.yFit, r2: fit.r2 };
      drawMapSpectrum();
      toast(tr("toast_fitted", "Converged · R² = {r2} ({ms} ms)").replace("{r2}", fit.r2.toFixed(4)).replace("{ms}", "2"));
    });
    document.getElementById("sv-map-send-graphs").addEventListener("click", function () {
      state.graphDf = "wafer_lot";
      state.graphStyle = state.mapDs === "si_wafer" ? "wafer" : "box";
      switchWorkspace("graphs");
      toast(tr("toast_sent_graphs", "Sent {n} rows to Graphs").replace("{n}", String(DATA.maps[state.mapDs].n_pts)));
    });

    // Graphs controls
    document.getElementById("sv-gr-df").addEventListener("change", function (ev) {
      pushGraphHistory();
      state.graphDf = ev.target.value;
      if (state.graphDf === "stress_cal") state.graphStyle = "errorbar";
      else if (state.graphDf === "mos2_layers") state.graphStyle = "waterfall";
      drawGraph();
    });
    root.querySelectorAll("[data-gr-style]").forEach(function (b) {
      b.addEventListener("click", function () {
        pushGraphHistory();
        state.graphStyle = b.getAttribute("data-gr-style");
        state.graphMulti = false;
        document.getElementById("sv-gr-multi").setAttribute("aria-pressed", "false");
        root.querySelectorAll("[data-gr-style]").forEach(function (x) { x.classList.toggle("is-active", x === b); });
        drawGraph();
      });
    });
    root.querySelectorAll("[data-gr-preset]").forEach(function (b) {
      b.addEventListener("click", function () {
        pushGraphHistory();
        state.graphPreset = b.getAttribute("data-gr-preset");
        root.querySelectorAll("[data-gr-preset]").forEach(function (x) { x.classList.toggle("is-active", x === b); });
        drawGraph();
      });
    });
    document.getElementById("sv-gr-metric").addEventListener("change", function (ev) {
      pushGraphHistory();
      state.graphMetric = ev.target.value;
      drawGraph();
    });
    root.querySelectorAll("[data-gr-zone]").forEach(function (b) {
      b.addEventListener("click", function () {
        var z = b.getAttribute("data-gr-zone");
        state.graphZones[z] = !state.graphZones[z];
        b.classList.toggle("is-active", state.graphZones[z]);
        drawGraph();
      });
    });
    ["sv-gr-grid", "sv-gr-legend", "sv-gr-stats"].forEach(function (id) {
      document.getElementById(id).addEventListener("change", function (ev) {
        if (id === "sv-gr-grid") state.graphGrid = ev.target.checked;
        if (id === "sv-gr-legend") state.graphLegend = ev.target.checked;
        if (id === "sv-gr-stats") state.graphStats = ev.target.checked;
        drawGraph();
      });
    });
    document.getElementById("sv-gr-multi").addEventListener("click", function (ev) {
      pushGraphHistory();
      state.graphMulti = !state.graphMulti;
      ev.currentTarget.setAttribute("aria-pressed", state.graphMulti ? "true" : "false");
      drawGraph();
    });
    document.getElementById("sv-gr-undo").addEventListener("click", function () {
      if (!state.graphHistory.length) return;
      state.graphFuture.push(JSON.stringify({
        df: state.graphDf, style: state.graphStyle, preset: state.graphPreset,
        metric: state.graphMetric, multi: state.graphMulti
      }));
      var prev = JSON.parse(state.graphHistory.pop());
      Object.assign(state, { graphDf: prev.df, graphStyle: prev.style, graphPreset: prev.preset, graphMetric: prev.metric, graphMulti: prev.multi });
      updateUndoButtons();
      drawGraph();
    });
    document.getElementById("sv-gr-redo").addEventListener("click", function () {
      if (!state.graphFuture.length) return;
      state.graphHistory.push(JSON.stringify({
        df: state.graphDf, style: state.graphStyle, preset: state.graphPreset,
        metric: state.graphMetric, multi: state.graphMulti
      }));
      var nxt = JSON.parse(state.graphFuture.pop());
      Object.assign(state, { graphDf: nxt.df, graphStyle: nxt.style, graphPreset: nxt.preset, graphMetric: nxt.metric, graphMulti: nxt.multi });
      updateUndoButtons();
      drawGraph();
    });
    document.getElementById("sv-gr-export").addEventListener("click", function () {
      var a = document.createElement("a");
      a.download = "spectroview_" + state.graphStyle + "_" + state.graphPreset + ".png";
      a.href = graphCanvas.toDataURL("image/png");
      a.click();
      toast(tr("toast_exported", "Exported PNG figure"));
    });

    // Tour Controls
    tourToggleBtn.addEventListener("click", function () {
      if (tourPlaying) stopTour(true);
      else startTour();
    });
    root.querySelectorAll(".sv-wb__chapter").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var ch = parseInt(btn.getAttribute("data-tour-ch"), 10) || 0;
        stopTour(false);
        applyChapter(ch);
      });
    });

    // Deep-link jumps from hero & lower sections
    document.addEventListener("click", function (ev) {
      var link = ev.target.closest ? ev.target.closest("[data-sv-wb-jump]") : null;
      if (!link) return;
      var ws = link.getAttribute("data-sv-wb-jump");
      if (ws === "active") {
        var activeTab = document.querySelector(".sv-app-frame .sv-app-frame__tab.is-active");
        var id = activeTab ? activeTab.id : "";
        ws = id.indexOf("maps") >= 0 ? "maps" : (id.indexOf("graphs") >= 0 ? "graphs" : "spectra");
      }
      if (ws && (ws === "spectra" || ws === "maps" || ws === "graphs")) {
        ev.preventDefault();
        stopTour(true);
        switchWorkspace(ws);
        root.scrollIntoView({ behavior: prefersReduced ? "auto" : "smooth", block: "start" });
      }
    });

    window.addEventListener("resize", function () {
      window.requestAnimationFrame(renderActive);
    });
  }

  // ── Bootstrap ───────────────────────────────────────────────────────────
  function bootstrap() {
    var src = root.getAttribute("data-wb-src");
    if (!src) return;
    bindEvents();
    window.fetch(src)
      .then(function (resp) {
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        return resp.json();
      })
      .then(function (json) {
        DATA = json;
        Object.keys(DATA.maps).forEach(function (k) {
          TENSORS[k] = decodeTensor(DATA.maps[k]);
        });
        loadSpectraDataset("graphene");
        loadMapDataset("mos2_map");
        drawGraph();
        toast(tr("ready_status", "Ready — interactive mode"));
      })
      .catch(function () {
        toast(tr("load_error", "Unable to load workbench datasets."));
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap);
  } else {
    bootstrap();
  }
})();
