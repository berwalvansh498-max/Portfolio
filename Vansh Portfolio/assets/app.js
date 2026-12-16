(function () {
  "use strict";

  const BASELINE_DATA = window.SALES_MODEL_DATA;
  if (!BASELINE_DATA) {
    console.error("SALES_MODEL_DATA not loaded. Ensure assets/model_data.js is present.");
    return;
  }

  const EMAIL = "berwalvansh498@gmail.com";
  const FEATURE_COLS = [
    "month_index",
    "tv_ad_spend_k",
    "digital_ad_spend_k",
    "discount_pct",
    "seasonality_index",
  ];

  const FEATURE_LABELS = {
    month_index: "Month Trend",
    tv_ad_spend_k: "TV Ad Spend ($k)",
    digital_ad_spend_k: "Digital Spend ($k)",
    discount_pct: "Discount (%)",
    seasonality_index: "Seasonality Index",
  };

  const CODE_SNIPPETS = {
    train: `class LinearRegressionOLS:
    """Ordinary Least Squares Multiple Linear Regression implemented with NumPy."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearRegressionOLS":
        self.feature_names_ = list(X.columns)
        X_mat = X.to_numpy(dtype=float)
        y_vec = y.to_numpy(dtype=float)

        ones = np.ones((X_mat.shape[0], 1), dtype=float)
        X_design = np.hstack([ones, X_mat])

        theta, *_ = np.linalg.lstsq(X_design, y_vec, rcond=None)
        self.intercept_ = float(theta[0])
        self.coefficients_ = theta[1:]

        residuals = y_vec - self.predict(X)
        dof = max(1, len(y_vec) - X_design.shape[1])
        self.residual_std_ = float(np.sqrt(np.sum(residuals ** 2) / dof))
        return self`,
    cli: `# Train the model, run chronological 80/20 evaluation, and export artifacts
python3 ml_sales_prediction/train_model.py

# Run unit tests
python3 -m unittest discover -s ml_sales_prediction -v

# Predict future monthly sales from the command line
python3 ml_sales_prediction/predict.py \\
  --month-index 61 --tv 32.0 --digital 31.0 --discount 10.0 --seasonality 1.05`,
    server: `# Start the full interactive portfolio + Python OLS API server
python3 server.py 8000

# Endpoints:
# GET  /api/model    -> Returns trained OLS artifacts JSON
# POST /api/predict  -> Runs Python predict_sales()
# POST /api/retrain  -> Retrains OLS pipeline
# POST /api/contact  -> Saves inquiry locally`,
  };

  let stateData = structuredClone(BASELINE_DATA);
  let currentRange = "all";
  let currentDiag = "scatter";
  let activeCodeTab = "train";
  let pinnedScenario = null;

  function showToast(message) {
    const region = document.getElementById("toast-region");
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;
    region.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 2600);
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function svgEl(tag, attrs = {}, text = "") {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text) el.textContent = text;
    return el;
  }

  // ---------- In-Browser OLS Matrix Solver ----------
  function solveLinearSystem(A, b) {
    const n = A.length;
    const M = A.map((row, i) => [...row, b[i]]);

    for (let col = 0; col < n; col++) {
      let pivotRow = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[pivotRow][col])) {
          pivotRow = r;
        }
      }
      [M[col], M[pivotRow]] = [M[pivotRow], M[col]];

      const pivot = M[col][col];
      if (Math.abs(pivot) < 1e-10) {
        throw new Error("Collinear or insufficient features to solve OLS.");
      }

      for (let j = col; j <= n; j++) {
        M[col][j] /= pivot;
      }
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const factor = M[r][col];
        for (let j = col; j <= n; j++) {
          M[r][j] -= factor * M[col][j];
        }
      }
    }
    return M.map((row) => row[n]);
  }

  function fitOLS(rows) {
    const p = FEATURE_COLS.length + 1;
    const X = rows.map((r) => [1, ...FEATURE_COLS.map((f) => Number(r[f]))]);
    const y = rows.map((r) => Number(r.actual_sales_k));

    // Normal equations: (X^T X + tiny ridge for stability) theta = X^T y
    const XtX = Array.from({ length: p }, () => Array(p).fill(0));
    const Xty = Array(p).fill(0);

    for (let i = 0; i < X.length; i++) {
      for (let j = 0; j < p; j++) {
        Xty[j] += X[i][j] * y[i];
        for (let k = 0; k < p; k++) {
          XtX[j][k] += X[i][j] * X[i][k];
        }
      }
    }
    for (let j = 1; j < p; j++) {
      XtX[j][j] += 1e-9;
    }

    const theta = solveLinearSystem(XtX, Xty);
    const intercept = theta[0];
    const coefficients = {};
    FEATURE_COLS.forEach((f, idx) => {
      coefficients[f] = theta[idx + 1];
    });

    const preds = X.map((row) => row.reduce((sum, val, idx) => sum + val * theta[idx], 0));
    const ssRes = preds.reduce((acc, pred, idx) => acc + (y[idx] - pred) ** 2, 0);
    const dof = Math.max(1, rows.length - p);
    const residualStd = Math.sqrt(ssRes / dof);

    return { intercept, coefficients, residualStd, preds };
  }

  function predictRow(modelObj, row) {
    let val = modelObj.intercept;
    for (const f of FEATURE_COLS) {
      val += modelObj.coefficients[f] * Number(row[f]);
    }
    return val;
  }

  function computeMetrics(yTrue, yPred) {
    const n = yTrue.length;
    const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
    let ssRes = 0;
    let ssTot = 0;
    let absSum = 0;
    let apeSum = 0;

    for (let i = 0; i < n; i++) {
      const err = yTrue[i] - yPred[i];
      ssRes += err * err;
      ssTot += (yTrue[i] - meanY) ** 2;
      absSum += Math.abs(err);
      apeSum += Math.abs(err / (yTrue[i] === 0 ? 1 : yTrue[i])) * 100;
    }

    return {
      r2: Number((ssTot > 0 ? 1 - ssRes / ssTot : 0).toFixed(4)),
      rmse: Number(Math.sqrt(ssRes / n).toFixed(3)),
      mae: Number((absSum / n).toFixed(3)),
      mape_pct: Number((apeSum / n).toFixed(2)),
    };
  }

  function nextMonthString(dateStr, step) {
    const [y, m] = dateStr.split("-").map(Number);
    const total = y * 12 + (m - 1) + step;
    const ny = Math.floor(total / 12);
    const nm = (total % 12) + 1;
    return `${ny}-${String(nm).padStart(2, "0")}`;
  }

  function retrainDatasetInBrowser(rawRows, sourceLabel) {
    if (rawRows.length < 8) {
      throw new Error("Need at least 8 rows to split and train OLS regression.");
    }

    const splitIdx = Math.max(6, Math.floor(rawRows.length * 0.8));
    const trainRows = rawRows.slice(0, splitIdx);
    const testRows = rawRows.slice(splitIdx);

    const evalModel = fitOLS(trainRows);
    const trainPreds = trainRows.map((r) => predictRow(evalModel, r));
    const testPreds = testRows.map((r) => predictRow(evalModel, r));

    const trainMetrics = computeMetrics(
      trainRows.map((r) => r.actual_sales_k),
      trainPreds
    );
    const testMetrics = computeMetrics(
      testRows.map((r) => r.actual_sales_k),
      testPreds
    );

    const fullModel = fitOLS(rawRows);
    const historical = rawRows.map((r, idx) => ({
      ...r,
      predicted_sales_k: Number(fullModel.preds[idx].toFixed(2)),
      split: idx < splitIdx ? "train" : "test",
    }));

    const tail = historical.slice(-Math.min(6, historical.length));
    const avgTv = tail.reduce((a, r) => a + r.tv_ad_spend_k, 0) / tail.length;
    const avgDig = tail.reduce((a, r) => a + r.digital_ad_spend_k, 0) / tail.length;
    const avgDisc = tail.reduce((a, r) => a + r.discount_pct, 0) / tail.length;
    const last = historical[historical.length - 1];

    const future_forecast = [];
    for (let step = 1; step <= 6; step++) {
      const mIdx = last.month_index + step;
      const seasonality = Number((1 + 0.22 * Math.sin((2 * Math.PI * (mIdx - 8)) / 12)).toFixed(3));
      const tv = Number((avgTv + 0.45 * step + 3.0 * (seasonality - 1)).toFixed(2));
      const dig = Number((avgDig + 0.75 * step + 2.5 * (seasonality - 1)).toFixed(2));
      const disc = Number(Math.min(22, Math.max(5, avgDisc + 2.0 * (seasonality - 1))).toFixed(2));
      const pred = predictRow(fullModel, {
        month_index: mIdx,
        tv_ad_spend_k: tv,
        digital_ad_spend_k: dig,
        discount_pct: disc,
        seasonality_index: seasonality,
      });
      const margin = 1.96 * fullModel.residualStd;
      future_forecast.push({
        date: nextMonthString(last.date, step),
        month_index: mIdx,
        tv_ad_spend_k: tv,
        digital_ad_spend_k: dig,
        discount_pct: disc,
        seasonality_index: seasonality,
        predicted_sales_k: Number(pred.toFixed(2)),
        ci_lower_k: Number((pred - margin).toFixed(2)),
        ci_upper_k: Number((pred + margin).toFixed(2)),
      });
    }

    const coefRounded = {};
    for (const f of FEATURE_COLS) {
      coefRounded[f] = Number(fullModel.coefficients[f].toFixed(4));
    }

    stateData = {
      ...stateData,
      dataset: {
        ...stateData.dataset,
        total_records: historical.length,
        train_records: trainRows.length,
        test_records: testRows.length,
      },
      model: {
        algorithm: "Ordinary Least Squares (In-Browser Refit)",
        intercept: Number(fullModel.intercept.toFixed(4)),
        coefficients: coefRounded,
        residual_std: Number(fullModel.residualStd.toFixed(4)),
      },
      metrics: {
        train: trainMetrics,
        test: testMetrics,
      },
      historical,
      future_forecast,
    };

    document.getElementById("model-source-badge").textContent = sourceLabel;
    renderAll();
  }

  // ---------- Render UI ----------
  function hydrateSummary() {
    const { metrics, model, future_forecast, dataset } = stateData;
    document.getElementById("kpi-train-r2").textContent = metrics.train.r2.toFixed(4);
    document.getElementById("kpi-test-r2").textContent = metrics.test.r2.toFixed(4);
    document.getElementById("kpi-test-mae").textContent = `$${metrics.test.mae.toFixed(2)}k`;
    document.getElementById("kpi-test-mape").textContent = `${metrics.test.mape_pct}% MAPE`;
    document.getElementById("kpi-horizon").textContent = `${future_forecast.length} Months`;
    document.getElementById("kpi-train-count").textContent = `${dataset.train_records} training months`;
    document.getElementById("kpi-test-count").textContent = `${dataset.test_records} out-of-time months`;

    const c = model.coefficients;
    document.getElementById("hero-equation").textContent =
      `ŷ = ${model.intercept.toFixed(2)} + ${c.month_index.toFixed(2)}·Month + ` +
      `${c.tv_ad_spend_k.toFixed(2)}·TV + ${c.digital_ad_spend_k.toFixed(2)}·Digital + ` +
      `${c.discount_pct.toFixed(2)}·Disc + ${c.seasonality_index.toFixed(2)}·Season`;

    document.getElementById("coef-intercept").textContent = `β₀ = ${model.intercept.toFixed(4)}`;
    document.getElementById("coef-rse").textContent = `σ = ${model.residual_std.toFixed(4)}`;

    document.getElementById("metrics-table-body").innerHTML = `
      <tr>
        <td>R² (Variance Explained)</td>
        <td class="mono">${metrics.train.r2.toFixed(4)}</td>
        <td class="mono">${metrics.test.r2.toFixed(4)}</td>
        <td>Out-of-time predictive accuracy</td>
      </tr>
      <tr>
        <td>RMSE ($k)</td>
        <td class="mono">$${metrics.train.rmse.toFixed(3)}k</td>
        <td class="mono">$${metrics.test.rmse.toFixed(3)}k</td>
        <td>Root mean squared deviation</td>
      </tr>
      <tr>
        <td>MAE ($k)</td>
        <td class="mono">$${metrics.train.mae.toFixed(3)}k</td>
        <td class="mono">$${metrics.test.mae.toFixed(3)}k</td>
        <td>Average absolute monthly error</td>
      </tr>
      <tr>
        <td>MAPE (%)</td>
        <td class="mono">${metrics.train.mape_pct}%</td>
        <td class="mono">${metrics.test.mape_pct}%</td>
        <td>Mean percentage forecast error</td>
      </tr>
    `;

    const entries = Object.entries(model.coefficients);
    const maxVal = Math.max(...entries.map(([, v]) => Math.abs(v)), 1);
    document.getElementById("coef-bars").innerHTML = entries
      .map(([feat, val]) => {
        const pct = Math.max(8, (Math.abs(val) / maxVal) * 100);
        const sign = val >= 0 ? "+" : "";
        return `
          <div class="coef-row">
            <span class="coef-name">${feat}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="coef-val">${sign}${val.toFixed(4)}</span>
          </div>
        `;
      })
      .join("");

    document.getElementById("forecast-table-body").innerHTML = future_forecast
      .map(
        (row) => `
        <tr>
          <td class="mono">${row.date}</td>
          <td class="mono">$${row.tv_ad_spend_k.toFixed(1)}k / $${row.digital_ad_spend_k.toFixed(1)}k</td>
          <td class="mono">${row.seasonality_index.toFixed(2)}</td>
          <td class="mono accent-amber"><strong>$${row.predicted_sales_k.toFixed(2)}k</strong></td>
          <td class="mono">$${row.ci_lower_k.toFixed(1)}–$${row.ci_upper_k.toFixed(1)}k</td>
        </tr>
      `
      )
      .join("");

    // Suggest next month values in add-row form
    const last = stateData.historical[stateData.historical.length - 1];
    document.getElementById("new-date").value = nextMonthString(last.date, 1);
  }

  function renderDatasetTable() {
    const query = document.getElementById("dataset-search").value.trim().toLowerCase();
    const filter = document.getElementById("dataset-filter").value;

    const filtered = stateData.historical.filter((r) => {
      if (filter !== "all" && r.split !== filter) return false;
      if (query && !r.date.toLowerCase().includes(query)) return false;
      return true;
    });

    document.getElementById("dataset-count").textContent = filtered.length;
    const tbody = document.getElementById("dataset-table-body");
    tbody.innerHTML = [...filtered]
      .reverse()
      .map(
        (r) => `
        <tr>
          <td class="mono">${r.date}</td>
          <td><span class="split-pill split-${r.split}">${r.split}</span></td>
          <td class="mono">${r.tv_ad_spend_k.toFixed(1)}</td>
          <td class="mono">${r.digital_ad_spend_k.toFixed(1)}</td>
          <td class="mono">${r.discount_pct.toFixed(1)}%</td>
          <td class="mono">${r.seasonality_index.toFixed(2)}</td>
          <td class="mono accent-emerald">$${r.actual_sales_k.toFixed(1)}k</td>
          <td class="mono accent-sky">$${r.predicted_sales_k.toFixed(1)}k</td>
        </tr>
      `
      )
      .join("");
  }

  // ---------- Charts ----------
  function renderTimelineChart() {
    const svg = document.getElementById("timeline-chart");
    const tooltip = document.getElementById("timeline-tooltip");
    svg.innerHTML = "";

    const hist = currentRange === "recent" ? stateData.historical.slice(-12) : stateData.historical;
    const future = stateData.future_forecast;
    const combined = [
      ...hist.map((d) => ({ ...d, kind: "historical" })),
      ...future.map((d) => ({ ...d, kind: "future" })),
    ];

    const W = 920;
    const H = 360;
    const pad = { top: 24, right: 26, bottom: 44, left: 58 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const yValues = combined.flatMap((d) =>
      d.kind === "historical" ? [d.actual_sales_k, d.predicted_sales_k] : [d.ci_lower_k, d.ci_upper_k]
    );
    const yMin = Math.floor((Math.min(...yValues) - 10) / 10) * 10;
    const yMax = Math.ceil((Math.max(...yValues) + 10) / 10) * 10;

    const xScale = (i) => pad.left + (i / Math.max(1, combined.length - 1)) * plotW;
    const yScale = (v) => pad.top + ((yMax - v) / Math.max(1, yMax - yMin)) * plotH;

    const borderColor = cssVar("--border");
    const textSoft = cssVar("--text-soft");
    const emerald = cssVar("--emerald");
    const primary = cssVar("--primary");
    const amber = cssVar("--amber");

    for (let t = 0; t <= 5; t++) {
      const val = yMin + ((yMax - yMin) * t) / 5;
      const y = yScale(val);
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: borderColor, "stroke-dasharray": "4 4" }));
      svg.appendChild(svgEl("text", { x: pad.left - 10, y: y + 4, fill: textSoft, "font-size": 11, "text-anchor": "end" }, `$${Math.round(val)}k`));
    }

    const testStartIdx = combined.findIndex((d) => d.kind === "historical" && d.split === "test");
    if (testStartIdx > 0) {
      const tx = xScale(testStartIdx);
      svg.appendChild(svgEl("line", { x1: tx, y1: pad.top, x2: tx, y2: H - pad.bottom, stroke: primary, "stroke-opacity": 0.35, "stroke-dasharray": "5 4" }));
      svg.appendChild(svgEl("text", { x: tx + 6, y: pad.top + 14, fill: primary, "font-size": 11 }, "Test Split"));
    }

    const fx = xScale(hist.length);
    svg.appendChild(svgEl("rect", { x: fx, y: pad.top, width: W - pad.right - fx, height: plotH, fill: amber, "fill-opacity": 0.06 }));
    svg.appendChild(svgEl("line", { x1: fx, y1: pad.top, x2: fx, y2: H - pad.bottom, stroke: amber, "stroke-opacity": 0.55, "stroke-dasharray": "5 4" }));
    svg.appendChild(svgEl("text", { x: fx + 6, y: pad.top + 14, fill: amber, "font-size": 11 }, "Future Forecast"));

    const bandPoints = [
      { idx: hist.length - 1, upper: hist[hist.length - 1].predicted_sales_k, lower: hist[hist.length - 1].predicted_sales_k },
      ...future.map((d, k) => ({ idx: hist.length + k, upper: d.ci_upper_k, lower: d.ci_lower_k })),
    ];
    const upperPath = bandPoints.map((p) => `${xScale(p.idx)},${yScale(p.upper)}`).join(" ");
    const lowerPath = [...bandPoints].reverse().map((p) => `${xScale(p.idx)},${yScale(p.lower)}`).join(" ");
    svg.appendChild(svgEl("polygon", { points: `${upperPath} ${lowerPath}`, fill: amber, "fill-opacity": 0.18 }));

    const predPath = hist.map((d, i) => `${i === 0 ? "M" : "L"}${xScale(i).toFixed(1)},${yScale(d.predicted_sales_k).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("path", { d: predPath, fill: "none", stroke: primary, "stroke-width": 2.2 }));

    const actualPath = hist.map((d, i) => `${i === 0 ? "M" : "L"}${xScale(i).toFixed(1)},${yScale(d.actual_sales_k).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("path", { d: actualPath, fill: "none", stroke: emerald, "stroke-width": 2.4 }));

    const futureLinePoints = [
      { idx: hist.length - 1, val: hist[hist.length - 1].predicted_sales_k },
      ...future.map((d, k) => ({ idx: hist.length + k, val: d.predicted_sales_k })),
    ];
    const futurePath = futureLinePoints.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.idx).toFixed(1)},${yScale(p.val).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("path", { d: futurePath, fill: "none", stroke: amber, "stroke-width": 2.8, "stroke-dasharray": "6 4" }));

    const labelStep = combined.length > 24 ? 6 : 2;
    combined.forEach((d, i) => {
      if (i % labelStep === 0 || i === combined.length - 1) {
        svg.appendChild(svgEl("text", { x: xScale(i), y: H - 16, fill: textSoft, "font-size": 10.5, "text-anchor": "middle" }, d.date));
      }
    });

    combined.forEach((d, i) => {
      const cx = xScale(i);
      const cy = yScale(d.kind === "historical" ? d.actual_sales_k : d.predicted_sales_k);
      svg.appendChild(svgEl("circle", { cx, cy, r: d.kind === "future" ? 4.2 : 2.8, fill: d.kind === "historical" ? emerald : amber }));

      const hit = svgEl("circle", { cx, cy, r: 10, fill: "transparent", style: "cursor:pointer" });
      hit.addEventListener("mouseenter", () => {
        tooltip.hidden = false;
        if (d.kind === "historical") {
          tooltip.innerHTML = `
            <strong>${d.date}</strong> <span style="opacity:.7">(${d.split})</span><br/>
            Actual: <strong style="color:${emerald}">$${d.actual_sales_k.toFixed(2)}k</strong><br/>
            Predicted: <strong style="color:${primary}">$${d.predicted_sales_k.toFixed(2)}k</strong><br/>
            TV: $${d.tv_ad_spend_k}k · Digital: $${d.digital_ad_spend_k}k
          `;
        } else {
          tooltip.innerHTML = `
            <strong>${d.date}</strong> <span style="color:${amber}">(Forecast)</span><br/>
            Predicted: <strong style="color:${amber}">$${d.predicted_sales_k.toFixed(2)}k</strong><br/>
            95% CI: $${d.ci_lower_k.toFixed(1)}k – $${d.ci_upper_k.toFixed(1)}k<br/>
            TV: $${d.tv_ad_spend_k}k · Digital: $${d.digital_ad_spend_k}k
          `;
        }
        tooltip.style.left = `${Math.min(76, Math.max(4, (cx / W) * 100))}%`;
        tooltip.style.top = `${Math.max(6, ((cy - 55) / H) * 100)}%`;
      });
      hit.addEventListener("mouseleave", () => {
        tooltip.hidden = true;
      });
      svg.appendChild(hit);
    });
  }

  function renderDiagnosticChart() {
    const svg = document.getElementById("diag-chart");
    const tooltip = document.getElementById("diag-tooltip");
    svg.innerHTML = "";

    const W = 460;
    const H = 330;
    const pad = { top: 22, right: 22, bottom: 44, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const borderColor = cssVar("--border");
    const textSoft = cssVar("--text-soft");
    const emerald = cssVar("--emerald");
    const primary = cssVar("--primary");
    const amber = cssVar("--amber");

    if (currentDiag === "scatter") {
      const vals = stateData.historical.flatMap((d) => [d.actual_sales_k, d.predicted_sales_k]);
      const minV = Math.floor((Math.min(...vals) - 8) / 10) * 10;
      const maxV = Math.ceil((Math.max(...vals) + 8) / 10) * 10;
      const xScale = (v) => pad.left + ((v - minV) / Math.max(1, maxV - minV)) * plotW;
      const yScale = (v) => pad.top + ((maxV - v) / Math.max(1, maxV - minV)) * plotH;

      for (let t = 0; t <= 4; t++) {
        const val = minV + ((maxV - minV) * t) / 4;
        const y = yScale(val);
        const x = xScale(val);
        svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: borderColor, "stroke-dasharray": "4 4" }));
        svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, fill: textSoft, "font-size": 10.5, "text-anchor": "end" }, `$${Math.round(val)}k`));
        svg.appendChild(svgEl("text", { x, y: H - 18, fill: textSoft, "font-size": 10.5, "text-anchor": "middle" }, `$${Math.round(val)}k`));
      }

      svg.appendChild(svgEl("line", { x1: xScale(minV), y1: yScale(minV), x2: xScale(maxV), y2: yScale(maxV), stroke: textSoft, "stroke-width": 1.5, "stroke-dasharray": "5 4" }));
      svg.appendChild(svgEl("text", { x: W / 2, y: H - 4, fill: textSoft, "font-size": 11, "text-anchor": "middle" }, "Actual Sales ($k) vs Predicted ($k)"));

      stateData.historical.forEach((d) => {
        const cx = xScale(d.actual_sales_k);
        const cy = yScale(d.predicted_sales_k);
        const dot = svgEl("circle", { cx, cy, r: d.split === "test" ? 4.8 : 3.8, fill: d.split === "test" ? primary : emerald, "fill-opacity": 0.85, style: "cursor:pointer" });
        dot.addEventListener("mouseenter", () => {
          const err = d.actual_sales_k - d.predicted_sales_k;
          tooltip.hidden = false;
          tooltip.innerHTML = `<strong>${d.date}</strong> (${d.split})<br/>Actual: $${d.actual_sales_k.toFixed(2)}k<br/>Predicted: $${d.predicted_sales_k.toFixed(2)}k<br/>Residual: ${err >= 0 ? "+" : ""}${err.toFixed(2)}k`;
          tooltip.style.left = `${Math.min(58, Math.max(5, (cx / W) * 100))}%`;
          tooltip.style.top = `${Math.max(5, ((cy - 55) / H) * 100)}%`;
        });
        dot.addEventListener("mouseleave", () => (tooltip.hidden = true));
        svg.appendChild(dot);
      });
    } else {
      // Residual plot
      const residuals = stateData.historical.map((d, idx) => ({ ...d, idx, err: d.actual_sales_k - d.predicted_sales_k }));
      const maxAbs = Math.max(10, ...residuals.map((r) => Math.abs(r.err))) * 1.15;
      const xScale = (i) => pad.left + (i / Math.max(1, residuals.length - 1)) * plotW;
      const yScale = (e) => pad.top + ((maxAbs - e) / (2 * maxAbs)) * plotH;

      [-maxAbs * 0.7, 0, maxAbs * 0.7].forEach((val) => {
        const y = yScale(val);
        svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: val === 0 ? textSoft : borderColor, "stroke-dasharray": val === 0 ? "none" : "4 4" }));
        svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, fill: textSoft, "font-size": 10.5, "text-anchor": "end" }, `${val >= 0 ? "+" : ""}${val.toFixed(1)}k`));
      });

      const band95 = 1.96 * stateData.model.residual_std;
      if (band95 < maxAbs) {
        [band95, -band95].forEach((b) => {
          svg.appendChild(svgEl("line", { x1: pad.left, y1: yScale(b), x2: W - pad.right, y2: yScale(b), stroke: amber, "stroke-opacity": 0.5, "stroke-dasharray": "4 4" }));
        });
      }

      svg.appendChild(svgEl("text", { x: W / 2, y: H - 8, fill: textSoft, "font-size": 11, "text-anchor": "middle" }, "Month Index (Residuals centered near 0, ±1.96σ amber bands)"));

      residuals.forEach((d) => {
        const cx = xScale(d.idx);
        const cy = yScale(d.err);
        svg.appendChild(svgEl("line", { x1: cx, y1: yScale(0), x2: cx, y2: cy, stroke: borderColor }));
        const dot = svgEl("circle", { cx, cy, r: 4, fill: d.split === "test" ? primary : emerald, style: "cursor:pointer" });
        dot.addEventListener("mouseenter", () => {
          tooltip.hidden = false;
          tooltip.innerHTML = `<strong>${d.date}</strong> (${d.split})<br/>Residual Error: <strong>${d.err >= 0 ? "+" : ""}$${d.err.toFixed(2)}k</strong>`;
          tooltip.style.left = `${Math.min(60, Math.max(5, (cx / W) * 100))}%`;
          tooltip.style.top = `${Math.max(5, ((cy - 45) / H) * 100)}%`;
        });
        dot.addEventListener("mouseleave", () => (tooltip.hidden = true));
        svg.appendChild(dot);
      });
    }
  }

  function renderSensitivityChart(currentInputs) {
    const svg = document.getElementById("sensitivity-chart");
    svg.innerHTML = "";

    const W = 520;
    const H = 260;
    const pad = { top: 20, right: 22, bottom: 38, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const spends = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60];
    const digSeries = spends.map((s) => ({
      spend: s,
      sales: predictRow(stateData.model, { ...currentInputs, digital_ad_spend_k: s }),
    }));
    const tvSeries = spends.map((s) => ({
      spend: s,
      sales: predictRow(stateData.model, { ...currentInputs, tv_ad_spend_k: s }),
    }));

    const allSales = [...digSeries, ...tvSeries].map((d) => d.sales);
    const minY = Math.floor((Math.min(...allSales) - 8) / 10) * 10;
    const maxY = Math.ceil((Math.max(...allSales) + 8) / 10) * 10;

    const xScale = (s) => pad.left + ((s - 10) / 50) * plotW;
    const yScale = (v) => pad.top + ((maxY - v) / Math.max(1, maxY - minY)) * plotH;

    const borderColor = cssVar("--border");
    const textSoft = cssVar("--text-soft");
    const emerald = cssVar("--emerald");
    const primary = cssVar("--primary");

    for (let t = 0; t <= 4; t++) {
      const v = minY + ((maxY - minY) * t) / 4;
      const y = yScale(v);
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: borderColor, "stroke-dasharray": "4 4" }));
      svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, fill: textSoft, "font-size": 10.5, "text-anchor": "end" }, `$${Math.round(v)}k`));
    }

    [10, 20, 30, 40, 50, 60].forEach((s) => {
      svg.appendChild(svgEl("text", { x: xScale(s), y: H - 14, fill: textSoft, "font-size": 10.5, "text-anchor": "middle" }, `$${s}k`));
    });

    const digPath = digSeries.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.spend)},${yScale(p.sales)}`).join(" ");
    const tvPath = tvSeries.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.spend)},${yScale(p.sales)}`).join(" ");
    svg.appendChild(svgEl("path", { d: digPath, fill: "none", stroke: emerald, "stroke-width": 2.5 }));
    svg.appendChild(svgEl("path", { d: tvPath, fill: "none", stroke: primary, "stroke-width": 2.5, "stroke-dasharray": "6 4" }));

    // Current position markers
    const curY = predictRow(stateData.model, currentInputs);
    svg.appendChild(svgEl("circle", { cx: xScale(currentInputs.digital_ad_spend_k), cy: yScale(curY), r: 5, fill: emerald }));
    svg.appendChild(svgEl("circle", { cx: xScale(currentInputs.tv_ad_spend_k), cy: yScale(curY), r: 5, fill: primary }));

    svg.appendChild(svgEl("text", { x: pad.left + 8, y: pad.top + 12, fill: emerald, "font-size": 11 }, "● Digital Spend Curve"));
    svg.appendChild(svgEl("text", { x: pad.left + 145, y: pad.top + 12, fill: primary, "font-size": 11 }, "-- TV Spend Curve"));
  }

  // ---------- Forecast Lab ----------
  function monthLabelFromIndex(idx) {
    return nextMonthString("2022-01", idx - 1);
  }

  function getCurrentLabInputs() {
    return {
      month_index: Number(document.getElementById("input-month").value),
      tv_ad_spend_k: Number(document.getElementById("input-tv").value),
      digital_ad_spend_k: Number(document.getElementById("input-digital").value),
      discount_pct: Number(document.getElementById("input-discount").value),
      seasonality_index: Number(document.getElementById("input-seasonality").value),
    };
  }

  function updateLabPrediction() {
    const inputs = getCurrentLabInputs();
    document.getElementById("val-month").textContent = `${inputs.month_index} (${monthLabelFromIndex(inputs.month_index)})`;
    document.getElementById("val-tv").textContent = `$${inputs.tv_ad_spend_k.toFixed(1)}k`;
    document.getElementById("val-digital").textContent = `$${inputs.digital_ad_spend_k.toFixed(1)}k`;
    document.getElementById("val-discount").textContent = `${inputs.discount_pct.toFixed(1)}%`;
    document.getElementById("val-seasonality").textContent = inputs.seasonality_index.toFixed(2);

    const { intercept, coefficients, residual_std } = stateData.model;
    const contributions = [
      { label: "Baseline Intercept", val: intercept },
      { label: FEATURE_LABELS.month_index, val: coefficients.month_index * inputs.month_index },
      { label: FEATURE_LABELS.tv_ad_spend_k, val: coefficients.tv_ad_spend_k * inputs.tv_ad_spend_k },
      { label: FEATURE_LABELS.digital_ad_spend_k, val: coefficients.digital_ad_spend_k * inputs.digital_ad_spend_k },
      { label: FEATURE_LABELS.discount_pct, val: coefficients.discount_pct * inputs.discount_pct },
      { label: FEATURE_LABELS.seasonality_index, val: coefficients.seasonality_index * inputs.seasonality_index },
    ];

    const total = contributions.reduce((acc, item) => acc + item.val, 0);
    const margin = 1.96 * residual_std;
    const adSpend = inputs.tv_ad_spend_k + inputs.digital_ad_spend_k;
    const roas = adSpend > 0 ? total / adSpend : 0;

    document.getElementById("lab-prediction").textContent = `$${total.toFixed(2)}k`;
    document.getElementById("lab-interval").textContent = `$${(total - margin).toFixed(2)}k – $${(total + margin).toFixed(2)}k`;
    document.getElementById("lab-ad-spend").textContent = `$${adSpend.toFixed(1)}k`;
    document.getElementById("lab-roas").textContent = `${roas.toFixed(2)}×`;
    document.getElementById("lab-cli").textContent =
      `predict.py --month-index ${inputs.month_index} --tv ${inputs.tv_ad_spend_k} --digital ${inputs.digital_ad_spend_k} --discount ${inputs.discount_pct} --seasonality ${inputs.seasonality_index}`;

    const deltaEl = document.getElementById("scenario-delta");
    if (pinnedScenario) {
      const diff = total - pinnedScenario.total;
      const pct = (diff / Math.max(0.01, pinnedScenario.total)) * 100;
      const sign = diff >= 0 ? "+" : "";
      deltaEl.hidden = false;
      deltaEl.className = `scenario-delta ${diff >= 0 ? "accent-emerald" : "accent-rose"}`;
      deltaEl.textContent = `vs. Scenario A ($${pinnedScenario.total.toFixed(2)}k): ${sign}$${diff.toFixed(2)}k (${sign}${pct.toFixed(1)}%)`;
    } else {
      deltaEl.hidden = true;
    }

    const maxContrib = Math.max(...contributions.map((c) => Math.abs(c.val)), 1);
    document.getElementById("lab-breakdown").innerHTML = contributions
      .map((item) => {
        const widthPct = Math.max(6, (Math.abs(item.val) / maxContrib) * 100);
        return `
          <div class="contrib-item">
            <span class="coef-name">${item.label}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${widthPct.toFixed(1)}%"></div></div>
            <span class="coef-val">+$${item.val.toFixed(2)}k</span>
          </div>
        `;
      })
      .join("");

    renderSensitivityChart(inputs);
  }

  function renderAll() {
    hydrateSummary();
    renderDatasetTable();
    renderTimelineChart();
    renderDiagnosticChart();
    updateLabPrediction();
  }

  // ---------- CSV Export / Import ----------
  function parseCSV(text) {
    const lines = text.trim().split(/\r?\n/).filter(Boolean);
    if (lines.length < 9) throw new Error("CSV must have a header and at least 8 data rows.");
    const headers = lines[0].split(",").map((h) => h.trim());
    const required = ["tv_ad_spend_k", "digital_ad_spend_k", "discount_pct", "seasonality_index", "sales_revenue_k"];
    for (const col of required) {
      if (!headers.includes(col)) {
        throw new Error(`Missing required CSV column: ${col}`);
      }
    }
    return lines.slice(1).map((line, i) => {
      const parts = line.split(",").map((v) => v.trim());
      const obj = {};
      headers.forEach((h, idx) => (obj[h] = parts[idx]));
      return {
        date: obj.date || nextMonthString("2022-01", i),
        month_index: obj.month_index ? Number(obj.month_index) : i + 1,
        tv_ad_spend_k: Number(obj.tv_ad_spend_k),
        digital_ad_spend_k: Number(obj.digital_ad_spend_k),
        discount_pct: Number(obj.discount_pct),
        seasonality_index: Number(obj.seasonality_index),
        actual_sales_k: Number(obj.sales_revenue_k),
      };
    });
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  // ---------- Event Wiring ----------
  function setupInteractions() {
    // Scroll progress & active nav
    const progressEl = document.getElementById("scroll-progress");
    const sections = ["project", "visualizations", "data-studio", "forecast-lab", "skills", "contact"]
      .map((id) => document.getElementById(id))
      .filter(Boolean);

    window.addEventListener("scroll", () => {
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docHeight > 0 ? (window.scrollY / docHeight) * 100 : 0;
      progressEl.style.width = `${pct.toFixed(1)}%`;

      let currentId = "";
      for (const sec of sections) {
        if (sec.getBoundingClientRect().top <= 140) currentId = sec.id;
      }
      document.querySelectorAll(".nav-links a").forEach((a) => {
        a.classList.toggle("active", a.dataset.nav === currentId);
      });
    });

    // Reveal animations
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08 }
    );
    document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));

    // Mobile nav toggle
    const mobileBtn = document.getElementById("mobile-menu-btn");
    const navEl = document.getElementById("primary-nav");
    mobileBtn.addEventListener("click", () => {
      const open = navEl.classList.toggle("open");
      mobileBtn.setAttribute("aria-expanded", String(open));
    });
    navEl.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", () => navEl.classList.remove("open"));
    });

    // Copy email buttons
    async function copyEmail() {
      try {
        await navigator.clipboard.writeText(EMAIL);
        showToast(`Copied ${EMAIL} to clipboard`);
      } catch {
        showToast(`Email: ${EMAIL}`);
      }
    }
    document.getElementById("hero-copy-email").addEventListener("click", copyEmail);
    document.getElementById("copy-email-btn").addEventListener("click", copyEmail);

    document.getElementById("copy-eq-btn").addEventListener("click", async () => {
      const eq = document.getElementById("hero-equation").textContent;
      try {
        await navigator.clipboard.writeText(eq);
        showToast("Regression equation copied");
      } catch {
        showToast("Copy equation manually");
      }
    });

    // Timeline range chips
    document.querySelectorAll(".chart-controls .chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".chart-controls .chip").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentRange = btn.dataset.range || "all";
        renderTimelineChart();
      });
    });

    // Diagnostic tabs
    document.querySelectorAll("[data-diag]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-diag]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentDiag = btn.dataset.diag || "scatter";
        renderDiagnosticChart();
      });
    });

    // Dataset Explorer search & filter
    document.getElementById("dataset-search").addEventListener("input", renderDatasetTable);
    document.getElementById("dataset-filter").addEventListener("change", renderDatasetTable);

    // Add row & retrain OLS
    document.getElementById("add-row-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const lastIdx = stateData.historical[stateData.historical.length - 1].month_index;
      const newRow = {
        date: document.getElementById("new-date").value.trim(),
        month_index: lastIdx + 1,
        tv_ad_spend_k: Number(document.getElementById("new-tv").value),
        digital_ad_spend_k: Number(document.getElementById("new-digital").value),
        discount_pct: Number(document.getElementById("new-discount").value),
        seasonality_index: Number(document.getElementById("new-season").value),
        actual_sales_k: Number(document.getElementById("new-sales").value),
      };
      const updated = [...stateData.historical, newRow];
      try {
        retrainDatasetInBrowser(updated, "Live Retrained");
        showToast(`Appended ${newRow.date} & retrained OLS (${updated.length} rows)`);
      } catch (err) {
        showToast(err.message);
      }
    });

    // CSV upload
    document.getElementById("csv-upload").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const text = await file.text();
        const rows = parseCSV(text);
        retrainDatasetInBrowser(rows, `CSV: ${file.name}`);
        showToast(`Trained OLS on ${rows.length} rows from ${file.name}`);
      } catch (err) {
        showToast(err.message);
      } finally {
        e.target.value = "";
      }
    });

    // Export CSV / JSON / Reset
    document.getElementById("download-csv-btn").addEventListener("click", () => {
      const header = "date,month_index,tv_ad_spend_k,digital_ad_spend_k,discount_pct,seasonality_index,sales_revenue_k\n";
      const body = stateData.historical
        .map((r) => `${r.date},${r.month_index},${r.tv_ad_spend_k},${r.digital_ad_spend_k},${r.discount_pct},${r.seasonality_index},${r.actual_sales_k}`)
        .join("\n");
      downloadFile("vansh_sales_dataset.csv", header + body + "\n", "text/csv");
      showToast("Exported dataset CSV");
    });

    document.getElementById("download-json-btn").addEventListener("click", () => {
      downloadFile("vansh_ols_model.json", JSON.stringify(stateData, null, 2), "application/json");
      showToast("Exported trained model JSON");
    });

    document.getElementById("reset-model-btn").addEventListener("click", () => {
      stateData = structuredClone(BASELINE_DATA);
      document.getElementById("model-source-badge").textContent = "Python Baseline";
      renderAll();
      showToast("Reset to Python baseline model");
    });

    // Forecast Lab sliders & presets
    ["input-month", "input-tv", "input-digital", "input-discount", "input-seasonality"].forEach((id) => {
      document.getElementById(id).addEventListener("input", updateLabPrediction);
    });

    const PRESETS = {
      baseline: { month: 61, tv: 32, digital: 31, discount: 10, seasonality: 1.05 },
      holiday: { month: 72, tv: 44, digital: 46, discount: 18, seasonality: 1.21 },
      digital: { month: 64, tv: 24, digital: 52, discount: 12, seasonality: 0.96 },
      lean: { month: 62, tv: 16, digital: 22, discount: 6, seasonality: 0.88 },
    };
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        document.getElementById("input-month").value = p.month;
        document.getElementById("input-tv").value = p.tv;
        document.getElementById("input-digital").value = p.digital;
        document.getElementById("input-discount").value = p.discount;
        document.getElementById("input-seasonality").value = p.seasonality;
        updateLabPrediction();
      });
    });

    // Scenario A Pin / Clear
    document.getElementById("pin-scenario-btn").addEventListener("click", () => {
      const inputs = getCurrentLabInputs();
      const total = predictRow(stateData.model, inputs);
      pinnedScenario = { inputs, total };
      document.getElementById("clear-scenario-btn").hidden = false;
      document.getElementById("pinned-summary").textContent =
        `Pinned A: $${total.toFixed(2)}k (TV $${inputs.tv_ad_spend_k}k, Dig $${inputs.digital_ad_spend_k}k)`;
      updateLabPrediction();
      showToast(`Pinned Scenario A at $${total.toFixed(2)}k`);
    });

    document.getElementById("clear-scenario-btn").addEventListener("click", () => {
      pinnedScenario = null;
      document.getElementById("clear-scenario-btn").hidden = true;
      document.getElementById("pinned-summary").textContent = "No baseline pinned yet";
      updateLabPrediction();
    });

    document.getElementById("copy-cli-btn").addEventListener("click", async () => {
      const cmd = `python3 ml_sales_prediction/${document.getElementById("lab-cli").textContent}`;
      try {
        await navigator.clipboard.writeText(cmd);
        showToast("Copied CLI command");
      } catch {
        showToast(cmd);
      }
    });

    // Code explorer tabs
    const codeDisplay = document.getElementById("code-display");
    codeDisplay.textContent = CODE_SNIPPETS[activeCodeTab];
    document.querySelectorAll(".code-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".code-tabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeCodeTab = btn.dataset.tab || "train";
        codeDisplay.textContent = CODE_SNIPPETS[activeCodeTab];
      });
    });

    document.getElementById("copy-code-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(CODE_SNIPPETS[activeCodeTab]);
        showToast("Copied code snippet");
      } catch {
        showToast("Copy manually");
      }
    });

    // Theme toggle
    document.getElementById("theme-toggle").addEventListener("click", () => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      document.querySelector(".theme-icon").textContent = next === "dark" ? "☀" : "☾";
      renderTimelineChart();
      renderDiagnosticChart();
      renderSensitivityChart(getCurrentLabInputs());
    });

    // Contact form & actions
    function getInquiryParts() {
      const name = document.getElementById("contact-name").value.trim() || "Visitor";
      const email = document.getElementById("contact-email").value.trim() || "not-provided";
      const msg = document.getElementById("contact-msg").value.trim();
      const subject = `Portfolio Inquiry from ${name}`;
      const body = `Hi Vansh,\n\n${msg}\n\nBest regards,\n${name}\nEmail: ${email}`;
      return { name, email, msg, subject, body };
    }

    document.getElementById("contact-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const status = document.getElementById("contact-status");
      const { name, email, msg, subject, body } = getInquiryParts();

      // Try backend /api/contact first when running server.py
      if (window.location.protocol.startsWith("http")) {
        try {
          const res = await fetch("/api/contact", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name, email, message: msg }),
          });
          if (res.ok) {
            const payload = await res.json();
            status.textContent = payload.message;
            showToast("Inquiry saved! Ready to email if needed.");
            return;
          }
        } catch {
          // Static server fallback below
        }
      }

      status.textContent = `Opening mail draft to ${EMAIL}...`;
      window.location.href = `mailto:${EMAIL}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
    });

    document.getElementById("gmail-compose-btn").addEventListener("click", () => {
      const { subject, body } = getInquiryParts();
      const url = `https://mail.google.com/mail/?view=cm&fs=1&to=${encodeURIComponent(EMAIL)}&su=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
      window.open(url, "_blank", "noopener,noreferrer");
    });

    document.getElementById("copy-inquiry-btn").addEventListener("click", async () => {
      const { subject, body } = getInquiryParts();
      const fullText = `To: ${EMAIL}\nSubject: ${subject}\n\n${body}`;
      try {
        await navigator.clipboard.writeText(fullText);
        document.getElementById("contact-status").textContent = "Formatted inquiry copied to clipboard!";
        showToast("Copied inquiry message");
      } catch {
        showToast(`Send directly to ${EMAIL}`);
      }
    });
  }

  renderAll();
  setupInteractions();
})();
