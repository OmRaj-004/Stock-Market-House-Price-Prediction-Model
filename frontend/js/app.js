/**
 * Main Vanilla JS application controller for PricePulse ML.
 */
(() => {
  const state = {
    metadata: null,
    lastHouseResult: null,
    lastStockResult: null,
    resizeRaf: null,
  };

  function formatINR(value) {
    return new Intl.NumberFormat("en-IN", {
      style: "currency",
      currency: "INR",
      maximumFractionDigits: 0,
    }).format(value);
  }

  function formatCompactINR(value) {
    if (value >= 1e7) return `₹${(value / 1e7).toFixed(2)} Cr`;
    if (value >= 1e5) return `₹${(value / 1e5).toFixed(2)} L`;
    return formatINR(value);
  }

  function showToast(message, isError = false) {
    const toast = document.getElementById("toast");
    toast.textContent = message;
    toast.classList.toggle("error", isError);
    toast.classList.add("show");
    window.clearTimeout(showToast._timer);
    showToast._timer = window.setTimeout(() => toast.classList.remove("show"), 3400);
  }

  function switchTab(target) {
    const buttons = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");
    buttons.forEach((b) => {
      const active = b.dataset.tab === target;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    redrawVisibleCharts();
  }

  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.nav));
    });
  }

  function initPillGroup(groupId, hiddenInputId) {
    const group = document.getElementById(groupId);
    const input = document.getElementById(hiddenInputId);
    group.querySelectorAll(".pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        group.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        input.value = pill.dataset.value;
      });
    });
  }

  function initAreaSync() {
    const range = document.getElementById("house-area-range");
    const number = document.getElementById("house-area");
    const display = document.getElementById("house-area-display");

    const sync = (val) => {
      const clean = Math.max(200, Math.min(20000, Number(val) || 1200));
      display.textContent = `${clean.toLocaleString("en-IN")} sq. ft.`;
    };

    range.addEventListener("input", () => {
      number.value = range.value;
      sync(range.value);
    });
    number.addEventListener("input", () => {
      const v = Number(number.value);
      if (v >= 400 && v <= 4500) range.value = String(v);
      sync(v);
    });
  }

  function populateMetadata(meta) {
    state.metadata = meta;
    const evaluation = meta.evaluation || {};
    const housingEval = evaluation.housing || {};
    const datasets = evaluation.datasets || {};
    const trainedAt = evaluation.trained_at || "Unknown";

    const locSelect = document.getElementById("house-location");
    locSelect.innerHTML = "";
    meta.locations.forEach((loc) => {
      const opt = document.createElement("option");
      opt.value = loc;
      opt.textContent = loc;
      locSelect.appendChild(opt);
    });
    if (meta.locations.includes("Mumbai")) locSelect.value = "Mumbai";

    const houseModelSelect = document.getElementById("house-model");
    houseModelSelect.innerHTML = `<option value="">Auto (Best: ${housingEval.best_model_name || "RMSE"})</option>`;
    meta.housing_models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      houseModelSelect.appendChild(opt);
    });

    const tickerSelect = document.getElementById("stock-ticker");
    tickerSelect.innerHTML = "";
    meta.tickers.forEach((t) => {
      const opt = document.createElement("option");
      opt.value = t.symbol;
      opt.textContent = `${t.symbol} — ${t.name}`;
      tickerSelect.appendChild(opt);
    });

    const stockModelSelect = document.getElementById("stock-model");
    stockModelSelect.innerHTML = `<option value="">Auto (Lowest Test RMSE)</option>`;
    meta.stock_models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      stockModelSelect.appendChild(opt);
    });

    // Overview & Operations metadata
    const bestHouseName = housingEval.best_model_name || "—";
    const bestHouseMetrics = (housingEval.model_metrics || {})[bestHouseName];
    document.getElementById("ov-house-model").textContent = bestHouseName;
    document.getElementById("ov-house-score").textContent = bestHouseMetrics
      ? `${bestHouseMetrics.r2.toFixed(4)} / ${formatCompactINR(bestHouseMetrics.rmse)}`
      : "—";
    document.getElementById("ov-house-rows").textContent = datasets.housing_rows
      ? `${datasets.housing_rows.toLocaleString("en-IN")} rows`
      : "—";

    const stockEntries = Object.values(evaluation.stock || {});
    const avgStockR2 = stockEntries.length
      ? stockEntries.reduce((acc, s) => acc + s.model_metrics[s.best_model_name].r2, 0) / stockEntries.length
      : 0;
    document.getElementById("ov-stock-tickers").textContent = `${meta.tickers.length} NSE symbols`;
    document.getElementById("ov-stock-score").textContent = stockEntries.length ? avgStockR2.toFixed(4) : "—";
    document.getElementById("ov-stock-rows").textContent = datasets.stock_rows
      ? `${datasets.stock_rows.toLocaleString("en-IN")} rows`
      : "—";

    document.getElementById("ov-api-health").textContent = "Online";
    document.getElementById("ov-trained-at").textContent = trainedAt;
    document.getElementById("overview-trained-badge").textContent = `Trained: ${trainedAt}`;

    document.getElementById("ops-trained-at").textContent = trainedAt;
    document.getElementById("ops-house-dataset").textContent = datasets.housing_rows
      ? `${datasets.housing_rows.toLocaleString("en-IN")} rows (${datasets.housing_source})`
      : "—";
    document.getElementById("ops-stock-dataset").textContent = datasets.stock_rows
      ? `${datasets.stock_rows.toLocaleString("en-IN")} rows (${datasets.stock_source})`
      : "—";
    document.getElementById("ops-house-best").textContent = bestHouseName;

    renderEvaluationTab(evaluation);
    renderHousingStaticCharts(housingEval);
  }

  function renderHousingStaticCharts(housingEval) {
    const cityItems = (housingEval.location_stats || []).map((loc) => ({
      label: loc.location,
      value: loc.avg_price_per_sqft,
    }));
    Charts.drawBarChart(document.getElementById("house-city-chart"), cityItems, {
      color: "#1d4ed8",
    });

    const impItems = (housingEval.feature_importance || []).map((f) => ({
      label: f.feature,
      value: f.importance,
    }));
    Charts.drawHorizontalBarChart(document.getElementById("house-importance-chart"), impItems);
  }

  function renderHouseResult(res) {
    state.lastHouseResult = res;
    document.getElementById("house-used-model").textContent = res.model;
    document.getElementById("house-price-main").textContent = formatCompactINR(res.predicted_price);
    document.getElementById("house-price-exact").textContent = `Exact estimate: ${formatINR(res.predicted_price)} (${res.currency})`;
    document.getElementById("house-ppsf").textContent = `${formatINR(res.price_per_sqft)} / sq.ft.`;
    document.getElementById("house-low").textContent = formatCompactINR(res.price_low);
    document.getElementById("house-high").textContent = formatCompactINR(res.price_high);
    document.getElementById("house-r2").textContent = res.metrics.r2.toFixed(4);

    const modelItems = Object.entries(res.all_model_predictions).map(([name, val]) => ({
      label: name.replace("Regressor", ""),
      value: val,
      highlight: name === res.model,
    }));
    Charts.drawBarChart(document.getElementById("house-models-chart"), modelItems);
  }

  function renderStockResult(res) {
    state.lastStockResult = res;
    const targetClose = res.forecasts[res.forecasts.length - 1].predicted_close;
    const sign = res.projected_change_pct >= 0 ? "+" : "";

    document.getElementById("stock-dataset-badge").textContent = `Historical CSV (As of ${res.last_date})`;
    document.getElementById("stock-last-close").textContent = `₹${res.last_close.toLocaleString("en-IN")}`;
    document.getElementById("stock-last-date").textContent = `Latest CSV close: ${res.last_date}`;
    document.getElementById("stock-target-close").textContent = `₹${targetClose.toLocaleString("en-IN")}`;
    document.getElementById("stock-change-pct").textContent = `${sign}${res.projected_change_pct}% over ${res.horizon} session(s)`;
    document.getElementById("stock-vol").textContent = `${res.annualized_volatility_pct.toFixed(1)}%`;
    document.getElementById("stock-rmse").textContent = `₹${res.metrics.rmse.toFixed(2)}`;
    document.getElementById("stock-baseline-rmse").textContent = `Naive baseline: ₹${res.baseline_metrics.rmse.toFixed(2)}`;
    document.getElementById("stock-used-model").textContent = res.model;
    document.getElementById("stock-chart-title").textContent = `${res.ticker} (${res.company_name}) — Close & ${res.horizon}-Session Forecast`;
    document.getElementById("stock-disclaimer").textContent = res.disclaimer;

    const tbody = document.querySelector("#stock-forecast-table tbody");
    tbody.innerHTML = res.forecasts
      .map(
        (f) => `
        <tr>
          <td class="tabular">Session +${f.step}</td>
          <td class="tabular">${f.date}</td>
          <td class="tabular"><strong>₹${f.predicted_close.toLocaleString("en-IN")}</strong></td>
          <td class="tabular">₹${f.lower_bound.toLocaleString("en-IN")}</td>
          <td class="tabular">₹${f.upper_bound.toLocaleString("en-IN")}</td>
        </tr>`
      )
      .join("");

    Charts.drawStockForecastChart(
      document.getElementById("stock-forecast-chart"),
      res.historical,
      res.forecasts
    );
    Charts.drawBacktestChart(document.getElementById("stock-backtest-chart"), res.backtest);
  }

  function renderEvaluationTab(evaluation) {
    const h = evaluation.housing;
    if (!h) return;
    document.getElementById("eval-house-rows").textContent = `${h.train_rows} train / ${h.test_rows} test rows`;

    const houseRows = [
      { name: `${h.baseline_name} (Baseline)`, m: h.baseline_metrics, cls: "row-baseline" },
      ...Object.entries(h.model_metrics).map(([name, m]) => ({
        name: name === h.best_model_name ? `${name} (Best RMSE)` : name,
        m,
        cls: name === h.best_model_name ? "row-best" : "",
      })),
    ];

    document.querySelector("#eval-house-table tbody").innerHTML = houseRows
      .map(
        (r) => `
        <tr class="${r.cls}">
          <td>${r.name}</td>
          <td class="tabular">${formatINR(r.m.mae)}</td>
          <td class="tabular">${formatINR(r.m.rmse)}</td>
          <td class="tabular">${r.m.r2.toFixed(4)}</td>
          <td class="tabular">${r.m.mape.toFixed(2)}%</td>
        </tr>`
      )
      .join("");

    Charts.drawScatterChart(
      document.getElementById("eval-scatter-chart"),
      h.actual_vs_predicted_sample
    );

    const stockRows = [];
    Object.entries(evaluation.stock || {}).forEach(([ticker, info]) => {
      stockRows.push({
        ticker,
        model: `${info.baseline_name} (Baseline)`,
        m: info.baseline_metrics,
        cls: "row-baseline",
      });
      Object.entries(info.model_metrics).forEach(([modelName, m]) => {
        stockRows.push({
          ticker,
          model: modelName === info.best_model_name ? `${modelName} (Best RMSE)` : modelName,
          m,
          cls: modelName === info.best_model_name ? "row-best" : "",
        });
      });
    });

    document.querySelector("#eval-stock-table tbody").innerHTML = stockRows
      .map(
        (r) => `
        <tr class="${r.cls}">
          <td><strong>${r.ticker}</strong></td>
          <td>${r.model}</td>
          <td class="tabular">₹${r.m.mae.toFixed(2)}</td>
          <td class="tabular">₹${r.m.rmse.toFixed(2)}</td>
          <td class="tabular">${r.m.r2.toFixed(4)}</td>
          <td class="tabular">${r.m.mape.toFixed(2)}%</td>
        </tr>`
      )
      .join("");
  }

  function redrawVisibleCharts() {
    if (state.metadata) {
      renderHousingStaticCharts(state.metadata.evaluation.housing);
      Charts.drawScatterChart(
        document.getElementById("eval-scatter-chart"),
        state.metadata.evaluation.housing.actual_vs_predicted_sample
      );
    }
    if (state.lastHouseResult) {
      renderHouseResult(state.lastHouseResult);
    }
    if (state.lastStockResult) {
      Charts.drawStockForecastChart(
        document.getElementById("stock-forecast-chart"),
        state.lastStockResult.historical,
        state.lastStockResult.forecasts
      );
      Charts.drawBacktestChart(
        document.getElementById("stock-backtest-chart"),
        state.lastStockResult.backtest
      );
    }
  }

  async function submitHouseForm(event) {
    if (event) event.preventDefault();
    const btn = document.getElementById("house-submit-btn");
    btn.disabled = true;
    btn.textContent = "Estimating...";
    try {
      const payload = {
        location: document.getElementById("house-location").value,
        area_sqft: Number(document.getElementById("house-area").value),
        bedrooms: Number(document.getElementById("house-bedrooms").value),
        bathrooms: Number(document.getElementById("house-bathrooms").value),
        property_age: Number(document.getElementById("house-age").value),
        model: document.getElementById("house-model").value || null,
      };
      const result = await ApiClient.predictHouse(payload);
      renderHouseResult(result);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Estimate Property Price";
    }
  }

  async function submitStockForm(event) {
    if (event) event.preventDefault();
    const btn = document.getElementById("stock-submit-btn");
    btn.disabled = true;
    btn.textContent = "Forecasting...";
    try {
      const payload = {
        ticker: document.getElementById("stock-ticker").value,
        horizon: Number(document.getElementById("stock-horizon").value),
        model: document.getElementById("stock-model").value || null,
      };
      const result = await ApiClient.predictStock(payload);
      renderStockResult(result);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Forecast";
    }
  }

  async function handleRetrain() {
    if (!window.confirm("Retrain all housing and stock models from CSV datasets now?")) {
      return;
    }
    const btn = document.getElementById("retrain-btn");
    const feedback = document.getElementById("retrain-feedback");
    const badge = document.getElementById("ops-status-badge");

    btn.disabled = true;
    btn.textContent = "Retraining...";
    badge.textContent = "Training";
    feedback.textContent = "Fitting housing & stock pipelines...";

    try {
      const res = await ApiClient.retrain();
      const meta = await ApiClient.metadata();
      populateMetadata(meta);
      await Promise.all([submitHouseForm(), submitStockForm()]);
      badge.textContent = "Updated";
      feedback.textContent = `Completed at ${res.evaluation.trained_at}`;
      showToast("Models retrained and evaluation metrics updated.");
    } catch (err) {
      badge.textContent = "Error";
      feedback.textContent = err.message;
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Retrain Models Now";
    }
  }

  async function bootstrap() {
    initTabs();
    initPillGroup("bedrooms-pills", "house-bedrooms");
    initPillGroup("bathrooms-pills", "house-bathrooms");
    initAreaSync();

    document.getElementById("house-form").addEventListener("submit", submitHouseForm);
    document.getElementById("stock-form").addEventListener("submit", submitStockForm);
    document.getElementById("retrain-btn").addEventListener("click", handleRetrain);

    window.addEventListener("resize", () => {
      if (state.resizeRaf) window.cancelAnimationFrame(state.resizeRaf);
      state.resizeRaf = window.requestAnimationFrame(redrawVisibleCharts);
    });

    const statusEl = document.getElementById("api-status");
    try {
      await ApiClient.health();
      statusEl.textContent = "API Online";
      statusEl.classList.add("ok");

      const meta = await ApiClient.metadata();
      populateMetadata(meta);
      await Promise.all([submitHouseForm(), submitStockForm()]);
    } catch (err) {
      statusEl.textContent = "API Offline";
      document.getElementById("ov-api-health").textContent = "Offline";
      showToast(`Failed to connect to backend: ${err.message}`, true);
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
