/**
 * Pure Vanilla JS Canvas 2D charting engine (zero external dependencies).
 * Supports high-DPI scaling, empty states, interactive hover tooltips, and light analytical styling.
 */
const Charts = (() => {
  const PALETTE = {
    grid: "#e2e8f0",
    axisText: "#475569",
    valueText: "#0f172a",
    primary: "#1d4ed8",
    forecast: "#0d9488",
    forecastBand: "rgba(13, 148, 136, 0.14)",
    ma5: "#7c3aed",
    ma20: "#d97706",
    splitLine: "#94a3b8",
    trackBg: "#f1f5f9",
  };

  const hitRegistry = new WeakMap();

  function setupCanvas(canvas, heightPx) {
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.parentElement.clientWidth || 560;
    const height = heightPx || parseInt(canvas.getAttribute("height") || "240", 10);
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  function drawEmptyState(canvas, message = "No data available", heightPx = 220) {
    const { ctx, width, height } = setupCanvas(canvas, heightPx);
    ctx.fillStyle = PALETTE.axisText;
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(message, width / 2, height / 2);
    hitRegistry.set(canvas, []);
  }

  function drawRoundedTopRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h);
    ctx.beginPath();
    ctx.moveTo(x, y + h);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h);
    ctx.closePath();
    ctx.fill();
  }

  function attachTooltipListeners(canvas) {
    if (canvas.dataset.tooltipBound === "1") return;
    canvas.dataset.tooltipBound = "1";
    const tooltip = document.getElementById("chart-tooltip");
    if (!tooltip) return;

    canvas.addEventListener("mousemove", (evt) => {
      const targets = hitRegistry.get(canvas) || [];
      if (!targets.length) {
        tooltip.hidden = true;
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const mx = evt.clientX - rect.left;
      const my = evt.clientY - rect.top;

      let best = null;
      let bestDist = Infinity;
      for (const t of targets) {
        if (t.type === "box") {
          if (mx >= t.x && mx <= t.x + t.w && my >= t.y && my <= t.y + t.h) {
            best = t;
            break;
          }
        } else {
          const dx = mx - t.x;
          const dy = my - t.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 18 && dist < bestDist) {
            bestDist = dist;
            best = t;
          }
        }
      }

      if (!best) {
        tooltip.hidden = true;
        return;
      }

      tooltip.textContent = best.text;
      tooltip.hidden = false;
      const pad = 12;
      const tw = tooltip.offsetWidth || 160;
      const th = tooltip.offsetHeight || 28;
      const left = Math.min(window.innerWidth - tw - pad, Math.max(pad, evt.clientX + 12));
      const top = Math.min(window.innerHeight - th - pad, Math.max(pad, evt.clientY - th - 10));
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    });

    canvas.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
    });
  }

  function formatCompact(val) {
    const abs = Math.abs(val);
    if (abs >= 1e7) return `${(val / 1e7).toFixed(2)}Cr`;
    if (abs >= 1e5) return `${(val / 1e5).toFixed(1)}L`;
    if (abs >= 1e3) return `${(val / 1e3).toFixed(1)}k`;
    return val.toFixed(0);
  }

  function drawGridAndYAxis(ctx, pad, plotW, plotH, minVal, maxVal, ticks = 4) {
    ctx.strokeStyle = PALETTE.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = PALETTE.axisText;
    ctx.font = "11px sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let i = 0; i <= ticks; i++) {
      const ratio = i / ticks;
      const y = pad.top + plotH - ratio * plotH;
      const val = minVal + ratio * (maxVal - minVal);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(formatCompact(val), pad.left - 8, y);
    }
  }

  function drawBarChart(canvas, items, options = {}) {
    attachTooltipListeners(canvas);
    if (!items || !items.length) {
      drawEmptyState(canvas, "No bar chart data available", options.height || 230);
      return;
    }
    const { ctx, width, height } = setupCanvas(canvas, options.height || 230);
    const pad = { top: 22, right: 16, bottom: 42, left: 62 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxVal = Math.max(...items.map((d) => d.value), 1) * 1.12;
    drawGridAndYAxis(ctx, pad, plotW, plotH, 0, maxVal, 4);

    const slotW = plotW / items.length;
    const barW = Math.min(48, slotW * 0.56);
    const hits = [];

    items.forEach((item, idx) => {
      const x = pad.left + idx * slotW + (slotW - barW) / 2;
      const barH = (item.value / maxVal) * plotH;
      const y = pad.top + plotH - barH;

      ctx.fillStyle = item.highlight ? PALETTE.forecast : options.color || PALETTE.primary;
      drawRoundedTopRect(ctx, x, y, barW, barH, 4);

      ctx.fillStyle = PALETTE.valueText;
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(formatCompact(item.value), x + barW / 2, y - 4);

      ctx.fillStyle = PALETTE.axisText;
      ctx.textBaseline = "top";
      const label = item.label.length > 13 ? `${item.label.slice(0, 12)}…` : item.label;
      ctx.fillText(label, x + barW / 2, pad.top + plotH + 8);

      hits.push({
        type: "box",
        x,
        y: pad.top,
        w: barW,
        h: plotH,
        text: `${item.label}: ₹${Math.round(item.value).toLocaleString("en-IN")}`,
      });
    });

    hitRegistry.set(canvas, hits);
  }

  function drawHorizontalBarChart(canvas, items, options = {}) {
    attachTooltipListeners(canvas);
    if (!items || !items.length) {
      drawEmptyState(canvas, "No feature importance data", options.height || 230);
      return;
    }
    const { ctx, width, height } = setupCanvas(canvas, options.height || 230);
    const pad = { top: 14, right: 56, bottom: 16, left: 112 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxVal = Math.max(...items.map((d) => d.value), 0.01);
    const rowH = plotH / items.length;
    const barH = Math.min(22, rowH * 0.58);
    const hits = [];

    items.forEach((item, idx) => {
      const y = pad.top + idx * rowH + (rowH - barH) / 2;
      const barW = (item.value / maxVal) * plotW;

      ctx.fillStyle = PALETTE.axisText;
      ctx.font = "12px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(item.label, pad.left - 10, y + barH / 2);

      ctx.fillStyle = PALETTE.trackBg;
      ctx.fillRect(pad.left, y, plotW, barH);

      ctx.fillStyle = idx === 0 ? PALETTE.forecast : PALETTE.primary;
      ctx.fillRect(pad.left, y, barW, barH);

      ctx.fillStyle = PALETTE.valueText;
      ctx.textAlign = "left";
      ctx.fillText(`${(item.value * 100).toFixed(1)}%`, pad.left + barW + 8, y + barH / 2);

      hits.push({
        type: "box",
        x: pad.left,
        y,
        w: plotW,
        h: barH,
        text: `${item.label}: ${(item.value * 100).toFixed(2)}% relative weight`,
      });
    });

    hitRegistry.set(canvas, hits);
  }

  function drawLineSeries(ctx, points, xForIdx, yForVal, color, lineWidth = 2, dashed = false) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    points.forEach((val, idx) => {
      if (val === null || val === undefined || Number.isNaN(val)) {
        started = false;
        return;
      }
      const x = xForIdx(idx);
      const y = yForVal(val);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();
    ctx.restore();
  }

  function drawStockForecastChart(canvas, historical, forecasts) {
    attachTooltipListeners(canvas);
    if (!historical || !historical.length) {
      drawEmptyState(canvas, "No historical stock data available", 320);
      return;
    }
    const { ctx, width, height } = setupCanvas(canvas, 320);
    const pad = { top: 30, right: 20, bottom: 36, left: 64 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const totalLen = historical.length + forecasts.length;
    const allVals = [];
    historical.forEach((h) => {
      allVals.push(h.close);
      if (h.ma_5) allVals.push(h.ma_5);
      if (h.ma_20) allVals.push(h.ma_20);
    });
    forecasts.forEach((f) => {
      allVals.push(f.predicted_close, f.lower_bound, f.upper_bound);
    });

    const minVal = Math.min(...allVals) * 0.985;
    const maxVal = Math.max(...allVals) * 1.015;
    drawGridAndYAxis(ctx, pad, plotW, plotH, minVal, maxVal, 5);

    const xForIdx = (i) => pad.left + (i / Math.max(1, totalLen - 1)) * plotW;
    const yForVal = (v) => pad.top + plotH - ((v - minVal) / (maxVal - minVal || 1)) * plotH;

    // Historical / forecast boundary
    const splitX = xForIdx(historical.length - 1);
    ctx.save();
    ctx.strokeStyle = PALETTE.splitLine;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(splitX, pad.top);
    ctx.lineTo(splitX, pad.top + plotH);
    ctx.stroke();
    ctx.restore();

    // Empirical uncertainty band
    if (forecasts.length > 0) {
      const lastHist = historical[historical.length - 1].close;
      ctx.save();
      ctx.fillStyle = PALETTE.forecastBand;
      ctx.beginPath();
      ctx.moveTo(xForIdx(historical.length - 1), yForVal(lastHist));
      forecasts.forEach((f, idx) => {
        ctx.lineTo(xForIdx(historical.length + idx), yForVal(f.upper_bound));
      });
      for (let idx = forecasts.length - 1; idx >= 0; idx--) {
        ctx.lineTo(xForIdx(historical.length + idx), yForVal(forecasts[idx].lower_bound));
      }
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    drawLineSeries(ctx, historical.map((h) => h.ma_20), xForIdx, yForVal, PALETTE.ma20, 1.5, false);
    drawLineSeries(ctx, historical.map((h) => h.ma_5), xForIdx, yForVal, PALETTE.ma5, 1.5, false);
    drawLineSeries(ctx, historical.map((h) => h.close), xForIdx, yForVal, PALETTE.primary, 2.2, false);

    const fcPoints = new Array(historical.length - 1).fill(null);
    fcPoints.push(historical[historical.length - 1].close);
    forecasts.forEach((f) => fcPoints.push(f.predicted_close));
    drawLineSeries(ctx, fcPoints, xForIdx, yForVal, PALETTE.forecast, 2.5, true);

    const hits = [];
    historical.forEach((h, idx) => {
      hits.push({
        type: "point",
        x: xForIdx(idx),
        y: yForVal(h.close),
        text: `${h.date} | Close: ₹${h.close.toLocaleString("en-IN")}`,
      });
    });

    ctx.fillStyle = PALETTE.forecast;
    forecasts.forEach((f, idx) => {
      const x = xForIdx(historical.length + idx);
      const y = yForVal(f.predicted_close);
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fill();
      hits.push({
        type: "point",
        x,
        y,
        text: `Session +${f.step} (${f.date}): ₹${f.predicted_close.toLocaleString("en-IN")} [${f.lower_bound}–${f.upper_bound}]`,
      });
    });

    hitRegistry.set(canvas, hits);

    const dates = [...historical.map((h) => h.date), ...forecasts.map((f) => f.date)];
    ctx.fillStyle = PALETTE.axisText;
    ctx.font = "11px sans-serif";
    ctx.textBaseline = "top";
    [0, Math.floor(historical.length / 2), historical.length - 1, totalLen - 1].forEach((idx) => {
      if (dates[idx]) {
        ctx.textAlign = idx === 0 ? "left" : idx === totalLen - 1 ? "right" : "center";
        ctx.fillText(dates[idx], xForIdx(idx), pad.top + plotH + 10);
      }
    });

    const legend = [
      { label: "Historical Close", color: PALETTE.primary },
      { label: "MA(5)", color: PALETTE.ma5 },
      { label: "MA(20)", color: PALETTE.ma20 },
      { label: "Forecast (±1.28σ√h)", color: PALETTE.forecast },
    ];
    let lx = pad.left;
    legend.forEach((item) => {
      ctx.fillStyle = item.color;
      ctx.fillRect(lx, 9, 12, 3);
      ctx.fillStyle = PALETTE.valueText;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(item.label, lx + 16, 11);
      lx += ctx.measureText(item.label).width + 32;
    });
  }

  function drawBacktestChart(canvas, backtest) {
    attachTooltipListeners(canvas);
    if (!backtest || !backtest.length) {
      drawEmptyState(canvas, "No backtest series available", 250);
      return;
    }
    const { ctx, width, height } = setupCanvas(canvas, 250);
    const pad = { top: 28, right: 16, bottom: 32, left: 60 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const vals = backtest.flatMap((d) => [d.actual, d.predicted]);
    const minVal = Math.min(...vals) * 0.985;
    const maxVal = Math.max(...vals) * 1.015;
    drawGridAndYAxis(ctx, pad, plotW, plotH, minVal, maxVal, 4);

    const xForIdx = (i) => pad.left + (i / Math.max(1, backtest.length - 1)) * plotW;
    const yForVal = (v) => pad.top + plotH - ((v - minVal) / (maxVal - minVal || 1)) * plotH;

    drawLineSeries(ctx, backtest.map((d) => d.actual), xForIdx, yForVal, PALETTE.primary, 2, false);
    drawLineSeries(ctx, backtest.map((d) => d.predicted), xForIdx, yForVal, PALETTE.forecast, 2, true);

    const hits = backtest.map((d, idx) => ({
      type: "point",
      x: xForIdx(idx),
      y: yForVal(d.actual),
      text: `${d.date} | Actual: ₹${d.actual} | Pred: ₹${d.predicted}`,
    }));
    hitRegistry.set(canvas, hits);

    ctx.fillStyle = PALETTE.axisText;
    ctx.font = "11px sans-serif";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(backtest[0].date, pad.left, pad.top + plotH + 8);
    ctx.textAlign = "right";
    ctx.fillText(backtest[backtest.length - 1].date, pad.left + plotW, pad.top + plotH + 8);

    ctx.fillStyle = PALETTE.primary;
    ctx.fillRect(pad.left, 9, 12, 3);
    ctx.fillStyle = PALETTE.valueText;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("Actual", pad.left + 16, 11);

    ctx.fillStyle = PALETTE.forecast;
    ctx.fillRect(pad.left + 74, 9, 12, 3);
    ctx.fillStyle = PALETTE.valueText;
    ctx.fillText("Predicted", pad.left + 90, 11);
  }

  function drawScatterChart(canvas, points) {
    attachTooltipListeners(canvas);
    if (!points || !points.length) {
      drawEmptyState(canvas, "No evaluation sample available", 260);
      return;
    }
    const { ctx, width, height } = setupCanvas(canvas, 260);
    const pad = { top: 18, right: 20, bottom: 34, left: 60 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const allVals = points.flatMap((p) => [p.actual, p.predicted]);
    const minVal = Math.min(...allVals) * 0.9;
    const maxVal = Math.max(...allVals) * 1.05;
    drawGridAndYAxis(ctx, pad, plotW, plotH, minVal, maxVal, 4);

    const xForVal = (v) => pad.left + ((v - minVal) / (maxVal - minVal || 1)) * plotW;
    const yForVal = (v) => pad.top + plotH - ((v - minVal) / (maxVal - minVal || 1)) * plotH;

    ctx.save();
    ctx.strokeStyle = PALETTE.forecast;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(xForVal(minVal), yForVal(minVal));
    ctx.lineTo(xForVal(maxVal), yForVal(maxVal));
    ctx.stroke();
    ctx.restore();

    const hits = [];
    ctx.fillStyle = "rgba(29, 78, 216, 0.72)";
    points.forEach((p) => {
      const x = xForVal(p.actual);
      const y = yForVal(p.predicted);
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
      hits.push({
        type: "point",
        x,
        y,
        text: `${p.location} | Actual: ${formatCompact(p.actual)} | Pred: ${formatCompact(p.predicted)}`,
      });
    });
    hitRegistry.set(canvas, hits);

    ctx.fillStyle = PALETTE.axisText;
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Actual Price (INR)", pad.left + plotW / 2, pad.top + plotH + 10);
  }

  return {
    drawBarChart,
    drawHorizontalBarChart,
    drawStockForecastChart,
    drawBacktestChart,
    drawScatterChart,
  };
})();
