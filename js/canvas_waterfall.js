/**
 * js/canvas_waterfall.js
 * High-DPI Per-Species Linear Log-Odds Attribution Waterfall Chart.
 * Renders exact positive (terracotta) and negative (sage) contributions + genetic operon tags.
 */

import { formatSpeciesName } from "./ml_runtime.js";

export function createWaterfallChart(canvasEl, tooltipEl) {
  let currentPrediction = null;
  let currentDisease = "CRC";
  let currentLang = "tr";
  let hitBoxes = [];
  let rafId = null;

  function scheduleRender() {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(render);
  }

  const ro = new ResizeObserver(() => scheduleRender());
  ro.observe(canvasEl.parentElement);

  function render() {
    rafId = null;
    const rect = canvasEl.parentElement.getBoundingClientRect();
    if (rect.width < 40 || rect.height < 40) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvasEl.width = Math.round(rect.width * dpr);
    canvasEl.height = Math.round(rect.height * dpr);
    const ctx = canvasEl.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#FCFBF9";
    ctx.fillRect(0, 0, W, H);

    hitBoxes = [];
    if (!currentPrediction || !currentPrediction.topContribs || currentPrediction.topContribs.length === 0) {
      ctx.fillStyle = "#78716C";
      ctx.font = "13px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("...", W / 2, H / 2);
      return;
    }

    const items = currentPrediction.topContribs.slice(0, 10);
    const padL = Math.min(200, Math.max(132, W * 0.34));
    const padR = 72;
    const padT = 32;
    const padB = 34;
    const plotW = Math.max(80, W - padL - padR);
    const plotH = Math.max(80, H - padT - padB);

    const maxAbs = Math.max(0.35, ...items.map((d) => Math.abs(d.delta_logit))) * 1.15;
    const zeroX = padL + plotW * 0.5;
    const scaleX = (plotW * 0.48) / maxAbs;

    // Header legend
    ctx.font = "600 11px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillStyle = "#15803D";
    ctx.fillText(currentLang === "tr" ? "← Koruyucu (-log-odds)" : "← Protective (-log-odds)", padL, 18);
    ctx.textAlign = "right";
    ctx.fillStyle = "#B93815";
    ctx.fillText(currentLang === "tr" ? "Risk Artırıcı (+log-odds) →" : "Risk-Elevating (+log-odds) →", W - padR, 18);

    // Subtle vertical grid lines
    const ticks = [-maxAbs * 0.75, 0, maxAbs * 0.75];
    for (const tv of ticks) {
      const x = zeroX + tv * scaleX;
      ctx.strokeStyle = tv === 0 ? "#B8B0A4" : "#EAE4DB";
      ctx.lineWidth = tv === 0 ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
    }

    const rowH = plotH / items.length;
    const barH = Math.min(20, rowH * 0.62);

    items.forEach((d, idx) => {
      const cy = padT + idx * rowH + rowH * 0.5;
      const isRisk = d.delta_logit >= 0;
      const barLen = Math.max(2, Math.abs(d.delta_logit) * scaleX);
      const bx = isRisk ? zeroX : zeroX - barLen;
      const by = cy - barH * 0.5;

      // Subtle zebra strip
      if (idx % 2 === 0) {
        ctx.fillStyle = "rgba(235, 229, 220, 0.28)";
        ctx.fillRect(8, padT + idx * rowH, W - 16, rowH);
      }

      // Species label on left
      ctx.fillStyle = "#1C1917";
      ctx.font = "italic 500 12px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "right";
      let label = formatSpeciesName(d.species, W < 520);
      if (label.length > 26) label = label.slice(0, 24) + "…";
      ctx.fillText(label, padL - 10, cy + (d.operons.length ? -1 : 4));

      // Operon micro-tag if carrier
      if (d.operons.length > 0) {
        ctx.fillStyle = "#6D28D9";
        ctx.font = "600 9.5px 'JetBrains Mono', monospace";
        const opStr = d.operons.slice(0, 2).join(" · ");
        ctx.fillText(opStr.length > 24 ? opStr.slice(0, 22) + "…" : opStr, padL - 10, cy + 10);
      }

      // Bar
      ctx.fillStyle = isRisk ? "#B93815" : "#15803D";
      ctx.beginPath();
      ctx.roundRect(bx, by, barLen, barH, 4);
      ctx.fill();

      // Exact value label
      ctx.fillStyle = isRisk ? "#992A0D" : "#116631";
      ctx.font = "600 11px 'JetBrains Mono', monospace";
      const valText = `${isRisk ? "+" : ""}${d.delta_logit.toFixed(2)}`;
      if (isRisk) {
        ctx.textAlign = "left";
        ctx.fillText(valText, bx + barLen + 6, cy + 4);
      } else {
        ctx.textAlign = "right";
        ctx.fillText(valText, bx - 6, cy + 4);
      }

      hitBoxes.push({
        x: 8,
        y: padT + idx * rowH,
        w: W - 16,
        h: rowH,
        data: d,
      });
    });

    // Footer summary bar: exact intercept + sum = logit -> prob
    ctx.fillStyle = "#57534E";
    ctx.font = "500 11px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    const footerTxt =
      currentLang === "tr"
        ? `${currentDisease} Modeli · Sabit=${currentPrediction.intercept.toFixed(2)} · Toplam Logit=${currentPrediction.logit.toFixed(2)} → P=${(currentPrediction.probability * 100).toFixed(1)}%`
        : `${currentDisease} Model · Intercept=${currentPrediction.intercept.toFixed(2)} · Total Logit=${currentPrediction.logit.toFixed(2)} → P=${(currentPrediction.probability * 100).toFixed(1)}%`;
    ctx.fillText(footerTxt, W / 2, H - 11);
  }

  canvasEl.addEventListener("mousemove", (e) => {
    const rect = canvasEl.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = hitBoxes.find((b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
    if (!hit) {
      tooltipEl.classList.remove("visible");
      return;
    }
    const d = hit.data;
    const opLine = d.operons.length
      ? `<br><span style="color:#C4B5FD">Operon: ${d.operons.join(", ")}</span>`
      : "";
    tooltipEl.innerHTML = `
      <strong><em>${formatSpeciesName(d.species)}</em></strong><br>
      ${currentLang === "tr" ? "Bolluk" : "Abundance"}: <strong>${d.abundance_pct.toFixed(3)}%</strong><br>
      CLR z-skor: ${d.z.toFixed(2)} × w=${d.weight.toFixed(3)}<br>
      Δ Log-Odds: <strong style="color:${d.delta_logit >= 0 ? "#FCA5A5" : "#86EFAC"}">${d.delta_logit >= 0 ? "+" : ""}${d.delta_logit.toFixed(3)}</strong>
      ${opLine}
    `;
    tooltipEl.style.left = `${Math.min(rect.width - 230, Math.max(10, mx + 14))}px`;
    tooltipEl.style.top = `${Math.max(8, my - 24)}px`;
    tooltipEl.classList.add("visible");
  });

  canvasEl.addEventListener("mouseleave", () => {
    tooltipEl.classList.remove("visible");
  });

  return {
    update(prediction, diseaseKey, lang) {
      currentPrediction = prediction;
      currentDisease = diseaseKey;
      currentLang = lang;
      scheduleRender();
    },
    resize: scheduleRender,
  };
}
