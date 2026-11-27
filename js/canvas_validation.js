/**
 * js/canvas_validation.js
 * Dual Publication-Grade Validation Canvas:
 *   Left Panel : Out-of-Fold ROC Curves (Track A Species CLR vs Track B 288,347 RefSeq Marker Genes + FOBT on CRC)
 *   Right Panel: Calibration / Reliability Diagram (Predicted Probability vs Observed Rate + Brier & ECE)
 */

export function createValidationChart(canvasEl) {
  let diseaseObj = null;
  let diseaseKey = "CRC";
  let currentLang = "tr";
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
    if (rect.width < 80 || rect.height < 80) return;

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

    if (!diseaseObj) return;

    const split = W >= 620;
    const panelW = split ? (W - 36) / 2 : W - 24;
    const leftBox = { x: 12, y: 12, w: panelW, h: H - 24 };
    const rightBox = { x: 24 + panelW, y: 12, w: panelW, h: H - 24 };

    drawRocPanel(ctx, leftBox);
    if (split) {
      drawCalibrationPanel(ctx, rightBox);
    }
  }

  function drawPanelFrame(ctx, box, title, xLabel, yLabel) {
    const pL = box.x + 48;
    const pR = box.x + box.w - 18;
    const pT = box.y + 34;
    const pB = box.y + box.h - 40;
    const pw = Math.max(40, pR - pL);
    const ph = Math.max(40, pB - pT);

    // Title
    ctx.fillStyle = "#1C1917";
    ctx.font = "600 13px 'Fraunces', Georgia, serif";
    ctx.textAlign = "left";
    ctx.fillText(title, pL, box.y + 20);

    // Grid & ticks
    ctx.strokeStyle = "#ECE6DC";
    ctx.lineWidth = 1;
    ctx.font = "500 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#78716C";
    for (let i = 0; i <= 4; i++) {
      const frac = i * 0.25;
      const gx = pL + frac * pw;
      const gy = pB - frac * ph;
      ctx.beginPath();
      ctx.moveTo(gx, pT);
      ctx.lineTo(gx, pB);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pL, gy);
      ctx.lineTo(pR, gy);
      ctx.stroke();

      ctx.textAlign = "center";
      ctx.fillText(frac.toFixed(2), gx, pB + 14);
      ctx.textAlign = "right";
      ctx.fillText(frac.toFixed(2), pL - 7, gy + 3);
    }

    // Diagonal reference
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#B8AFA2";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pL, pB);
    ctx.lineTo(pR, pT);
    ctx.stroke();
    ctx.restore();

    // Axes border
    ctx.strokeStyle = "#CFC7BA";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(pL, pT, pw, ph);

    // Axis labels
    ctx.fillStyle = "#57534E";
    ctx.font = "500 10.5px 'Plus Jakarta Sans', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(xLabel, pL + pw * 0.5, pB + 30);

    ctx.save();
    ctx.translate(box.x + 13, pT + ph * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    return { pL, pT, pw, ph, pB, pR };
  }

  function drawRocPanel(ctx, box) {
    const title =
      currentLang === "tr"
        ? `OOF ROC Eğrisi · ${diseaseKey}`
        : `Out-of-Fold ROC Curve · ${diseaseKey}`;
    const frame = drawPanelFrame(
      ctx,
      box,
      title,
      currentLang === "tr" ? "Yanlış Pozitif Oranı (1 - Özgüllük)" : "False Positive Rate (1 - Specificity)",
      currentLang === "tr" ? "Duyarlılık (TPR)" : "True Positive Rate (Sensitivity)"
    );

    const plotCurve = (pts, color, width = 2.4, dashed = false) => {
      if (!pts || pts.length < 2) return;
      ctx.save();
      if (dashed) ctx.setLineDash([6, 4]);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      pts.forEach((pt, idx) => {
        const x = frame.pL + pt.fpr * frame.pw;
        const y = frame.pB - pt.tpr * frame.ph;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    const sp = diseaseObj.species_cv;
    const mk = diseaseObj.marker_cv;

    // Soft area under Track A
    if (sp && sp.roc_curve && sp.roc_curve.length > 1) {
      ctx.save();
      ctx.fillStyle = "rgba(27, 67, 50, 0.08)";
      ctx.beginPath();
      ctx.moveTo(frame.pL, frame.pB);
      sp.roc_curve.forEach((pt) => {
        ctx.lineTo(frame.pL + pt.fpr * frame.pw, frame.pB - pt.tpr * frame.ph);
      });
      ctx.lineTo(frame.pR, frame.pB);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    if (mk && mk.marker_roc_curve) {
      plotCurve(mk.marker_roc_curve, "#6D28D9", 2.2, true);
    }
    if (sp && sp.roc_curve) {
      plotCurve(sp.roc_curve, "#1B4332", 2.7, false);
    }

    // Legend box inside lower-right
    const lines = [
      {
        color: "#1B4332",
        dashed: false,
        text: `${currentLang === "tr" ? "Tür CLR" : "Species CLR"}: ${sp.oof_auc.toFixed(3)} [${sp.oof_auc_ci95[0]}–${sp.oof_auc_ci95[1]}]`,
      },
      {
        color: "#6D28D9",
        dashed: true,
        text: `${currentLang === "tr" ? "RefSeq Gen" : "RefSeq Genes"}: ${mk.marker_oof_auc.toFixed(3)} [${mk.marker_oof_ci95[0]}–${mk.marker_oof_ci95[1]}]`,
      },
    ];
    if (diseaseKey === "CRC" && diseaseObj.early_stage) {
      lines.push({
        color: "#B93815",
        dashed: false,
        text: `FOBT (${diseaseObj.early_stage.fobt_all_auc.toFixed(3)}) · Combo (${diseaseObj.early_stage.combo_all_auc.toFixed(3)})`,
      });
    }

    const legW = Math.min(frame.pw - 12, 232);
    const legH = lines.length * 18 + 12;
    const lx = frame.pR - legW - 6;
    const ly = frame.pB - legH - 6;

    ctx.fillStyle = "rgba(255, 255, 255, 0.93)";
    ctx.strokeStyle = "#E4DDD2";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(lx, ly, legW, legH, 7);
    ctx.fill();
    ctx.stroke();

    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    lines.forEach((ln, i) => {
      const y = ly + 15 + i * 18;
      ctx.save();
      ctx.strokeStyle = ln.color;
      ctx.lineWidth = 2.4;
      if (ln.dashed) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(lx + 8, y - 3);
      ctx.lineTo(lx + 24, y - 3);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "#1C1917";
      ctx.fillText(ln.text, lx + 30, y);
    });
  }

  function drawCalibrationPanel(ctx, box) {
    const title =
      currentLang === "tr"
        ? `Kalibrasyon (Güvenilirlik) · ${diseaseKey}`
        : `Calibration (Reliability) · ${diseaseKey}`;
    const frame = drawPanelFrame(
      ctx,
      box,
      title,
      currentLang === "tr" ? "Tahmin Edilen Olasılık (Bin Ort.)" : "Mean Predicted Probability",
      currentLang === "tr" ? "Gözlenen Vaka Oranı" : "Observed Event Rate"
    );

    const sp = diseaseObj.species_cv;
    const bins = sp.calibration_bins || [];
    if (bins.length > 0) {
      // Connect points
      ctx.strokeStyle = "#B93815";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      bins.forEach((b, i) => {
        const x = frame.pL + b.mean_pred * frame.pw;
        const y = frame.pB - b.obs_rate * frame.ph;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Points scaled by bin sample size
      bins.forEach((b) => {
        const x = frame.pL + b.mean_pred * frame.pw;
        const y = frame.pB - b.obs_rate * frame.ph;
        const r = Math.max(4.5, Math.min(10, Math.sqrt(b.n) * 1.15));
        ctx.fillStyle = "#FFFFFF";
        ctx.strokeStyle = "#B93815";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#57534E";
        ctx.font = "600 9.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        const labelY = y - r - 6 < frame.pT + 12 ? y + r + 12 : y - r - 6;
        ctx.fillText(`n=${b.n}`, x, labelY);
      });
    }

    // Metrics badge placed cleanly in lower-right (away from high-probability calibration dots)
    const badgeW = 168;
    const badgeH = 44;
    const bx = frame.pR - badgeW - 6;
    const by = frame.pB - badgeH - 6;
    ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
    ctx.strokeStyle = "#E4DDD2";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, badgeW, badgeH, 7);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#1C1917";
    ctx.font = "600 10.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText(`Brier Score : ${sp.oof_brier.toFixed(4)}`, bx + 10, by + 18);
    ctx.fillText(`ECE (5-bin) : ${sp.oof_ece.toFixed(4)}`, bx + 10, by + 35);
  }

  return {
    update(dObj, key, lang) {
      diseaseObj = dObj;
      diseaseKey = key;
      currentLang = lang;
      scheduleRender();
    },
    resize: scheduleRender,
  };
}
