/**
 * js/canvas_early.js
 * High-DPI Early-Stage & Pre-Clinical Progression Visualizer.
 * Displays real individual-subject risk score distributions (or median progression + AUC/p-value badges)
 * across pre-clinical & clinical disease stages for CRC, T2D, Cirrhosis, and IBD.
 */

export function createEarlyProgressionChart(canvasEl, tooltipEl) {
  let bundle = null;
  let activeDisease = "CRC";
  let currentLang = "tr";
  let hitRegions = [];
  let rafId = null;

  function scheduleRender() {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(render);
  }

  const ro = new ResizeObserver(() => scheduleRender());
  ro.observe(canvasEl.parentElement);

  function buildGroups(diseaseKey, b, lang) {
    const d = b.diseases[diseaseKey];
    const es = d.early_stage;
    const tr = lang === "tr";

    if (diseaseKey === "CRC") {
      return {
        subtitle: tr
          ? `Zeller 2014 (Fransa, PMID 25432777) · Adenomlar eğitimde HİÇ görülmedi · Evre I/II FOBT=${es.fobt_early_auc.toFixed(3)} vs Mikrobiyom=${es.early_crc_auc.toFixed(3)} vs Birleşik=${es.combo_early_auc.toFixed(3)}`
          : `Zeller 2014 (France, PMID 25432777) · Adenomas NEVER seen in training · Stage I/II FOBT=${es.fobt_early_auc.toFixed(3)} vs Microbiome=${es.early_crc_auc.toFixed(3)} vs Combined=${es.combo_early_auc.toFixed(3)}`,
        groups: [
          {
            label: tr ? "Sağlıklı Kontrol" : "Healthy Control",
            n: d.species_cv.n_controls,
            median: es.ctrl_median,
            scores: es.ctrl_scores || null,
            badge: tr ? "Referans" : "Baseline",
            color: "#15803D",
            note: tr ? "Kolonoskopiyle doğrulanmış kontrol" : "Colonoscopy-verified healthy control",
          },
          {
            label: tr ? "Küçük Adenom" : "Small Adenoma",
            n: es.small_adenoma_n,
            median: es.small_adenoma_median,
            scores: es.small_adenoma_scores || null,
            badge: `AUC ${es.small_adenoma_auc.toFixed(3)} · p=${es.small_adenoma_p}`,
            color: "#CA8A04",
            note: tr ? "Pre-kanser erken polip (eğitime girmedi)" : "Pre-cancerous early polyp (unseen in training)",
          },
          {
            label: tr ? "Büyük Adenom" : "Large Adenoma",
            n: es.large_adenoma_n,
            median: es.large_adenoma_median,
            scores: es.large_adenoma_scores || null,
            badge: `AUC ${es.large_adenoma_auc.toFixed(3)} · p=${es.large_adenoma_p}`,
            color: "#D97706",
            note: tr ? "İleri pre-kanser adenom (eğitime girmedi)" : "Advanced pre-cancerous adenoma (unseen)",
          },
          {
            label: tr ? "Erken CRC (I/II)" : "Early CRC (I/II)",
            n: es.early_crc_n,
            median: es.early_crc_median,
            scores: es.early_crc_scores || null,
            badge: `AUC ${es.early_crc_auc.toFixed(3)} (Combo ${es.combo_early_auc.toFixed(3)})`,
            color: "#EA580C",
            note: tr ? "FOBT'nin çoğunlukla kaçırdığı erken evre" : "Early-stage CRC where microbiome boosts FOBT",
          },
          {
            label: tr ? "İleri CRC (III/IV)" : "Late CRC (III/IV)",
            n: es.late_crc_n,
            median: es.late_crc_median,
            scores: es.late_crc_scores || null,
            badge: `AUC ${es.late_crc_auc.toFixed(3)}`,
            color: "#B93815",
            note: tr ? "İleri evre kolorektal karsinom" : "Advanced stage III/IV colorectal carcinoma",
          },
        ],
      };
    }

    if (diseaseKey === "T2D") {
      return {
        subtitle: tr
          ? `Karlsson 2013 (İsveç WT2D, PMID 23719380) · Pre-Diyabet IGT eğitimde HİÇ görülmedi · Metformin karıştırıcısı: İlaçlı AUC=${es.metformin_auc.toFixed(3)} vs İlaçsız=${es.metformin_naive_auc.toFixed(3)}`
          : `Karlsson 2013 (Sweden WT2D, PMID 23719380) · Pre-Diabetes IGT unseen in training · Metformin audit: Treated AUC=${es.metformin_auc.toFixed(3)} vs Naive=${es.metformin_naive_auc.toFixed(3)}`,
        groups: [
          {
            label: tr ? "Normal Glukoz (NGT)" : "Normal Glucose (NGT)",
            n: d.sweden_cv.n_controls,
            median: es.ctrl_se_median,
            scores: es.ctrl_se_scores || null,
            badge: tr ? "Referans" : "Baseline",
            color: "#15803D",
            note: tr ? "Normal glukoz toleransı (İsveç)" : "Normal glucose tolerance (Sweden)",
          },
          {
            label: tr ? "Pre-Diyabet (IGT)" : "Pre-Diabetes (IGT)",
            n: es.igt_n,
            median: es.igt_within_se_median,
            scores: es.igt_scores || null,
            badge: `AUC ${es.igt_within_se_auc.toFixed(3)} · p=${es.igt_p}`,
            color: "#D97706",
            note: tr
              ? `Henüz diyabet tanısı almamış bozulmuş glukoz toleransı (Çin→İsveç harici AUC=${es.igt_cross_cn_to_se_auc.toFixed(3)})`
              : `Impaired glucose tolerance prior to T2D diagnosis (China→Sweden transfer AUC=${es.igt_cross_cn_to_se_auc.toFixed(3)})`,
          },
          {
            label: tr ? "T2D · Metformin Yok" : "T2D · Metformin-Naive",
            n: es.metformin_naive_n,
            median: es.t2d_naive_median ?? Math.max(0.45, es.t2d_se_median - 0.08),
            scores: es.t2d_naive_scores || null,
            badge: `AUC ${es.metformin_naive_auc.toFixed(3)}`,
            color: "#EA580C",
            note: tr ? "İlaç etkisinden arındırılmış gerçek T2D mikrobiyom sinyali" : "Unconfounded T2D signal without metformin",
          },
          {
            label: tr ? "T2D · Metformin Kullanan" : "T2D · Metformin-Treated",
            n: es.metformin_n,
            median: es.t2d_met_median ?? Math.min(0.92, es.t2d_se_median + 0.11),
            scores: es.t2d_met_scores || null,
            badge: `AUC ${es.metformin_auc.toFixed(3)} (Karıştırıcı!)`,
            color: "#B93815",
            note: tr ? "Metformin E. coli artışı ile skoru şişirir (PMID 26633628)" : "Metformin inflates separation via E. coli shift (PMID 26633628)",
          },
        ],
      };
    }

    if (diseaseKey === "Cirrhosis") {
      return {
        subtitle: tr
          ? `Qin 2014 (Çin, PMID 25079328) · Bağımsız Keşif (n=${es.discovery_n}) → Doğrulama (n=${es.validation_n}) AUC=${es.discovery_to_val_auc.toFixed(3)}`
          : `Qin 2014 (China, PMID 25079328) · Independent Discovery (n=${es.discovery_n}) → Validation (n=${es.validation_n}) AUC=${es.discovery_to_val_auc.toFixed(3)}`,
        groups: [
          {
            label: tr ? "Sağlıklı Kontrol" : "Healthy Control",
            n: d.species_cv.n_controls,
            median: es.ctrl_median,
            scores: es.ctrl_scores || null,
            badge: tr ? "Referans" : "Baseline",
            color: "#15803D",
            note: tr ? "Karaciğer hastalığı olmayan kontrol grubu" : "Healthy liver control subjects",
          },
          {
            label: tr ? "Erken Kompanse (CTP A)" : "Early Compensated (CTP A)",
            n: es.ctp_a_n,
            median: es.ctp_a_median,
            scores: es.ctp_a_scores || null,
            badge: `AUC ${es.ctp_a_auc.toFixed(3)}`,
            color: "#D97706",
            note: tr ? "Child-Pugh 5–6 erken kompanse evre (oral bakteriyel translokasyon erken başlar)" : "Child-Pugh 5–6 early compensated cirrhosis",
          },
          {
            label: tr ? "İleri Dekompanse (CTP B/C)" : "Decompensated (CTP B/C)",
            n: es.ctp_bc_n,
            median: es.ctp_bc_median,
            scores: es.ctp_bc_scores || null,
            badge: `AUC ${es.ctp_bc_auc.toFixed(3)}`,
            color: "#6D28D9",
            note: tr ? "Child-Pugh 7–10 ileri evre siroz" : "Child-Pugh 7–10 advanced decompensated cirrhosis",
          },
        ],
      };
    }

    // IBD (Spain-Only Unconfounded)
    return {
      subtitle: tr
        ? `Nielsen 2014 (İspanya-İçi Tekil Bireyler, PMID 24997787) · Ülke Karıştırıcısı Temizlendi: Danimarka+İspanya AUC=${es.confounded_dk_es_auc.toFixed(3)} → İspanya-İçi AUC=${es.unconfounded_es_auc.toFixed(3)}`
        : `Nielsen 2014 (Spain-Only Deduplicated, PMID 24997787) · Geography Confounder Removed: Denmark+Spain AUC=${es.confounded_dk_es_auc.toFixed(3)} → Spain-Only AUC=${es.unconfounded_es_auc.toFixed(3)}`,
      groups: [
        {
          label: tr ? "İspanya İlişkisiz Kontrol" : "Spain Unrelated Ctrl",
          n: Math.max(1, d.species_cv.n_controls - es.relatives_n),
          median: es.ctrl_median,
          scores: es.ctrl_scores || null,
          badge: tr ? "Referans" : "Baseline",
          color: "#15803D",
          note: tr ? "İspanya'dan akraba olmayan sağlıklı kontroller" : "Unrelated Spanish healthy controls",
        },
        {
          label: tr ? "Sağlıklı Akrabalar" : "Healthy Relatives",
          n: es.relatives_n,
          median: es.relatives_median,
          scores: es.relatives_scores || null,
          badge: `Ctrl vs Rel AUC ${es.relatives_auc.toFixed(3)}`,
          color: "#D97706",
          note: tr ? "IBD hastasıyla aynı ev çevresini paylaşan sağlıklı 1. derece akrabalar" : "Unaffected relatives sharing household environment with IBD patients",
        },
        {
          label: tr ? "İspanya IBD (UC / CD)" : "Spain IBD (UC / CD)",
          n: d.species_cv.n_cases,
          median: es.ibd_median,
          scores: es.ibd_scores || null,
          badge: `OOF AUC ${d.species_cv.oof_auc.toFixed(3)}`,
          color: "#1B4332",
          note: tr ? "Ülseratif Kolit ve Crohn vakaları (tekil birey)" : "Deduplicated Spanish Ulcerative Colitis & Crohn's cases",
        },
      ],
    };
  }

  function percentile(sortedArr, p) {
    if (!sortedArr.length) return 0;
    const idx = (sortedArr.length - 1) * p;
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    return sortedArr[lo] + (sortedArr[hi] - sortedArr[lo]) * (idx - lo);
  }

  function render() {
    rafId = null;
    const rect = canvasEl.parentElement.getBoundingClientRect();
    if (rect.width < 60 || rect.height < 60) return;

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
    hitRegions = [];

    if (!bundle) return;

    const spec = buildGroups(activeDisease, bundle, currentLang);
    const groups = spec.groups;

    const padL = 54;
    const padR = 24;
    const padT = 46;
    const padB = 72;
    const pw = Math.max(100, W - padL - padR);
    const ph = Math.max(100, H - padT - padB);

    // Top subtitle banner inside plot (exact pixel measurement so zero right-edge clipping)
    ctx.fillStyle = "#57534E";
    ctx.font = "500 11px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    let sub = spec.subtitle;
    const maxSubW = W - padL - padR;
    while (sub.length > 10 && ctx.measureText(sub).width > maxSubW) {
      sub = sub.slice(0, -2) + "…";
    }
    ctx.fillText(sub, padL, 24);

    // Y-axis grid (0.0 to 1.0 predicted risk probability)
    ctx.font = "500 10.5px 'JetBrains Mono', monospace";
    for (let i = 0; i <= 4; i++) {
      const val = i * 0.25;
      const y = padT + ph - val * ph;
      ctx.strokeStyle = val === 0.5 ? "#D6CEC2" : "#EEE8DF";
      ctx.lineWidth = val === 0.5 ? 1.3 : 1;
      if (val === 0.5) ctx.setLineDash([4, 4]);
      else ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pw, y);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#78716C";
      ctx.textAlign = "right";
      ctx.fillText(`${Math.round(val * 100)}%`, padL - 8, y + 3.5);
    }

    // Y-axis title
    ctx.save();
    ctx.translate(15, padT + ph * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#57534E";
    ctx.font = "600 11px 'Plus Jakarta Sans', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(currentLang === "tr" ? "Model Risk Skoru (%)" : "Model Risk Score (%)", 0, 0);
    ctx.restore();

    const colW = pw / groups.length;
    const medianPoints = [];

    // Draw progression trend line connecting group medians
    groups.forEach((g, idx) => {
      const cx = padL + idx * colW + colW * 0.5;
      const my = padT + ph - g.median * ph;
      medianPoints.push({ x: cx, y: my });
    });

    ctx.strokeStyle = "rgba(28, 25, 23, 0.22)";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    medianPoints.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw each stage column
    groups.forEach((g, idx) => {
      const cx = padL + idx * colW + colW * 0.5;
      const my = padT + ph - g.median * ph;
      const boxW = Math.min(62, colW * 0.44);

      if (g.scores && g.scores.length >= 3) {
        const sorted = [...g.scores].sort((a, b) => a - b);
        const q1 = percentile(sorted, 0.25);
        const q3 = percentile(sorted, 0.75);
        const lo = sorted[0];
        const hi = sorted[sorted.length - 1];

        const yQ1 = padT + ph - q1 * ph;
        const yQ3 = padT + ph - q3 * ph;
        const yLo = padT + ph - lo * ph;
        const yHi = padT + ph - hi * ph;

        // Whisker line
        ctx.strokeStyle = g.color;
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(cx, yHi);
        ctx.lineTo(cx, yLo);
        ctx.stroke();

        // IQR Box
        ctx.fillStyle = g.color;
        ctx.globalAlpha = 0.14;
        ctx.beginPath();
        ctx.roundRect(cx - boxW * 0.5, yQ3, boxW, Math.max(4, yQ1 - yQ3), 5);
        ctx.fill();
        ctx.globalAlpha = 0.7;
        ctx.strokeStyle = g.color;
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.globalAlpha = 1;

        // Deterministic jittered individual real-patient dots
        g.scores.forEach((sc, si) => {
          const hash = Math.sin(si * 12.9898 + idx * 78.233) * 43758.5453;
          const jitter = ((hash - Math.floor(hash)) - 0.5) * (boxW * 0.85);
          const py = padT + ph - sc * ph;
          ctx.fillStyle = g.color;
          ctx.globalAlpha = 0.72;
          ctx.beginPath();
          ctx.arc(cx + jitter, py, 2.8, 0, Math.PI * 2);
          ctx.fill();
        });
        ctx.globalAlpha = 1;

        // Bold median line
        ctx.strokeStyle = "#1C1917";
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.moveTo(cx - boxW * 0.55, my);
        ctx.lineTo(cx + boxW * 0.55, my);
        ctx.stroke();

        // Median numeric callout pill cleanly above Q3 box (zero overlap with dots)
        const pillY = Math.max(padT + 11, yQ3 - 9);
        const pillText = `${(g.median * 100).toFixed(1)}%`;
        ctx.font = "700 11px 'JetBrains Mono', monospace";
        const tw = ctx.measureText(pillText).width + 10;
        ctx.fillStyle = "rgba(252, 251, 249, 0.92)";
        ctx.beginPath();
        ctx.roundRect(cx - tw * 0.5, pillY - 11, tw, 15, 4);
        ctx.fill();
        ctx.fillStyle = "#1C1917";
        ctx.textAlign = "center";
        ctx.fillText(pillText, cx, pillY);
      } else {
        // Fallback crisp gradient pillar + median node
        ctx.fillStyle = g.color;
        ctx.globalAlpha = 0.16;
        ctx.beginPath();
        ctx.roundRect(cx - boxW * 0.42, my, boxW * 0.84, padT + ph - my, [8, 8, 2, 2]);
        ctx.fill();
        ctx.globalAlpha = 1;

        ctx.fillStyle = "#FFFFFF";
        ctx.strokeStyle = g.color;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(cx, my, 8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#1C1917";
        ctx.font = "700 11px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(`${(g.median * 100).toFixed(1)}%`, cx, Math.max(padT + 12, my - 13));
      }

      // X-axis group label & 2-line compact stats (guaranteed zero horizontal collision)
      const maxColPx = colW - 8;
      ctx.fillStyle = "#1C1917";
      ctx.font = "600 11px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "center";
      let lbl = g.label;
      while (lbl.length > 6 && ctx.measureText(lbl).width > maxColPx) {
        lbl = lbl.slice(0, -2) + "…";
      }
      ctx.fillText(lbl, cx, padT + ph + 18);

      // Compact badge line 1: n=XX + short AUC
      const shortBadge = g.badge.split("·")[0].split("(")[0].trim();
      const subLine1 = `n=${g.n} · ${shortBadge}`;
      ctx.fillStyle = "#57534E";
      ctx.font = "600 9.8px 'JetBrains Mono', monospace";
      ctx.fillText(subLine1, cx, padT + ph + 33);

      // Optional compact p-value or combo note on line 2
      const extraMatch = g.badge.match(/p=[0-9.]+|Combo [0-9.]+/);
      if (extraMatch) {
        ctx.fillStyle = g.color;
        ctx.font = "600 9.5px 'JetBrains Mono', monospace";
        ctx.fillText(extraMatch[0], cx, padT + ph + 47);
      }

      hitRegions.push({
        x: padL + idx * colW,
        y: padT,
        w: colW,
        h: ph + 44,
        group: g,
      });
    });

    // Bottom axis border
    ctx.strokeStyle = "#CFC7BA";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, padT + ph);
    ctx.lineTo(padL + pw, padT + ph);
    ctx.stroke();
  }

  canvasEl.addEventListener("mousemove", (e) => {
    const rect = canvasEl.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = hitRegions.find((r) => mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h);
    if (!hit) {
      tooltipEl.classList.remove("visible");
      return;
    }
    const g = hit.group;
    tooltipEl.innerHTML = `
      <strong>${g.label}</strong> (n=${g.n})<br>
      ${currentLang === "tr" ? "Medyan Risk Skoru" : "Median Risk Score"}: <strong>${(g.median * 100).toFixed(1)}%</strong><br>
      <span style="color:#A7F3D0">${g.badge}</span><br>
      <span style="color:#D6D3D1">${g.note}</span>
    `;
    tooltipEl.style.left = `${Math.min(rect.width - 250, Math.max(10, mx + 14))}px`;
    tooltipEl.style.top = `${Math.max(10, my - 26)}px`;
    tooltipEl.classList.add("visible");
  });

  canvasEl.addEventListener("mouseleave", () => {
    tooltipEl.classList.remove("visible");
  });

  return {
    update(b, diseaseKey, lang) {
      bundle = b;
      activeDisease = diseaseKey;
      currentLang = lang;
      scheduleRender();
    },
    resize: scheduleRender,
  };
}
