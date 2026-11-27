/**
 * js/canvas_network.js
 * Interactive High-DPI Bipartite Mechanistic Network:
 *   Left column: 8 Verified Bacterial Genetic Operons (but/buk, fadA/fap2, bft, baiA-I, cutC/D, clbA-S, Oral-Gut, GH Mucin)
 *   Right column: 4 Host Diseases (CRC, T2D, Cirrhosis, IBD)
 */

export function createGeneticNetwork(canvasEl, onSelectOperon) {
  let operons = [];
  let selectedId = null;
  let hoveredKey = null;
  let currentLang = "tr";
  let nodes = [];
  let rafId = null;

  const DISEASES = [
    { key: "CRC", tr: "Kolorektal Kanser (CRC)", en: "Colorectal Cancer (CRC)", color: "#B93815" },
    { key: "T2D", tr: "Tip 2 Diyabet (T2D)", en: "Type 2 Diabetes (T2D)", color: "#B45309" },
    { key: "Cirrhosis", tr: "Karaciğer Sirozu", en: "Liver Cirrhosis", color: "#6D28D9" },
    { key: "IBD", tr: "İnflamatuar Bağırsak (IBD)", en: "Inflammatory Bowel (IBD)", color: "#1B4332" },
  ];

  function scheduleRender() {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(render);
  }

  const ro = new ResizeObserver(() => scheduleRender());
  ro.observe(canvasEl.parentElement);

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

    if (!operons.length) return;

    const leftBoxW = Math.min(230, W * 0.38);
    const rightBoxW = Math.min(210, W * 0.34);
    const leftX = 18;
    const rightX = W - rightBoxW - 18;
    const topPad = 36;
    const botPad = 18;
    const usableH = H - topPad - botPad;

    // Column Headers
    ctx.font = "600 10.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#78716C";
    ctx.textAlign = "left";
    ctx.fillText(currentLang === "tr" ? "BAKTERİYEL GENETİK OPERONLAR (8)" : "BACTERIAL GENETIC OPERONS (8)", leftX, 22);
    ctx.textAlign = "right";
    ctx.fillText(currentLang === "tr" ? "İLİŞKİLİ HASTALIKLAR (4)" : "LINKED HOST DISEASES (4)", W - 18, 22);

    nodes = [];
    const opStep = usableH / operons.length;
    const opH = Math.min(36, opStep - 7);
    const opCoords = new Map();

    operons.forEach((op, i) => {
      const y = topPad + i * opStep + (opStep - opH) * 0.5;
      const box = { type: "operon", id: op.operon_id, x: leftX, y, w: leftBoxW, h: opH, data: op };
      nodes.push(box);
      opCoords.set(op.operon_id, { ax: leftX + leftBoxW, ay: y + opH * 0.5, op });
    });

    const disStep = usableH / DISEASES.length;
    const disH = Math.min(54, disStep - 18);
    const disCoords = new Map();

    DISEASES.forEach((d, i) => {
      const y = topPad + i * disStep + (disStep - disH) * 0.5;
      const box = { type: "disease", id: d.key, x: rightX, y, w: rightBoxW, h: disH, data: d };
      nodes.push(box);
      disCoords.set(d.key, { ax: rightX, ay: y + disH * 0.5, d });
    });

    const activeFocus = hoveredKey || selectedId;

    // Draw Bezier edges first
    for (const op of operons) {
      const src = opCoords.get(op.operon_id);
      const isProtect = op.role === "protective";
      for (const dk of op.diseases_linked || []) {
        const dst = disCoords.get(dk);
        if (!dst) continue;
        const highlighted =
          !activeFocus || activeFocus === op.operon_id || activeFocus === dk;
        ctx.strokeStyle = highlighted
          ? isProtect
            ? "rgba(21, 128, 61, 0.78)"
            : "rgba(185, 56, 21, 0.72)"
          : "rgba(180, 173, 163, 0.22)";
        ctx.lineWidth = highlighted ? (activeFocus ? 2.6 : 1.7) : 1.1;
        const midX = (src.ax + dst.ax) * 0.5;
        ctx.beginPath();
        ctx.moveTo(src.ax, src.ay);
        ctx.bezierCurveTo(midX, src.ay, midX, dst.ay, dst.ax, dst.ay);
        ctx.stroke();
      }
    }

    // Draw Operon Boxes
    for (const n of nodes) {
      if (n.type === "operon") {
        const op = n.data;
        const isSel = selectedId === op.operon_id;
        const isHov = hoveredKey === op.operon_id;
        const isProtect = op.role === "protective";
        const linkedToHover =
          hoveredKey && DISEASES.some((d) => d.key === hoveredKey) && (op.diseases_linked || []).includes(hoveredKey);

        ctx.fillStyle = isSel
          ? isProtect
            ? "#E6F6EC"
            : "#FDECE6"
          : isHov || linkedToHover
          ? "#F6F2EA"
          : "#FFFFFF";
        ctx.strokeStyle = isSel
          ? isProtect
            ? "#15803D"
            : "#B93815"
          : isHov || linkedToHover
          ? "#57534E"
          : "#DDD6CB";
        ctx.lineWidth = isSel ? 2 : 1;

        ctx.beginPath();
        ctx.roundRect(n.x, n.y, n.w, n.h, 8);
        ctx.fill();
        ctx.stroke();

        // Role dot
        ctx.fillStyle = isProtect ? "#15803D" : "#B93815";
        ctx.beginPath();
        ctx.arc(n.x + 13, n.y + n.h * 0.5, 4.5, 0, Math.PI * 2);
        ctx.fill();

        // Gene symbol
        ctx.fillStyle = "#1C1917";
        ctx.font = "700 11.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "left";
        const sym = op.gene_symbol.length > 22 ? op.gene_symbol.slice(0, 20) + "…" : op.gene_symbol;
        ctx.fillText(sym, n.x + 24, n.y + n.h * 0.5 - 1);

        // KEGG KO subtitle
        ctx.fillStyle = "#78716C";
        ctx.font = "500 9.5px 'JetBrains Mono', monospace";
        ctx.fillText(op.kegg_ko, n.x + 24, n.y + n.h * 0.5 + 11);
      } else {
        const d = n.data;
        const isHov = hoveredKey === d.key;
        const linkedToSel =
          selectedId &&
          operons.find((o) => o.operon_id === selectedId)?.diseases_linked?.includes(d.key);

        ctx.fillStyle = isHov || linkedToSel ? "#F4F0E8" : "#FFFFFF";
        ctx.strokeStyle = isHov || linkedToSel ? d.color : "#DDD6CB";
        ctx.lineWidth = isHov || linkedToSel ? 2 : 1;
        ctx.beginPath();
        ctx.roundRect(n.x, n.y, n.w, n.h, 10);
        ctx.fill();
        ctx.stroke();

        // Left accent stripe
        ctx.fillStyle = d.color;
        ctx.beginPath();
        ctx.roundRect(n.x, n.y, 6, n.h, [10, 0, 0, 10]);
        ctx.fill();

        ctx.fillStyle = "#1C1917";
        ctx.font = "600 12.5px 'Plus Jakarta Sans', sans-serif";
        ctx.textAlign = "left";
        const lbl = currentLang === "tr" ? d.tr : d.en;
        ctx.fillText(lbl, n.x + 15, n.y + n.h * 0.5 - 2);

        const count = operons.filter((o) => (o.diseases_linked || []).includes(d.key)).length;
        ctx.fillStyle = "#78716C";
        ctx.font = "500 10.5px 'JetBrains Mono', monospace";
        ctx.fillText(
          currentLang === "tr" ? `${count} doğrulanmış yolak` : `${count} verified pathways`,
          n.x + 15,
          n.y + n.h * 0.5 + 14
        );
      }
    }
  }

  function hitTest(clientX, clientY) {
    const rect = canvasEl.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    return nodes.find((n) => mx >= n.x && mx <= n.x + n.w && my >= n.y && my <= n.y + n.h) || null;
  }

  canvasEl.addEventListener("mousemove", (e) => {
    const hit = hitTest(e.clientX, e.clientY);
    const nextHover = hit ? hit.id : null;
    canvasEl.style.cursor = hit ? "pointer" : "default";
    if (nextHover !== hoveredKey) {
      hoveredKey = nextHover;
      scheduleRender();
    }
  });

  canvasEl.addEventListener("mouseleave", () => {
    if (hoveredKey !== null) {
      hoveredKey = null;
      scheduleRender();
    }
  });

  canvasEl.addEventListener("click", (e) => {
    const hit = hitTest(e.clientX, e.clientY);
    if (!hit) return;
    if (hit.type === "operon") {
      selectedId = hit.id;
      scheduleRender();
      if (onSelectOperon) onSelectOperon(hit.data);
    } else if (hit.type === "disease") {
      const firstOp = operons.find((o) => (o.diseases_linked || []).includes(hit.id));
      if (firstOp) {
        selectedId = firstOp.operon_id;
        scheduleRender();
        if (onSelectOperon) onSelectOperon(firstOp);
      }
    }
  });

  return {
    setData(ops, initialId, lang) {
      operons = ops || [];
      selectedId = initialId || (operons[0] ? operons[0].operon_id : null);
      currentLang = lang || "tr";
      scheduleRender();
    },
    setLang(lang) {
      currentLang = lang;
      scheduleRender();
    },
    resize: scheduleRender,
  };
}
