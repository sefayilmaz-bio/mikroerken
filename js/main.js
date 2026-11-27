/**
 * js/main.js
 * Main SPA controller for MikroErken.
 * Orchestrates 5 distinct sidebar views, live ML inference, interactive What-If perturbations,
 * custom MetaPhlAn TSV/CSV uploads, RefSeq marker table filtering, TR/EN switching, and exports.
 */

import { createI18n } from "./i18n.js";
import {
  buildSpeciesOperonMap,
  formatSpeciesName,
  parseAbundanceTable,
  predictAllDiseases,
} from "./ml_runtime.js";
import { createEarlyProgressionChart } from "./canvas_early.js";
import { createWaterfallChart } from "./canvas_waterfall.js";
import { createGeneticNetwork } from "./canvas_network.js";
import { createValidationChart } from "./canvas_validation.js";

const VERIFIED_CITATIONS = [
  { pmid: "27400279", authors: "Pasolli E. et al.", journal: "PLoS Comput Biol (2016)", topic_tr: "MetAML: İnsan metagenomik hastalık tahmini karşılaştırmalı veri seti", topic_en: "MetAML: Benchmark human shotgun metagenomic disease cohorts" },
  { pmid: "25432777", authors: "Zeller G. et al.", journal: "Mol Syst Biol (2014)", topic_tr: "Fransa CRC + Pre-kanser adenomlar + FOBT karşılaştırması (N=134)", topic_en: "France CRC + Pre-cancerous adenomas + FOBT comparison (N=134)" },
  { pmid: "23719380", authors: "Karlsson FH. et al.", journal: "Nature (2013)", topic_tr: "İsveç WT2D + Pre-Diyabet IGT + Metformin kayıtları (N=145)", topic_en: "Sweden WT2D + Pre-Diabetes IGT + Metformin metadata (N=145)" },
  { pmid: "23023125", authors: "Qin J. et al.", journal: "Nature (2012)", topic_tr: "Çin Tip 2 Diyabet metagenom-çapında ilişkilendirme (N=344)", topic_en: "China Type 2 Diabetes metagenome-wide association study (N=344)" },
  { pmid: "25079328", authors: "Qin N. et al.", journal: "Nature (2014)", topic_tr: "Karaciğer sirozunda oral bakterilerin bağırsak istilası (N=232)", topic_en: "Oral-to-gut bacterial invasion in liver cirrhosis (N=232)" },
  { pmid: "24997787", authors: "Nielsen HB. et al.", journal: "Nat Biotechnol (2014)", topic_tr: "Avrupa IBD (İspanya/Danimarka) + sağlıklı akrabalar kohortu", topic_en: "European IBD (Spain/Denmark) + unaffected healthy relatives cohort" },
  { pmid: "20203603", authors: "Qin J. et al.", journal: "Nature (2010)", topic_tr: "MetaHIT insan bağırsak mikrobiyal gen kataloğu (71 örtüşen birey denetimi)", topic_en: "MetaHIT human gut microbial gene catalog (71-subject overlap audit)" },
  { pmid: "26633628", authors: "Forslund K. et al.", journal: "Nature (2015)", topic_tr: "Tip 2 diyabet ve Metformin ilaç imzalarının mikrobiyomda ayrıştırılması", topic_en: "Disentangling Type 2 diabetes and Metformin treatment signatures" },
  { pmid: "30936547", authors: "Wirbel J. et al.", journal: "Nat Med (2019)", topic_tr: "Çok-kohortlu CRC meta-analizi: bai ve oral-bağırsak adezin zenginleşmesi", topic_en: "Multi-cohort CRC meta-analysis: bai operon and oral adhesin enrichment" },
  { pmid: "30936548", authors: "Thomas AM. et al.", journal: "Nat Med (2019)", topic_tr: "Ülkeler arası CRC meta-analizi ve kolin TMA-liyaz (cutC) zenginleşmesi", topic_en: "Cross-cohort CRC meta-analysis and choline TMA-lyase (cutC)" },
  { pmid: "23954158", authors: "Rubinstein MR. et al.", journal: "Cell Host Microbe (2013)", topic_tr: "Fusobacterium nucleatum FadA adezininin E-kaderin/β-katenin aktivasyonu", topic_en: "Fusobacterium nucleatum FadA adhesin activating E-cadherin/β-catenin" },
  { pmid: "38471458", authors: "Rosendahl Huber A. et al.", journal: "Cancer Cell (2024)", topic_tr: "Kolibaktin (pks+ E. coli) kaynaklı DNA hasarı ve mutasyonel imzalar", topic_en: "Colibactin (pks+ E. coli) genotoxicity and mutational signatures" },
  { pmid: "29398651", authors: "Chung L. et al.", journal: "Cell Host Microbe (2018)", topic_tr: "Enterotoksijenik Bacteroides fragilis toksini (bft) ve IL-17/STAT3 ekseni", topic_en: "Enterotoxigenic Bacteroides fragilis toxin (bft) & IL-17/STAT3 axis" },
  { pmid: "26939849", authors: "Ridlon JM. et al.", journal: "Gut Microbes (2016)", topic_tr: "Safra tuzu 7α-dehidroksilasyon operonu (baiA–I) ve ikincil safra asitleri", topic_en: "Bile acid 7α-dehydroxylation operon (baiA–I) & secondary bile acids" },
  { pmid: "23151509", authors: "Craciun S. & Balskus EP.", journal: "PNAS (2012)", topic_tr: "Bakteriyel kolin TMA-liyaz gen kümesi (cutC/D) keşfi", topic_en: "Discovery of the bacterial choline TMA-lyase gene cluster (cutC/D)" },
  { pmid: "38919716", authors: "Flint HJ. et al.", journal: "AIMS Microbiol (2024)", topic_tr: "Bağırsak bakterilerinde bütirat fermantasyon yolakları (but / buk)", topic_en: "Butyrate fermentation pathways (but / buk) in human gut anaerobes" },
];

const DISEASE_KEYS = ["CRC", "T2D", "Cirrhosis", "IBD"];

const state = {
  bundle: null,
  speciesToOperons: new Map(),
  knownSpeciesSet: new Set(),
  activeView: "overview",
  overviewDisease: "CRC",
  validationDisease: "CRC",
  labDisease: "CRC",
  sampleIdx: 6, // Default to Early Stage I/II FOBT-Negative CRC (compelling real early-detection case!)
  customSample: null,
  workingAbundances: {},
  blindMode: false,
  selectedOperonId: "OP_BUT",
};

const i18n = createI18n("tr");

let earlyChart = null;
let waterfallChart = null;
let networkChart = null;
let validationChart = null;

async function init() {
  const res = await fetch("data/model_bundle.json");
  if (!res.ok) throw new Error(`model_bundle.json HTTP ${res.status}`);
  state.bundle = await res.json();

  state.speciesToOperons = buildSpeciesOperonMap(state.bundle.operons);
  for (const dk of DISEASE_KEYS) {
    for (const sp of state.bundle.deploy_models[dk].species) {
      state.knownSpeciesSet.add(sp);
    }
  }

  // Pick a compelling default sample (Early Stage I/II FOBT-Negative CRC if present)
  const earlyCrcIdx = state.bundle.real_samples.findIndex((s) =>
    (s.true_group || "").includes("Early CRC")
  );
  state.sampleIdx = earlyCrcIdx >= 0 ? earlyCrcIdx : 0;
  loadRealSample(state.sampleIdx);

  // Initialize high-DPI interactive canvases
  earlyChart = createEarlyProgressionChart(
    document.getElementById("canvasEarly"),
    document.getElementById("tooltipEarly")
  );
  waterfallChart = createWaterfallChart(
    document.getElementById("canvasWaterfall"),
    document.getElementById("tooltipWaterfall")
  );
  networkChart = createGeneticNetwork(
    document.getElementById("canvasNetwork"),
    (op) => {
      state.selectedOperonId = op.operon_id;
      renderOperonInspector();
    }
  );
  validationChart = createValidationChart(
    document.getElementById("canvasValidation")
  );

  wireEvents();
  populateStaticControls();
  applyLanguage();
  renderAll();
}

function loadRealSample(idx) {
  const s = state.bundle.real_samples[idx];
  state.sampleIdx = idx;
  state.customSample = null;
  state.workingAbundances = { ...(s ? s.species_abundances : {}) };
}

function wireEvents() {
  // Sidebar view navigation
  document.getElementById("railNav").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (!btn) return;
    switchView(btn.dataset.view);
    document.getElementById("sidebarRail").classList.remove("open");
  });

  // Mobile sidebar drawer toggle
  document.getElementById("mobileMenuBtn").addEventListener("click", () => {
    document.getElementById("sidebarRail").classList.toggle("open");
  });

  // Quick CTA to Predictor Lab
  document.getElementById("ctaGoLab").addEventListener("click", () => switchView("predictor"));

  // Keyboard shortcuts 1-5 (when not typing in an input)
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    const map = { "1": "overview", "2": "predictor", "3": "genetics", "4": "validation", "5": "pipeline" };
    if (map[e.key]) switchView(map[e.key]);
  });

  // Language switch
  document.getElementById("btnLangTr").addEventListener("click", () => setLang("tr"));
  document.getElementById("btnLangEn").addEventListener("click", () => setLang("en"));

  // Overview early-stage tabs
  document.getElementById("overviewStageTabs").addEventListener("click", (e) => {
    const tab = e.target.closest(".pill-tab");
    if (!tab) return;
    state.overviewDisease = tab.dataset.disease;
    updateOverviewActiveStates();
    renderOverviewEarlyStage();
  });

  // Validation disease tabs
  document.getElementById("validationDiseaseTabs").addEventListener("click", (e) => {
    const tab = e.target.closest(".pill-tab");
    if (!tab) return;
    state.validationDisease = tab.dataset.disease;
    document.querySelectorAll("#validationDiseaseTabs .pill-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.disease === state.validationDisease);
    });
    validationChart.update(state.bundle.diseases[state.validationDisease], state.validationDisease, i18n.lang);
  });

  // Lab controls
  document.getElementById("sampleSelect").addEventListener("change", (e) => {
    loadRealSample(Number(e.target.value));
    document.getElementById("uploadStatusMsg").style.display = "none";
    renderLab();
  });

  document.getElementById("btnBlindToggle").addEventListener("click", () => {
    state.blindMode = !state.blindMode;
    renderLabBanner();
  });

  document.getElementById("btnResetWhatIf").addEventListener("click", () => {
    if (state.customSample) {
      state.workingAbundances = { ...state.customSample.abundances };
    } else {
      loadRealSample(state.sampleIdx);
    }
    renderLab();
  });

  document.getElementById("fileUpload").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const parsed = parseAbundanceTable(text, state.knownSpeciesSet);
    const msgEl = document.getElementById("uploadStatusMsg");
    msgEl.style.display = "block";
    if (parsed.parsedRows === 0) {
      msgEl.style.color = "var(--terracotta)";
      msgEl.textContent = i18n.t("lab_upload_err");
      return;
    }
    state.customSample = {
      filename: file.name,
      parsedRows: parsed.parsedRows,
      matchedModelSpecies: parsed.matchedModelSpecies,
      abundances: parsed.abundances,
    };
    state.workingAbundances = { ...parsed.abundances };
    msgEl.style.color = "var(--forest)";
    msgEl.textContent =
      i18n.lang === "tr"
        ? `${i18n.t("lab_upload_ok")}: ${file.name} (${parsed.parsedRows} satır okundu, ${parsed.matchedModelSpecies} model türü eşleşti).`
        : `${i18n.t("lab_upload_ok")}: ${file.name} (${parsed.parsedRows} rows parsed, ${parsed.matchedModelSpecies} model species matched).`;
    renderLab();
  });

  // Marker gene table filters
  document.getElementById("markerCohortFilter").addEventListener("change", renderMarkerTable);
  document.getElementById("markerSearchInput").addEventListener("input", renderMarkerTable);

  // Download active sample risk report JSON
  document.getElementById("btnDownloadSampleReport").addEventListener("click", downloadActiveReport);
}

function switchView(viewId) {
  state.activeView = viewId;
  document.querySelectorAll(".view-panel").forEach((el) => {
    el.classList.toggle("active", el.id === `view-${viewId}`);
  });
  document.querySelectorAll("#railNav .nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });

  // Re-measure canvases now visible in active panel
  requestAnimationFrame(() => {
    if (viewId === "overview") earlyChart.resize();
    if (viewId === "predictor") waterfallChart.resize();
    if (viewId === "genetics") networkChart.resize();
    if (viewId === "validation") validationChart.resize();
  });
}

function setLang(lang) {
  i18n.setLang(lang);
  document.documentElement.lang = lang;
  document.getElementById("btnLangTr").classList.toggle("active", lang === "tr");
  document.getElementById("btnLangEn").classList.toggle("active", lang === "en");
  applyLanguage();
  populateSampleSelect();
  renderAll();
}

function applyLanguage() {
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    el.textContent = i18n.t(key);
  });
  const cta = document.getElementById("ctaGoLab");
  cta.textContent = i18n.lang === "tr" ? "Canlı Laboratuvara Geç →" : "Open Live Risk Lab →";
  document.getElementById("markerSearchInput").placeholder = i18n.t("gen_search_ph");
}

function populateStaticControls() {
  document.getElementById("railStatSubjects").textContent = String(
    state.bundle.meta.total_unique_subjects_modeled
  );
  populateSampleSelect();

  // Marker cohort filter dropdown
  const cohorts = ["ALL", ...new Set(state.bundle.top_marker_genes.map((r) => r.cohort))];
  const sel = document.getElementById("markerCohortFilter");
  sel.innerHTML = cohorts
    .map((c) => `<option value="${c}">${c === "ALL" ? i18n.t("gen_all_cohorts") : c}</option>`)
    .join("");
}

function populateSampleSelect() {
  const sel = document.getElementById("sampleSelect");
  sel.innerHTML = state.bundle.real_samples
    .map((s, idx) => {
      const lbl = i18n.lang === "tr" ? s.label_tr : s.label_en;
      return `<option value="${idx}" ${idx === state.sampleIdx ? "selected" : ""}>[${s.sample_id}] ${lbl}</option>`;
    })
    .join("");
}

function renderAll() {
  renderOverviewCards();
  updateOverviewActiveStates();
  renderOverviewEarlyStage();
  renderLab();
  renderGenetics();
  renderValidation();
  renderPipelineAndCitations();
}

/* ==========================================================================
   VIEW 1: COHORT ATLAS & EARLY-STAGE PROGRESSION
   ========================================================================== */
function renderOverviewCards() {
  const grid = document.getElementById("overviewDiseaseGrid");
  const tr = i18n.lang === "tr";

  const notes = {
    CRC: () => {
      const es = state.bundle.diseases.CRC.early_stage;
      return tr
        ? `Erken Evre I/II AUC <strong>${es.early_crc_auc.toFixed(3)}</strong> (+FOBT ile <strong>${es.combo_early_auc.toFixed(3)}</strong>). Eğitime girmeyen Büyük Adenom AUC <strong>${es.large_adenoma_auc.toFixed(3)}</strong>.`
        : `Early Stage I/II AUC <strong>${es.early_crc_auc.toFixed(3)}</strong> (with FOBT: <strong>${es.combo_early_auc.toFixed(3)}</strong>). Unseen Large Adenoma AUC <strong>${es.large_adenoma_auc.toFixed(3)}</strong>.`;
    },
    T2D: () => {
      const es = state.bundle.diseases.T2D.early_stage;
      return tr
        ? `Pre-Diyabet IGT AUC <strong>${es.igt_within_se_auc.toFixed(3)}</strong> (p=${es.igt_p}). Metformin denetimi: İlaçsız <strong>${es.metformin_naive_auc.toFixed(3)}</strong> vs İlaçlı ${es.metformin_auc.toFixed(3)}.`
        : `Pre-Diabetes IGT AUC <strong>${es.igt_within_se_auc.toFixed(3)}</strong> (p=${es.igt_p}). Metformin audit: Naive <strong>${es.metformin_naive_auc.toFixed(3)}</strong> vs Treated ${es.metformin_auc.toFixed(3)}.`;
    },
    Cirrhosis: () => {
      const es = state.bundle.diseases.Cirrhosis.early_stage;
      return tr
        ? `Erken Kompanse Child-Pugh A AUC <strong>${es.ctp_a_auc.toFixed(3)}</strong>; bağımsız Doğrulama (n=${es.validation_n}) AUC <strong>${es.discovery_to_val_auc.toFixed(3)}</strong>.`
        : `Early Compensated Child-Pugh A AUC <strong>${es.ctp_a_auc.toFixed(3)}</strong>; independent Validation (n=${es.validation_n}) AUC <strong>${es.discovery_to_val_auc.toFixed(3)}</strong>.`;
    },
    IBD: () => {
      const es = state.bundle.diseases.IBD.early_stage;
      return tr
        ? `Ülke karıştırıcısı temizlendi (İspanya-içi tekil bireyler). Danimarka+İspanya ${es.confounded_dk_es_auc.toFixed(3)} → Temiz <strong>${es.unconfounded_es_auc.toFixed(3)}</strong>.`
        : `Geography confounder removed (Spain-only deduplicated). Denmark+Spain ${es.confounded_dk_es_auc.toFixed(3)} → Clean <strong>${es.unconfounded_es_auc.toFixed(3)}</strong>.`;
    },
  };

  grid.innerHTML = DISEASE_KEYS.map((dk) => {
    const d = state.bundle.diseases[dk];
    const sp = d.species_cv;
    const mk = d.marker_cv;
    return `
      <article class="disease-card ${state.overviewDisease === dk ? "selected" : ""}" data-disease="${dk}">
        <div class="disease-card-top">
          <div class="disease-name">${i18n.t("d_" + dk)}</div>
          <span class="tag tag-forest">N=${sp.n_samples}</span>
        </div>
        <div style="font-size:11.5px;color:var(--ink-muted);font-family:var(--font-mono);">${d.cohort} · PMID ${d.pmid.split(";")[0]}</div>
        <div class="auc-pair">
          <div>
            <div class="auc-box-label">${i18n.t("ov_track_species")}</div>
            <div class="auc-box-val">${sp.oof_auc.toFixed(3)}</div>
            <div class="auc-box-ci">[${sp.oof_auc_ci95[0]}–${sp.oof_auc_ci95[1]}]</div>
          </div>
          <div>
            <div class="auc-box-label" style="color:var(--plum);">${i18n.t("ov_track_marker")}</div>
            <div class="auc-box-val" style="color:var(--plum);">${mk.marker_oof_auc.toFixed(3)}</div>
            <div class="auc-box-ci">[${mk.marker_oof_ci95[0]}–${mk.marker_oof_ci95[1]}]</div>
          </div>
        </div>
        <div class="disease-early-note">${notes[dk]()}</div>
      </article>
    `;
  }).join("");

  grid.querySelectorAll(".disease-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.overviewDisease = card.dataset.disease;
      updateOverviewActiveStates();
      renderOverviewEarlyStage();
    });
  });
}

function updateOverviewActiveStates() {
  document.querySelectorAll("#overviewDiseaseGrid .disease-card").forEach((c) => {
    c.classList.toggle("selected", c.dataset.disease === state.overviewDisease);
  });
  document.querySelectorAll("#overviewStageTabs .pill-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.disease === state.overviewDisease);
  });
}

function renderOverviewEarlyStage() {
  earlyChart.update(state.bundle, state.overviewDisease, i18n.lang);
  const strip = document.getElementById("overviewHighlightStrip");
  const d = state.bundle.diseases[state.overviewDisease];
  const es = d.early_stage;
  const tr = i18n.lang === "tr";

  let items = [];
  if (state.overviewDisease === "CRC") {
    items = [
      { label: tr ? "Standart FOBT (Evre I/II)" : "Standard FOBT (Stage I/II)", val: es.fobt_early_auc.toFixed(3), cls: "tag-slate" },
      { label: tr ? "Sadece Mikrobiyom (Evre I/II)" : "Microbiome Alone (Stage I/II)", val: es.early_crc_auc.toFixed(3), cls: "tag-ochre" },
      { label: tr ? "Mikrobiyom + FOBT Birleşik" : "Microbiome + FOBT Combined", val: es.combo_early_auc.toFixed(3), cls: "tag-sage" },
      { label: tr ? "Eğitime Girmeyen Büyük Adenom" : "Unseen Large Adenoma (n=13)", val: `${es.large_adenoma_auc.toFixed(3)} (p=${es.large_adenoma_p})`, cls: "tag-plum" },
    ];
  } else if (state.overviewDisease === "T2D") {
    items = [
      { label: tr ? "Pre-Diyabet IGT (İsveç, n=49)" : "Pre-Diabetes IGT (Sweden, n=49)", val: `${es.igt_within_se_auc.toFixed(3)} (p=${es.igt_p})`, cls: "tag-ochre" },
      { label: tr ? "Çin → İsveç IGT Harici Transfer" : "China → Sweden IGT Transfer", val: es.igt_cross_cn_to_se_auc.toFixed(3), cls: "tag-forest" },
      { label: tr ? "Metformin-Naive T2D (Temiz)" : "Metformin-Naive T2D (Clean)", val: es.metformin_naive_auc.toFixed(3), cls: "tag-sage" },
      { label: tr ? "Metformin Kullanan (Karıştırıcı)" : "Metformin-Treated (Confounded)", val: es.metformin_auc.toFixed(3), cls: "tag-risk" },
    ];
  } else if (state.overviewDisease === "Cirrhosis") {
    items = [
      { label: tr ? "Erken Kompanse Child-Pugh A" : "Early Compensated Child-Pugh A", val: `${es.ctp_a_auc.toFixed(3)} (n=${es.ctp_a_n})`, cls: "tag-ochre" },
      { label: tr ? "Dekompanse Child-Pugh B/C" : "Decompensated Child-Pugh B/C", val: `${es.ctp_bc_auc.toFixed(3)} (n=${es.ctp_bc_n})`, cls: "tag-plum" },
      { label: tr ? "Bağımsız Keşif → Doğrulama" : "Independent Discovery → Validation", val: `${es.discovery_to_val_auc.toFixed(3)} (n=${es.validation_n})`, cls: "tag-sage" },
      { label: tr ? "RefSeq Marker Gen AUC" : "RefSeq Marker Gene AUC", val: d.marker_cv.marker_oof_auc.toFixed(3), cls: "tag-forest" },
    ];
  } else {
    items = [
      { label: tr ? "İspanya-İçi Temiz OOF AUC" : "Spain-Only Unconfounded AUC", val: es.unconfounded_es_auc.toFixed(3), cls: "tag-sage" },
      { label: tr ? "Danimarka+İspanya (Karışmış!)" : "Denmark+Spain (Confounded!)", val: es.confounded_dk_es_auc.toFixed(3), cls: "tag-risk" },
      { label: tr ? "Sağlıklı Akrabalar vs Kontrol" : "Healthy Relatives vs Control", val: `${es.relatives_auc.toFixed(3)} (n=${es.relatives_n})`, cls: "tag-ochre" },
      { label: tr ? "Hariç Tutulan MetaHIT Örtüşme" : "Excluded MetaHIT Overlap", val: `${es.metahit_overlap_excluded} / 110`, cls: "tag-slate" },
    ];
  }

  strip.innerHTML = items
    .map(
      (it) => `
      <div style="background:var(--bg-warm-tint);border:1px solid var(--border-hairline);border-radius:10px;padding:10px 13px;display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <span style="font-size:12px;color:var(--ink-secondary);">${it.label}</span>
        <span class="tag ${it.cls}">${it.val}</span>
      </div>
    `
    )
    .join("");
}

/* ==========================================================================
   VIEW 2: LIVE METAGENOME RISK LABORATORY
   ========================================================================== */
function renderLab() {
  renderLabBanner();
  const preds = predictAllDiseases(state.bundle, state.workingAbundances, state.speciesToOperons);
  renderRiskGauges(preds);
  document.getElementById("waterfallActiveTag").textContent = i18n.t("d_" + state.labDisease);
  waterfallChart.update(preds[state.labDisease], state.labDisease, i18n.lang);
  renderWhatIfSliders();
}

function renderLabBanner() {
  const banner = document.getElementById("sampleMetaBanner");
  const blindBtn = document.getElementById("btnBlindToggle");
  blindBtn.textContent = state.blindMode ? i18n.t("lab_blind_btn_show") : i18n.t("lab_blind_btn_hide");

  if (state.customSample) {
    banner.innerHTML = `
      <div><strong>${state.customSample.filename}</strong> · ${
      i18n.lang === "tr" ? "Kullanıcı Yüklemesi" : "User Uploaded Profile"
    }</div>
      <div class="blind-meta">
        <span>Rows: ${state.customSample.parsedRows}</span>
        <span>Matched Species: ${state.customSample.matchedModelSpecies}</span>
      </div>
    `;
    return;
  }

  const s = state.bundle.real_samples[state.sampleIdx];
  if (state.blindMode) {
    banner.innerHTML = `
      <div style="color:var(--ochre);font-weight:600;">🔒 ${i18n.t("lab_blind_hidden")}</div>
      <div class="blind-meta">
        <span>Sample: ${s.sample_id}</span>
        <span>${i18n.lang === "tr" ? "Tespit Edilen Tür" : "Detected Species"}: ${Object.keys(state.workingAbundances).length}</span>
      </div>
    `;
  } else {
    banner.innerHTML = `
      <div>
        <span class="tag tag-forest" style="margin-right:8px;">${s.true_group}</span>
        <span style="color:var(--ink-secondary);font-size:12.5px;">${s.clinical_note}</span>
      </div>
      <div class="blind-meta">
        <span>ID: ${s.sample_id}</span>
        <span>Country: ${s.country}</span>
        <span>Age: ${s.age}</span>
        <span>BMI: ${s.bmi}</span>
      </div>
    `;
  }
}

function renderRiskGauges(preds) {
  const grid = document.getElementById("riskGaugeGrid");
  grid.innerHTML = DISEASE_KEYS.map((dk) => {
    const p = preds[dk].probability;
    const pct = (p * 100).toFixed(1);
    let color = "#15803D";
    let statusTxt = i18n.t("lab_risk_low");
    let tagCls = "tag-sage";
    if (p >= 0.65) {
      color = "#B93815";
      statusTxt = i18n.t("lab_risk_high");
      tagCls = "tag-risk";
    } else if (p >= 0.4) {
      color = "#B45309";
      statusTxt = i18n.t("lab_risk_mid");
      tagCls = "tag-ochre";
    }
    const auc = state.bundle.diseases[dk].species_cv.oof_auc.toFixed(3);
    return `
      <div class="risk-gauge-card ${state.labDisease === dk ? "active" : ""}" data-disease="${dk}">
        <div class="gauge-head">
          <span class="gauge-disease">${i18n.t("d_" + dk)}</span>
          <span class="tag ${tagCls}">${statusTxt}</span>
        </div>
        <div class="gauge-score" style="color:${color};">${pct}%</div>
        <div class="gauge-bar-track">
          <div class="gauge-bar-fill" style="width:${pct}%;background:${color};"></div>
        </div>
        <div class="gauge-caption">
          Logit: <span class="mono">${preds[dk].logit.toFixed(2)}</span> · CV AUC <span class="mono">${auc}</span>
        </div>
      </div>
    `;
  }).join("");

  grid.querySelectorAll(".risk-gauge-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.labDisease = card.dataset.disease;
      renderLab();
    });
  });
}

function renderWhatIfSliders() {
  const listEl = document.getElementById("whatIfSliderList");
  const topFeats = state.bundle.diseases[state.labDisease].species_cv.top_features.slice(0, 8);

  listEl.innerHTML = topFeats
    .map((f) => {
      const curVal = +(state.workingAbundances[f.species] || 0);
      const maxVal = Math.max(5, Math.min(35, Math.ceil(Math.max(curVal, f.case_mean_pct, f.ctrl_mean_pct) * 3.5)));
      const ops = state.speciesToOperons.get(f.species) || [];
      const dirBadge =
        f.direction === "risk_elevating"
          ? `<span class="tag tag-risk">${i18n.t("risk_elevating")}</span>`
          : `<span class="tag tag-sage">${i18n.t("protective")}</span>`;
      return `
        <div class="slider-item">
          <div class="slider-top">
            <span class="slider-sp"><em>${formatSpeciesName(f.species, true)}</em></span>
            <span class="slider-val" id="sval_${f.species}">${curVal.toFixed(2)}%</span>
          </div>
          <input type="range" min="0" max="${maxVal}" step="0.05" value="${curVal}" data-species="${f.species}" />
          <div class="slider-meta">
            <span>${dirBadge}${ops.length ? ` <span class="mono" style="color:var(--plum);">${ops[0]}</span>` : ""}</span>
            <span class="mono">w=${f.weight_z > 0 ? "+" : ""}${f.weight_z.toFixed(2)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll('input[type="range"]').forEach((inp) => {
    inp.addEventListener("input", () => {
      const sp = inp.dataset.species;
      const val = parseFloat(inp.value);
      state.workingAbundances[sp] = val;
      const labelEl = document.getElementById(`sval_${sp}`);
      if (labelEl) labelEl.textContent = `${val.toFixed(2)}%`;

      // Live re-inference across all 4 diseases + waterfall update
      const preds = predictAllDiseases(state.bundle, state.workingAbundances, state.speciesToOperons);
      renderRiskGauges(preds);
      waterfallChart.update(preds[state.labDisease], state.labDisease, i18n.lang);
    });
  });
}

/* ==========================================================================
   VIEW 3: BACTERIAL GENETIC SIGNATURES & REFSEQ MARKER GENES
   ========================================================================== */
function renderGenetics() {
  networkChart.setData(state.bundle.operons, state.selectedOperonId, i18n.lang);
  renderOperonInspector();
  renderMarkerTable();
}

function renderOperonInspector() {
  const el = document.getElementById("operonInspector");
  const op =
    state.bundle.operons.find((o) => o.operon_id === state.selectedOperonId) ||
    state.bundle.operons[0];
  if (!op) return;

  const tr = i18n.lang === "tr";
  const isProtect = op.role === "protective";
  const pmids = (op.pmid || "").match(/\d{7,9}/g) || [];
  const pmidLinks = pmids
    .map(
      (id) =>
        `<a href="https://pubmed.ncbi.nlm.nih.gov/${id}/" target="_blank" rel="noopener" class="tag tag-forest">PMID ${id} ↗</a>`
    )
    .join(" ");

  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
      <span class="tag ${isProtect ? "tag-sage" : "tag-risk"}">${isProtect ? i18n.t("protective") : i18n.t("risk_elevating")}</span>
      <span class="tag tag-plum">${op.kegg_ko}</span>
    </div>
    <h3 style="margin:2px 0 0;font-family:var(--font-serif);font-size:19px;">${op.gene_symbol}</h3>
    <div style="font-size:13px;font-weight:600;color:var(--ink-secondary);">${tr ? op.name_tr : op.name_en}</div>
    <p style="margin:0;font-size:13.5px;color:var(--ink-primary);line-height:1.6;">${tr ? op.mechanism_tr : op.mechanism_en}</p>

    <div>
      <div class="field-label" style="margin-bottom:6px;">${i18n.t("gen_carriers")}</div>
      <div class="carrier-chips">
        ${op.key_carriers.map((c) => `<span class="carrier-chip">${formatSpeciesName(c)}</span>`).join("")}
      </div>
    </div>

    <div>
      <div class="field-label" style="margin-bottom:6px;">${i18n.t("gen_diseases")}</div>
      <div class="carrier-chips">
        ${op.diseases_linked.map((d) => `<span class="tag tag-slate">${i18n.t("d_" + d)}</span>`).join("")}
      </div>
    </div>

    <div style="padding-top:8px;border-top:1px dashed var(--border-strong);display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
      <span class="field-label" style="margin:0;">PubMed:</span>
      ${pmidLinks}
    </div>
  `;
}

function renderMarkerTable() {
  const cohortSel = document.getElementById("markerCohortFilter").value || "ALL";
  const q = (document.getElementById("markerSearchInput").value || "").trim().toLowerCase();
  const tbody = document.getElementById("markerGeneTableBody");

  const rows = state.bundle.top_marker_genes.filter((r) => {
    if (cohortSel !== "ALL" && r.cohort !== cohortSel) return false;
    if (q && !r.marker_gene_id.toLowerCase().includes(q) && !r.cohort.toLowerCase().includes(q)) return false;
    return true;
  });

  tbody.innerHTML = rows
    .map((r) => {
      const isUp = r.direction === "enriched_in_disease";
      const dirLabel = isUp
        ? i18n.lang === "tr" ? "Hastalıkta Artış" : "Enriched"
        : i18n.lang === "tr" ? "Hastalıkta Azalış" : "Depleted";
      const accMatch = r.marker_gene_id.match(/ref\|([^|]+)\|/);
      const ncbiUrl = accMatch
        ? `https://www.ncbi.nlm.nih.gov/nuccore/${accMatch[1]}`
        : null;
      const geneCell = ncbiUrl
        ? `<a href="${ncbiUrl}" target="_blank" rel="noopener" class="mono" style="font-size:11.5px;">${r.marker_gene_id} ↗</a>`
        : `<span class="mono" style="font-size:11.5px;">${r.marker_gene_id}</span>`;

      return `
        <tr>
          <td><span class="tag tag-slate">${r.cohort}</span></td>
          <td>${geneCell}</td>
          <td><span class="tag ${isUp ? "tag-risk" : "tag-sage"}">${dirLabel}</span></td>
          <td class="mono"><span class="prev-bar" style="width:${Math.max(4, r.case_prev_pct * 0.65)}px;background:${isUp ? "#B93815" : "#64748B"};"></span>${r.case_prev_pct.toFixed(1)}%</td>
          <td class="mono"><span class="prev-bar" style="width:${Math.max(4, r.ctrl_prev_pct * 0.65)}px;background:#15803D;"></span>${r.ctrl_prev_pct.toFixed(1)}%</td>
          <td class="mono" style="font-weight:700;color:${isUp ? "var(--terracotta)" : "var(--sage)"};">${r.prev_diff_pct > 0 ? "+" : ""}${r.prev_diff_pct.toFixed(1)}%</td>
          <td class="mono">${r.z_score > 0 ? "+" : ""}${r.z_score.toFixed(2)}</td>
        </tr>
      `;
    })
    .join("");
}

/* ==========================================================================
   VIEW 4: VALIDATION, CROSS-COHORT TRANSFER & CONFOUNDER AUDITS
   ========================================================================== */
function renderValidation() {
  validationChart.update(state.bundle.diseases[state.validationDisease], state.validationDisease, i18n.lang);

  const t2dEs = state.bundle.diseases.T2D.early_stage;
  const ibdEs = state.bundle.diseases.IBD.early_stage;
  const tr = i18n.lang === "tr";

  document.getElementById("confounderAuditGrid").innerHTML = `
    <div class="audit-card confounder-alert">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
        <span class="tag tag-risk">${tr ? "İLAÇ KARIŞTIRICISI" : "DRUG CONFOUNDER"}</span>
        <a href="https://pubmed.ncbi.nlm.nih.gov/26633628/" target="_blank" rel="noopener" class="mono" style="font-size:11.5px;">PMID 26633628 ↗</a>
      </div>
      <h3 class="card-title" style="margin-bottom:8px;">${i18n.t("val_metformin_title")}</h3>
      <p style="font-size:13px;color:var(--ink-secondary);margin:0 0 12px;">${i18n.t("val_metformin_body")}</p>
      <div class="compare-bars">
        <div class="cbar-row">
          <span>${tr ? `Metformin Kullanan (n=${t2dEs.metformin_n})` : `Metformin-Treated (n=${t2dEs.metformin_n})`}</span>
          <div class="cbar-track"><div class="cbar-fill" style="width:${(t2dEs.metformin_auc * 100).toFixed(1)}%;background:#B93815;"></div></div>
          <strong class="mono">${t2dEs.metformin_auc.toFixed(3)}</strong>
        </div>
        <div class="cbar-row">
          <span>${tr ? `Metformin-Naive (n=${t2dEs.metformin_naive_n})` : `Metformin-Naive (n=${t2dEs.metformin_naive_n})`}</span>
          <div class="cbar-track"><div class="cbar-fill" style="width:${(t2dEs.metformin_naive_auc * 100).toFixed(1)}%;background:#15803D;"></div></div>
          <strong class="mono">${t2dEs.metformin_naive_auc.toFixed(3)}</strong>
        </div>
      </div>
      <div class="mono" style="font-size:11.5px;color:var(--terracotta);">
        ${tr ? `İlaç kaynaklı yapay şişme: +${(t2dEs.metformin_auc - t2dEs.metformin_naive_auc).toFixed(3)} AUC` : `Drug-induced AUC inflation: +${(t2dEs.metformin_auc - t2dEs.metformin_naive_auc).toFixed(3)} AUC`}
      </div>
    </div>

    <div class="audit-card confounder-alert">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
        <span class="tag tag-risk">${tr ? "COĞRAFYA & ÖRTÜŞME DENETİMİ" : "GEOGRAPHY & OVERLAP AUDIT"}</span>
        <a href="https://pubmed.ncbi.nlm.nih.gov/24997787/" target="_blank" rel="noopener" class="mono" style="font-size:11.5px;">PMID 24997787 ↗</a>
      </div>
      <h3 class="card-title" style="margin-bottom:8px;">${i18n.t("val_geo_title")}</h3>
      <p style="font-size:13px;color:var(--ink-secondary);margin:0 0 12px;">${i18n.t("val_geo_body")}</p>
      <div class="compare-bars">
        <div class="cbar-row">
          <span>${tr ? "Danimarka + İspanya (Karışmış)" : "Denmark + Spain (Confounded)"}</span>
          <div class="cbar-track"><div class="cbar-fill" style="width:${(ibdEs.confounded_dk_es_auc * 100).toFixed(1)}%;background:#B93815;"></div></div>
          <strong class="mono">${ibdEs.confounded_dk_es_auc.toFixed(3)}</strong>
        </div>
        <div class="cbar-row">
          <span>${tr ? "Yalnızca İspanya (Temiz)" : "Spain-Only (Unconfounded)"}</span>
          <div class="cbar-track"><div class="cbar-fill" style="width:${(ibdEs.unconfounded_es_auc * 100).toFixed(1)}%;background:#15803D;"></div></div>
          <strong class="mono">${ibdEs.unconfounded_es_auc.toFixed(3)}</strong>
        </div>
      </div>
      <div class="mono" style="font-size:11.5px;color:var(--terracotta);">
        ${tr ? `Ülke farkı şişmesi: +${(ibdEs.confounded_dk_es_auc - ibdEs.unconfounded_es_auc).toFixed(3)} AUC · 71/110 örtüşen MetaHIT hariç tutuldu` : `Country-batch inflation: +${(ibdEs.confounded_dk_es_auc - ibdEs.unconfounded_es_auc).toFixed(3)} AUC · 71/110 overlapping MetaHIT excluded`}
      </div>
    </div>
  `;

  // Full auditable summary table
  const d = state.bundle.diseases;
  const rows = [
    {
      name: `CRC · ${d.CRC.cohort}`,
      n: `${d.CRC.species_cv.n_samples} (${d.CRC.species_cv.n_cases}/${d.CRC.species_cv.n_controls})`,
      sp: `${d.CRC.species_cv.oof_auc.toFixed(3)} [${d.CRC.species_cv.oof_auc_ci95.join("–")}]`,
      mk: `${d.CRC.marker_cv.marker_oof_auc.toFixed(3)} [${d.CRC.marker_cv.marker_oof_ci95.join("–")}]`,
      brier: d.CRC.species_cv.oof_brier.toFixed(4),
      ext: tr
        ? `Evre I/II: ${d.CRC.early_stage.early_crc_auc.toFixed(3)} (+FOBT ${d.CRC.early_stage.combo_early_auc.toFixed(3)}) · Büyük Adenom: ${d.CRC.early_stage.large_adenoma_auc.toFixed(3)}`
        : `Stage I/II: ${d.CRC.early_stage.early_crc_auc.toFixed(3)} (+FOBT ${d.CRC.early_stage.combo_early_auc.toFixed(3)}) · Large Adenoma: ${d.CRC.early_stage.large_adenoma_auc.toFixed(3)}`,
    },
    {
      name: "T2D · Qin 2012 (China)",
      n: `${d.T2D.species_cv.n_samples} (${d.T2D.species_cv.n_cases}/${d.T2D.species_cv.n_controls})`,
      sp: `${d.T2D.species_cv.oof_auc.toFixed(3)} [${d.T2D.species_cv.oof_auc_ci95.join("–")}]`,
      mk: `${d.T2D.marker_cv.marker_oof_auc.toFixed(3)} [${d.T2D.marker_cv.marker_oof_ci95.join("–")}]`,
      brier: d.T2D.species_cv.oof_brier.toFixed(4),
      ext: tr
        ? `Harici Çin→İsveç T2D: ${d.T2D.early_stage.cross_cn_to_se_auc.toFixed(3)} · Çin→İsveç IGT: ${d.T2D.early_stage.igt_cross_cn_to_se_auc.toFixed(3)}`
        : `External China→Sweden T2D: ${d.T2D.early_stage.cross_cn_to_se_auc.toFixed(3)} · China→Sweden IGT: ${d.T2D.early_stage.igt_cross_cn_to_se_auc.toFixed(3)}`,
    },
    {
      name: "T2D · Karlsson 2013 (Sweden WT2D)",
      n: `${d.T2D.sweden_cv.n_samples} (${d.T2D.sweden_cv.n_cases}/${d.T2D.sweden_cv.n_controls})`,
      sp: `${d.T2D.sweden_cv.oof_auc.toFixed(3)} [${d.T2D.sweden_cv.oof_auc_ci95.join("–")}]`,
      mk: `${d.T2D.sweden_marker_cv.marker_oof_auc.toFixed(3)} [${d.T2D.sweden_marker_cv.marker_oof_ci95.join("–")}]`,
      brier: d.T2D.sweden_cv.oof_brier.toFixed(4),
      ext: tr
        ? `Harici İsveç→Çin: ${d.T2D.early_stage.cross_se_to_cn_auc.toFixed(3)} · IGT (n=49): ${d.T2D.early_stage.igt_within_se_auc.toFixed(3)}`
        : `External Sweden→China: ${d.T2D.early_stage.cross_se_to_cn_auc.toFixed(3)} · IGT (n=49): ${d.T2D.early_stage.igt_within_se_auc.toFixed(3)}`,
    },
    {
      name: `Cirrhosis · ${d.Cirrhosis.cohort}`,
      n: `${d.Cirrhosis.species_cv.n_samples} (${d.Cirrhosis.species_cv.n_cases}/${d.Cirrhosis.species_cv.n_controls})`,
      sp: `${d.Cirrhosis.species_cv.oof_auc.toFixed(3)} [${d.Cirrhosis.species_cv.oof_auc_ci95.join("–")}]`,
      mk: `${d.Cirrhosis.marker_cv.marker_oof_auc.toFixed(3)} [${d.Cirrhosis.marker_cv.marker_oof_ci95.join("–")}]`,
      brier: d.Cirrhosis.species_cv.oof_brier.toFixed(4),
      ext: tr
        ? `Keşif→Doğrulama (n=54): ${d.Cirrhosis.early_stage.discovery_to_val_auc.toFixed(3)} · Erken CTP A: ${d.Cirrhosis.early_stage.ctp_a_auc.toFixed(3)}`
        : `Discovery→Val (n=54): ${d.Cirrhosis.early_stage.discovery_to_val_auc.toFixed(3)} · Early CTP A: ${d.Cirrhosis.early_stage.ctp_a_auc.toFixed(3)}`,
    },
    {
      name: `IBD · ${d.IBD.cohort}`,
      n: `${d.IBD.species_cv.n_samples} (${d.IBD.species_cv.n_cases}/${d.IBD.species_cv.n_controls})`,
      sp: `${d.IBD.species_cv.oof_auc.toFixed(3)} [${d.IBD.species_cv.oof_auc_ci95.join("–")}]`,
      mk: `${d.IBD.marker_cv.marker_oof_auc.toFixed(3)} [${d.IBD.marker_cv.marker_oof_ci95.join("–")}]`,
      brier: d.IBD.species_cv.oof_brier.toFixed(4),
      ext: tr
        ? `Sağlıklı Akraba vs Kontrol: ${d.IBD.early_stage.relatives_auc.toFixed(3)} (Danimarka+İspanya ${d.IBD.early_stage.confounded_dk_es_auc.toFixed(3)})`
        : `Healthy Relatives vs Ctrl: ${d.IBD.early_stage.relatives_auc.toFixed(3)} (Denmark+Spain ${d.IBD.early_stage.confounded_dk_es_auc.toFixed(3)})`,
    },
  ];

  document.getElementById("validationSummaryBody").innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td><strong>${r.name}</strong></td>
        <td class="mono">${r.n}</td>
        <td class="mono" style="font-weight:700;color:var(--forest);">${r.sp}</td>
        <td class="mono" style="color:var(--plum);">${r.mk}</td>
        <td class="mono">${r.brier}</td>
        <td style="font-size:12.5px;color:var(--ink-secondary);">${r.ext}</td>
      </tr>
    `
    )
    .join("");
}

/* ==========================================================================
   VIEW 5: PIPELINE, VERIFIED PUBMED CITATIONS & EXPORT
   ========================================================================== */
function renderPipelineAndCitations() {
  const tr = i18n.lang === "tr";
  const steps = tr
    ? [
        { idx: "AŞAMA 01", title: "Tekil Birey & Ülke Temizliği", body: "Nielsen kohortundaki 78 uzunlamasına tekrar örneği subjectID bazında tekilleştirildi; Danimarka–İspanya coğrafi karıştırıcısı ve 71 örtüşen MetaHIT hastası ayıklandı." },
        { idx: "AŞAMA 02", title: "Kat-İçi CLR & Sıfır Sızıntı", body: "Prevalans filtresi (≥8%), Centered Log-Ratio (CLR) dönüşümü, Z-standardizasyonu ve L2 regülarizasyon (λ) seçimi tamamen eğitim katları içinde yapıldı." },
        { idx: "AŞAMA 03", title: "288.347 RefSeq Gen Eşleşmesi", body: "marker_presence.txt.bz2 (3.610 sütun) kesin (dataset_name, sampleID) anahtarıyla eşlendi ve her kat içinde top-250 bakteriyel suş marker geniyle Track B eğitildi." },
        { idx: "AŞAMA 04", title: "Pre-Klinik & Harici Doğrulama", body: "Eğitimde hiç görülmemiş Adenomlar (n=39) ve Pre-Diyabet IGT (n=49) ile ülkeler arası Çin↔İsveç transferi ve Metformin alt grup analizi raporlandı." },
      ]
    : [
        { idx: "STAGE 01", title: "Subject Deduplication & Country Control", body: "Removed 78 longitudinal repeats in Nielsen by subjectID; isolated Spain-only unconfounded IBD subjects and excluded 71 overlapping MetaHIT individuals." },
        { idx: "STAGE 02", title: "Strictly In-Fold CLR & Zero Leakage", body: "Prevalence filtering (≥8%), Centered Log-Ratio (CLR), Z-scaling, and inner 3-fold λ selection are executed strictly inside each outer training fold." },
        { idx: "STAGE 03", title: "288,347 RefSeq Gene Exact Alignment", body: "Aligned marker_presence.txt.bz2 (3,610 cols) via exact (dataset_name, sampleID) keys and screened top-250 strain marker genes strictly inside every CV fold." },
        { idx: "STAGE 04", title: "Pre-Clinical & External Validation", body: "Evaluated unseen Adenomas (n=39), Pre-Diabetes IGT (n=49), cross-country China↔Sweden transfer, and Forslund-style Metformin stratification." },
      ];

  document.getElementById("pipelineStepsGrid").innerHTML = steps
    .map(
      (s) => `
      <div class="step-box">
        <div class="step-idx">${s.idx}</div>
        <h4>${s.title}</h4>
        <p>${s.body}</p>
      </div>
    `
    )
    .join("");

  document.getElementById("citationsGrid").innerHTML = VERIFIED_CITATIONS.map(
    (c) => `
    <div class="citation-item">
      <div style="display:flex;justify-content:space-between;gap:8px;align-items:center;">
        <strong>${c.authors} · <em>${c.journal}</em></strong>
        <a href="https://pubmed.ncbi.nlm.nih.gov/${c.pmid}/" target="_blank" rel="noopener">PMID ${c.pmid} ↗</a>
      </div>
      <div style="color:var(--ink-secondary);">${tr ? c.topic_tr : c.topic_en}</div>
    </div>
  `
  ).join("");
}

function downloadActiveReport() {
  const preds = predictAllDiseases(state.bundle, state.workingAbundances, state.speciesToOperons);
  const meta = state.customSample
    ? { source: "custom_upload", filename: state.customSample.filename }
    : {
        source: "real_metaml_cohort_sample",
        sample_id: state.bundle.real_samples[state.sampleIdx].sample_id,
        cohort: state.bundle.real_samples[state.sampleIdx].cohort,
        true_group: state.blindMode ? "HIDDEN_BLIND_MODE" : state.bundle.real_samples[state.sampleIdx].true_group,
      };

  const payload = {
    tool: "MikroErken — Gut Metagenome Early Risk Atlas",
    disclaimer: "Research & educational risk stratification only; NOT a clinical diagnostic tool.",
    generated_at: new Date().toISOString(),
    sample: meta,
    predictions: Object.fromEntries(
      DISEASE_KEYS.map((dk) => [
        dk,
        {
          probability: +preds[dk].probability.toFixed(4),
          logit: +preds[dk].logit.toFixed(4),
          top_species_drivers: preds[dk].topContribs.slice(0, 8).map((c) => ({
            species: c.species,
            abundance_pct: c.abundance_pct,
            delta_logit: +c.delta_logit.toFixed(4),
            linked_operons: c.operons,
          })),
        },
      ])
    ),
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `mikroerken_risk_report_${meta.sample_id || "custom"}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

init().catch((err) => {
  console.error("MikroErken initialization error:", err);
  document.querySelector(".main-viewport").innerHTML = `
    <div class="card" style="border-left:4px solid var(--terracotta);">
      <h2 class="card-title">Veri Yükleme Hatası</h2>
      <p><code>data/model_bundle.json</code> yüklenemedi: ${err.message}</p>
    </div>
  `;
});
