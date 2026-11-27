/**
 * js/ml_runtime.js
 * Exact bit-compatible JavaScript runtime matching pipeline/train_microbiome_models.py:
 *   - Centered Log-Ratio (CLR) compositional transform (pseudocount = 1e-5)
 *   - Z-score standardization using training-fold mu_clr & sd_clr
 *   - L2-regularized Logistic Regression probability + exact linear log-odds contributions
 *   - MetaPhlAn TSV/CSV parser for custom user sample upload
 */

const PSEUDOCOUNT = 1e-5;

export function sigmoid(z) {
  const clamped = Math.max(-35, Math.min(35, z));
  return 1.0 / (1.0 + Math.exp(-clamped));
}

/**
 * Compute exact risk prediction & per-species additive log-odds waterfall for one disease model.
 * @param {object} deployModel - { species[], mu_clr[], sd_clr[], weights[], intercept }
 * @param {Record<string, number>} abundanceMap - species_name -> relative abundance in % (0..100)
 * @param {Map<string, string[]>} speciesToOperons - species -> operon symbol badges
 */
export function predictDiseaseModel(deployModel, abundanceMap, speciesToOperons = new Map()) {
  const { species, mu_clr, sd_clr, weights, intercept } = deployModel;
  const p = species.length;

  // Step 1: Extract proportions + pseudocount, compute log & geometric mean (CLR)
  const logVals = new Float64Array(p);
  let sumLog = 0.0;
  for (let i = 0; i < p; i++) {
    const relPct = abundanceMap[species[i]] || 0.0;
    const prop = Math.max(0.0, Math.min(1.0, relPct / 100.0)) + PSEUDOCOUNT;
    const lv = Math.log(prop);
    logVals[i] = lv;
    sumLog += lv;
  }
  const meanLog = sumLog / p;

  // Step 2: Standardize CLR and compute exact additive linear log-odds contributions
  let logit = intercept;
  const contributions = new Array(p);
  for (let i = 0; i < p; i++) {
    const clr = logVals[i] - meanLog;
    const z = (clr - mu_clr[i]) / sd_clr[i];
    const delta = weights[i] * z;
    logit += delta;
    contributions[i] = {
      species: species[i],
      abundance_pct: +(abundanceMap[species[i]] || 0.0),
      clr: clr,
      z: z,
      weight: weights[i],
      delta_logit: delta,
      operons: speciesToOperons.get(species[i]) || [],
    };
  }

  const probability = sigmoid(logit);

  // Sort contributions by absolute magnitude for waterfall inspection
  const topContribs = [...contributions]
    .sort((a, b) => Math.abs(b.delta_logit) - Math.abs(a.delta_logit))
    .slice(0, 12);

  return {
    probability,
    logit,
    intercept,
    contributions,
    topContribs,
  };
}

/**
 * Predict all 4 disease models simultaneously for a given species abundance map.
 */
export function predictAllDiseases(bundle, abundanceMap, speciesToOperons) {
  const keys = ["CRC", "T2D", "Cirrhosis", "IBD"];
  const out = {};
  for (const k of keys) {
    if (bundle.deploy_models && bundle.deploy_models[k]) {
      out[k] = predictDiseaseModel(bundle.deploy_models[k], abundanceMap, speciesToOperons);
    }
  }
  return out;
}

/**
 * Build lookup map: species_name -> list of linked bacterial genetic operon symbols.
 */
export function buildSpeciesOperonMap(operons = []) {
  const map = new Map();
  for (const op of operons) {
    for (const sp of op.key_carriers || []) {
      if (!map.has(sp)) map.set(sp, []);
      map.get(sp).push(op.gene_symbol);
    }
  }
  return map;
}

/**
 * Parse an uploaded MetaPhlAn TSV/CSV file into { species_name: abundance_pct }.
 * Supports both full MetaPhlAn taxonomic paths (`k__Bacteria|...|s__Faecalibacterium_prausnitzii\t12.4`)
 * and plain 2-column `Faecalibacterium_prausnitzii,12.4` tables.
 */
export function parseAbundanceTable(text, knownSpeciesSet) {
  const lines = text.split(/\r?\n/);
  const abund = {};
  let parsedRows = 0;
  let matchedModelSpecies = 0;

  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const sep = line.includes("\t") ? "\t" : ",";
    const cols = line.split(sep).map((s) => s.trim());
    if (cols.length < 2) continue;

    let name = cols[0].replace(/^["']|["']$/g, "");
    const val = parseFloat(cols[cols.length - 1]);
    if (!Number.isFinite(val) || val < 0) continue;

    // Extract leaf species if full MetaPhlAn lineage
    if (name.includes("|s__")) {
      if (name.includes("|t__")) continue; // skip strain-level rows
      name = name.split("|s__").pop();
    } else if (name.startsWith("s__")) {
      name = name.slice(3);
    }
    name = name.replace(/\s+/g, "_");

    parsedRows++;
    abund[name] = val;
    if (knownSpeciesSet && knownSpeciesSet.has(name)) {
      matchedModelSpecies++;
    }
  }

  // If user uploaded proportions summing to ~1.0 instead of percentages summing to ~100, rescale gently
  const totalSum = Object.values(abund).reduce((acc, v) => acc + v, 0);
  if (parsedRows > 3 && totalSum > 0 && totalSum <= 1.25) {
    for (const k of Object.keys(abund)) {
      abund[k] = +(abund[k] * 100.0).toFixed(4);
    }
  }

  return {
    abundances: abund,
    parsedRows,
    matchedModelSpecies,
  };
}

/**
 * Format species name cleanly for display (e.g. Faecalibacterium_prausnitzii -> F. prausnitzii or full italic).
 */
export function formatSpeciesName(sp, short = false) {
  if (!sp) return "";
  const clean = sp.replace(/_/g, " ");
  if (!short) return clean;
  const parts = clean.split(" ");
  if (parts.length >= 2 && parts[0].length > 2) {
    return `${parts[0][0]}. ${parts.slice(1).join(" ")}`;
  }
  return clean;
}
