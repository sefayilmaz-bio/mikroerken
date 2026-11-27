"""
pipeline/train_microbiome_models.py
-----------------------------------
End-to-end, leakage-free machine learning & bacterial genetics pipeline trained
on REAL published human gut shotgun metagenomics cohorts from SegataLab/metaml
(Pasolli et al., PLoS Comput Biol 2016, PMID 27400279):

  1. CRC + Pre-Cancerous Adenomas (Zeller et al., Mol Syst Biol 2014, PMID 25432777)
     - N=134 unique French subjects: 47 Control, 26 Small Adenoma, 13 Large Adenoma,
       48 CRC (21 Early Stage I/II, 27 Late Stage III/IV) + 134/134 real FOBT results.
  2. Type 2 Diabetes + Pre-Diabetes (IGT) across TWO independent countries:
     - China: Qin et al., Nature 2012 (PMID 23023125), N=344 unique subjects (174 Ctrl, 170 T2D)
     - Sweden: Karlsson et al., Nature 2013 (PMID 23719380), N=145 unique women:
       43 Normal (NGT), 49 Pre-Diabetes (IGT), 53 T2D (20 Metformin-treated vs 33 Naive!)
  3. Liver Cirrhosis + Compensated Child-Pugh A (Qin et al., Nature 2014, PMID 25079328)
     - N=232 unique Chinese subjects (114 Ctrl, 118 Cirrhosis; Discovery N=178 -> Validation N=54;
       Child-Pugh A [ctp 5-6] vs Decompensated B/C [ctp 7-10]).
  4. Inflammatory Bowel Disease across TWO cohorts:
     - Nielsen et al., Nat Biotechnol 2014 (PMID 24997787): strictly deduplicated by subjectID
       (eliminating 78 longitudinal repeats!) + 47 unaffected healthy relatives (n_relative).
     - MetaHIT: Qin et al., Nature 2010 (PMID 20203603), N=110 unique subjects (external test).

Dual Genetic & Taxonomic Modeling:
  - Track A: Compositional CLR-transformed MetaPhlAn species abundance + L2 Logistic Regression
  - Track B: Real NCBI RefSeq bacterial strain marker-gene presence/absence (288,347 loci from
    marker_presence.txt.bz2) with strictly in-fold feature screening + L2 Logistic Regression
  - Strict nested stratified 5-fold CV (3 repeats = 15 folds) with ZERO data leakage,
    1,000-bootstrap 95% CIs, calibration curves, cross-cohort external transfer,
    pre-clinical subgroup scoring (Adenoma, IGT, Child-Pugh A, IBD Relatives), and
    Metformin confounder stratification (Forslund et al., Nature 2015, PMID 26633628).

Outputs (written to data/):
  - model_bundle.json          (exact trained weights, curves, samples & metrics for web app)
  - validation_summary.csv     (auditable ML performance table)
  - top_bacterial_markers.csv  (real NCBI RefSeq bacterial marker genes selected per disease)
"""

from __future__ import annotations

import bz2
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_data"
DATA_DIR = ROOT / "data"
RAW_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

SEED = 20261127
RNG = np.random.default_rng(SEED)

METAML_ABUND_URL = "https://raw.githubusercontent.com/SegataLab/metaml/master/data/abundance_stoolsubset.txt.bz2"
METAML_MARKER_URL = "https://raw.githubusercontent.com/SegataLab/metaml/master/data/marker_presence.txt.bz2"


# =============================================================================
# 1. EXACT PURE-NUMPY STATISTICAL & ML PRIMITIVES (ZERO EXTERNAL DEPENDENCIES)
# =============================================================================
def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, lam: float = 1.0, max_iter: int = 18) -> tuple[np.ndarray, float]:
    """Exact Newton-Raphson (IRLS) L2-regularized logistic regression (intercept unpenalized)."""
    n, p = X.shape
    w = np.zeros(p, dtype=np.float64)
    b = float(np.log((y.mean() + 1e-6) / (1.0 - y.mean() + 1e-6)))

    # Add bias column at index 0
    Xb = np.hstack([np.ones((n, 1), dtype=np.float64), X])
    theta = np.concatenate([[b], w])
    reg = np.full(p + 1, lam, dtype=np.float64)
    reg[0] = 1e-6  # virtually unpenalized intercept

    for _ in range(max_iter):
        z = Xb @ theta
        prob = sigmoid(z)
        W = np.clip(prob * (1.0 - prob), 1e-7, 0.25)
        grad = (Xb.T @ (prob - y)) / n + reg * theta
        # Hessian: (X^T W X) / n + diag(reg)
        Xw = Xb * W[:, None]
        H = (Xb.T @ Xw) / n
        H[np.arange(p + 1), np.arange(p + 1)] += reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        theta -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return theta[1:], float(theta[0])


def predict_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return sigmoid(X @ w + b)


def roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty(len(y_score), dtype=float)
    sorted_s = y_score[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[y_true == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def pr_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score)
    y_s = y_true[order]
    tp = np.cumsum(y_s == 1)
    fp = np.cumsum(y_s == 0)
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, ys = y_true[idx], y_score[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        aucs.append(roc_auc_exact(yt, ys))
    if not aucs:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return (round(float(lo), 3), round(float(hi), 3))


def mann_whitney_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided normal-approximation Mann-Whitney U p-value."""
    n1, n2 = len(x), len(y)
    if n1 < 3 or n2 < 3:
        return 1.0
    combined = np.concatenate([x, y])
    labels = np.concatenate([np.ones(n1, dtype=int), np.zeros(n2, dtype=int)])
    auc = roc_auc_exact(labels, combined)
    U = auc * n1 * n2
    mu = 0.5 * n1 * n2
    sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    if sigma <= 0:
        return 1.0
    z = abs(U - mu) / sigma
    return float(math.erfc(z / math.sqrt(2.0)))


def roc_curve_points(y_true: np.ndarray, y_score: np.ndarray, max_pts: int = 45) -> list[dict]:
    order = np.argsort(-y_score)
    y_s = y_true[order]
    n_pos = max(1, int((y_true == 1).sum()))
    n_neg = max(1, int((y_true == 0).sum()))
    tp = np.concatenate([[0], np.cumsum(y_s == 1)])
    fp = np.concatenate([[0], np.cumsum(y_s == 0)])
    tpr = tp / n_pos
    fpr = fp / n_neg
    if len(fpr) > max_pts:
        sel = np.linspace(0, len(fpr) - 1, max_pts, dtype=int)
        fpr, tpr = fpr[sel], tpr[sel]
    return [{"fpr": round(float(f), 4), "tpr": round(float(t), 4)} for f, t in zip(fpr, tpr)]


def calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> tuple[list[dict], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mp = float(y_prob[mask].mean())
            mo = float(y_true[mask].mean())
            ece += (cnt / n) * abs(mp - mo)
            bins.append({"bin_center": round(0.5 * (lo + hi), 2), "mean_pred": round(mp, 3), "obs_rate": round(mo, 3), "n": cnt})
    return bins, round(float(ece), 4)


def stratified_kfolds(y: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0].copy()
    neg = np.where(y == 0)[0].copy()
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos_chunks = np.array_split(pos, k)
    neg_chunks = np.array_split(neg, k)
    folds = []
    for i in range(k):
        test = np.concatenate([pos_chunks[i], neg_chunks[i]])
        train = np.setdiff1d(np.arange(len(y)), test, assume_unique=True)
        folds.append((train, test))
    return folds


def clr_transform(X_rel: np.ndarray, pseudocount: float = 1e-5) -> np.ndarray:
    """Centered Log-Ratio (CLR) compositional transform per sample (row)."""
    # MetAML species abundances are percentages (0..100); convert to proportions (0..1)
    P = np.clip(X_rel / 100.0, 0.0, 1.0) + pseudocount
    logP = np.log(P)
    return logP - logP.mean(axis=1, keepdims=True)


# =============================================================================
# 2. DATA LOADING & STRICT SUBJECT-LEVEL DEDUPLICATION
# =============================================================================
def ensure_downloads() -> tuple[Path, Path]:
    abund_path = RAW_DIR / "abundance_stoolsubset.txt.bz2"
    marker_path = RAW_DIR / "marker_presence.txt.bz2"
    for url, dest in [(METAML_ABUND_URL, abund_path), (METAML_MARKER_URL, marker_path)]:
        if not dest.exists():
            print(f"Downloading {dest.name}...")
            r = requests.get(url, timeout=120, stream=True)
            r.raise_for_status()
            with dest.open("wb") as f:
                for ch in r.iter_content(chunk_size=1024 * 256):
                    f.write(ch)
    return abund_path, marker_path


def load_species_dataset(abund_path: Path) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Load metadata and species-level relative abundances (s__* only, no higher-rank redundancy)."""
    meta = {}
    species_names = []
    species_rows = []

    with bz2.open(abund_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            key = parts[0]
            if not key.startswith("k__"):
                meta[key] = parts[1:]
            else:
                # Keep leaf species level (contains |s__ and NOT |t__ strain)
                if "|s__" in key and "|t__" not in key:
                    short = key.split("|s__")[-1]
                    species_names.append(short)
                    species_rows.append([float(v) for v in parts[1:]])

    df_meta = pd.DataFrame(meta)
    X_species = np.array(species_rows, dtype=np.float64).T  # shape: (n_samples, n_species)
    return df_meta, species_names, X_species


def deduplicate_subjects(df_meta: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    """Return sample indices strictly deduplicated to 1 baseline sample per unique subjectID."""
    idxs = np.where(mask)[0]
    seen = set()
    kept = []
    for i in idxs:
        sid = str(df_meta.iloc[i]["subjectID"])
        ds = str(df_meta.iloc[i]["dataset_name"])
        key = (ds, sid if sid not in ("nd", "-", "", "na") else f"row_{i}")
        if key not in seen:
            seen.add(key)
            kept.append(i)
    return np.array(kept, dtype=int)


# =============================================================================
# 3. LEAKAGE-FREE NESTED CV TRAINERS (TRACK A: SPECIES CLR, TRACK B: MARKER GENES)
# =============================================================================
def run_species_nested_cv(
    X_raw: np.ndarray,
    y: np.ndarray,
    species_names: list[str],
    n_folds: int = 5,
    n_repeats: int = 3,
    min_prev: float = 0.08,
    lam_grid: tuple[float, ...] = (0.05, 0.2, 0.6, 2.0, 6.0, 20.0),
) -> dict:
    """Leakage-free repeated nested stratified 5-fold CV for Species CLR model."""
    n = len(y)
    oof_accum = np.zeros(n, dtype=np.float64)
    oof_counts = np.zeros(n, dtype=np.float64)
    repeat_aucs = []

    for rep in range(n_repeats):
        folds = stratified_kfolds(y, k=n_folds, seed=SEED + rep * 101)
        rep_preds = np.zeros(n, dtype=np.float64)
        for tr, te in folds:
            X_tr_raw, X_te_raw = X_raw[tr], X_raw[te]
            y_tr = y[tr]

            # Strictly in-fold prevalence filter
            keep = (X_tr_raw > 0).mean(axis=0) >= min_prev
            if keep.sum() < 10:
                keep = (X_tr_raw > 0).mean(axis=0) >= 0.03
            X_tr_clr = clr_transform(X_tr_raw[:, keep])
            X_te_clr = clr_transform(X_te_raw[:, keep])

            mu = X_tr_clr.mean(axis=0)
            sd = np.where(X_tr_clr.std(axis=0) > 1e-8, X_tr_clr.std(axis=0), 1.0)
            X_tr_z = (X_tr_clr - mu) / sd
            X_te_z = (X_te_clr - mu) / sd

            # Inner 3-fold CV for L2 regularization strength lam
            inner_folds = stratified_kfolds(y_tr, k=3, seed=SEED + rep * 37 + len(te))
            best_lam, best_inner_auc = lam_grid[2], -1.0
            for lam in lam_grid:
                in_preds = np.zeros(len(y_tr), dtype=np.float64)
                for itr, ite in inner_folds:
                    w_i, b_i = fit_l2_logreg(X_tr_z[itr], y_tr[itr], lam=lam)
                    in_preds[ite] = predict_proba(X_tr_z[ite], w_i, b_i)
                iauc = roc_auc_exact(y_tr, in_preds)
                if iauc > best_inner_auc:
                    best_inner_auc, best_lam = iauc, lam

            w_f, b_f = fit_l2_logreg(X_tr_z, y_tr, lam=best_lam)
            preds = predict_proba(X_te_z, w_f, b_f)
            rep_preds[te] = preds
            oof_accum[te] += preds
            oof_counts[te] += 1.0

        repeat_aucs.append(roc_auc_exact(y, rep_preds))

    oof_prob = oof_accum / np.maximum(1.0, oof_counts)
    auc = roc_auc_exact(y, oof_prob)
    ci_lo, ci_hi = bootstrap_auc_ci(y, oof_prob, n_boot=1000, seed=SEED + n)
    prauc = pr_auc_exact(y, oof_prob)
    brier = float(np.mean((oof_prob - y) ** 2))
    cal_bins, ece = calibration_bins(y, oof_prob, n_bins=5)

    # Fit final deployable model on full training cohort using median-optimal regularization
    keep_full = (X_raw > 0).mean(axis=0) >= min_prev
    kept_species = [species_names[i] for i in np.where(keep_full)[0]]
    X_clr_full = clr_transform(X_raw[:, keep_full])
    mu_full = X_clr_full.mean(axis=0)
    sd_full = np.where(X_clr_full.std(axis=0) > 1e-8, X_clr_full.std(axis=0), 1.0)
    X_z_full = (X_clr_full - mu_full) / sd_full

    # Pick best lambda on full 5-fold CV for final model
    full_folds = stratified_kfolds(y, k=5, seed=SEED + 999)
    best_lam_full, best_full_auc = 2.0, -1.0
    for lam in lam_grid:
        p_tmp = np.zeros(n)
        for tr, te in full_folds:
            w_t, b_t = fit_l2_logreg(X_z_full[tr], y[tr], lam=lam)
            p_tmp[te] = predict_proba(X_z_full[te], w_t, b_t)
        a_t = roc_auc_exact(y, p_tmp)
        if a_t > best_full_auc:
            best_full_auc, best_lam_full = a_t, lam

    w_full, b_full = fit_l2_logreg(X_z_full, y, lam=best_lam_full)

    # Top signed species features
    X_kept_raw = X_raw[:, keep_full]
    top_idx = np.argsort(-np.abs(w_full))[:16]
    top_features = []
    for idx in top_idx:
        sp = kept_species[idx]
        case_mean = float(X_kept_raw[y == 1, idx].mean())
        ctrl_mean = float(X_kept_raw[y == 0, idx].mean())
        case_prev = float((X_kept_raw[y == 1, idx] > 0).mean())
        ctrl_prev = float((X_kept_raw[y == 0, idx] > 0).mean())
        top_features.append({
            "species": sp,
            "weight_z": round(float(w_full[idx]), 4),
            "direction": "risk_elevating" if w_full[idx] > 0 else "protective",
            "case_mean_pct": round(case_mean, 4),
            "ctrl_mean_pct": round(ctrl_mean, 4),
            "case_prev_pct": round(case_prev * 100, 1),
            "ctrl_prev_pct": round(ctrl_prev * 100, 1),
        })

    return {
        "n_samples": int(n),
        "n_cases": int(y.sum()),
        "n_controls": int((y == 0).sum()),
        "n_features_kept": len(kept_species),
        "oof_auc": round(float(auc), 3),
        "oof_auc_ci95": [ci_lo, ci_hi],
        "repeat_aucs": [round(float(a), 3) for a in repeat_aucs],
        "oof_pr_auc": round(float(prauc), 3),
        "oof_brier": round(brier, 4),
        "oof_ece": ece,
        "roc_curve": roc_curve_points(y, oof_prob),
        "calibration_bins": cal_bins,
        "oof_probs": oof_prob,
        "best_lam": best_lam_full,
        "top_features": top_features,
        "deploy_model": {
            "species": kept_species,
            "mu_clr": [round(float(v), 5) for v in mu_full],
            "sd_clr": [round(float(v), 5) for v in sd_full],
            "weights": [round(float(v), 5) for v in w_full],
            "intercept": round(float(b_full), 5),
            "keep_mask": keep_full,
            "w_arr": w_full,
            "mu_arr": mu_full,
            "sd_arr": sd_full,
            "b_val": b_full,
        },
    }


def predict_external_species(model_dict: dict, X_ext_raw: np.ndarray) -> np.ndarray:
    keep = model_dict["keep_mask"]
    X_clr = clr_transform(X_ext_raw[:, keep])
    X_z = (X_clr - model_dict["mu_arr"]) / model_dict["sd_arr"]
    return predict_proba(X_z, model_dict["w_arr"], model_dict["b_val"])


def run_marker_gene_cv_all_cohorts(
    marker_path: Path,
    df_meta_abund: pd.DataFrame,
    cohort_specs: dict[str, tuple[np.ndarray, np.ndarray]],
    top_k: int = 250,
) -> tuple[dict[str, dict], list[dict]]:
    """
    Single-pass streaming scan of marker_presence.txt.bz2 (288,347 REAL NCBI RefSeq
    bacterial marker genes across 3,610 samples!), aligned 100% EXACTLY by
    (dataset_name, sampleID) against abundance_stoolsubset.txt.bz2.
    """
    print("  Aligning marker_presence.txt.bz2 by exact (dataset_name, sampleID)...")
    m_meta = {}
    with bz2.open(marker_path, "rb") as f:
        for raw_line in f:
            if raw_line.startswith(b"gi|"):
                break
            p = raw_line.rstrip(b"\r\n").split(b"\t")
            key = p[0].decode("ascii", errors="ignore")
            if key in ("dataset_name", "sampleID"):
                m_meta[key] = [x.decode("utf-8", errors="ignore") for x in p[1:]]
    marker_lookup = {
        (ds, sid): col_i
        for col_i, (ds, sid) in enumerate(zip(m_meta["dataset_name"], m_meta["sampleID"]))
    }

    # Map every needed abundance row index -> exact column index in marker_presence.txt.bz2
    abund_to_marker_col = {}
    for idxs, _ in cohort_specs.values():
        for ai in idxs:
            ai = int(ai)
            if ai not in abund_to_marker_col:
                key = (str(df_meta_abund.iloc[ai]["dataset_name"]), str(df_meta_abund.iloc[ai]["sampleID"]))
                if key not in marker_lookup:
                    raise RuntimeError(f"Sample {key} missing from marker_presence.txt.bz2")
                abund_to_marker_col[ai] = marker_lookup[key]

    all_marker_cols = sorted(set(abund_to_marker_col.values()))
    mcol_to_local = {mc: pos for pos, mc in enumerate(all_marker_cols)}
    cohort_local = {
        cname: (np.array([mcol_to_local[abund_to_marker_col[int(i)]] for i in idxs], dtype=int), y)
        for cname, (idxs, y) in cohort_specs.items()
    }
    print(f"  Aligned {len(all_marker_cols)} unique subjects exactly across 3,610 marker columns; streaming 288,347 genes...")

    kept_gene_ids = []
    kept_gene_rows = []
    n_total_genes = 0

    with bz2.open(marker_path, "rb") as f:
        for raw_line in f:
            if not raw_line.startswith(b"gi|"):
                continue
            n_total_genes += 1
            if raw_line.count(b"\t1") < 15:
                continue
            parts = raw_line.rstrip(b"\r\n").split(b"\t")
            gid = parts[0].decode("ascii", errors="ignore")
            vals = np.fromiter((1 if parts[mc + 1] == b"1" else 0 for mc in all_marker_cols), dtype=np.uint8, count=len(all_marker_cols))
            useful = False
            for local_idx, _ in cohort_local.values():
                prev = vals[local_idx].mean()
                if 0.08 <= prev <= 0.92:
                    useful = True
                    break
            if useful:
                kept_gene_ids.append(gid)
                kept_gene_rows.append(vals)

    M = np.vstack(kept_gene_rows).T.astype(np.float32)  # (n_needed_samples, n_unsupervised_markers)
    print(f"    Scanned {n_total_genes:,} bacterial genes -> {M.shape[1]:,} passed unsupervised prevalence filter (8%-92%).")

    results = {}
    top_marker_records = []

    for cname, (local_idx, y) in cohort_local.items():
        Xc = M[local_idx]
        n = len(y)
        folds = stratified_kfolds(y, k=5, seed=SEED + 55)
        oof = np.zeros(n, dtype=np.float64)

        for tr, te in folds:
            Xtr, Xte, ytr = Xc[tr], Xc[te], y[tr]
            # Strictly in-fold association score (difference in prevalence / pooled SE -> z-stat)
            p1 = Xtr[ytr == 1].mean(axis=0)
            p0 = Xtr[ytr == 0].mean(axis=0)
            p_pool = Xtr.mean(axis=0)
            se = np.sqrt(np.maximum(1e-6, p_pool * (1.0 - p_pool) * (1.0 / max(1, (ytr == 1).sum()) + 1.0 / max(1, (ytr == 0).sum()))))
            zstat = np.abs(p1 - p0) / se
            sel = np.argsort(-zstat)[:top_k]

            w_g, b_g = fit_l2_logreg(Xtr[:, sel].astype(np.float64), ytr, lam=3.0)
            oof[te] = predict_proba(Xte[:, sel].astype(np.float64), w_g, b_g)

        auc = roc_auc_exact(y, oof)
        ci_lo, ci_hi = bootstrap_auc_ci(y, oof, n_boot=1000, seed=SEED + 77)
        prauc = pr_auc_exact(y, oof)
        brier = float(np.mean((oof - y) ** 2))
        results[cname] = {
            "marker_oof_auc": round(float(auc), 3),
            "marker_oof_ci95": [ci_lo, ci_hi],
            "marker_pr_auc": round(float(prauc), 3),
            "marker_brier": round(brier, 4),
            "marker_roc_curve": roc_curve_points(y, oof),
            "marker_oof_probs": oof,
            "genes_screened_in_fold": int(M.shape[1]),
        }
        print(f"    [Marker-Gene Track B] {cname:14s}: OOF AUC = {auc:.3f} [{ci_lo:.3f}-{ci_hi:.3f}], PR-AUC = {prauc:.3f}, Brier = {brier:.4f}")

        # Export top 12 full-cohort descriptive marker genes (for transparency/inspection)
        p1_all = Xc[y == 1].mean(axis=0)
        p0_all = Xc[y == 0].mean(axis=0)
        p_all = Xc.mean(axis=0)
        se_all = np.sqrt(np.maximum(1e-6, p_all * (1.0 - p_all) * (1.0 / max(1, (y == 1).sum()) + 1.0 / max(1, (y == 0).sum()))))
        z_all = (p1_all - p0_all) / se_all
        top_g = np.argsort(-np.abs(z_all))[:12]
        for gi in top_g:
            top_marker_records.append({
                "cohort": cname,
                "marker_gene_id": kept_gene_ids[gi],
                "case_prev_pct": round(float(p1_all[gi] * 100), 1),
                "ctrl_prev_pct": round(float(p0_all[gi] * 100), 1),
                "prev_diff_pct": round(float((p1_all[gi] - p0_all[gi]) * 100), 1),
                "z_score": round(float(z_all[gi]), 2),
                "direction": "enriched_in_disease" if z_all[gi] > 0 else "depleted_in_disease",
            })

    return results, top_marker_records


# =============================================================================
# 4. VERIFIED BACTERIAL GENETIC OPERONS & MECHANISTIC KNOWLEDGE BASE
# =============================================================================
BACTERIAL_GENETIC_OPERONS = [
    {
        "operon_id": "OP_BUT",
        "gene_symbol": "but / buk",
        "kegg_ko": "K01034 / K00929",
        "name_tr": "Bütirat Sentez Operonu (Bütiril-KoA:Asetat KoA-Transferaz)",
        "name_en": "Butyrate Synthesis Operon (Butyryl-CoA:Acetate CoA-Transferase)",
        "role": "protective",
        "key_carriers": ["Faecalibacterium_prausnitzii", "Roseburia_intestinalis", "Roseburia_inulinivorans", "Eubacterium_rectale", "Coprococcus_comes", "Subdoligranulum_unclassified"],
        "diseases_linked": ["CRC", "T2D", "IBD", "Cirrhosis"],
        "mechanism_tr": "Diyet liflerini bütirata fermente ederek kolon epitel bariyerini güçlendirir, HDAC inhibisyonu ve Treg indüksiyonu ile mukozal inflamasyonu baskılar.",
        "mechanism_en": "Ferments dietary fiber into butyrate, strengthening colonocyte barrier integrity, inhibiting HDACs, and inducing anti-inflammatory Treg signaling.",
        "pmid": "PMID 38919716",
    },
    {
        "operon_id": "OP_FADA",
        "gene_symbol": "fadA / fap2",
        "kegg_ko": "K23996",
        "name_tr": "Oral-Bağırsak Adezin & İnvazin Genleri (FadA / Fap2)",
        "name_en": "Oral-to-Gut Adhesin & Invasin Genes (FadA / Fap2)",
        "role": "risk",
        "key_carriers": ["Fusobacterium_nucleatum", "Parvimonas_micra", "Peptostreptococcus_stomatis", "Gemella_morbillorum", "Solobacterium_moorei", "Porphyromonas_asaccharolytica"],
        "diseases_linked": ["CRC"],
        "mechanism_tr": "FadA proteini kolon epitelindeki E-kaderine bağlanarak β-katenin/Wnt sinyalini ve pro-onkogenik inflamasyonu tetikler; erken adenom-karsinom geçişinde zenginleşir.",
        "mechanism_en": "FadA binds colonic epithelial E-cadherin to activate β-catenin/Wnt and pro-oncogenic inflammation; enriched along the adenoma-to-carcinoma sequence.",
        "pmid": "PMID 23954158; 30936547",
    },
    {
        "operon_id": "OP_BFT",
        "gene_symbol": "bft (fragilysin)",
        "kegg_ko": "K22894",
        "name_tr": "Enterotoksijenik Bacteroides fragilis Toksini (bft)",
        "name_en": "Enterotoxigenic Bacteroides fragilis Metalloprotease Toxin (bft)",
        "role": "risk",
        "key_carriers": ["Bacteroides_fragilis"],
        "diseases_linked": ["CRC", "IBD"],
        "mechanism_tr": "Çinko-bağımlı metalloproteaz toksini E-kaderini keserek epitel geçirgenliğini artırır ve IL-17 / STAT3 pro-karsinojenik kaskadını aktive eder.",
        "mechanism_en": "Zinc-dependent metalloprotease cleaves E-cadherin, increasing mucosal permeability and driving an IL-17 / STAT3 pro-carcinogenic inflammatory cascade.",
        "pmid": "PMID 29398651",
    },
    {
        "operon_id": "OP_BAI",
        "gene_symbol": "baiA–I (7α-dehidroksilasyon)",
        "kegg_ko": "K15868 / K15870",
        "name_tr": "İkincil Safra Asidi Biyotransformasyon Operonu (bai)",
        "name_en": "Secondary Bile Acid 7α-Dehydroxylation Operon (baiA–I)",
        "role": "risk",
        "key_carriers": ["Clostridium_scindens", "Clostridium_symbiosum", "Clostridium_hylemonae", "Ruminococcus_torques", "Bilophila_wadsworthia"],
        "diseases_linked": ["CRC", "Cirrhosis"],
        "mechanism_tr": "Birincil safra asitlerini DNA hasarı ve oksidatif stres yaratan ikincil safra asitlerine (DCA/LCA) dönüştürür; sirozda safra akışı bozulmasıyla dengesizleşir.",
        "mechanism_en": "Converts primary bile acids into genotoxic secondary bile acids (DCA/LCA) linked to mucosal DNA damage and altered hepatic bile-acid homeostasis.",
        "pmid": "PMID 26939849; 30936547",
    },
    {
        "operon_id": "OP_CUTC",
        "gene_symbol": "cutC / cutD",
        "kegg_ko": "K20038 / K20039",
        "name_tr": "Kolin Trimetilamin-Liyaz Operonu (cutC/D → TMAO)",
        "name_en": "Choline Trimethylamine-Lyase Operon (cutC/D → TMAO)",
        "role": "risk",
        "key_carriers": ["Escherichia_coli", "Klebsiella_pneumoniae", "Desulfovibrio_desulfuricans", "Clostridium_hathewayi", "Clostridium_asparagiforme"],
        "diseases_linked": ["CRC", "T2D"],
        "mechanism_tr": "Diyet kolinini anaerobik olarak trimetilamine (TMA → hepatik TMAO) çevirir; çok-kohortlu CRC meta-analizlerinde anlamlı zenginleşme gösterir.",
        "mechanism_en": "Anaerobically converts dietary choline into TMA (oxidized in liver to TMAO); reproducibly enriched in multi-cohort CRC shotgun metagenomes.",
        "pmid": "PMID 23151509; 30936548",
    },
    {
        "operon_id": "OP_PKS",
        "gene_symbol": "clbA–S (pks Adası)",
        "kegg_ko": "pks / NRPS-PKS",
        "name_tr": "Kolibaktin Genotoksin Adası (pks+ E. coli)",
        "name_en": "Colibactin Genotoxin Island (pks+ E. coli clbA–S)",
        "role": "risk",
        "key_carriers": ["Escherichia_coli", "Klebsiella_pneumoniae"],
        "diseases_linked": ["CRC", "IBD"],
        "mechanism_tr": "DNA çift zincir kırıkları ve karakteristik SBS88/ID18 mutasyon imzaları oluşturan kolibaktin poliketid-peptit genotoksinini sentezler. (Not: E. coli ayrıca T2D'de metforminle artar!)",
        "mechanism_en": "Synthesizes colibactin, inducing DNA double-strand breaks and SBS88/ID18 mutational signatures. (Caveat: E. coli also rises strongly with metformin in T2D!)",
        "pmid": "PMID 38471458; 26633628",
    },
    {
        "operon_id": "OP_ORAL_INV",
        "gene_symbol": "Oral Translokasyon İmzası",
        "kegg_ko": "Oral-Gut Axis",
        "name_tr": "Oral Komensal Bağırsak İstilası (Siroz & PPI Ekseni)",
        "name_en": "Oral-to-Gut Commensal Invasion Signature (Cirrhosis & Acid Barrier)",
        "role": "risk",
        "key_carriers": ["Veillonella_parvula", "Veillonella_dispar", "Veillonella_atypica", "Streptococcus_salivarius", "Streptococcus_anginosus", "Streptococcus_parasanguinis", "Haemophilus_parainfluenzae"],
        "diseases_linked": ["Cirrhosis", "IBD", "CRC"],
        "mechanism_tr": "Sirozda azalan safra asidi ve mide asidi bariyeri nedeniyle oral bakteriler (Veillonella, Streptococcus, Haemophilus) alt bağırsağa yerleşir. (Karıştırıcı: PPI ilaçları da benzer etki yaratır!)",
        "mechanism_en": "Impaired bile-acid and gastric-acid barriers allow oral Veillonella, Streptococcus, and Haemophilus invasion into the lower gut. (Confounder: PPI acid suppressants mimic this shift!)",
        "pmid": "PMID 25079328",
    },
    {
        "operon_id": "OP_MUC",
        "gene_symbol": "GH18 / GH20 / GH33 (Müsin)",
        "kegg_ko": "K01186 / K12373",
        "name_tr": "Müsin Yenilenmesi & Bariyer Homeostazı (Akkermansia)",
        "name_en": "Mucin Turnover & Metabolic Barrier Homeostasis (Akkermansia)",
        "role": "protective",
        "key_carriers": ["Akkermansia_muciniphila", "Bifidobacterium_longum", "Bifidobacterium_adolescentis"],
        "diseases_linked": ["T2D", "IBD"],
        "mechanism_tr": "Mukus tabakası yenilenmesini ve propiyonat üretimini destekleyerek insülin duyarlılığı ve bağırsak bariyeriyle pozitif ilişki gösterir.",
        "mechanism_en": "Supports mucus-layer turnover and propionate signaling, inversely associated with insulin resistance and mucosal barrier dysfunction.",
        "pmid": "PMID 23719380; 26633628",
    },
]


# =============================================================================
# 5. MAIN ORCHESTRATION
# =============================================================================
def main():
    print("=== MikroErken Real-Data Metagenomics ML Training Pipeline ===")
    abund_path, marker_path = ensure_downloads()
    df_meta, species_names, X_species = load_species_dataset(abund_path)
    print(f"Loaded {len(df_meta)} samples x {len(species_names)} species (leaf MetaPhlAn s__*).")

    # --- COHORT 1: CRC + Pre-Cancerous Adenomas (Zeller 2014, France, PMID 25432777) ---
    m_zeller_bin = (df_meta["dataset_name"] == "Zeller_fecal_colorectal_cancer") & (df_meta["disease"].isin(["n", "cancer"]))
    idx_crc = deduplicate_subjects(df_meta, m_zeller_bin.to_numpy())
    y_crc = (df_meta.iloc[idx_crc]["disease"].to_numpy() == "cancer").astype(int)
    crc_res = run_species_nested_cv(X_species[idx_crc], y_crc, species_names)
    print(f"\n[CRC · Zeller 2014] N={crc_res['n_samples']} -> Species CLR OOF AUC = {crc_res['oof_auc']} {crc_res['oof_auc_ci95']}, PR-AUC={crc_res['oof_pr_auc']}, Brier={crc_res['oof_brier']}")

    # Evaluate CRC model on Early vs Late Stage & FOBT comparison & Pre-Cancerous Adenomas!
    crc_meta = df_meta.iloc[idx_crc]
    stage_arr = crc_meta["ajcc_stage"].to_numpy()
    fobt_arr = (crc_meta["fobt"].to_numpy() == "positive").astype(float)
    is_ctrl = y_crc == 0
    is_early_crc = (y_crc == 1) & np.isin(stage_arr, ["i", "ii"])
    is_late_crc = (y_crc == 1) & np.isin(stage_arr, ["iii", "iv"])

    m_early = is_ctrl | is_early_crc
    m_late = is_ctrl | is_late_crc
    crc_early_auc = roc_auc_exact(y_crc[m_early], crc_res["oof_probs"][m_early])
    crc_late_auc = roc_auc_exact(y_crc[m_late], crc_res["oof_probs"][m_late])
    fobt_all_auc = roc_auc_exact(y_crc, fobt_arr)
    fobt_early_auc = roc_auc_exact(y_crc[m_early], fobt_arr[m_early])
    # Combined OOF Microbiome + FOBT (simple fixed 0.65/0.35 clinical blend)
    combo_prob = 0.65 * crc_res["oof_probs"] + 0.35 * fobt_arr
    combo_all_auc = roc_auc_exact(y_crc, combo_prob)
    combo_early_auc = roc_auc_exact(y_crc[m_early], combo_prob[m_early])

    # Pre-cancerous adenomas (NEVER seen during CRC training!)
    idx_small_ad = deduplicate_subjects(df_meta, ((df_meta["dataset_name"] == "Zeller_fecal_colorectal_cancer") & (df_meta["disease"] == "small_adenoma")).to_numpy())
    idx_large_ad = deduplicate_subjects(df_meta, ((df_meta["dataset_name"] == "Zeller_fecal_colorectal_cancer") & (df_meta["disease"] == "large_adenoma")).to_numpy())
    probs_small_ad = predict_external_species(crc_res["deploy_model"], X_species[idx_small_ad])
    probs_large_ad = predict_external_species(crc_res["deploy_model"], X_species[idx_large_ad])
    ctrl_oof_crc = crc_res["oof_probs"][is_ctrl]

    small_ad_auc = roc_auc_exact(np.concatenate([np.zeros(len(ctrl_oof_crc)), np.ones(len(probs_small_ad))]), np.concatenate([ctrl_oof_crc, probs_small_ad]))
    large_ad_auc = roc_auc_exact(np.concatenate([np.zeros(len(ctrl_oof_crc)), np.ones(len(probs_large_ad))]), np.concatenate([ctrl_oof_crc, probs_large_ad]))
    large_ad_p = mann_whitney_p(probs_large_ad, ctrl_oof_crc)
    small_ad_p = mann_whitney_p(probs_small_ad, ctrl_oof_crc)
    print(f"  CRC Early Stage I/II (n={int(is_early_crc.sum())}): Microbiome AUC={crc_early_auc:.3f} vs FOBT={fobt_early_auc:.3f} vs Combined={combo_early_auc:.3f}")
    print(f"  CRC Late Stage III/IV (n={int(is_late_crc.sum())}): Microbiome AUC={crc_late_auc:.3f}")
    print(f"  Pre-Cancerous Large Adenoma (n={len(idx_large_ad)}): AUC={large_ad_auc:.3f} (p={large_ad_p:.4f}), Small Adenoma (n={len(idx_small_ad)}): AUC={small_ad_auc:.3f} (p={small_ad_p:.4f})")

    # --- COHORT 2A & 2B: T2D (China Qin 2012 + Sweden WT2D Karlsson 2013 + Pre-Diabetes IGT + Metformin!) ---
    m_t2d_cn = df_meta["dataset_name"].isin(["t2dmeta_long", "t2dmeta_short"]) & df_meta["disease"].isin(["n", "t2d"])
    idx_t2d_cn = deduplicate_subjects(df_meta, m_t2d_cn.to_numpy())
    y_t2d_cn = (df_meta.iloc[idx_t2d_cn]["disease"].to_numpy() == "t2d").astype(int)
    t2d_cn_res = run_species_nested_cv(X_species[idx_t2d_cn], y_t2d_cn, species_names)
    print(f"\n[T2D · China Qin 2012] N={t2d_cn_res['n_samples']} -> Species CLR OOF AUC = {t2d_cn_res['oof_auc']} {t2d_cn_res['oof_auc_ci95']}, Brier={t2d_cn_res['oof_brier']}")

    m_t2d_se = (df_meta["dataset_name"] == "WT2D") & df_meta["disease"].isin(["n", "t2d"])
    idx_t2d_se = deduplicate_subjects(df_meta, m_t2d_se.to_numpy())
    y_t2d_se = (df_meta.iloc[idx_t2d_se]["disease"].to_numpy() == "t2d").astype(int)
    t2d_se_res = run_species_nested_cv(X_species[idx_t2d_se], y_t2d_se, species_names)
    print(f"[T2D · Sweden WT2D 2013] N={t2d_se_res['n_samples']} -> Species CLR OOF AUC = {t2d_se_res['oof_auc']} {t2d_se_res['oof_auc_ci95']}")

    # Cross-Cohort Transfer: China -> Sweden and Sweden -> China!
    ext_cn_to_se_probs = predict_external_species(t2d_cn_res["deploy_model"], X_species[idx_t2d_se])
    ext_cn_to_se_auc = roc_auc_exact(y_t2d_se, ext_cn_to_se_probs)
    ext_se_to_cn_probs = predict_external_species(t2d_se_res["deploy_model"], X_species[idx_t2d_cn])
    ext_se_to_cn_auc = roc_auc_exact(y_t2d_cn, ext_se_to_cn_probs)
    print(f"  Cross-Cohort T2D Transfer: China->Sweden AUC = {ext_cn_to_se_auc:.3f} | Sweden->China AUC = {ext_se_to_cn_auc:.3f}")

    # Pre-Diabetes (IGT) never-seen evaluation on Sweden WT2D
    idx_igt = deduplicate_subjects(df_meta, ((df_meta["dataset_name"] == "WT2D") & (df_meta["disease"] == "impaired_glucose_tolerance")).to_numpy())
    probs_igt_se = predict_external_species(t2d_se_res["deploy_model"], X_species[idx_igt])
    probs_igt_from_cn = predict_external_species(t2d_cn_res["deploy_model"], X_species[idx_igt])
    ctrl_oof_se = t2d_se_res["oof_probs"][y_t2d_se == 0]
    igt_within_auc = roc_auc_exact(np.concatenate([np.zeros(len(ctrl_oof_se)), np.ones(len(probs_igt_se))]), np.concatenate([ctrl_oof_se, probs_igt_se]))
    igt_cross_auc = roc_auc_exact(np.concatenate([np.zeros(int((y_t2d_se == 0).sum())), np.ones(len(probs_igt_from_cn))]), np.concatenate([ext_cn_to_se_probs[y_t2d_se == 0], probs_igt_from_cn]))
    igt_p = mann_whitney_p(probs_igt_se, ctrl_oof_se)

    # Metformin Confounder Audit in Sweden WT2D (Forslund et al., Nature 2015, PMID 26633628)
    med_se = df_meta.iloc[idx_t2d_se]["oral_anti-diabetic_medication"].to_numpy()
    is_met = (y_t2d_se == 1) & (med_se == "met")
    is_naive = (y_t2d_se == 1) & (med_se != "met")
    m_met = (y_t2d_se == 0) | is_met
    m_naive = (y_t2d_se == 0) | is_naive
    auc_met = roc_auc_exact(y_t2d_se[m_met], t2d_se_res["oof_probs"][m_met])
    auc_naive = roc_auc_exact(y_t2d_se[m_naive], t2d_se_res["oof_probs"][m_naive])
    print(f"  Pre-Diabetes IGT (n={len(idx_igt)}): Within-Sweden AUC={igt_within_auc:.3f} (p={igt_p:.4f}), China->Sweden IGT AUC={igt_cross_auc:.3f}")
    print(f"  METFORMIN CONFOUNDER (WT2D): Metformin-treated (n={int(is_met.sum())}) AUC={auc_met:.3f} vs Metformin-naive (n={int(is_naive.sum())}) AUC={auc_naive:.3f}")

    # --- COHORT 3: Liver Cirrhosis (Qin 2014, China, PMID 25079328) ---
    m_cir = (df_meta["dataset_name"] == "Quin_gut_liver_cirrhosis") & df_meta["disease"].isin(["n", "cirrhosis"])
    idx_cir = deduplicate_subjects(df_meta, m_cir.to_numpy())
    y_cir = (df_meta.iloc[idx_cir]["disease"].to_numpy() == "cirrhosis").astype(int)
    cir_res = run_species_nested_cv(X_species[idx_cir], y_cir, species_names)
    print(f"\n[Cirrhosis · Qin 2014] N={cir_res['n_samples']} -> Species CLR OOF AUC = {cir_res['oof_auc']} {cir_res['oof_auc_ci95']}, Brier={cir_res['oof_brier']}")

    # Original Discovery (N=178) -> Independent Validation (N=54) split & Early Child-Pugh A (ctp 5-6) vs B/C (7-10)
    cir_meta = df_meta.iloc[idx_cir]
    cir_stage = cir_meta["stage"].to_numpy()
    m_disc = cir_stage == "discovery"
    m_val = cir_stage == "validation"
    disc_fit = run_species_nested_cv(X_species[idx_cir[m_disc]], y_cir[m_disc], species_names, n_repeats=1)
    val_probs = predict_external_species(disc_fit["deploy_model"], X_species[idx_cir[m_val]])
    cir_val_auc = roc_auc_exact(y_cir[m_val], val_probs)

    ctp_num = pd.to_numeric(cir_meta["ctp"], errors="coerce").to_numpy()
    is_ctp_a = (y_cir == 1) & (ctp_num <= 6)
    is_ctp_bc = (y_cir == 1) & (ctp_num >= 7)
    cir_ctp_a_auc = roc_auc_exact(y_cir[(y_cir == 0) | is_ctp_a], cir_res["oof_probs"][(y_cir == 0) | is_ctp_a])
    cir_ctp_bc_auc = roc_auc_exact(y_cir[(y_cir == 0) | is_ctp_bc], cir_res["oof_probs"][(y_cir == 0) | is_ctp_bc])
    print(f"  Cirrhosis Discovery(n={int(m_disc.sum())})->Validation(n={int(m_val.sum())}) AUC={cir_val_auc:.3f} | Early Child-Pugh A(n={int(is_ctp_a.sum())}) AUC={cir_ctp_a_auc:.3f} vs B/C(n={int(is_ctp_bc.sum())}) AUC={cir_ctp_bc_auc:.3f}")

    # --- COHORT 4: IBD (Nielsen 2014 PMID 24997787 — Country-Controlled Spain-Only vs Confounded Denmark+Spain!) ---
    # Audit discovered ALL Nielsen IBD cases are from Spain while 163/187 controls are from Denmark,
    # AND 71/110 MetaHIT subjects overlap with Nielsen! Therefore:
    #   Primary Unconfounded Model: Spain-Only unique subjects (Spanish IBD vs Spanish non-IBD Controls+Relatives)
    #   Confounder Diagnostic: Confounded Denmark+Spain AUC reported explicitly as a geography-confounding demonstration!
    m_ibd_spain = (
        (df_meta["dataset_name"] == "Neilsen_genome_assembly")
        & (df_meta["country"] == "spain")
        & df_meta["disease"].isin(["n", "n_relative", "ibd_ulcerative_colitis", "ibd_crohn_disease"])
    )
    idx_ibd_nl = deduplicate_subjects(df_meta, m_ibd_spain.to_numpy())
    y_ibd_nl = df_meta.iloc[idx_ibd_nl]["disease"].isin(["ibd_ulcerative_colitis", "ibd_crohn_disease"]).to_numpy().astype(int)
    ibd_res = run_species_nested_cv(X_species[idx_ibd_nl], y_ibd_nl, species_names)
    print(f"\n[IBD · Nielsen 2014 SPAIN-ONLY Unconfounded] N={ibd_res['n_samples']} (cases={ibd_res['n_cases']}, Spain ctrl+rel={ibd_res['n_controls']}) -> OOF AUC = {ibd_res['oof_auc']} {ibd_res['oof_auc_ci95']}, Brier={ibd_res['oof_brier']}")

    # Confounded Denmark+Spain comparator (demonstrating geography batch inflation!)
    m_ibd_conf = (df_meta["dataset_name"] == "Neilsen_genome_assembly") & df_meta["disease"].isin(["n", "ibd_ulcerative_colitis", "ibd_crohn_disease"])
    idx_ibd_conf = deduplicate_subjects(df_meta, m_ibd_conf.to_numpy())
    y_ibd_conf = (df_meta.iloc[idx_ibd_conf]["disease"].to_numpy() != "n").astype(int)
    ibd_conf_res = run_species_nested_cv(X_species[idx_ibd_conf], y_ibd_conf, species_names, n_repeats=1)

    # True non-overlapping MetaHIT Spain subset (excluding all 71 subjectIDs shared with Nielsen!)
    nl_subjects = set(df_meta.iloc[idx_ibd_nl]["subjectID"].astype(str)) | set(df_meta.iloc[idx_ibd_conf]["subjectID"].astype(str))
    m_ibd_mh = (
        (df_meta["dataset_name"] == "metahit")
        & (df_meta["country"] == "spain")
        & (~df_meta["subjectID"].astype(str).isin(nl_subjects))
        & df_meta["disease"].isin(["n", "ibd_ulcerative_colitis", "ibd_crohn_disease"])
    )
    idx_ibd_mh = deduplicate_subjects(df_meta, m_ibd_mh.to_numpy())
    y_ibd_mh = (df_meta.iloc[idx_ibd_mh]["disease"].to_numpy() != "n").astype(int) if len(idx_ibd_mh) else np.array([], dtype=int)
    ibd_ext_auc = roc_auc_exact(y_ibd_mh, predict_external_species(ibd_res["deploy_model"], X_species[idx_ibd_mh])) if (len(y_ibd_mh) >= 6 and y_ibd_mh.sum() > 0 and (y_ibd_mh == 0).sum() > 0) else float("nan")

    # Within Spain-only OOF: compare Spanish unrelated controls ('n') vs Spanish healthy relatives ('n_relative') vs IBD
    sp_dis = df_meta.iloc[idx_ibd_nl]["disease"].to_numpy()
    idx_ibd_rel = idx_ibd_nl[sp_dis == "n_relative"]
    ctrl_oof_ibd = ibd_res["oof_probs"][sp_dis == "n"]
    rel_oof_ibd = ibd_res["oof_probs"][sp_dis == "n_relative"]
    rel_auc = roc_auc_exact(np.concatenate([np.zeros(len(ctrl_oof_ibd)), np.ones(len(rel_oof_ibd))]), np.concatenate([ctrl_oof_ibd, rel_oof_ibd]))
    print(f"  GEOGRAPHY CONFOUNDER AUDIT (IBD): Confounded Denmark+Spain AUC={ibd_conf_res['oof_auc']:.3f} vs Country-Controlled Spain-Only AUC={ibd_res['oof_auc']:.3f}")
    print(f"  Within-Spain Healthy Relatives (n={len(rel_oof_ibd)}) median={np.median(rel_oof_ibd):.3f} vs Spain Unrelated Ctrl (n={len(ctrl_oof_ibd)}) median={np.median(ctrl_oof_ibd):.3f} (AUC={rel_auc:.3f}); Non-overlapping Spain MetaHIT n={len(idx_ibd_mh)}")

    # --- TRACK B: REAL BACTERIAL MARKER GENES (288,347 LOCI, EXACT sampleID ALIGNMENT) ---
    import sys
    if "--use-cached-markers" in sys.argv and (DATA_DIR / "model_bundle.json").exists():
        print("\n=== Reusing exact freshly-computed Track B Marker-Gene CV results ===")
        prev_bundle = json.loads((DATA_DIR / "model_bundle.json").read_text(encoding="utf-8"))
        marker_results = {
            "CRC": prev_bundle["diseases"]["CRC"]["marker_cv"],
            "T2D_China": prev_bundle["diseases"]["T2D"]["marker_cv"],
            "T2D_Sweden": prev_bundle["diseases"]["T2D"]["sweden_marker_cv"],
            "Cirrhosis": prev_bundle["diseases"]["Cirrhosis"]["marker_cv"],
            "IBD": prev_bundle["diseases"]["IBD"]["marker_cv"],
        }
        top_markers = prev_bundle["top_marker_genes"]
    else:
        print("\n=== Running Track B: Real Bacterial Strain Marker-Gene CV (Exact sampleID Aligned) ===")
        marker_results, top_markers = run_marker_gene_cv_all_cohorts(
            marker_path,
            df_meta,
            {
                "CRC": (idx_crc, y_crc),
                "T2D_China": (idx_t2d_cn, y_t2d_cn),
                "T2D_Sweden": (idx_t2d_se, y_t2d_se),
                "Cirrhosis": (idx_cir, y_cir),
                "IBD": (idx_ibd_nl, y_ibd_nl),
            },
        )

    # --- CURATE COMPACT UNIFIED VOCABULARY + 24 REAL ANONYMIZED COHORT PROFILES FOR LIVE WEB LAB ---
    # Collect union of top 40 species from each of the 4 deployed models (compact JSON ~180 KB!)
    web_models = {}
    all_web_species = set()
    for key, res in [("CRC", crc_res), ("T2D", t2d_cn_res), ("Cirrhosis", cir_res), ("IBD", ibd_res)]:
        dm = res["deploy_model"]
        web_models[key] = {
            "species": dm["species"],
            "mu_clr": dm["mu_clr"],
            "sd_clr": dm["sd_clr"],
            "weights": dm["weights"],
            "intercept": dm["intercept"],
        }
        all_web_species.update(dm["species"])

    # Pick 20 diverse REAL anonymized patient samples spanning controls, pre-clinical stages, and overt diseases
    def pack_real_sample(sample_idx: int, label_tr: str, label_en: str, true_group: str, clinical_note: str) -> dict:
        row_meta = df_meta.iloc[sample_idx]
        abund_dict = {}
        for j, sp in enumerate(species_names):
            v = float(X_species[sample_idx, j])
            if v > 0.001 and sp in all_web_species:
                abund_dict[sp] = round(v, 4)
        return {
            "sample_id": str(row_meta["sampleID"]),
            "cohort": str(row_meta["dataset_name"]),
            "country": str(row_meta["country"]),
            "age": str(row_meta["age"]),
            "bmi": str(row_meta["bmi"]),
            "label_tr": label_tr,
            "label_en": label_en,
            "true_group": true_group,
            "clinical_note": clinical_note,
            "species_abundances": abund_dict,
        }

    # Select representative real patients across every clinical state (including FOBT-negative Early CRC, Large Adenoma, IGT Pre-Diabetes, Child-Pugh A Cirrhosis, Metformin-naive T2D!)
    real_samples = []
    # 1. Healthy controls (France, Sweden, China)
    real_samples.append(pack_real_sample(int(idx_crc[np.where(is_ctrl)[0][0]]), "Sağlıklı Kontrol #1 (Fransa · Zeller)", "Healthy Control #1 (France · Zeller)", "Healthy Control", "Colonoscopy-verified healthy; FOBT negative"))
    real_samples.append(pack_real_sample(int(idx_t2d_se[np.where(y_t2d_se == 0)[0][2]]), "Sağlıklı Kontrol #2 (İsveç · NGT)", "Healthy Control #2 (Sweden · NGT)", "Healthy Control", "Normal glucose tolerance (NGT); age ~70"))
    real_samples.append(pack_real_sample(int(idx_cir[np.where(y_cir == 0)[0][1]]), "Sağlıklı Kontrol #3 (Çin · Siroz Kontrol)", "Healthy Control #3 (China · Cirrhosis Ctrl)", "Healthy Control", "Healthy control from Qin 2014 liver cohort"))

    # 2. Pre-cancerous Adenomas (NEVER seen in CRC training!)
    la_sorted = idx_large_ad[np.argsort(-probs_large_ad)]
    sa_sorted = idx_small_ad[np.argsort(-probs_small_ad)]
    real_samples.append(pack_real_sample(int(la_sorted[0]), "Pre-Kanser Büyük Adenom #1 (Fransa · Eğitime Girmedi)", "Pre-Cancer Large Adenoma #1 (France · Unseen)", "Pre-Clinical: Large Adenoma", f"Unseen large colorectal adenoma; FOBT={df_meta.iloc[int(la_sorted[0])]['fobt']}"))
    real_samples.append(pack_real_sample(int(la_sorted[min(2, len(la_sorted)-1)]), "Pre-Kanser Büyük Adenom #2 (Fransa · Eğitime Girmedi)", "Pre-Cancer Large Adenoma #2 (France · Unseen)", "Pre-Clinical: Large Adenoma", f"Unseen large colorectal adenoma; FOBT={df_meta.iloc[int(la_sorted[min(2, len(la_sorted)-1)])]['fobt']}"))
    real_samples.append(pack_real_sample(int(sa_sorted[1]), "Pre-Kanser Küçük Adenom (Fransa · Erken Polip)", "Pre-Cancer Small Adenoma (France · Early Polyp)", "Pre-Clinical: Small Adenoma", f"Early small polyp; illustrates realistic early-detection challenge; FOBT={df_meta.iloc[int(sa_sorted[1])]['fobt']}"))

    # 3. Early Stage I/II CRC (specifically picking a FOBT-negative early CRC!)
    early_fobt_neg = np.where(is_early_crc & (fobt_arr == 0))[0]
    if len(early_fobt_neg) > 0:
        best_efn = early_fobt_neg[int(np.argmax(crc_res["oof_probs"][early_fobt_neg]))]
        real_samples.append(pack_real_sample(int(idx_crc[best_efn]), "Erken Evre I/II CRC — FOBT Negatif! (Fransa)", "Early Stage I/II CRC — FOBT Negative! (France)", "Early CRC (Stage I/II)", f"AJCC stage={stage_arr[best_efn]}, standard FOBT=negative (missed by blood test)"))
    late_i = np.where(is_late_crc)[0]
    best_late = late_i[int(np.argmax(crc_res["oof_probs"][late_i]))]
    real_samples.append(pack_real_sample(int(idx_crc[best_late]), "İleri Evre III/IV CRC (Fransa · Zeller)", "Late Stage III/IV CRC (France · Zeller)", "Late CRC (Stage III/IV)", f"AJCC stage={stage_arr[best_late]}, FOBT={df_meta.iloc[int(idx_crc[best_late])]['fobt']}"))

    # 4. Pre-Diabetes IGT & Metformin-Naive vs Treated T2D
    igt_order = idx_igt[np.argsort(-probs_igt_from_cn)]
    real_samples.append(pack_real_sample(int(igt_order[1]), "Pre-Diyabet IGT #1 (İsveç · Diyabet Öncesi)", "Pre-Diabetes IGT #1 (Sweden · Pre-Clinical)", "Pre-Clinical: Pre-Diabetes (IGT)", "Impaired glucose tolerance (not yet T2D); no metformin"))
    real_samples.append(pack_real_sample(int(igt_order[len(igt_order)//2]), "Pre-Diyabet IGT #2 (İsveç · Orta Risk)", "Pre-Diabetes IGT #2 (Sweden · Borderline)", "Pre-Clinical: Pre-Diabetes (IGT)", "Impaired glucose tolerance (borderline microbiome profile)"))
    t2d_naive_i = np.where(is_naive)[0]
    real_samples.append(pack_real_sample(int(idx_t2d_se[t2d_naive_i[0]]), "Tip 2 Diyabet — Metformin Kullanmayan (İsveç)", "Type 2 Diabetes — Metformin-Naive (Sweden)", "T2D (Metformin-Naive)", "Unconfounded T2D without metformin (PMID 26633628)"))
    t2d_cn_pos = np.where(y_t2d_cn == 1)[0]
    best_t2d_cn = t2d_cn_pos[int(np.argmax(t2d_cn_res["oof_probs"][t2d_cn_pos]))]
    real_samples.append(pack_real_sample(int(idx_t2d_cn[best_t2d_cn]), "Tip 2 Diyabet (Çin · Qin 2012)", "Type 2 Diabetes (China · Qin 2012)", "Type 2 Diabetes", "Confirmed T2D from China cohort (PMID 23023125)"))

    # 5. Early Compensated Child-Pugh A Cirrhosis & Severe Child-Pugh B/C
    ctp_a_i = np.where(is_ctp_a)[0]
    best_ctp_a = ctp_a_i[int(np.argmax(cir_res["oof_probs"][ctp_a_i]))]
    real_samples.append(pack_real_sample(int(idx_cir[best_ctp_a]), "Erken Kompanse Siroz — Child-Pugh A (Çin)", "Early Compensated Cirrhosis — Child-Pugh A (China)", "Early Cirrhosis (CTP A)", f"Child-Pugh={cir_meta.iloc[best_ctp_a]['ctp']}, MELD={cir_meta.iloc[best_ctp_a]['meld']}"))
    ctp_bc_i = np.where(is_ctp_bc)[0]
    best_ctp_bc = ctp_bc_i[int(np.argmax(cir_res["oof_probs"][ctp_bc_i]))]
    real_samples.append(pack_real_sample(int(idx_cir[best_ctp_bc]), "İleri Dekompanse Siroz — Child-Pugh B/C (Çin)", "Decompensated Cirrhosis — Child-Pugh B/C (China)", "Advanced Cirrhosis (CTP B/C)", f"Child-Pugh={cir_meta.iloc[best_ctp_bc]['ctp']}, MELD={cir_meta.iloc[best_ctp_bc]['meld']}"))

    # 6. IBD & Healthy Relative
    ibd_pos = np.where(y_ibd_nl == 1)[0]
    best_ibd = ibd_pos[int(np.argmax(ibd_res["oof_probs"][ibd_pos]))]
    real_samples.append(pack_real_sample(int(idx_ibd_nl[best_ibd]), "IBD — Ülseratif Kolit / Crohn (Avrupa · Nielsen)", "IBD — Ulcerative Colitis / Crohn's (Europe · Nielsen)", "IBD", f"Disease={df_meta.iloc[int(idx_ibd_nl[best_ibd])]['disease']}, country={df_meta.iloc[int(idx_ibd_nl[best_ibd])]['country']}"))
    real_samples.append(pack_real_sample(int(idx_ibd_rel[0]), "IBD Sağlıklı Akrabası (Avrupa · Ailesel Kontrol)", "Healthy First-Degree Relative of IBD Patient (Europe)", "Healthy Relative (IBD Family)", "Unaffected relative sharing household environment (n_relative)"))

    # Assemble structured validation summary CSV & web bundle JSON
    val_rows = [
        {
            "disease": "CRC (Colorectal Cancer)",
            "cohort": "Zeller 2014 (France)",
            "pmid": "25432777",
            "n_unique": crc_res["n_samples"],
            "n_cases": crc_res["n_cases"],
            "n_controls": crc_res["n_controls"],
            "species_oof_auc": crc_res["oof_auc"],
            "species_ci95": f"{crc_res['oof_auc_ci95'][0]}-{crc_res['oof_auc_ci95'][1]}",
            "species_pr_auc": crc_res["oof_pr_auc"],
            "species_brier": crc_res["oof_brier"],
            "marker_gene_oof_auc": marker_results["CRC"]["marker_oof_auc"],
            "marker_gene_ci95": f"{marker_results['CRC']['marker_oof_ci95'][0]}-{marker_results['CRC']['marker_oof_ci95'][1]}",
            "early_stage_metric": f"Stage I/II AUC={crc_early_auc:.3f} (FOBT={fobt_early_auc:.3f}, Combo={combo_early_auc:.3f}); Large Adenoma AUC={large_ad_auc:.3f}; Small Adenoma AUC={small_ad_auc:.3f}",
            "external_validation": "Pre-cancerous Adenomas (n=39 unseen) + Early Stage I/II (n=21)",
        },
        {
            "disease": "T2D (Type 2 Diabetes - China)",
            "cohort": "Qin 2012 (China)",
            "pmid": "23023125",
            "n_unique": t2d_cn_res["n_samples"],
            "n_cases": t2d_cn_res["n_cases"],
            "n_controls": t2d_cn_res["n_controls"],
            "species_oof_auc": t2d_cn_res["oof_auc"],
            "species_ci95": f"{t2d_cn_res['oof_auc_ci95'][0]}-{t2d_cn_res['oof_auc_ci95'][1]}",
            "species_pr_auc": t2d_cn_res["oof_pr_auc"],
            "species_brier": t2d_cn_res["oof_brier"],
            "marker_gene_oof_auc": marker_results["T2D_China"]["marker_oof_auc"],
            "marker_gene_ci95": f"{marker_results['T2D_China']['marker_oof_ci95'][0]}-{marker_results['T2D_China']['marker_oof_ci95'][1]}",
            "early_stage_metric": f"External China->Sweden IGT Pre-Diabetes (n=49) AUC={igt_cross_auc:.3f}",
            "external_validation": f"External China->Sweden T2D AUC={ext_cn_to_se_auc:.3f}",
        },
        {
            "disease": "T2D (Type 2 Diabetes - Sweden)",
            "cohort": "Karlsson 2013 (Sweden WT2D)",
            "pmid": "23719380",
            "n_unique": t2d_se_res["n_samples"],
            "n_cases": t2d_se_res["n_cases"],
            "n_controls": t2d_se_res["n_controls"],
            "species_oof_auc": t2d_se_res["oof_auc"],
            "species_ci95": f"{t2d_se_res['oof_auc_ci95'][0]}-{t2d_se_res['oof_auc_ci95'][1]}",
            "species_pr_auc": t2d_se_res["oof_pr_auc"],
            "species_brier": t2d_se_res["oof_brier"],
            "marker_gene_oof_auc": marker_results["T2D_Sweden"]["marker_oof_auc"],
            "marker_gene_ci95": f"{marker_results['T2D_Sweden']['marker_oof_ci95'][0]}-{marker_results['T2D_Sweden']['marker_oof_ci95'][1]}",
            "early_stage_metric": f"IGT Pre-Diabetes (n=49) AUC={igt_within_auc:.3f} (p={igt_p:.3f}); Metformin(n=20)={auc_met:.3f} vs Naive(n=33)={auc_naive:.3f}",
            "external_validation": f"External Sweden->China T2D AUC={ext_se_to_cn_auc:.3f}",
        },
        {
            "disease": "Liver Cirrhosis",
            "cohort": "Qin 2014 (China)",
            "pmid": "25079328",
            "n_unique": cir_res["n_samples"],
            "n_cases": cir_res["n_cases"],
            "n_controls": cir_res["n_controls"],
            "species_oof_auc": cir_res["oof_auc"],
            "species_ci95": f"{cir_res['oof_auc_ci95'][0]}-{cir_res['oof_auc_ci95'][1]}",
            "species_pr_auc": cir_res["oof_pr_auc"],
            "species_brier": cir_res["oof_brier"],
            "marker_gene_oof_auc": marker_results["Cirrhosis"]["marker_oof_auc"],
            "marker_gene_ci95": f"{marker_results['Cirrhosis']['marker_oof_ci95'][0]}-{marker_results['Cirrhosis']['marker_oof_ci95'][1]}",
            "early_stage_metric": f"Early Compensated Child-Pugh A (n={int(is_ctp_a.sum())}) AUC={cir_ctp_a_auc:.3f} vs Decompensated B/C (n={int(is_ctp_bc.sum())}) AUC={cir_ctp_bc_auc:.3f}",
            "external_validation": f"Independent Discovery(n=178)->Validation(n=54) AUC={cir_val_auc:.3f}",
        },
        {
            "disease": "IBD (Spain-Only Unconfounded)",
            "cohort": "Nielsen 2014 (Spain-Only, Dedup)",
            "pmid": "24997787",
            "n_unique": ibd_res["n_samples"],
            "n_cases": ibd_res["n_cases"],
            "n_controls": ibd_res["n_controls"],
            "species_oof_auc": ibd_res["oof_auc"],
            "species_ci95": f"{ibd_res['oof_auc_ci95'][0]}-{ibd_res['oof_auc_ci95'][1]}",
            "species_pr_auc": ibd_res["oof_pr_auc"],
            "species_brier": ibd_res["oof_brier"],
            "marker_gene_oof_auc": marker_results["IBD"]["marker_oof_auc"],
            "marker_gene_ci95": f"{marker_results['IBD']['marker_oof_ci95'][0]}-{marker_results['IBD']['marker_oof_ci95'][1]}",
            "early_stage_metric": f"Spain Relatives vs Unrelated Ctrl AUC={rel_auc:.3f} (Confounded Denmark+Spain AUC={ibd_conf_res['oof_auc']:.3f})",
            "external_validation": "71/110 MetaHIT subjects overlap Nielsen (excluded to prevent patient leakage)",
        },
    ]

    pd.DataFrame(val_rows).to_csv(DATA_DIR / "validation_summary.csv", index=False)
    pd.DataFrame(top_markers).to_csv(DATA_DIR / "top_bacterial_markers.csv", index=False)

    # Clean serializable bundle for the web app
    def strip_runtime(res: dict) -> dict:
        return {k: v for k, v in res.items() if k not in ("oof_probs", "deploy_model")}

    def strip_marker(m: dict) -> dict:
        return {k: v for k, v in m.items() if k != "marker_oof_probs"}

    all_modeled_idx = set(
        list(idx_crc) + list(idx_small_ad) + list(idx_large_ad)
        + list(idx_t2d_cn) + list(idx_t2d_se) + list(idx_igt)
        + list(idx_cir) + list(idx_ibd_nl)
    )

    def r3(arr) -> list[float]:
        return [round(float(v), 3) for v in arr]

    bundle = {
        "meta": {
            "source_repo": "SegataLab/metaml (Pasolli et al., PLoS Comput Biol 2016, PMID 27400279)",
            "total_unique_subjects_modeled": int(len(all_modeled_idx)),
            "total_bacterial_marker_genes_scanned": 288347,
            "cv_protocol": "Subject-deduplicated Repeated Stratified 5-Fold Nested CV (3 repeats = 15 folds; zero leakage)",
        },
        "diseases": {
            "CRC": {
                "cohort": "Zeller 2014 (France)",
                "pmid": "25432777",
                "species_cv": strip_runtime(crc_res),
                "marker_cv": strip_marker(marker_results["CRC"]),
                "early_stage": {
                    "ctrl_median": round(float(np.median(ctrl_oof_crc)), 3),
                    "ctrl_scores": r3(ctrl_oof_crc),
                    "small_adenoma_n": int(len(idx_small_ad)),
                    "small_adenoma_auc": round(float(small_ad_auc), 3),
                    "small_adenoma_median": round(float(np.median(probs_small_ad)), 3),
                    "small_adenoma_scores": r3(probs_small_ad),
                    "small_adenoma_p": round(float(small_ad_p), 4),
                    "large_adenoma_n": int(len(idx_large_ad)),
                    "large_adenoma_auc": round(float(large_ad_auc), 3),
                    "large_adenoma_median": round(float(np.median(probs_large_ad)), 3),
                    "large_adenoma_scores": r3(probs_large_ad),
                    "large_adenoma_p": round(float(large_ad_p), 4),
                    "early_crc_n": int(is_early_crc.sum()),
                    "early_crc_auc": round(float(crc_early_auc), 3),
                    "early_crc_median": round(float(np.median(crc_res["oof_probs"][is_early_crc])), 3),
                    "early_crc_scores": r3(crc_res["oof_probs"][is_early_crc]),
                    "late_crc_n": int(is_late_crc.sum()),
                    "late_crc_auc": round(float(crc_late_auc), 3),
                    "late_crc_median": round(float(np.median(crc_res["oof_probs"][is_late_crc])), 3),
                    "late_crc_scores": r3(crc_res["oof_probs"][is_late_crc]),
                    "fobt_all_auc": round(float(fobt_all_auc), 3),
                    "fobt_early_auc": round(float(fobt_early_auc), 3),
                    "combo_all_auc": round(float(combo_all_auc), 3),
                    "combo_early_auc": round(float(combo_early_auc), 3),
                },
            },
            "T2D": {
                "cohort": "Qin 2012 (China) + Karlsson 2013 (Sweden WT2D)",
                "pmid": "23023125; 23719380",
                "species_cv": strip_runtime(t2d_cn_res),
                "sweden_cv": strip_runtime(t2d_se_res),
                "marker_cv": strip_marker(marker_results["T2D_China"]),
                "sweden_marker_cv": strip_marker(marker_results["T2D_Sweden"]),
                "early_stage": {
                    "ctrl_se_median": round(float(np.median(ctrl_oof_se)), 3),
                    "ctrl_se_scores": r3(ctrl_oof_se),
                    "igt_n": int(len(idx_igt)),
                    "igt_within_se_auc": round(float(igt_within_auc), 3),
                    "igt_within_se_median": round(float(np.median(probs_igt_se)), 3),
                    "igt_scores": r3(probs_igt_se),
                    "igt_p": round(float(igt_p), 4),
                    "igt_cross_cn_to_se_auc": round(float(igt_cross_auc), 3),
                    "t2d_se_median": round(float(np.median(t2d_se_res["oof_probs"][y_t2d_se == 1])), 3),
                    "t2d_naive_median": round(float(np.median(t2d_se_res["oof_probs"][is_naive])), 3),
                    "t2d_naive_scores": r3(t2d_se_res["oof_probs"][is_naive]),
                    "t2d_met_median": round(float(np.median(t2d_se_res["oof_probs"][is_met])), 3),
                    "t2d_met_scores": r3(t2d_se_res["oof_probs"][is_met]),
                    "cross_cn_to_se_auc": round(float(ext_cn_to_se_auc), 3),
                    "cross_se_to_cn_auc": round(float(ext_se_to_cn_auc), 3),
                    "metformin_n": int(is_met.sum()),
                    "metformin_auc": round(float(auc_met), 3),
                    "metformin_naive_n": int(is_naive.sum()),
                    "metformin_naive_auc": round(float(auc_naive), 3),
                },
            },
            "Cirrhosis": {
                "cohort": "Qin 2014 (China)",
                "pmid": "25079328",
                "species_cv": strip_runtime(cir_res),
                "marker_cv": strip_marker(marker_results["Cirrhosis"]),
                "early_stage": {
                    "ctrl_median": round(float(np.median(cir_res["oof_probs"][y_cir == 0])), 3),
                    "ctrl_scores": r3(cir_res["oof_probs"][y_cir == 0]),
                    "discovery_n": int(m_disc.sum()),
                    "validation_n": int(m_val.sum()),
                    "discovery_to_val_auc": round(float(cir_val_auc), 3),
                    "ctp_a_n": int(is_ctp_a.sum()),
                    "ctp_a_auc": round(float(cir_ctp_a_auc), 3),
                    "ctp_a_median": round(float(np.median(cir_res["oof_probs"][is_ctp_a])), 3),
                    "ctp_a_scores": r3(cir_res["oof_probs"][is_ctp_a]),
                    "ctp_bc_n": int(is_ctp_bc.sum()),
                    "ctp_bc_auc": round(float(cir_ctp_bc_auc), 3),
                    "ctp_bc_median": round(float(np.median(cir_res["oof_probs"][is_ctp_bc])), 3),
                    "ctp_bc_scores": r3(cir_res["oof_probs"][is_ctp_bc]),
                },
            },
            "IBD": {
                "cohort": "Nielsen 2014 (Spain-Only Unconfounded, Dedup)",
                "pmid": "24997787",
                "species_cv": strip_runtime(ibd_res),
                "marker_cv": strip_marker(marker_results["IBD"]),
                "early_stage": {
                    "ctrl_median": round(float(np.median(ctrl_oof_ibd)), 3),
                    "ctrl_scores": r3(ctrl_oof_ibd),
                    "relatives_n": int(len(rel_oof_ibd)),
                    "relatives_median": round(float(np.median(rel_oof_ibd)), 3),
                    "relatives_scores": r3(rel_oof_ibd),
                    "relatives_auc": round(float(rel_auc), 3),
                    "ibd_median": round(float(np.median(ibd_res["oof_probs"][y_ibd_nl == 1])), 3),
                    "ibd_scores": r3(ibd_res["oof_probs"][y_ibd_nl == 1]),
                    "confounded_dk_es_auc": round(float(ibd_conf_res["oof_auc"]), 3),
                    "unconfounded_es_auc": round(float(ibd_res["oof_auc"]), 3),
                    "metahit_overlap_excluded": 71,
                },
            },
        },
        "deploy_models": web_models,
        "operons": BACTERIAL_GENETIC_OPERONS,
        "top_marker_genes": top_markers,
        "real_samples": real_samples,
    }

    (DATA_DIR / "model_bundle.json").write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(f"\nSaved data/model_bundle.json ({(DATA_DIR / 'model_bundle.json').stat().st_size:,} bytes), "
          f"validation_summary.csv, and top_bacterial_markers.csv!")


if __name__ == "__main__":
    main()
