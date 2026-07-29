#!/usr/bin/env python3
"""Phase 1 (PLAN.md §2): PCA reconstruction ceiling & intrinsic dimension.

Pure geometry — no prediction, no metrics harness. For each (gene_space, split) we
fit PCA on the AE's actual training pool (split=='train', the fair pool) and report:
  - cumulative variance explained vs #components
  - L needed for {70,80,90,95}% variance
  - scree elbow (max-distance-to-chord / Kneedle-style)
  - the PCA reconstruction RESIDUAL vs L: resid(L) = sum(eig[L:]) / sum(eig)
    (the linear reconstruction ceiling as a function of the bottleneck L)

This gives the candidate latent dims the later phases sweep over, and the linear
reference curve for Phase 4's reconstruction plot.

Output: results/pca_ceiling.csv (one row per (gene,split,component grid point) for the
residual curve is verbose; we store a compact summary CSV + a per-(gene,split) npz of
the full curve for plotting).

Usage (analysis or CellOT venv, ABLATION_ROOT set):
    python ae_study/pca_ceiling.py
    python ae_study/pca_ceiling.py --genes 250 500 1000 --splits scgen
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

AE_STUDY_DIR = Path(__file__).resolve().parent
if str(AE_STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(AE_STUDY_DIR))

import harness  # noqa: E402

RESULTS = AE_STUDY_DIR / "results"
SUMMARY_CSV = RESULTS / "pca_ceiling.csv"
CURVES_NPZ = RESULTS / "pca_ceiling_curves.npz"

GENES = [250, 500, 1000, 2000, 4000, 6619]
SPLITS = ["scgen", "bunne_ood"]
VAR_TARGETS = [0.70, 0.80, 0.90, 0.95]


def scree_elbow(cum_var: np.ndarray) -> int:
    """Kneedle-style elbow: the component index whose point on the cumulative-variance
    curve is farthest (perpendicular) from the chord joining the first and last points.
    Returns a 1-based component count."""
    n = len(cum_var)
    if n < 3:
        return n
    x = np.arange(n, dtype=float)
    y = cum_var
    x0, y0, x1, y1 = x[0], y[0], x[-1], y[-1]
    # perpendicular distance from each (x,y) to the chord (x0,y0)-(x1,y1)
    num = np.abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0)
    den = np.hypot(y1 - y0, x1 - x0)
    dist = num / (den + 1e-12)
    return int(np.argmax(dist)) + 1  # 1-based component count


FIT_CELLS_CAP = 20000   # subsample the train pool for the PCA fit (variance is stable)
MAX_COMPONENTS = 1500   # truncate: 95% variance is well within this for all arms here


def analyze(genes: int, split: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """PCA on the train pool; return (summary row, eigvals, cum_var_ratio).

    Truncated + subsampled for tractability at 6619 genes: the total variance is the
    sum of per-gene variances (no full decomposition needed), so the cumulative
    variance ratio only requires the top MAX_COMPONENTS eigenvalues, normalized by
    that true total. Cells are subsampled to FIT_CELLS_CAP (variance-explained ratios
    are stable well below the full ~50k cells)."""
    from sklearn.decomposition import PCA

    arm = harness.load_arm(split, str(genes))
    X = arm.train_pool
    n_cells, n_genes = X.shape

    if n_cells > FIT_CELLS_CAP:
        rng = np.random.default_rng(0)
        X = X[rng.choice(n_cells, size=FIT_CELLS_CAP, replace=False)]
    n_fit = len(X)

    max_comp = min(n_fit, n_genes)
    n_comp = min(MAX_COMPONENTS, max_comp)

    # True total variance = sum of per-gene variances (ddof=1, matching sklearn's
    # explained_variance_). This is the correct denominator without a full-rank PCA.
    total_var = float(np.var(X, axis=0, ddof=1).sum())

    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=0)
    pca.fit(X)
    eig = pca.explained_variance_  # top-n_comp eigenvalues (variance per PC)
    cum = np.cumsum(eig) / total_var  # cumulative fraction of TOTAL variance

    row: dict = {
        "gene_space": genes,
        "split": split,
        "n_train_cells": n_cells,
        "n_fit_cells": n_fit,
        "n_genes": n_genes,
        "max_components": max_comp,
        "n_components_computed": n_comp,
    }
    reached_max = float(cum[-1])
    for t in VAR_TARGETS:
        if reached_max >= t:
            row[f"L_at_{int(t*100)}"] = int(np.searchsorted(cum, t) + 1)
        else:
            row[f"L_at_{int(t*100)}"] = f">{n_comp}"  # not reached within truncation
    row["scree_elbow"] = scree_elbow(cum)
    for L in (32, 50, 100, 200):
        row[f"resid_at_L{L}"] = float(1.0 - cum[L - 1]) if L <= n_comp else float(1.0 - reached_max)
    return row, eig, cum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", type=int, nargs="+", default=GENES)
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    curves: dict[str, np.ndarray] = {}

    for genes in args.genes:
        for split in args.splits:
            print(f"[pca] fitting {split} G={genes} ...", flush=True)
            row, eigvals, cum = analyze(genes, split)
            rows.append(row)
            curves[f"cum_{split}_{genes}"] = cum
            curves[f"eig_{split}_{genes}"] = eigvals
            print(f"  L@90%={row['L_at_90']}  L@95%={row['L_at_95']}  "
                  f"elbow={row['scree_elbow']}  resid@50={row['resid_at_L50']:.4f}")

    # write summary CSV
    fields = ["gene_space", "split", "n_train_cells", "n_fit_cells", "n_genes",
              "max_components", "n_components_computed",
              "L_at_70", "L_at_80", "L_at_90", "L_at_95", "scree_elbow",
              "resid_at_L32", "resid_at_L50", "resid_at_L100", "resid_at_L200"]
    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    np.savez_compressed(CURVES_NPZ, **curves)
    print(f"\n[done] {SUMMARY_CSV}  ({len(rows)} rows)")
    print(f"[done] {CURVES_NPZ}  (variance curves for plotting)")


if __name__ == "__main__":
    main()
