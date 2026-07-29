#!/usr/bin/env python3
"""Phases 2 & 3 (PLAN.md §4-5): linear-encoder baselines on the encoder ladder.

Both share the scGen transport recipe ("shift the latent, then decode") and differ only
in the encoder/map, so they are controlled comparisons against the neural AE:

  pca_arith  (Phase 2) : PCA(L) encoder + gene-mean shift in PCA space + inverse_transform.
                         == the scGen-paper vec_arith_pca baseline (a LINEAR autoencoder).
  gaussian_ot (Phase 3): PCA(K) encoder + affine Bures/Monge OT map (matches mean AND
                         covariance) in PCA space + inverse_transform. pca_arith is the
                         mean-only special case (A = I), so at fixed K this is a clean
                         nested test of "does modeling covariance help?".

Everything is scored through harness (the metric-parity contract): passing
encode=pca.transform, decode=pca.inverse_transform gives the decoded frame + AE tax for
free, directly comparable to the neural runs. Writes to results/ae_study.csv.

Usage (analysis or CellOT venv, ABLATION_ROOT set):
    python ae_study/linear_baselines.py --mode pca_arith
    python ae_study/linear_baselines.py --mode gaussian_ot
    python ae_study/linear_baselines.py --mode both --genes 250 500 1000 --splits scgen
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

AE_STUDY_DIR = Path(__file__).resolve().parent
if str(AE_STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(AE_STUDY_DIR))

import harness  # noqa: E402

GENES = [250, 500, 1000, 2000, 4000, 6619]
SPLITS = ["scgen", "bunne_ood"]
L_GRID = [10, 32, 50, 100, 200, 400]
SHRINKAGE = 0.1  # covariance shrinkage for gaussian_ot (guarantees invertible roots)


def _exp_id(prediction: str, split: str, gene_space: str, L: int, extra: str = "") -> str:
    blob = f"{prediction}|{split}|{gene_space}|{L}|{extra}"
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def fit_pca(train_pool: np.ndarray, L: int):
    from sklearn.decomposition import PCA

    max_components = min(train_pool.shape)
    L = min(L, max_components)
    # sklearn's randomized solver excludes the exact full-rank endpoint in some
    # versions. Use the deterministic full solver there so L=G is a real identity
    # control rather than an accidental G-1 projection.
    solver = "full" if L == max_components else "randomized"
    pca = PCA(n_components=L, svd_solver=solver, random_state=0)
    pca.fit(train_pool)
    return pca


def _sym_sqrt(M: np.ndarray, inverse: bool = False) -> np.ndarray:
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-10, None)
    d = 1.0 / np.sqrt(w) if inverse else np.sqrt(w)
    return (V * d) @ V.T


def predict_pca_arith(arm, L: int):
    """PCA encode + gene-mean shift in latent + decode."""
    pca = fit_pca(arm.train_pool, L)
    enc = lambda x: pca.transform(np.asarray(x, dtype=np.float64))
    dec = lambda z: pca.inverse_transform(np.asarray(z, dtype=np.float64))

    lab = arm.train_labels
    z_train = pca.transform(arm.train_pool)
    delta = z_train[lab == arm.target_label].mean(0) - z_train[lab == arm.source_label].mean(0)
    pred = dec(enc(arm.source) + delta)
    return pred, enc, dec, pca.n_components_


def predict_gaussian_ot(arm, K: int):
    """PCA(K) encode + affine Bures OT map (mean + covariance) + decode."""
    pca = fit_pca(arm.train_pool, K)
    enc = lambda x: pca.transform(np.asarray(x, dtype=np.float64))
    dec = lambda z: pca.inverse_transform(np.asarray(z, dtype=np.float64))

    lab = arm.train_labels
    z_train = pca.transform(arm.train_pool)
    src = z_train[lab == arm.source_label]
    tgt = z_train[lab == arm.target_label]
    m0, m1 = src.mean(0), tgt.mean(0)
    k = z_train.shape[1]

    def shrink_cov(Z):
        C = np.cov(Z, rowvar=False)
        return (1 - SHRINKAGE) * C + SHRINKAGE * (np.trace(C) / k) * np.eye(k)

    S0, S1 = shrink_cov(src), shrink_cov(tgt)
    S0_half = _sym_sqrt(S0)
    S0_ihalf = _sym_sqrt(S0, inverse=True)
    mid = _sym_sqrt(S0_half @ S1 @ S0_half)
    A = S0_ihalf @ mid @ S0_ihalf  # Bures/Monge affine map matrix

    z_src = enc(arm.source)
    z_pred = m1 + (z_src - m0) @ A.T
    pred = dec(z_pred)
    return pred, enc, dec, k


def run_one(arm, mode: str, L: int) -> dict:
    t0 = time.time()
    if mode == "pca_arith":
        pred, enc, dec, ncomp = predict_pca_arith(arm, L)
        if ncomp == arm.n_genes:
            raw_pred = arm.source + harness.gene_shift(arm)
            if not np.allclose(pred, raw_pred, rtol=1e-7, atol=1e-8):
                max_err = float(np.max(np.abs(pred - raw_pred)))
                raise AssertionError(
                    "full-rank PCA arithmetic must equal the raw mean shift; "
                    f"max_abs_error={max_err:.3e}"
                )
    elif mode == "gaussian_ot":
        pred, enc, dec, ncomp = predict_gaussian_ot(arm, L)
    else:
        raise ValueError(mode)
    metrics = harness.score(pred, arm, encode=enc, decode=dec, random_state=0)
    meta = {
        "exp_id": _exp_id(mode, arm.split, arm.gene_space, ncomp),
        "tier": "linear_baseline",
        "prediction": mode,
        "pipeline": "linear_encoder",
        "latent_dim": ncomp,
        "delta_field": "latent_dim",
        "delta_value": ncomp,
        "n_pred_cells": int(len(pred)),
        "n_iters": 0,
    }
    row = harness.to_row(meta, arm, metrics, status="ok", wall_sec=time.time() - t0)
    harness.append_row(row)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pca_arith", "gaussian_ot", "both"], default="pca_arith")
    ap.add_argument("--genes", type=int, nargs="+", default=GENES)
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--latents", type=int, nargs="+", default=L_GRID)
    args = ap.parse_args()

    modes = ["pca_arith", "gaussian_ot"] if args.mode == "both" else [args.mode]
    for genes in args.genes:
        for split in args.splits:
            arm = harness.load_arm(split, str(genes))
            for mode in modes:
                for L in args.latents:
                    if L > min(arm.train_pool.shape):
                        continue
                    row = run_one(arm, mode, L)
                    ns = row["frac_gap_closed_decoded"]
                    fgc = row["frac_gap_closed"]
                    print(f"[{mode}] {split}/{genes} L={row['latent_dim']:>4}  "
                          f"raw_fgc={_fmt(fgc)}  ns_dec={_fmt(ns)}  "
                          f"fr2={_fmt(row['frac_r2_closed'])}  js={_fmt(row['mean_js'])}",
                          flush=True)
    print("\n[done] rows appended to", harness.DEFAULT_CSV)


def _fmt(v) -> str:
    try:
        return f"{float(v):+.3f}"
    except (TypeError, ValueError):
        return str(v)


if __name__ == "__main__":
    main()
