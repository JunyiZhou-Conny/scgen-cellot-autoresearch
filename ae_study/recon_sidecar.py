#!/usr/bin/env python3
"""Reconstruction-quality sidecar (PLAN.md §3).

For a trained scGen AE, measure the round-trip x -> encode -> decode -> x_hat (NO
transport shift) on the train / source / target clouds separately, and report:
  - recon_mse        : per-cell mean squared error (the AE's actual training objective)
  - recon_r2_pergene : mean over genes of R^2(x_hat[:,g], x[:,g])  (variance preserved)
  - recon_mmd_self   : self-reconstruction MMD (== mmd_ae_recon_floor on the target)

Reporting train vs target separately gives the capacity-vs-generalization split:
train-recon good but target-recon bad => generalization problem; both bad => capacity.

Retro-applies to the existing 96 gene-count runs (transport_scgen only; raw_shift has no
AE). CPU is fine (one forward pass per cloud).

Usage (CellOT/GPU venv, ABLATION_ROOT set):
    python ae_study/recon_sidecar.py                 # all auto_genecount AE runs
    python ae_study/recon_sidecar.py --tier auto_genecount --limit 4
    python ae_study/recon_sidecar.py --tier latent_sweep  # Phase-4 sweep checkpoints
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

AE_STUDY_DIR = Path(__file__).resolve().parent
AUTO_ROOT = AE_STUDY_DIR.parent
for p in (str(AE_STUDY_DIR), str(AUTO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import schema  # noqa: E402
import honest_metrics  # noqa: E402
import run_one_experiment as R1  # noqa: E402

RESULTS = AE_STUDY_DIR / "results"
OUT_CSV = RESULTS / "recon_sidecar.csv"
TRAIN_CAP = 10000  # subsample the train cloud for a stable, fast recon estimate

FIELDS = [
    "exp_id", "tier", "split", "gene_space", "arm", "prediction",
    "delta_field", "delta_value", "latent_dim", "beta", "n_iters", "cloud",
    "n_cells", "recon_mse", "recon_r2_pergene", "recon_mmd_self",
]


def _load_existing(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _merge_rows(existing: list[dict], new_rows: list[dict]) -> list[dict]:
    """Replace rows for any (exp_id, cloud) present in new_rows; keep the rest."""
    replace = {(r["exp_id"], r["cloud"]) for r in new_rows}
    kept = [r for r in existing if (r["exp_id"], r["cloud"]) not in replace]
    return kept + new_rows


def _pergene_r2(x: np.ndarray, xhat: np.ndarray) -> float:
    xc = x - x.mean(0)
    yc = xhat - xhat.mean(0)
    num = (xc * yc).sum(0)
    den = np.sqrt((xc**2).sum(0) * (yc**2).sum(0))
    valid = den > 1e-12
    if not valid.any():
        return float("nan")
    r = num[valid] / den[valid]
    return float(np.mean(r**2))


def _round_trip(model, X, encode_numpy, decode_numpy, batch=4096) -> np.ndarray:
    outs = []
    for i in range(0, len(X), batch):
        z = encode_numpy(model, X[i:i + batch].astype(np.float32))
        outs.append(decode_numpy(model, z))
    return np.concatenate(outs, axis=0).astype(np.float64)


def process_run(row: dict, abl: Path, load_fns: dict) -> list[dict]:
    from scipy import sparse
    import anndata as ad

    run_dir = AUTO_ROOT / row["run_dir"]
    ckpt = run_dir / "cache/model.pt"
    cfg_path = run_dir / "config.yaml"
    if not ckpt.exists() or not cfg_path.exists():
        return []

    load_autoencoder_model = load_fns["load_ae"]
    load_config = load_fns["load_config"]
    encode_numpy = load_fns["encode"]
    decode_numpy = load_fns["decode"]

    arm = R1.resolve_arm(row["split"], row["gene_space"], R1.load_search_space())
    h5ad = abl / "data/processed/arms" / R1.arm_h5ad_name(arm)
    src_m, tgt_m = R1.arm_manifest_names(arm)
    import pandas as pd
    src_names = pd.read_csv(abl / "data/manifests" / src_m)["barcode"].astype(str).tolist()
    tgt_names = pd.read_csv(abl / "data/manifests" / tgt_m)["barcode"].astype(str).tolist()

    adata = ad.read_h5ad(h5ad)
    cfg = load_config(cfg_path)
    model, _ = load_autoencoder_model(cfg, restore=ckpt, input_dim=adata.n_vars)
    model.eval()

    def dense(a):
        return a.toarray() if sparse.issparse(a) else np.asarray(a)

    train_mask = (adata.obs["split"] == "train").values
    train_X = dense(adata[train_mask].X).astype(np.float64)
    if len(train_X) > TRAIN_CAP:
        rng = np.random.default_rng(0)
        train_X = train_X[rng.choice(len(train_X), TRAIN_CAP, replace=False)]
    clouds = {
        "train": train_X,
        "source": dense(adata[src_names].X).astype(np.float64),
        "target": dense(adata[tgt_names].X).astype(np.float64),
    }

    out_rows = []
    for cloud_name, X in clouds.items():
        xhat = _round_trip(model, X, encode_numpy, decode_numpy)
        mse = float(np.mean((X - xhat) ** 2))
        r2 = _pergene_r2(X, xhat)
        mmd = honest_metrics.mmd_two_sample_mean(xhat, X, ncells_list=(30, 50, 80),
                                                 random_state=0)
        mmd_head = mmd.get(80, next(iter(mmd.values()), float("nan"))) if mmd else float("nan")
        out_rows.append({
            "exp_id": row["exp_id"], "tier": row["tier"], "split": row["split"],
            "gene_space": row["gene_space"], "arm": arm, "prediction": row["prediction"],
            "delta_field": row["delta_field"], "delta_value": row["delta_value"],
            "latent_dim": row["latent_dim"], "beta": row["beta"], "n_iters": row["n_iters"],
            "cloud": cloud_name, "n_cells": int(len(X)),
            "recon_mse": mse, "recon_r2_pergene": r2, "recon_mmd_self": mmd_head,
        })
    return out_rows


def _has_checkpoint(row: dict) -> bool:
    return (AUTO_ROOT / row["run_dir"] / "cache" / "model.pt").exists()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="auto_genecount")
    ap.add_argument("--limit", type=int, default=0, help="process at most N runs (0=all)")
    ap.add_argument(
        "--include-failed",
        action="store_true",
        help="also process non-ok runs that still have cache/model.pt "
             "(e.g. KeyError flush / OOM-after-train latent_sweep fails)",
    )
    ap.add_argument(
        "--failed-only",
        action="store_true",
        help="only process non-ok runs with a checkpoint (skip status=ok)",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip exp_ids already present in recon_sidecar.csv",
    )
    args = ap.parse_args()

    abl = R1.ablation_root()
    sys.path.insert(0, str(abl / "scripts"))
    sys.path.insert(0, str(abl / "cellot"))
    from cellot.models import load_autoencoder_model
    from cellot.utils import load_config
    from cellot_predict import encode_numpy, decode_numpy
    load_fns = {"load_ae": load_autoencoder_model, "load_config": load_config,
                "encode": encode_numpy, "decode": decode_numpy}

    all_tier = [r for r in schema.read_rows()
                if r["tier"] == args.tier and r["prediction"] == "transport_scgen"]
    if args.failed_only:
        rows = [r for r in all_tier if r["status"] != "ok" and _has_checkpoint(r)]
    elif args.include_failed:
        rows = [r for r in all_tier
                if r["status"] == "ok" or (r["status"] != "ok" and _has_checkpoint(r))]
    else:
        rows = [r for r in all_tier if r["status"] == "ok"]

    if args.skip_existing:
        have = {r["exp_id"] for r in _load_existing(OUT_CSV)}
        before = len(rows)
        rows = [r for r in rows if r["exp_id"] not in have]
        print(f"[recon] skip-existing: {before} -> {len(rows)} (already had {len(have)} exp_ids)")

    if args.limit:
        rows = rows[:args.limit]
    print(f"[recon] {len(rows)} AE runs to process "
          f"(failed_only={args.failed_only}, include_failed={args.include_failed})")

    RESULTS.mkdir(parents=True, exist_ok=True)
    all_out = []
    for i, r in enumerate(rows):
        try:
            out = process_run(r, abl, load_fns)
            all_out.extend(out)
            if out:
                t = {o["cloud"]: o for o in out}
                print(f"[{i+1}/{len(rows)}] {r['split']}/{r['gene_space']} "
                      f"{r['delta_field'] or 'baseline'}={r['delta_value']}  "
                      f"status={r['status'][:24]}  "
                      f"MSE train={t['train']['recon_mse']:.4f} "
                      f"target={t['target']['recon_mse']:.4f}  "
                      f"R2pg target={t['target']['recon_r2_pergene']:.3f}", flush=True)
                # Incremental merge so preemption doesn't lose finished runs.
                existing = _load_existing(OUT_CSV)
                merged = _merge_rows(existing, out)
                with open(OUT_CSV, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(merged)
            else:
                print(f"[{i+1}/{len(rows)}] SKIP {r['exp_id']} (missing ckpt/config)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i+1}/{len(rows)}] ERROR {r['exp_id']}: {type(exc).__name__}: {exc}", flush=True)

    print(f"\n[done] {OUT_CSV}  (+{len(all_out)} new cloud-rows from {len(rows)} runs; "
          f"{len(_load_existing(OUT_CSV))} total after merge)")


if __name__ == "__main__":
    main()
