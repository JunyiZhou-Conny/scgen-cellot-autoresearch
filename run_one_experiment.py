#!/usr/bin/env python3
"""Run one experiment: train → predict → eval → append experiments.csv."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

import schema

ROOT = Path(__file__).resolve().parent


def ablation_root() -> Path:
    p = os.environ.get("ABLATION_ROOT")
    if not p:
        raise RuntimeError("Set ABLATION_ROOT")
    return Path(p).expanduser().resolve()


def load_search_space() -> dict:
    with open(ROOT / "search_space.yaml") as f:
        return yaml.safe_load(f)


def resolve_arm(split: str, gene_space: str, space: dict) -> str:
    arm_map = space["arm_map"]
    key = "6619" if str(gene_space) in ("6619", 6619) else "1k"
    return arm_map[split][key]


ARM_H5AD = {
    "A": "A_6619_scgen_split.h5ad",
    "B": "B_1k_scgen_split.h5ad",
    "C": "C_6619_bunne_ood.h5ad",
    "D": "D_1k_bunne_ood.h5ad",
}

ARM_MANIFEST = {
    "A": ("scgen_eval_source.csv", "scgen_eval_target.csv"),
    "B": ("scgen_eval_source.csv", "scgen_eval_target.csv"),
    "C": ("bunne_ood_source.csv", "bunne_ood_target.csv"),
    "D": ("bunne_ood_source.csv", "bunne_ood_target.csv"),
}


def exp_id_from_config(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def write_train_config(run_dir: Path, abl: Path, arm: str, cfg: dict) -> Path:
    h5ad = abl / "data/processed/arms" / ARM_H5AD[arm]
    tier = cfg.get("_tier", "unknown")
    tier_cfg = load_search_space()["tiers"].get(tier, {})
    n_iters = cfg.get("n_iters", tier_cfg.get("n_iters", 5000))
    eval_freq = cfg.get("eval_freq", tier_cfg.get("eval_freq", max(2500, n_iters // 2)))
    hu = cfg.get("hidden_units", [512, 512])
    # device is resolved from cluster.yaml by the sbatch wrapper (CELLOT_DEVICE);
    # cpu is the fairshare-correct default for these small AEs.
    device = os.environ.get("CELLOT_DEVICE", cfg.get("device", "cpu"))
    text = f"""data:
  type: cell
  path: {h5ad}
  source: unst
  target: LPS6
  condition: condition
dataloader:
  batch_size: 256
  shuffle: true
datasplit:
  name: precomputed
model:
  name: scgen
  beta: {float(cfg.get('beta', 0.0))}
  dropout: {float(cfg.get('dropout', 0.0))}
  hidden_units: {list(hu)}
  latent_dim: {int(cfg.get('latent_dim', 50))}
optim:
  lr: 0.001
  optimizer: Adam
  weight_decay: 1.0e-05
scheduler:
  gamma: 0.5
  step_size: 100000
training:
  cache_freq: 10000
  eval_freq: {int(eval_freq)}
  logs_freq: 250
  n_iters: {int(n_iters)}
device: {device}
"""
    out = run_dir / "train_config.yaml"
    out.write_text(text)
    return out


def run_train(abl: Path, run_dir: Path, train_cfg: Path) -> None:
    cellot = abl / "cellot"
    py = cellot / ".venv/bin/python"
    if not py.exists():
        py = Path(sys.executable)
    subprocess.run(
        [str(py), "scripts/train.py", "--config", str(train_cfg), "--outdir", str(run_dir), "--restart"],
        cwd=str(cellot),
        check=True,
    )


def run_predict_eval(abl: Path, run_dir: Path, arm: str, cfg_exp: dict | None = None) -> dict:
    sys.path.insert(0, str(abl / "scripts"))
    sys.path.insert(0, str(abl / "cellot"))
    import anndata as ad
    import numpy as np
    import pandas as pd
    import torch
    from scipy import sparse, stats

    import scanpy as sc
    from cellot.models import load_autoencoder_model
    from cellot.utils import load_config

    from cellot_predict import predict_fig5_arithmetic, predict_transport_scgen

    h5ad_path = abl / "data/processed/arms" / ARM_H5AD[arm]
    src_m, tgt_m = ARM_MANIFEST[arm]
    src_names = pd.read_csv(abl / "data/manifests" / src_m)["barcode"].astype(str).tolist()
    tgt_names = pd.read_csv(abl / "data/manifests" / tgt_m)["barcode"].astype(str).tolist()

    cfg = load_config(run_dir / "train_config.yaml")
    adata = ad.read_h5ad(h5ad_path)
    source = adata[src_names].copy()
    target = adata[tgt_names].copy()
    for obj in (source, target):
        if sparse.issparse(obj.X):
            obj.X = obj.X.toarray()

    model, _ = load_autoencoder_model(cfg, restore=run_dir / "cache/model.pt", input_dim=adata.n_vars)
    model.eval()

    prediction = (cfg_exp or {}).get("prediction", "transport_scgen")
    if prediction == "fig5_arithmetic":
        pred_arr, n_fig5 = predict_fig5_arithmetic(model, adata, random_state=0)
        mu_pred = pred_arr.mean(axis=0)
        n_pred_cells = n_fig5
    else:
        train = adata[adata.obs["split"] == "train"].copy()
        pred_arr = predict_transport_scgen(model, source, cfg, train)
        n_pred_cells = int(pred_arr.shape[0])
        mu_pred = pred_arr.mean(axis=0)

    mu_true = np.asarray(target.X.mean(axis=0)).ravel()
    r_all = float(stats.pearsonr(mu_pred, mu_true).statistic)
    r2_all = r_all**2

    ref = ad.read_h5ad(h5ad_path)
    key = "marker_genes-condition-rank"
    if key in ref.varm and "LPS6" in ref.varm[key].columns:
        ranks = ref.varm[key]["LPS6"].astype(float)
        markers = ref.var_names[ranks.argsort()].astype(str)
    else:
        rat = ref[ref.obs["species"] == "rat"].copy()
        sc.tl.rank_genes_groups(rat, groupby="condition", reference="unst", method="wilcoxon", use_raw=False)
        markers = sc.get.rank_genes_groups_df(rat, group="LPS6")["names"].astype(str)

    genes = pd.Index(ref.var_names)

    def subset(n: int) -> tuple[float, float]:
        sel = [g for g in markers[:n] if g in genes]
        idx = [genes.get_loc(g) for g in sel]
        r = float(stats.pearsonr(mu_pred[idx], mu_true[idx]).statistic)
        return r, r**2

    r_50, r2_50 = subset(50)
    r_100, r2_100 = subset(100)

    metrics = {
        "arm": arm,
        "genes": int(len(genes)),
        "prediction": prediction,
        "n_pred_cells": n_pred_cells,
        "n_true_cells": int(target.n_obs),
        "r_all": r_all,
        "r2_all": r2_all,
        "r_50": r_50,
        "r2_50": r2_50,
        "r_100": r_100,
        "r2_100": r2_100,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, help="JSON experiment config")
    ap.add_argument("--tier", default="tier0_smoke")
    ap.add_argument("--split", choices=["scgen", "bunne_ood"])
    ap.add_argument("--gene-space", dest="gene_space", choices=["6619", "1k"])
    ap.add_argument("--n-iters", type=int)
    args = ap.parse_args()

    abl = ablation_root()
    space = load_search_space()

    if args.config:
        cfg = json.loads(args.config.read_text())
    else:
        if not args.split or not args.gene_space:
            ap.error("Provide --config or both --split and --gene-space")
        tier_cfg = space["tiers"][args.tier]
        cfg = {
            "_tier": args.tier,
            "split": args.split,
            "gene_space": args.gene_space,
            "pipeline": tier_cfg.get("pipeline", "cellot_ae_transport_scgen"),
            "n_iters": args.n_iters or tier_cfg.get("n_iters", 5000),
            **tier_cfg.get("fixed", {}),
        }

    cfg["_tier"] = cfg.get("_tier", args.tier)
    if cfg.get("pipeline") == "tf_vae_fig5":
        print("[error] pipeline tf_vae_fig5 is stack_compare — use Stage 0 manual path, not paired tier")
        sys.exit(2)
    arm = resolve_arm(cfg["split"], cfg["gene_space"], space)
    eid = exp_id_from_config(cfg)
    if schema.has_ok(eid):
        print(f"[skip] {eid} already completed ok (idempotent re-run)")
        return
    run_dir = ROOT / "results/runs" / f"{eid}_{cfg['split']}_{cfg['gene_space']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiment.json").write_text(json.dumps(cfg, indent=2))

    t0 = time.time()
    status = "ok"
    metrics: dict = {}
    err_msg = ""
    try:
        train_cfg = write_train_config(run_dir, abl, arm, cfg)
        (run_dir / "config.yaml").write_text(train_cfg.read_text())
        run_train(abl, run_dir, train_cfg)
        metrics = run_predict_eval(abl, run_dir, arm, cfg)
    except Exception as exc:
        status = f"error:{type(exc).__name__}"
        err_msg = str(exc)
        (run_dir / "error.txt").write_text(err_msg)
    wall = time.time() - t0
    hu = cfg.get("hidden_units", [512, 512])
    row = {
        "exp_id": eid,
        "tier": cfg["_tier"],
        "baseline_id": cfg.get("baseline_id", ""),
        "delta_field": cfg.get("delta_field", ""),
        "delta_value": cfg.get("delta_value", ""),
        "split": cfg["split"],
        "gene_space": cfg["gene_space"],
        "pipeline": cfg.get("pipeline", "cellot_ae_transport_scgen"),
        "prediction": cfg.get("prediction", "transport_scgen"),
        "latent_dim": cfg.get("latent_dim", 50),
        "hidden_units": str(hu),
        "beta": cfg.get("beta", 0.0),
        "split_seed": cfg.get("split_seed", 0),
        "n_iters": cfg.get("n_iters", 5000),
        "arm": arm,
        "status": status,
        "r_all": metrics.get("r_all", ""),
        "r2_all": metrics.get("r2_all", ""),
        "r_50": metrics.get("r_50", ""),
        "r2_50": metrics.get("r2_50", ""),
        "r_100": metrics.get("r_100", ""),
        "r2_100": metrics.get("r2_100", ""),
        "n_pred_cells": metrics.get("n_pred_cells", ""),
        "n_true_cells": metrics.get("n_true_cells", ""),
        "wall_sec": round(wall, 1),
        "run_dir": str(run_dir.relative_to(ROOT)),
    }
    schema.append_row(row)
    print(json.dumps(row, indent=2))
    if status != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
