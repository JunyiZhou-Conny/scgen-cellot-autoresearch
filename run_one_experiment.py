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
    """Map (split, gene_space) -> arm id.

    Canonical arms: 6619 ortholog (A/C) and 1000 HVG (B/D). Extra gene-count arms from
    the autoresearch gene-count sweep (250/500/2000/4000, seurat-flavor HVG built by
    scripts/02b_prepare_hvg_arms.py) resolve to a synthetic id ``G{N}_{split}`` whose
    h5ad is ``data/processed/arms/G{N}_{split}.h5ad`` and whose eval manifests are the
    (gene-independent) split manifests.
    """
    gs = str(gene_space)
    arm_map = space["arm_map"]
    if gs in ("6619", "1k"):
        return arm_map[split][gs]
    if gs in ("1000",):  # alias for the canonical 1k HVG arm (B/D)
        return arm_map[split]["1k"]
    return f"G{int(gs)}_{split}"  # extra gene-count arm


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


def arm_h5ad_name(arm: str) -> str:
    """h5ad filename for an arm id (canonical letter or synthetic ``G{N}_{split}``)."""
    if arm in ARM_H5AD:
        return ARM_H5AD[arm]
    return f"{arm}.h5ad"


def arm_manifest_names(arm: str) -> tuple[str, str]:
    """(source, target) eval manifests for an arm id. Manifests are gene-independent,
    keyed only by split, so extra gene-count arms reuse the split manifests."""
    if arm in ARM_MANIFEST:
        return ARM_MANIFEST[arm]
    if arm.endswith("_scgen"):
        return ("scgen_eval_source.csv", "scgen_eval_target.csv")
    return ("bunne_ood_source.csv", "bunne_ood_target.csv")


def exp_id_from_config(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _yf(x) -> str:
    """Format a float as a YAML-1.1-safe literal that PyYAML parses back as a float.

    PyYAML's float resolver requires a decimal point; bare scientific notation like
    '1e-05' is parsed as a STRING (which then crashes torch e.g. weight_decay<=0).
    Expand any sci-notation to plain decimal so beta/lr/weight_decay stay numeric.
    """
    x = float(x)
    s = repr(x)
    if "e" in s or "E" in s:
        s = f"{x:.12f}"  # plain decimal always contains a '.'
    return s


def write_train_config(run_dir: Path, abl: Path, arm: str, cfg: dict) -> Path:
    h5ad = abl / "data/processed/arms" / arm_h5ad_name(arm)
    tier = cfg.get("_tier", "unknown")
    tier_cfg = load_search_space()["tiers"].get(tier, {})
    n_iters = cfg.get("n_iters", tier_cfg.get("n_iters", 5000))
    eval_freq = cfg.get("eval_freq", tier_cfg.get("eval_freq", max(2500, n_iters // 2)))
    hu = cfg.get("hidden_units", [512, 512])
    # device is resolved from cluster.yaml by the sbatch wrapper (CELLOT_DEVICE);
    # cpu is the fairshare-correct default for these small AEs.
    device = os.environ.get("CELLOT_DEVICE", cfg.get("device", "cpu"))
    # Exposed Tier-1 knobs (defaults preserve prior behavior; see space.yaml).
    lr = float(cfg.get("lr", 0.001))
    weight_decay = float(cfg.get("weight_decay", 1.0e-05))
    batch_size = int(cfg.get("batch_size", 256))
    optimizer = str(cfg.get("optimizer", "Adam"))
    scheduler_name = str(cfg.get("scheduler_name", "StepLR"))
    if scheduler_name == "StepLR":
        scheduler_text = "scheduler:\n  gamma: 0.5\n  step_size: 100000"
    elif scheduler_name == "CosineAnnealingLR":
        scheduler_text = (
            "scheduler:\n"
            "  name: CosineAnnealingLR\n"
            f"  T_max: {int(cfg.get('scheduler_t_max', n_iters))}\n"
            f"  eta_min: {_yf(cfg.get('scheduler_eta_min', 1.0e-06))}"
        )
    else:
        raise ValueError(f"Unsupported scheduler_name: {scheduler_name}")
    # Optional overfitting-control fields (ae_study Phase 5). Emitted only when present
    # in the config so all existing configs render byte-identical training blocks.
    extra_training = ""
    if cfg.get("val_fraction"):
        extra_training += f"  val_fraction: {_yf(cfg['val_fraction'])}\n"
        extra_training += f"  val_seed: {int(cfg.get('val_seed', 0))}\n"
    if cfg.get("early_stop_patience"):
        extra_training += f"  early_stop_patience: {int(cfg['early_stop_patience'])}\n"
        extra_training += f"  early_stop_min_delta: {_yf(cfg.get('early_stop_min_delta', 0.0))}\n"
    if "training_seed" in cfg:
        extra_training += f"  seed: {int(cfg['training_seed'])}\n"
    if cfg.get("full_eval"):
        extra_training += "  full_eval: true\n"
    if cfg.get("grad_clip_norm"):
        extra_training += f"  grad_clip_norm: {_yf(cfg['grad_clip_norm'])}\n"
    text = f"""data:
  type: cell
  path: {h5ad}
  source: unst
  target: LPS6
  condition: condition
dataloader:
  batch_size: {batch_size}
  shuffle: true
datasplit:
  name: precomputed
model:
  name: scgen
  beta: {_yf(cfg.get('beta', 0.0))}
  dropout: {_yf(cfg.get('dropout', 0.0))}
  hidden_units: {list(hu)}
  latent_dim: {int(cfg.get('latent_dim', 50))}
optim:
  lr: {_yf(lr)}
  optimizer: {optimizer}
  weight_decay: {_yf(weight_decay)}
{scheduler_text}
training:
  cache_freq: 10000
  eval_freq: {int(eval_freq)}
  logs_freq: 250
  n_iters: {int(n_iters)}
{extra_training}device: {device}
"""
    out = run_dir / "train_config.yaml"
    out.write_text(text)
    return out


def run_train(abl: Path, run_dir: Path, train_cfg: Path) -> None:
    cellot = abl / "cellot"
    env = dict(os.environ)
    # GPU path: the ablation venv's torch is cu130 (too new for the cu12.9 GPU driver),
    # so for CUDA we use the CellOT_gpu env's python (torch 2.3.1+cu121, cuda True on the
    # A100/H100 nodes) with PYTHONPATH pointed at the ablation cellot (device-ported +
    # precomputed/VAE patches). Eval still runs in-process on CPU. CPU path: ablation venv.
    if os.environ.get("CELLOT_DEVICE") == "cuda":
        gpu_py = Path(os.environ.get(
            "CELLOT_GPU_PYTHON", "/n/home01/jzhou1125/.conda/envs/CellOT_gpu/bin/python"))
        py = gpu_py if gpu_py.exists() else (cellot / ".venv/bin/python")
        # CellOT_gpu env has cu121 torch (cuda OK) but anndata 0.7.6 (can't read the arm
        # h5ad). .gpu_libs holds anndata 0.8.0 (reads it, works with numpy 1.19); prepend it
        # so it shadows the env's old anndata. Then use the ablation cellot code (device-ported).
        env["PYTHONPATH"] = f"{ROOT / '.gpu_libs'}:{cellot}"
    else:
        py = cellot / ".venv/bin/python"
    if not py.exists():
        py = Path(sys.executable)
    # Requeue-safe: do NOT pass --restart. The trainer resumes from cache/last.pt
    # (train_auto_encoder restores step + weights), so a preempted/requeued job
    # continues instead of restarting from 0 — essential for long runs.
    cmd = [str(py), "scripts/train.py", "--config", str(train_cfg), "--outdir", str(run_dir)]
    if os.environ.get("FORCE_RESTART") == "1":
        cmd.append("--restart")
    subprocess.run(cmd, cwd=str(cellot), check=True, env=env)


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

    from cellot_predict import (
        decode_numpy,
        encode_numpy,
        predict_fig5_arithmetic,
        predict_transport_scgen,
    )

    sys.path.insert(0, str(ROOT))
    import honest_metrics

    h5ad_path = abl / "data/processed/arms" / arm_h5ad_name(arm)
    src_m, tgt_m = arm_manifest_names(arm)
    src_names = pd.read_csv(abl / "data/manifests" / src_m)["barcode"].astype(str).tolist()
    tgt_names = pd.read_csv(abl / "data/manifests" / tgt_m)["barcode"].astype(str).tolist()

    cfg = load_config(run_dir / "train_config.yaml")
    adata = ad.read_h5ad(h5ad_path)
    source = adata[src_names].copy()
    target = adata[tgt_names].copy()
    for obj in (source, target):
        if sparse.issparse(obj.X):
            obj.X = obj.X.toarray()

    prediction = (cfg_exp or {}).get("prediction", "transport_scgen")
    model = None
    if prediction == "raw_shift":
        # NO autoencoder: additive condition-shift directly in raw gene space. Tests
        # "remove the AE" (Finding 3 — the AE is the OOD bottleneck). shift = mean(LPS6
        # train) - mean(unst train), applied to the real source cells. No encode/decode,
        # so no AE reconstruction tax. The AE is not even trained for this arm.
        train = adata[adata.obs["split"] == "train"]
        Xtr = train.X.toarray() if sparse.issparse(train.X) else np.asarray(train.X)
        labels = train.obs[cfg.data.condition].astype(str).values
        shift = Xtr[labels == str(cfg.data.target)].mean(0) - Xtr[labels == str(cfg.data.source)].mean(0)
        pred_arr = np.asarray(source.X, dtype=np.float64) + np.asarray(shift, dtype=np.float64)
        n_pred_cells = int(pred_arr.shape[0])
        mu_pred = pred_arr.mean(axis=0)
    else:
        model, _ = load_autoencoder_model(cfg, restore=run_dir / "cache/model.pt", input_dim=adata.n_vars)
        model.eval()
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

    # Honest gap-closed metrics (north-star + guardrails). Guarded: a failure here
    # must never lose the run's simple metrics. pred_arr/target/source are dense.
    try:
        tgt_X = np.asarray(target.X, dtype=np.float64)
        src_X = np.asarray(source.X, dtype=np.float64)
        # raw_shift has NO autoencoder -> judge it in the RAW frame (no decoded/encoded
        # frame). For AE models we pass encode/decode for the decoded north-star. The raw
        # frac_gap_closed is the COMMON frame for comparing AE vs no-AE (it includes the
        # AE tax as a real cost), so cross-architecture comparison uses it.
        if model is not None:
            enc = lambda x: encode_numpy(model, np.asarray(x, dtype=np.float32))
            dec = lambda z: decode_numpy(model, np.asarray(z, dtype=np.float32))
        else:
            enc = dec = None
        honest = honest_metrics.compute_honest_metrics(
            np.asarray(pred_arr, dtype=np.float64),
            tgt_X,
            src_X,
            encode=enc,
            decode=dec,
            random_state=int((cfg_exp or {}).get("split_seed", 0)),
        )
        for k in (
            "frac_gap_closed_decoded",
            "frac_r2_closed_decoded",
            "mean_js",
            "frac_gap_closed_latent",
            "frac_gap_closed",
            "frac_r2_closed",
            "headline_ncells",
        ):
            if k in honest:
                metrics[k] = honest[k]
        metrics["honest_detail"] = {
            k: honest[k] for k in ("per_ncells", "honest_ncells", "latent_via",
                                    "honest_notes", "mmd_model", "mmd_floor", "mmd_ceiling",
                                    "mmd_ae_recon_floor", "mmd_decoded_ceiling",
                                    # R^2 gap-closed components: distinguish "mean genuinely
                                    # worse than identity" from "identity already near-perfect
                                    # -> tiny denominator -> frac_r2_closed on a knife-edge".
                                    "r2_self", "r2_identity", "r2_model")
            if k in honest
        }
    except Exception as exc:  # noqa: BLE001 - honest metrics are best-effort
        metrics["honest_error"] = f"{type(exc).__name__}: {exc}"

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
        # raw_shift uses no autoencoder, so don't waste hours training one.
        if cfg.get("prediction") != "raw_shift":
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
        "frac_gap_closed_decoded": metrics.get("frac_gap_closed_decoded", ""),
        "frac_r2_closed_decoded": metrics.get("frac_r2_closed_decoded", ""),
        "mean_js": metrics.get("mean_js", ""),
        "frac_gap_closed_latent": metrics.get("frac_gap_closed_latent", ""),
        "frac_gap_closed": metrics.get("frac_gap_closed", ""),
        "frac_r2_closed": metrics.get("frac_r2_closed", ""),
        "headline_ncells": metrics.get("headline_ncells", ""),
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
