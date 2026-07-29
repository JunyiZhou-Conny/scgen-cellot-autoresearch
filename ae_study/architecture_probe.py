#!/usr/bin/env python3
"""Write the shallow one-hidden architecture probe config(s).

Parallel to the G=2000 probe ``0a6ec2a23117`` (hidden=[4000]=[2G], L=G) under
the frozen Adam recipe. For G=6619 this is hidden=[13238]. Tagged
``architecture_probe_seed0_g{N}`` so G=2000 is untouched.

Usage:
    python ae_study/architecture_probe.py --genes 6619 --print-submit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AUTO_ROOT = Path(__file__).resolve().parent.parent
AE_STUDY_DIR = Path(__file__).resolve().parent
for path in (AUTO_ROOT, AE_STUDY_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import schema  # noqa: E402
import controlled_latent_sweep as cls  # noqa: E402
from run_one_experiment import exp_id_from_config, load_search_space, resolve_arm  # noqa: E402

SPLIT = "scgen"
DEFAULT_GENES = 2000


def probe_tag(genes: int) -> str:
    if genes == DEFAULT_GENES:
        return "architecture_probe_seed0"
    return f"architecture_probe_seed0_g{genes}"


def make_cfg(genes: int) -> dict:
    arm = resolve_arm(SPLIT, str(genes), load_search_space())
    # One-hidden probe at width 2G (G=2000→4000; G=6619→13238).
    h = cls.frozen_hidden(genes)[0]
    return {
        "_tier": probe_tag(genes),
        "baseline_id": arm,
        "split": SPLIT,
        "gene_space": str(genes),
        "pipeline": "cellot_ae_transport_scgen",
        "prediction": "transport_scgen",
        "latent_dim": int(genes),
        "hidden_units": [h],
        "beta": 0.0,
        "dropout": 0.0,
        "split_seed": 0,
        "batch_size": 256,
        "n_iters": 100000,
        "eval_freq": 2500,
        "val_fraction": 0.15,
        "val_seed": 0,
        "training_seed": 0,
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        "delta_field": "architecture",
        "delta_value": "shallow_one_hidden_L=G",
    }


def write_configs(genes: int, print_submit: bool) -> None:
    tag = probe_tag(genes)
    outdir = AUTO_ROOT / "configs" / "generated" / tag
    manifest = AUTO_ROOT / "results" / "logs" / f"{tag}.manifest"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    cfg = make_cfg(genes)
    exp_id = exp_id_from_config(cfg)
    if schema.has_ok(exp_id):
        print(f"[architecture probe] skip already-ok {exp_id}")
        manifest.write_text("")
        return

    path = outdir / f"{exp_id}_shallow_L{genes}.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    manifest.write_text(str(path) + "\n")
    print(f"[architecture probe] G={genes} wrote {path} -> {manifest}")
    if print_submit:
        print("\nSubmit with:")
        print(
            "  AR_GPU_TIME=04:00:00 AR_GPU_CONCURRENCY=1 "
            "AR_GPU_CONSTRAINT='h100|h200' \\\n"
            f"    bash slurm/submit_manifest_gpu.sh "
            f"results/logs/{tag}.manifest ar-shallow-g{genes}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", type=int, default=6619)
    ap.add_argument("--print-submit", action="store_true")
    args = ap.parse_args()
    write_configs(args.genes, args.print_submit)


if __name__ == "__main__":
    main()
