#!/usr/bin/env python3
"""Phase 4 (PLAN.md §6): exhaustive latent-dim sweep — configs + GPU manifest.

Sweeps the AE bottleneck from ~1 up to the gene count, EVERYTHING else fixed, to measure
where reconstruction actually saturates and whether it matches the PCA-95% ceiling (the
direct causal test of the bottleneck belief; Phase 1 was only correlational).

No fake bottleneck: hidden width scales as a fixed 2:1 funnel hidden=[max(512,2L)]x2 so the
latent is ALWAYS the tightest point. Overfitting control (Phase 5) is enabled: a 15%
held-out validation split + early stopping (the parameter count grows with L, so large-L
AEs can overfit).

Scope: G in {6619 (primary), 2000 (shape-check)} x both splits, log-spaced L (capped at
4096 for 6619 to bound cost — that still passes the PCA-95% dim of ~3826). Writes JSON
configs to configs/generated/latent_sweep/ + a manifest for slurm/submit_manifest_gpu.sh.

Usage:
    python ae_study/latent_sweep.py                 # write configs + manifest (no submit)
    python ae_study/latent_sweep.py --print-submit  # also print the submit command
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AUTO_ROOT = Path(__file__).resolve().parent.parent
if str(AUTO_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTO_ROOT))

from run_one_experiment import exp_id_from_config, resolve_arm, load_search_space  # noqa: E402
import schema  # noqa: E402

OUTDIR = AUTO_ROOT / "configs" / "generated" / "latent_sweep"
MANIFEST = AUTO_ROOT / "results" / "logs" / "latent_sweep.manifest"

SPLITS = ["scgen", "bunne_ood"]
N_ITERS = 50000
EVAL_FREQ = 2500
VAL_FRACTION = 0.15
ES_PATIENCE = 8          # 8 x eval_freq(2500) = stop after 20k iters w/o val improvement
ES_MIN_DELTA = 0.0

# Log-spaced latent grids per gene count, plus the PCA-95% dim as a dense anchor.
# 6619 capped at 4096 (> its PCA-95% of 3826) to bound the most expensive runs.
GRIDS = {
    6619: [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
           768, 1024, 1536, 2048, 3072, 3826, 4096],
    2000: [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
           768, 1024, 1152, 1536, 2000],
}


def hidden_for(L: int) -> list[int]:
    """2:1 funnel so the latent is always the true bottleneck (no fake bottleneck)."""
    h = max(512, 2 * L)
    return [h, h]


def make_cfg(split: str, genes: int, L: int) -> dict:
    arm = resolve_arm(split, str(genes), load_search_space())
    cfg = {
        "_tier": "latent_sweep",
        "baseline_id": arm,
        "split": split,
        "gene_space": str(genes),
        "pipeline": "cellot_ae_transport_scgen",
        "prediction": "transport_scgen",
        "latent_dim": int(L),
        "hidden_units": hidden_for(L),
        "beta": 0.0,
        "dropout": 0.0,
        "split_seed": 0,
        "n_iters": N_ITERS,
        "eval_freq": EVAL_FREQ,
        "val_fraction": VAL_FRACTION,
        "val_seed": 0,
        "early_stop_patience": ES_PATIENCE,
        "early_stop_min_delta": ES_MIN_DELTA,
        "delta_field": "latent_dim",
        "delta_value": int(L),
    }
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", type=int, nargs="+", default=[6619, 2000])
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--print-submit", action="store_true")
    args = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    lines, n_skip = [], 0
    for genes in args.genes:
        grid = GRIDS[genes]
        for split in args.splits:
            for L in grid:
                cfg = make_cfg(split, genes, L)
                eid = exp_id_from_config(cfg)
                if schema.has_ok(eid):
                    n_skip += 1
                    continue
                path = OUTDIR / f"{eid}_g{genes}_{split}_L{L}.json"
                path.write_text(json.dumps(cfg, indent=2))
                lines.append(str(path))

    MANIFEST.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"[latent_sweep] wrote {len(lines)} configs -> {MANIFEST}  (skipped {n_skip} already-ok)")
    print(f"[latent_sweep] genes={args.genes} splits={args.splits}")
    print(f"[latent_sweep] hidden=[max(512,2L)]x2, val_fraction={VAL_FRACTION}, "
          f"early_stop_patience={ES_PATIENCE}, n_iters={N_ITERS}")
    if args.print_submit:
        print("\nSubmit with:")
        print(f"  ABLATION_ROOT=$ABLATION_ROOT bash slurm/submit_manifest_gpu.sh "
              f"{MANIFEST.relative_to(AUTO_ROOT)} ar-latsweep")


if __name__ == "__main__":
    main()
