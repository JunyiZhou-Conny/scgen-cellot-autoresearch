#!/usr/bin/env python3
"""Fixed environment checks — do not modify during agent search loops."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def ablation_root() -> Path:
    raw = os.environ.get("ABLATION_ROOT")
    if not raw:
        print("[error] Set ABLATION_ROOT to scgen-cellot-ablation path")
        sys.exit(1)
    p = Path(raw).expanduser().resolve()
    if not p.is_dir():
        print(f"[error] ABLATION_ROOT not found: {p}")
        sys.exit(1)
    return p


def main() -> None:
    abl = ablation_root()
    print(f"=== autoresearch prepare ===")
    print(f"AUTORESEARCH_ROOT: {ROOT}")
    print(f"ABLATION_ROOT:     {abl}")

    required = [
        abl / "data/processed/arms/A_6619_scgen_split.h5ad",
        abl / "data/manifests/scgen_eval_source.csv",
        abl / "cellot/scripts/train.py",
    ]
    for path in required:
        if path.exists():
            print(f"OK  {path.relative_to(abl)}")
        else:
            print(f"MISSING  {path}")
            sys.exit(1)

    venv_py = abl / "cellot/.venv/bin/python"
    if venv_py.exists():
        print(f"OK  cellot venv")
    else:
        print(f"HINT  create cellot venv in ablation repo")

    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/runs").mkdir(parents=True, exist_ok=True)
    csv = ROOT / "results/experiments.csv"
    if not csv.exists():
        csv.write_text(
            "exp_id,tier,baseline_id,delta_field,delta_value,split,gene_space,pipeline,"
            "latent_dim,hidden_units,beta,split_seed,n_iters,arm,status,r_all,r2_all,"
            "r_50,r2_50,r_100,r2_100,n_pred_cells,n_true_cells,wall_sec,run_dir\n"
        )
        print(f"OK  created {csv.name}")
    else:
        print(f"OK  {csv.name} exists")
    print("Done.")


if __name__ == "__main__":
    main()
