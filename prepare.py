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
    (ROOT / "results/logs").mkdir(parents=True, exist_ok=True)

    import schema

    csv_path = schema.ensure_csv()
    print(f"OK  {csv_path.name} ({len(schema.read_rows())} rows, canonical schema)")

    # Surface the resolved cluster policy so the agent sees the fairshare-aware plan.
    try:
        import clusterlib

        smoke = clusterlib.resolve_tier_resources("tier0_smoke")
        full = clusterlib.resolve_tier_resources("tier1_paired_gene")
        print(
            f"OK  cluster policy: device={full['device']} "
            f"smoke[{smoke['partition']} {smoke['cpus']}cpu {smoke['mem']}] "
            f"full[{full['partition']} {full['cpus']}cpu {full['mem']} {full['time']}] "
            f"max_concurrent={clusterlib.budget('max_concurrent_jobs')}"
        )
    except Exception as exc:  # cluster.yaml optional for pure-local smoke
        print(f"HINT  cluster.yaml not resolved ({exc}); using SLURM defaults")
    print("Done.")


if __name__ == "__main__":
    main()
