#!/usr/bin/env python3
"""List failed experiments and surface error.txt / SLURM log hints for the agent."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent

HINTS = {
    "FileNotFoundError": "Check ABLATION_ROOT paths, data arms, or missing cellot venv/model.pt",
    "RuntimeError": "Often OOM or CUDA/device — try slurm/experiment.sbatch mem/time",
    "ModuleNotFoundError": "cellot venv or patch not applied — run setup_cluster.sh",
    "ValueError": "Config/data mismatch — check split_seed h5ad exists for OOD seeds",
    "CalledProcessError": "Training subprocess failed — read cache logs under run_dir",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", help="Filter by tier name")
    ap.add_argument("--retry-hints", action="store_true", help="Print orchestrator retry commands")
    args = ap.parse_args()

    csv_path = ROOT / "results/experiments.csv"
    if not csv_path.exists():
        print("No experiments.csv")
        return

    failed = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            status = row.get("status", "")
            if status == "ok":
                continue
            if args.tier and row.get("tier") != args.tier:
                continue
            if status or row.get("run_dir"):
                failed.append(row)

    if not failed:
        print("No failed runs" + (f" for tier={args.tier}" if args.tier else ""))
        return

    print(f"=== triage_errors ({len(failed)} failed) ===\n")
    for row in failed:
        exp_id = row.get("exp_id", "?")
        tier = row.get("tier", "?")
        status = row.get("status", "?")
        run_dir = ROOT / row.get("run_dir", "")
        print(f"exp={exp_id}  tier={tier}  status={status}  arm={row.get('arm','')}")

        err_kind = status.split(":", 1)[-1] if ":" in status else status
        if err_kind in HINTS:
            print(f"  hint: {HINTS[err_kind]}")

        err_file = run_dir / "error.txt"
        if err_file.exists():
            text = err_file.read_text().strip().splitlines()
            preview = text[-3:] if len(text) > 3 else text
            for line in preview:
                print(f"  error.txt: {line[:200]}")

        logs = sorted((ROOT / "results/logs").glob("exp_*.err"), key=lambda p: p.stat().st_mtime, reverse=True)
        if logs:
            tail = logs[0].read_text().strip().splitlines()[-2:]
            for line in tail:
                print(f"  slurm.err: {line[:200]}")
        print()

    if args.retry_hints:
        tiers = sorted({r.get("tier", "") for r in failed if r.get("tier")})
        print("## Retry (failed rows do not block orchestrator re-submit)\n")
        for t in tiers:
            print(f"  bash slurm/submit_tier_parallel.sh {t}")


if __name__ == "__main__":
    main()
