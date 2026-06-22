#!/usr/bin/env python3
"""Compare experiments.csv and baselines.yaml — show paired deltas."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
METRICS = ["r2_all", "r_50", "r2_50", "r2_100", "r_100"]


def load_baselines() -> dict:
    with open(ROOT / "baselines.yaml") as f:
        data = yaml.safe_load(f)
    return data.get("reference_arms", {})


def main() -> None:
    print("=== compare_baselines ===\n")

    arms = load_baselines()
    print("## Frozen A–D reference (single-factor pairs)\n")
    pairs = [
        ("A", "B", "gene_space", "scGen split"),
        ("C", "D", "gene_space", "Bunne OOD"),
        ("A", "C", "split", "6619 genes"),
        ("B", "D", "split", "1k HVG"),
    ]
    for left, right, delta, ctx in pairs:
        ml, mr = arms[left]["metrics"], arms[right]["metrics"]
        print(f"### {left} vs {right} ({ctx}; delta={delta})")
        for m in METRICS:
            vl, vr = ml.get(m), mr.get(m)
            if vl is None or vr is None:
                continue
            sign = ">" if vl > vr else ("<" if vl < vr else "=")
            print(f"  {m:8}  {left}={vl:.3f}  {right}={vr:.3f}  ({left} {sign} {right})")
        print()

    csv_path = ROOT / "results/experiments.csv"
    if not csv_path.exists():
        return
    with open(csv_path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("status") == "ok"]

    paired = [r for r in rows if r.get("baseline_id") and r.get("delta_field")]
    if not paired:
        print("## Live paired runs: none yet\n")
        return

    print("## Live paired runs vs baseline\n")
    for r in paired:
        bid = r["baseline_id"]
        if bid not in arms:
            continue
        ref = arms[bid]["metrics"]
        print(f"exp={r['exp_id']}  baseline={bid}  delta={r['delta_field']}={r.get('delta_value','')}")
        for m in METRICS:
            if not r.get(m) or m not in ref:
                continue
            nv, bv = float(r[m]), ref[m]
            d = nv - bv
            print(f"  {m:8}  new={nv:.3f}  base={bv:.3f}  Δ={d:+.3f}")
        print()


if __name__ == "__main__":
    main()
