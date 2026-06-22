#!/usr/bin/env python3
"""Summarize experiments.csv → leaderboard.csv + stdout."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_space() -> dict:
    with open(ROOT / "search_space.yaml") as f:
        return yaml.safe_load(f)


def main() -> None:
    csv_path = ROOT / "results/experiments.csv"
    if not csv_path.exists():
        print("No experiments.csv — run prepare.py first")
        return

    with open(csv_path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("status") == "ok"]

    if not rows:
        print("No successful runs yet")
        return

    space = load_space()
    best: dict[tuple, dict] = {}

    for r in rows:
        split = r["split"]
        primary = space["metrics"]["scgen" if split == "scgen" else "bunne_ood"]["primary"]
        key = (r["tier"], split, r["gene_space"])
        val = float(r.get(primary) or 0)
        if key not in best or val > float(best[key].get(primary) or 0):
            best[key] = {**r, "_primary": primary, "_primary_val": val}

    out = ROOT / "results/leaderboard.csv"
    fields = list(rows[0].keys()) + ["_primary", "_primary_val"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in sorted(best.values(), key=lambda x: (x["tier"], x["split"], x["gene_space"])):
            w.writerow(row)

    print(f"=== leaderboard ({len(best)} cells) ===")
    for row in sorted(best.values(), key=lambda x: (x["tier"], x["split"], x["gene_space"])):
        print(
            f"  {row['tier']:16} {row['split']:10} {row['gene_space']:4} "
            f"{row['_primary']}={float(row['_primary_val']):.4f}  exp={row['exp_id']}  arm={row['arm']}"
        )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
