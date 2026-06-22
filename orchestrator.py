#!/usr/bin/env python3
"""Queue and run experiments for a tier; respect stop rules."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_space() -> dict:
    with open(ROOT / "search_space.yaml") as f:
        return yaml.safe_load(f)


def load_experiments() -> list[dict]:
    csv_path = ROOT / "results/experiments.csv"
    if not csv_path.exists():
        return []
    with open(csv_path) as f:
        return list(csv.DictReader(f))


def config_key(row: dict) -> tuple:
    return (
        row.get("tier", ""),
        row.get("split", ""),
        row.get("gene_space", ""),
        row.get("pipeline", ""),
        str(row.get("latent_dim", "")),
        str(row.get("hidden_units", "")),
        str(row.get("split_seed", "")),
        str(row.get("n_iters", "")),
    )


def expand_tier_grid(tier_name: str, space: dict) -> list[dict]:
    tier = space["tiers"][tier_name]
    grid = tier.get("grid", {})
    fixed = tier.get("fixed", {})
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    configs = []
    for combo in itertools.product(*values):
        cfg = dict(zip(keys, combo))
        cfg.update(fixed)
        cfg["_tier"] = tier_name
        cfg["n_iters"] = tier.get("n_iters", 5000)
        cfg["eval_freq"] = tier.get("eval_freq", 2500)
        cfg["pipeline"] = tier.get("pipeline", cfg.get("pipeline", "cellot_ae_transport_scgen"))
        configs.append(cfg)
    return configs


def already_done(cfg: dict, exps: list[dict]) -> bool:
    for e in exps:
        if e.get("status") != "ok":
            continue
        if (
            e.get("tier") == cfg["_tier"]
            and e.get("split") == cfg["split"]
            and e.get("gene_space") == str(cfg["gene_space"])
            and str(e.get("n_iters")) == str(cfg["n_iters"])
            and str(e.get("latent_dim")) == str(cfg.get("latent_dim", 50))
            and str(e.get("split_seed")) == str(cfg.get("split_seed", 0))
        ):
            return True
    return False


def primary_metric(space: dict, split: str) -> str:
    regime = "scgen" if split == "scgen" else "bunne_ood"
    return space["metrics"][regime]["primary"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, help="e.g. tier0_smoke")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="max runs this invocation (0=all pending)")
    args = ap.parse_args()

    space = load_space()
    if args.tier not in space["tiers"]:
        print(f"Unknown tier: {args.tier}")
        sys.exit(1)

    exps = load_experiments()
    pending = [c for c in expand_tier_grid(args.tier, space) if not already_done(c, exps)]

    print(f"=== orchestrator tier={args.tier} ===")
    print(f"Pending configs: {len(pending)}")

    stop = space["stopping"]
    total_ok = sum(1 for e in exps if e.get("status") == "ok")
    if total_ok >= stop.get("max_experiments_total", 9999):
        print("[stop] max_experiments_total reached")
        sys.exit(0)

    tier_ok = sum(1 for e in exps if e.get("status") == "ok" and e.get("tier") == args.tier)
    if tier_ok >= stop.get("max_experiments_per_tier", 9999):
        print(f"[stop] max_experiments_per_tier reached for {args.tier}")
        sys.exit(0)

    n_run = len(pending) if args.max == 0 else min(args.max, len(pending))
    for i, cfg in enumerate(pending[:n_run]):
        cmd = [
            sys.executable,
            str(ROOT / "run_one_experiment.py"),
            "--config",
            str(write_temp_config(cfg)),
        ]
        print(f"[{i+1}/{n_run}] split={cfg['split']} gene_space={cfg['gene_space']} n_iters={cfg['n_iters']}")
        if args.dry_run:
            print("  ", " ".join(cmd))
            continue
        subprocess.run(cmd, check=False)

    if args.dry_run:
        print("(dry-run — no jobs executed)")


def write_temp_config(cfg: dict) -> Path:
    d = ROOT / "configs/generated"
    d.mkdir(parents=True, exist_ok=True)
    import hashlib

    blob = json.dumps(cfg, sort_keys=True)
    name = hashlib.sha256(blob.encode()).hexdigest()[:12] + ".json"
    path = d / name
    path.write_text(json.dumps(cfg, indent=2))
    return path


if __name__ == "__main__":
    main()
