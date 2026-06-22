#!/usr/bin/env python3
"""Queue and run experiments for a tier; respect stop rules."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import yaml

import schema

ROOT = Path(__file__).resolve().parent


def load_space() -> dict:
    with open(ROOT / "search_space.yaml") as f:
        return yaml.safe_load(f)


def load_baselines() -> dict:
    with open(ROOT / "baselines.yaml") as f:
        return yaml.safe_load(f)


def load_experiments() -> list[dict]:
    return schema.read_rows()


def expand_tier_grid(tier_name: str, space: dict) -> list[dict]:
    tier = space["tiers"][tier_name]
    grid = tier.get("grid", {})
    fixed = tier.get("fixed", {})
    keys = list(grid.keys())
    configs = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        cfg = dict(zip(keys, combo))
        cfg.update(fixed)
        cfg["_tier"] = tier_name
        cfg["n_iters"] = tier.get("n_iters", 5000)
        cfg["eval_freq"] = tier.get("eval_freq", 2500)
        cfg["pipeline"] = tier.get("pipeline", cfg.get("pipeline", "cellot_ae_transport_scgen"))
        configs.append(cfg)
    return configs


def apply_delta(base: dict, field: str, value) -> dict:
    cfg = {k: v for k, v in base.items() if k not in ("metrics", "paired_vs", "n_iters")}
    cfg[field] = value
    return cfg


def expand_paired_queue(queue: dict, baselines_doc: dict, tier_name: str, tier: dict) -> list[dict]:
    bl = baselines_doc.get("paired_queues", {})
    if isinstance(queue, str):
        queue = bl[queue]
    elif "baseline_id" not in queue and "name" in queue:
        pass  # inline queue
    elif "baseline_id" not in queue:
        queue = bl.get(queue, queue)

    if queue.get("enabled") is False:
        return []

    ref = baselines_doc["reference_arms"]
    bid = queue["baseline_id"]
    base = ref[bid].copy()
    field = queue["delta_field"]
    configs = []
    for val in queue["delta_values"]:
        cfg = apply_delta(base, field, val)
        cfg["_tier"] = tier_name
        cfg["n_iters"] = tier.get("n_iters", base.get("n_iters", 250000))
        cfg["eval_freq"] = tier.get("eval_freq", 2500)
        cfg["baseline_id"] = bid
        cfg["delta_field"] = field
        cfg["delta_value"] = val
        configs.append(cfg)
    return configs


def expand_tier_paired(tier_name: str, space: dict, baselines_doc: dict) -> list[dict]:
    tier = space["tiers"][tier_name]
    configs = []
    for q in tier.get("queues", []):
        configs.extend(expand_paired_queue(q, baselines_doc, tier_name, tier))
    return configs


def expand_tier(tier_name: str, space: dict, baselines_doc: dict) -> list[dict]:
    tier = space["tiers"][tier_name]
    mode = tier.get("mode", "grid")
    if mode == "paired":
        return expand_tier_paired(tier_name, space, baselines_doc)
    return expand_tier_grid(tier_name, space)


def already_done(cfg: dict, exps: list[dict]) -> bool:
    for e in exps:
        if e.get("status") != "ok":
            continue
        if cfg.get("baseline_id"):
            if (
                e.get("tier") == cfg["_tier"]
                and e.get("baseline_id") == cfg.get("baseline_id")
                and e.get("delta_field") == cfg.get("delta_field")
                and str(e.get("delta_value")) == str(cfg.get("delta_value"))
                and str(e.get("n_iters")) == str(cfg.get("n_iters"))
            ):
                return True
        elif (
            e.get("tier") == cfg["_tier"]
            and e.get("split") == cfg["split"]
            and e.get("gene_space") == str(cfg["gene_space"])
            and str(e.get("n_iters")) == str(cfg["n_iters"])
        ):
            return True
    return False


def write_temp_config(cfg: dict) -> Path:
    d = ROOT / "configs/generated"
    d.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(cfg, sort_keys=True, default=str)
    name = hashlib.sha256(blob.encode()).hexdigest()[:12] + ".json"
    path = d / name
    path.write_text(json.dumps(cfg, indent=2, default=str))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, help="e.g. tier0_smoke or tier1_paired_gene")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--write-configs",
        action="store_true",
        help="Write pending config JSONs and print paths (for parallel sbatch)",
    )
    ap.add_argument("--max", type=int, default=0, help="max runs this invocation (0=all pending)")
    args = ap.parse_args()

    # In --write-configs mode, stdout must contain ONLY config paths (it feeds the SLURM
    # array manifest), so route all diagnostics to stderr.
    def info(*a):
        print(*a, file=sys.stderr if args.write_configs else sys.stdout)

    space = load_space()
    baselines_doc = load_baselines()
    if args.tier not in space["tiers"]:
        info(f"Unknown tier: {args.tier}")
        sys.exit(1)

    exps = load_experiments()
    all_cfg = expand_tier(args.tier, space, baselines_doc)
    pending = [c for c in all_cfg if not already_done(c, exps)]

    info(f"=== orchestrator tier={args.tier} mode={space['tiers'][args.tier].get('mode','grid')} ===")
    info(f"Pending configs: {len(pending)}")

    stop = space["stopping"]
    if sum(1 for e in exps if e.get("status") == "ok") >= stop.get("max_experiments_total", 9999):
        info("[stop] max_experiments_total reached")
        sys.exit(0)

    tier_ok = sum(1 for e in exps if e.get("tier") == args.tier and e.get("status") == "ok")
    if tier_ok >= stop.get("max_experiments_per_tier", 9999):
        info(f"[stop] max_experiments_per_tier reached for {args.tier} ({tier_ok})")
        sys.exit(0)

    n_run = len(pending) if args.max == 0 else min(args.max, len(pending))
    for i, cfg in enumerate(pending[:n_run]):
        label = (
            f"baseline={cfg.get('baseline_id')} delta={cfg.get('delta_field')}={cfg.get('delta_value')}"
            if cfg.get("baseline_id")
            else f"split={cfg['split']} gene_space={cfg['gene_space']}"
        )
        path = write_temp_config(cfg)
        if args.write_configs:
            print(path)
            continue
        cmd = [sys.executable, str(ROOT / "run_one_experiment.py"), "--config", str(path)]
        info(f"[{i+1}/{n_run}] {label} n_iters={cfg['n_iters']}")
        if args.dry_run:
            info("  " + " ".join(cmd))
            continue
        subprocess.run(cmd, check=False)

    if args.dry_run:
        info("(dry-run — no jobs executed)")
    elif args.write_configs and not pending[:n_run]:
        pass  # nothing pending


if __name__ == "__main__":
    main()
