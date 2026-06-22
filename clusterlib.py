#!/usr/bin/env python3
"""Resolve cluster.yaml into concrete SLURM resources + budget, with env overrides.

Used by the slurm/ submit scripts and autoresearch.py so there is one fairshare
policy. CLI surface (for bash):

    python clusterlib.py sbatch-args <tier>   # --partition=.. --cpus-per-task=.. --mem=.. --time=.. [...]
    python clusterlib.py device <tier>        # cpu|cuda
    python clusterlib.py budget <key>         # e.g. max_concurrent_jobs
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_cluster() -> dict:
    path = ROOT / "cluster.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _env(name: str, default):
    val = os.environ.get(name)
    return val if val not in (None, "") else default


def resolve_tier_resources(tier: str) -> dict:
    """tiers.<name> -> tiers.<kind_of[name]> -> defaults, then env overrides."""
    doc = load_cluster()
    defaults = dict(doc.get("defaults", {}))
    tiers = doc.get("tiers", {})
    kind = doc.get("kind_of", {}).get(tier)

    res = dict(defaults)
    if kind and kind in tiers:
        res.update(tiers[kind])
    if tier in tiers:
        res.update(tiers[tier])

    res["account"] = _env("FASRC_ACCOUNT", doc.get("account", ""))
    res["device"] = _env("FASRC_DEVICE", doc.get("device", "cpu"))
    res["partition"] = _env("FASRC_PARTITION", res.get("partition", "serial_requeue"))
    res["cpus"] = int(_env("FASRC_CPUS", res.get("cpus", 4)))
    res["mem"] = _env("FASRC_MEM", res.get("mem", "16G"))
    res["time"] = _env("FASRC_TIME", res.get("time", "1-00:00:00"))
    res["constraint"] = _env("FASRC_CONSTRAINT", res.get("constraint", ""))
    return res


def budget(key: str, default=None):
    doc = load_cluster()
    val = doc.get("budget", {}).get(key, default)
    env_key = "FASRC_" + key.upper()
    return _env(env_key, val)


def sbatch_args(tier: str) -> list[str]:
    r = resolve_tier_resources(tier)
    args = [
        f"--partition={r['partition']}",
        f"--cpus-per-task={r['cpus']}",
        f"--mem={r['mem']}",
        f"--time={r['time']}",
    ]
    if r.get("account"):
        args.append(f"--account={r['account']}")
    if r.get("constraint"):
        args.append(f"--constraint={r['constraint']}")
    return args


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "sbatch-args":
        print(" ".join(sbatch_args(sys.argv[2])))
    elif cmd == "device":
        print(resolve_tier_resources(sys.argv[2])["device"])
    elif cmd == "budget":
        print(budget(sys.argv[2], ""))
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
