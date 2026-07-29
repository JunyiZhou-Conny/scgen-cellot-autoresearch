#!/usr/bin/env python3
"""explore.py — L1 closed-loop exploration (wires the long-dead --explore flag).

When the fixed ladder is done (or the lab share is idle) and budget remains, this
turns the system self-extending: it gathers the next experiments from
  (a) proposer.py  -- adaptive one-delta frontier expansion (primary), and
  (b) reflect.py follow_ups in results/findings.json (advisory; parsed where possible),
validates each through policy.validate(), writes config JSONs + a manifest, and
submits them as ONE fairshare-capped SLURM array (or prints the chain in --dry-run,
honoring the 'never auto-submit' boundary).

This is the L1 rung: the loop proposes -> runs -> reflects -> proposes again, all
within the guardrails. The L2 proposer supplies the candidates; the L3 director
(director.py) can later replace/augment gather() with LLM reasoning.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import policy
import proposer
import schema
from orchestrator import write_temp_config

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/logs/explore.manifest"
PROPOSAL_LOG = ROOT / "results/proposals.jsonl"


# --------------------------------------------------------- follow-up translation
def translate_followups(findings: dict, space: dict) -> list[dict]:
    """Best-effort parse of reflect.py follow_ups into runnable config fragments.

    reflect.py emits NL actions like 'add split_seed 5-8' or 're-run with an
    alternate seed'. We only translate patterns we can run safely today; the rest
    stay as advisory open-questions (surfaced by synthesize.py). Returns configs
    anchored on baseline A with a single delta.
    """
    cfgs: list[dict] = []
    seed_dim = (space.get("data_build", {}) or {}).get("split_seed", {})
    for tier, f in (findings or {}).items():
        for fu in f.get("follow_ups", []):
            action = str(fu.get("action", "")).lower()
            m = re.search(r"split_seed\s*(\d+)\s*[-to]+\s*(\d+)", action)
            if m and seed_dim:
                lo, hi = int(m.group(1)), int(m.group(2))
                for s in range(lo, hi + 1):
                    if s in (seed_dim.get("values") or []):
                        cfgs.append({
                            **proposer.BASELINE_A,
                            "split": "bunne_ood", "split_seed": s,
                            "_tier": "auto_explore", "baseline_id": "C",
                            "delta_field": "split_seed", "delta_value": s,
                            "hypothesis": f"[from {tier} follow-up] {fu.get('why','')}",
                        })
    return cfgs


# --------------------------------------------------------------- gather + manifest
def gather(state: list[dict] | None = None, space: dict | None = None,
           k: int = 5) -> list[dict]:
    """Validated next experiments: proposer frontier first, then parseable follow-ups."""
    space = space or policy.load_space()
    state = state if state is not None else schema.read_rows()
    findings = {}
    fpath = ROOT / "results/findings.json"
    if fpath.exists():
        try:
            findings = json.loads(fpath.read_text())
        except json.JSONDecodeError:
            findings = {}

    candidates = proposer.propose(state, space, k=k)
    candidates += translate_followups(findings, space)

    # validate + dedupe by (delta_field, delta_value)
    seen, valid = set(), []
    for c in candidates:
        sig = (c.get("delta_field", ""), str(c.get("delta_value", "")))
        if sig in seen:
            continue
        r = policy.validate(c, space, state, mode="explore")
        if r.ok:
            seen.add(sig)
            valid.append(c)
        if len(valid) >= k:
            break
    return valid


def write_manifest(cfgs: list[dict], *, log: bool = True) -> tuple[Path, list[Path]]:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    paths = [write_temp_config(c) for c in cfgs]
    MANIFEST.write_text("\n".join(str(p) for p in paths) + ("\n" if paths else ""))
    if log:  # audit trail: append every proposal with its hypothesis/rationale
        with open(PROPOSAL_LOG, "a") as f:
            for c, p in zip(cfgs, paths):
                f.write(json.dumps({"config": str(p), **c}) + "\n")
    return MANIFEST, paths


def submit(manifest: Path, dry: bool = True) -> None:
    cap = 8
    n = len([ln for ln in manifest.read_text().splitlines() if ln.strip()])
    if n == 0:
        print("[explore] nothing to submit")
        return
    cmd = [
        "sbatch", "--parsable", "--job-name=ar-explore",
        f"--array=0-{n-1}%{cap}",
        "--output=results/logs/ar-explore_%A_%a.out",
        "--error=results/logs/ar-explore_%A_%a.err",
        "slurm/experiment.sbatch", "--manifest", str(manifest),
    ]
    if dry:
        print("[explore][dry-run] would submit:")
        print("  " + " ".join(cmd))
        return
    subprocess.run(["bash", str(ROOT / "slurm/submit_manifest.sh"), str(manifest)],
                   check=False)


def explore_round(k: int = 5, dry: bool = True) -> list[dict]:
    """One explore iteration: gather -> write manifest -> submit (or print)."""
    space = policy.load_space()
    state = schema.read_rows()
    cfgs = gather(state, space, k=k)
    print(f"[explore] {len(cfgs)} validated proposal(s):")
    for c in cfgs:
        tag = (c.get("delta_field") and f"{c['delta_field']}={c['delta_value']}") or c.get("_tier")
        print(f"  - {tag}: {c.get('hypothesis','')[:80]}")
    if not cfgs:
        return []
    manifest, _ = write_manifest(cfgs, log=not dry)
    submit(manifest, dry=dry)
    return cfgs


def _selftest() -> int:
    print("=== explore self-test (dry) ===")
    space = policy.load_space()
    state = [
        {"status": "ok", "split": "scgen", "gene_space": "6619", "delta_field": "",
         "frac_gap_closed_decoded": "0.80"},
    ]
    cfgs = gather(state, space, k=4)
    assert cfgs, "gather should produce proposals"
    assert all(policy.validate(c, space, state).ok for c in cfgs), "all must validate"
    print(f"gathered {len(cfgs)} valid proposals:")
    for c in cfgs:
        print(f"  {c.get('delta_field')}={c.get('delta_value')}")
    print("SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(_selftest())
    explore_round(k=args.k, dry=args.dry_run)
