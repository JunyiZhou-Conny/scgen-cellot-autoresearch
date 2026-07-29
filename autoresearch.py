#!/usr/bin/env python3
"""Autonomous autoresearch loop: submit -> watch -> reflect -> decide -> continue -> synthesize.

This is the driver that makes the tier ladder run itself on the cluster without a human
babysitting each step, while staying inside a fairshare-aware budget (cluster.yaml).

Phases per tier (logged explicitly so progress is legible):
  WORK     submit pending configs as a capped SLURM array (never exceed the budget)
  WAIT     poll squeue + experiments.csv until the tier completes or stalls
  TRIAGE   on failures, surface hints and resubmit (resumes from cache/last.pt), bounded
  REFLECT  run reflect.py -> results/findings.json + results/insights.md (decision recorded)
  DECIDE   advance / flag-anomaly-and-continue / (optional) spawn follow-up / stop

Stop conditions (search_space.yaml: stopping):
  - tier ladder exhausted              -> SYNTHESIZE -> results/intuitions.md, exit 0
  - max_experiments_total reached      -> stop
  - wall-clock budget (--max-hours)    -> stop
  - fairshare floor breached           -> pause (back off), then re-check

Modes:
  --loop        run the whole ladder autonomously (default for the driver job)
  --once        advance exactly one pending tier, then exit (good for agent sessions / cron)
  --status      print state and exit (no side effects)
  --dry-run     plan only; submit nothing
  --explore     when the fixed ladder is done and budget remains, spawn reflect.py follow-ups
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import clusterlib
import schema
from orchestrator import (
    already_done,
    expand_tier,
    load_baselines,
    load_space,
)

ROOT = Path(__file__).resolve().parent
JOB_PREFIX = "ar-"  # array jobs are ar-<tier>; the driver job is ar-driver


# --------------------------------------------------------------------------- shell helpers
def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def have_slurm() -> bool:
    return shutil.which("sbatch") is not None and shutil.which("squeue") is not None


def squeue_our_jobs() -> int:
    """Count our experiment jobs (running+pending), excluding the driver itself."""
    if shutil.which("squeue") is None:
        return 0
    user = os.environ.get("USER", "")
    res = sh(["squeue", "-u", user, "-h", "-o", "%j"])
    if res.returncode != 0:
        return 0
    n = 0
    for name in res.stdout.split():
        if name.startswith(JOB_PREFIX) and name != "ar-driver":
            n += 1
    return n


def fairshare_score() -> float | None:
    """Best-effort lab fairshare score in [0,1]; None if sshare is unavailable."""
    if shutil.which("sshare") is None:
        return None
    res = sh(["sshare", "-U", "-n", "-P", "-o", "FairShare"])
    if res.returncode != 0:
        return None
    for tok in res.stdout.replace("|", " ").split():
        try:
            return float(tok)
        except ValueError:
            continue
    return None


# --------------------------------------------------------------------------- experiment state
def tier_counts(tier: str, space: dict, baselines: dict) -> dict:
    rows = schema.read_rows()
    all_cfg = expand_tier(tier, space, baselines)
    total = len(all_cfg)
    pending = [c for c in all_cfg if not already_done(c, rows)]
    ok = sum(1 for r in rows if r.get("tier") == tier and r.get("status") == "ok")
    err = sum(1 for r in rows if r.get("tier") == tier and str(r.get("status", "")).startswith("error"))
    return {"total": total, "ok": ok, "err": err, "pending": len(pending)}


def total_ok() -> int:
    return sum(1 for r in schema.read_rows() if r.get("status") == "ok")


# --------------------------------------------------------------------------- actions
def submit_tier(tier: str, dry: bool) -> None:
    if dry:
        print(f"  [dry-run] would submit array for tier={tier}")
        return
    if not have_slurm():
        if tier == "tier0_smoke":
            print("  [local] no SLURM — running smoke sequentially via orchestrator")
            subprocess.run([sys.executable, str(ROOT / "orchestrator.py"), "--tier", tier], check=False)
        else:
            print(f"  [skip] no SLURM and tier={tier} is a full run — submit on the cluster")
        return
    subprocess.run(["bash", str(ROOT / "slurm/submit_tier_array.sh"), tier], check=False)


def triage(tier: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "triage_errors.py"), "--tier", tier, "--retry-hints"], check=False)


def reflect(tier: str) -> dict:
    subprocess.run([sys.executable, str(ROOT / "reflect.py"), "--tier", tier], check=False)
    fpath = ROOT / "results/findings.json"
    if fpath.exists():
        try:
            return json.loads(fpath.read_text()).get(tier, {})
        except json.JSONDecodeError:
            return {}
    return {}


def synthesize() -> None:
    subprocess.run([sys.executable, str(ROOT / "synthesize.py")], check=False)


# --------------------------------------------------------------------------- wait loop
def wait_for_tier(tier: str, space: dict, baselines: dict, poll: int, dry: bool) -> str:
    """Block until the tier is done or stalls. Returns 'done' | 'stalled'."""
    if dry:
        return "done"
    no_progress = 0
    last_ok = -1
    while True:
        c = tier_counts(tier, space, baselines)
        jobs = squeue_our_jobs()
        print(f"  [WAIT] tier={tier} ok={c['ok']}/{c['total']} err={c['err']} "
              f"pending={c['pending']} our_jobs_in_queue={jobs}")
        if c["ok"] >= c["total"]:
            return "done"
        # Nothing of ours queued and still incomplete -> the array drained without finishing.
        if jobs == 0:
            no_progress += 1
            if c["ok"] == last_ok and no_progress >= 2:
                return "stalled"
        else:
            no_progress = 0
        last_ok = c["ok"]
        time.sleep(poll)


# --------------------------------------------------------------------------- idle wait
def wait_for_idle(poll: int, max_polls: int = 2880) -> None:
    """Block until none of OUR (ar-*) jobs remain in the queue. Generic waiter used
    by the explore phase, which submits an explicit manifest (not a named tier)."""
    for _ in range(max_polls):
        jobs = squeue_our_jobs()
        if jobs == 0:
            return
        print(f"  [WAIT-explore] our_jobs_in_queue={jobs}")
        time.sleep(poll)


# --------------------------------------------------------------------------- explore phase
def explore_phase(space: dict, *, dry: bool, started: float, max_hours: float) -> None:
    """L1 closed loop: propose (proposer + follow-ups) -> run -> repeat, within budget.

    Replaces the long-dead --explore stub. Bounded by stop_reasons() and by running
    out of novel, validated proposals."""
    import explore as explore_mod

    cap = int(clusterlib.budget("max_concurrent_jobs", 8) or 8)
    poll = int(clusterlib.budget("poll_interval_sec", 120) or 120)
    max_rounds = 50
    print("[EXPLORE] ladder complete + --explore set; entering adaptive exploration")
    for rnd in range(max_rounds):
        reasons = stop_reasons(space, started, max_hours)
        if reasons:
            print(f"[EXPLORE][STOP] {'; '.join(reasons)}")
            return
        print(f"[EXPLORE] round {rnd + 1}")
        cfgs = explore_mod.explore_round(k=cap, dry=dry)
        if not cfgs:
            print("[EXPLORE] no novel validated proposals left — exploration converged")
            return
        if dry:
            print("[EXPLORE][dry-run] previewed one round; not looping")
            return
        wait_for_idle(poll)


# --------------------------------------------------------------------------- one tier
def advance_one_tier(tier: str, space: dict, baselines: dict, *, dry: bool) -> str:
    """Drive a single tier to completion + reflection. Returns 'completed' | 'stuck' | 'skip'."""
    c = tier_counts(tier, space, baselines)
    if c["ok"] >= c["total"] and c["total"] > 0:
        print(f"[SKIP] tier={tier} already complete ({c['ok']}/{c['total']})")
        return "skip"

    max_retries = int(clusterlib.budget("max_retries_per_run", 3) or 3)
    poll = int(clusterlib.budget("poll_interval_sec", 120) or 120)

    print(f"[WORK] tier={tier} pending={c['pending']}/{c['total']}")
    submit_tier(tier, dry)

    if dry:
        print(f"[DECIDE] tier={tier} -> advance (dry-run; nothing submitted)")
        return "completed"

    for attempt in range(max_retries + 1):
        outcome = wait_for_tier(tier, space, baselines, poll, dry)
        c = tier_counts(tier, space, baselines)
        if c["ok"] >= c["total"]:
            break
        if outcome == "stalled":
            if attempt >= max_retries:
                print(f"[STUCK] tier={tier} after {attempt} retries: ok={c['ok']}/{c['total']} err={c['err']}")
                triage(tier)
                return "stuck"
            print(f"[TRIAGE] tier={tier} attempt {attempt + 1}/{max_retries} — resubmitting failed/incomplete")
            triage(tier)
            submit_tier(tier, dry)

    print(f"[REFLECT] tier={tier}")
    finding = reflect(tier) if not dry else {}
    decision = (finding.get("decision") or "advance") if finding else "advance"
    print(f"[DECIDE] tier={tier} -> {decision}")
    for note in finding.get("anomalies", []) if finding else []:
        print(f"   anomaly: {note}")
    return "completed"


# --------------------------------------------------------------------------- stop checks
def stop_reasons(space: dict, started: float, max_hours: float) -> list[str]:
    reasons = []
    stop = space.get("stopping", {})
    cap = int(stop.get("max_experiments_total", 9999))
    if total_ok() >= cap:
        reasons.append(f"max_experiments_total reached ({cap})")
    if max_hours and (time.time() - started) / 3600.0 >= max_hours:
        reasons.append(f"wall-clock budget reached ({max_hours}h)")
    floor = clusterlib.budget("fairshare_floor", None)
    fs = fairshare_score()
    if floor not in (None, "") and fs is not None and fs < float(floor):
        reasons.append(f"fairshare {fs:.3f} < floor {floor} (over-using share)")
    return reasons


def print_status(space: dict, baselines: dict) -> None:
    print("=== autoresearch status ===")
    fs = fairshare_score()
    print(f"slurm={'yes' if have_slurm() else 'no'}  "
          f"our_jobs_in_queue={squeue_our_jobs()}  "
          f"fairshare={fs if fs is not None else 'n/a'}  total_ok={total_ok()}")
    for tier in space["tier_order"]:
        c = tier_counts(tier, space, baselines)
        state = "done" if c["ok"] >= c["total"] and c["total"] else f"{c['ok']}/{c['total']}"
        print(f"  {tier:24} {state:>10}  err={c['err']} pending={c['pending']}")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loop", action="store_true", help="run the whole ladder autonomously")
    ap.add_argument("--once", action="store_true", help="advance exactly one pending tier")
    ap.add_argument("--status", action="store_true", help="print state and exit")
    ap.add_argument("--dry-run", action="store_true", help="plan only; submit nothing")
    ap.add_argument("--explore", action="store_true", help="spawn follow-ups when the ladder is done")
    ap.add_argument("--max-hours", type=float, default=0.0, help="wall-clock budget (0=none)")
    args = ap.parse_args()

    subprocess.run([sys.executable, str(ROOT / "prepare.py")], check=False)
    space = load_space()
    baselines = load_baselines()

    if args.status:
        print_status(space, baselines)
        return

    started = time.time()
    order = space["tier_order"]

    for tier in order:
        reasons = stop_reasons(space, started, args.max_hours)
        if reasons:
            print(f"[STOP] {'; '.join(reasons)}")
            break
        outcome = advance_one_tier(tier, space, baselines, dry=args.dry_run)
        if args.once and outcome in ("completed", "stuck"):
            print("[once] advanced one tier — exiting")
            return
        if outcome == "stuck" and not args.loop:
            print("[stop] tier stuck and not in --loop mode")
            return

    if args.explore:
        explore_phase(space, dry=args.dry_run, started=started, max_hours=args.max_hours)

    print("[LADDER COMPLETE] synthesizing research intuitions")
    if not args.dry_run:
        synthesize()
    print(f"[DONE] intuitions -> {ROOT / 'results/intuitions.md'}")


if __name__ == "__main__":
    main()
