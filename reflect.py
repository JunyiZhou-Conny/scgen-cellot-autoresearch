#!/usr/bin/env python3
"""Reflect on a completed tier: compare to the right baseline, classify, decide.

Writes results/findings.json (machine-readable, consumed by autoresearch.py and
synthesize.py) and appends a human-readable block to results/insights.md.

Tier semantics:
  tier0_smoke    harness only (no science)
  tier1_*        REPLICATION: compare live run to the expected post-delta arm (B/D/C)
                 and report the measured effect of the single delta vs prior (Mac) effect
  tier2*         DISCOVERY:  one model knob changed from baseline A -> effect + direction
  tier4_*        SEED SWEEP: mean +/- std across OOD seeds -> stability / confidence
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import schema
from orchestrator import load_baselines, load_space

ROOT = Path(__file__).resolve().parent
FINDINGS = ROOT / "results/findings.json"
INSIGHTS = ROOT / "results/insights.md"
METRICS = [
    "r2_all", "r_50", "r2_50", "r2_100", "r_100",
    # Honest gap-closed metrics (north-star + guardrails) now flow into findings.json
    # so reflection/synthesis can reason on them, not just raw R^2. See honest_metrics.py.
    "frac_gap_closed_decoded", "frac_r2_closed_decoded", "mean_js", "frac_gap_closed_latent",
]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def primary_metric(split: str, space: dict) -> str:
    key = "scgen" if split == "scgen" else "bunne_ood"
    return space["metrics"][key]["primary"]


def tier_kind(tier: str) -> str:
    if tier == "tier0_smoke":
        return "harness"
    if tier.startswith("tier1"):
        return "replication"
    if tier.startswith("tier4"):
        return "seed_sweep"
    return "discovery"


def ok_rows_for(tier: str) -> list[dict]:
    return [r for r in schema.read_rows() if r.get("tier") == tier and r.get("status") == "ok"]


def reflect_tier(tier: str, space: dict, baselines: dict) -> dict:
    arms = baselines["reference_arms"]
    repl_eps = float(space.get("stopping", {}).get("replication_epsilon", 0.02))
    seed_std_max = float(space.get("stopping", {}).get("seed_std_max", 0.02))
    kind = tier_kind(tier)
    rows = ok_rows_for(tier)

    finding = {
        "tier": tier,
        "kind": kind,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_runs": len(rows),
        "runs": [],
        "anomalies": [],
        "follow_ups": [],
        "decision": "advance",
        "summary": "",
    }

    if not rows:
        finding["summary"] = "no successful runs yet"
        finding["decision"] = "wait"
        return finding

    if kind == "harness":
        finding["summary"] = f"harness ok: {len(rows)} smoke run(s) completed end-to-end on cluster"
        return finding

    if kind == "seed_sweep":
        primary = primary_metric(rows[0]["split"], space)
        vals = [_f(r.get(primary)) for r in rows if _f(r.get(primary)) is not None]
        if vals:
            mean = sum(vals) / len(vals)
            std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
            base_id = rows[0].get("baseline_id") or "C"
            base_val = arms.get(base_id, {}).get("metrics", {}).get(primary)
            finding["runs"] = [{"exp_id": r["exp_id"], "split_seed": r.get("split_seed"),
                                primary: _f(r.get(primary))} for r in rows]
            finding["seed_stability"] = {"primary": primary, "mean": round(mean, 4),
                                         "std": round(std, 4), "n": len(vals),
                                         "baseline": base_val}
            finding["summary"] = (f"OOD seed sweep: {primary} = {mean:.3f} +/- {std:.3f} "
                                  f"(n={len(vals)})")
            if std > seed_std_max:
                finding["anomalies"].append(f"high OOD seed variance (std={std:.3f} > {seed_std_max})")
                finding["follow_ups"].append({"why": "tighten OOD estimate", "action": "add split_seed 5-8"})
        return finding

    # replication or discovery: per-run comparison to a reference arm
    lines = []
    for r in rows:
        split = r["split"]
        primary = primary_metric(split, space)
        base_id = r.get("baseline_id")
        delta = f"{r.get('delta_field')}={r.get('delta_value')}"
        live = {m: _f(r.get(m)) for m in METRICS}

        run = {"exp_id": r["exp_id"], "arm": r.get("arm"), "baseline_id": base_id,
               "delta": delta, "primary": primary, "value": live.get(primary),
               "metrics": live}

        pre = arms.get(base_id, {}).get("metrics", {})  # pre-delta baseline (A/C)
        run["measured_effect"] = {m: (None if live.get(m) is None or m not in pre
                                      else round(live[m] - pre[m], 4)) for m in METRICS}

        if kind == "replication":
            post = arms.get(r.get("arm"), {}).get("metrics", {})  # expected post-delta arm (B/D/C)
            pv = post.get(primary)
            drift = None if (pv is None or live.get(primary) is None) else round(live[primary] - pv, 4)
            run["expected"] = pv
            run["drift"] = drift
            run["replicated"] = drift is not None and abs(drift) <= repl_eps
            if drift is not None and not run["replicated"]:
                finding["anomalies"].append(
                    f"{base_id}->{r.get('arm')} ({delta}): {primary} {live[primary]:.3f} "
                    f"vs expected {pv:.3f} (drift {drift:+.3f} > {repl_eps})")
                finding["follow_ups"].append(
                    {"why": f"replication drift on {base_id}->{r.get('arm')}",
                     "action": "re-run at full budget with an alternate seed to test variance"})
            lines.append(f"- {base_id}->{r.get('arm')} ({delta}): {primary}={live.get(primary)} "
                         f"expected={pv} drift={drift} replicated={run.get('replicated')}")
        else:  # discovery
            eff = run["measured_effect"].get(primary)
            run["effect"] = eff
            if eff is not None and abs(eff) < repl_eps:
                run["note"] = f"{r.get('delta_field')} barely moves {primary} at this split (|Δ|<{repl_eps})"
            lines.append(f"- A {delta}: {primary} Δ={eff} vs baseline A ({run.get('note','effect noted')})")

        finding["runs"].append(run)

    if kind == "replication":
        n_ok = sum(1 for r in finding["runs"] if r.get("replicated"))
        finding["summary"] = f"replication: {n_ok}/{len(finding['runs'])} runs matched prior arms within {repl_eps}"
    else:
        finding["summary"] = f"discovery: {len(finding['runs'])} single-knob effect(s) vs baseline A measured"
    finding["_lines"] = lines
    return finding


def write_findings(tier: str, finding: dict) -> None:
    data = {}
    if FINDINGS.exists():
        try:
            data = json.loads(FINDINGS.read_text())
        except json.JSONDecodeError:
            data = {}
    lines = finding.pop("_lines", None)
    data[tier] = finding
    FINDINGS.write_text(json.dumps(data, indent=2))

    block = [f"\n### {time.strftime('%Y-%m-%d %H:%M')} — {tier} ({finding['kind']})",
             f"_{finding['summary']}_", ""]
    block.extend(lines or [f"- {r}" for r in []])
    if finding["anomalies"]:
        block.append("\n**Anomalies:**")
        block.extend(f"- {a}" for a in finding["anomalies"])
    if finding["follow_ups"]:
        block.append("\n**Proposed follow-ups:**")
        block.extend(f"- {fu['why']}: {fu['action']}" for fu in finding["follow_ups"])
    block.append(f"\n**Decision:** {finding['decision']}\n")
    with open(INSIGHTS, "a") as f:
        f.write("\n".join(block) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    args = ap.parse_args()
    space = load_space()
    baselines = load_baselines()
    if args.tier not in space["tiers"]:
        print(f"Unknown tier: {args.tier}")
        return
    finding = reflect_tier(args.tier, space, baselines)
    write_findings(args.tier, finding)
    print(f"=== reflect tier={args.tier} ({finding['kind']}) ===")
    print(finding["summary"])
    for a in finding["anomalies"]:
        print(f"  anomaly: {a}")
    for fu in finding["follow_ups"]:
        print(f"  follow-up: {fu['why']} -> {fu['action']}")
    print(f"decision: {finding['decision']}")


if __name__ == "__main__":
    main()
