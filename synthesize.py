#!/usr/bin/env python3
"""Synthesize findings.json (+ prior baselines) into results/intuitions.md.

This is the final destination of the loop: it turns rows of metrics into ranked,
split-conditioned research intuitions with effect sizes, confidence, and open
questions. Uses LIVE cluster findings where present and falls back to the prior
(Mac) baselines for levers not yet re-run, clearly labelling provenance.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import schema
from orchestrator import load_baselines, load_space

ROOT = Path(__file__).resolve().parent
FINDINGS = ROOT / "results/findings.json"
INTUITIONS = ROOT / "results/intuitions.md"


def load_findings() -> dict:
    if FINDINGS.exists():
        try:
            return json.loads(FINDINGS.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def _delta(arms: dict, a: str, b: str, metric: str):
    """metric(b) - metric(a) from reference arms (prior, Mac-measured)."""
    ma = arms.get(a, {}).get("metrics", {}).get(metric)
    mb = arms.get(b, {}).get("metrics", {}).get(metric)
    if ma is None or mb is None:
        return None
    return round(mb - ma, 3)


def lever_rows(findings: dict, arms: dict) -> list[dict]:
    """Build the ranked lever table. Prefer live findings; fall back to prior arms."""
    levers = []

    # 1) Split (rat in training): A->C and B->D on r2_all. Largest known lever.
    live_split = findings.get("tier1_paired_split", {})
    split_eff = None
    prov = "prior(Mac)"
    if live_split.get("runs"):
        effs = [r["measured_effect"].get("r2_all") for r in live_split["runs"]
                if r.get("measured_effect", {}).get("r2_all") is not None]
        if effs:
            split_eff = round(sum(effs) / len(effs), 3)
            prov = "live(cluster)"
    if split_eff is None:
        ac = _delta(arms, "A", "C", "r2_all")
        bd = _delta(arms, "B", "D", "r2_all")
        vals = [v for v in (ac, bd) if v is not None]
        split_eff = round(sum(vals) / len(vals), 3) if vals else None
    levers.append({
        "lever": "Train split (rat in training -> OOD)",
        "metric": "r2_all", "effect": split_eff, "provenance": prov,
        "conditioning": "drop is steepest at 6619 genes; ~0.18 at 1k HVG",
        "intuition": "Whether the held-out species appears (unperturbed) in training is the dominant driver. "
                     "Keeping rat baseline in training recovers most of the gap.",
    })

    # 2) Gene space — SIGN FLIPS by split (the key non-obvious intuition).
    live_gene = findings.get("tier1_paired_gene", {})

    def live_effect_by_arm(finding: dict, arm: str, metric: str):
        for r in finding.get("runs", []):
            if r.get("arm") == arm:
                return r.get("measured_effect", {}).get(metric)
        return None

    # Prefer the live measured effect (post-delta arm minus its pre-delta baseline).
    ab = live_effect_by_arm(live_gene, "B", "r2_all")  # scGen split: A -> B (6619 -> 1k)
    cd = live_effect_by_arm(live_gene, "D", "r2_all")  # OOD split:   C -> D (6619 -> 1k)
    prov_g = "live(cluster)"
    if ab is None:
        ab, prov_g = _delta(arms, "A", "B", "r2_all"), "prior(Mac)"
    if cd is None:
        cd = _delta(arms, "C", "D", "r2_all")
    levers.append({
        "lever": "Gene space (6619 orthologs -> 1k HVG)",
        "metric": "r2_all", "effect": f"scGen:{ab}  OOD:{cd}", "provenance": prov_g,
        "conditioning": "SIGN-DEPENDENT ON SPLIT",
        "intuition": "HVG vs full orthologs is NOT globally rankable: under the scGen split full orthologs win on "
                     "r2_all but HVG wins on marker metrics (r_50, r2_50/100); under OOD, HVG helps on every metric. "
                     "Never recommend a gene space without naming the split.",
    })

    # 3) Architecture / recipe knobs from tier2 (discovery vs A).
    for tier, label in [("tier2a_paired_latent", "latent_dim 50->100"),
                        ("tier2b_paired_width", "hidden 512->800"),
                        ("tier2c_paired_vae", "AE -> VAE (beta>0)"),
                        ("tier2d_paired_prediction", "transport_scgen -> Fig5")]:
        f = findings.get(tier, {})
        if f.get("runs"):
            eff = f["runs"][0].get("effect")
            note = f["runs"][0].get("note", "")
            levers.append({
                "lever": f"Model knob: {label}", "metric": f["runs"][0].get("primary", "r2_all"),
                "effect": eff, "provenance": "live(cluster)",
                "conditioning": "scGen split (baseline A)",
                "intuition": note or "single-knob effect from baseline A (see insights.md)",
            })
        else:
            levers.append({
                "lever": f"Model knob: {label}", "metric": "r2_all", "effect": "pending",
                "provenance": "not run", "conditioning": "scGen split (baseline A)",
                "intuition": "run tier to measure whether this knob matters once split & genes are fixed",
            })

    def sort_key(l):
        e = l["effect"]
        if isinstance(e, (int, float)):
            return -abs(e)
        return 1.0  # strings / pending sink to the bottom
    levers.sort(key=sort_key)
    return levers


def confidence_block(findings: dict) -> list[str]:
    out = ["## Confidence & caveats", ""]
    seed = findings.get("tier4_paired_seed", {}).get("seed_stability")
    if seed:
        out.append(f"- OOD seed stability: {seed['primary']} = {seed['mean']} +/- {seed['std']} "
                   f"(n={seed['n']}). Treat OOD numbers as +/- ~{seed['std']} when comparing arms.")
    else:
        out.append("- OOD seed stability: not yet measured (run tier4_paired_seed). "
                   "Until then, treat single OOD runs as point estimates only.")
    out.append("- All training is CPU + finite iterations; expect ~0.01-0.02 numerical drift vs the prior Mac run.")
    out.append("- Every claim is conditioned on the split; do not globalize across splits.")
    out.append("")
    return out


def open_questions(findings: dict) -> list[str]:
    out = ["## Open questions / next experiments", ""]
    any_fu = False
    for tier, f in findings.items():
        for fu in f.get("follow_ups", []):
            out.append(f"- ({tier}) {fu['why']} -> {fu['action']}")
            any_fu = True
    if not any_fu:
        out.append("- No open follow-ups flagged by reflection. Candidate extensions: marker-metric mechanism "
                   "(why r2_all > r2_50 > r2_100), and split x gene interaction at intermediate gene counts.")
    out.append("")
    return out


def main() -> None:
    space = load_space()
    baselines = load_baselines()
    arms = baselines["reference_arms"]
    findings = load_findings()

    n_ok = sum(1 for r in schema.read_rows() if r.get("status") == "ok")
    done = [t for t in space["tier_order"]
            if findings.get(t, {}).get("kind") and findings[t].get("n_runs", 0) > 0]

    md = [f"# Research intuitions — scGen vs CellOT species perturbation",
          "",
          f"_Generated {time.strftime('%Y-%m-%d %H:%M')} from {n_ok} successful runs; "
          f"reflected tiers: {', '.join(done) if done else 'none yet (prior baselines only)'}._",
          "",
          "## What matters most (ranked levers)",
          "",
          "| Rank | Lever | Metric | Effect | Source | Conditioning |",
          "|------|-------|--------|--------|--------|--------------|"]
    for i, l in enumerate(lever_rows(findings, arms), 1):
        md.append(f"| {i} | {l['lever']} | {l['metric']} | {l['effect']} | {l['provenance']} | {l['conditioning']} |")
    md.append("")
    md.append("## Intuitions (conditioned, with rationale)")
    md.append("")
    for i, l in enumerate(lever_rows(findings, arms), 1):
        md.append(f"{i}. **{l['lever']}** ({l['provenance']}). {l['intuition']}")
    md.append("")
    md.extend(confidence_block(findings))
    md.extend(open_questions(findings))
    md.append("---")
    md.append("_Source of truth: results/findings.json (machine) + results/insights.md (journal)._")

    INTUITIONS.write_text("\n".join(md) + "\n")
    print(f"Wrote {INTUITIONS} ({n_ok} runs, {len(done)} reflected tiers)")


if __name__ == "__main__":
    main()
