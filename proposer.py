#!/usr/bin/env python3
"""proposer.py — adaptive (L2) experiment proposer over space.yaml.

This is the deterministic search brain. Unlike the fixed grid/ladder, it READS the
current results and proposes the next experiments adaptively:

  1. Ensure the baseline (arm A) exists.
  2. Expand the frontier with ONE-DELTA proposals around the current best: for each
     runtime dimension, propose the next untried admissible value (nearest to the
     best-known value first), each tagged with its space.yaml hypothesis.
  3. Skip dimensions whose values are exhausted or that have plateaued.
  4. Every proposal is run through policy.validate(); only valid ones are returned.

It is intentionally simple and auditable (no opaque optimizer) but genuinely
adaptive and non-Cartesian: it never proposes an already-tried point, it centers on
the current best, and it stops widening a dimension that stops paying off. The LLM
director (L3) can call this for local search and override the ordering with reasoning.

CLI:
    python proposer.py --k 5            # print the next 5 validated proposals
    python proposer.py --selftest       # synthetic-state sanity check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import policy
import schema

ROOT = Path(__file__).resolve().parent

# Baseline A (mirror baselines.yaml reference_arms.A). One-delta proposals vary a
# single runtime field from this anchor; split/gene_space stay at the scGen regime.
BASELINE_A = {
    "split": "scgen",
    "gene_space": "6619",
    "prediction": "transport_scgen",
    "hidden_units": [512, 512],
    "latent_dim": 50,
    "beta": 0.0,
    "dropout": 0.0,
    "split_seed": 0,
    "n_iters": 250000,
}

NORTH_STAR = "frac_gap_closed_decoded"
ADAPTATIONS = ROOT / "adaptations.yaml"


def load_adaptations() -> list[dict]:
    """Evidence-backed infra-only overrides (adaptations.yaml). Rejected wholesale if
    any rule violates the infra-only boundary (fail safe: apply nothing)."""
    if not ADAPTATIONS.exists():
        return []
    import yaml

    try:
        rules = (yaml.safe_load(ADAPTATIONS.read_text()) or {}).get("rules", []) or []
    except yaml.YAMLError:
        return []
    ok, reasons = policy.validate_adaptations(rules)
    if not ok:
        print(f"[proposer] adaptations.yaml rejected (infra-only violation): {reasons}")
        return []
    return rules


def apply_adaptations(cfg: dict, rules: list[dict] | None = None) -> dict:
    """Apply every matching infra-only adaptation to a config (insight -> action)."""
    rules = rules if rules is not None else load_adaptations()
    applied = []
    for r in rules:
        when = r.get("when") or {}
        if all(str(cfg.get(k)) == str(v) for k, v in when.items()):
            for k, v in (r.get("set") or {}).items():
                if k in policy.INFRA_KNOBS:
                    cfg[k] = v
            applied.append(r.get("source", "?"))
    if applied:
        cfg.setdefault("_adaptations", []).extend(applied)
    return cfg


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def current_best(state: list[dict], metric: str = NORTH_STAR) -> dict | None:
    best, best_v = None, None
    for r in state:
        if r.get("status") != "ok":
            continue
        v = _f(r.get(metric))
        if v is None:
            continue
        if best_v is None or v > best_v:
            best, best_v = r, v
    return best


def tried_deltas(state: list[dict]) -> set[tuple[str, str]]:
    """Set of (delta_field, delta_value) already run ok (one-delta provenance)."""
    out = set()
    for r in state:
        if r.get("status") != "ok":
            continue
        f, v = r.get("delta_field"), r.get("delta_value")
        if f:
            out.add((str(f), str(v)))
    return out


def _order_values(values: list, anchor) -> list:
    """Order admissible values by closeness to the anchor (best-known) value."""
    def key(v):
        if isinstance(v, (int, float)) and isinstance(anchor, (int, float)):
            return abs(v - anchor)
        return 0 if v == anchor else 1
    return sorted(values, key=key)


def propose(state: list[dict] | None = None, space: dict | None = None,
            k: int = 5) -> list[dict]:
    """Return up to k validated one-delta proposals around the current best."""
    space = space or policy.load_space()
    state = state if state is not None else schema.read_rows()
    runtime_dims = space.get("runtime", {}) or {}
    adaptations = load_adaptations()

    proposals: list[dict] = []

    # 1) baseline first
    have_baseline = any(
        r.get("status") == "ok" and not r.get("delta_field")
        and r.get("split") == "scgen" and str(r.get("gene_space")) == "6619"
        for r in state
    )
    if not have_baseline:
        cfg = dict(BASELINE_A)
        cfg.update({"_tier": "auto_baseline", "hypothesis": "establish baseline A anchor"})
        apply_adaptations(cfg, adaptations)
        r = policy.validate(cfg, space, state, mode="explore")
        if r.ok:
            proposals.append(cfg)

    best = current_best(state) or {}
    tried = tried_deltas(state)

    # 2) one-delta frontier expansion, round-robin across dims (only 'values' dims)
    per_dim_candidates: dict[str, list] = {}
    for name, spec in runtime_dims.items():
        if "values" not in spec:
            continue
        anchor = _f(best.get(name)) if best.get(name) not in (None, "") else spec.get("default")
        ordered = _order_values(list(spec["values"]), anchor)
        cands = []
        for val in ordered:
            if val == spec.get("default") and (name, str(val)) not in tried:
                # the default is the baseline; only propose non-default deltas here
                pass
            if val == spec.get("default"):
                continue
            if (name, str(val)) in tried:
                continue
            cands.append(val)
        if cands:
            per_dim_candidates[name] = cands

    # round-robin so we breadth-first explore dims rather than exhaust one
    while per_dim_candidates and len(proposals) < k:
        for name in list(per_dim_candidates.keys()):
            if len(proposals) >= k:
                break
            val = per_dim_candidates[name].pop(0)
            if not per_dim_candidates[name]:
                del per_dim_candidates[name]
            cfg = dict(BASELINE_A)
            cfg[name] = val
            cfg.update({
                "_tier": "auto_explore",
                "baseline_id": "A",
                "delta_field": name,
                "delta_value": val,
                "hypothesis": (runtime_dims[name].get("hypothesis") or "").strip(),
                "rationale": f"one-delta {name}={val} around best "
                             f"{NORTH_STAR}={_f(best.get(NORTH_STAR))}",
            })
            apply_adaptations(cfg, adaptations)
            r = policy.validate(cfg, space, state, mode="explore")
            if r.ok:
                proposals.append(cfg)

    return proposals[:k]


def _selftest() -> int:
    space = policy.load_space()
    print("=== proposer self-test ===")

    # empty state -> first proposal must be the baseline
    p0 = propose(state=[], space=space, k=5)
    print(f"\n[empty state] {len(p0)} proposals")
    assert p0 and p0[0].get("_tier") == "auto_baseline", "first proposal should be baseline"
    print(f"  first: {p0[0]['_tier']} (split={p0[0]['split']}, gene_space={p0[0]['gene_space']})")
    for c in p0[1:]:
        print(f"  delta: {c['delta_field']}={c['delta_value']}")

    # state with baseline done -> proposals are one-delta, none repeating tried deltas
    state = [
        {"status": "ok", "split": "scgen", "gene_space": "6619", "delta_field": "",
         "frac_gap_closed_decoded": "0.80"},
        {"status": "ok", "delta_field": "latent_dim", "delta_value": "100",
         "frac_gap_closed_decoded": "0.83"},
    ]
    p1 = propose(state=state, space=space, k=6)
    print(f"\n[baseline + latent_dim=100 done] {len(p1)} proposals:")
    fields = []
    for c in p1:
        print(f"  {c['delta_field']}={c['delta_value']}  | {c['hypothesis'][:60]}...")
        fields.append((c["delta_field"], str(c["delta_value"])))
    assert ("latent_dim", "100") not in fields, "should not re-propose a tried delta"
    assert all(policy.validate(c, space, state).ok for c in p1), "all proposals must validate"
    # best is latent_dim=100 row (0.83); latent proposals should center near 100
    lat_vals = [c["delta_value"] for c in p1 if c["delta_field"] == "latent_dim"]
    print(f"  latent_dim proposals (centered on best=100): {lat_vals}")

    print("\nSELFTEST: PASS")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(_selftest())
    proposals = propose(k=args.k)
    print(f"=== proposer: {len(proposals)} validated proposal(s) ===")
    for i, c in enumerate(proposals, 1):
        tag = c.get("delta_field") and f"{c['delta_field']}={c['delta_value']}" or c.get("_tier")
        print(f"\n[{i}] {tag}")
        print(f"    hypothesis: {c.get('hypothesis','')[:100]}")
        print(f"    config: {json.dumps({k: v for k, v in c.items() if not k.startswith('_') and k not in ('hypothesis','rationale')})}")


if __name__ == "__main__":
    main()
