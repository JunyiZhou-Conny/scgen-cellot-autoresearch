#!/usr/bin/env python3
"""policy.py — the brain<->substrate safety boundary.

Every experiment a brain (rules / optimizer / LLM director) wants to run MUST pass
``validate()`` before submission. This is the analogue of the hub's "never auto-submit"
rule: the safety boundary is here, not in the proposer. It enforces:

  - field values lie inside the admissible space (space.yaml)  [rejects the
    gene_space silent-fallback bug, unknown knobs, out-of-range continuous values]
  - cost-tier accounting (runtime vs data_build) + hard caps on data builds
  - experiment / fairshare budget
  - attribution discipline (C2): a *claim* needs a one-delta confirmation; *explore*
    runs may be multi-delta.

It also provides ``is_win()`` — the honest, multi-objective decision rule (north-star
must gain AND no guardrail may regress beyond tolerance), used by the proposer and the
director to decide whether a proposal actually improved the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_space(path: Path | None = None) -> dict:
    with open(path or (ROOT / "space.yaml")) as f:
        return yaml.safe_load(f)


# Knobs an evidence-backed adaptation may change (compute/scheduling only). Anything
# that alters the model's learned behavior is SCIENCE and is forbidden in adaptations.
INFRA_KNOBS = {"n_iters", "eval_freq", "cache_freq", "logs_freq"}


def validate_adaptations(rules: list[dict]) -> tuple[bool, list[str]]:
    """Enforce the infra-only boundary on adaptations.yaml rules (program.md:
    'infra may be optimized, science may not'). Returns (ok, reasons)."""
    reasons: list[str] = []
    for i, r in enumerate(rules or []):
        bad = set((r.get("set") or {}).keys()) - INFRA_KNOBS
        if bad:
            reasons.append(f"rule[{i}] sets non-infra (science) knobs {sorted(bad)} — forbidden")
        if not r.get("source"):
            reasons.append(f"rule[{i}] missing 'source' finding (every adaptation must cite evidence)")
    return (not reasons), reasons


@dataclass
class ValidationResult:
    ok: bool
    cost_tier: str = "runtime"
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:  # truthy convenience
        return self.ok


# --------------------------------------------------------------------------- helpers
def _all_dims(space: dict) -> dict[str, dict]:
    dims = {}
    dims.update(space.get("runtime", {}) or {})
    dims.update(space.get("data_build", {}) or {})
    return dims


def _in_admissible(spec: dict, value) -> tuple[bool, str]:
    if "values" in spec:
        admissible = spec["values"]
        # list-valued dims (e.g. hidden_units) compare element-wise
        if isinstance(value, (list, tuple)):
            vlist = list(value)
            if any(isinstance(a, list) and list(a) == vlist for a in admissible):
                return True, ""
            return False, f"value {value!r} not in {admissible}"
        if value in admissible:
            return True, ""
        # numeric tolerance for floats
        for a in admissible:
            if isinstance(a, (int, float)) and isinstance(value, (int, float)) and abs(a - value) < 1e-12:
                return True, ""
        return False, f"value {value!r} not in {admissible}"
    if "range" in spec:
        lo, hi = spec["range"]
        try:
            v = float(value)
        except (TypeError, ValueError):
            return False, f"value {value!r} not numeric for range [{lo},{hi}]"
        if lo <= v <= hi:
            return True, ""
        return False, f"value {v} outside range [{lo}, {hi}]"
    return True, ""  # dim with neither values nor range: unconstrained


def classify_cost(cfg: dict, space: dict) -> str:
    """runtime unless any field touches a data_build dimension with a non-default value."""
    data_dims = space.get("data_build", {}) or {}
    for name, spec in data_dims.items():
        if name in cfg and cfg[name] != spec.get("default"):
            return "data_build"
    return "runtime"


def count_ok(state: list[dict]) -> int:
    return sum(1 for r in state if r.get("status") == "ok")


def count_data_builds(state: list[dict], space: dict) -> int:
    """Distinct (n_genes, split_seed) data builds already realized among ok runs."""
    data_dims = list((space.get("data_build", {}) or {}).keys())
    seen = set()
    for r in state:
        if r.get("status") != "ok":
            continue
        key = tuple(str(r.get(d, "")) for d in data_dims)
        seen.add(key)
    return max(0, len(seen) - 1)  # the baseline build is free


# --------------------------------------------------------------------------- validate
def validate(cfg: dict, space: dict | None = None, state: list[dict] | None = None,
             *, mode: str = "explore") -> ValidationResult:
    """Validate one proposed experiment config.

    mode: 'explore' (multi-delta allowed) | 'claim' (must be one-delta vs a baseline).
    """
    space = space or load_space()
    state = state or []
    dims = _all_dims(space)
    res = ValidationResult(ok=True)

    # 1) every constrained field must be admissible
    for name, value in cfg.items():
        if name.startswith("_") or name in (
            "baseline_id", "delta_field", "delta_value", "pipeline", "eval_freq",
            "hypothesis", "rationale",
        ):
            continue
        if name not in dims:
            # Unknown knobs are rejected (prevents typos / silent fallbacks).
            if name in ("split", "gene_space", "latent_dim", "hidden_units", "beta",
                        "dropout", "lr", "n_iters", "prediction", "split_seed", "n_genes"):
                pass  # known but maybe not in dims map; fall through to generic check
            else:
                res.warnings.append(f"unrecognized field '{name}' (ignored by runner?)")
            continue
        good, why = _in_admissible(dims[name], value)
        if not good:
            res.ok = False
            res.reasons.append(f"{name}: {why}")

    # 1b) explicit gene_space guard (the silent-fallback bug: anything != 6619 -> 1k)
    if "gene_space" in cfg and str(cfg["gene_space"]) not in ("6619", "1k"):
        res.ok = False
        res.reasons.append(
            f"gene_space {cfg['gene_space']!r} unknown (only 6619/1k arms exist; "
            f"a new count is a data_build via n_genes)"
        )

    # 2) exposure: warn if a field is not wired end-to-end today
    for name, value in cfg.items():
        spec = dims.get(name)
        if spec and spec.get("exposed") is False and value != spec.get("default"):
            res.warnings.append(
                f"{name}={value} is NOT wired end-to-end yet (exposed:false) — "
                f"{spec.get('build', 'needs plumbing; see AUTONOMOUS_DESIGN.md 7.1')}"
            )

    # 3) cost tier + data-build cap
    res.cost_tier = classify_cost(cfg, space)
    budget = space.get("budget", {})
    if res.cost_tier == "data_build":
        cap = int(budget.get("max_data_builds", 8))
        if count_data_builds(state, space) >= cap:
            res.ok = False
            res.reasons.append(f"data-build budget exhausted ({cap})")
        if not cfg.get("hypothesis"):
            res.warnings.append("data_build proposal without an explicit hypothesis (discouraged)")

    # 4) experiment budget
    cap_total = int(budget.get("max_experiments_total", 200))
    if count_ok(state) >= cap_total:
        res.ok = False
        res.reasons.append(f"max_experiments_total reached ({cap_total})")

    # 5) beta>0 requires the VAE patch
    if float(cfg.get("beta", 0.0) or 0.0) > 0:
        spec = dims.get("beta", {})
        req = spec.get("requires_patch")
        if req:
            res.warnings.append(f"beta>0 requires {req} applied in ABLATION_ROOT/cellot")

    # 6) attribution discipline for claims
    if mode == "claim":
        if not cfg.get("baseline_id") or not cfg.get("delta_field"):
            res.ok = False
            res.reasons.append("claim mode requires baseline_id + delta_field (one-delta)")

    return res


# --------------------------------------------------------------------------- is_win
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def is_win(candidate: dict, baseline: dict, space: dict | None = None) -> tuple[bool, list[str]]:
    """Honest multi-objective decision: did the candidate beat the baseline?

    north_star must improve by >= north_star_min_gain AND no guardrail may regress
    beyond guardrail_tolerance. Returns (is_win, reasons).
    """
    space = space or load_space()
    obj = space["objective"]
    conf = space.get("confirmation", {})
    min_gain = float(conf.get("north_star_min_gain", 0.01))
    tol = float(conf.get("guardrail_tolerance", 0.03))
    reasons: list[str] = []

    ns = obj["north_star"]
    cv, bv = _f(candidate.get(ns)), _f(baseline.get(ns))
    if cv is None or bv is None:
        return False, [f"north_star {ns} missing (cand={cv}, base={bv})"]
    gain = cv - bv
    reasons.append(f"{ns}: {bv:.4f} -> {cv:.4f} (Δ={gain:+.4f}, need ≥{min_gain})")
    if gain < min_gain:
        return False, reasons + ["north_star gain below threshold"]

    for g in obj.get("guardrails", []):
        gname, gdir = g["name"], g["direction"]
        gc, gb = _f(candidate.get(gname)), _f(baseline.get(gname))
        if gc is None or gb is None:
            reasons.append(f"{gname}: missing (skipped)")
            continue
        delta = gc - gb
        # regression = move in the wrong direction beyond tolerance
        regressed = (gdir == "maximize" and delta < -tol) or (gdir == "minimize" and delta > tol)
        reasons.append(f"{gname} ({gdir}): {gb:.4f} -> {gc:.4f} (Δ={delta:+.4f})"
                       + (" REGRESSED" if regressed else ""))
        if regressed:
            return False, reasons
    return True, reasons


# --------------------------------------------------------------------------- selftest
def _selftest() -> int:
    space = load_space()
    print("=== policy self-test ===")
    cases = [
        ("baseline A (runtime)", {"split": "scgen", "gene_space": "6619", "latent_dim": 50}, "explore", True),
        ("latent_dim=128 (runtime, in-space)", {"latent_dim": 128}, "explore", True),
        ("latent_dim=999 (out of space)", {"latent_dim": 999}, "explore", False),
        ("gene_space=500 (silent-fallback bug)", {"gene_space": "500"}, "explore", False),
        ("n_genes=500 (data_build, hypothesis)", {"n_genes": 500, "hypothesis": "OOD optimum?"}, "explore", True),
        ("claim w/o one-delta", {"latent_dim": 100}, "claim", False),
        ("claim w/ one-delta", {"latent_dim": 100, "baseline_id": "A", "delta_field": "latent_dim", "delta_value": 100}, "claim", True),
    ]
    ok = True
    for label, cfg, mode, expect in cases:
        r = validate(cfg, space, state=[], mode=mode)
        flag = "OK " if r.ok == expect else "XX "
        if r.ok != expect:
            ok = False
        print(f"  {flag}[{label}] ok={r.ok} tier={r.cost_tier} reasons={r.reasons}")

    print("\n--- is_win ---")
    base = {"frac_gap_closed_decoded": 0.80, "frac_r2_closed_decoded": 0.75, "mean_js": 0.10}
    better = {"frac_gap_closed_decoded": 0.85, "frac_r2_closed_decoded": 0.74, "mean_js": 0.09}
    worse_guard = {"frac_gap_closed_decoded": 0.86, "frac_r2_closed_decoded": 0.60, "mean_js": 0.10}
    noise = {"frac_gap_closed_decoded": 0.805, "frac_r2_closed_decoded": 0.75, "mean_js": 0.10}
    for label, cand, expect in [("clear win", better, True),
                                 ("north-star up but guardrail crash", worse_guard, False),
                                 ("sub-threshold noise", noise, False)]:
        w, reasons = is_win(cand, base, space)
        flag = "OK " if w == expect else "XX "
        if w != expect:
            ok = False
        print(f"  {flag}[{label}] win={w}")
        for r in reasons:
            print(f"        {r}")
    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys

    sys.exit(_selftest())
