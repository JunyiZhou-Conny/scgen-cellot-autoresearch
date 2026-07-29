#!/usr/bin/env python3
"""director.py — L3 research director scaffold (the reasoning brain).

The director sits ABOVE the L1/L2 substrate. Each *episode boundary* it:
  1. OBSERVE  build a structured state snapshot (results + beliefs + budget + open Qs)
  2. ASSESS   detect triggers (episode boundary / anomaly / plateau / budget checkpoint)
  3. PROPOSE  ask a *reasoner* for the next agenda (a batch of experiments + decision rules)
  4. CHECKPOINT write research_agenda.json so the cheap substrate can execute it WITHOUT
              the brain online (the agenda-checkpoint pattern: survives laptop/network loss)
  5. ACT      hand the agenda to the substrate (explore.submit); wait; loop

Key design properties (see AUTONOMOUS_DESIGN.md):
- The reasoner is PLUGGABLE. The default ``RuleReasoner`` works fully OFFLINE (it calls
  proposer.py) so the system is autonomous today with zero LLM dependency. ``LLMReasoner``
  is the L3 upgrade: it formats the snapshot as a prompt and calls a user-supplied policy
  callable (e.g. an API client on a login node, or a local GPU model). It is intentionally
  NOT bound to a specific API here — wire your client via ``set_llm_policy()``.
- Episodic, not continuous: the LLM is consulted only at episode boundaries, so it can be
  intermittently reachable. If unreachable, the substrate keeps executing the last agenda.
- Everything the director decides is logged to insights.md with its rationale (auditable).

This module's pure parts (snapshot, triggers, agenda I/O, RuleReasoner) are self-tested
without a cluster. ``run()`` is the cluster execution loop.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Protocol

import policy
import proposer
import schema

ROOT = Path(__file__).resolve().parent
AGENDA = ROOT / "results/research_agenda.json"
FINDINGS = ROOT / "results/findings.json"
INSIGHTS = ROOT / "results/insights.md"
NORTH_STAR = "frac_gap_closed_decoded"
INSIGHTS_PROMPT_CHARS = 6000  # tail of the journal fed to the LLM brain


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- OBSERVE
def build_snapshot(state: list[dict] | None = None, space: dict | None = None) -> dict:
    """Structured view of 'where the research is' — the reasoner's whole input."""
    space = space or policy.load_space()
    state = state if state is not None else schema.read_rows()
    ok = [r for r in state if r.get("status") == "ok"]

    best = proposer.current_best(ok)
    runtime_dims = space.get("runtime", {}) or {}
    tried = proposer.tried_deltas(ok)

    # which dimensions still have untried values (the open frontier)
    frontier = {}
    for name, spec in runtime_dims.items():
        if "values" not in spec:
            continue
        untried = [v for v in spec["values"]
                   if v != spec.get("default") and (name, str(v)) not in tried]
        if untried:
            frontier[name] = untried

    findings = {}
    if FINDINGS.exists():
        try:
            findings = json.loads(FINDINGS.read_text())
        except json.JSONDecodeError:
            findings = {}
    open_qs = [
        {"tier": t, **fu}
        for t, f in findings.items() for fu in f.get("follow_ups", [])
    ]
    anomalies = [a for f in findings.values() for a in f.get("anomalies", [])]

    # The research journal (our Cursor reasoning + reflect.py notes) — the tail is fed
    # to the LLM brain so it CONTINUES our discussion instead of starting cold.
    insights_tail = ""
    if INSIGHTS.exists():
        txt = INSIGHTS.read_text()
        insights_tail = txt[-INSIGHTS_PROMPT_CHARS:] if len(txt) > INSIGHTS_PROMPT_CHARS else txt

    budget = space.get("budget", {})
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_ok": len(ok),
        "insights_journal": insights_tail,
        "budget": {
            "max_experiments_total": budget.get("max_experiments_total"),
            "remaining": (budget.get("max_experiments_total", 0) - len(ok)),
            "max_data_builds": budget.get("max_data_builds"),
            "data_builds_used": policy.count_data_builds(ok, space),
        },
        "best": None if best is None else {
            "exp_id": best.get("exp_id"),
            "delta": f"{best.get('delta_field','')}={best.get('delta_value','')}".strip("="),
            NORTH_STAR: _f(best.get(NORTH_STAR)),
            "frac_r2_closed_decoded": _f(best.get("frac_r2_closed_decoded")),
            "mean_js": _f(best.get("mean_js")),
        },
        "north_star_history": [
            {"exp_id": r.get("exp_id"),
             "delta": f"{r.get('delta_field','')}={r.get('delta_value','')}".strip("="),
             NORTH_STAR: _f(r.get(NORTH_STAR))}
            for r in ok if _f(r.get(NORTH_STAR)) is not None
        ],
        "open_frontier": frontier,
        "open_questions": open_qs,
        "anomalies": anomalies,
        "objective": space["objective"],
    }


# --------------------------------------------------------------------------- ASSESS
def detect_triggers(snapshot: dict, *, plateau_k: int = 5,
                    plateau_eps: float = 0.01) -> list[str]:
    """Decide which kinds of reasoning the episode warrants."""
    triggers = ["episode_boundary"]  # always reflect at a boundary
    if snapshot.get("anomalies"):
        triggers.append("anomaly")
    hist = [h[NORTH_STAR] for h in snapshot.get("north_star_history", []) if h.get(NORTH_STAR) is not None]
    if len(hist) >= plateau_k:
        recent = hist[-plateau_k:]
        if max(recent) - min(recent) < plateau_eps:
            triggers.append("plateau")
    b = snapshot.get("budget", {})
    if b.get("remaining") is not None and b["remaining"] <= 0:
        triggers.append("budget_exhausted")
    if not snapshot.get("open_frontier") and not snapshot.get("open_questions"):
        triggers.append("frontier_empty")
    return triggers


# --------------------------------------------------------------------------- reasoners
class Reasoner(Protocol):
    def propose(self, snapshot: dict, space: dict, k: int) -> list[dict]: ...


class RuleReasoner:
    """Offline default: defer to the deterministic L2 proposer. Zero LLM dependency,
    so the director is autonomous on the cluster today."""

    name = "rule"

    def propose(self, snapshot: dict, space: dict, k: int) -> list[dict]:
        return proposer.propose(schema.read_rows(), space, k=k)


# A user-supplied policy callable: prompt(str) -> str (LLM completion). Set via
# set_llm_policy() so this module never hard-depends on any specific API/SDK.
_LLM_POLICY: Callable[[str], str] | None = None


def set_llm_policy(fn: Callable[[str], str]) -> None:
    global _LLM_POLICY
    _LLM_POLICY = fn


class LLMReasoner:
    """L3 upgrade: format the snapshot as a prompt, ask the LLM for a JSON agenda,
    validate every item through policy.validate(). Falls back to RuleReasoner if no
    LLM policy is wired (so the loop never stalls waiting for the brain)."""

    name = "llm"

    def __init__(self, fallback: Reasoner | None = None):
        self.fallback = fallback or RuleReasoner()

    def _prompt(self, snapshot: dict, space: dict, k: int) -> str:
        return (
            "You are an autonomous research director for a cross-species single-cell "
            "optimal-transport project. Maximize the north-star "
            f"'{NORTH_STAR}' (decoded MMD gap closed) WITHOUT regressing the guardrails "
            "(frac_r2_closed_decoded up, mean_js down). Condition every claim on the split.\n\n"
            "IMPORTANT: the STATE includes 'insights_journal' — the research team's "
            "accumulated findings and reasoning (from prior Cursor sessions). Build ON it: "
            "do not repeat settled findings, respect documented caveats (e.g. metric "
            "confounds), and pursue the open threads it raises.\n\n"
            f"STATE:\n{json.dumps(snapshot, indent=2)}\n\n"
            f"SEARCH SPACE (admissible values + per-dim hypotheses):\n"
            f"{json.dumps({'runtime': space.get('runtime'), 'data_build': space.get('data_build')}, indent=2)}\n\n"
            f"Propose up to {k} next experiments as a JSON list. Each item: "
            '{"delta_field":..., "delta_value":..., "split":..., "gene_space":..., '
            '"hypothesis":...}. Prefer one-delta moves around the current best; only '
            "propose a data_build (n_genes/split_seed) with an explicit hypothesis. "
            "Return ONLY the JSON list."
        )

    def propose(self, snapshot: dict, space: dict, k: int) -> list[dict]:
        if _LLM_POLICY is None:
            print("[director] no LLM policy wired (set_llm_policy) — using RuleReasoner")
            return self.fallback.propose(snapshot, space, k)
        try:
            raw = _LLM_POLICY(self._prompt(snapshot, space, k))
            items = json.loads(raw[raw.index("["): raw.rindex("]") + 1])
        except Exception as exc:  # noqa: BLE001
            print(f"[director] LLM reasoning failed ({exc}); falling back to rules")
            return self.fallback.propose(snapshot, space, k)

        out = []
        state = schema.read_rows()
        for it in items:
            cfg = {**proposer.BASELINE_A, **it, "_tier": "auto_explore", "baseline_id": "A"}
            if it.get("delta_field"):
                cfg["delta_value"] = it.get("delta_value")
            r = policy.validate(cfg, space, state, mode="explore")
            if r.ok:
                out.append(cfg)
            else:
                print(f"[director] rejected LLM proposal {it}: {r.reasons}")
        return out[:k] or self.fallback.propose(snapshot, space, k)


# --------------------------------------------------------------------------- agenda I/O
def write_agenda(cfgs: list[dict], snapshot: dict, reasoner: str) -> None:
    AGENDA.parent.mkdir(parents=True, exist_ok=True)
    AGENDA.write_text(json.dumps({
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reasoner": reasoner,
        "snapshot_digest": {
            "n_ok": snapshot["n_ok"],
            "best": snapshot.get("best"),
            "triggers": snapshot.get("_triggers", []),
        },
        "agenda": cfgs,
    }, indent=2))


def load_agenda() -> list[dict]:
    if not AGENDA.exists():
        return []
    try:
        return json.loads(AGENDA.read_text()).get("agenda", [])
    except json.JSONDecodeError:
        return []


def log_decision(snapshot: dict, triggers: list[str], cfgs: list[dict], reasoner: str) -> None:
    INSIGHTS.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"\n### {time.strftime('%Y-%m-%d %H:%M')} — director episode ({reasoner})",
             f"_triggers: {', '.join(triggers)}; n_ok={snapshot['n_ok']}; "
             f"best {NORTH_STAR}={(snapshot.get('best') or {}).get(NORTH_STAR)}_", ""]
    if cfgs:
        lines.append("**Agenda (next experiments):**")
        for c in cfgs:
            tag = (c.get("delta_field") and f"{c['delta_field']}={c['delta_value']}") or c.get("_tier")
            lines.append(f"- {tag}: {c.get('hypothesis','')[:100]}")
    else:
        lines.append("_No new agenda (converged or budget exhausted)._")
    lines.append("")
    with open(INSIGHTS, "a") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- episode
def plan_episode(reasoner: Reasoner, *, k: int = 5, space: dict | None = None,
                 persist: bool = True) -> dict:
    """One reasoning episode (no execution): observe -> assess -> propose -> checkpoint.

    persist=False (dry previews) skips writing the agenda/insights so the research
    journal isn't polluted by previews."""
    space = space or policy.load_space()
    snapshot = build_snapshot(space=space)
    triggers = detect_triggers(snapshot)
    snapshot["_triggers"] = triggers
    if "budget_exhausted" in triggers:
        cfgs = []
    else:
        cfgs = reasoner.propose(snapshot, space, k)
    if persist:
        write_agenda(cfgs, snapshot, reasoner.name)
        log_decision(snapshot, triggers, cfgs, reasoner.name)
    return {"snapshot": snapshot, "triggers": triggers, "agenda": cfgs}


def _wire_llm(reasoner_name: str) -> "Reasoner":
    """Pick the reasoner. For 'llm', auto-wire llm_client if a provider is configured;
    otherwise the LLMReasoner transparently falls back to RuleReasoner."""
    if reasoner_name != "llm":
        return RuleReasoner()
    try:
        import llm_client

        pol = llm_client.make_policy()
        if pol is not None:
            set_llm_policy(pol)
            print(f"[director] LLM brain wired (provider={os.environ.get('LLM_PROVIDER')})")
        else:
            print("[director] no LLM provider configured -> RuleReasoner fallback")
    except Exception as exc:  # noqa: BLE001
        print(f"[director] llm_client unavailable ({exc}) -> RuleReasoner fallback")
    return LLMReasoner()


def _budget_exhausted(space: dict) -> bool:
    cap = int(space.get("budget", {}).get("max_experiments_total", 9999))
    return policy.count_ok(schema.read_rows()) >= cap


def run(*, reasoner_name: str = "rule", k: int = 5, dry: bool = True,
        max_episodes: int = 50) -> None:
    """Persistent autonomous loop: plan an episode, execute the agenda, wait, repeat.

    Mac-independent when launched as a SLURM/login-node job. Budget-aware (stops at
    space.yaml max_experiments_total) and self-terminating when the frontier is empty.
    """
    import explore as explore_mod

    space = policy.load_space()
    reasoner: Reasoner = _wire_llm(reasoner_name)
    print(f"[director] starting (reasoner={reasoner.name}, dry={dry}, max_episodes={max_episodes})",
          flush=True)
    for ep in range(max_episodes):
        if _budget_exhausted(space):
            print(f"[director] budget exhausted (max_experiments_total) — stopping", flush=True)
            return
        print(f"[director] --- episode {ep + 1}/{max_episodes} @ {time.strftime('%Y-%m-%dT%H:%M:%S')} ---",
              flush=True)
        plan = plan_episode(reasoner, k=k, space=space, persist=not dry)
        cfgs = plan["agenda"]
        print(f"[director] triggers={plan['triggers']} agenda={len(cfgs)}", flush=True)
        if not cfgs:
            print("[director] no agenda — research converged or budget exhausted", flush=True)
            return
        manifest, _ = explore_mod.write_manifest(cfgs, log=not dry)
        explore_mod.submit(manifest, dry=dry)
        if dry:
            print("[director][dry-run] previewed one episode; not looping", flush=True)
            return
        # execute: wait until our jobs drain before the next reasoning episode
        from autoresearch import wait_for_idle
        wait_for_idle(int(space.get("budget", {}).get("poll_interval_sec", 120) or 120))
    print(f"[director] reached max_episodes={max_episodes} — stopping", flush=True)


# --------------------------------------------------------------------------- selftest
def _selftest() -> int:
    print("=== director self-test (offline) ===")
    space = policy.load_space()

    # synthetic history: baseline + two deltas, plateauing near 0.80
    state = [
        {"status": "ok", "exp_id": "base", "split": "scgen", "gene_space": "6619",
         "delta_field": "", NORTH_STAR: "0.800", "frac_r2_closed_decoded": "0.75", "mean_js": "0.10"},
        {"status": "ok", "exp_id": "d1", "delta_field": "latent_dim", "delta_value": "100",
         NORTH_STAR: "0.803", "frac_r2_closed_decoded": "0.75", "mean_js": "0.10"},
        {"status": "ok", "exp_id": "d2", "delta_field": "hidden_units", "delta_value": "[800, 800]",
         NORTH_STAR: "0.802", "frac_r2_closed_decoded": "0.74", "mean_js": "0.10"},
    ]
    snap = build_snapshot(state=state, space=space)
    print(f"snapshot: n_ok={snap['n_ok']} best_delta={snap['best']['delta']} "
          f"best_ns={snap['best'][NORTH_STAR]}")
    print(f"open_frontier dims: {list(snap['open_frontier'].keys())}")
    trig = detect_triggers(snap, plateau_k=3, plateau_eps=0.01)
    print(f"triggers: {trig}")
    assert "episode_boundary" in trig
    assert "plateau" in trig, "should detect plateau on flat 0.80x history"

    # RuleReasoner produces a validated agenda
    cfgs = RuleReasoner().propose(snap, space, k=4)
    assert cfgs, "rule reasoner should propose"
    assert all(policy.validate(c, space, state).ok for c in cfgs), "agenda must validate"
    print(f"rule agenda: {[(c.get('delta_field'), c.get('delta_value')) for c in cfgs]}")

    # LLMReasoner with no policy wired -> falls back to rules (never stalls)
    llm_cfgs = LLMReasoner().propose(snap, space, k=3)
    assert llm_cfgs, "LLM reasoner must fall back to rules when unwired"

    # LLMReasoner with a fake policy that returns JSON -> parsed + validated
    def fake_llm(prompt: str) -> str:
        return '[{"delta_field":"latent_dim","delta_value":128,"split":"scgen","gene_space":"6619","hypothesis":"probe larger bottleneck"}]'
    set_llm_policy(fake_llm)
    parsed = LLMReasoner().propose(snap, space, k=3)
    assert any(c.get("delta_value") == 128 for c in parsed), "should parse LLM JSON agenda"
    print(f"LLM(parsed) agenda: {[(c.get('delta_field'), c.get('delta_value')) for c in parsed]}")
    set_llm_policy(None)  # reset

    print("\nSELFTEST: PASS")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reasoner", choices=["rule", "llm"], default="rule")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-episodes", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="one reasoning episode, no execution")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(_selftest())
    if args.plan_only:
        reasoner = _wire_llm(args.reasoner)
        plan = plan_episode(reasoner, k=args.k)
        print(json.dumps({"triggers": plan["triggers"],
                          "agenda": [{k: v for k, v in c.items() if not k.startswith("_")}
                                     for c in plan["agenda"]]}, indent=2))
        return
    run(reasoner_name=args.reasoner, k=args.k, dry=args.dry_run, max_episodes=args.max_episodes)


if __name__ == "__main__":
    main()
