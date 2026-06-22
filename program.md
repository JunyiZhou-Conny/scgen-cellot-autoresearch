# Autoresearch program — autonomous cluster paired ablations

Read **`AGENT_PLAN.md`** for the operational workflow. This file is the policy.

## Mission

Not "run jobs" — **inform research intuition**. Decompose the scGen↔CellOT cross-species
gap into causal levers (split, gene space, model knobs), each conditioned on the split,
with confidence. Deliverable: **`results/intuitions.md`**.

## One loop

Everything runs on the **cluster** through `autoresearch.py`, which drives
`orchestrator.py` → SLURM array → `run_one_experiment.py`, then `reflect.py` →
`synthesize.py`.

- **`scgen-cellot-ablation`** (`ABLATION_ROOT`): data, CellOT, train/predict scripts
- **`scgen-cellot-autoresearch`** (this repo): tiers, orchestration, fairshare policy, results
- **`baselines.yaml`**: frozen prior (Mac) numbers — replication targets, not a pipeline

## Golden rules

1. **Exactly one delta** between baseline and experiment (except `tier0_smoke`).
2. **Never globalize across splits** — every intuition names its split.
3. **Be a good cluster citizen** — keep fairshare near/above ~0.5: use `serial_requeue`
   (half cost) + checkpoint/resume, `test` (free) for smoke, CPU not GPU, right-sized mem,
   capped concurrency. Don't idle the share either: the loop keeps working to the budget.
4. **Reflect before advancing** — `reflect.py` runs every tier; anomalies (replication
   drift) are flagged and surfaced, never silently dropped.
5. **Infra may be optimized, science may not** — tune `cluster.yaml`, never the deltas.

## Continuous work, with brakes

- **Continue:** the loop advances tiers automatically and (with `--explore`) runs
  reflection's proposed follow-ups, so the lab share is not left idle.
- **Stop:** ladder complete, `max_experiments_total`, `--max-hours`, or fairshare floor.
- **Pause + reflect:** the `REFLECT` phase after each tier is the built-in checkpoint —
  read `results/insights.md` / `results/findings.json` and decide whether to keep going,
  add `--explore`, or stop.

## Commands

```bash
export ABLATION_ROOT=/n/holylabs/.../scgen-cellot-ablation
export FASRC_ACCOUNT=mooney_lab

python autoresearch.py --status      # where are we?
python autoresearch.py --dry-run     # plan the whole ladder, submit nothing
sbatch slurm/run_driver.sbatch       # run the loop as a cheap cluster job
python autoresearch.py --once        # advance exactly one tier (single session)
```
