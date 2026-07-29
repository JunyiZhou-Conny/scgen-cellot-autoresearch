# scgen-cellot-autoresearch

Autonomous, fairshare-aware hyperparameter/ablation search for the scGen vs CellOT
species-perturbation task, inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

It runs a self-pacing loop on the FASRC Cannon cluster — **submit → watch → reflect →
decide → continue → synthesize** — whose destination is a research-intuition report:
`results/intuitions.md`.

The system separates a **brain** (what to try next) from a **substrate** (how to run it on
a shared cluster), so the substrate keeps executing a checkpointed agenda while the brain is
offline or unreachable. See **`AUTONOMOUS_DESIGN.md`**.

## Status

The loop has run. As of 2026-07-29 it has executed **338 experiments** — 318 completed and
20 failed with handled errors — across 12 tiers, 2 data splits, and 7 gene-space settings,
for **79.3 hours** of cumulative cluster compute.

Results are deliberately **not published here.** Per-run artifacts (`results/runs/`, 196 GB)
are far too large for git, and the experiment ledger and findings journal belong to an
unpublished study. This repository is the *system* — scheduler, search, and director — not
the science it produced.

## Prerequisites

```bash
export ABLATION_ROOT="/path/to/scgen-cellot-ablation"   # data + CellOT venv + scripts
export FASRC_ACCOUNT="your_lab"                          # SLURM account (fairshare)
```

The ablation repo must contain `data/processed/arms/`, `data/manifests/`,
`cellot/.venv`, and `scripts/`. See **`AGENT_PLAN.md`** for the full workflow.

## Run it

```bash
python prepare.py                       # env + schema + cluster-policy check
python autoresearch.py --dry-run        # preview the whole ladder (submits nothing)
sbatch slurm/run_driver.sbatch          # run the loop as a cheap cluster job
# or, in a tmux session:
python autoresearch.py --loop
```

Monitor:

```bash
python autoresearch.py --status         # ladder progress, fairshare, queue depth
tail -f results/insights.md             # reflection journal
cat results/intuitions.md               # the deliverable
```

## Design: paired single-factor ablations

Each experiment after smoke changes **exactly one** field from a frozen baseline
(`baseline_id` + `delta_field` + `delta_value`). See `priorities.md`, `baselines.yaml`,
`program.md`, and `search_space.yaml`.

## The brain: adaptive search and the LLM director

Three layers, each usable without the one above it:

- **L1 substrate** — `autoresearch.py` walks a fixed tier ladder.
- **L2 proposer** — `proposer.py` reads current results and expands the frontier with
  one-delta proposals around the running best, skipping exhausted or plateaued dimensions.
  Every proposal passes `policy.validate()` against the bounds in `space.yaml`. Deterministic
  and auditable — no opaque optimizer.
- **L3 director** — `director.py` observes a state snapshot, detects triggers (episode
  boundary, anomaly, plateau, budget checkpoint), and asks a *pluggable* reasoner for the next
  agenda. The default `RuleReasoner` runs fully offline via `proposer.py`, so the system is
  autonomous with **zero LLM dependency**. `LLMReasoner` is the upgrade.

The director is consulted only at episode boundaries and writes `results/research_agenda.json`
before acting, so a lost laptop or a dead network cannot stall the cluster — the substrate
executes the last checkpointed agenda.

`llm_client.py` wires Anthropic or OpenAI from environment variables only. It logs token counts
and estimated cost per call and enforces a cumulative ceiling (`LLM_COST_CEILING_USD`, default
$25); on breach it raises, and the director falls back to the free `RuleReasoner`. An
unconfigured or unreachable provider degrades the same way rather than failing the run.

## Cluster discipline (FASRC fairshare)

All SLURM resources come from **`cluster.yaml`** (one policy for the whole system):

- smoke → `test` (zero fairshare cost); full 250k → `serial_requeue` (half cost) with
  checkpoint/resume so preemption is ~free
- **CPU, not GPU** (GPU costs 200–500× fairshare for these tiny MLPs)
- right-sized cpu/mem, capped concurrency (job array `%K`), and an `sshare` floor that
  makes the loop back off if the lab over-uses its share

Override per session with `FASRC_*` env vars (no file edits).

## Layout

| File | Role |
|------|------|
| `autoresearch.py` | **autonomous loop**: submit → watch → triage → reflect → decide → stop |
| `director.py` | **L3 brain**: snapshot → triggers → agenda, with a pluggable reasoner |
| `proposer.py` | **L2 brain**: adaptive one-delta frontier search over `space.yaml` |
| `policy.py` | validation gate — bounds, admissibility, infra-vs-science boundary |
| `llm_client.py` | optional LLM policy: token/cost logging, cost ceiling, rule fallback |
| `space.yaml` | the space the brain may reason over: bounds, cost tiers, hypotheses |
| `honest_metrics.py` | the multi-objective metric set (north star + guardrails) |
| `explore.py` | submit an agenda as a manifest of runs |
| `ae_study/` | focused sub-investigation: identity ceilings, latent and optimizer sweeps |
| `cluster.yaml` / `clusterlib.py` | fairshare-aware budget + per-tier SLURM resources |
| `search_space.yaml` | tier definitions, grids, stop rules |
| `baselines.yaml` | frozen prior (Mac) arms A–D = replication targets |
| `orchestrator.py` | expand a tier into pending configs (paired or grid) |
| `run_one_experiment.py` | one config → train → predict → eval → log (idempotent) |
| `reflect.py` | per-tier analysis → `results/findings.json` + `insights.md` |
| `synthesize.py` | aggregate → `results/intuitions.md` (the deliverable) |
| `schema.py` | canonical `experiments.csv` schema + safe read/append/migrate |
| `prepare.py` | fixed env/schema checks (do not modify in loops) |
| `triage_errors.py` | surface failed-run hints for the agent |
| `slurm/` | `experiment.sbatch` (requeue/resume), array submit, driver job, watcher |

## Repo relationship

- **`scgen-cellot-ablation`** — frozen baseline (Arms A–D, paper narrative, data + CellOT)
- **`scgen-cellot-autoresearch`** — exploratory autonomous search (this repo)

`results/runs/`, `results/icnn_ot/`, `ae_study/results/`, `configs/generated/`, and SLURM logs
are gitignored. `results/findings.json` and `results/intuitions.md` are generated by the loop.
