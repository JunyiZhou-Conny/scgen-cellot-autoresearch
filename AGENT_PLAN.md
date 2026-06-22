# Agent plan — autonomous cluster autoresearch

This repo runs an **autonomous research loop** on the FASRC Cannon cluster. The goal is
not "run N jobs" — it is to **inform research intuition**: which levers (split, gene
space, model knobs) move the scGen↔CellOT cross-species gap, conditioned on the split,
with confidence. The destination is **`results/intuitions.md`**.

There is one execution path: the tier ladder in `search_space.yaml`, driven by
`autoresearch.py`. Prior local runs (Arms A–D, 250k iters) are **expected outcomes**
for replication, frozen in `baselines.yaml` — not a second pipeline.

---

## TL;DR — one command

```bash
export ABLATION_ROOT=/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-ablation
export FASRC_ACCOUNT=mooney_lab            # your SLURM account (lab)

sbatch slurm/run_driver.sbatch              # launches the loop AS a cheap cluster job
# ...or run it in the foreground (tmux) for a single session:
python autoresearch.py --loop
```

Then check in periodically:

```bash
python autoresearch.py --status            # ladder progress + fairshare + queue depth
tail -f results/insights.md                # the reflection journal
cat results/intuitions.md                  # the deliverable (regenerated each cycle)
```

The agent's job is **launch → monitor → intervene only on `[STUCK]` → read intuitions**.
The loop itself does the continuous submitting, waiting, reflecting, and stopping.

---

## The loop (what `autoresearch.py` does each tier)

```text
WORK      submit the tier's pending configs as ONE capped SLURM array (cluster.yaml budget)
WAIT      poll squeue + experiments.csv until the tier completes or stalls
TRIAGE    on failure/preemption: print hints + resubmit (resumes from cache/last.pt), bounded
REFLECT   reflect.py -> results/findings.json + append results/insights.md (decision recorded)
DECIDE    advance | flag-anomaly-and-continue | (with --explore) spawn a follow-up | stop
```

When the ladder is exhausted (or a stop rule fires) it runs **SYNTHESIZE** →
`results/intuitions.md` (ranked, split-conditioned levers with effect sizes + confidence).

**When to stop / pause / reflect / continue** is built in:
- *Reflect* happens automatically after every tier (the `REFLECT` phase).
- *Stop* fires on: ladder complete, `max_experiments_total`, `--max-hours`, or fairshare floor.
- *Continue* is the default between tiers; `--explore` keeps working past the fixed ladder by
  running reflection's proposed follow-ups (bounded by `max_experiments_total`).

Modes: `--loop` (full ladder), `--once` (advance one tier, good for a single agent session),
`--status` (read-only), `--dry-run` (plan only), `--explore` (spawn follow-ups when idle).

---

## Cluster discipline (FASRC fairshare) — built into `cluster.yaml`

Resources are **not** hard-coded in the sbatch files; they come from `cluster.yaml` so the
whole system shares one fairshare policy. Why the defaults are what they are:

| Choice | Value | Why (https://docs.rc.fas.harvard.edu/kb/fairshare) |
|--------|-------|-----|
| Smoke partition | `test` | **Zero** fairshare cost, 12h, ≤5 jobs — ideal for harness checks |
| Full-run partition | `serial_requeue` | **Half** cost (0.5/core, 0.125/GB), huge capacity, ≤8 cores/job |
| Preemption | requeue + resume | Training checkpoints to `cache/last.pt`; preempted jobs resume ~free |
| Device | `cpu` | scGen AEs are tiny MLPs; GPU costs **200–500×** CPU fairshare for ~no speedup |
| cpus / mem | 4 / 16G | Right-sized; memory is billed per-GB, so 16G (not 32G) halves the mem charge |
| Concurrency | `max_concurrent_jobs: 8` | Array `%8`; 8×4=32 cores ≈ 13% of a ~250-core lab share |

**Goal:** keep fairshare `f` near/above ~0.5 (use the share, don't tank it). `f>0.5` =
under-using, `f<0.5` = over-using. The loop reads `sshare` and **slows down** if `f` drops
below `budget.fairshare_floor`. Estimate a job's cost before big sweeps with `scalc`.

Override any value per session without editing files:
`FASRC_ACCOUNT`, `FASRC_PARTITION`, `FASRC_CPUS`, `FASRC_MEM`, `FASRC_TIME`,
`FASRC_DEVICE`, `FASRC_MAX_CONCURRENT_JOBS`, `FASRC_FAIRSHARE_FLOOR`.

---

## Error recovery (mostly automatic; manual only on `[STUCK]`)

The loop auto-resubmits failed/preempted runs up to `budget.max_retries_per_run`. If a tier
prints `[STUCK]`, the agent intervenes:

```text
1. python triage_errors.py --tier <TIER> --retry-hints
2. Read results/runs/<run_dir>/error.txt  and  results/logs/ar-<TIER>_*.err
3. Fix root cause in ABLATION_ROOT (data, venv, patches, scripts) — NOT the deltas
4. Re-run the loop: python autoresearch.py --once   (resumes from cache/last.pt)
```

| Symptom | Likely fix |
|---------|-----------|
| Missing h5ad / manifest | `python scripts/02_prepare_data.py` in ablation repo |
| `ModuleNotFoundError: cellot` | `bash scripts/setup_cluster.sh` in ablation repo |
| VAE tier fails on load | ensure `patches/cellot_vae.patch` applied (setup_cluster.sh) |
| OOM / timeout | raise tier `mem`/`time` in `cluster.yaml` (then re-run) |
| Fig5 import error | ensure `scripts/cellot_predict.py` exists in ablation repo |
| split_seed tier fails | regenerate arms with that seed in `02_prepare_data.py` |

**Allowed infra optimization** (log in `insights.md`, never to mask a result): SLURM
mem/time/cpu in `cluster.yaml`, `batch_size` on OOM, smoke `eval_freq`/`cache_freq`,
concurrency cap. **Never** change `delta_field`/`delta_value` or tier definitions.

---

## Decision rules

1. **Cluster only** for autoresearch tiers — local runs are smoke-only.
2. **tier0 before tier1** — smoke must pass before any 250k run.
3. **tier1 is replication** — run at full budget; `reflect.py` checks each run vs the
   expected arm in `baselines.yaml` (within `replication_epsilon`).
4. **One delta per tier** (except tier0 smoke).
5. **Always report** r²_all, r_50, r²_50/100; **condition every claim on the split**.
6. **Primary metric:** scGen split → `r2_all`; Bunne OOD → `r_50` (note when primary and
   secondary disagree — A vs B is the canonical example).

---

## Tier ladder (defined in `search_space.yaml`)

| Tier | Purpose | Runs |
|------|---------|------|
| tier0_smoke | env/pipeline smoke (`test` partition) | 4 × 5k |
| tier1_paired_gene | replicate gene effect A→B, C→D | 2 × 250k |
| tier1_paired_split | replicate split effect A→C, B→D (largest lever) | 2 × 250k |
| tier2a/b/c/d | single model knob from A (latent, width, VAE, Fig5) | 1 each × 250k |
| tier4_paired_seed | OOD seed sensitivity (confidence) | 4 × 250k |
| _stack_compare_ | multi-delta paper-vs-CellOT stack (out of band) | manual, logged only |

---

## Files the agent reads vs writes

| Read | Write (mostly by the loop) |
|------|----------------------------|
| `program.md`, `priorities.md`, `baselines.yaml`, `search_space.yaml`, `cluster.yaml` | `results/experiments.csv` (append) |
| `results/insights.md`, `results/findings.json`, `results/intuitions.md` | `results/insights.md` (reflect appends) |
| `$ABLATION_ROOT/...` (data, cellot, scripts) | `results/findings.json`, `results/intuitions.md` (generated) |

**Do not modify** `prepare.py`, `schema.py`, or core eval logic during search loops.
