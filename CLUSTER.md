# Running the autoresearch loop on FASRC Cannon

This repo is the **orchestration layer**. The science (data, CellOT, train/predict/eval)
lives in the twin **`scgen-cellot-ablation`** repo (`ABLATION_ROOT`). Put the two side by
side on lab storage, bootstrap the ablation repo once, smoke-test for free, then launch the
loop.

---

## 1. Where to put things (layout)

Use **lab storage** (persistent) for code + results, not your home dir (small quota):

```
/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/
├── scgen-cellot-ablation/          # = ABLATION_ROOT  (data, cellot, venvs, scripts)
│   ├── cellot/.venv/               # built ON the cluster (Linux x86) — never copied from Mac
│   ├── .venv_data/
│   ├── data/processed/arms/        # A/B/C/D h5ads (02_prepare_data.py)
│   └── data/manifests/
└── scgen-cellot-autoresearch/      # this repo (orchestration + results)
    └── results/
        ├── experiments.csv         # append-only run log (tracked)
        ├── insights.md             # reflection journal (tracked)
        ├── findings.json           # machine-readable findings (generated)
        ├── intuitions.md           # ← the deliverable (generated)
        ├── runs/                   # per-run checkpoints (gitignored, ~0.1 GB/run)
        └── logs/                   # SLURM .out/.err (gitignored)
```

**Storage notes (FASRC):**
- Footprint is small: data ~2 GB (read-only), each run's `cache/model.pt`+`last.pt` ~0.1 GB.
  Lab storage is fine and keeps runs **resume-safe** (scratch is auto-purged).
- For large future sweeps, point heavy I/O at scratch:
  `ln -s /n/netscratch/mooney_lab/$USER/ar_runs results/runs`.
- Keep ≤1000 files per directory (we are well under).

---

## 2. Bootstrap (once)

```bash
module load python                       # any Python >= 3.10 module on Cannon
cd /n/holylabs/mooney_lab/Lab/junyizhou/speciesOT

# Clone both repos side by side
git clone <ablation-remote>      scgen-cellot-ablation
git clone <autoresearch-remote>  scgen-cellot-autoresearch

# Build the science env + data (clones cellot/scgen at pinned SHAs, applies patches,
# makes .venv_data + cellot/.venv, downloads + builds the 4 arm h5ads)
cd scgen-cellot-ablation
bash scripts/setup_cluster.sh
bash scripts/00_check_env.sh

# Guarantee pyyaml in the cellot venv (the loop runs under it; it's only transitive otherwise)
cellot/.venv/bin/pip install -r ../scgen-cellot-autoresearch/requirements.txt
```

> Do **not** copy the Mac `.venv` / `cellot/.venv`. Apple-Silicon wheels won't run on
> Cannon's x86 nodes — always rebuild with `setup_cluster.sh`.

---

## 3. Set environment (every session)

```bash
export ABLATION_ROOT=/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-ablation
export FASRC_ACCOUNT=mooney_lab           # your SLURM account (lab)
source "$ABLATION_ROOT/cellot/.venv/bin/activate"   # for interactive python autoresearch.py ...
```

SLURM propagates your environment to jobs (`--export=ALL` is the default), so these exports
flow into the driver job and the experiment arrays it submits. To make them permanent, add
the two `export` lines to `~/.bashrc`. Per-session overrides: any `FASRC_*` var in
`AGENT_PLAN.md` (e.g. `FASRC_PARTITION`, `FASRC_MAX_CONCURRENT_JOBS`).

---

## 4. Validate for free, then launch

```bash
cd /n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-autoresearch

python prepare.py                         # gate: data + venv + schema + cluster policy
python autoresearch.py --dry-run          # preview the whole ladder (submits nothing)

# (a) Smoke on the FREE `test` partition, then ONE tier, eyeball it:
python autoresearch.py --once             # runs tier0_smoke -> reflects -> exits
#   -> confirm: tail -n 5 results/experiments.csv shows status=ok rows with sane metrics

# (b) Once smoke is green, launch the full autonomous loop as a cheap cluster job:
sbatch slurm/run_driver.sbatch
```

Why this order: `tier0_smoke` runs on `test` (zero fairshare cost, 12 h, ≤5 jobs) and
catches ~all path/venv/data bugs before any 250k `serial_requeue` run. `--once` lets you
inspect before committing to the multi-day `--loop`.

> Prefer not to use `sbatch`? Run the loop in `tmux`:
> `source $ABLATION_ROOT/cellot/.venv/bin/activate && python autoresearch.py --loop`.
> The driver-as-a-job is better: it survives disconnects and is itself requeue-safe.

---

## 5. Monitor

```bash
python autoresearch.py --status           # ladder progress + fairshare + queue depth
squeue -u $USER                           # ar-driver + ar-<tier> array elements
tail -f results/logs/ar-driver_*.out      # loop phases: WORK/WAIT/REFLECT/DECIDE/STOP
tail -f results/insights.md               # the reflection journal
cat results/intuitions.md                 # the deliverable (regenerated each cycle)

sshare -U                                 # lab fairshare score (keep f near/above ~0.5)
scalc                                      # estimate a job's fairshare cost before big sweeps
```

If a tier prints `[STUCK]` in the driver log: `python triage_errors.py --tier <TIER>`,
fix the root cause in `ABLATION_ROOT`, then `python autoresearch.py --once` (resumes from
`cache/last.pt`). See `AGENT_PLAN.md` for the fix table.

---

## 6. Pull results back (optional)

Only the small text artifacts matter; `results/runs/` checkpoints can stay on the cluster.

```bash
# from your Mac
RHOST=you@login.rc.fas.harvard.edu
RDIR=/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-autoresearch/results
scp "$RHOST:$RDIR/{experiments.csv,findings.json,intuitions.md,insights.md}" .
```

---

## 7. Cluster gotchas (already handled, good to know)

| Concern | How it's handled |
|---------|------------------|
| Preemption on `serial_requeue` | `--requeue` + `--open-mode=append`; training resumes from `cache/last.pt` |
| Scheduler flooding | one capped job **array** per tier (`%max_concurrent_jobs`), not N sbatch calls |
| Wasted fairshare | smoke on free `test`; CPU not GPU; right-sized mem; idempotent skip; bounded retries |
| Over-using the share | driver reads `sshare` and slows below `budget.fairshare_floor` (cluster.yaml) |
| `test` partition limit | ≤5 jobs / 12 h — tier0 has 4 configs, within the cap |
| Login-node abuse | the loop runs as a 1-cpu job, not on the login node |
```
