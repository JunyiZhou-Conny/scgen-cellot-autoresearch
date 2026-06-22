# scgen-cellot-autoresearch

Tiered hyperparameter search for the scGen vs CellOT species perturbation task, inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

**Phase 0:** validate harness with smoke runs (5k iters) over the four known `(split × gene_space)` cells.

## Prerequisites

- Cloned ablation repo with data + CellOT venv:
  ```bash
  export ABLATION_ROOT="/path/to/scgen-cellot-ablation"
  # must contain: data/processed/arms/, cellot/.venv, scripts/
  ```

See **`AGENT_PLAN.md`** for what the agent runs each session.

## Design: paired single-factor ablations

Unlike the A–D grid, each experiment after Phase 0 has:

- `baseline_id` + `delta_field` + `delta_value` (exactly one change)
- See `priorities.md`, `baselines.yaml`, `program.md`

```bash
python compare_baselines.py          # A–D reference + live deltas
python orchestrator.py --tier tier1_paired_gene --dry-run
```

## Quick start (local smoke)

```bash
cd scgen-cellot-autoresearch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export ABLATION_ROOT="$HOME/Desktop/scGen v.s. CellOT"   # adjust path

python prepare.py
python orchestrator.py --tier tier0_smoke --dry-run   # preview queue (4 configs)
python orchestrator.py --tier tier0_smoke --max 1     # run one smoke experiment
python analyze.py
```

## Cluster

```bash
export ABLATION_ROOT=/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-ablation
bash slurm/submit_tier.sh tier0_smoke
```

## Layout

| File | Role |
|------|------|
| `program.md` | Agent/human research policy (edit priorities here) |
| `search_space.yaml` | Tier definitions, grids, stop rules |
| `prepare.py` | Fixed checks (do not modify in agent loops) |
| `run_one_experiment.py` | One config → train → predict → eval → log |
| `orchestrator.py` | Queue tier, respect stop rules |
| `analyze.py` | Leaderboard + summary |
| `results/experiments.csv` | Append-only run log |

## Repo relationship

- **`scgen-cellot-ablation`** — frozen baseline (Arms A–D, paper narrative)
- **`scgen-cellot-autoresearch`** — exploratory search (this repo)

Do not commit large checkpoints; `results/runs/` is gitignored.
