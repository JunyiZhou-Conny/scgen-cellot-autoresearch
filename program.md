# Autoresearch program — species perturbation search

You are running **tiered experiments** on cross-species LPS perturbation prediction.
Inspired by [autoresearch](https://github.com/karpathy/autoresearch): fixed eval harness, bounded search space, every run logs one row.

## Fixed (do not change in experiment loops)

- `prepare.py` — environment checks
- `run_one_experiment.py` — contract for one run (you may extend tiers in YAML, not rewrite eval)
- Ablation repo scripts under `$ABLATION_ROOT`
- Unified eval: pseudobulk Pearson r / R² (`r_all`, `r2_all`, `r_50`, `r2_100`)

## Variable (search space)

- Declared in `search_space.yaml` tiers
- Human priority rationale in `priorities.md`

## Policy

1. **Run tiers in order** (`tier_order` in YAML). Finish `tier0_smoke` before `tier1_screen`.
2. **Exhaust Tier 1 grid** (split × gene_space) before Tier 3 architecture sweeps.
3. **One primary metric per regime:**
   - `scgen` split → optimize `r2_all`
   - `bunne_ood` → optimize `r_50` (matches Bunne `species.csv` naming trap)
4. **Stop when:** tier grid complete, plateau (see YAML), or `max_experiments_*` hit.
5. **Do not** claim paper replication — report **trends and sensitivity**.
6. After each tier, run `python analyze.py` and append 3 bullets to `results/insights.md`.

## Commands

```bash
export ABLATION_ROOT=/path/to/scgen-cellot-ablation
python prepare.py
python orchestrator.py --tier tier0_smoke
python analyze.py
```

## Phase 0 success

- `results/experiments.csv` has ≥1 row with `status=ok`
- Smoke run completes in <30 min (5k iters, CPU ok)
