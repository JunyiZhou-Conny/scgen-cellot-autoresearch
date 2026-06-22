# Autoresearch program — paired single-factor ablations

Inspired by [autoresearch](https://github.com/karpathy/autoresearch), adapted for species perturbation.

## The problem with A–D

Arms A–D moved **multiple knobs at once**. Only these pairs are strictly comparable:

- **A vs B** — gene space only (scGen split)
- **C vs D** — gene space only (Bunne OOD)
- **A vs C**, **B vs D** — split only (fixed gene space)

Stage 0 vs Arm A is **not** one delta (VAE vs AE, width, z, prediction recipe).

## Your job as agent

1. Read `priorities.md`, `baselines.yaml`, `results/insights.md`, `results/experiments.csv`.
2. Run `python compare_baselines.py` before proposing the next experiment.
3. Every non-smoke experiment must have:
   - `baseline_id` (from `baselines.yaml`)
   - `delta_field` (exactly one)
   - `delta_value`
4. State **hypothesis** + **expected direction** on **each** reported metric before running.
5. After run: note if result **matches**, **reverses**, or **nullifies** the A–D intuition (e.g. HVG sign flip).
6. **Do not** run random combos — orient using trends; brute grid only in declared `tier*` paired queues.
7. Append 3–5 sentences to `results/insights.md` after each tier.

## Fixed (do not modify in loops)

- `prepare.py`, eval contract in `run_one_experiment.py`
- Metric definitions: pseudobulk r / R² on all / top-50 / top-100 genes

## Phases

| Phase | Tier | Goal |
|-------|------|------|
| 0 | `tier0_smoke` | Harness works |
| 1 | `tier1_paired_gene`, `tier1_paired_split` | Replicate interpretable A–D pairs at full budget |
| 2 | `tier2_paired_model` | AE vs VAE+Fig5, **one delta**, Arm-A-like baseline |
| 3 | `tier3_paired_architecture` | latent **or** width, one at a time |
| 4 | `tier4_paired_seed` | OOD seeds last |

## Open questions (do not ignore)

- Why r² all > r² (50) > r² (100) in both regimes?
- Why HVG helps OOD (D vs C) but hurts r² all under scGen (B vs A)?
- After model paired runs: does VAE matter once split+genes fixed?

## Commands

```bash
export ABLATION_ROOT=/path/to/scgen-cellot-ablation
python prepare.py
python orchestrator.py --tier tier1_paired_gene --dry-run
python compare_baselines.py
python analyze.py
```
