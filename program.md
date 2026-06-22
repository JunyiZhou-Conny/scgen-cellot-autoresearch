# Autoresearch program — paired single-factor ablations

Read **`AGENT_PLAN.md`** for the full step-by-step agent workflow.

## Golden rule

**Exactly one delta** between baseline and experiment — except:
- `tier0_smoke` (harness grid)
- `stack_compare` / Stage 0 (manual multi-delta; see `baselines.yaml`)

**Stage 0 vs Arm A is NOT one delta.** It swaps TF/PyTorch, VAE/AE, 800/512, z=100/50, Fig5/transport_scgen together.

## Agent checklist (each session)

1. `python prepare.py`
2. `python compare_baselines.py`
3. Read `results/insights.md` + `experiments.csv`
4. Run next pending tier from `search_space.yaml` → `tier_order`
5. State hypothesis (all metrics) **before** run
6. `python orchestrator.py --tier <TIER>` or `bash slurm/submit_tier.sh <TIER>`
7. `python analyze.py` + append `results/insights.md`

## Tier map (one-delta only)

| Tier | Single delta | Baseline |
|------|--------------|----------|
| tier1_paired_gene | `gene_space` | A, C |
| tier1_paired_split | `split` | A, B |
| tier2a_paired_latent | `latent_dim` → 100 | A |
| tier2b_paired_width | `hidden_units` → [800,800] | A |
| tier2c_paired_vae | VAE/KL | A (blocked) |
| tier2d_paired_prediction | Fig5 on same AE | A (blocked) |
| tier4_paired_seed | `split_seed` | C |

**Out of band:** Stage 0 = `stack_compare` in `baselines.yaml` (manual).

## Commands

```bash
export ABLATION_ROOT=/path/to/scgen-cellot-ablation
python prepare.py
python compare_baselines.py
python orchestrator.py --tier tier2a_paired_latent --dry-run
```
