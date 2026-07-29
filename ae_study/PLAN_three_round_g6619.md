# Three-round AE decision study at G=6619 (width = 2G)

Sibling of the G=2000 study. **Do not overwrite** G=2000 artifacts.

## Frozen knobs (corrected mid-width)

| Knob | Value |
|---|---|
| Arm | `A` / `resolve_arm("scgen","6619")` |
| Transport | mean-shift only |
| Optimizer | Adam `lr=1e-4`, `wd=0`, dropout=0, β=0, batch=256, 100k iters, seed=0 |
| Deep hidden | **`[13238, 13238]` = `[2G, 2G]`** (parallel to G=2000’s `[4000,4000]`) |
| Shallow probe | **`[13238]`**, L=G=6619 |
| L grid (R2) | `{50, 200, 400, 800, 1152, 2000, 4096, 6619}` |
| Metrics | same harness; ncells=80; metric seed=0 |

> Prior g6619 run with frozen `[4000,4000]` was obliterated (2026-07-17): wrong
> capacity at L=G (mid-network narrower than latent). PCA/linear identity controls
> were kept (they do not use that mid-width).

## Submit (from `scgen-cellot-autoresearch/`)

```bash
export ABLATION_ROOT=.../scgen-cellot-ablation
AR_GPU_TIME=12:00:00 AR_GPU_MEM=80G AR_GPU_CONCURRENCY=2 AR_GPU_CONSTRAINT='h100|h200' \
  bash slurm/submit_manifest_gpu.sh results/logs/controlled_latent_sweep_seed0_g6619.manifest ar-lat-g6619
AR_GPU_TIME=12:00:00 AR_GPU_MEM=80G AR_GPU_CONCURRENCY=1 AR_GPU_CONSTRAINT='h100|h200' \
  bash slurm/submit_manifest_gpu.sh results/logs/architecture_probe_seed0_g6619.manifest ar-shallow-g6619
```

After GPU jobs: recon sidecar → summarize → pick Round-3 anchor → optimization sweep → canvas.
