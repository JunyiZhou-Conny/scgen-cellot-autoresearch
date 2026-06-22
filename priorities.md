# Autoresearch priority notes

**Edit this file** with your ordering before running Tier 1+ on the cluster.
The orchestrator reads `search_space.yaml`; this file is for human/agent rationale.

## Default priority (from ablation A–D)

| Priority | Knob | Rationale |
|----------|------|-----------|
| 1 | **Split / eval regime** (`scgen` vs `bunne_ood`) | Largest metric swing (~0.90 → ~0.65 R² all) |
| 2 | **Gene space** (`6619` vs `1k` HVG) | Secondary; full orthologs often better on global metrics |
| 3 | **Pipeline** (AE+shift vs VAE+Fig5 vs CellOT ICNN) | Method comparison after regime is fixed |
| 4 | **Architecture** (latent dim, width, VAE beta) | Fine-tuning within a pipeline |
| 5 | **Split seed / HVG source** | OOD seed sensitivity; lowest priority until 1–3 plateau |

## Your notes

<!-- Add your priority overrides below. Example:
- Move split_seed to priority 3 for bunne_ood only
- Add gene_space level: 6619, 2k, 1k
-->

_(Waiting for your priority preferences.)_
