# Research priorities — from ablation A–D + Stage 0 vs Arm A

## Core principle: **one delta per experiment**

The A–D grid confounds multiple knobs. Autoresearch must use **paired ablations**:

- Pick a **baseline config** (documented in `baselines.yaml`).
- Change **exactly one field** (`delta_field` / `delta_value`).
- Log `baseline_id`, `delta_field`, `delta_value` in `experiments.csv`.
- Agent **must** read prior paired results before proposing the next run.

## Stage 0 vs Arm A → `stack_compare` (NOT Tier 2 paired)

Changes **simultaneously:** TF/PyTorch, VAE/AE, 800/512, z=100/50, Fig5/transport_scgen.

Use only to ask: *"How far apart are the paper stack and CellOT stack?"* — not *"which knob mattered?"*

True model ablations are **tier2a–2d** on PyTorch baseline A (one delta each).

---

## What we learned from Arms A–D (frozen reference)

| Arm | Split | Genes | r² all | r (50) | r² (50) | r² (100) |
|-----|-------|-------|--------|--------|---------|----------|
| A | scGen | 6619 | **0.897** | 0.859 | 0.738 | 0.642 |
| B | scGen | 1k | 0.846 | **0.874** | **0.764** | **0.746** |
| C | Bunne OOD | 6619 | 0.654 | 0.741 | 0.550 | 0.352 |
| D | Bunne OOD | 1k | **0.669** | **0.784** | **0.615** | **0.593** |

### Valid pairwise comparisons (single changing factor)

**A vs B** — only `gene_space` (6619 → 1k HVG), same scGen split:

- r² all: **A > B** (full orthologs win on global metric)
- r (50), r² (50), r² (100): **B > A** (HVG wins on marker-focused metrics)
- Pattern: r² all > r² (50) > r² (100) for both arms (steepening drop on top-gene subsets)

**C vs D** — only `gene_space`, same Bunne OOD split:

- r² all, r (50), r² (50), r² (100): **D > C** (HVG helps under OOD — opposite sign from A vs B on r² all!)
- **HVG effect is not consistent across splits** — cannot globalize “use HVG” or “use all genes”

**A vs C** and **B vs D** — only `split` (scGen → Bunne OOD), same gene space:

- Split dominates (~0.24 drop in r² all for 6619; ~0.18 for 1k)
- **Rat in training (scGen split) is the largest lever**

### Invalid / confounded comparisons

- **Stage 0 vs Arm A** — same data prep, but VAE+Fig5 vs AE+shift+architecture (not one delta)
- **Arm A vs D** — split + genes both change
- **Any cross-regime metric ranking** without fixing split first

---

## Priority order for search

| Priority | Knob | Why | Search style |
|----------|------|-----|--------------|
| **1** | **Split / rat in train** | Largest effect (A/C, B/D) | Fix genes → paired ablation on split only (after baselines replicated) |
| **2** | **Gene space** | Effect **sign flips** by split (A vs B ≠ C vs D) | **Always** pair within same split; report all metrics (r² all, r_50, r² 50/100) |
| **3** | **Model stack** (AE vs VAE+Fig5) | Stage 0 vs A motivation | Single delta on fixed Arm-A-like baseline |
| **4** | **Architecture** (width, latent, beta) | Secondary within fixed stack | One delta at a time from tier-3 baseline |
| **5** | **Split seed / HVG method** | Lowest; only after 1–4 plateau | OOD-only paired seeds |

---

## Agent orientation (more important than random search)

1. **Early tiers:** brute-force **paired grids** on priorities 1–2 (replicate A/B/C/D at full train budget).
2. **Mid tiers:** read `results/insights.md` + `compare_baselines.py` — identify **sign flips** (e.g. HVG under scGen vs OOD).
3. **Before each new experiment:** state hypothesis, baseline, single delta, expected direction.
4. **Never** claim one knob is universally better — always condition on `split`.
5. **Open questions** (for later mechanistic work):
   - Why r² all > r² (50) > r² (100) in A/B (and similarly in C/D)?
   - Why does HVG help OOD (C vs D) but hurt r² all under scGen split (A vs B)?
   - Does VAE vs AE matter once split + genes are fixed?

---

## Metric reporting rule

Report **all** of: `r2_all`, `r_50`, `r2_50`, `r2_100`, `r_100`.

Primary metric for stopping/plateau:

- `scgen` split → `r2_all`
- `bunne_ood` → `r_50` (Bunne convention)

But agent analysis must note when **primary and secondary disagree** (A vs B is the canonical example).
