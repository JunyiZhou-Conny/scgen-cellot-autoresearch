# Research priorities — from prior ablation + cluster replication plan

> **Operating model:** these priorities feed the autonomous loop in `AGENT_PLAN.md`
> (`autoresearch.py`: submit → watch → reflect → decide → continue → synthesize). The
> destination is `results/intuitions.md` — ranked, split-conditioned levers with effect
> sizes and confidence. The "why" below is what makes those intuitions trustworthy.

## Core principle: **one delta per experiment**

Autoresearch runs on the **cluster** only. Prior Arms A–D (local exploratory run) inform **what tier1 should reproduce** — see `baselines.yaml` for expected metrics.

Paired ablations:
- Pick a **baseline config** (`baselines.yaml`).
- Change **exactly one field** (`delta_field` / `delta_value`).
- Log `baseline_id`, `delta_field`, `delta_value` in `experiments.csv`.

## Stage 0 vs Arm A → `stack_compare` (NOT Tier 2 paired)

Changes **simultaneously:** TF/PyTorch, VAE/AE, 800/512, z=100/50, Fig5/transport_scgen.

Use only to ask: *"How far apart are the paper stack and CellOT stack?"* — not *"which knob mattered?"*

True model ablations are **tier2a–2d** on PyTorch baseline A (one delta each).

---

## What we learned from prior Arms A–D (reference for tier1 replication)

These numbers are **expectations** — tier1 on cluster should reproduce them within ~ε.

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
| **3** | **Architecture (PyTorch, one knob)** | tier2a latent, tier2b width from A |
| **3b** | **VAE / prediction on same AE** | tier2c (beta→VAE), tier2d (Fig5 predict) |
| **—** | **Stack compare (multi-delta)** | Stage 0 manual — NOT causal ablation |
| **5** | **Split seed** | tier4 OOD only |

---

## Agent orientation

1. **tier0:** smoke only — confirm cluster env before any 250k run.
2. **tier1:** replicate split + gene effects at full budget; compare to table above.
3. **tier2+:** single-knob model ablations from baseline A.
4. **Before each run:** state hypothesis, baseline, single delta, expected direction.
5. **Never** claim one knob is universally better — always condition on `split`.

---

## Metric reporting rule

Report **all** of: `r2_all`, `r_50`, `r2_50`, `r2_100`, `r_100`.

Primary metric for stopping/plateau:

- `scgen` split → `r2_all`
- `bunne_ood` → `r_50` (Bunne convention)

But agent analysis must note when **primary and secondary disagree** (A vs B is the canonical example).
