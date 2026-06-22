# Agent plan — what to do, in order

This document is the **operating manual** for the autoresearch agent on the cluster.

---

## Two tracks (do not confuse)

| Track | What | One-delta? |
|-------|------|------------|
| **Autoresearch orchestrator** | Tiers in `search_space.yaml` | **Yes** (except tier0 smoke) |
| **Stage 0 stack compare** | `baselines.yaml` → `stack_compare` | **No** — 6+ coupled changes; human/manual |

---

## Agent workflow (every session)

```text
1. export ABLATION_ROOT=.../scgen-cellot-ablation
2. python prepare.py
3. python compare_baselines.py     # read A–D reference + any live runs
4. Read results/insights.md
5. Pick next tier from tier_order (first tier with pending configs)
6. python orchestrator.py --tier <TIER> --dry-run
7. If hypotheses clear → run (local or sbatch submit_tier.sh)
8. python analyze.py
9. Append results/insights.md (hypothesis, outcome, next step)
10. Stop if stopping rules in search_space.yaml fire
```

---

## Tier-by-tier: what the agent runs

### **tier0_smoke** (first on cluster)
- **4 runs**, 5k iters, legacy grid (confounded — harness only).
- **Agent goal:** confirm pipeline produces `experiments.csv` rows with `status=ok`.
- **Skip re-run** if Mac A–D already trusted and cluster smoke passes once.

### **tier1_paired_gene** (optional on cluster)
- **2 runs:** A + delta gene→1k; C + delta gene→1k.
- **Already measured** on Mac (Arms B, D). Agent may **skip** after comparing to `baselines.yaml` OR re-run for cluster replication.
- **Agent writes:** does HVG sign flip (scGen vs OOD) replicate?

### **tier1_paired_split** (optional on cluster)
- **2 runs:** A + delta split→OOD; B + delta split→OOD.
- Mac grid has A,C and B,D but not as explicit paired logs.
- **Agent writes:** quantify split-only effect vs A–D reference.

### **tier2a_paired_latent** — **first true model ablation**
- **1 run:** A with **only** `latent_dim: 100`.
- Fixed: PyTorch AE, 512 width, transport_scgen, scGen split, 6619 genes.
- **Hypothesis template:** latent capacity ↑ → r² all ↑ or ↓?

### **tier2b_paired_width**
- **1 run:** A with **only** `hidden_units: [800,800]`.
- Fixed: z=50, AE, transport_scgen.
- Isolates width vs scGen paper (800) without TF/VAE.

### **tier2c_paired_vae** — blocked until code exists
- **1 run:** A with **only** VAE/KL (proper VAE head, not beta alone on AE).
- Queue `enabled: false` in `baselines.yaml`.
- **Agent action:** implement VAE head in CellOT AE OR enable when ready; do not run beta-only pretending it's VAE.

### **tier2d_paired_prediction** — blocked until code exists
- **1 run:** A with **only** `prediction: fig5_arithmetic` on **same PyTorch AE**.
- Queue `enabled: false`.
- **Agent action:** port Fig5 latent blend to PyTorch predict path; do NOT conflate with Stage 0 TF stack.

### **tier4_paired_seed** (last)
- **4 runs:** C + split_seed 1,2,3,4.
- Only after tier1–2 plateau.

### **stack_compare (Stage 0)** — manual, not orchestrator
- Human/agent runs: `bash $ABLATION_ROOT/scripts/run_stage0.sh`
- Output: `results/stage0/metrics.json`
- Agent **logs** in `insights.md`: compare to Arm A **without claiming single-factor causality**.
- Label: "paper stack vs CellOT stack summary."

---

## Decision rules for the agent

1. **Never** call Stage 0 vs Arm A a "Tier 2 paired ablation."
2. **Never** run a tier with `enabled: false` queues without implementing + documenting the code change.
3. **Always** report all metrics: r² all, r_50, r² 50/100 — note when primary and secondary disagree.
4. **Prefer skipping** tier1 re-runs if Mac A–D matches within epsilon; spend budget on tier2a/2b.
5. **Before tier2c/2d:** file a short design note in `results/insights.md` on what code will change (one delta only).
6. **After each tier:** run `compare_baselines.py` and state whether A–D intuitions held.

---

## Current status (update as runs complete)

| Tier | Status |
|------|--------|
| tier0_smoke | Not run (autoresearch) |
| tier1_paired_* | Scientifically covered by Mac A–D; formal paired logs pending |
| tier2a/b | Ready to run (PyTorch config deltas only) |
| tier2c/d | **Blocked** — needs implementation |
| stack_compare (Stage 0) | Not complete — cluster pending |
| tier4_paired_seed | Not started |

---

## Files the agent reads vs writes

| Read | Write |
|------|-------|
| `program.md`, `priorities.md`, `baselines.yaml`, `search_space.yaml` | `results/experiments.csv` (via runs) |
| `results/insights.md`, `experiments.csv`, `leaderboard.csv` | `results/insights.md` (append) |
| `$ABLATION_ROOT/results/stage0/metrics.json` (when exists) | `configs/generated/*.json` (orchestrator) |

**Do not modify:** `prepare.py`, eval logic in `run_one_experiment.py` (unless implementing tier2c/2d).
