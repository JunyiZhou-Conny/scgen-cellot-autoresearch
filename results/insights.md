# Autoresearch insights

## From frozen ablation A–D (Mac Stage 1)

**Split dominates.** scGen split (rat in train) ≈ 0.85–0.90 R² all; Bunne OOD ≈ 0.65–0.67.

**Gene space effect is split-dependent (sign flip):**

- scGen split (A vs B): 6619 wins **r² all**; 1k HVG wins **r (50)** and **r² (50/100)**.
- Bunne OOD (C vs D): 1k HVG wins on **all** reported metrics vs 6619.

→ Cannot globally recommend HVG vs full orthologs; must condition on split.

**Marker metric gradient:** In A and B, r² all > r² (50) > r² (100). Same downward pattern in C/D on r² subsets — worth explaining mechanistically later.

**Stage 0 vs Arm A:** Same data prep, not one ablation — VAE+Fig5 vs AE+shift+architecture. Tier 2 must fix this with paired `pipeline` delta only.

---

## Live experiment log

_(Agent appends below after each tier.)_
