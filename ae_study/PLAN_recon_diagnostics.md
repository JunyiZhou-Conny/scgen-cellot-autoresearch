# Recon diagnostics: identity ceiling, controlled compression, and training dynamics

> **Status: D0–D2 DONE (G=2000 scgen).** Sibling to `PLAN.md` (the encoder ladder).
> Verdict: linear identity **PASS**; deep AE @ L=G fails the strict bar under all
> three optim recipes, but `lr=1e-4, wd=0` is a clear optim win (train scalar min
> MSE≈0.0016; recon on `model.pt` MSE≈0.013 / R²≈0.59 vs Phase-4-like ≈0.08 / 0.18).
> The final controlled sweep varied only `L={50,200,400,800,1152,2000}` with
> hidden=`[4000,4000]`, lr=`1e-4`, wd=0, 100k steps, and explicit training seed 0.
> Reconstruction improves monotonically through **L=2000** (target MSE 0.0018,
> R²/gene 0.722); transport becomes positive at L≈800 and then broadly plateaus.
> A preliminary unseeded pass gave a misleading L=2000 regression, which exposed and
> prompted fixing the previously uncontrolled PyTorch/model/minibatch RNG.
> That ladder answered the *task* question. This plan answers the *reconstruction*
> question that the Phase-4 recon sidecar made urgent:
>
> **Why does a scGen AE with L ≈ G still sit at train MSE ≈ 0.08 / train R² ≈ 0.18,
> when a full-rank linear map (PCA) reconstructs with residual → 0?**

---

## 0. Why this plan exists (the frustration, made precise)

Your evaluation is solid: train MSE ↓ and train R²/gene ↑ are the right knobs for
"did the AE learn to represent the data?" Ideal identity behavior is MSE → 0 and
R² → 1.

Phase 4 already *accidentally* ran the identity-capacity case and it failed:

| arm | L | train MSE | train R²/gene | note |
|---|---|---|---|---|
| G=2000 scgen | **2000 (=G)** | **0.081** | **0.186** | latent = input dim |
| G=2000 OOD | **2000 (=G)** | 0.087 | 0.180 | same |
| G=6619 scgen | 4096 (0.62·G) | 0.084 | 0.144 | near PCA-95% |
| PCA @ full rank | G | residual **≈ 0** | — | linear ceiling |

Data-scale context (arm A, 5k train cells): mean-predictor MSE ≈ 0.101. An AE at
MSE 0.083 only explains ~18% of variance vs the gene-wise mean. That is not a
"slightly undertrained bottleneck" — it is closer to **barely better than predicting
the mean**, even when the architecture has enough latent width to copy the input.

So the next experiments are not "sweep L again." They are **diagnostic**: isolate
whether the failure is (A) capacity/architecture, (B) optimization/training budget,
or (C) a silent training bug (val split, early stop, instability).

---

## 1. Smoking-gun evidence already in hand (from `cache/scalars`)

Logged columns: `loss`, `mse`, `reg` (for β=0, `reg = ‖code‖²` is **not** in the
loss — only logged; `total = mse + β·reg`).

### 1a. Mid-L runs plateau early — 50k is not the bottleneck

| run | last step | train mse first → last | still falling at end? |
|---|---|---|---|
| G=6619 L=16 | 49750 | 0.266 → 0.081 | flat (~1e-4) |
| G=6619 L=64 | **37500** (early-stop) | 0.263 → 0.080 | flat/up |
| G=6619 L=512 | 42500 (early-stop) | 0.266 → 0.084 | flat |
| G=2000 L=48 | 49750 | 0.266 → 0.073 | flat |

Loss collapses in the first ~2–5k steps from ~0.26 → ~0.08, then sits there.
**More iters at fixed LR will not rescue mid-L reconstruction.**

### 1b. Huge-L runs are unstable

| run | symptom |
|---|---|
| G=6619 L=3826 | train mse ends at **548**; eval mse hits hundreds |
| G=6619 L=4096 | late train mse window ~3.6; eval was 886 at step 0 |

So the high-L tail of Phase 4 is not "more capacity, same training." It is
**optimization breakdown**. Recon sidecar numbers at those L's are from whatever
best-eval checkpoint early-stop kept — still ~0.08 MSE, not identity.

### 1c. Early stop + val_fraction are on, but under-audited

Phase-4 configs set `val_fraction=0.15`, `early_stop_patience=8`. The trainer
carves train→test and stops when eval mse stalls. That is necessary (Phase 5 of
`PLAN.md`) but we never plotted **val−train vs L**, and early-stop may be freezing
a bad basin before any identity solution could appear at large L.

---

## 2. Scientific questions (in order)

1. **Identity ceiling.** When the model *can* represent the identity (L ≥ G, and
   preferably a linear / residual encoder), does train MSE → 0 and R² → 1 on this
   data + loss? If **no** → training/architecture bug, not a bottleneck story.
   If **yes** → Phase 4 failed because the *nonlinear deep AE* cannot reach the
   linear ceiling under our optim recipe; then ask how far we can compress.

2. **Compression curve (honest).** Conditional on (1) working, sweep L from G down
   to 1 with the *same* recipe that passed identity, and find where recon breaks.
   Overlay PCA residual(L). Does neural track PCA, or fall apart earlier?

3. **Training dynamics.** For identity and a few mid-L points: is mse still falling,
   flat, or exploding? Does disabling early-stop + longer `n_iters` / LR schedule
   change the ceiling? Plot train vs val mse every eval_freq (Phase 5 deliverable).

4. **Transport in parallel, with the frame stated.** Reconstruction is a representation
   guardrail, not a prerequisite that blocks every downstream readout. The decoded
   fraction remains interpretable as "transport improvement conditional on this
   encoder"; absolute raw-frame metrics and round-trip fidelity determine whether that
   encoder is acceptable end to end.

---

## 3. Phase D0 — Audit existing scalars (CPU, hours → done-ish)

Script: `ae_study/train_dynamics.py`

For every `tier=latent_sweep` run_dir with `cache/scalars`:
- Extract train/eval `mse` vs step
- Report: final step, min mse + step, late-window slope, early-stop fired?
- Flag unstable runs (max mse > 10× min, or late mse > 1)

Output: `results/train_dynamics.csv` + a small panel on the recon canvas.

**Acceptance:** reproduces the table in §1a–1b.

---

## 4. Phase D1 — Identity ceiling experiments (the one you asked for)

**Hypothesis:** An AE with L ≥ G *should* be able to learn x ↦ x (MSE→0, R²→1).
If ours cannot, the Phase-4 "L doesn't help" result is an optimization/architecture
failure, not evidence that the data need a small bottleneck.

### D1a. Linear identity controls (CPU, minutes) — sanity of data + metric

No neural net:
1. **PCA(L=G)** round-trip on train/source/target → expect MSE ≈ 0, R² ≈ 1.
2. **Mean predictor** → MSE ≈ per-gene variance (~0.10 on A); R² ≈ 0.
3. Reuse `recon_sidecar` metric code so numbers are comparable.

This proves the *metric and data* allow perfect reconstruction.

### D1b. Neural identity ladder (GPU)

Fix G ∈ {2000 (cheap), 6619 (primary)}, split=`scgen` first (in-distribution recon).

| rung | architecture | intent |
|---|---|---|
| `linear_ae` | encoder/decoder = single `Linear(G→L)`, `Linear(L→G)`, L=G, no ReLU | can represent identity exactly |
| `deep_ae_identity` | current recipe: hidden=`[max(512,2L)]×2`, L=G, ReLU | what Phase 4 used at L=2000 |
| `deep_ae_wide` | same but L=G, hidden=`[G,G]` or residual/skip (optional) | remove accidental bottlenecks in hidden |

Training knobs for D1b (override Phase-4 defaults):
- `early_stop_patience: 0` (off) for the identity runs — we need to see if mse
  *can* fall, not if a noisy batch eval stalls it.
- `n_iters: 100000` (or until train mse < 1e-3).
- Keep `val_fraction: 0.15` and **log** train vs val mse (do not stop on it yet).
- `weight_decay: 0` on a paired run (1e-5 may fight exact identity).
- `lr`: try 1e-3 (default) and 1e-4 for the deep L=G net (huge models blew up).

**Pass criterion (train cloud):**
- `linear_ae` @ L=G: train MSE < 1e-4, train R² > 0.99.
- `deep_ae_identity` @ L=G: if it cannot get MSE < 0.01 / R² > 0.9 after 100k,
  document as **architecture/optim failure** and do not interpret Phase-4 task
  metrics as a bottleneck story.

### D1c. Optional: tied-weight / residual AE

If linear passes and deep fails, one residual encoder (`x + f(x)`) or tied
weights often learns identity easily — tells us ReLU MLP depth is the issue.

---

## 5. Phase D2 — Seeded controlled latent sweep (completed 2026-07-10)

`controlled_latent_sweep.py` holds every non-L knob fixed:

- G=2000, split=`scgen`, hidden=`[4000,4000]`
- lr=`1e-4`, weight decay=0, beta/dropout=0
- 100k steps, batch 256, validation fraction 0.15, early stopping off
- explicit training seed 0 before model initialization, then a separate seeded
  minibatch RNG stream after model construction
- L ∈ {50, 200, 400, 800, 1152, 2000}; all six were freshly trained on H200

| L | target MSE | target R²/gene | recon MMD | raw gap closed | decoded gap closed |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.0601 | 0.041 | 0.0583 | -2.064 | -1.306 |
| 200 | 0.0446 | 0.082 | 0.0425 | -0.546 | -0.211 |
| 400 | 0.0263 | 0.162 | 0.0316 | -0.025 | 0.149 |
| 800 | 0.0098 | 0.358 | 0.0249 | 0.216 | **0.276** |
| 1152 | 0.0046 | 0.534 | 0.0238 | 0.221 | 0.264 |
| 2000 | **0.0018** | **0.722** | **0.0225** | **0.259** | 0.268 |

**Readout:** the L=50 bottleneck is causally harmful, not merely correlated with the
tax. Reconstruction improves monotonically through L=2000, while transport reaches its
useful plateau around L=800. Raw MMD gap closure and mean JS are best at L=2000; the
decoded gap-closure point estimate is highest at L=800, but L=800–2000 are close and
remain single-seed estimates. This supports L≈800–1152 as compressed candidates, not the
claim that they outperform L=2000 absolutely.

### D2b. Optimization grid and frozen-recipe decision (completed 2026-07-10)

`optimization_sweep.py` crossed the same six L values with five guarded recipes:
full-validation early stopping (`bestval`), dropout=0.1, AdamW, cosine+gradient clipping,
and a combined recipe. All used training seed 0 and the same hidden `[4000,4000]`.

Recipe selection was predeclared at L=800 on `frac_gap_closed_decoded`, with full-cloud
target reconstruction, raw gap closure, mean JS, and stability as guardrails:

| recipe @ L=800 | decoded gap | raw gap | target MSE | target R²/gene | mean JS |
|---|---:|---:|---:|---:|---:|
| baseline Adam | 0.276 | **0.216** | 0.0098 | 0.358 | 0.384 |
| bestval | 0.231 | 0.169 | **0.0095** | 0.363 | 0.390 |
| dropout | **0.343** | 0.061 | 0.0204 | 0.260 | **0.342** |
| AdamW | 0.271 | 0.200 | **0.0095** | **0.364** | 0.391 |
| cosine+clip | 0.203 | 0.150 | 0.0082 | 0.372 | 0.380 |
| combined | -0.078 | -0.416 | 0.0230 | 0.233 | 0.362 |

**Frozen winner: baseline seeded Adam (`lr=1e-4`, wd=0, no dropout).** Dropout wins the
normalized decoded fraction but more than doubles target MSE and sharply reduces raw gap
closure; it fails the representation/end-to-end guardrails. AdamW is effectively tied
without a useful gain. The round-2 baseline rows therefore already constitute the clean
post-selection compression sweep; no duplicate retraining is needed.

### D2c. One targeted architecture probe (completed 2026-07-10)

Because the winning deep L=G model still trailed the linear identity ceiling, one
shallower encoder/decoder was tested under the frozen baseline recipe:
`2000→4000→2000→4000→2000` (one hidden layer per side).

| L=G model | target MSE | target R²/gene | recon MMD | raw gap | decoded gap | mean JS |
|---|---:|---:|---:|---:|---:|---:|
| deep `[4000,4000]` | 0.00178 | 0.722 | 0.02246 | **0.259** | **0.268** | 0.3696 |
| shallow `[4000]` | **0.00066** | **0.879** | **0.02191** | 0.236 | 0.240 | 0.3699 |
| linear AE | 0.000002 | 0.987 | 0.02129 | 0.229 | 0.228 | **0.2724** |

The shallow change moves reconstruction much closer to the identity ceiling, confirming
depth/optimization as part of the tax, but it does not improve transport. Raw/PCA/linear
remain competitive controls. Nonlinear CellOT was deferred at this decision point, then
un-deferred as the controlled transport swap below.

### D2d. Round 1′ frozen-representation ICNN-OT ladder (in flight 2026-07-13)

Nonlinear CellOT is now un-deferred as a **transport-only swap** on the frozen
`G2000_scgen` cells. No AE is retrained. Seven explicit rungs are configured:
raw genes, full-rank PCA, linear AE L=G, shallow `[4000]` L=G, and frozen deep
`[4000,4000]` checkpoints at L={50,800,2000}. CellOT's ICNN recipe is fixed
across rungs (hidden `[64,64,64,64]`, lr=1e-4, batch=256, 250k iterations,
10 inner iterations, seed=0).

The pending/provenance table is
`ae_study/results/ot_ladder_g2000_scgen.csv`; it already carries the existing
mean-shift scores as immutable comparison columns. OT metric columns remain
blank until jobs finish. `./hub lps icnn-generate --round 1` validates sources
and prints the seven-job H100/H200 submission command; the hub does not submit.
Prediction and decoded references share the same frozen projector, with an
assertion that target reconstruction MMD equals the decoded-frame floor.

---

## 6. Phase D3 — Phase-5 properly: val curves + early-stop audit

Already partially wired (`val_fraction`, `early_stop_patience` in train.py +
`cell.py`). Finish the science:

1. Confirm `iterator.test` is same-distribution held-out train cells (not OOD target).
2. For each D1/D2 run, write `train_mse` and `val_mse` vs step to a sidecar.
3. Plot **(val − train) vs L** and vs step.
4. Policy: early-stop **on** for production sweeps only after identity passes;
   keep a no-early-stop twin for the identity rung.

Also fix the known footgun: final `logger.flush()` KeyError when the last step
lands on `cache_freq` (12 of 14 Phase-4 "failures"). Guard empty-store flush.

---

## 7. Phase D4 — Joint representation and transport ladder

For G=2000/scgen, compare fixed rungs through the same metric harness:
- `raw_shift` in gene space;
- PCA arithmetic at L=G;
- the trained linear AE at L=G;
- the production deep AE at L=50 and best-reconstruction deep AE at L=G.

Rank absolute end-to-end output on the common raw frame (`frac_gap_closed`,
`frac_r2_closed`, `mean_js`). Report `frac_gap_closed_decoded` separately as the
conditional transport result for each encoder. A high decoded fraction does not excuse
a poor reconstruction floor; a poor reconstruction floor does not erase evidence that
the shift helped relative to decoded no-transport.

---

## 8. File layout

```
ae_study/
  PLAN_recon_diagnostics.md   # this file
  train_dynamics.py           # D0: mine cache/scalars
  identity_ceiling.py         # D1a linear controls + D1b config gen
  controlled_latent_sweep.py  # D2 seeded fixed-recipe configs + summary
  optimization_sweep.py       # D2b latent × training-recipe grid + summary
  results/
    train_dynamics.csv
    identity_ceiling.csv      # recon metrics, tier=identity_ceiling
    controlled_latent_sweep_seed0.csv
    optimization_sweep_seed0.csv
```

Canvas: extend `ae-recon-vs-latent` with a "training dynamics" + "identity
ceiling" panel once D0/D1 land.

---

## 9. Execution order

1. **D0** train_dynamics (CPU) — formalize §1; update canvas.
2. **D1a** PCA/mean controls (CPU) — metric sanity, minutes.
3. **D1b** linear_ae @ L=G + deep_ae @ L=G (GPU) — the decisive experiment.
   Check in with user after these 2–4 runs.
4. **D3** harden val logging + flush bug (can overlap D1).
5. **D4** focused representation ladder — complete with explicit raw/decoded frames.
6. **D2** seeded controlled latent sweep — complete; useful transport begins near L=800,
   while reconstruction keeps improving through L=2000.
7. **D2b/D2c** optimization grid + shallow architecture probe — complete; baseline Adam
   remains frozen, and shallower depth improves reconstruction but not transport.
8. Next: repeat L∈{800,1152,2000} under the frozen baseline across training seeds.
   Only after that scorecard should nonlinear CellOT be reconsidered.

---

## 10. Risks / care

- Do not use a normalized decoded fraction alone to choose among encoders; pair it
  with the common raw endpoint and reconstruction guardrails.
- **Instability at huge width** (L≥3k with hidden=2L) — use lower lr / grad clip
  for those rungs; identity test at G=2000 is the cheap decisive case first.
- **Early stop off for identity** — otherwise we may never leave the mean-predictor
  basin.
- **β=0** keeps reg out of the loss; do not "fix" recon by turning on VAE KL
  during D1.
- **Never commit** without explicit ask.

---

## 11. One-line decision rule

> **Does an encoder preserve the cells well enough while improving the fixed downstream
> shift relative to raw and same-width linear controls?** Reconstruction and transport
> answer different parts of that question and are reported together.
