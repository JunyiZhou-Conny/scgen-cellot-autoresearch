# AE-study: encoder ladder, PCA ceiling, latent-dim sweep & overfitting control

> **Status: Phases 1–3 + Phase 4 (mostly) DONE; Phase 5 partial; see follow-on
> [`PLAN_recon_diagnostics.md`](PLAN_recon_diagnostics.md).** Scope lives in
> `scgen-cellot-autoresearch/ae_study/`, colocated with the autoresearch loop but **not
> part of it**. Named `ae_study/` to avoid collision with the existing `baselines.yaml`.
>
> **Purpose.** Ground the "AE is badly conditioned" hypothesis with measurements:
> (1) a controlled encoder ladder (identity → PCA → neural AE) all scored on the SAME
> metric protocol; (2) the PCA reconstruction ceiling per gene count; (3) an exhaustive
> latent-dim sweep measuring reconstruction AND transport vs bottleneck width; (4) a
> training pipeline that detects and controls overfitting (needed because Phase 4 grows
> parameters with the latent).
>
> **2026-07-10 update.** Phase-4 recon sidecar showed train MSE ≈ 0.08 / R² ≈ 0.18
> even at L≈G — so the next work is *not* another L-sweep for transport, but the
> identity-ceiling + training-dynamics diagnostics in `PLAN_recon_diagnostics.md`.

---

## 0. The metric-parity contract (the backbone — read first)

Every rung, both splits (`scgen`, `bunne_ood`), every gene count is scored by the SAME
`honest_metrics.compute_honest_metrics(pred, target, source, encode=, decode=)` used by the
96 neural runs, with **identical**: eval manifests, `random_state=0`, `ncells={30,50,80}`
(headline 80), 50 RBF gammas `np.logspace(1,-3,50)`. MMD is subsample/gamma-dependent, so
parity is only valid if these are byte-identical → guaranteed by reusing the module, never
reimplementing it.

Metrics obtained per rung:

| metric | rungs it applies to | frame |
|---|---|---|
| raw MMD (`mmd_model/floor/ceiling`, `frac_gap_closed`) | ALL (raw_shift, pca_arith, gaussian_ot, scGen) | raw |
| R² gap-closed (`frac_r2_closed`, `r2_identity/model/self`) | ALL (raw means, no encoder needed) | raw |
| `mean_js` | ALL | raw |
| decoded MMD (`mmd_ae_recon_floor`=AE tax, `frac_gap_closed_decoded`) | encoder rungs (pca_arith, gaussian_ot-in-PCA, scGen) | decoded |
| decoded R² (`frac_r2_closed_decoded`) | encoder rungs | decoded |

**RAW frame = the common ground for the whole ladder** (identity/linear/nonlinear encoders
all share it; it's where raw_shift already lives). **Decoded frame = bonus lens** for encoder
rungs, obtained for free by passing `encode=pca.transform, decode=pca.inverse_transform`.

All rows write to `ae_study/results/*.csv` using the **same columns as `experiments.csv`**
(new `tier` values below) so everything merges with the 96 neural runs and drops into the
future dashboard.

---

## 1. Shared infrastructure — `ae_study/harness.py` (build FIRST)

Single evaluation entry point every phase calls. Responsibilities:
- Resolve `ABLATION_ROOT`; load an arm h5ad + its eval manifests (reuse
  `run_one_experiment.ARM_H5AD`/`arm_manifest_names` + the gene-count arms `G{N}_{split}`).
- `evaluate_and_log(pred, encode, decode, meta) -> row`: call `honest_metrics`, flatten to a
  schema-compatible dict, append to the target CSV via `schema.append_row` (extend
  `schema.CSV_FIELDS` only if a genuinely new column is needed; prefer reuse).
- Provide the standard clouds: `source` (eval source manifest), `target` (eval target
  manifest), and `train_pool` (`adata[adata.obs.split=='train']`) for fitting.
- Deterministic: `random_state=0` everywhere.

**Acceptance:** re-scoring an existing `raw_shift` run through the harness reproduces its
`experiments.csv` numbers (MMD + R²) to within subsample noise. This is the parity proof.

---

## 2. Phase 1 — PCA ceiling & intrinsic dimension (`ae_study/pca_ceiling.py`)

Pure geometry, no prediction. CPU, seconds per gene count.
- For each (G ∈ {250,500,1000,2000,4000,6619}, split): fit truncated PCA on `train_pool`
  (train-only, matches the neural AE's pool — confirmed choice).
- Cumulative variance-explained curve; report `L@{70,80,90,95}%` + scree elbow (e.g. via
  the largest second-difference / Kneedle) → **candidate latent dims**.
- Also report PCA **reconstruction residual** vs L (= `sum(eigenvalues[L:])/sum(eigenvalues)`)
  — the linear reconstruction ceiling as a function of L.
- **Validation vs neural:** overlay neural AE tax(L=50) (from the 96 runs) against PCA
  residual at 50 comps and against `pca_arith` decoded tax at L=50 (Phase 2). Do they track?

Output: `results/pca_ceiling.csv` (G, split, `L@70/80/90/95`, elbow, residual curve) +
variance-explained plot. **Feeds the Phase 4 latent grid** (densify around L@90/95%).

---

## 3. Reconstruction sidecar — `ae_study/recon_sidecar.py`

Load a trained `cache/model.pt`, run the round-trip `x -> encode -> decode -> x_hat`
(**no shift**) on `train_pool`, `source`, `target` separately. Report per cloud:
- `recon_mse` — per-cell mean squared error (the AE's actual training objective),
- `recon_r2_pergene` — mean over genes of R²(`x_hat[:,g]`, `x[:,g]`),
- `recon_mmd_self` — self-recon MMD (equals `mmd_ae_recon_floor` on target).

Reporting train-vs-target separately gives the **capacity-vs-generalization split** directly.
Schema-compatible sidecar CSV; reusable by Phase 4 and retro-applied to the existing 96 AEs
(no retraining — just load each `model.pt`).

---

## 4. Phase 2 — PCA + vector arithmetic (`ae_study/linear_baselines.py::pca_arith`)

The scGen-paper `vec_arith_pca` baseline = a **linear autoencoder**.
- Fit `PCA(L)` on `train_pool`. `Δ = mean(T(LPS6_train)) − mean(T(unst_train))` in PCA space.
  `pred = inverse_transform(transform(source) + Δ)`.
- Route through harness with `encode=pca.transform, decode=pca.inverse_transform` → full raw
  **and** decoded MMD + R² automatically.
- Sweep `L ∈ {10,32,50,100,200, L@90%}` × both splits × 6 gene counts (~72 runs, CPU, seconds).
- **Correctness guards:** as L→G, decoded tax→0 and pca_arith→raw_shift.

`tier=linear_baseline`, `prediction=pca_arith`.

---

## 5. Phase 3 — Gaussian / Bures linear-OT map (`ae_study/linear_baselines.py::gaussian_ot`)

The affine OT map matching **mean AND covariance** (pca_arith is the mean-only special case):
`T(x) = m1 + A(x − m0)`, `A = Σ0^(−1/2)(Σ0^(1/2)Σ1Σ0^(1/2))^(1/2)Σ0^(−1/2)`.
- **Compute in PCA-reduced K-space** (K from Phase 1) for conditioning: Σ is K×K, cheap.
- **Shrinkage** `Σ ← (1−α)Σ + α(trΣ/K)I` (α small, e.g. 0.05–0.1) to guarantee invertible
  matrix roots (symmetric eigendecomposition).
- Encoder rung (PCA) → gets decoded frame; **shares the exact decoded floor with pca_arith at
  the same K** → clean nested test: "does modeling covariance beat a pure mean-shift, encoder
  held fixed?"
- Optional pure-gene-space Bures at small G (250/500) as a cross-check.
- Sweep K over Phase-1 candidates × both splits × all gene counts.

`tier=linear_baseline`, `prediction=gaussian_ot`.

---

## 6. Phase 4 — Exhaustive latent-dim sweep (GPU retraining) — `ae_study/latent_sweep.py`

The direct test of "is the bottleneck bounded by the PCA-95% ceiling?" — sweep the bottleneck,
measure where reconstruction actually saturates, overlay the PCA curve.

**Scope:** G ∈ {6619 (primary), 2000 (shape-check that it's not 6619-specific)}, both splits.
Everything else frozen (`beta=0`, `dropout=0`, `lr`, `batch_size`, `random_state=0`).

**No fake bottleneck (critical):** the neck must always be the latent, not the hidden layer.
Scale hidden as a fixed 2:1 funnel: `hidden = [max(512, 2L), max(512, 2L)]`. This holds the
architecture *family* constant while the latent is always the tightest point. Consequence:
params grow with L → the expensive high-L tail may be capped (e.g. stop at L≈2048–3072) if
fairshare is tight, and **overfitting becomes possible → Phase 5 is mandatory here.**

**Latent grid (log-spaced, ~24 pts):** 1,2,4,8,16,24,32,48,64,96,128,192,256,384,512,768,
1024,1536,2048,3072,4096,5120,6619 — then +4 dense points bracketing PCA L@90/95% from Phase 1.
~24 latent × 2 splits × 2 gene counts ≈ **~96 GPU runs** (use the existing
`submit_manifest_gpu.sh`, `gpu_requeue`, `%8`). Re-run L∈{32,50,100} within THIS architecture
(scaled hidden) so all points sit on one consistent curve, not mixed architectures.

**Per run:** train AE → recon_sidecar (reconstruction curve) → harness on the transported
prediction (task curve). Both written schema-compatibly. `tier=latent_sweep`.

**Deliverable — two-panel figure per split (shared log-x = latent_dim):**
- Panel A (reconstruction): `recon_mse`, `recon_r2_pergene`, self-recon MMD vs L; **PCA
  residual curve overlaid**; vertical markers at PCA L@{90,95}%.
- Panel B (task): model MMD, decoded floor, `frac_gap_closed_decoded`, raw `frac_gap_closed`
  vs L; `raw_shift` horizontal reference.

**Three scientific readouts:**
1. Does AE `recon_mse` flatten at ~PCA-95% dim? → validates/refutes the ceiling belief.
2. Interior task optimum: does `frac_gap_closed_decoded` peak at an intermediate L (recon
   improves with L, but latent transport gets harder)? → the task-optimal latent.
3. Reconstruction-optimal L vs task-optimal L = the core AE-latent-OT tension, measured.

---

## 7. Phase 5 — Overfitting detection & early stopping (training-pipeline work)

**Why now:** Phase 4 grows parameters with L, so large-L AEs can overfit. Current trainer
(`train_auto_encoder`) already keeps the best-eval checkpoint (`model.pt` on improved eval
loss) but (a) runs the full `n_iters` regardless, and (b) evaluates on `iterator.test` if it
exists **else on `iterator.train`** — so without a proper same-distribution validation split,
"eval loss" cannot see overfitting.

**Additive, guarded changes (do NOT alter the 96-run science; gate behind a config flag):**
1. **Validation split.** Carve a held-out validation subset (~10–15%) from `split=='train'`,
   disjoint from both the train-fit cells and the `ood`/target eval cells. This is the
   same-distribution held-out set reconstruction overfitting needs. Implement as a
   `datasplit` option or a precomputed `val` label in the arm builder (`02b_prepare_hvg_arms.py`).
2. **Log train-recon vs val-recon MSE** at every `eval_freq` (the trainer already breaks out
   MSE comps — extend to log both pools). Overfitting signature = val MSE rises while train
   MSE keeps falling; the **gap (val − train)** is the overfitting magnitude.
3. **Early stopping with patience.** Stop if val loss hasn't improved for P eval windows
   (e.g. P=10); keep the best-val checkpoint (already saved). Saves compute AND prevents
   shipping an overfit checkpoint. Config: `training.early_stop_patience`, `training.min_delta`.
4. **Phase-4 deliverable curve:** plot **(val − train reconstruction gap) vs latent_dim**.
   This flags the L at which overfitting begins — an independent upper bound on the useful
   latent range, complementary to the bottleneck argument.

**On the "50k is enough" prior:** the saturation findings say reconstruction loss plateaus
early — but that was measured WITHOUT a held-out val set at the small (L≤100) architectures.
At large L (Phase 4) this must be re-checked with the val curve; early stopping makes the
`n_iters` choice self-correcting rather than a fixed guess.

---

## 8. Phase 6 — Merged comparison (`ae_study/ladder_compare.py` + canvas)

Merge `pca_ceiling.csv` + `linear_baselines.csv` + `latent_sweep.csv` + recon sidecars +
the 96 neural runs from `experiments.csv`. Produce:
1. **Ladder on the common raw frame** per (G, split): raw_shift vs pca_arith(best L) vs
   gaussian_ot vs scGen — `frac_gap_closed`, `frac_r2_closed`, `mean_js`.
2. **Tax vs L**: PCA decoded tax vs neural AE tax across latent dims (Phase 1 validation).
3. **Reconstruction vs transport optimum** (Phase 4 readout 3).
4. **Overfitting onset** (val−train gap vs L, Phase 5).
Deliver as an updated canvas + the CSVs.

---

## 9. File layout

```
scgen-cellot-autoresearch/ae_study/
  PLAN.md                 # this file
  harness.py              # §1 metric-parity entry point (build first)
  pca_ceiling.py          # §2 Phase 1
  recon_sidecar.py        # §3 reconstruction quality from a trained model.pt
  linear_baselines.py     # §4 pca_arith + §5 gaussian_ot
  latent_sweep.py         # §6 Phase 4 config-gen + GPU manifest
  ladder_compare.py       # §8 merge + plots
  results/
    pca_ceiling.csv
    linear_baselines.csv  # experiments.csv-schema, tier=linear_baseline
    latent_sweep.csv      # experiments.csv-schema, tier=latent_sweep
    recon_sidecar.csv
```
Training-pipeline changes for §7 land in `ABLATION_ROOT/cellot/cellot/train/train.py`
(+ arm builder for the val split), guarded by config flags.

---

## 10. Execution order & resource notes

1. **harness.py** (parity proof) — blocks everything.
2. **Phase 1** (CPU, minutes) — gives latent candidates; check in with user after this.
3. **recon_sidecar** + retro-apply to the 96 AEs (CPU) — immediate reconstruction curves, no
   retraining.
4. **Phase 2** (CPU) → **Phase 3** (CPU). Linear ladder complete, GPU-free.
5. **Phase 5** pipeline changes (val split + early stop) — prerequisite for Phase 4 at large L.
6. **Phase 4** (GPU, ~96 runs, `gpu_requeue`) — the exhaustive sweep, with overfitting curves.
7. **Phase 6** merge + canvas.

Phases 1–3 (CPU/PCA) can run in parallel with Phase 5 pipeline work; Phase 4 depends on both.

## 11. Risks / care
- **Fake-bottleneck trap** → scaled hidden (§6). The single most important pitfall.
- **MMD parity** → reuse `honest_metrics` + same manifests/ncells/gammas; touch no knobs (§0).
- **Decoded frame undefined** for gene-space rungs (raw_shift, pure-gene gaussian_ot) and at
  extreme L → `honest_metrics` returns NaN + a note; raw frame + recon MSE stay defined, so
  no curve goes fully blind.
- **High-G/high-L cost & conditioning** → PCA-space + shrinkage (§5); cap latent tail (§6).
- **Overfitting at large L** → Phase 5 val curve + early stopping (§7).
- **Never commit** without explicit ask (repo hard rule).
```
