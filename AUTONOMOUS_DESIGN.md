# Autonomous research system — design

> Status: **partially implemented** (Phase 0 metrics + Phase 1 closed loop + L2/L3
> scaffolding landed and self-tested offline June 2026; see §10 Implementation Status).
> This document plans the evolution of `scgen-cellot-autoresearch` from a fixed
> grid/ladder search into a genuinely autonomous research system that reasons about
> state and decides next steps without human intervention. It is grounded in two code
> audits: a hyperparameter-plumbing trace and a metric-feasibility trace (§7 Findings).
>
> Operational truth still lives in `AGENT_PLAN.md` / `program.md`. The new modules below
> are additive (they do not alter the existing tier ladder) and are guarded so they
> cannot lose a run's primary metrics.

---

## 1. Goal & success criteria

**Goal.** Given a research question and a safe sandbox, the system runs the full
research cycle on its own:

> observe state → form/refine hypotheses → design the next experiment → run it →
> interpret honestly → repeat → know when to stop / pivot.

It must stay as trustworthy and auditable as today's fixed ladder.

**Success criteria.**
1. Proposes experiments **not pre-listed** in `baselines.yaml`, each justified by prior results.
2. Every autonomous decision is **logged with its rationale** (extends `insights.md`).
3. Never violates the existing hard rules: fairshare discipline, cluster-citizen budget,
   "infra may be tuned, science may not."
4. Claims clear the **same bar a human's would**: seed-sweep confirmation + the decoded
   north-star metric, not raw R².
5. A human can audit the trajectory afterward and agree with the reasoning.

**Non-goal (for now).** The agent does **not** write new training/model code (L4). It
explores a parameterized space and triggers data builds; it does not invent new
algorithms. That is a later, higher-risk phase.

---

## 2. Autonomy ladder (where we are → where we want to be)

| Level | Description | Brain | Status |
|-------|-------------|-------|--------|
| **L0** | Grid/ladder over a human-enumerated list | none (hardcoded) | **current** |
| **L1** | Adaptive loop: act on `reflect.py` follow-ups (wire `--explore`) | rules | Phase 1 |
| **L2** | Optimizer/bandit over a parameterized space, targeting the north-star | optimizer | Phase 2 |
| **L3** | LLM research director: reads state, forms hypotheses, proposes experiments | LLM | Phase 3 |
| **L4** | Open-ended: invents new knobs/metrics/code | LLM + codegen | out of scope |

Target = **L3 built on top of an L1/L2 substrate.** An LLM director without a
deterministic substrate flails; with one, the LLM proposes *strategy* while the
substrate handles *local search* and *safe execution*.

---

## 3. Core architecture: separate BRAIN from SUBSTRATE

The single most important decision. The existing pipeline (orchestrator → SLURM →
`run_one_experiment` → `reflect` → `findings.json`) is an excellent **execution
substrate**. We keep it almost unchanged and only add a **brain** plus a clean
contract between them. This isolates the novel/risky part and preserves the safety
properties we already trust.

```
BRAIN (new, swappable)                 SUBSTRATE (exists today)
  observe state  ───────────────►  get_state()
  assess beliefs                        │
  propose(config, hypothesis) ───►  validate()  ── guardrails (THE safety boundary)
  decide(stop|pivot|confirm)            │
        ▲                           run_and_reflect()  → experiments.csv, findings.json
        └───────────── beliefs ◄───  reflect.py
```

The brain **never** calls SLURM directly. It emits intent; everything flows through
`validate()`. That is the analogue of today's "the hub never auto-submits" rule.

### 3.1 The brain↔substrate contract (`policy.py` + a thin API)

| Function | Purpose | Backed by |
|----------|---------|-----------|
| `get_state()` | full history + beliefs + budget | `experiments.csv` + `findings.json` + `sshare` |
| `validate(config)` | guardrail check before any run | new `policy.py` |
| `propose(config, hypothesis, rationale)` | queue ONE experiment + its justification | `configs/generated/*.json` + proposal log |
| `run_and_reflect(config)` | submit → wait → grade | existing `orchestrator` + `reflect` |
| `query(filter)` | targeted lookups | `schema.read_rows()` |

`validate()` enforces: within fairshare budget; config is runnable (see §7 plumbing);
respects one-delta-or-attributable (see §5); never touches eval/science code.

---

## 4. A2 — The LLM director: *how* and *when* it reasons

**Principle: episodic, not continuous.** The LLM reasons at *decision points*; the
cheap deterministic substrate executes between them. A handful of LLM calls per day,
operating at the level of *strategy* — not one call per experiment.

### 4.1 Manner / platform

The director assembles a **structured state snapshot** — the experiment table, current
beliefs (`findings.json`), open questions, remaining budget, and the science framing
(`docs/conceptual_framework.md`, `priorities.md`) — and hands it to an LLM with a
**tool/function-calling API** (`propose`, `query`, `decide`). The LLM returns either a
batch of proposed experiments *with attached hypotheses*, or a strategic decision. It
writes its reasoning to `insights.md` (audit trail).

### 4.2 When it steps in (trigger cadence)

| Trigger | What the director reasons about |
|---------|--------------------------------|
| **Episode boundary** (a batch finishes + `reflect.py` writes findings) | "What did I learn? What is the most informative next experiment?" |
| **Anomaly** (replication drift, high seed variance) | "Bug, noise, or real surprise? Investigate or discount?" |
| **Plateau** (info-gain below threshold over K experiments) | "Lever exhausted? Pivot region or knob?" |
| **Budget checkpoint** (every N core-hours) | "Re-prioritize given remaining fairshare." |

It does **not** reason on every experiment (expensive, noisy, unnecessary). Episodic
reasoning also makes the LLM cheap and removes the need for constant connectivity
(see §6).

### 4.3 Why the LLM is mandatory (not a nicety)

Once the objective is the honest multi-dimensional metric set (§5 D2+), "did it
improve?" stops being scalar. A knob can improve decoded-MMD gap-closed while hurting
`frac_r2_closed`, or help globally while hurting markers under OOD. A scalar optimizer
collapses that and loses the science; a reasoner can say *"this trades global
distributional fit for marker accuracy — right under OOD, wrong under scGen."* The
metric choice forces the brain choice. The reasoning genuinely propagates through the
design.

---

## 5. The four design decisions (resolved)

### B2 — Parameterized space as a *reasoned artifact* (two cost tiers)

The audit confirmed the space has **two cost tiers**:

- **Tier-1 (runtime, cheap)** — vary freely per run: `latent_dim`, `hidden_units`
  (width *and* depth), `beta` (β>0 → VAE, needs `cellot_vae.patch`), `dropout`,
  `n_iters`, `eval_freq`, `prediction` (`transport_scgen` | `fig5_arithmetic`), and —
  **once exposed** — `lr`, `weight_decay`, `batch_size`, scheduler knobs (all currently
  hardcoded in `write_train_config`, see §7).
- **Tier-2 (data-build, expensive)** — requires regenerating an arm h5ad in the
  ablation repo: **gene count / HVG set**, **split definition**, **`split_seed`** (the
  latter is currently a stub — see §7 bug).

Each space dimension carries: `range/values`, `cost_tier`, and a **`rationale`/
`hypothesis`** field the director reads and extends. That is what makes exploration
*reasoned* rather than Cartesian.

**Worked example — why `n_genes = 500` is "outside the box".** Today only `6619`
(full ortholog) and `1k` HVG arms exist; gene count is hardcoded
(`02_prepare_data.py`, `n_top_genes=1000`). Going to 500 is a *data-build + hypothesis*,
not a config edit. The director's reasoning would be:

> "Under OOD, 1k HVG beat 6619 on every metric (D > C). Hypothesis: is the benefit
> monotonic? At 500 genes, do marker metrics keep improving (signal concentration)
> while global R² falls (less transcriptome modeled)? That tests whether there is an
> **optimal gene count** under OOD — a coverage/variance tradeoff — vs. 'fewer is always
> better.' Worth one data build + a paired run + seed confirmation."

So a Tier-2 move is gated by: (a) a stated hypothesis, (b) a data-build step, (c) a
confirmation run. A grid cannot do this; a reasoner can.

### C2 — Explore-then-confirm attribution (keeps the one-delta standard)

Golden rule #1 is "exactly one delta." An autonomous searcher will want to move several
knobs at once. Resolution: **two-phase**.

- **Explore** runs may be multi-delta (fast scanning of the space).
- A finding only enters `intuitions.md` **as a claim** after a **one-delta confirmation
  run + seed sweep** (`seed_std_max`). Until then it is a "lead," not a "result."

This lets the agent be creative *and* keep clean causal attribution.

### D2+ — The honest metric set (the keystone)

Raw `r2_all` / `r_50/100` are uninterpretable in isolation. The honest question is
always: **of the gap between source and target, what fraction did the model close?**

```
frac_gap_closed = (d(control,treated) − d(pred,treated)) / (d(control,treated) − floor)
```

computed for multiple distances and in **two frames**:

| Metric | Distance | Frame | Role |
|--------|----------|-------|------|
| `frac_gap_closed_decoded` | MMD | gene space (AE-decoded refs) | **north-star** |
| `frac_gap_closed_latent` (encoded) | MMD | AE latent | diagnostic (where the model operates) |
| `frac_r2_closed` / `frac_r2_closed_decoded` | 1−R² of means | gene space | guardrail — "did the mean come out right?" |
| `mean_js` | per-gene Jensen-Shannon | gene space | KL-style guardrail |
| `r2_all`, `r_50/100`, raw `frac_gap_closed` | — | raw | diagnostics only; **never** rank on these |

**Why decoded is the north-star (AE round-trip tax).** Decoded predictions vs. raw
targets make the model pay an AE-reconstruction tax that raw floor/ceiling do not,
which can drive raw `frac_gap_closed` negative even when transport works. Measuring all
references in decoded space (`MMD(decode(encode(treated)), treated)` as floor,
`MMD(decode(encode(control)), treated)` as ceiling) removes the artifact (e.g. m1 v08:
decoded ≈ 0.91 vs raw ≈ −0.13). This matches `AGENTS.md` / `conceptual_framework.md` §5.9.

**Consequence (intended, not a bug):** "did it improve?" becomes genuinely
multi-objective. That is the honest representation of what a parameter does — and the
reason the L3 reasoner is required.

### E2 + persistence — see §6.

---

## 6. Persistence: keep the cluster running without the Mac

**Key fact:** Cursor is just an SSH editor. SLURM jobs are **independent** of Cursor and
your Mac — once `sbatch`'d they run regardless of laptop/network state. Closing the
laptop does **not** kill them. `run_driver.sbatch` already runs the loop *as* a 3-day
cluster job.

- **L1/L2 (deterministic brain): persistence already solved.** A rules/optimizer
  director runs as a SLURM driver job — fully autonomous, laptop-independent, today.
  Strong reason to build L1/L2 first.
- **L3 (LLM director): only wrinkle is network for API calls.** FASRC compute nodes are
  typically firewalled (no outbound); login nodes have outbound. Solution = the
  **agenda-checkpoint pattern**:

```
LLM director (brief, episodic) ──writes──► research_agenda.json (next K experiments + rules)
                                                  │ executed by
                                                  ▼
              SLURM driver job (cheap, always-on, NO network) ──results──► findings.json
                                                  │
              director wakes at next episode boundary ◄──────────────────┘
```

The substrate executes the last agenda for hours without the brain. The LLM needs only
**brief, occasional** connectivity (a few minutes every few hours) — phone hotspot, a
brief Mac wake, or a login-node cron all suffice. **Graceful degradation:** if the LLM
is unreachable, the substrate keeps executing the last agenda — never idle, never
unsafe; it just gets no *new* strategy until reconnect.

Director hosting options (decide later): (a) login-node `tmux` + agenda checkpointing
(survives disconnect; mitigates periodic login reboots), (b) a **local open-weights
reasoner on a GPU node** (zero external network, fits the offline ethos, episodic so
cheap), (c) brief Mac-side/cron invocation when online.

---

## 7. Findings from the two code audits (the feasibility ground)

### 7.1 Hyperparameter plumbing

- **Reach training today:** `latent_dim`, `hidden_units`, `beta`, `dropout`, `n_iters`,
  `eval_freq`.
- **Data-build, not runtime:** `split`, `gene_space` (select prebuilt arms A/B/C/D);
  gene count hardcoded at 1000 HVG / 6619 ortholog.
- **Hardcoded but CellOT-supported (easy to expose):** `lr` (0.001), `weight_decay`
  (1e-5), `batch_size` (256), scheduler `gamma`/`step_size`, `cache_freq`, network depth
  via longer `hidden_units`.
- **Bugs / stubs to fix:**
  1. **`split_seed` is not wired** — tier4's seed sweep currently reuses the same arm
     (Bunne OOD split uses `random_state=0` hardcoded in `02_prepare_data.py`). Seed
     sweeps are meaningless until this is fixed (a Tier-2 data-build parameter).
  2. **`device` is cosmetic** — written to YAML, never read by CellOT (CPU-only).
  3. **`gene_space` silent fallback** — any non-`6619` value maps to the `1k` arm
     (typos select B/D instead of erroring). `validate()` should reject unknown values.

### 7.2 Honest metrics — feasible inline, no new HPC infra

All four target families (MMD, encoded gap-closed, decoded gap-closed, frac_r2_closed +
`mean_js`) are **computable inline in `run_one_experiment.py`** after predict. The AE
encoder/decoder is already loaded (`cache/model.pt`); `cellot_predict.encode_numpy` /
`decode_numpy` exist; `transport_scgen(..., decode=False)` gives latent predictions.

Blockers (all small):
1. Ablation CellOT lacks `compute_mmd_two_sample` and `compute_marginal_divergence` —
   **port** them from `cellot/cellot_gpu/cellot/losses/{mmd,divergence}.py` (or add the
   GPU repo to `PYTHONPATH`).
2. No latent predict pass — add one forward pass.
3. Gap-closed fields not persisted — extend `metrics.json`, `schema.CSV_FIELDS`,
   `experiments.csv`.

Note: ablation eval cells (rat unst→target within holdout) differ from the main repo's
mouse→human IMPACT v08 eval — the **machinery** ports cleanly but **absolute numbers are
not comparable** to `./hub scorecard`. Re-measure reference arms A–D under the new
metrics before trusting deltas.

---

## 8. Phased implementation plan

Each phase is independently useful and de-risks the next.

### Phase 0 — Fixes & honesty (foundation)
- Fix `split_seed` wiring (make OOD split honor the seed → real seed sweeps).
- Reject unknown `gene_space` in `validate()`; drop/flag the dead `device` field.
- **Port honest metrics** (MMD floor/ceiling, decoded + encoded gap-closed,
  `frac_r2_closed[_decoded]`, `mean_js`) into `run_one_experiment.py`; add columns to
  the CSV schema; re-measure arms A–D.
- *Outcome:* every run reports the north-star; the objective is now honest.

### Phase 1 — Close the loop (L1)
- Implement the dead `--explore` flag: convert `reflect.py` `follow_ups` into validated
  runnable configs via `propose()` + `validate()` (`policy.py`).
- *Outcome:* the system self-extends in a bounded way; propose→run→reflect→propose
  proven end-to-end; runs laptop-independently as a SLURM driver job.

### Phase 2 — Parameterized adaptive search (L2)
- Define `space.yaml` (Tier-1/Tier-2 dims + cost + hypothesis fields).
- Add a proposer (bandit / Bayesian opt) targeting `frac_gap_closed_decoded` with
  seed-sweep confirmation (C2 explore→confirm).
- *Outcome:* genuine search over novel values (incl. triggering Tier-2 data builds),
  attribution preserved.

### Phase 3 — LLM research director (L3)
- Add `director.py`: state snapshot in → tool calls out (`propose`, `query`, `decide`).
- Episodic triggers (§4.2); agenda-checkpoint persistence (§6); rationale logged to
  `insights.md`.
- *Outcome:* the autonomous researcher — reasons about stage and next steps without a
  human, bounded by Phases 0–2 guardrails.

---

## 9. Open decisions for the human

1. **Director hosting** (§6): login-node tmux vs. local open-weights GPU reasoner vs.
   intermittent Mac/cron. (Recommendation: agenda-checkpoint makes any of them viable;
   start with login-node tmux, evaluate local model later.)
2. **How aggressive is Tier-2 autonomy?** May the director trigger data builds
   (new gene counts, new seeds) on its own, or only propose them for human approval?
3. **Objective weighting** when the multi-objective metrics disagree — let the LLM
   arbitrate per-split, or impose a fixed lexicographic order (north-star → guardrails)?
4. **Re-baselining** — re-measure A–D under the honest metrics before or after Phase 1?

---

---

## 10. Implementation status (what is built vs pending)

Built and **self-tested offline** (no cluster, synthetic data) June 2026:

| Module | Role | Status | Self-test |
|--------|------|--------|-----------|
| `honest_metrics.py` | Vendored MMD + per-gene JS + gap-closed (raw/decoded/encoded) + frac_r2_closed; north-star = `frac_gap_closed_decoded` | **done** | PASS (GOOD model closes ~0.99 of gap, NULL ~0.0) |
| `schema.py` (+cols) | Honest metric columns added; existing CSV auto-migrated | **done** | migrated 4 rows -> 33 cols |
| `run_one_experiment.py` | Computes honest metrics inline after predict (guarded; AE encode/decode reused) | **done** | parses; cluster run pending |
| `space.yaml` | Two-tier parameterized space (runtime vs data_build) + per-dim hypotheses + objective + confirmation discipline | **done** | — |
| `policy.py` | `validate()` safety boundary (bounds, cost tiers, budget, one-delta claims) + `is_win()` multi-objective rule | **done** | PASS (rejects out-of-space + gene_space bug; is_win catches guardrail crash) |
| `proposer.py` | L2 adaptive one-delta frontier search around current best | **done** | PASS (centers on best, skips tried, all validate) |
| `explore.py` + `slurm/submit_manifest.sh` | L1 closed loop: proposer + follow-ups -> validated manifest -> capped array | **done** | PASS (dry); cluster submit pending |
| `autoresearch.py --explore` | Wires the dead flag to `explore_phase()` (was a no-op) | **done** | imports OK |
| `director.py` | L3 scaffold: state snapshot, episodic triggers, agenda-checkpoint, pluggable `RuleReasoner`/`LLMReasoner` | **done (scaffold)** | PASS (plateau trigger, rule agenda, LLM fallback + JSON parse) |

**Pending (need the cluster / a validated data build / an LLM client):**
- Cluster validation: run `tier0_smoke` then one `--explore` round end-to-end; confirm
  honest-metric columns populate in `experiments.csv` and re-baseline arms A–D.
- `split_seed` data-build wiring in `ABLATION_ROOT/scripts/02_prepare_data.py` (Phase 0
  bug; needs data regen to validate) — until then OOD seed sweeps are stubs.
- Expose `lr`/`batch_size`/scheduler in `write_train_config` for the full Tier-1 space.
- `n_genes` data builds (e.g. 500) — parameterize `02_prepare_data.py` + register arms.
- Wire a real LLM client via `director.set_llm_policy(fn)` for true L3 (offline GPU model
  or login-node API per §6); the loop already runs autonomously on `RuleReasoner` today.

**How to drive it (once on the cluster, env set):**
```bash
python honest_metrics.py            # verify metric math (offline)
python policy.py && python proposer.py --selftest && python director.py --selftest
python proposer.py --k 5            # preview the adaptive frontier from current results
python explore.py --dry-run --k 5   # preview the L1 submit chain (never auto-submits)
python director.py --plan-only      # one reasoning episode -> results/research_agenda.json
python autoresearch.py --loop --explore   # full ladder, then adaptive exploration
```

---

---

## 11. Running the loop WITHOUT a human (autonomy hosting)

The execution loop (SLURM jobs) is already Mac-independent. The *reasoning* loop is the
part that used to require a human prompting in Cursor. It is now a self-triggering driver
(`director.py run()`), budget-aware (`space.yaml max_experiments_total`) and self-terminating
when the frontier empties.

**Verified (2026-06-23):** FASRC **serial_requeue compute nodes have outbound HTTPS**
(reached `api.anthropic.com` directly from job on `holy7c02408`, no proxy). So **both**
reasoners run as a SLURM job — no login node needed:

| Host | Reasoner | Mac-independent | How |
|------|----------|-----------------|-----|
| **SLURM driver job** | `rule` (deterministic proposer) | ✅ fully (requeue-safe 3-day) | `sbatch slurm/run_director.sbatch` |
| **SLURM driver job** | `llm` (Claude brain, calls API from the compute node) | ✅ fully (requeue-safe 3-day) | `AR_REASONER=llm sbatch slurm/run_director.sbatch` (export Claude creds first; `--export=ALL` propagates them) |

(`api.cursor.sh` did not respond, so we use the direct Anthropic/OpenAI API, not the
Cursor SDK.) A login-node tmux run still works but is no longer necessary.

**Cost guard:** `llm_client.py` logs every call's tokens + est. cost to
`results/logs/llm_usage.jsonl` and enforces `LLM_COST_CEILING_USD` (default $25); once hit
it raises → `LLMReasoner` falls back to `RuleReasoner`. ~$0.05/episode on Sonnet; episodes
are gated behind hours-long experiment waits, so a multi-day run is ~$1–3.

**The agenda-checkpoint split:** the LLM episode (login node, brief, needs network) writes
`results/research_agenda.json`; the heavy training runs as SLURM arrays (no network). If the
LLM is unreachable, `LLMReasoner` transparently falls back to `RuleReasoner` — the loop never
stalls.

**Components (all built + self-tested offline):**
- `llm_client.py` — stdlib-only adapter (anthropic|openai via env `LLM_PROVIDER`+key);
  `make_policy()` returns None when unconfigured → rule fallback.
- `director.py run()` — persistent loop: snapshot → triggers → propose → validate → submit →
  wait → repeat; `_wire_llm()` auto-binds the client; heartbeat logging; budget stop.
- `slurm/run_director.sbatch` — requeue-safe 3-day driver job (rule reasoner).

**The human becomes an async reviewer:** open Cursor whenever, read `results/insights.md` +
`results/intuitions.md`, and (optionally) drop a steering note the next episode reads. The
loop does not stop when the laptop closes. Honest limit: autonomous quality < the
human-in-loop conversation; the guardrails (`policy.validate`, `is_win`, seed-confirmation)
make unattended running *safe*, not *as insightful* — periodic human steering still matters.

**Launch recipes:**
```bash
# Fully autonomous, no LLM, Mac-independent (today):
export ABLATION_ROOT=/n/holylabs/.../scgen-cellot-ablation
sbatch slurm/run_director.sbatch

# LLM (Claude) brain as a SLURM job — compute nodes have outbound HTTPS:
export ABLATION_ROOT=... LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... LLM_MODEL=<sonnet-id>
export LLM_COST_CEILING_USD=10 AR_REASONER=llm AR_K=2 AR_MAX_EPISODES=3
sbatch slurm/run_director.sbatch

# Preview the brain (1 real API call ~$0.05, submits ZERO jobs):
source "$ABLATION_ROOT/cellot/.venv/bin/activate"
python director.py --reasoner llm --dry-run --k 2
```

---

_Source audits: hyperparameter plumbing trace + metric-feasibility trace (June 2026).
Phase 0 + Phase 1 + L2/L3 implemented and self-tested offline; autonomy hosting (§11) built
and dry-tested. Live LLM-brain run needs an API key + login-node tmux; live sweep gated on
fairshare budget._
