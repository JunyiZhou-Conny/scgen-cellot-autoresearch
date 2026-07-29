#!/usr/bin/env python3
"""Phase 6 (PLAN.md §8): merge the encoder-ladder results into comparison tables.

Merges, on the shared metric-parity protocol:
  - neural scGen runs   : experiments.csv (tier=auto_genecount, the 96 runs)
  - linear baselines    : ae_study/results/ae_study.csv (pca_arith, gaussian_ot)
  - PCA ceiling         : ae_study/results/pca_ceiling.csv (Phase 1)
  - reconstruction      : ae_study/results/recon_sidecar.csv (Phase 3)
  - latent sweep        : ae_study/results/latent_sweep.csv (Phase 4, if present)

Produces stdout tables + a tidy merged CSV (results/ladder_merged.csv):
  1. Raw-frame ladder per (gene,split): raw_shift vs pca_arith(best) vs gaussian_ot(best)
     vs scGen(baseline) on frac_gap_closed, frac_r2_closed, mean_js (the common ground).
  2. AE tax vs L: PCA residual (Phase 1) vs neural AE tax (recon self-MMD) across L.
  3. Reconstruction split: train vs target recon MSE per (gene,split) (capacity vs generalization).
  4. Focused G=2000/scgen representation ladder with explicit provenance and pending rungs.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

AE_STUDY_DIR = Path(__file__).resolve().parent
AUTO_ROOT = AE_STUDY_DIR.parent
for p in (str(AE_STUDY_DIR), str(AUTO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import schema  # noqa: E402

RESULTS = AE_STUDY_DIR / "results"
FOCUSED_FIELDS = [
    "representation", "variant", "status", "transport_exp_id", "recon_exp_id",
    "latent_dim", "recon_train_mse", "recon_train_r2_pergene",
    "recon_target_mse", "recon_target_r2_pergene", "recon_target_mmd_self",
    "frac_gap_closed", "frac_r2_closed", "frac_gap_closed_decoded",
    "frac_r2_closed_decoded", "mean_js", "headline_ncells",
    "transport_source", "recon_source", "notes",
]


def focused_out_path(genes: int) -> Path:
    return RESULTS / f"representation_ladder_g{genes}_scgen.csv"


def controlled_tier(genes: int) -> str:
    if genes == 2000:
        return "controlled_latent_sweep_seed0"
    return f"controlled_latent_sweep_seed0_g{genes}"


def architecture_tier(genes: int) -> str:
    if genes == 2000:
        return "architecture_probe_seed0"
    return f"architecture_probe_seed0_g{genes}"


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_csv(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def raw_frame_ladder():
    """Table 1: the common raw-frame comparison across the ladder."""
    neural = [r for r in schema.read_rows()
              if r["tier"] == "auto_genecount" and r["status"] == "ok"]
    linear = load_csv(RESULTS / "ae_study.csv")

    genes = [250, 500, 1000, 2000, 4000, 6619]
    splits = ["scgen", "bunne_ood"]

    def best(rows, key="frac_gap_closed"):
        vals = [(r, _f(r.get(key))) for r in rows]
        vals = [(r, v) for r, v in vals if v is not None]
        return max(vals, key=lambda t: t[1])[0] if vals else None

    print("\n=== TABLE 1: raw-frame ladder (frac_gap_closed / frac_r2_closed / mean_js) ===")
    print("higher frac_gap_closed & frac_r2_closed better; lower mean_js better\n")
    hdr = f"{'gene':>5} {'split':>10} {'rung':>14} {'raw_fgc':>9} {'fr2':>8} {'mean_js':>8} {'L':>5}"
    print(hdr)
    print("-" * len(hdr))
    for g in genes:
        for s in splits:
            rungs = []
            # raw_shift (neural table)
            rs = [r for r in neural if int(r["gene_space"]) == g and r["split"] == s
                  and r["prediction"] == "raw_shift"]
            if rs:
                rungs.append(("raw_shift", rs[0], ""))
            # scGen baseline (neural, delta_field empty)
            sg = [r for r in neural if int(r["gene_space"]) == g and r["split"] == s
                  and r["prediction"] == "transport_scgen" and r["delta_field"] == ""]
            if sg:
                rungs.append(("scGen(base)", sg[0], sg[0]["latent_dim"]))
            # pca_arith best (linear table)
            pa = [r for r in linear if int(r["gene_space"]) == g and r["split"] == s
                  and r["prediction"] == "pca_arith"]
            bpa = best(pa)
            if bpa:
                rungs.append(("pca_arith*", bpa, bpa["latent_dim"]))
            # gaussian_ot best
            go = [r for r in linear if int(r["gene_space"]) == g and r["split"] == s
                  and r["prediction"] == "gaussian_ot"]
            bgo = best(go)
            if bgo:
                rungs.append(("gaussian_ot*", bgo, bgo["latent_dim"]))
            for name, r, L in rungs:
                print(f"{g:>5} {s:>10} {name:>14} "
                      f"{_fmt(r.get('frac_gap_closed')):>9} {_fmt(r.get('frac_r2_closed')):>8} "
                      f"{_fmt(r.get('mean_js')):>8} {str(L):>5}")
            print()


def recon_split():
    """Table 3: train vs target reconstruction MSE (capacity vs generalization)."""
    recon = load_csv(RESULTS / "recon_sidecar.csv")
    if not recon:
        print("\n[recon_sidecar.csv not present yet — skipping Table 3]")
        return
    base = [r for r in recon if r["delta_field"] == "" and r["prediction"] == "transport_scgen"]
    print("\n=== TABLE 3: baseline AE reconstruction MSE, train vs target ===")
    print("gap (target-train) large => generalization problem; both high => capacity\n")
    hdr = f"{'gene':>5} {'split':>10} {'train_mse':>10} {'target_mse':>11} {'gap':>8} {'tgt_R2pg':>9}"
    print(hdr); print("-" * len(hdr))
    by = {}
    for r in base:
        by.setdefault((int(r["gene_space"]), r["split"]), {})[r["cloud"]] = r
    for (g, s) in sorted(by):
        d = by[(g, s)]
        if "train" in d and "target" in d:
            tr = _f(d["train"]["recon_mse"]); tg = _f(d["target"]["recon_mse"])
            r2 = _f(d["target"]["recon_r2_pergene"])
            print(f"{g:>5} {s:>10} {tr:>10.4f} {tg:>11.4f} {tg-tr:>8.4f} {r2:>9.3f}")


def focused_representation_ladder(genes: int = 2000) -> list[dict]:
    """Write the fixed G/scgen representation comparison.

    Selection is intentionally explicit: this is an audit artifact, not a
    best-of-many leaderboard. Missing transport checkpoints remain visible as
    pending rows instead of being silently replaced by another run.

    For G=2000, Deep L=50 remains the historical auto_genecount production
    reference. For G≠2000, Deep L=50 and Deep L=G both come from the frozen
    controlled_latent_sweep recipe (hidden=[4000,4000]).
    """
    gs = str(genes)
    out_csv = focused_out_path(genes)
    experiments = schema.read_rows()
    ae_rows = load_csv(RESULTS / "ae_study.csv")
    recon_rows = load_csv(RESULTS / "recon_sidecar.csv")
    identity_rows = load_csv(RESULTS / "identity_ceiling.csv")

    def last(rows, predicate):
        matches = [r for r in rows if predicate(r)]
        return matches[-1] if matches else None

    def experiment(
        prediction, *, tier=None, latent=None, delta_field=None, delta_value=None
    ):
        return last(
            experiments,
            lambda r: (
                r.get("status") == "ok"
                and r.get("split") == "scgen"
                and r.get("gene_space") == gs
                and r.get("prediction") == prediction
                and (tier is None or r.get("tier") == tier)
                and (latent is None or r.get("latent_dim") == str(latent))
                and (delta_field is None or r.get("delta_field") == delta_field)
                and (delta_value is None or r.get("delta_value") == delta_value)
            ),
        )

    def ae_experiment(prediction, latent):
        return last(
            ae_rows,
            lambda r: (
                r.get("status") == "ok"
                and r.get("split") == "scgen"
                and r.get("gene_space") == gs
                and r.get("prediction") == prediction
                and r.get("latent_dim") == str(latent)
            ),
        )

    def recon_for_exp(exp_id):
        rows = [r for r in recon_rows if r.get("exp_id") == exp_id]
        return {r.get("cloud"): r for r in rows}

    def recon_for_rung(rung):
        rows = [
            r for r in identity_rows
            if r.get("split") == "scgen"
            and r.get("gene_space") == gs
            and r.get("rung") == rung
        ]
        return {r.get("cloud"): r for r in rows}

    raw = experiment("raw_shift", tier="auto_genecount")
    pca = ae_experiment("pca_arith", genes)
    linear = ae_experiment("linear_ae", genes)
    if genes == 2000:
        deep_50 = experiment(
            "transport_scgen", tier="auto_genecount", latent=50, delta_field=""
        )
    else:
        deep_50 = experiment(
            "transport_scgen",
            tier=controlled_tier(genes),
            latent=50,
            delta_value="50",
        )
    deep_g = experiment(
        "transport_scgen",
        tier=controlled_tier(genes),
        latent=genes,
        delta_value=str(genes),
    )
    shallow = experiment(
        "transport_scgen",
        tier=architecture_tier(genes),
        latent=genes,
        delta_value="shallow_one_hidden_L=G",
    )

    specs = [
        {
            "representation": "raw",
            "variant": "gene-space mean shift",
            "transport": raw,
            "recon": recon_for_rung("pca_L=G"),
            "recon_id": "identity",
            "transport_source": "results/experiments.csv",
            "recon_source": "identity by definition",
            "notes": "No encoder; decoded-frame columns are intentionally empty.",
        },
        {
            "representation": "pca",
            "variant": "full-rank PCA L=G",
            "transport": pca,
            "recon": recon_for_rung("pca_L=G"),
            "recon_id": f"pca_full_{genes}_scgen",
            "transport_source": "ae_study/results/ae_study.csv",
            "recon_source": "ae_study/results/identity_ceiling.csv",
            "notes": "Full-rank orthogonal control; must converge to raw shift.",
        },
        {
            "representation": "linear_ae",
            "variant": "trained Linear-Linear L=G",
            "transport": linear,
            "recon": recon_for_rung("linear_ae"),
            "recon_id": f"linear_ae_{genes}_scgen_wd0.0_lr0.001",
            "transport_source": "ae_study/results/ae_study.csv",
            "recon_source": "ae_study/results/identity_ceiling.csv",
            "notes": "Transport remains pending until the persisted checkpoint job runs.",
        },
        {
            "representation": "deep_ae",
            "variant": (
                "production ReLU L=50" if genes == 2000 else "frozen ReLU L=50"
            ),
            "transport": deep_50,
            "recon": recon_for_exp(deep_50["exp_id"]) if deep_50 else {},
            "recon_id": deep_50["exp_id"] if deep_50 else "",
            "transport_source": "results/experiments.csv",
            "recon_source": "ae_study/results/recon_sidecar.csv",
            "notes": (
                "Production-width auto_genecount reference."
                if genes == 2000
                else "Frozen recipe hidden=[2G,2G] from controlled L sweep."
            ),
        },
        {
            "representation": "deep_ae",
            "variant": "seeded best-reconstruction ReLU L=G",
            "transport": deep_g,
            "recon": recon_for_exp(deep_g["exp_id"]) if deep_g else {},
            "recon_id": deep_g["exp_id"] if deep_g else "",
            "transport_source": "results/experiments.csv",
            "recon_source": "ae_study/results/recon_sidecar.csv",
            "notes": "lr=1e-4, weight_decay=0, 100k iterations, training_seed=0, hidden=[2G,2G].",
        },
        {
            "representation": "shallow_ae",
            "variant": f"one-hidden [2G] L=G",
            "transport": shallow,
            "recon": recon_for_exp(shallow["exp_id"]) if shallow else {},
            "recon_id": shallow["exp_id"] if shallow else "",
            "transport_source": "results/experiments.csv",
            "recon_source": "ae_study/results/recon_sidecar.csv",
            "notes": "Architecture probe under frozen Adam recipe; width=2G.",
        },
    ]

    rows = []
    for spec in specs:
        transport = spec["transport"]
        recon = spec["recon"]
        train = recon.get("train", {})
        target = recon.get("target", {})
        pending_kinds = {"linear_ae", "shallow_ae", "deep_ae", "pca"}
        status = "complete" if transport is not None else (
            "pending_training" if spec["representation"] in pending_kinds
            else "missing_metrics"
        )
        row = {
            "representation": spec["representation"],
            "variant": spec["variant"],
            "status": status,
            "transport_exp_id": transport.get("exp_id", "") if transport else "",
            "recon_exp_id": spec["recon_id"],
            "latent_dim": (
                "" if spec["representation"] == "raw"
                else transport.get("latent_dim", "") if transport
                else target.get("latent_dim", "")
            ),
            "recon_train_mse": train.get("recon_mse", "0" if spec["representation"] == "raw" else ""),
            "recon_train_r2_pergene": train.get(
                "recon_r2_pergene", "1" if spec["representation"] == "raw" else ""
            ),
            "recon_target_mse": target.get("recon_mse", "0" if spec["representation"] == "raw" else ""),
            "recon_target_r2_pergene": target.get(
                "recon_r2_pergene", "1" if spec["representation"] == "raw" else ""
            ),
            "recon_target_mmd_self": target.get("recon_mmd_self", ""),
            "frac_gap_closed": transport.get("frac_gap_closed", "") if transport else "",
            "frac_r2_closed": transport.get("frac_r2_closed", "") if transport else "",
            "frac_gap_closed_decoded": (
                transport.get("frac_gap_closed_decoded", "")
                if transport and spec["representation"] != "raw" else ""
            ),
            "frac_r2_closed_decoded": (
                transport.get("frac_r2_closed_decoded", "")
                if transport and spec["representation"] != "raw" else ""
            ),
            "mean_js": transport.get("mean_js", "") if transport else "",
            "headline_ncells": transport.get("headline_ncells", "") if transport else "",
            "transport_source": spec["transport_source"],
            "recon_source": spec["recon_source"],
            "notes": (
                "Persisted linear-AE checkpoint scored with the shared harness."
                if spec["representation"] == "linear_ae" and transport is not None
                else spec["notes"]
            ),
        }
        rows.append(row)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FOCUSED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== FOCUSED G={genes}/scgen REPRESENTATION LADDER ===")
    print("absolute raw endpoint + encoder-conditional decoded fraction\n")
    hdr = (
        f"{'representation':>14} {'variant':>34} {'status':>16} "
        f"{'raw_fgc':>9} {'dec_fgc':>9} {'tgt_mse':>10} {'tgt_r2pg':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        print(
            f"{row['representation']:>14} {row['variant']:>34} {row['status']:>16} "
            f"{_fmt(row['frac_gap_closed']):>9} "
            f"{_fmt(row['frac_gap_closed_decoded']):>9} "
            f"{_fmt_plain(row['recon_target_mse']):>10} "
            f"{_fmt_plain(row['recon_target_r2_pergene']):>9}"
        )
    print(f"\n[wrote] {out_csv}")
    return rows


def _fmt(v) -> str:
    x = _f(v)
    return f"{x:+.3f}" if x is not None else "—"


def _fmt_plain(v) -> str:
    x = _f(v)
    return f"{x:.4f}" if x is not None else "—"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--genes",
        type=int,
        nargs="+",
        default=[2000],
        help="Gene spaces for focused representation ladders (default: 2000).",
    )
    ap.add_argument(
        "--focused-only",
        action="store_true",
        help="Skip the broad Table 1/3 dumps; only write focused ladder CSV(s).",
    )
    args = ap.parse_args()

    if not args.focused_only:
        raw_frame_ladder()
        recon_split()
    for genes in args.genes:
        focused_representation_ladder(genes)
    print("\n[done]")


if __name__ == "__main__":
    main()
