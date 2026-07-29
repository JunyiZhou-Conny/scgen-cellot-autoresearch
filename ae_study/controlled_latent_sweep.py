#!/usr/bin/env python3
"""Seeded controlled latent sweep with every non-L knob fixed.

Default remains G=2000/scgen (original three-round study). Pass --genes 6619
for the full ortholog arm; outputs are tagged ``*_g6619_*`` and never overwrite
the G=2000 CSVs/manifests.

Runs vary only latent_dim. Hidden width is frozen at the L=G identity funnel
``[2G, 2G]`` (G=2000 → [4000,4000]; G=6619 → [13238,13238]), matching the
original latent_sweep 2:1 rule at the identity point. Other knobs: lr=1e-4,
weight_decay=0, 100k iterations, beta/dropout=0, batch_size=256, training
seed=0, 15% validation split, no early stopping.

Usage:
    python ae_study/controlled_latent_sweep.py --mode configs --print-submit
    python ae_study/controlled_latent_sweep.py --genes 6619 --mode configs --print-submit
    python ae_study/controlled_latent_sweep.py --genes 6619 --mode summarize
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

AUTO_ROOT = Path(__file__).resolve().parent.parent
AE_STUDY_DIR = Path(__file__).resolve().parent
for path in (AUTO_ROOT, AE_STUDY_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import schema  # noqa: E402
from run_one_experiment import exp_id_from_config, load_search_space, resolve_arm  # noqa: E402

SPLIT = "scgen"
DEFAULT_GENES = 2000
LATENTS_BY_GENES = {
    2000: [50, 200, 400, 800, 1152, 2000],
    6619: [50, 200, 400, 800, 1152, 2000, 4096, 6619],
}
RECON_CSV = AE_STUDY_DIR / "results" / "recon_sidecar.csv"

SUMMARY_FIELDS = [
    "latent_dim", "exp_id", "tier", "status", "hidden_units", "lr",
    "weight_decay", "n_iters", "recon_train_mse", "recon_train_r2_pergene",
    "recon_target_mse", "recon_target_r2_pergene", "recon_target_mmd_self",
    "frac_gap_closed", "frac_r2_closed", "frac_gap_closed_decoded",
    "frac_r2_closed_decoded", "mean_js", "headline_ncells", "run_dir", "note",
]


def study_tag(genes: int) -> str:
    """G=2000 keeps the original untagged names; other gene spaces get _gN."""
    if genes == DEFAULT_GENES:
        return "controlled_latent_sweep_seed0"
    return f"controlled_latent_sweep_seed0_g{genes}"


def paths_for(genes: int) -> tuple[Path, Path, Path]:
    tag = study_tag(genes)
    outdir = AUTO_ROOT / "configs" / "generated" / tag
    manifest = AUTO_ROOT / "results" / "logs" / f"{tag}.manifest"
    summary = AE_STUDY_DIR / "results" / f"{tag}.csv"
    return outdir, manifest, summary


def default_latents(genes: int) -> list[int]:
    if genes in LATENTS_BY_GENES:
        return list(LATENTS_BY_GENES[genes])
    # Generic fallback: classic grid up to G, plus L=G.
    base = [50, 200, 400, 800, 1152, 2000]
    out = [L for L in base if L < genes]
    if genes not in out:
        out.append(genes)
    return out


def frozen_hidden(genes: int) -> list[int]:
    """Freeze mid-width at 2×G (identity-funnel width), for all L in the study."""
    h = max(512, 2 * int(genes))
    return [h, h]


def make_cfg(latent_dim: int, genes: int) -> dict:
    arm = resolve_arm(SPLIT, str(genes), load_search_space())
    hu = frozen_hidden(genes)
    return {
        "_tier": study_tag(genes),
        "baseline_id": arm,
        "split": SPLIT,
        "gene_space": str(genes),
        "pipeline": "cellot_ae_transport_scgen",
        "prediction": "transport_scgen",
        "latent_dim": int(latent_dim),
        "hidden_units": hu,
        "beta": 0.0,
        "dropout": 0.0,
        "split_seed": 0,
        "batch_size": 256,
        "n_iters": 100000,
        "eval_freq": 2500,
        "val_fraction": 0.15,
        "val_seed": 0,
        "training_seed": 0,
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        # Omit early_stop_patience: train all 100k steps (frozen G=2000 recipe).
        "delta_field": "controlled_latent_dim",
        "delta_value": int(latent_dim),
    }


def write_configs(genes: int, latents: list[int], print_submit: bool) -> None:
    outdir, manifest, _ = paths_for(genes)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    skipped = []

    for latent_dim in latents:
        cfg = make_cfg(latent_dim, genes)
        exp_id = exp_id_from_config(cfg)
        if schema.has_ok(exp_id):
            skipped.append((latent_dim, f"already complete {exp_id}"))
            continue
        path = outdir / f"{exp_id}_g{genes}_{SPLIT}_L{latent_dim}.json"
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        lines.append(str(path))

    manifest.write_text("\n".join(lines) + ("\n" if lines else ""))
    hu = frozen_hidden(genes)
    print(f"[controlled sweep] G={genes} wrote {len(lines)} configs -> {manifest}")
    print(
        f"[controlled sweep] fixed: hidden={hu}, lr=1e-4, wd=0, "
        "n_iters=100000, val_fraction=0.15, training_seed=0, early_stop=off"
    )
    for latent_dim, reason in skipped:
        print(f"  skip L={latent_dim}: {reason}")
    if print_submit and lines:
        tag = study_tag(genes)
        print("\nSubmit with:")
        print(
            "  AR_GPU_TIME=04:00:00 AR_GPU_CONCURRENCY=3 "
            "AR_GPU_CONSTRAINT='h100|h200' \\\n"
            f"    bash slurm/submit_manifest_gpu.sh "
            f"results/logs/{tag}.manifest ar-lat-g{genes}"
        )


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _pick_recon(rows: list[dict], exp_id: str) -> dict[str, dict]:
    return {
        row["cloud"]: row
        for row in rows
        if row.get("exp_id") == exp_id
    }


def summarize(genes: int, latents: list[int]) -> None:
    _, _, summary_csv = paths_for(genes)
    experiment_rows = schema.read_rows()
    recon_rows = _read_csv(RECON_CSV)
    by_exp = {row.get("exp_id"): row for row in experiment_rows}
    rows = []

    for latent_dim in latents:
        exp_id = exp_id_from_config(make_cfg(latent_dim, genes))
        experiment = by_exp.get(exp_id)
        recon = _pick_recon(recon_rows, exp_id)
        train = recon.get("train", {})
        target = recon.get("target", {})

        status = experiment.get("status", "pending") if experiment else "pending"
        row = {
            "latent_dim": latent_dim,
            "exp_id": exp_id,
            "tier": experiment.get("tier", "") if experiment else "",
            "status": status,
            "hidden_units": (
                experiment.get("hidden_units", str(frozen_hidden(genes)))
                if experiment
                else str(frozen_hidden(genes))
            ),
            "lr": "0.0001",
            "weight_decay": "0",
            "n_iters": "100000",
            "recon_train_mse": train.get("recon_mse", ""),
            "recon_train_r2_pergene": train.get("recon_r2_pergene", ""),
            "recon_target_mse": target.get("recon_mse", ""),
            "recon_target_r2_pergene": target.get("recon_r2_pergene", ""),
            "recon_target_mmd_self": target.get("recon_mmd_self", ""),
            "frac_gap_closed": experiment.get("frac_gap_closed", "") if experiment else "",
            "frac_r2_closed": experiment.get("frac_r2_closed", "") if experiment else "",
            "frac_gap_closed_decoded": (
                experiment.get("frac_gap_closed_decoded", "") if experiment else ""
            ),
            "frac_r2_closed_decoded": (
                experiment.get("frac_r2_closed_decoded", "") if experiment else ""
            ),
            "mean_js": experiment.get("mean_js", "") if experiment else "",
            "headline_ncells": experiment.get("headline_ncells", "") if experiment else "",
            "run_dir": experiment.get("run_dir", "") if experiment else "",
            "note": "training_seed=0; minibatch RNG reset after model initialization",
        }
        rows.append(row)

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== CONTROLLED LATENT SWEEP: G={genes}/{SPLIT} ===")
    print("all non-L knobs fixed; full-cloud reconstruction metrics\n")
    header = (
        f"{'L':>5} {'status':>10} {'train_mse':>10} {'target_mse':>10} "
        f"{'target_r2':>10} {'recon_mmd':>10} {'raw_fgc':>9} {'dec_fgc':>9} {'mean_js':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{int(row['latent_dim']):>5} {str(row['status']):>10} "
            f"{_fmt(row['recon_train_mse']):>10} {_fmt(row['recon_target_mse']):>10} "
            f"{_fmt(row['recon_target_r2_pergene']):>10} "
            f"{_fmt(row['recon_target_mmd_self']):>10} "
            f"{_fmt(row['frac_gap_closed']):>9} "
            f"{_fmt(row['frac_gap_closed_decoded']):>9} "
            f"{_fmt(row['mean_js']):>8}"
        )
    print(f"\n[wrote] {summary_csv}")


def _fmt(value) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "—"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["configs", "summarize"], default="configs")
    parser.add_argument("--genes", type=int, default=DEFAULT_GENES)
    parser.add_argument("--latents", type=int, nargs="+", default=None)
    parser.add_argument("--print-submit", action="store_true")
    args = parser.parse_args()

    latents = args.latents if args.latents is not None else default_latents(args.genes)
    if args.mode == "configs":
        write_configs(args.genes, latents, args.print_submit)
    else:
        summarize(args.genes, latents)


if __name__ == "__main__":
    main()
