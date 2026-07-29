#!/usr/bin/env python3
"""Latent-by-optimization grid (Round 3 of the three-round AE study).

Default remains G=2000/scgen. Pass --genes 6619 for the ortholog arm; all
artifacts are tagged ``*_g6619_*`` and do not overwrite G=2000 outputs.

Round 2 (controlled_latent_sweep_seed0[_gN]) is the baseline. Round 3 keeps
the same frozen architecture and tests common training interventions:

  bestval       full-validation checkpointing + early stopping
  dropout       bestval + dropout=0.1
  adamw         bestval + AdamW(weight_decay=1e-4)
  cosine_clip   bestval + cosine LR + gradient clipping
  combined      AdamW + dropout + cosine LR + clipping + bestval

All runs keep the gene-space frozen mid-width (``[2G,2G]``), beta=0, seed=0,
batch=256, and a 100k cap.

For the G=6619 study, prefer ``--latents <anchor>`` after Round 2 (canvas
protocol: recipes at one compressed L, not the full L×recipe grid).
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

import controlled_latent_sweep as cls  # noqa: E402

SPLIT = "scgen"
DEFAULT_GENES = 2000
RECON_CSV = AE_STUDY_DIR / "results" / "recon_sidecar.csv"

RECIPES = {
    "bestval": {
        "optimizer": "Adam",
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "scheduler_name": "StepLR",
    },
    "dropout": {
        "optimizer": "Adam",
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        "dropout": 0.1,
        "scheduler_name": "StepLR",
    },
    "adamw": {
        "optimizer": "AdamW",
        "lr": 1.0e-4,
        "weight_decay": 1.0e-4,
        "dropout": 0.0,
        "scheduler_name": "StepLR",
    },
    "cosine_clip": {
        "optimizer": "Adam",
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "scheduler_name": "CosineAnnealingLR",
        "scheduler_t_max": 100000,
        "scheduler_eta_min": 1.0e-6,
        "grad_clip_norm": 1.0,
    },
    "combined": {
        "optimizer": "AdamW",
        "lr": 3.0e-4,
        "weight_decay": 1.0e-4,
        "dropout": 0.1,
        "scheduler_name": "CosineAnnealingLR",
        "scheduler_t_max": 100000,
        "scheduler_eta_min": 1.0e-6,
        "grad_clip_norm": 1.0,
    },
}

SUMMARY_FIELDS = [
    "recipe", "latent_dim", "exp_id", "status", "optimizer", "lr",
    "weight_decay", "dropout", "scheduler", "grad_clip_norm",
    "full_eval", "early_stop_patience", "train_step_last", "wall_sec",
    "recon_train_mse", "recon_train_r2_pergene", "recon_target_mse",
    "recon_target_r2_pergene", "recon_target_mmd_self", "frac_gap_closed",
    "frac_r2_closed", "frac_gap_closed_decoded", "frac_r2_closed_decoded",
    "mean_js", "headline_ncells", "run_dir",
]


def opt_tag(genes: int) -> str:
    if genes == DEFAULT_GENES:
        return "optimization_sweep_seed0"
    return f"optimization_sweep_seed0_g{genes}"


def paths_for(genes: int) -> tuple[Path, Path, Path]:
    tag = opt_tag(genes)
    outdir = AUTO_ROOT / "configs" / "generated" / tag
    manifest = AUTO_ROOT / "results" / "logs" / f"{tag}.manifest"
    summary = AE_STUDY_DIR / "results" / f"{tag}.csv"
    return outdir, manifest, summary


def make_cfg(recipe: str, latent_dim: int, genes: int) -> dict:
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe: {recipe}")
    arm = resolve_arm(SPLIT, str(genes), load_search_space())
    knobs = dict(RECIPES[recipe])
    cfg = {
        "_tier": opt_tag(genes),
        "baseline_id": arm,
        "split": SPLIT,
        "gene_space": str(genes),
        "pipeline": "cellot_ae_transport_scgen",
        "prediction": "transport_scgen",
        "latent_dim": int(latent_dim),
        "hidden_units": cls.frozen_hidden(genes),
        "beta": 0.0,
        "dropout": 0.0,
        "split_seed": 0,
        "training_seed": 0,
        "batch_size": 256,
        "n_iters": 100000,
        "eval_freq": 2500,
        "val_fraction": 0.15,
        "val_seed": 0,
        "full_eval": True,
        "early_stop_patience": 10,
        "early_stop_min_delta": 0.0,
        "delta_field": "optim_recipe",
        "delta_value": f"{recipe}:L{latent_dim}",
    }
    cfg.update(knobs)
    return cfg


def baseline_cfg(latent_dim: int, genes: int) -> dict:
    """Round-2 config solely for resolving its exp_id in the merged summary."""
    return cls.make_cfg(latent_dim, genes)


def write_configs(
    genes: int, recipes: list[str], latents: list[int], print_submit: bool
) -> None:
    outdir, manifest, _ = paths_for(genes)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    skipped = 0
    for recipe in recipes:
        for latent_dim in latents:
            cfg = make_cfg(recipe, latent_dim, genes)
            exp_id = exp_id_from_config(cfg)
            if schema.has_ok(exp_id):
                skipped += 1
                continue
            path = outdir / f"{exp_id}_{recipe}_L{latent_dim}.json"
            path.write_text(json.dumps(cfg, indent=2) + "\n")
            lines.append(str(path))
    manifest.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(
        f"[optimization sweep] G={genes} wrote {len(lines)} configs -> {manifest} "
        f"(skipped {skipped} complete)"
    )
    print(f"  recipes={recipes}")
    print(f"  latents={latents}")
    if print_submit and lines:
        tag = opt_tag(genes)
        print("\nSubmit with:")
        print(
            "  AR_GPU_TIME=04:00:00 AR_GPU_CONCURRENCY=4 "
            "AR_GPU_CONSTRAINT='h100|h200' \\\n"
            "    bash slurm/submit_manifest_gpu.sh "
            f"results/logs/{tag}.manifest ar-opt-g{genes}"
        )


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _recon_by_exp(rows: list[dict], exp_id: str) -> dict[str, dict]:
    return {row["cloud"]: row for row in rows if row.get("exp_id") == exp_id}


def _actual_last_step(run_dir: str) -> str:
    if not run_dir:
        return ""
    try:
        import pandas as pd

        frame = pd.read_hdf(AUTO_ROOT / run_dir / "cache" / "scalars", "train")
        return str(int(frame.index[-1]))
    except Exception:
        return ""


def summarize(genes: int, recipes: list[str], latents: list[int]) -> None:
    _, _, summary_csv = paths_for(genes)
    experiments = {row.get("exp_id"): row for row in schema.read_rows()}
    recon_rows = _read_csv(RECON_CSV)
    rows = []

    all_recipes = ["baseline"] + recipes
    for recipe in all_recipes:
        for latent_dim in latents:
            cfg = (
                baseline_cfg(latent_dim, genes)
                if recipe == "baseline"
                else make_cfg(recipe, latent_dim, genes)
            )
            exp_id = exp_id_from_config(cfg)
            experiment = experiments.get(exp_id, {})
            recon = _recon_by_exp(recon_rows, exp_id)
            train = recon.get("train", {})
            target = recon.get("target", {})
            knobs = {
                "optimizer": "Adam",
                "lr": 1.0e-4,
                "weight_decay": 0.0,
                "dropout": 0.0,
                "scheduler_name": "StepLR",
                "grad_clip_norm": "",
            }
            if recipe != "baseline":
                knobs.update(RECIPES[recipe])
            run_dir = experiment.get("run_dir", "")
            rows.append({
                "recipe": recipe,
                "latent_dim": latent_dim,
                "exp_id": exp_id,
                "status": experiment.get("status", "pending"),
                "optimizer": knobs.get("optimizer", ""),
                "lr": knobs.get("lr", ""),
                "weight_decay": knobs.get("weight_decay", ""),
                "dropout": knobs.get("dropout", ""),
                "scheduler": knobs.get("scheduler_name", ""),
                "grad_clip_norm": knobs.get("grad_clip_norm", ""),
                "full_eval": recipe != "baseline",
                "early_stop_patience": 0 if recipe == "baseline" else 10,
                "train_step_last": _actual_last_step(run_dir),
                "wall_sec": experiment.get("wall_sec", ""),
                "recon_train_mse": train.get("recon_mse", ""),
                "recon_train_r2_pergene": train.get("recon_r2_pergene", ""),
                "recon_target_mse": target.get("recon_mse", ""),
                "recon_target_r2_pergene": target.get("recon_r2_pergene", ""),
                "recon_target_mmd_self": target.get("recon_mmd_self", ""),
                "frac_gap_closed": experiment.get("frac_gap_closed", ""),
                "frac_r2_closed": experiment.get("frac_r2_closed", ""),
                "frac_gap_closed_decoded": experiment.get("frac_gap_closed_decoded", ""),
                "frac_r2_closed_decoded": experiment.get("frac_r2_closed_decoded", ""),
                "mean_js": experiment.get("mean_js", ""),
                "headline_ncells": experiment.get("headline_ncells", ""),
                "run_dir": run_dir,
            })

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    complete = [row for row in rows if row["status"] == "ok" and row["recon_target_mse"] != ""]
    print(f"\n=== OPTIMIZATION SWEEP G={genes}: best row per recipe ===")
    for recipe in all_recipes:
        candidates = [row for row in complete if row["recipe"] == recipe]
        if not candidates:
            print(f"{recipe:>12}: pending")
            continue
        best_recon = min(candidates, key=lambda row: float(row["recon_target_mse"]))
        best_task = max(candidates, key=lambda row: float(row["frac_gap_closed_decoded"]))
        print(
            f"{recipe:>12}: recon L={best_recon['latent_dim']} "
            f"MSE={float(best_recon['recon_target_mse']):.4f} "
            f"r2={float(best_recon['recon_target_r2_pergene']):.3f}; "
            f"task L={best_task['latent_dim']} "
            f"decoded_fgc={float(best_task['frac_gap_closed_decoded']):.3f}"
        )
    print(f"\n[wrote] {summary_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["configs", "summarize"], default="configs")
    parser.add_argument("--genes", type=int, default=DEFAULT_GENES)
    parser.add_argument("--recipes", nargs="+", default=list(RECIPES))
    parser.add_argument("--latents", type=int, nargs="+", default=None)
    parser.add_argument("--print-submit", action="store_true")
    args = parser.parse_args()
    unknown = sorted(set(args.recipes) - set(RECIPES))
    if unknown:
        raise ValueError(f"Unknown recipes: {unknown}")
    latents = (
        args.latents if args.latents is not None else cls.default_latents(args.genes)
    )
    if args.mode == "configs":
        write_configs(args.genes, args.recipes, latents, args.print_submit)
    else:
        summarize(args.genes, args.recipes, latents)


if __name__ == "__main__":
    main()
