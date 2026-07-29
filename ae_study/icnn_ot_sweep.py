#!/usr/bin/env python3
"""ICNN-OT follow-up to the three-round G=2000 AE study.

The representation checkpoints are frozen.  This module replaces only the
scGen latent mean shift with CellOT's ICNN map:

    source genes -> frozen encode -> ICNN OT -> frozen decode -> prediction

Modes:
  generate   materialize one round's JSON configs + manifest
  run        train/evaluate one ICNN config
  summarize  merge per-run metrics into a round CSV

The hub is the public entry point; use ``./hub lps ...`` rather than invoking
this module directly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

AUTO_ROOT = Path(__file__).resolve().parent.parent
AE_STUDY_DIR = Path(__file__).resolve().parent
WORKSPACE = AUTO_ROOT.parent
ABLATION = WORKSPACE / "scgen-cellot-ablation"
ABLATION_CELLOT = ABLATION / "cellot"
RESULTS = AE_STUDY_DIR / "results"
RUNS = AUTO_ROOT / "results" / "icnn_ot"
STUDY_SPEC_PATH = WORKSPACE / "specs" / "lps_icnn_ae_study.yaml"

for path in (AUTO_ROOT, AE_STUDY_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import harness  # noqa: E402
import honest_metrics  # noqa: E402

with open(STUDY_SPEC_PATH) as _handle:
    STUDY_SPEC = yaml.safe_load(_handle)

GENES = int(STUDY_SPEC["gene_space"])
SPLIT = str(STUDY_SPEC["split"])
LATENTS = [int(value) for value in STUDY_SPEC["round2"]["latents"]]
OT_DEFAULTS = dict(STUDY_SPEC["transport"])
OT_DEFAULTS.pop("name", None)

SUMMARY_FIELDS = [
    "round",
    "rung_id",
    "representation",
    "representation_id",
    "recipe",
    "latent_dim",
    "exp_id",
    "ot_exp_id",
    "status",
    "provenance_note",
    "checkpoint",
    "ae_config",
    "ot_config",
    "ot_hidden_units",
    "ot_lr",
    "ot_batch_size",
    "ot_n_iters",
    "ot_n_inner_iters",
    "ot_seed",
    "recon_train_mse",
    "recon_train_r2_pergene",
    "recon_target_mse",
    "recon_target_r2_pergene",
    "recon_target_mmd_self",
    "frac_gap_closed",
    "frac_r2_closed",
    "frac_gap_closed_decoded",
    "frac_r2_closed_decoded",
    "frac_gap_closed_latent",
    "mean_js",
    "headline_ncells",
    "mean_shift_frac_gap_closed",
    "mean_shift_frac_r2_closed",
    "mean_shift_frac_gap_closed_decoded",
    "mean_shift_frac_r2_closed_decoded",
    "mean_shift_mean_js",
    "run_dir",
]


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(WORKSPACE.resolve()))


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else WORKSPACE / candidate


def _hash_config(config: dict) -> str:
    identity = {
        key: config[key]
        for key in (
            "split",
            "gene_space",
            "representation",
            "representation_id",
            "latent_dim",
            "checkpoint",
            "ae_config",
            "ot",
        )
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]


def _torch_ae_entry(
    *,
    round_name: str,
    representation: str,
    representation_id: str,
    recipe: str,
    latent_dim: int,
    run_dir: str,
    rung_id: str = "",
) -> dict:
    source = _resolve(run_dir)
    return {
        "round": round_name,
        "rung_id": rung_id,
        "split": SPLIT,
        "gene_space": str(GENES),
        "representation": representation,
        "representation_id": representation_id,
        "recipe": recipe,
        "latent_dim": int(latent_dim),
        "checkpoint": _rel(source / "cache" / "model.pt"),
        "ae_config": _rel(source / "train_config.yaml"),
        "ot": dict(OT_DEFAULTS),
    }


def round_entries(round_number: int) -> list[dict]:
    if round_number == 1:
        entries = []
        for source in STUDY_SPEC["round1"]["representations"]:
            if source["representation"] in {"shallow_ae", "deep_ae"}:
                entries.append(
                    _torch_ae_entry(
                        round_name="round1",
                        representation=source["representation"],
                        representation_id=source["representation_id"],
                        recipe=source["recipe"],
                        latent_dim=int(source["latent_dim"]),
                        run_dir=source["run_dir"],
                        rung_id=source.get("rung_id", ""),
                    )
                )
                continue
            entries.append({
                "round": "round1",
                "rung_id": source.get("rung_id", ""),
                "split": SPLIT,
                "gene_space": str(GENES),
                "representation": source["representation"],
                "representation_id": source["representation_id"],
                "recipe": source["recipe"],
                "latent_dim": int(source["latent_dim"]),
                "checkpoint": source.get("checkpoint", ""),
                "ae_config": "",
                "ot": dict(OT_DEFAULTS),
            })
    elif round_number == 2:
        path = _resolve(STUDY_SPEC["round2"]["source_csv"])
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        entries = [
            _torch_ae_entry(
                round_name="round2",
                representation="deep_ae",
                representation_id=row["exp_id"],
                recipe="seeded_adam",
                latent_dim=int(row["latent_dim"]),
                run_dir=str(AUTO_ROOT / row["run_dir"]),
                rung_id=f"deep{row['latent_dim']}_ot",
            )
            for row in rows
        ]
    elif round_number == 3:
        path = _resolve(STUDY_SPEC["round3"]["source_csv"])
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        entries = []
        for row in rows:
            if row["recipe"] == "baseline":
                # These are exactly the Round-2 checkpoints and therefore reuse
                # the same ICNN runs rather than retraining duplicate maps.
                round2 = _torch_ae_entry(
                    round_name="round3",
                    representation="deep_ae",
                    representation_id=row["exp_id"],
                    recipe="baseline",
                    latent_dim=int(row["latent_dim"]),
                    run_dir=str(AUTO_ROOT / row["run_dir"]),
                    rung_id=f"deep{row['latent_dim']}_ot",
                )
                entries.append(round2)
                continue
            entries.append(
                _torch_ae_entry(
                    round_name="round3",
                    representation="deep_ae",
                    representation_id=row["exp_id"],
                    recipe=row["recipe"],
                    latent_dim=int(row["latent_dim"]),
                    run_dir=str(AUTO_ROOT / row["run_dir"]),
                    rung_id=f"{row['recipe']}_deep{row['latent_dim']}_ot",
                )
            )
    else:
        raise ValueError(f"round must be 1, 2, or 3; got {round_number}")

    for entry in entries:
        entry["ot_exp_id"] = _hash_config(entry)
    return entries


def _source_status(config: dict) -> tuple[str, str]:
    kind = config["representation"]
    if kind in {"raw", "pca"}:
        return "ready", (
            "identity gene-space projector"
            if kind == "raw"
            else "full-rank PCA fit on the frozen train pool inside the OT run"
        )
    checkpoint = _resolve(config.get("checkpoint", ""))
    if not checkpoint.is_file():
        return "missing_checkpoint", f"missing representation checkpoint: {checkpoint}"
    if kind != "linear_ae":
        ae_config = _resolve(config.get("ae_config", ""))
        if not ae_config.is_file():
            return "missing_config", f"missing AE config: {ae_config}"
    return "ready", f"frozen representation checkpoint: {checkpoint}"


def generate(round_number: int) -> tuple[Path, list[Path]]:
    tier = f"icnn_ot_round{round_number}_seed0"
    outdir = AUTO_ROOT / "configs" / "generated" / tier
    manifest = AUTO_ROOT / "results" / "logs" / f"{tier}.manifest"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    seen: set[str] = set()
    for config in round_entries(round_number):
        exp_id = config["ot_exp_id"]
        if exp_id in seen:
            continue
        seen.add(exp_id)
        path = outdir / (
            f"{exp_id}_{config['representation']}_{config['recipe']}_"
            f"L{config['latent_dim']}.json"
        )
        source_status, note = _source_status(config)
        config["source_status"] = source_status
        config["provenance_note"] = note
        path.write_text(json.dumps(config, indent=2) + "\n")
        run_dir = RUNS / exp_id
        if source_status == "ready" and not (run_dir / "metrics.json").exists():
            paths.append(path)

    manifest.write_text("\n".join(str(path) for path in paths) + ("\n" if paths else ""))
    return manifest, paths


def _dense_chunk(X, start: int, stop: int) -> np.ndarray:
    from scipy import sparse

    chunk = X[start:stop]
    if sparse.issparse(chunk):
        chunk = chunk.toarray()
    return np.asarray(chunk, dtype=np.float32)


def _batched_numpy(
    X,
    fn: Callable,
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    outputs = []
    for start in range(0, X.shape[0], batch_size):
        outputs.append(np.asarray(fn(_dense_chunk(X, start, start + batch_size))))
    return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)


@dataclass
class Representation:
    encode: Callable[[np.ndarray], np.ndarray]
    decode: Callable[[np.ndarray], np.ndarray]
    latent_dim: int


def _load_representation(config: dict, arm, run_dir: Path) -> Representation:
    kind = config["representation"]

    if kind == "raw":
        return Representation(
            encode=lambda X: np.asarray(X, dtype=np.float32),
            decode=lambda Z: np.asarray(Z, dtype=np.float32),
            latent_dim=arm.n_genes,
        )

    if kind == "pca":
        from sklearn.decomposition import PCA

        state_path = run_dir / "pca_full_rank.npz"
        if state_path.exists():
            state = np.load(state_path)
            mean = state["mean"]
            components = state["components"]
        else:
            # Match linear_baselines.fit_pca exactly: the harness train pool is
            # float64 and the L=G endpoint uses sklearn's deterministic full SVD.
            pca = PCA(n_components=arm.n_genes, svd_solver="full", random_state=0)
            pca.fit(np.asarray(arm.train_pool, dtype=np.float64))
            mean = pca.mean_.astype(np.float64)
            components = pca.components_.astype(np.float64)
            np.savez_compressed(state_path, mean=mean, components=components)

        def encode(X):
            return (np.asarray(X, dtype=np.float64) - mean) @ components.T

        def decode(Z):
            return np.asarray(Z, dtype=np.float64) @ components + mean

        return Representation(encode, decode, int(components.shape[0]))

    import torch
    from torch import nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if kind == "linear_ae":
        class LinearAE(nn.Module):
            def __init__(self, genes: int):
                super().__init__()
                self.enc = nn.Linear(genes, genes, bias=True)
                self.dec = nn.Linear(genes, genes, bias=True)

        model = LinearAE(arm.n_genes).to(device)
        checkpoint = torch.load(_resolve(config["checkpoint"]), map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        encoder = model.enc
        decoder = model.dec
    else:
        if str(ABLATION_CELLOT) not in sys.path:
            sys.path.insert(0, str(ABLATION_CELLOT))
        from cellot.models import load_autoencoder_model
        from cellot.utils import load_config

        ae_config = load_config(_resolve(config["ae_config"]))
        model, _ = load_autoencoder_model(
            ae_config,
            restore=_resolve(config["checkpoint"]),
            device=device,
            input_dim=arm.n_genes,
        )
        model.eval()
        encoder = model.encode
        decoder = model.decode

    @torch.no_grad()
    def apply(X, layer):
        tensor = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
        return layer(tensor).detach().cpu().numpy()

    return Representation(
        encode=lambda X: apply(X, encoder),
        decode=lambda Z: apply(Z, decoder),
        latent_dim=int(config["latent_dim"]),
    )


def _write_latent_data(config: dict, rep: Representation, run_dir: Path) -> Path:
    import anndata as ad
    import pandas as pd

    latent_path = run_dir / "latent_data.h5ad"
    if latent_path.exists():
        return latent_path

    arm_id = harness.R1.resolve_arm(SPLIT, str(GENES), harness.R1.load_search_space())
    source_h5ad = (
        ABLATION / "data" / "processed" / "arms" / harness.R1.arm_h5ad_name(arm_id)
    )
    adata = ad.read_h5ad(source_h5ad)
    encoded = _batched_numpy(adata.X, rep.encode)
    latent = ad.AnnData(
        X=encoded,
        obs=adata.obs.copy(),
        var=pd.DataFrame(
            index=pd.Index([f"latent_{i}" for i in range(encoded.shape[1])], name="feature")
        ),
    )
    latent.write_h5ad(latent_path)
    return latent_path


def _write_ot_config(config: dict, latent_path: Path, run_dir: Path) -> Path:
    import yaml

    ot = config["ot"]
    payload = {
        "data": {
            "type": "cell",
            "path": str(latent_path),
            "source": "unst",
            "target": "LPS6",
            "condition": "condition",
        },
        "dataloader": {"batch_size": int(ot["batch_size"]), "shuffle": True},
        "datasplit": {"name": "precomputed"},
        "model": {
            "name": "cellot",
            "hidden_units": list(ot["hidden_units"]),
            "softplus_W_kernels": False,
            "kernel_init_fxn": {"name": "uniform", "b": 0.1},
            "g": {"fnorm_penalty": 1},
        },
        "optim": {
            "optimizer": "Adam",
            "lr": float(ot["lr"]),
            "weight_decay": 0,
            "beta1": 0.5,
            "beta2": 0.9,
        },
        "training": {
            "n_iters": int(ot["n_iters"]),
            "n_inner_iters": int(ot["n_inner_iters"]),
            "cache_freq": 1000,
            "eval_freq": 250,
            "logs_freq": 50,
            "seed": int(ot["seed"]),
            # The frozen precomputed arm has train/ood labels but no test split.
            # Carve the same deterministic validation fraction used by the AE
            # study so CellOT's checkpoint MMD has source+target test clouds.
            "val_fraction": 0.15,
            "val_seed": 0,
        },
        "device": "cuda" if os.environ.get("CELLOT_DEVICE", "cuda") == "cuda" else "cpu",
    }
    path = run_dir / "ot_config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _train_ot(ot_config: Path, run_dir: Path) -> None:
    checkpoint = run_dir / "cache" / "model.pt"
    status = run_dir / "cache" / "status"
    if checkpoint.exists() and status.exists() and status.read_text().strip() == "done":
        return

    gpu_python = Path(
        os.environ.get(
            "CELLOT_GPU_PYTHON",
            "/n/home01/jzhou1125/.conda/envs/CellOT_gpu/bin/python",
        )
    )
    python = gpu_python if gpu_python.exists() else Path(sys.executable)
    env = dict(os.environ)
    gpu_libs = AUTO_ROOT / ".gpu_libs"
    env["PYTHONPATH"] = f"{gpu_libs}:{ABLATION_CELLOT}"
    subprocess.run(
        [
            str(python),
            "scripts/train.py",
            "--config",
            str(ot_config),
            "--outdir",
            str(run_dir),
        ],
        cwd=ABLATION_CELLOT,
        env=env,
        check=True,
    )


def _transport_latent(config: dict, source_z: np.ndarray, run_dir: Path) -> np.ndarray:
    import torch

    if str(ABLATION_CELLOT) not in sys.path:
        sys.path.insert(0, str(ABLATION_CELLOT))
    from cellot.models import load_cellot_model
    from cellot.utils import load_config

    ot_config = load_config(run_dir / "ot_config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_cellot_model(
        ot_config,
        restore=run_dir / "cache" / "model.pt",
        device=device,
        input_dim=int(config["latent_dim"]),
    )
    _, g = model
    g.eval()
    outputs = []
    for start in range(0, len(source_z), 1024):
        inputs = torch.as_tensor(
            source_z[start : start + 1024], dtype=torch.float32, device=device
        ).requires_grad_(True)
        outputs.append(g.transport(inputs).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _pergene_r2(X: np.ndarray, Xhat: np.ndarray) -> float:
    xc = X - X.mean(0)
    yc = Xhat - Xhat.mean(0)
    numerator = (xc * yc).sum(0)
    denominator = np.sqrt((xc**2).sum(0) * (yc**2).sum(0))
    valid = denominator > 1e-12
    return float(np.mean((numerator[valid] / denominator[valid]) ** 2))


def _reconstruction_metrics(rep: Representation, arm) -> dict:
    rng = np.random.default_rng(0)
    train = arm.train_pool
    if len(train) > 10000:
        train = train[rng.choice(len(train), 10000, replace=False)]
    target = arm.target

    train_hat = _batched_numpy(train, lambda X: rep.decode(rep.encode(X)))
    target_hat = _batched_numpy(target, lambda X: rep.decode(rep.encode(X)))
    target_mmd = honest_metrics.mmd_two_sample_mean(
        target_hat,
        target,
        ncells_list=(30, 50, 80),
        random_state=0,
    )
    return {
        "recon_train_mse": float(np.mean((train - train_hat) ** 2)),
        "recon_train_r2_pergene": _pergene_r2(train, train_hat),
        "recon_target_mse": float(np.mean((target - target_hat) ** 2)),
        "recon_target_r2_pergene": _pergene_r2(target, target_hat),
        "recon_target_mmd_self": float(target_mmd[80]),
    }


def run(config_path: Path) -> Path:
    config = json.loads(config_path.read_text())
    expected = _hash_config(config)
    if config.get("ot_exp_id") != expected:
        raise ValueError(
            f"config identity mismatch: stored={config.get('ot_exp_id')} computed={expected}"
        )
    source_status, note = _source_status(config)
    if source_status != "ready":
        raise FileNotFoundError(note)

    run_dir = RUNS / expected
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiment.json").write_text(json.dumps(config, indent=2) + "\n")

    arm = harness.load_arm(SPLIT, str(GENES))
    rep = _load_representation(config, arm, run_dir)
    latent_path = _write_latent_data(config, rep, run_dir)
    ot_config = _write_ot_config(config, latent_path, run_dir)
    _train_ot(ot_config, run_dir)

    source_z = _batched_numpy(arm.source, rep.encode)
    pred_z = _transport_latent(config, source_z, run_dir)
    prediction = _batched_numpy(pred_z, rep.decode)
    metrics = honest_metrics.compute_honest_metrics(
        prediction,
        arm.target,
        arm.source,
        encode=lambda X: _batched_numpy(X, rep.encode),
        decode=lambda Z: _batched_numpy(Z, rep.decode),
        imputed_latent=pred_z,
        random_state=0,
    )
    reconstruction = _reconstruction_metrics(rep, arm)
    if not np.isclose(
        reconstruction["recon_target_mmd_self"],
        metrics["mmd_ae_recon_floor"],
        rtol=1e-10,
        atol=1e-12,
    ):
        raise AssertionError(
            "target reconstruction MMD does not match the decoded-frame floor; "
            "prediction and decoded references are not using identical projectors"
        )
    metrics.update(reconstruction)
    metrics.update(
        {
            "round": config["round"],
            "rung_id": config.get("rung_id", ""),
            "representation": config["representation"],
            "representation_id": config["representation_id"],
            "recipe": config["recipe"],
            "latent_dim": int(config["latent_dim"]),
            "ot_exp_id": expected,
            "status": "ok",
            "run_dir": _rel(run_dir),
        }
    )
    output = run_dir / "metrics.json"
    output.write_text(json.dumps(metrics, indent=2) + "\n")
    return output


def _mean_shift_by_representation() -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    ladder_path = RESULTS / "representation_ladder_g2000_scgen.csv"
    with open(ladder_path, newline="") as handle:
        ladder = list(csv.DictReader(handle))
    by_id["raw_g2000_scgen"] = next(row for row in ladder if row["representation"] == "raw")
    by_id["pca_full_2000_scgen"] = next(
        row for row in ladder if row["representation"] == "pca"
    )
    by_id["linear_ae_2000_scgen_wd0_lr0.001"] = next(
        row for row in ladder if row["representation"] == "linear_ae"
    )

    experiments_path = AUTO_ROOT / "results" / "experiments.csv"
    with open(experiments_path, newline="") as handle:
        experiments = {row["exp_id"]: row for row in csv.DictReader(handle)}
    controlled_path = RESULTS / "controlled_latent_sweep_seed0.csv"
    with open(controlled_path, newline="") as handle:
        controlled = {row["exp_id"]: row for row in csv.DictReader(handle)}
    for exp_id in ("0a6ec2a23117", "b9282d6bdf19", "c96019c2c07a", "13b5b7987023"):
        by_id[exp_id] = controlled.get(exp_id, experiments.get(exp_id, {}))
    return by_id


def summarize(round_number: int) -> Path:
    rows = []
    mean_shift = _mean_shift_by_representation()
    for config in round_entries(round_number):
        run_dir = RUNS / config["ot_exp_id"]
        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        ot = config["ot"]
        source_status, provenance_note = _source_status(config)
        baseline = mean_shift.get(config["representation_id"], {})
        rows.append(
            {
                "round": f"round{round_number}",
                "rung_id": config.get("rung_id", ""),
                "representation": config["representation"],
                "representation_id": config["representation_id"],
                "recipe": config["recipe"],
                "latent_dim": config["latent_dim"],
                "exp_id": config["ot_exp_id"],
                "ot_exp_id": config["ot_exp_id"],
                "status": metrics.get(
                    "status", "pending" if source_status == "ready" else source_status
                ),
                "provenance_note": provenance_note,
                "checkpoint": config.get("checkpoint", ""),
                "ae_config": config.get("ae_config", ""),
                "ot_config": _rel(run_dir / "ot_config.yaml"),
                "ot_hidden_units": json.dumps(ot["hidden_units"]),
                "ot_lr": ot["lr"],
                "ot_batch_size": ot["batch_size"],
                "ot_n_iters": ot["n_iters"],
                "ot_n_inner_iters": ot["n_inner_iters"],
                "ot_seed": ot["seed"],
                **{
                    field: metrics.get(field, "")
                    for field in SUMMARY_FIELDS
                    if field
                    not in {
                        "round",
                        "rung_id",
                        "representation",
                        "representation_id",
                        "recipe",
                        "latent_dim",
                        "exp_id",
                        "ot_exp_id",
                        "status",
                        "provenance_note",
                        "checkpoint",
                        "ae_config",
                        "ot_config",
                        "ot_hidden_units",
                        "ot_lr",
                        "ot_batch_size",
                        "ot_n_iters",
                        "ot_n_inner_iters",
                        "ot_seed",
                        "mean_shift_frac_gap_closed",
                        "mean_shift_frac_r2_closed",
                        "mean_shift_frac_gap_closed_decoded",
                        "mean_shift_frac_r2_closed_decoded",
                        "mean_shift_mean_js",
                    }
                },
                "mean_shift_frac_gap_closed": baseline.get("frac_gap_closed", ""),
                "mean_shift_frac_r2_closed": baseline.get("frac_r2_closed", ""),
                "mean_shift_frac_gap_closed_decoded": baseline.get(
                    "frac_gap_closed_decoded", ""
                ),
                "mean_shift_frac_r2_closed_decoded": baseline.get(
                    "frac_r2_closed_decoded", ""
                ),
                "mean_shift_mean_js": baseline.get("mean_js", ""),
                "run_dir": _rel(run_dir),
            }
        )

    output = (
        RESULTS / "ot_ladder_g2000_scgen.csv"
        if round_number == 1
        else RESULTS / f"icnn_ot_round{round_number}_seed0.csv"
    )
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--round", type=int, choices=(1, 2, 3), required=True)

    one = sub.add_parser("run")
    one.add_argument("--config", type=Path, required=True)

    summary = sub.add_parser("summarize")
    summary.add_argument("--round", type=int, choices=(1, 2, 3), required=True)

    args = parser.parse_args()
    if args.mode == "generate":
        manifest, paths = generate(args.round)
        print(f"[icnn-ot] round {args.round}: {len(paths)} pending configs -> {manifest}")
    elif args.mode == "run":
        print(f"[icnn-ot] wrote {run(args.config)}")
    else:
        print(f"[icnn-ot] wrote {summarize(args.round)}")


if __name__ == "__main__":
    main()
