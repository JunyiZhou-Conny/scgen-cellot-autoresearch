#!/usr/bin/env python3
"""D1 identity ceiling (PLAN_recon_diagnostics.md).

D1a (CPU): PCA(L=G) + mean-predictor round-trips — prove metric/data allow MSE→0.
D1b (GPU configs): deep scGen AE @ L=G with early-stop OFF; plus a standalone
linear AE (Linear→Linear, no ReLU) trained here.

Usage:
    # D1a only (CPU, minutes)
    ABLATION_ROOT=... python ae_study/identity_ceiling.py --mode controls

    # Train linear AE @ L=G (GPU/CPU torch)
    ABLATION_ROOT=... python ae_study/identity_ceiling.py --mode linear_ae \\
        --genes 2000 --splits scgen --device cuda --n-iters 50000 \\
        --score-transport

    # Re-score a persisted linear AE without retraining
    ABLATION_ROOT=... python ae_study/identity_ceiling.py --mode linear_transport \\
        --genes 2000 --splits scgen --device cuda

    # Write deep_ae identity configs + GPU manifest (does NOT submit)
    python ae_study/identity_ceiling.py --mode deep_configs --print-submit
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

AE_STUDY_DIR = Path(__file__).resolve().parent
AUTO_ROOT = AE_STUDY_DIR.parent
for p in (str(AE_STUDY_DIR), str(AUTO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, str(p))

import harness  # noqa: E402
import honest_metrics  # noqa: E402
import run_one_experiment as R1  # noqa: E402
import schema  # noqa: E402

RESULTS = AE_STUDY_DIR / "results"
OUT_CSV = RESULTS / "identity_ceiling.csv"
CHECKPOINTS = RESULTS / "checkpoints"
OUTDIR = AUTO_ROOT / "configs" / "generated" / "identity_ceiling"
MANIFEST = AUTO_ROOT / "results" / "logs" / "identity_ceiling.manifest"
TRAIN_CAP = 10000

FIELDS = [
    "exp_id", "tier", "rung", "split", "gene_space", "latent_dim",
    "hidden_units", "lr", "weight_decay", "n_iters", "cloud",
    "n_cells", "recon_mse", "recon_r2_pergene", "recon_mmd_self",
    "status", "note",
]


def _pergene_r2(x: np.ndarray, xhat: np.ndarray) -> float:
    xc = x - x.mean(0)
    yc = xhat - xhat.mean(0)
    num = (xc * yc).sum(0)
    den = np.sqrt((xc**2).sum(0) * (yc**2).sum(0))
    valid = den > 1e-12
    if not valid.any():
        return float("nan")
    r = num[valid] / den[valid]
    return float(np.mean(r**2))


def _subsample(X: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if len(X) <= n:
        return X
    rng = np.random.default_rng(seed)
    return X[rng.choice(len(X), n, replace=False)]


def _append_rows(rows: list[dict]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    existing = []
    if OUT_CSV.exists():
        with open(OUT_CSV, newline="") as f:
            existing = list(csv.DictReader(f))
    replace = {(r["exp_id"], r["cloud"]) for r in rows}
    kept = [r for r in existing if (r["exp_id"], r["cloud"]) not in replace]
    merged = kept + rows
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged)


def _upsert_transport_row(row: dict) -> None:
    """Replace one AE-study transport row by exp_id (requeue/idempotency safe)."""
    path = harness.DEFAULT_CSV
    existing = [r for r in schema.read_rows(path) if r.get("exp_id") != row["exp_id"]]
    schema.ensure_csv(path)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=schema.CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing + [row])


def _score_clouds(exp_id: str, meta: dict, clouds: dict[str, np.ndarray],
                  predict_fn) -> list[dict]:
    rows = []
    for name, X in clouds.items():
        xhat = predict_fn(X)
        mmd = honest_metrics.mmd_two_sample_mean(
            xhat, X, ncells_list=(30, 50, 80), random_state=0
        )
        mmd_head = mmd.get(80, next(iter(mmd.values()), float("nan"))) if mmd else float("nan")
        rows.append({
            "exp_id": exp_id,
            "tier": "identity_ceiling",
            "rung": meta["rung"],
            "split": meta["split"],
            "gene_space": meta["gene_space"],
            "latent_dim": meta.get("latent_dim", ""),
            "hidden_units": meta.get("hidden_units", ""),
            "lr": meta.get("lr", ""),
            "weight_decay": meta.get("weight_decay", ""),
            "n_iters": meta.get("n_iters", ""),
            "cloud": name,
            "n_cells": int(len(X)),
            "recon_mse": float(np.mean((X - xhat) ** 2)),
            "recon_r2_pergene": _pergene_r2(X, xhat),
            "recon_mmd_self": mmd_head,
            "status": "ok",
            "note": meta.get("note", ""),
        })
    return rows


# ---------------------------------------------------------------------------
# D1a — PCA / mean controls
# ---------------------------------------------------------------------------

def run_controls(genes: list[int], splits: list[str]) -> None:
    from sklearn.decomposition import PCA

    for g in genes:
        for split in splits:
            arm = harness.load_arm(split, str(g))
            train = _subsample(arm.train_pool, TRAIN_CAP, seed=0)
            clouds = {
                "train": train,
                "source": arm.source,
                "target": arm.target,
            }
            G = arm.n_genes
            print(f"[D1a] G={G} {split}  train_n={len(train)}")

            # Mean predictor
            mu = train.mean(0, keepdims=True)

            def pred_mean(X, mu=mu):
                return np.repeat(mu, len(X), axis=0)

            rows = _score_clouds(
                f"mean_{g}_{split}",
                {"rung": "mean_predictor", "split": split, "gene_space": g,
                 "latent_dim": 0, "note": "predict gene-wise train mean"},
                clouds, pred_mean,
            )
            _append_rows(rows)
            print(f"  mean_predictor  train_mse={rows[0]['recon_mse']:.6f}  "
                  f"train_r2={rows[0]['recon_r2_pergene']:.4f}")

            # PCA full rank (L=G) — linear identity ceiling
            # n_components cannot exceed min(n_samples, n_features)
            ncomp = min(G, len(train))
            pca = PCA(n_components=ncomp, random_state=0, svd_solver="randomized")
            pca.fit(train)

            def pred_pca(X, pca=pca):
                return pca.inverse_transform(pca.transform(X))

            rows = _score_clouds(
                f"pca_full_{g}_{split}",
                {"rung": "pca_L=G", "split": split, "gene_space": g,
                 "latent_dim": ncomp,
                 "note": f"PCA n_components={ncomp} (full rank given train subsample)"},
                clouds, pred_pca,
            )
            _append_rows(rows)
            print(f"  pca_L=G(n={ncomp}) train_mse={rows[0]['recon_mse']:.6e}  "
                  f"train_r2={rows[0]['recon_r2_pergene']:.6f}")


# ---------------------------------------------------------------------------
# D1b — linear AE (standalone torch)
# ---------------------------------------------------------------------------
def _linear_checkpoint(g: int, split: str, lr: float, weight_decay: float) -> Path:
    tag = f"g{g}_{split}_lr{lr:g}_wd{weight_decay:g}".replace("+", "")
    return CHECKPOINTS / f"linear_ae_{tag}.pt"


def _linear_transport_exp_id(g: int, split: str, lr: float, weight_decay: float) -> str:
    blob = f"linear_ae_transport|{g}|{split}|{lr:g}|{weight_decay:g}|seed0"
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def run_linear_ae(genes: list[int], splits: list[str], *, device: str,
                  n_iters: int, lr: float, batch_size: int, weight_decay: float,
                  score_transport: bool = False, reuse_checkpoint: bool = False,
                  train_if_missing: bool = True) -> None:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch_device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    print(f"[linear_ae] device={torch_device}")

    class LinearAE(nn.Module):
        def __init__(self, g: int):
            super().__init__()
            self.enc = nn.Linear(g, g, bias=True)
            self.dec = nn.Linear(g, g, bias=True)

        def forward(self, x):
            return self.dec(self.enc(x))

    for g in genes:
        for split in splits:
            arm = harness.load_arm(split, str(g))
            G = arm.n_genes
            assert G == g
            train = _subsample(arm.train_pool, TRAIN_CAP, seed=0)
            torch.manual_seed(0)
            np.random.seed(0)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(0)
            model = LinearAE(G).to(torch_device)
            ckpt_path = _linear_checkpoint(G, split, lr, weight_decay)
            loaded = reuse_checkpoint and ckpt_path.exists()
            if loaded:
                ckpt = torch.load(ckpt_path, map_location=torch_device)
                expected = {
                    "genes": G,
                    "split": split,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "n_iters": n_iters,
                    "seed": 0,
                }
                mismatched = {
                    key: (ckpt.get(key), value)
                    for key, value in expected.items()
                    if ckpt.get(key) != value
                }
                if mismatched:
                    raise ValueError(
                        f"linear-AE checkpoint metadata mismatch at {ckpt_path}: "
                        f"{mismatched}"
                    )
                model.load_state_dict(ckpt["model_state"])
                print(f"  [G={G} {split}] loaded {ckpt_path}")
            else:
                if not train_if_missing:
                    raise FileNotFoundError(
                        f"linear-AE checkpoint missing: {ckpt_path}; "
                        "run --mode linear_ae first"
                    )
                Xtr = torch.tensor(train, dtype=torch.float32)
                generator = torch.Generator().manual_seed(0)
                loader = DataLoader(
                    TensorDataset(Xtr),
                    batch_size=batch_size,
                    shuffle=True,
                    generator=generator,
                )
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                model.train()
                last_mse = None
                step = 0
                while step < n_iters:
                    for (xb,) in loader:
                        xb = xb.to(torch_device)
                        opt.zero_grad()
                        xhat = model(xb)
                        loss = torch.mean((xhat - xb) ** 2)
                        loss.backward()
                        opt.step()
                        last_mse = float(loss.item())
                        step += 1
                        if step % 2000 == 0 or step == 1:
                            print(
                                f"  [G={G} {split}] step={step} "
                                f"batch_mse={last_mse:.6e}",
                                flush=True,
                            )
                        if step >= n_iters:
                            break
                CHECKPOINTS.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "genes": G,
                        "split": split,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "n_iters": n_iters,
                        "seed": 0,
                    },
                    ckpt_path,
                )
                print(f"  [G={G} {split}] saved {ckpt_path}")

            model.eval()

            @torch.no_grad()
            def apply_layer(X, layer):
                outs = []
                xt = torch.tensor(X, dtype=torch.float32)
                for i in range(0, len(xt), 4096):
                    outs.append(layer(xt[i:i + 4096].to(torch_device)).cpu().numpy())
                return np.concatenate(outs, axis=0)

            def predict(X):
                return apply_layer(X, model)

            def encode(X):
                return apply_layer(X, model.enc)

            def decode(Z):
                return apply_layer(Z, model.dec)

            clouds = {
                "train": train,
                "source": arm.source,
                "target": arm.target,
            }
            eid = f"linear_ae_{g}_{split}_wd{weight_decay}_lr{lr}"
            rows = _score_clouds(
                eid,
                {"rung": "linear_ae", "split": split, "gene_space": g,
                 "latent_dim": G, "hidden_units": "Linear-Linear",
                 "lr": lr, "weight_decay": weight_decay, "n_iters": n_iters,
                 "note": "no ReLU; L=G; standalone torch"},
                clouds, predict,
            )
            _append_rows(rows)
            print(f"[linear_ae DONE] G={G} {split} train_mse={rows[0]['recon_mse']:.6e} "
                  f"train_r2={rows[0]['recon_r2_pergene']:.6f}")

            if score_transport:
                z_train = encode(arm.train_pool)
                labels = arm.train_labels
                delta = (
                    z_train[labels == arm.target_label].mean(0)
                    - z_train[labels == arm.source_label].mean(0)
                )
                pred = decode(encode(arm.source) + delta)
                metrics = harness.score(pred, arm, encode=encode, decode=decode, random_state=0)
                target_recon = next(r for r in rows if r["cloud"] == "target")
                if not np.isclose(
                    target_recon["recon_mmd_self"],
                    metrics["mmd_ae_recon_floor"],
                    rtol=1e-10,
                    atol=1e-12,
                ):
                    raise AssertionError(
                        "linear-AE target reconstruction MMD does not match "
                        "the decoded-frame floor"
                    )
                transport_id = _linear_transport_exp_id(G, split, lr, weight_decay)
                meta = {
                    "exp_id": transport_id,
                    "tier": "identity_ceiling",
                    "prediction": "linear_ae",
                    "pipeline": "linear_encoder",
                    "latent_dim": G,
                    "hidden_units": "Linear-Linear",
                    "delta_field": "identity_rung",
                    "delta_value": "linear_ae_L=G",
                    "n_pred_cells": int(len(pred)),
                    "n_iters": n_iters,
                    "run_dir": str(ckpt_path.relative_to(AUTO_ROOT)),
                }
                row = harness.to_row(meta, arm, metrics, status="ok", wall_sec=0.0)
                _upsert_transport_row(row)
                print(
                    f"[linear_ae TRANSPORT] exp_id={transport_id} "
                    f"raw_fgc={row['frac_gap_closed']:+.3f} "
                    f"decoded_fgc={row['frac_gap_closed_decoded']:+.3f} "
                    f"mean_js={row['mean_js']:.3f}"
                )


# ---------------------------------------------------------------------------
# D1b — deep AE configs for the existing GPU train path
# ---------------------------------------------------------------------------

def write_deep_configs(genes: list[int], splits: list[str], print_submit: bool) -> None:
    from run_one_experiment import exp_id_from_config, resolve_arm, load_search_space

    OUTDIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    space = load_search_space()
    lines = []
    specs = []
    for g in genes:
        for split in splits:
            for lr, wd, tag in [
                (1e-3, 0.0, "lr1e-3_wd0"),
                (1e-4, 0.0, "lr1e-4_wd0"),
                (1e-3, 1e-5, "lr1e-3_wd1e-5"),  # Phase-4-like control
            ]:
                L = g
                hu = [max(512, 2 * L), max(512, 2 * L)]
                arm = resolve_arm(split, str(g), space)
                cfg = {
                    "_tier": "identity_ceiling",
                    "baseline_id": arm,
                    "split": split,
                    "gene_space": str(g),
                    "pipeline": "cellot_ae_transport_scgen",
                    "prediction": "transport_scgen",
                    "latent_dim": L,
                    "hidden_units": hu,
                    "beta": 0.0,
                    "dropout": 0.0,
                    "split_seed": 0,
                    "n_iters": 100000,
                    "eval_freq": 2500,
                    "val_fraction": 0.15,
                    "val_seed": 0,
                    # early_stop omitted => off
                    "lr": lr,
                    "weight_decay": wd,
                    "delta_field": "identity_rung",
                    "delta_value": f"deep_ae_L=G_{tag}",
                }
                eid = exp_id_from_config(cfg)
                if schema.has_ok(eid):
                    print(f"  skip already-ok {eid} {tag}")
                    continue
                path = OUTDIR / f"{eid}_g{g}_{split}_{tag}.json"
                path.write_text(json.dumps(cfg, indent=2))
                lines.append(str(path))
                specs.append((g, split, tag, eid))
                print(f"  wrote {path.name}")

    MANIFEST.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"[deep_configs] {len(lines)} configs -> {MANIFEST}")
    if print_submit and lines:
        print("\nSubmit with:")
        print(f"  export ABLATION_ROOT=/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-ablation")
        print(f"  # bump mem for L=G wide nets")
        print(f"  AR_GPU_TIME=12:00:00 AR_GPU_CONCURRENCY=3 \\")
        print(f"    bash slurm/submit_manifest_gpu.sh {MANIFEST.relative_to(AUTO_ROOT)} ar-identity")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=[
        "controls", "linear_ae", "linear_transport", "deep_configs", "all_cpu"
    ],
                    default="controls")
    ap.add_argument("--genes", type=int, nargs="+", default=[2000])
    ap.add_argument("--splits", nargs="+", default=["scgen"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-iters", type=int, default=50000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--score-transport", action="store_true")
    ap.add_argument("--reuse-checkpoint", action="store_true")
    ap.add_argument("--print-submit", action="store_true")
    args = ap.parse_args()

    if args.mode in ("controls", "all_cpu"):
        run_controls(args.genes, args.splits)
    if args.mode in ("linear_ae", "all_cpu"):
        run_linear_ae(
            args.genes, args.splits,
            device=args.device, n_iters=args.n_iters, lr=args.lr,
            batch_size=args.batch_size, weight_decay=args.weight_decay,
            score_transport=args.score_transport,
            reuse_checkpoint=args.reuse_checkpoint,
        )
    if args.mode == "linear_transport":
        run_linear_ae(
            args.genes, args.splits,
            device=args.device, n_iters=args.n_iters, lr=args.lr,
            batch_size=args.batch_size, weight_decay=args.weight_decay,
            score_transport=True, reuse_checkpoint=True, train_if_missing=False,
        )
    if args.mode == "deep_configs":
        write_deep_configs(args.genes, args.splits, args.print_submit)


if __name__ == "__main__":
    main()
