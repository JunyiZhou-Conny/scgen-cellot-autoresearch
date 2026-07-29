#!/usr/bin/env python3
"""Shared evaluation harness for the AE-study baseline ladder (§1 of PLAN.md).

The metric-PARITY contract: every rung (raw_shift, pca_arith, gaussian_ot, neural
scGen) on every arm is scored by the SAME honest_metrics protocol the 96 neural runs
used — identical eval manifests, random_state=0, ncells={30,50,80}, 50 RBF gammas.
Parity is guaranteed by *reusing* honest_metrics.compute_honest_metrics, never
reimplementing MMD/R^2 here.

Usage (from a phase script, ABLATION_ROOT set, CellOT/analysis env):

    import harness
    arm = harness.load_arm("scgen", "1000")          # source/target/train clouds
    metrics = harness.score(pred, arm, encode=enc, decode=dec)   # enc/dec optional
    row = harness.to_row(meta, arm, metrics, status="ok", wall_sec=0.0)
    harness.append_row(row)                            # -> results/ae_study.csv

`encode`/`decode` are numpy->numpy callables (e.g. pca.transform / pca.inverse_transform,
or the neural AE encode/decode). If omitted, only the raw frame + raw R^2 are computed
(correct for gene-space models like raw_shift).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

AE_STUDY_DIR = Path(__file__).resolve().parent
AUTO_ROOT = AE_STUDY_DIR.parent
if str(AUTO_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTO_ROOT))

import schema  # noqa: E402
import honest_metrics  # noqa: E402
import run_one_experiment as R1  # noqa: E402  (reuse arm resolution helpers)

RESULTS_DIR = AE_STUDY_DIR / "results"
DEFAULT_CSV = RESULTS_DIR / "ae_study.csv"


def ablation_root() -> Path:
    return R1.ablation_root()


@dataclass
class ArmData:
    """One arm's evaluation clouds + identity, all dense float64 numpy."""

    arm: str
    split: str
    gene_space: str
    source: np.ndarray  # eval source manifest cells (control / rat-unst)
    target: np.ndarray  # eval target manifest cells (treated / rat-LPS6)
    train_pool: np.ndarray  # split=='train' cells (the AE / PCA fit pool)
    train_labels: np.ndarray  # condition label per train_pool cell (for the shift)
    var_names: np.ndarray
    condition_key: str
    source_label: str
    target_label: str
    n_genes: int


def _dense(x) -> np.ndarray:
    try:
        from scipy import sparse

        if sparse.issparse(x):
            x = x.toarray()
    except Exception:
        pass
    return np.asarray(x, dtype=np.float64)


def load_arm(split: str, gene_space: str) -> ArmData:
    """Load an arm's clouds. gene_space in {250,500,1000,2000,4000,6619} (str or int).

    Uses the SAME arm resolution + eval manifests as run_one_experiment, so the
    source/target clouds are byte-identical to what the neural runs were scored on.
    """
    import anndata as ad
    import pandas as pd

    abl = ablation_root()
    space = R1.load_search_space()
    arm = R1.resolve_arm(split, str(gene_space), space)
    h5ad = abl / "data/processed/arms" / R1.arm_h5ad_name(arm)
    src_m, tgt_m = R1.arm_manifest_names(arm)

    src_names = pd.read_csv(abl / "data/manifests" / src_m)["barcode"].astype(str).tolist()
    tgt_names = pd.read_csv(abl / "data/manifests" / tgt_m)["barcode"].astype(str).tolist()

    adata = ad.read_h5ad(h5ad)
    # condition key: cross-species arms use "condition" with unst/LPS6 (see 02_prepare_data)
    cond_key = "condition"
    source_label, target_label = "unst", "LPS6"

    source = _dense(adata[src_names].X)
    target = _dense(adata[tgt_names].X)
    train_mask = (adata.obs["split"] == "train").values
    train_pool = _dense(adata[train_mask].X)
    train_labels = adata.obs.loc[train_mask, cond_key].astype(str).values

    return ArmData(
        arm=arm,
        split=split,
        gene_space=str(gene_space),
        source=source,
        target=target,
        train_pool=train_pool,
        train_labels=train_labels,
        var_names=np.asarray(adata.var_names),
        condition_key=cond_key,
        source_label=source_label,
        target_label=target_label,
        n_genes=int(adata.n_vars),
    )


def gene_shift(arm: ArmData) -> np.ndarray:
    """Δ = mean(target-label train cells) − mean(source-label train cells), gene space."""
    lab = arm.train_labels
    tgt = arm.train_pool[lab == arm.target_label].mean(axis=0)
    src = arm.train_pool[lab == arm.source_label].mean(axis=0)
    return np.asarray(tgt - src, dtype=np.float64)


def score(
    pred: np.ndarray,
    arm: ArmData,
    *,
    encode: Callable[[np.ndarray], np.ndarray] | None = None,
    decode: Callable[[np.ndarray], np.ndarray] | None = None,
    random_state: int = 0,
) -> dict:
    """Route a prediction through the shared honest_metrics protocol.

    encode/decode (optional) enable the decoded + latent frames (encoder rungs).
    Omit them for gene-space models (raw_shift) -> raw frame + raw R^2 only.
    """
    return honest_metrics.compute_honest_metrics(
        np.asarray(pred, dtype=np.float64),
        arm.target,
        arm.source,
        encode=encode,
        decode=decode,
        random_state=random_state,
    )


def to_row(meta: dict, arm: ArmData, metrics: dict, *, status: str = "ok",
           wall_sec: float = 0.0) -> dict:
    """Flatten (meta + honest metrics) into an experiments.csv-schema row.

    `meta` supplies the config-side fields; sensible defaults fill the rest so the
    row aligns with schema.CSV_FIELDS and merges with experiments.csv.
    """
    row = {
        "exp_id": meta.get("exp_id", ""),
        "tier": meta.get("tier", "ae_study"),
        "baseline_id": meta.get("baseline_id", arm.arm),
        "delta_field": meta.get("delta_field", ""),
        "delta_value": meta.get("delta_value", ""),
        "split": arm.split,
        "gene_space": arm.gene_space,
        "pipeline": meta.get("pipeline", ""),
        "prediction": meta.get("prediction", ""),
        "latent_dim": meta.get("latent_dim", ""),
        "hidden_units": meta.get("hidden_units", ""),
        "beta": meta.get("beta", ""),
        "split_seed": meta.get("split_seed", 0),
        "n_iters": meta.get("n_iters", ""),
        "arm": arm.arm,
        "status": status,
        "r_all": "",
        "r2_all": "",
        "r_50": "",
        "r2_50": "",
        "r_100": "",
        "r2_100": "",
        "frac_gap_closed_decoded": metrics.get("frac_gap_closed_decoded", ""),
        "frac_r2_closed_decoded": metrics.get("frac_r2_closed_decoded", ""),
        "mean_js": metrics.get("mean_js", ""),
        "frac_gap_closed_latent": metrics.get("frac_gap_closed_latent", ""),
        "frac_gap_closed": metrics.get("frac_gap_closed", ""),
        "frac_r2_closed": metrics.get("frac_r2_closed", ""),
        "headline_ncells": metrics.get("headline_ncells", ""),
        "n_pred_cells": meta.get("n_pred_cells", ""),
        "n_true_cells": int(len(arm.target)),
        "wall_sec": round(wall_sec, 1),
        "run_dir": meta.get("run_dir", ""),
    }
    return row


def append_row(row: dict, csv_path: Path = DEFAULT_CSV) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    schema.append_row(row, path=Path(csv_path))


# --------------------------------------------------------------------- selftest
def _selftest() -> int:
    """Parity proof: recompute raw_shift on scgen/1000 and compare to the stored
    experiments.csv raw_shift row (arm B). MMD is subsampled so allow a tolerance."""
    arm = load_arm("scgen", "1000")
    pred = arm.source + gene_shift(arm)
    m = score(pred, arm)  # gene-space model: raw frame only

    stored = None
    for r in schema.read_rows():
        if (r.get("tier") == "auto_genecount" and r.get("gene_space") == "1000"
                and r.get("split") == "scgen" and r.get("prediction") == "raw_shift"):
            stored = r
            break

    print("=== harness parity selftest (raw_shift, scgen/1000) ===")
    print(f"  recomputed: frac_gap_closed={m['frac_gap_closed']:.4f} "
          f"frac_r2_closed={m['frac_r2_closed']:.4f} mean_js={m['mean_js']:.4f}")
    ok = True
    if stored is not None:
        s_fgc, s_js = float(stored["frac_gap_closed"]), float(stored["mean_js"])
        print(f"  stored:     frac_gap_closed={s_fgc:.4f} mean_js={s_js:.4f}")
        # mean_js is deterministic (no subsampling) -> tight; MMD frac -> looser.
        if abs(m["mean_js"] - s_js) > 1e-6:
            print("  FAIL: mean_js drift"); ok = False
        if abs(m["frac_gap_closed"] - s_fgc) > 0.05:
            print("  FAIL: frac_gap_closed drift > 0.05 (MMD subsample)"); ok = False
    else:
        print("  (no stored raw_shift row found — skipping comparison)")
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_selftest())
