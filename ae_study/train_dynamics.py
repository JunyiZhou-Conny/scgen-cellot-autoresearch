#!/usr/bin/env python3
"""D0 (PLAN_recon_diagnostics.md): mine cache/scalars for train/eval MSE curves.

For every latent_sweep run with cache/scalars, report whether reconstruction loss
plateaued, early-stopped, or blew up.

Usage:
    python ae_study/train_dynamics.py
    python ae_study/train_dynamics.py --tier latent_sweep
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AE_STUDY_DIR = Path(__file__).resolve().parent
AUTO_ROOT = AE_STUDY_DIR.parent
if str(AUTO_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTO_ROOT))

import schema  # noqa: E402

RESULTS = AE_STUDY_DIR / "results"
OUT_CSV = RESULTS / "train_dynamics.csv"

FIELDS = [
    "exp_id", "tier", "split", "gene_space", "latent_dim", "hidden_units",
    "job_status", "cache_status", "n_iters_cfg",
    "train_n_logs", "train_step_first", "train_step_last",
    "train_mse_first", "train_mse_last", "train_mse_min", "train_mse_min_step",
    "train_late_mean", "train_prev_mean", "train_late_delta", "train_trend",
    "eval_n_logs", "eval_mse_first", "eval_mse_last", "eval_mse_min", "eval_mse_min_step",
    "early_stop_fired", "unstable", "note",
]


def _curve(store_path: Path, which: str):
    try:
        df = pd.read_hdf(store_path, which)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    if "mse" not in df.columns:
        return None
    steps = df.index.to_numpy(dtype=float)
    mse = df["mse"].to_numpy(dtype=float)
    return steps, mse


def summarize(row: dict) -> dict:
    rd = AUTO_ROOT / row["run_dir"]
    sc = rd / "cache" / "scalars"
    status_path = rd / "cache" / "status"
    cache_status = status_path.read_text().strip() if status_path.exists() else ""
    out = {
        "exp_id": row["exp_id"],
        "tier": row["tier"],
        "split": row["split"],
        "gene_space": row["gene_space"],
        "latent_dim": row["latent_dim"],
        "hidden_units": row.get("hidden_units", ""),
        "job_status": row.get("status", ""),
        "cache_status": cache_status,
        "n_iters_cfg": row.get("n_iters", ""),
        "train_n_logs": "",
        "train_step_first": "",
        "train_step_last": "",
        "train_mse_first": "",
        "train_mse_last": "",
        "train_mse_min": "",
        "train_mse_min_step": "",
        "train_late_mean": "",
        "train_prev_mean": "",
        "train_late_delta": "",
        "train_trend": "",
        "eval_n_logs": "",
        "eval_mse_first": "",
        "eval_mse_last": "",
        "eval_mse_min": "",
        "eval_mse_min_step": "",
        "early_stop_fired": "",
        "unstable": "",
        "note": "",
    }
    if not sc.exists():
        out["note"] = "no_scalars"
        return out

    tr = _curve(sc, "train")
    if tr is None:
        out["note"] = "train_unreadable"
        return out
    steps, mse = tr
    n = len(mse)
    k = max(5, n // 5)
    late = float(np.mean(mse[-k:]))
    prev = float(np.mean(mse[-2 * k : -k])) if n > 2 * k else float(np.mean(mse[: max(1, n // 2)]))
    delta = late - prev
    if late > 1.0 or float(np.max(mse)) > 10.0 * max(float(np.min(mse)), 1e-8):
        trend = "unstable"
        unstable = True
    elif delta < -1e-4:
        trend = "falling"
        unstable = False
    elif delta > 1e-4:
        trend = "rising"
        unstable = False
    else:
        trend = "flat"
        unstable = False

    imin = int(np.argmin(mse))
    last_step = int(steps[-1])
    try:
        n_iters = int(float(row.get("n_iters") or 0))
    except ValueError:
        n_iters = 0
    early = bool(n_iters and last_step < n_iters - 2500 and cache_status == "done")

    out.update({
        "train_n_logs": n,
        "train_step_first": int(steps[0]),
        "train_step_last": last_step,
        "train_mse_first": float(mse[0]),
        "train_mse_last": float(mse[-1]),
        "train_mse_min": float(mse[imin]),
        "train_mse_min_step": int(steps[imin]),
        "train_late_mean": late,
        "train_prev_mean": prev,
        "train_late_delta": delta,
        "train_trend": trend,
        "early_stop_fired": early,
        "unstable": unstable,
    })

    ev = _curve(sc, "eval")
    if ev is not None:
        esteps, emse = ev
        jmin = int(np.argmin(emse))
        out.update({
            "eval_n_logs": len(emse),
            "eval_mse_first": float(emse[0]),
            "eval_mse_last": float(emse[-1]),
            "eval_mse_min": float(emse[jmin]),
            "eval_mse_min_step": int(esteps[jmin]),
        })
        if float(np.max(emse)) > 10.0:
            out["unstable"] = True
            if out["train_trend"] != "unstable":
                out["train_trend"] = "unstable"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="latent_sweep")
    args = ap.parse_args()

    rows = [r for r in schema.read_rows() if r["tier"] == args.tier]
    print(f"[dynamics] {len(rows)} runs tier={args.tier}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    outs = []
    for i, r in enumerate(rows):
        o = summarize(r)
        outs.append(o)
        flag = "UNSTABLE" if o.get("unstable") is True else o.get("train_trend", "")
        print(
            f"[{i+1}/{len(rows)}] G={r['gene_space']} {r['split']} L={r['latent_dim']}  "
            f"last_step={o.get('train_step_last')} mse_min={o.get('train_mse_min')}  "
            f"{flag} early_stop={o.get('early_stop_fired')}",
            flush=True,
        )

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(outs)

    n_flat = sum(1 for o in outs if o.get("train_trend") == "flat")
    n_fall = sum(1 for o in outs if o.get("train_trend") == "falling")
    n_uns = sum(1 for o in outs if o.get("unstable") is True)
    n_es = sum(1 for o in outs if o.get("early_stop_fired") is True)
    print(f"\n[done] {OUT_CSV}")
    print(f"  trend: flat={n_flat} falling={n_fall} unstable={n_uns}  early_stop_fired={n_es}")


if __name__ == "__main__":
    main()
