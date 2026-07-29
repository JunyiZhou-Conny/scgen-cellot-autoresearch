#!/usr/bin/env python3
"""Backfill honest gap-closed metrics into experiments.csv for runs that completed
before the metrics were wired. Uses the already-trained AE in each run_dir (NO
retraining) — re-runs only predict+eval. Idempotent: re-writes the honest columns
for any ok row whose run_dir still has a cache/model.pt.

Usage (CellOT venv, ABLATION_ROOT set):
    python backfill_honest.py            # all eligible ok rows
    python backfill_honest.py --only A   # just one arm letter
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import run_one_experiment as roe
import schema

ROOT = Path(__file__).resolve().parent
HONEST_COLS = [
    "frac_gap_closed_decoded", "frac_r2_closed_decoded", "mean_js",
    "frac_gap_closed_latent", "frac_gap_closed", "frac_r2_closed", "headline_ncells",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="restrict to one arm letter (A/B/C/D)")
    args = ap.parse_args()

    abl = roe.ablation_root()
    rows = schema.read_rows()
    updated = 0
    for r in rows:
        if r.get("status") != "ok":
            continue
        arm = r.get("arm")
        if args.only and arm != args.only:
            continue
        run_dir = ROOT / r.get("run_dir", "")
        model = run_dir / "cache/model.pt"
        if not model.exists():
            print(f"[skip] {r.get('exp_id')} arm={arm}: no model.pt at {run_dir}")
            continue
        print(f"[backfill] {r.get('exp_id')} arm={arm} ...", flush=True)
        try:
            cfg_exp = {"prediction": r.get("prediction", "transport_scgen"),
                       "split_seed": int(r.get("split_seed", 0) or 0)}
            m = roe.run_predict_eval(abl, run_dir, arm, cfg_exp)
        except Exception as exc:  # noqa: BLE001
            print(f"  [error] {type(exc).__name__}: {exc}")
            continue
        for c in HONEST_COLS:
            if c in m and m[c] is not None:
                v = m[c]
                # NaN -> empty string so the CSV stays clean/parseable
                r[c] = "" if (isinstance(v, float) and v != v) else v
        notes = m.get("honest_detail", {})
        print(f"  north_star(decoded)={m.get('frac_gap_closed_decoded')} "
              f"frac_r2_closed={m.get('frac_r2_closed')} mean_js={m.get('mean_js')}")
        updated += 1

    # rewrite CSV with canonical header
    out = ROOT / "results/experiments.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=schema.CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in schema.CSV_FIELDS})
    print(f"\n[backfill] updated {updated} row(s) -> {out}")


if __name__ == "__main__":
    main()
