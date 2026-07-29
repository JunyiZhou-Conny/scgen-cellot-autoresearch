#!/usr/bin/env python3
"""Canonical experiments.csv schema + safe read/append/migrate helpers.

One source of truth for the results log so the header never drifts from the rows
(the old layout silently dropped baseline_id/delta_field/delta_value/prediction).
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "results/experiments.csv"

# Order matters: this is the on-disk column order.
CSV_FIELDS = [
    "exp_id",
    "tier",
    "baseline_id",
    "delta_field",
    "delta_value",
    "split",
    "gene_space",
    "pipeline",
    "prediction",
    "latent_dim",
    "hidden_units",
    "beta",
    "split_seed",
    "n_iters",
    "arm",
    "status",
    "r_all",
    "r2_all",
    "r_50",
    "r2_50",
    "r_100",
    "r2_100",
    # Honest gap-closed metrics (north-star + guardrails). Headline at largest
    # feasible ncells; see honest_metrics.py. frac_gap_closed_decoded is the
    # ranking metric; raw frac_gap_closed is a sign-flippy diagnostic only.
    "frac_gap_closed_decoded",
    "frac_r2_closed_decoded",
    "mean_js",
    "frac_gap_closed_latent",
    "frac_gap_closed",
    "frac_r2_closed",
    "headline_ncells",
    "n_pred_cells",
    "n_true_cells",
    "wall_sec",
    "run_dir",
]


def ensure_csv(path: Path = CSV_PATH) -> Path:
    """Create the CSV with the canonical header, or migrate a stale header in place.

    Existing data rows are preserved and re-keyed to the canonical columns; a stale
    file is backed up to <name>.bak once before rewriting.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists() or path.stat().st_size == 0:
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()
        return path

    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])

    if header == CSV_FIELDS:
        return path

    # Stale/legacy header — migrate while preserving rows.
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    backup = path.with_suffix(path.suffix + ".bak")
    if not backup.exists():
        backup.write_text(path.read_text())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    return path


def read_rows(path: Path = CSV_PATH) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_row(row: dict, path: Path = CSV_PATH) -> None:
    """Append one experiment row, guaranteeing header alignment."""
    ensure_csv(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def has_ok(exp_id: str, path: Path = CSV_PATH) -> bool:
    """True if an experiment with this id already completed ok (idempotency guard)."""
    return any(r.get("exp_id") == exp_id and r.get("status") == "ok" for r in read_rows(path))


if __name__ == "__main__":
    p = ensure_csv()
    print(f"OK  {p} has {len(read_rows(p))} rows, {len(CSV_FIELDS)} columns")
