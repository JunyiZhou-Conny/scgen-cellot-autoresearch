#!/usr/bin/env python3
"""Generate the gene-count sweep manifest (the n_genes data-build study).

Hypothesis (space.yaml n_genes): under OOD, 1k HVG beat 6619 on every metric. Is the
benefit monotonic, or is there an OPTIMAL gene count (a coverage/variance tradeoff)?
This sweep measures, at each gene count, the same controlled config set so the only
thing that varies across the curve is the number of seurat-flavor HVGs.

Across gene_space in {250, 500, 1000, 2000, 4000, 6619} x split in {scgen, bunne_ood},
emit 8 configs each (= 96 experiments):
  1 baseline scGen AE        latent_dim=50, beta=0, dropout=0, hidden=[512,512]
  2 VAE beta=5e-05           (the overnight VAE win — does it hold across gene counts?)
  3 VAE beta=5e-04
  4 latent_dim=32            (force compression)
  5 latent_dim=100           (more capacity)
  6 dropout=0.1
  7 hidden_units=[800,800]   (wider AE — paper width)
  8 raw_shift (NO AE)        the no-AE gene-space anchor at each gene count

All AE runs use n_iters=50000 (exploration budget; both gene counts saturate early —
Findings 1 & 5) and eval_freq=2500 (avoids the empty-eval-logger KeyError). raw_shift
trains no AE. Writes configs to configs/generated/genecount/ and a manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

import schema
from run_one_experiment import exp_id_from_config

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "configs" / "generated" / "genecount"
MANIFEST = ROOT / "results" / "logs" / "genecount.manifest"

GENE_SPACES = ["250", "500", "1000", "2000", "4000", "6619"]
SPLITS = ["scgen", "bunne_ood"]
ARM_OF = {("scgen", "6619"): "A", ("scgen", "1000"): "B",
          ("bunne_ood", "6619"): "C", ("bunne_ood", "1000"): "D"}

N_ITERS = 50000
EVAL_FREQ = 2500

# (delta_field, delta_value, overrides) — the controlled per-arm config set.
VARIANTS = [
    ("", "", {}),  # baseline
    ("beta", 5e-05, {"beta": 5e-05}),
    ("beta", 5e-04, {"beta": 5e-04}),
    ("latent_dim", 32, {"latent_dim": 32}),
    ("latent_dim", 100, {"latent_dim": 100}),
    ("dropout", 0.1, {"dropout": 0.1}),
    ("hidden_units", [800, 800], {"hidden_units": [800, 800]}),
    ("prediction", "raw_shift", {"prediction": "raw_shift"}),
]


def base_cfg(split: str, gs: str) -> dict:
    return {
        "_tier": "auto_genecount",
        "baseline_id": ARM_OF.get((split, gs), f"G{gs}_{split}"),
        "split": split,
        "gene_space": gs,
        "pipeline": "cellot_ae_transport_scgen",
        "prediction": "transport_scgen",
        "latent_dim": 50,
        "hidden_units": [512, 512],
        "beta": 0.0,
        "dropout": 0.0,
        "split_seed": 0,
        "n_iters": N_ITERS,
        "eval_freq": EVAL_FREQ,
    }


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    n_skip = 0
    for gs in GENE_SPACES:
        for split in SPLITS:
            for field, value, overrides in VARIANTS:
                cfg = base_cfg(split, gs)
                cfg.update(overrides)
                cfg["delta_field"] = field
                cfg["delta_value"] = value
                eid = exp_id_from_config(cfg)
                if schema.has_ok(eid):
                    n_skip += 1
                    continue
                path = OUTDIR / f"{eid}_g{gs}_{split}.json"
                path.write_text(json.dumps(cfg, indent=2))
                lines.append(str(path))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"[gen] wrote {len(lines)} configs -> {MANIFEST}  (skipped {n_skip} already-ok)")
    print(f"[gen] gene_spaces={GENE_SPACES} splits={SPLITS} variants={len(VARIANTS)}")


if __name__ == "__main__":
    main()
