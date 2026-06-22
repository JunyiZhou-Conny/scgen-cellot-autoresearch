#!/usr/bin/env bash
# Submit all grid configs for a tier as separate SLURM jobs.
# Usage: bash slurm/submit_tier.sh tier0_smoke
set -euo pipefail

TIER="${1:?Usage: submit_tier.sh TIER_NAME}"
AUTO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AUTO_ROOT"

: "${ABLATION_ROOT:?Set ABLATION_ROOT}"

python prepare.py
mkdir -p results/logs configs/generated

mapfile -t CONFIGS < <(python - <<PY
import json, hashlib, itertools, yaml
from pathlib import Path
root = Path("${AUTO_ROOT}")
space = yaml.safe_load(open(root / "search_space.yaml"))
tier = space["tiers"]["${TIER}"]
grid = tier.get("grid", {})
fixed = tier.get("fixed", {})
keys = list(grid.keys())
for combo in itertools.product(*[grid[k] for k in keys]):
    cfg = dict(zip(keys, combo))
    cfg.update(fixed)
    cfg["_tier"] = "${TIER}"
    cfg["n_iters"] = tier.get("n_iters", 5000)
    cfg["eval_freq"] = tier.get("eval_freq", 2500)
    cfg["pipeline"] = tier.get("pipeline", "cellot_ae_transport_scgen")
    blob = json.dumps(cfg, sort_keys=True)
    name = hashlib.sha256(blob.encode()).hexdigest()[:12] + ".json"
    path = root / "configs/generated" / name
    path.write_text(json.dumps(cfg, indent=2))
    print(path)
PY
)

for cfg in "${CONFIGS[@]}"; do
  echo "[submit] $cfg"
  sbatch --chdir="$AUTO_ROOT" --export=ALL,ABLATION_ROOT="${ABLATION_ROOT}" \
    slurm/experiment.sbatch "$cfg"
done

echo "Submitted ${#CONFIGS[@]} jobs. Monitor: squeue -u \$USER"
