#!/usr/bin/env bash
# Submit one autoresearch experiment to SLURM.
# Usage: sbatch slurm/experiment.sbatch --tier tier0_smoke --split scgen --gene-space 6619
# Or:    sbatch slurm/experiment.sbatch configs/generated/abc123.json
#SBATCH --job-name=autoresearch-exp
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/exp_%j.out
#SBATCH --error=results/logs/exp_%j.err

set -euo pipefail
AUTO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AUTO_ROOT"

: "${ABLATION_ROOT:?Set ABLATION_ROOT to scgen-cellot-ablation path}"

mkdir -p results/logs
source "${ABLATION_ROOT}/cellot/.venv/bin/activate" 2>/dev/null || true

if [[ -f "${1:-}" ]]; then
  python run_one_experiment.py --config "$1"
elif [[ "${1:-}" == "--tier" && -n "${2:-}" && "${3:-}" == "--split" && -n "${4:-}" && "${5:-}" == "--gene-space" && -n "${6:-}" ]]; then
  python run_one_experiment.py --tier "$2" --split "$4" --gene-space "$6"
else
  echo "Usage: sbatch experiment.sbatch <config.json>"
  echo "   or: sbatch experiment.sbatch --tier T --split S --gene-space G"
  exit 1
fi
