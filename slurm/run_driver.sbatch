#!/usr/bin/env bash
# Run the autonomous autoresearch loop AS a tiny cluster job (1 cpu, cheap), so it
# survives SSH disconnects and is itself requeue-safe. It only polls squeue + sleeps;
# the heavy experiment jobs are separate array jobs it submits.
# Usage: ABLATION_ROOT=... sbatch slurm/run_driver.sbatch
#SBATCH --job-name=ar-driver
#SBATCH --partition=serial_requeue
#SBATCH --time=3-00:00:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/ar-driver_%j.out
#SBATCH --error=results/logs/ar-driver_%j.err

set -euo pipefail
AUTO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AUTO_ROOT"
mkdir -p results/logs

: "${ABLATION_ROOT:?Set ABLATION_ROOT to the scgen-cellot-ablation path}"

# Run the driver under the cellot venv (it already has pyyaml + the science stack); the
# child orchestrator/reflect/synthesize calls inherit this interpreter via sys.executable,
# and the array jobs re-activate it themselves. sbatch/squeue come from the cluster PATH.
if [[ -f "${ABLATION_ROOT}/cellot/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${ABLATION_ROOT}/cellot/.venv/bin/activate"
fi
python -c "import yaml" 2>/dev/null || { echo "[driver] FATAL: pyyaml missing; pip install pyyaml in the cellot venv"; exit 1; }

echo "[driver] starting autoresearch loop at $(date -Iseconds)"
exec python autoresearch.py --loop
