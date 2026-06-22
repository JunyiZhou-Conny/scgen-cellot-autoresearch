#!/usr/bin/env bash
# One autoresearch experiment on SLURM (FASRC Cannon).
#
# Resources (partition/cpus/mem/time/account) are passed on the sbatch CLI by the
# submit scripts from cluster.yaml; the #SBATCH lines below are only fallbacks.
#
# Modes:
#   single : sbatch slurm/experiment.sbatch configs/generated/abc123.json
#   array  : sbatch --array=0-3%8 slurm/experiment.sbatch --manifest results/logs/<tier>.manifest
#            (reads the config path on line $SLURM_ARRAY_TASK_ID, 0-indexed)
#   legacy : sbatch slurm/experiment.sbatch --tier tier0_smoke --split scgen --gene-space 6619
#
# Requeue-safe: --requeue + --open-mode=append; training checkpoints to cache/last.pt
# every cache_freq iters and resumes automatically, so preemption only loses <1 ckpt.
#SBATCH --job-name=autoresearch
#SBATCH --partition=serial_requeue
#SBATCH --time=1-00:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

set -euo pipefail
<<<<<<< Updated upstream
AUTO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AUTO_ROOT"
mkdir -p results/logs

: "${ABLATION_ROOT:?Set ABLATION_ROOT to the scgen-cellot-ablation path}"

# Pin BLAS/OMP threads to the allocation so we don't oversubscribe cores (fairshare + speed).
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
       OPENBLAS_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"

# Use the cellot venv if present (created by ablation repo's setup_cluster.sh).
if [[ -f "${ABLATION_ROOT}/cellot/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${ABLATION_ROOT}/cellot/.venv/bin/activate"
fi

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && "${1:-}" == "--manifest" ]]; then
  MANIFEST="${2:?--manifest requires a path}"
  CONFIG="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")"
  [[ -n "$CONFIG" ]] || { echo "No config on line $((SLURM_ARRAY_TASK_ID + 1)) of $MANIFEST"; exit 1; }
  echo "[array ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID}] config=$CONFIG"
  exec python run_one_experiment.py --config "$CONFIG"
elif [[ -f "${1:-}" ]]; then
  exec python run_one_experiment.py --config "$1"
elif [[ "${1:-}" == "--tier" && "${3:-}" == "--split" && "${5:-}" == "--gene-space" ]]; then
  exec python run_one_experiment.py --tier "$2" --split "$4" --gene-space "$6"
else
=======
# SLURM copies this script to spool; $0 is not the repo. SLURM_SUBMIT_DIR is where
# sbatch was invoked (submit_tier_array.sh cd's there first).
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  AUTO_ROOT="$SLURM_SUBMIT_DIR"
else
  AUTO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$AUTO_ROOT"
mkdir -p results/logs

: "${ABLATION_ROOT:?Set ABLATION_ROOT to the scgen-cellot-ablation path (export before sbatch)}"

# Pin BLAS/OMP threads to the allocation so we don't oversubscribe cores (fairshare + speed).
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
       OPENBLAS_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"

# Use the cellot venv if present (created by ablation repo's setup_cluster.sh).
if [[ -f "${ABLATION_ROOT}/cellot/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${ABLATION_ROOT}/cellot/.venv/bin/activate"
fi

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && "${1:-}" == "--manifest" ]]; then
  MANIFEST="${2:?--manifest requires a path}"
  CONFIG="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")"
  [[ -n "$CONFIG" ]] || { echo "No config on line $((SLURM_ARRAY_TASK_ID + 1)) of $MANIFEST"; exit 1; }
  echo "[array ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID}] config=$CONFIG"
  exec python run_one_experiment.py --config "$CONFIG"
elif [[ -f "${1:-}" ]]; then
  exec python run_one_experiment.py --config "$1"
elif [[ "${1:-}" == "--tier" && "${3:-}" == "--split" && "${5:-}" == "--gene-space" ]]; then
  exec python run_one_experiment.py --tier "$2" --split "$4" --gene-space "$6"
else
>>>>>>> Stashed changes
  echo "Usage: sbatch slurm/experiment.sbatch <config.json>"
  echo "   or: sbatch --array=0-N%K slurm/experiment.sbatch --manifest <file>"
  echo "   or: sbatch slurm/experiment.sbatch --tier T --split S --gene-space G"
  exit 1
fi
