#!/usr/bin/env bash
# CPU high-mem: identity controls + full-rank PCA arith at G=6619/scgen.
#SBATCH --job-name=ar-pca-g6619
#SBATCH --partition=serial_requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/ar-pca-g6619_%j.out
#SBATCH --error=results/logs/ar-pca-g6619_%j.err

set -euo pipefail

AUTO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$AUTO_ROOT"

: "${ABLATION_ROOT:?Set ABLATION_ROOT to scgen-cellot-ablation before sbatch}"

THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

# Prefer analysis (modern anndata); fall back to ablation cellot venv.
if [[ -x /n/home01/jzhou1125/miniforge3/envs/analysis/bin/python ]]; then
  PY=/n/home01/jzhou1125/miniforge3/envs/analysis/bin/python
elif [[ -f "${ABLATION_ROOT}/cellot/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${ABLATION_ROOT}/cellot/.venv/bin/activate"
  PY=python
else
  echo "No suitable python found" >&2
  exit 1
fi

export PYTHONPATH="${AUTO_ROOT}/ae_study:${AUTO_ROOT}:${ABLATION_ROOT}/cellot:${ABLATION_ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

echo "[host] $(hostname) py=$PY"
"$PY" ae_study/identity_ceiling.py --mode controls --genes 6619 --splits scgen
"$PY" ae_study/linear_baselines.py --mode pca_arith --genes 6619 --splits scgen --latents 6619
echo "[done]"
