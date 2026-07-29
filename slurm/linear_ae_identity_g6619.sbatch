#!/usr/bin/env bash
# G=6619/scgen linear-AE identity + latent-shift scoring job.
# Sibling of linear_ae_identity.sbatch; does not overwrite the G=2000 checkpoint.
#SBATCH --job-name=ar-lin-ae-g6619
#SBATCH --partition=gpu_requeue
#SBATCH --constraint=h100|h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/ar-linear-ae-g6619_%j.out
#SBATCH --error=results/logs/ar-linear-ae-g6619_%j.err

set -euo pipefail

AUTO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$AUTO_ROOT"

: "${ABLATION_ROOT:?Set ABLATION_ROOT to scgen-cellot-ablation before sbatch}"

THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

PY="${CELLOT_GPU_PYTHON:-/n/home01/jzhou1125/.conda/envs/CellOT_gpu/bin/python}"
[[ -x "$PY" ]] || { echo "Missing CellOT_gpu python: $PY" >&2; exit 1; }

export PYTHONPATH="${AUTO_ROOT}/.gpu_libs:${ABLATION_ROOT}/cellot:${ABLATION_ROOT}/scripts:${AUTO_ROOT}/ae_study:${AUTO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"$PY" ae_study/identity_ceiling.py \
  --mode linear_ae \
  --genes 6619 \
  --splits scgen \
  --device cuda \
  --n-iters 50000 \
  --lr 0.001 \
  --weight-decay 0 \
  --batch-size 256 \
  --score-transport
