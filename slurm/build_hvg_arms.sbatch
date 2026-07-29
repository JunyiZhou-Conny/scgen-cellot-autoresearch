#!/usr/bin/env bash
# Build extra HVG arms (gene-count sweep) in the ablation repo. Light job: loads the
# 62k-cell train_species.h5ad (~209MB) and runs seurat-flavor HVG selection.
# Usage: ABLATION_ROOT=... sbatch slurm/build_hvg_arms.sbatch 250 500 2000 4000
#SBATCH --job-name=ar-buildhvg
#SBATCH --partition=serial_requeue
#SBATCH --time=2:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err
set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then cd "$SLURM_SUBMIT_DIR"; fi
mkdir -p results/logs

: "${ABLATION_ROOT:?Set ABLATION_ROOT to the scgen-cellot-ablation path (export before sbatch)}"

if [[ -f "${ABLATION_ROOT}/cellot/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${ABLATION_ROOT}/cellot/.venv/bin/activate"
fi

NGENES=("$@")
if [[ ${#NGENES[@]} -eq 0 ]]; then NGENES=(250 500 2000 4000); fi

echo "[build] n_hvg=${NGENES[*]}  ABLATION_ROOT=$ABLATION_ROOT"
exec python "${ABLATION_ROOT}/scripts/02b_prepare_hvg_arms.py" --n-hvg "${NGENES[@]}"
