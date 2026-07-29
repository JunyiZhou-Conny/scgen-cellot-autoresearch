#!/usr/bin/env bash
#SBATCH --job-name=ar-recon-g6619
#SBATCH --partition=serial_requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/ar-recon-g6619_%j.out
#SBATCH --error=results/logs/ar-recon-g6619_%j.err
set -euo pipefail
AUTO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$AUTO_ROOT"
: "${ABLATION_ROOT:?}"
export PYTHONPATH="${AUTO_ROOT}/.gpu_libs:${ABLATION_ROOT}/cellot:${ABLATION_ROOT}/scripts:${AUTO_ROOT}/ae_study:${AUTO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
PY=/n/home01/jzhou1125/.conda/envs/CellOT_gpu/bin/python
"$PY" ae_study/recon_sidecar.py --tier controlled_latent_sweep_seed0_g6619
"$PY" ae_study/recon_sidecar.py --tier architecture_probe_seed0_g6619
"$PY" ae_study/controlled_latent_sweep.py --genes 6619 --mode summarize
"$PY" ae_study/ladder_compare.py --genes 6619 --focused-only
echo "[done]"
