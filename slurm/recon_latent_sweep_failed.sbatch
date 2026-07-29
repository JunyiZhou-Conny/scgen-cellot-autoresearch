#!/bin/bash
#SBATCH -J ar-recon-fail
#SBATCH -p serial_requeue
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 0-04:00:00
#SBATCH -o results/logs/recon_latent_sweep_failed_%j.out
#SBATCH -e results/logs/recon_latent_sweep_failed_%j.err

set -euo pipefail
cd /n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-autoresearch
export ABLATION_ROOT=/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-ablation
export PYTHONPATH="${ABLATION_ROOT}/cellot:${ABLATION_ROOT}/scripts:${PWD}${PYTHONPATH:+:$PYTHONPATH}"

PY=/n/home01/jzhou1125/.conda/envs/CellOT_gpu/bin/python
if [[ ! -x "$PY" ]]; then
  PY=/n/home01/jzhou1125/.conda/envs/CellOT/bin/python
fi
if [[ -d .gpu_libs ]]; then
  export PYTHONPATH="${PWD}/.gpu_libs:${PYTHONPATH}"
fi

echo "[host] $(hostname)  py=$PY  follow-up failed-only latent_sweep (incremental write)"
"$PY" ae_study/recon_sidecar.py --tier latent_sweep --failed-only --skip-existing
