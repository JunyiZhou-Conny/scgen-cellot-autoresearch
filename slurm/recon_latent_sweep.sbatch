#!/bin/bash
#SBATCH -J ar-recon-ls
#SBATCH -p serial_requeue
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 0-06:00:00
#SBATCH -o results/logs/recon_latent_sweep_%j.out
#SBATCH -e results/logs/recon_latent_sweep_%j.err

set -euo pipefail
cd /n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-autoresearch
export ABLATION_ROOT=/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-ablation
export PYTHONPATH="${ABLATION_ROOT}/cellot:${ABLATION_ROOT}/scripts:${PWD}${PYTHONPATH:+:$PYTHONPATH}"

# Prefer CellOT_gpu python for large checkpoints (map_location cpu still works);
# fall back to CellOT.
PY=/n/home01/jzhou1125/.conda/envs/CellOT_gpu/bin/python
if [[ ! -x "$PY" ]]; then
  PY=/n/home01/jzhou1125/.conda/envs/CellOT/bin/python
fi

# anndata 0.8 for modern h5ad under CellOT_gpu (same trick as GPU train path)
if [[ -d .gpu_libs ]]; then
  export PYTHONPATH="${PWD}/.gpu_libs:${PYTHONPATH}"
fi

echo "[host] $(hostname)  py=$PY  mem=64G"
"$PY" ae_study/recon_sidecar.py --tier latent_sweep
