#!/usr/bin/env bash
# One ICNN-OT experiment selected from AR_MANIFEST by SLURM_ARRAY_TASK_ID.
# Submit only through ./hub lps icnn-generate's printed command.
#SBATCH -J lps-icnn
#SBATCH -c 4
#SBATCH -t 24:00:00
#SBATCH -p gpu_requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100|h200
#SBATCH --mem=96G
#SBATCH -o /n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-autoresearch/results/logs/icnn_ot_%A_%a.out
#SBATCH -e /n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-autoresearch/results/logs/icnn_ot_%A_%a.err

set -euo pipefail

: "${AR_MANIFEST:?Set AR_MANIFEST to an absolute manifest path}"
: "${SLURM_ARRAY_TASK_ID:?This worker must run as a Slurm array}"

ROOT="/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT"
AUTO="$ROOT/scgen-cellot-autoresearch"
CONFIG="$(awk -v line="$SLURM_ARRAY_TASK_ID" 'NR == line { print; exit }' "$AR_MANIFEST")"
if [[ -z "$CONFIG" ]]; then
  echo "No config at line $SLURM_ARRAY_TASK_ID in $AR_MANIFEST" >&2
  exit 2
fi

module load python
mamba activate /n/home01/jzhou1125/.conda/envs/CellOT_gpu
export PYTHONPATH="$AUTO/.gpu_libs:$ROOT/scgen-cellot-ablation/cellot:$AUTO"
export ABLATION_ROOT="$ROOT/scgen-cellot-ablation"
export CELLOT_DEVICE=cuda
export PYTHONUNBUFFERED=1

cd "$AUTO"
python ae_study/icnn_ot_sweep.py run --config "$CONFIG"
