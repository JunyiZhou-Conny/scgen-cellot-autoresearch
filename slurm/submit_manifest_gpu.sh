#!/usr/bin/env bash
# Submit an explicit config manifest as a GPU array (gpu_requeue + 1 GPU each), with
# CELLOT_DEVICE=cuda so write_train_config emits device: cuda and the ported device layer
# in the ablation cellot trains on the GPU. Eval still runs on CPU (fast).
# Usage: bash slurm/submit_manifest_gpu.sh results/logs/<file>.manifest [JOBNAME]
set -euo pipefail

MANIFEST="${1:?Usage: submit_manifest_gpu.sh MANIFEST_PATH [JOBNAME]}"
JOBNAME="${2:-ar-gpu}"
AUTO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AUTO_ROOT"

: "${ABLATION_ROOT:?Set ABLATION_ROOT}"

sed -i.bak '/^$/d' "$MANIFEST" 2>/dev/null || true; rm -f "${MANIFEST}.bak"
N="$(wc -l < "$MANIFEST" | tr -d ' ')"
if [[ "$N" -eq 0 ]]; then echo "[gpu] no configs in $MANIFEST"; exit 0; fi

CAP="${AR_GPU_CONCURRENCY:-4}"     # be a good GPU-fairshare citizen
TIME="${AR_GPU_TIME:-8:00:00}"
MEM="${AR_GPU_MEM:-24G}"
CONSTRAINT="${AR_GPU_CONSTRAINT:-h100|h200}"
LAST=$((N - 1))

echo "=== submit_manifest_gpu job=$JOBNAME ==="
echo "Configs: $N   array=0-${LAST}%${CAP}   partition=gpu_requeue constraint=$CONSTRAINT gres=gpu:1 time=$TIME mem=$MEM"

JOBID="$(sbatch --parsable \
  --job-name="$JOBNAME" \
  --chdir="$AUTO_ROOT" \
  --export=ALL,ABLATION_ROOT="${ABLATION_ROOT}",CELLOT_DEVICE=cuda \
  --partition=gpu_requeue \
  --constraint="$CONSTRAINT" \
  --gres=gpu:1 \
  --cpus-per-task=4 \
  --mem="$MEM" \
  --time="$TIME" \
  --requeue \
  --open-mode=append \
  --array=0-${LAST}%${CAP} \
  --output="results/logs/${JOBNAME}_%A_%a.out" \
  --error="results/logs/${JOBNAME}_%A_%a.err" \
  slurm/experiment.sbatch --manifest "$MANIFEST")"

echo "Submitted GPU array job $JOBID ($N tasks, max $CAP concurrent)"
echo "Monitor:  squeue -u \$USER -j $JOBID"
