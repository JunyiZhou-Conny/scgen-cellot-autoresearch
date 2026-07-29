#!/usr/bin/env bash
# Submit an EXPLICIT config manifest (one config path per line) as a fairshare-capped
# SLURM array. Used by explore.py / director.py for adaptively-proposed experiments
# (the tier-based path is submit_tier_array.sh). Resources come from cluster.yaml.
# Usage: bash slurm/submit_manifest.sh results/logs/explore.manifest [JOBNAME]
set -euo pipefail

MANIFEST="${1:?Usage: submit_manifest.sh MANIFEST_PATH [JOBNAME]}"
JOBNAME="${2:-ar-explore}"
AUTO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AUTO_ROOT"

: "${ABLATION_ROOT:?Set ABLATION_ROOT}"

# Drop blank lines.
sed -i.bak '/^$/d' "$MANIFEST" 2>/dev/null || true; rm -f "${MANIFEST}.bak"
N="$(wc -l < "$MANIFEST" | tr -d ' ')"
if [[ "$N" -eq 0 ]]; then
  echo "[submit_manifest] no configs in $MANIFEST"
  exit 0
fi

CAP="$(python clusterlib.py budget max_concurrent_jobs 2>/dev/null || echo 8)"; CAP="${CAP:-8}"
# Explore runs are single-delta full runs -> use the one_delta_full profile.
SBATCH_ARGS="$(python clusterlib.py sbatch-args one_delta_full 2>/dev/null || echo '--partition=serial_requeue --cpus-per-task=4 --mem=16G --time=1-00:00:00')"
LAST=$((N - 1))

echo "=== submit_manifest job=$JOBNAME ==="
echo "Configs: $N   array=0-${LAST}%${CAP}"
echo "Resources: $SBATCH_ARGS"

# shellcheck disable=SC2086
JOBID="$(sbatch --parsable \
  --job-name="$JOBNAME" \
  --chdir="$AUTO_ROOT" \
  --export=ALL,ABLATION_ROOT="${ABLATION_ROOT}" \
  --array=0-${LAST}%${CAP} \
  --output="results/logs/${JOBNAME}_%A_%a.out" \
  --error="results/logs/${JOBNAME}_%A_%a.err" \
  $SBATCH_ARGS \
  slurm/experiment.sbatch --manifest "$MANIFEST")"

echo "Submitted array job $JOBID ($N tasks, max $CAP concurrent)"
echo "Monitor:  squeue -u \$USER -j $JOBID"
