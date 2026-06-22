#!/usr/bin/env bash
# Submit a whole tier as ONE concurrency-capped SLURM job array (fairshare-friendly).
# Resources + the %K throttle come from cluster.yaml. Pending configs only.
# Usage: bash slurm/submit_tier_array.sh tier1_paired_gene
set -euo pipefail

TIER="${1:?Usage: submit_tier_array.sh TIER_NAME}"
AUTO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AUTO_ROOT"

: "${ABLATION_ROOT:?Set ABLATION_ROOT}"

python prepare.py >/dev/null
mkdir -p results/logs configs/generated

MANIFEST="results/logs/${TIER}.manifest"
python orchestrator.py --tier "$TIER" --write-configs > "$MANIFEST"
# Drop blank lines just in case.
sed -i.bak '/^$/d' "$MANIFEST" 2>/dev/null || true; rm -f "${MANIFEST}.bak"

N="$(wc -l < "$MANIFEST" | tr -d ' ')"
if [[ "$N" -eq 0 ]]; then
  echo "[submit] tier=$TIER — no pending configs (already complete?)"
  exit 0
fi

CAP="$(python clusterlib.py budget max_concurrent_jobs)"; CAP="${CAP:-8}"
SBATCH_ARGS="$(python clusterlib.py sbatch-args "$TIER")"
LAST=$((N - 1))

echo "=== submit_tier_array tier=$TIER ==="
echo "Pending configs: $N   array=0-${LAST}%${CAP}"
echo "Resources:       $SBATCH_ARGS"

# shellcheck disable=SC2086
JOBID="$(sbatch --parsable \
  --job-name="ar-${TIER}" \
  --array=0-${LAST}%${CAP} \
  --output="results/logs/ar-${TIER}_%A_%a.out" \
  --error="results/logs/ar-${TIER}_%A_%a.err" \
  $SBATCH_ARGS \
  slurm/experiment.sbatch --manifest "$MANIFEST")"

echo "Submitted array job $JOBID for tier=$TIER ($N tasks, max $CAP concurrent)"
echo "Monitor:  squeue -u \$USER -j $JOBID"
echo "Watch:    bash slurm/watch_tier.sh $TIER"
