#!/usr/bin/env bash
# Back-compat shim. The fairshare-safe path is a concurrency-capped job array.
# This now delegates to submit_tier_array.sh so older docs/agents don't flood the
# scheduler with one sbatch per config.
set -euo pipefail
TIER="${1:?Usage: submit_tier_parallel.sh TIER_NAME}"
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "[note] submit_tier_parallel.sh -> submit_tier_array.sh (capped array; see cluster.yaml)"
exec bash "$HERE/submit_tier_array.sh" "$TIER"
