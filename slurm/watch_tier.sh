#!/usr/bin/env bash
# Poll experiments.csv until a tier's pending jobs finish, then analyze.
# Usage: bash slurm/watch_tier.sh tier1_paired_gene [--interval 60] [--timeout 86400]
set -euo pipefail

TIER="${1:?Usage: watch_tier.sh TIER_NAME [--interval SEC] [--timeout SEC]}"
shift || true

INTERVAL=60
TIMEOUT=86400

while [[ $# -gt 0 ]]; do
  case "$1" in
    --interval) INTERVAL="${2:?}"; shift 2 ;;
    --timeout) TIMEOUT="${2:?}"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

AUTO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AUTO_ROOT"

: "${ABLATION_ROOT:?Set ABLATION_ROOT}"

EXPECTED="$(python - <<PY
import yaml
from pathlib import Path
from orchestrator import expand_tier, load_baselines, load_space, already_done, load_experiments

root = Path("${AUTO_ROOT}")
space = load_space()
baselines = load_baselines()
exps = load_experiments()
all_cfg = expand_tier("${TIER}", space, baselines)
pending = [c for c in all_cfg if not already_done(c, exps)]
print(len(all_cfg))
print(len(pending))
PY
)"

TOTAL="$(echo "$EXPECTED" | sed -n '1p')"
PENDING_AT_START="$(echo "$EXPECTED" | sed -n '2p')"
TARGET_OK="$TOTAL"

echo "=== watch_tier tier=${TIER} ==="
echo "Expected total configs: $TOTAL"
echo "Pending at start:       $PENDING_AT_START"
echo "Target ok rows:         $TARGET_OK"
echo "Poll every ${INTERVAL}s (timeout ${TIMEOUT}s)"

START=$(date +%s)
while true; do
  NOW=$(date +%s)
  ELAPSED=$((NOW - START))
  if [[ $ELAPSED -ge $TIMEOUT ]]; then
    echo "[timeout] ${TIMEOUT}s elapsed"
    python triage_errors.py --tier "$TIER" || true
    exit 2
  fi

  read -r OK_COUNT ERR_COUNT <<< "$(python - <<PY
import csv
from pathlib import Path
p = Path("results/experiments.csv")
ok = err = 0
if p.exists():
    for r in csv.DictReader(open(p)):
        if r.get("tier") != "${TIER}":
            continue
        s = r.get("status", "")
        if s == "ok":
            ok += 1
        elif s.startswith("error"):
            err += 1
print(ok, err)
PY
)"

  echo "[$(date -Iseconds)] tier=${TIER} ok=${OK_COUNT}/${TARGET_OK} errors=${ERR_COUNT}"

  if [[ "$OK_COUNT" -ge "$TARGET_OK" ]]; then
    echo "[done] tier complete"
    python compare_baselines.py
    python analyze.py
    python triage_errors.py --tier "$TIER" || true
    exit 0
  fi

  if [[ "$ERR_COUNT" -gt 0 ]]; then
    echo "[warn] errors detected — run: python triage_errors.py --tier $TIER"
  fi

  sleep "$INTERVAL"
done
