#!/usr/bin/env bash
# Quick autoresearch status: queue + per-run training progress + LLM spend so far.
# Usage: bash check_progress.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
: "${ABLATION_ROOT:=/n/holylabs/mooney_lab/Lab/junyizhou/speciesOT/scgen-cellot-ablation}"
[ -f "$ABLATION_ROOT/cellot/.venv/bin/activate" ] && source "$ABLATION_ROOT/cellot/.venv/bin/activate" 2>/dev/null

echo "=== $(date) ==="
echo "--- our jobs in queue ---"
squeue -u "$USER" -o "%.12i %.16j %.2t %.11M %.20R" 2>/dev/null | grep -E "JOBID|ar-|full2|director" || echo "(none queued)"

echo "--- training progress (step / n_iters) ---"
for rd in results/runs/*/; do
  [ -f "$rd/cache/last.pt" ] || [ -f "$rd/cache/model.pt" ] || continue
  status=$(cat "$rd/cache/status" 2>/dev/null || echo "?")
  python - "$rd" <<'PY'
import sys, json
from pathlib import Path
rd = Path(sys.argv[1])
step = 0
try:
    import torch
    for f in ("cache/last.pt", "cache/model.pt"):
        p = rd / f
        if p.exists():
            s = int(torch.load(p, map_location="cpu").get("step", 0))
            step = max(step, s)
except Exception:
    pass
n = 250000
cfg = rd / "experiment.json"
if cfg.exists():
    try:
        n = int(json.loads(cfg.read_text()).get("n_iters", n))
    except Exception:
        pass
name = rd.name
pct = step / n * 100 if n else 0
bar = "#" * int(pct // 5) + "." * (20 - int(pct // 5))
print(f"  {name:34} [{bar}] {step:>7}/{n} ({pct:4.1f}%)")
PY
done

echo "--- LLM spend (if any) ---"
if [ -f results/logs/llm_usage.jsonl ]; then
  python - <<'PY'
import json
tot=0.0; n=0
for line in open("results/logs/llm_usage.jsonl"):
    try: tot+=float(json.loads(line).get("est_cost_usd",0)); n+=1
    except Exception: pass
print(f"  {n} LLM call(s), ~${tot:.2f} total")
PY
else
  echo "  (no LLM calls yet)"
fi
