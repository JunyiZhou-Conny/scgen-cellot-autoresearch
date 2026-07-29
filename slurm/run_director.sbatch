#!/usr/bin/env bash
# Run the AUTONOMOUS DIRECTOR loop as a tiny, requeue-safe cluster job — the
# Mac-independent host for the reasoning loop. It only builds snapshots, proposes,
# validates, submits experiment arrays, and waits; the heavy training runs as the
# separate arrays it submits.
#
# REASONER NOTE: verified 2026-06-23 that FASRC serial_requeue compute nodes HAVE
# outbound HTTPS (reached api.anthropic.com directly). So the LLM brain can run right
# here as a SLURM job — no login node needed. Set AR_REASONER=llm and export the
# Claude creds before sbatch; SLURM's default --export=ALL propagates them:
#   export ABLATION_ROOT=... LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... LLM_MODEL=...
#   AR_REASONER=llm sbatch slurm/run_director.sbatch
# Falls back to the deterministic RuleReasoner automatically if creds are missing or
# the cost ceiling (LLM_COST_CEILING_USD, default $25) is hit — the loop never stalls.
#
# Usage (deterministic, no LLM): ABLATION_ROOT=... sbatch slurm/run_director.sbatch
#SBATCH --job-name=ar-director
#SBATCH --partition=serial_requeue
#SBATCH --time=3-00:00:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/ar-director_%j.out
#SBATCH --error=results/logs/ar-director_%j.err

set -euo pipefail
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  AUTO_ROOT="$SLURM_SUBMIT_DIR"
else
  AUTO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$AUTO_ROOT"
mkdir -p results/logs

: "${ABLATION_ROOT:?Set ABLATION_ROOT to the scgen-cellot-ablation path (export before sbatch)}"

if [[ -f "${ABLATION_ROOT}/cellot/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${ABLATION_ROOT}/cellot/.venv/bin/activate"
fi
python -c "import yaml" 2>/dev/null || { echo "[director] FATAL: pyyaml missing in venv"; exit 1; }

# Compute nodes here HAVE outbound network, so reasoner can be 'rule' or 'llm'.
REASONER="${AR_REASONER:-rule}"
MAX_EPISODES="${AR_MAX_EPISODES:-50}"
K="${AR_K:-5}"

if [[ "$REASONER" == "llm" ]]; then
  echo "[director] LLM brain requested: provider=${LLM_PROVIDER:-(unset)} model=${LLM_MODEL:-(default)} ceiling=\$${LLM_COST_CEILING_USD:-25}"
fi
echo "[director] starting autonomous loop at $(date -Iseconds) (reasoner=$REASONER)"
exec python director.py --reasoner "$REASONER" --k "$K" --max-episodes "$MAX_EPISODES" 2>&1
