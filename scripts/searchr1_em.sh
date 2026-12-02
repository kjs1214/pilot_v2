#!/usr/bin/env bash
# Search-R1 exact match for the finished runs, as a VESSL job or in the workspace.
# No GPU and no model calls: reads the saved episodes only, a few minutes on CPU.
# Usage:  bash scripts/searchr1_em.sh
#         RUNS="runs/qwen3-32b-w18 runs/phi-4-w18" bash scripts/searchr1_em.sh   (a subset)
# Writes runs/searchr1_em.md and runs/<model>-w18/pilot/searchr1_em.jsonl, and prints the report into the log.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/searchr1_em_$(date +%m%d_%H%M).log") 2>&1

RUNS=${RUNS:-"runs/qwen3-32b-w18 runs/qwen3-14b-w18 runs/qwen2.5-32b-instruct-w18 runs/phi-4-w18"}
echo "[searchr1] python: $(command -v "$PY")"
"$PY" -c "import bm25s, numpy, huggingface_hub" 2>/dev/null || "$PY" -m pip install -q bm25s numpy huggingface_hub \
  || { echo "[searchr1] could not install bm25s numpy huggingface_hub"; exit 1; }

found=0
for r in $RUNS; do
  if [ -f "$r/pilot/episodes.jsonl" ]; then
    echo "[searchr1] $r: $(wc -l < "$r/pilot/episodes.jsonl") episodes"; found=$((found + 1))
  else
    echo "[searchr1] missing $r/pilot/episodes.jsonl (skipped)"
  fi
done
[ "$found" -gt 0 ] || { echo "[searchr1] no runs found under $(pwd)/runs"; exit 1; }

# shellcheck disable=SC2086
"$PY" scripts/score_searchr1.py $RUNS --out runs/searchr1_em.md
status=$?
echo "[searchr1] done (exit $status): runs/searchr1_em.md"
exit $status
