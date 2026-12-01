#!/usr/bin/env bash
# Add condition 2r ("after a passage gives you a missing fact, go back to the KB") to the finished
# Search-R1-environment runs of night_rq.sh. Same questions; only the new episodes run.
# Usage:  bash scripts/add_2r.sh
#
#   1  retriever server (index loaded once)
#   2  main model: 2r on recoverable gaps (R+)
#   3  main model: 2r on unrecoverable gaps (R-)
#   4  other models: 2r (R+)
#   5  reports: behavior.py and rq_checks.py per model
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
NIGHT_LOG="$LOG_DIR/add_2r_$(date +%m%d_%H%M).log"
exec > >(tee -a "$NIGHT_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS:-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
N_CAND=${N_CAND:-1500}
ADD_CONDS=${ADD_CONDS:-2r}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

if [ ! -s "$W18_DATA/instances.jsonl" ]; then echo "[add] no $W18_DATA: run scripts/night_rq.sh first"; exit 1; fi
MAIN_TAG=$(tag_of "$MAIN_MODEL")
if [ ! -s "$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl" ]; then
  echo "[add] no finished run for $MAIN_TAG: run scripts/night_rq.sh first"; exit 1
fi
"$PY" -c "import faiss" 2>/dev/null || "$PY" -m pip install -q faiss-cpu pyahocorasick
stage "1 retriever server" start_retriever
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then echo "[add] the retriever did not start"; printf '%s\n' "${RESULTS[@]}"; exit 1; fi

stage "2 $MAIN_TAG: $ADD_CONDS (R+)" run "$MAIN_MODEL" pilot CONDITIONS="$ADD_CONDS"
stage "3 $MAIN_TAG: $ADD_CONDS (R-)" run "$MAIN_MODEL" pilot CONDITIONS="$ADD_CONDS" RMODES="R-"
for m in $OTHER_MODELS; do
  t=$(tag_of "$m")
  [ -s "$RUNS_DIR/$t/pilot/selection.jsonl" ] || { echo "[add] skip $t: no finished run"; continue; }
  stage "4 $t: $ADD_CONDS (R+)" run "$m" pilot CONDITIONS="$ADD_CONDS" POOL_FROM="$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl"
done

echo; echo "################ [night] REPORT"
for m in $MAIN_MODEL $OTHER_MODELS; do
  t=$(tag_of "$m")
  d="$RUNS_DIR/$t/pilot"
  [ -s "$d/episodes.jsonl" ] || continue
  echo; echo "==================== $t ===================="
  rep=""; [ -s "$RUNS_DIR/$t/repeat/episodes.jsonl" ] && rep="--repeat-dir $RUNS_DIR/$t/repeat"
  # shellcheck disable=SC2086
  "$PY" scripts/behavior.py "$d" $rep | sed -n '/^## RQ2/,$p' || true
  "$PY" scripts/rq_checks.py "$d" || true
done
echo; echo "################ [night] STAGES"
printf '%s\n' "${RESULTS[@]}"
echo "[add] done. log: $NIGHT_LOG   per model: runs/<model>-w18/pilot/summary_rq.md, summary_rq_checks.md"
