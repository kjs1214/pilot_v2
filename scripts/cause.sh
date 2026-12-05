#!/usr/bin/env bash
# Cause experiment: why is the KB not used for the second hop once a passage has given the bridge?
# Adds conditions 0f, 0h, 2f, 2k and 2a to the finished Search-R1-environment run of the main model
# (same questions, R+, first-hop gaps A and C). Finished episodes are skipped, so an interrupted job
# continues with the same command. What the conditions are: scripts/cause_report.py.
# Usage:  bash scripts/cause.sh
#   CAUSE_CONDS="0f,0h,2f,2k,2a"      conditions to add (0p, the control without the search: scripts/extend.sh)
#   OTHER_MODELS="Qwen/Qwen3-14B ..."  also run them on the main model's question pool (default: none)
#   NO_RESCORE=1                       skip the semantic re-scoring (the judge is the main model)
#
#   1  retriever server (index loaded once)
#   2  main model: the new conditions (R+, gaps A C)
#   3  other models, if any
#   4  semantic scores of the new episodes (main model as the judge, as before)
#   5  Search-R1 EM of every episode
#   6  report: scripts/cause_report.py per model -> runs/<model>-w18/pilot/summary_cause.md
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
CAUSE_LOG="$LOG_DIR/cause_$(date +%m%d_%H%M).log"
exec > >(tee -a "$CAUSE_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS:-}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
N_CAND=${N_CAND:-1500}
CAUSE_CONDS=${CAUSE_CONDS:-0f,0h,2f,2k,2a}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

if [ ! -s "$W18_DATA/instances.jsonl" ]; then echo "[cause] no $W18_DATA: run scripts/night_rq.sh first"; exit 1; fi
MAIN_TAG=$(tag_of "$MAIN_MODEL")
if [ ! -s "$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl" ]; then
  echo "[cause] no finished run for $MAIN_TAG: run scripts/night_rq.sh first"; exit 1
fi
"$PY" -c "import faiss, ahocorasick" 2>/dev/null || "$PY" -m pip install -q faiss-cpu pyahocorasick
echo "[cause] conditions: $CAUSE_CONDS   main: $MAIN_TAG   others: ${OTHER_MODELS:-none}"
stage "1 retriever server" start_retriever
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then echo "[cause] the retriever did not start"; printf '%s\n' "${RESULTS[@]}"; exit 1; fi

TAGS=("$MAIN_TAG")
stage "2 $MAIN_TAG: $CAUSE_CONDS (R+, gaps A C)" run "$MAIN_MODEL" pilot CONDITIONS="$CAUSE_CONDS" VARIANTS="A,C"
for m in $OTHER_MODELS; do
  t=$(tag_of "$m")
  [ -s "$RUNS_DIR/$t/pilot/selection.jsonl" ] || { echo "[cause] skip $t: no finished run"; continue; }
  TAGS+=("$t")
  stage "3 $t: $CAUSE_CONDS (R+, gaps A C)" run "$m" pilot CONDITIONS="$CAUSE_CONDS" VARIANTS="A,C" \
      POOL_FROM="$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl"
done

DIRS=""; for t in "${TAGS[@]}"; do DIRS="$DIRS $RUNS_DIR/$t/pilot"; done
if [ -z "${NO_RESCORE:-}" ]; then
  stage "4 semantic scores (judge: $MAIN_MODEL)" run "$MAIN_MODEL" rescore RESCORE_DIRS="${DIRS# }"
fi
RUN_DIRS=""; for t in "${TAGS[@]}"; do RUN_DIRS="$RUN_DIRS $RUNS_DIR/$t"; done
ALL_RUNS=""          # the cross-model page covers every model that has a main run, not only this job's
for d in "$RUNS_DIR"/*-w18; do [ -s "$d/pilot/episodes.jsonl" ] && ALL_RUNS="$ALL_RUNS $d"; done
# shellcheck disable=SC2086
stage "5 Search-R1 EM" "$PY" scripts/score_searchr1.py $ALL_RUNS --out "$RUNS_DIR/searchr1_em.md"

echo; echo "################ [cause] REPORT"
# shellcheck disable=SC2086
"$PY" scripts/cause_report.py $RUN_DIRS || true
echo; echo "################ [cause] STAGES"
printf '%s\n' "${RESULTS[@]}"
echo "[cause] done. log: $CAUSE_LOG   per model: runs/<model>-w18/pilot/summary_cause.md"
