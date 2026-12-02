#!/usr/bin/env bash
# The final run. Adds what is still missing to the finished Search-R1-environment runs, scores every
# answer with one judge, and writes one cross-model page. Same questions; finished episodes are skipped,
# so the same command continues an interrupted job (and does nothing twice if add_more.sh already ran).
# Usage:  bash scripts/final.sh
#
#   1  retriever server (index loaded once)
#   2  main model, R+:  s0v (check each fact, no record)   0s (nothing missing)
#   3  main model, R-:  s0v
#   4  main model: noise floor for every reported condition (the first N_REP questions, twice)
#   5  other models, R+:  s0v, 0s
#   6  other models, R-:  s0, s0v, 2, 2r, 3
#   7  semantic scores: the main model judges every model's answers (lenient vs strict disagreement)
#   8  reports: per model (summary_rq.md, summary_rq_checks.md) and runs/final_summary.md
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
NIGHT_LOG="$LOG_DIR/final_$(date +%m%d_%H%M).log"
exec > >(tee -a "$NIGHT_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS:-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
N_CAND=${N_CAND:-1500}
MAIN_RPLUS=${MAIN_RPLUS:-s0v,0s}
MAIN_RMINUS=${MAIN_RMINUS:-s0v}
OTHER_RPLUS=${OTHER_RPLUS:-s0v,0s}
OTHER_RMINUS=${OTHER_RMINUS:-s0,s0v,2,2r,3}
REPEAT_CONDS=${REPEAT_CONDS:-s0,s0v,s1,s2,2,2r,3}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

if [ ! -s "$W18_DATA/instances.jsonl" ]; then echo "[final] no $W18_DATA: run scripts/night_rq.sh first"; exit 1; fi
MAIN_TAG=$(tag_of "$MAIN_MODEL")
POOL="$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl"
[ -s "$POOL" ] || { echo "[final] no finished run for $MAIN_TAG: run scripts/night_rq.sh first"; exit 1; }
"$PY" -c "import faiss" 2>/dev/null || "$PY" -m pip install -q faiss-cpu pyahocorasick
stage "1 retriever server" start_retriever
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then echo "[final] the retriever did not start"; printf '%s\n' "${RESULTS[@]}"; exit 1; fi

stage "2 $MAIN_TAG: $MAIN_RPLUS (R+)"    run "$MAIN_MODEL" pilot  CONDITIONS="$MAIN_RPLUS"
stage "3 $MAIN_TAG: $MAIN_RMINUS (R-)"   run "$MAIN_MODEL" pilot  CONDITIONS="$MAIN_RMINUS" RMODES="R-"
stage "4 $MAIN_TAG: noise floor"         run "$MAIN_MODEL" repeat REPEAT_CONDITIONS="$REPEAT_CONDS"
DIRS="$RUNS_DIR/$MAIN_TAG/pilot $RUNS_DIR/$MAIN_TAG/repeat"
RUN_DIRS="$RUNS_DIR/$MAIN_TAG"
for m in $OTHER_MODELS; do
  t=$(tag_of "$m")
  [ -s "$RUNS_DIR/$t/pilot/selection.jsonl" ] || { echo "[final] skip $t: no finished run"; continue; }
  stage "5 $t: $OTHER_RPLUS (R+)"  run "$m" pilot CONDITIONS="$OTHER_RPLUS" POOL_FROM="$POOL"
  stage "6 $t: $OTHER_RMINUS (R-)" run "$m" pilot CONDITIONS="$OTHER_RMINUS" RMODES="R-" POOL_FROM="$POOL"
  DIRS="$DIRS $RUNS_DIR/$t/pilot"
  RUN_DIRS="$RUN_DIRS $RUNS_DIR/$t"
done
stage "7 semantic scores (judge: $MAIN_TAG)" run "$MAIN_MODEL" rescore RESCORE_DIRS="$DIRS"

echo; echo "################ [night] REPORT"
for d in $RUN_DIRS; do
  rep=""; [ -s "$d/repeat/episodes.jsonl" ] && rep="--repeat-dir $d/repeat"
  # shellcheck disable=SC2086
  "$PY" scripts/behavior.py "$d/pilot" $rep > /dev/null || echo "[final] behavior.py failed for $d"
  "$PY" scripts/rq_checks.py "$d/pilot" > /dev/null || echo "[final] rq_checks.py failed for $d"
done
# shellcheck disable=SC2086
"$PY" scripts/final_report.py $RUN_DIRS --out "$RUNS_DIR/final_summary.md" || echo "[final] final_report.py failed"
echo; echo "################ [night] STAGES"
printf '%s\n' "${RESULTS[@]}"
echo "[final] done. cross-model page: $RUNS_DIR/final_summary.md   per model: runs/<model>-w18/pilot/summary_rq.md, summary_rq_checks.md   log: $NIGHT_LOG"
