#!/usr/bin/env bash
# One job for both research questions, in the Search-R1 retrieval environment
# (2018 Wikipedia dump + E5 flat index, 3 passages per search).
# Usage:  bash scripts/night_rq.sh          (override the settings below with env vars)
#
# Stages are independent: a failed stage is logged and the next one runs; finished work is
# skipped, so the same command continues an interrupted job.
#
#   0  environment: packages, wiki-18 corpus + index (download once), instances for wiki-18
#   1  retriever check (results, speed)                         - no model needed
#   2  main model: dev check (a few dev questions, all conditions)
#   3  RQ1  s0 search only | s1 + notes | s2 + KB from nothing              (R+)
#   4  RQ2  2, 3 start from a KB with a gap (A, B, C)                       (R+)
#   5  RQ2  s0, 2, 3 when the missing fact cannot be found again            (R-)
#   6  noise floor (s0 and 2 twice)
#   7  other models: dev check, RQ1 and RQ2 (R+) on the same question pool
#   8  one page per model (scripts/behavior.py)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
NIGHT_LOG="$LOG_DIR/night_rq_$(date +%m%d_%H%M).log"
exec > >(tee -a "$NIGHT_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS:-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
N_CAND=${N_CAND:-1500}                # chain questions prepared against wiki-18
RQ1_CONDS=${RQ1_CONDS:-s0,s1,s2}
RQ2_CONDS=${RQ2_CONDS:-2,3}
RQ2_RMINUS_CONDS=${RQ2_RMINUS_CONDS:-s0,2,3}
REPEAT_CONDS=${REPEAT_CONDS:-s0,2}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()

# shellcheck disable=SC1091
source scripts/lib_rq.sh

stage "0 environment and wiki-18 data" prepare_env
if [ ! -s "$W18_DATA/instances.jsonl" ]; then
  echo "[night] no wiki-18 data: stopping here (see the error above)"; printf '%s\n' "${RESULTS[@]}"; exit 1
fi
# shellcheck disable=SC1091
source scripts/env.sh
stage "1 retriever server" start_retriever
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then
  echo "[night] the retriever did not start: stopping here"; printf '%s\n' "${RESULTS[@]}"; exit 1
fi
stage "1 retriever check" "$PY" scripts/check_retriever.py "$W18_DATA" --topk "$TOPK"

MAIN_TAG=$(tag_of "$MAIN_MODEL")
stage "2 $MAIN_TAG: dev check"        run "$MAIN_MODEL" dev    CONDITIONS="$RQ1_CONDS,$RQ2_CONDS"
stage "3 $MAIN_TAG: RQ1 (R+)"         run "$MAIN_MODEL" pilot  CONDITIONS="$RQ1_CONDS"
stage "4 $MAIN_TAG: RQ2 (R+)"         run "$MAIN_MODEL" pilot  CONDITIONS="$RQ2_CONDS"
stage "5 $MAIN_TAG: RQ2 (R-)"         run "$MAIN_MODEL" pilot  CONDITIONS="$RQ2_RMINUS_CONDS" RMODES="R-"
stage "6 $MAIN_TAG: noise floor"      run "$MAIN_MODEL" repeat REPEAT_CONDITIONS="$REPEAT_CONDS"
POOL="$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl"
for m in $OTHER_MODELS; do
  t=$(tag_of "$m")
  stage "7 $t: dev check"   run "$m" dev   CONDITIONS="s0,s2,2"
  stage "7 $t: RQ1 + RQ2"   run "$m" pilot CONDITIONS="$RQ1_CONDS,$RQ2_CONDS" POOL_FROM="$POOL"
done

echo; echo "################ [night] REPORT"
for m in $MAIN_MODEL $OTHER_MODELS; do
  t=$(tag_of "$m")
  d="$RUNS_DIR/$t/pilot"
  [ -s "$d/episodes.jsonl" ] || { echo "== $t: no results"; continue; }
  echo; echo "==================== $t ===================="
  rep=""; [ -s "$RUNS_DIR/$t/repeat/episodes.jsonl" ] && rep="--repeat-dir $RUNS_DIR/$t/repeat"
  sed -n '/^## 1\. Selection/,/^## 3\. /p' "$d/summary.md" 2>/dev/null | sed '$d'
  # shellcheck disable=SC2086
  "$PY" scripts/behavior.py "$d" $rep || true
done
echo; echo "################ [night] STAGES"
printf '%s\n' "${RESULTS[@]}"
echo "[night] done. log: $NIGHT_LOG   per-stage output: $LOG_DIR/night_rq_full.log   per model: runs/<model>-w18/pilot/summary_rq.md"
