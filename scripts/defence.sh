#!/usr/bin/env bash
# DESIGN 13.15: what in 5c makes the difference, and is it more than decomposing the question first? One job, two
# datasets; prompts v5.16 (5c, 5cn, 2r, 4un, 4ung unchanged from v5.15).
# Usage:  bash scripts/defence.sh            (override the settings below with env vars)
#
#   0  scripts/check_defence.py (CPU, seconds): the five new conditions do what 13.15 says on a toy KB, else nothing
#      runs
#   0b MetaQA's inputs, data and test questions (scripts/metaqa.sh with MQ_PREP_ONLY=1; CPU, minutes), so that a
#      download or data problem of part B shows in the first minutes and not after part A
#   A  2Wiki, the 571 held-out questions of 13.13 (scripts/heldout5c.sh, its list kept): DF_A_CONDS (2d, sa, 5cg,
#      5ck, 5cv). 2r and 5c are asked for too, but their 13.13 records are there and are skipped (nothing reruns)
#   B  MetaQA 2-hop (scripts/metaqa.sh, DESIGN 13.14): 2r and 5c (13.14's verdict), then DF_B_REST (4ung, 2d, sa)
#   C  report: runs/defence_summary.md (scripts/defence_report.py; its last section is the reading of 13.15), the slot
#      table of the 5c variants (runs/defence_chain.md) and the searches (runs/defence_search.md). Each part also
#      writes its own report (runs/heldout_summary.md, runs/metaqa_summary.md: 13.13's and 13.14's verdicts)
#
#   Finished episodes are skipped, so an interrupted job continues with the same command. DF_PARTS=A or B runs one
#   part. Time: A about 7 hours (4 models x 571 questions x 5 conditions, the judge), B about 7-8 hours (data, gate,
#   4 models x 600 questions x 5 conditions, the judge); each part stops starting episodes at its own budget
#   (DF_A_BUDGET_MIN, DF_B_BUDGET_MIN, 600 each) so its judge and report always run.
#   DRY=1: a few questions per category in both parts (pipeline check). REPORT_ONLY=1: stage C only.
#   MOCK_LLM=1: the scripted gold policy (a CPU pipeline check, never results).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$LOG_DIR"
D_LOG="$LOG_DIR/defence_$(date +%m%d_%H%M).log"
exec > >(tee -a "$D_LOG") 2>&1
T_START=$(date +%s)

export MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
export GATE_MODEL=${GATE_MODEL-microsoft/phi-4}
export OTHER_MODELS=${OTHER_MODELS-"microsoft/phi-4 Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct"}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
MQ_DATA=${MQ_DATA:-$KBGAP_ROOT/data_metaqa}
DF_PARTS=${DF_PARTS:-AB}
DF_A_CONDS=${DF_A_CONDS:-2d,sa,5cg,5ck,5cv}
DF_B_REST=${DF_B_REST:-4ung,2d,sa}
DF_A_BUDGET_MIN=${DF_A_BUDGET_MIN:-600}
DF_B_BUDGET_MIN=${DF_B_BUDGET_MIN:-600}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

TAGS=("$(tag_of "$MAIN_MODEL")")
for m in $OTHER_MODELS; do t=$(tag_of "$m"); case " ${TAGS[*]} " in *" $t "*) ;; *) TAGS+=("$t");; esac; done

finish () {
  echo; echo "################ [defence] STAGES"
  printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
  local el=$(( $(date +%s) - T_START ))
  echo "[defence] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
  echo "[defence] log: $D_LOG   report: $RUNS_DIR/defence_summary.md (and heldout_summary.md, metaqa_summary.md)"
}

report () {
  local dirs=() t
  for t in "${TAGS[@]}"; do dirs+=("$RUNS_DIR/$t"); done
  echo; echo "################ [defence] REPORT"
  "$PY" scripts/defence_report.py "${dirs[@]}" --mq-data-dir "$MQ_DATA" --out "$RUNS_DIR/defence_summary.md" \
    || echo "[defence] defence_report.py failed"
  "$PY" scripts/chain_stats.py "$RUNS_DIR" --sub trainkb_heldout --conds 5c,5cg,5ck,5cv --out "$RUNS_DIR/defence_chain.md" \
    || echo "[defence] chain_stats.py failed"
  "$PY" scripts/search_stats.py "$RUNS_DIR" --sub trainkb_heldout --conds "2r,5c,$DF_A_CONDS" \
      --out "$RUNS_DIR/defence_search.md" || echo "[defence] search_stats.py failed"
}

if [ -n "${REPORT_ONLY:-}" ]; then report; finish; exit 0; fi

echo "[defence] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   parts: $DF_PARTS   models: $MAIN_MODEL $OTHER_MODELS"
echo "[defence] A (2Wiki held-out): $DF_A_CONDS, budget $DF_A_BUDGET_MIN min   B (MetaQA): 2r,5c then $DF_B_REST, budget $DF_B_BUDGET_MIN min"

stage "0 the five conditions on a toy KB (scripts/check_defence.py)" "$PY" scripts/check_defence.py
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then
  echo "[defence] stop: a condition of DESIGN 13.15 does not do what it should (the FAIL lines above); nothing was run"
  finish; exit 1
fi

prep_b () {   # MetaQA's downloads, data and question lists (no GPU): part B cannot fail on them hours later
  ( export MQ_DATA MQ_PREP_ONLY=1; bash scripts/metaqa.sh )
}
case $DF_PARTS in *B*)
  stage "0b MetaQA inputs, data and test questions (no GPU; scripts/metaqa.sh, MQ_PREP_ONLY=1)" prep_b
  if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then
    echo "[defence] WARNING: MetaQA could not be prepared (the lines above). Part A runs; part B will fail the same way"
    echo "          until this is fixed (then: DF_PARTS=B bash scripts/defence.sh)."
  fi;;
esac
echo "[defence] preflight after $(( ($(date +%s) - T_START) / 60 )) min (both should say OK before the GPU work starts):"
printf '          %s\n' "${RESULTS[@]}"

part_a () {
  # the scripted gold policy reads the gold chains of the train-only KB questions
  ( if [ -n "${MOCK_LLM:-}" ]; then export DATA_DIR="$TK_DATA"; fi
    export TK_DATA HO_FIRST="2r,5c" HO_REST="$DF_A_CONDS" HO_BUDGET_MIN="$DF_A_BUDGET_MIN"
    bash scripts/heldout5c.sh )
}
part_b () {
  ( export MQ_DATA MQ_FIRST="2r,5c" MQ_REST="$DF_B_REST" MQ_BUDGET_MIN="$DF_B_BUDGET_MIN"
    bash scripts/metaqa.sh )
}

case $DF_PARTS in *A*) stage "A 2Wiki held-out questions: $DF_A_CONDS (scripts/heldout5c.sh)" part_a;; esac
case $DF_PARTS in *B*) stage "B MetaQA: 2r,5c then $DF_B_REST (scripts/metaqa.sh)" part_b;; esac
stop_llm
report
finish
