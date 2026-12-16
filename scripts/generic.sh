#!/usr/bin/env bash
# DESIGN 13.17: does 5c keep its gain with nothing written for one dataset's relations? One new condition, 5cx (5c's
# prompt and tool; the fill step without the paraphrase table, without the question sentences and with a reader
# question that names no relation). Prompts v5.17; every earlier condition is unchanged.
# Usage:  bash scripts/generic.sh            (override the settings below with env vars)
#
#   0  scripts/check_defence.py (CPU, seconds): 5cx does what 13.17 says on a toy KB, else nothing runs
#   A  2Wiki, the 571 held-out questions of 13.13 (scripts/heldout5c.sh, its list kept): 5cx. 2r and 5c are asked
#      for too; their records are there and are skipped (nothing reruns)
#   B  MetaQA dev questions (scripts/metaqa.sh with MQ_SPLIT=dev; per category the first GN_B_N (150) of the seed-7
#      order): 2r, 5c, 5cx. Records in runs/<model>-w18/metaqa_dev. The test records and runs/metaqa_summary.md
#      (13.14) are not touched
#   C  report: runs/generic_summary.md (scripts/generic_report.py; its last section is the reading of 13.17), the
#      slot table (runs/generic_chain.md) and the funnel of the dev run (runs/metaqa_dev_funnel.md)
#
#   Finished episodes are skipped, so an interrupted job continues with the same command. GN_PARTS=A or B runs one
#   part. Time: A about 1.5 hours (4 models x 571 questions x 1 condition, the judge), B about 1.5 hours (4 models x
#   600 questions x 3 conditions, the judge). REPORT_ONLY=1: stage C only. MOCK_LLM=1: the scripted gold policy (a
#   CPU pipeline check, never results). Do not use DRY=1 on the server (it rewrites the held-out list for a while).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$LOG_DIR"
G_LOG="$LOG_DIR/generic_$(date +%m%d_%H%M).log"
exec > >(tee -a "$G_LOG") 2>&1
T_START=$(date +%s)

export MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
export GATE_MODEL=${GATE_MODEL-microsoft/phi-4}
export OTHER_MODELS=${OTHER_MODELS-"microsoft/phi-4 Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct"}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
MQ_DATA=${MQ_DATA:-$KBGAP_ROOT/data_metaqa}
GN_PARTS=${GN_PARTS:-AB}
GN_A_CONDS=${GN_A_CONDS:-5cx}
GN_B_CONDS=${GN_B_CONDS:-2r,5c,5cx}
GN_B_N=${GN_B_N:-150}
GN_A_BUDGET_MIN=${GN_A_BUDGET_MIN:-300}
GN_B_BUDGET_MIN=${GN_B_BUDGET_MIN:-300}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

TAGS=("$(tag_of "$MAIN_MODEL")")
for m in $OTHER_MODELS; do t=$(tag_of "$m"); case " ${TAGS[*]} " in *" $t "*) ;; *) TAGS+=("$t");; esac; done

finish () {
  echo; echo "################ [generic] STAGES"
  printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
  local el=$(( $(date +%s) - T_START ))
  echo "[generic] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
  echo "[generic] log: $G_LOG   report: $RUNS_DIR/generic_summary.md"
}

report () {
  local dirs=() t
  for t in "${TAGS[@]}"; do dirs+=("$RUNS_DIR/$t"); done
  echo; echo "################ [generic] REPORT"
  "$PY" scripts/generic_report.py "${dirs[@]}" --mq-data-dir "$MQ_DATA" --out "$RUNS_DIR/generic_summary.md" \
    || echo "[generic] generic_report.py failed"
  "$PY" scripts/chain_stats.py "$RUNS_DIR" --sub trainkb_heldout --conds 5c,5cx --out "$RUNS_DIR/generic_chain.md" \
    || echo "[generic] chain_stats.py failed"
}

if [ -n "${REPORT_ONLY:-}" ]; then report; finish; exit 0; fi

echo "[generic] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   parts: $GN_PARTS   models: $MAIN_MODEL $OTHER_MODELS"
echo "[generic] A (2Wiki held-out): $GN_A_CONDS, budget $GN_A_BUDGET_MIN min   B (MetaQA dev, $GN_B_N per category): $GN_B_CONDS, budget $GN_B_BUDGET_MIN min"

stage "0 the conditions on a toy KB (scripts/check_defence.py)" "$PY" scripts/check_defence.py
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then
  echo "[generic] stop: a condition does not do what it should (the FAIL lines above); nothing was run"
  finish; exit 1
fi

part_a () {
  ( if [ -n "${MOCK_LLM:-}" ]; then export DATA_DIR="$TK_DATA"; fi
    export TK_DATA HO_FIRST="2r,5c" HO_REST="$GN_A_CONDS" HO_BUDGET_MIN="$GN_A_BUDGET_MIN"
    bash scripts/heldout5c.sh )
}
part_b () {
  ( export MQ_DATA MQ_SPLIT=dev MQ_N="$GN_B_N" MQ_FIRST="$GN_B_CONDS" MQ_REST="" MQ_CHAIN_CONDS="5c,5cx" \
           MQ_BUDGET_MIN="$GN_B_BUDGET_MIN"
    unset MQ_SUB
    bash scripts/metaqa.sh )
}

case $GN_PARTS in *A*) stage "A 2Wiki held-out questions: $GN_A_CONDS (scripts/heldout5c.sh)" part_a;; esac
case $GN_PARTS in *B*) stage "B MetaQA dev questions: $GN_B_CONDS (scripts/metaqa.sh, MQ_SPLIT=dev)" part_b;; esac
stop_llm
report
finish
