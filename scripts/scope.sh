#!/usr/bin/env bash
# DESIGN 13.20: how far the results reach. No new method and no prompt change (prompts v5.17): the plain agent
# (condition 2) next to 2r and 5cx, and the chain questions the 2Wiki preparation left out.
# Usage:  bash scripts/scope.sh            (override the settings below with env vars)
#
#   0   scripts/check_defence.py (CPU, seconds): the conditions on a toy KB, else nothing runs
#   A   2Wiki, the 571 prepared questions of 13.13 (scripts/heldout5c.sh, its list kept): condition 2. The records
#       of 2r, 5c and 5cx are there and are skipped (nothing reruns)
#   B   MetaQA 2-hop: condition 2 on the test questions of 13.14 (B1) and on the dev questions of 13.17 (B2)
#       (scripts/metaqa.sh; the lists are kept, earlier records are skipped)
#   C0  scripts/prepare_rejected.py (CPU; one scan of wiki-18): the dev chain questions that prepare_trainkb.py left
#       out, as a data directory (SC_REJ_DATA). It stops if it cannot reproduce which questions were prepared
#   C   those left-out questions (scripts/heldout5c.sh on SC_REJ_DATA: per category the first SC_C_N (150) of the
#       seed-7 order that no earlier run touched; records in runs/<model>-w18/trainkb_rejected): 2r and 5cx, then 2
#   D   report: runs/scope_summary.md (scripts/scope_report.py; its last section is the reading of 13.20)
#
#   Finished episodes are skipped, so an interrupted job continues with the same command. SC_PARTS=A, B, C or any
#   mix runs those parts only. Expected: A about 1.5 hours, B about 1 hour, C about 4.5 hours.
#   REPORT_ONLY=1: stage D only. MOCK_LLM=1: the scripted gold policy (a CPU pipeline check, never results).
#   Do not use DRY=1 on the server (it rewrites the question lists for a while).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$LOG_DIR"
S_LOG="$LOG_DIR/scope_$(date +%m%d_%H%M).log"
exec > >(tee -a "$S_LOG") 2>&1
T_START=$(date +%s)

export MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
export GATE_MODEL=${GATE_MODEL-microsoft/phi-4}
export OTHER_MODELS=${OTHER_MODELS-"microsoft/phi-4 Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct"}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
MQ_DATA=${MQ_DATA:-$KBGAP_ROOT/data_metaqa}
SC_REJ_DATA=${SC_REJ_DATA:-${TK_DATA}_rej}
SC_PARTS=${SC_PARTS:-ABC}
SC_A_CONDS=${SC_A_CONDS:-2}
SC_B_CONDS=${SC_B_CONDS:-2}
SC_B_N=${SC_B_N:-150}
SC_C_FIRST=${SC_C_FIRST:-2r,5cx}
SC_C_REST=${SC_C_REST-2}
SC_C_N=${SC_C_N:-150}
SC_A_BUDGET_MIN=${SC_A_BUDGET_MIN:-240}
SC_B_BUDGET_MIN=${SC_B_BUDGET_MIN:-150}
SC_C_BUDGET_MIN=${SC_C_BUDGET_MIN:-540}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

TAGS=("$(tag_of "$MAIN_MODEL")")
for m in $OTHER_MODELS; do t=$(tag_of "$m"); case " ${TAGS[*]} " in *" $t "*) ;; *) TAGS+=("$t");; esac; done

finish () {
  echo; echo "################ [scope] STAGES"
  printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
  local el=$(( $(date +%s) - T_START ))
  echo "[scope] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
  echo "[scope] log: $S_LOG   report: $RUNS_DIR/scope_summary.md"
}

report () {
  local dirs=() t
  for t in "${TAGS[@]}"; do dirs+=("$RUNS_DIR/$t"); done
  echo; echo "################ [scope] REPORT"
  "$PY" scripts/scope_report.py "${dirs[@]}" --rej-data-dir "$SC_REJ_DATA" --mq-data-dir "$MQ_DATA" \
      --out "$RUNS_DIR/scope_summary.md" || echo "[scope] scope_report.py failed"
}

if [ -n "${REPORT_ONLY:-}" ]; then report; finish; exit 0; fi

echo "[scope] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   parts: $SC_PARTS   models: $MAIN_MODEL $OTHER_MODELS"
echo "[scope] A (2Wiki prepared): $SC_A_CONDS   B (MetaQA test and dev): $SC_B_CONDS   C (2Wiki left out, $SC_C_N per category): $SC_C_FIRST, then ${SC_C_REST:-nothing}"

stage "0 the conditions on a toy KB (scripts/check_defence.py)" "$PY" scripts/check_defence.py
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then
  echo "[scope] stop: a condition does not do what it should (the FAIL lines above); nothing was run"
  finish; exit 1
fi

part_a () {
  ( if [ -n "${MOCK_LLM:-}" ]; then export DATA_DIR="$TK_DATA"; fi
    export TK_DATA HO_FIRST="2r,5c" HO_REST="$SC_A_CONDS" HO_BUDGET_MIN="$SC_A_BUDGET_MIN" \
           HO_SEARCH_CONDS="2,2r,4un,4ung,5c,5cn,5cx"
    bash scripts/heldout5c.sh )
}
part_b1 () {
  # 4ung, 2d and sa are named so that the tables of 13.16 keep their rows (their records are there and are skipped)
  ( export MQ_DATA MQ_FIRST="2r,5c" MQ_REST="4ung,2d,sa,$SC_B_CONDS" MQ_BUDGET_MIN="$SC_B_BUDGET_MIN"
    unset MQ_SPLIT MQ_SUB
    bash scripts/metaqa.sh )
}
part_b2 () {
  ( export MQ_DATA MQ_SPLIT=dev MQ_N="$SC_B_N" MQ_FIRST="2r,5c,5cx" MQ_REST="$SC_B_CONDS" MQ_CHAIN_CONDS="5c,5cx" \
           MQ_BUDGET_MIN="$SC_B_BUDGET_MIN"
    unset MQ_SUB
    bash scripts/metaqa.sh )
}
part_c0 () {
  "$PY" scripts/prepare_rejected.py --tk "$TK_DATA" --out "$SC_REJ_DATA"
}
part_c () {
  ( if [ -n "${MOCK_LLM:-}" ]; then export DATA_DIR="$SC_REJ_DATA"; fi
    export TK_DATA="$SC_REJ_DATA" HO_SUB=trainkb_rejected HO_OUT=rejected HO_REPORT=0 HO_OFFSET=0 HO_N="$SC_C_N" \
           HO_MIN=1 GATE_MODEL="" HO_FIRST="$SC_C_FIRST" HO_REST="$SC_C_REST" HO_EXTRA_SEEN=trainkb_heldout \
           HO_CHAIN_CONDS=5cx HO_SEARCH_CONDS="2,2r,5cx" HO_FUNNEL_CONDS=5cx HO_BUDGET_MIN="$SC_C_BUDGET_MIN"
    bash scripts/heldout5c.sh )
}

case $SC_PARTS in *A*) stage "A 2Wiki prepared questions: $SC_A_CONDS (scripts/heldout5c.sh)" part_a;; esac
case $SC_PARTS in *B*)
  stage "B1 MetaQA test questions: $SC_B_CONDS (scripts/metaqa.sh)" part_b1
  stage "B2 MetaQA dev questions: $SC_B_CONDS (scripts/metaqa.sh, MQ_SPLIT=dev)" part_b2;;
esac
case $SC_PARTS in *C*)
  stage "C0 the left-out chain questions (scripts/prepare_rejected.py)" part_c0
  if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then
    echo "[scope] part C is not run: the left-out questions could not be prepared (the [rej] lines above)"
  else
    stage "C 2Wiki left-out questions: $SC_C_FIRST, then ${SC_C_REST:-nothing} (scripts/heldout5c.sh)" part_c
  fi;;
esac
stop_llm
report
finish
