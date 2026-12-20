#!/usr/bin/env bash
# DESIGN 13.23 (part T): the models' thinking mode ON. Every result so far has it off (NO_THINKING=1), and the gain of
# 5c / 5cx over 2r is largest for the two Qwen3 models. This repeats 2r, 5cx and 2 on the same 571 questions of
# 13.13 for the models that have the switch, with thinking on, and nothing else changed (prompts v5.17).
# Usage:  bash scripts/think.sh            (override the settings below with env vars)
#
#   Questions: the list and the selection of runs/<model>-w18/trainkb_heldout (TH_FROM), copied into
#   runs/<model>-w18/trainkb_heldout_think (TH_SUB), where the thinking records go. The thinking-off records stay
#   where they are and are only read.
#   Thinking mode: the settings of scripts/env.sh (THINK_TEMPERATURE 0.6, THINK_TOP_P 0.95, THINK_TOP_K 20: the model
#   card's for that mode; THINK_MAX_TOKENS 4096 per call). The thoughts are cut off every output before the agent
#   reads it and are not kept in the conversation (kbgap/llm.py). The judge stays the main model with thinking off.
#
#   0  scripts/check_think.py (CPU, a second): thinking mode changes what it should and nothing else, else nothing
#      runs; the questions; the retriever server
#   1  per model (TH_MODELS; the main model last, so that it stays up as the judge), one server start:
#        a  the first TH_SMOKE_N (2) questions per category under TH_FIRST, then a look at the calls
#           (scripts/think_tools.py check): if fewer than half of them have thoughts, or more than half ran out of
#           tokens inside the thoughts, the part stops here (these episodes are kept and not run again)
#        b  TH_FIRST (2r, 5cx) on every question, then TH_REST (2)
#   2  semantic scores (judge: the main model, thinking off, as for every other run)
#   3  report: runs/think_summary.md (scripts/think_report.py; its last section is the reading of 13.23)
#
#   Time: TH_BUDGET_MIN (540) minutes from the start; no stage and no episode starts after TH_BUDGET_MIN -
#   TH_RESERVE_MIN (30), and a model gets at most its share of what is left, so the judge and the report always run.
#   What was not started is run by the same command later. REPORT_ONLY=1 prints the report again.
#   MOCK_LLM=1: the scripted gold policy with scripted thoughts (a CPU pipeline check, never results).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$LOG_DIR"
T_LOG="$LOG_DIR/think_$(date +%m%d_%H%M).log"
exec > >(tee -a "$T_LOG") 2>&1
T_START=$(date +%s)

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
TH_MODELS=${TH_MODELS-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
TH_FROM=${TH_FROM:-trainkb_heldout}
TH_SUB=${TH_SUB:-trainkb_heldout_think}
TH_FIRST=${TH_FIRST-2r,5cx}
TH_REST=${TH_REST-2}
TH_SMOKE_N=${TH_SMOKE_N:-2}
TH_BUDGET_MIN=${TH_BUDGET_MIN:-540}
TH_RESERVE_MIN=${TH_RESERVE_MIN:-30}
TH_WORKERS=${TH_WORKERS:-$WORKERS}
LIST=heldout_list.json
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
if [ -n "${MOCK_LLM:-}" ]; then export DATA_DIR="$TK_DATA"; fi
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh
DEADLINE=$(( T_START + (TH_BUDGET_MIN - TH_RESERVE_MIN) * 60 ))
left_min () { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
conds_all () { echo "NP:$1;NA:$1;NB:$1;NN:$1"; }

# the main model last (it stays up as the judge)
MODELS=()
for m in $TH_MODELS; do [ "$m" != "$MAIN_MODEL" ] && MODELS+=("$m"); done
for m in $TH_MODELS; do [ "$m" = "$MAIN_MODEL" ] && MODELS+=("$m"); done
TAGS=(); for m in ${MODELS[@]+"${MODELS[@]}"}; do TAGS+=("$(tag_of "$m")"); done

CUR=""
serve () {   # model: its server, unless it is the one already up
  if [ "$CUR" = "$1" ] && llm_ready; then echo "[llm] $1 is up"; return 0; fi
  stop_llm; CUR=""
  export MODEL="$1" SERVED_NAME="$1" TAG="$(tag_of "$1")"
  start_llm && CUR="$1"
}

think_run () {   # model conditions deadline [extra args...]: episodes with thinking on
  local m=$1 c=$2 dl=$3 t; shift 3
  t=$(tag_of "$m")
  "$PY" scripts/run_trainkb.py --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --out "$RUNS_DIR/$t/$TH_SUB" \
      --model "$m" --base-url "http://localhost:$PORT/v1" --n 1000000 --seed "${UNF_SEED:-7}" --cats NP,NA,NB,NN \
      --workers "$TH_WORKERS" --save-messages --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" --free-writes \
      --existing-only --only-qids "$RUNS_DIR/$t/$TH_SUB/$LIST" --conds "$(conds_all "$c")" --deadline "$dl" \
      --thinking "$@" 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|episodes|error|warn)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

finish () {
  echo; echo "################ [think] STAGES"
  printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
  local el=$(( $(date +%s) - T_START ))
  echo "[think] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
  echo "[think] log: $T_LOG   report: $RUNS_DIR/think_summary.md"
}

report () {
  local dirs=() t
  for t in ${TAGS[@]+"${TAGS[@]}"}; do dirs+=("$RUNS_DIR/$t"); done
  echo; echo "################ [think] REPORT"
  "$PY" scripts/think_report.py ${dirs[@]+"${dirs[@]}"} --runs-dir "$RUNS_DIR" --from-sub "$TH_FROM" --sub "$TH_SUB" \
      --list "$LIST" --out "$RUNS_DIR/think_summary.md" || echo "[think] think_report.py failed"
}

failed_last () { [ "${RESULTS[-1]%% *}" = "FAILED" ]; }

if [ -n "${REPORT_ONLY:-}" ]; then report; finish; exit 0; fi
if [ "${#MODELS[@]}" = 0 ]; then echo "[think] TH_MODELS is empty: nothing to run"; exit 0; fi

echo "[think] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   models: ${MODELS[*]}   judge: $MAIN_MODEL (thinking off)"
echo "[think] thinking ON: temperature $THINK_TEMPERATURE, top_p $THINK_TOP_P, top_k $THINK_TOP_K, at most $THINK_MAX_TOKENS tokens per call, seed $THINK_SEED"
echo "[think] conditions: $TH_FIRST, then ${TH_REST:-nothing}   questions: those of $TH_FROM   records: $TH_SUB   budget: $TH_BUDGET_MIN min"

stage "0a thinking mode changes what it should and nothing else (scripts/check_think.py)" "$PY" scripts/check_think.py
if failed_last; then echo "[think] stop: the FAIL lines above; nothing was run"; finish; exit 1; fi
for m in "${MODELS[@]}"; do
  t=$(tag_of "$m")
  stage "0b $t: the questions of $TH_FROM" "$PY" scripts/think_tools.py copy "$RUNS_DIR/$t/$TH_FROM" "$RUNS_DIR/$t/$TH_SUB"
  if failed_last; then echo "[think] stop: the [think] lines above; nothing was run"; finish; exit 1; fi
done
if [ "${#MODELS[@]}" -gt 1 ]; then
  SELS=(); for t in "${TAGS[@]}"; do SELS+=("$RUNS_DIR/$t/$TH_SUB/$LIST"); done
  stage "0c the same questions for every model" "$PY" scripts/heldout_tools.py same "${SELS[@]}"
  if failed_last; then finish; exit 1; fi
fi
stage "0d retriever server" start_retriever
if failed_last; then finish; exit 1; fi

STOPPED=""
n_left=${#MODELS[@]}
for m in "${MODELS[@]}"; do
  t=$(tag_of "$m")
  if [ -n "$STOPPED" ]; then RESULTS+=("SKIPPED $t: the look at the first calls stopped the part ($STOPPED)"); continue; fi
  # shellcheck disable=SC2046
  n=$("$PY" scripts/public_tools.py todo "$RUNS_DIR/$t/$TH_SUB" "$RUNS_DIR/$t/$TH_SUB/$LIST" $(echo "$TH_FIRST,$TH_REST" | tr ',' ' '))
  if [ "$n" = 0 ]; then RESULTS+=("OK      0 min  1 $t: its thinking-on records are there already"); n_left=$(( n_left - 1 )); continue; fi
  if [ "$(left_min)" -lt 15 ]; then RESULTS+=("SKIPPED $t: time budget used up"); n_left=$(( n_left - 1 )); continue; fi
  # this model's share of what is left (the last model gets all of it)
  MODEL_DL=$(( $(date +%s) + (DEADLINE - $(date +%s)) / n_left ))
  n_left=$(( n_left - 1 ))
  if ! serve "$m"; then RESULTS+=("FAILED  $t: the model server did not start"); stop_llm; CUR=""; continue; fi
  echo "$(date '+%m-%d %H:%M')  think (thinking ON: T=$THINK_TEMPERATURE top_p=$THINK_TOP_P top_k=$THINK_TOP_K max_tokens=$THINK_MAX_TOKENS seed=$THINK_SEED)  server: ${LLM_SETTINGS:-?}" >> "$RUNS_DIR/$t/$TH_SUB/server.txt"
  if [ -n "$TH_FIRST" ] && [ "$TH_SMOKE_N" -gt 0 ]; then
    stage "1a $t: the first $TH_SMOKE_N questions per category, $TH_FIRST" think_run "$m" "$TH_FIRST" "$MODEL_DL" --limit-per-cat "$TH_SMOKE_N"
    "$PY" scripts/think_tools.py check "$RUNS_DIR/$t/$TH_SUB"; rc=$?
    if [ "$rc" = 4 ] || [ "$rc" = 2 ]; then
      STOPPED="$t"
      RESULTS+=("STOPPED 1a $t: the first calls do not look like thinking mode (the [think] lines above)")
      # these few episodes are not thinking-mode results: put aside, so that a later run starts from nothing
      aside="stopped_$(date +%m%d_%H%M%S)"
      for f in episodes.jsonl think_calls.jsonl semantic.jsonl; do
        [ -e "$RUNS_DIR/$t/$TH_SUB/$f" ] && mv "$RUNS_DIR/$t/$TH_SUB/$f" "$RUNS_DIR/$t/$TH_SUB/$aside.$f"
      done
      echo "[think] the records of this look were put aside ($RUNS_DIR/$t/$TH_SUB/$aside.*)"
      [ "$m" != "$MAIN_MODEL" ] && { stop_llm; CUR=""; }
      continue
    fi
  fi
  if [ -n "$TH_FIRST" ]; then stage "1b $t: $TH_FIRST, thinking on" think_run "$m" "$TH_FIRST" "$MODEL_DL"; fi
  if [ -n "$TH_REST" ]; then
    if [ $(( (MODEL_DL - $(date +%s)) / 60 )) -ge 10 ]; then stage "1b $t: $TH_REST, thinking on" think_run "$m" "$TH_REST" "$MODEL_DL"
    else RESULTS+=("SKIPPED $t: $TH_REST (this model's share of the time is used up)"); fi
  fi
  "$PY" scripts/think_tools.py check "$RUNS_DIR/$t/$TH_SUB" || true
  [ "$m" != "$MAIN_MODEL" ] && { stop_llm; CUR=""; }
done

# 2  the judge: the main model, thinking off
DIRS=()
for t in "${TAGS[@]}"; do [ -s "$RUNS_DIR/$t/$TH_SUB/episodes.jsonl" ] && DIRS+=("$RUNS_DIR/$t/$TH_SUB"); done
if [ "${#DIRS[@]}" -gt 0 ] && [ -z "${NO_RESCORE:-}" ] && [ "$("$PY" scripts/public_tools.py unscored "${DIRS[@]}")" = 0 ]; then
  RESULTS+=("OK      0 min  2 semantic scores: every record has one already")
elif [ "${#DIRS[@]}" -gt 0 ] && [ -z "${NO_RESCORE:-}" ]; then
  if serve "$MAIN_MODEL"; then
    stage "2 semantic scores (judge: $MAIN_MODEL, thinking off)" "$PY" scripts/rescore.py "${DIRS[@]}" --model "$MAIN_MODEL" \
        --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" --no-thinking
  else
    RESULTS+=("FAILED  2 the judge's server did not start")
  fi
fi
stop_llm

report
finish
