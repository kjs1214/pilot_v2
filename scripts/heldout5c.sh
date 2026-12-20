#!/usr/bin/env bash
# DESIGN 13.13: the slot chain with kb_chain as the only tool (5c, 5cn; prompt v5.15) against 2r, 4un and 4ung, on
# unfiltered questions that no earlier run touched. One job; finished questions and episodes are skipped, so an
# interrupted job continues with the same command.
# Usage:  bash scripts/heldout5c.sh            (override the settings below with env vars)
#
#   Questions: per category (NP / NA / NB / NN) the first HO_N (150) of the seed-7 unfiltered order after position
#   HO_OFFSET (150: the first 150 are the questions of DESIGN 13.11 and 13.12), leaving out every question an
#   earlier run touched (scripts/heldout_tools.py used; the list is written by the first run of this job and then
#   kept, so a rerun takes the same questions). With fewer than HO_N left in a category, all that are left, if at
#   least HO_MIN (100). The same questions for every model: runs/<model>-w18/trainkb_heldout/heldout_list.json,
#   written by stage 0 of every run and the only questions stage 2 and the report use. Records: same directory.
#
#   0  the used questions and how many unused ones each category has (no GPU: stops here if too few), the retriever
#      server, per model the held-out questions (no model call), checked against the earlier selections and across
#      the models
#   1  gate (GATE_MODEL, phi-4: 5s broke there because it did not call kb_chain, DESIGN 13.12): 5c on the first
#      GATE_N (34) gap questions per category of the questions 13.12 used (runs/<model>-w18/trainkb_gate5c). If it
#      calls kb_chain on fewer than GATE_MIN (50%) of them, the job stops there: 5c did not fix what broke 5s for
#      that model, and the held-out run is not worth its credits
#   2  per model, one server start (the gate model first; the main model last, so that it stays up as the judge):
#      HO_FIRST (2r, 5c: what the verdict needs) on every held-out question, then HO_REST (4un, 4ung, 5cn)
#   3  semantic scores of every new record (judge: the main model, as for every other run)
#   4  report: runs/heldout_summary.md (its last section is the verdict of DESIGN 13.13), then the slot, search and
#      funnel tables of the held-out run: runs/heldout_chain.md, heldout_search.md, heldout_funnel.md
#
#   Time: HO_BUDGET_MIN (720) minutes from the start; no stage and no episode starts after HO_BUDGET_MIN -
#   HO_RESERVE_MIN (30) minutes, so the judge and the report always run. What was not started is run by the same
#   command later. Expected: 7-9 hours (4 models x 600 questions x 5 conditions, and the judge).
#   DRY=1: 3 questions per category and 2 per gap category in the gate, every stage, the gate not enforced.
#   REPORT_ONLY=1 prints the report again (no model call).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$LOG_DIR"
H_LOG="$LOG_DIR/heldout5c_$(date +%m%d_%H%M).log"
exec > >(tee -a "$H_LOG") 2>&1
T_START=$(date +%s)

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
GATE_MODEL=${GATE_MODEL-microsoft/phi-4}
OTHER_MODELS=${OTHER_MODELS-"microsoft/phi-4 Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
HO_N=${HO_N:-150}
HO_MIN=${HO_MIN:-100}
HO_OFFSET=${HO_OFFSET:-150}
HO_FIRST=${HO_FIRST-2r,5c}
HO_REST=${HO_REST-4un,4ung,5cn}
HO_SUB=${HO_SUB:-trainkb_heldout}
SEEN_SUB=${SEEN_SUB:-trainkb_unfiltered}
GATE_SUB=${GATE_SUB:-trainkb_gate5c}
GATE_N=${GATE_N:-34}
GATE_MIN=${GATE_MIN:-0.5}
UNF_SEED=${UNF_SEED:-7}
HO_BUDGET_MIN=${HO_BUDGET_MIN:-720}
HO_RESERVE_MIN=${HO_RESERVE_MIN:-30}
# Switches for other question sets that reuse these stages (scripts/scope.sh, DESIGN 13.20); the defaults are
# the held-out run of 13.13. HO_OUT: prefix of the report files. HO_REPORT=0: no 13.13 report (another report
# reads the records). HO_EXTRA_SEEN: more record folders whose questions the new list must not contain.
HO_OUT=${HO_OUT:-heldout}
HO_REPORT=${HO_REPORT:-1}
HO_EXTRA_SEEN=${HO_EXTRA_SEEN:-}
HO_CHAIN_CONDS=${HO_CHAIN_CONDS:-5c,5cn}
HO_SEARCH_CONDS=${HO_SEARCH_CONDS:-2r,4un,4ung,5c,5cn}
HO_FUNNEL_CONDS=${HO_FUNNEL_CONDS:-4un,5c,5cn}
USED="$RUNS_DIR/heldout_used_qids.json"
LIST=heldout_list.json
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
ENFORCE_GATE=1
if [ -n "${DRY:-}" ]; then
  HO_N=3; HO_MIN=1; GATE_N=2; ENFORCE_GATE=0
  echo "[heldout] DRY=1: $HO_N questions per category, $GATE_N per gap category in the gate (not enforced)"
fi
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh
DEADLINE=$(( T_START + (HO_BUDGET_MIN - HO_RESERVE_MIN) * 60 ))
left_min () { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
conds_all () { echo "NP:$1;NA:$1;NB:$1;NN:$1"; }
think=(); if [ "${NO_THINKING:-1}" = "1" ]; then think=(--no-thinking); fi

# the gate model first (its server is up after the gate), the main model last (it stays up as the judge)
MODELS=()
for m in $OTHER_MODELS; do [ "$m" = "$GATE_MODEL" ] && [ "$m" != "$MAIN_MODEL" ] && MODELS+=("$m"); done
for m in $OTHER_MODELS; do [ "$m" != "$GATE_MODEL" ] && [ "$m" != "$MAIN_MODEL" ] && MODELS+=("$m"); done
MODELS+=("$MAIN_MODEL")
TAGS=(); for m in "${MODELS[@]}"; do TAGS+=("$(tag_of "$m")"); done
if [ -n "$GATE_MODEL" ]; then
  case " ${TAGS[*]} " in *" $(tag_of "$GATE_MODEL") "*) ;; *) TAGS=("$(tag_of "$GATE_MODEL")" "${TAGS[@]}");; esac
fi

CUR=""
serve () {   # model: its server, unless it is the one already up
  if [ "$CUR" = "$1" ] && llm_ready; then echo "[llm] $1 is up"; return 0; fi
  stop_llm; CUR=""
  export MODEL="$1" SERVED_NAME="$1" TAG="$(tag_of "$1")"
  start_llm && CUR="$1"
}

used_list () { "$PY" scripts/heldout_tools.py used "$RUNS_DIR" --skip "$HO_SUB,$GATE_SUB" --out "$USED"; }
pool_check () {
  "$PY" scripts/heldout_tools.py pool --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --used "$USED" \
      --seed "$UNF_SEED" --offset "$HO_OFFSET" --n "$HO_N" --min "$HO_MIN"
}

heldout_sample () {   # model: its held-out questions (no model call); every model gets the same ones
  local t rc old=() m2 d
  t=$(tag_of "$1")
  "$PY" scripts/run_trainkb.py --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --out "$RUNS_DIR/$t/$HO_SUB" \
      --model "$1" --n "$HO_N" --seed "$UNF_SEED" --cats NP,NA,NB,NN --judge-candidates "$JUDGE_CANDIDATES" \
      --unfiltered --offset "$HO_OFFSET" --exclude-used "$USED" --heldout-out "$RUNS_DIR/$t/$HO_SUB/$LIST" \
      --plan-only --min-heldout "$HO_MIN" 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|error|warn)\]|Traceback|Error"
  rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || return "$rc"
  for m2 in "${TAGS[@]}"; do     # every question these runs used is in their selections (baselines: episodes)
    for d in trainkb "$SEEN_SUB" "$GATE_SUB" $HO_EXTRA_SEEN; do old+=("$RUNS_DIR/$m2/$d/selection.jsonl"); done
    for d in baselines baselines_unfiltered; do old+=("$RUNS_DIR/$m2/$d/episodes.jsonl"); done
  done
  "$PY" scripts/heldout_tools.py overlap "$RUNS_DIR/$t/$HO_SUB/$LIST" "${old[@]}"
}

gate_run () {   # model: 5c on the first GATE_N gap questions per category of the questions 13.12 used
  local t; t=$(tag_of "$1")
  mkdir -p "$RUNS_DIR/$t/$GATE_SUB"
  echo "$(date '+%m-%d %H:%M')  heldout5c gate  server: ${LLM_SETTINGS:-?}" >> "$RUNS_DIR/$t/$GATE_SUB/server.txt"
  "$PY" scripts/run_trainkb.py --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --out "$RUNS_DIR/$t/$GATE_SUB" \
      --model "$1" --base-url "http://localhost:$PORT/v1" --n "$GATE_N" --seed "$UNF_SEED" --cats NA,NB,NN \
      --workers "$WORKERS" --save-messages --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" --free-writes \
      --unfiltered --conds "NA:5c;NB:5c;NN:5c" --deadline "$DEADLINE" ${think[@]+"${think[@]}"} 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|episodes|error|warn)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

gate_check () {   # model: 0 pass, 4 stop, 2 / 3 not run (fully) yet
  local t; t=$(tag_of "$1")
  "$PY" scripts/heldout_tools.py gate "$RUNS_DIR/$t/$GATE_SUB" --cond 5c --min "$GATE_MIN" --need $(( 3 * GATE_N )) \
      --compare "$RUNS_DIR/$t/$SEEN_SUB" --compare-cond 5s
}

gate_stage () {
  local rc
  gate_check "$GATE_MODEL" > /dev/null; rc=$?
  if [ "$rc" = 2 ] || [ "$rc" = 3 ]; then
    serve "$GATE_MODEL" || { echo "[heldout] the gate model's server did not start"; return 1; }
    gate_run "$GATE_MODEL" || { echo "[heldout] the gate run failed"; return 1; }
  fi
  gate_check "$GATE_MODEL"
}

heldout_run () {   # model conditions
  local m=$1 c=$2 t; t=$(tag_of "$m")
  "$PY" scripts/run_trainkb.py --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --out "$RUNS_DIR/$t/$HO_SUB" \
      --model "$m" --base-url "http://localhost:$PORT/v1" --n "$HO_N" --seed "$UNF_SEED" --cats NP,NA,NB,NN \
      --workers "$WORKERS" --save-messages --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" --free-writes \
      --unfiltered --offset "$HO_OFFSET" --exclude-used "$USED" --only-qids "$RUNS_DIR/$t/$HO_SUB/$LIST" \
      --conds "$(conds_all "$c")" --deadline "$DEADLINE" ${think[@]+"${think[@]}"} 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|episodes|error|warn)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

failed_last () { [ "${RESULTS[-1]%% *}" = "FAILED" ]; }
finish () {
  echo; echo "################ [heldout] STAGES"
  printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
  local el=$(( $(date +%s) - T_START ))
  echo "[heldout] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
  if [ "$HO_REPORT" = 1 ]; then echo "[heldout] log: $H_LOG   report: $RUNS_DIR/heldout_summary.md"
  else echo "[heldout] log: $H_LOG   tables: $RUNS_DIR/${HO_OUT}_chain.md, ${HO_OUT}_search.md, ${HO_OUT}_funnel.md"; fi
}

report () {
  local dirs=() t
  for t in "${TAGS[@]}"; do dirs+=("$RUNS_DIR/$t"); done
  echo; echo "################ [heldout] REPORT"
  if [ "$HO_REPORT" = 1 ]; then
  "$PY" scripts/heldout_report.py "${dirs[@]}" --main "$(tag_of "$MAIN_MODEL")" --sub "$HO_SUB" --list "$LIST" --seen-sub "$SEEN_SUB" \
      --gate-sub "$GATE_SUB" --gate-model "${GATE_MODEL:+$(tag_of "$GATE_MODEL")}" --gate-min "$GATE_MIN" \
      ${1:+--gate-only} --out "$RUNS_DIR/heldout_summary.md" || echo "[heldout] heldout_report.py failed"
  else
    echo "[heldout] HO_REPORT=0: no 13.13 report for $HO_SUB (runs/heldout_summary.md is left as it is)"
  fi
  if [ "${1:-}" != "gate-only" ]; then
    echo; echo "################ [heldout] SLOTS, SEARCHES, FUNNEL (held-out questions)"
    "$PY" scripts/chain_stats.py "$RUNS_DIR" --sub "$HO_SUB" --conds "$HO_CHAIN_CONDS" --out "$RUNS_DIR/${HO_OUT}_chain.md" \
      || echo "[heldout] chain_stats.py failed"
    "$PY" scripts/search_stats.py "$RUNS_DIR" --sub "$HO_SUB" --conds "$HO_SEARCH_CONDS" \
        --out "$RUNS_DIR/${HO_OUT}_search.md" || echo "[heldout] search_stats.py failed"
    "$PY" scripts/funnel.py "$RUNS_DIR" --sub "$HO_SUB" --conds "$HO_FUNNEL_CONDS" --out "$RUNS_DIR/${HO_OUT}_funnel.md" \
      || echo "[heldout] funnel.py failed"
  fi
}

if [ -n "${REPORT_ONLY:-}" ]; then report; finish; exit 0; fi

echo "[heldout] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   models: ${MODELS[*]}   gate: ${GATE_MODEL:-none}"
echo "[heldout] per category: $HO_N (at least $HO_MIN) after position $HO_OFFSET of the seed-$UNF_SEED order, none touched before"
echo "[heldout] conditions: $HO_FIRST, then $HO_REST   budget: $HO_BUDGET_MIN min (no stage starts after $(( HO_BUDGET_MIN - HO_RESERVE_MIN )) min)"
"$PY" -c "from kbgap.prompts import CONDITIONS as C; import sys; sys.exit(0 if {'5c', '5cn'} <= set(C) else 1)" \
  || { echo "[heldout] kbgap/prompts.py has no 5c / 5cn: git pull first"; exit 1; }

# 0  questions
stage "0a questions earlier runs touched" used_list
if failed_last; then finish; exit 1; fi
stage "0b unused questions per category" pool_check
if failed_last; then
  echo "[heldout] stop: too few unused questions (the [pool] lines above). A lower HO_MIN or another HO_OFFSET goes"
  echo "          into DESIGN 13.13 before the run."
  finish; exit 1
fi
stage "0c retriever server" start_retriever
if failed_last; then finish; exit 1; fi
for m in "${MODELS[@]}"; do
  stage "0d $(tag_of "$m"): held-out questions" heldout_sample "$m"
  if failed_last; then
    echo "[heldout] stop: see the [select] / [heldout] / [overlap] lines above (too few unused questions in a category:"
    echo "          HO_MIN lower, or HO_OFFSET; any change goes into DESIGN 13.13 before the run)"
    finish; exit 1
  fi
done
SELS=(); for m in "${MODELS[@]}"; do SELS+=("$RUNS_DIR/$(tag_of "$m")/$HO_SUB/$LIST"); done
stage "0e the same held-out questions for every model" "$PY" scripts/heldout_tools.py same "${SELS[@]}"
if failed_last; then finish; exit 1; fi

# 1  gate
if [ -n "$GATE_MODEL" ]; then
  echo; echo "################ [heldout] START  1 gate: $(tag_of "$GATE_MODEL"), 5c on $GATE_N gap questions per category it saw in 13.12   ($(date '+%m-%d %H:%M'))"
  t0=$SECONDS
  gate_stage; GATE_RC=$?
  case $GATE_RC in
    0) RESULTS+=("OK      $(( (SECONDS - t0) / 60 )) min  1 gate: pass") ;;
    4) RESULTS+=("STOPPED $(( (SECONDS - t0) / 60 )) min  1 gate: kb_chain called on fewer than $(awk -v x="$GATE_MIN" 'BEGIN { printf "%.0f", 100 * x }')% of the gap questions") ;;
    *) RESULTS+=("FAILED  $(( (SECONDS - t0) / 60 )) min  1 gate (exit $GATE_RC)") ;;
  esac
  echo "################ [heldout] END    1 gate   -> ${RESULTS[-1]}"
  if [ "$GATE_RC" != 0 ] && [ "$GATE_RC" != 4 ]; then stop_llm; finish; exit 1; fi
  if [ "$GATE_RC" = 4 ] && [ "$ENFORCE_GATE" = 1 ]; then
    stop_llm
    echo "[heldout] the gate stopped the job (DESIGN 13.13): no held-out episodes were run"
    report gate-only; finish; exit 0
  fi
  [ "$GATE_RC" = 4 ] && echo "[heldout] DRY=1: the gate would stop the job here; going on"
  case " ${MODELS[*]} " in *" $GATE_MODEL "*) ;; *) stop_llm; CUR="";; esac
fi

# 2  per model, one server start
for m in "${MODELS[@]}"; do
  t=$(tag_of "$m")
  if [ "$(left_min)" -lt 15 ]; then RESULTS+=("SKIPPED $t: time budget used up"); continue; fi
  if ! serve "$m"; then RESULTS+=("FAILED  $t: the model server did not start"); stop_llm; CUR=""; continue; fi
  echo "$(date '+%m-%d %H:%M')  heldout5c  server: ${LLM_SETTINGS:-?}" >> "$RUNS_DIR/$t/$HO_SUB/server.txt"
  if [ -n "$HO_FIRST" ]; then stage "2 $t: $HO_FIRST on the held-out questions" heldout_run "$m" "$HO_FIRST"; fi
  if [ -n "$HO_REST" ]; then
    if [ "$(left_min)" -ge 10 ]; then stage "2 $t: $HO_REST on the held-out questions" heldout_run "$m" "$HO_REST"
    else RESULTS+=("SKIPPED $t: $HO_REST (time budget used up)"); fi
  fi
  [ "$m" != "$MAIN_MODEL" ] && { stop_llm; CUR=""; }
done

# 3  one judge for everything new
DIRS=()
for t in "${TAGS[@]}"; do
  for d in "$HO_SUB" "$GATE_SUB"; do [ -s "$RUNS_DIR/$t/$d/episodes.jsonl" ] && DIRS+=("$RUNS_DIR/$t/$d"); done
done
if [ "${#DIRS[@]}" -gt 0 ] && [ -z "${NO_RESCORE:-}" ]; then
  if serve "$MAIN_MODEL"; then
    stage "3 semantic scores (judge: $MAIN_MODEL)" "$PY" scripts/rescore.py "${DIRS[@]}" --model "$MAIN_MODEL" \
        --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" ${think[@]+"${think[@]}"}
  else
    RESULTS+=("FAILED  3 the judge's server did not start")
  fi
fi
stop_llm

# 4  report
report
finish
