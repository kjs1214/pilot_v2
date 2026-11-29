#!/usr/bin/env bash
# Unattended batch for one GPU. Usage:  bash scripts/night.sh        (settings below, override with env vars)
#
# Every stage is independent: if one fails it is logged and the next one runs. Finished episodes are
# skipped, so the same command continues an interrupted batch (and reuses an existing pilot).
#
#   1  main model, recoverable gaps:  the ladder (1,2,2p,3,3h,G) + robustness/control conditions
#        2a paraphrase of the rule   2b "+ the KB is reliable"   2r "+ go back to the KB"   0s no gap
#   2  main model, unrecoverable gaps (R-: the passages stating the fact are removed): 2, 2r, 3, 3h
#   3  noise floor for the main model (condition 2 twice)
#   4  other models on the same question pool (the main model's source-stated questions):
#        dev check (20 questions) then 1,2,2p,3,3h,2r,0s
#   5  one page per model: compliance, accuracy, and what happened after the bridge was found
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
NIGHT_LOG="$LOG_DIR/night_$(date +%m%d_%H%M).log"
exec > >(tee -a "$NIGHT_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
MAIN_TAG=$(basename "$MAIN_MODEL" | tr '[:upper:]' '[:lower:]')
OTHER_MODELS=${OTHER_MODELS:-"Qwen/Qwen3-14B microsoft/phi-4 Qwen/Qwen2.5-32B-Instruct"}
MAIN_CONDS=${MAIN_CONDS:-1,2,2p,3,3h,G,2a,2b,2r,0s}
RMINUS_CONDS=${RMINUS_CONDS:-2,2r,3,3h}
OTHER_CONDS=${OTHER_CONDS:-1,2,2p,3,3h,2r,0s}
RESULTS=()

stage () {   # name, command...
  local name=$1; shift
  local t0=$SECONDS
  echo; echo "################ [night] START  $name   ($(date '+%m-%d %H:%M'))"
  if "$@"; then
    RESULTS+=("OK      $(( (SECONDS - t0) / 60 )) min  $name")
  else
    RESULTS+=("FAILED  $(( (SECONDS - t0) / 60 )) min  $name   (exit $?)")
  fi
  echo "################ [night] END    $name   -> ${RESULTS[-1]}"
}

run () {     # model, phase, extra env assignments...
  local model=$1 phase=$2; shift 2
  # everything goes to night_full.log; the job log gets the progress lines only
  env MODEL="$model" SERVED_NAME="$model" TAG="$(basename "$model" | tr '[:upper:]' '[:lower:]')" NO_LOG_FILE=1 "$@" \
      bash scripts/run_all.sh "$phase" 2>&1 | tee -a "$LOG_DIR/night_full.log" \
    | grep --line-buffered -E "^\[(llm|select|episodes|run_all|dev|setup|error)\]|finished |FAILED|Traceback|Error|PASSED|unknown conditions"
  return "${PIPESTATUS[0]}"
}

stage "1 $MAIN_TAG: ladder + robustness (R+)" run "$MAIN_MODEL" pilot CONDITIONS="$MAIN_CONDS"
stage "2 $MAIN_TAG: unrecoverable gaps (R-)"  run "$MAIN_MODEL" pilot CONDITIONS="$RMINUS_CONDS" RMODES="R-"
stage "3 $MAIN_TAG: noise floor"              run "$MAIN_MODEL" repeat
POOL="$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl"
for m in $OTHER_MODELS; do
  t=$(basename "$m" | tr '[:upper:]' '[:lower:]')
  stage "4 $t: dev check"  run "$m" dev   CONDITIONS="2,3"
  stage "4 $t: pilot"      run "$m" pilot CONDITIONS="$OTHER_CONDS" POOL_FROM="$POOL"
done

# the venv may have been created by stage 1 (fresh volume): pick it up for the report
# shellcheck disable=SC1091
source scripts/env.sh
echo; echo "################ [night] REPORT"
for m in $MAIN_MODEL $OTHER_MODELS; do
  t=$(basename "$m" | tr '[:upper:]' '[:lower:]')
  d="$RUNS_DIR/$t/pilot"
  [ -s "$d/episodes.jsonl" ] || { echo "== $t: no results"; continue; }
  echo; echo "==================== $t ===================="
  "$PY" scripts/analyze.py "$d" $( [ -d "$RUNS_DIR/$t/repeat" ] && echo "--repeat-dir $RUNS_DIR/$t/repeat" ) > "$LOG_DIR/night_summary_$t.md" 2>&1 || true
  sed -n '/^## 2\. /,/^## 5\. /p' "$d/summary.md" | sed '$d'
  sed -n '/^## 9\. /,$p' "$d/summary.md"
  "$PY" scripts/failure_modes.py "$d" || true
  if grep -q '"rmode": "R-"' "$d/episodes.jsonl" 2>/dev/null; then echo "-- R- (unrecoverable)"; "$PY" scripts/failure_modes.py "$d" --rmode R- || true; fi
done
echo; echo "################ [night] STAGES"
printf '%s\n' "${RESULTS[@]}"
echo "[night] done. full log: $NIGHT_LOG  (per-stage output: $LOG_DIR/night_full.log)"
