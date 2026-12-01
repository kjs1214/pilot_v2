#!/usr/bin/env bash
# Unattended batch for the two-phase design (augment the KB, then answer from the KB only).
# Usage:  bash scripts/night_kb.sh          (override the settings below with env vars)
#
# Stages are independent: a failed stage is logged and the next one runs. Finished episodes are
# skipped, so the same command continues an interrupted batch. New conditions are added to the
# existing pilot directories, so they use the same questions as the earlier runs.
#
#   1  main model: dev check (20 dev questions, kV kP kH kG) - compliance only
#   2  main model, recoverable gaps (R+):    kN kO kV kP kH kG
#   3  main model, unrecoverable gaps (R-):  kN kV kP kH kG   (the right outcome is "unknown")
#   4  main model: noise floor (kV twice on the first N_REP questions)
#   5  other models on the same question pool: dev check, then kN kO kV kP kH kG (R+)
#   6  one page per model (scripts/analyze_kb.py)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
NIGHT_LOG="$LOG_DIR/night_kb_$(date +%m%d_%H%M).log"
exec > >(tee -a "$NIGHT_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
MAIN_TAG=$(basename "$MAIN_MODEL" | tr '[:upper:]' '[:lower:]')
OTHER_MODELS=${OTHER_MODELS:-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
KB_CONDS=${KB_CONDS:-kN,kO,kV,kP,kH,kG}
RMINUS_CONDS=${RMINUS_CONDS:-kN,kV,kP,kH,kG}
DEV_CONDS=${DEV_CONDS:-kV,kP,kH,kG}
RESULTS=()

stage () {
  local name=$1; shift
  local t0=$SECONDS
  echo; echo "################ [night] START  $name   ($(date '+%m-%d %H:%M'))"
  if "$@"; then RESULTS+=("OK      $(( (SECONDS - t0) / 60 )) min  $name")
  else RESULTS+=("FAILED  $(( (SECONDS - t0) / 60 )) min  $name   (exit $?)"); fi
  echo "################ [night] END    $name   -> ${RESULTS[-1]}"
}

run () {     # model, phase, extra env assignments...
  local model=$1 phase=$2; shift 2
  env MODEL="$model" SERVED_NAME="$model" TAG="$(basename "$model" | tr '[:upper:]' '[:lower:]')" NO_LOG_FILE=1 "$@" \
      bash scripts/run_all.sh "$phase" 2>&1 | tee -a "$LOG_DIR/night_kb_full.log" \
    | grep --line-buffered -E "^\[(llm|select|episodes|run_all|dev|setup|error)\]|finished |FAILED|Traceback|Error|PASSED|unknown conditions"
  return "${PIPESTATUS[0]}"
}

stage "1 $MAIN_TAG: dev check"             run "$MAIN_MODEL" dev    CONDITIONS="$DEV_CONDS"
stage "2 $MAIN_TAG: two-phase, R+"         run "$MAIN_MODEL" pilot  CONDITIONS="$KB_CONDS"
stage "3 $MAIN_TAG: two-phase, R-"         run "$MAIN_MODEL" pilot  CONDITIONS="$RMINUS_CONDS" RMODES="R-"
stage "4 $MAIN_TAG: noise floor (kV)"      run "$MAIN_MODEL" repeat REPEAT_CONDITIONS="kV"
POOL="$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl"
for m in $OTHER_MODELS; do
  t=$(basename "$m" | tr '[:upper:]' '[:lower:]')
  stage "5 $t: dev check" run "$m" dev   CONDITIONS="kV,kH"
  stage "5 $t: two-phase" run "$m" pilot CONDITIONS="$KB_CONDS" POOL_FROM="$POOL"
done

# shellcheck disable=SC1091
source scripts/env.sh
echo; echo "################ [night] REPORT"
for m in $MAIN_MODEL $OTHER_MODELS; do
  t=$(basename "$m" | tr '[:upper:]' '[:lower:]')
  d="$RUNS_DIR/$t/pilot"
  [ -s "$d/episodes.jsonl" ] || { echo "== $t: no results"; continue; }
  echo; echo "==================== $t ===================="
  rep=""; [ -d "$RUNS_DIR/$t/repeat" ] && rep="--repeat-dir $RUNS_DIR/$t/repeat"
  # shellcheck disable=SC2086
  "$PY" scripts/analyze_kb.py "$d" $rep || true
done
echo; echo "################ [night] STAGES"
printf '%s\n' "${RESULTS[@]}"
echo "[night] done. log: $NIGHT_LOG   per-stage output: $LOG_DIR/night_kb_full.log   per model: runs/<model>/pilot/summary_kb.md"
