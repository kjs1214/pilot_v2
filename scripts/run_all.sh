#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh <phase>          (settings: scripts/env.sh, override with env vars)
#
#   oracle  CPU only, ~1 min. Scripted gold policy instead of a model + assertions on the plumbing
#           (deletions do not leak, blocked passages never surface, scoring works).
#   dev     Stage 0, dry run.   N_DEV (20) questions from a separate seed. Read the transcripts,
#           fix prompts if the model does not follow them, then FREEZE the prompts.
#   mini    Stage 1, signal check.  N_MINI (50) questions x gaps A/B/C x the three base conditions 1,2,3.
#   pilot   Stage 2, main pilot.    N (300) questions x gaps A/B/C x conditions 1,2,2p,3,3h,G  (R+ only).
#           mini and pilot share one directory: pilot continues where mini stopped.
#   repeat  Noise floor. Condition 2 once more on the first N_REP (100) pilot questions.
#   report  Re-run the analysis (adds the noise floor table if repeat exists).
#
# Dev questions are never reused: mini/pilot exclude runs/<TAG>/dev/selection.jsonl automatically.
# Finished episodes are skipped, so an interrupted phase continues with the same command.
# MOCK_LLM=1          run any phase against the scripted policy (no GPU) to test the whole flow.
# WORKSPACE_SLUG=...  pause that VESSL workspace when the script exits (not needed for Jobs).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
PHASE=${1:-}
N=${N:-300}; N_DEV=${N_DEV:-20}; N_MINI=${N_MINI:-50}; N_REP=${N_REP:-100}
SEED=${SEED:-0}; DEV_SEED=${DEV_SEED:-999}
CONDITIONS=${CONDITIONS:-1,2,2p,3,3h,G}
VARIANTS=${VARIANTS:-A,B,C}; RMODES=${RMODES:-R+}
RUN=$RUNS_DIR/$TAG
mkdir -p "$LOG_DIR"
if [ -n "$PHASE" ] && [ "$PHASE" != report ] && [ -z "${NO_LOG_FILE:-}" ]; then
  LOG="$LOG_DIR/${PHASE}_$(date +%m%d_%H%M).log"
  exec > >(tee -a "$LOG") 2>&1          # everything below also goes to logs/<phase>_<time>.log
  echo "[run_all] phase=$PHASE tag=$TAG model=$SERVED_NAME log=$LOG"
fi

ensure_ready () {   # first run on a fresh volume: build the venv, install packages, prepare the data
  local need=0
  "$PY" -c "import bm25s, ijson, openai" 2>/dev/null || need=1
  [ -s "$DATA_DIR/instances.jsonl" ] || need=1
  if [ -z "${MOCK_LLM:-}" ] && ! command -v vllm >/dev/null 2>&1; then need=1; fi
  if [ "$need" = 1 ]; then
    echo "[run_all] environment not ready -> scripts/setup_workspace.sh"
    NO_LOG_FILE=1 bash scripts/setup_workspace.sh
    source scripts/env.sh
  fi
}

finish () {
  stop_llm
  sleep 1          # let the log writer flush the last lines
  if [ -n "${WORKSPACE_SLUG:-}" ]; then
    echo "[run_all] pausing workspace $WORKSPACE_SLUG"; vesslctl workspace pause "$WORKSPACE_SLUG" || true
  fi
}
trap finish EXIT
ts () { date '+%F %T'; }

episodes () {   # out_dir n seed conditions [extra run_pilot.py args...]
  local out=$1 n=$2 seed=$3 conds=$4; shift 4
  local think=(); if [ "$NO_THINKING" = "1" ]; then think=(--no-thinking); fi
  mkdir -p "$out"
  echo "$(ts)  phase=$PHASE  server: ${LLM_SETTINGS:-?}  no_thinking=$NO_THINKING" >> "$out/server.txt"
  echo "[$(ts)] $out  n=$n seed=$seed conditions=$conds"
  local t0=$SECONDS
  "$PY" scripts/run_pilot.py --data-dir "$DATA_DIR" --out "$out" --model "$SERVED_NAME" \
    --base-url "http://localhost:$PORT/v1" --n "$n" --seed "$seed" --conditions "$conds" \
    --variants "$VARIANTS" --rmodes "$RMODES" --workers "$WORKERS" --save-messages \
    ${think[@]+"${think[@]}"} "$@"
  echo "[$(ts)] finished $out in $(( SECONDS - t0 ))s"
}

exclude_dev () {   # dev questions never enter mini/pilot: by seed (works on a fresh volume) and by file
  local f files=() out="--exclude-seeds $DEV_SEED"
  for f in "$RUN"/dev*/selection.jsonl; do [ -s "$f" ] && files+=("$f"); done
  if [ ${#files[@]} -gt 0 ]; then out="$out --exclude-from ${files[*]}"; fi
  # POOL_FROM: selection.jsonl of a reference run -> same question pool and R+ verdicts for this model
  if [ -n "${POOL_FROM:-}" ] && [ -s "${POOL_FROM}" ]; then out="$out --pool-from $POOL_FROM"; fi
  echo "$out"
}

report () {   # the summary is printed too, so it is readable from the job log
  if [ -s "$RUN/repeat/episodes.jsonl" ]; then
    "$PY" scripts/analyze.py "$RUN/pilot" --repeat-dir "$RUN/repeat"
  else
    "$PY" scripts/analyze.py "$RUN/pilot"
  fi
  echo "[report] saved: $RUN/pilot/summary.md"
}

case "$PHASE" in dev|mini|pilot|repeat) ensure_ready;; esac

case "$PHASE" in
  oracle)
    rm -rf "$RUNS_DIR/_oracle"
    "$PY" scripts/run_pilot.py --data-dir "$DATA_DIR" --out "$RUNS_DIR/_oracle" --oracle \
      --n "${N_ORACLE:-30}" --rmodes R+,R- --workers 4 --batch 32 --save-messages > "$LOG_DIR/oracle_run.log" 2>&1 \
      || { tail -n 30 "$LOG_DIR/oracle_run.log"; exit 1; }
    "$PY" scripts/analyze.py "$RUNS_DIR/_oracle" > /dev/null
    "$PY" scripts/selfcheck.py "$RUNS_DIR/_oracle" --data-dir "$DATA_DIR"
    ;;
  dev)
    if [ -d "$RUN/dev" ]; then          # a dry run always starts fresh; the previous one is kept aside
      old="$RUN/dev_prev_$(date +%m%d_%H%M)"; mv "$RUN/dev" "$old"; echo "[dev] previous dry run moved to $old"
    fi
    start_llm
    episodes "$RUN/dev" "$N_DEV" "$DEV_SEED" "$CONDITIONS"
    "$PY" scripts/analyze.py "$RUN/dev"
    echo "[dev] saved: $RUN/dev/summary.md   <- read section 2 (compliance) first"
    # transcripts straight into the log: failures in 2 and 3, and runs that hit the tool budget
    "$PY" scripts/show.py "$RUN/dev" --condition 2 --wrong --limit 1 --chars 600 || true
    "$PY" scripts/show.py "$RUN/dev" --condition 3 --wrong --limit 2 --chars 600 || true
    "$PY" scripts/show.py "$RUN/dev" --finish budget --limit 1 --chars 400 || true
    echo "[dev] more transcripts:  $PY scripts/show.py $RUN/dev --condition 3 --wrong --limit 5"
    ;;
  mini)
    start_llm
    # shellcheck disable=SC2046
    episodes "$RUN/pilot" "$N_MINI" "$SEED" "1,2,3" $(exclude_dev)
    report
    ;;
  pilot)
    start_llm
    # shellcheck disable=SC2046
    episodes "$RUN/pilot" "$N" "$SEED" "$CONDITIONS" $(exclude_dev)
    report
    ;;
  repeat)
    [ -s "$RUN/pilot/selection.jsonl" ] || { echo "run the pilot phase first"; exit 1; }
    start_llm
    mkdir -p "$RUN/repeat"
    cp "$RUN/pilot/selection.jsonl" "$RUN/repeat/selection.jsonl"      # same questions, same K labels
    episodes "$RUN/repeat" "$N_REP" "$SEED" "${REPEAT_CONDITIONS:-2}"
    report
    ;;
  report)
    report
    ;;
  *)
    sed -n '2,17p' "$0"; exit 1
    ;;
esac
echo "[run_all] $PHASE done"
