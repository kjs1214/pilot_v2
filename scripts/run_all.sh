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
#   trainkb Episodes on the KB built from the 2Wiki train split only (DATA_DIR = the data dir made by
#           scripts/prepare_trainkb.py, REF_DATA = the data dir of the main runs). See scripts/extend.sh.
#           TRAINKB_EXTRA="..." is passed on to scripts/run_trainkb.py as it is (scripts/verify4u.sh).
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
    --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" ${FREE_WRITES:+--free-writes} \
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

summaries () {   # run_dir [repeat_dir]: the ladder summary and, if present, the two-phase summary
  local d=$1 rep=()
  [ -n "${2:-}" ] && [ -s "$2/episodes.jsonl" ] && rep=(--repeat-dir "$2")
  if grep -q -m1 -E '"condition": "(0|0s|1|2|2a|2b|2r|2p|3|3h|G)"' "$d/episodes.jsonl" 2>/dev/null; then
    "$PY" scripts/analyze.py "$d" ${rep[@]+"${rep[@]}"} || echo "[report] ladder summary failed"
    echo "[report] saved: $d/summary.md"
  fi
  if grep -q -m1 '"two_phase": true' "$d/episodes.jsonl" 2>/dev/null; then
    "$PY" scripts/analyze_kb.py "$d" ${rep[@]+"${rep[@]}"} || echo "[report] two-phase summary failed"
    echo "[report] saved: $d/summary_kb.md"
  fi
}

report () {   # the summary is printed too, so it is readable from the job log
  summaries "$RUN/pilot" "$RUN/repeat"
}

case "$PHASE" in dev|mini|pilot|repeat|rescore|trainkb) ensure_ready;; esac

case "$PHASE" in
  oracle)
    rm -rf "$RUNS_DIR/_oracle"
    "$PY" scripts/run_pilot.py --data-dir "$DATA_DIR" --out "$RUNS_DIR/_oracle" --oracle \
      --n "${N_ORACLE:-30}" --rmodes R+,R- --workers 4 --batch 32 --save-messages \
      --conditions 1,2,2p,3,3h,G,kN,kO,kV,kP,kH,kG,s0,s0v,s1,s2,4,4u,4un,4p,4ug,4uv,4ugv > "$LOG_DIR/oracle_run.log" 2>&1 \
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
    summaries "$RUN/dev"
    echo "[dev] read the compliance section first"
    # transcripts straight into the log: failures, and runs that hit the tool budget
    for c in ${CONDITIONS//,/ }; do
      case "$c" in 2|3|kV|kH|s0|s2) "$PY" scripts/show.py "$RUN/dev" --condition "$c" --wrong --limit 1 --chars 500 || true;; esac
    done
    "$PY" scripts/show.py "$RUN/dev" --finish budget --limit 1 --chars 400 || true
    echo "[dev] more transcripts:  $PY scripts/show.py $RUN/dev --condition <cond> --wrong --limit 5"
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
  trainkb)   # train-only KB: N questions per category (NP / NA / NN), results in runs/<TAG>/trainkb
    [ -s "$DATA_DIR/trainkb.jsonl" ] || { echo "[run_all] no $DATA_DIR/trainkb.jsonl: run scripts/prepare_trainkb.py first"; exit 1; }
    start_llm
    think=(); if [ "$NO_THINKING" = "1" ]; then think=(--no-thinking); fi
    pool=(); if [ -n "${TRAINKB_POOL_FROM:-}" ] && [ -s "${TRAINKB_POOL_FROM}" ]; then pool=(--pool-from "$TRAINKB_POOL_FROM"); fi
    mkdir -p "$RUN/trainkb"
    echo "$(ts)  phase=$PHASE  server: ${LLM_SETTINGS:-?}  no_thinking=$NO_THINKING" >> "$RUN/trainkb/server.txt"
    echo "[$(ts)] $RUN/trainkb  n=$N per category  cats=${TRAINKB_CATS:-NP,NA,NN}"
    t0=$SECONDS
    "$PY" scripts/run_trainkb.py --data-dir "$DATA_DIR" --ref-data-dir "${REF_DATA:?set REF_DATA}" \
      --out "$RUN/trainkb" --model "$SERVED_NAME" --base-url "http://localhost:$PORT/v1" --n "$N" --seed "$SEED" \
      --workers "$WORKERS" --save-messages --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" \
      ${FREE_WRITES:+--free-writes} ${TRAINKB_CATS:+--cats "$TRAINKB_CATS"} ${TRAINKB_CONDS:+--conds "$TRAINKB_CONDS"} \
      ${think[@]+"${think[@]}"} ${pool[@]+"${pool[@]}"} ${TRAINKB_EXTRA:-}
    echo "[$(ts)] finished $RUN/trainkb in $(( SECONDS - t0 ))s"
    ;;
  rescore)   # RESCORE_DIRS="runs/a/pilot runs/b/pilot ...": semantic scores from this model as the one judge
    start_llm
    think=(); if [ "$NO_THINKING" = "1" ]; then think=(--no-thinking); fi
    # shellcheck disable=SC2086
    "$PY" scripts/rescore.py ${RESCORE_DIRS:?set RESCORE_DIRS} --model "$SERVED_NAME" \
        --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" ${think[@]+"${think[@]}"} \
        ${RESCORE_OUT:+--out-name "$RESCORE_OUT"}
    ;;
  report)
    report
    ;;
  *)
    sed -n '2,19p' "$0"; exit 1
    ;;
esac
echo "[run_all] $PHASE done"
