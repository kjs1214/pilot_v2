#!/usr/bin/env bash
# Inside the model at the moment it chooses its next move: read the hidden state, then push it. One job on
# top of the finished runs (first-hop gap A; the conditions of cause.sh and detour.sh must be there). No new
# prompt: the question is whether what the sentences did can be seen, and done, without a sentence.
# The models run here with transformers, not through vLLM (vLLM cannot change hidden states); vLLM is
# started once at the end, for the judge. Finished stages are skipped, so an interrupted job continues with
# the same command.
# Usage:  bash scripts/inside.sh
#
#   A  per model (scripts/inside.py, stages 1-4), on the saved conversations:
#        1 the hidden state at the last prompt token of three kinds of moments (a passage has just shown
#          the bridge; the first own move after the prefilled starts 0p 0e 0h 0o 0f 2f 2o; right after the
#          KB lookup showed the gap)
#        2 a direction per layer: "next move is the KB lookup of the bridge" against the other moves
#          (condition 2, half S of the questions) -> can the next move be read before it is written, and
#          where does the state lie after an empty search (0e against 0p) and under each sentence
#        3 the direction is added while the model writes its move: layer and strength chosen in half S
#        4 the chosen push in half T, against no push, the opposite push, random directions and the
#          direction from shuffled labels; and at moments where going to the KB is not the right move
#   B  whole conversations with the push (stage 5; needs the retriever), only for models whose push moved
#      the next move by 20 points or more in half S:
#        2h no push (the same conversations as condition 2, run here)     2vt push at the moment, like 2rt
#        2va push after every search or read result, like 2ra
#   D  the same push on the KB whose gaps nobody made (stage 6; the train-only KB of scripts/remind.sh, all
#      four categories NP NA NB NN; the questions of half T that the saved run answered under condition 2):
#        2h no push     2va push after every search or read result (nothing about the question is used)
#      Next to the saved 2, 2r and 2ra of the same questions this shows whether the push pays in NB what the
#      sentence paid there, and what it does over the KB as a whole. Same models as B. INSIDE_NO_TK=1 leaves
#      it out.
#   C  semantic scores of the new conversations (main model as the judge, through vLLM), reports
# Order: A for INSIDE_MODELS, then B for each, then D for each; then the same for INSIDE_LATER if the time
# allows.
# INSIDE_BUDGET_H (10.5): a stage that would not finish within this many hours of the start is not started
# (the job limit is 12 hours; the rest is for C). D is the exception: it starts with 10 minutes or more left
# and does as many conversations as the time allows, in a mixed order over the categories. Run the same
# command again to do what was left.
# Reports: runs/<model>-w18/inside/summary_inside.md (section 7 is D), runs/inside_summary.md (printed last).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
INS_LOG="$LOG_DIR/inside_$(date +%m%d_%H%M).log"
exec > >(tee -a "$INS_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
INSIDE_MODELS=${INSIDE_MODELS-"Qwen/Qwen3-14B microsoft/phi-4 Qwen/Qwen3-32B"}
INSIDE_LATER=${INSIDE_LATER-"Qwen/Qwen2.5-32B-Instruct"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
N_CAND=${N_CAND:-1500}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh
DEADLINE=$("$PY" -c "import sys, time; print(int(time.time() + float(sys.argv[1]) * 3600))" "${INSIDE_BUDGET_H:-10.5}")

if [ ! -s "$W18_DATA/instances.jsonl" ]; then echo "[inside] no $W18_DATA: run scripts/night_rq.sh first"; exit 1; fi
if [ -z "${MOCK_LLM:-}" ]; then
  if ! "$PY" -c "import torch, transformers" 2>/dev/null; then
    echo "[inside] torch / transformers are not in this environment (they come with vLLM: scripts/setup_workspace.sh)"; exit 1
  fi
  # accelerate lets the weights go straight to the GPU; --no-deps: nothing else in the vLLM environment is touched
  "$PY" -c "import accelerate" 2>/dev/null || "$PY" -m pip install -q --no-deps accelerate 2>/dev/null \
      || uv pip install --python "$PY" --no-deps accelerate 2>/dev/null \
      || echo "[inside] accelerate could not be installed: the weights will pass through host memory"
  "$PY" -c "import torch, transformers; print('[inside] torch', torch.__version__, ' transformers', transformers.__version__, ' cuda', torch.cuda.is_available())"
fi
have_tk () { [ -z "${INSIDE_NO_TK:-}" ] && [ -s "$TK_DATA/instances.jsonl" ] && [ -s "$TK_DATA/trainkb.jsonl" ]; }
echo "[inside] models: ${INSIDE_MODELS:-none}   later, if the time allows: ${INSIDE_LATER:-none}   budget: ${INSIDE_BUDGET_H:-10.5} h"
if have_tk; then echo "[inside] whole-KB conversations (D): on, train-only KB data $TK_DATA"
else echo "[inside] whole-KB conversations (D): off (INSIDE_NO_TK is set, or there is no $TK_DATA: scripts/remind.sh makes it)"; fi

ins_stage () {   # name, command...: like stage, with "stopped early" (exit 4) and "could not be run" (5) told apart from a failure
  local name=$1; shift
  local t0=$SECONDS rc=0
  echo; echo "################ [inside] START  $name   ($(date '+%m-%d %H:%M'))"
  "$@" || rc=$?
  case $rc in
    0) RESULTS+=("OK       $(( (SECONDS - t0) / 60 )) min  $name");;
    4) RESULTS+=("PARTIAL  $(( (SECONDS - t0) / 60 )) min  $name   (stopped early: run the same command again)");;
    5) RESULTS+=("SKIPPED  $(( (SECONDS - t0) / 60 )) min  $name   (could not be run: see its [inside] lines above)");;
    *) RESULTS+=("FAILED   $(( (SECONDS - t0) / 60 )) min  $name   (exit $rc)");;
  esac
  echo "################ [inside] END    $name   -> ${RESULTS[-1]}"
}

inside_one () {   # model tag stages
  # shellcheck disable=SC2086
  "$PY" scripts/inside.py "$RUNS_DIR/$2" --model "$1" --data-dir "$W18_DATA" --trainkb-data-dir "$TK_DATA" \
      --topk "$TOPK" --stages "$3" --deadline "$DEADLINE" ${INSIDE_ARGS:-} 2>&1 | tee -a "$LOG_DIR/inside_full.log" \
    | grep --line-buffered -E "^\[(inside|error|retriever)\]|Traceback|Error|^  File |out of memory|Killed"
  return "${PIPESTATUS[0]}"
}

gate_open () {   # tag: the sweep moved the next move far enough for whole conversations
  "$PY" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('gate') else 1)" \
      "$RUNS_DIR/$1/inside/selected.json" 2>/dev/null
}

TAGS=(); RUN_DIRS=""; RETRIEVER_OK=""
need_retriever () {   # started once, when the first model gets to whole conversations
  [ -n "$RETRIEVER_OK" ] && return 0
  stage "retriever server" start_retriever
  if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then echo "[inside] the retriever did not start: no whole conversations"; return 1; fi
  RETRIEVER_OK=1
}

group () {   # models...: A for each, then B and D for those whose push worked
  local m t mine=() dirs=""
  for m in "$@"; do
    t=$(tag_of "$m")
    [ -s "$RUNS_DIR/$t/pilot/episodes.jsonl" ] || { echo "[inside] skip $t: no finished run"; continue; }
    TAGS+=("$t"); mine+=("$m"); RUN_DIRS="$RUN_DIRS $RUNS_DIR/$t"; dirs="$dirs $RUNS_DIR/$t"
    ins_stage "A $t: states, direction, sweep, test" inside_one "$m" "$t" 1,2,3,4
  done
  [ ${#mine[@]} -gt 0 ] || return 0
  echo; echo "################ [inside] REPORT SO FAR (whole conversations still to come)"
  # shellcheck disable=SC2086
  "$PY" scripts/inside_report.py $dirs --trainkb-data-dir "$TK_DATA" || echo "[inside] inside_report.py failed"
  for m in "${mine[@]}"; do
    t=$(tag_of "$m")
    if ! gate_open "$t"; then echo "[inside] $t: no whole conversations (the push moved the next move by less than 20 points, or stage 3 did not finish)"; continue; fi
    need_retriever || return 0
    ins_stage "B $t: whole conversations with the push" inside_one "$m" "$t" 5
  done
  have_tk || return 0
  for m in "${mine[@]}"; do
    t=$(tag_of "$m")
    gate_open "$t" || continue
    [ -s "$RUNS_DIR/$t/trainkb/episodes.jsonl" ] || { echo "[inside] $t: no train-only-KB run (scripts/remind.sh): no whole-KB conversations"; continue; }
    need_retriever || return 0
    ins_stage "D $t: the push on the train-only KB (NP NA NB NN)" inside_one "$m" "$t" 6
  done
}

# shellcheck disable=SC2086
group $INSIDE_MODELS
# shellcheck disable=SC2086
[ -n "${INSIDE_LATER:-}" ] && group $INSIDE_LATER

DIRS=""
for t in ${TAGS[@]+"${TAGS[@]}"}; do
  [ -s "$RUNS_DIR/$t/inside/episodes.jsonl" ] && DIRS="$DIRS $RUNS_DIR/$t/inside"
  [ -s "$RUNS_DIR/$t/inside_tk/episodes.jsonl" ] && DIRS="$DIRS $RUNS_DIR/$t/inside_tk"
done
if [ -z "${NO_RESCORE:-}" ] && [ -n "$DIRS" ]; then
  stage "C semantic scores (judge: $MAIN_MODEL)" run "$MAIN_MODEL" rescore RESCORE_DIRS="${DIRS# }"
fi

echo; echo "################ [inside] EXAMPLE REPLIES, THEN THE PAGE ACROSS MODELS"
# shellcheck disable=SC2086
"$PY" scripts/inside_report.py $RUN_DIRS --out "$RUNS_DIR/inside_summary.md" --brief --examples "${INSIDE_EXAMPLES:-2}" \
    --trainkb-data-dir "$TK_DATA" || echo "[inside] inside_report.py failed"
echo; echo "################ [inside] STAGES"
printf '%s\n' ${RESULTS[@]+"${RESULTS[@]}"}
echo "[inside] done. log: $INS_LOG   per model: runs/<model>-w18/inside/summary_inside.md   across models: $RUNS_DIR/inside_summary.md"
