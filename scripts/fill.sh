#!/usr/bin/env bash
# "Search while filling in what is missing" as a procedure (conditions 4, 4u, 4p; kbgap/prompts.py), on the KB
# whose gaps were not made by us. One job on top of the finished runs (scripts/remind.sh); finished episodes
# are skipped, so an interrupted job continues with the same command.
# Usage:  bash scripts/fill.sh          (override the settings below with env vars)
#
#   Train-only KB (no dev fact in it, nothing deleted), all four categories, the first FILL_N (100) of the
#   questions the earlier runs used in each category:
#     1    KB only                                         ("as it is")
#     3    search + write back by rule, checked            ("search while augmenting", as rules)
#     G    fill from the model's memory, no search
#     4p   the agent names the missing fact; the run searches for it and hands back the passages
#     4u   ... reads the passages, writes the fact and hands back a KB line, unchecked
#     4    ... checks the fact against its passage before writing it             <- the procedure
#   2, 2r and 2ra ran before (scripts/remind.sh) and are compared on the same questions.
#   The other questions of each category stay untouched until the procedure is frozen.
#
#   The criterion, fixed before the first run (main model, whole KB, same questions):
#     GO    4 - 2r: accuracy >= +5.0 pp and tool calls <= +1.00 per question
#     STOP  accuracy < +3.0 pp                         (anything else: DISCUSS)
#
#   1  retriever server (index loaded once)
#   2  main model: episodes
#   3  other models (OTHER_MODELS, none by default): episodes, question pool of the main model
#   4  semantic scores of the new episodes (main model as the one judge)
#   5  conversations, then the report: runs/<model>-w18/trainkb/summary_fill.md, runs/fill_summary.md
# FILL_N=300 runs every question of the earlier runs. FILL_CONDS: what is run. FILL_REPORT_CONDS, FILL_METHOD,
# FILL_BASELINE: what is compared. REPORT_ONLY=1 prints the report again without running anything.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
FILL_LOG="$LOG_DIR/fill_$(date +%m%d_%H%M).log"
exec > >(tee -a "$FILL_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS:-}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
N_CAND=${N_CAND:-1500}
FILL_N=${FILL_N:-100}
FILL_CONDS=${FILL_CONDS:-1,3,G,4p,4u,4}
FILL_METHOD=${FILL_METHOD:-4}
FILL_BASELINE=${FILL_BASELINE:-2r}
FILL_REPORT_CONDS=${FILL_REPORT_CONDS:-1,2,2r,2ra,3,G,4p,4u,4}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

MAIN_TAG=$(tag_of "$MAIN_MODEL")
TK_POOL="$RUNS_DIR/$MAIN_TAG/trainkb/selection.jsonl"
if [ ! -s "$W18_DATA/instances.jsonl" ]; then echo "[fill] no $W18_DATA: run scripts/night_rq.sh first"; exit 1; fi
if [ ! -s "$TK_DATA/instances.jsonl" ] || [ ! -s "$TK_DATA/trainkb.jsonl" ]; then
  echo "[fill] no $TK_DATA: run scripts/remind.sh first (it builds the train-only KB)"; exit 1
fi
if [ ! -s "$TK_POOL" ]; then echo "[fill] no train-only-KB run for $MAIN_TAG ($TK_POOL): run scripts/remind.sh first"; exit 1; fi
"$PY" -c "import faiss, ahocorasick, ijson" 2>/dev/null || "$PY" -m pip install -q faiss-cpu pyahocorasick ijson \
    || uv pip install --python "$PY" faiss-cpu pyahocorasick ijson || echo "[fill] could not install faiss-cpu / pyahocorasick / ijson"
CONDS="NP:$FILL_CONDS;NA:$FILL_CONDS;NB:$FILL_CONDS;NN:$FILL_CONDS"
echo "[fill] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   conditions: $FILL_CONDS   questions per category: $FILL_N"
echo "[fill] main: $MAIN_TAG   others: ${OTHER_MODELS:-none}   compared: $FILL_METHOD against $FILL_BASELINE"

TAGS=("$MAIN_TAG")
if [ -z "${REPORT_ONLY:-}" ]; then
  stage "1 retriever server" start_retriever
  if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then echo "[fill] the retriever did not start"; printf '%s\n' "${RESULTS[@]}"; exit 1; fi
  stage "2 $MAIN_TAG: train-only KB, $FILL_CONDS" run "$MAIN_MODEL" trainkb DATA_DIR="$TK_DATA" REF_DATA="$W18_DATA" \
      N="$FILL_N" TRAINKB_CATS=NP,NA,NB,NN TRAINKB_CONDS="$CONDS"
  for m in $OTHER_MODELS; do
    t=$(tag_of "$m")
    [ -s "$RUNS_DIR/$t/trainkb/selection.jsonl" ] || { echo "[fill] skip $t: no train-only-KB run"; continue; }
    TAGS+=("$t")
    # every model uses the main model's verdicts on which passages state the chain facts (one judge)
    stage "3 $t: train-only KB, $FILL_CONDS" run "$m" trainkb DATA_DIR="$TK_DATA" REF_DATA="$W18_DATA" \
        N="$FILL_N" TRAINKB_CATS=NP,NA,NB,NN TRAINKB_CONDS="$CONDS" TRAINKB_POOL_FROM="$TK_POOL"
  done
  DIRS=""
  for t in "${TAGS[@]}"; do [ -s "$RUNS_DIR/$t/trainkb/episodes.jsonl" ] && DIRS="$DIRS $RUNS_DIR/$t/trainkb"; done
  if [ -z "${NO_RESCORE:-}" ] && [ -n "$DIRS" ]; then
    stage "4 semantic scores (judge: $MAIN_MODEL)" run "$MAIN_MODEL" rescore RESCORE_DIRS="${DIRS# }"
  fi
else
  for m in $OTHER_MODELS; do
    t=$(tag_of "$m"); [ -s "$RUNS_DIR/$t/trainkb/episodes.jsonl" ] && TAGS+=("$t")
  done
fi
RUN_DIRS=""
for t in "${TAGS[@]}"; do RUN_DIRS="$RUN_DIRS $RUNS_DIR/$t"; done

show () {   # condition category [wrong]
  "$PY" scripts/show.py "$RUNS_DIR/$MAIN_TAG/trainkb" --condition "$1" --variant "$2" --limit 1 \
      --chars "${SHOW_CHARS:-400}" ${3:+--wrong} || true
}
if [ -z "${NO_SHOW:-}" ]; then
  echo; echo "################ [fill] CONVERSATIONS ($MAIN_TAG): $FILL_METHOD NA, $FILL_METHOD NN wrong, $FILL_METHOD NB wrong, 4p NA"
  show "$FILL_METHOD" NA
  show "$FILL_METHOD" NN wrong
  show "$FILL_METHOD" NB wrong
  show 4p NA
fi

echo; echo "################ [fill] REPORT"
# shellcheck disable=SC2086
"$PY" scripts/fill_report.py $RUN_DIRS --conds "$FILL_REPORT_CONDS" --method "$FILL_METHOD" --baseline "$FILL_BASELINE" \
    --trainkb-data-dir "$TK_DATA" --out "$RUNS_DIR/fill_summary.md" || echo "[fill] fill_report.py failed"
echo; echo "################ [fill] STAGES"
printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
echo "[fill] done. log: $FILL_LOG   per model: runs/<model>-w18/trainkb/summary_fill.md   across models: $RUNS_DIR/fill_summary.md"
