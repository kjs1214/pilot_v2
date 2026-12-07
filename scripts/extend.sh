#!/usr/bin/env bash
# Two additions to the finished Search-R1-environment runs, in one job. Same questions as before where
# a run exists; finished episodes are skipped, so an interrupted job continues with the same command.
# Usage:  bash scripts/extend.sh          (override the settings below with env vars)
#
#   A  Cause experiment, completed: the conditions of scripts/cause.sh for every model that has not run
#      them, plus the control 0p (the KB lookup is prefilled, no search) for all models.
#      Results in runs/<model>-w18/pilot, report: summary_cause.md (section 4 is the control).
#   B  Train-only KB: the KB is built from the 2Wiki train split alone - no dev fact, nothing deleted.
#      Dev chain questions are grouped by what that KB contains (NP both facts, NA first-hop fact
#      missing, NN both missing) and run under conditions 2 and 2r.
#      Data: data_wiki18_trainkb (made here once), results in runs/<model>-w18/trainkb,
#      report: summary_trainkb.md and runs/trainkb_summary.md.
#
#   0  train-only KB data (CPU; skipped if it is there)
#   1  retriever server (index loaded once)
#   2  main model:   A, then B (B also judges which passages state the chain facts: the pool)
#   3  other models: A, then B on the main model's pool
#   4  semantic scores of the new episodes (main model as the one judge)
#   5  Search-R1 EM of every model's main run
#   6  reports
# SKIP_CAUSE=1 / SKIP_TRAINKB=1 leave one of the two out.
# TRAINKB_CONDS="NP:2;NA:2,2r,2s;NN:2,2r,2s" changes the conditions of B (see scripts/control.sh).
# CAUSE_VARIANTS=A runs the conditions of A on gap A only (see scripts/detour.sh).
# TRAINKB_CATS=NP,NA,NB,NN adds the category NB to B (see scripts/remind.sh).
# SHOW_CONDS=0e,2kt prints one conversation of the main model for each of these conditions before the reports
# (SHOW_TK_CONDS: the same for the train-only-KB run). A conversation with a note in it is taken if there is one.
# CAUSE_BRIEF=1 prints only section 7b of each model's cause report (the files are written in full).
# ALT_JUDGE=<model> scores the same episodes a second time with another judge (semantic_alt.jsonl) and
# prints how often the two judges agree (runs/judge_agreement.md).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
EXT_LOG="$LOG_DIR/extend_$(date +%m%d_%H%M).log"
exec > >(tee -a "$EXT_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS:-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
N_CAND=${N_CAND:-1500}
CAUSE_CONDS=${CAUSE_CONDS:-0f,0h,2f,2k,2a,0p}
CAUSE_VARIANTS=${CAUSE_VARIANTS:-A,C}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

if [ ! -s "$W18_DATA/instances.jsonl" ]; then echo "[extend] no $W18_DATA: run scripts/night_rq.sh first"; exit 1; fi
MAIN_TAG=$(tag_of "$MAIN_MODEL")
POOL="$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl"
TK_POOL="$RUNS_DIR/$MAIN_TAG/trainkb/selection.jsonl"
if [ ! -s "$POOL" ]; then echo "[extend] no finished run for $MAIN_TAG: run scripts/night_rq.sh first"; exit 1; fi
"$PY" -c "import faiss, ahocorasick, ijson" 2>/dev/null || "$PY" -m pip install -q faiss-cpu pyahocorasick ijson \
    || uv pip install --python "$PY" faiss-cpu pyahocorasick ijson || echo "[extend] could not install faiss-cpu / pyahocorasick / ijson"
echo "[extend] cause conditions: ${SKIP_CAUSE:+skipped }$CAUSE_CONDS   train-only KB: ${SKIP_TRAINKB:+skipped }$TK_DATA"
echo "[extend] main: $MAIN_TAG   others: ${OTHER_MODELS:-none}"

prepare_trainkb () {
  if [ -s "$TK_DATA/instances.jsonl" ] && [ -s "$TK_DATA/trainkb.jsonl" ]; then echo "[prep] $TK_DATA is ready"; return 0; fi
  "$PY" scripts/prepare_trainkb.py --like "$W18_DATA" --out "$TK_DATA" \
      --train-json "$BASE_DATA/raw/train.json" --raw-dir "$BASE_DATA/raw"
}
have_tk () { [ -z "${SKIP_TRAINKB:-}" ] && [ -s "$TK_DATA/instances.jsonl" ] && [ -s "$TK_DATA/trainkb.jsonl" ]; }

if [ -z "${SKIP_TRAINKB:-}" ]; then stage "0 train-only KB data" prepare_trainkb; fi
stage "1 retriever server" start_retriever
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then echo "[extend] the retriever did not start"; printf '%s\n' "${RESULTS[@]}"; exit 1; fi

TAGS=("$MAIN_TAG")
if [ -z "${SKIP_CAUSE:-}" ]; then
  stage "2 $MAIN_TAG: $CAUSE_CONDS (R+, gaps $CAUSE_VARIANTS)" run "$MAIN_MODEL" pilot CONDITIONS="$CAUSE_CONDS" VARIANTS="$CAUSE_VARIANTS"
fi
if have_tk; then
  stage "2 $MAIN_TAG: train-only KB" run "$MAIN_MODEL" trainkb DATA_DIR="$TK_DATA" REF_DATA="$W18_DATA"
fi
for m in $OTHER_MODELS; do
  t=$(tag_of "$m")
  [ -s "$RUNS_DIR/$t/pilot/selection.jsonl" ] || { echo "[extend] skip $t: no finished run"; continue; }
  TAGS+=("$t")
  if [ -z "${SKIP_CAUSE:-}" ]; then
    stage "3 $t: $CAUSE_CONDS (R+, gaps $CAUSE_VARIANTS)" run "$m" pilot CONDITIONS="$CAUSE_CONDS" VARIANTS="$CAUSE_VARIANTS" POOL_FROM="$POOL"
  fi
  if have_tk; then
    # every model uses the main model's verdicts on which passages state the chain facts (one judge)
    if [ -s "$TK_POOL" ]; then
      stage "3 $t: train-only KB" run "$m" trainkb DATA_DIR="$TK_DATA" REF_DATA="$W18_DATA" TRAINKB_POOL_FROM="$TK_POOL"
    else
      echo "[extend] skip $t train-only KB: the main model's selection ($TK_POOL) is missing"
    fi
  fi
done

DIRS=""; RUN_DIRS=""
for t in "${TAGS[@]}"; do
  RUN_DIRS="$RUN_DIRS $RUNS_DIR/$t"
  [ -z "${SKIP_CAUSE:-}" ] && DIRS="$DIRS $RUNS_DIR/$t/pilot"
  [ -s "$RUNS_DIR/$t/trainkb/episodes.jsonl" ] && DIRS="$DIRS $RUNS_DIR/$t/trainkb"
done
if [ -z "${NO_RESCORE:-}" ] && [ -n "$DIRS" ]; then
  stage "4 semantic scores (judge: $MAIN_MODEL)" run "$MAIN_MODEL" rescore RESCORE_DIRS="${DIRS# }"
fi
if [ -n "${ALT_JUDGE:-}" ] && [ -n "$DIRS" ]; then
  stage "4b second judge ($ALT_JUDGE)" run "$ALT_JUDGE" rescore RESCORE_DIRS="${DIRS# }" RESCORE_OUT=semantic_alt.jsonl
fi
ALL_RUNS=""          # the cross-model Search-R1 page covers every model that has a main run
for d in "$RUNS_DIR"/*-w18; do [ -s "$d/pilot/episodes.jsonl" ] && ALL_RUNS="$ALL_RUNS $d"; done
# shellcheck disable=SC2086
stage "5 Search-R1 EM" "$PY" scripts/score_searchr1.py $ALL_RUNS --out "$RUNS_DIR/searchr1_em.md"

if [ -n "${SHOW_CONDS:-}" ] && [ -z "${SKIP_CAUSE:-}" ]; then
  echo; echo "################ [extend] ONE CONVERSATION PER CONDITION ($MAIN_TAG: $SHOW_CONDS)"
  for c in ${SHOW_CONDS//,/ }; do
    "$PY" scripts/show.py "$RUNS_DIR/$MAIN_TAG/pilot" --condition "$c" --limit 1 --chars "${SHOW_CHARS:-500}" --prefer-noted || true
  done
fi
if [ -n "${SHOW_TK_CONDS:-}" ] && have_tk; then
  echo; echo "################ [extend] ONE CONVERSATION PER CONDITION, TRAIN-ONLY KB ($MAIN_TAG: $SHOW_TK_CONDS)"
  for c in ${SHOW_TK_CONDS//,/ }; do
    "$PY" scripts/show.py "$RUNS_DIR/$MAIN_TAG/trainkb" --condition "$c" --limit 1 --chars "${SHOW_CHARS:-500}" --prefer-noted || true
  done
fi
if [ -z "${SKIP_CAUSE:-}" ]; then
  echo; echo "################ [extend] CAUSE REPORT"
  # shellcheck disable=SC2086
  "$PY" scripts/cause_report.py $RUN_DIRS --out "$RUNS_DIR/cause_summary.md" ${CAUSE_BRIEF:+--brief} || echo "[extend] cause_report.py failed"
fi
if have_tk; then
  echo; echo "################ [extend] TRAIN-ONLY KB REPORT"
  # shellcheck disable=SC2086
  "$PY" scripts/trainkb_report.py $RUN_DIRS --ref-data-dir "$W18_DATA" --trainkb-data-dir "$TK_DATA" --out "$RUNS_DIR/trainkb_summary.md" || echo "[extend] trainkb_report.py failed"
fi
if [ -n "${ALT_JUDGE:-}" ] && [ -n "$DIRS" ]; then
  echo; echo "################ [extend] JUDGE AGREEMENT"
  # shellcheck disable=SC2086
  "$PY" scripts/judge_agreement.py $DIRS --out "$RUNS_DIR/judge_agreement.md" || echo "[extend] judge_agreement.py failed"
fi
echo; echo "################ [extend] STAGES"
printf '%s\n' "${RESULTS[@]}"
echo "[extend] done. log: $EXT_LOG   per model: runs/<model>-w18/pilot/summary_cause.md, runs/<model>-w18/trainkb/summary_trainkb.md   across models: $RUNS_DIR/cause_summary.md, $RUNS_DIR/trainkb_summary.md"
