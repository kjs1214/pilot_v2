#!/usr/bin/env bash
# DESIGN 13.14: does 5c hold on a second dataset? 5c against 2r on MetaQA 2-hop: another KB (MetaQA's movie KB with
# each triple dropped at random, p = 0.5, as in PullNet), another corpus (the WikiMovies articles, BM25) and other
# questions. Prompt and code of 5c are those of 2Wiki (v5.15). One job; finished episodes are skipped, so an
# interrupted job continues with the same command.
# Usage:  bash scripts/metaqa.sh            (override the settings below with env vars)
#
#   0a inputs: MetaQA's KB and 2-hop questions (a Hugging Face copy, pinned to one revision) and the WikiMovies
#      articles (ParlAI's mirror), each checked against its SHA-256; kept in MQ_ROOT and not downloaded again
#   0b data: scripts/prepare_metaqa.py -> MQ_DATA (test questions) and MQ_DATA_dev (dev: the gate's questions)
#   0c search over the WikiMovies passages: BM25 (MQ_RETRIEVER=bm25, DESIGN 13.14), built in memory by each run and
#      cached in the data dir; nothing to do here. MQ_RETRIEVER=e5: an E5 index (GPU, a few minutes; before any model
#      server starts) and its server (0d, port MQ_RETRIEVER_PORT 8101: a wiki-18 server on 8100 is left alone)
#   0e per model the test questions (no model call): per category the first MQ_N (150) of the seed-7 order, the same
#      for every model (runs/<model>-w18/metaqa_test/metaqa_list.json, checked across the models)
#   1  gate (GATE_MODEL, phi-4): 5c on GATE_N (34) dev gap questions per category; if it calls kb_chain on fewer
#      than GATE_MIN (50%) of them, the job stops before the test questions
#   2  per model, one server start (the gate model first, the main model last so it stays up as the judge):
#      MQ_FIRST (2r, 5c: what the verdict needs), then MQ_REST (empty; e.g. MQ_REST=4ung adds the naming ceiling;
#      scripts/defence.sh runs MQ_REST=4ung,2d,sa, DESIGN 13.15)
#   3  semantic scores of every new record (judge: the main model)
#   4  report: runs/metaqa_summary.md (its last section is the verdict of DESIGN 13.14), then the funnel, search and
#      slot tables with MetaQA's category weights (runs/metaqa_funnel.md, metaqa_search.md, metaqa_chain.md)
#
#   Time: MQ_BUDGET_MIN (360) minutes; no stage and no episode starts after MQ_BUDGET_MIN - MQ_RESERVE_MIN (30), so
#   the judge and the report always run. Expected: 3-4 hours (4 models x 600 questions x 2 conditions, the judge).
#   DRY=1: 3 questions per category and 2 per gap category in the gate, every stage, the gate not enforced.
#   MQ_PREP_ONLY=1: stages 0a-0f only (inputs, data, test questions; no GPU), as scripts/defence.sh does up front.
#   REPORT_ONLY=1 prints the report again (no model call). MOCK_LLM=1: the scripted gold policy (and a hashing index
#   in place of E5 with MQ_RETRIEVER=e5): a pipeline check on a CPU, never results.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$LOG_DIR"
M_LOG="$LOG_DIR/metaqa_$(date +%m%d_%H%M).log"
exec > >(tee -a "$M_LOG") 2>&1
T_START=$(date +%s)

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
GATE_MODEL=${GATE_MODEL-microsoft/phi-4}
OTHER_MODELS=${OTHER_MODELS-"microsoft/phi-4 Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct"}
MQ_ROOT=${MQ_ROOT:-$WORK/metaqa}
MQ_DATA=${MQ_DATA:-$KBGAP_ROOT/data_metaqa}
MQ_DEV="${MQ_DATA%/}_dev"
MQ_N=${MQ_N:-150}
MQ_SEED=${MQ_SEED:-7}
MQ_FIRST=${MQ_FIRST-2r,5c}
MQ_REST=${MQ_REST-}
# MQ_SPLIT=dev (DESIGN 13.17): the same stages on the dev questions (MQ_DATA_dev), records in metaqa_dev, no gate,
# no 13.14 report (runs/metaqa_summary.md is left as it is); the funnel, search and slot tables go to metaqa_dev_*.md
MQ_SPLIT=${MQ_SPLIT:-test}
MQ_RUN=$MQ_DATA; MQ_OUT=metaqa
if [ "$MQ_SPLIT" = dev ]; then MQ_RUN=$MQ_DEV; MQ_OUT=metaqa_dev; MQ_SUB=${MQ_SUB:-metaqa_dev}; GATE_MODEL=""; fi
MQ_CHAIN_CONDS=${MQ_CHAIN_CONDS:-5c}
MQ_SUB=${MQ_SUB:-metaqa_test}
GATE_SUB=${GATE_SUB:-metaqa_gate}
GATE_N=${GATE_N:-34}
GATE_MIN=${GATE_MIN:-0.5}
MQ_BUDGET_MIN=${MQ_BUDGET_MIN:-360}
MQ_RESERVE_MIN=${MQ_RESERVE_MIN:-30}
LIST=metaqa_list.json
export RETRIEVER_PORT=${MQ_RETRIEVER_PORT:-8101}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
MQ_RETRIEVER=${MQ_RETRIEVER:-bm25}
MQ_ENCODER=$MQ_RETRIEVER; [ "$MQ_RETRIEVER" = e5 ] && [ -n "${MOCK_LLM:-}" ] && MQ_ENCODER=hash
MQ_INDEX=""; [ "$MQ_ENCODER" != bm25 ] && MQ_INDEX="$MQ_ROOT/${MQ_ENCODER}_Flat.index"
ENFORCE_GATE=1
if [ -n "${DRY:-}" ]; then
  MQ_N=3; GATE_N=2; ENFORCE_GATE=0
  echo "[metaqa] DRY=1: $MQ_N questions per category, $GATE_N per gap category in the gate (not enforced)"
fi
# the scripted gold policy (MOCK_LLM=1) reads the gold chains of both data dirs
[ -n "${MOCK_LLM:-}" ] && export DATA_DIR="$MQ_DATA,$MQ_DEV"
RESULTS=()
W18_DATA=$MQ_DATA        # lib_rq.sh's retriever helpers serve the data dir named W18_DATA
# shellcheck disable=SC1091
source scripts/lib_rq.sh
DEADLINE=$(( T_START + (MQ_BUDGET_MIN - MQ_RESERVE_MIN) * 60 ))
left_min () { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
conds_all () { echo "NP:$1;NA:$1;NB:$1;NN:$1"; }
think=(); if [ "${NO_THINKING:-1}" = "1" ]; then think=(--no-thinking); fi

# pinned inputs: MetaQA (Hugging Face copy camazlucas/MetaQA at one revision; the official files are on Google Drive)
# and the WikiMovies articles (ParlAI's mirror of facebook's movieqa archive; the bAbI link is gone)
HF=https://huggingface.co/datasets/camazlucas/MetaQA/resolve/f83854092893610686ab19f2038c039afa9bc643
INPUTS=(
  "kb.txt|$HF/kb/kb.txt|9b4d3b3066266075ad1577b4beed68e6e112e76e1a29ed2cb00a2896d2b792af"
  "qa_test.txt|$HF/2-hop/vanilla/qa_test.txt|b1c4f1ad77f34a27e0e5a13c08b436c6f4c9a49dccd8d43639a569ee5cd906a1"
  "qa_dev.txt|$HF/2-hop/vanilla/qa_dev.txt|a713ae6b4a7cdccfdda57ac99092f4114a1f8b0c4ba51b4466a15496a4ff6fbd"
  "wikimovies.tar.gz|https://dl.fbaipublicfiles.com/parlai/wikimovies/wikimovies.tar.gz|ed062b49922b602ebee6073f58951bf38c4772a8b53d46682f3ff80ed57de948"
)
WIKI_SHA=1cb05bda762929ce55cb353b969dbaf3fcbc5965350b218551ac713eb102b5e4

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
serve () {
  if [ "$CUR" = "$1" ] && llm_ready; then echo "[llm] $1 is up"; return 0; fi
  stop_llm; CUR=""
  export MODEL="$1" SERVED_NAME="$1" TAG="$(tag_of "$1")"
  start_llm && CUR="$1"
}

sha_ok () { [ -s "$1" ] && [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]; }
get_inputs () {
  mkdir -p "$MQ_ROOT/raw"
  local item name url sum
  for item in "${INPUTS[@]}"; do
    IFS='|' read -r name url sum <<< "$item"
    if sha_ok "$MQ_ROOT/raw/$name" "$sum"; then echo "[metaqa] $name: have it (checksum ok)"; continue; fi
    echo "[metaqa] downloading $name"
    curl -fsSL --retry 3 -o "$MQ_ROOT/raw/$name.part" "$url" || { echo "[metaqa] download failed: $url"; return 1; }
    mv "$MQ_ROOT/raw/$name.part" "$MQ_ROOT/raw/$name"
    sha_ok "$MQ_ROOT/raw/$name" "$sum" || { echo "[metaqa] $name: checksum differs from the pinned one"; return 1; }
  done
  if ! sha_ok "$MQ_ROOT/raw/wiki.txt" "$WIKI_SHA"; then
    "$PY" - "$MQ_ROOT/raw/wikimovies.tar.gz" "$MQ_ROOT/raw/wiki.txt" <<'PY' || return 1
import sys, tarfile
with tarfile.open(sys.argv[1]) as t:                  # one member, written to a fixed path
    data = t.extractfile(t.getmember("movieqa/knowledge_source/wiki.txt")).read()
with open(sys.argv[2], "wb") as f:
    f.write(data)
PY
    sha_ok "$MQ_ROOT/raw/wiki.txt" "$WIKI_SHA" || { echo "[metaqa] wiki.txt: checksum differs"; return 1; }
  fi
  echo "[metaqa] inputs ready in $MQ_ROOT/raw"
}

cfg_is () {   # data dir: 0 if its corpus.json searches the way this run asks (backend, encoder, index)
  "$PY" -c "import json, sys
c = json.load(open(sys.argv[1]))
want = sys.argv[2]
ok = c.get('backend') == 'bm25' if want == 'bm25' else (c.get('backend') == 'e5' and c.get('index') == sys.argv[3]
     and (c.get('encoder') == 'hash') == (want == 'hash'))
sys.exit(0 if ok else 1)" "$1/corpus.json" "$MQ_ENCODER" "$MQ_INDEX" 2>/dev/null
}

prepare () {
  if [ -s "$MQ_DATA/trainkb.jsonl" ] && [ -s "$MQ_DEV/trainkb.jsonl" ] && cfg_is "$MQ_DATA" && cfg_is "$MQ_DEV"; then
    echo "[metaqa] $MQ_DATA and $MQ_DEV are ready ($MQ_ENCODER)"; return 0
  fi
  "$PY" scripts/prepare_metaqa.py --kb "$MQ_ROOT/raw/kb.txt" --test "$MQ_ROOT/raw/qa_test.txt" \
      --dev "$MQ_ROOT/raw/qa_dev.txt" --wiki "$MQ_ROOT/raw/wiki.txt" --out "$MQ_DATA" \
      --corpus-out "$MQ_ROOT/wikimovies.jsonl" --encoder "$MQ_ENCODER" ${MQ_INDEX:+--index "$MQ_INDEX"}
}

build_index () {
  local n
  if [ "$MQ_ENCODER" = bm25 ]; then echo "[metaqa] BM25: each run builds it in memory (cached in the data dir)"; return 0; fi
  if [ -s "$MQ_INDEX" ]; then
    n=$("$PY" -c "from kbgap.corpus import JsonlCorpus, index_size; import sys; c = JsonlCorpus(sys.argv[1]); \
print('ok' if index_size(sys.argv[2]) == len(c) else 'stale')" "$MQ_ROOT/wikimovies.jsonl" "$MQ_INDEX")
    if [ "$n" = ok ]; then echo "[metaqa] index ready: $MQ_INDEX"; return 0; fi
  fi
  if [ "$MQ_ENCODER" = hash ]; then
    "$PY" scripts/make_hash_index.py --corpus "$MQ_ROOT/wikimovies.jsonl" --out "$MQ_INDEX"
  else
    "$PY" scripts/build_e5_index.py --corpus "$MQ_ROOT/wikimovies.jsonl" --out "$MQ_INDEX"
  fi
}

mq_sample () {   # model: its test questions (no model call); every model gets the same ones
  local t; t=$(tag_of "$1")
  "$PY" scripts/run_trainkb.py --data-dir "$MQ_RUN" --ref-data-dir "$MQ_RUN/ref" --out "$RUNS_DIR/$t/$MQ_SUB" \
      --model "$1" --n "$MQ_N" --seed "$MQ_SEED" --cats NP,NA,NB,NN --judge-candidates "$JUDGE_CANDIDATES" \
      --unfiltered --exclude-seeds "" --heldout-out "$RUNS_DIR/$t/$MQ_SUB/$LIST" --plan-only --min-heldout "$MQ_N" 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|error|warn)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

gate_run () {
  local t; t=$(tag_of "$1")
  mkdir -p "$RUNS_DIR/$t/$GATE_SUB"
  echo "$(date '+%m-%d %H:%M')  metaqa gate  server: ${LLM_SETTINGS:-?}" >> "$RUNS_DIR/$t/$GATE_SUB/server.txt"
  "$PY" scripts/run_trainkb.py --data-dir "$MQ_DEV" --ref-data-dir "$MQ_DEV/ref" --out "$RUNS_DIR/$t/$GATE_SUB" \
      --model "$1" --base-url "http://localhost:$PORT/v1" --n "$GATE_N" --seed "$MQ_SEED" --cats NA,NB,NN \
      --workers "$WORKERS" --save-messages --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" --free-writes \
      --unfiltered --exclude-seeds "" --conds "NA:5c;NB:5c;NN:5c" --deadline "$DEADLINE" ${think[@]+"${think[@]}"} 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|episodes|error|warn)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

gate_check () { "$PY" scripts/heldout_tools.py gate "$RUNS_DIR/$(tag_of "$1")/$GATE_SUB" --cond 5c --min "$GATE_MIN" --need $(( 3 * GATE_N )); }

gate_stage () {
  local rc
  gate_check "$GATE_MODEL" > /dev/null; rc=$?
  if [ "$rc" = 2 ] || [ "$rc" = 3 ]; then
    serve "$GATE_MODEL" || { echo "[metaqa] the gate model's server did not start"; return 1; }
    gate_run "$GATE_MODEL" || { echo "[metaqa] the gate run failed"; return 1; }
  fi
  gate_check "$GATE_MODEL"
}

mq_run () {   # model conditions
  local m=$1 c=$2 t; t=$(tag_of "$m")
  "$PY" scripts/run_trainkb.py --data-dir "$MQ_RUN" --ref-data-dir "$MQ_RUN/ref" --out "$RUNS_DIR/$t/$MQ_SUB" \
      --model "$m" --base-url "http://localhost:$PORT/v1" --n "$MQ_N" --seed "$MQ_SEED" --cats NP,NA,NB,NN \
      --workers "$WORKERS" --save-messages --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" --free-writes \
      --unfiltered --exclude-seeds "" --only-qids "$RUNS_DIR/$t/$MQ_SUB/$LIST" \
      --conds "$(conds_all "$c")" --deadline "$DEADLINE" ${think[@]+"${think[@]}"} 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|episodes|error|warn)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

failed_last () { [ "${RESULTS[-1]%% *}" = "FAILED" ]; }
finish () {
  echo; echo "################ [metaqa] STAGES"
  printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
  local el=$(( $(date +%s) - T_START ))
  echo "[metaqa] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
  echo "[metaqa] log: $M_LOG   report: $RUNS_DIR/metaqa_summary.md"
}

fill_conds () {   # the conditions of a list that fill (kb_fill / kb_chain): the funnel has stages only for those
  "$PY" -c "import sys; from kbgap.prompts import CONDITIONS as C; print(','.join(c for c in sys.argv[1].split(',') if c in C and C[c].get('fill') in ('kb', 'chain')))" "$1"
}

report () {
  local dirs=() t w_all w_gap
  for t in "${TAGS[@]}"; do dirs+=("$RUNS_DIR/$t"); done
  echo; echo "################ [metaqa] REPORT"
  if [ "$MQ_SPLIT" = dev ]; then
    echo "[metaqa] MQ_SPLIT=dev: no 13.14 report (scripts/generic_report.py reads these records)"
  else
  "$PY" scripts/metaqa_report.py "${dirs[@]}" --data-dir "$MQ_DATA" --main "$(tag_of "$MAIN_MODEL")" --sub "$MQ_SUB" \
      --list "$LIST" --gate-sub "$GATE_SUB" --gate-model "${GATE_MODEL:+$(tag_of "$GATE_MODEL")}" --gate-min "$GATE_MIN" \
      ${1:+--gate-only} --out "$RUNS_DIR/metaqa_summary.md" || echo "[metaqa] metaqa_report.py failed"
  fi
  if [ "${1:-}" != "gate-only" ]; then
    w_all=$("$PY" -c "import json,sys; w=json.load(open(sys.argv[1]))['weights']; print(','.join(str(w[c]) for c in ('NP','NA','NB','NN')))" "$MQ_DATA/metaqa_stats.json")
    w_gap=${w_all#*,}
    echo; echo "################ [metaqa] FUNNEL, SEARCHES, SLOTS ($MQ_SPLIT questions; MetaQA's weights $w_all)"
    "$PY" scripts/funnel.py "$RUNS_DIR" --sub "$MQ_SUB" --conds "$(fill_conds "${MQ_FIRST}${MQ_REST:+,$MQ_REST}")" --weights "$w_gap" \
        --out "$RUNS_DIR/${MQ_OUT}_funnel.md" || echo "[metaqa] funnel.py failed"
    "$PY" scripts/search_stats.py "$RUNS_DIR" --sub "$MQ_SUB" --conds "${MQ_FIRST}${MQ_REST:+,$MQ_REST}" --weights "$w_all" \
        --out "$RUNS_DIR/${MQ_OUT}_search.md" || echo "[metaqa] search_stats.py failed"
    "$PY" scripts/chain_stats.py "$RUNS_DIR" --sub "$MQ_SUB" --conds "$MQ_CHAIN_CONDS" --out "$RUNS_DIR/${MQ_OUT}_chain.md" \
      || echo "[metaqa] chain_stats.py failed"
  fi
}

if [ -n "${REPORT_ONLY:-}" ]; then report; finish; exit 0; fi

echo "[metaqa] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   models: ${MODELS[*]}   gate: ${GATE_MODEL:-none}"
echo "[metaqa] per category: the first $MQ_N of the seed-$MQ_SEED order of the prepared $MQ_SPLIT questions; conditions: $MQ_FIRST${MQ_REST:+, then $MQ_REST}"
echo "[metaqa] data: $MQ_DATA (dev: $MQ_DEV), inputs: $MQ_ROOT, search: $MQ_ENCODER, budget $MQ_BUDGET_MIN min"
"$PY" -c "from kbgap.prompts import CONDITIONS as C; import sys; sys.exit(0 if {'5c'} <= set(C) else 1)" \
  || { echo "[metaqa] kbgap/prompts.py has no 5c: git pull first"; exit 1; }

# 0  data, index, retriever, questions
stage "0a inputs (pinned, checksummed)" get_inputs
if failed_last; then finish; exit 1; fi
stage "0b data dirs (scripts/prepare_metaqa.py)" prepare
if failed_last; then finish; exit 1; fi
stage "0c search over the WikiMovies passages ($MQ_ENCODER)" build_index
if failed_last; then finish; exit 1; fi
stage "0d retriever server" start_retriever
if failed_last; then finish; exit 1; fi
for m in "${MODELS[@]}"; do
  stage "0e $(tag_of "$m"): $MQ_SPLIT questions" mq_sample "$m"
  if failed_last; then echo "[metaqa] stop: see the [select] / [heldout] lines above"; finish; exit 1; fi
done
SELS=(); for m in "${MODELS[@]}"; do SELS+=("$RUNS_DIR/$(tag_of "$m")/$MQ_SUB/$LIST"); done
stage "0f the same $MQ_SPLIT questions for every model" "$PY" scripts/heldout_tools.py same "${SELS[@]}"
if failed_last; then finish; exit 1; fi
if [ -n "${MQ_PREP_ONLY:-}" ]; then
  echo "[metaqa] MQ_PREP_ONLY=1: inputs, data and test questions are ready; stopping before the model stages"
  finish; exit 0
fi

# 1  gate
if [ -n "$GATE_MODEL" ]; then
  echo; echo "################ [metaqa] START  1 gate: $(tag_of "$GATE_MODEL"), 5c on $GATE_N dev gap questions per category   ($(date '+%m-%d %H:%M'))"
  t0=$SECONDS
  gate_stage; GATE_RC=$?
  case $GATE_RC in
    0) RESULTS+=("OK      $(( (SECONDS - t0) / 60 )) min  1 gate: pass") ;;
    4) RESULTS+=("STOPPED $(( (SECONDS - t0) / 60 )) min  1 gate: kb_chain called on fewer than $(awk -v x="$GATE_MIN" 'BEGIN { printf "%.0f", 100 * x }')% of the gap questions") ;;
    *) RESULTS+=("FAILED  $(( (SECONDS - t0) / 60 )) min  1 gate (exit $GATE_RC)") ;;
  esac
  echo "################ [metaqa] END    1 gate   -> ${RESULTS[-1]}"
  if [ "$GATE_RC" != 0 ] && [ "$GATE_RC" != 4 ]; then stop_llm; finish; exit 1; fi
  if [ "$GATE_RC" = 4 ] && [ "$ENFORCE_GATE" = 1 ]; then
    stop_llm
    echo "[metaqa] the gate stopped the job (DESIGN 13.14): no test episodes were run"
    report gate-only; finish; exit 0
  fi
  [ "$GATE_RC" = 4 ] && echo "[metaqa] DRY=1: the gate would stop the job here; going on"
  case " ${MODELS[*]} " in *" $GATE_MODEL "*) ;; *) stop_llm; CUR="";; esac
fi

# 2  per model, one server start
for m in "${MODELS[@]}"; do
  t=$(tag_of "$m")
  if [ "$(left_min)" -lt 15 ]; then RESULTS+=("SKIPPED $t: time budget used up"); continue; fi
  if ! serve "$m"; then RESULTS+=("FAILED  $t: the model server did not start"); stop_llm; CUR=""; continue; fi
  echo "$(date '+%m-%d %H:%M')  metaqa  server: ${LLM_SETTINGS:-?}" >> "$RUNS_DIR/$t/$MQ_SUB/server.txt"
  if [ -n "$MQ_FIRST" ]; then stage "2 $t: $MQ_FIRST on the $MQ_SPLIT questions" mq_run "$m" "$MQ_FIRST"; fi
  if [ -n "$MQ_REST" ]; then
    if [ "$(left_min)" -ge 10 ]; then stage "2 $t: $MQ_REST on the $MQ_SPLIT questions" mq_run "$m" "$MQ_REST"
    else RESULTS+=("SKIPPED $t: $MQ_REST (time budget used up)"); fi
  fi
  [ "$m" != "$MAIN_MODEL" ] && { stop_llm; CUR=""; }
done

# 3  one judge for everything new
DIRS=()
for t in "${TAGS[@]}"; do
  for d in "$MQ_SUB" "$GATE_SUB"; do [ -s "$RUNS_DIR/$t/$d/episodes.jsonl" ] && DIRS+=("$RUNS_DIR/$t/$d"); done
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
