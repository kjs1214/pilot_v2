#!/usr/bin/env bash
# DESIGN 13.23 (part P): the published methods on the questions of 13.13 - the 571 that 2, 2r, 5c and 5cx ran on -
# with the same KB, corpus, models and judge. Their own code at pinned commits (scripts/baselines_fetch.sh), connected
# from the outside by the adapters of kbgap/baselines/ exactly as in scripts/baselines.sh (DESIGN 13.1); that job ran
# them on other questions (the selected ones and 50 unfiltered ones per category). No prompt of ours is involved.
# Usage:  bash scripts/public571.sh            (override the settings below with env vars)
#
#   Questions: runs/<model>-w18/trainkb_heldout/heldout_list.json (P_FROM), every one of them, the same for every
#   model. Records: runs/<model>-w18/baselines_heldout (P_SUB); the checkpoint's: runs/searchr1-ckpt/baselines_heldout.
#
#   0  clones, packages, the lists (the same questions for every model), the retriever server
#   1  the released Search-R1 checkpoint (SR1_CKPT) on the questions (B:sr1ckpt): a trained search agent
#   2  per model (the main model last, so that it stays up as the judge), one server start: P_METHODS in this order
#        sr1     B:sr1                    Search-R1's loop and prompt with this model
#        gog     B:gog
#        dom     B:dom
#        migres  B:migres, B:migres+kb    (its T5-XXL entailment filter off for every model, as in 13.1; last
#                                          because it is the most expensive)
#   3  semantic scores of every new record (judge: the main model, thinking off, as for every other run)
#   4  report: runs/public_summary.md (scripts/public_report.py; its last section is the reading of 13.23)
#
#   Time: P_BUDGET_MIN (1380) minutes from the start. No stage and no question starts after P_BUDGET_MIN -
#   P_RESERVE_MIN (45), and a model gets at most its share of what is left (the last one all of it), so every model
#   gets its turn and the judge and the report always run. Finished questions are skipped: what was not started is
#   run by the same command later. REPORT_ONLY=1 prints the report again. SKIP_CKPT=1 leaves out stage 1.
#   P_RETRY_FAILED=1 runs the questions again whose record is an error of the run (a failed record is kept otherwise).
#   MOCK_LLM=1: the scripted policy instead of a model (a CPU pipeline check, never results).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$LOG_DIR"
P_LOG="$LOG_DIR/public571_$(date +%m%d_%H%M).log"
exec > >(tee -a "$P_LOG") 2>&1
T_START=$(date +%s)

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
BASELINES_SRC=${BASELINES_SRC:-$WORK/baselines_src}
P_FROM=${P_FROM:-trainkb_heldout}
P_SUB=${P_SUB:-baselines_heldout}
P_METHODS=${P_METHODS-"sr1 gog dom migres"}
SR1_CKPT=${SR1_CKPT-PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.2}
P_WORKERS=${P_WORKERS:-32}
P_BUDGET_MIN=${P_BUDGET_MIN:-1380}
P_RESERVE_MIN=${P_RESERVE_MIN:-45}
CKPT_DIR="$RUNS_DIR/searchr1-ckpt"
LIST=heldout_list.json
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
export MIGRES_NLI=${MIGRES_NLI:-off}
if [ -n "${MOCK_LLM:-}" ]; then export DATA_DIR="$TK_DATA"; fi
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh
MAIN_TAG=$(tag_of "$MAIN_MODEL")
DEADLINE=$(( T_START + (P_BUDGET_MIN - P_RESERVE_MIN) * 60 ))
left_min () { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
think=(); if [ "${NO_THINKING:-1}" = "1" ]; then think=(--no-thinking); fi
retry=(); if [ -n "${P_RETRY_FAILED:-}" ]; then retry=(--retry-failed); fi

MODELS=(); for m in $OTHER_MODELS; do [ "$m" != "$MAIN_MODEL" ] && MODELS+=("$m"); done; MODELS+=("$MAIN_MODEL")
TAGS=(); for m in "${MODELS[@]}"; do TAGS+=("$(tag_of "$m")"); done

conds_of () {   # method: the records it writes
  case "$1" in
    sr1) echo "B:sr1";; gog) echo "B:gog";; dom) echo "B:dom";; migres) echo "B:migres B:migres+kb";;
    *) echo "B:$1";;
  esac
}

todo () {   # episodes-dir list conditions...: how many (question, condition) records are still missing
  local d=$1 l=$2; shift 2
  "$PY" scripts/public_tools.py todo "$d" "$l" ${retry[@]+"${retry[@]}"} "$@"
}

# The next three functions are those of scripts/baselines.sh (the job that ran these methods before), unchanged.
deps () {   # packages the methods import, installed without moving what vLLM depends on
  # MIGRES imports scikit-learn and scipy at the top of its pipeline (vLLM's environment has neither for sure)
  if "$PY" -c "import spacy, loguru, rank_bm25, dotenv, omegaconf, nltk, tiktoken, httpx, pandas, accelerate, sklearn, scipy" 2>/dev/null; then
    echo "[deps] present"
  else
    local cons="$LOG_DIR/baselines_constraints.txt"
    "$PY" -m pip freeze 2>/dev/null | grep -iE "^(numpy|torch|transformers|tokenizers|pydantic|pydantic-core|openai|huggingface-hub|vllm|safetensors)==" > "$cons" || true
    echo "[deps] installing the methods' packages (pinned: $(tr '\n' ' ' < "$cons"))"
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$PY" -c "$cons" spacy loguru rank_bm25 python-dotenv omegaconf nltk tiktoken httpx pandas accelerate scikit-learn scipy \
        || "$PY" -m pip install -q -c "$cons" spacy loguru rank_bm25 python-dotenv omegaconf nltk tiktoken httpx pandas accelerate scikit-learn scipy || return 1
    else
      "$PY" -m pip install -q -c "$cons" spacy loguru rank_bm25 python-dotenv omegaconf nltk tiktoken httpx pandas accelerate scikit-learn scipy || return 1
    fi
  fi
  "$PY" -c "import spacy; spacy.load('en_core_web_lg')" 2>/dev/null || "$PY" -m spacy download en_core_web_lg || return 1
  "$PY" -c "import tiktoken; tiktoken.encoding_for_model('gpt-3.5-turbo')" \
    || { echo "[deps] tiktoken cannot load the gpt-3.5 encoding (GoG counts tokens with it, DoM chunks pages with it)"; return 1; }
  "$PY" -c "import vllm, torch; print('[deps] vllm', vllm.__version__, 'torch', torch.__version__)" 2>/dev/null || true
}

gpu_mem_for () {   # the model's share of the GPU: the methods' own models (rerankers) need the rest
  case "$1" in
    *32B*|*32b*) echo "${BL_GPU_MEM_32B:-0.90}";;
    *) echo "${BL_GPU_MEM_SMALL:-0.62}";;
  esac
}

serve () {   # model: start the server for it (the saved fallback settings of the baselines job, "-bl")
  GPU_MEM=$(gpu_mem_for "$1")
  export MODEL="$1" SERVED_NAME="$1" TAG="$(tag_of "$1")-bl" GPU_MEM
  start_llm
}

method_run () {   # model method deadline [extra args...]
  local m=$1 meth=$2 dl=$3 t; shift 3
  t=$(tag_of "$m")
  "$PY" scripts/run_baselines.py --method "$meth" --src-root "$BASELINES_SRC" --data-dir "$TK_DATA" \
      --ref-data-dir "$W18_DATA" --run-dir "$RUNS_DIR/$t" --model "$m" --base-url "http://localhost:$PORT/v1" \
      --questions-file "$RUNS_DIR/$t/$P_FROM/selection.jsonl" --only-qids "$RUNS_DIR/$t/$P_FROM/$LIST" \
      --out-dir "$RUNS_DIR/$t/$P_SUB" --n 0 --workers "$P_WORKERS" --deadline "$dl" ${think[@]+"${think[@]}"} \
      ${retry[@]+"${retry[@]}"} "$@" 2>&1 \
    | grep --line-buffered -v -E "^\s*$|it/s\]$|s/it\]$|Batches:"
  return "${PIPESTATUS[0]}"
}

ckpt_run () {
  "$PY" scripts/run_baselines.py --method sr1 --condition B:sr1ckpt --src-root "$BASELINES_SRC" --data-dir "$TK_DATA" \
      --ref-data-dir "$W18_DATA" --run-dir "$CKPT_DIR" --questions-file "$RUNS_DIR/$MAIN_TAG/$P_FROM/selection.jsonl" \
      --only-qids "$RUNS_DIR/$MAIN_TAG/$P_FROM/$LIST" --out-dir "$CKPT_DIR/$P_SUB" --model "$SR1_CKPT" \
      --base-url "http://localhost:$PORT/v1" --n 0 --workers 32 --deadline "$DEADLINE" 2>&1 \
    | grep --line-buffered -v -E "^\s*$|it/s\]$|s/it\]$|Batches:"
  return "${PIPESTATUS[0]}"
}

finish () {
  echo; echo "################ [public] STAGES"
  printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
  local el=$(( $(date +%s) - T_START ))
  echo "[public] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
  echo "[public] log: $P_LOG   report: $RUNS_DIR/public_summary.md"
}

report () {
  local dirs=() t
  for t in "${TAGS[@]}"; do dirs+=("$RUNS_DIR/$t"); done
  echo; echo "################ [public] REPORT"
  "$PY" scripts/public_report.py "${dirs[@]}" --from-sub "$P_FROM" --sub "$P_SUB" --list "$LIST" \
      --ckpt-dir "$CKPT_DIR" --out "$RUNS_DIR/public_summary.md" || echo "[public] public_report.py failed"
}

failed_last () { [ "${RESULTS[-1]%% *}" = "FAILED" ]; }

if [ -n "${REPORT_ONLY:-}" ]; then report; finish; exit 0; fi

echo "[public] models: ${MODELS[*]}   methods: ${P_METHODS:-none}   checkpoint: ${SR1_CKPT:-none}"
echo "[public] questions: those of $P_FROM (every one)   records: $P_SUB   budget: $P_BUDGET_MIN min (no stage starts after $(( P_BUDGET_MIN - P_RESERVE_MIN )) min)"

# 0  what the run needs
for t in "${TAGS[@]}"; do
  if [ ! -s "$RUNS_DIR/$t/$P_FROM/$LIST" ] || [ ! -s "$RUNS_DIR/$t/$P_FROM/selection.jsonl" ]; then
    echo "[public] no question list for $t ($RUNS_DIR/$t/$P_FROM/$LIST): run scripts/heldout5c.sh first"; exit 1
  fi
done
SELS=(); for t in "${TAGS[@]}"; do SELS+=("$RUNS_DIR/$t/$P_FROM/$LIST"); done
stage "0a the same questions for every model" "$PY" scripts/heldout_tools.py same "${SELS[@]}"
if failed_last; then finish; exit 1; fi
stage "0b clones of the methods" bash scripts/baselines_fetch.sh
if failed_last; then finish; exit 1; fi
stage "0c packages" deps
if failed_last; then finish; exit 1; fi
stage "0d retriever server" start_retriever
if failed_last; then finish; exit 1; fi

# 1  the released checkpoint
if [ -z "${SKIP_CKPT:-}" ] && [ -n "$SR1_CKPT" ]; then
  n=$(todo "$CKPT_DIR/$P_SUB" "$RUNS_DIR/$MAIN_TAG/$P_FROM/$LIST" B:sr1ckpt)
  if [ "$n" = 0 ]; then
    RESULTS+=("OK      0 min  1 $SR1_CKPT: its records are there already")
  elif [ "$(left_min)" -gt 20 ]; then
    mkdir -p "$CKPT_DIR"
    # the checkpoint is stored in float32; Search-R1's own rollouts ran it in bfloat16
    VLLM_ARGS_KEEP=${VLLM_ARGS:-}; export VLLM_ARGS="${VLLM_ARGS:-} --dtype bfloat16"
    ckpt_up=0; serve "$SR1_CKPT" && ckpt_up=1
    export VLLM_ARGS="$VLLM_ARGS_KEEP"
    if [ "$ckpt_up" = 1 ]; then stage "1 $SR1_CKPT on the questions (B:sr1ckpt)" ckpt_run
    else RESULTS+=("FAILED  the checkpoint server did not start ($SR1_CKPT)"); fi
    stop_llm
  fi
fi

# 2  per model, one server start
n_left=${#MODELS[@]}
for m in "${MODELS[@]}"; do
  t=$(tag_of "$m")
  all=(); for meth in $P_METHODS; do for c in $(conds_of "$meth"); do all+=("$c"); done; done
  if [ "${#all[@]}" = 0 ]; then n_left=$(( n_left - 1 )); continue; fi
  n=$(todo "$RUNS_DIR/$t/$P_SUB" "$RUNS_DIR/$t/$P_FROM/$LIST" "${all[@]}")
  if [ "$n" = 0 ]; then RESULTS+=("OK      0 min  2 $t: the records of ${P_METHODS} are there already"); n_left=$(( n_left - 1 )); continue; fi
  if [ "$(left_min)" -lt 15 ]; then RESULTS+=("SKIPPED $t: time budget used up"); n_left=$(( n_left - 1 )); continue; fi
  MODEL_DL=$(( $(date +%s) + (DEADLINE - $(date +%s)) / n_left ))     # this model's share of what is left
  n_left=$(( n_left - 1 ))
  if ! serve "$m"; then RESULTS+=("FAILED  $t: the model server did not start"); stop_llm; continue; fi
  mkdir -p "$RUNS_DIR/$t/$P_SUB"
  echo "$(date '+%m-%d %H:%M')  public571  server: ${LLM_SETTINGS:-?}" >> "$RUNS_DIR/$t/$P_SUB/server.txt"
  for meth in $P_METHODS; do
    # shellcheck disable=SC2046
    n=$(todo "$RUNS_DIR/$t/$P_SUB" "$RUNS_DIR/$t/$P_FROM/$LIST" $(conds_of "$meth"))
    if [ "$n" = 0 ]; then RESULTS+=("OK      0 min  2 $t: $meth (its records are there already)"); continue; fi
    if [ $(( (MODEL_DL - $(date +%s)) / 60 )) -lt 10 ]; then RESULTS+=("SKIPPED $t: $meth (this model's share of the time is used up)"); continue; fi
    stage "2 $t: $meth" method_run "$m" "$meth" "$MODEL_DL"
  done
  [ "$m" != "$MAIN_MODEL" ] && stop_llm
done

# 3  one judge for everything new (the main model, thinking off)
DIRS=()
for t in "${TAGS[@]}"; do [ -s "$RUNS_DIR/$t/$P_SUB/episodes.jsonl" ] && DIRS+=("$RUNS_DIR/$t/$P_SUB"); done
[ -s "$CKPT_DIR/$P_SUB/episodes.jsonl" ] && DIRS+=("$CKPT_DIR/$P_SUB")
if [ "${#DIRS[@]}" -gt 0 ] && [ -z "${NO_RESCORE:-}" ] && [ "$("$PY" scripts/public_tools.py unscored "${DIRS[@]}")" = 0 ]; then
  RESULTS+=("OK      0 min  3 semantic scores: every record has one already")
elif [ "${#DIRS[@]}" -gt 0 ] && [ -z "${NO_RESCORE:-}" ]; then
  if llm_ready || serve "$MAIN_MODEL"; then
    stage "3 semantic scores (judge: $MAIN_MODEL)" "$PY" scripts/rescore.py "${DIRS[@]}" --model "$MAIN_MODEL" \
        --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" ${think[@]+"${think[@]}"}
  else
    RESULTS+=("FAILED  3 the judge's server did not start")
  fi
fi
stop_llm

report
finish
