#!/usr/bin/env bash
# Published methods next to 4u on the same questions, KB, corpus and models; the oracle ladder of 4u; and three
# checks of the design itself. One job on top of the finished runs (scripts/verify4u.sh wrote the held-out lists).
# Finished questions and episodes are skipped, so an interrupted job continues with the same command.
# Usage:  bash scripts/baselines.sh            (override the settings below with env vars)
#
#   Questions: per model, the first BL_N (100) of each category (NP / NA / NB / NN) of its held-out list
#   (runs/<model>-w18/trainkb/heldout_verify.json): the questions 2r, 4u, 4un and 4p ran on.
#   Methods: their own code, cloned at pinned commits (scripts/baselines_fetch.sh); the adapters connect it to our
#   server, retriever and KB from the outside (kbgap/baselines/). Records: runs/<model>-w18/baselines/.
#
#   0  clones, packages, the retriever server (E5 over wiki-18, loaded once)
#   1  design check 1, the environment: the released Search-R1 checkpoint (SR1_CKPT) on SR1_REPRO_N random
#      FlashRAG 2Wiki dev questions; its exact match should come near the paper's (0.382 for the default).
#      Then the checkpoint on every model's questions (B:sr1ckpt): a trained search agent on our questions.
#   2  per model (the main model last, so that it stays up as the judge), one server start:
#        a  oracle ladder of 4u: 4ug, 4uv, 4ugv (kbgap/prompts.py)
#        b  B:sr1        Search-R1's loop and prompt with this model
#        c  B:migres, B:migres+kb   (its T5-XXL entailment filter off for every model: MIGRES_NLI=off, see migres.py)
#           B:migres+nli              14B-class models only (MIGRES_NLI_14B=1): plain MIGRES again with the filter on,
#                                     where it fits next to the model - what leaving it out changes
#        d  B:gog
#        e  B:dom
#        f  design check 3 (UNF_N > 0): UNF_N unfiltered questions per category (none of the selection's filters),
#           UNF_CONDS (2r, 4u, 4un, 4ung), the oracle ladder and the methods in UNF_METHODS, in
#           runs/<model>-w18/trainkb_unfiltered and baselines_unfiltered. The ladder runs there too, because the first
#           run showed that the selection favours filling; 4un and 4ung (4un + gold names) say whether 4u's
#           "Answer only from facts that are in the KB" is what costs it there (DESIGN 13.9)
#   3  semantic scores of every new record (judge: the main model, as for every other run)
#   4  report: runs/baselines_summary.md. Design check 2, the KB connection, is read there: on NP (nothing is
#      missing) a KG method far below 2r fails at the KB, not at the gaps.
#
#   Time: BL_BUDGET_MIN (600) minutes from the start; no stage starts after BL_BUDGET_MIN - BL_RESERVE_MIN (30),
#   so the judge and the report always run. What was not started is run by the same command later.
#   DRY=1: three questions per category and method, every stage, no time limit worth mentioning (~1 h): run it
#   first and read the conversations it prints before spending the full budget.
#   REPORT_ONLY=1 prints the report again. SKIP_CKPT=1 leaves out stage 1 (e.g. to rerun one method:
#   SKIP_CKPT=1 ORACLE_CONDS= BL_METHODS=migres UNF_METHODS=migres bash scripts/baselines.sh).
#   The main model first (it decides the gate), then the others' unfiltered ladders without their methods:
#   SKIP_CKPT=1 OTHER_MODELS= bash scripts/baselines.sh; SKIP_CKPT=1 BL_METHODS= UNF_METHODS= bash scripts/baselines.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$LOG_DIR"
B_LOG="$LOG_DIR/baselines_$(date +%m%d_%H%M).log"
exec > >(tee -a "$B_LOG") 2>&1
T_START=$(date +%s)

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
BASELINES_SRC=${BASELINES_SRC:-$WORK/baselines_src}
BL_N=${BL_N:-100}
BL_METHODS=${BL_METHODS-"sr1 migres gog dom"}
ORACLE_CONDS=${ORACLE_CONDS-4ug,4uv,4ugv}
SR1_CKPT=${SR1_CKPT:-PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.2}
SR1_REPRO_N=${SR1_REPRO_N:-1000}
UNF_N=${UNF_N:-50}
UNF_METHODS=${UNF_METHODS-"sr1 gog dom"}
UNF_CONDS=${UNF_CONDS-2r,4u,4un,4ung}
UNF_SEED=${UNF_SEED:-7}
BL_WORKERS=${BL_WORKERS:-32}
BL_BUDGET_MIN=${BL_BUDGET_MIN:-600}
BL_RESERVE_MIN=${BL_RESERVE_MIN:-30}
VERIFY_N=${VERIFY_N:-300}
HELD=heldout_verify.json
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
export MIGRES_NLI=${MIGRES_NLI:-off}
if [ -n "${DRY:-}" ]; then
  BL_N=3; SR1_REPRO_N=${SR1_REPRO_N_DRY:-30}; UNF_N=$(( UNF_N > 0 ? 2 : 0 )); BL_BUDGET_MIN=${BL_BUDGET_MIN_DRY:-240}
  echo "[baselines] DRY=1: $BL_N questions per category, $SR1_REPRO_N reproduction questions"
fi
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh
MAIN_TAG=$(tag_of "$MAIN_MODEL")
DEADLINE=$(( T_START + (BL_BUDGET_MIN - BL_RESERVE_MIN) * 60 ))
left_min () { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
conds_all () { echo "NP:$1;NA:$1;NB:$1;NN:$1"; }
think=(); if [ "${NO_THINKING:-1}" = "1" ]; then think=(--no-thinking); fi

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

gpu_mem_for () {   # the model's share of the GPU: the methods' own models (rerankers, MIGRES's T5-XXL) need the rest
  case "$1" in
    *32B*|*32b*) echo "${BL_GPU_MEM_32B:-0.90}";;
    *) echo "${BL_GPU_MEM_SMALL:-0.62}";;
  esac
}

serve () {   # model: start the server for it (separate saved fallback settings from the other jobs)
  GPU_MEM=$(gpu_mem_for "$1")
  export MODEL="$1" SERVED_NAME="$1" TAG="$(tag_of "$1")-bl" GPU_MEM
  start_llm
}

unfiltered_sample () {   # model: design check 3's questions (no model call; the same qids for every model)
  local t; t=$(tag_of "$1")
  "$PY" scripts/run_trainkb.py --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --out "$RUNS_DIR/$t/trainkb_unfiltered" \
      --model "$1" --n "$UNF_N" --seed "$UNF_SEED" --cats NP,NA,NB,NN --judge-candidates "$JUDGE_CANDIDATES" \
      --unfiltered --plan-only 2>&1 | grep --line-buffered -E "^\[(select|heldout|error)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

oracle_run () {   # model: the oracle ladder of 4u on the model's first BL_N held-out questions per category
  local m=$1 t pool=()
  t=$(tag_of "$m")
  [ "$t" != "$MAIN_TAG" ] && pool=(--pool-from "$RUNS_DIR/$MAIN_TAG/trainkb/selection.jsonl")
  echo "$(date '+%m-%d %H:%M')  baselines oracle ladder  server: ${LLM_SETTINGS:-?}" >> "$RUNS_DIR/$t/trainkb/server.txt"
  "$PY" scripts/run_trainkb.py --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --out "$RUNS_DIR/$t/trainkb" \
      --model "$m" --base-url "http://localhost:$PORT/v1" --n "$VERIFY_N" --seed "${SEED:-0}" --cats NP,NA,NB,NN \
      --workers "$WORKERS" --save-messages --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" --free-writes \
      --conds "$(conds_all "$ORACLE_CONDS")" --existing-only --only-qids "$RUNS_DIR/$t/trainkb/$HELD" \
      --limit-per-cat "$BL_N" --deadline "$DEADLINE" ${think[@]+"${think[@]}"} ${pool[@]+"${pool[@]}"} 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|episodes|error)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

method_run () {   # model method [extra args...]
  local m=$1 meth=$2; shift 2
  "$PY" scripts/run_baselines.py --method "$meth" --src-root "$BASELINES_SRC" --data-dir "$TK_DATA" \
      --ref-data-dir "$W18_DATA" --run-dir "$RUNS_DIR/$(tag_of "$m")" --model "$m" --base-url "http://localhost:$PORT/v1" \
      --n "$BL_N" --workers "$BL_WORKERS" --deadline "$DEADLINE" ${think[@]+"${think[@]}"} "$@" 2>&1 \
    | grep --line-buffered -v -E "^\s*$|it/s\]$|s/it\]$|Batches:"
  return "${PIPESTATUS[0]}"
}

is_small () { case "$1" in *32B*|*32b*) return 1;; *) return 0;; esac; }

migres_nli_run () {   # model: plain MIGRES with its T5-XXL filter on (fits next to a 14B-class model at 0.62)
  local keep=$MIGRES_NLI rc
  export MIGRES_NLI=on
  method_run "$1" migres --conditions B:migres; rc=$?
  export MIGRES_NLI=$keep
  return $rc
}

unfiltered_run () {   # model: design check 3
  local m=$1 t
  t=$(tag_of "$m")
  "$PY" scripts/run_trainkb.py --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --out "$RUNS_DIR/$t/trainkb_unfiltered" \
      --model "$m" --base-url "http://localhost:$PORT/v1" --n "$UNF_N" --seed "$UNF_SEED" --cats NP,NA,NB,NN \
      --workers "$WORKERS" --save-messages --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" --free-writes \
      --unfiltered --conds "$(conds_all "$UNF_CONDS${ORACLE_CONDS:+,$ORACLE_CONDS}")" --deadline "$DEADLINE" ${think[@]+"${think[@]}"} 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|episodes|error)\]|Traceback|Error" || return 1
  local meth
  for meth in $UNF_METHODS; do
    [ "$(left_min)" -lt 10 ] && { echo "[baselines] unfiltered $meth: no time left"; continue; }
    method_run "$m" "$meth" --questions-file "$RUNS_DIR/$t/trainkb_unfiltered/selection.jsonl" \
        --out-dir "$RUNS_DIR/$t/baselines_unfiltered" --n "$UNF_N" || echo "[baselines] unfiltered $meth failed"
  done
}

MODELS=(); for m in $OTHER_MODELS; do MODELS+=("$m"); done; MODELS+=("$MAIN_MODEL")
if [ -z "${REPORT_ONLY:-}" ]; then
  echo "[baselines] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   models: ${MODELS[*]}   per category: $BL_N"
  echo "[baselines] methods: ${BL_METHODS:-none}   oracle: ${ORACLE_CONDS:-none}   checkpoint: $SR1_CKPT   unfiltered: $UNF_N ($UNF_CONDS; ${UNF_METHODS:-no methods})"
  echo "[baselines] budget: $BL_BUDGET_MIN min (no stage starts after $(( BL_BUDGET_MIN - BL_RESERVE_MIN )) min)"
  stage "0a clones of the methods" bash scripts/baselines_fetch.sh
  stage "0b packages" deps
  if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then printf '%s\n' "${RESULTS[@]}"; exit 1; fi
  for m in "${MODELS[@]}"; do
    [ -s "$RUNS_DIR/$(tag_of "$m")/trainkb/$HELD" ] || { echo "[baselines] no held-out list for $m: run scripts/verify4u.sh first"; exit 1; }
  done
  stage "0c retriever server" start_retriever
  if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then printf '%s\n' "${RESULTS[@]}"; exit 1; fi
  if [ "$UNF_N" -gt 0 ]; then
    for m in "${MODELS[@]}"; do stage "0d $(tag_of "$m"): unfiltered sample (design check 3)" unfiltered_sample "$m"; done
  fi

  # 1  the released checkpoint: environment check, then our questions
  if [ -z "${SKIP_CKPT:-}" ] && [ -n "$SR1_CKPT" ] && [ "$(left_min)" -gt 20 ]; then
    # the checkpoint is stored in float32; Search-R1's own rollouts ran it in bfloat16
    VLLM_ARGS_KEEP=${VLLM_ARGS:-}; export VLLM_ARGS="${VLLM_ARGS:-} --dtype bfloat16"
    ckpt_up=0; serve "$SR1_CKPT" && ckpt_up=1
    export VLLM_ARGS="$VLLM_ARGS_KEEP"
    if [ "$ckpt_up" = 1 ]; then
      CKPT_DIR="$RUNS_DIR/searchr1-ckpt"; mkdir -p "$CKPT_DIR"
      QRUNS=(); for m in "${MODELS[@]}"; do QRUNS+=("$RUNS_DIR/$(tag_of "$m")"); done
      stage "1a design check 1: $SR1_CKPT on $SR1_REPRO_N FlashRAG 2Wiki dev questions" \
        "$PY" scripts/run_baselines.py --method sr1-repro --src-root "$BASELINES_SRC" --data-dir "$TK_DATA" \
          --run-dir "$CKPT_DIR" --model "$SR1_CKPT" --base-url "http://localhost:$PORT/v1" --workers 32 \
          --flashrag "$BASE_DATA/flashrag/2wikimultihopqa/dev.jsonl" --repro-n "$SR1_REPRO_N" --deadline "$DEADLINE"
      stage "1b $SR1_CKPT on every model's questions (B:sr1ckpt)" \
        "$PY" scripts/run_baselines.py --method sr1 --condition B:sr1ckpt --src-root "$BASELINES_SRC" --data-dir "$TK_DATA" \
          --ref-data-dir "$W18_DATA" --run-dir "$CKPT_DIR" --question-runs "${QRUNS[@]}" --model "$SR1_CKPT" \
          --base-url "http://localhost:$PORT/v1" --n "$BL_N" --workers 32 --deadline "$DEADLINE"
      if [ "$UNF_N" -gt 0 ]; then
        for m in "${MODELS[@]}"; do
          f="$RUNS_DIR/$(tag_of "$m")/trainkb_unfiltered/selection.jsonl"
          [ -s "$f" ] && "$PY" scripts/run_baselines.py --method sr1 --condition B:sr1ckpt --src-root "$BASELINES_SRC" \
            --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --run-dir "$CKPT_DIR" --questions-file "$f" \
            --out-dir "$CKPT_DIR/baselines_unfiltered" --model "$SR1_CKPT" --base-url "http://localhost:$PORT/v1" \
            --n "$UNF_N" --workers 32 --deadline "$DEADLINE" 2>&1 | grep -E "^\[(sr1|baselines)\]" || true
        done
      fi
    else
      RESULTS+=("FAILED  the checkpoint server did not start ($SR1_CKPT)")
    fi
    stop_llm
  fi

  # 2  per model, one server start
  for m in "${MODELS[@]}"; do
    t=$(tag_of "$m")
    if [ "$(left_min)" -lt 15 ]; then RESULTS+=("SKIPPED $t: time budget used up"); continue; fi
    if ! serve "$m"; then RESULTS+=("FAILED  $t: the model server did not start"); stop_llm; continue; fi
    [ -n "$ORACLE_CONDS" ] && stage "2a $t: oracle ladder $ORACLE_CONDS" oracle_run "$m"
    for meth in $BL_METHODS; do
      if [ "$(left_min)" -lt 10 ]; then RESULTS+=("SKIPPED $t: $meth (time budget used up)"); continue; fi
      stage "2 $t: $meth" method_run "$m" "$meth"
      if [ "$meth" = migres ] && [ "${MIGRES_NLI_14B:-1}" = 1 ] && [ "$MIGRES_NLI" != on ] && is_small "$m" \
         && [ "$(left_min)" -ge 10 ]; then
        stage "2 $t: migres with its entailment filter (B:migres+nli)" migres_nli_run "$m"
      fi
    done
    if [ "$UNF_N" -gt 0 ] && [ "$(left_min)" -ge 15 ]; then stage "2f $t: design check 3 (unfiltered)" unfiltered_run "$m"; fi
    [ "$m" != "$MAIN_MODEL" ] && stop_llm
  done

  # 3  one judge for everything new (the main model's server is still up)
  DIRS=""
  for m in "${MODELS[@]}"; do
    t=$(tag_of "$m")
    for d in trainkb baselines trainkb_unfiltered baselines_unfiltered; do
      [ -s "$RUNS_DIR/$t/$d/episodes.jsonl" ] && DIRS="$DIRS $RUNS_DIR/$t/$d"
    done
  done
  for d in baselines baselines_unfiltered; do
    [ -s "$RUNS_DIR/searchr1-ckpt/$d/episodes.jsonl" ] && DIRS="$DIRS $RUNS_DIR/searchr1-ckpt/$d"
  done
  if [ -n "$DIRS" ] && [ -z "${NO_RESCORE:-}" ]; then
    if llm_ready || serve "$MAIN_MODEL"; then
      # shellcheck disable=SC2086
      stage "3 semantic scores (judge: $MAIN_MODEL)" "$PY" scripts/rescore.py $DIRS --model "$MAIN_MODEL" \
          --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" ${think[@]+"${think[@]}"}
    fi
  fi
  stop_llm
fi

RUN_DIRS=""; for m in "${MODELS[@]}"; do RUN_DIRS="$RUN_DIRS $RUNS_DIR/$(tag_of "$m")"; done
if [ -n "${DRY:-}" ] || [ -n "${SHOW:-}" ]; then
  echo; echo "################ [baselines] ONE CONVERSATION PER METHOD ($MAIN_TAG)"
  "$PY" scripts/baselines_report.py $RUN_DIRS --show "$RUNS_DIR/$MAIN_TAG" --chars "${SHOW_CHARS:-1500}" || true
fi
echo; echo "################ [baselines] REPORT"
# shellcheck disable=SC2086
"$PY" scripts/baselines_report.py $RUN_DIRS --ckpt-dir "$RUNS_DIR/searchr1-ckpt" --ckpt "$SR1_CKPT" --n "$BL_N" \
    --heldout "$HELD" --out "$RUNS_DIR/baselines_summary.md" || echo "[baselines] baselines_report.py failed"
echo; echo "################ [baselines] STAGES"
printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
el=$(( $(date +%s) - T_START ))
echo "[baselines] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
echo "[baselines] done. log: $B_LOG   report: $RUNS_DIR/baselines_summary.md"
