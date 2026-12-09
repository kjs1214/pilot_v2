#!/usr/bin/env bash
# Shared helpers for the Search-R1-environment jobs (night_rq.sh, add_2r.sh).
# Expects: env.sh sourced, LOG_DIR, W18_DATA, BASE_DATA, WIKI18_DIR, N_CAND, PY set; RESULTS=() declared.

tag_of () { echo "$(basename "$1" | tr '[:upper:]' '[:lower:]')-w18"; }

stage () {
  local name=$1; shift
  local t0=$SECONDS
  echo; echo "################ [night] START  $name   ($(date '+%m-%d %H:%M'))"
  if "$@"; then RESULTS+=("OK      $(( (SECONDS - t0) / 60 )) min  $name")
  else RESULTS+=("FAILED  $(( (SECONDS - t0) / 60 )) min  $name   (exit $?)"); fi
  echo "################ [night] END    $name   -> ${RESULTS[-1]}"
}

prepare_env () {
  # base environment (venv, vLLM, 2Wiki KB) - only on a fresh volume
  if [ ! -s "$BASE_DATA/instances.jsonl" ] || { [ -z "${MOCK_LLM:-}" ] && ! command -v vllm >/dev/null 2>&1; }; then
    NO_LOG_FILE=1 bash scripts/setup_workspace.sh || return 1
    source scripts/env.sh
  fi
  "$PY" -c "import faiss, ahocorasick" 2>/dev/null || "$PY" -m pip install -q faiss-cpu pyahocorasick \
      || uv pip install --python "$PY" faiss-cpu pyahocorasick || return 1
  if [ -s "$W18_DATA/instances.jsonl" ] && [ -s "$W18_DATA/corpus.json" ]; then
    echo "[prep] $W18_DATA is ready"; return 0
  fi
  "$PY" scripts/get_wiki18.py --dir "$WIKI18_DIR" || return 1
  "$PY" scripts/prepare_wiki18.py --src "$BASE_DATA" --out "$W18_DATA" --n-questions "$N_CAND" \
      --corpus "$WIKI18_DIR/wiki-18.jsonl" --index "$WIKI18_DIR/e5_Flat.index"
}

RETRIEVER_PID=""
start_retriever () {   # the E5 index is loaded once here and shared by every stage
  if ! grep -q '"backend": "e5"' "$W18_DATA/corpus.json"; then echo "[retriever] BM25 backend: no server needed"; return 0; fi
  local port=${RETRIEVER_PORT:-8100} t0=$SECONDS
  export RETRIEVER_URL="http://localhost:$port"
  if curl -sf "$RETRIEVER_URL/health" >/dev/null 2>&1; then echo "[retriever] already running at $RETRIEVER_URL"; return 0; fi
  nohup "$PY" scripts/retriever_server.py --data-dir "$W18_DATA" --port "$port" > "$LOG_DIR/retriever.log" 2>&1 &
  RETRIEVER_PID=$!
  while ! curl -sf "$RETRIEVER_URL/health" >/dev/null 2>&1; do
    if ! kill -0 "$RETRIEVER_PID" 2>/dev/null; then
      echo "[retriever] server exited:"; tail -n 20 "$LOG_DIR/retriever.log"; return 1
    fi
    if [ $(( SECONDS - t0 )) -gt $(( ${RETRIEVER_WAIT_MIN:-90} * 60 )) ]; then
      echo "[retriever] not ready after ${RETRIEVER_WAIT_MIN:-90} min"; tail -n 5 "$LOG_DIR/retriever.log"; return 1
    fi
    sleep 15
    [ $(( (SECONDS - t0) % 120 )) -lt 15 ] && echo "[retriever] loading the index ... $(( (SECONDS - t0) / 60 )) min"
  done
  grep "^\[retriever\]" "$LOG_DIR/retriever.log" | tail -n 4
  echo "[retriever] ready after $(( SECONDS - t0 ))s at $RETRIEVER_URL"
}
trap '[ -n "$RETRIEVER_PID" ] && kill "$RETRIEVER_PID" 2>/dev/null' EXIT

run () {     # model, phase, extra env assignments...
  local model=$1 phase=$2; shift 2
  env MODEL="$model" SERVED_NAME="$model" TAG="$(tag_of "$model")" DATA_DIR="$W18_DATA" NO_LOG_FILE=1 "$@" \
      bash scripts/run_all.sh "$phase" 2>&1 | tee -a "$LOG_DIR/night_rq_full.log" \
    | grep --line-buffered -E "^\[(llm|select|heldout|episodes|run_all|dev|setup|error|retriever|rescore)\]|finished |FAILED|Traceback|Error|PASSED|unknown conditions"
  return "${PIPESTATUS[0]}"
}

