# source scripts/lib.sh   — start / wait for / stop the model server (vLLM, or the mock for CPU checks).
LLM_PID=""

llm_ready () {
  "$PY" -c "import urllib.request; urllib.request.urlopen('http://localhost:$PORT/v1/models', timeout=5)" 2>/dev/null
}

start_llm () {
  mkdir -p "$LOG_DIR"
  if llm_ready; then echo "[llm] a server already answers on port $PORT, using it"; return 0; fi
  if [ -n "${MOCK_LLM:-}" ]; then
    echo "[llm] MOCK_LLM=1: scripted gold policy instead of a model (pipeline check only)"
    "$PY" "$KBGAP_ROOT/scripts/mock_openai_server.py" --data-dir "$DATA_DIR" --port "$PORT" \
      --name "$SERVED_NAME" > "$LOG_DIR/mock_llm.log" 2>&1 &
    LLM_LOG="$LOG_DIR/mock_llm.log"
  else
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true
    echo "[llm] starting vLLM: $MODEL (tp=$TP, max_len=$MAX_LEN, gpu_mem=$GPU_MEM)"
    # shellcheck disable=SC2086
    vllm serve "$MODEL" --served-model-name "$SERVED_NAME" --port "$PORT" \
      --tensor-parallel-size "$TP" --max-model-len "$MAX_LEN" \
      --gpu-memory-utilization "$GPU_MEM" ${VLLM_ARGS:-} > "$LOG_DIR/vllm.log" 2>&1 &
    LLM_LOG="$LOG_DIR/vllm.log"
  fi
  LLM_PID=$!
  local waited=0 limit=$(( ${WAIT_MIN:-60} * 60 ))     # first start includes the model download
  until llm_ready; do
    if ! kill -0 "$LLM_PID" 2>/dev/null; then
      echo "[llm] start FAILED - last lines of $LLM_LOG:"; tail -n 40 "$LLM_LOG" || true; return 1
    fi
    if [ "$waited" -ge "$limit" ]; then
      echo "[llm] not ready after ${WAIT_MIN:-60} min - last lines of $LLM_LOG:"; tail -n 40 "$LLM_LOG" || true; return 1
    fi
    sleep 10; waited=$(( waited + 10 ))
    if [ $(( waited % 120 )) -eq 0 ]; then echo "[llm] still loading ... ${waited}s"; fi
  done
  echo "[llm] ready after ${waited}s"
}

stop_llm () {
  if [ -n "$LLM_PID" ]; then
    pkill -P "$LLM_PID" 2>/dev/null || true       # worker processes of the server, if any
    kill "$LLM_PID" 2>/dev/null || true
    wait "$LLM_PID" 2>/dev/null || true
    LLM_PID=""
  fi
}
