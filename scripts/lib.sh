# source scripts/lib.sh   — start / wait for / stop the model server (vLLM, or the mock for CPU checks).
#
# If vLLM fails to start, the real cause is usually far above the final traceback, so the error lines
# of the whole log are printed. Then it retries once with settings that avoid the common start-up
# failures (--enforce-eager: no torch.compile / CUDA graphs; a shorter context and more GPU memory
# when the log mentions the KV cache). Settings that worked are saved in logs/vllm_fallback_<TAG>.env and
# reused by later phases, so every phase of a run uses the same server settings. NO_FALLBACK=1 disables
# the retry; rm logs/vllm_fallback_<TAG>.env to try the defaults again.
LLM_PID=""
LLM_SETTINGS=""

llm_ready () {
  "$PY" -c "import urllib.request; urllib.request.urlopen('http://localhost:$PORT/v1/models', timeout=5)" 2>/dev/null
}

llm_diag () {
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv 2>/dev/null || echo "[llm] nvidia-smi not available"
  if command -v gcc >/dev/null 2>&1; then echo "[llm] gcc $(gcc -dumpversion)"; else echo "[llm] gcc: not found"; fi
  "$PY" - <<'PY' || true
import os, sysconfig
h = os.path.join(sysconfig.get_paths()["include"], "Python.h")
print("[llm] Python.h:", "found" if os.path.exists(h) else f"missing ({h})")
PY
  df -h /dev/shm 2>/dev/null | awk 'NR==2 {print "[llm] /dev/shm: " $2}' || true
  awk '/MemTotal/ {printf "[llm] host RAM: %.0f GiB\n", $2/1048576}' /proc/meminfo 2>/dev/null || true
}

ensure_compiler () {
  # vLLM compiles kernels at start-up (torch.compile / Triton), which needs a C compiler and Python
  # headers. Packages installed with apt live in the container, not on the volume, so this runs per job.
  local need=0
  command -v gcc >/dev/null 2>&1 || need=1
  "$PY" -c "import os,sys,sysconfig; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" || need=1
  if [ "$need" = 1 ] && command -v apt-get >/dev/null 2>&1 && [ -z "${NO_APT:-}" ]; then
    echo "[llm] installing gcc and Python headers for vLLM's kernel compilation (~1 min)"
    if (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc g++ python3-dev) > "$LOG_DIR/apt.log" 2>&1; then
      echo "[llm] installed: gcc $(gcc -dumpversion 2>/dev/null)"
    else
      echo "[llm] apt-get failed (see $LOG_DIR/apt.log); if compilation fails, the eager-mode retry covers it"
    fi
  fi
}

llm_error_excerpt () {   # $1 = log file
  echo "[llm] ---- error lines in $1 ----"
  grep -n -E "Error|ERROR|Exception|error:|out of memory|OutOfMemory|KV cache|No available memory|max seq len|insufficient|not supported|No such file|Failed to find|compiler|Python\.h|Killed|429|Too Many Requests|denied|Permission" "$1" \
    | grep -v -E "^[0-9]+:\s*$" | head -n 40 || true
  echo "[llm] ---- last lines of $1 ----"
  tail -n 12 "$1" || true
}

kill_llm () {   # stop the server and everything it spawned, then wait until the GPU memory is free
  if [ -n "$LLM_PID" ]; then
    kill -TERM -- "-$LLM_PID" 2>/dev/null || kill -TERM "$LLM_PID" 2>/dev/null || true
    pkill -TERM -P "$LLM_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$LLM_PID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$LLM_PID" 2>/dev/null || kill -KILL "$LLM_PID" 2>/dev/null || true
    wait "$LLM_PID" 2>/dev/null || true
    LLM_PID=""
  fi
  pkill -KILL -f "vllm serve .*--port $PORT( |$)" 2>/dev/null || true      # stragglers of this server only
  if command -v nvidia-smi >/dev/null 2>&1; then
    for _ in $(seq 1 15); do
      local used
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -n 1)
      [ -z "$used" ] || [ "$used" -lt 2000 ] && break
      sleep 2
    done
  fi
}

wait_llm () {   # $1 = log file; 0 when the server answers, 1 when it died or timed out
  local log=$1 waited=0 limit=$(( ${WAIT_MIN:-60} * 60 ))     # the first start includes the model download
  until llm_ready; do
    if ! kill -0 "$LLM_PID" 2>/dev/null; then
      echo "[llm] start FAILED after ${waited}s"; llm_error_excerpt "$log"; return 1
    fi
    if [ "$waited" -ge "$limit" ]; then
      echo "[llm] not ready after ${WAIT_MIN:-60} min"; llm_error_excerpt "$log"; kill_llm; return 1
    fi
    sleep 10; waited=$(( waited + 10 ))
    if [ $(( waited % 120 )) -eq 0 ]; then echo "[llm] still loading ... ${waited}s"; fi
  done
  echo "[llm] ready after ${waited}s"
}

launch_vllm () {   # max_len gpu_mem "extra args" log_file
  local max_len=$1 gpu_mem=$2 extra=$3 log=$4
  LLM_SETTINGS="model=$MODEL tp=$TP max_len=$max_len gpu_mem=$gpu_mem${extra:+ extra=$extra}"
  echo "[llm] starting vLLM: $LLM_SETTINGS  (log: $log)"
  local launcher=(); if command -v setsid >/dev/null 2>&1; then launcher=(setsid); fi
  # shellcheck disable=SC2086
  ${launcher[@]+"${launcher[@]}"} vllm serve "$MODEL" --served-model-name "$SERVED_NAME" --port "$PORT" \
    --tensor-parallel-size "$TP" --max-model-len "$max_len" \
    --gpu-memory-utilization "$gpu_mem" $extra > "$log" 2>&1 &
  LLM_PID=$!
  wait_llm "$log"
}

start_llm () {
  mkdir -p "$LOG_DIR"
  if llm_ready; then echo "[llm] a server already answers on port $PORT, using it"; LLM_SETTINGS="external server"; return 0; fi
  if [ -n "${MOCK_LLM:-}" ]; then
    echo "[llm] MOCK_LLM=1: scripted gold policy instead of a model (pipeline check only)"
    "$PY" "$KBGAP_ROOT/scripts/mock_openai_server.py" --data-dir "$DATA_DIR" --port "$PORT" \
      --name "$SERVED_NAME" > "$LOG_DIR/mock_llm.log" 2>&1 &
    LLM_PID=$!
    LLM_SETTINGS="mock gold policy"
    wait_llm "$LOG_DIR/mock_llm.log"
    return
  fi
  llm_diag
  ensure_compiler
  local saved="$LOG_DIR/vllm_fallback_${TAG:-model}.env"
  local max_len=$MAX_LEN gpu_mem=$GPU_MEM extra="${VLLM_ARGS:-}"
  if [ -s "$saved" ] && [ -z "${NO_FALLBACK:-}" ]; then
    # shellcheck disable=SC1090
    source "$saved"
    max_len=$FB_MAX_LEN; gpu_mem=$FB_GPU_MEM; extra="$FB_EXTRA"
    echo "[llm] using the settings that worked before ($saved)"
  fi
  launch_vllm "$max_len" "$gpu_mem" "$extra" "$LOG_DIR/vllm.log" && return 0
  kill_llm
  if [ -n "${NO_FALLBACK:-}" ]; then return 1; fi
  case " $extra " in *" --enforce-eager "*) ;; *) extra="$extra --enforce-eager";; esac
  if grep -q -E "KV cache|No available memory|max seq len|out of memory|OutOfMemory" "$LOG_DIR/vllm.log"; then
    max_len=$(( max_len < 12288 ? max_len : 12288 )); gpu_mem=0.95
  fi
  extra=$(echo "$extra" | sed 's/^ *//')
  echo "[llm] retrying once with: max_len=$max_len gpu_mem=$gpu_mem extra=$extra"
  if launch_vllm "$max_len" "$gpu_mem" "$extra" "$LOG_DIR/vllm_retry.log"; then
    printf 'FB_MAX_LEN=%s\nFB_GPU_MEM=%s\nFB_EXTRA="%s"\n' "$max_len" "$gpu_mem" "$extra" > "$saved"
    echo "[llm] these settings are saved in $saved and reused by later phases"
    return 0
  fi
  kill_llm
  echo "[llm] the retry failed too. Paste the two 'error lines' blocks above."
  return 1
}

stop_llm () {
  kill_llm
}
