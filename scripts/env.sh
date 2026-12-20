# source scripts/env.sh   — paths and defaults shared by every script.
# Activates the venv made by setup_workspace.sh ($WORK/venv) if it exists.
export WORK=${WORK:-$HOME}
if [ -f "$WORK/venv/bin/activate" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  # shellcheck disable=SC1091
  source "$WORK/venv/bin/activate"
fi
KBGAP_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export KBGAP_ROOT
export PYTHONPATH=$KBGAP_ROOT:${PYTHONPATH:-}
PY=python; command -v python >/dev/null 2>&1 || PY=python3
export PY

export DATA_DIR=${DATA_DIR:-$KBGAP_ROOT/data}       # prepared artifacts (KB, corpus, BM25, instances)
export RUNS_DIR=${RUNS_DIR:-$KBGAP_ROOT/runs}       # results
export LOG_DIR=${LOG_DIR:-$KBGAP_ROOT/logs}

export MODEL=${MODEL:-Qwen/Qwen3-32B}               # HF id or local path
export SERVED_NAME=${SERVED_NAME:-$MODEL}           # name the server exposes (= --model of the client)
if [ -n "${MOCK_LLM:-}" ]; then SERVED_NAME=mock-gold-policy; fi   # never mistake a mock run for a model
export PORT=${PORT:-8000}
export TP=${TP:-1}                                  # GPUs for the model (tensor parallel)
export MAX_LEN=${MAX_LEN:-16384}
export GPU_MEM=${GPU_MEM:-0.92}
export NO_THINKING=${NO_THINKING:-1}                # 1: disable Qwen3-style <think> blocks
# Thinking mode. Every result so far has it off (NO_THINKING=1, greedy decoding). scripts/think.sh (DESIGN 13.23)
# repeats 2r / 5cx / 2 with it ON for the models that have the switch; these settings apply there and nowhere else.
# They are the Qwen3 model card's for thinking mode, which advises against greedy decoding in that mode.
export THINK_TEMPERATURE=${THINK_TEMPERATURE:-0.6}
export THINK_TOP_P=${THINK_TOP_P:-0.95}
export THINK_TOP_K=${THINK_TOP_K:-20}
export THINK_MAX_TOKENS=${THINK_MAX_TOKENS:-4096}   # thoughts + reply of one model call (the other runs: 768, no thoughts)
export THINK_SEED=${THINK_SEED:-0}
export WORKERS=${WORKERS:-32}                       # concurrent episodes
export TOPK=${TOPK:-5}                              # passages per search (Search-R1 standard: 3)
export JUDGE_CANDIDATES=${JUDGE_CANDIDATES:-4}      # candidate source passages judged per fact at selection
export FREE_WRITES=${FREE_WRITES:-}                 # 1 = kb_add / note_add do not use up the tool budget
export WIKI18_DIR=${WIKI18_DIR:-$WORK/wiki18}       # Search-R1 corpus + E5 index (scripts/get_wiki18.py)
TAG=${TAG:-$(basename "$SERVED_NAME" | tr '[:upper:]' '[:lower:]')}
export TAG

# vLLM's FlashInfer sampler needs ninja/nvcc, which slim images lack: the server dies at startup.
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
