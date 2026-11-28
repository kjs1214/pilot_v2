#!/usr/bin/env bash
# One-time setup on the VESSL volume (safe to re-run: finished steps are skipped).
#   bash scripts/setup_workspace.sh
# 1) Python venv at $WORK/venv with vLLM   (an existing venv that already has vLLM is reused)
# 2) this repo's Python packages
# 3) data: 2Wiki dev + train download, KB, passage corpus, BM25 index, deletion instances  (~1 GB, ~2 min)
# 4) CPU-only pipeline check with the scripted gold policy
# PREFETCH=1 also downloads $MODEL now, so the first GPU job does not spend its time downloading.
set -euo pipefail
cd "$(dirname "$0")/.."
W=${WORK:-$HOME}
echo "[setup] WORK=$W  repo=$(pwd)"

# 1) venv + vLLM
if [ ! -x "$W/venv/bin/python" ]; then
  if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install -q uv 2>/dev/null || pip install -q uv 2>/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  fi
  # use the image's Python if it is 3.10-3.12, otherwise let uv fetch a managed 3.12
  if python3 -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)' 2>/dev/null; then
    uv venv --python "$(command -v python3)" --seed "$W/venv"
  else
    uv venv --python 3.12 --seed "$W/venv"
  fi
fi
# shellcheck disable=SC1091
source "$W/venv/bin/activate"
python --version
if [ -z "${SKIP_VLLM:-}" ] && ! python -c "import vllm" 2>/dev/null; then
  if command -v uv >/dev/null 2>&1; then uv pip install vllm --torch-backend=auto || pip install vllm; else pip install vllm; fi
fi

# 2) packages of this repo
python -m pip install -q -r requirements.txt
python - <<'PY'
import importlib
for m in ["bm25s", "ijson", "openai", "huggingface_hub", "numpy"]:
    mod = importlib.import_module(m); print(f"[setup] {m} {getattr(mod, '__version__', '')}")
try:
    import vllm, torch
    print(f"[setup] vllm {vllm.__version__}  torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
except Exception as e:  # CPU workspace or SKIP_VLLM=1
    print(f"[setup] vllm not importable here ({type(e).__name__}); fine for CPU-only checks")
PY

# 3) data
source scripts/env.sh
if [ ! -s "$DATA_DIR/instances.jsonl" ]; then
  python scripts/prepare.py --data-dir "$DATA_DIR" ${PREPARE_ARGS:-}
else
  echo "[setup] data already prepared: $DATA_DIR"
fi

# 4) pipeline check without a model
NO_LOG_FILE=1 bash scripts/run_all.sh oracle

# optional: fetch the model weights now
if [ -n "${PREFETCH:-}" ]; then
  echo "[setup] downloading $MODEL"
  python -c "from huggingface_hub import snapshot_download; import sys; print(snapshot_download(sys.argv[1]))" "$MODEL"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "[setup] no GPU here (fine for setup)"
df -h "$W" | tail -1
echo "[setup] done. venv: $W/venv   data: $DATA_DIR"
