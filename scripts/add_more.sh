#!/usr/bin/env bash
# The runs that pin down the problem definition, added to the finished Search-R1-environment runs.
# Same questions; only new episodes run.  Usage:  bash scripts/add_more.sh
#
#   main model (Qwen3-32B)
#     R+  s0v  (told to check each fact, no record: RQ1 control)   0s (nothing missing: KB use without a gap)
#     R-  s0v
#   other models
#     R+  s0v, 0s
#     R-  s0, 2, 3, 2r, s0v   (does the recoverability trade-off hold beyond one model?)
#   reports: behavior.py and rq_checks.py per model
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
NIGHT_LOG="$LOG_DIR/add_more_$(date +%m%d_%H%M).log"
exec > >(tee -a "$NIGHT_LOG") 2>&1

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS:-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
N_CAND=${N_CAND:-1500}
MAIN_RPLUS=${MAIN_RPLUS:-s0v,0s}
MAIN_RMINUS=${MAIN_RMINUS:-s0v}
OTHER_RPLUS=${OTHER_RPLUS:-s0v,0s}
OTHER_RMINUS=${OTHER_RMINUS:-s0,2,3,2r,s0v}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

if [ ! -s "$W18_DATA/instances.jsonl" ]; then echo "[add] no $W18_DATA: run scripts/night_rq.sh first"; exit 1; fi
MAIN_TAG=$(tag_of "$MAIN_MODEL")
POOL="$RUNS_DIR/$MAIN_TAG/pilot/selection.jsonl"
[ -s "$POOL" ] || { echo "[add] no finished run for $MAIN_TAG: run scripts/night_rq.sh first"; exit 1; }
"$PY" -c "import faiss" 2>/dev/null || "$PY" -m pip install -q faiss-cpu pyahocorasick
stage "1 retriever server" start_retriever
if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then echo "[add] the retriever did not start"; printf '%s\n' "${RESULTS[@]}"; exit 1; fi

[ -n "$MAIN_RPLUS" ]  && stage "2 $MAIN_TAG: $MAIN_RPLUS (R+)"  run "$MAIN_MODEL" pilot CONDITIONS="$MAIN_RPLUS"
[ -n "$MAIN_RMINUS" ] && stage "3 $MAIN_TAG: $MAIN_RMINUS (R-)" run "$MAIN_MODEL" pilot CONDITIONS="$MAIN_RMINUS" RMODES="R-"
for m in $OTHER_MODELS; do
  t=$(tag_of "$m")
  [ -s "$RUNS_DIR/$t/pilot/selection.jsonl" ] || { echo "[add] skip $t: no finished run"; continue; }
  [ -n "$OTHER_RPLUS" ]  && stage "4 $t: $OTHER_RPLUS (R+)"  run "$m" pilot CONDITIONS="$OTHER_RPLUS" POOL_FROM="$POOL"
  [ -n "$OTHER_RMINUS" ] && stage "5 $t: $OTHER_RMINUS (R-)" run "$m" pilot CONDITIONS="$OTHER_RMINUS" RMODES="R-" POOL_FROM="$POOL"
done

echo; echo "################ [night] REPORT"
for m in $MAIN_MODEL $OTHER_MODELS; do
  t=$(tag_of "$m")
  d="$RUNS_DIR/$t/pilot"
  [ -s "$d/episodes.jsonl" ] || continue
  echo; echo "==================== $t ===================="
  rep=""; [ -s "$RUNS_DIR/$t/repeat/episodes.jsonl" ] && rep="--repeat-dir $RUNS_DIR/$t/repeat"
  # shellcheck disable=SC2086
  "$PY" scripts/behavior.py "$d" $rep || true
  "$PY" scripts/rq_checks.py "$d" || true
done
echo; echo "################ [night] STAGES"
printf '%s\n' "${RESULTS[@]}"
echo "[add] done. log: $NIGHT_LOG   per model: runs/<model>-w18/pilot/summary_rq.md, summary_rq_checks.md"
