#!/usr/bin/env bash
# Does 4u (kbgap/prompts.py) beat the instructions on questions the pilot never touched? One job on top of the
# finished runs (scripts/remind.sh, scripts/fill.sh); finished episodes are skipped, so an interrupted job
# continues with the same command.
# Usage:  bash scripts/verify4u.sh          (override the settings below with env vars)
#
#   Held-out questions, per model: the first VERIFY_N (300) questions of its train-only-KB selection in each
#   category (the questions 2, 2r and 2ra ran on), minus every question that ran under 4, 4u or 4p for ANY
#   model in the pilot (scripts/fill.sh), minus the questions that have no 2r episode. The pilot list is
#   written once, at the first run (runs/verify4u/pilot_qids.json), and read again by every later run, so the
#   episodes of this job never turn a held-out question into a pilot one. The list of each model goes to
#   runs/<model>-w18/trainkb/heldout_verify.json; the report reads that file and nothing else.
#
#   Conditions, every model: 4u (the method), 4un (4u without "Answer only from facts that are in the KB.",
#   a sentence that 2r and 4p do not have), 4p (the same searches, the passages handed back). 2r ran before.
#   If time is left: EXTRA_CONDS (4) on EXTRA_MODELS (Qwen3-32B, Qwen3-14B).
#
#   0  pilot questions (written once), held-out lists and 2r coverage per model: no model call
#   1  retriever server (index loaded once)
#   2  held-out episodes, model by model, the main model first
#   3  only if the time left covers the estimate: EXTRA_CONDS on EXTRA_MODELS
#   4  semantic scores of the new episodes (main model as the one judge)
#   5  conversations, then the report: runs/<model>-w18/trainkb/summary_verify.md, runs/verify4u_summary.md
#
#   Time: VERIFY_BUDGET_MIN (330) minutes from the start of this script. No episode starts after
#   VERIFY_BUDGET_MIN - VERIFY_RESERVE_MIN (15) minutes, so the judge and the report always get their turn;
#   what was not started is run by the same command later.
#
#   The rule, written in DESIGN.md (section 12) before the run; the report applies it:
#     A  4u - 2r > 0 in at least 5/6 of the cells model x NA / NB / NN
#     B  4u - 2r >= -3.0 pp on NP for every model (no harm where nothing is missing)
#     C  4un - 4p > 0 on the whole KB in at least 3/4 of the models
#     PASS = A and B and C
# REPORT_ONLY=1 prints the report again without running anything. NO_SHOW=1 leaves out the conversations.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
V_LOG="$LOG_DIR/verify4u_$(date +%m%d_%H%M).log"
exec > >(tee -a "$V_LOG") 2>&1
T_START=$(date +%s)

MAIN_MODEL=${MAIN_MODEL:-Qwen/Qwen3-32B}
OTHER_MODELS=${OTHER_MODELS-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4"}
EXTRA_MODELS=${EXTRA_MODELS-"Qwen/Qwen3-32B Qwen/Qwen3-14B"}
EXTRA_CONDS=${EXTRA_CONDS-4}
W18_DATA=${W18_DATA:-$KBGAP_ROOT/data_wiki18}
BASE_DATA=${BASE_DATA:-$KBGAP_ROOT/data}
TK_DATA=${TK_DATA:-$KBGAP_ROOT/data_wiki18_trainkb}
VERIFY_N=${VERIFY_N:-300}
VERIFY_CONDS=${VERIFY_CONDS:-4u,4un,4p}
VERIFY_BUDGET_MIN=${VERIFY_BUDGET_MIN:-330}
VERIFY_RESERVE_MIN=${VERIFY_RESERVE_MIN:-15}
MIN_HELDOUT=${MIN_HELDOUT:-100}
VERIFY_MIN_STAGE_MIN=${VERIFY_MIN_STAGE_MIN:-10}   # a model's stage is not started with less time than this left
SEED=${SEED:-0}
export TOPK=${RQ_TOPK:-3} FREE_WRITES=1 JUDGE_CANDIDATES=${RQ_JUDGE_CANDIDATES:-6}
RESULTS=()
# shellcheck disable=SC1091
source scripts/lib_rq.sh

MAIN_TAG=$(tag_of "$MAIN_MODEL")
TK_POOL="$RUNS_DIR/$MAIN_TAG/trainkb/selection.jsonl"
V_DIR="$RUNS_DIR/verify4u"
PILOT="$V_DIR/pilot_qids.json"
HELD=heldout_verify.json
DEADLINE=$(( T_START + (VERIFY_BUDGET_MIN - VERIFY_RESERVE_MIN) * 60 ))
left_min () { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
conds_all () { echo "NP:$1;NA:$1;NB:$1;NN:$1"; }

if [ ! -s "$TK_DATA/instances.jsonl" ] || [ ! -s "$TK_DATA/trainkb.jsonl" ]; then
  echo "[verify] no $TK_DATA: run scripts/remind.sh first (it builds the train-only KB)"; exit 1
fi
if [ ! -s "$TK_POOL" ]; then echo "[verify] no train-only-KB run for $MAIN_TAG ($TK_POOL): run scripts/remind.sh first"; exit 1; fi
"$PY" -c "import faiss, ahocorasick, ijson" 2>/dev/null || "$PY" -m pip install -q faiss-cpu pyahocorasick ijson \
    || uv pip install --python "$PY" faiss-cpu pyahocorasick ijson || echo "[verify] could not install faiss-cpu / pyahocorasick / ijson"
echo "[verify] prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   conditions: $VERIFY_CONDS   extra: ${EXTRA_CONDS:-none} on ${EXTRA_MODELS:-none}"
echo "[verify] main: $MAIN_TAG   others: ${OTHER_MODELS:-none}   budget: $VERIFY_BUDGET_MIN min (no episode starts after $(( VERIFY_BUDGET_MIN - VERIFY_RESERVE_MIN )) min)"

freeze_pilot () {   # the questions that ran under 4 / 4u / 4p before this job, for any model: written once
  mkdir -p "$V_DIR"
  if [ -s "$PILOT" ]; then
    echo "[verify] pilot questions: $PILOT (written at the first run, read again)"
    "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('[verify]', len(d['qids']), 'pilot questions from', ', '.join(f'{k} {v}' for k, v in d['per_run'].items()))" "$PILOT"
    return 0
  fi
  "$PY" - "$RUNS_DIR" "$PILOT" <<'PY'
import glob, json, os, sys
runs, out = sys.argv[1], sys.argv[2]
qids, per = set(), {}
for p in sorted(glob.glob(os.path.join(runs, "*", "trainkb", "episodes.jsonl"))):
    n = set()
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                if e.get("condition") in ("4", "4u", "4p"):
                    n.add(e["qid"])
    if n:
        per[os.path.basename(os.path.dirname(os.path.dirname(p)))] = len(n)
    qids |= n
if not qids:
    raise SystemExit("[verify] no episode under 4, 4u or 4p anywhere: run scripts/fill.sh (the pilot) first")
with open(out, "w", encoding="utf-8") as f:
    json.dump({"qids": sorted(qids), "per_run": per, "conditions": ["4", "4u", "4p"]}, f, indent=1)
print(f"[verify] {len(qids)} pilot questions from " + ", ".join(f"{k} {v}" for k, v in per.items()) + f" -> {out}")
PY
}

plan () {   # model: held-out list and 2r coverage, no model call. 0 = run it, else skip it
  local m=$1 t out pool=()
  t=$(tag_of "$m"); out="$RUNS_DIR/$t/trainkb"
  if [ ! -s "$out/selection.jsonl" ]; then echo "[verify] $t: no train-only-KB run"; return 1; fi
  if [ "$t" != "$MAIN_TAG" ]; then pool=(--pool-from "$TK_POOL"); fi
  "$PY" scripts/run_trainkb.py --data-dir "$TK_DATA" --ref-data-dir "$W18_DATA" --out "$out" --model "$m" \
      --n "$VERIFY_N" --seed "$SEED" --cats NP,NA,NB,NN --topk "$TOPK" --judge-candidates "$JUDGE_CANDIDATES" \
      --existing-only --exclude-qids "$PILOT" --require-cond 2r --heldout-out "$out/$HELD" \
      --plan-only --min-heldout "$MIN_HELDOUT" ${pool[@]+"${pool[@]}"} 2>&1 \
    | grep --line-buffered -E "^\[(select|heldout|error)\]|Traceback|Error"
  return "${PIPESTATUS[0]}"
}

held_run () {   # model conditions: episodes on the model's held-out list
  local m=$1 c=$2 t pool=""
  t=$(tag_of "$m")
  if [ "$t" != "$MAIN_TAG" ]; then pool="$TK_POOL"; fi
  run "$m" trainkb DATA_DIR="$TK_DATA" REF_DATA="$W18_DATA" N="$VERIFY_N" SEED="$SEED" TRAINKB_CATS=NP,NA,NB,NN \
      TRAINKB_CONDS="$(conds_all "$c")" TRAINKB_POOL_FROM="$pool" \
      TRAINKB_EXTRA="--existing-only --exclude-qids $PILOT --require-cond 2r --heldout-out $RUNS_DIR/$t/trainkb/$HELD --deadline $DEADLINE"
}

MODELS=("$MAIN_MODEL"); for m in $OTHER_MODELS; do MODELS+=("$m"); done
OK=()
if [ -z "${REPORT_ONLY:-}" ]; then
  stage "0 pilot questions" freeze_pilot
  if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then printf '%s\n' "${RESULTS[@]}"; exit 1; fi
  stage "1 retriever server" start_retriever
  if [ "${RESULTS[-1]%% *}" = "FAILED" ]; then echo "[verify] the retriever did not start"; printf '%s\n' "${RESULTS[@]}"; exit 1; fi
  for m in "${MODELS[@]}"; do
    t=$(tag_of "$m")
    echo "[verify] $t: held-out questions"
    if plan "$m"; then OK+=("$m"); else
      RESULTS+=("SKIPPED $t: no held-out list with at least $MIN_HELDOUT questions per category that have 2r")
      echo "[verify] $t: skipped"
      if [ "$t" = "$MAIN_TAG" ]; then echo "[verify] the main model has no held-out list: nothing to verify"; printf '%s\n' "${RESULTS[@]}"; exit 1; fi
    fi
  done
  for m in ${OK[@]+"${OK[@]}"}; do
    t=$(tag_of "$m")
    if [ "$(left_min)" -lt "$VERIFY_MIN_STAGE_MIN" ]; then RESULTS+=("SKIPPED $t: $VERIFY_CONDS (time budget used up)"); continue; fi
    stage "2 $t: held-out, $VERIFY_CONDS" held_run "$m" "$VERIFY_CONDS"
  done
  if [ -n "$EXTRA_CONDS" ]; then
    for m in $EXTRA_MODELS; do
      t=$(tag_of "$m")
      case " ${OK[*]+${OK[*]}} " in *" $m "*) ;; *) continue;; esac
      est=25; case "$m" in *32B*|*32b*) est=35;; esac
      if [ "$(left_min)" -lt "$est" ]; then
        RESULTS+=("SKIPPED $t: $EXTRA_CONDS (needs about $est min, $(left_min) left before the reserve)"); continue
      fi
      stage "3 $t: held-out, $EXTRA_CONDS (time left)" held_run "$m" "$EXTRA_CONDS"
    done
  fi
  DIRS=""
  for m in ${OK[@]+"${OK[@]}"}; do t=$(tag_of "$m"); [ -s "$RUNS_DIR/$t/trainkb/episodes.jsonl" ] && DIRS="$DIRS $RUNS_DIR/$t/trainkb"; done
  if [ -z "${NO_RESCORE:-}" ] && [ -n "$DIRS" ]; then
    stage "4 semantic scores (judge: $MAIN_MODEL)" run "$MAIN_MODEL" rescore RESCORE_DIRS="${DIRS# }"
  fi
else
  for m in "${MODELS[@]}"; do t=$(tag_of "$m"); [ -s "$RUNS_DIR/$t/trainkb/$HELD" ] && OK+=("$m"); done
fi
RUN_DIRS=""
for m in ${OK[@]+"${OK[@]}"}; do RUN_DIRS="$RUN_DIRS $RUNS_DIR/$(tag_of "$m")"; done

show () {   # condition category [wrong]
  "$PY" scripts/show.py "$RUNS_DIR/$MAIN_TAG/trainkb" --condition "$1" --variant "$2" --limit 1 \
      --chars "${SHOW_CHARS:-400}" ${3:+--wrong} || true
}
if [ -z "${NO_SHOW:-}" ]; then
  echo; echo "################ [verify] CONVERSATIONS ($MAIN_TAG): 4un NA, 4un NN wrong, 4un NB wrong"
  show 4un NA
  show 4un NN wrong
  show 4un NB wrong
fi

echo; echo "################ [verify] REPORT"
# shellcheck disable=SC2086
"$PY" scripts/fill_report.py $RUN_DIRS --conds "2r,4p,4un,4u,${EXTRA_CONDS:+$EXTRA_CONDS}" --method 4u --baseline 2r \
    --rule direction --heldout "$HELD" --page-name summary_verify.md \
    --trainkb-data-dir "$TK_DATA" --out "$RUNS_DIR/verify4u_summary.md" || echo "[verify] fill_report.py failed"
echo; echo "################ [verify] STAGES"
printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
el=$(( $(date +%s) - T_START ))
echo "[verify] this script ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour, start-up of the container not included)"
echo "[verify] done. log: $V_LOG   per model: runs/<model>-w18/trainkb/summary_verify.md   across models: $RUNS_DIR/verify4u_summary.md"
