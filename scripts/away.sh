#!/usr/bin/env bash
# One command, three jobs, one after the other: start it and leave. No new method and no prompt change (v5.17).
# Usage:  bash scripts/away.sh            (override the settings below with env vars)
#
#   S  scripts/scope.sh      DESIGN 13.20    the plain agent (2) and the left-out questions        about 7 h
#   T  scripts/think.sh      DESIGN 13.23 T  2r, 5cx and 2 with the Qwen3 models' thinking ON       about 4-6 h
#   P  scripts/public571.sh  DESIGN 13.23 P  the published methods on the 571 questions of 13.13    about 15-20 h
#
#   AW_PARTS (STP): which parts, in that order (e.g. AW_PARTS=SP leaves thinking out, AW_PARTS=P runs one part).
#   Each part is its own script with its own settings, time budget, log and report, and skips what is finished, so
#   the same command continues an interrupted job. A part that fails or stops does not keep the next one from
#   running. Each part's settings are read from the environment as if it were started alone (scripts/env.sh for
#   thinking mode: THINK_*; TH_MODELS, TH_BUDGET_MIN; P_METHODS, P_BUDGET_MIN; SC_PARTS, ...).
#   At the end: the reading sections of the three reports, one after the other (runs/scope_summary.md,
#   runs/think_summary.md, runs/public_summary.md).
#   REPORT_ONLY=1: every part prints its report again (no model call). MOCK_LLM=1: a CPU pipeline check.
#   Do not use DRY=1 on the server, and do not git pull in this folder while the job runs.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LOG_DIR"
A_LOG="$LOG_DIR/away_$(date +%m%d_%H%M).log"
exec > >(tee -a "$A_LOG") 2>&1
T_START=$(date +%s)
AW_PARTS=${AW_PARTS:-STP}
RESULTS=()

case "$AW_PARTS" in
  *[!SPT]*|"") echo "[away] AW_PARTS=$AW_PARTS: use the letters S, T and P only"; exit 1;;
esac
if [ -n "${DRY:-}" ] && [ -z "${MOCK_LLM:-}" ]; then echo "[away] DRY=1 is not for this job (it rewrites question lists): unset it"; exit 1; fi

name_of () { case "$1" in S) echo "scope.sh (13.20)";; T) echo "think.sh (13.23 T: thinking on)";; P) echo "public571.sh (13.23 P: published methods)";; esac; }
script_of () { case "$1" in S) echo scripts/scope.sh;; T) echo scripts/think.sh;; P) echo scripts/public571.sh;; esac; }

echo "[away] parts, in this order: $(echo "$AW_PARTS" | sed 's/./& /g')  prompts: $(grep -m1 -o 'PROMPT_VERSION = "[^"]*"' kbgap/prompts.py)   log: $A_LOG"
for (( i = 0; i < ${#AW_PARTS}; i++ )); do
  p=${AW_PARTS:$i:1}
  t0=$SECONDS
  echo; echo "################################ [away] START  $p  $(name_of "$p")   ($(date '+%m-%d %H:%M'))"
  bash "$(script_of "$p")"; rc=$?
  mins=$(( (SECONDS - t0) / 60 ))
  if [ "$rc" = 0 ]; then RESULTS+=("ended   $mins min  $p  $(name_of "$p")")
  else RESULTS+=("EXIT $rc  $mins min  $p  $(name_of "$p")   (its own STAGES lines above say where)"); fi
  echo "################################ [away] END    $p  -> ${RESULTS[-1]}"
done

tail_of () {   # file: from its last heading that names the reading, to the end
  local f=$1 n
  [ -s "$f" ] || { echo "(no $f)"; return; }
  n=$(grep -n -E "^## .*([Rr]eading)" "$f" | tail -n 1 | cut -d: -f1)
  if [ -n "$n" ]; then tail -n "+$n" "$f"; else tail -n 25 "$f"; fi
}

echo; echo "################################ [away] THE READINGS (send this part)"
for (( i = 0; i < ${#AW_PARTS}; i++ )); do
  case ${AW_PARTS:$i:1} in
    S) echo; echo "======== runs/scope_summary.md (13.20)"; tail_of "$RUNS_DIR/scope_summary.md";;
    T) echo; echo "======== runs/think_summary.md (13.23 T)"; tail_of "$RUNS_DIR/think_summary.md";;
    P) echo; echo "======== runs/public_summary.md (13.23 P)"; tail_of "$RUNS_DIR/public_summary.md";;
  esac
done
echo; echo "################################ [away] PARTS"
printf '%s\n' "${RESULTS[@]+"${RESULTS[@]}"}"
el=$(( $(date +%s) - T_START ))
echo "[away] the whole job ran $(( el / 60 )) min (about $(awk -v s="$el" 'BEGIN { printf "%.1f", s / 3600 * 1.85 }') credits at 1.85 per hour)"
echo "[away] log: $A_LOG   reports: $RUNS_DIR/scope_summary.md, think_summary.md, public_summary.md"
