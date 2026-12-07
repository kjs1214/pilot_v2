#!/usr/bin/env bash
# What in the passage detour keeps the agent from the KB? One job on top of the finished runs, on the
# questions of the main runs, first-hop gap A only (scripts/extend.sh does the work; finished episodes are
# skipped, so an interrupted job continues with the same command).
# Usage:  bash scripts/detour.sh
#
#   Prefilled two-move states, each one change away from a condition that has run (X: first-hop subject):
#     0e   nothing missing: KB lookup of X (a hit), then a search for the same fact whose results do not
#          mention the bridge                          (0h with a search that shows nothing)
#     0o   nothing missing: the two moves of 0h in the other order (the search, then the KB hit)
#     2o   gap: the two moves of 2f in the other order (the search, then the KB miss)
#     -> the tool used last is the KB in 0p 0o 2o and a search in 0h 0e 2f; the bridge came from the KB
#        only in 0p 0e and from a passage only in 2f 2o, so "keeps the last tool" and "continues in the
#        source that gave the bridge" predict opposite results for 0e and 2o.
#   Notes at the moment (the agent's own moves, the rule of condition 2): one sentence is appended once,
#   as "Note: ...", to the first search or read result that shows the bridge.
#     2xt  "A passage above gives you a missing fact."          (the moment alone)
#     2kt  the sentence 2k has in its rules (what the KB covers)
#     2rt  the sentence 2r has in its rules (the next step)
#   Second judge on the new episodes (semantic_alt.jsonl), as in scripts/control.sh.
# Reports: summary_cause.md section 7 (the new conditions) and section 8 (detours the agent chose itself
# next to the prefilled ones; no new episodes), runs/cause_summary.md (section 7 for all models on one
# page, printed after the per-model reports), runs/judge_agreement.md. One conversation per new condition
# is printed before the reports.
set -uo pipefail
cd "$(dirname "$0")/.."
export CAUSE_CONDS=${CAUSE_CONDS:-0e,0o,2o,2xt,2kt,2rt}
export CAUSE_VARIANTS=${CAUSE_VARIANTS:-A}
export SKIP_TRAINKB=${SKIP_TRAINKB-1}
export SHOW_CONDS=${SHOW_CONDS-$CAUSE_CONDS}
export ALT_JUDGE=${ALT_JUDGE-microsoft/phi-4}
exec bash scripts/extend.sh
