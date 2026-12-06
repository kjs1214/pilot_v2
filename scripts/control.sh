#!/usr/bin/env bash
# Controls for "go back to the KB", in one job on top of the finished runs (scripts/extend.sh does the
# work; finished episodes are skipped, so an interrupted job continues with the same command).
# Usage:  bash scripts/control.sh
#
#   Main runs (constructed first-hop gaps A and C, same questions as before), new conditions:
#     2s   condition 2 + "stay with the passages": the same kind of sentence as 2r, but the next step
#          it names is a passage search. 2r - 2s = what going to the KB adds over "take one more step".
#     2r2  2r in other words          2k2  2k in other words
#     2n   a rule without "KB first" and without "then the passages"      0n  the same rule, nothing missing
#   Train-only KB: 2s for NA (the KB has the next fact) and NN (it has nothing), next to 2 and 2r.
#   Second judge: every semantic score is computed again by another model (semantic_alt.jsonl).
# Reports: summary_cause.md (sections 3, 5, 6), summary_trainkb.md (section 3), runs/trainkb_summary.md,
#          runs/judge_agreement.md.
set -uo pipefail
cd "$(dirname "$0")/.."
export CAUSE_CONDS=${CAUSE_CONDS:-2s,2r2,2k2,2n,0n}
export TRAINKB_CONDS=${TRAINKB_CONDS:-"NP:2;NA:2,2r,2s;NN:2,2r,2s"}
export ALT_JUDGE=${ALT_JUDGE-microsoft/phi-4}
exec bash scripts/extend.sh
