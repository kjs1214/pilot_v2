#!/usr/bin/env bash
# "Go back to the KB" without knowing the moment, and on the KB whose gaps were not made by us. One job on
# top of the finished runs (scripts/extend.sh does the work; finished episodes are skipped, so an
# interrupted job continues with the same command).
# Usage:  bash scripts/remind.sh
#
#   A  Constructed first-hop gap A, the questions of the main runs:
#        2ra  the sentence of 2r appended to EVERY search and read result (the run knows nothing about
#             the question; 2rt had to know which result shows the bridge)
#        2ka  the sentence of 2k appended the same way (what the KB covers, as the comparison)
#   B  Train-only KB (no dev fact in it, nothing deleted), now all four categories:
#        NA  first-hop fact missing, second there : 2rt, 2ra          (2 and 2r have run)
#        NN  both missing (going back is useless)  : 2ra               (2 and 2r have run)
#        NP  nothing missing                       : 2r, 2ra           (2 has run)
#        NB  first there, second missing           : 2, 2r, 2ra        (new category: selected here)
#      With all four categories under 2, 2r and 2ra, the report puts them together weighted by how often
#      each occurs ("the KB as a whole"): the effect of the sentence when nobody knows where the gaps are.
#   Second judge on the new episodes, as in scripts/control.sh.
# Reports: summary_cause.md section 7b, runs/cause_summary.md; summary_trainkb.md sections 3 and 5,
# runs/trainkb_summary.md (last table); runs/judge_agreement.md.
set -uo pipefail
cd "$(dirname "$0")/.."
export CAUSE_CONDS=${CAUSE_CONDS:-2ra,2ka}
export CAUSE_VARIANTS=${CAUSE_VARIANTS:-A}
export TRAINKB_CATS=${TRAINKB_CATS:-NP,NA,NB,NN}
export TRAINKB_CONDS=${TRAINKB_CONDS:-"NP:2r,2ra;NA:2rt,2ra;NB:2,2r,2ra;NN:2ra"}
export CAUSE_BRIEF=${CAUSE_BRIEF-1}        # the log keeps to the tables this job adds; full reports are on disk
export SHOW_CONDS=${SHOW_CONDS-2ra}
export SHOW_TK_CONDS=${SHOW_TK_CONDS-2rt,2ra}
export ALT_JUDGE=${ALT_JUDGE-microsoft/phi-4}
exec bash scripts/extend.sh
