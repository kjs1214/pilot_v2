"""Report of scripts/generic.sh (DESIGN 13.17): 5c with nothing written for one dataset's relations (5cx).

python scripts/generic_report.py runs/<model>-w18 ... --mq-data-dir data_metaqa [--out runs/generic_summary.md]

2Wiki: the 571 held-out questions of 13.13 (seen before by 2r, 5c and the conditions of 13.15; 5cx is new on them).
MetaQA: dev questions (per category the first of the seed-7 order; 13.14's weights). The dev part decides nothing
about 13.14: it says whether a pre-registered run of 5cx on unused test questions is worth making.
"""
import argparse
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import baselines_report as BR  # noqa: E402
import defence_report as DR  # noqa: E402
import heldout_report as HR  # noqa: E402
import metaqa_report as MR  # noqa: E402

GAPS = HR.GAPS
RULE_GAP = 3.0
WIKI_CONDS = ("2r", "5c", "5cx")
WIKI = (
    ("stands", "5cx − 2r", "5cx", "2r", "the gain over 2r is there without the dataset-specific parts",
     "no gain over 2r is shown without the dataset-specific parts", "without them 5c is below 2r"),
    ("parts", "5cx − 5c", "5cx", "5c", "5c does better without the dataset-specific parts",
     "no contribution of the dataset-specific parts is shown on 2Wiki",
     "the dataset-specific parts add to 5c on 2Wiki (its gain there includes them)"),
)
MQ = (
    ("form", "5cx − 5c", "5cx", "5c", "the form of the fill was part of 5c's MetaQA result (5cx does better on dev)",
     "no effect of the form of the fill is shown on MetaQA dev", "5cx does worse than 5c on MetaQA dev"),
    ("go", "5cx − 2r", "5cx", "2r", "5cx is above 2r on MetaQA dev: a pre-registered run on unused test questions is worth making",
     "5cx is not shown above 2r on MetaQA dev: no test run; MetaQA stays a limit", "5cx is below 2r on MetaQA dev: no test run"),
)
MQ_CONTEXT = (("5c − 2r (13.14 on test: -2.7)", "5c", "2r"),)


def read_cell(eps):
    """Of the fill searches whose reader was asked, the share that gave a value; and searches per fill."""
    tries = [t for e in eps for f in (e.get("fills") or []) for t in f.get("tries") or [] if t.get("verdict") != "no_passages"]
    fills = [f for e in eps for f in (e.get("fills") or []) if f.get("tries")]
    if not tries:
        return "—"
    gave = sum(t.get("value") is not None for t in tries)
    return f"{100 * gave / len(tries):.0f}% ({len(tries)}), {sum(len(f['tries']) for f in fills) / len(fills):.2f} / fill"


def fills_table(models, conds, L):
    L += ["", "### The fill step (gap questions; observations)", "",
          "Reader gave a value: of the fill searches that returned passages, the share where the reader named a value "
          "(right or wrong), with searches per searched fill. KB answered: slots answered by the KB, % of all slots.", "",
          "| model | cond | reader gave a value | KB answered | no answer |", "|---|---|---|---|---|"]
    for tag, recs, keys in models:
        for c in conds:
            eps = DR.gap_eps(recs, keys, c)
            if not eps or c == "2r":
                continue
            slots = [s for e in eps for s in (e.get("chain") or [])]
            kb = DR.pct([s.get("status") == "exists" for s in slots])
            L.append(f"| {tag} | {c} | {read_cell(eps)} | {kb} | {DR.ended_cell(recs, keys, (c,))} |")


def by_relation(models, L):
    L += ["", "### By what the question asks (MetaQA dev gap questions, mean over the models; observations)", "",
          "| second relation | questions | 2r | 5c | 5cx | 5cx − 5c | 5cx − 2r |", "|---|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for _, recs, keys in models:
        for k, c in keys.items():
            if c in GAPS and all((k, x) in recs for x in WIKI_CONDS):
                q = recs[(k, "5c")].get("qtype") or "?"
                groups[q.split(">")[-1]].append(tuple(recs[(k, x)]["score"] for x in WIKI_CONDS))
    n_models = max(len(models), 1)
    for g, xs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        m = [100 * sum(x[i] for x in xs) / len(xs) for i in range(3)]
        L.append(f"| {g} | {len(xs) // n_models} | {m[0]:.1f} | {m[1]:.1f} | {m[2]:.1f} | {m[2] - m[1]:+.1f} | {m[2] - m[0]:+.1f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--wiki-sub", default="trainkb_heldout")
    ap.add_argument("--wiki-list", default="heldout_list.json")
    ap.add_argument("--mq-sub", default="metaqa_dev")
    ap.add_argument("--mq-list", default="metaqa_list.json")
    ap.add_argument("--mq-data-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    n_all = len(a.run_dirs)

    L = ["# 5c with nothing written for one dataset's relations (DESIGN 13.17)", "",
         "Semantic judge scores (%). 5cx = 5c (same prompt and tool) whose fill step (1) matches a relation the agent "
         "writes to the KB's by its name only (no paraphrase table), (2) searches \"subject relation\" and the subject "
         "alone (no question sentence per relation), (3) asks the reader for the ? of the fact wanted, not for \"the "
         "<relation> of <subject>\". *gaps* = NA, NB, NN; *whole KB* = all four categories.", ""]

    def wiki_acc(models, L):
        fills_table(models, ("5c", "5cx"), L)
        L += ["", "### Accuracy per model and category (2Wiki held-out questions)", ""]
        for tag, recs, keys in models:
            BR.model_table(tag, recs, keys, WIKI_CONDS, L)
            L.append("")

    wiki = DR.models_of(a.run_dirs, a.wiki_sub, a.wiki_list)
    res_w = DR.section("1. 2Wiki: the 571 held-out questions of 13.13 (5cx is new on them)", wiki, WIKI, (),
                       BR.W_GAP, BR.W_ALL, set(WIKI_CONDS), n_all, L, wiki_acc)
    rows = DR.rows_with(wiki, "5cx", "2r")
    whole = BR.pooled(rows, "5cx", "2r", BR.W_ALL) if rows else None

    res_m = {}
    if a.mq_data_dir and os.path.exists(os.path.join(a.mq_data_dir, "metaqa_stats.json")):
        w_all, w_gap, _ = MR.weights_of(a.mq_data_dir)

        def mq_acc(models, L):
            fills_table(models, ("5c", "5cx"), L)
            by_relation(models, L)
            L += ["", "### Accuracy per model and category (MetaQA dev questions)", ""]
            for tag, recs, keys in models:
                MR.acc_table(tag, recs, keys, WIKI_CONDS, w_all, w_gap, L)
                L.append("")

        mq = DR.models_of(a.run_dirs, a.mq_sub, a.mq_list)
        res_m = DR.section("2. MetaQA 2-hop: dev questions (a look at the cause, not a verdict)", mq, MQ, MQ_CONTEXT,
                           w_gap, w_all, set(WIKI_CONDS), n_all, L, mq_acc)

    L = [x.replace("reading (DESIGN 13.15)", "reading (DESIGN 13.17)") for x in L]
    L += ["## Readings (DESIGN 13.17, fixed before the run)", "",
          "Means over the models on the gap questions; a 95% interval above 0 says the first sentence of a row, one "
          "covering 0 the second, one below 0 the third. 2Wiki: 5c stands without the dataset-specific parts if "
          f"5cx − 2r is at least +{RULE_GAP:.1f} pp on the gaps with its interval above 0 and is not below 0 on the "
          "whole KB (the rule of 13.13, on questions seen before: a check, not a new verdict). The MetaQA dev rows "
          "do not change the verdict of 13.14.", ""]
    for name, res in (("2Wiki", res_w), ("MetaQA dev", res_m)):
        for key, (p, n, label, text) in res.items():
            L.append(f"- {name}, {label}: " + (f"{p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}] — {text}." if p else text + "."))
    p = res_w.get("stands", (None,))[0]
    if p and whole:
        ok = p[0] >= RULE_GAP and p[1] > 0 and whole[0] >= 0
        L.append(f"- 2Wiki rule: gaps {p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}], whole KB {whole[0]:+.1f} "
                 f"[{whole[1]:+.1f}, {whole[2]:+.1f}]: 5c " + ("stands" if ok else "is not shown to stand")
                 + " without the dataset-specific parts"
                 + ("" if n_all == res_w["stands"][1] else f" (provisional: {res_w['stands'][1]} of {n_all} models)") + ".")
    return HR.write(L, a.out)


if __name__ == "__main__":
    main()
