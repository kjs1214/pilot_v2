"""Report of scripts/defence.sh (DESIGN 13.15): what in 5c makes the difference, and is it more than decomposing the
question first? On the questions 13.13 used (2Wiki, train-only KB) and on MetaQA's test questions (13.14).

python scripts/defence_report.py runs/phi-4-w18 runs/qwen3-14b-w18 runs/qwen2.5-32b-instruct-w18 runs/qwen3-32b-w18 \
    --mq-data-dir data_metaqa --out runs/defence_summary.md

Records: <model>/trainkb_heldout (2Wiki; its heldout_list.json) and <model>/metaqa_test (MetaQA; metaqa_list.json).
Score: the semantic judge (scripts/rescore.py) where it ran, else exact match or the same KB entity. Weights: 2Wiki as
in the whole train-only KB, MetaQA by its prepared test questions (metaqa_stats.json). Means over the models on the
questions every model has both records for, with 95% intervals that resample those questions jointly within each
category (scripts/baselines_report.py pooled). The reading of each comparison is DESIGN 13.15's, fixed before the
run; none of them changes the verdicts of 13.13 or 13.14.
"""
import argparse
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import baselines_report as BR  # noqa: E402
import heldout_report as HR  # noqa: E402
import metaqa_report as MR  # noqa: E402

CATS, GAPS = BR.CATS, HR.GAPS
WIKI_CONDS = ("2r", "2d", "sa", "5c", "5cg", "5ck", "5cv")
MQ_CONDS = ("2r", "2d", "sa", "5c", "4ung")

# (key, label, x, y, what a 95% interval above 0 says, what one covering 0 says, what one below 0 says)
WIKI = (
    ("check", "5c − 5cg", "5c", "5cg", "refusing a guessed subject adds to 5c (the subject check contributes)",
     "no contribution of the subject check is shown", "the subject check costs accuracy"),
    ("kb", "5c − 5ck", "5c", "5ck", "the KB's answers add to 5c on gap questions",
     "no contribution of the KB's answers on gap questions is shown", "the KB's answers cost accuracy on gap questions"),
    ("verify", "5cv − 5c", "5cv", "5c", "checking every fill adds accuracy (a claim about 5c must mention it)",
     "no effect of checking every fill on accuracy is shown (admitting fills is not shown to limit 5c)",
     "checking every fill costs accuracy (admission trades answers for provenance)"),
    ("decomp", "5c − 2d", "5c", "2d", "5c is not explained by writing the sub-questions first",
     "no advantage of 5c over writing the sub-questions first is shown: the claim cannot go beyond decomposition",
     "writing the sub-questions first does better than 5c"),
    ("selfask", "5c − sa", "5c", "sa", "5c does better than Self-Ask-style search without a KB",
     "no difference from Self-Ask-style search is shown", "Self-Ask-style search does better than 5c"),
)
WIKI_CONTEXT = (("2d − 2r", "2d", "2r"), ("sa − 2r", "sa", "2r"), ("5cg − 2r", "5cg", "2r"), ("5ck − 2r", "5ck", "2r"),
                ("5cv − 2r", "5cv", "2r"))
MQ = (
    ("ceil", "4ung − 2r", "4ung", "2r", "naming the missing fact is a bottleneck on MetaQA too (the problem reproduces)",
     "no naming bottleneck is shown on MetaQA", "the names make MetaQA worse"),
    ("decomp", "5c − 2d", "5c", "2d", "5c is not explained by writing the sub-questions first (MetaQA)",
     "no advantage of 5c over writing the sub-questions first is shown on MetaQA",
     "writing the sub-questions first does better (MetaQA)"),
    ("selfask", "5c − sa", "5c", "sa", "5c does better than Self-Ask-style search without a KB (MetaQA)",
     "no difference from Self-Ask-style search is shown (MetaQA)", "Self-Ask-style search does better (MetaQA)"),
)
MQ_CONTEXT = (("4ung − 5c (naming ceiling still left)", "4ung", "5c"), ("2d − 2r", "2d", "2r"), ("sa − 2r", "sa", "2r"))


def models_of(run_dirs, sub, list_name):
    out = []
    for rd in run_dirs:
        tag = os.path.basename(os.path.normpath(rd))
        d = os.path.join(rd, sub)
        if os.path.exists(os.path.join(d, "selection.jsonl")):
            out.append((tag, HR.load(d), HR.held_keys(d, list_name)))
    return sorted(out, key=lambda m: m[0])


def rows_with(models, x, y):
    return [(r, k) for _, r, k in models if any((kk, x) in r and (kk, y) in r for kk in k)]


def reading(p, pos, zero, neg):
    if p is None:
        return "not run yet"
    return pos if p[1] > 0 else (neg if p[2] < 0 else zero)


def provisional(models, conds, n_models_all):
    nj = sum(not r["judged"] for _, recs, keys in models for (k, c), r in recs.items() if c in conds and k in keys)
    out = []
    if nj:
        out.append(f"{nj} records of these conditions are not judged yet")
    if len(models) < n_models_all:
        out.append(f"{len(models)} of {n_models_all} models have records")
    return out


def gap_eps(recs, keys, cond):
    return [recs[(k, cond)] for k, c in keys.items() if c in GAPS and (k, cond) in recs]


def pct(xs):
    return f"{100 * sum(xs) / len(xs):.0f}% ({len(xs)})" if xs else "—"


def plan_cell(eps):
    """2d: questions with a plan before the first tool call (mean items), and how many had to be told."""
    if not eps:
        return "—"
    plans = [e.get("plan_items") or 0 for e in eps]
    told = sum(bool(e.get("plan_nudged")) for e in eps)
    return f"{pct([p > 0 for p in plans])}, {sum(plans) / len(plans):.1f} items, told {100 * told / len(eps):.0f}%"


def followup_cell(eps):
    """sa: questions with at least one "Follow up:" line (mean lines)."""
    if not eps:
        return "—"
    fu = [e.get("followups") or 0 for e in eps]
    return f"{pct([f > 0 for f in fu])}, {sum(fu) / len(fu):.1f} lines"


def ended_cell(recs, keys, conds):
    """Share of gap questions whose episode did not end with an answer (tool budget, format errors, context)."""
    out = []
    for c in conds:
        eps = gap_eps(recs, keys, c)
        out.append(f"{100 * sum(e.get('finish') != 'answer' for e in eps) / len(eps):.0f}%" if eps else "—")
    return " · ".join(out)


def mechanism_wiki(models, L):
    L += ["", "### Mechanism (gap questions, per model; observations)", "",
          "5cg free: questions where a slot ran on a subject 5c would refuse. 5c refused: questions where 5c refused "
          "one. 5cv dropped: share of the fills that read a value and that the check then dropped. 2d plan: questions "
          "with a <plan> before the first tool call (mean items; told = the agent acted without one and was told "
          "once). sa follow-ups: questions with a \"Follow up:\" line (mean lines). No answer: episodes that ended "
          "on the tool budget, format errors or the context limit. Searches: per question, whole KB weighted.", "",
          "| model | 5cg free | 5c refused | 5cv dropped | 2d plan | sa follow-ups | no answer: 2r · 2d · sa · 5c | "
          "searches 5c · 5ck · 5cv |", "|---|---|---|---|---|---|---|---|"]
    for tag, recs, keys in models:
        free = [any(s.get("free_subject") for s in (e.get("chain") or [])) for e in gap_eps(recs, keys, "5cg")]
        refused = [any(s.get("status") == "refused_subject" for s in (e.get("chain") or []))
                   for e in gap_eps(recs, keys, "5c")]
        read = dropped = 0
        for e in gap_eps(recs, keys, "5cv"):
            for f in e.get("fills") or []:
                for t in f.get("tries") or []:
                    if t.get("value") is not None:
                        read += 1
                        dropped += t.get("verdict") in ("not_in_passage", "not_stated")
        se = [HR.weighted_mean(recs, keys, c, HR.searches) for c in ("5c", "5ck", "5cv")]
        L.append(f"| {tag} | {pct(free)} | {pct(refused)} | "
                 + (f"{100 * dropped / read:.0f}% ({read})" if read else "—") + " | "
                 + plan_cell(gap_eps(recs, keys, "2d")) + " | " + followup_cell(gap_eps(recs, keys, "sa")) + " | "
                 + ended_cell(recs, keys, ("2r", "2d", "sa", "5c")) + " | "
                 + " · ".join(BR.fmt(x, 2) for x in se) + " |")


def section(title, models, comps, context, w_gap, w_all, conds, n_models_all, L, acc_rows):
    L += [f"## {title}", ""]
    if not models:
        L += ["(no records yet)", ""]
        return {}
    by_cat = defaultdict(int)
    for k, c in models[0][2].items():
        by_cat[c] += 1
    L += ["Questions per category: " + ", ".join(f"{c} {by_cat[c]}" for c in CATS) + ".", "",
          "| comparison | categories | mean, pp (95% CI) | models | reading (DESIGN 13.15) |", "|---|---|---|---|---|"]
    out = {}
    for key, label, x, y, pos, zero, neg in comps:
        rows = rows_with(models, x, y)
        p = BR.pooled(rows, x, y, w_gap) if rows else None
        q = BR.pooled(rows, x, y, w_all) if rows else None
        out[key] = (p, len(rows), label, reading(p, pos, zero, neg))
        L.append(f"| {label} | gaps | {BR.fmt_diff(p)} | {len(rows)} | {out[key][3]} |")
        L.append(f"| {label} | whole KB | {BR.fmt_diff(q)} | {len(rows)} | (reported) |")
    for label, x, y in context:
        rows = rows_with(models, x, y)
        if rows:
            L.append(f"| {label} | gaps | {BR.fmt_diff(BR.pooled(rows, x, y, w_gap))} | {len(rows)} | (context) |")
    pr = provisional(models, conds, n_models_all)
    if pr:
        L += ["", "Provisional: " + "; ".join(pr) + " (run the same command to finish)."]
    L += ["", "### Per model, gap questions (observations; the readings are on the means only)", "",
          "| model | " + " | ".join(lbl for _, lbl, *_ in comps) + " |", "|---" * (len(comps) + 1) + "|"]
    for tag, recs, keys in models:
        L.append(f"| {tag} | " + " | ".join(BR.fmt_diff(BR.paired(recs, keys, x, y, w_gap))
                                         for _, _, x, y, *_ in comps) + " |")
    acc_rows(models, L)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--wiki-sub", default="trainkb_heldout")
    ap.add_argument("--wiki-list", default="heldout_list.json")
    ap.add_argument("--mq-sub", default="metaqa_test")
    ap.add_argument("--mq-list", default="metaqa_list.json")
    ap.add_argument("--mq-data-dir", default=None, help="MetaQA test data dir (its weights); without it no MetaQA part")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    n_all = len(a.run_dirs)

    L = ["# What in 5c makes the difference (DESIGN 13.15)", "",
         "Semantic judge scores (%). Each condition changes one thing: 5cg = 5c without the subject check (any name "
         "may stand in a slot, as when a plan with variables is written up front without a check: ReWOO, LLMCompiler); "
         "5ck = 5c without the KB (every slot is looked up in passages); 5cv = 5c with every fill checked (both names "
         "in the cited passage and the judge says it states the triple, as TGComplete admits edges); 2d = 2r with the "
         "question written as numbered sub-questions before the first tool call; sa = Self-Ask in this harness "
         "(follow-up questions answered by search, no KB). *gaps* = NA, NB, NN; *whole KB* = all four categories.", ""]

    def wiki_acc(models, L):
        mechanism_wiki(models, L)
        L += ["", "### Accuracy per model and category (2Wiki held-out questions)", ""]
        for tag, recs, keys in models:
            BR.model_table(tag, recs, keys, WIKI_CONDS, L)
            L.append("")

    wiki = models_of(a.run_dirs, a.wiki_sub, a.wiki_list)
    res_w = section("1. 2Wiki: the 571 held-out questions of 13.13", wiki, WIKI, WIKI_CONTEXT, BR.W_GAP, BR.W_ALL,
                    set(WIKI_CONDS), n_all, L, wiki_acc)

    res_m = {}
    if a.mq_data_dir and os.path.exists(os.path.join(a.mq_data_dir, "metaqa_stats.json")):
        w_all, w_gap, _ = MR.weights_of(a.mq_data_dir)

        def mq_acc(models, L):
            L += ["", "### Mechanism (MetaQA gap questions; observations)", "",
                  "| model | 2d plan | sa follow-ups | no answer: 2r · 2d · sa · 5c |", "|---|---|---|---|"]
            for tag, recs, keys in models:
                L.append(f"| {tag} | " + plan_cell(gap_eps(recs, keys, "2d")) + " | "
                         + followup_cell(gap_eps(recs, keys, "sa")) + " | "
                         + ended_cell(recs, keys, ("2r", "2d", "sa", "5c")) + " |")
            L += ["", "### Accuracy per model and category (MetaQA test questions)", ""]
            for tag, recs, keys in models:
                MR.acc_table(tag, recs, keys, MQ_CONDS, w_all, w_gap, L)
                L.append("")

        mq = models_of(a.run_dirs, a.mq_sub, a.mq_list)
        res_m = section("2. MetaQA 2-hop: the test questions of 13.14", mq, MQ, MQ_CONTEXT, w_gap, w_all,
                        set(MQ_CONDS), n_all, L, mq_acc)

    L += ["## Readings (DESIGN 13.15, fixed before the run)", "",
          "A comparison is read from its mean over the models on the gap questions: a 95% interval above 0 says the "
          "first sentence of its row, one covering 0 the second, one below 0 the third. The whole-KB rows are "
          "reported only. These readings decide how the paper attributes 5c's gain; they do not change the verdicts "
          "of 13.13 and 13.14.", ""]
    for name, res in (("2Wiki", res_w), ("MetaQA", res_m)):
        for key, (p, n, label, text) in res.items():
            L.append(f"- {name}, {label}: " + (f"{p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}] — {text}." if p else text + "."))
    return HR.write(L, a.out)


if __name__ == "__main__":
    main()
