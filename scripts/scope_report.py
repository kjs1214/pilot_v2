"""Report of scripts/scope.sh (DESIGN 13.20): how far the results reach.

python scripts/scope_report.py runs/<model>-w18 ... --rej-data-dir data_wiki18_trainkb_rej --mq-data-dir data_metaqa \
    [--out runs/scope_summary.md]

1  2Wiki, the 571 prepared questions of 13.13: the plain agent (condition 2: the tools and how to use them) next to
   2r (the same with one more sentence, "go back to the KB") and 5cx.
2  2Wiki, the chain questions the preparation LEFT OUT (the KB could mislead, or a chain fact has no passage with
   both names): 2r, 5cx and 2 on a sample of them (records in <model>/trainkb_rejected).
3  2Wiki, all chain questions: 1 and 2 put together by how many questions each stands for (rejected_stats.json).
4  MetaQA 2-hop, the test questions of 13.14 and the dev questions of 13.17: the plain agent next to 2r.
The readings are DESIGN 13.20's, fixed before the run. None of them changes the verdicts of 13.13, 13.14 or 13.18.
"""
import argparse
import json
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
from kbgap.pipeline import read_jsonl  # noqa: E402

CATS, GAPS = BR.CATS, HR.GAPS
RULE_GAP = 3.0
LADDER = ("2", "2r", "5c", "5cx")
GROUPS = (("kb:text", "the KB could mislead; both facts have a passage"),
          ("kb:no_text", "the KB could mislead; a fact has no passage"),
          ("no_source", "only: a fact has no passage with both names"))

LINE = ("the sentence \"go back to the KB\" adds accuracy at a gap: the plain agent loses more there",
        "no effect of the sentence is shown", "the sentence costs accuracy")
KEPT = (
    ("line", "2r − 2", "2r", "2", LINE[0], LINE[1], LINE[2]),
    ("vs2", "5cx − 2", "5cx", "2", "5cx is above the plain agent", "5cx is not shown above the plain agent",
     "5cx is below the plain agent"),
)
KEPT_CONTEXT = (("5cx − 2r (13.18: +9.8)", "5cx", "2r"), ("5c − 2", "5c", "2"))
LEFT = (
    ("left", "5cx − 2r", "5cx", "2r", "the gain over 2r is there on the left-out questions too",
     "no gain over 2r is shown on the left-out questions", "on the left-out questions 5cx is below 2r"),
    ("left2", "5cx − 2", "5cx", "2", "5cx is above the plain agent on the left-out questions",
     "5cx is not shown above the plain agent on the left-out questions",
     "5cx is below the plain agent on the left-out questions"),
    ("leftline", "2r − 2", "2r", "2", LINE[0], LINE[1], LINE[2]),
)
MQT = (
    ("mqline", "2r − 2", "2r", "2", LINE[0] + " (the problem is there on MetaQA too, and the sentence already "
     "meets it)", LINE[1] + " (2r is not high on MetaQA because of it: the plain agent is not shown to break at "
     "MetaQA's gaps)", LINE[2]),
)
MQT_CONTEXT = (("5c − 2", "5c", "2"), ("5c − 2r (13.14: -2.7)", "5c", "2r"))
MQD = (
    ("mqdline", "2r − 2", "2r", "2", LINE[0], LINE[1], LINE[2]),
)
MQD_CONTEXT = (("5cx − 2", "5cx", "2"), ("5cx − 2r (13.18: +0.7)", "5cx", "2r"))


def behaviour(models, conds, L, what):
    L += ["", f"### What the agent did (gap questions, per model; observations; {what})", "",
          "Per question: kb_lookup calls, search calls. Unknown: answered \"unknown\". No answer: the episode ended on "
          "the tool budget, format errors or the context limit.", "",
          "| model | cond | kb_lookup / q | search / q | unknown | no answer |", "|---|---|---|---|---|---|"]
    for tag, recs, keys in models:
        for c in conds:
            eps = DR.gap_eps(recs, keys, c)
            if not eps:
                continue
            calls = [e.get("calls") or {} for e in eps]
            L.append(f"| {tag} | {c} | {sum(x.get('kb_lookup', 0) for x in calls) / len(eps):.2f} | "
                     f"{sum(x.get('search', 0) for x in calls) / len(eps):.2f} | "
                     f"{100 * sum(bool(e.get('unknown')) for e in eps) / len(eps):.0f}% | "
                     f"{100 * sum(e.get('finish') != 'answer' for e in eps) / len(eps):.0f}% |")


def by_qtype(models, conds, L):
    """2Wiki names its chain questions compositional (the relations are said in the question) or inference (one word
    for two relations, e.g. grandfather)."""
    L += ["", "### By question type (gap questions, mean over the models; observations)", "",
          "| type | questions | " + " | ".join(conds) + " | 2r − 2 | 5cx − 2r |", "|---" * (4 + len(conds)) + "|"]
    types = sorted({recs[(k, c)].get("qtype") or "?" for _, recs, keys in models for k in keys for c in conds
                    if (k, c) in recs})
    for t in types:
        per, n = [], 0
        for _, recs, keys in models:
            ks = [k for k, c in keys.items() if c in GAPS and all((k, x) in recs for x in conds)
                  and (recs[(k, conds[0])].get("qtype") or "?") == t]
            if ks:
                n = max(n, len(ks))
                per.append({x: 100 * sum(recs[(k, x)]["score"] for k in ks) / len(ks) for x in conds})
        if not per:
            continue
        m = {x: sum(p[x] for p in per) / len(per) for x in conds}
        d1 = f"{m['2r'] - m['2']:+.1f}" if "2r" in m and "2" in m else "—"
        d2 = f"{m['5cx'] - m['2r']:+.1f}" if "5cx" in m and "2r" in m else "—"
        L.append(f"| {t} | {n} | " + " | ".join(f"{m[x]:.1f}" for x in conds) + f" | {d1} | {d2} |")


def by_relation(models, conds, L, min_n=10):
    """By the relation of the second chain fact (what the question asks for at the end): where a fill that reads a
    passage without the question does well or badly next to the agent's own reading."""
    L += ["", f"### By the second relation of the chain (gap questions with at least {min_n} per relation, mean over "
          "the models; observations)", "",
          "| second relation | questions | " + " | ".join(conds) + " | 5cx − 2r |", "|---" * (3 + len(conds)) + "|"]
    rows = []
    rels = sorted({(recs[(k, conds[0])].get("t2") or [None, "?"])[1] for _, recs, keys in models for k in keys
                   if (k, conds[0]) in recs})
    for r in rels:
        per, n = [], 0
        for _, recs, keys in models:
            ks = [k for k, c in keys.items() if c in GAPS and all((k, x) in recs for x in conds)
                  and (recs[(k, conds[0])].get("t2") or [None, "?"])[1] == r]
            if ks:
                n = max(n, len(ks))
                per.append({x: 100 * sum(recs[(k, x)]["score"] for k in ks) / len(ks) for x in conds})
        if per and n >= min_n:
            m = {x: sum(q[x] for q in per) / len(per) for x in conds}
            rows.append((n, r, m))
    for n, r, m in sorted(rows, key=lambda t: -t[0]):
        d = f"{m['5cx'] - m['2r']:+.1f}" if "5cx" in m and "2r" in m else "—"
        L.append(f"| {r} | {n} | " + " | ".join(f"{m[x]:.1f}" for x in conds) + f" | {d} |")
    if not rows:
        L.append("| (no relation with that many questions) | | " + " | ".join("" for _ in conds) + " | |")


def accounting(stats, L):
    L += ["## 0. What the preparation kept (2Wiki dev chain questions, train-only KB)", "",
          "Prepared: the KB cannot mislead about the question and both chain facts have a passage with both names "
          "(scripts/prepare_trainkb.py); every earlier 2Wiki result is on these. Left out: the rest, by why.", "",
          "| category | chain questions | prepared | left out | " + " | ".join(g[1] for g in GROUPS) + " |",
          "|---" * (4 + len(GROUPS)) + "|"]
    tot = defaultdict(int)
    for c in CATS:
        b = stats["by_cat"][c]
        g = b.get("groups", {})
        L.append(f"| {c} | {b['all']} | {b['kept']} ({100 * b['kept'] / max(b['all'], 1):.0f}%) | {b['left_out']} | "
                 + " | ".join(str(g.get(k, 0)) for k, _ in GROUPS) + " |")
        for k in ("all", "kept", "left_out"):
            tot[k] += b[k]
        for k, _ in GROUPS:
            tot[k] += g.get(k, 0)
    L.append(f"| all | {tot['all']} | {tot['kept']} ({100 * tot['kept'] / max(tot['all'], 1):.0f}%) | {tot['left_out']} | "
             + " | ".join(str(tot[k]) for k, _ in GROUPS) + " |")
    reasons = defaultdict(int)
    for c in CATS:
        for r, n in stats["by_cat"][c].get("reasons", {}).items():
            reasons[r] += n
    L += ["", "Reasons (all categories): " + ", ".join(f"{r} {n}" for r, n in sorted(reasons.items(), key=lambda kv: -kv[1]))
          + ".", ""]
    if stats.get("unexplained"):
        L += [f"{stats['unexplained']} questions are set aside: this script and the data directory disagree on them "
              f"({stats['check']}).", ""]


def by_group(models, side, L):
    L += ["", "### By why the question was left out (gap questions, mean over the models; observations)", "",
          "| why | questions | 2 | 2r | 5cx | 5cx − 2r |", "|---|---|---|---|---|---|"]
    for g, label in GROUPS:
        per = []
        n = 0
        for _, recs, keys in models:
            ks = [k for k, c in keys.items() if c in GAPS and side.get(k.split("|")[0], {}).get("g") == g
                  and all((k, x) in recs for x in ("2r", "5cx"))]
            if not ks:
                continue
            n = max(n, len(ks))
            m = {x: [recs[(k, x)]["score"] for k in ks if (k, x) in recs] for x in ("2", "2r", "5cx")}
            per.append({x: (100 * sum(v) / len(v) if v else None) for x, v in m.items()})
        if not per:
            L.append(f"| {label} | 0 | — | — | — | — |")
            continue
        mean = {x: [p[x] for p in per if p[x] is not None] for x in ("2", "2r", "5cx")}
        mean = {x: (sum(v) / len(v) if v else None) for x, v in mean.items()}
        d = f"{mean['5cx'] - mean['2r']:+.1f}" if mean["5cx"] is not None and mean["2r"] is not None else "—"
        L.append(f"| {label} | {n} | {BR.fmt(mean['2'])} | {BR.fmt(mean['2r'])} | {BR.fmt(mean['5cx'])} | {d} |")


def all_chain(kept, left, stats, n_all, L):
    """Prepared and left-out questions together: strata (category x prepared / left out) weighted by how many chain
    questions each stands for."""
    L += ["## 3. 2Wiki: all chain questions (the prepared and the left-out ones together)", ""]
    lm = {t: (r, k) for t, r, k in left}
    models = []
    for tag, recs, keys in kept:
        if tag not in lm:
            continue
        r2, k2 = lm[tag]
        merged = dict(recs)
        merged.update(r2)
        ks = {k: c + "|kept" for k, c in keys.items()}
        ks.update({k: c + "|left" for k, c in k2.items()})
        models.append((tag, merged, ks))
    if not models or not stats:
        L += ["(no records of the left-out questions yet)", ""]
        return {}
    w_all = {}
    for c in CATS:
        w_all[c + "|kept"] = float(stats["by_cat"][c]["kept"])
        w_all[c + "|left"] = float(stats["by_cat"][c]["left_out"])
    w_gap = {k: v for k, v in w_all.items() if k.split("|")[0] in GAPS}
    n_s = defaultdict(int)
    for k, s in models[0][2].items():
        n_s[s] += 1
    tw = sum(w_gap.values())
    L += ["Each stratum counts by the number of chain questions it stands for; the questions run in it are a sample "
          "(prepared: the 571 of 13.13; left out: the sample of part 2).", "",
          "| stratum | chain questions (share of the gaps) | questions run |", "|---|---|---|"]
    for c in CATS:
        for s in ("kept", "left"):
            k = f"{c}|{s}"
            share = f" ({100 * w_gap[k] / tw:.0f}%)" if k in w_gap and tw else ""
            L.append(f"| {c}, {'prepared' if s == 'kept' else 'left out'} | {w_all[k]:.0f}{share} | {n_s.get(k, 0)} |")
    empty = [k for k, v in w_gap.items() if v and not n_s.get(k)]
    if empty:
        L += ["", "No question was run in: " + ", ".join(empty) + " (these strata are missing from the numbers below)."]
    L += ["", "| comparison | categories | mean, pp (95% CI) | models | reading (DESIGN 13.20) |", "|---|---|---|---|---|"]
    out = {}
    comps = (("all", "5cx − 2r", "5cx", "2r"), ("all2", "5cx − 2", "5cx", "2"), ("allline", "2r − 2", "2r", "2"))
    for key, label, x, y in comps:
        rows = DR.rows_with(models, x, y)
        p = BR.pooled(rows, x, y, w_gap) if rows else None
        q = BR.pooled(rows, x, y, w_all) if rows else None
        out[key] = (p, q, len(rows), label)
        note = "(the rule below)" if key == "all" else "(reported)"
        L.append(f"| {label} | gaps | {BR.fmt_diff(p)} | {len(rows)} | {note} |")
        L.append(f"| {label} | whole KB | {BR.fmt_diff(q)} | {len(rows)} | {note} |")
    pr = DR.provisional(models, {"2", "2r", "5cx"}, n_all)
    if pr:
        L += ["", "Provisional: " + "; ".join(pr) + " (run the same command to finish)."]
    L += ["", "### Per model, gap questions (observations)", "", "| model | 5cx − 2r | 5cx − 2 | 2r − 2 | 2 | 2r | 5cx |",
          "|---|---|---|---|---|---|---|"]
    for tag, recs, keys in models:
        accs = [BR.weighted(BR.acc(recs, keys, c, cats=tuple(w_gap)), w_gap) for c in ("2", "2r", "5cx")]
        L.append(f"| {tag} | " + " | ".join(BR.fmt_diff(BR.paired(recs, keys, x, y, w_gap)) for _, _, x, y in comps)
                 + " | " + " | ".join(BR.fmt(a) for a in accs) + " |")
    L.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--kept-sub", default="trainkb_heldout")
    ap.add_argument("--left-sub", default="trainkb_rejected")
    ap.add_argument("--list", default="heldout_list.json")
    ap.add_argument("--rej-data-dir", default=None)
    ap.add_argument("--mq-data-dir", default=None)
    ap.add_argument("--mq-test-sub", default="metaqa_test")
    ap.add_argument("--mq-dev-sub", default="metaqa_dev")
    ap.add_argument("--mq-list", default="metaqa_list.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    n_all = len(a.run_dirs)
    stats, side = None, {}
    if a.rej_data_dir and os.path.exists(os.path.join(a.rej_data_dir, "rejected_stats.json")):
        with open(os.path.join(a.rej_data_dir, "rejected_stats.json"), encoding="utf-8") as f:
            stats = json.load(f)
        for r in read_jsonl(os.path.join(a.rej_data_dir, "trainkb.jsonl")):
            g = "no_source" if r.get("group") == "no_source" else ("kb:text" if r.get("has_source") else "kb:no_text")
            side[r["qid"]] = {"g": g, "reject": r.get("reject")}

    L = ["# How far the results reach (DESIGN 13.20)", "",
         "Semantic judge scores (%). 2 = the plain agent (kb_lookup, search and read, told that the KB may be "
         "incomplete and to search when it lacks a fact); 2r = 2 with one more sentence (\"After a passage gives you a "
         "missing fact, go back to the KB\"); 5cx = the slot chain with nothing written for one dataset's relations. "
         "*gaps* = NA, NB, NN; *whole KB* = all four categories.", ""]
    if stats:
        accounting(stats, L)
    else:
        L += ["## 0. What the preparation kept", "", "(scripts/prepare_rejected.py has not run yet)", ""]

    def acc_of(conds, w_all, w_gap, title, what, qtype=False):
        def f(models, L):
            if qtype:
                by_qtype(models, ("2", "2r", "5cx"), L)
                by_relation(models, ("2", "2r", "5cx"), L, min_n=10 if qtype == "wiki" else 1)
            behaviour(models, ("2", "2r"), L, what)
            L += ["", f"### Accuracy per model and category ({title})", ""]
            for tag, recs, keys in models:
                MR.acc_table(tag, recs, keys, conds, w_all, w_gap, L)
                L.append("")
        return f

    kept = DR.models_of(a.run_dirs, a.kept_sub, a.list)
    res = {}
    res["kept"] = DR.section("1. 2Wiki: the 571 prepared questions of 13.13 (the plain agent is new on them)", kept, KEPT,
                             KEPT_CONTEXT, BR.W_GAP, BR.W_ALL, set(LADDER), n_all, L,
                             acc_of(LADDER, BR.W_ALL, BR.W_GAP, "2Wiki, prepared questions", "2Wiki, prepared questions",
                                    qtype="wiki"))

    left = DR.models_of(a.run_dirs, a.left_sub, a.list)
    if stats:
        wl_all = {c: float(stats["by_cat"][c]["left_out"]) for c in CATS}
    else:
        wl_all = dict(BR.W_ALL)
    wl_gap = {c: wl_all[c] for c in GAPS}

    def left_acc(models, L):
        by_group(models, side, L)
        acc_of(("2", "2r", "5cx"), wl_all, wl_gap, "2Wiki, left-out questions", "2Wiki, left-out questions",
               qtype="wiki")(models, L)

    res["left"] = DR.section("2. 2Wiki: chain questions the preparation left out (categories weighted by how many "
                             "were left out)", left, LEFT, (), wl_gap, wl_all, {"2", "2r", "5cx"}, n_all, L, left_acc)
    res_all = all_chain(kept, left, stats, n_all, L)

    if a.mq_data_dir and os.path.exists(os.path.join(a.mq_data_dir, "metaqa_stats.json")):
        w_all, w_gap, _ = MR.weights_of(a.mq_data_dir)
        mqt = DR.models_of(a.run_dirs, a.mq_test_sub, a.mq_list)
        res["mqt"] = DR.section("4. MetaQA 2-hop: the test questions of 13.14", mqt, MQT, MQT_CONTEXT, w_gap, w_all,
                                {"2", "2r", "5c"}, n_all, L,
                                acc_of(("2", "2r", "5c"), w_all, w_gap, "MetaQA test questions", "MetaQA test"))
        mqd = DR.models_of(a.run_dirs, a.mq_dev_sub, a.mq_list)
        res["mqd"] = DR.section("5. MetaQA 2-hop: the dev questions of 13.17", mqd, MQD, MQD_CONTEXT, w_gap, w_all,
                                {"2", "2r", "5cx"}, n_all, L,
                                acc_of(("2", "2r", "5c", "5cx"), w_all, w_gap, "MetaQA dev questions", "MetaQA dev"))

    L = [x.replace("reading (DESIGN 13.15)", "reading (DESIGN 13.20)") for x in L]
    L += ["## Readings (DESIGN 13.20, fixed before the run)", "",
          "Means over the models on the gap questions; a 95% interval above 0 says the first sentence of a row, one "
          "covering 0 the second, one below 0 the third.", ""]
    parts = (("kept", "2Wiki, prepared questions"), ("left", "2Wiki, left-out questions"), ("mqt", "MetaQA test"),
             ("mqd", "MetaQA dev"))
    for part, name in parts:
        for key, (p, n, label, text) in (res.get(part) or {}).items():
            L.append(f"- {name}, {label}: " + (f"{p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}] — {text}." if p else f"{text}."))
    rule = None
    if res_all.get("all") and res_all["all"][0]:
        p, q, n, _ = res_all["all"]
        rule = p[0] >= RULE_GAP and p[1] > 0 and q is not None and q[0] >= 0
        L.append(f"- 2Wiki, all chain questions, 5cx − 2r: gaps {p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}], whole KB "
                 + (f"{q[0]:+.1f} [{q[1]:+.1f}, {q[2]:+.1f}]" if q else "—") + f". Rule (as 13.13: at least +{RULE_GAP:.1f} "
                 "on the gaps with the interval above 0, whole KB not below 0): 5cx "
                 + ("stands on all chain questions, not only on the prepared ones" if rule
                    else "is not shown to stand outside the prepared questions")
                 + ("" if n == n_all else f" (provisional: {n} of {n_all} models)") + ".")
    else:
        L.append("- 2Wiki, all chain questions: not run yet.")
    mq = (res.get("mqt") or {}).get("mqline")
    there = bool(mq and mq[0] and mq[0][1] > 0)
    if rule is not None and mq and mq[0]:
        if rule and there:
            said = ("the frame stays: the problem is there in both datasets (the plain agent loses at a gap), the slot "
                    "chain adds on 2Wiki's chain questions, and on MetaQA the sentence already meets it")
        elif not rule and not there:
            said = ("turn: the gain is not shown outside the prepared 2Wiki questions and the plain agent is not shown "
                    "to break at MetaQA's gaps; the method line ends here")
        else:
            said = ("narrow the claim: " + ("the gain holds on all 2Wiki chain questions, but the plain agent is not "
                                           "shown to break at MetaQA's gaps (the problem is not shown beyond 2Wiki)"
                                           if rule else
                                           "the plain agent loses at MetaQA's gaps too, but the gain of 5cx is not shown "
                                           "outside the prepared 2Wiki questions"))
        L.append("- What 13.20 said beforehand for this pair of results: " + said + ".")
    return HR.write(L, a.out)


if __name__ == "__main__":
    main()
