"""Report of scripts/metaqa.sh (DESIGN 13.14): 5c against 2r on MetaQA 2-hop - another KB, another corpus (WikiMovies
articles) and random gaps (each MetaQA triple dropped with probability 0.5).

python scripts/metaqa_report.py runs/phi-4-w18 runs/qwen3-14b-w18 runs/qwen2.5-32b-instruct-w18 runs/qwen3-32b-w18 \
    --data-dir data_metaqa --main qwen3-32b-w18 --gate-model phi-4-w18 --out runs/metaqa_summary.md

Questions: <model>/metaqa_test/metaqa_list.json (stage 0 of the job; the same for every model). Score: the semantic
judge (scripts/rescore.py) where it ran, else exact match or the same KB entity. Whole KB = the four categories
weighted by their shares among the prepared test questions (<data-dir>/metaqa_stats.json); gaps = NA, NB, NN with
the same weights. Means over the models on the questions every model has both records for, with 95% intervals that
resample those questions jointly within each category (scripts/baselines_report.py pooled). The verdict is DESIGN
13.14's rule (the rule of 13.13), fixed before the run; everything else is reported alongside and decides nothing.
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
import heldout_report as HR  # noqa: E402

CATS, GAPS = BR.CATS, HR.GAPS
CONDS = ("2r", "5c", "4un", "4ung", "5cn")
RULE_GAP = 3.0                      # DESIGN 13.14 (= 13.13): 5c - 2r on the gaps, pp


def weights_of(data_dir):
    with open(os.path.join(data_dir, "metaqa_stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    w_all = {c: float(stats["weights"][c]) for c in CATS}
    return w_all, {c: w_all[c] for c in GAPS}, stats


def acc_table(tag, recs, keys, conds, w_all, w_gap, L):
    L.append(f"| {tag} | " + " | ".join(CATS) + " | gaps | whole KB | n | not judged | model calls / q |")
    L.append("|---" * 9 + "|")
    for c in conds:
        by = BR.acc(recs, keys, c)
        n = sum(len(v) for v in by.values())
        if not n:
            continue
        rs = [recs[(k, c)] for k in keys if (k, c) in recs]
        nj = sum(not r["judged"] for r in rs)
        calls = [r["llm_calls"] for r in rs if r.get("llm_calls") is not None]
        cells = [BR.fmt(100 * sum(by[x]) / len(by[x])) if by[x] else "—" for x in CATS]
        L.append(f"| {BR.NAMES.get(c, c)} | " + " | ".join(cells) + f" | {BR.fmt(BR.weighted(by, w_gap))} | "
                 f"{BR.fmt(BR.weighted(by, w_all))} | {n} | {nj} | {BR.fmt(sum(calls) / len(calls) if calls else None)} |")


def gate_section(gate_dir, gate_min):
    if not gate_dir or not os.path.isdir(gate_dir):
        return []
    tag = os.path.basename(os.path.dirname(os.path.normpath(gate_dir)))
    recs = HR.load(gate_dir)
    keys = BR.listed_keys(os.path.join(gate_dir, "selection.jsonl"), 0)
    u = HR.chain_use(recs, keys, "5c")
    if u is None:
        return ["## 1. Gate", "", f"(no 5c episode in {gate_dir} yet)", ""]
    gk = [k for k, c in keys.items() if c in GAPS and (k, "5c") in recs]
    right = 100 * sum(recs[(k, "5c")]["score"] for k in gk) / len(gk) if gk else None
    ok = u[0] >= 100 * gate_min
    return ["## 1. Gate (dev questions; written before the run)", "",
            f"5c on MetaQA dev gap questions, {tag}. The test questions are run only if 5c calls kb_chain on at least "
            f"{100 * gate_min:.0f}% of them (DESIGN 13.14).", "",
            "| model | 5c: kb_chain called | 5c right (gaps, dev) | gate |", "|---|---|---|---|",
            f"| {tag} | {HR.fmt_use(u)} | {BR.fmt(right)} | {'pass' if ok else 'STOP'} |", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--data-dir", required=True, help="the MetaQA test data dir (its metaqa_stats.json weights the report)")
    ap.add_argument("--main", default="qwen3-32b-w18")
    ap.add_argument("--sub", default="metaqa_test")
    ap.add_argument("--list", default="metaqa_list.json")
    ap.add_argument("--gate-sub", default="metaqa_gate")
    ap.add_argument("--gate-model", default="phi-4-w18", help="tag of the gate model ('' : no gate)")
    ap.add_argument("--gate-min", type=float, default=0.5)
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    w_all, w_gap, stats = weights_of(a.data_dir)
    with open(os.path.join(a.data_dir, "corpus.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    search = "BM25" if cfg.get("backend") == "bm25" else ("a hashing test index" if cfg.get("encoder") == "hash" else "E5")

    L = ["# 5c against 2r on MetaQA 2-hop (DESIGN 13.14)", "",
         "Semantic judge scores (%). MetaQA 2-hop test questions with one answer and one single-valued path (see "
         "scripts/prepare_metaqa.py); the agent's KB keeps each MetaQA triple with probability 0.5 (seed "
         f"{stats['kb']['seed']}); passages: WikiMovies articles, searched with {search}. Categories as for 2Wiki (which "
         "chain facts the KB "
         "kept). *gaps* = NA, NB, NN and *whole KB* = all four, weighted by their shares among the "
         f"{sum(stats['prepared'].values())} prepared test questions: "
         + ", ".join(f"{c} {w_all[c]:.1f}" for c in CATS) + ". "
         "2r = search + the instruction to go back to the KB; 5c = the question as a chain of KB slots, kb_chain the "
         "only tool (prompt and code unchanged from 2Wiki).", ""]
    gdir = None
    if a.gate_model:
        rd = next((d for d in a.run_dirs if os.path.basename(os.path.normpath(d)) == a.gate_model), None)
        if rd:
            gdir = os.path.join(rd, a.gate_sub)
            L += gate_section(gdir, a.gate_min)
    ran = any(os.path.getsize(os.path.join(d, a.sub, "episodes.jsonl")) > 0 for d in a.run_dirs
              if os.path.exists(os.path.join(d, a.sub, "episodes.jsonl")))
    if a.gate_only or (gdir and not ran and any(l.endswith("| STOP |") for l in L)):
        L += ["## Verdict (DESIGN 13.14, fixed before the run)", "",
              "The gate stopped the job: 5c did not get the gate model to call kb_chain on MetaQA, so the test questions "
              "were not run. Not shown on MetaQA (13.14); 5c is not changed for MetaQA."]
        return HR.write(L, a.out)

    models = []
    for rd in a.run_dirs:
        tag = os.path.basename(os.path.normpath(rd))
        sub = os.path.join(rd, a.sub)
        if not os.path.exists(os.path.join(sub, "selection.jsonl")):
            continue
        models.append((tag, HR.load(sub), HR.held_keys(sub, a.list)))
    models.sort(key=lambda m: (m[0] == a.main, m[0]))
    if not models:
        L += ["(no MetaQA questions run yet)"]
        return HR.write(L, a.out)
    n_models = len(models)
    by_cat = defaultdict(int)
    for k, c in models[0][2].items():
        by_cat[c] += 1
    L.insert(4, "Test questions per category: " + ", ".join(f"{c} {by_cat[c]}" for c in CATS) + ".")
    L.insert(5, "")

    def rows_with(x, y):
        return [(r, k) for _, r, k in models if any((kk, x) in r and (kk, y) in r for kk in k)]

    L += ["## 2. Means over the models (test questions)", "",
          "| quantity | categories | mean, pp (95% CI) | models |", "|---|---|---|---|"]
    out = {}
    for key, label, x, y, w, cats in (
            ("gap", "5c − 2r", "5c", "2r", w_gap, "gaps"),
            ("all", "5c − 2r", "5c", "2r", w_all, "whole KB"),
            ("left", "4ung − 5c (naming ceiling still left)", "4ung", "5c", w_gap, "gaps"),
            ("ceil", "4ung − 2r (the naming ceiling)", "4ung", "2r", w_gap, "gaps"),
            ("base", "5c − 4un (what the chain adds to its base)", "5c", "4un", w_gap, "gaps"),
            ("ngap", "5cn − 2r", "5cn", "2r", w_gap, "gaps")):
        rows = rows_with(x, y)
        if not rows and key not in ("gap", "all"):
            continue                                   # a condition this run did not have
        p = BR.pooled(rows, x, y, w) if rows else None
        out[key] = (p, len(rows))
        L.append(f"| {label} | {cats} | {BR.fmt_diff(p)} | {len(rows)} |")

    L += ["", "## 3. Per model (test questions; observations, the verdict is on the means only)", "",
          "| model | 5c − 2r, gaps | 5c − 2r, whole KB | kb_chain called on gaps (5c) |", "|---|---|---|---|"]
    for tag, recs, keys in models:
        cells = [BR.paired(recs, keys, "5c", "2r", w_gap), BR.paired(recs, keys, "5c", "2r", w_all)]
        L.append(f"| {tag} | " + " | ".join(BR.fmt_diff(c) for c in cells)
                 + f" | {HR.fmt_use(HR.chain_use(recs, keys, '5c'))} |")

    L += ["", "## 4. Accuracy per model and category (test questions)", ""]
    for tag, recs, keys in models:
        acc_table(tag, recs, keys, CONDS, w_all, w_gap, L)
        L.append("")

    L += ["## 5. Cost per question (test questions, whole KB weighted)", "",
          "Tool calls: what the budget counts (each search inside kb_fill / kb_chain is one). Searches: the search tool "
          "and every search inside kb_fill / kb_chain. Model calls: the agent's turns, the reading step of each fill "
          "search, and triple checks. NP searches: the category where the KB has every fact.", "",
          "| model | cond | tool calls | searches | model calls | NP searches |", "|---|---|---|---|---|---|"]
    for tag, recs, keys in models:
        for c in CONDS:
            tc = HR.weighted_mean(recs, keys, c, lambda e: e.get("n_tool_calls") or 0, w_all)
            if tc is None:
                continue
            se = HR.weighted_mean(recs, keys, c, HR.searches, w_all)
            mc = HR.weighted_mean(recs, keys, c, lambda e: e["llm_calls"], w_all)
            npq = HR.weighted_mean(recs, keys, c, HR.searches, {"NP": 1.0})
            L.append(f"| {tag} | {c} | {BR.fmt(tc, 2)} | {BR.fmt(se, 2)} | {BR.fmt(mc, 2)} | {BR.fmt(npq, 2)} |")

    # what is asked (the second relation of the path), gap questions, mean over the models
    L += ["", "## 6. By what the question asks (gap questions, mean over the models; observations)", "",
          "| second relation | questions | 2r right | 5c right | 5c − 2r |", "|---|---|---|---|---|"]
    groups = defaultdict(list)
    for _, recs, keys in models:
        for k, c in keys.items():
            if c in GAPS and (k, "2r") in recs and (k, "5c") in recs:
                q = recs[(k, "5c")].get("qtype") or "?"
                groups[q.split(">")[-1]].append((recs[(k, "2r")]["score"], recs[(k, "5c")]["score"]))
    for g, xs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        r2 = 100 * sum(x for x, _ in xs) / len(xs)
        r5 = 100 * sum(y for _, y in xs) / len(xs)
        L.append(f"| {g} | {len(xs) // max(n_models, 1)} | {r2:.1f} | {r5:.1f} | {r5 - r2:+.1f} |")

    g, ng = out["gap"]
    w, nw = out["all"]
    L += ["", "## Verdict (DESIGN 13.14, fixed before the run)", "",
          f"5c holds on MetaQA if, over all {n_models} models, 5c − 2r on the gaps is at least {RULE_GAP:+.1f} pp with "
          "its 95% interval above 0, and 5c − 2r on the whole KB is not below 0 (MetaQA's own weights)."]
    if g is None or w is None or ng < n_models or nw < n_models:
        L.append(f"Not decided yet: {min(ng, nw)} of {n_models} models have 5c and 2r on the test questions.")
    else:
        ok = g[0] >= RULE_GAP and g[1] > 0 and w[0] >= 0
        nj = sum(not r["judged"] for _, recs, keys in models for (kk, cc), r in recs.items()
                 if cc in ("5c", "2r") and kk in keys)
        n_all = sum(by_cat.values())
        L.append(f"Gaps {g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}], whole KB {w[0]:+.1f} [{w[1]:+.1f}, {w[2]:+.1f}]: "
                 + ("5c holds on MetaQA (13.14)." if ok else "not shown on MetaQA (13.14).")
                 + (f" Provisional: {nj} records of 5c / 2r are not judged yet." if nj else "")
                 + (f" Provisional: {w[3]} of the {n_all} test questions have 5c and 2r for every model "
                    "(run the same command to finish)." if w[3] < n_all else ""))
    return HR.write(L, a.out)


if __name__ == "__main__":
    main()
