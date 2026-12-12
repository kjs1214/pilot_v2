"""Report of scripts/heldout5c.sh (DESIGN 13.13): 5c and 5cn against 2r, 4un and 4ung on fresh questions.

python scripts/heldout_report.py runs/phi-4-w18 runs/qwen3-14b-w18 runs/qwen2.5-32b-instruct-w18 runs/qwen3-32b-w18 \
    --main qwen3-32b-w18 --gate-model phi-4-w18 --out runs/heldout_summary.md

Questions: <model>/trainkb_heldout/heldout_list.json (written by stage 0 of the job; the same for every model). Score: the semantic judge
(scripts/rescore.py) when it has seen the record, else exact match or the same KB entity (the tables count those).
Whole KB = the categories weighted as in the whole train-only KB (NP 26.3, NA 16.1, NB 27.5, NN 30.0); gaps = NA,
NB, NN with the same weights. Means over the models: on the questions every model has both records for, with 95%
intervals that resample those questions jointly (scripts/baselines_report.py pooled). The verdict is DESIGN 13.13's
rule, fixed before the run; everything else is reported alongside and decides nothing.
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
from kbgap.pipeline import read_jsonl  # noqa: E402

CATS, GAPS = BR.CATS, ("NA", "NB", "NN")
CONDS = ("2r", "4un", "4ung", "5c", "5cn")
RULE_GAP = 3.0                      # DESIGN 13.13 (= 13.11): 5c - 2r on the gaps, pp


def load(d):
    """{(key, cond): episode} with 'score', 'judged' and 'llm_calls' (BR.load_scores without the messages)."""
    sem = {(r["key"], r["condition"]): r["sem"] for r in read_jsonl(os.path.join(d, "semantic.jsonl"))}
    out = {}
    path = os.path.join(d, "episodes.jsonl")
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue                  # a line still being written
            for k in ("messages", "answer_messages"):
                e.pop(k, None)
            k = (e["key"], e["condition"])
            if k in sem:
                e["score"], e["judged"] = float(bool(sem[k])), True
            else:
                e["score"], e["judged"] = float(bool(e.get("em")) or bool(e.get("alias"))), False
            e["llm_calls"] = (e.get("n_turns") or 0) + (e.get("fill_llm_calls") or 0) + (e.get("judge_calls") or 0)
            out[k] = e
    return out


def held_keys(sub_dir, list_name):
    """{key: cat} of the held-out list (only the questions the job runs: rows of an earlier attempt with other
    settings may stay in selection.jsonl); without a list, every row of selection.jsonl."""
    sel = os.path.join(sub_dir, "selection.jsonl")
    lp = os.path.join(sub_dir, list_name)
    if not os.path.exists(lp):
        return BR.listed_keys(sel, 0)
    with open(lp, encoding="utf-8") as f:
        qids = json.load(f)["qids"]
    cat = {r["qid"]: r["cat"] for r in read_jsonl(sel) if r.get("accepted")}
    return {f"{q}|{cat[q]}|R+": cat[q] for q in qids if q in cat}


def chain_use(recs, keys, cond):
    eps = [recs[(k, cond)] for k, c in keys.items() if c in GAPS and (k, cond) in recs]
    if not eps:
        return None
    k = sum(int((e.get("calls") or {}).get("kb_chain", 0)) > 0 for e in eps)
    return 100 * k / len(eps), len(eps)


def fmt_use(u):
    return "—" if u is None else f"{u[0]:.0f}% ({u[1]})"


def weighted_mean(recs, keys, cond, f, w=BR.W_ALL):
    by = defaultdict(list)
    for k, c in keys.items():
        if c in w and (k, cond) in recs:
            by[c].append(f(recs[(k, cond)]))
    num = den = 0.0
    for c, xs in by.items():
        if xs:
            num += w[c] * sum(xs) / len(xs)
            den += w[c]
    return num / den if den else None


def searches(e):
    return int((e.get("calls") or {}).get("search", 0)) + int(e.get("fill_searches") or 0)


def gate_section(gate_dir, seen_dir, gate_min):
    if not gate_dir or not os.path.isdir(gate_dir):
        return []
    tag = os.path.basename(os.path.dirname(os.path.normpath(gate_dir)))
    recs = load(gate_dir)
    keys = BR.listed_keys(os.path.join(gate_dir, "selection.jsonl"), 0)
    u = chain_use(recs, keys, "5c")
    if u is None:
        return ["## 1. Gate", "", f"(no 5c episode in {gate_dir} yet)", ""]
    old = load(seen_dir) if os.path.isdir(seen_dir) else {}
    both = {k: c for k, c in keys.items() if (k, "5c") in recs and (k, "5s") in old}
    u5s = chain_use(old, both, "5s")
    gk = {k: c for k, c in keys.items() if c in GAPS}

    def right(r, cond):
        xs = [r[(k, cond)]["score"] for k in gk if (k, cond) in r]
        return (f"{100 * sum(xs) / len(xs):.1f}" if xs else "—"), len(xs)
    r5c, r5s, r2r = right(recs, "5c"), right(old, "5s"), right(old, "2r")
    ok = u[0] >= 100 * gate_min
    nj = sum(not recs[(k, "5c")]["judged"] for k in gk if (k, "5c") in recs)
    return ["## 1. Gate (questions 13.12 used; written before the run)", "",
            f"5c on the first gap questions per category of the questions 13.12 used, {tag} (5s broke there because it "
            f"did not call kb_chain). The held-out run goes on only if 5c calls kb_chain on at least "
            f"{100 * gate_min:.0f}% of them.", "",
            "| model | 5c: kb_chain called | 5s, same questions (13.12) | right: 5c · 5s · 2r (same questions) | gate |",
            "|---|---|---|---|---|",
            f"| {tag} | {fmt_use(u)} | {fmt_use(u5s)} | {r5c[0]} · {r5s[0]} · {r2r[0]} (n={r5c[1]}) | "
            f"{'pass' if ok else 'STOP'} |", "",
            f"Right: semantic judge where it ran ({r5c[1] - nj} of {r5c[1]} 5c records judged), else exact match / "
            "same entity.", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--main", default="qwen3-32b-w18")
    ap.add_argument("--sub", default="trainkb_heldout")
    ap.add_argument("--list", default="heldout_list.json", help="the held-out list inside --sub")
    ap.add_argument("--seen-sub", default="trainkb_unfiltered")
    ap.add_argument("--gate-sub", default="trainkb_gate5c")
    ap.add_argument("--gate-model", default="phi-4-w18", help="tag of the gate model ('' : no gate)")
    ap.add_argument("--gate-min", type=float, default=0.5)
    ap.add_argument("--gate-only", action="store_true", help="the gate stopped the job: its section and the verdict only")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    L = ["# The slot chain with kb_chain as the only tool (5c, 5cn) on fresh questions (DESIGN 13.13)", "",
         "Semantic judge scores (%). Held-out questions: per category the first unfiltered questions of the seed-7 "
         "order after position 150 that no earlier run touched, the same for every model. *gaps* = NA, NB, NN and "
         "*whole KB* = all four, weighted as in the whole train-only KB. 2r = search + the instruction to go back to "
         "the KB; 4un = the fill procedure (kb_fill); 4ung = 4un + the names of the missing facts (an oracle); "
         "5c / 5cn = the question as a chain of KB slots with variables, kb_chain the only tool (5c may answer from "
         "its own knowledge when a slot stays unbound, 5cn answers unknown).", ""]
    gdir = None
    if a.gate_model:
        rd = next((d for d in a.run_dirs if os.path.basename(os.path.normpath(d)) == a.gate_model), None)
        if rd:
            gdir = os.path.join(rd, a.gate_sub)
            L += gate_section(gdir, os.path.join(rd, a.seen_sub), a.gate_min)
    ran = any(os.path.getsize(os.path.join(d, a.sub, "episodes.jsonl")) > 0 for d in a.run_dirs
              if os.path.exists(os.path.join(d, a.sub, "episodes.jsonl")))
    if a.gate_only or (gdir and not ran and any(l.endswith("| STOP |") for l in L)):
        L += ["## Verdict (DESIGN 13.13, fixed before the run)", "",
              "The gate stopped the job: 5c did not get the gate model to call kb_chain, so the held-out questions were "
              "not run. The method is not shown (13.13); no further prompt variant is tried on these questions."]
        return write(L, a.out)

    models = []                                   # (tag, recs, keys) of the models with held-out questions
    for rd in a.run_dirs:
        tag = os.path.basename(os.path.normpath(rd))
        sub = os.path.join(rd, a.sub)
        if not os.path.exists(os.path.join(sub, "selection.jsonl")):
            continue
        models.append((tag, load(sub), held_keys(sub, a.list)))
    models.sort(key=lambda m: (m[0] == a.main, m[0]))
    if not models:
        L += ["(no held-out questions yet)"]
        return write(L, a.out)
    n_models = len(models)
    by_cat = defaultdict(int)
    for k, c in models[0][2].items():
        by_cat[c] += 1
    L.insert(4, "Held-out questions per category: " + ", ".join(f"{c} {by_cat[c]}" for c in CATS) + ".")
    L.insert(5, "")

    def rows_with(x, y):
        return [(r, k) for _, r, k in models if any((kk, x) in r and (kk, y) in r for kk in k)]

    L += ["## 2. Means over the models (held-out questions)", "",
          "| quantity | categories | mean, pp (95% CI) | models |", "|---|---|---|---|"]
    out = {}
    for key, label, x, y, w, cats in (
            ("gap", "5c − 2r", "5c", "2r", BR.W_GAP, "gaps"),
            ("all", "5c − 2r", "5c", "2r", BR.W_ALL, "whole KB"),
            ("base", "5c − 4un (what the chain adds to its base)", "5c", "4un", BR.W_GAP, "gaps"),
            ("left", "4ung − 5c (naming ceiling still left)", "4ung", "5c", BR.W_GAP, "gaps"),
            ("ngap", "5cn − 2r", "5cn", "2r", BR.W_GAP, "gaps"),
            ("nall", "5cn − 2r", "5cn", "2r", BR.W_ALL, "whole KB"),
            ("out", "5c − 5cn (the way out: a guess when a slot stays unbound)", "5c", "5cn", BR.W_ALL, "whole KB"),
            ("4un", "4un − 2r (as in 13.12)", "4un", "2r", BR.W_ALL, "whole KB"),
            ("ceil", "4ung − 2r (the naming ceiling, as in 13.12)", "4ung", "2r", BR.W_GAP, "gaps")):
        rows = rows_with(x, y)
        p = BR.pooled(rows, x, y, w) if rows else None
        out[key] = (p, len(rows))
        L.append(f"| {label} | {cats} | {BR.fmt_diff(p)} | {len(rows)} |")

    L += ["", "## 3. Per model (held-out questions; observations, the verdict is on the means only)", "",
          "| model | 5c − 2r, gaps | 5c − 2r, whole KB | 5c − 4un, gaps | 5cn − 2r, gaps | kb_chain called on gaps: 5c · 5cn |",
          "|---|---|---|---|---|---|"]
    for tag, recs, keys in models:
        cells = [BR.paired(recs, keys, "5c", "2r", BR.W_GAP), BR.paired(recs, keys, "5c", "2r", BR.W_ALL),
                 BR.paired(recs, keys, "5c", "4un", BR.W_GAP), BR.paired(recs, keys, "5cn", "2r", BR.W_GAP)]
        L.append(f"| {tag} | " + " | ".join(BR.fmt_diff(c) for c in cells)
                 + f" | {fmt_use(chain_use(recs, keys, '5c'))} · {fmt_use(chain_use(recs, keys, '5cn'))} |")

    L += ["", "## 4. Accuracy per model and category (held-out questions)", ""]
    for tag, recs, keys in models:
        BR.model_table(tag, recs, keys, CONDS, L)
        L.append("")

    L += ["## 5. Cost per question (held-out questions, whole KB weighted)", "",
          "Tool calls: what the budget counts (each search inside kb_fill / kb_chain is one). Searches: the search "
          "tool and every search inside kb_fill / kb_chain. Model calls: the agent's turns, the reading step of each "
          "fill search, and triple checks. NP searches: the category where the KB has every fact (any search there "
          "is extra).", "",
          "| model | cond | tool calls | searches | model calls | NP searches |", "|---|---|---|---|---|---|"]
    for tag, recs, keys in models:
        for c in CONDS:
            tc = weighted_mean(recs, keys, c, lambda e: e.get("n_tool_calls") or 0)
            if tc is None:
                continue
            se = weighted_mean(recs, keys, c, searches)
            mc = weighted_mean(recs, keys, c, lambda e: e["llm_calls"])
            npq = weighted_mean(recs, keys, c, searches, {"NP": 1.0})
            L.append(f"| {tag} | {c} | {BR.fmt(tc, 2)} | {BR.fmt(se, 2)} | {BR.fmt(mc, 2)} | {BR.fmt(npq, 2)} |")

    # the held-out sample next to the questions 13.12 used (2r ran on both)
    L += ["", "## 6. The held-out questions next to the questions 13.12 used (2r, mean over the models)", "",
          "A check that the fresh sample looks like the earlier one: leaving out what earlier runs touched should "
          "not change what kind of questions remain.", "",
          "| category | 2r right: held-out | 2r right: 13.12's questions | compositional: held-out | compositional: 13.12's |",
          "|---|---|---|---|---|"]
    seen = []
    for rd in a.run_dirs:
        tag = os.path.basename(os.path.normpath(rd))
        sp = os.path.join(rd, a.seen_sub, "selection.jsonl")
        if any(t == tag for t, _, _ in models) and os.path.exists(sp):
            seen.append((load(os.path.join(rd, a.seen_sub)), BR.listed_keys(sp, 0)))
    held = [(r, k) for _, r, k in models]
    for c in CATS:
        def stat(pool, f):
            vals = []
            for recs, keys in pool:
                xs = [f(recs[(k, "2r")]) for k, cc in keys.items() if cc == c and (k, "2r") in recs]
                if xs:
                    vals.append(100 * sum(xs) / len(xs))
            return BR.fmt(sum(vals) / len(vals)) if vals else "—"
        comp = lambda e: float(e.get("qtype") == "compositional")  # noqa: E731
        L.append(f"| {c} | {stat(held, lambda e: e['score'])} | {stat(seen, lambda e: e['score'])} | "
                 f"{stat(held, comp)} | {stat(seen, comp)} |")

    (g, ng), (w, nw) = out["gap"], out["all"]
    L += ["", "## Verdict (DESIGN 13.13, fixed before the run)", "",
          f"The method holds on fresh questions if, over all {n_models} models, 5c − 2r on the gaps is at least "
          f"{RULE_GAP:+.1f} pp with its 95% interval above 0, and 5c − 2r on the whole KB is not below 0."]
    if g is None or w is None or ng < n_models or nw < n_models:
        L.append(f"Not decided yet: {min(ng, nw)} of {n_models} models have 5c and 2r on the held-out questions.")
    else:
        ok = g[0] >= RULE_GAP and g[1] > 0 and w[0] >= 0
        nj = sum(not r["judged"] for _, recs, keys in models for (kk, cc), r in recs.items()
                 if cc in ("5c", "2r") and kk in keys)
        n_all = sum(by_cat.values())
        L.append(f"Gaps {g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}], whole KB {w[0]:+.1f} [{w[1]:+.1f}, {w[2]:+.1f}]: "
                 + ("the method holds (13.13)." if ok else "not shown (13.13).")
                 + (f" Provisional: {nj} records of 5c / 2r are not judged yet." if nj else "")
                 + (f" Provisional: {w[3]} of the {n_all} held-out questions have 5c and 2r for every model "
                    "(run the same command to finish)." if w[3] < n_all else ""))
    return write(L, a.out)


def write(L, out):
    text = "\n".join(L) + "\n"
    print(text)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[report] wrote {out}")


if __name__ == "__main__":
    main()
