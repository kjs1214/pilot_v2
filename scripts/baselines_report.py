"""Report of scripts/baselines.sh: published methods next to 2r / 4u, the oracle ladder, the three design checks.

python scripts/baselines_report.py runs/qwen3-14b-w18 ... runs/qwen3-32b-w18 --ckpt-dir runs/searchr1-ckpt \
    --n 100 --out runs/baselines_summary.md
python scripts/baselines_report.py runs/... --show runs/qwen3-32b-w18      (one conversation per method)

Questions: per model, the first --n of each category of its held-out list - every row of a model's table is on
the same questions (a missing record counts as not run and is reported, never as wrong).
Score: the semantic judge (scripts/rescore.py, <dir>/semantic.jsonl); a record the judge has not seen yet falls
back to exact match or the same KB entity, and the table says how many did.
Whole KB = the categories weighted as in the whole train-only KB (NP 26.3, NA 16.1, NB 27.5, NN 30.0);
gaps = NA, NB, NN with the same weights. Differences: paired over questions, 95% bootstrap intervals
(resampling questions within each category).
"""
import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.pipeline import read_jsonl  # noqa: E402

CATS = ("NP", "NA", "NB", "NN")
W_ALL = {"NP": 26.3, "NA": 16.1, "NB": 27.5, "NN": 30.0}
W_GAP = {"NA": 16.1, "NB": 27.5, "NN": 30.0}
OURS = ("2r", "4p", "4un", "4u")
ORACLE = ("4ug", "4uv", "4ugv")
NEW = ("5s", "5sn")     # the method: the question as a chain of KB slots with variables (DESIGN 13.11)
METHODS = ("B:sr1", "B:sr1ckpt", "B:migres", "B:migres+nli", "B:migres+kb", "B:gog", "B:dom")
NAMES = {"2": "2 (the plain agent: KB lookup and search)", "2r": "2r (search + go back to the KB)", "4p": "4p (named search, passages)", "4un": "4un (fill, no KB-only rule)",
         "4u": "4u (fill procedure, not confirmed)", "4ug": "4u + gold names", "4uv": "4u + gold values", "4ugv": "4u + both",
         "4ung": "4un + gold names (unfiltered only)",
         "5s": "5s (slot chain with variables; may guess if a slot stays unbound)",
         "5sn": "5sn (slot chain with variables; unknown if a slot stays unbound)",
         "5c": "5c (slot chain, kb_chain the only tool; may guess if a slot stays unbound)",
         "5cn": "5cn (slot chain, kb_chain the only tool; unknown if a slot stays unbound)",
         "2d": "2d (2r + the sub-questions written first)", "sa": "sa (Self-Ask style: search only, no KB)",
         "5cg": "5cg (5c without the subject check)", "5ck": "5ck (5c without the KB: every slot from passages)",
         "5cv": "5cv (5c + the check of every fill)",
         "5cx": "5cx (5c with nothing written for one dataset's relations)",
         "B:sr1": "Search-R1 loop, this model", "B:sr1ckpt": "Search-R1 checkpoint (7B, RL)",
         "B:migres": "MIGRES (entailment filter off)", "B:migres+nli": "MIGRES with its entailment filter (14B only)",
         "B:migres+kb": "MIGRES + KB facts", "B:gog": "GoG", "B:dom": "DoM (hybrid)"}
KG_METHODS = ("B:migres+kb", "B:gog", "B:dom")
PAPER_EM = {"PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.2": 0.382,
            "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo-v0.2": 0.414,
            "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-grpo-v0.2": 0.297,
            "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.2": 0.346,
            "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2": 0.273,
            "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2": 0.319}


def question_keys(run_dir, held, n):
    """{key: cat} of the first n held-out questions per category (kbgap/baselines/common.heldout_questions)."""
    tk = os.path.join(run_dir, "trainkb")
    path = os.path.join(tk, held)
    if not os.path.exists(path):
        return {}
    sel = {r["qid"]: r for r in read_jsonl(os.path.join(tk, "selection.jsonl")) if r.get("accepted")}
    with open(path, encoding="utf-8") as f:
        qids = json.load(f)["qids"]
    out, count = {}, defaultdict(int)
    for q in qids:
        s = sel.get(q)
        if s is None or (n and count[s["cat"]] >= n):
            continue
        out[f"{q}|{s['cat']}|R+"] = s["cat"]
        count[s["cat"]] += 1
    return out


def listed_keys(path, n):
    out, count = {}, defaultdict(int)
    for s in read_jsonl(path):
        if s.get("accepted") and (not n or count[s["cat"]] < n):
            out[f"{s['qid']}|{s['cat']}|R+"] = s["cat"]
            count[s["cat"]] += 1
    return out


def load_scores(d):
    """{(key, cond): record with 'score' (semantic if judged, else lenient) and 'judged'}"""
    eps = read_jsonl(os.path.join(d, "episodes.jsonl"))
    sem = {(r["key"], r["condition"]): r["sem"] for r in read_jsonl(os.path.join(d, "semantic.jsonl"))}
    out = {}
    for e in eps:
        k = (e["key"], e["condition"])
        if k in sem:
            e["score"], e["judged"] = float(bool(sem[k])), True
        else:
            e["score"] = float(bool(e.get("em")) or bool(e.get("alias")))
            e["judged"] = False
        e["llm_calls"] = (e.get("n_llm_calls") if e["condition"].startswith("B:")
                          else (e.get("n_turns") or 0) + (e.get("fill_llm_calls") or 0) + (e.get("judge_calls") or 0))
        out[k] = e
    return out


def acc(recs, keys, cond, cats=CATS):
    by = {c: [] for c in cats}
    for k, c in keys.items():
        if c in by and (k, cond) in recs:
            by[c].append(recs[(k, cond)]["score"])
    return by


def weighted(by, w):
    num = den = 0.0
    for c, ws in w.items():
        if by.get(c):
            num += ws * sum(by[c]) / len(by[c])
            den += ws
    return 100 * num / den if den else float("nan")


def paired(recs, keys, a, b, w, B=2000, seed=0):
    """weighted acc(a) - acc(b) over questions that have both; 95% bootstrap interval."""
    by = defaultdict(list)
    for k, c in keys.items():
        if c in w and (k, a) in recs and (k, b) in recs:
            by[c].append(recs[(k, a)]["score"] - recs[(k, b)]["score"])
    if not any(by.values()):
        return None
    def stat(d):
        num = den = 0.0
        for c, xs in d.items():
            if xs:
                num += w[c] * sum(xs) / len(xs)
                den += w[c]
        return 100 * num / den
    est = stat(by)
    rng = random.Random(seed)
    boots = sorted(stat({c: [rng.choice(xs) for _ in xs] for c, xs in by.items() if xs}) for _ in range(B))
    return est, boots[int(0.025 * B)], boots[int(0.975 * B) - 1], sum(len(x) for x in by.values())


def pooled(rows, a, b, w, B=2000, seed=0):
    """Mean over models of weighted acc(a) - acc(b), on the questions every model in `rows` [(recs, keys)] has both
    records for. The unfiltered questions are the same for every model, so the 95% interval resamples questions
    jointly (within each category) and keeps what the models share."""
    common, cat_of = None, {}
    for recs, keys in rows:
        cat_of.update(keys)
        ks = {k for k, c in keys.items() if c in w and (k, a) in recs and (k, b) in recs}
        common = ks if common is None else common & ks
    if not common:
        return None
    by = defaultdict(list)
    for k in sorted(common):
        by[cat_of[k]].append(k)
    diffs = [{k: recs[(k, a)]["score"] - recs[(k, b)]["score"] for k in common} for recs, _ in rows]

    def stat(sample):
        tot = 0.0
        for d in diffs:
            num = den = 0.0
            for c, ks in sample.items():
                if ks:
                    num += w[c] * sum(d[k] for k in ks) / len(ks)
                    den += w[c]
            tot += 100 * num / den
        return tot / len(diffs)
    est = stat(by)
    rng = random.Random(seed)
    boots = sorted(stat({c: [rng.choice(ks) for _ in ks] for c, ks in by.items()}) for _ in range(B))
    return est, boots[int(0.025 * B)], boots[int(0.975 * B) - 1], sum(len(ks) for ks in by.values())


def mean_independent(ps):
    """Mean of per-model differences on different questions: interval from the per-model intervals (independent)."""
    ps = [p for p in ps if p is not None]
    if not ps:
        return None
    k = len(ps)
    est = sum(p[0] for p in ps) / k
    se = math.sqrt(sum(((p[2] - p[1]) / 3.92) ** 2 for p in ps)) / k
    return est, est - 1.96 * se, est + 1.96 * se, sum(p[3] for p in ps)


def fmt(x, d=1):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def fmt_diff(p):
    return "—" if p is None else f"{p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}] (n={p[3]})"


def model_table(tag, recs, keys, conds, lines):
    lines.append(f"| {tag} | " + " | ".join(CATS) + " | gaps | whole KB | n | not judged | failed | model calls / q |")
    lines.append("|---" * 10 + "|")
    for c in conds:
        by = acc(recs, keys, c)
        n = sum(len(v) for v in by.values())
        if not n:
            continue
        rs = [recs[(k, c)] for k in keys if (k, c) in recs]
        nj = sum(not r["judged"] for r in rs)
        nf = sum(bool(r.get("failed")) for r in rs)
        calls = [r["llm_calls"] for r in rs if r.get("llm_calls") is not None]
        cells = [fmt(100 * sum(by[x]) / len(by[x])) if by[x] else "—" for x in CATS]
        lines.append(f"| {NAMES.get(c, c)} | " + " | ".join(cells) + f" | {fmt(weighted(by, W_GAP))} | "
                     f"{fmt(weighted(by, W_ALL))} | {n} | {nj} | {nf} | {fmt(sum(calls) / len(calls) if calls else None)} |")


def show(run_dir, chars):
    d = os.path.join(run_dir, "baselines")
    for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not fn.endswith(".traces.jsonl"):
            continue
        rows = read_jsonl(os.path.join(d, fn))
        if not rows:
            continue
        r = next((x for x in rows if x.get("error") is None), rows[0])
        print(f"\n======== {fn}  {r['key']}  prediction: {r.get('prediction')!r}  error: {r.get('error')}")
        print(json.dumps(r.get("trace"), ensure_ascii=False, indent=1)[:chars])


def unfiltered_means(upool, n_models, passed, measured, gate):
    """DESIGN 13.9 (fixed before the second run): the ladder's means over the models on the unfiltered questions,
    the base (4u or 4un, whichever is higher without an oracle) and the gate on these questions."""
    def rows_with(a, b):
        return [(r, k) for _, r, k in upool if any((kk, a) in r and (kk, b) in r for kk in k)]

    L = ["", "Means over the models on the unfiltered questions (the same questions for every model; the intervals "
             "resample them jointly):", "", "| quantity | categories | mean, pp (95% CI) | models |", "|---|---|---|---|"]
    out = {}
    for key, label, a, b, w, cats in (
            ("4u", "4u − 2r", "4u", "2r", W_ALL, "whole KB"),
            ("4un", "4un − 2r", "4un", "2r", W_ALL, "whole KB"),
            ("4ug", "4ug − 2r (4u + gold names)", "4ug", "2r", W_GAP, "gaps"),
            ("4ung", "4ung − 2r (4un + gold names)", "4ung", "2r", W_GAP, "gaps"),
            ("kbonly", "4ung − 4ug (the KB-only sentence left out, names given)", "4ung", "4ug", W_GAP, "gaps"),
            ("name", "4ug − 4u (what naming costs)", "4ug", "4u", W_GAP, "gaps"),
            ("value", "4uv − 4u (what search and reading cost)", "4uv", "4u", W_GAP, "gaps"),
            ("both", "4ugv − 4u (both)", "4ugv", "4u", W_GAP, "gaps")):
        rows = rows_with(a, b)
        p = pooled(rows, a, b, w) if rows else None
        out[key] = (p, len(rows))
        L.append(f"| {label} | {cats} | {fmt_diff(p)} | {len(rows)} |")
    (pu, nu), (pn, nn) = out["4u"], out["4un"]
    base = "4un" if (pu and pn and nu == nn and pn[0] > pu[0]) else "4u"
    g, ng = out["4ug" if base == "4u" else "4ung"]
    L += ["", f"DESIGN 13.9: the base is {base} (the higher of 4u and 4un on the whole KB, no oracle). "
              f"Gate on these questions: {base} + gold names − 2r on the gaps, mean of all {n_models} models, "
              f">= {gate:+.1f} pp."]
    if g is None or ng < n_models:
        L.append(f"Not decided yet: {ng} of {n_models} models have it.")
    else:
        ok = g[0] >= gate
        sel = passed >= math.ceil(0.75 * n_models) if measured == n_models else None   # 13.3: three of four
        L.append(f"Mean {g[0]:+.1f} pp: {'pass' if ok else 'fail'} on the unfiltered questions. "
                 + ("The held-out gate (13.3) is not decided yet." if sel is None else
                    f"With the held-out gate ({passed} of {measured}, {'pass' if sel else 'fail'}): "
                    + ("build the naming method, on " + base + "." if (ok and sel) else
                       "do not build the naming method" + (" (it stands only on the selected questions)." if sel else ".")))
                 )
        (pv, _), (pg, _) = out["value"], out["name"]
        if pv and pg:
            L.append("Where it is stuck on these questions (13.3's reading, on the means): "
                     + ("search and reading" if pv[0] > pg[0] else "naming") + f" ({pv[0]:+.1f} vs {pg[0]:+.1f}).")
    return L


def method_section(upool, spool, n_models):
    """DESIGN 13.11 (fixed before the run of 5s / 5sn): the slot chain against 2r and 4un."""
    def rows_with(pool, a, b):
        return [(r, k) for _, r, k in pool if any((kk, a) in r and (kk, b) in r for kk in k)]

    if not any(any(c in {cc for (_, cc) in r} for c in NEW) for _, r, _ in upool + spool):
        return []
    L = ["", "## The method: the question as a chain of KB slots with variables (DESIGN 13.11)", "",
         "Unfiltered questions, means over the models (the same questions for every model; the intervals resample "
         "them jointly):", "", "| quantity | categories | mean, pp (95% CI) | models |", "|---|---|---|---|"]
    out = {}
    for key, label, a, b, w, cats in (
            ("gap", "5s − 2r", "5s", "2r", W_GAP, "gaps"),
            ("all", "5s − 2r", "5s", "2r", W_ALL, "whole KB"),
            ("base", "5s − 4un (what the chain adds to its base)", "5s", "4un", W_GAP, "gaps"),
            ("left", "4ung − 5s (naming ceiling still left)", "4ung", "5s", W_GAP, "gaps"),
            ("ngap", "5sn − 2r", "5sn", "2r", W_GAP, "gaps"),
            ("nall", "5sn − 2r", "5sn", "2r", W_ALL, "whole KB"),
            ("out", "5s − 5sn (the way out: a guess when a slot stays unbound)", "5s", "5sn", W_ALL, "whole KB")):
        rows = rows_with(upool, a, b)
        p = pooled(rows, a, b, w) if rows else None
        out[key] = (p, len(rows))
        L.append(f"| {label} | {cats} | {fmt_diff(p)} | {len(rows)} |")
    L += ["", "Held-out (selected) questions, per model:", "",
          "| model | 5s − 2r, gaps | 5s − 2r, whole KB | 5sn − 2r, gaps | 5s − 4un, gaps |", "|---|---|---|---|---|"]
    for tag, recs, keys in spool:
        cells = [paired(recs, keys, "5s", "2r", W_GAP), paired(recs, keys, "5s", "2r", W_ALL),
                 paired(recs, keys, "5sn", "2r", W_GAP), paired(recs, keys, "5s", "4un", W_GAP)]
        if any(cells):
            L.append(f"| {tag} | " + " | ".join(fmt_diff(c) for c in cells) + " |")
    (g, ng), (w, nw) = out["gap"], out["all"]
    L += ["", "DESIGN 13.11: the method works if, on the unfiltered questions and over all models, 5s − 2r on the gaps "
              "is at least +3.0 pp with its interval above 0, and 5s − 2r on the whole KB is not below 0."]
    if g is None or w is None or ng < n_models or nw < n_models:
        L.append(f"Not decided yet: {min(ng, nw)} of {n_models} models have 5s and 2r on the unfiltered questions.")
    else:
        ok = g[0] >= 3.0 and g[1] > 0 and w[0] >= 0
        L.append(f"Gaps {g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}], whole KB {w[0]:+.1f}: "
                 + ("the method works (13.11)." if ok else "not shown (13.11): read the funnel (where 5s still breaks)."))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--ckpt", default="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.2")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--heldout", default="heldout_verify.json")
    ap.add_argument("--gate", type=float, default=5.0, help="4ug - 2r on the gaps, pp: naming worth working on")
    ap.add_argument("--np-margin", type=float, default=20.0, help="design check 2: NP this far below 2r is flagged")
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", default=None)
    ap.add_argument("--chars", type=int, default=1500)
    a = ap.parse_args()
    if a.show:
        show(a.show, a.chars)
        return
    L = ["# Published methods next to 2r, the oracle ladder of 4u, and three checks of the design", "",
         "Semantic judge scores (%), on each model's first held-out questions per category; every row of a table is on "
         "the same questions. *gaps* = NA, NB, NN and *whole KB* = all four, weighted as in the whole train-only KB. "
         "Methods run with their own code and settings (kbgap/baselines/); what the adapters change is listed there.", "",
         "The reference is 2r (search + the instruction to go back to the KB). 4u was not confirmed on the held-out "
         "questions (DESIGN section 12): it is a row here and the base of the oracle ladder, not a claim.", ""]
    ck = None
    if a.ckpt_dir and os.path.isdir(a.ckpt_dir):
        ck = load_scores(os.path.join(a.ckpt_dir, "baselines"))
        tag = a.ckpt.split("/")[-1]
        rp = os.path.join(a.ckpt_dir, "baselines", f"repro_{tag}.jsonl")
        L += ["## Design check 1 — the environment (Search-R1's released checkpoint, random FlashRAG 2Wiki dev questions)", ""]
        rows = [r for r in read_jsonl(rp) if not r.get("error")]
        if rows:
            em = sum(r["em"] for r in rows) / len(rows)
            se = math.sqrt(em * (1 - em) / len(rows))
            paper = PAPER_EM.get(a.ckpt)
            ok = paper is not None and abs(em - paper) <= max(0.03, 1.96 * se)
            L += [f"| checkpoint | n | EM (ours) | 95% CI | EM (paper) | verdict |", "|---|---|---|---|---|---|",
                  f"| {tag} | {len(rows)} | {em:.3f} | [{em - 1.96 * se:.3f}, {em + 1.96 * se:.3f}] | "
                  f"{fmt(paper, 3) if paper is not None else '—'} | "
                  f"{'PASS: the environment reproduces the paper' if ok else 'CHECK: differs from the paper — look at the retriever and the prompt before trusting any number below'} |", ""]
            by_type = defaultdict(list)
            for r in rows:
                by_type[r.get("type") or "?"].append(r["em"])
            L.append("By 2Wiki question type: " + ", ".join(f"{t} {100 * sum(v) / len(v):.1f} (n={len(v)})"
                                                         for t, v in sorted(by_type.items())))
            L.append("")
        else:
            L += ["(not run yet)", ""]

    gate_rows, np_rows, unf_rows, cmp_rows, ugate_rows, upool, spool = [], [], [], [], [], [], []
    for rd in a.run_dirs:
        tag = os.path.basename(os.path.normpath(rd))
        keys = question_keys(rd, a.heldout, a.n)
        if not keys:
            L += [f"## {tag}", "", f"(no held-out list in {rd}/trainkb)", ""]
            continue
        recs = {}
        for sub in ("trainkb", "baselines"):
            if os.path.isdir(os.path.join(rd, sub)):
                recs.update(load_scores(os.path.join(rd, sub)))
        if ck:
            recs.update({k: v for k, v in ck.items() if k[0] in keys})
        L += [f"## {tag}", ""]
        model_table(tag, recs, keys, OURS + NEW + ORACLE + METHODS, L)
        spool.append((tag, recs, keys))
        L.append("")
        nli = paired(recs, keys, "B:migres+nli", "B:migres", W_ALL)
        if nli:
            L += [f"MIGRES's entailment filter, on − off (whole KB, same questions): {fmt_diff(nli)}. "
                  "Small: leaving it out for the 32B models costs little. Large: read the 32B MIGRES rows with that in mind.", ""]
        gog = [recs[(k, "B:gog")] for k in keys if (k, "B:gog") in recs]
        if gog:
            nk = sum(bool(r.get("no_kg_answer")) for r in gog)
            L += [f"GoG answered from the question alone (its own fallback, no KG) on {nk} of {len(gog)} questions; "
                  "its KG steps failed to parse or ran out.", ""]
        # paired differences against 2r (positive: the method does better than 2r)
        L += ["Paired differences, pp (95% CI): method − 2r on the whole KB and on the gaps, and method − 4u.", "",
              "| method | method − 2r | method − 2r, gaps only | method − 4u |", "|---|---|---|---|"]
        for m in METHODS + ("4u", "4p", "4un") + NEW:
            p1, p2, p3 = (paired(recs, keys, m, "2r", W_ALL), paired(recs, keys, m, "2r", W_GAP),
                          paired(recs, keys, m, "4u", W_ALL) if m != "4u" else None)
            if p1 or p3:
                L.append(f"| {NAMES[m]} | {fmt_diff(p1)} | {fmt_diff(p2)} | {fmt_diff(p3)} |")
                if p1:
                    cmp_rows.append((tag, m, p1))
        L.append("")
        g = paired(recs, keys, "4ug", "2r", W_GAP)
        v = paired(recs, keys, "4uv", "4u", W_GAP)
        gv = paired(recs, keys, "4ugv", "4u", W_GAP)
        gn = paired(recs, keys, "4ug", "4u", W_GAP)
        gate_rows.append((tag, g, gn, v, gv))
        by2r = acc(recs, keys, "2r", ("NP",))["NP"]
        for m in KG_METHODS:                      # Search-R1 has no KB: NP tests no adapter of it
            bym = acc(recs, keys, m, ("NP",))["NP"]
            if by2r and bym:
                np_rows.append((tag, m, 100 * sum(bym) / len(bym), 100 * sum(by2r) / len(by2r), len(bym)))
        # design check 3
        uf = os.path.join(rd, "trainkb_unfiltered", "selection.jsonl")
        if os.path.exists(uf):
            ukeys = listed_keys(uf, 0)
            urecs = {}
            for sub in ("trainkb_unfiltered", "baselines_unfiltered"):
                if os.path.isdir(os.path.join(rd, sub)):
                    urecs.update(load_scores(os.path.join(rd, sub)))
            if a.ckpt_dir and os.path.isdir(os.path.join(a.ckpt_dir, "baselines_unfiltered")):
                urecs.update({k: x for k, x in load_scores(os.path.join(a.ckpt_dir, "baselines_unfiltered")).items()
                              if k[0] in ukeys})
            for m in ("4u", "4un") + NEW + METHODS:
                pf, pu = paired(recs, keys, m, "2r", W_ALL), paired(urecs, ukeys, m, "2r", W_ALL)
                if pf or pu:
                    unf_rows.append((tag, m, pf, pu))
            L += [f"Unfiltered sample ({len(ukeys)} questions, none of the selection's filters):", ""]
            model_table(tag + " (unfiltered)", urecs, ukeys, ("2r", "4u", "4un", "4ung") + NEW + ORACLE + METHODS, L)
            L.append("")
            upool.append((tag, urecs, ukeys))
            ugate_rows.append((tag, paired(urecs, ukeys, "4ug", "2r", W_GAP), paired(urecs, ukeys, "4ug", "4u", W_GAP),
                               paired(urecs, ukeys, "4uv", "4u", W_GAP), paired(urecs, ukeys, "4ugv", "4u", W_GAP)))

    L += ["## The oracle ladder of 4u (gaps only, pp, 95% CI)", "",
          f"Gate written before the run: if knowing the names of the missing facts does not lift 4u at least "
          f"{a.gate:+.0f} pp over 2r, methods that improve naming are not worth building.", "",
          "| model | 4u+gold names − 2r (gate) | 4u+gold names − 4u (what naming costs) | 4u+gold values − 4u (what search+reading cost) | 4u+both − 4u (ceiling) | gate |",
          "|---|---|---|---|---|---|"]
    passed = 0
    for tag, g, gn, v, gv in gate_rows:
        ok = g is not None and g[0] >= a.gate
        passed += ok
        L.append(f"| {tag} | {fmt_diff(g)} | {fmt_diff(gn)} | {fmt_diff(v)} | {fmt_diff(gv)} | "
                 f"{'pass' if ok else ('—' if g is None else 'fail')} |")
    if len(gate_rows) > 1 and any(r[i] is not None for r in gate_rows for i in range(1, 5)):
        cols = [mean_independent([r[i] for r in gate_rows]) for i in range(1, 5)]
        L.append("| mean of the models (each on its own questions) | " + " | ".join(fmt_diff(c) for c in cols) + " | |")
    measured = sum(g is not None for _, g, _, _, _ in gate_rows)
    if measured:
        L += ["", f"Gate passed for {passed} of {measured} models"
                  + (f" ({len(gate_rows) - measured} without 2r or 4ug episodes yet)." if measured < len(gate_rows) else ".")]
    if any(g is not None for _, g, _, _, _ in ugate_rows):
        L += ["", "The same ladder on the unfiltered questions (no selection filter; the gate is decided above, this "
                  "says whether it holds without the selection):", "",
              "| model | 4u+gold names − 2r | 4u+gold names − 4u | 4u+gold values − 4u | 4u+both − 4u |",
              "|---|---|---|---|---|"]
        for tag, g, gn, v, gv in ugate_rows:
            if g is not None or v is not None:
                L.append(f"| {tag} | {fmt_diff(g)} | {fmt_diff(gn)} | {fmt_diff(v)} | {fmt_diff(gv)} |")
    if upool:
        L += unfiltered_means(upool, len(gate_rows), passed, measured, a.gate)
    L += method_section(upool, spool, len(gate_rows))
    L += ["", "## Design check 2 — the KB connection (NP: nothing is missing)", "",
          f"A method that is far below 2r on NP fails at reading the KB, not at the gaps: its gap numbers say little "
          f"until that is fixed (flag: more than {a.np_margin:.0f} pp below).", "",
          "| model | method | NP: method | NP: 2r | n | flag |", "|---|---|---|---|---|---|"]
    for tag, m, x, y, n in np_rows:
        L.append(f"| {tag} | {NAMES[m]} | {x:.1f} | {y:.1f} | {n} | {'CHECK the KB adapter (traces)' if x < y - a.np_margin else 'ok'} |")
    L += ["", "## Design check 3 — selection bias (method − 2r, whole KB, pp): held-out (selected) vs unfiltered", "",
          "If a method's difference to 2r grows or flips sign without the selection's filters, the selection (which "
          "keeps questions the model can solve with the KB) disfavours that method.", "",
          "| model | method | selected | unfiltered |", "|---|---|---|---|"]
    for tag, m, pf, pu in unf_rows:
        L.append(f"| {tag} | {NAMES[m]} | {fmt_diff(pf)} | {fmt_diff(pu)} |")
    if not unf_rows:
        L.append("| (not run) | | | |")
    L += ["", "## Across models: method − 2r (whole KB, pp)", "", "| method | " + " | ".join(
        sorted({t for t, _, _ in cmp_rows})) + " |", "|---" * (1 + len({t for t, _, _ in cmp_rows})) + "|"]
    tags = sorted({t for t, _, _ in cmp_rows})
    for m in METHODS + ("4u", "4p", "4un"):
        cells = []
        for t in tags:
            p = next((p for tt, mm, p in cmp_rows if tt == t and mm == m), None)
            cells.append("—" if p is None else f"{p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}]")
        if any(c != "—" for c in cells):
            L.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[report] wrote {a.out}")


if __name__ == "__main__":
    main()
