"""How much the runs searched, and how much of it was for facts the KB already had.
No model calls, CPU only: reads the records the runs wrote (<model>-w18/<sub>/episodes.jsonl).

1. Cost per question, every condition. searches = the search tool + every search inside kb_fill / kb_chain;
   tool calls = what the budget counts (each search inside kb_fill is one call); model calls = the agent's
   turns + the reading step of kb_fill (one per search) + triple checks, as in the main report. Whole KB: the
   four categories weighted 26.3 / 16.1 / 27.5 / 30.0, as in the main report. NP questions have every fact in
   the KB, so any search there is extra.
2. Where the searches of kb_fill went (the conditions that fill: 4un, 4ung, 5s, 5sn), by the chain fact each
   fill was about (the run's own attribution, field "hop"):
     missing      a chain fact the train-only KB lacks: the search the method exists for
     KB has it    a chain fact the KB has that the KB check missed (the name or the relation was written
                  differently from the KB's), so it was searched for: an extra search
     off chain    not a chain fact (another relation, another entity, a wrong bridge)
   KB answered: % of the fills on facts the KB has that the KB answered with no search, hop 1 · hop 2.
   KB missed because of: relation (it did not map to the KB's relation) · name (the relation did; the name
   did not resolve to the KB entity).
3. For 5c (no kb_lookup): hop-1 fills on facts the KB has, by how the subject was written. Without kb_lookup
   the agent can start only from the name as the question writes it, so "as in the question" is the estimate
   for 5c; "otherwise" covers names taken from a kb_lookup result or written from memory.
Within a model every number is on the questions that all listed conditions have (the last record of a
question counts, as in the main report).

usage: python scripts/search_stats.py RUNS_DIR [--sub trainkb_unfiltered] [--conds 2r,4un,4ung,5s,5sn]
                               [--examples 3] [--out FILE]
"""
import argparse, glob, json, os, re
from collections import defaultdict

CATS = ("NP", "NA", "NB", "NN")
WEIGHT = {"NP": 26.3, "NA": 16.1, "NB": 27.5, "NN": 30.0}
MISSING = {"NP": (), "NA": (1,), "NB": (2,), "NN": (1, 2)}
KINDS = ("missing", "has", "off")


def jsonl(path):
    """Records of a JSONL file; a line still being written by a running job is skipped."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def words(x):
    """Lower case, letters and digits only; text in parentheses stays (as words)."""
    return " ".join(re.sub(r"[^0-9a-zÀ-￿]+", " ", str(x or "").lower()).split())


def rel_key(x):
    """A relation as kbgap.agent._key compares it: a trailing "(...)" dropped, then case and punctuation."""
    return words(re.sub(r"\s*\([^)]*\)\s*$", "", str(x or "")))


def as_in_question(name, question):
    w = words(name)
    return bool(w) and f" {w} " in f" {words(question)} "


def load(d, sub, conds):
    """{condition: [episode]} on the questions that every listed condition that ran has."""
    base = os.path.join(d, sub)
    hv = os.path.join(base, "heldout_verify.json")
    keep = set(json.load(open(hv))["qids"]) if (sub == "trainkb" and os.path.exists(hv)) else None
    by = defaultdict(dict)
    for e in jsonl(os.path.join(base, "episodes.jsonl")):
        c = e.get("condition")
        if c not in conds or e.get("variant") not in CATS or e.get("rmode", "R+") != "R+":
            continue
        if keep is not None and e.get("qid") not in keep:
            continue
        by[c][e["key"]] = e
    have = [c for c in conds if by.get(c)]
    if not have:
        return {}
    common = set.intersection(*(set(by[c]) for c in have))
    return {c: [by[c][k] for k in sorted(common)] for c in have}


def searches(e):
    return int((e.get("calls") or {}).get("search", 0)) + int(e.get("fill_searches") or 0)


def model_calls(e):
    return (e.get("n_turns") or 0) + (e.get("fill_llm_calls") or 0) + (e.get("judge_calls") or 0)


def gold_fact(e, hop):
    """(subject, relation, page title) of chain fact 1 or 2, as the KB writes it."""
    t1, t2 = e.get("t1") or [None] * 3, e.get("t2") or [None] * 3
    return (t1[0], t1[1], e.get("title0")) if hop == 1 else (t2[0], t2[1], e.get("title1"))


def kind(e, f):
    h = f.get("hop")
    if h is None:
        return "off"
    return "missing" if h in MISSING[e["variant"]] else "has"


def miss_reason(e, f):
    """Why the KB check missed a fact the KB has: the relation did not map to the KB's, else the name."""
    _, r, _ = gold_fact(e, f["hop"])
    return "relation" if rel_key(f.get("relation")) != rel_key(r) else "name"


def nsearch(f):
    n = len(f.get("tries") or [])
    return f"{n} search" + ("" if n == 1 else "es")


def weighted(per_cat):
    """Whole-KB mean from {category: (sum, n)}."""
    w = sum(WEIGHT[c] for c, (_, n) in per_cat.items() if n)
    return sum(WEIGHT[c] * s / n for c, (s, n) in per_cat.items() if n) / w if w else None


def f2(x):
    return "—" if x is None else f"{x:.2f}"


def pct(a, b):
    return f"{100 * a / b:.0f}" if b else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--sub", default="trainkb_unfiltered")
    ap.add_argument("--conds", default="2r,4un,4ung,5s,5sn")
    ap.add_argument("--examples", type=int, default=0, help="per model and condition: N fills on facts the KB has that it missed")
    ap.add_argument("--out", default="")
    ap.add_argument("--weights", default="", help="NP,NA,NB,NN weights of the whole-KB columns (default: 2Wiki's)")
    a = ap.parse_args()
    if a.weights:                                  # another dataset (scripts/metaqa.sh): its own category shares
        WEIGHT.update(zip(("NP", "NA", "NB", "NN"), (float(x) for x in a.weights.split(","))))
    conds = a.conds.split(",")

    t1 = ["| model | cond | n | searches / q: NP · NA · NB · NN · whole KB | any search, %: NP · whole KB "
          "| kb_lookup / q | tool calls / q | model calls / q |", "|---|---|---|---|---|---|---|---|"]
    t2 = ["| model | cond | cat | n | searches / q: missing · KB has it · off chain "
          "| KB answered, % (fills): hop 1 · hop 2 | KB missed because of, %: relation · name (misses) |",
          "|---|---|---|---|---|---|---|"]
    t3 = ["| model | cond | as in the question: fills · KB answered % | otherwise: fills · KB answered % |",
          "|---|---|---|---|"]
    ex, mismatch = [], 0

    for d in sorted(glob.glob(os.path.join(a.runs, "*-w18"))):
        tag = os.path.basename(d)
        data = load(d, a.sub, conds)
        for c in conds:
            es = data.get(c)
            if not es:
                continue
            cat = {v: [e for e in es if e["variant"] == v] for v in CATS}
            for e in es:
                if sum(len(f.get("tries") or []) for f in e.get("fills") or []) != int(e.get("fill_searches") or 0):
                    mismatch += 1

            def per(fn):
                return {v: (sum(fn(e) for e in cat[v]), len(cat[v])) for v in CATS}

            s = per(searches)
            anys = per(lambda e: searches(e) > 0)
            t1.append(f"| {tag} | {c} | {len(es)} | "
                      + " · ".join(f2(s[v][0] / s[v][1] if s[v][1] else None) for v in CATS)
                      + f" · {f2(weighted(s))} | {pct(*anys['NP'])} · "
                      + (f"{100 * weighted(anys):.0f}" if weighted(anys) is not None else "—")
                      + f" | {f2(weighted(per(lambda e: int((e.get('calls') or {}).get('kb_lookup', 0)))))}"
                      + f" | {f2(weighted(per(lambda e: int(e.get('n_tool_calls') or 0))))}"
                      + f" | {f2(weighted(per(model_calls)))} |")

            if not any(e.get("fills") for e in es):
                continue
            q_in, q_out = [0, 0], [0, 0]           # [fills, answered by the KB]
            for v in CATS:
                n = len(cat[v])
                if not n:
                    continue
                srch = {k: 0 for k in KINDS}
                has = {1: [0, 0], 2: [0, 0]}         # hop -> [fills, answered by the KB]
                why = {"relation": 0, "name": 0}
                for e in cat[v]:
                    for f in e.get("fills") or []:
                        k = kind(e, f)
                        srch[k] += len(f.get("tries") or [])
                        if k != "has":
                            continue
                        hit = f.get("result") == "exists"
                        has[f["hop"]][0] += 1
                        has[f["hop"]][1] += hit
                        if f["hop"] == 1:
                            box = q_in if as_in_question(f.get("subject"), e.get("question")) else q_out
                            box[0] += 1
                            box[1] += hit
                        if not hit:
                            r = miss_reason(e, f)
                            why[r] += 1
                            if sum(1 for x in ex if x[0] == (tag, c)) < a.examples:
                                gs, gr, gt = gold_fact(e, f["hop"])
                                title = f" (page: {gt})" if gt and words(gt) != words(gs) else ""
                                ex.append(((tag, c), f"- {tag} · {c} · {v} hop {f['hop']}: wrote [{f.get('subject')} | "
                                                     f"{f.get('relation_said') or f.get('relation')}] → KB has [{gs} | {gr}]"
                                                     f"{title} · {r} · {f.get('result')}, {nsearch(f)} · "
                                                     f"Q: {e.get('question')}"))
                misses = sum(why.values())
                t2.append(f"| {tag} | {c} | {v} | {n} | "
                          + " · ".join(f"{srch[k] / n:.2f}" for k in KINDS)
                          + " | " + " · ".join(f"{pct(has[h][1], has[h][0])} ({has[h][0]})" for h in (1, 2))
                          + f" | {pct(why['relation'], misses)} · {pct(why['name'], misses)} ({misses}) |")
            t3.append(f"| {tag} | {c} | {q_in[0]} · {pct(q_in[1], q_in[0])} | {q_out[0]} · {pct(q_out[1], q_out[0])} |")

    L = [f"# How much the runs searched ({a.sub})", "",
         "## 1. Cost per question", "",
         "Searches: the search tool + every search inside kb_fill / kb_chain. Any search on NP is extra: the KB has "
         "both facts there. Whole KB: categories weighted as in the main report.", ""] + t1 + [
         "", "## 2. Where the searches of kb_fill went", "",
         "Missing: for a chain fact the KB lacks. KB has it: for a chain fact the KB has, which the KB check missed "
         "(the extra searches). Off chain: for a fact that is not on the chain. KB answered: % of the fills on facts "
         "the KB has that the KB answered with no search (number of such fills). KB missed because of: the relation "
         "did not map to the KB's · it did and the name did not resolve.", ""] + t2 + [
         "", "## 3. For 5c: hop-1 fills on facts the KB has (NP, NB), by how the subject was written", "",
         "As in the question: the name as the question writes it (all that 5c allows without kb_lookup). Otherwise: "
         "a name from a kb_lookup result or from memory.", ""] + t3
    if mismatch:
        L += ["", f"Note: on {mismatch} episodes the searches of the fills do not add up to fill_searches."]
    if ex:
        L += ["", "## Examples: fills on facts the KB has that the KB missed", ""] + [x for _, x in ex]
    text = "\n".join(L)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
