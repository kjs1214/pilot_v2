"""Where filling breaks, from records the runs already wrote (no model calls, CPU only).

For every gap question (NA, NB, NN) of a fill condition (4u, 4un, 4ug, 5s, 5c, ...), each kb_fill call (also the
ones kb_chain makes) already carries
  hop            which chain fact it was about (None: a slot that is not on the chain)
  src_retrieved  a passage judged at selection to state that fact was among those retrieved for it
  correct        the value it wrote matches the gold one
so a question passes four stages in order:
  named     every missing chain fact got a kb_fill call
  found     ... and for each, a passage stating it was retrieved
  read      ... and for each, the right value was written
  answered  the final answer is right (semantic judge if run, else exact match / alias)
The first stage a wrongly answered question fails at is where it broke. A second table says why a missing
fact was not named. 4ug gets the names, so its
"named" says whether the agent used them. Observational, not an intervention: the oracle ladder says how much
fixing a stage would gain; this says where the failures sit.

usage: python scripts/funnel.py RUNS_DIR [--sub trainkb] [--conds 4u,4un,4ug] [--out FILE]
  e.g. python scripts/funnel.py runs --sub trainkb_heldout --conds 4un,5c,5cn   (DESIGN 13.13)
  RUNS_DIR holds <model>-w18/<sub>/episodes.jsonl (and semantic.jsonl, heldout_verify.json when present).
  On trainkb the questions are the held-out ones; on trainkb_unfiltered "found" uses candidate passages that
  were not judged, so read it loosely there.
"""
import argparse, difflib, glob, json, os, re
from collections import Counter, defaultdict

MISSING = {"NA": (1,), "NB": (2,), "NN": (1, 2)}
WEIGHT = {"NA": 16.1, "NB": 27.5, "NN": 30.0}
STAGES = ("named", "found", "read", "answered")


def jsonl(path):
    """Records of a JSONL file; a line still being written by a running job is skipped."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def _norm(x):
    return re.sub(r"\s+", " ", re.sub(r"\(.*?\)", "", str(x or ""))).strip().lower()


def naming_kind(e, fills, per, hops):
    """Why a missing fact was not named (only called when it was not):
    unknown / answered  no kb_fill call at all, then answered "unknown" / answered anyway
    same subject        a kb_fill on the right entity but another relation (e.g. a compound relation left whole)
    other subject       a kb_fill on another entity (e.g. a similar name), relation aside
    one of two          NN: one missing fact named, the other not (often: no bridge to name it with)
    other               kb_fill only on chain facts that were not missing"""
    if len(hops) == 2 and any(per[h] for h in hops):
        return "one of two"
    if not fills:
        return "unknown" if e.get("unknown") else "answered"
    off = [f for f in fills if f.get("hop") is None]
    if off:
        gap_subject = _norm((e.get("gap") or [None])[0])
        if any(_norm(f.get("subject")) == gap_subject for f in off):
            return "same subject"
        return "near name" if any(near(f.get("subject"), gap_subject) for f in off) else "other subject"
    return "other"


def near(a, b):
    """The same entity written another way, probably: one name contains the other, or they are close in spelling."""
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return False
    return a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def stage_of(e):
    """(passed stages, details) for one episode."""
    fills = e.get("fills") or []
    hops = MISSING[e["variant"]]
    per = {h: [f for f in fills if f.get("hop") == h] for h in hops}
    named = all(per[h] for h in hops)
    kind = None if named else naming_kind(e, fills, per, hops)
    # found: a passage stating it was retrieved, or the right value got written anyway (from another passage)
    found = named and all(any(f.get("src_retrieved") or f.get("correct") for f in per[h]) for h in hops)
    read = found and all(any(f.get("correct") for f in per[h]) for h in hops)
    wrong_value = any(f.get("correct") is False for h in hops for f in per[h])
    return dict(named=named, found=found, read=read, answered=bool(e["score"]), wrong_value=wrong_value,
                off_chain=sum(f.get("hop") is None for f in fills), kind=kind)


def first_break(s):
    if s["answered"]:
        return None
    for st in ("named", "found", "read"):
        if not s[st]:
            return st
    return "answered"


def pct(a, b):
    return f"{100 * a / b:.0f}" if b else "—"


def model_rows(d, sub, conds):
    base = os.path.join(d, sub)
    eps = jsonl(os.path.join(base, "episodes.jsonl"))
    sem = {(r["key"], r["condition"]): r["sem"] for r in jsonl(os.path.join(base, "semantic.jsonl"))}
    hv = os.path.join(base, "heldout_verify.json")
    keep = set(json.load(open(hv))["qids"]) if (sub == "trainkb" and os.path.exists(hv)) else None
    out = defaultdict(list)
    seen = set()
    for e in eps:
        c, v = e.get("condition"), e.get("variant")
        if c not in conds or v not in MISSING or e.get("rmode", "R+") != "R+":
            continue
        if keep is not None and e["qid"] not in keep:
            continue
        k = (e["key"], c)
        if k in seen:
            continue
        seen.add(k)
        e["score"] = float(bool(sem[k])) if k in sem else float(bool(e.get("em")) or bool(e.get("alias")))
        st = stage_of(e)
        st["example"] = example(e, st)
        out[(c, v)].append(st)
    return out


def example(e, st):
    """One line for --examples: the missing fact and what the agent filled instead."""
    if st["named"]:
        return None
    g = e.get("gap") or ["?", "?"]
    tried = "; ".join(f"{f.get('subject')} | {f.get('relation')}" for f in (e.get("fills") or [])[:3]) or "(no kb_fill)"
    return f"missing: {g[0]} | {g[1]}  ←  filled: {tried}  ·  answer: {'right' if e['score'] else 'wrong'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--sub", default="trainkb")
    ap.add_argument("--conds", default="4u,4un,4ug")
    ap.add_argument("--out", default="")
    ap.add_argument("--examples", type=int, default=0, help="print up to N not-named examples per condition, category and kind")
    ap.add_argument("--weights", default="", help="NA,NB,NN weights of the 'gaps (weighted)' rows (default: 2Wiki's)")
    a = ap.parse_args()
    if a.weights:                                  # another dataset (scripts/metaqa.sh): its own category shares
        WEIGHT.update(zip(("NA", "NB", "NN"), (float(x) for x in a.weights.split(","))))
    conds = a.conds.split(",")
    L = [f"# Where filling breaks ({a.sub})", "",
         "Funnel: % of gap questions that pass each stage (each stage of those that passed the one before). "
         "Breaks: where the wrongly answered ones first failed, % of them. Wrong value: wrote a wrong value "
         "for a missing fact, % of questions.", ""]
    for d in sorted(glob.glob(os.path.join(a.runs, "*-w18"))):
        rows = model_rows(d, a.sub, conds)
        if not rows:
            continue
        L += [f"## {os.path.basename(d)}", "",
              "| cond | cat | n | named | found / named | read / found | answered / read | answered, not read "
              "| breaks: named · found · read · after reading | wrong value |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c in conds:
            agg = Counter()
            for v in ("NA", "NB", "NN"):
                ss = rows.get((c, v), [])
                if not ss:
                    continue
                n = len(ss)
                nm = sum(s["named"] for s in ss)
                fd = sum(s["found"] for s in ss)
                rd = sum(s["read"] for s in ss)
                ans_rd = sum(s["answered"] and s["read"] for s in ss)
                ans_nr = sum(s["answered"] and not s["read"] for s in ss)
                br = Counter(first_break(s) for s in ss if not s["answered"])
                nb = sum(br.values())
                wv = sum(s["wrong_value"] for s in ss)
                L.append(f"| {c} | {v} | {n} | {pct(nm, n)} | {pct(fd, nm)} | {pct(rd, fd)} | {pct(ans_rd, rd)} "
                         f"| {pct(ans_nr, n)} | {pct(br['named'], nb)} · {pct(br['found'], nb)} · {pct(br['read'], nb)} "
                         f"· {pct(br['answered'], nb)} | {pct(wv, n)} |")
                for st, x in (("named", br["named"]), ("found", br["found"]), ("read", br["read"]),
                              ("answered", br["answered"])):
                    agg[st] += WEIGHT[v] * (x / n)
            tot = sum(agg.values())
            if tot:
                L.append(f"| {c} | gaps (weighted) | | | | | | | {pct(agg['named'], tot)} · {pct(agg['found'], tot)} · "
                         f"{pct(agg['read'], tot)} · {pct(agg['answered'], tot)} | |")
        L += ["", "Not named, by kind (% of the questions where a missing fact got no kb_fill call): no call at all, "
                  "then said unknown · answered anyway | a call on the right entity but another relation · on a name close "
                  "to it (one contains the other, or spelling 80% alike: probably the same entity written another way) · "
                  "on another entity | NN: one of the two named | other.", "",
              "| cond | cat | not named | no call: unknown · answered | same subject · near name · other subject "
              "| one of two | other |",
              "|---|---|---|---|---|---|---|"]
        for c in conds:
            for v in ("NA", "NB", "NN"):
                ss = [s for s in rows.get((c, v), []) if not s["named"]]
                if not ss:
                    continue
                k = Counter(s["kind"] for s in ss)
                n = len(ss)
                L.append(f"| {c} | {v} | {n} | {pct(k['unknown'], n)} · {pct(k['answered'], n)} "
                         f"| {pct(k['same subject'], n)} · {pct(k['near name'], n)} · {pct(k['other subject'], n)} "
                         f"| {pct(k['one of two'], n) if v == 'NN' else '—'} | {pct(k['other'], n)} |")
        if a.examples:
            L += ["", "Examples (not named):", ""]
            for c in conds:
                for v in ("NA", "NB", "NN"):
                    by = defaultdict(list)
                    for s in rows.get((c, v), []):
                        if s["example"]:
                            by[s["kind"]].append(s["example"])
                    for kind in ("near name", "other subject", "same subject", "answered", "unknown", "one of two"):
                        for ex in by[kind][:a.examples]:
                            L.append(f"- {c} {v} [{kind}] {ex}")
        L.append("")
    text = "\n".join(L)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
