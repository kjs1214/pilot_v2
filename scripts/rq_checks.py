"""Checks behind the RQ1 and RQ2 numbers, from the saved transcripts (no model needed).

python scripts/rq_checks.py runs/<tag>/pilot          -> prints and writes summary_rq_checks.md

RQ1  Is the gain of writing things down only "searching more"?
     1. accuracy by number of searches, per condition
     2. paired comparison restricted to questions where both conditions searched equally often
     3. finding vs using: was the answer ever on screen, and accuracy when it was / was not
RQ2  How do the KB conditions reach a correct answer after a first-hop gap (A, C)?
     4. after the bridge was found: looked it up in the KB, re-wrote the KB fact from a passage,
        or neither (read the answer off the passages)
"""
import argparse
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from behavior import lenient, measure, strict  # noqa: E402
from kbgap.pipeline import read_jsonl  # noqa: E402

BUCKETS = [("0-1", lambda n: n <= 1), ("2", lambda n: n == 2), ("3", lambda n: n == 3), ("4+", lambda n: n >= 4)]


def pct(x):
    return f"{100 * x:.1f}" if x is not None else "–"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def boot(d, b=4000, seed=0):
    rnd = random.Random(seed)
    n = len(d)
    m = sum(d) / n
    ms = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return m, ms[int(0.025 * b)], ms[int(0.975 * b)]


def ci(d, scale=100):
    if not d:
        return "–"
    m, lo, hi = boot(d)
    return f"{scale * m:+.1f} [{scale * lo:+.1f}, {scale * hi:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    a = ap.parse_args()
    eps = [e for e in read_jsonl(os.path.join(a.run_dir, "episodes.jsonl")) if e.get("messages")]
    for e in eps:
        e["_m"] = measure(e)
    L = [f"# RQ checks — {os.path.normpath(a.run_dir)}\n"]

    rq1 = defaultdict(dict)
    for e in eps:
        if e["condition"] in ("s0", "s0v", "s1", "s2") and e["rmode"] == "R+":
            rq1[e["condition"]][e["qid"]] = e
    if rq1:
        L.append("## 1. RQ1 — accuracy by number of searches (lenient %, n in brackets)\n")
        L.append("| condition | " + " | ".join(f"{b} searches" for b, _ in BUCKETS) + " | mean searches |")
        L.append("|---|" + "---|" * (len(BUCKETS) + 1))
        for c in ("s0", "s0v", "s1", "s2"):
            xs = list(rq1.get(c, {}).values())
            if not xs:
                continue
            cells = []
            for _, f in BUCKETS:
                g = [e for e in xs if f(e["_m"]["searches"])]
                cells.append(f"{pct(mean(map(lenient, g)))} ({len(g)})")
            L.append(f"| {c} | " + " | ".join(cells) + f" | {mean(e['_m']['searches'] for e in xs):.2f} |")

        L.append("\n## 2. RQ1 — paired, by how the two conditions' search counts compare (Δ accuracy, pp, 95% CI)\n")
        L.append("If the gain of s1 / s2 survives where both searched equally often, it is not only more searching.\n")
        L.append("| contrast | same number of searches: n, Δ lenient, Δ strict | first searched more: n, Δ lenient | first searched less: n, Δ lenient |")
        L.append("|---|---|---|---|")
        for b, c in (("s0", "s0v"), ("s0", "s1"), ("s0", "s2"), ("s0v", "s1"), ("s0v", "s2")):
            qs = sorted(set(rq1.get(b, {})) & set(rq1.get(c, {})))
            if not qs:
                continue
            same = [q for q in qs if rq1[c][q]["_m"]["searches"] == rq1[b][q]["_m"]["searches"]]
            more = [q for q in qs if rq1[c][q]["_m"]["searches"] > rq1[b][q]["_m"]["searches"]]
            less = [q for q in qs if rq1[c][q]["_m"]["searches"] < rq1[b][q]["_m"]["searches"]]

            def d(group, f=lenient):
                return [f(rq1[c][q]) - f(rq1[b][q]) for q in group]
            L.append(f"| {c} − {b} | {len(same)}, {ci(d(same))}, {ci(d(same, strict))} | "
                     f"{len(more)}, {ci(d(more))} | {len(less)}, {ci(d(less))} |")

        L.append("\n## 3. RQ1 — finding vs using\n")
        L.append("answer on screen = the gold answer appeared in a search result, a read passage or the agent's own "
                 "record at some point (a string match: an upper bound).\n")
        L.append("| condition | answer on screen (%) | accuracy when on screen | accuracy when never on screen |")
        L.append("|---|---|---|---|")
        for c in ("s0", "s0v", "s1", "s2"):
            xs = list(rq1.get(c, {}).values())
            if not xs:
                continue
            on = [e for e in xs if e["_m"]["answer_seen"]]
            off = [e for e in xs if not e["_m"]["answer_seen"]]
            L.append(f"| {c} | {pct(mean(e['_m']['answer_seen'] for e in xs))} | {pct(mean(map(lenient, on)))} "
                     f"(n={len(on)}) | {pct(mean(map(lenient, off)))} (n={len(off)}) |")
        for c in ("s0v", "s1", "s2"):
            qs = sorted(set(rq1.get("s0", {})) & set(rq1.get(c, {})))
            if qs:
                seen = ci([float(rq1[c][q]["_m"]["answer_seen"]) - float(rq1["s0"][q]["_m"]["answer_seen"]) for q in qs])
                both = [q for q in qs if rq1[c][q]["_m"]["answer_seen"] and rq1["s0"][q]["_m"]["answer_seen"]]
                L.append(f"\n{c} − s0: Δ answer on screen {seen} pp; among {len(both)} questions where both had the "
                         f"answer on screen, Δ accuracy {ci([lenient(rq1[c][q]) - lenient(rq1['s0'][q]) for q in both])} pp")

    rows = []
    for e in eps:
        if e["condition"] in ("2", "2r", "3") and e["variant"] in ("A", "C") and e["rmode"] == "R+" \
                and e["_m"]["back_to_kb"] is not None:
            rows.append(e)
    if rows:
        L.append("\n## 4. RQ2 — after the bridge was found (gaps A and C, R+): where did the second fact come from?\n")
        L.append("| gap | cond | n (bridge found) | looked it up in the KB | re-wrote the KB fact from a passage | "
                 "neither | accuracy: looked up / re-wrote / neither |")
        L.append("|---|---|---|---|---|---|---|")
        by = defaultdict(list)
        for e in rows:
            by[(e["variant"], e["condition"])].append(e)
        for (v, c), xs in sorted(by.items()):
            look = [e for e in xs if e["_m"]["back_to_kb"]]
            rew = [e for e in xs if not e["_m"]["back_to_kb"] and any(
                w.get("accepted") and w.get("on_chain") and not w.get("on_gap") for w in e.get("writes", []))]
            nei = [e for e in xs if e not in look and e not in rew]
            n = len(xs)
            L.append(f"| {v} | {c} | {n} | {pct(len(look) / n)} | {pct(len(rew) / n)} | {pct(len(nei) / n)} | "
                     f"{pct(mean(map(lenient, look)))} / {pct(mean(map(lenient, rew)))} / {pct(mean(map(lenient, nei)))} |")

    # ------------------------------------------------------------ 5: KB use with and without a gap
    from behavior import actions, same as same_name
    rows5 = defaultdict(list)
    for e in eps:
        if e["rmode"] == "R+" and e["condition"] in ("0s", "2", "2r", "3") and e["variant"] in ("A", "C"):
            rows5[(e["variant"] if e["condition"] != "0s" else "-", e["condition"])].append(e)
    if rows5:
        L.append("\n## 5. Does a gap make the agent stop using the KB? (R+)\n")
        L.append("0s: nothing is missing (the full KB, search available). A, C: the first-hop fact or relation is "
                 "missing; the second-hop fact is in the KB in every row. looked the bridge up = a kb_lookup of "
                 "the bridge entity at any point.\n")
        L.append("| gap | cond | n | looked the bridge up in the KB | searched at all | accuracy |")
        L.append("|---|---|---|---|---|---|")
        for (v, c), xs in sorted(rows5.items(), key=lambda kv: (kv[0][0] != "-", kv[0])):
            # 0s runs on the gap-A instance with nothing deleted, so gold_fill is the bridge there too
            look = mean(any(a[0] == "kb_lookup" and same_name(a[1].get("entity") or a[1].get("_") or "", e["gold_fill"])
                            for a in actions(e)) for e in xs)
            L.append(f"| {v} | {c} | {len(xs)} | {pct(look)} | {pct(mean(e['_m']['searches'] > 0 for e in xs))} | "
                     f"{pct(mean(map(lenient, xs)))} |")

    md = "\n".join(L) + "\n"
    with open(os.path.join(a.run_dir, "summary_rq_checks.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
