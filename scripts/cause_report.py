"""Why is the KB not used for the second hop once a passage has given the bridge entity?

python scripts/cause_report.py runs/qwen3-32b-w18 [runs/<other>-w18 ...]
Writes <run>/pilot/summary_cause.md for each run and prints it.

Conditions (R+, first-hop gaps A and C; 0s, 0p, 0f and 0h have nothing missing and run once per question):
  0s  nothing missing, the agent's own moves          (the bridge normally comes from the KB)
  0p  nothing missing, first move the KB lookup of the first-hop subject (a hit), nothing else
      -> 0s with its first move fixed; with 0h it separates "the first moves were not the model's
      own" from "a passage search came in between" (section 4)
  0f  nothing missing, first move a search that names the bridge  -> bridge from a passage, no KB miss;
      the KB has not been looked up yet, so "look up the KB first" is still open
  0h  nothing missing, first moves the KB lookup (a hit) + the same search -> same first moves as 2f,
      only the KB observation differs (hit vs miss)
  2f  gap, first moves the KB lookup that shows the gap + the same search
  2   gap, the agent's own moves
  2a  gap, condition 2 in other words                 (wording control)
  2k  gap + "the other facts you need are still in the KB"   (what the KB covers, no procedure)
  2r  gap + "go back to the KB"                       (the procedure spelled out)

What the agent did after a passage showed the bridge (one of):
  KB              looked the bridge up in the KB        (restart: it first looked the first-hop subject up
                  again - in 0f that is "start over in the KB", not "take the bridge to the KB")
  searched on     no KB lookup of the bridge or another entity, at least one more search
  answered        no further search and no such KB lookup: it answered (a read in between is allowed)
  other entity    looked up some other entity in the KB, never the bridge
"Stops" and "goes on by search" are different behaviours: the first is early stopping, the second is
choosing passages over the KB. For 0s the bridge usually comes from the KB itself, so its row only gives
the share of episodes with a KB lookup of the bridge (as final_report.py does).
Accuracy: lenient (exact / contains / KB alias), Search-R1 EM (pilot/searchr1_em.jsonl) and the judge's
semantic score (pilot/semantic.jsonl) when those files exist.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behavior as B  # noqa: E402

CONDS = [
    ("0s", "nothing missing, own moves"),
    ("0p", "nothing missing, prefilled KB hit only"),
    ("0f", "nothing missing, prefilled search (bridge from a passage, KB not opened yet)"),
    ("0h", "nothing missing, prefilled KB hit + search"),
    ("2f", "gap, prefilled KB miss + search"),
    ("2", "gap, own moves"),
    ("2a", "gap, condition 2 in other words"),
    ("2k", "gap + \"the other facts are still in the KB\""),
    ("2r", "gap + \"go back to the KB\""),
]
PAIRS = [("0h", "2f", "same first moves: KB hit vs KB miss (gap A)"),
         ("0f", "2f", "bridge from a passage: KB not opened vs KB miss (gap A)"),
         ("2f", "2", "prefilled first moves vs own moves"),
         ("2a", "2", "other wording"),
         ("2k", "2", "\"the other facts are still in the KB\""),
         ("2r", "2", "\"go back to the KB\"")]
PATHS = ("kb", "search", "answer", "other")
PREFILL_BASE = {"0f": 1, "0h": 2, "2f": 2}


def load_scores(path, field):
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["key"], r["condition"])] = float(r[field])
    return out


def entity_of(args):
    return args.get("entity") or args.get("_") or ""


def looked_up_bridge(e):
    return any(n == "kb_lookup" and B.same(entity_of(a), e["gold_fill"]) for n, a, _ in B.actions(e))


def kb_subjects(obs):
    """KB names of the entities a kb_lookup observation is about (the agent may have used another name)."""
    out = set()
    for line in obs.splitlines():
        if " | " in line:
            out.add(line.split(" | ")[0].strip())
        elif line.startswith('"') and "is in the KB but has no triples" in line:
            out.add(line.split('"')[1])
    return out


def classify(e):
    """(path, restart) after a passage showed the bridge; (None, False) if no passage showed it.
    The bridge lookup is matched by name, as behavior.py does (so condition 2 reproduces its
    "back to KB"); the first-hop subject also by the KB name in the observation."""
    acts = B.actions(e)
    bridge = B.key(e["gold_fill"])
    at = next((i for i, (n, _, o) in enumerate(acts) if n in ("search", "read") and bridge in B.key(o)), None)
    if at is None:
        return None, False
    restart = other = searched = False
    for n, a, obs in acts[at + 1:]:
        if n == "kb_lookup":
            ent = entity_of(a)
            if B.same(ent, e["gold_fill"]):
                return "kb", restart
            if B.same(ent, e["gap"][0]) or e["gap"][0] in kb_subjects(obs):
                restart = True
            else:
                other = True
        elif n == "search":
            searched = True
    if other:
        return "other", False
    return ("search" if searched else "answer"), False


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def report(run_dir):
    d = os.path.join(run_dir, "pilot")
    sem = load_scores(os.path.join(d, "semantic.jsonl"), "sem")
    em = load_scores(os.path.join(d, "searchr1_em.jsonl"), "em")
    wanted = {c for c, _ in CONDS}
    eps = defaultdict(list)
    with open(os.path.join(d, "episodes.jsonl"), encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e.get("rmode") != "R+" or e["condition"] not in wanted or e["variant"] not in ("A", "C"):
                continue
            e.pop("judge_trace", None)
            e["_lk"] = looked_up_bridge(e)
            pre = B.CONDITIONS[e["condition"]].get("prefill") or ()
            e["_own_search"] = sum(n == "search" for n, _, _ in B.actions(e)) - int("search" in pre)
            if e["condition"] in ("0s", "0p"):
                e["_path"], e["_restart"] = ("kb" if e["_lk"] else "none"), False
            else:
                e["_path"], e["_restart"] = classify(e)
            e.pop("messages", None)
            eps[e["condition"]].append(e)

    def score(xs, table):
        if table is None or not xs:
            return None
        vals = [table.get((e["key"], e["condition"])) for e in xs]
        return None if any(v is None for v in vals) else mean(vals)

    def best(xs):          # the judge's score when every episode has one, else lenient
        s = score(xs, sem)
        return s if s is not None else mean(map(B.lenient, xs))

    name = os.path.basename(run_dir.rstrip("/"))
    L = [f"# Cause experiment — {name}\n",
         "## 1. What the agent did after a passage showed the bridge (%)\n",
         "Gaps A and C pooled; 0s, 0p, 0f and 0h once per question. 0s and 0p: share of episodes with a KB lookup "
         "of the bridge (their bridge comes from the KB).\n",
         "| cond | what | n | bridge shown by a passage | KB: looked the bridge up | of which after "
         "re-looking up the subject | searched on | answered right away | other KB entity only | KB by gap A / C |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c, what in CONDS:
        xs = eps.get(c, [])
        if not xs:
            L.append(f"| {c} | {what} | 0 | – | – | – | – | – | – | – |")
            continue
        if c in ("0s", "0p"):
            L.append(f"| {c} | {what} | {len(xs)} | – | {pct(mean(e['_path'] == 'kb' for e in xs))} | – | – | – | – | – |")
            continue
        found = [e for e in xs if e["_path"] is not None]
        n = Counter(e["_path"] for e in found)
        share = lambda k: pct(n[k] / len(found)) if found else "–"          # noqa: E731
        restart = pct(sum(e["_restart"] for e in found) / len(found)) if found else "–"
        by_gap = " / ".join(pct(mean(e["_path"] == "kb" for e in found if e["variant"] == v)) for v in ("A", "C"))
        L.append(f"| {c} | {what} | {len(xs)} | {pct(len(found) / len(xs))} | {share('kb')} | {restart} | "
                 f"{share('search')} | {share('answer')} | {share('other')} | {by_gap} |")

    L.append("\n## 2. Accuracy (%)\n")
    L.append("By path: the judge's semantic score when every episode has one, else lenient.\n")
    L.append("| cond | n | lenient | EM | semantic | by path: KB / searched on / answered right away |")
    L.append("|---|---|---|---|---|---|")
    for c, _ in CONDS:
        xs = eps.get(c, [])
        if not xs:
            continue
        by = "–" if c in ("0s", "0p") else " / ".join(
            f"{pct(best([e for e in xs if e['_path'] == k]))} (n={sum(e['_path'] == k for e in xs)})"
            for k in ("kb", "search", "answer"))
        L.append(f"| {c} | {len(xs)} | {pct(mean(map(B.lenient, xs)))} | {pct(score(xs, em))} | "
                 f"{pct(score(xs, sem))} | {by} |")

    L.append("\n## 3. Paired on the same questions (pp, 95% CI)\n")
    L.append("Only questions where a passage showed the bridge in both conditions.\n")
    L.append("| contrast | what | n | Δ KB | Δ searched on | Δ answered right away |")
    L.append("|---|---|---|---|---|---|")
    idx = {c: {(e["qid"], e["variant"]): e for e in xs} for c, xs in eps.items()}
    for c2, c1, what in PAIRS:
        a, b = idx.get(c2, {}), idx.get(c1, {})
        ks = [k for k in sorted(set(a) & set(b)) if a[k]["_path"] is not None and b[k]["_path"] is not None]
        if not ks:
            L.append(f"| {c2} − {c1} | {what} | 0 | – | – | – |")
            continue
        cells = []
        for path in ("kb", "search", "answer"):
            m, lo, hi = B.boot([float(a[k]["_path"] == path) - float(b[k]["_path"] == path) for k in ks])
            cells.append(f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        L.append(f"| {c2} − {c1} | {what} | {len(ks)} | " + " | ".join(cells) + " |")

    if eps.get("0p"):
        L.append("\n## 4. Were the prefilled moves themselves the cause? (nothing missing, same questions)\n")
        L.append("Share of episodes with a KB lookup of the bridge at any point. 0s: the model's own moves. "
                 "0p: the KB lookup of the first-hop subject is prefilled (a hit), nothing else. "
                 "0h: that lookup and a search are prefilled.\n")
        L.append("| cond | n | looked the bridge up in the KB | searches of its own / ep | lenient | EM | semantic |")
        L.append("|---|---|---|---|---|---|---|")
        for c in ("0s", "0p", "0h"):
            xs = eps.get(c, [])
            if xs:
                L.append(f"| {c} | {len(xs)} | {pct(mean(e['_lk'] for e in xs))} | "
                         f"{mean(e['_own_search'] for e in xs):.2f} | {pct(mean(map(B.lenient, xs)))} | "
                         f"{pct(score(xs, em))} | {pct(score(xs, sem))} |")
        L.append("\n| contrast | what | n | Δ looked the bridge up (pp, 95% CI) |")
        L.append("|---|---|---|---|")
        by_q = {c: {e["qid"]: e for e in eps.get(c, [])} for c in ("0s", "0p", "0h")}
        for c2, c1, what in (("0p", "0s", "the prefilling itself: prefilled KB hit vs own moves"),
                             ("0h", "0p", "a search in between: prefilled hit + search vs prefilled hit"),
                             ("0h", "0s", "both together")):
            qs = sorted(set(by_q[c2]) & set(by_q[c1]))
            if qs:
                m, lo, hi = B.boot([float(by_q[c2][q]["_lk"]) - float(by_q[c1][q]["_lk"]) for q in qs])
                L.append(f"| {c2} − {c1} | {what} | {len(qs)} | {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")

    pre = [e for c in PREFILL_BASE for e in eps.get(c, [])]
    if pre:
        read = mean(e.get("prefill_calls", 0) > PREFILL_BASE[e["condition"]] for e in pre)
        L.append(f"\nPrefilled first moves: {len(pre)} episodes; the bridge was past the cut and the passage "
                 f"was read in full in {pct(read)}% of them.")
    L.append("\nReading. \"answered right away\" is early stopping; \"searched on\" is choosing passages over "
             "the KB. 0h vs 2f: same first moves, so a difference is the KB miss (or the bridge being known "
             "from the KB as well). 0f: read the KB column together with the restart column - starting over in "
             "the KB follows the \"KB first\" rule and says little about the miss. 2k near 2r: what the agent "
             "believes the KB covers matters. 2a and 2f near 2: wording and prefilled moves do not change "
             "the behaviour. Section 4: 0p near 0s with 0h far below 0p means the drop comes from the search in "
             "between, not from the first moves being prefilled.")
    md = "\n".join(L) + "\n"
    with open(os.path.join(d, "summary_cause.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories, e.g. runs/qwen3-32b-w18")
    a = ap.parse_args()
    for r in a.runs:
        if not os.path.exists(os.path.join(r, "pilot", "episodes.jsonl")):
            print(f"[cause] no episodes in {r}/pilot (skipped)")
            continue
        print(report(r))


if __name__ == "__main__":
    main()
