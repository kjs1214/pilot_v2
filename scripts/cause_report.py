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
  2s  gap + "stay with the passages"                  (the same kind of sentence as 2r, other target:
      2r - 2s is what going to the KB adds over being told to take one more step; section 5)
  2r2, 2k2  2r and 2k in other words                  (wording controls)
  2n  gap, a rule without "KB first" and without "then the passages"   (section 6)
  0n  nothing missing, the same neutral rule          (section 6)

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
    ("2r2", "gap + \"go back to the KB\" in other words"),
    ("2k2", "gap + \"the other facts are still in the KB\" in other words"),
    ("2s", "gap + \"stay with the passages\""),
    ("2n", "gap, neutral rule (no \"KB first\")"),
    ("0n", "nothing missing, neutral rule"),
]
PAIRS = [("0h", "2f", "same first moves: KB hit vs KB miss (gap A)"),
         ("0f", "2f", "bridge from a passage: KB not opened vs KB miss (gap A)"),
         ("2f", "2", "prefilled first moves vs own moves"),
         ("2a", "2", "other wording"),
         ("2k", "2", "\"the other facts are still in the KB\""),
         ("2r", "2", "\"go back to the KB\""),
         ("2r2", "2r", "\"go back to the KB\": other wording"),
         ("2k2", "2k", "\"the other facts are still in the KB\": other wording"),
         ("2s", "2", "\"stay with the passages\""),
         ("2r", "2s", "target of the next step: KB vs passages"),
         ("2n", "2", "neutral rule vs \"KB first\"")]
# accuracy and cost on the same questions (section 5): every episode of both conditions
ACC_PAIRS = [("2r", "2", "\"go back to the KB\""),
             ("2s", "2", "\"stay with the passages\""),
             ("2r", "2s", "target of the next step: KB vs passages"),
             ("2r2", "2r", "\"go back to the KB\": other wording"),
             ("2k", "2", "\"the other facts are still in the KB\""),
             ("2k2", "2k", "\"the other facts are still in the KB\": other wording"),
             ("2n", "2", "neutral rule vs \"KB first\"")]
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


def first_move(e):
    """The first tool the model called on its own (None if it answered without a tool)."""
    pre = len(B.CONDITIONS[e["condition"]].get("prefill") or ())
    acts = B.actions(e)[pre:]
    return acts[0][0] if acts else None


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
            e["_free"], e["_first"] = classify(e)[0], first_move(e)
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
         "Gaps A and C pooled; 0s, 0p, 0f, 0h and 0n once per question. 0s and 0p: share of episodes with a KB "
         "lookup of the bridge (their bridge comes from the KB). 0n: see section 6.\n",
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

    def delta(a, b, ks, f, scale=100.0, digits=1):
        m, lo, hi = B.boot([f(a[k]) - f(b[k]) for k in ks])
        return f"{scale * m:+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"

    def table_of(t):
        return (lambda e: t.get((e["key"], e["condition"]))) if t else (lambda e: None)

    rows = []
    for c2, c1, what in ACC_PAIRS:
        a, b = idx.get(c2, {}), idx.get(c1, {})
        ks = sorted(set(a) & set(b))
        if not ks:
            continue
        g_em, g_sem = table_of(em), table_of(sem)
        has_em = em is not None and all(g_em(a[k]) is not None and g_em(b[k]) is not None for k in ks)
        has_sem = sem is not None and all(g_sem(a[k]) is not None and g_sem(b[k]) is not None for k in ks)
        rows.append(f"| {c2} − {c1} | {what} | {len(ks)} | {delta(a, b, ks, lambda e: float(e['_lk']))} | "
                    f"{delta(a, b, ks, lambda e: float(B.lenient(e)))} | "
                    f"{delta(a, b, ks, g_em) if has_em else '–'} | {delta(a, b, ks, g_sem) if has_sem else '–'} | "
                    f"{delta(a, b, ks, lambda e: float(e['n_tool_calls']), 1.0, 2)} | "
                    f"{delta(a, b, ks, lambda e: float(e['_own_search']), 1.0, 2)} |")
    if rows:
        L.append("\n## 5. Accuracy and cost on the same questions (pp or calls, 95% CI)\n")
        L.append("Every question that has both conditions (gaps A and C). \"looked the bridge up\": a KB lookup of "
                 "the bridge at any point. 2r − 2s: both sentences name a next step; only the target differs, so "
                 "this is what going to the KB adds over being told to keep going.\n")
        L.append("| contrast | what | n | Δ looked the bridge up | Δ lenient | Δ EM | Δ semantic | Δ tool calls | Δ searches |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        L += rows

    if eps.get("0n") or eps.get("2n"):
        L.append("\n## 6. A rule without \"KB first\" (%)\n")
        L.append("0s / 2: \"Look up the KB first. If it lacks a fact you need, search the passages.\" "
                 "0n / 2n: \"You can use the KB and the passages. ... when one source lacks a fact you need, use "
                 "the other.\" The columns after \"a passage showed the bridge\" are shares of those episodes. "
                 "In 0n nothing is missing, so an episode in which a passage shows the bridge is a detour that "
                 "the model chose itself.\n")
        L.append("| cond | n | first move a search | looked the bridge up in the KB | a passage showed the bridge | "
                 "then: KB | then: searched on | then: answered right away | lenient | EM | semantic |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for c in ("0s", "0n", "2", "2n"):
            xs = eps.get(c, [])
            if not xs:
                continue
            found = [e for e in xs if e["_free"] is not None]
            n = Counter(e["_free"] for e in found)
            share = [pct(n[k] / len(found)) if found else "–" for k in ("kb", "search", "answer")]
            L.append(f"| {c} | {len(xs)} | {pct(mean(e['_first'] == 'search' for e in xs))} | "
                     f"{pct(mean(e['_lk'] for e in xs))} | {pct(len(found) / len(xs))} | " + " | ".join(share) +
                     f" | {pct(mean(map(B.lenient, xs)))} | {pct(score(xs, em))} | {pct(score(xs, sem))} |")
        by_q = {c: {e["qid"]: e for e in eps.get(c, []) if e["variant"] == "A"} for c in ("0s", "0n")}
        qs = sorted(set(by_q["0s"]) & set(by_q["0n"]))
        if qs:
            m, lo, hi = B.boot([float(by_q["0n"][q]["_lk"]) - float(by_q["0s"][q]["_lk"]) for q in qs])
            L.append(f"\n0n − 0s, looked the bridge up in the KB (same questions, n={len(qs)}): "
                     f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] pp.")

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
             "between, not from the first moves being prefilled. Section 5: 2r above 2s in accuracy means the KB "
             "itself helps; 2r near 2s means the gain of 2r is mostly \"take one more step\" (then compare tool "
             "calls). 2r2 near 2r and 2k2 near 2k: the two sentences do not depend on their wording. Section 6: "
             "2n near 2 means the gap effect is not tied to the one-way wording of the base rule.")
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
