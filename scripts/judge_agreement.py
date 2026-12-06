"""Do two judges give the same semantic score?

python scripts/judge_agreement.py runs/a-w18/pilot runs/a-w18/trainkb ... [--out runs/judge_agreement.md]
Reads <dir>/semantic.jsonl (the judge of all reports) and <dir>/semantic_alt.jsonl (a second judge,
scripts/rescore.py --out-name semantic_alt.jsonl). Only answers that needed a judge are compared: an
exact or same-entity match and "unknown" are decided by rule, the same way for both.
"""
import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.pipeline import read_jsonl  # noqa: E402


def load(path):
    return {(r["key"], r["condition"]): r for r in read_jsonl(path)} if os.path.exists(path) else {}


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="run sub-directories, e.g. runs/qwen3-32b-w18/pilot")
    ap.add_argument("--main", default="semantic.jsonl")
    ap.add_argument("--alt", default="semantic_alt.jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    groups, judges = defaultdict(lambda: {"all": 0, "pairs": []}), [set(), set()]
    for d in a.dirs:
        m, alt = load(os.path.join(d, a.main)), load(os.path.join(d, a.alt))
        if not m or not alt:
            print(f"[agreement] skip {d}: needs both {a.main} and {a.alt}")
            continue
        name = os.path.basename(os.path.dirname(os.path.abspath(d)))
        for k in set(m) & set(alt):
            for g in (name, "all models"):
                groups[g]["all"] += 1
                if m[k].get("judged") and alt[k].get("judged"):
                    groups[g]["pairs"].append((bool(m[k]["sem"]), bool(alt[k]["sem"])))
            judges[0].add(m[k].get("judge", "?"))
            judges[1].add(alt[k].get("judge", "?"))
    if not groups:
        raise SystemExit("no directory has both score files")
    L = ["# Agreement of two judges on the semantic score\n",
         f"Judge of the reports: {', '.join(sorted(judges[0]))}. Second judge: {', '.join(sorted(judges[1]))}. "
         "\"needed a judge\": the answer was neither an exact / same-entity match nor \"unknown\"; the rest is "
         "decided by rule and is the same for both.\n",
         "| episodes of | scored by both | needed a judge | both judges agree (%) | Cohen's kappa | "
         "accepted by the first / the second (%) | first yes, second no | first no, second yes | "
         "score differs, share of all episodes (%) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for g in sorted(groups, key=lambda x: (x == "all models", x)):
        ps, n_all = groups[g]["pairs"], groups[g]["all"]
        if not ps:
            L.append(f"| {g} | {n_all} | 0 | – | – | – | – | – | – |")
            continue
        n = len(ps)
        yn, ny = sum(x and not y for x, y in ps), sum(y and not x for x, y in ps)
        L.append(f"| {g} | {n_all} | {n} | {100 * (n - yn - ny) / n:.1f} | {kappa(ps):.2f} | "
                 f"{100 * sum(x for x, _ in ps) / n:.1f} / {100 * sum(y for _, y in ps) / n:.1f} | {yn} | {ny} | "
                 f"{100 * (yn + ny) / n_all:.1f} |")
    md = "\n".join(L) + "\n"
    print(md)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"[agreement] wrote {a.out}")


if __name__ == "__main__":
    main()
