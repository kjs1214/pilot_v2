"""One page across models: the numbers the claims rest on.

python scripts/final_report.py runs/qwen3-32b-w18 runs/qwen3-14b-w18 ... [--out runs/final_summary.md]
Each argument is a model's run directory (with pilot/ and, optionally, repeat/).

Score used for differences: the judge's semantic score when scripts/rescore.py has been run for a
model, otherwise the lenient score (the header of each table says which). * = the 95% CI excludes 0.
"""
import argparse
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import behavior as B  # noqa: E402
from kbgap.pipeline import read_jsonl  # noqa: E402


def pct(x, d=1):
    return f"{100 * x:.{d}f}" if x is not None else "–"


def mean(xs):
    xs = [x for x in xs]
    return sum(xs) / len(xs) if xs else None


def boot(d, b=3000, seed=0):
    rnd = random.Random(seed)
    n = len(d)
    m = sum(d) / n
    ms = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return m, ms[int(0.025 * b)], ms[int(0.975 * b)]


def delta(pairs, f, scale=100, digits=1):
    """pairs: [(episode_new, episode_base)] -> '+12.3*' (pp) with a star when the CI excludes 0."""
    if not pairs:
        return "–"
    m, lo, hi = boot([f(a) - f(b) for a, b in pairs])
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{scale * m:+.{digits}f}{star}"


class Run:
    def __init__(self, path):
        self.path = path.rstrip("/")
        self.name = os.path.basename(self.path).replace("-w18", "")
        eps = [e for e in read_jsonl(os.path.join(self.path, "pilot", "episodes.jsonl")) if not e.get("two_phase")]
        sem_path = os.path.join(self.path, "pilot", "semantic.jsonl")
        self.sem = ({(r["key"], r["condition"]): bool(r["sem"]) for r in read_jsonl(sem_path)}
                    if os.path.exists(sem_path) else {})
        self.has_sem = bool(self.sem) and all((e["key"], e["condition"]) in self.sem for e in eps)
        for e in eps:
            e["_m"] = B.measure(e)
            e["_sem"] = float(self.sem.get((e["key"], e["condition"]), False))
        self.eps = eps
        self.by = defaultdict(list)
        for e in eps:
            self.by[(e["rmode"], e["variant"], e["condition"])].append(e)
        self.open_plus = {c: {e["qid"]: e for e in eps if e["condition"] == c and e["rmode"] == "R+"}
                          for c in ("s0", "s0v", "s1", "s2")}

    def score(self, e):
        return e["_sem"] if self.has_sem else B.lenient(e)

    def acc(self, xs):
        if not xs:
            return "–"
        cell = f"{pct(mean(map(B.lenient, xs)))} / {pct(mean(map(B.strict, xs)))}"
        return cell + (f" / {pct(mean(e['_sem'] for e in xs))}" if self.has_sem else "")

    def base(self, rm, v, c="s0"):
        """The no-KB episodes to pair with gap type v: R+ once per question, R- per gap (C uses A's)."""
        if rm == "R+":
            return self.open_plus.get(c, {})
        return {e["qid"]: e for e in self.by[(rm, "A" if v == "C" else v, c)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = [Run(p) for p in a.runs if os.path.exists(os.path.join(p, "pilot", "episodes.jsonl"))]
    if not runs:
        raise SystemExit("no runs found")
    L = ["# Final summary\n",
         "Accuracy cells are lenient / strict" + (" / semantic" if any(r.has_sem for r in runs) else "") +
         ". Differences use the semantic score where a model has it, otherwise lenient; "
         "`*` = the 95% CI excludes 0. Same questions in every condition of a model.\n"]

    L.append("## 0. Runs\n")
    L.append("| model | questions | episodes | score for differences | noise floor: correct/wrong differs (%) |")
    L.append("|---|---|---|---|---|")
    for r in runs:
        rep_path = os.path.join(r.path, "repeat", "episodes.jsonl")
        floor = "–"
        if os.path.exists(rep_path):
            base = {(e["key"], e["condition"]): e for e in r.eps}
            rep = [e for e in read_jsonl(rep_path) if (e["key"], e["condition"]) in base]
            by_c = defaultdict(list)
            for e in rep:
                by_c[e["condition"]].append(B.lenient(e) != B.lenient(base[(e["key"], e["condition"])]))
            floor = ", ".join(f"{c} {pct(mean(v))}" for c, v in sorted(by_c.items()))
        L.append(f"| {r.name} | {len({e['qid'] for e in r.eps})} | {len(r.eps)} | "
                 f"{'semantic' if r.has_sem else 'lenient'} | {floor} |")

    # ------------------------------------------------------------------ RQ1
    L.append("\n## 1. RQ1 — no KB at the start (R+)\n")
    L.append("s0 search only · s0v told to check each fact, no record · s1 notes · s2 a KB filled from nothing\n")
    L.append("| model | s0 | s0v | s1 | s2 | s0v − s0 | s1 − s0 | s2 − s0 | s1 − s0v | s2 − s0v | s2 − s1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        o = r.open_plus

        def d(c2, c1):
            qs = sorted(set(o.get(c1, {})) & set(o.get(c2, {})))
            return delta([(o[c2][q], o[c1][q]) for q in qs], r.score)
        L.append(f"| {r.name} | " + " | ".join(r.acc(list(o.get(c, {}).values())) for c in ("s0", "s0v", "s1", "s2"))
                 + " | " + " | ".join(d(*p) for p in (("s0v", "s0"), ("s1", "s0"), ("s2", "s0"), ("s1", "s0v"),
                                                    ("s2", "s0v"), ("s2", "s1"))) + " |")

    L.append("\n### Why (searching more, or using it better?)\n")
    L.append("| model | cond | stopped after 0-1 searches (%) | mean searches | answer on screen (%) | "
             "accuracy when on screen | Δ vs s0 where both searched equally often | "
             "Δ vs s0 where both had the answer on screen |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in runs:
        o = r.open_plus
        for c in ("s0", "s0v", "s1", "s2"):
            xs = list(o.get(c, {}).values())
            if not xs:
                continue
            on = [e for e in xs if e["_m"]["answer_seen"]]
            same = both = "–"
            if c != "s0" and o.get("s0"):
                qs = sorted(set(o["s0"]) & set(o[c]))
                same = delta([(o[c][q], o["s0"][q]) for q in qs
                              if o[c][q]["_m"]["searches"] == o["s0"][q]["_m"]["searches"]], r.score)
                both = delta([(o[c][q], o["s0"][q]) for q in qs
                              if o[c][q]["_m"]["answer_seen"] and o["s0"][q]["_m"]["answer_seen"]], r.score)
            L.append(f"| {r.name} | {c} | {pct(mean(e['_m']['searches'] <= 1 for e in xs))} | "
                     f"{mean(e['_m']['searches'] for e in xs):.2f} | {pct(mean(e['_m']['answer_seen'] for e in xs))} | "
                     f"{pct(mean(map(r.score, on)))} | {same} | {both} |")

    # ------------------------------------------------------------------ RQ2 R+
    L.append("\n## 2. RQ2 — starting from a KB with a gap, the missing fact can be found (R+)\n")
    L.append("Gap A: first-hop fact missing · B: answer-side fact missing · C: first-hop relation not in the KB. "
             "2 default · 2r told to go back to the KB · 3 must write what it uses into the KB.\n")
    L.append("| model | gap | s0 (no KB) | 2 | 2r | 3 | 2 − s0 | 2r − s0 | 3 − s0 | 2r − 2 | 2r − 3 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        for v in "ABC":
            base = r.base("R+", v)
            cur = {c: {e["qid"]: e for e in r.by[("R+", v, c)]} for c in ("2", "2r", "3")}
            if not any(cur.values()):
                continue

            def d(c2, c1):
                x2 = cur[c2] if c2 != "s0" else base
                x1 = cur[c1] if c1 != "s0" else base
                qs = sorted(set(x1) & set(x2))
                return delta([(x2[q], x1[q]) for q in qs], r.score)
            b_eps = [base[q] for q in sorted(set(base) & set().union(*[set(x) for x in cur.values()]))]
            L.append(f"| {r.name} | {v} | {r.acc(b_eps)} | " + " | ".join(r.acc(list(cur[c].values())) for c in ("2", "2r", "3"))
                     + " | " + " | ".join(d(*p) for p in (("2", "s0"), ("2r", "s0"), ("3", "s0"), ("2r", "2"), ("2r", "3"))) + " |")

    L.append("\n### KB use after the bridge was found in a passage (gaps A and C pooled, %)\n")
    L.append("| model | no gap (0s): looked the bridge up | 2: back to KB | 2r: back to KB | 3: back to KB | "
             "3: re-wrote the KB fact from a passage | accuracy on the path: KB / re-wrote / neither (cond 2, 2r, 3 pooled) |")
    L.append("|---|---|---|---|---|---|---|")
    for r in runs:
        zero = [e for e in r.eps if e["condition"] == "0s" and e["rmode"] == "R+"]
        z = "–"
        if zero:
            z = pct(mean(any(act[0] == "kb_lookup" and B.same(act[1].get("entity") or act[1].get("_") or "", e["gold_fill"])
                             for act in B.actions(e)) for e in zero))
        cells, paths = [], defaultdict(list)
        for c in ("2", "2r", "3"):
            xs = [e for v in "AC" for e in r.by[("R+", v, c)] if e["_m"]["back_to_kb"] is not None]
            cells.append(pct(mean(e["_m"]["back_to_kb"] for e in xs)) if xs else "–")
            for e in xs:
                rew = any(w.get("accepted") and w.get("on_chain") and not w.get("on_gap") for w in e.get("writes", []))
                paths["kb" if e["_m"]["back_to_kb"] else "rew" if rew else "none"].append(r.score(e))
            if c == "3":
                rew3 = [e for e in xs if not e["_m"]["back_to_kb"] and any(
                    w.get("accepted") and w.get("on_chain") and not w.get("on_gap") for w in e.get("writes", []))]
                cells.append(pct(len(rew3) / len(xs)) if xs else "–")
        L.append(f"| {r.name} | {z} | " + " | ".join(cells) + " | "
                 + " / ".join(pct(mean(paths[k])) for k in ("kb", "rew", "none")) + " |")

    # ------------------------------------------------------------------ RQ2 R-
    L.append("\n## 3. RQ2 — the missing fact cannot be found (R-): \"unknown\" is the right answer\n")
    L.append("| model | gap | cond | unknown (%) | wrong answer (%) | stopped by the tool budget (%) | searches | "
             "Δ wrong answer vs s0 | Δ unknown vs s0 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    wrong = lambda e: float((not B.lenient(e)) and not e["unknown"])      # noqa: E731
    unk = lambda e: float(e["unknown"])                                   # noqa: E731
    for r in runs:
        for v in "ABC":
            base = r.base("R-", v)
            for c in ("s0", "s0v", "2", "2r", "3"):
                xs = r.by[("R-", v, c)] or (list(r.base("R-", v, c).values()) if c in ("s0", "s0v") else [])
                if not xs:
                    continue
                cur = {e["qid"]: e for e in xs}
                qs = sorted(set(cur) & set(base))
                dw = "–" if c == "s0" else delta([(cur[q], base[q]) for q in qs], wrong)
                du = "–" if c == "s0" else delta([(cur[q], base[q]) for q in qs], unk)
                L.append(f"| {r.name} | {v} | {c} | {pct(mean(map(unk, xs)))} | {pct(mean(map(wrong, xs)))} | "
                         f"{pct(mean(e['finish'] == 'budget' for e in xs))} | {mean(e['_m']['searches'] for e in xs):.2f} | "
                         f"{dw} | {du} |")

    md = "\n".join(L) + "\n"
    out = a.out or os.path.join(os.path.dirname(runs[0].path), "final_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"[final] wrote {out}")


if __name__ == "__main__":
    main()
