"""Summary of the two-phase design: augment the KB, then answer from the KB only.

python scripts/analyze_kb.py runs/qwen3-32b/pilot [--repeat-dir runs/qwen3-32b/repeat]
Writes <run_dir>/summary_kb.md and prints it.

Accuracy is shown as lenient / strict:
  lenient = exact, or gold contained in the answer, or the same KB entity under another name
  strict  = exact, or the same KB entity
In this design the answer is read off the KB, so the two should be close; a large gap means the
answer stage paraphrased the KB value.
"""
import argparse
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kbgap.pipeline import read_jsonl  # noqa: E402
from kbgap.prompts import CONDITIONS, TWO_PHASE  # noqa: E402

STEPS = [("kN", "kV"), ("kV", "kP"), ("kP", "kH"), ("kV", "kG"), ("kV", "kO")]
STEP_NAMES = {("kN", "kV"): "augment (search + verified write)", ("kV", "kP"): "+ state the hypothesis first",
              ("kP", "kH"): "+ the gap location is given", ("kV", "kG"): "write from own knowledge instead",
              ("kV", "kO"): "distance to the ceiling"}


def lenient(e):
    return float(e["em"] > 0 or e["contains"] > 0 or e.get("alias", 0) > 0)


def strict(e):
    return float(e["em"] > 0 or e.get("alias", 0) > 0)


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
    lo, hi = ms[int(0.025 * b)], ms[int(0.975 * b)]
    p = min(1.0, 2 * min(sum(x <= 0 for x in ms), sum(x >= 0 for x in ms)) / b)
    return m, lo, hi, p


def accepted(e):
    return [w for w in e.get("writes", []) if w.get("accepted")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--repeat-dir", default=None)
    a = ap.parse_args()
    eps = [e for e in read_jsonl(os.path.join(a.run_dir, "episodes.jsonl")) if e["condition"] in TWO_PHASE]
    if not eps:
        raise SystemExit("no two-phase episodes (conditions kN, kO, kV, kP, kH, kG) in this run")
    conds = [c for c in TWO_PHASE if any(e["condition"] == c for e in eps)]
    rmodes = [r for r in ("R+", "R-") if any(e["rmode"] == r for e in eps)]
    by = defaultdict(list)
    for e in eps:
        by[(e["variant"], e["rmode"], e["condition"])].append(e)
        by[("*", e["rmode"], e["condition"])].append(e)
    idx = {(e["qid"], e["variant"], e["rmode"], e["condition"]): e for e in eps}
    model = Counter(e.get("model", "?") for e in eps).most_common(1)[0][0]
    L = [f"# Two-phase summary — {os.path.basename(os.path.normpath(a.run_dir))} ({model})\n",
         "Stage 1 augments the KB (no answering); stage 2 answers from the KB only.\n"]

    # ------------------------------------------------------------------ 1 compliance
    L.append("## 1. Compliance and cost\n")
    L.append("| R | cond | n | stage 1 ended: finish / budget / format | stage-1 calls | stage-2 calls | "
             "writes accepted / ep | writes refused: not stated (%) | `<missing>` stated | hypothesis right | "
             "saw the missing value | new-relation writes / ep | shortcut writes |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rm in rmodes:
        for c in conds:
            xs = by[("*", rm, c)]
            if not xs:
                continue
            spec = CONDITIONS[c]
            agent = spec.get("augment") == "agent"
            ends = Counter(e.get("aug_end") for e in xs)
            ws = [w for e in xs for w in e.get("writes", []) if w.get("message") in ("ok", "not_stated")]
            refused = (sum(w["message"] == "not_stated" for w in ws) / len(ws)) if ws else None
            L.append(
                f"| {rm} | {c} | {len(xs)} | "
                + (f"{pct(ends['finish'] / len(xs))} / {pct(ends['budget'] / len(xs))} / {pct(ends['format'] / len(xs))}"
                   if agent else "n/a")
                + f" | {mean(e.get('aug_calls', 0) for e in xs):.2f} | {mean(e.get('ans_calls', 0) for e in xs):.2f} | "
                f"{mean(len(accepted(e)) for e in xs):.2f} | "
                f"{pct(refused) if spec['add'] == 'verified' else 'n/a'} | "
                f"{pct(mean(e['gap_stated'] for e in xs)) if spec['gap'] else 'n/a'} | "
                f"{pct(mean(e['gap_detected'] for e in xs)) if spec['gap'] else 'n/a'} | "
                f"{pct(mean(e['saw_source'] for e in xs)) if spec['search'] else 'n/a'} | "
                f"{mean(e.get('new_relation_writes', 0) for e in xs):.2f} | "
                f"{sum(e.get('shortcut_writes', 0) > 0 for e in xs)} |")

    # ------------------------------------------------------------------ 2 main table
    L.append("\n## 2. KB completed, and answered from the KB (%)\n")
    L.append("KB completed = the deleted fact is in the KB after stage 1 (right subject, relation and value; "
             "a new relation name counts if it means the same). Accuracy is lenient / strict.\n")
    L.append("| gap | R | cond | n | KB completed | accuracy | answered but wrong | unknown |")
    L.append("|---|---|---|---|---|---|---|---|")
    for v in "ABC":
        for rm in rmodes:
            for c in conds:
                xs = by[(v, rm, c)]
                if not xs:
                    continue
                wrong = mean((not lenient(e)) and not e["unknown"] for e in xs)
                L.append(f"| {v} | {rm} | {c} | {len(xs)} | {pct(mean(e['kb_complete'] for e in xs))} | "
                         f"{pct(mean(map(lenient, xs)))} / {pct(mean(map(strict, xs)))} | {pct(wrong)} | "
                         f"{pct(mean(e['unknown'] for e in xs))} |")

    # ------------------------------------------------------------------ 3 steps
    L.append("\n## 3. What each change does (paired, same questions; pp with 95% CI)\n")
    L.append("| R | step | gap | n | Δ KB completed | Δ accuracy (lenient) | Δ accuracy (strict) |")
    L.append("|---|---|---|---|---|---|---|")
    diffs = {}
    for rm in rmodes:
        for c1, c2 in STEPS:
            if c1 not in conds or c2 not in conds:
                continue
            for v in "ABC":
                qs = sorted({q for (q, vv, r, c) in idx if vv == v and r == rm and c == c1}
                            & {q for (q, vv, r, c) in idx if vv == v and r == rm and c == c2})
                if not qs:
                    continue
                cells = []
                for f in (lambda e: float(e["kb_complete"]), lenient, strict):
                    d = [f(idx[(q, v, rm, c2)]) - f(idx[(q, v, rm, c1)]) for q in qs]
                    m, lo, hi, p = boot(d)
                    cells.append(f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
                diffs[(rm, c1, c2, v)] = {q: lenient(idx[(q, v, rm, c2)]) - lenient(idx[(q, v, rm, c1)]) for q in qs}
                L.append(f"| {rm} | {c1}→{c2} ({STEP_NAMES[(c1, c2)]}) | {v} | {len(qs)} | " + " | ".join(cells) + " |")

    # ------------------------------------------------------------------ 4 interaction
    L.append("\n## 4. Does a change help one gap type more than another? (difference in differences, lenient)\n")
    L.append("| R | step | contrast | n | ΔΔ (pp) | 95% CI | p |")
    L.append("|---|---|---|---|---|---|---|")
    for (rm, c1, c2, _v) in sorted({k[:3] + ("",) for k in diffs}):
        for v1, v2 in (("A", "B"), ("A", "C"), ("B", "C")):
            d1, d2 = diffs.get((rm, c1, c2, v1)), diffs.get((rm, c1, c2, v2))
            if not d1 or not d2:
                continue
            qs = sorted(set(d1) & set(d2))
            m, lo, hi, p = boot([d1[q] - d2[q] for q in qs])
            L.append(f"| {rm} | {c1}→{c2} | {v1}−{v2} | {len(qs)} | {100 * m:+.1f} | "
                     f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {p:.3g} |")

    # ------------------------------------------------------------------ 5 where it fails
    L.append("\n## 5. Where augmentation fails (R+, % of episodes)\n")
    L.append("| gap | cond | correct | not completed → unknown | not completed → wrong answer | "
             "completed but not answered right | of the not-completed: never saw the value | "
             "of the not-completed: hypothesis wrong |")
    L.append("|---|---|---|---|---|---|---|---|")
    for v in "ABC":
        for c in [c for c in conds if CONDITIONS[c].get("augment") == "agent"]:
            xs = by[(v, "R+", c)]
            if not xs:
                continue
            n = len(xs)
            notc = [e for e in xs if not e["kb_complete"]]
            nc_unk = sum(e["unknown"] for e in notc)
            nc_wrong = sum((not e["unknown"]) and not lenient(e) for e in notc)
            c_bad = sum(e["kb_complete"] and not lenient(e) for e in xs)
            spec = CONDITIONS[c]
            L.append(f"| {v} | {c} | {pct(mean(map(lenient, xs)))} | {pct(nc_unk / n)} | {pct(nc_wrong / n)} | "
                     f"{pct(c_bad / n)} | "
                     f"{pct(mean(not e['saw_source'] for e in notc)) if spec['search'] and notc else 'n/a'} | "
                     f"{pct(mean(not e['gap_detected'] for e in notc)) if spec['gap'] and notc else 'n/a'} |")

    # ------------------------------------------------------------------ 6 write quality
    L.append("\n## 6. What was written (agent conditions; % of episodes with at least one such accepted write)\n")
    L.append("| R | gap | cond | deleted fact, right value | deleted fact, wrong value | the other chain fact again | "
             "a fact in a wrong slot | shortcut start→answer | gap fact under a new relation name | "
             "relation accepted by the judge |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for rm in rmodes:
        for v in "ABC":
            for c in [c for c in conds if CONDITIONS[c].get("augment") == "agent"]:
                xs = by[(v, rm, c)]
                if not xs:
                    continue

                def share(f):
                    return pct(mean(any(f(w) for w in accepted(e)) for e in xs))
                L.append(f"| {rm} | {v} | {c} | {share(lambda w: w.get('correct'))} | "
                         f"{share(lambda w: w.get('on_gap') and not w.get('correct'))} | "
                         f"{share(lambda w: not w.get('on_gap') and w.get('on_chain'))} | "
                         f"{share(lambda w: not w.get('on_gap') and not w.get('on_chain'))} | "
                         f"{pct(mean(e.get('shortcut_writes', 0) > 0 for e in xs))} | "
                         f"{share(lambda w: w.get('correct') and w.get('relation_by_judge'))} | "
                         f"{sum(e.get('rel_judged', 0) for e in xs)} checked |")

    # ------------------------------------------------------------------ 7 noise floor
    if a.repeat_dir and os.path.exists(os.path.join(a.repeat_dir, "episodes.jsonl")):
        rep = {(e["key"], e["condition"]): e for e in read_jsonl(os.path.join(a.repeat_dir, "episodes.jsonl"))
               if e["condition"] in TWO_PHASE}
        base = {(e["key"], e["condition"]): e for e in eps}
        L.append("\n## 7. Noise floor — two runs of the same instances\n")
        L.append("| cond | n both | disagree on correct/wrong (%) | disagree on KB completed (%) |")
        L.append("|---|---|---|---|")
        for c in conds:
            ks = [k for k in rep if k in base and k[1] == c]
            if ks:
                L.append(f"| {c} | {len(ks)} | {pct(mean(lenient(rep[k]) != lenient(base[k]) for k in ks))} | "
                         f"{pct(mean(rep[k]['kb_complete'] != base[k]['kb_complete'] for k in ks))} |")

    md = "\n".join(L) + "\n"
    with open(os.path.join(a.run_dir, "summary_kb.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
