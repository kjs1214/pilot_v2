"""Summarize a run directory.

python scripts/analyze.py runs/pilot                       # writes summary.md and summary.csv there
python scripts/analyze.py runs/pilot --repeat-dir runs/repeat   # adds the run-to-run noise floor

acc = exact match, OR gold contained in the prediction, OR the same KB entity under its other
name (page title vs KB label). The same rule is used for question selection.

Tables
  1 Selection      how many questions survived each filter, share of facts the model already knows
  2 Compliance     did the model do what each condition asks (format, <missing>, kb_add)?
  3 Accuracy       variant x recoverability x K x condition
  4 Ladder         paired differences between neighbouring conditions (same instances)
  5 Interaction    H1: does the effect of a ladder step differ between gap types? (difference in differences)
  5b               the same on questions whose source passages are easy to find for all three gap types
  6 Process        where it fails: not found vs found-but-unused, gap named correctly, writes right/wrong
  7 K vs popularity  is "model knows the fact" confounded with how often the entity is mentioned?
  8 Retrievability  is a gap type hard, or only its source passages hard to find with BM25?
  9 Noise floor    disagreement between two identical runs (only with --repeat-dir)
"""
import argparse
import csv
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kbgap.pipeline import read_jsonl  # noqa: E402
from kbgap.prompts import CONDITIONS, LADDER  # noqa: E402

COND_ORDER = ["0", "0s", "1", "2", "2a", "2b", "2r", "2p", "3", "3h", "G"]
PAIRS = list(zip(LADDER, LADDER[1:])) + [("3", "G"), ("1", "3"), ("2", "2a"), ("2", "2b"), ("2", "2r"), ("2r", "3")]
VARIANT_PAIRS = [("A", "B"), ("A", "C"), ("B", "C")]


STRICT = False      # --strict: exact match or the same KB entity only (no "gold contained in the answer")


def acc(e) -> float:
    if STRICT:
        return float(e["em"] > 0 or e.get("alias", 0) > 0)
    return float(e["em"] > 0 or e["contains"] > 0 or e.get("alias", 0) > 0)


def refused(xs) -> str:
    """Share of verified writes refused because the cited passage does not state the triple."""
    ws = [w for e in xs for w in e.get("writes", []) if w.get("message") in ("ok", "not_stated")]
    return pct(sum(w.get("message") == "not_stated" for w in ws) / len(ws)) if ws else "–"


def rewrote_chain(e) -> bool:
    """Accepted write of the OTHER fact of the gold chain (already in the KB; harmless)."""
    return any(w.get("accepted") and not w.get("on_gap") and w.get("on_chain") for w in e.get("writes", []))


def wrong_slot(e) -> bool:
    """Accepted write that is neither the deleted fact nor the other chain fact - e.g. a neighbour's
    attribute, as when the agent wrote the grandfather's date of death for a father question."""
    return any(w.get("accepted") and not w.get("on_gap") and not w.get("on_chain") for w in e.get("writes", []))


def slot_cell(xs, fn) -> str:
    acc = [w for e in xs for w in e.get("writes", []) if w.get("accepted")]
    if acc and any("on_chain" not in w for w in acc):
        return "n/a (older run)"
    return pct(mean(fn(e) for e in xs))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def pct(x, digits=1):
    return "–" if x != x else f"{100 * x:.{digits}f}"


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def boot(diffs, iters=4000, seed=0):
    """Mean, 95% CI and two-sided bootstrap p for a list of per-item differences."""
    if not diffs:
        return float("nan"), float("nan"), float("nan"), float("nan")
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    ms = d[rng.integers(0, len(d), size=(iters, len(d)))].mean(axis=1)
    p = 2 * min((ms <= 0).mean(), (ms >= 0).mean())
    return float(d.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5)), float(min(1.0, p))


def load(run_dir):
    eps = {}
    for e in read_jsonl(os.path.join(run_dir, "episodes.jsonl")):
        eps[(e["key"], e["condition"])] = e          # last write wins
    return list(eps.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--repeat-dir", default=None, help="a second run of the same instances (noise floor)")
    ap.add_argument("--strict", action="store_true",
                    help="score by exact match or same KB entity only; writes summary_strict.md/.csv")
    args = ap.parse_args()
    global STRICT
    STRICT = args.strict
    suffix = "_strict" if STRICT else ""

    eps = load(args.run_dir)
    if not eps:
        raise SystemExit(f"no episodes in {args.run_dir}")
    conds = [c for c in COND_ORDER if any(e["condition"] == c for e in eps)]
    groups = sorted({(e["variant"], e["rmode"]) for e in eps})
    rmodes = sorted({e["rmode"] for e in eps})
    by = defaultdict(list)
    for e in eps:
        by[(e["variant"], e["rmode"], e["condition"])].append(e)
        by[(e["variant"], e["rmode"], e["condition"], bool(e.get("k_known")))].append(e)
        by[("*", e["condition"])].append(e)

    L, rows = [], []
    model = eps[0].get("model", "?")
    versions = sorted({str(e.get("prompt_version", "v1")) for e in eps})
    L.append(f"# Summary — {os.path.basename(os.path.normpath(args.run_dir))} ({model}, prompts {', '.join(versions)})"
             f"{'  [STRICT scoring: exact match or same KB entity]' if STRICT else ''}\n")
    per_cond = defaultdict(set)
    for e in eps:
        per_cond[e["condition"]].add(str(e.get("prompt_version", "v1")))
    mixed = sorted(c for c, vs in per_cond.items() if len(vs) > 1)
    if mixed:
        L.append(f"**WARNING: conditions {mixed} contain episodes from different prompt versions.**\n")

    # ---------------------------------------------------------------- 1 selection
    sel = read_jsonl(os.path.join(args.run_dir, "selection.jsonl"))
    if sel:
        cnt = Counter(r["reason"] for r in sel)
        ok = [r for r in sel if r["accepted"]]
        L.append("## 1. Selection\n")
        L.append(f"tried {len(sel)}: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))
        L.append(f"\nclosed-book correct (answered from memory): {pct(cnt['closed_book_correct'] / len(sel))}% of tried")
        if ok:
            L.append(f"\nfacts the model already knows (K+, majority of phrasings): "
                     f"first-hop {pct(mean(r['k_hop1'] for r in ok))}%, "
                     f"second-hop {pct(mean(r['k_hop2'] for r in ok))}%")
            for hop in ("hop1", "hop2"):
                if f"k_votes_{hop}" in ok[0]:
                    v = Counter(r[f"k_votes_{hop}"] for r in ok)
                    L.append(f"\n{hop} correct phrasings: " + ", ".join(f"{k}/3: {v[k]}" for k in sorted(v)))
        L.append("")

    # ---------------------------------------------------------------- 2 compliance
    L.append("\n## 2. Compliance (%) — does the model do what the condition asks?\n")
    L.append("| R | cond | n | finish: answer | budget | format | context | format errors / ep | unclosed tags / ep | "
             "repeated search/read / ep | `<missing>` written | searched | read | kb_add tried | "
             "kb_add tried after seeing source | writes refused: not stated | unknown |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rm_, c in [(r, c) for r in rmodes for c in conds]:
        xs = [e for e in by[("*", c)] if e["rmode"] == rm_]
        if not xs:
            continue
        fin = Counter(e["finish"] for e in xs)
        spec = CONDITIONS[c]
        seen = [e for e in xs if e["saw_source"]]
        L.append(
            f"| {rm_} | {c} | {len(xs)} | {pct(fin['answer'] / len(xs))} | {pct(fin['budget'] / len(xs))} | "
            f"{pct(fin['format'] / len(xs))} | {pct(fin['context'] / len(xs))} | "
            f"{mean(e['format_errors'] for e in xs):.2f} | "
            f"{mean(e.get('lenient_parses', 0) for e in xs):.2f} | "
            f"{mean(e.get('repeats', 0) for e in xs):.2f} | "
            f"{pct(mean(e['gap_stated'] for e in xs)) if spec['gap'] else 'n/a'} | "
            f"{pct(mean(e['calls'].get('search', 0) > 0 for e in xs)) if spec['search'] else 'n/a'} | "
            f"{pct(mean(e['calls'].get('read', 0) > 0 for e in xs)) if spec['search'] else 'n/a'} | "
            f"{pct(mean(len(e['writes']) > 0 for e in xs)) if spec['add'] else 'n/a'} | "
            f"{pct(mean(len(e['writes']) > 0 for e in seen)) if spec['add'] == 'verified' and seen else 'n/a'} | "
            f"{refused(xs) if spec['add'] == 'verified' else 'n/a'} | "
            f"{pct(mean(e['unknown'] for e in xs))} |")

    # ---------------------------------------------------------------- 3 accuracy
    L.append("\n## 3. Accuracy (%) by gap type x recoverability x condition\n")
    L.append("| gap | R | K | n | " + " | ".join(conds) + " |")
    L.append("|---|---|---|---|" + "---|" * len(conds))
    for v, rm in groups:
        for k in ("all", True, False):
            cells, n = [], 0
            for c in conds:
                xs = by[(v, rm, c)] if k == "all" else by[(v, rm, c, k)]
                n = max(n, len(xs))
                a = mean(acc(e) for e in xs)
                cells.append(pct(a))
                rows.append(dict(table="acc", variant=v, rmode=rm, k=str(k), condition=c, n=len(xs),
                                 acc=a, em=mean(e["em"] for e in xs),
                                 unknown=mean(e["unknown"] for e in xs),
                                 tool_calls=mean(e["n_tool_calls"] for e in xs)))
            kk = {"all": "all", True: "K+", False: "K-"}[k]
            L.append(f"| {v} | {rm} | {kk} | {n} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- 4 ladder
    L.append("\n## 4. Ladder steps (acc, same instances)\n")
    L.append("| gap | R | step | n | Δ (pp) | 95% CI | lost | gained | McNemar p |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    per_q = {}                                        # (variant, rmode, c1, c2) -> {qid: diff}
    for v, rm in groups:
        for c1, c2 in PAIRS:
            x1 = {e["qid"]: acc(e) for e in by[(v, rm, c1)]}
            x2 = {e["qid"]: acc(e) for e in by[(v, rm, c2)]}
            qids = sorted(set(x1) & set(x2))
            if not qids:
                continue
            d = {q: x2[q] - x1[q] for q in qids}
            per_q[(v, rm, c1, c2)] = d
            b = sum(1 for q in qids if x1[q] and not x2[q])
            c = sum(1 for q in qids if not x1[q] and x2[q])
            m, lo, hi, _ = boot(list(d.values()))
            p = mcnemar_p(b, c)
            L.append(f"| {v} | {rm} | {c1}→{c2} | {len(qids)} | {100 * m:+.1f} | "
                     f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {b} | {c} | {p:.3g} |")
            rows.append(dict(table="ladder", variant=v, rmode=rm, condition=f"{c1}->{c2}", n=len(qids),
                             delta=m, ci_lo=lo, ci_hi=hi, b=b, c=c, p=p))

    # ---------------------------------------------------------------- 5 interaction (H1)
    L.append("\n## 5. Interaction — does a ladder step help one gap type more than another? (H1)\n")
    L.append("Difference in differences over the same questions: (step effect on gap X) − (step effect on gap Y).\n")
    L.append("| R | step | contrast | n | ΔΔ (pp) | 95% CI | bootstrap p |")
    L.append("|---|---|---|---|---|---|---|")
    for rm in rmodes:
        for c1, c2 in PAIRS:
            for v1, v2 in VARIANT_PAIRS:
                d1, d2 = per_q.get((v1, rm, c1, c2)), per_q.get((v2, rm, c1, c2))
                if not d1 or not d2:
                    continue
                qids = sorted(set(d1) & set(d2))
                if not qids:
                    continue
                m, lo, hi, p = boot([d1[q] - d2[q] for q in qids])
                L.append(f"| {rm} | {c1}→{c2} | {v1}−{v2} | {len(qids)} | {100 * m:+.1f} | "
                         f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {p:.3g} |")
                rows.append(dict(table="interaction", variant=f"{v1}-{v2}", rmode=rm,
                                 condition=f"{c1}->{c2}", n=len(qids), delta=m, ci_lo=lo, ci_hi=hi, p=p))

    # ---------------------------------------------------------------- 5b interaction, retrieval-balanced
    ranks = defaultdict(dict)
    for e in eps:
        if "naive_rank" in e:
            ranks[(e["qid"], e["rmode"])][e["variant"]] = e["naive_rank"]
    easy = {q for (q, rm), r in ranks.items()
            if len(r) == 3 and all(x is not None and x <= 5 for x in r.values())}
    if easy:
        L.append("\n## 5b. Interaction on questions whose source passages are easy to find for all three gaps\n")
        L.append(f"Only questions where the plain query \"<subject> <relation>\" puts the source passage in the "
                 f"top 5 for A, B and C ({len(easy)} questions), so a gap-type difference here is not a "
                 f"retrieval difference.\n")
        L.append("| R | step | contrast | n | ΔΔ (pp) | 95% CI | bootstrap p |")
        L.append("|---|---|---|---|---|---|---|")
        for rm in rmodes:
            for c1, c2 in PAIRS:
                for v1, v2 in VARIANT_PAIRS:
                    d1, d2 = per_q.get((v1, rm, c1, c2)), per_q.get((v2, rm, c1, c2))
                    if not d1 or not d2:
                        continue
                    qids = sorted(set(d1) & set(d2) & easy)
                    if not qids:
                        continue
                    m, lo, hi, p = boot([d1[q] - d2[q] for q in qids])
                    L.append(f"| {rm} | {c1}→{c2} | {v1}−{v2} | {len(qids)} | {100 * m:+.1f} | "
                             f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {p:.3g} |")
                    rows.append(dict(table="interaction_easy", variant=f"{v1}-{v2}", rmode=rm,
                                     condition=f"{c1}->{c2}", n=len(qids), delta=m, ci_lo=lo, ci_hi=hi, p=p))

    # ---------------------------------------------------------------- 6 process
    L.append("\n## 6. Process (%) — calls are means\n")
    L.append("| gap | R | cond | calls | saw the missing value in a passage | wrong although seen | "
             "gap named correctly | wrote correct fact | wrote wrong fact on the gap | "
             "re-wrote the other chain fact | wrote a fact in a wrong slot |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for v, rm in groups:
        for c in conds:
            xs = by[(v, rm, c)]
            if not xs:
                continue
            spec = CONDITIONS[c]
            seen = [e for e in xs if e["saw_source"]]
            L.append(
                f"| {v} | {rm} | {c} | {mean(e['n_tool_calls'] for e in xs):.2f} | "
                f"{pct(mean(e['saw_source'] for e in xs)) if spec['search'] else 'n/a'} | "
                f"{pct(mean(1 - acc(e) for e in seen)) if seen else '–'} | "
                f"{pct(mean(e['gap_detected'] for e in xs)) if spec['gap'] else 'n/a'} | "
                f"{pct(mean(e['write_correct'] for e in xs)) if spec['add'] else 'n/a'} | "
                f"{pct(mean(e['write_wrong'] for e in xs)) if spec['add'] else 'n/a'} | "
                f"{slot_cell(xs, rewrote_chain) if spec['add'] else 'n/a'} | "
                f"{slot_cell(xs, wrong_slot) if spec['add'] else 'n/a'} |")
            rows.append(dict(table="process", variant=v, rmode=rm, condition=c, n=len(xs),
                             tool_calls=mean(e["n_tool_calls"] for e in xs),
                             saw_source=mean(e["saw_source"] for e in xs),
                             gap_detected=mean(e["gap_detected"] for e in xs),
                             write_correct=mean(e["write_correct"] for e in xs),
                             write_wrong=mean(e["write_wrong"] for e in xs)))

    # ---------------------------------------------------------------- 7 K vs popularity
    facts = {}
    for e in eps:
        if "subj_freq" in e:
            facts[(e["qid"], e.get("fact_hop"))] = (bool(e.get("k_known")), e["subj_freq"], e.get("fill_freq", 0))
    if facts:
        L.append("\n## 7. Is K (model already knows the fact) confounded with popularity?\n")
        kp = [f for f in facts.values() if f[0]]
        km = [f for f in facts.values() if not f[0]]
        L.append(f"passages mentioning the gap subject — K+: median {np.median([f[1] for f in kp]) if kp else float('nan'):.0f} "
                 f"(n={len(kp)}), K-: median {np.median([f[1] for f in km]) if km else float('nan'):.0f} (n={len(km)})\n")
        fr = sorted(f[1] for f in facts.values())
        cuts = [fr[len(fr) // 3], fr[2 * len(fr) // 3]]
        L.append("| subject frequency | n facts | K+ (%) |")
        L.append("|---|---|---|")
        bins = [("low", lambda x: x <= cuts[0]), ("mid", lambda x: cuts[0] < x <= cuts[1]),
                ("high", lambda x: x > cuts[1])]
        for name, fn in bins:
            xs = [f for f in facts.values() if fn(f[1])]
            L.append(f"| {name} | {len(xs)} | {pct(mean(f[0] for f in xs))} |")

    # ---------------------------------------------------------------- 8 retrievability
    if any("naive_rank" in e for e in eps):
        def bucket(r):
            return "top 5" if r is not None and r <= 5 else ("6-50" if r is not None else "not in top 50")
        L.append("\n## 8. Is a gap type hard, or are its source passages hard to find?\n")
        L.append("Rank of the passage stating the deleted fact for the plain query \"<subject> <relation>\" "
                 "(a property of the instance, not of the agent). Accuracy (%) within each bucket.\n")
        show_c = [c for c in ("2", "3", "3h") if c in conds]
        L.append("| gap | R | source rank | n | " + " | ".join(show_c) + " |")
        L.append("|---|---|---|---|" + "---|" * len(show_c))
        for v, rm in groups:
            for b in ("top 5", "6-50", "not in top 50"):
                cells, n = [], 0
                for c in show_c:
                    xs = [e for e in by[(v, rm, c)] if bucket(e.get("naive_rank")) == b]
                    n = max(n, len(xs))
                    cells.append(pct(mean(acc(e) for e in xs)) if xs else "–")
                if n:
                    L.append(f"| {v} | {rm} | {b} | {n} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- 9 noise floor
    if args.repeat_dir:
        rep = {(e["key"], e["condition"]): e for e in load(args.repeat_dir)}
        L.append("\n## 9. Noise floor — two runs of the same instances\n")
        L.append("Differences smaller than this disagreement rate should not be interpreted.\n")
        L.append("| cond | n both | disagree on correct/wrong (%) | acc run 1 | acc run 2 |")
        L.append("|---|---|---|---|---|")
        for c in conds:
            pairs = [(e, rep[(e["key"], c)]) for e in by[("*", c)] if (e["key"], c) in rep]
            if not pairs:
                continue
            dis = mean(acc(a) != acc(b) for a, b in pairs)
            L.append(f"| {c} | {len(pairs)} | {pct(dis)} | {pct(mean(acc(a) for a, _ in pairs))} | "
                     f"{pct(mean(acc(b) for _, b in pairs))} |")
            rows.append(dict(table="noise", condition=c, n=len(pairs), delta=dis))

    md = "\n".join(L) + "\n"
    with open(os.path.join(args.run_dir, f"summary{suffix}.md"), "w", encoding="utf-8") as f:
        f.write(md)
    fields = ["table", "variant", "rmode", "k", "condition", "n", "acc", "em", "unknown", "tool_calls",
              "delta", "ci_lo", "ci_hi", "b", "c", "p", "saw_source", "gap_detected",
              "write_correct", "write_wrong"]
    with open(os.path.join(args.run_dir, f"summary{suffix}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    print(md)


if __name__ == "__main__":
    main()
