"""Report of scripts/think.sh (DESIGN 13.23, part T): the same questions and conditions with the models' thinking on.

python scripts/think_report.py runs/qwen3-14b-w18 runs/qwen3-32b-w18 --runs-dir runs [--out runs/think_summary.md]

  run dirs    the models that ran with thinking on (records in <run>/trainkb_heldout_think; the thinking-off records
              of the same questions are read from <run>/trainkb_heldout)
  --runs-dir  every model's run folder, for the last table: the mean over all models when each Qwen3 model's
              thinking-on records stand in for its thinking-off ones
Scores: the semantic judge (the main model with thinking off, as everywhere). gaps = NA, NB, NN and whole KB = all
four, weighted as in the whole train-only KB. Differences are paired over questions, 95% bootstrap intervals. The
readings are DESIGN 13.23's, fixed before the run; none of them changes the verdicts of 13.13 or 13.18, which were
made with thinking off.
"""
import argparse
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import baselines_report as BR  # noqa: E402
from kbgap.pipeline import read_jsonl  # noqa: E402

CONDS = ("2", "2r", "5cx")
T = "+T"                       # a condition's records with thinking on
CUT_LIMIT = 0.20               # 13.23: above this share of calls cut inside the thoughts, a row is not read
RULE_GAP = 3.0


def load(run_dir, from_sub, sub):
    """(recs, keys, calls): thinking-off records under their names, thinking-on ones under name+T."""
    on_dir, off_dir = os.path.join(run_dir, sub), os.path.join(run_dir, from_sub)
    sel = os.path.join(on_dir, "selection.jsonl")
    if not os.path.exists(sel):
        sel = os.path.join(off_dir, "selection.jsonl")
    keys = BR.listed_keys(sel, 0) if os.path.exists(sel) else {}
    recs = {}
    if os.path.isdir(off_dir):
        recs.update({k: v for k, v in BR.load_scores(off_dir).items() if k[0] in keys})
    if os.path.exists(os.path.join(on_dir, "episodes.jsonl")):
        for (k, c), v in BR.load_scores(on_dir).items():
            if k in keys and v.get("thinking"):
                recs[(k, c + T)] = v
    calls = read_jsonl(os.path.join(on_dir, "think_calls.jsonl"))
    return recs, keys, calls


def n_of(recs, keys, cond):
    return sum((k, cond) in recs for k in keys)


def call_stats(calls):
    by = defaultdict(list)
    for c in calls:
        by[c.get("condition") or "?"].append(c)
    out = {}
    for cond, xs in by.items():
        n = len(xs)
        out[cond] = dict(n=n, thoughts=sum(x.get("think_chars", 0) > 0 for x in xs) / n,
                         tagged=sum(bool(x.get("tagged")) or x.get("think_chars", 0) > 0 for x in xs) / n,
                         cut=sum(bool(x.get("cut")) for x in xs) / n,
                         tokens=sum(x.get("completion_tokens", 0) for x in xs) / n,
                         seconds=sum(x.get("seconds", 0.0) for x in xs) / n)
    return out


def verdict(p, yes, no, below):
    if p is None:
        return "not run yet"
    if p[1] > 0:
        return yes
    if p[2] < 0:
        return below
    return no


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--from-sub", default="trainkb_heldout")
    ap.add_argument("--sub", default="trainkb_heldout_think")
    ap.add_argument("--list", default="heldout_list.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    for c in CONDS:
        BR.NAMES[c + T] = BR.NAMES.get(c, c) + " — thinking ON"
    L = ["# The models' thinking mode on (DESIGN 13.23, part T)", "",
         "Every other result has thinking off (greedy decoding). Here the models that have the switch repeat 2r, 5cx "
         "and 2 on the same 571 questions with it on (the model card's sampling for that mode; the thoughts are cut off "
         "every output and never kept in the conversation). Judge: the main model with thinking off. Semantic judge "
         "scores (%); *gaps* = NA, NB, NN, *whole KB* = all four, weighted as in the whole train-only KB.", ""]
    models = []
    for rd in a.run_dirs:
        tag = os.path.basename(os.path.normpath(rd))
        recs, keys, calls = load(rd, a.from_sub, a.sub)
        models.append((tag, recs, keys, calls))
    ran = [(t, r, k, c) for t, r, k, c in models if any(n_of(r, k, x + T) for x in CONDS)]
    if not ran:
        L += ["(no thinking-on record yet)", ""]

    unreadable = set()
    for tag, recs, keys, calls in ran:
        L += [f"## {tag}", ""]
        BR.model_table(tag, recs, keys, [x for c in CONDS for x in (c, c + T)], L)
        L.append("")
        st = call_stats(calls)
        if st:
            L += ["Model calls with thinking on (`fill` = the reader inside kb_chain, part of 5cx):", "",
                  "| calls of | n | thinking block | thoughts not empty | cut inside the thoughts | tokens / call | seconds / call |",
                  "|---|---|---|---|---|---|---|"]
            for cond in list(CONDS) + ["fill"] + sorted(set(st) - set(CONDS) - {"fill"}):
                if cond in st:
                    s = st[cond]
                    L.append(f"| {cond} | {s['n']} | {100 * s['tagged']:.0f}% | {100 * s['thoughts']:.0f}% | {100 * s['cut']:.0f}% | "
                             f"{s['tokens']:.0f} | {s['seconds']:.1f} |")
                    if cond in CONDS and (s["cut"] > CUT_LIMIT or s["tagged"] < 0.5):
                        unreadable.add((tag, cond))
            L.append("")
        L += ["| episodes (gaps) | n | model turns / q | ended without an answer | unknown | format errors / q |",
              "|---|---|---|---|---|---|"]
        for c in [x for c in CONDS for x in (c, c + T)]:
            eps = [recs[(k, c)] for k, cat in keys.items() if cat != "NP" and (k, c) in recs]
            if eps:
                L.append(f"| {c} | {len(eps)} | {sum(e.get('n_turns') or 0 for e in eps) / len(eps):.1f} | "
                         f"{100 * sum(e.get('finish') != 'answer' for e in eps) / len(eps):.0f}% | "
                         f"{100 * sum(bool(e.get('unknown')) for e in eps) / len(eps):.0f}% | "
                         f"{sum(e.get('format_errors') or 0 for e in eps) / len(eps):.2f} |")
        L += ["", "Paired differences, pp (95% CI):", "",
              "| quantity | thinking ON | thinking off (same questions) |", "|---|---|---|"]
        for label, x, y in (("5cx − 2r", "5cx", "2r"), ("5cx − 2", "5cx", "2"), ("2r − 2", "2r", "2")):
            for w, wn in ((BR.W_GAP, "gaps"), (BR.W_ALL, "whole KB")):
                L.append(f"| {label}, {wn} | {BR.fmt_diff(BR.paired(recs, keys, x + T, y + T, w))} | "
                         f"{BR.fmt_diff(BR.paired(recs, keys, x, y, w))} |")
        L += ["", "| what thinking changes for a condition (ON − off) | gaps | whole KB |", "|---|---|---|"]
        for c in CONDS:
            L.append(f"| {c} | {BR.fmt_diff(BR.paired(recs, keys, c + T, c, BR.W_GAP))} | "
                     f"{BR.fmt_diff(BR.paired(recs, keys, c + T, c, BR.W_ALL))} |")
        L.append("")
    if unreadable:
        L += ["**Not readable:** for " + ", ".join(f"{t} / {c}" for t, c in sorted(unreadable)) + " more than "
              f"{100 * CUT_LIMIT:.0f}% of the agent's calls ran out of tokens inside the thoughts, or fewer than half "
              "had a thinking block at all. Those rows do not measure thinking mode (13.23).", ""]

    # ---- means and the reading
    L += ["## Means and the reading of 13.23", ""]
    full = [(t, r, k) for t, r, k, _ in ran if n_of(r, k, "5cx" + T) and n_of(r, k, "2r" + T)]
    p_gap = BR.pooled([(r, k) for _, r, k in full], "5cx" + T, "2r" + T, BR.W_GAP) if full else None
    p_all = BR.pooled([(r, k) for _, r, k in full], "5cx" + T, "2r" + T, BR.W_ALL) if full else None
    off_gap = BR.pooled([(r, k) for _, r, k in full], "5cx", "2r", BR.W_GAP) if full else None
    L += [f"Mean over the models that ran with thinking on ({', '.join(t for t, _, _ in full) or 'none yet'}), on the "
          "questions all of them have:", "",
          "| quantity | thinking ON | thinking off |", "|---|---|---|",
          f"| 5cx − 2r, gaps | {BR.fmt_diff(p_gap)} | {BR.fmt_diff(off_gap)} |",
          f"| 5cx − 2r, whole KB | {BR.fmt_diff(p_all)} | "
          f"{BR.fmt_diff(BR.pooled([(r, k) for _, r, k in full], '5cx', '2r', BR.W_ALL) if full else None)} |"]
    for c in CONDS:
        have = [(r, k) for _, r, k, _ in ran if n_of(r, k, c + T)]
        L.append(f"| {c}: ON − off, gaps | {BR.fmt_diff(BR.pooled(have, c + T, c, BR.W_GAP) if have else None)} | |")
    L.append("")
    bad = sorted({t for t, c in unreadable if c in ("2r", "5cx")})
    part = [f"{t} ({min(n_of(r, k, '5cx' + T), n_of(r, k, '2r' + T))} of {len(k)} questions)" for t, r, k in full
            if min(n_of(r, k, "5cx" + T), n_of(r, k, "2r" + T)) < len(k)]
    if bad:
        L += [f"**T1 is not read:** the rows of {', '.join(bad)} are not readable (above).", ""]
    elif part or not full:
        L += ["**T1 is not read yet:** " + ("the run is not complete for " + ", ".join(part) + "; the same command runs "
                                            "the rest." if part else "no model has 2r and 5cx with thinking on."), ""]
    else:
        L += ["**T1 (13.23).** " + verdict(
            p_gap,
            "With thinking on, 5cx is still above 2r for the Qwen3 models: their gain does not come from thinking being off.",
            "With thinking on, no gain of 5cx over 2r is shown for the Qwen3 models: their gain in 13.18 belongs to the "
            "thinking-off setting, and the paper has to say so.",
            "With thinking on, 5cx is below 2r for the Qwen3 models.")
            + (f" ({p_gap[0]:+.1f} [{p_gap[1]:+.1f}, {p_gap[2]:+.1f}] on the gaps.)" if p_gap else ""), ""]

    # every model, each Qwen3 model in thinking mode
    if a.runs_dir and os.path.isdir(a.runs_dir):
        on_tags = {t for t, _, _ in full}
        mixed, used = [], []
        for name in sorted(os.listdir(a.runs_dir)):
            rd = os.path.join(a.runs_dir, name)
            if not os.path.isdir(os.path.join(rd, a.from_sub)):
                continue
            recs, keys, _ = load(rd, a.from_sub, a.sub)
            if not (n_of(recs, keys, "5cx") and n_of(recs, keys, "2r")):
                continue
            suf = T if name in on_tags else ""
            for c in ("5cx", "2r"):
                for k in keys:
                    if (k, c + suf) in recs:
                        recs[(k, c + "*")] = recs[(k, c + suf)]
            mixed.append((recs, keys))
            used.append(f"{name} ({'thinking ON' if suf else 'off'})")
        if mixed and on_tags:
            g = BR.pooled(mixed, "5cx*", "2r*", BR.W_GAP)
            w = BR.pooled(mixed, "5cx*", "2r*", BR.W_ALL)
            g0 = BR.pooled(mixed, "5cx", "2r", BR.W_GAP)
            L += ["Mean over every model, each Qwen3 model with its thinking-on records in place of its thinking-off "
                  f"ones ({'; '.join(used)}), on the questions all of them have:", "",
                  "| quantity | mixed (Qwen3 thinking ON) | all thinking off, same questions |", "|---|---|---|",
                  f"| 5cx − 2r, gaps | {BR.fmt_diff(g)} | {BR.fmt_diff(g0)} |",
                  f"| 5cx − 2r, whole KB | {BR.fmt_diff(w)} | {BR.fmt_diff(BR.pooled(mixed, '5cx', '2r', BR.W_ALL))} |", ""]
            if bad or part:
                L += ["**T2 is not read** (" + ("rows not readable" if bad else "the run is not complete") + ", above).", ""]
            elif g and w:
                ok = g[0] >= RULE_GAP and g[1] > 0 and w[0] >= 0
                L += ["**T2 (13.23; the rule of 13.13: gaps at least +3.0 pp with the interval above 0, whole KB not "
                      "below 0).** " + ("The claim on 2Wiki stands when the Qwen3 models think."
                                        if ok else "The claim on 2Wiki does not stand when the Qwen3 models think: it is a "
                                        "claim about the thinking-off setting.")
                      + f" (gaps {g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}], whole KB {w[0]:+.1f})", ""]
    L += ["Known before the run (13.23): thinking on also changes the decoding (sampling at the model card's settings "
          "instead of greedy), so ON − off is the effect of the mode as it is meant to be used, not of the thoughts "
          "alone. One sampled run per question; the thoughts are not scored. phi-4 and Qwen2.5-32B have no such switch.", ""]
    text = "\n".join(L)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
