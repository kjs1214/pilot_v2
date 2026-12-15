"""Two checks of the DESIGN 13.13 result that read the records only (no model call). Reported beside the verdict;
they change nothing in it.

1. By question type. Leaving out every question an earlier run touched left fewer compositional questions in NB and
   NN than among the questions 13.12 used. 5c - 2r within compositional and within inference questions, and the
   same difference re-weighted to 13.12's type mix in every category.
2. Without the judge. 5c - 2r when only an exact match or the same KB entity counts as right, and per condition how
   often the judge (Qwen3-32B) accepted an answer that is neither.

python scripts/heldout_checks.py runs [--sub trainkb_heldout] [--seen-sub trainkb_unfiltered] [--out runs/heldout_checks.md]
(run from the repository root; a copy kept outside the repository finds scripts/ there or through $KBGAP_ROOT)

Same questions, weights and intervals as scripts/heldout_report.py (questions resampled jointly across the models,
within each category, or within each category and type for the re-weighted line).
"""
import argparse
import glob
import json
import os
import sys
import types
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (HERE, os.path.join(os.environ.get("KBGAP_ROOT", ""), "scripts"), os.path.join(os.getcwd(), "scripts")):
    if os.path.exists(os.path.join(_d, "baselines_report.py")):
        sys.path.insert(0, os.path.dirname(os.path.abspath(_d)))
        sys.path.insert(0, os.path.abspath(_d))
        break


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


try:
    import kbgap.pipeline  # noqa: F401,E402
except ImportError:
    # Outside the jobs' venv (bm25s, the retriever's package, missing): the reports here need only read_jsonl.
    if "kbgap" not in sys.modules:
        _pkg = types.ModuleType("kbgap")
        _pkg.__path__ = []
        sys.modules["kbgap"] = _pkg
    _mod = types.ModuleType("kbgap.pipeline")
    _mod.read_jsonl = _read_jsonl
    sys.modules["kbgap.pipeline"] = _mod
import baselines_report as BR  # noqa: E402
from heldout_report import held_keys, load  # noqa: E402

CATS, GAPS = BR.CATS, ("NA", "NB", "NN")
TYPES = ("compositional", "inference")
CONDS = ("2r", "4un", "4ung", "5c", "5cn")


def strict(e):
    return float(bool(e.get("em")) or bool(e.get("alias")))


def qtypes(recs):
    out = {}
    for (k, _), e in recs.items():
        if e.get("qtype"):
            out[k] = e["qtype"]
    return out


def share(keys, qt, cat):
    ks = [k for k, c in keys.items() if c == cat and k in qt]
    return (100 * sum(qt[k] == "compositional" for k in ks) / len(ks), len(ks)) if ks else (None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--sub", default="trainkb_heldout")
    ap.add_argument("--list", default="heldout_list.json")
    ap.add_argument("--seen-sub", default="trainkb_unfiltered")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    models, seen = [], []
    for rd in sorted(glob.glob(os.path.join(a.runs_dir, "*-w18"))):
        sub = os.path.join(rd, a.sub)
        if not os.path.exists(os.path.join(sub, "selection.jsonl")):
            continue
        tag = os.path.basename(rd)
        models.append((tag, load(sub), held_keys(sub, a.list)))
        ss = os.path.join(rd, a.seen_sub)
        if os.path.exists(os.path.join(ss, "selection.jsonl")):
            seen.append((load(ss), BR.listed_keys(os.path.join(ss, "selection.jsonl"), 0)))
    if not models:
        sys.exit(f"no {a.sub} records under {a.runs_dir}")
    qt = {}
    for _, recs, _ in models:
        qt.update(qtypes(recs))
    keys0 = models[0][2]
    sqt, skeys = {}, {}
    for recs, keys in seen:
        sqt.update(qtypes(recs))
        skeys.update(keys)

    L = ["# Checks of the 13.13 result (records only)", "",
         f"{len(models)} models, {len(keys0)} held-out questions. Gaps = NA, NB, NN; whole KB = all four, weighted as in "
         "the report. Reported beside the verdict; they change nothing in it.", "",
         "## 1. By question type", "",
         "| category | compositional, held-out | compositional, 13.12's questions |", "|---|---|---|"]
    ref = {}
    for c in CATS:
        h, hn = share(keys0, qt, c)
        s, sn = share(skeys, sqt, c)
        ref[c] = s / 100 if s is not None else None
        L.append(f"| {c} | {BR.fmt(h)}% ({hn}) | {BR.fmt(s)}% ({sn}) |")

    def by_type(t):
        return [(recs, {k: c for k, c in keys.items() if qt.get(k) == t}) for _, recs, keys in models]

    rows_all = [(recs, keys) for _, recs, keys in models]
    rew_ok = all(ref.get(c) is not None for c in CATS)

    def reweighted(w):
        """Each category's difference as the mix of its two types that 13.12's questions had."""
        if not rew_ok:
            return None
        ks = [(recs, {k: (c, qt[k]) for k, c in keys.items() if k in qt and c in w}) for _, recs, keys in models]
        w2 = {(c, t): w[c] * (ref[c] if t == "compositional" else 1 - ref[c]) for c in w for t in TYPES}
        return BR.pooled(ks, "5c", "2r", w2)

    L += ["", "5c − 2r, mean over the models, pp (95% interval):", "",
          "| questions | gaps | whole KB |", "|---|---|---|",
          f"| all (as in the report) | {BR.fmt_diff(BR.pooled(rows_all, '5c', '2r', BR.W_GAP))} | "
          f"{BR.fmt_diff(BR.pooled(rows_all, '5c', '2r', BR.W_ALL))} |"]
    for t in TYPES:
        L.append(f"| {t} only | {BR.fmt_diff(BR.pooled(by_type(t), '5c', '2r', BR.W_GAP))} | "
                 f"{BR.fmt_diff(BR.pooled(by_type(t), '5c', '2r', BR.W_ALL))} |")
    L.append(f"| re-weighted to 13.12's type mix | {BR.fmt_diff(reweighted(BR.W_GAP))} | "
             f"{BR.fmt_diff(reweighted(BR.W_ALL))} |")
    L += ["", "Per model, gaps:", "", "| model | compositional | inference |", "|---|---|---|"]
    for tag, recs, keys in models:
        cells = [BR.paired(recs, {k: c for k, c in keys.items() if qt.get(k) == t}, "5c", "2r", BR.W_GAP)
                 for t in TYPES]
        L.append(f"| {tag} | " + " | ".join(BR.fmt_diff(x) for x in cells) + " |")

    # 2. without the judge
    srows = [({k: dict(e, score=strict(e)) for k, e in recs.items()}, keys) for _, recs, keys in models]
    L += ["", "## 2. Without the judge", "",
          "Strict: right only when the answer matches exactly or names the same KB entity (no judge call).", "",
          "| scoring | gaps: 5c − 2r | whole KB: 5c − 2r |", "|---|---|---|",
          f"| judge (as in the report) | {BR.fmt_diff(BR.pooled(rows_all, '5c', '2r', BR.W_GAP))} | "
          f"{BR.fmt_diff(BR.pooled(rows_all, '5c', '2r', BR.W_ALL))} |",
          f"| strict | {BR.fmt_diff(BR.pooled(srows, '5c', '2r', BR.W_GAP))} | "
          f"{BR.fmt_diff(BR.pooled(srows, '5c', '2r', BR.W_ALL))} |",
          "", "Per model and condition, whole KB weighted. Judge only: answers the judge accepted that are neither an "
          "exact match nor the same KB entity, % of the questions.", "",
          "| model | cond | right: judge | right: strict | judge only, % |", "|---|---|---|---|---|"]
    for (tag, recs, keys), (srecs, _) in zip(models, srows):
        for c in CONDS:
            ks = [k for k in keys if (k, c) in recs]
            if not ks:
                continue
            num = den = num_s = 0.0
            by = defaultdict(list)
            for k in ks:
                by[keys[k]].append(k)
            for cat, kk in by.items():
                num += BR.W_ALL[cat] * sum(recs[(k, c)]["score"] for k in kk) / len(kk)
                num_s += BR.W_ALL[cat] * sum(srecs[(k, c)]["score"] for k in kk) / len(kk)
                den += BR.W_ALL[cat]
            only = sum(recs[(k, c)]["score"] > srecs[(k, c)]["score"] for k in ks)
            L.append(f"| {tag} | {c} | {100 * num / den:.1f} | {100 * num_s / den:.1f} | {100 * only / len(ks):.1f} |")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[checks] wrote {a.out}")


if __name__ == "__main__":
    main()
