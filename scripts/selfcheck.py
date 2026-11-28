"""Assertions on a run made with the scripted gold policy (--oracle or MOCK_LLM=1).

If these fail, the data/tool plumbing is broken - not the model.
python scripts/selfcheck.py runs/_oracle --data-dir data
"""
import argparse
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kbgap.pipeline import read_jsonl  # noqa: E402
from kbgap.prompts import CONDITIONS  # noqa: E402


def acc(e):
    return float(e["em"] > 0 or e["contains"] > 0 or e.get("alias", 0) > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--data-dir", default="data")
    a = ap.parse_args()
    eps = read_jsonl(os.path.join(a.run_dir, "episodes.jsonl"))
    sel = [r for r in read_jsonl(os.path.join(a.run_dir, "selection.jsonl")) if r["accepted"]]
    src = {}
    for row in read_jsonl(os.path.join(a.data_dir, "instances.jsonl")):
        src[row["key"]] = set(row["source_docs"])
    by = defaultdict(list)
    for e in eps:
        by[e["condition"]].append(e)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    check("episodes exist", len(eps) > 0, f"{len(eps)} episodes, {len(sel)} questions")
    if "1" in by:
        check("condition 1 (KB only) never answers: the deleted fact does not leak through the KB",
              sum(acc(e) for e in by["1"]) == 0, f"{sum(acc(e) for e in by['1']):.0f} correct of {len(by['1'])}")
    if "G" in by:
        check("condition G: a correct generated write lets the agent finish from the KB",
              all(acc(e) for e in by["G"]), f"{sum(acc(e) for e in by['G']):.0f} of {len(by['G'])}")
    for c in ("2", "2p", "3", "3h"):
        rp = [e for e in by.get(c, []) if e["rmode"] == "R+"]
        if rp:
            a_ = sum(acc(e) for e in rp) / len(rp)
            check(f"condition {c}, R+: the source passage is retrievable with a naive query", a_ >= 0.7, f"acc {a_:.2f}")
    rminus = [e for e in eps if e["rmode"] == "R-"]
    if rminus:
        leaked = 0
        for e in rminus:
            shown = set()
            for m in e.get("messages") or []:
                if m["role"] == "user" and m["content"].startswith("Observation:"):
                    shown |= {int(x) for x in re.findall(r"\[P(\d+)\]", m["content"])}
            leaked += bool(shown & src.get(e["key"], set())) or bool(e["saw_source"])
        check("R-: blocked source passages never appear in search results", leaked == 0, f"{leaked} leaks in {len(rminus)}")
        bad = [w for e in rminus if CONDITIONS[e["condition"]]["add"] == "verified"
               for w in e["writes"] if w["accepted"] and w.get("on_gap")]
        check("R-: verified kb_add cannot write the gap fact without a source passage", not bad, f"{len(bad)} accepted")
    for c, spec in CONDITIONS.items():
        xs = by.get(c, [])
        if not xs:
            continue
        if not spec["search"]:
            check(f"condition {c}: no search calls", all(e["calls"].get("search", 0) == 0 for e in xs))
        if not spec["add"]:
            check(f"condition {c}: no KB writes", all(not e["writes"] for e in xs))
    gap = [e for e in eps if CONDITIONS[e["condition"]]["gap"] and e["gap_stated"]]
    if gap:
        check("named gaps are scored as the deleted fact", all(e["gap_detected"] for e in gap),
              f"{sum(e['gap_detected'] for e in gap)} of {len(gap)}")
    wr = [w for e in eps for w in e["writes"] if w["accepted"] and w.get("on_gap")]
    if wr:
        check("accepted writes of the gold value are scored correct", all(w["correct"] for w in wr),
              f"{sum(w['correct'] for w in wr)} of {len(wr)}")
    if sel:
        k = sum(r["k_hop1"] for r in sel) + sum(r["k_hop2"] for r in sel)
        share = k / (2 * len(sel))
        check("K probe separates known from unknown facts (the oracle knows about half)", 0.2 <= share <= 0.8,
              f"K+ share {share:.2f}")
    keys = [(e["key"], e["condition"]) for e in eps]
    check("no duplicate episodes", len(keys) == len(set(keys)))
    print("SELFCHECK", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
