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


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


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
    for c in ("2", "2p", "3", "3h", "4", "4p"):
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
        bad = [w for e in rminus if CONDITIONS[e["condition"]].get("fill") == "kb" and CONDITIONS[e["condition"]].get("verify")
               for w in e["writes"] if w["accepted"] and w.get("on_gap")]
        check("R-: checked kb_fill cannot write the gap fact without a source passage", not bad, f"{len(bad)} accepted")
    for c, spec in CONDITIONS.items():
        xs = by.get(c, [])
        if not xs:
            continue
        if not spec["search"]:
            check(f"condition {c}: no search calls", all(e["calls"].get("search", 0) == 0 for e in xs))
        if not spec["add"] and spec.get("augment") != "oracle":
            check(f"condition {c}: no KB writes", all(not e["writes"] for e in xs))
        if spec.get("two_phase"):
            check(f"condition {c}: the answer stage sees no passage",
                  all(not any("[P" in m["content"] for m in (e.get("answer_messages") or []) if m["role"] == "user")
                      for e in xs))
            check(f"condition {c}: the answer stage uses kb_lookup only",
                  all(set(e.get("ans_calls_detail", {})) <= {"kb_lookup"} for e in xs))
            check(f"condition {c}: the augment stage never answers", all(e.get("aug_end") != "answered" for e in xs))
    for c in ("4", "4u", "4un"):
        xs = by.get(c, [])
        if not xs:
            continue
        check(f"condition {c}: no passage text reaches the agent",
              all(not any("[P" in m["content"] for m in (e.get("messages") or []) if m["role"] == "user") for e in xs))
        check(f"condition {c}: tool calls = the agent's calls + the further searches of kb_fill",
              all(e["n_tool_calls"] == sum(e["calls"].values()) + sum(max(0, len(f["tries"]) - 1) for f in e["fills"])
                  for e in xs if e["finish"] != "budget"))
        check(f"condition {c}: every search of kb_fill is counted", all(e["fill_searches"] == sum(len(f["tries"]) for f in e["fills"]) for e in xs))
        named = [e for e in xs if e["fills"]]
        check(f"condition {c}: the fact named in kb_fill is scored as the gap", named and all(e["gap_detected"] for e in named),
              f"{sum(e['gap_detected'] for e in named)} of {len(named)}")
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
    for c in ("s0", "s0v", "s1", "s2"):
        xs = by.get(c, [])
        if not xs:
            continue
        rp = [e for e in xs if e["rmode"] == "R+"]
        check(f"condition {c}: one R+ episode per question (no gap type without a KB)",
              len({e["qid"] for e in rp}) == len(rp), f"{len(rp)} episodes, {len({e['qid'] for e in rp})} questions")
        check(f"condition {c}: no gap type C under R- (it blocks the same passages as A)",
              not any(e["rmode"] == "R-" and e["variant"] == "C" for e in xs))
        check(f"condition {c}: R+ is solvable by search alone", rp and mean(acc(e) for e in rp) >= 0.7,
              f"acc {mean(acc(e) for e in rp):.2f}" if rp else "no episodes")
        if c != "s2":
            check(f"condition {c}: never calls the KB", all(not e["calls"].get("kb_lookup") for e in xs))
        if c == "s1":
            good = [e for e in rp if acc(e)]
            check("s1: correct answers come with both facts noted",
                  all(e["noted_bridge"] and e["noted_answer"] for e in good),
                  f"{sum(e['noted_bridge'] and e['noted_answer'] for e in good)} of {len(good)}")
        if c == "s2":
            # the gold policy does not read cut passages, so some of its writes are refused; what must
            # hold is that the bookkeeping agrees with the accepted writes
            flags = sum(e["wrote_hop1"] + e["wrote_hop2"] for e in rp)
            writes = sum(sum(1 for w in e["writes"] if w["accepted"] and w.get("on_chain")) for e in rp)
            check("s2: recorded-hop flags agree with the accepted chain writes", flags == writes,
                  f"{flags} flags, {writes} accepted chain writes")
            both = sum(e["wrote_hop1"] and e["wrote_hop2"] for e in rp)
            check("s2: both chain facts end up in the empty KB for a good share of questions",
                  both >= 0.4 * len(rp), f"{both} of {len(rp)}")
            check("s2: the KB starts empty (kb_mode recorded)", all(e["kb_mode"] == "empty" for e in xs))
    if "kN" in by:
        check("kN: an unrepaired KB never yields the answer in the answer stage",
              sum(acc(e) for e in by["kN"]) == 0, f"{sum(acc(e) for e in by['kN']):.0f} correct of {len(by['kN'])}")
    if "kO" in by:
        ko = [e for e in by["kO"] if e["rmode"] == "R+"]
        check("kO: with the deleted fact inserted, the answer stage answers from the KB (incl. new relations in C)",
              ko and all(acc(e) for e in ko), f"{sum(acc(e) for e in ko):.0f} of {len(ko)}")
    two = [e for e in eps if CONDITIONS[e["condition"]].get("augment") == "agent"
           and CONDITIONS[e["condition"]]["add"] == "verified"]
    if two:
        agree = sum(bool(acc(e)) == bool(e["kb_complete"]) for e in two)
        check("two-phase: answered correctly exactly when the deleted fact was written (gold policy)",
              agree == len(two), f"{agree} of {len(two)}")
        rm = [e for e in two if e["rmode"] == "R-"]
        check("two-phase, R-: no completed KB without a source passage", not any(e["kb_complete"] for e in rm),
              f"{sum(e['kb_complete'] for e in rm)} of {len(rm)}")
    keys = [(e["key"], e["condition"]) for e in eps]
    check("no duplicate episodes", len(keys) == len(set(keys)))
    print("SELFCHECK", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
