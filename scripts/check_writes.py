"""Which relation names did the agent use for its writes and gap statements? (measurement check)

In gap type C the relation is gone from the KB schema, so the agent may name it differently
("directed by" for director). If the scorer's synonym table misses that name, a correct write
is counted as "wrong slot" and a correct gap statement as wrong. This lists, per gap type and
condition, the writes whose subject and value match the deleted fact but whose relation name
did not match - those are scoring misses, not agent errors.

python scripts/check_writes.py runs/qwen3-32b/pilot --condition 3
"""
import argparse
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kbgap.pipeline import read_jsonl  # noqa: E402
from kbgap.text import norm  # noqa: E402


def key(x: str) -> str:
    return re.sub(r"\s*\(.*?\)\s*$", "", norm(x or "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--condition", default="3")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    eps = [e for e in read_jsonl(os.path.join(a.run_dir, "episodes.jsonl")) if e["condition"] == a.condition]
    for v in ("A", "B", "C"):
        xs = [e for e in eps if e["variant"] == v]
        missed, slot, stmts = Counter(), Counter(), Counter()
        n_slot = 0
        for e in xs:
            gs, gr = e["gap"][0], e["gap"][1]
            gold = key(e["gold_fill"])
            for w in e.get("writes", []):
                if not w.get("accepted") or w.get("on_gap") or w.get("on_chain"):
                    continue
                n_slot += 1
                same_fact = key(w["subject"]) in (key(gs),) and gold and (gold in key(w["object"]) or key(w["object"]) in gold)
                (missed if same_fact else slot)[f'{gr}  ->  {w["relation"]}'] += 1
            st = e.get("gap_statement")
            if st and not e.get("gap_detected"):
                parts = [p.strip() for p in st.split("|")]
                if len(parts) >= 2 and key(parts[0]) == key(gs):
                    stmts[f"{gr}  ->  {parts[1]}"] += 1
        print(f"\n=== gap {v}, condition {a.condition}: {len(xs)} episodes, {n_slot} accepted 'wrong slot' writes")
        print(f"  scored wrong only because of the relation NAME (subject+value = deleted fact): {sum(missed.values())}")
        for k, c in missed.most_common(a.top):
            print(f"     {c:3d}  {k}")
        print(f"  really another slot: {sum(slot.values())}")
        for k, c in slot.most_common(a.top):
            print(f"     {c:3d}  {k}")
        print(f"  gap statements with the right subject but an unmatched relation name: {sum(stmts.values())}")
        for k, c in stmts.most_common(a.top):
            print(f"     {c:3d}  {k}")


if __name__ == "__main__":
    main()
