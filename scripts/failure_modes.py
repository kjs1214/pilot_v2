"""What happens after the agent has found the missing bridge fact but still gets the question wrong?

For first-hop gaps (A, C) the second fact is still in the KB, so after finding the bridge entity
in a passage the agent only has to look that entity up in the KB. This script counts, from the
saved transcripts:
  * how often the agent looked the bridge entity up in the KB after seeing it, and the accuracy
    with and without that lookup;
  * what the wrong answers were: "unknown", the bridge entity itself, or some other answer
    (typically an attribute of a neighbouring entity in the same passage).

python scripts/failure_modes.py runs/qwen3-32b/pilot            # needs episodes saved with messages
"""
import argparse
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kbgap.agent import parse_action, parse_turn  # noqa: E402
from kbgap.pipeline import read_jsonl  # noqa: E402
from kbgap.text import norm  # noqa: E402


def key(x) -> str:
    return re.sub(r"\s*\(.*?\)\s*$", "", norm(str(x or ""))).strip()


def same(a, b) -> bool:
    a, b = key(a), key(b)
    return bool(a and b and (a == b or a in b or b in a))


def correct(e, strict=False) -> bool:
    if strict:
        return e["em"] > 0 or e.get("alias", 0) > 0
    return e["em"] > 0 or e["contains"] > 0 or e.get("alias", 0) > 0


def looked_up_bridge(e) -> bool:
    for m in e.get("messages") or []:
        if m["role"] != "assistant":
            continue
        kind, payload, _, _ = parse_turn(m["content"])
        if kind != "action":
            continue
        name, args = parse_action(payload)
        if name == "kb_lookup" and same((args or {}).get("entity") or (args or {}).get("_"), e["gold_fill"]):
            return True
    return False


def pct(a, b) -> str:
    return f"{100 * a / b:5.1f}" if b else "    –"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--strict", action="store_true", help="exact match or same KB entity only")
    ap.add_argument("--rmode", default="R+")
    a = ap.parse_args()
    eps = [e for e in read_jsonl(os.path.join(a.run_dir, "episodes.jsonl")) if e.get("rmode", "R+") == a.rmode]
    if not any(e.get("messages") for e in eps):
        raise SystemExit("episodes were saved without transcripts (--save-messages)")
    by = defaultdict(list)
    for e in eps:
        by[(e["variant"], e["condition"])].append(e)
    conds = [c for c in ("2", "2a", "2b", "2r", "2p", "3", "3h") if any(k[1] == c for k in by)]

    ctrl = by[("A", "0s")]
    if ctrl:
        lk = [e for e in ctrl if looked_up_bridge(e)]
        se = [e for e in ctrl if e["calls"].get("search", 0) > 0]
        print("Control - nothing is missing, search is available (0s): "
              f"{len(ctrl)} questions, looked the bridge up in the KB {pct(len(lk), len(ctrl)).strip()}%, "
              f"searched at all {pct(len(se), len(ctrl)).strip()}%, "
              f"accuracy {pct(sum(correct(e, a.strict) for e in ctrl), len(ctrl)).strip()}%\n")

    print("First-hop gaps (A, C): after the bridge entity was visible in a passage, did the agent look it up in the KB?")
    print("| gap | cond | saw bridge | looked it up in KB (%) | acc if looked up | acc if not |")
    print("|---|---|---|---|---|---|")
    for v in ("A", "C"):
        for c in conds:
            saw = [e for e in by[(v, c)] if e["saw_source"]]
            yes = [e for e in saw if looked_up_bridge(e)]
            no = [e for e in saw if not looked_up_bridge(e)]
            print(f"| {v} | {c} | {len(saw)} | {pct(len(yes), len(saw))} | "
                  f"{pct(sum(correct(e, a.strict) for e in yes), len(yes))} | "
                  f"{pct(sum(correct(e, a.strict) for e in no), len(no))} |")

    print("\nWrong answers after the missing value was visible: what did the agent answer? (% of those episodes)")
    print("| gap | cond | wrong after seeing | unknown | the bridge entity itself | another answer |")
    print("|---|---|---|---|---|---|")
    for v in ("A", "B", "C"):
        for c in conds:
            bad = [e for e in by[(v, c)] if e["saw_source"] and not correct(e, a.strict)]
            unk = [e for e in bad if e.get("unknown")]
            bridge = [e for e in bad if not e.get("unknown") and v != "B" and same(e["prediction"], e["gold_fill"])]
            other = len(bad) - len(unk) - len(bridge)
            print(f"| {v} | {c} | {len(bad)} | {pct(len(unk), len(bad))} | "
                  f"{pct(len(bridge), len(bad)) if v != 'B' else '  n/a'} | {pct(other, len(bad))} |")


if __name__ == "__main__":
    main()
