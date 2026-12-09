"""Print episodes for qualitative reading (needs --save-messages during the run).

python scripts/show.py runs/qwen3-32b --variant B --condition 3 --wrong --limit 3
python scripts/show.py runs/qwen3-32b --qid 8813f87c0bdd11eba7f7acde48001122
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kbgap.pipeline import read_jsonl  # noqa: E402


def clip(text: str, n: int) -> str:
    """The first n characters; a "Note: ..." that an observation ends with is kept when the cut would drop it."""
    i = text.rfind("\n\nNote: ")
    return text[:n] + (" [...]" + text[i:] if i >= n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--qid")
    ap.add_argument("--variant")
    ap.add_argument("--rmode")
    ap.add_argument("--condition")
    ap.add_argument("--wrong", action="store_true", help="only episodes judged wrong")
    ap.add_argument("--finish", help="only episodes that ended this way: answer, budget, format, context")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--chars", type=int, default=900)
    ap.add_argument("--prefer-noted", action="store_true",
                    help="episodes in which a note was appended to a result come first")
    a = ap.parse_args()
    shown = 0
    rows = read_jsonl(os.path.join(a.run_dir, "episodes.jsonl"))
    if a.prefer_noted:
        rows = sorted(rows, key=lambda e: e.get("note_at") is None)      # stable: file order within each group
    for e in rows:
        if a.qid and e["qid"] != a.qid:
            continue
        if a.variant and e["variant"] != a.variant:
            continue
        if a.rmode and e["rmode"] != a.rmode:
            continue
        if a.condition and e["condition"] != a.condition:
            continue
        if a.finish and e.get("finish") != a.finish:
            continue
        ok = e["em"] > 0 or e["contains"] > 0 or e.get("alias", 0) > 0
        if a.wrong and ok:
            continue
        print("=" * 100)
        print(f"{e['key']}  cond={e['condition']}  K={'+' if e.get('k_known') else '-'}  "
              f"finish={e.get('finish')}  pred={e['prediction']!r}  gold={e['gold']!r}  {'OK' if ok else 'WRONG'}")
        print(f"gap={' | '.join(e['gap'])} | ?   fill={e['gold_fill']!r}   "
              f"acted on={e.get('gap_statement')!r} ({'right' if e.get('gap_detected') else 'wrong/none'})  "
              f"saw value={e['saw_source']}")
        if e.get("two_phase"):
            print(f"two-phase: KB completed={e.get('kb_complete')}  stage 1 ended={e.get('aug_end')} "
                  f"({e.get('aug_calls')} calls)  stage 2 calls={e.get('ans_calls')}")
        for w in e["writes"]:
            print(f"  write: {w['subject']} | {w['relation']} | {w['object']}  "
                  f"accepted={w['accepted']} on_gap={w.get('on_gap')} correct={w.get('correct')} {w.get('message', '')}")
        for f in e.get("fills") or []:
            tries = "; ".join(f"{t['query']!r} -> {t['verdict']}" for t in f["tries"])
            print(f"  {f.get('tool', 'fill')}: {f['subject']} | {f['relation']} | ?  -> {f['result']}"
                  + (f" {f['object']!r}" if f.get("object") else "") + (f"   [{tries}]" if tries else ""))
        for n in e.get("notes") or []:
            print(f"  note: {n['text'][:110]}  accepted={n['accepted']} {n.get('message', '')}")
        if e.get("messages"):
            print("======== stage 1: augment" if e.get("two_phase") else "", end="\n" if e.get("two_phase") else "")
        for m in (e.get("messages") or [])[1:]:
            print(f"--- {m['role']}\n{clip(m['content'], a.chars)}")
        if e.get("answer_messages"):
            print("======== stage 2: answer from the KB only")
            for m in e["answer_messages"][1:]:
                print(f"--- {m['role']}\n{m['content'][:a.chars]}")
        shown += 1
        if shown >= a.limit:
            break
    if shown == 0:
        print("no matching episodes (did you run with --save-messages?)")


if __name__ == "__main__":
    main()
