"""Run the pilot.

Stage 1  select questions: A/B/C feasible -> closed-book wrong -> full-KB (condition 0) correct,
         and record whether the model knows each deleted fact (K probe).
Stage 2  run every selected question x variant x rmode x condition.

python scripts/run_pilot.py --data-dir data --out runs/qwen3-32b \
    --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 --no-thinking
python scripts/run_pilot.py --data-dir data --out runs/oracle --oracle --n 30   # smoke test
"""
import argparse
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dataclasses  # noqa: E402

from kbgap.agent import Episode, TwoPhaseEpisode, closed_book  # noqa: E402
from kbgap.judge import entails  # noqa: E402
from kbgap.retriever import doc_string  # noqa: E402
from kbgap.pipeline import load_workspace, read_jsonl, write_jsonl  # noqa: E402
from kbgap.prompts import CONDITIONS  # noqa: E402
from kbgap.text import contains_match, exact_match  # noqa: E402


def safe(fn, *a):
    """Failed calls (e.g. server errors) are not written, so a rerun retries them."""
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        print(f"[error] {type(e).__name__}: {e}", flush=True)
        return None


def correct(pred, gold, kb=None) -> bool:
    """Exact match, gold contained in the prediction, or the same KB entity under another name."""
    if exact_match(pred, gold) or contains_match(pred, gold):
        return True
    return bool(kb is not None and pred and gold in kb.resolve(pred))


def select_one(ws, llm, qid, args):
    insts = ws.instances[qid]
    a = insts[("A", "R+")]
    rec = {"qid": qid, "question": a.question, "answer": a.answer}
    meta = {"inst": a, "condition": "cb"}
    rec["closed_book"] = closed_book(llm, a.question, meta=meta)
    if correct(rec["closed_book"], a.answer, ws.kb):
        rec["accepted"], rec["reason"] = False, "closed_book_correct"
        return rec
    # R+ means the deleted fact is WRITTEN in a passage, not just that both names co-occur
    # ("member of the jury at the Berlin film festival" is not a place of death)
    if "R+" in args.rmodes and qid in args.pool:
        rec["stated_pids"] = args.pool[qid]
    elif "R+" in args.rmodes:
        cache, stated = {}, {}
        for v in args.variants:
            inst = insts[(v, "R+")]
            fact = (inst.gap_subject, inst.gap_relation, inst.gold_fill)
            ok = []
            for pid in list(inst.source_docs)[:args.judge_candidates]:
                key = (fact, pid)
                if key not in cache:
                    cache[key] = entails(llm, doc_string(ws.search.docs[pid])[:4000], *fact,
                                         meta={"inst": inst})
                if cache[key]:
                    ok.append(pid)
            stated[v] = ok
        rec["stated_pids"] = stated
        if not all(stated.values()):
            rec["accepted"] = False
            rec["reason"] = "source_not_stated"
            rec["not_stated"] = [v for v, ok in stated.items() if not ok]
            return rec
    ep = Episode(llm, ws.kb, ws.search, a, "0", args.max_tool_calls,
                 meta={"inst": a, "condition": "0"}, topk=args.topk).run()
    rec["full_kb"] = ep["prediction"]
    rec["full_kb_calls"] = ep["n_tool_calls"]
    if not correct(ep["prediction"], a.answer, ws.kb):
        rec["accepted"], rec["reason"] = False, "full_kb_wrong"
        return rec
    # Does the model already know each deleted fact? Ask it several ways, no context.
    b = insts[("B", "R+")]
    for tag, inst in (("hop1", a), ("hop2", b)):
        probes = (inst.probes or [inst.probe])[:max(1, args.k_probes)]
        answers = [closed_book(llm, q, meta={"inst": inst, "condition": "probe"}) for q in probes]
        votes = [correct(x, inst.gold_fill, ws.kb) for x in answers]
        rec[f"probe_{tag}"] = answers
        rec[f"k_votes_{tag}"] = sum(votes)
        rec[f"k_{tag}"] = sum(votes) * 2 > len(votes)          # majority of phrasings
    rec["accepted"], rec["reason"] = True, "ok"
    return rec


def stage1(ws, llm, args):
    path = os.path.join(args.out, "selection.jsonl")
    done = {r["qid"]: r for r in read_jsonl(path)}
    accepted = [r for r in done.values() if r["accepted"]]
    need = {("A", "R+"), ("B", "R+"), ("C", "R+")}
    if "R-" in args.rmodes:
        need |= {("A", "R-"), ("B", "R-"), ("C", "R-")}
    cands = sorted(q for q, d in ws.instances.items() if need <= set(d))
    random.Random(args.seed).shuffle(cands)
    excluded = set()
    for ex_path in args.exclude_from:
        excluded |= {r["qid"] for r in read_jsonl(ex_path)}
    # the dev questions can be recomputed without their files (another volume): dev tries the first
    # --exclude-n candidates of its own seed's shuffle
    base = sorted(q for q, d in ws.instances.items() if {("A", "R+"), ("B", "R+"), ("C", "R+")} <= set(d))
    for sd in args.exclude_seeds:
        order = list(base)
        random.Random(sd).shuffle(order)
        excluded |= set(order[:args.exclude_n])
    if excluded:
        cands = [q for q in cands if q not in excluded]
        print(f"[select] excluded {len(excluded)} dev qids", flush=True)
    if args.pool:
        # one question pool for every model: questions whose source passages were judged to state the
        # deleted facts in the reference run (same judge for all models); its verdicts are reused
        cands = [q for q in cands if q in args.pool]
        print(f"[select] question pool from the reference run: {len(cands)} candidates", flush=True)
    todo = [q for q in cands if q not in done]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        i = 0
        while len(accepted) < args.n and i < len(todo):
            batch = todo[i:i + args.batch]
            i += len(batch)
            futs = [pool.submit(safe, select_one, ws, llm, q, args) for q in batch]
            rows = [r for r in (f.result() for f in as_completed(futs)) if r is not None]
            if not rows:
                raise SystemExit("[select] every call in a batch failed - is the model server up? "
                                 "(see the [error] lines above and the server log)")
            write_jsonl(path, rows, mode="a")
            accepted += [r for r in rows if r["accepted"]]
            print(f"[select] tried={len(done) + i} accepted={len(accepted)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    order = {q: k for k, q in enumerate(cands)}
    accepted.sort(key=lambda r: order.get(r["qid"], 1 << 30))
    return accepted[:args.n]


def stage2(ws, llm, args, selected):
    path = os.path.join(args.out, "episodes.jsonl")
    done = {(r["key"], r["condition"]) for r in read_jsonl(path)}
    jobs = []
    for sel in selected:
        for v in args.variants:
            for rm in args.rmodes:
                inst = ws.instances[sel["qid"]].get((v, rm))
                if inst is None:
                    continue
                stated = (sel.get("stated_pids") or {}).get(v)
                if rm == "R+" and stated:
                    # "saw the source" counts only passages judged to state the fact
                    inst = dataclasses.replace(inst, source_docs=list(stated))
                hop = "hop2" if v == "B" else "hop1"
                k = (sel[f"k_{hop}"], sel.get(f"k_votes_{hop}"))
                other = "B" if v in ("A", "C") else "A"        # the other chain fact's stated passages
                aux = tuple((sel.get("stated_pids") or {}).get(other) or ()) if rm == "R+" else ()
                for c in args.conditions:
                    spec = CONDITIONS[c]
                    if spec["full_kb"] and v != args.variants[0]:
                        continue          # nothing is deleted there: one copy per question is enough
                    if spec.get("kb") in ("none", "empty"):
                        # no pre-existing KB, so the gap type only matters through what R- blocks:
                        # R+ once per question; R- for A and B (C blocks the same passages as A)
                        if (rm == "R+" and v != args.variants[0]) or (rm == "R-" and v == "C"):
                            continue
                    if (inst.key, c) not in done:
                        jobs.append((inst, c, k, aux))
    print(f"[episodes] {len(jobs)} to run ({len(done)} already done)", flush=True)

    def run(job):
        inst, c, k, aux = job
        opts = dict(meta={"inst": inst, "condition": c}, topk=args.topk, free_writes=args.free_writes,
                    aux_source=aux)
        if CONDITIONS[c].get("two_phase"):
            ep = TwoPhaseEpisode(llm, ws.kb, ws.search, inst, c, args.max_tool_calls,
                                 answer_budget=args.answer_budget, **opts)
        else:
            ep = Episode(llm, ws.kb, ws.search, inst, c, args.max_tool_calls, **opts)
        r = ep.run(save_messages=args.save_messages)
        r["k_known"], r["k_votes"] = k
        r["model"] = args.model
        r["topk"], r["retriever"] = args.topk, type(ws.search).__name__
        return r

    t0, n, failed = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(safe, run, j) for j in jobs]
        buf = []
        for f in as_completed(futs):
            r = f.result()
            n += 1
            if r is not None:
                buf.append(r)
            else:
                failed += 1
            if buf and (len(buf) >= 50 or n == len(jobs)):
                write_jsonl(path, buf, mode="a")
                buf = []
                print(f"[episodes] {n}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    if failed:
        # failed episodes are not written, so running the same command again retries only those
        print(f"[episodes] {failed} of {len(jobs)} failed and were NOT recorded - rerun to retry them", flush=True)
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--conditions", default="1,2,2p,3,3h,G")
    ap.add_argument("--variants", default="A,B,C")
    ap.add_argument("--rmodes", default="R+", help="R+, R- or R+,R-")
    ap.add_argument("--max-tool-calls", type=int, default=15)
    ap.add_argument("--answer-budget", type=int, default=8, help="KB lookups in the answer stage (two-phase)")
    ap.add_argument("--topk", type=int, default=5, help="passages per search (Search-R1 uses 3)")
    ap.add_argument("--free-writes", action="store_true",
                    help="kb_add / note_add do not count against the tool budget")
    ap.add_argument("--judge-candidates", type=int, default=4,
                    help="candidate source passages judged per fact at selection")
    ap.add_argument("--k-probes", type=int, default=3,
                    help="phrasings used to decide whether the model already knows a deleted fact")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-messages", action="store_true")
    ap.add_argument("--exclude-from", nargs="*", default=[],
                    help="selection.jsonl files whose qids are never used (e.g. the dev/dry-run split)")
    ap.add_argument("--exclude-seeds", default="", help="comma-separated seeds of dev runs to exclude")
    ap.add_argument("--exclude-n", type=int, default=64, help="questions each dev run tried")
    ap.add_argument("--pool-from", default=None,
                    help="selection.jsonl of a reference run: use only its source-stated questions "
                         "and reuse its verdicts (same question pool and R+ definition for every model)")
    ap.add_argument("--oracle", action="store_true", help="scripted gold policy (smoke test)")
    args = ap.parse_args()
    args.conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    args.variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    args.rmodes = [r.strip() for r in args.rmodes.split(",") if r.strip()]
    bad = [c for c in args.conditions if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"unknown conditions: {bad}")
    args.exclude_seeds = [int(x) for x in str(args.exclude_seeds).split(",") if x.strip()]
    args.pool = {}
    if args.pool_from and os.path.exists(args.pool_from) and \
            os.path.abspath(args.pool_from) != os.path.abspath(os.path.join(args.out, "selection.jsonl")):
        for r in read_jsonl(args.pool_from):
            sp = r.get("stated_pids")
            if sp and all(sp.values()):
                args.pool[r["qid"]] = sp
    os.makedirs(args.out, exist_ok=True)

    ws = load_workspace(args.data_dir)
    from kbgap import prompts
    prompts.configure(topk=args.topk, dense=type(ws.search).__name__.endswith("DenseSearch"))
    if args.oracle:
        from kbgap.oracle import OracleLLM
        llm, args.model = OracleLLM(), "oracle"
    else:
        from kbgap.llm import ChatLLM
        llm = ChatLLM(args.model, args.base_url, args.api_key, max_tokens=args.max_tokens,
                      no_thinking=args.no_thinking)
    selected = stage1(ws, llm, args)
    print(f"[select] using {len(selected)} questions", flush=True)
    stage2(ws, llm, args, selected)


if __name__ == "__main__":
    main()
