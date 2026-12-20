"""Episodes on the train-only KB (data from scripts/prepare_trainkb.py).

Nothing is deleted here: the agent's KB is the one built from the 2Wiki train split, and a question's
gap is whatever that KB does not happen to contain (categories NP / NA / NB / NN).

Stage 1  select questions per category, with the filters of the main runs:
           closed-book wrong -> for BOTH chain facts some candidate passage is judged to state the
           fact -> the model answers correctly when it is given a KB that has the whole chain
           (the reference KB of --ref-data-dir; used for this check and for name matching in the
           scores only, never shown to the agent in stage 2).
Stage 2  run every selected question under its category's conditions (default: NP 2 | NA 2, 2r | NN 2, 2r).

python scripts/run_trainkb.py --data-dir data_wiki18_trainkb --ref-data-dir data_wiki18 \
    --out runs/qwen3-32b-w18/trainkb --model Qwen/Qwen3-32B --no-thinking --topk 3 --free-writes
Other models: --pool-from runs/<main>-w18/trainkb/selection.jsonl reuses the main model's verdicts on
which passages state the facts (one question pool and one judge for every model).

Held-out runs (scripts/verify4u.sh): --existing-only uses the questions selected before and selects no new
one; --exclude-qids FILE leaves out the questions listed there (the pilot questions); --require-cond 2r keeps
the questions that have an episode under that condition already; --heldout-out FILE writes the list that is
run (the report reads the same file); --plan-only stops after writing it (no model call). --deadline EPOCH
starts no episode after that time: the rest is left for the same command to run later.

Baseline runs (scripts/baselines.sh): --only-qids FILE runs the questions listed there (the held-out list), in its
order; --limit-per-cat N keeps the first N of each category (the questions the published methods run on). --unfiltered selects without any filter of stage 1: the first --n
candidates per category of the seeded shuffle, whether or not the model answers them closed-book, a passage is
judged to state the facts or the full KB is answered right (a design check: does the selection favour a method?).
Use its own --out; the candidate passages stand in for the judged ones in stated_pids. --offset K skips the first K
of each category's order and --exclude-used FILE the questions any earlier run used (scripts/heldout5c.sh: the
first 150 unused questions after position 150, which no run has looked at).

Thinking mode (scripts/think.sh, DESIGN 13.23): --thinking instead of --no-thinking, in its own --out (a copy of the
selection and of the list of the run it repeats, with --existing-only --only-qids): the same questions, the same
conditions, the model's thinking switched on.
"""
import argparse
import dataclasses
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kbgap.agent import Episode, closed_book  # noqa: E402
from kbgap.judge import entails  # noqa: E402
from kbgap.kb import KnowledgeBase  # noqa: E402
from kbgap.pipeline import load_workspace, read_jsonl, write_jsonl  # noqa: E402
from kbgap.prompts import CONDITIONS  # noqa: E402
from kbgap.retriever import doc_string  # noqa: E402
from kbgap.text import contains_match, exact_match  # noqa: E402

DEFAULT_CONDS = "NP:2;NA:2,2r;NN:2,2r"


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


def parse_conds(spec: str) -> dict:
    out = {}
    for part in spec.split(";"):
        if part.strip():
            cat, conds = part.split(":")
            out[cat.strip()] = [c.strip() for c in conds.split(",") if c.strip()]
    return out


def load_ref_kb(ref_dir: str) -> KnowledgeBase:
    with open(os.path.join(ref_dir, "kb_triples.json"), encoding="utf-8") as f:
        triples = [tuple(t) for t in json.load(f)]
    with open(os.path.join(ref_dir, "aliases.json"), encoding="utf-8") as f:
        return KnowledgeBase(triples, json.load(f))


def dev_qids(ref_dir: str, seeds, n: int) -> set:
    """Questions the main runs used for their dev checks (prompt work): never used here either.
    Same rule as run_pilot.py: the first n candidates of each dev seed's shuffle."""
    by_q = {}
    for r in read_jsonl(os.path.join(ref_dir, "instances.jsonl")):
        by_q.setdefault(r["qid"], set()).add((r["variant"], r["rmode"]))
    base = sorted(q for q, d in by_q.items() if {("A", "R+"), ("B", "R+"), ("C", "R+")} <= d)
    out = set()
    for sd in seeds:
        order = list(base)
        random.Random(sd).shuffle(order)
        out |= set(order[:n])
    return out


def select_one(ws, ref_kb, llm, side, qid, args):
    row = side[qid]
    inst = ws.instances[qid][(row["cat"], "R+")]
    rec = {"qid": qid, "cat": row["cat"], "question": inst.question, "answer": inst.answer}
    rec["closed_book"] = closed_book(llm, inst.question, meta={"inst": inst, "condition": "cb"})
    if correct(rec["closed_book"], inst.answer, ref_kb):
        rec["accepted"], rec["reason"] = False, "closed_book_correct"
        return rec
    # both chain facts must be WRITTEN in some passage (not just both names in one passage), so that
    # every question can be answered from the passages alone, whatever the KB has
    if qid in args.pool:
        rec["stated_pids"] = args.pool[qid]
    else:
        stated = {}
        for tag, fact, cands in (("hop1", inst.t1, row["src1"]), ("hop2", inst.t2, row["src2"])):
            stated[tag] = [pid for pid in list(cands)[:args.judge_candidates]
                           if entails(llm, doc_string(ws.search.docs[pid])[:4000], *fact, meta={"inst": inst})]
        rec["stated_pids"] = stated
        if not all(stated.values()):
            rec["accepted"], rec["reason"] = False, "source_not_stated"
            rec["not_stated"] = [t for t, ok in stated.items() if not ok]
            return rec
    ep = Episode(llm, ref_kb, ws.search, inst, "0", args.max_tool_calls,
                 meta={"inst": inst, "condition": "0"}, topk=args.topk).run()
    rec["full_kb"], rec["full_kb_calls"] = ep["prediction"], ep["n_tool_calls"]
    if not correct(ep["prediction"], inst.answer, ref_kb):
        rec["accepted"], rec["reason"] = False, "full_kb_wrong"
        return rec
    rec["accepted"], rec["reason"] = True, "ok"
    return rec


def unfiltered(ws, side, args):
    """--unfiltered: the first n candidates of each category, no filter (no model call)."""
    path = os.path.join(args.out, "selection.jsonl")
    done = {r["qid"]: r for r in read_jsonl(path)}
    excluded = dev_qids(args.ref_data_dir, args.exclude_seeds, args.exclude_n) if args.exclude_seeds else set()
    selected, new = [], []
    for cat in args.cats:
        cands = sorted(q for q, s in side.items() if s["cat"] == cat and (cat, "R+") in ws.instances.get(q, {}))
        random.Random(args.seed).shuffle(cands)
        rest = [q for q in cands if q not in excluded][args.offset:]
        n_after = len(rest)
        if args.used:                       # questions some earlier run touched (scripts/heldout_tools.py used)
            rest = [q for q in rest if q not in args.used]
        cands = rest[:args.n]
        for q in cands:
            if q not in done:
                inst, row = ws.instances[q][(cat, "R+")], side[q]
                done[q] = {"qid": q, "cat": cat, "question": inst.question, "answer": inst.answer,
                           "stated_pids": {"hop1": list(row["src1"])[:args.judge_candidates],
                                           "hop2": list(row["src2"])[:args.judge_candidates]},
                           "accepted": True, "reason": "unfiltered"}
                new.append(done[q])
            selected.append(done[q])
        print(f"[select] {cat}: {len(cands)} unfiltered questions (seed {args.seed}"
              + (f"; {n_after} candidates after position {args.offset} of its order" if args.offset else "")
              + (f"; {n_after - len(rest)} of them touched by an earlier run, {len(rest)} left" if args.used else "")
              + ")", flush=True)
    if new:
        write_jsonl(path, new, mode="a")
    return selected


def stage1(ws, ref_kb, llm, side, args):
    if args.unfiltered:
        return unfiltered(ws, side, args)
    path = os.path.join(args.out, "selection.jsonl")
    done = {r["qid"]: r for r in read_jsonl(path)}
    excluded = dev_qids(args.ref_data_dir, args.exclude_seeds, args.exclude_n) if args.exclude_seeds else set()
    selected = []
    for cat in args.cats:
        cands = sorted(q for q, s in side.items() if s["cat"] == cat and (cat, "R+") in ws.instances.get(q, {}))
        random.Random(args.seed).shuffle(cands)
        cands = [q for q in cands if q not in excluded]
        if args.pool:
            cands = [q for q in cands if q in args.pool]
        accepted = [done[q] for q in cands if q in done and done[q]["accepted"]]
        todo = [q for q in cands if q not in done]
        print(f"[select] {cat}: {len(cands)} candidates" + (" (pool of the reference run)" if args.pool else "")
              + f", {len(accepted)} already accepted", flush=True)
        t0, i = time.time(), 0
        if args.existing_only:
            todo = []                         # held-out runs: only questions that were selected before
        with ThreadPoolExecutor(args.workers) as pool:
            while len(accepted) < args.n and i < len(todo):
                batch = todo[i:i + args.batch]
                i += len(batch)
                futs = [pool.submit(safe, select_one, ws, ref_kb, llm, side, q, args) for q in batch]
                rows = [r for r in (f.result() for f in as_completed(futs)) if r is not None]
                if not rows:
                    raise SystemExit("[select] every call in a batch failed - is the model server up? "
                                     "(see the [error] lines above and the server log)")
                write_jsonl(path, rows, mode="a")
                for r in rows:
                    done[r["qid"]] = r
                accepted += [r for r in rows if r["accepted"]]
                print(f"[select] {cat}: tried={len(cands) - len(todo) + i} accepted={len(accepted)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        order = {q: k for k, q in enumerate(cands)}
        accepted.sort(key=lambda r: order[r["qid"]])
        selected += accepted[:args.n]
        print(f"[select] {cat}: using {len(accepted[:args.n])} questions", flush=True)
    return selected


def heldout(args, selected):
    """--exclude-qids / --require-cond: the questions of `selected` that are run; written to --heldout-out."""
    if not (args.exclude_qids or args.require_cond or args.heldout_out):
        return selected
    excl = set()
    if args.exclude_qids:
        with open(args.exclude_qids, encoding="utf-8") as f:
            obj = json.load(f)
        excl = set(obj["qids"] if isinstance(obj, dict) else obj)
    have = None
    if args.require_cond:
        have = {e["qid"] for e in read_jsonl(os.path.join(args.out, "episodes.jsonl"))
                if e.get("condition") == args.require_cond}
    out, by_cat = [], {}
    for cat in args.cats:
        xs = [s for s in selected if s["cat"] == cat]
        a = [s for s in xs if s["qid"] not in excl]
        b = [s for s in a if have is None or s["qid"] in have]
        by_cat[cat] = len(b)
        print(f"[heldout] {cat}: {len(xs)} selected, {len(xs) - len(a)} left out (pilot questions)"
              + (f", {len(a) - len(b)} without a {args.require_cond} episode" if have is not None else "")
              + f" -> {len(b)} questions", flush=True)
        out += b
    if args.heldout_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.heldout_out)), exist_ok=True)
        with open(args.heldout_out, "w", encoding="utf-8") as f:
            json.dump({"qids": [s["qid"] for s in out], "by_cat": by_cat, "n": args.n, "seed": args.seed,
                       "exclude_qids": args.exclude_qids, "require_cond": args.require_cond}, f, indent=1)
        print(f"[heldout] wrote {args.heldout_out} ({len(out)} questions)", flush=True)
    return out


SKIP = object()          # an episode not started because the time budget ran out


def stage2(ws, ref_kb, llm, side, args, selected):
    path = os.path.join(args.out, "episodes.jsonl")
    done = {(r["key"], r["condition"]) for r in read_jsonl(path)}
    jobs = []
    for sel in selected:
        inst = ws.instances[sel["qid"]][(sel["cat"], "R+")]
        for c in args.conds.get(sel["cat"], []):
            if (inst.key, c) not in done:
                jobs.append((inst, c, sel))
    print(f"[episodes] {len(jobs)} to run ({len(done)} already done)", flush=True)

    def run(job):
        if args.deadline and time.time() > args.deadline:
            return SKIP
        inst, c, sel = job
        row, st = side[inst.qid], sel["stated_pids"]
        gap, other = ("hop2", "hop1") if inst.fact_hop == 2 else ("hop1", "hop2")
        # "saw the source" counts only passages judged to state the fact
        inst = dataclasses.replace(inst, source_docs=list(st[gap]))
        # the bridge counts as shown under its page title too (trainkb_report.py matches it the same way)
        ep = Episode(llm, ws.kb, ws.search, inst, c, args.max_tool_calls, meta={"inst": inst, "condition": c},
                     topk=args.topk, free_writes=args.free_writes, aux_source=tuple(st[other]),
                     bridge_names=(inst.title1,) if inst.fact_hop == 1 else ())
        r = ep.run(save_messages=args.save_messages)
        # the lenient score accepts the answer under its other name; the train-only KB knows fewer names
        # than the reference KB, so the reference KB is asked too (scoring only)
        pred = r["prediction"]
        r["alias"] = max(r["alias"], float(bool(pred) and inst.answer in ref_kb.resolve(pred)))
        r.update(k_known=None, k_votes=None, model=args.model, topk=args.topk,
                 retriever=type(ws.search).__name__, kb="train-only", cat=row["cat"],
                 x_status=row["x_status"], d_status=row["d_status"], title0=inst.title0, title1=inst.title1,
                 t1=list(inst.t1), t2=list(inst.t2))
        if args.think:
            r["thinking"] = dict(args.think)
        return r

    t0, n, failed, skipped = time.time(), 0, 0, 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(safe, run, j) for j in jobs]
        buf = []
        for f in as_completed(futs):
            r = f.result()
            n += 1
            if r is SKIP:
                skipped += 1
            elif r is not None:
                buf.append(r)
            else:
                failed += 1
            if buf and (len(buf) >= 50 or n == len(jobs)):
                write_jsonl(path, buf, mode="a")
                buf = []
                print(f"[episodes] {n}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    if buf:
        write_jsonl(path, buf, mode="a")
        print(f"[episodes] {n}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    if skipped:
        print(f"[episodes] {skipped} of {len(jobs)} not started: the time budget ran out "
              "(the same command runs them later)", flush=True)
    if failed:
        print(f"[episodes] {failed} of {len(jobs)} failed and were NOT recorded - rerun to retry them", flush=True)
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data_wiki18_trainkb")
    ap.add_argument("--ref-data-dir", default="data_wiki18",
                    help="data dir of the main runs: its KB has every chain fact (selection check, name matching)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--thinking", action="store_true",
                    help="thinking mode on for the agent's model calls (scripts/think.sh, DESIGN 13.23): the settings "
                         "below, the thoughts cut off every output; one line per call in <out>/think_calls.jsonl")
    ap.add_argument("--think-temperature", type=float, default=float(os.environ.get("THINK_TEMPERATURE", 0.6)))
    ap.add_argument("--think-top-p", type=float, default=float(os.environ.get("THINK_TOP_P", 0.95)))
    ap.add_argument("--think-top-k", type=int, default=int(os.environ.get("THINK_TOP_K", 20)))
    ap.add_argument("--think-max-tokens", type=int, default=int(os.environ.get("THINK_MAX_TOKENS", 4096)),
                    help="thoughts and reply of one model call")
    ap.add_argument("--think-seed", type=int, default=int(os.environ.get("THINK_SEED", 0)))
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--n", type=int, default=300, help="questions per category")
    ap.add_argument("--cats", default="NP,NA,NN")
    ap.add_argument("--conds", default=DEFAULT_CONDS, help="conditions per category, e.g. " + DEFAULT_CONDS)
    ap.add_argument("--max-tool-calls", type=int, default=15)
    ap.add_argument("--topk", type=int, default=5, help="passages per search (Search-R1 uses 3)")
    ap.add_argument("--free-writes", action="store_true")
    ap.add_argument("--judge-candidates", type=int, default=4,
                    help="candidate source passages judged per fact at selection")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-messages", action="store_true")
    ap.add_argument("--exclude-seeds", default="999", help="dev-check seeds of the main runs (their questions are not used)")
    ap.add_argument("--exclude-n", type=int, default=64)
    ap.add_argument("--pool-from", default=None,
                    help="selection.jsonl of the reference model's train-only-KB run: use only its "
                         "source-stated questions and reuse its verdicts")
    ap.add_argument("--oracle", action="store_true", help="scripted gold policy (smoke test)")
    ap.add_argument("--existing-only", action="store_true", help="select no new question (held-out runs)")
    ap.add_argument("--exclude-qids", default=None, help="JSON file with the qids that are left out")
    ap.add_argument("--require-cond", default=None, help="keep the questions that have an episode under this condition")
    ap.add_argument("--heldout-out", default=None, help="write the questions that are run to this JSON file")
    ap.add_argument("--plan-only", action="store_true", help="stop after writing --heldout-out (no model call)")
    ap.add_argument("--min-heldout", type=int, default=0,
                    help="with --plan-only: exit code 3 if a category has fewer questions than this")
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time after which no episode is started")
    ap.add_argument("--limit-per-cat", type=int, default=0, help="run the first N questions of each category only")
    ap.add_argument("--only-qids", default=None,
                    help="JSON file with a qid list (e.g. heldout_verify.json): run these, in its order")
    ap.add_argument("--unfiltered", action="store_true", help="select without the filters of stage 1 (design check)")
    ap.add_argument("--offset", type=int, default=0,
                    help="with --unfiltered: skip the first OFFSET candidates of each category's seeded order and take "
                         "the next --n (questions no earlier unfiltered run used; DESIGN 13.13)")
    ap.add_argument("--exclude-used", default=None,
                    help="with --unfiltered: JSON file {'qids': [...]} of questions earlier runs used; after --offset, "
                         "these are skipped too (scripts/heldout_tools.py used)")
    args = ap.parse_args()
    if args.thinking and args.no_thinking:
        raise SystemExit("--thinking and --no-thinking exclude each other")
    args.think = None
    if args.thinking:
        args.think = dict(temperature=args.think_temperature, top_p=args.think_top_p, top_k=args.think_top_k,
                          max_tokens=args.think_max_tokens, seed=args.think_seed)
    if (args.offset or args.exclude_used) and not args.unfiltered:
        raise SystemExit("--offset and --exclude-used need --unfiltered")
    args.used = set()
    if args.exclude_used:
        with open(args.exclude_used, encoding="utf-8") as f:
            args.used = set(json.load(f)["qids"])
    args.cats = [c.strip() for c in args.cats.split(",") if c.strip()]
    args.conds = parse_conds(args.conds)
    bad = [c for cs in args.conds.values() for c in cs if c not in CONDITIONS]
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
    side = {r["qid"]: r for r in read_jsonl(os.path.join(args.data_dir, "trainkb.jsonl"))}
    if not side:
        raise SystemExit(f"no trainkb.jsonl in {args.data_dir}: run scripts/prepare_trainkb.py first")
    ref_kb = load_ref_kb(args.ref_data_dir)
    from kbgap import prompts
    prompts.configure(topk=args.topk, dense=type(ws.search).__name__.endswith("DenseSearch"))
    if args.oracle:
        from kbgap.oracle import OracleLLM
        llm, args.model = OracleLLM(), "oracle"
    else:
        from kbgap.llm import ChatLLM
        if args.think:
            # a call may write thousands of tokens of thoughts: a longer time limit per call than the other runs
            llm = ChatLLM(args.model, args.base_url, args.api_key, max_tokens=args.max_tokens, timeout=900.0,
                          thinking=dict(args.think, log=os.path.join(args.out, "think_calls.jsonl")))
            print(f"[select] thinking mode ON for the agent's calls: {args.think}", flush=True)
        else:
            llm = ChatLLM(args.model, args.base_url, args.api_key, max_tokens=args.max_tokens,
                          no_thinking=args.no_thinking)
    print(f"[select] train-only KB: {len(ws.kb.triples):,} triples; reference KB (selection check only): "
          f"{len(ref_kb.triples):,} triples", flush=True)
    selected = stage1(ws, ref_kb, llm, side, args)
    print(f"[select] using {len(selected)} questions", flush=True)
    selected = heldout(args, selected)
    if args.only_qids:
        with open(args.only_qids, encoding="utf-8") as f:
            obj = json.load(f)
        order = {q: i for i, q in enumerate(obj["qids"] if isinstance(obj, dict) else obj)}
        selected = sorted((s_ for s_ in selected if s_["qid"] in order), key=lambda s_: order[s_["qid"]])
        print(f"[heldout] --only-qids {args.only_qids}: {len(selected)} questions", flush=True)
    if args.limit_per_cat:
        kept, count = [], {}
        for sel in selected:
            if count.get(sel["cat"], 0) < args.limit_per_cat:
                kept.append(sel)
                count[sel["cat"]] = count.get(sel["cat"], 0) + 1
        print(f"[heldout] --limit-per-cat {args.limit_per_cat}: {count}", flush=True)
        selected = kept
    if args.plan_only:
        low = [c for c in args.cats if sum(s["cat"] == c for s in selected) < args.min_heldout]
        if low:
            print(f"[heldout] fewer than {args.min_heldout} questions in {', '.join(low)}", flush=True)
            raise SystemExit(3)
        return
    stage2(ws, ref_kb, llm, side, args, selected)


if __name__ == "__main__":
    main()
