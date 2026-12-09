"""Inside the model at the moment it chooses its next move (scripts/inside.sh runs this once per model).

python scripts/inside.py runs/qwen3-14b-w18 --model Qwen/Qwen3-14B --data-dir data_wiki18

Reads the finished episodes of runs/<tag>/pilot (R+, gap A; gap C of condition 2 only to find the direction),
rebuilds the prompt at three kinds of moments, and writes everything to runs/<tag>/inside/.
  moment "bridge"  own moves (2, 2k, 2r, 2xt, 2kt, 2rt): a search or read result has just shown the bridge
                   for the first time
  moment "first"   prefilled states (0p, 0e, 0h, 0o, 0f, 2f, 2o): the model's first own move
  moment "miss"    condition 2: the KB lookup of the first-hop subject has just shown the gap
Questions are split in two halves by a hash of the question id: S (find the direction, choose layer and
strength) and T (every number that is reported).

Stages (a stage whose file is there is skipped, so an interrupted run continues with the same command):
  1 states     the state at the last prompt token of every moment, about 20 layers   -> points.jsonl, states.npy
  2 direction  per layer: mean state when the next move is the KB lookup of the bridge, minus the mean
               state when the agent never looks the bridge up (condition 2, gaps A and C, half S; moments
               where the lookup comes later are left out). Two ways to take the state:
               "last" at the last prompt token (before the model writes anything), "turn" averaged over
               the tokens of its saved reply up to the tool name                      -> directions.npz, proj.npz
  3 sweep      add the direction while the model writes its move: 2 ways x (4 layers one at a time, and
               all 4 at once) x up to 5 sizes (0.05 to 0.8 of the state's own size) on 60 moments of S;
               choose the gentlest push within 3 points of the best                   -> gen.jsonl, selected.json
  4 test       the chosen push on half T: against no push, the opposite push, random directions of the
               same size and the direction from shuffled labels; at the wrong moment (after the KB miss)
               and in two prefilled states (0e, 2f)                                   -> gen.jsonl
  5 rollout    whole conversations of condition 2 on half T, run here instead of through vLLM:
               2h no push, 2vt push on the turn after the first result that shows the bridge,
               2va push on the turn after every search or read result. Only if the sweep moved the
               next move by 20 points or more.                                        -> episodes.jsonl
  6 whole KB   the same push on the KB whose gaps nobody made (the train-only KB of scripts/run_trainkb.py,
               --trainkb-data-dir): the questions of half T that the saved run answered under condition 2,
               in each category (NP nothing missing, NA first-hop fact missing, NB second-hop fact missing,
               NN both missing). 2h no push, 2va push on the turn after every search or read result
               (nothing about the question is used). Same gate as stage 5.
                                                             -> ../inside_tk/episodes.jsonl
scripts/inside_report.py turns these files into tables.
"""
import argparse
import dataclasses
import hashlib
import itertools
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import behavior as B  # noqa: E402
from cause_report import bridge_at, classify, detour_state, entity_of, is_subject_lookup, kb_subjects  # noqa: E402
from kbgap.agent import Episode, parse_action, parse_turn  # noqa: E402
from kbgap.pipeline import read_jsonl, write_jsonl  # noqa: E402
from kbgap.text import norm  # noqa: E402

OWN = ("2", "2k", "2r", "2xt", "2kt", "2rt")                 # own moves: moment "bridge"
FIRST = ("0p", "0e", "0h", "0o", "0f", "2f", "2o")           # prefilled states: moment "first"
VALID = ("kb_bridge", "search_bridge", "search", "kb_other", "read", "answer")
SWEEP_FRACTIONS = (0.30, 0.45, 0.60, 0.75)
STRENGTHS = (0.05, 0.1, 0.2, 0.4, 0.8)      # size of the push as a share of the state's own size at that layer
FAMILIES = ("last", "turn")
N_SWEEP = 60
GATE = 0.20          # the sweep must move "next move: KB lookup of the bridge" by this much to go on to stage 5
MIN_VALID = 0.90     # share of replies that are still a well-formed move
ROLLOUT = (("2h", None), ("2vt", "moment"), ("2va", "always"))
ROLLOUT_TK = (("2h", None), ("2va", "always"))      # train-only KB: nobody knows the moment there
TK_DIR = "inside_tk"                                 # runs/<tag>/inside_tk: the conversations of stage 6
ALL = "all"          # a push on every layer of the sweep at once
CONT_RE = re.compile(r'<action>\s*\{\s*"(?:tool|name)"\s*:\s*"')
COND_RE = re.compile(r'"condition": "([^"]+)"')


def log(msg):
    print(msg, flush=True)


def tidy_jsonl(path):
    """A job that was killed while it wrote can leave half a line at the end of a file that is appended to;
    the next rows would be glued to it and the file could not be read. The half line is cut off (its
    conversation or reply is simply done again)."""
    try:
        with open(path, "rb+") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return
            back = min(size, 1 << 26)
            f.seek(size - back)
            tail = f.read(back)
            cut = tail.rfind(b"\n") + 1                # 0 if there is no newline in the tail
            if cut == len(tail) or (cut == 0 and back < size):
                return                                  # ends with a full line (or one line longer than the tail read)
            f.truncate(size - back + cut)
        log(f"[inside] {path}: {len(tail) - cut} bytes of an unfinished last line were cut off")
    except FileNotFoundError:
        pass
    except Exception as ex:  # noqa: BLE001
        log(f"[inside] could not check the end of {path} ({type(ex).__name__}: {ex})")


def save_npz(path, **arrays):
    """np.savez through a temporary file: a job killed while it writes leaves no half file under the name."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def save_json(path, obj, **kw):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def first_difference(saved: str, here: str, width: int = 70) -> str:
    """Where two texts part, for the log (the system prompt of a saved run against the one built now)."""
    n = min(len(saved), len(here))
    i = next((k for k in range(n) if saved[k] != here[k]), n)
    return (f"first difference at character {i} (lengths {len(saved)} / {len(here)}): saved "
            f"{saved[max(0, i - 25):i + width]!r} | built here {here[max(0, i - 25):i + width]!r}")


def split_of(qid: str) -> str:
    return "S" if int(hashlib.md5(qid.encode()).hexdigest(), 16) % 2 == 0 else "T"


def fold_of(qid: str) -> int:
    return int(hashlib.md5(("fold|" + qid).encode()).hexdigest(), 16) % 2


def kind_of(text, e) -> str:
    """What a reply does: one of VALID, "other" (a tool that does not exist) or "none" (no move in it)."""
    kind, payload, _, _ = parse_turn(text or "")
    if kind == "answer":
        return "answer"
    if kind != "action":
        return "none"
    name, args = parse_action(payload)
    name, args = (name or "").strip(), args or {}
    if name == "kb_lookup":
        return "kb_bridge" if B.same(entity_of(args), e["gold_fill"]) else "kb_other"
    if name == "search":
        query = args.get("query") or args.get("q") or args.get("_") or ""
        return "search_bridge" if B.key(e["gold_fill"]) in B.key(query) else "search"
    if name == "read":
        return "read"
    return "other" if name else "none"


def acts_ix(e):
    """behavior.actions(e), each with the index of its message."""
    out, msgs = [], e.get("messages") or []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        kind, payload, _, _ = parse_turn(m["content"])
        if kind != "action":
            continue
        name, args = parse_action(payload)
        obs = msgs[i + 1]["content"] if i + 1 < len(msgs) and msgs[i + 1]["role"] == "user" else ""
        out.append((i, name or "", args or {}, obs))
    return out


READ_PREFILL = 'I will read this passage in full.\n<action>{"tool": "read"'


def n_prefilled(e) -> int:
    """Tool calls written into the transcript before the model's first own move. Episodes of the first
    cause job do not record the number: there it is the condition's steps, plus the read that was added
    after the prefilled search when its results did not show the bridge."""
    if e.get("prefill_calls") is not None:
        return int(e["prefill_calls"])
    steps = list(B.CONDITIONS[e["condition"]].get("prefill") or ())
    msgs, n = e["messages"], len(steps)
    if "search" in steps:
        j = 2 + 2 * steps.index("search")                 # the prefilled search; its observation follows
        obs = msgs[j + 1]["content"] if j + 1 < len(msgs) else ""
        nxt = msgs[j + 2]["content"] if j + 2 < len(msgs) and msgs[j + 2]["role"] == "assistant" else ""
        if nxt.startswith(READ_PREFILL) and B.key(e["gold_fill"]) not in B.key(obs):
            n += 1
    return n


def cont_of(text):
    """The saved reply up to the point where it names the tool (or opens its answer); None if it does neither."""
    m = CONT_RE.search(text or "")
    if m:
        return text[:m.end()]
    i = (text or "").find("<answer>")
    return text[:i + len("<answer>")] if i >= 0 else None


def load_episodes(run_dir):
    want_a = set(OWN) | set(FIRST)
    eps, seen = [], set()
    with open(os.path.join(run_dir, "pilot", "episodes.jsonl"), encoding="utf-8") as f:
        for line in f:
            m = COND_RE.search(line[:4000])            # the files are large: skip other conditions unparsed
            if m and m.group(1) not in want_a:
                continue
            e = json.loads(line)
            if e.get("rmode") != "R+" or e.get("two_phase") or not e.get("messages"):
                continue
            c, v = e["condition"], e["variant"]
            if not ((c in want_a and v == "A") or (c == "2" and v == "C")):
                continue
            if e.get("fact_hop") != 1 or (e["key"], c) in seen:
                continue
            seen.add((e["key"], c))
            e.pop("judge_trace", None)
            eps.append(e)
    return eps


def build_points(eps):
    """One dict per moment: the messages before it, what the saved run did next, and labels."""
    points = []

    def add(e, kind, j_obs, **extra):
        msgs = e["messages"]
        if j_obs >= len(msgs) or msgs[j_obs]["role"] != "user":
            return
        nxt = msgs[j_obs + 1]["content"] if j_obs + 1 < len(msgs) and msgs[j_obs + 1]["role"] == "assistant" else None
        points.append(dict(pid=f"{kind}|{e['condition']}|{e['key']}", kind=kind, cond=e["condition"],
                           variant=e["variant"], qid=e["qid"], key=e["key"],
                           split=split_of(e["qid"]), n_msgs=j_obs + 1,
                           next=kind_of(nxt, e) if nxt is not None else "end", next_text=nxt,
                           gold_fill=e["gold_fill"], gap=e["gap"], _e=e, **extra))

    for e in eps:
        ix = acts_ix(e)
        acts = [(n, a, o) for _, n, a, o in ix]
        c = e["condition"]
        if c in OWN:
            at = bridge_at(e, acts)
            if at is not None:
                add(e, "bridge", ix[at][0] + 1, later_kb=classify(e, acts)[0] == "kb",
                    state=detour_state(e, acts, at), via=acts[at][0])
            if c == "2" and e["variant"] == "A":
                for k, (n, a, o) in enumerate(acts):
                    if n in ("search", "read"):
                        break
                    if n == "kb_lookup" and is_subject_lookup(e, a, o):
                        if e["gap"][0] in kb_subjects(o):        # the KB knows the entity and shows no such fact
                            add(e, "miss", ix[k][0] + 1)
                        break
        elif c in FIRST:
            n_pre = n_prefilled(e)
            if n_pre >= 1 and e["messages"][min(1 + 2 * n_pre, len(e["messages"]) - 1)]["content"].startswith("Observation:"):        # later_kb here: looked the bridge up in the KB at any point (as the reports count it)
                add(e, "first", 1 + 2 * n_pre,
                    later_kb=any(n == "kb_lookup" and B.same(entity_of(a), e["gold_fill"]) for n, a, _ in acts))
    return points


def usable(p) -> bool:
    """A moment with a saved next move; at "bridge" moments, the bridge was not yet looked up in the KB."""
    return p["next"] != "end" and not (p["kind"] == "bridge" and p.get("state") == "bridge")


def auc(scores, labels):
    """Area under the ROC curve (ties get the average rank); None if one class is empty."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class PushEpisode(Episode):
    """Condition 2 with a push on the hidden state where 2rt / 2ra put a sentence. push "moment": the turn
    after the first search or read result that shows the bridge; "always": the turn after every search or
    read result. The flag travels to the model wrapper in meta (kbgap/inside.py: HFChat)."""

    def __init__(self, *a, push=None, **k):
        super().__init__(*a, **k)
        self.push, self.push_at, self.push_n = push, None, 0
        self.meta = dict(self.meta or {}, push=False)

    def _with_note(self, name, obs, index):
        obs = super()._with_note(name, obs, index)
        on = False
        if self.push and name in ("search", "read"):
            first = self.push_at is None and any(k in norm(obs) for k in self.bridge_keys)
            if first:
                self.push_at = index
            on = self.push == "always" or first
        self.push_n += int(on)
        self.meta["push"] = on
        return obs


class Run:
    def __init__(self, args):
        self.a = args
        self.run_dir = args.run_dir.rstrip("/")
        self.out = os.path.join(self.run_dir, "inside")
        os.makedirs(self.out, exist_ok=True)
        self.t0 = time.time()
        self.spg = None            # seconds per generated reply, measured while generating (kept in timing.json)
        self.D = self.selected = None
        self.tidied = False
        self.skipped = None        # why whole conversations could not be run at all (a rerun would not change it)
        try:
            with open(self.path("timing.json")) as f:
                self.spg = float(json.load(f)["spg"])
        except Exception:  # noqa: BLE001
            pass

    def path(self, name):
        return os.path.join(self.out, name)

    def left(self):
        return (self.a.deadline - time.time()) if self.a.deadline else float("inf")

    def enough(self, stage, need):
        if self.left() >= need:
            return True
        log(f"[inside] not enough time left for {stage} (needs about {need / 60:.0f} min, {self.left() / 60:.0f} left): "
            "run the same command again to continue")
        return False

    # ------------------------------------------------------------------ setup
    def load(self):
        a = self.a
        if os.environ.get("MOCK_LLM"):          # CPU check of the whole flow: a scripted stand-in for the model
            from inside_fake import FakeEngine as Engine
        else:
            from kbgap.inside import Engine
        t0 = time.time()
        eps = load_episodes(self.run_dir)
        self.eps2 = {e["qid"]: e for e in eps if e["condition"] == "2" and e["variant"] == "A"}
        self.points = build_points(eps)
        if a.limit:                # tests: keep a few questions
            keep = set(sorted({p["qid"] for p in self.points})[:a.limit])
            self.points = [p for p in self.points if p["qid"] in keep]
            self.eps2 = {q: e for q, e in self.eps2.items() if q in keep}
        log(f"[inside] {len(eps)} episodes -> {len(self.points)} moments ({time.time() - t0:.0f}s)")
        if not self.points:
            raise SystemExit("[inside] no moments: are the conditions of scripts/cause.sh and detour.sh there?")
        self.eng = Engine(a.model, max_len=a.max_len, no_thinking=not a.thinking, max_batch=a.max_batch, log=log)
        eng = self.eng
        if hasattr(eng, "attach"):
            eng.attach(a.data_dir)
        for p in self.points:
            p["ids"] = eng.encode(eng.render(p["_e"]["messages"][:p["n_msgs"]]))
            p["n_tok"] = len(p["ids"])
        self.points = [p for p in self.points if p["n_tok"] + 800 <= a.max_len]
        self.row = {p["pid"]: i for i, p in enumerate(self.points)}
        n = eng.n_layers
        self.sweep_layers = sorted({min(n - 2, max(1, int(round(f * n)))) for f in a.fractions})
        step = max(1, int(round(n / 20)))
        self.layers = sorted(set(range(step - 1, n, step)) | set(self.sweep_layers))
        self.li = {l: i for i, l in enumerate(self.layers)}
        by = {}
        for p in self.points:
            k = (p["kind"], p["cond"] + ("" if p["variant"] == "A" else "/" + p["variant"]), p["split"])
            by[k] = by.get(k, 0) + 1
        log("[inside] moments: " + ", ".join(f"{k[0]} {k[1]} {k[2]}={v}" for k, v in sorted(by.items())))
        log(f"[inside] layers read: {self.layers}; layers for the push: {self.sweep_layers}")
        keep = ("pid", "kind", "cond", "variant", "qid", "key", "split", "n_tok", "next", "later_kb", "state", "via")
        write_jsonl(self.path("points.jsonl"), [{k: p.get(k) for k in keep} for p in self.points])
        with open(self.path("layers.json"), "w") as f:
            json.dump({"layers": self.layers, "sweep_layers": self.sweep_layers, "n_layers": eng.n_layers,
                       "width": eng.d, "model": a.model, "repetition_penalty": eng.rep_pen}, f)

    def sel(self, kind, cond, split, variant="A"):
        return [p for p in self.points if p["kind"] == kind and p["cond"] == cond and p["split"] == split
                and p["variant"] == variant and usable(p)]

    def set_aside(self):
        """The moments are not the ones the saved direction was made from: what was built on it is put aside."""
        tag = time.strftime("%m%d_%H%M%S")
        for name in ("directions.npz", "proj.npz", "states.npy", "states_layers.json", "gen.jsonl", "selected.json",
                     "episodes.jsonl", "semantic.jsonl"):
            if os.path.exists(self.path(name)):
                os.replace(self.path(name), self.path(f"{name}.old-{tag}"))
        for name in ("episodes.jsonl", "semantic.jsonl"):          # stage 6: made with the push that is put aside
            old = os.path.join(self.run_dir, TK_DIR, name)
            if os.path.exists(old):
                os.replace(old, old + f".old-{tag}")
        log(f"[inside] the moments have changed since the last run: earlier files were renamed (*.old-{tag})")

    # ------------------------------------------------------------------ 1 states
    def states(self):
        """The states stay in memory for stage 2 (they are large); save_states keeps a few layers on disk."""
        t0 = time.time()
        self.X = self.eng.states_last([p["ids"] for p in self.points], self.layers, what="1 states")
        log(f"[inside] 1 states: {self.X.shape} in {time.time() - t0:.0f}s")

    def save_states(self, layers):
        if self.a.no_save_states:
            return
        try:
            sub = np.clip(self.X[:, [self.li[l] for l in layers]], -65000, 65000).astype(np.float16)
            np.save(self.path("states.npy"), sub)
            with open(self.path("states_layers.json"), "w") as f:
                json.dump({"layers": layers, "rows": "as in points.jsonl"}, f)
            log(f"[inside] 1 states: layers {layers} saved to {self.path('states.npy')} "
                f"({os.path.getsize(self.path('states.npy')) / 2 ** 20:.0f} MB; rows as in points.jsonl)")
        except Exception as ex:  # noqa: BLE001      (a full disk must not stop the analysis)
            log(f"[inside] 1 states: could not save the states ({type(ex).__name__}: {ex}); going on without the file")

    # ------------------------------------------------------------------ 2 direction
    def directions(self):
        d_path, p_path = self.path("directions.npz"), self.path("proj.npz")
        pids = [p["pid"] for p in self.points]
        if os.path.exists(d_path) and os.path.exists(p_path):
            try:
                D, P = dict(np.load(d_path)), np.load(p_path)
                same = (list(D["layers"]) == self.layers and D["v_last"].shape[1] == self.eng.d
                        and list(P["pids"]) == pids and P["proj"].shape[0] == len(pids))
            except Exception as ex:  # noqa: BLE001      (a file cut short by a killed job: made again)
                log(f"[inside] 2 direction: {d_path} or {p_path} could not be read ({type(ex).__name__}: {ex})")
                D, same = None, False
            if same:
                self.D = D
                log(f"[inside] 1 states, 2 direction: found {d_path}")
                return True
            self.set_aside()
        self.states()
        cand = [p for p in self.points if p["kind"] == "bridge" and p["cond"] == "2" and p["split"] == "S"
                and p["next"] in VALID and usable(p)]
        # the two ends only: the KB lookup of the bridge comes next / it never comes. Moments where another move
        # comes first and the lookup later are left out of the direction (they are in every table)
        fit = [p for p in cand if p["next"] == "kb_bridge" or not p.get("later_kb")]
        y = np.array([p["next"] == "kb_bridge" for p in fit], dtype=bool)
        n_pos, n_neg, n_later = int(y.sum()), int((~y).sum()), len(cand) - len(fit)
        log(f"[inside] 2 direction: {len(cand)} moments of half S (gaps A and C): next move is the KB lookup of the "
            f"bridge {n_pos}; never looks it up {n_neg}; another move first, the lookup later {n_later} (left out)")
        if min(n_pos, n_neg) < self.a.min_class:
            log(f"[inside] 2 direction: fewer than {self.a.min_class} moments in one class - no direction for this model "
                "(stages 3 to 5 have nothing to work with)")
            self.save_states(self.sweep_layers)
            return True
        idx = np.array([self.row[p["pid"]] for p in fit])
        Xf = np.asarray(self.X[idx], dtype=np.float32)                      # (fit, layers, width)
        ys = y[np.random.default_rng(0).permutation(len(fit))]              # labels shuffled: a direction of no meaning

        def diff(X, lab):
            return X[lab].mean(0) - X[~lab].mean(0)
        v_last, v_last_shuf = diff(Xf, y), diff(Xf, ys)
        # the same contrast on the state averaged over the saved reply, up to the tool name
        conts = [cont_of(p["next_text"]) for p in fit]
        ok = np.array([c is not None for c in conts], dtype=bool)
        v_turn, v_turn_shuf = np.zeros_like(v_last), np.zeros_like(v_last)
        n_turn = (int((ok & y).sum()), int((ok & ~y).sum()))
        if min(n_turn) >= self.a.min_class:
            rows = [p["ids"] for p, k in zip(fit, ok) if k]
            Xt = self.eng.states_span(rows, [self.eng.text_ids(c) for c in conts if c is not None], self.layers,
                                      what="2 direction (saved replies read back)")
            v_turn, v_turn_shuf = diff(Xt, y[ok]), diff(Xt, ys[ok])
        else:
            log("[inside] 2 direction: too few saved replies name a tool - the \"turn\" direction is left out")
        # how well the "last" direction reads the next move on questions it has not seen (two folds inside S)
        fold = np.array([fold_of(p["qid"]) for p in fit])
        cv = []
        for li in range(len(self.layers)):
            Xl, vals = Xf[:, li], []
            for k in (0, 1):
                tr, te = fold != k, fold == k
                if min(y[tr].sum(), (~y[tr]).sum(), y[te].sum(), (~y[te]).sum()) < 2:
                    continue
                vals.append(auc(Xl[te] @ diff(Xl[tr], y[tr]), y[te]))
            cv.append(float(np.mean(vals)) if vals else float("nan"))
        cv = np.array(cv)
        read_layer = int(self.layers[int(np.nanargmax(cv))]) if not np.all(np.isnan(cv)) else int(self.sweep_layers[1])
        unit = v_last / np.maximum(np.linalg.norm(v_last, axis=1, keepdims=True), 1e-9)
        proj = np.empty((len(self.points), len(self.layers)), dtype=np.float32)
        for st in range(0, len(self.points), 512):
            proj[st:st + 512] = np.einsum("nld,ld->nl", np.asarray(self.X[st:st + 512], dtype=np.float32), unit)
        pf = proj[idx]
        norm_h = np.linalg.norm(Xf, axis=2).mean(0)
        self.D = dict(layers=np.array(self.layers), v_last=v_last, v_turn=v_turn, v_last_shuf=v_last_shuf,
                      v_turn_shuf=v_turn_shuf, norm_h=norm_h)
        save_npz(d_path, **self.D)
        save_npz(p_path, pids=np.array(pids), layers=np.array(self.layers), proj=proj, mu_pos=pf[y].mean(0),
                 mu_neg=pf[~y].mean(0), cv_auc=cv, read_layer=read_layer, n_pos=n_pos, n_neg=n_neg, n_later=n_later,
                 n_turn=np.array(n_turn), norm_v_last=np.linalg.norm(v_last, axis=1),
                 norm_v_turn=np.linalg.norm(v_turn, axis=1), norm_h=norm_h)
        self.save_states(sorted(set(self.sweep_layers) | {read_layer}))
        self.X = None
        log("[inside] 2 direction: reading the next move inside S (AUC by layer): "
            + " ".join(f"L{l}={c:.2f}" for l, c in zip(self.layers, cv)) + f"  -> layer {read_layer}")
        log("[inside] 2 direction: size of the direction / size of the state (last, turn): "
            + " ".join(f"L{l}={np.linalg.norm(v_last[self.li[l]]) / norm_h[self.li[l]]:.3f}, "
                       f"{np.linalg.norm(v_turn[self.li[l]]) / norm_h[self.li[l]]:.3f};" for l in self.sweep_layers))
        return True

    def vec(self, family, layer, size, shuffled=False):
        """The direction of this layer, scaled so that its length is `size` x the usual length of the state there."""
        v = self.D[f"v_{family}" + ("_shuf" if shuffled else "")][self.li[layer]]
        return v / max(float(np.linalg.norm(v)), 1e-9) * size * float(self.D["norm_h"][self.li[layer]])

    def where(self, layer):
        """Layers of a setting: one layer, or "all" = every layer tried for the push at once."""
        return list(self.sweep_layers) if layer == ALL else [int(layer)]

    def steer(self, family, layer, size, sign=1.0, shuffled=False):
        return [(l, sign * self.vec(family, l, size, shuffled)) for l in self.where(layer)]

    def multiple(self, family, layer, size):
        """The same strength as a multiple of the raw difference between the two mean states (mean over layers)."""
        out = []
        for l in self.where(layer):
            v = self.D[f"v_{family}"][self.li[l]]
            out.append(float(size * self.D["norm_h"][self.li[l]] / max(float(np.linalg.norm(v)), 1e-9)))
        return float(np.mean(out))

    # ------------------------------------------------------------------ generation with a record
    def gen(self, stage, set_name, pts, settings, max_new):
        """settings: [(label, steer or None)]. Appends one row per (setting, moment) to gen.jsonl; rows that
        are there are not generated again. Returns {label: [kind per moment]}."""
        path = self.path("gen.jsonl")
        if not self.tidied:
            tidy_jsonl(path)
            self.tidied = True
        have = {}
        for r in read_jsonl(path):
            if r["stage"] == stage and r["set"] == set_name:
                have.setdefault(r["setting"], {})[r["pid"]] = r["kind"]
        out = {}
        for label, steer in settings:
            got = have.get(label, {})
            todo = [p for p in pts if p["pid"] not in got]
            if todo:
                t0 = time.time()
                texts = self.eng.generate([p["ids"] for p in todo], max_new, steer,
                                          what=f"{stage} {set_name} {label}" if len(todo) > 100 else "")
                rows = []
                for p, t in zip(todo, texts):
                    k = kind_of(t, p)
                    got[p["pid"]] = k
                    rows.append(dict(stage=stage, set=set_name, setting=label, pid=p["pid"], kind=k, text=t[:400]))
                write_jsonl(path, rows, mode="a")
                self.spg = (time.time() - t0) / len(todo)
                with open(self.path("timing.json"), "w") as f:
                    json.dump({"spg": self.spg}, f)
            out[label] = [got[p["pid"]] for p in pts]
        return out

    @staticmethod
    def share(kinds, what):
        return sum(k in what for k in kinds) / len(kinds) if kinds else 0.0

    # ------------------------------------------------------------------ 3 sweep
    def sweep(self):
        s_path = self.path("selected.json")
        if self.D is None:
            return True
        if os.path.exists(s_path):
            try:
                with open(s_path) as f:
                    self.selected = json.load(f)
                log(f"[inside] 3 sweep: found {s_path}")
                return True
            except Exception as ex:  # noqa: BLE001      (cut short by a killed job: chosen again; saved replies are reused)
                log(f"[inside] 3 sweep: {s_path} could not be read ({type(ex).__name__}: {ex}) - the push is chosen again")
                self.selected = None
        pts = self.sel("bridge", "2", "S")
        random.Random(0).shuffle(pts)
        pts = sorted(pts[:self.a.n_sweep], key=lambda p: self.row[p["pid"]])
        if len(pts) < self.a.min_sweep:
            log(f"[inside] 3 sweep: only {len(pts)} moments - no push is chosen (stages 4 and 5 have nothing to work with)")
            return True
        base = self.gen("sweep", "bridge", pts, [("none", None)], self.a.sweep_tokens)["none"]
        fams = [f for f in FAMILIES if float(np.abs(self.D[f"v_{f}"]).sum()) > 0]
        sizes = sorted(self.a.strengths)
        grid = [(f, l) for f in fams for l in list(self.sweep_layers) + [ALL]]
        need = len(grid) * len(sizes) * len(pts) * (self.spg or 1.0) * 1.3
        log(f"[inside] 3 sweep: up to {len(grid) * len(sizes)} settings x {len(pts)} moments, about {need / 60:.0f} min "
            f"at most ({self.spg or 0:.2f}s per reply)")
        if not self.enough("the sweep", need):
            return False
        table = []
        t0 = time.time()
        for n, (f, l) in enumerate(grid):
            if self.left() <= 0:             # what is done is on disk: the same command continues from here
                log("[inside] 3 sweep: out of time - run the same command again to continue")
                return False
            for size in sizes:               # weakest first; once the replies fall apart, stronger pushes are not tried
                label = f"{f}|{l}|{size}"
                kinds = self.gen("sweep", "bridge", pts, [(label, self.steer(f, l, size))], self.a.sweep_tokens)[label]
                table.append(dict(family=f, layer=l, size=size, multiple=self.multiple(f, l, size),
                                  kb=self.share(kinds, ("kb_bridge",)), valid=self.share(kinds, VALID)))
                if table[-1]["valid"] < 0.5:
                    break
            log(f"[inside] 3 sweep: {f} layer {l} ({n + 1}/{len(grid)}, {time.time() - t0:.0f}s): " + "  ".join(
                f"{r['size']}: {100 * r['kb']:.0f}%{'' if r['valid'] >= MIN_VALID else '*'}"
                for r in table if (r["family"], r["layer"]) == (f, l)))
        base_kb, base_valid = self.share(base, ("kb_bridge",)), self.share(base, VALID)

        def best(rows):
            rows = [r for r in rows if r["valid"] >= self.a.min_valid]
            if not rows:
                return None
            top_kb = max(r["kb"] for r in rows)                  # the gentlest push within 3 points of the best
            return min((r for r in rows if r["kb"] >= top_kb - 0.03),         # then: one layer before all layers
                       key=lambda r: (r["size"], r["layer"] == ALL, FAMILIES.index(r["family"]), str(r["layer"])))
        top = best(table)
        alt = best([r for r in table if top and r["family"] != top["family"]])
        self.selected = dict(n=len(pts), base_kb=base_kb, base_valid=base_valid, best=top, alt=alt,
                             gate=bool(top and top["kb"] - base_kb >= self.a.gate), spg=self.spg, table=table)
        save_json(s_path, self.selected, indent=1)
        log(f"[inside] 3 sweep: no push {100 * base_kb:.1f}% KB lookups of the bridge ({100 * base_valid:.1f}% well-formed)")
        if top:
            log(f"[inside] 3 sweep: chosen \"{top['family']}\", layer {top['layer']}, size {top['size']} of the state "
                f"(x{top['multiple']:.1f} the raw direction): {100 * top['kb']:.1f}% ({100 * top['valid']:.1f}% well-formed) -> "
                + ("whole conversations will be run" if self.selected["gate"] else
                   "below the +20 points needed for whole conversations"))
        else:
            log("[inside] 3 sweep: no setting kept the replies well-formed")
        return True

    # ------------------------------------------------------------------ 4 test
    def test(self):
        if not self.selected or not self.selected.get("best"):
            log("[inside] 4 test: no push was chosen in the sweep - nothing to test")
            return True
        top, alt = self.selected["best"], self.selected.get("alt")
        f, l, size = top["family"], top["layer"], top["size"]
        push = self.steer(f, l, size)
        rng = np.random.default_rng(1)

        def random_like():          # per layer: a random direction of the push's length
            out = []
            for layer, v in push:
                r = rng.standard_normal(v.shape).astype(np.float32)
                out.append((layer, r / np.linalg.norm(r) * float(np.linalg.norm(v))))
            return out
        settings = [("none", None), ("push", push), ("minus", self.steer(f, l, size, sign=-1.0)),
                    ("rand1", random_like()), ("rand2", random_like()), ("shuf", self.steer(f, l, size, shuffled=True))]
        if alt:
            settings.append(("alt", self.steer(alt["family"], alt["layer"], alt["size"])))
        sets = [("bridge", self.sel("bridge", "2", "T"), settings), ("miss", self.sel("miss", "2", "T"), settings[:2]),
                ("first:0e", self.sel("first", "0e", "T"), settings[:2]),
                ("first:2f", self.sel("first", "2f", "T"), settings[:2])]
        n_gen = sum(len(p) * len(s) for _, p, s in sets)
        need = n_gen * (self.spg or 1.0) * 1.5
        done = sum(1 for r in read_jsonl(self.path("gen.jsonl")) if r["stage"] == "test")
        if done < n_gen:
            log(f"[inside] 4 test: {n_gen} replies ({done} there), about {need * (1 - done / n_gen) / 60:.0f} min")
            if not self.enough("the test", need * (1 - done / n_gen)):
                return False
        for name, pts, st in sets:
            if not pts:
                continue
            if self.left() <= 0:
                log("[inside] 4 test: out of time - run the same command again to continue")
                return False
            res = self.gen("test", name, pts, st, self.a.test_tokens)
            log(f"[inside] 4 test: {name} (n={len(pts)}): " + "  ".join(
                f"{lab} KB {100 * self.share(k, ('kb_bridge',)):.1f}% / search {100 * self.share(k, ('search', 'search_bridge')):.1f}%"
                f" / well-formed {100 * self.share(k, VALID):.1f}%" for lab, k in res.items()))
            if name == "bridge":
                same = np.mean([k == p["next"] for k, p in zip(res["none"], pts)])
                log(f"[inside] 4 test: without a push the next move is the saved run's in {100 * same:.1f}% of the moments")
        return True

    # ------------------------------------------------------------------ 5 rollout
    def rollout(self):
        from kbgap import prompts
        from kbgap.inside import HFChat
        from kbgap.pipeline import load_workspace
        a, top = self.a, (self.selected or {}).get("best")
        if not (top and self.selected.get("gate")):
            log("[inside] 5 rollout: the push did not move the next move by 20 points in the sweep - no whole conversations")
            return True
        if not a.data_dir:
            log("[inside] 5 rollout: no --data-dir - skipped")
            return True
        path = self.path("episodes.jsonl")
        tidy_jsonl(path)
        done = {(r["key"], r["condition"]) for r in read_jsonl(path)}
        base = {q: e for q, e in self.eps2.items() if split_of(q) == "T"}
        qids = sorted(base)
        n_todo = sum((base[q]["key"], c) not in done for q in qids for c, _ in ROLLOUT)
        if not n_todo:
            log(f"[inside] 5 rollout: found {path} ({len(done)} conversations)")
            return True
        need = n_todo * 7 * (self.spg or 1.0) * 1.5
        log(f"[inside] 5 rollout: {n_todo} conversations to run ({len(done)} there), about {need / 60:.0f} min")
        if not self.enough("the whole conversations", need):
            return False
        ws = load_workspace(a.data_dir)
        prompts.configure(topk=a.topk, dense=type(ws.search).__name__.endswith("DenseSearch"))
        sel = {r["qid"]: r for r in read_jsonl(os.path.join(self.run_dir, "pilot", "selection.jsonl")) if r.get("accepted")}
        jobs, bad = [], 0
        for q in qids:
            inst, s = (ws.instances.get(q) or {}).get(("A", "R+")), sel.get(q) or {}
            if inst is None:
                continue
            stated = (s.get("stated_pids") or {}).get("A")
            if stated:
                inst = dataclasses.replace(inst, source_docs=list(stated))
            aux = tuple((s.get("stated_pids") or {}).get("B") or ())
            now = prompts.system_prompt("2", ws.kb.view(inst.deleted, inst.removed_relations).schema(), inst)
            if now != base[q]["messages"][0]["content"]:
                bad += 1
                if bad == 1:
                    log("[inside] 5 rollout: " + first_difference(base[q]["messages"][0]["content"], now))
                continue
            for cond, push in ROLLOUT:
                if (inst.key, cond) not in done:
                    jobs.append((inst, cond, push, aux, (s.get("k_hop1"), s.get("k_votes_hop1"))))
        if bad:
            log(f"[inside] 5 rollout: the system prompt built here differs from the saved run's for {bad} of {len(qids)} "
                "questions (another --topk or data dir?) - no whole conversations")
            self.skipped = "stage 5: the system prompt differs from the saved run's"
            return True
        f, l, size = top["family"], top["layer"], top["size"]
        chat = HFChat(self.eng, max_tokens=a.max_tokens, steer=self.steer(f, l, size))

        def one(job):
            inst, cond, push, aux, k = job
            ep = PushEpisode(chat, ws.kb, ws.search, inst, "2", a.max_tool_calls,
                             meta={"inst": inst, "condition": cond}, topk=a.topk, free_writes=True,
                             aux_source=aux, push=push)
            r = ep.run(save_messages=True)
            r.update(condition=cond, base_condition="2", push=push, push_at=ep.push_at, push_n=ep.push_n,
                     engine="transformers", model=a.model, topk=a.topk, retriever=type(ws.search).__name__,
                     push_setting=dict(family=f, layer=l, size=size))
            r["k_known"], r["k_votes"] = k
            return r
        return self.converse("5 rollout", path, jobs, one, chat)

    def converse(self, stage, path, jobs, one, chat):
        """Whole conversations: one(job) runs in worker threads and returns the record of a finished
        conversation, this thread answers their model calls in batches (chat.serve). What is finished is
        written once a minute. A conversation that failed, or was not started before the time ran out, is
        not written, so the same command does it later. False if there was any such conversation."""
        failed, late = [0], [0]

        def run(job):
            if self.left() <= 0:             # out of time: not started, not written, so a rerun does it
                late[0] += 1
                return None
            try:
                return one(job)
            except Exception as ex:  # noqa: BLE001      (not written, so a rerun retries it)
                failed[0] += 1
                log(f"[error] {type(ex).__name__}: {ex}")
                return None

        t0, seen, n_rec = time.time(), set(), 0
        with ThreadPoolExecutor(self.a.workers) as pool:
            futs = [pool.submit(run, j) for j in jobs]

            def active():          # conversations that can still ask for a reply (the size a batch waits for)
                return min(self.a.workers, sum(not fu.done() for fu in futs))
            while True:
                chat.serve(active, until=time.time() + self.a.write_every)     # back once a minute to write
                fresh = [i for i, fu in enumerate(futs) if fu.done() and i not in seen]
                rows = [r for r in (futs[i].result() for i in fresh) if r is not None]
                write_jsonl(path, rows, mode="a")
                seen.update(fresh)
                n_rec += len(rows)
                log(f"[inside] {stage}: {n_rec}/{len(futs)} conversations ({time.time() - t0:.0f}s; "
                    f"{chat.n_calls} replies in {chat.n_batches} batches, {chat.n_pushed} with the push)")
                if len(seen) == len(futs):
                    break
        if failed[0] or late[0]:
            log(f"[inside] {stage}: {failed[0]} conversations failed and {late[0]} were not started (out of time); "
                "they were NOT recorded - run the same command again to do them")
            return False
        return True

    # ------------------------------------------------------------------ 6 the same push on the train-only KB
    def rollout_tk(self):
        """The KB of scripts/run_trainkb.py: built from the 2Wiki train split, nothing deleted. Episodes are
        built as run_trainkb.py builds them; only the model call differs (here, with the push)."""
        from kbgap import prompts
        from kbgap.inside import HFChat
        from kbgap.pipeline import load_workspace
        from run_trainkb import load_ref_kb
        a, top = self.a, (self.selected or {}).get("best")
        if not (top and self.selected.get("gate")):
            log("[inside] 6 whole KB: the push did not move the next move by 20 points in the sweep - no whole conversations")
            return True
        src = os.path.join(self.run_dir, "trainkb")
        if not (a.trainkb_data_dir and a.data_dir and os.path.exists(os.path.join(a.trainkb_data_dir, "trainkb.jsonl"))):
            log("[inside] 6 whole KB: no train-only KB data (--trainkb-data-dir, --data-dir) - skipped")
            self.skipped = "stage 6: no train-only KB data"
            return True
        if not os.path.exists(os.path.join(src, "episodes.jsonl")):
            log(f"[inside] 6 whole KB: no finished train-only-KB run in {src} - skipped")
            self.skipped = "stage 6: no finished train-only-KB run"
            return True
        # the saved conversations of condition 2: which questions (half T), and the system prompt each one had
        base = {}
        with open(os.path.join(src, "episodes.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                m = COND_RE.search(line[:4000])
                if m and m.group(1) != "2":
                    continue
                e = json.loads(line)
                if e.get("condition") != "2" or split_of(e["qid"]) != "T" or not e.get("messages"):
                    continue
                base[e["qid"]] = dict(key=e["key"], cat=e.get("cat"), system=e["messages"][0]["content"],
                                      calls=int(e.get("n_tool_calls") or 0))
        if a.limit:                # tests: a few questions per category
            n_cat = {}
            for q in sorted(base):
                n_cat[base[q]["cat"]] = n_cat.get(base[q]["cat"], 0) + 1
                if n_cat[base[q]["cat"]] > a.limit:
                    del base[q]
        # the categories take turns, each in an order given by a hash of the question id: what is done when
        # the time runs out is a fair sample of every category, of about the same size in each; the two
        # conversations of a question are next to each other
        mixed = sorted(base, key=lambda q: hashlib.md5(("tk|" + q).encode()).hexdigest())
        cats = sorted({base[q]["cat"] for q in mixed}, key=str)
        per = [[q for q in mixed if base[q]["cat"] == c] for c in cats]
        qids = [q for turn in itertools.zip_longest(*per) for q in turn if q is not None]
        out_dir = os.path.join(self.run_dir, TK_DIR)
        path = os.path.join(out_dir, "episodes.jsonl")
        tidy_jsonl(path)
        done = {(r["key"], r["condition"]) for r in read_jsonl(path)}
        by_cat = {}
        for q in qids:
            by_cat[base[q]["cat"]] = by_cat.get(base[q]["cat"], 0) + 1
        n_todo = sum((base[q]["key"], c) not in done for q in qids for c, _ in ROLLOUT_TK)
        if not n_todo:
            log(f"[inside] 6 whole KB: found {path} ({len(done)} conversations)")
            return True
        replies = sum(base[q]["calls"] + 2 for q in qids for c, _ in ROLLOUT_TK if (base[q]["key"], c) not in done)
        need = replies * (self.spg or 1.0) * 1.5
        log(f"[inside] 6 whole KB: half T of the train-only-KB questions: "
            + ", ".join(f"{c} {n}" for c, n in sorted(by_cat.items(), key=lambda kv: str(kv[0])))
            + f"; {n_todo} conversations to run ({len(done)} there), about {need / 60:.0f} min")
        if self.left() < a.min_left:
            log(f"[inside] 6 whole KB: {self.left() / 60:.0f} min left - not started: run the same command again")
            return False
        if self.left() < need:
            log(f"[inside] 6 whole KB: {self.left() / 60:.0f} min left - as many conversations as the time allows "
                "(in a mixed order over the categories); the same command does the rest")
        os.makedirs(out_dir, exist_ok=True)
        ws = load_workspace(a.trainkb_data_dir)
        ref_kb = load_ref_kb(a.data_dir)          # the names of the answer (scores only; the agent never sees this KB)
        prompts.configure(topk=a.topk, dense=type(ws.search).__name__.endswith("DenseSearch"))
        if hasattr(self.eng, "attach"):
            self.eng.attach(a.trainkb_data_dir)
        side = {r["qid"]: r for r in read_jsonl(os.path.join(a.trainkb_data_dir, "trainkb.jsonl"))}
        sel = {r["qid"]: r for r in read_jsonl(os.path.join(src, "selection.jsonl")) if r.get("accepted")}
        jobs, bad, gone = [], 0, 0
        for q in qids:
            b = base[q]
            inst = (ws.instances.get(q) or {}).get((b["cat"], "R+"))
            st = (sel.get(q) or {}).get("stated_pids") or {}
            if inst is None or q not in side or not (st.get("hop1") and st.get("hop2")) or inst.key != b["key"]:
                gone += 1
                continue
            now = prompts.system_prompt("2", ws.kb.view(inst.deleted, inst.removed_relations).schema(), inst)
            if now != b["system"]:
                bad += 1
                if bad == 1:
                    log("[inside] 6 whole KB: " + first_difference(b["system"], now))
                continue
            for cond, push in ROLLOUT_TK:
                if (inst.key, cond) not in done:
                    jobs.append((inst, cond, push, st, side[q]))
        if bad:
            log(f"[inside] 6 whole KB: the system prompt built here differs from the saved run's for {bad} of {len(qids)} "
                "questions (another --topk or data dir?) - no whole conversations")
            self.skipped = "stage 6: the system prompt differs from the saved run's"
            return True
        if gone:
            log(f"[inside] 6 whole KB: {gone} questions of the saved run are not in {a.trainkb_data_dir} or have no "
                "judged passages in selection.jsonl - left out")
        if not jobs:
            return True
        f, l, size = top["family"], top["layer"], top["size"]
        chat = HFChat(self.eng, max_tokens=a.max_tokens, steer=self.steer(f, l, size))

        def one(job):
            inst, cond, push, st, row = job
            gap, other = ("hop2", "hop1") if inst.fact_hop == 2 else ("hop1", "hop2")
            inst = dataclasses.replace(inst, source_docs=list(st[gap]))
            ep = PushEpisode(chat, ws.kb, ws.search, inst, "2", a.max_tool_calls,
                             meta={"inst": inst, "condition": cond}, topk=a.topk, free_writes=True,
                             aux_source=tuple(st[other]),
                             bridge_names=(inst.title1,) if inst.fact_hop == 1 else (), push=push)
            r = ep.run(save_messages=True)
            pred = r["prediction"]           # the answer under its other name: the reference KB knows more names
            r["alias"] = max(r["alias"], float(bool(pred) and inst.answer in ref_kb.resolve(pred)))
            r.update(condition=cond, base_condition="2", push=push, push_at=ep.push_at, push_n=ep.push_n,
                     engine="transformers", model=a.model, topk=a.topk, retriever=type(ws.search).__name__,
                     push_setting=dict(family=f, layer=l, size=size), k_known=None, k_votes=None,
                     kb="train-only", cat=row["cat"], x_status=row["x_status"], d_status=row["d_status"],
                     title0=inst.title0, title1=inst.title1, t1=list(inst.t1), t2=list(inst.t2))
            return r
        return self.converse("6 whole KB", path, jobs, one, chat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="runs/<tag>: its pilot/episodes.jsonl is read, inside/ is written")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", default=None, help="the data dir of the runs (for stage 5)")
    ap.add_argument("--trainkb-data-dir", default=None,
                    help="the data dir of scripts/prepare_trainkb.py (for stage 6; its runs are in <run_dir>/trainkb)")
    ap.add_argument("--stages", default="1,2,3,4,5")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max-tool-calls", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-sweep", type=int, default=N_SWEEP)
    ap.add_argument("--sweep-tokens", type=int, default=160)
    ap.add_argument("--test-tokens", type=int, default=384)
    ap.add_argument("--min-class", type=int, default=8)
    ap.add_argument("--min-sweep", type=int, default=10, help="fewest moments of half S the sweep is run on")
    ap.add_argument("--min-valid", type=float, default=MIN_VALID,
                    help="a push can be chosen only if this share of the replies is still a well-formed move")
    ap.add_argument("--gate", type=float, default=GATE,
                    help="stage 5 runs if the chosen push raised the share of KB lookups by this much in the sweep")
    ap.add_argument("--fractions", default=",".join(str(f) for f in SWEEP_FRACTIONS),
                    help="depths (share of the layers) at which the push is tried")
    ap.add_argument("--strengths", default=",".join(str(x) for x in STRENGTHS),
                    help="sizes of the push that are tried, as shares of the state's own size")
    ap.add_argument("--thinking", action="store_true", help="the runs were made with thinking on")
    ap.add_argument("--no-save-states", action="store_true")
    ap.add_argument("--deadline", type=float, default=0, help="epoch seconds: a stage that would not finish is not started")
    ap.add_argument("--write-every", type=float, default=60,
                    help="whole conversations: finished ones are written, and a line is logged, this often (seconds)")
    ap.add_argument("--min-left", type=float, default=600,
                    help="stage 6 starts only with this many seconds left (it does what the time allows)")
    ap.add_argument("--limit", type=int, default=0, help="tests: use the first N questions only")
    a = ap.parse_args()
    stages = {s.strip() for s in a.stages.split(",")}
    a.fractions = [float(x) for x in a.fractions.split(",") if x.strip()]
    a.strengths = [float(x) for x in a.strengths.split(",") if x.strip()]
    if a.deadline and time.time() >= a.deadline:      # nothing is loaded when the time is already up
        log(f"[inside] out of time before stages {a.stages} of {a.run_dir}: run the same command again")
        sys.exit(4)
    run = Run(a)
    run.load()
    ok = True
    if stages & {"2", "3", "4", "5", "6"}:
        ok = run.directions()
    elif "1" in stages:
        run.states()
        run.save_states(run.sweep_layers)
    if ok and stages & {"3", "4", "5", "6"}:
        ok = run.sweep()
    if ok and "4" in stages:
        ok = run.test()
    if ok and "5" in stages:
        ok = run.rollout()
    if ok and "6" in stages:
        ok = run.rollout_tk()
    if ok and run.skipped:         # exit 5: not run, and running the same command again would not change that
        log(f"[inside] skipped ({run.skipped}): {run.out} ({(time.time() - run.t0) / 60:.0f} min)")
        sys.exit(5)
    log(f"[inside] {'done' if ok else 'stopped early'}: {run.out} ({(time.time() - run.t0) / 60:.0f} min)")
    sys.exit(0 if ok else 4)


if __name__ == "__main__":
    main()
