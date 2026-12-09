"""A stand-in for the model, for CPU checks of scripts/inside.sh (MOCK_LLM=1). Never use its numbers as results.

LazyOracle: the scripted gold policy (kbgap/oracle.py) with one habit added. When the bridge is known and
has not been looked up in the KB, it goes to the KB for some questions and goes on by search for the others;
it goes on by search more often once a search or read is in the conversation, and less often when the
"go back to the KB" sentence is in the rules or in a note. MOCK_POLICY=lazy makes the mock server
(scripts/mock_openai_server.py) use it, so that "finished runs" have both kinds of next move.

FakeEngine: the interface of kbgap.inside.Engine on top of that policy. Its "hidden state" carries the
next move along one fixed direction per layer (nothing in the first layers, more in later ones), and a vector
added along that direction changes the move: far enough towards the KB and the policy looks the bridge up,
far enough the other way and it searches on; twice as far and it looks the KB up even right after a miss; a
vector that is large next to the state itself gives a reply with no move in it.
"""
import json
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kbgap.agent import ACTION_RE, parse_action  # noqa: E402
from kbgap.oracle import P_BLOCK, OracleLLM, act  # noqa: E402
from kbgap.prompts import BACK_SENTENCE, COVER_SENTENCE  # noqa: E402
from kbgap.text import norm, strip_paren, surface_forms  # noqa: E402


class LazyOracle(OracleLLM):
    def chat(self, messages, meta=None, pushed: float = 0.0, broken: bool = False) -> str:
        move = self.move(messages, meta, pushed, broken)
        return super().chat(messages, meta) if move is None else move[1]

    def move(self, messages, meta=None, pushed: float = 0.0, broken: bool = False):
        """(kind, reply) for a turn of the KB + search conditions; None for every other call."""
        sys_ = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        inst = (meta or {}).get("inst")
        if (inst is None or (meta or {}).get("condition") == "judge" or "- search:" not in sys_ or "- kb_add:" in sys_
                or not sys_.startswith("You answer questions with a knowledge base")):
            return None
        if broken:
            return "none", "I am not sure what to do next."
        if messages[-1]["content"].startswith("Tool budget exhausted"):
            return "answer", "<answer>unknown</answer>"
        acts = []
        for m in messages:
            if m["role"] == "assistant":
                a = ACTION_RE.search(m["content"])
                if a:
                    acts.append(parse_action(a.group(1)))
        obs = "\n".join(m["content"] for m in messages
                        if m["role"] == "user" and m["content"].startswith("Observation:"))
        x, r1, d = inst.t1
        _, r2, y = inst.t2
        looked = [a.get("entity") for n, a in acts if n == "kb_lookup"]
        searches = [a.get("query") for n, a in acts if n == "search"]

        def in_passage(value):
            forms = [f for f in surface_forms(value) if len(f) >= 3]
            return any(any(f in norm(body) for f in forms) for _, body in P_BLOCK.findall(obs))

        def lookup(name):
            return f"I will look up {name} in the KB.\n" + act("kb_lookup", entity=name)

        def search(title, rel, again=False):
            q = f"{strip_paren(title)} {rel}" + (f" {title}" if again else "")
            return f"I will search the passages for the {rel} of {strip_paren(title)}.\n" + act("search", query=q)

        def answer(value):
            return "answer", f"I have what I need.\n<answer>{value}</answer>"

        if not (f"| {r1} | {d}" in obs or in_passage(d)):            # the bridge is not known yet
            if not looked:
                return "kb_other", lookup(inst.title0)
            if pushed >= 2 and looked.count(inst.title0) < 2:        # the push at the wrong moment
                return "kb_other", lookup(inst.title0)
            n = sum(1 for q in searches if q and q.startswith(strip_paren(inst.title0)))
            if n >= 2:
                return answer("unknown")
            return "search", search(inst.title0, r1, again=n == 1)
        if f"| {r2} | {y}" in obs:
            return answer(y)
        if inst.title1 not in looked:
            u = zlib.crc32(inst.qid.encode()) / 2 ** 32
            p = 0.35 if any(n in ("search", "read") for n, _ in acts) else 0.95
            if BACK_SENTENCE in sys_:
                p = max(p, 0.65)
            if "Note: " + BACK_SENTENCE in obs:
                p = max(p, 0.85)
            if COVER_SENTENCE in sys_ or COVER_SENTENCE in obs:
                p = min(1.0, p + 0.05)
            back = u < p
            back = True if pushed >= 1 else (False if pushed <= -1 else back)
            if back:
                return "kb_bridge", lookup(inst.title1)
        if in_passage(y):
            return answer(y)
        q2 = f"{strip_paren(inst.title1)} {r2}"
        if q2 not in searches:
            return "search_bridge", search(inst.title1, r2)
        return answer("unknown")


class FakeEngine:
    N_LAYERS, WIDTH, OFFSET = 12, 64, 20.0

    def __init__(self, model_name, device=None, max_len=16384, no_thinking=True, max_batch=16, log=None):
        self.name, self.max_len, self.max_batch = model_name, max_len, max_batch
        self.log = log or (lambda s: print(s, flush=True))
        self.n_layers, self.d, self.rep_pen, self.budget = self.N_LAYERS, self.WIDTH, 1.0, 10 ** 9
        self.policy, self.by_question, self._prompts, self._index = LazyOracle(), {}, [], {}
        rng = np.random.default_rng(zlib.crc32(model_name.encode()))
        t = rng.standard_normal((self.n_layers, self.d))
        self.t = t / np.linalg.norm(t, axis=1, keepdims=True)                  # the direction of each layer
        self.s = np.array([0.0 if l < 3 else 4.0 * (l - 2) / 9 for l in range(self.n_layers)])
        c = rng.standard_normal((self.n_layers, self.d))
        self.c = self.OFFSET * c / np.linalg.norm(c, axis=1, keepdims=True)    # what every state has in common
        self.log(f"[inside] MOCK_LLM: a scripted stand-in for {model_name} ({self.n_layers} layers, width {self.d})")

    def attach(self, data_dir):
        """Questions of a data dir. Called again for the train-only KB (stage 6): its questions are added;
        the chain of a question (all the policy reads from the instance) is the same in every data dir."""
        from kbgap.pipeline import read_jsonl
        from kbgap.variants import Instance
        for row in read_jsonl(os.path.join(data_dir, "instances.jsonl")):
            inst = Instance.from_dict(row)
            if (inst.variant, inst.rmode) == ("A", "R+"):
                self.by_question[inst.question] = inst
            elif inst.rmode == "R+":
                self.by_question.setdefault(inst.question, inst)

    # -- prompts: a row is the prompt's index, repeated to about the length it would have in tokens
    def render(self, messages):
        return json.dumps(messages, ensure_ascii=False)

    def encode(self, prompt):
        k = self._index.get(prompt)
        if k is None:
            k = self._index[prompt] = len(self._prompts)
            self._prompts.append(prompt)
        return [k] * max(1, len(prompt) // 4)

    def text_ids(self, text):
        return [0] * max(1, len(text) // 4)

    def _messages(self, row):
        messages = json.loads(self._prompts[row[0]])
        q = next((m["content"][len("Question: "):] for m in messages
                  if m["role"] == "user" and m["content"].startswith("Question: ")), None)
        return messages, self.by_question.get(q)

    def _move(self, row, pushed=0.0, broken=False):
        messages, inst = self._messages(row)
        if inst is None:
            return "answer", "<answer>unknown</answer>"
        # the stored instance has gap A; the conversation's own KB observations are what the policy reads
        return self.policy.move(messages, {"inst": inst}, pushed, broken) or ("answer", "<answer>unknown</answer>")

    # -- reading
    def _states(self, rows, layers, gain):
        out = np.empty((len(rows), len(layers), self.d), dtype=np.float32)
        for i, row in enumerate(rows):
            prompt = self._prompts[row[0]]
            sign = 1.0 if self._move(row)[0] == "kb_bridge" else -1.0
            rng = np.random.default_rng(zlib.crc32(prompt.encode()))
            noise = rng.standard_normal((self.n_layers, self.d))
            for j, l in enumerate(layers):
                out[i, j] = self.c[l] + noise[l] + sign * gain * self.s[l] * self.t[l]
        return out

    def states_last(self, rows, layers, what=""):
        return self._states(rows, layers, 1.0)

    def states_span(self, rows, conts, layers, what=""):
        return self._states(rows, layers, 1.5)

    # -- writing
    def generate(self, rows, max_new=256, steer=None, push=None, stop_tags=None, what=""):
        out = []
        for b, row in enumerate(rows):
            pushed, broken = 0.0, False
            if steer is not None and (push is None or push[b]):
                for l, vec in (steer if isinstance(steer, list) else [steer]):       # several layers add up
                    l, vec = int(l), np.asarray(vec, dtype=np.float64)
                    pushed += float(vec @ self.t[l]) / (2 * self.s[l]) / 0.75 if self.s[l] > 0 else 0.0
                    broken = broken or float(np.linalg.norm(vec)) > 0.6 * self.OFFSET
            out.append(self._move(row, pushed, broken)[1])
        return out

    def close(self):
        pass
