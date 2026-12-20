"""CPU check of the conditions of DESIGN 13.15 (2d, sa, 5cg, 5ck, 5cv) on a toy KB with a scripted model.

python scripts/check_defence.py        (exit 0: every check passed; scripts/defence.sh runs it before any GPU work)

Each condition changes one thing against 5c or 2r; this checks that the one thing happens and nothing else:
  5c   refuses a slot whose subject is neither in the question nor bound; answers a slot the KB has from the KB
  5cg  takes that subject as written and marks the slot free_subject
  5ck  searches for a slot the KB has (no "Already in the KB"), with the rule and tool text that say so
  5cv  calls the judge on a fill and drops the fill the judge rejects
  2d   counts the items of the <plan> written before the first tool call; an agent that acts without one is told
       once to write it, and the call it made before that is not run
  sa   has search and read only, no KB in its prompt, nothing in its rules that looks like a tag, and counts the
       "Follow up:" lines
The search here is a plain word-overlap ranking over three passages (no BM25 library), so the check does not depend
on how a retrieval library scores a toy corpus.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kbgap.agent import Episode  # noqa: E402
from kbgap.judge import JUDGE_SYSTEM  # noqa: E402
from kbgap.kb import KnowledgeBase  # noqa: E402
from kbgap.prompts import CONDITIONS, FILL_SYSTEM, OPEN_RULES, PLAN_NUDGE, RULES, system_prompt, tools_for  # noqa: E402
from kbgap.variants import Instance  # noqa: E402

FACT = re.compile(r"^Fact wanted: (.*) \| (.*) \| \?$", re.M)
VALUES = {("film x", "director"): "Jane Doe", ("jane doe", "country of citizenship"): "Canada"}


def act(tool, **args):
    import json
    return "<action>" + json.dumps({"tool": tool, "args": args}) + "</action>"


class Script:
    """The agent's turns in order; step 4 of kb_fill and the judge answered by rule."""

    def __init__(self, turns, judge="yes"):
        self.turns, self.judge, self.judge_calls = list(turns), judge, 0

    def chat(self, messages, meta=None):
        first = messages[0]["content"]
        if first == JUDGE_SYSTEM:
            self.judge_calls += 1
            return self.judge
        if first == FILL_SYSTEM:
            m = FACT.search(messages[-1]["content"])
            value = VALUES.get((m.group(1).lower(), m.group(2))) if m else None
            found = [(pid, text) for pid, text in re.findall(r"\[P(\d+)\] (.*)", messages[-1]["content"])
                     if value and value in text]
            found.sort(key=lambda p: m.group(1) not in p[1])          # a passage naming the subject first
            if found:
                return f'it says so <found>{{"passage_id": "P{found[0][0]}", "value": "{value}"}}</found>'
            return "<found>none</found>"
        return self.turns.pop(0) if self.turns else "<answer>unknown</answer>"


class ToySearch:
    """The interface the episodes use (docs, search(query, k, exclude)) with a word-overlap ranking."""

    def __init__(self, docs):
        self.docs = docs

    @staticmethod
    def _words(text):
        return set(re.findall(r"\w+", text.lower()))

    def search(self, query, k=5, exclude=frozenset()):
        q = self._words(query or "")
        scored = [(-len(q & self._words(d["title"] + " " + d["text"])), d["id"], d) for d in self.docs
                  if d["id"] not in exclude]
        return [d for n, _, d in sorted(scored, key=lambda x: x[:2]) if n < 0][:k]


def world():
    kb = KnowledgeBase([("Film X", "publication date", "1999"), ("Jane Doe", "country of citizenship", "Canada"),
                        ("Jane Doe", "date of birth", "1960")], {})
    docs = [{"id": 0, "title": "Film X", "text": "Film X is a 1999 drama film directed by Jane Doe."},
            {"id": 1, "title": "Jane Doe", "text": "Jane Doe is a film director from Canada, born in 1960."},
            {"id": 2, "title": "Other film", "text": "Other film is a comedy directed by John Roe."}]
    inst = Instance(key="q1|NA|R+", qid="q1", qtype="compositional", answer="Canada",
                    question="What is the nationality of the director of Film X?", variant="NA", rmode="R+",
                    t1=("Film X", "director", "Jane Doe"), t2=("Jane Doe", "country of citizenship", "Canada"),
                    title0="Film X", title1="Jane Doe", gap_subject="Film X", gap_title="Film X",
                    gap_relation="director", gold_fill="Jane Doe", source_docs=[0], fact_hop=1)
    return kb, ToySearch(docs), inst


def run(cond, turns, judge="yes"):
    kb, search, inst = world()
    llm = Script(turns, judge)
    ep = Episode(llm, kb, search, inst, cond, max_tool_calls=10, topk=3, free_writes=True)
    return ep, ep.run(save_messages=True), llm


CHAIN = [["Film X", "director", "?a"], ["?a", "country of citizenship", "?b"]]
GUESS = [["Jane Doe", "country of citizenship", "?b"]]           # a name the question does not give


def main():
    fails = []

    def check(ok, what):
        print(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            fails.append(what)

    check(all(c in CONDITIONS for c in ("2d", "sa", "5cg", "5ck", "5cv", "5cx")), "the conditions exist")

    # 5c / 5cg: the guessed subject
    _, r, _ = run("5c", [act("kb_chain", slots=GUESS), "<answer>Canada</answer>"])
    check(r["chain"] and r["chain"][0]["status"] == "refused_subject", "5c refuses a subject not in the question")
    _, r, _ = run("5cg", [act("kb_chain", slots=GUESS), "<answer>Canada</answer>"])
    c0 = r["chain"][0] if r["chain"] else {}
    check(c0.get("free_subject") is True and c0.get("status") == "exists" and r["bindings"].get("?b") == "Canada",
          "5cg takes it as written (free_subject) and binds ?b from the KB")
    check(RULES["5cg"] == RULES["5c"] and tools_for("5cg") == tools_for("5c"), "5cg has 5c's prompt and tools")

    # 5c / 5ck: a slot the KB has
    _, r, _ = run("5c", [act("kb_chain", slots=CHAIN), "<answer>Canada</answer>"])
    st = [s["status"] for s in r["chain"]]
    check(st == ["added", "exists"] and r["bindings"].get("?b") == "Canada",
          "5c: the missing slot from a passage, the other from the KB")
    _, r, _ = run("5ck", [act("kb_chain", slots=CHAIN), "<answer>Canada</answer>"])
    st = [s["status"] for s in r["chain"]]
    check(st == ["added", "added"] and r["fill_searches"] >= 2, "5ck: both slots from passages, none from the KB")
    p = system_prompt("5ck", ["director"], None)
    check("looks every slot up in Wikipedia passages" in p and "searches the passages only when the KB lacks it" not in p
          and "answered from the KB" not in p, "5ck: the rule and the tool text say passages")

    # 5cv: the judge
    _, r, llm = run("5cv", [act("kb_chain", slots=CHAIN), "<answer>unknown</answer>"], judge="no")
    verdicts = [t.get("verdict") for f in r["fills"] for t in f["tries"]]
    check(llm.judge_calls > 0 and "not_stated" in verdicts and r["bindings"].get("?a") is None,
          "5cv: the judge is asked and its 'no' drops the fill")
    _, r, llm = run("5cv", [act("kb_chain", slots=CHAIN), "<answer>Canada</answer>"], judge="yes")
    check(r["bindings"].get("?b") == "Canada" and r["judge_calls"] > 0, "5cv: a fill the judge accepts binds")
    _, r, llm = run("5c", [act("kb_chain", slots=CHAIN), "<answer>Canada</answer>"], judge="no")
    check(llm.judge_calls == 0, "5c never asks the judge")

    # 5cx (DESIGN 13.17): nothing written for one dataset's relations
    check(CONDITIONS["5cx"] == dict(CONDITIONS["5c"], generic=True) and RULES["5cx"] == RULES["5c"]
          and system_prompt("5cx", ["director"], None) == system_prompt("5c", ["director"], None)
          and tools_for("5cx") == tools_for("5c"), "5cx has 5c's prompt and tools")
    asks = []

    class Spy(Script):
        def chat(self, messages, meta=None):
            if messages[0]["content"] == FILL_SYSTEM:
                asks.append(messages[-1]["content"])
            return super().chat(messages, meta)

    def run_spy(cond, slots):
        kb, search, inst = world()
        del asks[:]
        return Episode(Spy([act("kb_chain", slots=slots), "<answer>Canada</answer>"]), kb, search, inst, cond,
                       max_tool_calls=10, topk=3, free_writes=True).run(save_messages=True)

    r = run_spy("5c", CHAIN)
    q5c = [t["query"] for f in r["fills"] for t in f["tries"]]
    check(asks and "Which passage gives the director of Film X?" in asks[0], "5c asks the reader for 'the director of Film X'")
    r = run_spy("5cx", CHAIN)
    qx = [t["query"] for f in r["fills"] for t in f["tries"]]
    check(asks and "the value that stands for ? in the fact wanted" in asks[0] and "director of Film X?" not in asks[0]
          and "Fact wanted: Film X | director | ?" in asks[0], "5cx asks the reader for the ? of the fact wanted")
    check([s["status"] for s in r["chain"]] == ["added", "exists"] and r["bindings"].get("?b") == "Canada",
          "5cx: the missing slot from a passage, the other from the KB")
    check(q5c[:1] == qx[:1] == ["Film X director"], "5c and 5cx search 'subject relation' first")
    SYN = [["Film X", "director", "?a"], ["?a", "nationality", "?b"]]     # 'nationality': a paraphrase the table knows
    r = run_spy("5c", SYN)
    check([s["status"] for s in r["chain"]] == ["added", "exists"], "5c reads 'nationality' as the KB's relation (table)")
    r = run_spy("5cx", SYN)
    f2 = [f for f in r["fills"] if f["relation_said"] == "nationality"]
    check(f2 and f2[0]["relation"] == "nationality" and f2[0]["result"] != "exists",
          "5cx does not: a relation matches the KB's by its name only")
    qs = [t["query"] for t in f2[0]["tries"]] if f2 else []
    check(qs and all("What is the" not in q and "Who " not in q for q in qs) and len(qs) <= 2,
          "5cx: no question sentence among the searches, two at most")

    # 2 (DESIGN 13.20): the plain agent is 2r without the sentence that sends it back to the KB
    p2, p2r = system_prompt("2", ["director"], None), system_prompt("2r", ["director"], None)
    from kbgap.prompts import BACK_SENTENCE
    check(tools_for("2") == tools_for("2r") and p2 != p2r and p2r.replace(" " + BACK_SENTENCE, "") == p2
          and "go back to the KB" not in p2, "2 is 2r without the sentence \"go back to the KB\" (nothing else differs)")

    # 2d: the plan
    plan = ("<plan>1. Who directed Film X? 2. What is the nationality of #1?</plan>\n"
            + act("kb_lookup", entity="Film X"))
    _, r, _ = run("2d", [plan, "<answer>Canada</answer>"])
    check(r["plan_items"] == 2, "2d: a two-item plan before the first tool call counts 2")
    check(r["plan_nudged"] is False, "2d: a plan in the first message is not told anything")
    _, r, _ = run("2d", [act("kb_lookup", entity="Film X"), act("kb_lookup", entity="Jane Doe"),
                         "<plan>1. a 2. b</plan><answer>Canada</answer>"])
    check(r["plan_items"] == 0, "2d: a plan after a tool call ran counts 0")
    _, r, _ = run("2d", [act("kb_lookup", entity="Film X"), "<answer>Canada</answer>"])
    check(r["plan_nudged"] is True and r["calls"].get("kb_lookup", 0) == 0 and r["n_tool_calls"] == 0
          and any(m["content"] == PLAN_NUDGE for m in r["messages"]) and r["prediction"] == "Canada",
          "2d: acting without a plan is told once, and that call is not run")
    _, r, _ = run("2d", [act("kb_lookup", entity="Film X"), plan, "<answer>Canada</answer>"])
    check(r["plan_nudged"] is True and r["plan_items"] == 2 and r["calls"].get("kb_lookup", 0) == 1,
          "2d: the plan written after being told counts, and the call then runs")
    _, r, _ = run("2d", [act("kb_lookup", entity="Film X"), act("kb_lookup", entity="Film X"), "<answer>Canada</answer>"])
    check(r["plan_nudged"] is True and r["plan_items"] == 0 and r["calls"].get("kb_lookup", 0) == 1
          and sum(m["content"] == PLAN_NUDGE for m in r["messages"]) == 1,
          "2d: told only once; without a plan the episode goes on and records 0 items")
    _, r, _ = run("2r", [act("kb_lookup", entity="Film X"), "<answer>Canada</answer>"])
    check(not r["plan_nudged"] and r["calls"].get("kb_lookup", 0) == 1, "2r is never told to plan")
    check(tools_for("2d") == tools_for("2r") and RULES["2d"].startswith(RULES["2r"]), "2d: 2r's tools and rules, plus the plan")

    # sa: Self-Ask without a KB
    turns = ["Follow up: Who directed Film X?\n" + act("search", query="Who directed Film X?"),
             "Intermediate answer: Jane Doe\nFollow up: What country is Jane Doe from?\n"
             + act("search", query="What country is Jane Doe from?"),
             "Intermediate answer: Canada\nSo the final answer is: Canada\n<answer>Canada</answer>"]
    ep, r, _ = run("sa", turns)
    check(ep.tools == {"search", "read"} and ep.view is None, "sa: search and read only, no KB")
    p = system_prompt("sa", ["director"], None)
    check("KB" not in p and "Follow up:" in p, "sa: no KB in the prompt, the follow-up format in it")
    check("<" not in OPEN_RULES["sa"] and p.count("<answer>") == 1,
          "sa: the only <answer> in its prompt is the answer tag of the format")
    check(r["followups"] == 2 and r["prediction"] == "Canada", "sa: two follow-up questions counted")
    _, r, _ = run("5c", [act("kb_chain", slots=CHAIN), "<answer>Canada</answer>"])
    check(r["plan_items"] == 0 and r["followups"] == 0, "other conditions record 0 plans, 0 follow-ups")

    print(f"\n{'all checks passed' if not fails else f'{len(fails)} check(s) FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
