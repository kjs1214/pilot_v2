"""Published methods run in our environment, as baselines (scripts/baselines.sh).

The methods' own code is used, unchanged, from a clone at a pinned commit (scripts/baselines_fetch.sh).
None of it is copied into this repository: MIGRES, GoG and DoM publish no license. What lives here is
the adapter layer that connects their code to our environment from the outside:

  questions   each model's held-out questions (runs/<model>-w18/trainkb/heldout_verify.json), the same
              train-only KB and the same wiki-18 corpus as conditions 2r / 4u / 4p
  model       every OpenAI client the methods create is pointed at our vLLM server (llm_patch.py)
  search      E5 over wiki-18, the retriever of every other run (Search-R1, MIGRES, DoM's Wikipedia step)
  KB          a Freebase-style view of the train-only KB (kb_api.py) behind the methods' own KG functions

  sr1.py      Search-R1: the released checkpoint, and its inference loop with each of our models
  migres.py   MIGRES (missing-information-guided retrieval), as released, and with the KB as known information
  gog.py      GoG (Generate-on-Graph: KG search + triples generated from the model's own knowledge)
  dom.py      DoM (KG agent + Wikipedia agent + judge, AAAI 2026), Hybrid mode
"""
