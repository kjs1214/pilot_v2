"""Search-R1's answer scoring, so that our numbers can be read next to that line of work.

normalize_answer, em_check and subem_check are copied unchanged from
https://github.com/PeterGriffinJin/Search-R1/blob/main/verl/utils/reward_score/qa_em.py
(Copyright 2024 Bytedance Ltd. and/or its affiliates, Apache License 2.0).

Search-R1 scores against FlashRAG's `golden_answers`: the dataset answer plus its aliases.
"""
from __future__ import annotations

import re
import string


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer == normalized_prediction:
            score = 1
            break
    return score


def subem_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer in normalized_prediction:
            score = 1
            break
    return score


_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def last_answer(text: str | None):
    """The last closed <answer>...</answer>, or None.

    Search-R1's extract_solution does the same over prompt + output and therefore asks for two
    matches (its prompt holds an example answer tag). Here only the model's own message is scanned.
    """
    found = _ANSWER.findall(text or "")
    return found[-1].strip() if found else None
