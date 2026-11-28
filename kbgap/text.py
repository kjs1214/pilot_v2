"""Normalization, date handling and answer scoring."""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}
MONTH_NAMES = {v: k for k, v in MONTHS.items()}
_PUNCT = set(string.punctuation)


def norm(s: str | None) -> str:
    """Case-fold, unify quotes/spaces. Used for all string matching."""
    s = unicodedata.normalize("NFKC", s or "").casefold()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_paren(s: str) -> str:
    """'Polish-Russian War (film)' -> 'Polish-Russian War'."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()


def parse_date(s: str | None):
    """Return (year, month, day) for '22 December 1971' / 'December 22, 1971' / '1971-12-22'."""
    t = norm(s).rstrip(".")
    m = re.match(r"^(\d{1,2}) ([a-z]+),? (\d{1,4})$", t)
    if m and m.group(2) in MONTHS:
        return int(m.group(3)), MONTHS[m.group(2)], int(m.group(1))
    m = re.match(r"^([a-z]+) (\d{1,2}),? (\d{1,4})$", t)
    if m and m.group(1) in MONTHS:
        return int(m.group(3)), MONTHS[m.group(1)], int(m.group(2))
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", t)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return None


def surface_forms(s: str) -> set[str]:
    """Normalized forms under which a value may appear inside a passage."""
    base = norm(s)
    out = {base, strip_paren(base)}
    d = parse_date(s)
    if d:
        y, mo, da = d
        mn = MONTH_NAMES.get(mo)
        if mn:
            out |= {f"{da} {mn} {y}", f"{mn} {da}, {y}", f"{mn} {da} {y}", f"{mn} {da},{y}"}
    return {o for o in out if o}


def normalize_answer(s: str | None) -> str:
    """SQuAD-style normalization; dates are mapped to YYYY-MM-DD first."""
    d = parse_date(s)
    if d:
        return f"{d[0]:04d}-{d[1]:02d}-{d[2]:02d}"
    s = norm(s)
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if parse_date(pred) or parse_date(gold):
        return float(p == g)
    pt, gt = p.split(), g.split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def contains_match(pred: str, gold: str) -> float:
    """Lenient: gold (any surface form) appears inside the prediction."""
    if exact_match(pred, gold):
        return 1.0
    p = f" {norm(pred)} "
    for form in surface_forms(gold):
        if len(form) >= 2 and f" {form} " in p.replace(",", " , ").replace(".", " . "):
            return 1.0
        if len(form) >= 4 and form in p:
            return 1.0
    return 0.0


def is_unknown(pred: str | None) -> bool:
    return normalize_answer(pred) in {"", "unknown", "none", "not found", "cannot determine"}
