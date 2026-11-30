"""Anchors: values a request states outright -- quoted strings, numbers, Capitalized Names.

Shallow on purpose: looks at the request text only.
"""

from __future__ import annotations

import re

# 'single', "double", `back` quoted spans. A ' right after a word is an apostrophe, not an opener, and
# kinds are kept apart so a possessive can't pair with a later real quote.
_QUOTED = re.compile(
    r"(?<!\w)'([^'\n]{1,64})'(?!\w)|\"([^\"\n]{1,64})\"|`([^`\n]{1,64})`"
)
# standalone numbers, not inside identifiers
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])")
# Capitalized multiword names ('Ben Jones', 'New York')
_ENTITY = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b")

_STOP = {
    "update", "set", "delete", "insert", "remove", "add", "the", "a", "an",
    "for", "all", "where", "to", "of", "in", "and", "or", "with", "from",
    "change", "on", "by",
}


def quoted_spans(nl: str) -> list[str]:
    return [next(g for g in m.groups() if g is not None)
            for m in _QUOTED.finditer(nl or "")]


def numbers(nl: str) -> list[str]:
    return [m.group(1) for m in _NUMBER.finditer(nl or "")]


def entities(nl: str) -> list[str]:
    out = []
    for m in _ENTITY.finditer(nl or ""):
        s = m.group(1)
        if s.lower() in _STOP or len(s) < 2:
            continue
        out.append(s)
    return out


def anchor_values(nl: str) -> set[str]:
    """Lowercased anchors of `nl`. A name also adds its words, so 'Jerome Covin' still matches
    when first and last name are separate columns."""
    vals: set[str] = set()
    for s in quoted_spans(nl):
        vals.add(s.lower().strip())
        for w in s.split():
            if len(w) >= 2:
                vals.add(w.lower().strip())
    for n in numbers(nl):
        vals.add(n.lower())
        # '5' and '5.0' both anchor
        if n.endswith(".0"):
            vals.add(n[:-2])
    for e in entities(nl):
        vals.add(e.lower())
        for w in e.split():
            if w.lower() not in _STOP and len(w) >= 2:
                vals.add(w.lower())
    return {v for v in vals if v}


def is_anchored(value: str | int | float, nl: str) -> bool:
    """Does `nl` state `value`? '5' and '5.0' count as the same."""
    v = str(value).lower().strip()
    if not v:
        return False
    anchors = anchor_values(nl)
    if v in anchors:
        return True
    if v.endswith(".0") and v[:-2] in anchors:
        return True
    return False
