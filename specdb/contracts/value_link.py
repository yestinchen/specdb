"""Value linking: DB cell values the request mentions, with their stored spelling and the row's PK,
so a named entity resolves to what's actually stored. Read-only, capped, deterministic.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

# text-ish declared types; "" too since untyped columns still hold strings
_TEXT_AFFINITY = ("TEXT", "VARCHAR", "CHAR", "CLOB", "NVARCHAR", "NCHAR", "")

_MIN_LEN = 3          # 1-2 char codes ('IT', 'AS') collide with common words
_MAX_LEN = 80         # longer cells are descriptions, skip
_PER_COL = 3          # max anchors per column; a flood means spurious matches

# extended linking looks for request n-grams inside stored values; n-grams of only these words match
# everywhere, skip them
_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "with", "all",
    "any", "set", "update", "delete", "change", "rows", "row", "where", "from",
    "table", "value", "values"})

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _matches(value_low: str, nll: str) -> bool:
    """Whole-token match, so 'IT' doesn't hit 'capital' and 'mar' doesn't hit 'mark'."""
    return re.search(r"(?<![a-z0-9])" + re.escape(value_low) + r"(?![a-z0-9])",
                     nll) is not None


def _reverse_regex(nll: str):
    """One regex of the request's 2-3 word n-grams (>= 7 chars, a word of >= 4, not all stopwords),
    to look for inside stored values. None if nothing qualifies."""
    words = re.findall(r"[a-z0-9]+", nll)
    pats: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for n in (2, 3):
        for i in range(len(words) - n + 1):
            ng = tuple(words[i:i + n])
            if ng in seen:
                continue
            seen.add(ng)
            if sum(len(w) for w in ng) < 7:
                continue
            if not any(len(w) >= 4 for w in ng):
                continue
            if all(w in _STOPWORDS for w in ng):
                continue
            # any separator, so 'fairy bridge' matches 'Xian Ren Qiao (Fairy Bridge)'
            body = r"[^a-z0-9]+".join(re.escape(w) for w in ng)
            pats.append(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])")
    if not pats:
        return None
    return re.compile("|".join(pats))


def _date_extension(vs: str, dates: list[str]) -> bool:
    """Bare date in the request that a stored timestamp extends: '2017-07-09' -> '2017-07-09 10:04:13'."""
    return any(vs.startswith(d) and len(vs) > len(d) for d in dates)


def _tables(con: sqlite3.Connection) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL")]


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def link_values(nl: str, db_path: str | Path, *, per_col: int = 400,
                max_anchors: int = 24, max_pk_rows: int = 3,
                extended: bool = False) -> str:
    """Value-link block for the extractor prompt, or "" if nothing matched.

    A cell matches if its lowercased value appears in the lowercased request as whole tokens (catches
    'iPhone 5s' vs a stored 'IPhone 5s'). Each hit lists the stored value and, if the column isn't the
    key, the PK of the matching rows.

    `extended=True` also matches the other way: a bare date a stored timestamp extends, or a request
    n-gram inside a longer value. These rank below exact hits and obey the same caps."""
    nll = (nl or "").lower()
    if not nll.strip():
        return ""
    dates = list(dict.fromkeys(_DATE_RE.findall(nll))) if extended else []
    rev_re = _reverse_regex(nll) if extended else None
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.text_factory = str

    # (is_exact, value_len, table, column, value) hits; prefer exact (value in request), then longest,
    # so a real entity beats an incidental code
    hits: list[tuple[bool, int, str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    try:
        for t in _tables(con):
            cols = con.execute(f"PRAGMA table_info({_quote(t)})").fetchall()
            for c in cols:
                col, decl = c[1], (c[2] or "").upper()
                if not any(decl.startswith(a) for a in _TEXT_AFFINITY):
                    continue
                vals = con.execute(
                    f"SELECT DISTINCT {_quote(col)} FROM {_quote(t)} "
                    f"WHERE {_quote(col)} IS NOT NULL LIMIT {per_col}").fetchall()
                n_col = 0
                for (v,) in vals:
                    if not isinstance(v, str):
                        continue
                    vs = v.strip()
                    if not (_MIN_LEN <= len(vs) <= _MAX_LEN):
                        continue
                    vslow = vs.lower()
                    if _matches(vslow, nll):
                        is_exact = True
                    elif extended and (_date_extension(vs, dates)
                                       or (rev_re is not None
                                           and rev_re.search(vslow))):
                        is_exact = False
                    else:
                        continue
                    akey = (t, col, vs)
                    if akey in seen:
                        continue
                    seen.add(akey)
                    hits.append((is_exact, len(vs), t, col, vs))
                    n_col += 1
                    if n_col >= _PER_COL:
                        break
    finally:
        pass

    hits.sort(key=lambda h: (0 if h[0] else 1, -h[1]))
    anchors: list[str] = []
    try:
        pk_cache: dict[str, list[str]] = {}
        for _ex, _, t, col, vs in hits[:max_anchors]:
            if t not in pk_cache:
                info = con.execute(f"PRAGMA table_info({_quote(t)})").fetchall()
                pk_cache[t] = [c[1] for c in info if c[5]]
            pk = pk_cache[t]
            line = f"{t}.{col} = {vs!r}"
            if pk and pk != [col]:
                rows = con.execute(
                    f"SELECT {', '.join(_quote(p) for p in pk)} "
                    f"FROM {_quote(t)} WHERE {_quote(col)} = ? "
                    f"LIMIT {max_pk_rows}", (vs,)).fetchall()
                if rows:
                    keyinfo = "; ".join(
                        "(" + ", ".join(f"{p}={val!r}" for p, val in zip(pk, row)) + ")"
                        for row in rows)
                    line += f"  [key: {keyinfo}]"
            anchors.append(line)
    finally:
        con.close()

    if not anchors:
        return ""
    return ("Matched database values (use the exact stored value and casing; when "
            "the request names an entity, filter by the listed key):\n"
            + "\n".join("  " + a for a in anchors))
