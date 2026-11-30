"""Drop made-up INSERT columns from an extracted contract.

Extractors like to fill every column of the table, inventing values the request never mentions, and
then a correct candidate doesn't match. A column stays only if the request states its value (anchor
test, or the value shows up as a whole phrase). Values are never added or changed.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from specdb.contracts import anchors as A  # noqa: E402


def _norm(s: str, casefold: bool) -> str:
    """NFKC, casefold (when `casefold`), whitespace collapsed."""
    t = unicodedata.normalize("NFKC", s)
    return " ".join((t.casefold() if casefold else t).split())


def stated(value: Any, nl: str, phrase_match: bool = True, casefold: bool = False) -> bool:
    """Does the request state `value`? Anchor test, or the normalized value appears as a whole phrase
    (under 2 chars: anchor test only). `phrase_match=False`: anchor test only.

    Case-sensitive by default: with casefolding "a new singer" matched a placeholder "New Singer"."""
    if A.is_anchored(value, nl):
        return True
    if not phrase_match:
        return False
    v = _norm(str(value), casefold)
    if len(v) < 2:
        return False
    return re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", _norm(nl or "", casefold)) is not None


def _pk_info(ir_dict: dict, db: str | None) -> tuple[str, bool] | None:
    """(name, is_rowid_alias) of a single-column PK, else None. A single INTEGER PRIMARY KEY is
    SQLite's rowid alias: the engine assigns it if the INSERT leaves it out."""
    if not db:
        return None
    import sqlite3
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    pk = [(r[1], str(r[2] or "").strip().upper() == "INTEGER")
          for r in con.execute(f'PRAGMA table_info("{ir_dict.get("table")}")') if r[5]]
    con.close()
    return pk[0] if len(pk) == 1 else None


def ground_insert(ir_dict: dict, nl: str, db: str | None,
                  drop_autopk: bool = False, phrase_match: bool = True) -> dict:
    """Returns {"new_ir", "changed"}; no-op unless it's an INSERT. The PK is kept, and a row that
    would end up (almost) empty is left as it was.

    `drop_autopk`: also drop a rowid-alias PK the request doesn't state. The engine would assign it, and
    a made-up one can collide with an existing row."""
    if not isinstance(ir_dict, dict) or ir_dict.get("op") != "insert":
        return {"new_ir": ir_dict, "changed": False}
    rows = ir_dict.get("rows") or []
    if not rows:
        return {"new_ir": ir_dict, "changed": False}
    pk_col, pk_auto = _pk_info(ir_dict, db) or (None, False)
    changed = False
    new_rows: list[dict[str, Any]] = []
    for row in rows:
        kept: dict[str, Any] = {}
        for col, val in row.items():
            if val is None:
                # explicit NULL; unstated columns are absent keys, not None
                kept[col] = None
                continue
            if isinstance(val, dict) and val.get("kind") == "lookup":
                # lookups are expressions, their value is never in the request
                kept[col] = val
                continue
            if col == pk_col:
                if drop_autopk and pk_auto and (val is None or not stated(val, nl, phrase_match)):
                    changed = True
                    continue
                kept[col] = val
                continue
            if stated(val, nl, phrase_match):
                kept[col] = val
            else:
                changed = True
        # don't leave a (near-)empty row: if only the PK is left, keep the original row. With the auto PK
        # dropped, one column is a fine INSERT, so only an empty row reverts.
        floor = 1 if (drop_autopk and pk_auto) else 2
        if len(kept) < floor:
            new_rows.append(dict(row))
        else:
            new_rows.append(kept)
    out = dict(ir_dict)
    out["rows"] = new_rows
    return {"new_ir": out, "changed": changed}
