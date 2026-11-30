"""Sampled copy of the database for the execution check.

A deployed check won't copy and scan the production DB per request, so `sampled_db` builds a sample per pair,
from the statements alone (same for contract and candidate):

- tables: the ones the statements reference, their FK parents (transitively) and tables their triggers name;
  exact DDL, indexes and triggers
- rows (stored rowids kept, so a scan meets them in stored order): the first HEAD rows; for each two
  statements on a table, rows where their WHEREs disagree; rows each statement's and subquery's WHERE reads
  (each up to `rows`); a fixed pseudo-random fill up to `rows`; then closed under FKs

Instance synthesis adds its boundary/NULL rows on top. A difference only in rows outside the sample is
missed -- the price of the realistic setting. Labels are never computed on a sample.
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

import sqlglot
import sqlglot.expressions as exp

ROWS = 200          # rows per table drawn from the stored database (before the FK closure)
HEAD = 20           # the first rows in stored order, always kept (the instance builder's template rows)
_FK_PASSES = 4


def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _reads(statements: list[str]) -> list[tuple[str, str]]:
    """(table, WHERE sql) for each statement's own WHERE and each single-table subquery's WHERE."""
    out = []
    for s in statements:
        try:
            tree = sqlglot.parse_one(s, read="sqlite")
        except (sqlglot.ParseError, sqlglot.TokenError):
            continue
        if isinstance(tree, (exp.Update, exp.Delete)) and isinstance(tree.this, exp.Table):
            w = tree.args.get("where")
            if isinstance(w, exp.Where):
                out.append((tree.this.name, w.this.sql(dialect="sqlite")))
        for sel in tree.find_all(exp.Select):
            frm = sel.args.get("from")
            tabs = list(frm.find_all(exp.Table)) if frm is not None else []
            w = sel.args.get("where")
            if len(tabs) == 1 and not sel.args.get("joins") and isinstance(w, exp.Where):
                # an unqualified, uncorrelated subquery WHERE runs on its own table
                out.append((tabs[0].name, w.this.sql(dialect="sqlite")))
    return out


def _tables(con: sqlite3.Connection, statements: list[str]) -> list[str]:
    names = {r[0].lower(): r[0] for r in con.execute(
        "SELECT name FROM src.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    want = set()
    for s in statements:
        try:
            tree = sqlglot.parse_one(s, read="sqlite")
        except (sqlglot.ParseError, sqlglot.TokenError):
            continue
        want |= {t.name.lower() for t in tree.find_all(exp.Table) if t.name.lower() in names}
    changed = True
    while changed:                      # FK parents and trigger-named tables, transitively
        changed = False
        for t in list(want):
            for r in con.execute(f"PRAGMA src.foreign_key_list({_q(names[t])})"):
                p = str(r[2]).lower()
                if p in names and p not in want:
                    want.add(p)
                    changed = True
            for (sql,) in con.execute("SELECT sql FROM src.sqlite_master WHERE type='trigger' AND lower(tbl_name)=?", (t,)):
                for n in names:
                    if n not in want and re.search(rf"\b{re.escape(n)}\b", sql or "", re.I):
                        want.add(n)
                        changed = True
    return sorted(names[t] for t in want)


def sampled_db(db, statements: list[str], dest: Path, rows: int = ROWS) -> Path:
    """A sampled copy of `db` for these statements at `dest` (see the module docstring)."""
    dest = Path(dest)
    with closing(sqlite3.connect(f"file:{dest}", uri=True)) as con:
        con.execute("ATTACH DATABASE ? AS src", (f"file:{db}?mode=ro",))
        tables = _tables(con, statements)
        reads = _reads(statements)
        for t in tables:
            (ddl,) = con.execute("SELECT sql FROM src.sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
            con.execute(ddl)
            has_rowid = not re.search(r"WITHOUT\s+ROWID", ddl or "", re.I)
            cols = ", ".join(_q(r[1]) for r in con.execute(f"PRAGMA src.table_xinfo({_q(t)})") if r[6] in (0, 1))
            if has_rowid:
                # keep stored rowids so a scan meets sampled rows in stored order (the instance builder
                # clones the first row it meets)
                pick = [f"SELECT rowid FROM src.{_q(t)} ORDER BY rowid LIMIT {HEAD}"]
                mine = [w for tab, w in reads if tab.lower() == t.lower()]
                # rows where two WHEREs disagree first (one holds, the other doesn't, NULL included), then
                # each WHERE's own rows
                for i, a in enumerate(mine):
                    for b in mine[i + 1:]:
                        if a != b:
                            pick.append(f"SELECT rowid FROM src.{_q(t)} WHERE ({a}) IS TRUE AND ({b}) IS NOT TRUE LIMIT {rows}")
                            pick.append(f"SELECT rowid FROM src.{_q(t)} WHERE ({b}) IS TRUE AND ({a}) IS NOT TRUE LIMIT {rows}")
                for w in mine:
                    pick.append(f"SELECT rowid FROM src.{_q(t)} WHERE {w} LIMIT {rows}")
                chosen: set = set()
                for q in pick:
                    try:
                        chosen |= {r[0] for r in con.execute(q)}
                    except sqlite3.Error:
                        pass            # a WHERE that can't run alone (correlated): the fill covers it
                if len(chosen) < rows:      # a fixed pseudo-random fill up to `rows`
                    for (x,) in con.execute(f"SELECT rowid FROM src.{_q(t)} "
                                            f"ORDER BY ((rowid * 1103515245 + 12345) % 2147483648)"):
                        if len(chosen) >= rows:
                            break
                        chosen.add(x)
                con.execute("CREATE TEMP TABLE IF NOT EXISTS _pick (r INTEGER PRIMARY KEY)")
                con.execute("DELETE FROM temp._pick")
                con.executemany("INSERT OR IGNORE INTO temp._pick VALUES (?)", [(x,) for x in chosen])
                con.execute(f"INSERT OR IGNORE INTO {_q(t)} (rowid, {cols}) SELECT rowid, {cols} FROM src.{_q(t)} "
                            f"WHERE rowid IN (SELECT r FROM temp._pick) ORDER BY rowid")
            else:
                for tab, where in reads:
                    if tab.lower() == t.lower():
                        try:
                            con.execute(f"INSERT OR IGNORE INTO {_q(t)} SELECT * FROM src.{_q(t)} WHERE {where} LIMIT {rows}")
                        except sqlite3.Error:
                            pass
                n = con.execute(f"SELECT COUNT(*) FROM {_q(t)}").fetchone()[0]
                if n < rows:
                    con.execute(f"INSERT OR IGNORE INTO {_q(t)} SELECT * FROM src.{_q(t)} LIMIT {rows - n}")
        by_key = {t.lower(): t for t in tables}
        for _ in range(_FK_PASSES):     # referenced parent rows
            added = 0
            for t in tables:
                for r in con.execute(f"PRAGMA src.foreign_key_list({_q(t)})").fetchall():
                    parent, child_col, parent_col = by_key.get(str(r[2]).lower()), r[3], r[4]
                    if parent is None or parent_col is None:
                        continue
                    before = con.total_changes
                    pcols = ", ".join(_q(x[1]) for x in con.execute(f"PRAGMA src.table_xinfo({_q(parent)})") if x[6] in (0, 1))
                    keep_rowid = not re.search(r"WITHOUT\s+ROWID", con.execute(
                        "SELECT sql FROM src.sqlite_master WHERE type='table' AND name=?", (parent,)).fetchone()[0] or "", re.I)
                    sel = f"(rowid, {pcols}) SELECT rowid, {pcols}" if keep_rowid else "SELECT *"
                    try:
                        con.execute(f"INSERT OR IGNORE INTO {_q(parent)} {sel} FROM src.{_q(parent)} "
                                    f"WHERE {_q(parent_col)} IN (SELECT {_q(child_col)} FROM {_q(t)})")
                    except sqlite3.Error:
                        continue
                    added += con.total_changes - before
            if not added:
                break
        for (sql,) in con.execute("SELECT sql FROM src.sqlite_master WHERE type IN ('index', 'trigger') "
                                  "AND sql IS NOT NULL AND tbl_name IN (%s)" % ",".join("?" * len(tables)),
                                  tables).fetchall():
            try:
                con.execute(sql)
            except sqlite3.Error:
                pass                    # can't happen for a subset of the stored rows; just in case
        con.commit()
        con.execute("DETACH DATABASE src")
    return dest
