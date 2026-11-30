"""SQL text helpers: statement splitting, literals, tables, and the WHERE of a write.
"""
from __future__ import annotations

import re
import sqlite3

import sqlglot
import sqlglot.expressions as exp

# errors candidate/reference SQL raises as a data outcome, not a bug: SQLite rejects it (incl. the budget's
# `interrupted`) or sqlglot can't tokenize/parse it
SQL_ERRORS = (sqlite3.Error, sqlglot.ParseError, sqlglot.TokenError)


# ------------------------------------------------------------------ SQL helpers

def split_statements(sql: str) -> list[str]:
    """Split a ';'-separated script into statements (sqlglot-aware, text fallback)."""
    try:
        out = [e.sql(dialect="sqlite") for e in sqlglot.parse(sql, read="sqlite") if e is not None]
        if out:
            return out
    except (sqlglot.ParseError, sqlglot.TokenError):
        pass
    return [s.strip() for s in sql.split(";") if s.strip()]


def literals(sql: str) -> list[str]:
    """String and numeric literals of a statement (sqlglot; regex fallback)."""
    try:
        node = sqlglot.parse_one(sql, read="sqlite")
        return [str(l.this) for l in node.find_all(exp.Literal)]
    except (sqlglot.ParseError, sqlglot.TokenError):
        return [a or b for a, b in re.findall(r"'((?:[^']|'')*)'|(?<![\w.])(-?\d+(?:\.\d+)?)", sql)]


def statement_tables(sql: str) -> set[str]:
    try:
        node = sqlglot.parse_one(sql, read="sqlite")
        return {t.name for t in node.find_all(exp.Table) if t.name}
    except (sqlglot.ParseError, sqlglot.TokenError):
        return set()


def where_sql(stmt: str) -> tuple[str | None, str | None]:
    """(target table, WHERE text) of an UPDATE/DELETE, else (None, None)."""
    try:
        t = sqlglot.parse_one(stmt, read="sqlite")
    except (sqlglot.ParseError, sqlglot.TokenError):
        return None, None
    if isinstance(t, (exp.Update, exp.Delete)):
        tt = t.args.get("this")
        w = t.args.get("where")
        return (tt.name if isinstance(tt, exp.Table) else None,
                w.this.sql(dialect="sqlite") if isinstance(w, exp.Where) else None)
    return None, None


