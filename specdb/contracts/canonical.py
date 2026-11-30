"""Canonical form of a contract: same meaning -> same IR, whatever format the extractor wrote.

Every rewrite keeps the effect on every database:
- AND groups and OR groups are sorted sets (deduped)
- `c IN (a, b)` -> `c = a OR c = b`, up to MAX_OR_GROUPS; 1, 1.0 and '1' stay different
- BETWEEN -> two bounds; `c >= v AND c <= v` -> `c = v`
- SET order doesn't matter (assignments read the old row)

With a db, also: names in the schema's spelling, an explicit INSERT NULL dropped when it's the same as
leaving the column out, INSERT columns in schema order.

Idempotent.
"""
from __future__ import annotations

import json
from dataclasses import replace
from itertools import product
from typing import Any

from specdb.contracts import ir as IR


def _lit(v: Any) -> str:
    return json.dumps(v, sort_keys=True, default=str)


def _set(values: list) -> list:
    """List values as a set, deduplicated by their literal (1, 1.0 and True stay apart)."""
    seen: dict[str, Any] = {}
    for v in values:
        seen.setdefault(_lit(v), v)
    return [seen[k] for k in sorted(seen)]


def _key(c: IR.Cond) -> str:
    return json.dumps(IR._cond_to_dict(c), sort_keys=True, default=str)


def _plain(c: IR.Cond) -> bool:
    """A column-against-literal condition (no subquery on either side, no lookup)."""
    return (c.lhs is None and bool(c.column)
            and not isinstance(c.value, (IR.Lookup, IR.ScalarSubquery)))


class _Schema:
    """The schema-dependent rules, read through the dialect plug-in (none without a database)."""

    def __init__(self, db, dialect):
        from specdb.dialect.base import resolve
        self.db = db
        self.d = resolve(dialect, db)
        self._names: dict[str, tuple[str, dict[str, str]] | None] = {}

    def _of(self, table: str | None):
        if self.db is None or not table:
            return None
        k = self.d.identifier_key(table)
        if k not in self._names:
            self._names[k] = self.d.schema_names(self.db, table)
        return self._names[k]

    def table(self, table: str) -> str:
        n = self._of(table)
        return n[0] if n else table

    def column(self, table: str | None, column: str) -> str:
        n = self._of(table)
        if not n or not column:
            return column
        return n[1].get(self.d.identifier_key(column), column)

    def column_order(self, table: str) -> list[str] | None:
        n = self._of(table)
        return list(n[1].values()) if n else None

    def omitted_is_null(self, table: str) -> frozenset[str] | None:
        return self.d.omitted_is_null(self.db, table) if self.db is not None else None


class _Canon:
    def __init__(self, schema: _Schema):
        self.s = schema

    # ---------------------------------------------------------------- conditions
    def cond(self, c: IR.Cond, table: str) -> IR.Cond:
        """Names in the schema's spelling, subqueries in canonical form."""
        lhs = self.scalar(c.lhs, table) if c.lhs is not None else None
        value = self.scalar(c.value, table) if isinstance(c.value, IR.ScalarSubquery) else c.value
        return replace(c, column=self.s.column(table, c.column), lhs=lhs, value=value)

    def atoms(self, c: IR.Cond, table: str) -> list[list[IR.Cond]]:
        """One condition as alternatives, each a conjunction."""
        c = self.cond(c, table)
        if _plain(c) and c.op == "between" and isinstance(c.value, list) and len(c.value) == 2:
            lo, hi = c.value
            return [[IR.Cond(c.column, ">=", lo), IR.Cond(c.column, "<=", hi)]]
        if _plain(c) and c.op == "in" and isinstance(c.value, list) and c.value:
            return [[IR.Cond(c.column, "=", v)] for v in _set(c.value)]
        return [[c]]

    @staticmethod
    def group(conds: list[IR.Cond]) -> list[IR.Cond]:
        """A conjunction as a sorted set; `c >= v AND c <= v` is `c = v`."""
        seen: dict[str, IR.Cond] = {}
        for c in conds:
            seen.setdefault(_key(c), c)
        bounds: dict[tuple[str, str], list[str]] = {}
        for k, c in seen.items():
            if _plain(c) and c.op in (">=", "<="):
                bounds.setdefault((c.column, _lit(c.value)), []).append(k)
        for (col, _), ks in bounds.items():
            if len(ks) == 2:        # one >= and one <= (duplicates already merged)
                eq = IR.Cond(col, "=", seen[ks[0]].value)
                for k in ks:
                    del seen[k]
                seen.setdefault(_key(eq), eq)
        return [seen[k] for k in sorted(seen)]

    def flat(self, conds: list[IR.Cond], table: str) -> list[IR.Cond]:
        """A conjunction that has to stay one (a subquery's WHERE, or a selector too big to expand)."""
        out = []
        for c in conds:
            alts = self.atoms(c, table)
            if len(alts) == 1:
                out.extend(alts[0])
            else:
                c = self.cond(c, table)
                vals = _set(c.value)
                out.append(IR.Cond(c.column, "=", vals[0]) if len(vals) == 1 else replace(c, value=vals))
        return self.group(out)

    def groups(self, dnf: list[list[IR.Cond]], table: str) -> list[list[IR.Cond]]:
        """The OR groups. IN lists expand only if the whole selector stays within MAX_OR_GROUPS --
        decided for the whole selector, so the written order doesn't change the result."""
        alts = [[self.atoms(c, table) for c in g] for g in dnf]
        total = 0
        for g in alts:
            n = 1
            for a in g:
                n *= len(a)
            total += n
        out: list[list[IR.Cond]] = []
        for g, ga in zip(dnf, alts):
            if total <= IR.MAX_OR_GROUPS:
                for choice in product(*ga):
                    out.append(self.group([c for conj in choice for c in conj]))
            else:
                out.append(self.flat(g, table))
        uniq: dict[str, list[IR.Cond]] = {}
        for g in out:
            uniq.setdefault(json.dumps([_key(c) for c in g]), g)
        return [uniq[k] for k in sorted(uniq)]

    # ---------------------------------------------------------------- subqueries
    def links(self, links: list[list[str]], inner: str, outer: str | None) -> list[list[str]]:
        return [[self.s.column(inner, a), self.s.column(outer, b)] for a, b in links]

    def scalar(self, q: IR.ScalarSubquery, outer: str | None = None) -> IR.ScalarSubquery:
        t = q.sub_table
        return replace(q, sub_table=self.s.table(t),
                       sub_column=q.sub_column if q.sub_column == "*" else self.s.column(t, q.sub_column),
                       sub_where=self.flat(q.sub_where, t), links=self.links(q.links, t, outer))

    def subquery(self, q: IR.SubqueryCond | None, table: str) -> IR.SubqueryCond | None:
        if q is None:
            return None
        t = q.sub_table
        return replace(q, column=self.s.column(table, q.column), sub_table=self.s.table(t),
                       sub_column=q.sub_column if q.sub_column == "*" else self.s.column(t, q.sub_column),
                       sub_where=self.flat(q.sub_where, t), links=self.links(q.links, t, table))

    # ---------------------------------------------------------------- values
    def value(self, e, table: str):
        if not isinstance(e, IR.ValueExpr):
            return e        # Lookup keys are already canonical
        return replace(e, column=self.s.column(table, e.column) if e.column else e.column,
                       subquery=self.scalar(e.subquery, table) if e.subquery is not None else None)

    def assignments(self, assigns: list[IR.Assign], table: str) -> list[IR.Assign]:
        out = [IR.Assign(self.s.column(table, a.column), self.value(a.expr, table)) for a in assigns]
        cols = [a.column for a in out]
        if len(set(cols)) != len(cols):
            return out      # column assigned twice: order matters, don't sort
        return sorted(out, key=lambda a: a.column)

    def rows(self, rows: list[dict[str, Any]], table: str) -> list[dict[str, Any]]:
        omittable = self.s.omitted_is_null(table) or frozenset()
        key = self.s.d.identifier_key
        order = self.s.column_order(table)
        rank = {key(c): i for i, c in enumerate(order)} if order else {}
        out = []
        for r in rows:
            named = {self.s.column(table, c): v for c, v in r.items()}
            kept = {c: v for c, v in named.items() if not (v is None and key(c) in omittable)}
            kept = kept or named        # all-NULL row keeps its columns (a row needs one)
            if rank:
                kept = dict(sorted(kept.items(), key=lambda kv: (rank.get(key(kv[0]), len(rank)), kv[0])))
            out.append(kept)
        return out

    # ---------------------------------------------------------------- statements
    def statement(self, c):
        t = c.table
        if isinstance(c, IR.InsertIR):
            return replace(c, table=self.s.table(t), rows=self.rows(c.rows, t))
        if isinstance(c, IR.UpdateIR):
            return replace(c, table=self.s.table(t), assignments=self.assignments(c.assignments, t),
                           where_dnf=self.groups(c.where_dnf, t), subquery=self.subquery(c.subquery, t))
        if isinstance(c, IR.DeleteIR):
            return replace(c, table=self.s.table(t), where_dnf=self.groups(c.where_dnf, t),
                           subquery=self.subquery(c.subquery, t))
        if isinstance(c, IR.CopyIR):
            src = c.source
            return replace(c, table=self.s.table(t), source=self.s.table(src),
                           columns=[self.s.column(t, x) for x in c.columns],
                           values=[self.value(v, src) for v in c.values],
                           where_dnf=self.groups(c.where_dnf, src), subquery=self.subquery(c.subquery, src))
        raise TypeError(f"not a contract statement: {type(c).__name__}")


def canonical(contract, db=None, dialect=None):
    """Canonical form of one contract. `db` turns on the schema rules."""
    return _Canon(_Schema(db, dialect)).statement(contract)
