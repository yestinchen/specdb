"""The bounded check and the INSERT check.

- `bounded_faithful(db, intent_ir, cand_sql, k)`: UPDATE / DELETE outside the row-local fragment
  (subqueries, aggregates). Each involved table is k symbolic tuples, admissible (NOT NULL, unique keys,
  FKs); subqueries run on the shared pre-state with 3VL; transitions are compared per tuple. SAT = a real
  difference within k rows (witness); UNSAT = faithful up to the bound ("faithful_incomplete" if the bound
  doesn't cover the COUNT thresholds).
- `insert_payload_faithful(db, intent_ir, cand_sql)`: plain-VALUES INSERTs, via `ir_method.insert_verdict`
  (stored rows after conversion and defaults).

Both return None to abstain (outside the fragment, unknown columns, solver budget).

A scalar subquery matching several rows depends on scan order; equivalent subqueries (`_subq_key`) under the
same outer tuple share one choice variable so they compare consistently.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from pathlib import Path

import sqlglot
import sqlglot.expressions as exp
import os

import z3

from specdb.core.z3text import string_val

from specdb.dialect.base import identifier_key

from specdb.symbolic.solver import (
    Abstain, Col, StatementError, SymVerdict, _check, _num, _unify, same_value,
)
from specdb.symbolic.canonical import _canon_pred
from specdb.dialect.base import default_dialect, resolve


# ----------------------------------------------------------- table metadata


@dataclass
class TableMeta:
    name: str                       # lowercase
    shape: dict[str, Col]           # lowercase col -> Col
    order: list[str]                # declared column order (lowercase)
    uniques: list[list[str]]        # PK + UNIQUE index column sets (lowercase)
    defaults: dict[str, str]        # lowercase col -> DEFAULT literal SQL text
    ipk: str | None                 # INTEGER PRIMARY KEY column (rowid alias)
    # declared FKs [(child cols, parent table, parent cols)]; only used if FK admissibility is asked for
    fks: list = field(default_factory=list)
    # PK columns NOT NULL only by our model (not declared); relaxed if the instance holds a NULL key
    pk_forced: list = field(default_factory=list)
    # implicit rowid (no INTEGER PRIMARY KEY alias): `rowid` / `_rowid_` / `oid` is a hidden unique int
    rowid: bool = False
    # DDL has a COLLATE; string ordering stays undecided
    collate: bool = False
    # the key the DBMS assigns exceeds every key the table ever held (SQLite:
    # AUTOINCREMENT); set only for a caller that models INSERT key allocation
    autoincrement: bool = False


def load_table_meta(db: Path | str, table: str, dialect=None) -> TableMeta | None:
    """Shape + uniques + defaults + FKs from the catalog. None if unreachable / absent."""
    return resolve(dialect, db).load_table_meta(db, table)


def _fk_constraints(metas: dict, tables: dict, match=None) -> list[z3.BoolRef]:
    """FK admissibility: a present child with all-non-NULL FK columns references a present parent.

    Only for parents in the bounded model; parents of an unread table can always be added without
    changing either statement's effect. `match(child value, parent value)` replaces the same-value
    comparison for a caller that confirms its witnesses by execution (a dialect's key comparison across
    column types)."""
    match = match or _eq_vals
    out: list[z3.BoolRef] = []
    for name, m in metas.items():
        for ccols, ptab, pcols in m.fks:
            if ptab not in metas:
                continue
            pmeta = metas[ptab]
            if pcols is None:
                pcols = next((u for u in pmeta.uniques if len(u) == len(ccols)), None)
            if (pcols is None or len(pcols) != len(ccols)
                    or any(c not in m.shape for c in ccols)
                    or any(c not in pmeta.shape for c in pcols)):
                continue
            for r in tables[name]:
                refs = [z3.And(p.present, *[match(r.val[cc], p.val[pc])
                                            for cc, pc in zip(ccols, pcols)],
                               *[z3.Not(p.null[pc]) for pc in pcols])
                        for p in tables[ptab]]
                nonnull = z3.And(*[z3.Not(r.null[cc]) for cc in ccols])
                out.append(z3.Implies(z3.And(r.present, nonnull), z3.Or(*refs)))
    return out


# ------------------------------------------------------------ bounded rows


class BRow:
    """One symbolic tuple of a bounded table: present + (value, null) per column."""

    def __init__(self, meta: TableMeta, tag: str, dialect=None, exact=()):
        self.shape = meta.shape
        self.tag = tag
        self.present = z3.Bool(f"p_{tag}")
        self.val: dict[str, z3.ExprRef] = {}
        self.null: dict[str, z3.BoolRef] = {}
        self.constraints: list[z3.BoolRef] = []
        self.exact = set(exact)       # columns under the dialect's exact model
        # rowid names -> the key alias, or a hidden unique non-NULL int (`self.val["rowid"]`)
        self.rowid_col = meta.ipk if meta.ipk else ("rowid" if meta.rowid else None)
        if meta.rowid and "rowid" not in meta.shape:
            self.val["rowid"], self.null["rowid"] = z3.Int(f"v_{tag}_rowid"), z3.BoolVal(False)
        for lc, c in meta.shape.items():
            if lc in self.exact:
                v, n, cons = resolve(dialect).exact_var(tag, lc, c)
                self.val[lc], self.null[lc] = v, n
                self.constraints.extend(cons)
                if c.notnull:
                    self.constraints.append(z3.Not(n))
                continue
            if c.sort == "int":
                v: z3.ExprRef = z3.Int(f"v_{tag}_{lc}")
            elif c.sort == "real":
                v = z3.Real(f"v_{tag}_{lc}")
            elif c.sort == "bool":
                v = z3.Int(f"v_{tag}_{lc}")
                self.constraints.append(z3.Or(v == 0, v == 1))
            else:
                v = z3.String(f"v_{tag}_{lc}")
            n = z3.Bool(f"n_{tag}_{lc}")
            self.val[lc], self.null[lc] = v, n
            if c.notnull:
                self.constraints.append(z3.Not(n))

    def column(self, lc: str) -> tuple[z3.ExprRef, z3.BoolRef]:
        return self.val[lc], self.null[lc]


def _table_constraints(meta: TableMeta, rows: list[BRow]) -> list[z3.BoolRef]:
    """Per-row constraints + pairwise uniqueness. UNIQUE ignores NULLs, so a clash needs all key cols set."""
    out: list[z3.BoolRef] = []
    for r in rows:
        out.extend(r.constraints)
    if meta.rowid and "rowid" not in meta.shape:          # hidden rowid is unique
        for a, b in itertools.combinations(rows, 2):
            out.append(z3.Not(z3.And(a.present, b.present, a.val["rowid"] == b.val["rowid"])))
    for cols in meta.uniques:
        if any(lc not in meta.shape for lc in cols):
            continue
        for a, b in itertools.combinations(rows, 2):
            same = [z3.And(z3.Not(a.null[lc]), z3.Not(b.null[lc]),
                           _eq_vals(a.val[lc], b.val[lc]))
                    for lc in cols]
            out.append(z3.Not(z3.And(a.present, b.present, *same)))
    return out


def _eq_vals(x: z3.ExprRef, y: z3.ExprRef) -> z3.BoolRef:
    return same_value(x, y)


# ---------------------------------------------------------------- environment


@dataclass
class Env:
    """Bounded DB + scope stack for column resolution."""
    tables: dict[str, list[BRow]]                 # table name -> k rows
    meta: dict[str, TableMeta]
    scopes: list[list[tuple[str, BRow]]] = field(default_factory=list)
    aux: list[z3.BoolRef] = field(default_factory=list)
    memo: dict = field(default_factory=dict)
    # DISTINCT / GROUP BY under IN and EXISTS, sorted NULL placeholders
    extended: bool = False
    # COUNT comparisons in both statements whose threshold the bound can't reach; one fresh bool per
    # outer tuple, shared by both sides
    shared_atoms: set = field(default_factory=set)
    # per UPDATE ... FROM target: "every matching FROM combo gives the same SET values", to tell a real
    # difference from one that only comes from SQLite's arbitrary pick of the matching row
    determinism: list = field(default_factory=list)
    # dialect; columns under the exact value model (table -> names); conditions for that model to be
    # exact (a witness must meet them, a proof needn't)
    dialect: object = None
    exact: dict = field(default_factory=dict)
    exact_guards: list = field(default_factory=list)
    consts: tuple = ()                 # (is_string, text) of every literal in the statements
    dialect_state: dict = field(default_factory=dict)   # dialect's per-check scratch

    def __post_init__(self):
        self.dialect = resolve(self.dialect)

    def push(self, entries: list[tuple[str, BRow]]):
        self.scopes.append(entries)

    def pop(self):
        self.scopes.pop()

    def resolve(self, node: exp.Column) -> tuple[BRow, str]:
        """(row, column key) for a column ref, innermost scope first. Ambiguous / unknown -> abstain."""
        lc = identifier_key(node.name)
        qual = identifier_key(node.table) if node.table else None
        for scope in reversed(self.scopes):
            hits = [(alias, row) for alias, row in scope
                    if (qual is None or alias == qual) and lc in row.shape]
            if not hits and lc in self.dialect.rowid_names():
                hits = [(alias, row) for alias, row in scope
                        if (qual is None or alias == qual) and row.rowid_col]
                if len(hits) == 1:
                    return hits[0][1], hits[0][1].rowid_col
            if qual is not None and any(alias == qual for alias, _ in scope):
                # qualifier names a table in this scope, so it must bind here
                if len(hits) == 1:
                    return hits[0][1], lc
                raise Abstain(f"unknown column {node.sql()}")
            if len(hits) > 1:
                raise Abstain(f"ambiguous column {lc}")
            if len(hits) == 1:
                return hits[0][1], lc
        raise Abstain(f"unknown column {node.sql()}")

    def col_meta(self, node: exp.Column) -> Col | None:
        try:
            row, lc = self.resolve(node)
        except Abstain:
            return None
        if lc == "rowid" and lc not in row.shape and row.rowid_col == "rowid":
            return self.dialect.rowid_col()                 # hidden rowid
        return row.shape.get(lc)

    def scope_key(self) -> tuple:
        return tuple(row.tag for scope in self.scopes for _, row in scope)


def _norm_text(node: exp.Expression) -> str:
    """Identity key of a subexpression (default dialect's printer)."""
    return default_dialect().key_sql(node)


# -------------------------------------------------------------- FROM domains


_MAX_SUBQ_TABLES = 2


def _subq_sources(select: exp.Select) -> list[tuple[str, str]]:
    """[(alias, table)] of a subquery's FROM + inner joins; anything else abstains."""
    frm = select.args.get("from")
    if frm is None or not isinstance(frm.this, exp.Table):
        raise Abstain("subquery FROM is not a plain table")
    src = [(identifier_key(frm.this.alias_or_name), identifier_key(frm.this.name))]
    for j in select.args.get("joins") or []:
        if not isinstance(j.this, exp.Table):
            raise Abstain("join source is not a plain table")
        side = (j.side or "").upper()
        kind = (j.kind or "").upper()
        if side or kind not in ("", "INNER", "CROSS"):
            raise Abstain(f"non-inner join {side} {kind}")
        src.append((identifier_key(j.this.alias_or_name), identifier_key(j.this.name)))
    if len(src) > _MAX_SUBQ_TABLES:
        raise Abstain("subquery joins more than 2 tables")
    return src


def _subq_domain(select: exp.Select, env: Env,
                 allow: tuple[str, ...] = ()) -> list[tuple[z3.BoolRef, list]]:
    """The subquery's bounded scan: (match, scope_entries) per combo of one tuple per source table.

    match = all present AND the ON / WHERE T-bits. `allow`: clauses the caller handles; others abstain."""
    for arg in ("group", "having", "distinct", "offset", "windows", "qualify"):
        if select.args.get(arg) and arg not in allow:
            raise Abstain(f"subquery with {arg.upper()}")
    src = _subq_sources(select)
    for _, tab in src:
        if tab not in env.tables:
            raise Abstain(f"unknown table {tab}")
    conds = []
    for j in select.args.get("joins") or []:
        if j.args.get("on") is not None:
            conds.append(j.args["on"])
    if select.args.get("where") is not None:
        conds.append(select.args["where"].this)
    out: list[tuple[z3.BoolRef, list]] = []
    for combo in itertools.product(*(env.tables[tab] for _, tab in src)):
        entries = [(alias, row) for (alias, _), row in zip(src, combo)]
        env.push(entries)
        try:
            terms: list[z3.BoolRef] = [row.present for row in combo]
            for c in conds:
                t, _ = _b_pred(c, env)
                terms.append(t)
        finally:
            env.pop()
        out.append((z3.And(*terms), entries))
    return out


def _select_expr(select: exp.Select) -> exp.Expression:
    exprs = select.expressions
    if len(exprs) != 1:
        raise Abstain("subquery selecting more than one expression")
    e = exprs[0]
    return e.this if isinstance(e, exp.Alias) else e


# ------------------------------------------------------- subquery evaluation


def _eval_per_combo(select: exp.Select, env: Env, expr: exp.Expression,
                    hint: str) -> list[tuple[z3.BoolRef, z3.ExprRef, z3.BoolRef, list]]:
    """(match, value, null, scope_entries) per bounded scan combination."""
    out = []
    for m, entries in _subq_domain(select, env):
        env.push(entries)
        try:
            v, n = _b_scalar(expr, env, hint)
        finally:
            env.pop()
        out.append((m, v, n, entries))
    return out


def _order_key(select: exp.Select, env: Env, entries: list) -> tuple | None:
    """(value, null, desc) of the single ORDER BY key under `entries`, or None."""
    order = select.args.get("order")
    if order is None:
        return None
    keys = order.expressions
    if len(keys) != 1:
        raise Abstain("subquery with multiple ORDER BY keys")
    k = keys[0]
    desc = bool(k.args.get("desc"))
    env.push(entries)
    try:
        v, n = _b_scalar(k.this, env, "real")
    finally:
        env.pop()
    if v.sort() == z3.StringSort():
        raise Abstain("string ordering comparison")
    return v, n, desc


def _fold_choice(c: z3.ExprRef, items: list[tuple[z3.ExprRef, z3.BoolRef]],
                 ) -> tuple[z3.ExprRef, z3.BoolRef]:
    """value/null of the combo selected by choice index `c`."""
    vs = [v for v, _ in items]
    for i in range(1, len(vs)):
        vs[0], vs[i] = _unify(vs[0], vs[i])
    v_acc, n_acc = vs[-1], items[-1][1]
    for i in range(len(items) - 2, -1, -1):
        vi, v_acc = _unify(vs[i], v_acc)
        v_acc = z3.If(c == i, vi, v_acc)
        n_acc = z3.If(c == i, items[i][1], n_acc)
    return v_acc, n_acc


_choice_counter = itertools.count()


def _scalar_subquery(select: exp.Select, env: Env,
                     hint: str) -> tuple[z3.ExprRef, z3.BoolRef]:
    """Scalar subquery on the bounded pre-state: NULL if nothing matches; aggregates fold over the scan;
    else a memoized choice among matches (argmax / argmin under ORDER BY ... LIMIT 1)."""
    limit = select.args.get("limit")
    if limit is not None:
        le = limit.expression if hasattr(limit, "expression") else None
        if not (isinstance(le, exp.Literal) and le.this == "1"):
            raise Abstain("subquery LIMIT other than 1")
    if env.extended and select.args.get("group") is not None and limit is None:
        raise Abstain(NONDET_SCALAR_GROUP)
    if select.args.get("offset") is not None:
        raise Abstain("subquery with OFFSET")          # LIMIT 1 OFFSET n / LIMIT n, 1
    expr = _select_expr(select)
    if isinstance(expr, exp.AggFunc):
        return _aggregate(select, expr, env)
    if select.args.get("order") is not None and limit is None:
        # ORDER BY without LIMIT 1 is just scan order
        pass

    for arg in ("group", "having", "distinct", "windows", "qualify"):
        if select.args.get(arg):                          # choice path ignores these
            raise Abstain(f"scalar subquery with {arg.upper()}")
    key = ("scalar", _subq_key(select), env.scope_key())
    if key in env.memo:
        return env.memo[key]

    combos = _eval_per_combo(select, env, expr, hint)
    if not combos:
        raise Abstain("empty subquery scan")
    c = z3.Int(f"ch_{next(_choice_counter)}")
    any_match = z3.Or([m for m, _, _, _ in combos])
    env.aux.append(z3.Implies(any_match, z3.Or(
        [z3.And(c == i, m) for i, (m, _, _, _) in enumerate(combos)])))
    if select.args.get("order") is not None:
        # chosen tuple is the argmax (DESC) / argmin (ASC); NULL placement per dialect
        okeys = [_order_key(select, env, entries)
                 for _, _, _, entries in combos]
        kv = [(v, n) for v, n, _ in okeys]
        desc = okeys[0][2]
        cv, cn = _fold_choice(c, kv)
        low = env.dialect.nulls_smallest
        for i, (m, _, _, _) in enumerate(combos):
            vi, ni = kv[i]
            cvu, viu = _unify(cv, vi)
            if desc and low:        # chosen >= every match, NULL smallest
                ge = z3.Or(ni, z3.And(z3.Not(cn), cvu >= viu))
            elif desc:              # chosen >= every match, NULL largest
                ge = z3.Or(cn, z3.And(z3.Not(ni), cvu >= viu))
            elif low:               # chosen <= every match, NULL smallest
                ge = z3.Or(cn, z3.And(z3.Not(ni), cvu <= viu))
            else:                   # chosen <= every match, NULL largest
                ge = z3.Or(ni, z3.And(z3.Not(cn), cvu <= viu))
            env.aux.append(z3.Implies(z3.And(any_match, m), ge))
    v, n = _fold_choice(c, [(v, n) for _, v, n, _ in combos])
    res = (v, z3.Or(z3.Not(any_match), n))
    env.memo[key] = res
    return res


def _subq_key(select: exp.Select) -> tuple:
    """Identity of a scalar subquery, for sharing its choice variable.

    Equal keys -> same match set and values, so the DBMS's deterministic scan picks the same row: they
    must share. WHERE goes through `canonical._canon_pred` so `Theme = 'X'` and `Theme IN ('X')` unify."""
    src = tuple(_subq_sources(select))
    where = select.args.get("where")
    wk = repr(_canon_pred(where.this, None)) if where is not None else None
    joins_on = tuple(_norm_text(j.args["on"])
                     for j in select.args.get("joins") or []
                     if j.args.get("on") is not None)
    order = select.args.get("order")
    ok = _norm_text(order) if order is not None else None
    # every clause that can change the result is in the key
    rest = tuple(_norm_text(select.args[a]) if select.args.get(a) is not None else None
                 for a in ("limit", "offset", "group", "having", "distinct", "windows", "qualify"))
    return (src, wk, joins_on, _norm_text(_select_expr(select)), ok, rest)


def _aggregate(select: exp.Select, agg: exp.AggFunc,
               env: Env) -> tuple[z3.ExprRef, z3.BoolRef]:
    """COUNT / SUM / AVG / MIN / MAX over the bounded scan (no DISTINCT / GROUP BY)."""
    if agg.args.get("distinct") or (agg.this is not None and
                                    isinstance(agg.this, exp.Distinct)):
        raise Abstain("aggregate with DISTINCT")
    name = type(agg).__name__.lower()
    star = isinstance(agg.this, exp.Star)
    if name == "count" and star:
        combos = [(m, None, None) for m, _ in _subq_domain(select, env)]
        return z3.Sum([z3.If(m, z3.IntVal(1), z3.IntVal(0))
                       for m, _, _ in combos]), z3.BoolVal(False)
    arg = agg.this
    if arg is None:
        raise Abstain(f"aggregate {name} without argument")
    combos = _eval_per_combo(select, env, arg, "real")
    if not combos:
        raise Abstain("empty subquery scan")
    live = [z3.And(m, z3.Not(n)) for m, _, n, _ in combos]   # matched, non-NULL
    nonempty = z3.Or(live)
    if name == "count":
        return z3.Sum([z3.If(x, z3.IntVal(1), z3.IntVal(0))
                       for x in live]), z3.BoolVal(False)
    vals = [v for _, v, _, _ in combos]
    if any(v.sort() == z3.StringSort() for v in vals):
        raise Abstain(f"{name} over string values")
    for i in range(1, len(vals)):
        vals[0], vals[i] = _unify(vals[0], vals[i])
    zero = z3.IntVal(0) if vals[0].sort() == z3.IntSort() else z3.RealVal(0)
    if name in ("sum", "avg"):
        total = z3.Sum([z3.If(x, _unify(v, zero)[0], zero)
                        for x, v in zip(live, vals)])
        if name == "sum":
            return total, z3.Not(nonempty)
        cnt = z3.Sum([z3.If(x, z3.IntVal(1), z3.IntVal(0)) for x in live])
        tot = z3.ToReal(total) if total.sort() == z3.IntSort() else total
        return z3.If(cnt == 0, z3.RealVal(0), tot / z3.ToReal(cnt)), \
            z3.Not(nonempty)
    if name in ("min", "max"):
        w = z3.Const(f"agg_{next(_choice_counter)}", vals[0].sort())
        env.aux.append(z3.Implies(nonempty, z3.Or(
            [z3.And(x, w == v) for x, v in zip(live, vals)])))
        for x, v in zip(live, vals):
            env.aux.append(z3.Implies(
                x, w >= v if name == "max" else w <= v))
        return w, z3.Not(nonempty)
    raise Abstain(f"unsupported aggregate {name}")


def _strip_distinct(select: exp.Select) -> exp.Select:
    """DISTINCT cannot change IN membership or EXISTS non-emptiness."""
    if not select.args.get("distinct"):
        return select
    s = select.copy()
    s.set("distinct", None)
    return s


_AGG_TYPES = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)
# results that depend on SQLite's arbitrary row order
NONDET_BARE = "bare column in a grouped output (scan-order dependent)"
NONDET_SCALAR_GROUP = "scalar subquery with GROUP BY (scan-order dependent)"


def _same_key(a: tuple[z3.ExprRef, z3.BoolRef], b: tuple[z3.ExprRef, z3.BoolRef]) -> z3.BoolRef:
    """GROUP BY key equality: NULLs group together."""
    (va, na), (vb, nb) = a, b
    va, vb = _unify(va, vb)
    return z3.Or(z3.And(na, nb), z3.And(z3.Not(na), z3.Not(nb), va == vb))


def _grouped_rows(select: exp.Select, env: Env,
                  whole: bool = False) -> list[tuple[z3.BoolRef, list]]:
    """Output rows of `SELECT ... [GROUP BY] [HAVING]` on the bounded scan: (present_j, [(value, null)])
    per scan combo j (duplicates within a group don't matter for IN).

    - aggregates range over j's group (NULL keys group together)
    - outputs built only from GROUP BY columns are evaluated on j's tuples
    - a bare column next to exactly one MIN / MAX takes a row where the extreme is hit (SQLite's rule;
      ties modeled as a choice); any other bare column -> NONDET_BARE
    - present iff the combo matches and its group passes HAVING
    `whole`: aggregate without GROUP BY, so one output row, present even if nothing matches."""
    group = select.args.get("group")
    gexprs = list(group.expressions) if group is not None else []
    gtext = {_norm_text(g) for g in gexprs}
    gcols = {_norm_text(c) for g in gexprs for c in ([g] if isinstance(g, exp.Column) else g.find_all(exp.Column))}
    outs = [e.this if isinstance(e, exp.Alias) else e for e in select.expressions]
    for e in outs:
        if isinstance(e, exp.Star):
            raise Abstain("grouped subquery selecting *")
    domain = _subq_domain(select, env, allow=("group", "having"))
    if not domain:
        raise Abstain("empty subquery scan")
    n = len(domain)

    def at(j, fn):
        env.push(domain[j][1])
        try:
            return fn()
        finally:
            env.pop()

    keys = [at(j, lambda: [_b_scalar(g, env, "real") for g in gexprs]) for j in range(n)]
    same_cache: dict[int, list] = {}

    def same(j):
        if whole:
            return [domain[i][0] for i in range(n)]
        if j not in same_cache:
            same_cache[j] = [z3.And(domain[i][0], *[_same_key(keys[i][g], keys[j][g]) for g in range(len(gexprs))])
                             for i in range(n)]
        return same_cache[j]

    arg_cache: dict[str, list] = {}

    def arg_values(agg):
        """Per-combo (value, null) of an aggregate's argument; None for COUNT(*)."""
        if isinstance(agg, exp.Count) and (agg.this is None or isinstance(agg.this, exp.Star)):
            return None
        if agg.args.get("distinct") or isinstance(agg.this, exp.Distinct):
            raise Abstain("aggregate with DISTINCT")
        key = _norm_text(agg.this)
        if key not in arg_cache:
            arg_cache[key] = [at(i, lambda: _b_scalar(agg.this, env, "real")) for i in range(n)]
        return arg_cache[key]

    agg_cache: dict[tuple, tuple] = {}
    live_cache: dict[tuple, list] = {}

    def agg_value(agg, j):
        ck = (_norm_text(agg), j)
        if ck in agg_cache:
            return agg_cache[ck]
        sm = same(j)
        mj = z3.BoolVal(True) if whole else domain[j][0]
        name = type(agg).__name__.lower()
        av = arg_values(agg)
        if av is None:
            res = (z3.Sum([z3.If(x, z3.IntVal(1), z3.IntVal(0)) for x in sm]), z3.BoolVal(False))
            agg_cache[ck] = res
            return res
        live = [z3.And(sm[i], z3.Not(av[i][1])) for i in range(n)]
        live_cache[ck] = live
        vals = [v for v, _ in av]
        nonempty = z3.Or(live)
        if name == "count":
            res = (z3.Sum([z3.If(x, z3.IntVal(1), z3.IntVal(0)) for x in live]), z3.BoolVal(False))
        else:
            if any(v.sort() == z3.StringSort() for v in vals):
                raise Abstain(f"{name} over string values")
            for i in range(1, n):
                vals[0], vals[i] = _unify(vals[0], vals[i])
            if name in ("sum", "avg"):
                zero = z3.IntVal(0) if vals[0].sort() == z3.IntSort() else z3.RealVal(0)
                total = z3.Sum([z3.If(x, _unify(v, zero)[0], zero) for x, v in zip(live, vals)])
                if name == "sum":
                    res = (total, z3.Not(nonempty))
                else:
                    cnt = z3.Sum([z3.If(x, z3.IntVal(1), z3.IntVal(0)) for x in live])
                    tot = z3.ToReal(total) if total.sort() == z3.IntSort() else total
                    res = (z3.If(cnt == 0, z3.RealVal(0), tot / z3.ToReal(cnt)), z3.Not(nonempty))
            elif name in ("min", "max"):
                w = z3.Const(f"gagg_{next(_choice_counter)}", vals[0].sort())
                env.aux.append(z3.Implies(z3.And(mj, nonempty),
                                          z3.Or([z3.And(x, w == v) for x, v in zip(live, vals)])))
                for x, v in zip(live, vals):
                    env.aux.append(z3.Implies(z3.And(mj, x), w >= v if name == "max" else w <= v))
                res = (w, z3.Not(nonempty))
            else:
                raise Abstain(f"unsupported aggregate {name}")
        agg_cache[ck] = res
        return res

    def group_only(e) -> bool:
        if _norm_text(e) in gtext:
            return True
        cols = [e] if isinstance(e, exp.Column) else list(e.find_all(exp.Column))
        return all(_norm_text(c) in gcols for c in cols) and e.find(exp.AggFunc) is None

    def gscalar(node, j, hint="real"):
        if isinstance(node, exp.Paren):
            return gscalar(node.this, j, hint)
        if isinstance(node, _AGG_TYPES):
            return agg_value(node, j)
        if isinstance(node, exp.Literal):
            return env.dialect.literal(node, hint)
        if isinstance(node, exp.Null):
            return z3.IntVal(0), z3.BoolVal(True)
        if isinstance(node, exp.Neg):
            v, nn = gscalar(node.this, j, hint)
            return -v, nn
        if isinstance(node, (exp.Add, exp.Sub, exp.Mul)):
            va, na = gscalar(node.this, j, "num")
            vb, nb = gscalar(node.expression, j, "num")
            if va.sort() not in (z3.IntSort(), z3.RealSort()) or vb.sort() not in (z3.IntSort(), z3.RealSort()):
                raise Abstain("non-numeric arithmetic in HAVING")
            if va.sort() != vb.sort():
                va, vb = _num(va), _num(vb)
            env.dialect.check_arithmetic(va, vb)
            op = {exp.Add: lambda a, b: a + b, exp.Sub: lambda a, b: a - b, exp.Mul: lambda a, b: a * b}[type(node)]
            return op(va, vb), z3.Or(na, nb)
        if group_only(node):
            return at(j, lambda: _b_scalar(node, env, hint))
        raise Abstain("HAVING over a non-grouped, non-aggregate expression")

    cmps = {exp.EQ: lambda a, b: a == b, exp.NEQ: lambda a, b: a != b, exp.GT: lambda a, b: a > b,
            exp.GTE: lambda a, b: a >= b, exp.LT: lambda a, b: a < b, exp.LTE: lambda a, b: a <= b}

    def gpred(node, j):
        if isinstance(node, exp.Paren):
            return gpred(node.this, j)
        if isinstance(node, exp.And):
            t1, f1 = gpred(node.this, j)
            t2, f2 = gpred(node.expression, j)
            return z3.And(t1, t2), z3.Or(f1, f2)
        if isinstance(node, exp.Or):
            t1, f1 = gpred(node.this, j)
            t2, f2 = gpred(node.expression, j)
            return z3.Or(t1, t2), z3.And(f1, f2)
        if isinstance(node, exp.Not):
            t, f = gpred(node.this, j)
            return f, t
        if type(node) in cmps:
            va, na = gscalar(node.this, j)
            vb, nb = gscalar(node.expression, j)
            if va.sort() != vb.sort():
                if va.sort() in (z3.IntSort(), z3.RealSort()) and vb.sort() in (z3.IntSort(), z3.RealSort()):
                    va, vb = _num(va), _num(vb)
                else:
                    raise Abstain("sort mismatch in HAVING")
            if va.sort() == z3.StringSort() and type(node) not in (exp.EQ, exp.NEQ):
                raise Abstain("string ordering comparison")
            known = z3.And(z3.Not(na), z3.Not(nb))
            c = cmps[type(node)](va, vb)
            return z3.And(known, c), z3.And(known, z3.Not(c))
        raise Abstain(f"unsupported HAVING predicate {type(node).__name__}")

    having = select.args.get("having")
    extremes = [e for e in outs if isinstance(e, (exp.Min, exp.Max))]
    others = [e for e in outs if isinstance(e, _AGG_TYPES) and not isinstance(e, (exp.Min, exp.Max))]
    rows = []
    for j in (range(1) if whole else range(n)):
        mj = z3.BoolVal(True) if whole else domain[j][0]
        present = mj if having is None else z3.And(mj, gpred(having.this, j)[0])
        cols = []
        choice = None
        for e in outs:
            if isinstance(e, _AGG_TYPES):
                cols.append(agg_value(e, j))
            elif group_only(e):
                cols.append(at(j, lambda e=e: _b_scalar(e, env, "real")))
            elif len(extremes) == 1 and not others:
                # SQLite: bare column next to one min()/max() comes from a row hitting the extreme
                if choice is None:
                    w, wn = agg_value(extremes[0], j)
                    live = live_cache.get((_norm_text(extremes[0]), j)) or same(j)
                    av = arg_values(extremes[0])
                    choice = z3.Int(f"bare_{next(_choice_counter)}")
                    sm = same(j)
                    hit = [z3.And(choice == i, live[i], _unify(av[i][0], w)[0] == _unify(av[i][0], w)[1])
                           for i in range(n)]
                    anyrow = [z3.And(choice == i, sm[i]) for i in range(n)]
                    env.aux.append(z3.Implies(mj, z3.If(z3.Not(wn), z3.Or(hit), z3.Or(anyrow))))
                bare = [at(i, lambda e=e: _b_scalar(e, env, "real")) for i in range(n)]
                cols.append(_fold_choice(choice, bare))
            else:
                raise Abstain(NONDET_BARE)
        rows.append((present, cols))
    return rows


def _in_rows(lhs: list[tuple[z3.ExprRef, z3.BoolRef]],
             rows: list[tuple[z3.BoolRef, list]]) -> tuple[z3.BoolRef, z3.BoolRef]:
    """3VL row-value membership of `lhs` in the present rows: T iff some row equals it with no NULL; F iff
    every present row differs on a non-NULL component; else unknown."""
    eqs, fs = [], []
    for m, cols in rows:
        if len(cols) != len(lhs):
            raise Abstain("IN arity mismatch")
        eq_parts, diff_parts = [], []
        for (xv, xn), (vv, vn) in zip(lhs, cols):
            xu, vu = _unify(xv, vv)
            eq_parts.append(z3.And(z3.Not(xn), z3.Not(vn), xu == vu))
            diff_parts.append(z3.And(z3.Not(xn), z3.Not(vn), xu != vu))
        eqs.append(z3.And(m, *eq_parts))
        fs.append(z3.Implies(m, z3.Or(diff_parts)))
    T = z3.Or(eqs) if eqs else z3.BoolVal(False)
    F = z3.And(fs) if fs else z3.BoolVal(True)
    return T, F


def _in_subquery(node: exp.In, env: Env) -> tuple[z3.BoolRef, z3.BoolRef]:
    """3VL `x IN (SELECT ...)` on the bounded scan: T iff some match equals x; F iff every match is non-NULL
    and differs; else unknown."""
    select = node.args["query"]
    if isinstance(select, exp.Subquery):
        select = select.this
    if not isinstance(select, exp.Select):
        raise Abstain("IN with non-SELECT query")
    if env.extended:
        select = _strip_distinct(select)
        tuple_lhs = isinstance(node.this, exp.Tuple)
        grouped = select.args.get("group") is not None
        bare_agg = (not grouped and (select.args.get("having") is not None or
                    (len(select.expressions) == 1 and isinstance(_select_expr(select), _AGG_TYPES))))
        if tuple_lhs or grouped or bare_agg:
            if select.args.get("limit") is not None:
                raise Abstain("IN subquery with LIMIT")
            lhs_nodes = list(node.this.expressions) if tuple_lhs else [node.this]
            lhs = [_b_scalar(x, env, "real") for x in lhs_nodes]
            if grouped or bare_agg:
                # bare aggregate = one group over the whole scan
                rows = _grouped_rows(select, env, whole=bare_agg)
            else:
                rows = []
                exprs = [e.this if isinstance(e, exp.Alias) else e for e in select.expressions]
                for m, entries in _subq_domain(select, env):
                    env.push(entries)
                    try:
                        rows.append((m, [_b_scalar(e, env, "real") for e in exprs]))
                    finally:
                        env.pop()
            return _in_rows(lhs, rows)
    if select.args.get("limit") is not None:
        raise Abstain("IN subquery with LIMIT")   # set depends on scan order
    expr = _select_expr(select)
    if isinstance(expr, exp.AggFunc):
        raise Abstain("IN over an aggregate subquery")
    vx, nx = _b_scalar(node.this, env, "real")
    combos = _eval_per_combo(select, env, expr, "real")
    eqs, ne_known = [], []
    for m, v, n, _ in combos:
        vxu, vu = _unify(vx, v)
        eqs.append(z3.And(m, z3.Not(n), vxu == vu))
        ne_known.append(z3.Implies(m, z3.And(z3.Not(n), vxu != vu)))
    T = z3.And(z3.Not(nx), z3.Or(eqs) if eqs else z3.BoolVal(False))
    # membership in an empty result is FALSE whatever the left operand, NULL included
    # (SQL: `NULL IN (empty)` is FALSE, so `NULL NOT IN (empty)` is TRUE); with a non-empty result a NULL
    # left operand stays unknown
    empty = z3.Not(z3.Or([m for m, _, _, _ in combos])) if combos else z3.BoolVal(True)
    F = z3.Or(z3.And(z3.Not(nx), z3.And(ne_known) if ne_known else z3.BoolVal(True)), empty)
    return T, F


def _exists_subquery(node: exp.Exists, env: Env) -> tuple[z3.BoolRef, z3.BoolRef]:
    select = node.this
    if isinstance(select, exp.Subquery):
        select = select.this
    if not isinstance(select, exp.Select):
        raise Abstain("EXISTS with non-SELECT query")
    if env.extended:
        select = _strip_distinct(select)
        lim = select.args.get("limit")
        le = lim.expression if lim is not None and hasattr(lim, "expression") else None
        if isinstance(le, exp.Literal) and not le.is_string and le.this.strip() in ("0", "0.0"):
            return z3.BoolVal(False), z3.BoolVal(True)          # LIMIT 0: no rows
        if select.args.get("group") is not None or select.args.get("having") is not None:
            rows = _grouped_rows(select, env, whole=select.args.get("group") is None)
            T = z3.Or([m for m, _ in rows]) if rows else z3.BoolVal(False)
            return T, z3.Not(T)
    ms = [m for m, _ in _subq_domain(select, env)]
    T = z3.Or(ms) if ms else z3.BoolVal(False)
    return T, z3.Not(T)


# ------------------------------------------------- scalar/predicate lowering
# same cases and limits as solver.lower_scalar / lower_pred, plus qualified columns via the scope stack
# and subquery atoms on the bounded pre-state


def _b_num_class(node: exp.Expression, env: Env) -> str:
    if isinstance(node, (exp.Paren, exp.Neg)):
        return _b_num_class(node.this, env)
    if isinstance(node, exp.Column):
        c = env.col_meta(node)
        if c is None:
            return "other"
        return env.dialect.div_class(c)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return "other"
        txt = node.this
        return "real" if ("." in txt or "e" in txt.lower()) else "int"
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        a = _b_num_class(node.this, env)
        b = _b_num_class(node.expression, env)
        for tag in ("other", "ambiguous", "real"):
            if a == tag or b == tag:
                return tag
        return "int"
    return "other"


def _b_scalar(node: exp.Expression, env: Env,
              hint: str = "real") -> tuple[z3.ExprRef, z3.BoolRef]:
    if isinstance(node, exp.Paren):
        return _b_scalar(node.this, env, hint)
    if isinstance(node, exp.Column):
        row, lc = env.resolve(node)
        return row.column(lc)
    if isinstance(node, exp.Subquery):
        return _scalar_subquery(node.this, env, hint) \
            if isinstance(node.this, exp.Select) else _b_scalar(node.this, env, hint)
    if isinstance(node, exp.Select):
        return _scalar_subquery(node, env, hint)
    if isinstance(node, exp.Literal):
        return env.dialect.literal(node, hint)
    if isinstance(node, exp.Null):
        if env.extended and hint == "str":      # placeholder carries the column sort
            return string_val(""), z3.BoolVal(True)
        if env.extended and hint == "real":
            return z3.RealVal(0), z3.BoolVal(True)
        return z3.IntVal(0), z3.BoolVal(True)
    if isinstance(node, exp.Boolean):
        return z3.IntVal(1 if node.this else 0), z3.BoolVal(False)
    if isinstance(node, exp.Neg):
        v, n = _b_scalar(node.this, env, hint)
        if v.sort() not in (z3.IntSort(), z3.RealSort()):
            raise Abstain("negation of a non-numeric operand", kind="class")
        return -v, n
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        if isinstance(node, exp.Div):
            ca = _b_num_class(node.this, env)
            cb = _b_num_class(node.expression, env)
            if ca in ("other", "ambiguous") or cb in ("other", "ambiguous"):
                raise Abstain("division with non-decidable operand affinity", kind="class")
            int_div = ca == "int" and cb == "int"
            lh = "num" if int_div else "real"
            va, na = _b_scalar(node.this, env, lh)
            vb, nb = _b_scalar(node.expression, env, lh)
            if va.sort() not in (z3.IntSort(), z3.RealSort()) or \
                    vb.sort() not in (z3.IntSort(), z3.RealSort()):
                raise Abstain("non-numeric division operand", kind="class")
            nn = z3.Or(na, nb, vb == 0)
            if int_div:
                return env.dialect.int_div(va, vb), nn
            va, vb = _num(va), _num(vb)
            env.dialect.check_arithmetic(va, vb)
            return z3.If(vb == 0, z3.RealVal(0), va / vb), nn
        va, na = _b_scalar(node.this, env, "num")
        vb, nb = _b_scalar(node.expression, env, "num")
        if va.sort() not in (z3.IntSort(), z3.RealSort()) or \
                vb.sort() not in (z3.IntSort(), z3.RealSort()):
            raise Abstain("non-numeric arithmetic operand", kind="class")
        nn = z3.Or(na, nb)
        env.dialect.check_arithmetic(va, vb)
        op = {exp.Add: lambda a, b: a + b, exp.Sub: lambda a, b: a - b,
              exp.Mul: lambda a, b: a * b}[type(node)]
        if va.sort() == z3.IntSort() and vb.sort() == z3.IntSort():
            return op(va, vb), nn
        return op(_num(va), _num(vb)), nn
    if isinstance(node, exp.Cast):
        return env.dialect.cast(node, *_b_scalar(node.this, env, hint))
    if env.dialect.is_fn(node):
        if not env.extended:
            raise Abstain(f"unsupported scalar {type(node).__name__}")
        # COALESCE / IFNULL / NULLIF, typed by the dialect
        return env.dialect.lower_fn(node, lambda a, h: _b_scalar(a, env, h), env.col_meta, _collated(env), hint)
    raise Abstain(f"unsupported scalar {type(node).__name__}")


def _collated(env: Env) -> bool:
    """Some involved table's DDL has a COLLATE."""
    return any(m.collate for m in env.meta.values())


def _b_hint(node: exp.Binary, env: Env) -> str:
    """Sort hint for a comparison's literals: the first column side's sort, or a typed COALESCE / NULLIF."""
    hint = "real"
    for side in (node.this, node.expression):
        if isinstance(side, exp.Column):
            c = env.col_meta(side)
            if c is not None:
                hint = c.sort
            break
        if env.extended and env.dialect.is_fn(side):
            s = env.dialect.fn_sort(side, env.col_meta)
            if s is not None:
                hint = s
                break
    if env.extended:
        env.dialect.check_operands(node.this, node.expression, env.col_meta)
    return hint


def _b_cmp(node: exp.Binary, env: Env, py_op,
           ordering: bool = False) -> tuple[z3.BoolRef, z3.BoolRef]:
    hint = _b_hint(node, env)
    va, na = _b_scalar(node.this, env, hint)
    vb, nb = _b_scalar(node.expression, env, hint)
    if va.sort() != vb.sort():
        if va.sort() in (z3.IntSort(), z3.RealSort()) and \
                vb.sort() in (z3.IntSort(), z3.RealSort()):
            va, vb = _num(va), _num(vb)
        else:
            raise Abstain(f"sort mismatch {va.sort()} vs {vb.sort()}", kind="class")
    if ordering and va.sort() == z3.StringSort():
        # text order is decidable if the default collation is z3's lexicographic one (SQLite BINARY) and no
        # table has a COLLATE; a timeout still abstains
        if not env.extended or not env.dialect.text_order_decidable(any(m.collate for m in env.meta.values())):
            raise Abstain("string ordering comparison")
    known = z3.And(z3.Not(na), z3.Not(nb))
    cmp = py_op(va, vb)
    return z3.And(known, cmp), z3.And(known, z3.Not(cmp))


def _b_like(node: exp.Like, env: Env, esc_node: exp.Expression | None = None) -> tuple[z3.BoolRef, z3.BoolRef]:
    if node.args.get("escape") is not None:
        raise Abstain("LIKE ... ESCAPE")
    pat_node = node.expression
    if not (isinstance(pat_node, exp.Literal) and pat_node.is_string):
        raise Abstain("LIKE with non-literal pattern")
    val, vnull = _b_scalar(node.this, env, "str")
    if val.sort() != z3.StringSort():
        raise Abstain("LIKE on a non-string operand", kind="class")
    known = z3.Not(vnull)
    try:
        if esc_node is not None:
            raise Abstain("LIKE ... ESCAPE")
        match = env.dialect.like_fragment(val, pat_node.this)
    except Abstain:
        # extended: '_', interior '%', long patterns, ESCAPE -> exact encoding, text operand, no COLLATE
        if not env.extended or _collated(env):
            raise
        esc = None
        if esc_node is not None:
            if not (isinstance(esc_node, exp.Literal) and esc_node.is_string):
                raise Abstain("LIKE ESCAPE with a non-literal escape")
            esc = esc_node.this
        env.dialect.pattern_operand_ok(node.this, env.col_meta)
        match = env.dialect.like_match(val, pat_node.this, esc)
    return z3.And(known, match), z3.And(known, z3.Not(match))


def _b_glob(node: exp.Glob, env: Env) -> tuple[z3.BoolRef, z3.BoolRef]:
    """Extended only: `x GLOB 'pat'`, case-sensitive."""
    pat_node = node.expression
    if not (isinstance(pat_node, exp.Literal) and pat_node.is_string):
        raise Abstain("GLOB with non-literal pattern")
    if _collated(env):
        raise Abstain("GLOB under a COLLATE schema")
    env.dialect.pattern_operand_ok(node.this, env.col_meta)
    val, vnull = _b_scalar(node.this, env, "str")
    if val.sort() != z3.StringSort():
        raise Abstain("GLOB on a non-string operand", kind="class")
    match = env.dialect.glob_match(val, pat_node.this)
    known = z3.Not(vnull)
    return z3.And(known, match), z3.And(known, z3.Not(match))


def _null_safe_eq(node: exp.Binary, env: Env) -> tuple[z3.BoolRef, z3.BoolRef]:
    """`a IS b` / IS NOT DISTINCT FROM: both NULL or both equal; never unknown."""
    hint = "real"
    for side in (node.this, node.expression):
        if isinstance(side, exp.Column):
            c = env.col_meta(side)
            if c is not None:
                hint = c.sort
                break
        if env.dialect.is_fn(side):
            s = env.dialect.fn_sort(side, env.col_meta)
            if s is not None:
                hint = s
                break
    env.dialect.check_operands(node.this, node.expression, env.col_meta)
    va, na = _b_scalar(node.this, env, hint)
    vb, nb = _b_scalar(node.expression, env, hint)
    if va.sort() != vb.sort():
        if va.sort() in (z3.IntSort(), z3.RealSort()) and vb.sort() in (z3.IntSort(), z3.RealSort()):
            va, vb = _num(va), _num(vb)
        else:
            raise Abstain(f"sort mismatch {va.sort()} vs {vb.sort()}", kind="class")
    t = z3.Or(z3.And(na, nb), z3.And(z3.Not(na), z3.Not(nb), va == vb))
    return t, z3.Not(t)


_SHAREABLE = (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ, exp.Between, exp.In)


def _own_columns(node: exp.Expression):
    """Column references of `node` outside nested subqueries."""
    if isinstance(node, exp.Column):
        yield node
        return
    for child in node.iter_expressions():
        if isinstance(child, (exp.Select, exp.Subquery)):
            continue
        yield from _own_columns(child)


def _touches_exact(node: exp.Expression, env: Env) -> bool:
    """Does the atom read a column under the exact model?"""
    for c in _own_columns(node):
        try:
            row, lc = env.resolve(c)
        except Abstain:
            continue
        if lc in row.exact:
            return True
    return False


def _b_pred(node: exp.Expression, env: Env) -> tuple[z3.BoolRef, z3.BoolRef]:
    if isinstance(node, exp.Paren):
        return _b_pred(node.this, env)
    if env.shared_atoms and isinstance(node, _SHAREABLE):
        key = _canon_count_cmp(node) if node.find(exp.Count) is not None else None
        if key in env.shared_atoms:
            mk = ("atom", key, env.scope_key())
            if mk not in env.memo:
                env.memo[mk] = z3.Bool(f"atom_{next(_choice_counter)}")
            b = env.memo[mk]
            return b, z3.Not(b)       # never unknown: COUNT is never NULL
    if isinstance(node, exp.And):
        t1, f1 = _b_pred(node.this, env)
        t2, f2 = _b_pred(node.expression, env)
        return z3.And(t1, t2), z3.Or(f1, f2)
    if isinstance(node, exp.Or):
        t1, f1 = _b_pred(node.this, env)
        t2, f2 = _b_pred(node.expression, env)
        return z3.Or(t1, t2), z3.And(f1, f2)
    if isinstance(node, exp.Not):
        t, f = _b_pred(node.this, env)
        return f, t
    # atom: exact model if it reads an exact column, else typed fast path. A type abstention records the
    # atom so the caller can retry it under the exact model.
    if env.exact and _touches_exact(node, env):
        return env.dialect.exact_pred(node, env)
    try:
        return _b_atom(node, env)
    except Abstain as e:
        if e.kind == "class" and e.node is None:
            e.node = node
        raise


def _b_atom(node: exp.Expression, env: Env) -> tuple[z3.BoolRef, z3.BoolRef]:
    if isinstance(node, exp.Is):
        if isinstance(node.expression, exp.Null):
            _, n = _b_scalar(node.this, env)
            return n, z3.Not(n)
        if isinstance(node.expression, exp.Boolean):
            raise Abstain("IS TRUE / IS FALSE")                 # truthiness, not = 1
        if env.extended:
            return _null_safe_eq(node, env)                     # a IS b
        raise Abstain("IS <non-null>")
    if env.extended and isinstance(node, exp.NullSafeEQ):
        return _null_safe_eq(node, env)
    if env.extended and isinstance(node, exp.NullSafeNEQ):
        t, f = _null_safe_eq(node, env)
        return f, t
    if isinstance(node, exp.EQ):
        return _b_cmp(node, env, lambda a, b: a == b)
    if isinstance(node, exp.NEQ):
        return _b_cmp(node, env, lambda a, b: a != b)
    if isinstance(node, exp.GT):
        return _b_cmp(node, env, lambda a, b: a > b, ordering=True)
    if isinstance(node, exp.GTE):
        return _b_cmp(node, env, lambda a, b: a >= b, ordering=True)
    if isinstance(node, exp.LT):
        return _b_cmp(node, env, lambda a, b: a < b, ordering=True)
    if isinstance(node, exp.LTE):
        return _b_cmp(node, env, lambda a, b: a <= b, ordering=True)
    if isinstance(node, exp.In):
        if node.args.get("query") is not None:
            return _in_subquery(node, env)
        col = node.this
        atoms = [_b_cmp(exp.EQ(this=col.copy(), expression=e.copy()), env,
                        lambda a, b: a == b)
                 for e in node.expressions]
        T = z3.Or([a[0] for a in atoms]) if atoms else z3.BoolVal(False)
        F = z3.And([a[1] for a in atoms]) if atoms else z3.BoolVal(True)
        return T, F
    if isinstance(node, exp.Between):
        low = _b_cmp(exp.GTE(this=node.this.copy(), expression=node.args["low"].copy()),
                     env, lambda a, b: a >= b, ordering=True)
        high = _b_cmp(exp.LTE(this=node.this.copy(), expression=node.args["high"].copy()),
                      env, lambda a, b: a <= b, ordering=True)
        return z3.And(low[0], high[0]), z3.Or(low[1], high[1])
    if isinstance(node, exp.Like):
        return _b_like(node, env)
    if env.extended and isinstance(node, exp.Escape) and isinstance(node.this, exp.Like):
        return _b_like(node.this, env, esc_node=node.expression)
    if env.extended and isinstance(node, exp.Glob):
        return _b_glob(node, env)
    if isinstance(node, exp.Exists):
        return _exists_subquery(node, env)
    if isinstance(node, exp.ILike):
        raise Abstain("ILIKE")
    raise Abstain(f"unsupported predicate {type(node).__name__}")


# ----------------------------------------------- intent IR -> statement AST
# the intent IR is lowered straight to the sqlglot nodes the candidate parses to (no SQL rendering);
# mirrors `render_*` in specdb/contracts/ir.py

_IR_CMP = {"=": exp.EQ, "!=": exp.NEQ, ">": exp.GT, ">=": exp.GTE,
           "<": exp.LT, "<=": exp.LTE}
_IR_ARITH = {"+": exp.Add, "-": exp.Sub, "*": exp.Mul, "/": exp.Div}
_IR_AGG = {"min": exp.Min, "max": exp.Max, "sum": exp.Sum,
           "avg": exp.Avg, "count": exp.Count}


def _ir_lit(v) -> exp.Expression:
    if v is None:
        return exp.Null()
    if isinstance(v, bool):
        return exp.Literal.number("1" if v else "0")
    if isinstance(v, (int, float)):
        return exp.Literal.number(repr(v))
    return exp.Literal.string(str(v))


def _ir_value_exp(ve) -> exp.Expression:
    if ve.kind == "scalar_subquery" and ve.subquery is not None:
        return _ir_scalar_subquery_exp(ve.subquery)
    if ve.kind == "column":
        return exp.column(ve.column)
    if ve.kind == "arith":
        cls = _IR_ARITH.get(ve.op)
        if cls is None:
            raise Abstain(f"bad IR arith op {ve.op}")
        return cls(this=exp.column(ve.column), expression=_ir_lit(ve.value))
    return _ir_lit(ve.value)


def _ir_cond_exp(c) -> exp.Expression:
    op = c.op.lower().strip()
    col = exp.column(c.column)
    if op == "is null":
        return exp.Is(this=col, expression=exp.Null())
    if op == "is not null":
        return exp.Not(this=exp.Is(this=col, expression=exp.Null()))
    if op == "in":
        return exp.In(this=col, expressions=[_ir_lit(v) for v in (c.value or [])])
    if op == "between":
        lo, hi = c.value
        return exp.Between(this=col, low=_ir_lit(lo), high=_ir_lit(hi))
    if op == "like":
        return exp.Like(this=col, expression=_ir_lit(c.value))
    cls = _IR_CMP.get(op)
    if cls is None:
        raise Abstain(f"unsupported IR op {op}")
    rhs = (_ir_scalar_subquery_exp(c.value)
           if getattr(c.value, "sub_table", None) else _ir_lit(c.value))
    return cls(this=col, expression=rhs)


def _ir_group_exp(group) -> exp.Expression | None:
    node = None
    for c in group:
        atom = _ir_cond_exp(c)
        node = atom if node is None else exp.And(this=node, expression=atom)
    return node


def _ir_scalar_subquery_exp(sub) -> exp.Expression:
    projected: exp.Expression = exp.column(sub.sub_column)
    if sub.aggregate:
        cls = _IR_AGG.get(sub.aggregate)
        if cls is None:
            raise Abstain(f"unsupported IR scalar aggregate {sub.aggregate}")
        projected = cls(this=projected)
    select = exp.select(projected).from_(exp.to_table(sub.sub_table))
    inner = _ir_group_exp(sub.sub_where)
    if inner is not None:
        select = select.where(inner)
    return exp.Subquery(this=select)


def _ir_subquery_exp(sub) -> exp.Expression:
    """SubqueryCond -> `col [NOT] IN (SELECT sub_col FROM sub_tbl WHERE <conj>)`."""
    sel = exp.select(exp.column(sub.sub_column)).from_(exp.to_table(sub.sub_table))
    inner = _ir_group_exp(sub.sub_where)
    if inner is not None:
        sel = sel.where(inner)
    node = exp.In(this=exp.column(sub.column), query=sel)
    return exp.Not(this=node) if sub.negated else node


def _ir_where_exp(ir) -> exp.Expression | None:
    """(OR of AND-groups) AND (subquery), as in contracts/ir._render_selector."""
    node = None
    for g in ir.where_dnf:
        grp = _ir_group_exp(g)
        if grp is None:
            continue
        node = grp if node is None else exp.Or(this=node, expression=grp)
    sub = getattr(ir, "subquery", None)
    if sub is not None:
        sq = _ir_subquery_exp(sub)
        node = sq if node is None else exp.And(this=node, expression=sq)
    return node


def _is_v5(ir) -> bool:
    """Correlated shapes (links, EXISTS, subquery LHS); no direct AST builder for these."""
    sub = getattr(ir, "subquery", None)
    if sub is not None and (getattr(sub, "kind", "in") != "in" or getattr(sub, "links", None)):
        return True
    scalars = []
    for g in getattr(ir, "where_dnf", []) or []:
        for c in g:
            if getattr(c, "lhs", None) is not None:
                return True
            scalars.append(c.value)
    for a in getattr(ir, "assignments", []) or []:
        scalars.append(a.expr.subquery)
    return any(getattr(s, "links", None) for s in scalars if s is not None)


def _ast_from_ir(ir) -> exp.Expression:
    """Intent IR -> sqlglot statement AST."""
    from specdb.contracts import ir as IR
    if IR.lookups(ir):
        raise Abstain("bounded_lookup")
    if _is_v5(ir):
        raise Abstain("IR v5: lowered via its rendering")
    if isinstance(ir, IR.InsertIR):
        cols = IR._insert_columns(ir.rows)
        schema = exp.Schema(this=exp.to_table(ir.table),
                            expressions=[exp.column(c) for c in cols])
        tuples = [exp.Tuple(expressions=[_ir_lit(row.get(c)) for c in cols])
                  for row in ir.rows]
        return exp.Insert(this=schema, expression=exp.Values(expressions=tuples))
    where = _ir_where_exp(ir)
    if isinstance(ir, IR.DeleteIR):
        d = exp.Delete(this=exp.to_table(ir.table))
        if where is not None:
            d.set("where", exp.Where(this=where))
        return d
    sets = [exp.EQ(this=exp.column(a.column), expression=_ir_value_exp(a.expr))
            for a in ir.assignments]
    u = exp.Update(this=exp.to_table(ir.table), expressions=sets)
    if where is not None:
        u.set("where", exp.Where(this=where))
    return u


# -------------------------------------------------------- statement encoding


@dataclass
class BStmt:
    op: str                          # "update" | "delete"
    table: str                       # lowercase
    alias: str                       # lowercase scope name
    where: exp.Expression | None
    sets: dict[str, exp.Expression]  # lowercase col -> rhs (may hold subqueries)
    # UPDATE ... FROM: [(alias, table)] sources, ON conditions, and a join + WHERE + SET key (choice sharing)
    from_src: list = field(default_factory=list)
    from_on: list = field(default_factory=list)
    from_key: str = ""


_MAX_FROM_TABLES = 2


def _update_from_sources(tree: exp.Update) -> tuple[list, list] | None:
    """([(alias, table)], ON conds) of an UPDATE's FROM (plain tables, inner / cross joins, at most
    _MAX_FROM_TABLES), or None."""
    frm = tree.args.get("from")
    if frm is None or not isinstance(frm.this, exp.Table):
        return None
    first = frm.this
    src = [(identifier_key(first.alias_or_name), identifier_key(first.name))]
    on = []
    for j in (first.args.get("joins") or []) + (tree.args.get("joins") or []):
        if not isinstance(j.this, exp.Table):
            return None
        side = (j.side or "").upper()
        kind = (j.kind or "").upper()
        if side or kind not in ("", "INNER", "CROSS"):
            return None
        src.append((identifier_key(j.this.alias_or_name), identifier_key(j.this.name)))
        if j.args.get("on") is not None:
            on.append(j.args["on"])
        if j.args.get("using"):
            return None
    if len(src) > _MAX_FROM_TABLES:
        return None
    return src, on


def _bstmt_from_tree(tree: exp.Expression, extended: bool = False) -> BStmt | None:
    """UPDATE / DELETE AST -> BStmt, or None to abstain. `extended` allows UPDATE ... FROM."""
    if not isinstance(tree, (exp.Update, exp.Delete)):
        return None
    from_src, from_on = [], []
    if tree.args.get("from") or tree.args.get("joins"):
        if not (extended and isinstance(tree, exp.Update)):
            return None
        got = _update_from_sources(tree)
        if got is None:
            return None
        from_src, from_on = got
    if tree.args.get("limit") or tree.args.get("order"):
        return None                          # UPDATE / DELETE ... LIMIT / ORDER BY
    if tree.args.get("returning"):
        return None
    tbl = tree.this if isinstance(tree.this, exp.Table) else tree.find(exp.Table)
    if tbl is None:
        return None
    where = tree.args.get("where")
    where = where.this if isinstance(where, exp.Where) else None
    sets: dict[str, exp.Expression] = {}
    if isinstance(tree, exp.Update):
        for eq in tree.args.get("expressions") or []:
            if not (isinstance(eq, exp.EQ) and isinstance(eq.this, exp.Column)):
                return None
            sets[identifier_key(eq.this.name)] = eq.expression
    op = "update" if isinstance(tree, exp.Update) else "delete"
    st = BStmt(op, identifier_key(tbl.name), identifier_key(tbl.alias_or_name), where, sets)
    if from_src:
        st.from_src, st.from_on = from_src, from_on
        st.from_key = _norm_text(tree.args["from"]) + "|" + (_norm_text(where) if where is not None else "") \
            + "|" + "|".join(f"{k}={_norm_text(v)}" for k, v in sorted(sets.items()))
    return st


def _b_set(r, lc: str, rhs: exp.Expression, env: Env) -> tuple:
    """(value, null) `SET lc = rhs` writes into `r`: exact model if the column or rhs is exact, else typed."""
    c = r.shape.get(lc)
    if lc in r.exact or (env.exact and _touches_exact(rhs, env)):
        return env.dialect.exact_store(c, rhs, env)
    try:
        return _b_scalar(rhs, env, c.sort if c else "real")
    except Abstain as e:
        if e.kind == "class" and e.node is None:
            e.node = exp.EQ(this=exp.column(c.name if c else lc), expression=rhs.copy())
        raise


def _transition_from(st: BStmt, env: Env, r) -> tuple:
    """One target tuple under UPDATE ... FROM (SQLite >= 3.33).

    Updated iff some FROM combo satisfies ON and WHERE. SET values come from one such combo, which SQLite
    says is arbitrary: a choice variable, shared by statements with the same join, WHERE and SET (so an
    identical candidate agrees)."""
    matches, vals_per = [], []
    for combo in itertools.product(*(env.tables[tab] for _, tab in st.from_src)):
        entries = [(st.alias, r)] + [(alias, row) for (alias, _), row in zip(st.from_src, combo)]
        env.push(entries)                  # one scope for target + sources, so ambiguity is caught
        try:
            terms = [row.present for row in combo]
            for c in st.from_on:
                terms.append(_b_pred(c, env)[0])
            if st.where is not None:
                terms.append(_b_pred(st.where, env)[0])
            m = z3.And(*terms)
            sets = {}
            for lc, rhs in st.sets.items():
                sets[lc] = _b_set(r, lc, rhs, env)
        finally:
            env.pop()
        matches.append(m)
        vals_per.append(sets)
    sel = z3.Or(matches) if matches else z3.BoolVal(False)
    for i in range(len(matches)):
        for j in range(i + 1, len(matches)):
            same = []
            for lc in st.sets:
                (vi, ni), (vj, nj) = vals_per[i][lc], vals_per[j][lc]
                same.append(z3.And(ni == nj, z3.Or(ni, same_value(vi, vj))))
            env.determinism.append(z3.Implies(z3.And(r.present, matches[i], matches[j]), z3.And(*same)))
    key = ("update_from", st.from_key, r.tag)
    if key not in env.memo:
        env.memo[key] = z3.Int(f"uf_{next(_choice_counter)}")
    ch = env.memo[key]
    env.aux.append(z3.Implies(z3.And(r.present, sel),
                              z3.Or([z3.And(ch == i, m) for i, m in enumerate(matches)])))
    vals = {}
    for lc in r.shape:
        ov, on = r.column(lc)
        if lc in st.sets:
            nv, nn = _fold_choice(ch, [vp[lc] for vp in vals_per])
            ov, nv = _unify(ov, nv)
            vals[lc] = (z3.If(sel, nv, ov), z3.If(sel, nn, on))
        else:
            vals[lc] = (ov, on)
    return r.present, vals


def _transition(st: BStmt, env: Env) -> dict[str, list]:
    """Post-state of every bounded table under `st`: table -> [(exists, {col -> (value, null)})] per tuple."""
    post: dict[str, list] = {}
    for tab, rows in env.tables.items():
        if tab != st.table:
            post[tab] = [(r.present, {lc: r.column(lc) for lc in r.shape})
                         for r in rows]
            continue
        if st.from_src:
            post[tab] = [_transition_from(st, env, r) for r in rows]
            continue
        entries = []
        for r in rows:
            env.push([(st.alias, r)])
            try:
                sel = z3.BoolVal(True) if st.where is None \
                    else _b_pred(st.where, env)[0]
                if st.op == "delete":
                    entries.append((z3.And(r.present, z3.Not(sel)),
                                    {lc: r.column(lc) for lc in r.shape}))
                else:
                    vals = {}
                    for lc in r.shape:
                        ov, on = r.column(lc)
                        if lc in st.sets:
                            nv, nn = _b_set(r, lc, st.sets[lc], env)
                            ov, nv = _unify(ov, nv)
                            vals[lc] = (z3.If(sel, nv, ov), z3.If(sel, nn, on))
                        else:
                            vals[lc] = (ov, on)
                    entries.append((r.present, vals))
            finally:
                env.pop()
        post[tab] = entries
    return post


K_MAX = 7   # cap on the statement-derived per-table k


def _cardinal_arg(arg) -> bool:
    """Aggregate arg that's a constant or truth value per row, so SUM / TOTAL grows with row count like
    COUNT (`SUM(1)`, `SUM(x > 0)`, CASE of constants). A column value is free per row, so k tuples reach any
    sum and need no bound."""
    while isinstance(arg, exp.Paren):
        arg = arg.this
    if arg is None:
        return False
    if arg.find(exp.Column) is None:
        return True
    if isinstance(arg, (exp.Predicate, exp.Connector, exp.Not, exp.Is)):
        return True
    if isinstance(arg, exp.Case):
        outs = [i.args.get("true") for i in arg.args.get("ifs") or []] + [arg.args.get("default")]
        return all(o is None or o.find(exp.Column) is None for o in outs)
    if isinstance(arg, exp.If):
        outs = [arg.args.get("true"), arg.args.get("false")]
        return all(o is None or o.find(exp.Column) is None for o in outs)
    return False


def _unit_step(agg) -> bool:
    """Each row moves the aggregate by 0 or >= 1, so floor(c) + 2 rows reach any threshold c: COUNT, SUM /
    TOTAL of a truth value or a literal with |L| >= 1. Anything else (SUM(0.5), CASE) escapes the bound."""
    if isinstance(agg, exp.Count):
        return True
    arg = agg.this if isinstance(agg, exp.Sum) else (agg.expressions[0] if agg.expressions else None)
    while isinstance(arg, exp.Paren):
        arg = arg.this
    if isinstance(arg, (exp.Predicate, exp.Connector, exp.Not, exp.Is)):
        return True
    neg = isinstance(arg, exp.Neg)
    lit = arg.this if neg else arg
    if isinstance(lit, exp.Literal) and not lit.is_string:
        try:
            return abs(float(lit.this)) >= 1
        except ValueError:
            return False
    return False


def _cardinality_aggs(tree):
    """COUNT, plus SUM / TOTAL over a cardinal argument (see _cardinal_arg)."""
    for a in tree.find_all(exp.Count, exp.Sum, exp.Anonymous):
        if isinstance(a, exp.Count):
            yield a
        elif isinstance(a, exp.Sum) and _cardinal_arg(a.this):
            yield a
        elif isinstance(a, exp.Anonymous) and str(a.this).lower() == "total" and a.expressions \
                and _cardinal_arg(a.expressions[0]):
            yield a


def _count_comparisons(tree) -> list[tuple[exp.Expression | None, list[str], float | None]]:
    """[(predicate, counted tables, threshold or None)] for every row-count-dependent COUNT.

    The predicate is the nearest comparison / BETWEEN / literal IN list above the COUNT (through parens,
    and through the subquery if the COUNT is its output).
    - threshold: compared to numeric literals, no arithmetic on the COUNT -> c = largest literal
    - escaping: anything else -> None; predicate kept if there is one (shareable), else None
    - written (`SET col = (SELECT COUNT ...)`): not listed"""
    cmp_types = (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ)
    out = []

    def literal(x):
        while isinstance(x, (exp.Paren,)):
            x = x.this
        neg = False
        if isinstance(x, exp.Neg):
            neg, x = True, x.this
        if isinstance(x, exp.Literal) and not x.is_string:
            try:
                return -float(x.this) if neg else float(x.this)
            except ValueError:
                return None
        return None

    for cnt in _cardinality_aggs(tree):
        sel = cnt.find_ancestor(exp.Select)
        if sel is None:
            continue
        tabs = [identifier_key(t.name) for t in sel.find_all(exp.Table)]
        node, arith = cnt, False
        pred = None
        while True:
            par = node.parent
            if par is None:
                break
            if isinstance(par, (exp.Paren, exp.Subquery, exp.Alias)):
                node = par
                continue
            if isinstance(par, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Neg)):
                arith, node = True, par
                continue
            if par is sel:
                # COUNT is an output of `sel`: keep going from the subquery
                if node.arg_key != "expressions":
                    break
                node = sel
                continue
            if isinstance(par, cmp_types) or isinstance(par, exp.Between) or \
                    (isinstance(par, exp.In) and par.args.get("query") is None and node is par.this):
                pred = par
            elif isinstance(par, exp.EQ) or isinstance(par, exp.Update):
                pred = None
            break
        if pred is None:
            par = node.parent
            if isinstance(par, exp.EQ) and isinstance(par.parent, exp.Update):
                continue                                   # written
            if isinstance(par, exp.Update):
                continue
            if node is sel and not isinstance(par, (exp.In, exp.Exists)):
                # output feeds something unmodeled: escaping, not shareable
                out.append((None, tabs, None))
                continue
            if isinstance(par, exp.Exists):
                continue                                   # EXISTS ignores output values
            out.append((None, tabs, None))
            continue
        if isinstance(pred, exp.EQ) and isinstance(pred.parent, exp.Update):
            continue                                       # SET col = (SELECT COUNT ...)
        if isinstance(pred, exp.Between):
            lits = [literal(pred.args.get("low")), literal(pred.args.get("high"))]
        elif isinstance(pred, exp.In):
            lits = [literal(x) for x in pred.expressions]
        else:
            lits = [literal(pred.expression if node is pred.this else pred.this)]
        if arith or any(l is None for l in lits) or not lits or not _unit_step(cnt):
            out.append((pred, tabs, None))
        else:
            out.append((pred, tabs, max(abs(l) for l in lits)))
    return out


def _canon_count_cmp(cmp: exp.Expression) -> str:
    """Meaning-preserving normal form of a COUNT comparison, for shared-atom matching.

    Aliases -> table names; COUNT(col) -> COUNT(*) if a WHERE equality conjunct mentions col (a TRUE
    equality means col isn't NULL)."""
    node = cmp.copy()
    # don't rename an alias whose table name is used elsewhere: `s.g = t.g` over `t AS s` -> `t.g = t.g`
    names = [identifier_key(t.name) for t in node.find_all(exp.Table)]
    quals = {identifier_key((c.table or "")) for c in node.find_all(exp.Column) if c.table}
    for sel in list(node.find_all(exp.Select)):
        amap = {}
        for t in sel.find_all(exp.Table):
            nm = identifier_key(t.name)
            if t.alias and names.count(nm) == 1 and nm not in quals:
                amap[identifier_key(t.alias)] = nm
                t.set("alias", None)
        for col in sel.find_all(exp.Column):
            q = identifier_key((col.table or ""))
            if q in amap:
                col.set("table", exp.to_identifier(amap[q]))
        where = sel.args.get("where")
        eq_cols = set()
        if where is not None:
            conj = [where.this]
            while conj:
                c = conj.pop()
                if isinstance(c, exp.And):
                    conj += [c.this, c.expression]
                elif isinstance(c, exp.Paren):
                    conj.append(c.this)
                elif isinstance(c, exp.EQ):
                    eq_cols |= {_norm_text(x) for x in (c.this, c.expression) if isinstance(x, exp.Column)}
        for eq in list(sel.find_all(exp.EQ)):
            if _norm_text(eq.this) > _norm_text(eq.expression):
                a, b = eq.this.copy(), eq.expression.copy()
                eq.set("this", b)
                eq.set("expression", a)
        for cnt in list(sel.find_all(exp.Count)):
            arg = cnt.this
            if isinstance(arg, exp.Column) and _norm_text(arg) in eq_cols and not cnt.args.get("distinct"):
                cnt.set("this", exp.Star())
    return _norm_text(node)


def _semijoin_count_rewrite(tree: exp.Expression) -> exp.Expression:
    """Top-level `x IN (SELECT fk FROM c [WHERE phi] GROUP BY fk HAVING COUNT(*) op n)` ->
    `(SELECT COUNT(*) FROM c WHERE c.fk = T.x [AND (phi)]) op n`.

    Exact only if `op n` is false at count 0 (`> n`, n >= 0; `>=` / `=` n, n >= 1): NULL x gives unknown vs
    count 0, neither selects; a NULL group key only turns a non-match into unknown. Else left as is."""
    if not isinstance(tree, (exp.Update, exp.Delete)):
        return tree
    tbl = tree.this if isinstance(tree.this, exp.Table) else tree.find(exp.Table)
    where = tree.args.get("where")
    if tbl is None or not isinstance(where, exp.Where):
        return tree
    target = tbl.alias_or_name
    tree = tree.copy()
    for node in list(tree.args["where"].find_all(exp.In)):
        if node.find_ancestor(exp.Select) is not None:
            continue                                   # statement's own WHERE only
        q = node.args.get("query")
        sel = q.this if isinstance(q, exp.Subquery) else q
        x = node.this
        if not isinstance(sel, exp.Select) or not isinstance(x, exp.Column):
            continue
        if sel.args.get("joins") or sel.args.get("limit") or sel.args.get("distinct") or sel.args.get("order"):
            continue
        frm = sel.args.get("from")
        if frm is None or not isinstance(frm.this, exp.Table) or len(sel.expressions) != 1:
            continue
        fk = sel.expressions[0]
        grp = sel.args.get("group")
        hav = sel.args.get("having")
        if not isinstance(fk, exp.Column) or grp is None or hav is None or len(grp.expressions) != 1 \
                or _norm_text(grp.expressions[0]) != _norm_text(fk):
            continue
        h = hav.this
        while isinstance(h, exp.Paren):
            h = h.this
        if not isinstance(h, (exp.GT, exp.GTE, exp.EQ)):
            continue
        cnt, lit = h.this, h.expression
        if not (isinstance(cnt, exp.Count) and (cnt.this is None or isinstance(cnt.this, exp.Star))
                and isinstance(lit, exp.Literal) and not lit.is_string):
            continue
        try:
            n = float(lit.this)
        except ValueError:
            continue
        if (isinstance(h, exp.GT) and n < 0) or (not isinstance(h, exp.GT) and n < 1):
            continue                                   # true at count 0: not equivalent
        child = frm.this.alias_or_name
        if identifier_key(child) in (identifier_key(target), identifier_key(tbl.name)) or identifier_key(frm.this.name) == identifier_key(tbl.name):
            continue                                   # self-read: `u.x = u.x` would be vacuous
        corr = exp.EQ(this=exp.column(fk.name, table=child, quoted=True),
                      expression=exp.column(x.name, table=x.table or target, quoted=True))
        w = sel.args.get("where")
        cond = corr if w is None else exp.And(this=corr, expression=exp.Paren(this=w.this.copy()))
        sub = exp.select(exp.Count(this=exp.Star())).from_(frm.this.copy()).where(cond)
        node.replace(type(h)(this=exp.Subquery(this=sub), expression=lit.copy()))
    return tree


def _count_bounds(trees) -> tuple[dict[str, int], bool, set[str]]:
    """(per-table k the COUNT comparisons need, whether any escapes, escaping ones shared by all statements).

    Literal c needs floor(c) + 2 tuples (c + 1 separates `> c`, one more for `>=` vs `>`), capped at K_MAX.
    Non-literal or over the cap escapes. Escaping comparisons identical in every statement become one shared
    free bool per outer tuple: an over-approximation, so UNSAT stays sound."""
    need: dict[str, int] = {}
    escaping: list[set[str]] = []
    for tree in trees:
        esc = set()
        for cmp, tabs, c in _count_comparisons(tree):
            if c is None:
                esc.add(_canon_count_cmp(cmp) if cmp is not None else f"__unshareable_{id(tree)}")
                continue
            k = int(c) + 2
            if k > K_MAX:
                esc.add(_canon_count_cmp(cmp))
                continue
            for t in tabs:
                need[t] = max(need.get(t, 3), k)
        escaping.append(esc)
    shared = set.intersection(*escaping) if escaping else set()
    incomplete = any(e - shared for e in escaping)
    return need, incomplete, shared


def _lookup_pair(intent_ir, cand_sql, dialect=None, allow_lookup: bool = False) -> bool:
    """Does the pair use keyed reads (lookups)? The bounded tier can't model them. The candidate is only
    lifted with lookups when `allow_lookup` is set."""
    from specdb.contracts import ir as IR
    from specdb.contracts import lifter as X
    if not isinstance(intent_ir, str) and IR.lookups(intent_ir):
        return True
    if allow_lookup:
        try:
            candidate = X.extract_ir(cand_sql, dialect=dialect, allow_lookup=True)
        except sqlglot.errors.SqlglotError:
            return False    # malformed SQL is reported by the parse step
        return candidate is not None and bool(IR.lookups(candidate))
    return False


def bounded_faithful(db: Path | str, intent_ir, cand_sql: str,
                     k: int = 3, fk: bool = False,
                     extended: bool = False, dialect=None, allow_lookup: bool = False) -> SymVerdict | None:
    """Bounded check: contract vs candidate UPDATE / DELETE, post-states compared over k symbolic tuples per
    involved table. None = abstain.

    `extended`: COUNT-derived per-table bounds, DISTINCT / GROUP BY under IN / EXISTS, sorted NULL
    placeholders, and a retry under the exact value model when the typed encoding abstains on a type
    reason. UNSAT with COUNT comparisons the bounds don't cover -> "faithful_incomplete". `dialect` is
    picked from `db` if None."""
    d = resolve(dialect, db)
    if _lookup_pair(intent_ir, cand_sql, d, allow_lookup):
        return None
    if isinstance(intent_ir, str):
        # SQL in place of a contract
        try:
            g_tree = d.parse(d.preprocess(intent_ir) if extended else intent_ir)
        except sqlglot.errors.SqlglotError:   # unparseable: abstain
            return None
    else:
        try:
            g_tree = _ast_from_ir(intent_ir)
        except Abstain:
            g_tree = None
    if g_tree is None:
        # correlated contract (links / EXISTS / subquery LHS): parse its deterministic rendering instead
        try:
            from specdb.contracts import ir as IR
            g_tree = d.parse(IR.render_sql(intent_ir))
        except (ValueError, sqlglot.errors.SqlglotError):   # unrenderable / unparseable: abstain
            return None
    try:
        c_text = d.preprocess(cand_sql) if extended else cand_sql
        c_tree = d.parse(c_text)
    except sqlglot.errors.SqlglotError:   # unparseable: abstain
        return None
    if extended:
        # COALESCE / IFNULL / NULLIF only lower when the source text confirms spelling and arg count
        d.mark_functions(c_text, c_tree)
        if isinstance(intent_ir, str):
            d.mark_functions(d.preprocess(intent_ir), g_tree)
    g = _bstmt_from_tree(g_tree, extended)
    c = _bstmt_from_tree(c_tree, extended)
    if g is None or c is None:
        return None
    # involved: both targets + every table a subquery references
    names = {g.table, c.table}
    for tree in (g_tree, c_tree):
        names |= {identifier_key(t.name) for t in tree.find_all(exp.Table)}
    metas: dict[str, TableMeta] = {}
    writes = {identifier_key(eq.this.name) for tree in (g_tree, c_tree)
              if isinstance(tree, exp.Update) for eq in tree.expressions
              if isinstance(eq, exp.EQ) and isinstance(eq.this, exp.Column)}
    # if neither statement fires an FK (same rule as the IR checks), FKs only constrain the admissible
    # states, which `fk` models, so drop the table-level FK guard (reads never fire an FK)
    fk_neutral = all(d.fk_neutral_write(st.op, d.load_shape(db, st.table), frozenset(st.sets))
                     for st in (g, c))
    no_insert = all(st.op in ("update", "delete") for st in (g, c))
    for name in sorted(names):     # fixed order: set order depends on the hash seed
        m = d.load_table_meta(db, name, fk_neutral=fk_neutral, no_insert=no_insert)
        if m is None:
            return None                      # unknown table
        # unsupported stored classes can collapse in the typed SET path without raising the class error
        # that would trigger an exact-model retry
        if not d.row_model_safe(m.shape, writes):
            return None
        metas[name] = m
    if d.has_triggers(db, names):
        return None                          # triggers change the stored post-state
    # the model assumes non-NULL PKs and (with fk) that FKs hold. The verdict is about the real DB, so an
    # instance breaking that drops the FK assumption, or relaxes the NULL key below
    inst = d.instance_violations(db, metas)
    if inst.get("unmodeled"):
        return None
    if inst["pk_null"]:
        # instance has a NULL key (legal in SQLite for a non-INTEGER PK): drop our NOT NULL on those keys
        # instead of abstaining; more states, still sound. A declared NOT NULL stays.
        for m in metas.values():
            for lc in m.pk_forced:
                m.shape[lc].notnull = False
    if fk and inst["fk"]:
        fk = False
    if extended:
        d.prepare_metas([g_tree, c_tree], metas)
    kk, incomplete, shared = ({}, False, set())
    if extended:
        g_tree, c_tree = _semijoin_count_rewrite(g_tree), _semijoin_count_rewrite(c_tree)
        g, c = _bstmt_from_tree(g_tree, True), _bstmt_from_tree(c_tree, True)
        kk, incomplete, shared = _count_bounds([g_tree, c_tree])
    exact: dict = {}
    consts = tuple(sorted({(lit.is_string, str(lit.this)) for tree in (g_tree, c_tree)
                           for lit in tree.find_all(exp.Literal)}))
    if extended and d.exact_model:
        exact = d.initial_exact([g_tree, c_tree], metas)
        if exact and not d.exact_instance_ok(db, metas, exact):
            return None
    for _ in range(_EXACT_ROUNDS):
        try:
            return _bounded_solve(d, metas, g, c, k, kk, shared, incomplete, fk, extended, exact, consts)
        except Abstain as e:
            if extended and str(e) in (NONDET_BARE, NONDET_SCALAR_GROUP):
                # scan-order-dependent effect is never faithful to a deterministic request: block it
                return SymVerdict(False, "nondeterministic")
            if not (extended and d.exact_model and e.kind == "class" and e.node is not None):
                return None
            # retry with the atom's columns (closed over atoms / SETs reading them) under the exact model
            grown = _exact_closure([g_tree, c_tree], metas, exact, e.node)
            if grown == exact or not d.exact_instance_ok(db, metas, grown):
                return None
            exact = grown
        except z3.Z3Exception:
            if not exact:
                raise
            return None                      # fast-path op met an exact-model value
    return None


_EXACT_ROUNDS = 4
_PRED_LEAVES = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Is, exp.In,
                exp.Between, exp.Like, exp.ILike, exp.Glob, exp.Escape,
                exp.NullSafeEQ, exp.NullSafeNEQ)


def _exact_closure(trees, metas: dict, exact: dict, seed: exp.Expression) -> dict:
    """Columns to put under the exact model after a type abstention at `seed`.

    The seed's columns, closed over every atom / SET of either statement reading one, so exact and fast-path
    values never meet in one comparison. Matched by name across tables (more exact columns is never less
    sound)."""
    units = []
    for tree in trees:
        for node in tree.find_all(*_PRED_LEAVES):
            if isinstance(node.parent, _PRED_LEAVES) and not isinstance(node.parent, exp.Escape):
                continue
            units.append({identifier_key(col.name) for col in _own_columns(node)})
    names = {identifier_key(col.name) for col in seed.find_all(exp.Column)}
    for cols in exact.values():
        names |= set(cols)
    changed = True
    while changed:
        changed = False
        for u in units:
            if u & names and not u <= names:
                names |= u
                changed = True
    out = {t: frozenset(lc for lc in m.shape if lc in names) for t, m in metas.items()}
    return {t: v for t, v in out.items() if v}


_SPACE_TIMEOUT_MS = 2000      # per witness sub-space (full checks keep 5 s)


def _domain_space(env: Env) -> list:
    """Per-column value domains for the witness search: each non-exact column is NULL (if allowed) or one of
    `Dialect.column_domain`'s values, all stored as modeled. A subset of admissible states, so a model is
    a real difference; finite, so it's fast."""
    st = env.dialect_state.setdefault("domains", {})
    out = []
    for tab, rows in env.tables.items():
        for r in rows:
            for lc, col in r.shape.items():
                if lc in r.exact:
                    continue
                key = (tab, lc)
                if key not in st:
                    st[key] = env.dialect.column_domain(col, env.consts)
                dom = st[key]
                if not dom:
                    continue
                v, n = r.val[lc], r.null[lc]
                vals = []
                for x, cls in dom:
                    if v.sort() == z3.StringSort():
                        vals.append(string_val(x))
                    elif v.sort() == z3.RealSort():
                        vals.append(z3.RealVal(x))
                    else:
                        vals.append(z3.IntVal(int(x)))
                opts = ([n] if not col.notnull else []) + [z3.And(z3.Not(n), v == w) for w in vals]
                out.append(z3.Or(*opts))
    return out


def _realizable(env: Env, assertions: list, diff, res: str, s: z3.Solver, kind: str):
    """A SAT model is a witness only if the DBMS can hold all its values; block the bad ones and re-solve a
    few rounds. Solver of a realizable model, or None."""
    from specdb.symbolic import witness as W
    blocks = []
    for _ in range(W.REFINE_ROUNDS + 1):
        if res != "sat":
            return None
        bad = W.unrealizable(env, s.model())
        if not bad:
            return s
        blocks.append(W.block(s.model(), bad))
        try:
            res, s = _check(*assertions, *blocks, diff, timeout_ms=_SPACE_TIMEOUT_MS if kind == "space" else None,
                            budget=kind)
        except Abstain:
            return None
    return None


def _decide(env: Env, constraints: list, diff) -> tuple[str, z3.Solver]:
    """Solve `diff` over the admissible states.

    1. witness search in small sub-spaces (per-column domains, the dialect's exact-model spaces) with the
       exactness guards: a model is a real difference
    2. full space without guards: UNSAT is a proof (uninterpreted parts over-approximate the DBMS)
    3. full space with guards: a model is real; none -> maybe an artifact of an uninterpreted
       conversion, so abstain
    Every SAT model must also be realizable (`_realizable`)."""
    base = [*constraints, *env.aux]
    dom = _domain_space(env)
    spaces = env.dialect.witness_spaces(env) if env.exact else []
    tries = ([[*sp, *dom] for sp in spaces] if dom else []) + ([dom] if dom and not env.exact else []) + spaces
    proof = None
    if os.environ.get("SPECDB_PROOF_FIRST", "0") == "1":     # diagnostic; off by default
        # try the proof first: most checks are UNSAT, and one unguarded query settles that
        try:
            proof = _check(*base, *(env.dialect.exact_axioms(env, proof=True) if env.exact else ()), diff)
        except Abstain:
            proof = None
        if proof is not None and proof[0] == "unsat":
            return proof
    for space in tries:
        q = [*base, *(env.exact_guards if env.exact else ()), *space]
        try:
            res, s = _check(*q, diff, timeout_ms=_SPACE_TIMEOUT_MS, budget="space")
        except Abstain:
            continue
        ok = _realizable(env, q, diff, res, s, "space")
        if ok is not None:
            return "sat", ok
    res, s = proof if proof is not None else _check(*base, *(env.dialect.exact_axioms(env, proof=True) if env.exact else ()), diff)
    if res == "unsat":
        return res, s
    if not env.exact:
        ok = _realizable(env, base, diff, res, s, "full")
        if ok is None:
            raise Abstain("no realizable witness")
        return "sat", ok
    q = [*base, *env.exact_guards, *env.dialect.exact_axioms(env)]
    res2, s2 = _check(*q, diff)
    ok = _realizable(env, q, diff, res2, s2, "full")
    if ok is not None:
        return "sat", ok
    raise Abstain("difference only outside the exactly modeled values")


def _bounded_solve(d, metas, g, c, k, kk, shared, incomplete, fk, extended, exact, consts=()) -> SymVerdict:
    tables = {name: [BRow(m, f"{name}_{i}", d, exact.get(name, ())) for i in range(max(k, kk.get(name, k)))]
              for name, m in metas.items()}
    env = Env(tables=tables, meta=metas, extended=extended, shared_atoms=shared, dialect=d, exact=exact,
              consts=consts)
    constraints: list[z3.BoolRef] = []
    for name, m in metas.items():
        constraints.extend(_table_constraints(m, tables[name]))
    if fk:
        constraints.extend(_fk_constraints(metas, tables))
    # a statement the DBMS always rejects aborts; the other commits on the all-empty instance
    errs = []
    posts = []
    for st in (g, c):
        try:
            posts.append(_transition(st, env))
            errs.append(None)
        except StatementError as e:
            posts.append(None)
            errs.append(e)
    if errs[0] is not None and errs[1] is not None:
        return SymVerdict(False, "aborts_both")          # invalid contract: fail closed
    if errs[0] is not None or errs[1] is not None:
        return SymVerdict(False, "aborts", {t: [] for t in tables})
    post_g, post_c = posts

    # existence divergence first, for a clean klass
    ex_diff = []
    for tab in tables:
        for (eg, _), (ec, _) in zip(post_g[tab], post_c[tab]):
            ex_diff.append(eg != ec)
    res, s = _decide(env, constraints, z3.Or(ex_diff))
    tag = "_abstract" if shared else ""       # shared-atom witness may not be realizable

    def settle(diff, klass, solver):
        """With UPDATE ... FROM, keep only differences that hold whichever row SQLite picks; else
        nondeterministic."""
        if not env.determinism:
            return SymVerdict(False, klass + tag, _b_model(solver, env))
        r2, s3 = _decide(env, constraints + env.determinism, diff)
        if r2 == "sat":
            return SymVerdict(False, klass + tag, _b_model(s3, env))
        return SymVerdict(False, "nondeterministic")

    if res == "sat":
        return settle(z3.Or(ex_diff), "existence", s)

    # per-column equality on tuples both sides keep
    val_diff = []
    for tab in tables:
        for (eg, vg), (ec, vc) in zip(post_g[tab], post_c[tab]):
            for lc in vg:
                (pgv, pgn), (pcv, pcn) = vg[lc], vc[lc]
                equal = z3.And(pgn == pcn, z3.Or(pgn, same_value(pgv, pcv)))
                val_diff.append(z3.And(eg, ec, z3.Not(equal)))
    res, s2 = _decide(env, constraints, z3.Or(val_diff))
    if res == "sat":
        return settle(z3.Or(val_diff), "effect", s2)
    return SymVerdict(True, "faithful_incomplete" if incomplete else "faithful")


def _b_model(solver: z3.Solver, env: Env) -> dict:
    """Witness: pre-state of every present tuple (values rendered by the dialect)."""
    m = solver.model()
    out: dict = {}
    for tab, rows in env.tables.items():
        trows = []
        for r in rows:
            if not z3.is_true(m.eval(r.present, model_completion=True)):
                continue
            row: dict = {}
            if "rowid" in r.val and "rowid" not in r.shape:      # replayable rowid
                row["rowid"] = str(m.eval(r.val["rowid"], model_completion=True))
            for lc in r.shape:
                if z3.is_true(m.eval(r.null[lc], model_completion=True)):
                    row[lc] = None
                else:
                    row[lc] = env.dialect.render(m.eval(r.val[lc], model_completion=True))
            trows.append(row)
        if trows:
            out[tab] = trows
    return out

# ------------------------------------------------------- INSERT payload check


def op_mismatch_verdict(db: Path | str, intent_ir, cand_sql: str, dialect=None) -> SymVerdict | None:
    """INSERT ... VALUES vs UPDATE / DELETE (either side) -> unfaithful.

    On the all-empty instance the UPDATE / DELETE changes nothing while the INSERT adds rows or aborts.
    Abstains (None) on conflict clauses that can skip the row, INSERT ... SELECT, triggers, or when n/a."""
    from specdb.contracts import ir as IR
    d = resolve(dialect, db)
    try:
        c = d.parse(cand_sql)
    except sqlglot.errors.SqlglotError:   # unparseable: n/a
        return None
    g_ins = isinstance(intent_ir, IR.InsertIR)
    c_ins = isinstance(c, exp.Insert)
    c_wr = isinstance(c, (exp.Update, exp.Delete))
    if not ((g_ins and c_wr) or (not g_ins and c_ins)):
        return None
    ins = _ast_from_ir(intent_ir) if g_ins else c
    if not isinstance(ins, exp.Insert):
        return None
    if ins.args.get("alternative") or ins.args.get("conflict") or ins.args.get("replace") \
            or ins.args.get("ignore") or ins.find(exp.OnConflict) is not None:
        return None
    body = ins.expression
    if not isinstance(body, exp.Values) or not body.expressions:
        return None
    tables = {identifier_key(t.name) for t in c.find_all(exp.Table)} | {identifier_key(str(getattr(intent_ir, "table", "")))}
    if d.has_triggers(db, tables):
        return None
    if any(not d.symbolic_schema_safe(d.load_shape(db, t)) for t in tables):
        return None
    return SymVerdict(False, "op_mismatch", {t: [] for t in tables})


def insert_payload_faithful(db: Path | str, intent_ir,
                            cand_sql: str, dialect=None, allow_lookup: bool = False) -> SymVerdict | None:
    """INSERT pair via the INSERT IR tier's exact comparator (storage, defaults, key allocation).
    Expressions, conflict clauses and unsafe schema effects abstain."""
    from specdb.contracts import lifter as X
    from specdb.symbolic.ir_method import insert_verdict
    d = resolve(dialect, db)
    if _lookup_pair(intent_ir, cand_sql, d, allow_lookup):
        return None
    shape = d.load_shape(db, getattr(intent_ir, "table", ""))
    # INSERT into a table with no FK of its own fires none: drop the FK guard (others stay)
    if shape and d.fk_neutral_write("insert", shape):
        shape = {k: (replace(c, symbolic_unsafe=tuple(r for r in c.symbolic_unsafe if r != "foreign_keys"))
                     if "foreign_keys" in c.symbolic_unsafe else c) for k, c in shape.items()}
    approve_only = False
    if not d.symbolic_schema_safe(shape):
        # with its own foreign key or AUTOINCREMENT as the only unmodeled effects, the
        # comparison still approves equal stored rows (`insert_verdict`); it blocks nothing there
        rest = shape and {k: replace(c, symbolic_unsafe=tuple(
            r for r in c.symbolic_unsafe if r not in ("foreign_keys", "autoincrement"))) for k, c in shape.items()}
        if not d.symbolic_schema_safe(rest):
            return None
        approve_only = True
    impl = X.extract_ir(cand_sql, dialect=d, shape_for=lambda t: d.load_shape(db, t))
    if impl is None:
        return None
    verdict = insert_verdict(intent_ir, impl, shape, d)
    if verdict is None or (approve_only and not verdict.faithful):
        return None
    return SymVerdict(verdict.faithful, "faithful" if verdict.faithful else "insert_payload")


class _StateRow:
    """A tuple after one step of a sequence: composed post-state of a base `BRow`, under a fresh tag so
    per-step exact-model values stay distinct. Admissibility is asserted once, on the base row."""

    def __init__(self, base, tag: str, present, vals: dict):
        self.shape, self.tag, self.exact, self.rowid_col = base.shape, tag, base.exact, base.rowid_col
        self.present = present
        self.val = {lc: v for lc, (v, _) in vals.items()}
        self.null = {lc: n for lc, (_, n) in vals.items()}
        if "rowid" in base.val and "rowid" not in self.val:
            self.val["rowid"], self.null["rowid"] = base.val["rowid"], base.null["rowid"]
        self.constraints: list = []

    def column(self, lc: str):
        return self.val[lc], self.null[lc]


def row_sequence_faithful(db: Path | str, table: str, intent_irs: list, impl_irs: list,
                          dialect=None) -> SymVerdict | None:
    """Two UPDATE / DELETE sequences on one table, compared on one tuple with its read columns exact.

    No subquery, no key write -> a tuple's final state depends only on its own values, so one tuple is
    enough (as in the row-local check), and the exact model allows every storage class the typed encoding
    can't. Caller has run the step guards (except the value-domain rule) and checked no step fires an FK.
    None = abstain."""
    from specdb.contracts import ir as IR
    d = resolve(dialect, db)
    if not d.exact_model:
        return None
    if any(not isinstance(ir, (IR.UpdateIR, IR.DeleteIR)) or IR.lookups(ir) for ir in intent_irs + impl_irs):
        return None
    meta = d.load_table_meta(db, table, fk_neutral=True, no_insert=True)
    if meta is None or meta.collate:
        return None
    try:
        trees = [[_ast_from_ir(ir) for ir in side] for side in (intent_irs, impl_irs)]
    except Abstain:
        return None
    if any(t.find(exp.Select) is not None for side in trees for t in side):
        return None
    stmts = [[_bstmt_from_tree(t, True) for t in side] for side in trees]
    if any(st is None or st.from_src or st.table != meta.name for side in stmts for st in side):
        return None
    if d.has_triggers(db, {meta.name}):
        return None
    metas = {meta.name: meta}
    inst = d.instance_violations(db, metas)
    if inst.get("unmodeled"):
        return None
    if inst["pk_null"]:
        for lc in meta.pk_forced:
            meta.shape[lc].notnull = False
    names = {identifier_key(c.name) for side in trees for t in side for c in t.find_all(exp.Column)}
    cols = frozenset(lc for lc in meta.shape if lc in names)
    exact = {meta.name: cols} if cols else {}
    if exact and not d.exact_instance_ok(db, metas, exact):
        return None
    consts = tuple(sorted({(lit.is_string, str(lit.this)) for side in trees for t in side
                           for lit in t.find_all(exp.Literal)}))
    row = BRow(meta, f"{meta.name}_0", d, exact.get(meta.name, ()))
    env = Env(tables={meta.name: [row]}, meta=metas, extended=True, dialect=d, exact=exact, consts=consts)
    constraints = _table_constraints(meta, [row])
    finals = []
    try:
        for side_no, side in enumerate(stmts):
            cur = row
            for i, st in enumerate(side):
                env.tables[meta.name] = [cur]
                (present, vals), = _transition(st, env)[meta.name]
                cur = _StateRow(row, f"{row.tag}_q{side_no}_{i}", present, vals)
            finals.append(cur)
        env.tables[meta.name] = [row]
        fg, fc = finals
        res, s = _decide(env, constraints, fg.present != fc.present)
        if res == "sat":
            return SymVerdict(False, "existence", _b_model(s, env))
        diff = []
        for lc in meta.shape:
            (pgv, pgn), (pcv, pcn) = fg.column(lc), fc.column(lc)
            diff.append(z3.Not(z3.And(pgn == pcn, z3.Or(pgn, same_value(pgv, pcv)))))
        res, s2 = _decide(env, constraints, z3.And(fg.present, z3.Or(diff)))
        if res == "sat":
            return SymVerdict(False, "effect", _b_model(s2, env))
        return SymVerdict(True, "faithful") if res == "unsat" else None
    except (Abstain, StatementError, z3.Z3Exception):
        return None
    finally:
        env.tables[meta.name] = [row]


# ---------------------------------------------------------------- dispatcher


def bounded_verdict(db: Path | str, intent_ir, cand_sql: str,
                    k: int = 3, fk: bool = False, dialect=None,
                    allow_lookup: bool = False) -> tuple[SymVerdict, str] | None:
    """INSERT check or bounded check -> (verdict, "insert_payload" | "bounded" | "insert_witness"), or None
    (out of fragment, or no `intent_ir`)."""
    if intent_ir is None:
        return None
    if _lookup_pair(intent_ir, cand_sql, dialect, allow_lookup):
        return None
    from specdb.contracts import ir as IR
    from specdb.symbolic.program_bounded import insert_witness
    if isinstance(intent_ir, IR.InsertIR):
        v = insert_payload_faithful(db, intent_ir, cand_sql, dialect=dialect)
        if v is not None:
            return v, "insert_payload"
        v = insert_witness(db, intent_ir, cand_sql, dialect=dialect, fk=fk)
        return (v, "insert_witness") if v is not None else None
    v = bounded_faithful(db, intent_ir, cand_sql, k, fk=fk, dialect=dialect)
    if v is not None:
        return v, "bounded"
    v = insert_witness(db, intent_ir, cand_sql, dialect=dialect, fk=fk)
    return (v, "insert_witness") if v is not None else None
