"""Lift candidate SQL into the contract IR, or return None.

Only statements inside the contract grammar lift: one table; SET of literal / column / arithmetic; a
WHERE of AND/OR over simple atoms (expanded to at most MAX_OR_GROUPS groups), or one
`col IN (SELECT ...)`. Joins, UPDATE ... FROM, CASE, function calls, nested or correlated subqueries,
INSERT ... SELECT -> None, and the checks that read the SQL directly take over. None is always safe.
"""

from __future__ import annotations

from typing import Any

import sqlglot
import sqlglot.expressions as exp

from specdb.dialect.base import identifier_key

from specdb.contracts import ir as IR  # noqa: E402


# ----------------------------------------------------------------- values


def _literal_py(node: exp.Expression) -> tuple[bool, Any]:
    """(ok, value) for a literal / NULL / signed-number RHS; ok=False if the
    node is not a plain literal we can represent."""
    if isinstance(node, exp.Null):
        return True, None
    if isinstance(node, exp.Boolean):
        return True, bool(node.this)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        ok, v = _literal_py(node.this)
        return (ok and isinstance(v, (int, float)), -v if ok and isinstance(v, (int, float)) else None)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return True, node.this
        s = node.this
        try:
            return True, int(s)
        except ValueError:
            try:
                return True, float(s)
            except ValueError:
                return False, None
    return False, None


_ARITH = {exp.Add: "+", exp.Sub: "-", exp.Mul: "*", exp.Div: "/"}


def _source_is_cte(table: exp.Table) -> bool:
    """Whether an unqualified source resolves to an enclosing WITH binding."""
    if table.db or table.catalog:
        return False
    ancestor = table.parent
    while ancestor is not None:
        with_clause = ancestor.args.get("with") or ancestor.args.get("with_")
        if with_clause and any(identifier_key(cte.alias_or_name) == identifier_key(table.name)
                               for cte in with_clause.expressions):
            return True
        ancestor = ancestor.parent
    return False


def _scalar_subquery(node: exp.Expression) -> IR.ScalarSubquery | None:
    """Lift the small scalar SELECT fragment of the contract IR."""
    select = node.this if isinstance(node, exp.Subquery) else node
    if not isinstance(select, exp.Select) or len(select.expressions) != 1:
        return None
    if any(select.args.get(key) for key in
           ("joins", "group", "having", "qualify", "order", "limit", "distinct")):
        return None
    source = select.args.get("from")
    table = source.this if source is not None else None
    if not isinstance(table, exp.Table) or _source_is_cte(table):
        return None

    projected = select.expressions[0]
    aggregate = None
    if isinstance(projected, exp.AggFunc):
        aggregate = projected.key.lower()
        projected = projected.this
        if aggregate not in {"min", "max", "sum", "avg", "count"}:
            return None
    if not isinstance(projected, exp.Column):
        return None

    sub_where: list[IR.Cond] = []
    where = select.args.get("where")
    if isinstance(where, exp.Where):
        group = _and_group(where.this)
        if group is None:
            return None
        sub_where = group
    return IR.ScalarSubquery(
        sub_table=table.name, sub_column=projected.name,
        aggregate=aggregate, sub_where=sub_where,
    )


def _lookup(node: exp.Expression) -> IR.Lookup | None:
    """a single-table scalar read with only literal equality keys."""
    if isinstance(node, exp.Paren):
        return _lookup(node.this)
    if not isinstance(node, exp.Subquery):
        return None
    sel = node.this
    if not isinstance(sel, exp.Select) or len(sel.expressions) != 1:
        return None
    if any(sel.args.get(k) for k in ("joins", "group", "having", "qualify", "order", "limit",
                                    "offset", "distinct", "with", "with_", "into", "locks")):
        return None
    frm = sel.args.get("from")
    tbl = frm.this if frm is not None else None
    proj = sel.expressions[0]
    if not isinstance(tbl, exp.Table) or frm.expressions or tbl.db or tbl.catalog:
        return None
    # must be a real table, not a CTE from an enclosing scope
    if _source_is_cte(tbl):
        return None
    names = {identifier_key(tbl.name), identifier_key(tbl.alias_or_name)}

    def local(col):
        return isinstance(col, exp.Column) and not col.db and not col.catalog and (
            not col.table or identifier_key(col.table) in names)

    if not local(proj) or sel.args.get("where") is None:
        return None
    keys = []
    stack = [sel.args["where"].this]
    while stack:
        n = stack.pop()
        if isinstance(n, exp.Paren):
            stack.append(n.this)
        elif isinstance(n, exp.And):
            stack.extend((n.this, n.expression))
        elif isinstance(n, exp.EQ) and local(n.this):
            ok, value = _literal_py(n.expression)
            if not ok:
                return None
            keys.append((n.this.name, value))
        else:
            return None
    return IR.Lookup(tbl.name, proj.name, tuple(keys))


def _value_expr(node: exp.Expression, allow_lookup: bool = False) -> IR.ValueExpr | IR.Lookup | None:
    """SET right-hand side as a ValueExpr, or None.

    Folds constant chains with one operator (`col + 2 + 3` -> `col + 5`) for + - *. Not for `/`: SQLite
    integer division truncates toward zero, so `(col/a)/b` != `col/(a*b)` for negatives."""
    if allow_lookup:
        lookup = _lookup(node)
        if lookup is not None:
            return lookup
    scalar_subquery = _scalar_subquery(node)
    if scalar_subquery is not None:
        return IR.ValueExpr(kind="scalar_subquery", subquery=scalar_subquery)
    ok, v = _literal_py(node)
    if ok:
        return IR.ValueExpr(kind="literal", value=v)
    if isinstance(node, exp.Column):
        return IR.ValueExpr(kind="column", column=node.name)
    if type(node) in _ARITH:
        op = type(node)
        lits: list = []
        cur: exp.Expression = node
        while type(cur) is op:                       # peel same-op literals, outer to inner
            ok, rv = _literal_py(cur.expression)
            if not (ok and isinstance(rv, (int, float))):
                break
            lits.append(rv)
            cur = cur.this
        if isinstance(cur, exp.Column) and lits:
            lits.reverse()                            # innermost..outermost
            sym = _ARITH[op]
            if len(lits) == 1:
                val = lits[0]
            elif sym == "+" or sym == "-":            # col - a - b == col - (a+b)
                val = sum(lits)
            elif sym == "*":
                val = 1
                for x in lits:
                    val *= x
            else:
                return None                           # '/' chain: not fold-safe
            return IR.ValueExpr(kind="arith", column=cur.name, op=sym, value=val)
    return None


# ----------------------------------------------------------------- selector


_CMP = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=",
        exp.LT: "<", exp.LTE: "<="}


def _cond(node: exp.Expression, allow_lookup: bool = False) -> IR.Cond | None:
    """One WHERE atom -> Cond, or None if not representable."""
    if isinstance(node, exp.Is):
        col = node.this
        if isinstance(col, exp.Column) and isinstance(node.expression, exp.Null):
            return IR.Cond(column=col.name, op="is null")
        return None
    if isinstance(node, exp.Not) and isinstance(node.this, exp.Is):
        inner = node.this
        if isinstance(inner.this, exp.Column) and isinstance(inner.expression, exp.Null):
            return IR.Cond(column=inner.this.name, op="is not null")
        return None
    if type(node) in _CMP:
        col, rhs = node.this, node.expression
        if isinstance(col, exp.Column):
            if allow_lookup and isinstance(node, exp.EQ):
                lookup = _lookup(rhs)
                if lookup is not None:
                    return IR.Cond(column=col.name, op="=", value=lookup)
            scalar_subquery = _scalar_subquery(rhs)
            if scalar_subquery is not None:
                return IR.Cond(column=col.name, op=_CMP[type(node)],
                               value=scalar_subquery)
            ok, v = _literal_py(rhs)
            if ok:
                return IR.Cond(column=col.name, op=_CMP[type(node)], value=v)
        return None
    if isinstance(node, exp.In):
        col = node.this
        members = node.args.get("expressions") or []
        if isinstance(col, exp.Column) and members and node.args.get("query") is None:
            vals = []
            for m in members:
                ok, v = _literal_py(m)
                if not ok:
                    return None
                vals.append(v)
            return IR.Cond(column=col.name, op="in", value=vals)
        return None
    if isinstance(node, exp.Between):
        col = node.this
        ok_lo, lo = _literal_py(node.args.get("low"))
        ok_hi, hi = _literal_py(node.args.get("high"))
        if isinstance(col, exp.Column) and ok_lo and ok_hi:
            return IR.Cond(column=col.name, op="between", value=[lo, hi])
        return None
    if isinstance(node, exp.Like):
        col, patt = node.this, node.expression
        if isinstance(col, exp.Column):
            ok, v = _literal_py(patt)
            if ok and isinstance(v, str):
                return IR.Cond(column=col.name, op="like", value=v)
    return None


def _and_group(node: exp.Expression, allow_lookup: bool = False) -> list[IR.Cond] | None:
    """Flatten an AND-chain of atoms into a conjunctive group (no nested OR)."""
    out: list[IR.Cond] = []
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, exp.And):
            stack.append(n.this)
            stack.append(n.expression)
        elif isinstance(n, exp.Paren):
            stack.append(n.this)
        elif isinstance(n, exp.Or):
            return None  # nested disjunction inside a group is out of grammar
        else:
            c = _cond(n, allow_lookup)
            if c is None:
                return None
            out.append(c)
    return out


def _subquery_cond(node: exp.Expression) -> IR.SubqueryCond | None:
    """`col [NOT] IN (SELECT sub_col FROM sub_tbl WHERE <conj>)` -> SubqueryCond."""
    negated = False
    if isinstance(node, exp.Not) and isinstance(node.this, exp.In):
        node, negated = node.this, True
    if not isinstance(node, exp.In):
        return None
    col = node.this
    query = node.args.get("query")
    if not (isinstance(col, exp.Column) and isinstance(query, (exp.Select, exp.Subquery))):
        return None
    sel = query.this if isinstance(query, exp.Subquery) else query
    if not isinstance(sel, exp.Select) or len(sel.expressions) != 1:
        return None
    proj = sel.expressions[0]
    src = sel.args.get("from")
    if src is None or sel.args.get("joins"):
        return None
    # GROUP BY / HAVING / LIMIT change the member set, so lifting as plain membership would lose them
    # (`... HAVING COUNT(*) > k` -> `pk IN (SELECT fk ...)`). Abstaining is safe.
    if any(sel.args.get(k) for k in ("group", "having", "limit", "offset", "order",
                                     "distinct", "qualify")):
        return None
    tbl = src.this if hasattr(src, "this") else None
    sub_col = proj.name if isinstance(proj, exp.Column) else None
    if not (isinstance(tbl, exp.Table) and sub_col):
        return None
    sub_where: list[IR.Cond] = []
    w = sel.args.get("where")
    if isinstance(w, exp.Where):
        g = _and_group(w.this)
        if g is None:
            return None
        sub_where = g
    return IR.SubqueryCond(column=col.name, sub_table=tbl.name, sub_column=sub_col,
                           sub_where=sub_where, negated=negated)


def _selector(where: exp.Expression | None, allow_lookup: bool = False
              ) -> tuple[list[list[IR.Cond]], IR.SubqueryCond | None] | None:
    """WHERE -> (where_dnf, subquery) or None if out of grammar."""
    if where is None:
        return [], None
    cond = where.this if isinstance(where, exp.Where) else where
    # top level: a subquery membership possibly ANDed with a plain group
    sub = _subquery_cond(cond)
    if sub is not None:
        return [], sub
    # split top-level OR into <=2 groups
    groups: list[exp.Expression] = []

    def split_or(n: exp.Expression) -> None:
        if isinstance(n, exp.Or):
            split_or(n.this)
            split_or(n.expression)
        elif isinstance(n, exp.Paren):
            split_or(n.this)
        else:
            groups.append(n)

    split_or(cond)
    if len(groups) > 2:
        return _selector_dnf(cond, allow_lookup)
    dnf: list[list[IR.Cond]] = []
    subquery: IR.SubqueryCond | None = None
    for g in groups:
        # a group may itself be `sub IN (...) AND ...`; pull a single subquery out
        grp = _and_group(g, allow_lookup)
        if grp is None:
            # maybe the group is exactly a subquery membership
            s = _subquery_cond(g)
            if s is not None and subquery is None and len(groups) == 1:
                subquery = s
                continue
            return _selector_dnf(cond, allow_lookup)
        dnf.append(grp)
    return dnf, subquery


# Fallback for WHEREs the reader above can't take (>2 OR-groups, OR under AND, `c NOT IN (...)`,
# `c IS [NOT] v`): expand to a DNF of at most IR.MAX_OR_GROUPS groups, else abstain. Only runs where the
# reader returned None. Desugaring is exact in SQLite (same as surface.py `_desugar_atom`):
# `c NOT IN (v1..vn)` = `c != v1 AND ... AND c != vn`; `c IS NOT v` = `(c IS NULL) OR (c != v)`;
# `c IS v` = `c = v` inside a positive AND/OR WHERE. Atoms keep source order so a candidate identical to
# the contract's SQL lifts to the same DNF the SQL-format reader gives.

def _is_literal_node(node: exp.Expression) -> bool:
    return isinstance(node, exp.Literal) or (
        isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal)
        and not node.this.is_string)


def _dnf(node: exp.Expression, allow_lookup: bool = False) -> list[list[IR.Cond]] | None:
    cap = IR.MAX_OR_GROUPS
    if isinstance(node, exp.Paren):
        return _dnf(node.this, allow_lookup)
    if isinstance(node, exp.Or):
        a, b = _dnf(node.this, allow_lookup), _dnf(node.expression, allow_lookup)
        if a is None or b is None or len(a) + len(b) > cap:
            return None
        return a + b
    if isinstance(node, exp.And):
        a, b = _dnf(node.this, allow_lookup), _dnf(node.expression, allow_lookup)
        if a is None or b is None or len(a) * len(b) > cap:
            return None
        return [g + h for g in a for h in b]
    if isinstance(node, exp.Not) and isinstance(node.this, exp.In):
        inner = node.this
        col, members = inner.this, inner.args.get("expressions") or []
        if not (isinstance(col, exp.Column) and members and inner.args.get("query") is None):
            return None
        group = []
        for m in members:
            ok, v = _literal_py(m)
            if not ok or isinstance(m, exp.Boolean):
                return None
            group.append(IR.Cond(column=col.name, op="!=", value=v))
        return [group]
    if isinstance(node, exp.Not) and isinstance(node.this, exp.Is):
        col, rhs = node.this.this, node.this.expression
        if isinstance(col, exp.Column) and _is_literal_node(rhs):
            ok, v = _literal_py(rhs)
            if ok:
                return [[IR.Cond(column=col.name, op="is null")],
                        [IR.Cond(column=col.name, op="!=", value=v)]]
    if isinstance(node, exp.Is):
        col, rhs = node.this, node.expression
        if isinstance(col, exp.Column) and _is_literal_node(rhs):
            ok, v = _literal_py(rhs)
            if ok:
                return [[IR.Cond(column=col.name, op="=", value=v)]]
    c = _cond(node, allow_lookup)
    return [[c]] if c is not None else None


def _selector_dnf(cond: exp.Expression, allow_lookup: bool = False
                  ) -> tuple[list[list[IR.Cond]], None] | None:
    dnf = _dnf(cond, allow_lookup)
    return None if dnf is None else (dnf, None)


# ----------------------------------------------------------------- statements


def _copy_ir(tree: exp.Insert, tbl: exp.Table, cols: list[str] | None,
             allow_lookup: bool = False):
    """Row-local `INSERT INTO t (cols) SELECT ... FROM s [WHERE ...]` as a CopyIR, else None."""
    sel = tree.args.get("expression")
    if not isinstance(sel, exp.Select) or cols is None:
        return None
    if (sel.args.get("joins") or sel.args.get("group") or sel.args.get("having")
            or sel.args.get("distinct") or sel.args.get("order") or sel.args.get("limit")
            or sel.args.get("with") or sel.find(exp.AggFunc)):
        return None
    frm = sel.args.get("from")
    src = frm.this if frm is not None else None
    if not isinstance(src, exp.Table) or len(frm.expressions or []) > 0:
        return None
    vals: list[IR.ValueExpr] = []
    for e in sel.expressions:
        node = e.this if isinstance(e, exp.Alias) else e
        if isinstance(node, exp.Star):
            return None
        ve = _value_expr(node)
        if ve is None or ve.kind == "scalar_subquery":
            return None
        vals.append(ve)
    if len(vals) != len(cols):
        return None
    selector = _selector(sel.args.get("where"), allow_lookup)
    if selector is None:
        return None
    dnf, sub = selector
    return IR.CopyIR(table=tbl.name, source=src.name, columns=list(cols), values=vals,
                     where_dnf=dnf, subquery=sub)


def extract_ir(sql: str, dialect=None, allow_copy: bool = False, allow_lookup: bool = False,
               shape_for=None, unspecified_insert: frozenset[str] = frozenset()):
    """One SQL statement -> IR, or None if it's outside the grammar.

    - `allow_copy`: also lift row-local INSERT ... SELECT (CopyIR). Off by default.
    - `allow_lookup`: lift keyed scalar reads. Off by default.
    - `shape_for(table)`: catalog for positional INSERTs; without it they give None.
    - `unspecified_insert`: VALUES slots whose expressions are left out of the payload (literals stay).
      The caller has to keep this mask when comparing, and check the SQL is valid itself."""
    from specdb.dialect.base import resolve
    try:
        tree = resolve(dialect).parse(sql)
    except sqlglot.ParseError:
        return None

    if isinstance(tree, exp.Update):
        if tree.args.get("from") or tree.find(exp.Join):
            return None
        tbl = tree.args.get("this")
        if not isinstance(tbl, exp.Table):
            return None
        assigns: list[IR.Assign] = []
        for eq in tree.args.get("expressions") or []:
            if not (isinstance(eq, exp.EQ) and isinstance(eq.this, exp.Column)):
                return None
            ve = _value_expr(eq.expression, allow_lookup)
            if ve is None:
                return None
            assigns.append(IR.Assign(column=eq.this.name, expr=ve))
        if not assigns:
            return None
        sel = _selector(tree.args.get("where"), allow_lookup)
        if sel is None:
            return None
        dnf, sub = sel
        version = (IR.SCALAR_SUBQUERY_IR_VERSION
                   if any(a.expr.kind == "scalar_subquery" for a in assigns)
                   or any(isinstance(c.value, IR.ScalarSubquery) for g in dnf for c in g)
                   else IR.IR_VERSION)
        return IR.UpdateIR(table=tbl.name, assignments=assigns, where_dnf=dnf,
                           subquery=sub, ir_version=version)

    if isinstance(tree, exp.Delete):
        if tree.find(exp.Join):
            return None
        tbl = tree.args.get("this")
        if not isinstance(tbl, exp.Table):
            return None
        sel = _selector(tree.args.get("where"), allow_lookup)
        if sel is None:
            return None
        dnf, sub = sel
        version = (IR.SCALAR_SUBQUERY_IR_VERSION
                   if any(isinstance(c.value, IR.ScalarSubquery) for g in dnf for c in g)
                   else IR.IR_VERSION)
        return IR.DeleteIR(table=tbl.name, where_dnf=dnf, subquery=sub,
                           ir_version=version)

    if isinstance(tree, exp.Insert):
        if not resolve(dialect).plain_insert(tree):
            return None  # OR IGNORE / REPLACE / upsert / RETURNING: InsertIR can't say these
        schema = tree.args.get("this")
        if isinstance(schema, exp.Schema):
            tbl = schema.this
            cols = [c.name for c in schema.expressions]
        elif isinstance(schema, exp.Table):
            tbl, cols = schema, None
        else:
            return None
        if not isinstance(tbl, exp.Table):
            return None
        if cols is None:
            # positional INSERT needs the catalog; never make up col0/col1
            cols = resolve(dialect).insert_columns(shape_for(tbl.name)) if shape_for else None
            if cols is None:
                return None
        if len({identifier_key(c) for c in cols}) != len(cols):
            return None
        values = tree.args.get("expression")
        if isinstance(values, exp.Select) and allow_copy:
            return _copy_ir(tree, tbl, cols, allow_lookup)
        if not isinstance(values, exp.Values):
            return None  # INSERT ... SELECT out of grammar
        rows: list[dict[str, Any]] = []
        for tup in values.expressions:
            if not isinstance(tup, exp.Tuple):
                return None
            payload = tup.expressions
            names = cols
            if len(payload) != len(names):
                return None
            row: dict[str, Any] = {}
            for name, lit in zip(names, payload):
                ok, v = _literal_py(lit)
                if identifier_key(name) in unspecified_insert and not ok:
                    continue  # unspecified slot holding an expression: leave it out
                if not ok and allow_lookup:
                    v = _lookup(lit)
                    ok = v is not None
                if not ok:
                    return None
                row[name] = v
            rows.append(row)
        if not rows:
            return None
        return IR.InsertIR(table=tbl.name, rows=rows)

    return None
