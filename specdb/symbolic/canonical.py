"""Canonical form of a WHERE predicate, via meaning-preserving rewrites only (AND/OR reorder, IN / BETWEEN
expansion, integer-boundary shift, literal normalization).

bounded.py uses it to key scalar subqueries: equal forms mean the same predicate; different forms say nothing.
"""

from __future__ import annotations

import sqlglot.expressions as exp

from specdb.symbolic.solver import Col


# ------------------------------------------------------------- literals


def _canon_lit(node: exp.Expression):
    """Canonical literal: strings stay strings, numbers collapse (900 == 900.0). Non-literals are opaque."""
    if isinstance(node, exp.Null):
        return ("null",)
    if isinstance(node, exp.Boolean):
        return ("n", 1 if node.this else 0)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        inner = _canon_lit(node.this)
        return ("n", -inner[1]) if inner[0] == "n" else ("raw", node.sql())
    if not isinstance(node, exp.Literal):
        return ("expr", "".join(node.sql(dialect="sqlite").split()).lower())
    if node.is_string:
        return ("s", node.this)
    txt = node.this
    try:
        v = float(txt)
        return ("n", int(v) if v.is_integer() else v)
    except ValueError:
        return ("s", txt)


# ------------------------------------------------------------- atoms

_OPS = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=",
        exp.LT: "<", exp.LTE: "<="}
_MIRROR = {">": "<", "<": ">", ">=": "<=", "<=": ">=", "=": "=", "!=": "!="}


def _int_shift(op: str, lit):
    """On ints, >k == >=k+1 and <k == <=k-1 -> one normal form."""
    if lit[0] != "n" or not isinstance(lit[1], int):
        return op, lit
    if op == ">":
        return ">=", ("n", lit[1] + 1)
    if op == "<":
        return "<=", ("n", lit[1] - 1)
    return op, lit


def _canon_cmp(node: exp.Binary, shape: dict[str, Col] | None):
    op = _OPS[type(node)]
    lhs, rhs = node.this, node.expression
    if isinstance(lhs, exp.Column) and not isinstance(rhs, exp.Column):
        col, lit_node = lhs.name, rhs
    elif isinstance(rhs, exp.Column) and not isinstance(lhs, exp.Column):
        col, lit_node, op = rhs.name, lhs, _MIRROR[op]
    else:
        return ("raw", "".join(node.sql(dialect="sqlite").split()).lower())
    lit = _canon_lit(lit_node)
    if shape and col.lower() in shape and shape[col.lower()].sort == "int" \
            and op in (">", "<"):
        op, lit = _int_shift(op, lit)
    return ("cmp", col.lower(), op, lit)


# ------------------------------------------------------------- predicates


def _flatten(node: exp.Expression, cls) -> list[exp.Expression]:
    if isinstance(node, exp.Paren):
        return _flatten(node.this, cls)
    if isinstance(node, cls):
        return _flatten(node.this, cls) + _flatten(node.expression, cls)
    return [node]


def _canon_pred(node: exp.Expression, shape):
    if isinstance(node, exp.Paren):
        return _canon_pred(node.this, shape)
    if isinstance(node, exp.And):
        kids = sorted((_canon_pred(k, shape) for k in _flatten(node, exp.And)), key=repr)
        return kids[0] if len(kids) == 1 else ("and", tuple(kids))
    if isinstance(node, exp.Or):
        kids = sorted((_canon_pred(k, shape) for k in _flatten(node, exp.Or)), key=repr)
        return kids[0] if len(kids) == 1 else ("or", tuple(kids))
    if isinstance(node, exp.Not):
        return ("not", _canon_pred(node.this, shape))
    if isinstance(node, exp.Is):
        if isinstance(node.expression, exp.Null) and isinstance(node.this, exp.Column):
            return ("isnull", node.this.name.lower())
        return ("raw", "".join(node.sql(dialect="sqlite").split()).lower())
    if isinstance(node, exp.In):
        if node.args.get("query") is not None or not isinstance(node.this, exp.Column):
            return ("raw", "".join(node.sql(dialect="sqlite").split()).lower())
        col = node.this
        atoms = sorted((_canon_cmp(exp.EQ(this=col.copy(), expression=e.copy()), shape)
                        for e in node.expressions), key=repr)
        return atoms[0] if len(atoms) == 1 else ("or", tuple(atoms))
    if isinstance(node, exp.Between):
        col = node.this
        lo = _canon_cmp(exp.GTE(this=col.copy(), expression=node.args["low"].copy()), shape)
        hi = _canon_cmp(exp.LTE(this=col.copy(), expression=node.args["high"].copy()), shape)
        return ("and", tuple(sorted((lo, hi), key=repr)))
    if type(node) in _OPS:
        return _canon_cmp(node, shape)
    return ("raw", "".join(node.sql(dialect="sqlite").split()).lower())
