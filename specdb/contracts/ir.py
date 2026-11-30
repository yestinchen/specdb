"""The contract IR: one UPDATE / DELETE / INSERT on one table.

- SET: literal, another column, `col op literal`, or a scalar subquery (one column, optional
  MIN/MAX/SUM/AVG/COUNT, one table, optional AND of literal conditions)
- WHERE: OR of AND groups (`where_dnf`, at most MAX_OR_GROUPS) of `col op literal`, IN (2-4 values),
  LIKE (prefix%, %suffix, %infix% only), BETWEEN, IS [NOT] NULL; plus at most one
  `col [NOT] IN (SELECT ...)` scope
- INSERT: 1-3 rows of literals

Correlated subqueries can be represented, but no extractor grammar writes them.
`render_sql` is deterministic. `to_dict` / `from_dict` serialize; `from_dict` also reads a flat `where`,
and no `op` means UPDATE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from specdb.dialect.base import identifier_key


IR_VERSION = 2
SCALAR_SUBQUERY_IR_VERSION = 4
SUB_ALIAS = "s"   # alias of a correlated subquery's table

_CMP = {"=", "!=", "<", "<=", ">", ">="}
_NULL_OPS = {"is null", "is not null"}
_SET_OPS = {"in", "like", "between"}
VALID_OPS = _CMP | _NULL_OPS | _SET_OPS

_ARITH_OPS = {"+", "-", "*", "/"}

# max OR-groups in a contract's DNF. Bigger expansions are rejected (fails closed); below it any AND/OR
# nesting gets expanded into `where_dnf`.
MAX_OR_GROUPS = 16


# ---------------------------------------------------------------- value exprs


@dataclass(frozen=True, eq=False)
class Lookup:
    """One column read by literal equality keys. A value, not a scope. The verifier checks the keys
    are unique; the grammar doesn't assume it."""
    table: str
    column: str
    keys: tuple[tuple[str, Any], ...]

    kind = "lookup"

    def __post_init__(self):
        if not all(isinstance(s, str) and s for s in (self.table, self.column)):
            raise ValueError("lookup needs table and column")
        if not isinstance(self.keys, (tuple, list)) or not self.keys:
            raise ValueError("lookup needs literal equality keys")
        pairs = []
        for pair in self.keys:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("lookup key needs [column, literal]")
            col, val = pair
            if not isinstance(col, str) or not col or not isinstance(val, (str, int, float, bool, type(None))):
                raise ValueError("lookup key needs [column, literal]")
            if isinstance(val, float) and not isfinite(val):
                raise ValueError("lookup key needs a finite number")
            pairs.append((identifier_key(col), val))
        object.__setattr__(self, "table", identifier_key(self.table))
        object.__setattr__(self, "column", identifier_key(self.column))
        # dedup by type too: 1 and 1.0 can compare differently against a stored key
        unique = {(c, type(v), repr(v)): (c, v) for c, v in pairs}
        object.__setattr__(self, "keys", tuple(sorted(unique.values(), key=lambda p: (p[0], type(p[1]).__name__, repr(p[1])))))

    def _identity(self):
        return self.table, self.column, tuple((c, type(v), repr(v)) for c, v in self.keys)

    def __eq__(self, other):
        return isinstance(other, Lookup) and self._identity() == other._identity()

    def __hash__(self):
        return hash(self._identity())


def _parse_lookup(raw: dict[str, Any]) -> Lookup:
    if set(raw) != {"kind", "table", "column", "keys"} or raw.get("kind") != "lookup":
        raise ValueError("malformed lookup")
    return Lookup(raw["table"], raw["column"], raw["keys"])


def _lookup_to_dict(value: Lookup) -> dict[str, Any]:
    return {"kind": "lookup", "table": value.table, "column": value.column,
            "keys": [list(p) for p in value.keys]}


def lookups(ir) -> list[Lookup]:
    """All value reads of a statement, in source order."""
    if isinstance(ir, InsertIR):
        values = [v for row in ir.rows for v in row.values()]
    else:
        values = [a.expr for a in getattr(ir, "assignments", [])]
        values += list(getattr(ir, "values", []))
        values += [c.value for group in getattr(ir, "where_dnf", []) for c in group]
    return [v for v in values if isinstance(v, Lookup)]


@dataclass
class ScalarSubquery:
    """Uncorrelated single-table scalar SELECT used as a value expression."""

    sub_table: str
    sub_column: str
    aggregate: str | None = None
    sub_where: list["Cond"] = field(default_factory=list)
    links: list[list[str]] = field(default_factory=list)   # correlation: [[inner, outer]]


@dataclass
class ValueExpr:
    """The right-hand side of a SET assignment.

    kind == "literal": a bare literal (`value`).
    kind == "column" : copy another column of the same row (`column`).
    kind == "arith"  : `column op value`, op in + - * /, `value` a literal.
    """

    kind: str
    value: Any = None
    column: str | None = None
    op: str | None = None
    subquery: ScalarSubquery | None = None


@dataclass
class Assign:
    column: str
    expr: ValueExpr | Lookup

    @property
    def value(self) -> Any:
        """Literal payload of a plain literal assignment, else None."""
        return self.expr.value if self.expr.kind == "literal" else None


# ------------------------------------------------------------------- selector


@dataclass
class Cond:
    column: str
    op: str
    value: Any = None  # ignored for the "is null" / "is not null" ops
    lhs: "ScalarSubquery | None" = None  # a subquery on the left; column == ""


@dataclass
class SubqueryCond:
    """`col [NOT] IN (SELECT sub_col FROM sub_tbl WHERE ...)`, `sub_where` an AND over sub_tbl's
    own columns. Not row-local, so the symbolic check abstains on it."""

    column: str
    sub_table: str
    sub_column: str
    sub_where: list[Cond] = field(default_factory=list)
    negated: bool = False
    kind: str = "in"                                        # "in" | "exists"
    links: list[list[str]] = field(default_factory=list)   # correlation: [[inner, outer]]


# ---------------------------------------------------------------- statements


@dataclass
class UpdateIR:
    table: str
    assignments: list[Assign]
    where_dnf: list[list[Cond]] = field(default_factory=list)
    subquery: SubqueryCond | None = None
    ir_version: int = IR_VERSION

    @property
    def where(self) -> list[Cond]:
        """The first AND-group."""
        return self.where_dnf[0] if self.where_dnf else []


@dataclass
class DeleteIR:
    table: str
    where_dnf: list[list[Cond]] = field(default_factory=list)
    subquery: SubqueryCond | None = None
    ir_version: int = IR_VERSION

    @property
    def where(self) -> list[Cond]:
        return self.where_dnf[0] if self.where_dnf else []


@dataclass
class InsertIR:
    table: str
    rows: list[dict[str, Any]]  # 1-3 tuples, VALUES only
    ir_version: int = IR_VERSION


@dataclass
class CopyIR:
    """`INSERT INTO t (cols) SELECT vals FROM src WHERE ...`: one target row per selected source row.
    Each val is a source column, a literal or `col op literal`. No joins, aggregates, DISTINCT,
    ORDER BY / LIMIT or subqueries."""
    table: str
    source: str
    columns: list[str]
    values: list[ValueExpr]
    where_dnf: list[list[Cond]] = field(default_factory=list)
    subquery: SubqueryCond | None = None
    ir_version: int = IR_VERSION

    @property
    def where(self) -> list[Cond]:
        return self.where_dnf[0] if self.where_dnf else []


# ----------------------------------------------------------------- rendering


def _qid(name: str) -> str:
    """A quoted SQL identifier; an embedded double quote is doubled."""
    return '"' + str(name).replace('"', '""') + '"'


def _render_literal(value: Any) -> str:
    if isinstance(value, Lookup):
        keys = " AND ".join(f'{_qid(c)} = {_render_literal(v)}' for c, v in value.keys)
        return f'(SELECT {_qid(value.column)} FROM {_qid(value.table)} WHERE {keys})'
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    s = str(value).replace("'", "''")
    return f"'{s}'"


def _render_value_expr(e: ValueExpr | Lookup, outer: str | None = None) -> str:
    if isinstance(e, Lookup):
        return _render_literal(e)
    if e.kind == "scalar_subquery" and e.subquery is not None:
        return _render_scalar_subquery(e.subquery, outer)
    if e.kind == "column":
        return f'{_qid(e.column)}'
    if e.kind == "arith":
        return f'{_qid(e.column)} {e.op} {_render_literal(e.value)}'
    return _render_literal(e.value)


def _col_ref(column: str, qual: str | None) -> str:
    return f'{_qid(qual)}.{_qid(column)}' if qual else f'{_qid(column)}'


def _render_cond(c: Cond, qual: str | None = None, outer: str | None = None) -> str:
    """One atom. `qual` and `outer` only matter inside a correlated subquery."""
    op = c.op.lower().strip()
    lhs = (_render_scalar_subquery(c.lhs, outer) if c.lhs is not None
           else _col_ref(c.column, qual))
    if op == "is null":
        return f'{lhs} IS NULL'
    if op == "is not null":
        return f'{lhs} IS NOT NULL'
    if op == "in":
        members = ", ".join(_render_literal(v) for v in (c.value or []))
        return f'{lhs} IN ({members})'
    if op == "between":
        lo, hi = c.value
        return f'{lhs} BETWEEN {_render_literal(lo)} AND {_render_literal(hi)}'
    if op == "like":
        return f'{lhs} LIKE {_render_literal(c.value)}'
    rhs = (_render_scalar_subquery(c.value, outer)
           if isinstance(c.value, ScalarSubquery) else _render_literal(c.value))
    return f'{lhs} {op} {rhs}'


def _render_group(group: list[Cond], outer: str | None = None) -> str:
    return " AND ".join(_render_cond(c, outer=outer) for c in group)


def _render_dnf(where_dnf: list[list[Cond]], outer: str | None = None) -> str:
    groups = [g for g in where_dnf if g]
    if not groups:
        return ""
    if len(groups) == 1:
        return _render_group(groups[0], outer)
    return " OR ".join(f"({_render_group(g, outer)})" for g in groups)


def _render_links(links: list[list[str]], outer: str | None) -> list[str]:
    if links and not outer:
        raise ValueError("correlated subquery rendered without its outer table")
    return [f'{_qid(SUB_ALIAS)}.{_qid(inner)} = {_qid(outer)}.{_qid(out)}' for inner, out in links]


def _render_subquery(s: SubqueryCond, outer: str | None = None) -> str:
    if s.kind == "exists":
        conds = _render_links(s.links, outer) + [
            _render_cond(c, qual=SUB_ALIAS) for c in s.sub_where]
        inner = f'SELECT 1 FROM {_qid(s.sub_table)} AS {_qid(SUB_ALIAS)}'
        if conds:
            inner += " WHERE " + " AND ".join(conds)
        return f'{"NOT EXISTS" if s.negated else "EXISTS"} ({inner})'
    inner = f'SELECT {_qid(s.sub_column)} FROM {_qid(s.sub_table)}'
    if s.sub_where:
        inner += " WHERE " + " AND ".join(_render_cond(c) for c in s.sub_where)
    op = "NOT IN" if s.negated else "IN"
    return f'{_qid(s.column)} {op} ({inner})'


def _render_scalar_subquery(s: ScalarSubquery, outer: str | None = None) -> str:
    if not s.links:                      # the uncorrelated form
        projected = "*" if s.sub_column == "*" else f'{_qid(s.sub_column)}'
        if s.aggregate:
            projected = f'{s.aggregate.upper()}({projected})'
        inner = f'SELECT {projected} FROM {_qid(s.sub_table)}'
        if s.sub_where:
            inner += " WHERE " + " AND ".join(_render_cond(c) for c in s.sub_where)
        return f"({inner})"
    projected = "*" if s.sub_column == "*" else f'{_qid(SUB_ALIAS)}.{_qid(s.sub_column)}'
    if s.aggregate:
        projected = f'{s.aggregate.upper()}({projected})'
    conds = _render_links(s.links, outer) + [
        _render_cond(c, qual=SUB_ALIAS) for c in s.sub_where]
    return (f'(SELECT {projected} FROM {_qid(s.sub_table)} AS {_qid(SUB_ALIAS)} '
            f'WHERE {" AND ".join(conds)})')


def _render_selector(where_dnf: list[list[Cond]], subquery: SubqueryCond | None,
                     outer: str | None = None) -> str:
    """WHERE body without the keyword: the DNF groups plus the optional membership scope."""
    parts: list[str] = []
    dnf = _render_dnf(where_dnf, outer)
    if dnf:
        multi = len([g for g in where_dnf if g]) > 1
        parts.append(f"({dnf})" if (subquery and multi) else dnf)
    if subquery is not None:
        parts.append(_render_subquery(subquery, outer))
    return " AND ".join(parts)


def render_update(ir: UpdateIR) -> str:
    sets = ", ".join(f'{_qid(a.column)} = {_render_value_expr(a.expr, ir.table)}'
                     for a in ir.assignments)
    sql = f'UPDATE {_qid(ir.table)} SET {sets}'
    sel = _render_selector(ir.where_dnf, ir.subquery, ir.table)
    if sel:
        sql += " WHERE " + sel
    return sql


def render_delete(ir: DeleteIR) -> str:
    sql = f'DELETE FROM {_qid(ir.table)}'
    sel = _render_selector(ir.where_dnf, ir.subquery, ir.table)
    if sel:
        sql += " WHERE " + sel
    return sql


def _insert_columns(rows: list[dict[str, Any]]) -> list[str]:
    cols: list[str] = []
    for row in rows:
        for k in row:
            if k not in cols:
                cols.append(k)
    return cols


def render_insert(ir: InsertIR) -> str:
    cols = _insert_columns(ir.rows)
    col_sql = ", ".join(f'{_qid(c)}' for c in cols)
    tuples = ", ".join(
        "(" + ", ".join(_render_literal(row.get(c)) for c in cols) + ")"
        for row in ir.rows
    )
    return f'INSERT INTO {_qid(ir.table)} ({col_sql}) VALUES {tuples}'


def render_copy(ir: CopyIR) -> str:
    cols = ", ".join(f'{_qid(c)}' for c in ir.columns)
    vals = ", ".join(_render_value_expr(v, ir.source) for v in ir.values)
    sql = f'INSERT INTO {_qid(ir.table)} ({cols}) SELECT {vals} FROM {_qid(ir.source)}'
    sel = _render_selector(ir.where_dnf, ir.subquery, ir.source)
    if sel:
        sql += " WHERE " + sel
    return sql


def render_sql(ir: UpdateIR | DeleteIR | InsertIR) -> str:
    """Deterministic SQL for any IR. This string is the gold."""
    if isinstance(ir, CopyIR):
        return render_copy(ir)
    if isinstance(ir, DeleteIR):
        return render_delete(ir)
    if isinstance(ir, InsertIR):
        return render_insert(ir)
    return render_update(ir)


def op_of(ir: UpdateIR | DeleteIR | InsertIR) -> str:
    if isinstance(ir, CopyIR):
        return "copy"
    if isinstance(ir, DeleteIR):
        return "delete"
    if isinstance(ir, InsertIR):
        return "insert"
    return "update"


# ------------------------------------------------------------------- parsing


_LIKE_ONE = ("%",)


def valid_like_pattern(p: Any) -> bool:
    """Only prefix% / %suffix / %infix% -- what instance synthesis and the z3 string encoding
    can handle. No bare '%', no '%' in the middle, no '_'."""
    if not isinstance(p, str) or not p:
        return False
    if "_" in p:
        return False
    if p.count("%") == 0 or p == "%":
        return False
    pre, suf = p.startswith("%"), p.endswith("%")
    body = p.strip("%")
    if "%" in body or not body:
        return False
    if pre and suf:
        return p.count("%") == 2
    if pre or suf:
        return p.count("%") == 1
    return False


def _parse_value_expr(a: dict[str, Any]) -> ValueExpr | Lookup:
    """SET value from an assignment dict: nested `{"expr": ...}`, inline arith/column, or a bare literal."""
    e = a.get("expr")
    if isinstance(e, dict):
        kind = str(e.get("kind", "literal"))
        if kind == "lookup":
            return _parse_lookup(e)
        if kind == "scalar_subquery":
            return ValueExpr(kind=kind, subquery=_parse_scalar_subquery(e))
        if kind == "arith":
            op = e.get("op")
            if op not in _ARITH_OPS or not e.get("column"):
                raise ValueError("bad arith expr")
            return ValueExpr(kind="arith", column=e["column"], op=op, value=e.get("value"))
        if kind == "column":
            if not e.get("column"):
                raise ValueError("column expr without source column")
            return ValueExpr(kind="column", column=e["column"])
        return ValueExpr(kind="literal", value=e.get("value"))
    src = a.get("source_column") or a.get("from_column") or a.get("column_source")
    op = a.get("op")
    if op in _ARITH_OPS and src:
        return ValueExpr(kind="arith", column=src, op=op, value=a.get("value"))
    if src:
        return ValueExpr(kind="column", column=src)
    return ValueExpr(kind="literal", value=a.get("value"))


def _parse_links(raw: Any) -> list[list[str]]:
    out = []
    for pair in (raw or []):
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(pair)):
            raise ValueError(f"bad correlation link: {pair!r}")
        out.append([str(pair[0]), str(pair[1])])
    return out


def _parse_cond(c: dict[str, Any]) -> Cond | None:
    lhs_raw = c.get("lhs") if isinstance(c, dict) else None
    if not isinstance(c, dict) or not (c.get("column") or isinstance(lhs_raw, dict)):
        return None
    op = str(c.get("op", "=")).lower().strip()
    # models write both
    if op == "<>":
        op = "!="
    if op not in VALID_OPS:
        raise ValueError(f"bad op: {op}")
    val = c.get("value")
    if isinstance(val, dict) and val.get("kind") == "lookup":
        if op != "=" or lhs_raw is not None:
            raise ValueError("lookup requires column = lookup")
        val = _parse_lookup(val)
    if isinstance(val, dict) and val.get("kind") == "scalar_subquery":
        if op not in _CMP:
            raise ValueError("scalar subquery requires a comparison operator")
        val = _parse_scalar_subquery(val)
    if op == "in":
        if not isinstance(val, list) or not (2 <= len(val) <= 4):
            raise ValueError("IN needs a list of 2-4 literals")
    elif op == "between":
        if not isinstance(val, list) or len(val) != 2:
            raise ValueError("BETWEEN needs [low, high]")
    elif op == "like":
        if not valid_like_pattern(val):
            raise ValueError(f"unsupported LIKE mask: {val!r}")
    lhs = None
    if isinstance(lhs_raw, dict):
        if op not in _CMP:
            raise ValueError("a subquery left-hand side requires a comparison operator")
        lhs = _parse_scalar_subquery(lhs_raw)
    return Cond(column=c.get("column") or "", op=op, value=val, lhs=lhs)


def _parse_scalar_subquery(raw: dict[str, Any]) -> ScalarSubquery:
    for key in ("sub_table", "sub_column"):
        if not raw.get(key):
            raise ValueError(f"scalar subquery missing {key}")
    aggregate = raw.get("aggregate")
    if aggregate is not None:
        aggregate = str(aggregate).lower()
        if aggregate not in {"min", "max", "sum", "avg", "count"}:
            raise ValueError(f"unsupported scalar aggregate: {aggregate}")
    if raw["sub_column"] == "*" and aggregate != "count":
        raise ValueError("'*' projection requires COUNT")
    return ScalarSubquery(
        sub_table=raw["sub_table"], sub_column=raw["sub_column"],
        aggregate=aggregate, sub_where=_parse_group(raw.get("sub_where")),
        links=_parse_links(raw.get("links")),
    )


def _parse_group(raw: Any) -> list[Cond]:
    out: list[Cond] = []
    for c in (raw or []):
        cond = _parse_cond(c)
        if cond is not None:
            out.append(cond)
    return out


def _parse_dnf(d: dict[str, Any]) -> list[list[Cond]]:
    if isinstance(d.get("where_dnf"), list):
        groups = [_parse_group(g) for g in d["where_dnf"]]
    else:  # the flat form: a single AND-group under "where"
        groups = [_parse_group(d.get("where"))]
    groups = [g for g in groups if g]
    if len(groups) > MAX_OR_GROUPS:
        raise ValueError(f"where_dnf allows at most {MAX_OR_GROUPS} OR-groups")
    return groups


def _parse_subquery(d: dict[str, Any]) -> SubqueryCond | None:
    s = d.get("subquery")
    if not isinstance(s, dict):
        return None
    kind = str(s.get("kind", "in")).lower()
    if kind not in ("in", "exists"):
        raise ValueError(f"bad subquery kind {kind}")
    for k in (("sub_table",) if kind == "exists" else ("column", "sub_table", "sub_column")):
        if not s.get(k):
            raise ValueError(f"subquery missing {k}")
    return SubqueryCond(
        column=s.get("column") or "",
        sub_table=s["sub_table"],
        sub_column=s.get("sub_column") or "",
        sub_where=_parse_group(s.get("sub_where")),
        negated=bool(s.get("negated")),
        kind=kind,
        links=_parse_links(s.get("links")),
    )


def _parse_assignments(d: dict[str, Any]) -> list[Assign]:
    raw = d.get("assignments") or d.get("set") or []
    assigns: list[Assign] = []
    for a in raw:
        if not isinstance(a, dict) or not a.get("column"):
            continue
        assigns.append(Assign(column=a["column"], expr=_parse_value_expr(a)))
    return assigns


def from_dict(d: dict[str, Any]) -> UpdateIR | DeleteIR | InsertIR:
    """Parse one IR dict; ValueError if malformed. No `op` means UPDATE.

    The input is model output, so a KeyError/TypeError from a badly shaped field is re-raised as
    ValueError: callers only need to catch ValueError."""
    try:
        return _from_dict(d)
    except (KeyError, TypeError) as e:
        raise ValueError(f"malformed IR: {type(e).__name__}: {e}") from e


def _from_dict(d: dict[str, Any]) -> UpdateIR | DeleteIR | InsertIR:
    table = d.get("table")
    if not isinstance(table, str) or not table:
        raise ValueError("missing table")
    op = str(d.get("op", "update")).lower().strip()
    ver = int(d.get("ir_version", 1 if "where_dnf" not in d and "op" not in d else IR_VERSION))

    if op == "insert":
        rows = d.get("rows") or []
        rows = [r for r in rows if isinstance(r, dict) and r]
        if not (1 <= len(rows) <= 3):
            raise ValueError("insert needs 1-3 row tuples")
        rows = [{k: _parse_lookup(v) if isinstance(v, dict) else v
                 for k, v in row.items()} for row in rows]
        return InsertIR(table=table, rows=rows, ir_version=ver)

    if op == "delete":
        return DeleteIR(table=table, where_dnf=_parse_dnf(d),
                        subquery=_parse_subquery(d), ir_version=ver)

    if op == "copy":
        cols = d.get("columns") or []
        vals = [_parse_value_expr({"expr": v} if isinstance(v, dict) else {"value": v})
                for v in d.get("values") or []]
        if not d.get("source") or not cols or len(cols) != len(vals):
            raise ValueError("copy needs source, columns and one value per column")
        return CopyIR(table=table, source=d["source"], columns=list(cols), values=vals,
                      where_dnf=_parse_dnf(d), subquery=_parse_subquery(d), ir_version=ver)

    assigns = _parse_assignments(d)
    if not assigns:
        raise ValueError("no assignments")
    return UpdateIR(table=table, assignments=assigns, where_dnf=_parse_dnf(d),
                    subquery=_parse_subquery(d), ir_version=ver)


# ------------------------------------------------------------- serialization


def _value_expr_to_dict(e: ValueExpr | Lookup) -> dict[str, Any]:
    if isinstance(e, Lookup):
        return _lookup_to_dict(e)
    if e.kind == "scalar_subquery" and e.subquery is not None:
        return _scalar_subquery_to_dict(e.subquery)
    if e.kind == "arith":
        return {"kind": "arith", "column": e.column, "op": e.op, "value": e.value}
    if e.kind == "column":
        return {"kind": "column", "column": e.column}
    return {"kind": "literal", "value": e.value}


def _assign_to_dict(a: Assign) -> dict[str, Any]:
    if a.expr.kind == "literal":  # the flat form for a plain literal
        return {"column": a.column, "value": a.expr.value}
    return {"column": a.column, "expr": _value_expr_to_dict(a.expr)}


def _cond_to_dict(c: Cond) -> dict[str, Any]:
    if c.op in _NULL_OPS:
        out = {"column": c.column, "op": c.op}
    else:
        value = (_lookup_to_dict(c.value) if isinstance(c.value, Lookup) else
                 _scalar_subquery_to_dict(c.value) if isinstance(c.value, ScalarSubquery) else c.value)
        out = {"column": c.column, "op": c.op, "value": value}
    if c.lhs is not None:
        out["lhs"] = _scalar_subquery_to_dict(c.lhs)
    return out


def _scalar_subquery_to_dict(s: ScalarSubquery) -> dict[str, Any]:
    out = {
        "kind": "scalar_subquery", "sub_table": s.sub_table,
        "sub_column": s.sub_column, "aggregate": s.aggregate,
        "sub_where": [_cond_to_dict(c) for c in s.sub_where],
    }
    if s.links:
        out["links"] = [list(p) for p in s.links]
    return out


def _subquery_to_dict(s: SubqueryCond) -> dict[str, Any]:
    out = {
        "column": s.column,
        "sub_table": s.sub_table,
        "sub_column": s.sub_column,
        "sub_where": [_cond_to_dict(c) for c in s.sub_where],
        "negated": s.negated,
    }
    if s.kind != "in":
        out["kind"] = s.kind
    if s.links:
        out["links"] = [list(p) for p in s.links]
    return out


def to_dict(ir: UpdateIR | DeleteIR | InsertIR) -> dict[str, Any]:
    """Round-trippable dict for an IR."""
    if isinstance(ir, InsertIR):
        return {"op": "insert", "ir_version": ir.ir_version,
                "table": ir.table, "rows": [{k: _lookup_to_dict(v) if isinstance(v, Lookup) else v
                                            for k, v in r.items()} for r in ir.rows]}
    if isinstance(ir, CopyIR):
        out = {"op": "copy", "ir_version": ir.ir_version, "table": ir.table,
               "source": ir.source, "columns": list(ir.columns),
               "values": [_value_expr_to_dict(v) for v in ir.values],
               "where_dnf": [[_cond_to_dict(c) for c in g] for g in ir.where_dnf]}
        if ir.subquery is not None:
            out["subquery"] = _subquery_to_dict(ir.subquery)
        return out
    where_dnf = [[_cond_to_dict(c) for c in g] for g in ir.where_dnf]
    out: dict[str, Any] = {
        "op": op_of(ir),
        "ir_version": ir.ir_version,
        "table": ir.table,
        "where_dnf": where_dnf,
    }
    # a single group is mirrored to the flat `where` key
    if len(where_dnf) == 1:
        out["where"] = where_dnf[0]
    if ir.subquery is not None:
        out["subquery"] = _subquery_to_dict(ir.subquery)
    if isinstance(ir, UpdateIR):
        out["assignments"] = [_assign_to_dict(a) for a in ir.assignments]
    return out


# ------------------------------------------------------- guided-decoding schema

def ir_json_schema(allow_lookup: bool = False) -> dict[str, Any]:
    """JSON Schema for constrained decoding (vLLM `response_format`).

    One shape per op: with a single loose schema a derailing UPDATE emitted legal but useless JSON.
    `where_dnf` is capped at 2 groups here on purpose (that's the extractor's grammar), even though
    `from_dict` takes up to MAX_OR_GROUPS. A conforming object can still fail `from_dict` (e.g. LIKE masks),
    so parse defensively. `allow_lookup` adds keyed reads."""
    scalar = {"type": ["string", "number", "boolean", "null"]}
    lookup = {"type": "object", "properties": {
        "kind": {"const": "lookup"}, "table": {"type": "string", "minLength": 1},
        "column": {"type": "string", "minLength": 1},
        "keys": {"type": "array", "minItems": 1, "items": {
            "type": "array", "prefixItems": [{"type": "string", "minLength": 1}, scalar],
            "minItems": 2, "maxItems": 2}}},
        "required": ["kind", "table", "column", "keys"], "additionalProperties": False}
    scalar_subquery = {
        "type": "object",
        "properties": {
            "kind": {"const": "scalar_subquery"},
            "sub_table": {"type": "string"},
            "sub_column": {"type": "string"},
            "aggregate": {"type": ["string", "null"],
                          "enum": ["min", "max", "sum", "avg", "count", None]},
            "sub_where": {"type": "array"},
        },
        "required": ["kind", "sub_table", "sub_column"],
        "additionalProperties": False,
    }
    values = [scalar, scalar_subquery] + ([lookup] if allow_lookup else [])
    cond = {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "op": {"enum": sorted(VALID_OPS)},
            "value": {"anyOf": [*values,
                                {"type": "array", "items": scalar,
                                 "minItems": 2, "maxItems": 4}]},
        },
        "required": ["column", "op"],
        "additionalProperties": False,
    }
    # `expr` allows every kind from_dict parses. A model writing `col = col + 10` reaches for `expr`; if only
    # the subquery kind were allowed, decoding would force `(SELECT col FROM t)` and lose the amount.
    arith_expr = {
        "type": "object",
        "properties": {
            "kind": {"const": "arith"},
            "column": {"type": "string"},
            "op": {"enum": sorted(_ARITH_OPS)},
            "value": {"type": "number"},
        },
        "required": ["kind", "column", "op", "value"],
        "additionalProperties": False,
    }
    column_expr = {
        "type": "object",
        "properties": {"kind": {"const": "column"}, "column": {"type": "string"}},
        "required": ["kind", "column"],
        "additionalProperties": False,
    }
    literal_expr = {
        "type": "object",
        "properties": {"kind": {"const": "literal"}, "value": scalar},
        "required": ["kind", "value"],
        "additionalProperties": False,
    }
    assign = {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "value": scalar,
            "op": {"enum": sorted(_ARITH_OPS)},
            "source_column": {"type": "string"},
            "expr": {"anyOf": [literal_expr, column_expr, arith_expr,
                               scalar_subquery] + ([lookup] if allow_lookup else [])},
        },
        "required": ["column"],
        "additionalProperties": False,
    }
    subquery = {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "sub_table": {"type": "string"},
            "sub_column": {"type": "string"},
            "sub_where": {"type": "array", "items": cond},
            "negated": {"type": "boolean"},
        },
        "required": ["column", "sub_table", "sub_column"],
        "additionalProperties": False,
    }
    where_dnf = {"type": "array", "maxItems": 2,
                 "items": {"type": "array", "items": cond}}
    update = {
        "type": "object",
        "properties": {
            "op": {"const": "update"},
            "table": {"type": "string"},
            "assignments": {"type": "array", "items": assign, "minItems": 1},
            "where_dnf": where_dnf,
            "subquery": subquery,
        },
        "required": ["op", "table", "assignments"],
        "additionalProperties": False,
    }
    delete = {
        "type": "object",
        "properties": {
            "op": {"const": "delete"},
            "table": {"type": "string"},
            "where_dnf": where_dnf,
            "subquery": subquery,
        },
        "required": ["op", "table"],
        "additionalProperties": False,
    }
    insert = {
        "type": "object",
        "properties": {
            "op": {"const": "insert"},
            "table": {"type": "string"},
            "rows": {"type": "array", "minItems": 1, "maxItems": 3,
                     "items": {"type": "object",
                               "additionalProperties": {"anyOf": [scalar, lookup]} if allow_lookup else scalar}},
        },
        "required": ["op", "table", "rows"],
        "additionalProperties": False,
    }
    return {"anyOf": [update, delete, insert]}
