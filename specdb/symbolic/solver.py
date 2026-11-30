"""Row-local symbolic check: is a candidate UPDATE / DELETE faithful, via one small SMT query over one row.

Sound for the row-local fragment (no join, subquery, aggregate, UPDATE ... FROM); abstains (None) otherwise.
Both sides go through the same sqlglot -> z3 lowering. 3VL is a (T, F) pair per predicate (unknown =
neither); a row is selected iff T, SQL's "WHERE is TRUE", so NULL differences show up.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import sqlglot
import sqlglot.expressions as exp
import z3

from specdb.core.z3text import string_val


# ------------------------------------------------------------- schema shape


@dataclass
class Col:
    name: str
    sort: str        # "int" | "real" | "str" | "bool"  (the dialect's fast-path sort)
    notnull: bool
    affinity: str = "INTEGER"  # the dialect's type class (SQLite: the affinity)
    # for the INSERT tier; `dflt` is the raw DEFAULT text
    dflt: Any = None
    has_default: bool = False
    pk: bool = False
    rowid_alias: bool = False   # key the DBMS assigns on INSERT (SQLite: INTEGER PRIMARY KEY)
    # table has triggers, so the statement alone doesn't give the stored post-state
    triggered: bool = False
    # nondefault collation (True), default (False), unknown (None, e.g. hand-built shape). String forms
    # (COALESCE / NULLIF on text, GLOB, regex LIKE) only decide on False.
    collate: bool | None = None
    decl: str = ""              # the declared type text
    unique_keys: tuple[tuple[str, ...], ...] = ()  # complete declared keys
    foreign_keys: tuple[tuple[str, str, str], ...] = ()  # child column, parent, parent column
    generated_columns: tuple[str, ...] = ()  # observable columns outside positional INSERT order
    insert_conflict: bool = False  # a declared conflict policy can change count/frame
    symbolic_unsafe: tuple[str, ...] = ()  # dialect's unmodeled schema effects
    hidden_rowid: bool = False  # allocation outside the writable shape
    trigger_events: tuple[str, ...] = ()  # direct trigger events; unknown stays guarded
    strict: bool = False  # declaration controls concrete INSERT conversion
    # table-level FK facts for Dialect.fk_neutral: columns other tables' FKs reference ('*' = unnamed
    # key), own child-key tuples, malformed declaration, self-reference
    fk_referenced: tuple[str, ...] = ()
    fk_children: tuple[tuple[str, ...], ...] = ()
    fk_malformed: bool = False
    fk_self: bool = False
    # Table-level facts the program proof needs once a failing step matters. A CHECK
    # constraint can fail on an intermediate state; a partial or expression UNIQUE index is a
    # conflict rule `unique_keys` does not list.
    check: bool = False
    unique_partial: bool = False


def load_shape(db: Path | str, table: str, dialect=None) -> dict[str, Col] | None:
    """Identifier key -> Col from the catalog. None if unreachable / empty."""
    from specdb.dialect.base import resolve
    return resolve(dialect, db).load_shape(db, table)


# ------------------------------------------------------------- symbolic row


class Abstain(Exception):
    """Expression outside the sound fragment.

    `kind="class"`: caused by value types (other-typed literal or function result, CAST, mixed-type
    compare); the bounded check retries these under the exact value model. `node`: the atom or SET rhs."""

    def __init__(self, msg: str = "", kind: str | None = None, node=None):
        super().__init__(msg)
        self.kind = kind
        self.node = node


class StatementError(Exception):
    """DBMS rejects the statement on every instance (e.g. static type error in a strict dialect). That's an
    outcome (it aborts), not an abstention."""


class Row:
    """One symbolic tuple: (value, null) per column, plus schema constraints for admissible states.

    `no_null` (diagnostic): no NULLs -> 2VL, so NULL-only differences go unseen."""

    def __init__(self, shape: dict[str, Col], no_null: bool = False, dialect=None, lookups=None):
        from specdb.dialect.base import resolve
        self.dialect = resolve(dialect)
        self.shape = shape
        self.val: dict[str, z3.ExprRef] = {}
        self.null: dict[str, z3.BoolRef] = {}
        self.constraints: list[z3.BoolRef] = []
        self.no_null = no_null
        self.lookups = lookups or {}
        for lc, c in shape.items():
            if c.sort == "int":
                v: z3.ExprRef = z3.Int(f"v_{lc}")
            elif c.sort == "real":
                v = z3.Real(f"v_{lc}")
            elif c.sort == "bool":
                v = z3.Int(f"v_{lc}")  # 0/1 domain
                self.constraints.append(z3.Or(v == 0, v == 1))
            else:
                v = z3.String(f"v_{lc}")
            n = z3.Bool(f"n_{lc}")
            self.val[lc] = v
            self.null[lc] = n
            if c.notnull or no_null:
                self.constraints.append(z3.Not(n))

    def column(self, name: str) -> tuple[z3.ExprRef, z3.BoolRef]:
        from specdb.dialect.base import identifier_key
        lc = identifier_key(name)
        if lc not in self.val:
            raise Abstain(f"unknown column {name}")
        return self.val[lc], self.null[lc]


# ------------------------------------------------------- scalar lowering
# literal typing, CAST, int division and function typing live in `row.dialect`; this just walks the tree


def _num(v: z3.ExprRef) -> z3.ExprRef:
    """Int -> Real for mixed arithmetic."""
    return z3.ToReal(v) if v.sort() == z3.IntSort() else v


def _num_class(node: exp.Expression, row: Row) -> str:
    """"int" | "real" | "ambiguous" | "other", only to pick int vs real `/` (truncates iff both are surely
    ints). Column class comes from `div_class`; "ambiguous" (varies per row) makes the caller abstain."""
    from specdb.dialect.base import identifier_key
    if isinstance(node, exp.Paren):
        return _num_class(node.this, row)
    if isinstance(node, exp.Neg):
        return _num_class(node.this, row)
    if isinstance(node, exp.Column):
        c = row.shape.get(identifier_key(node.name))
        if c is None:
            return "other"
        return row.dialect.div_class(c)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return "other"
        txt = node.this
        return "real" if ("." in txt or "e" in txt.lower()) else "int"
    if isinstance(node, exp.Cast):
        return "other"  # CAST result's runtime type unknown here
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        a = _num_class(node.this, row)
        b = _num_class(node.expression, row)
        for tag in ("other", "ambiguous", "real"):
            if a == tag or b == tag:
                return tag
        return "int"
    return "other"


def trunc_div(a: z3.ExprRef, b: z3.ExprRef) -> z3.ExprRef:
    """Int division truncating toward zero (-5/2 = -2), not z3's Euclidean div. Done on magnitudes and
    re-signed. 0 at b == 0; the caller makes that NULL."""
    absa = z3.If(a >= 0, a, -a)
    absb = z3.If(b >= 0, b, -b)
    q = absa / absb  # non-negative: z3 div == truncation
    same_sign = (a >= 0) == (b >= 0)
    res = z3.If(same_sign, q, -q)
    return z3.If(b == 0, z3.IntVal(0), res)


def lower_scalar(node: exp.Expression, row: Row,
                 hint: str = "real") -> tuple[z3.ExprRef, z3.BoolRef]:
    """(value, null) of a scalar over the symbolic row."""
    d = row.dialect
    if "lookup" in node.meta:
        lookup = node.meta["lookup"]
        if lookup not in row.lookups:
            raise Abstain("lookup_shape_missing")
        return row.lookups[lookup]
    if isinstance(node, exp.Paren):
        return lower_scalar(node.this, row, hint)
    if isinstance(node, exp.Column):
        return row.column(node.name)
    if isinstance(node, exp.Literal):
        return d.literal(node, hint)
    if isinstance(node, exp.Null):
        # placeholder must have the column's sort, else `SET text_col = NULL` fails sort unification and
        # we abstain for nothing (only the null flag matters)
        if hint == "str":
            return string_val(""), z3.BoolVal(True)
        if hint == "real":
            return z3.RealVal(0), z3.BoolVal(True)
        return z3.IntVal(0), z3.BoolVal(True)
    if isinstance(node, exp.Boolean):
        return z3.IntVal(1 if node.this else 0), z3.BoolVal(False)
    if isinstance(node, exp.Neg):
        v, n = lower_scalar(node.this, row, hint)
        if v.sort() not in (z3.IntSort(), z3.RealSort()):
            raise Abstain("negation of a non-numeric operand", kind="class")
        return -v, n
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        if isinstance(node, exp.Div):
            ca = _num_class(node.this, row)
            cb = _num_class(node.expression, row)
            if ca in ("other", "ambiguous") or cb in ("other", "ambiguous"):
                # int vs real division depends on the value: abstain
                raise Abstain("division with non-decidable operand affinity", kind="class")
            int_div = ca == "int" and cb == "int"
            lh = "num" if int_div else "real"
            va, na = lower_scalar(node.this, row, lh)
            vb, nb = lower_scalar(node.expression, row, lh)
            if va.sort() not in (z3.IntSort(), z3.RealSort()) or \
                    vb.sort() not in (z3.IntSort(), z3.RealSort()):
                raise Abstain("non-numeric division operand", kind="class")
            nn = z3.Or(na, nb, vb == 0)   # x/0 is NULL
            if int_div:
                return d.int_div(va, vb), nn
            va, vb = _num(va), _num(vb)
            d.check_arithmetic(va, vb)
            return z3.If(vb == 0, z3.RealVal(0), va / vb), nn
        va, na = lower_scalar(node.this, row, "num")
        vb, nb = lower_scalar(node.expression, row, "num")
        if va.sort() not in (z3.IntSort(), z3.RealSort()) or \
                vb.sort() not in (z3.IntSort(), z3.RealSort()):
            raise Abstain("non-numeric arithmetic operand", kind="class")
        nn = z3.Or(na, nb)
        d.check_arithmetic(va, vb)
        op = {exp.Add: lambda a, b: a + b, exp.Sub: lambda a, b: a - b,
              exp.Mul: lambda a, b: a * b}[type(node)]
        if va.sort() == z3.IntSort() and vb.sort() == z3.IntSort():
            return op(va, vb), nn            # int +-* int stays int
        return op(_num(va), _num(vb)), nn    # else exact rational
    if isinstance(node, exp.Cast):
        return d.cast(node, *lower_scalar(node.this, row, hint))
    if d.is_fn(node):
        return d.lower_fn(node, lambda a, h: lower_scalar(a, row, h), _row_col(row),
                          _row_collated(row), hint)
    raise Abstain(f"unsupported scalar {type(node).__name__}")


def _row_col(row: Row):
    from specdb.dialect.base import identifier_key
    return lambda c: row.shape.get(identifier_key(c.name))


def _row_collated(row: Row) -> bool:
    """Any column collated; unknown counts as collated (-> abstain)."""
    return any(c.collate is not False for c in row.shape.values())


# ------------------------------------- COALESCE / IFNULL / NULLIF
# generic folds here; accepted arg types and result typing are the dialect's (`lower_fn`,
# `check_operands`, `mark_functions`)

FN_OK = "specdb_fn_ok"


def strip_parens(node: exp.Expression) -> exp.Expression:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


_strip = strip_parens


def fn_args(node: exp.Expression) -> list:
    if isinstance(node, exp.Coalesce):
        return [node.this, *node.expressions]
    return [node.this, node.expression]


def coalesce_fold(vals: list) -> tuple[z3.ExprRef, z3.BoolRef]:
    """COALESCE over lowered (value, null) args: first non-NULL, NULL iff all are."""
    v, n = vals[-1]
    for vi, ni in reversed(vals[:-1]):
        v = z3.If(z3.Not(ni), vi, v)
        n = z3.And(ni, n)
    return v, n


def nullif_value(vals: list) -> tuple[z3.ExprRef, z3.BoolRef]:
    """NULLIF(a, b): NULL if a is NULL, or both non-NULL and equal."""
    (va, na), (vb, nb) = vals
    same = z3.And(z3.Not(na), z3.Not(nb), va == vb)
    return va, z3.Or(na, same)


# ------------------------------- LIKE / GLOB pattern encoding
# dialect tokenizes the pattern; this turns [("any",) | ("one",) | ("ch", c, fold)] into z3. Exact for
# non-ASCII values too: a folded ASCII char only equals its two ASCII cases, wildcards match any code point.

def _re_seq(parts: list) -> z3.ReRef:
    if not parts:
        return z3.Re("")
    return parts[0] if len(parts) == 1 else z3.Concat(*parts)


def _char_ok(c: z3.ExprRef, ch: str, fold: bool) -> z3.BoolRef:
    if fold and ch.isalpha():                 # pattern is printable ASCII, so ASCII letters
        return z3.Or(c == string_val(ch.lower()), c == string_val(ch.upper()))
    return c == string_val(ch)


def pattern_match(val: z3.ExprRef, toks: list[tuple]) -> z3.BoolRef:
    """`val` matches the tokenized LIKE / GLOB pattern.

    No '%' / '*', or one at the start or end: length bound + one constraint per char (linear; case
    variants and regex time out on long patterns over k tuples). Anything else: z3 regex."""
    n_any = sum(t[0] == "any" for t in toks)
    fixed = [t for t in toks if t[0] != "any"]
    shape = None
    if n_any == 0:
        shape = "exact"
    elif n_any == 1 and toks[-1][0] == "any":
        shape = "prefix"
    elif n_any == 1 and toks[0][0] == "any":
        shape = "suffix"
    if shape is not None:
        L = len(fixed)
        n = z3.Length(val)
        conds = [n == L if shape == "exact" else n >= L]
        for i, t in enumerate(fixed):
            if t[0] != "ch":
                continue
            pos = z3.IntVal(i) if shape != "suffix" else n - L + i
            conds.append(_char_ok(z3.SubString(val, pos, 1), t[1], t[2]))
        return z3.And(*conds)
    anych = z3.AllChar(z3.ReSort(z3.StringSort()))
    parts = []
    for t in toks:
        if t[0] == "any":
            parts.append(z3.Star(anych))
        elif t[0] == "one":
            parts.append(anych)
        elif t[2] and t[1].isalpha():
            parts.append(z3.Union(z3.Re(string_val(t[1].lower())), z3.Re(string_val(t[1].upper()))))
        else:
            parts.append(z3.Re(string_val(t[1])))
    return z3.InRe(val, _re_seq(parts))


# ------------------------------------------------------- predicate lowering
# Kleene 3VL as (T, F); unknown = neither. Selected iff T.


TF = tuple  # (T: BoolRef, F: BoolRef)


def _operands(node: exp.Binary, row: Row) -> tuple:
    """(va, na, vb, nb) of a comparison's two sides, one sort."""
    # sort hint from the first column / typed function on either side
    hint = "real"
    d = row.dialect
    for side in (node.this, node.expression):
        if isinstance(side, exp.Column):
            key = row.dialect.identifier_key(side.name)
            hint = row.shape[key].sort if key in row.shape else "real"
            break
        if d.is_fn(side):
            s = d.fn_sort(side, _row_col(row))
            if s is not None:
                hint = s
                break
    d.check_operands(node.this, node.expression, _row_col(row))
    va, na = lower_scalar(node.this, row, hint)
    vb, nb = lower_scalar(node.expression, row, hint)
    if va.sort() != vb.sort():
        if va.sort() in (z3.IntSort(), z3.RealSort()) and vb.sort() in (z3.IntSort(), z3.RealSort()):
            va, vb = _num(va), _num(vb)
        else:
            raise Abstain(f"sort mismatch {va.sort()} vs {vb.sort()}", kind="class")
    return va, na, vb, nb


def _null_safe(node: exp.Binary, row: Row) -> "TF":
    """`a IS b` / IS NOT DISTINCT FROM (affinity as for `=`): both NULL or both equal; never unknown."""
    for side in (node.this, node.expression):
        if _strip(side).find(exp.Boolean) is not None:
            raise Abstain("IS TRUE / IS FALSE")       # truthiness, not = 1
    va, na, vb, nb = _operands(node, row)
    t = z3.Or(z3.And(na, nb), z3.And(z3.Not(na), z3.Not(nb), va == vb))
    return t, z3.Not(t)


def _cmp(node: exp.Binary, row: Row, py_op, ordering: bool = False) -> "TF":
    va, na, vb, nb = _operands(node, row)
    # string < > : z3 strings blow up (TEXT dates) and lexicographic != SQL collation; leave it to execution
    if ordering and va.sort() == z3.StringSort():
        raise Abstain("string ordering comparison")
    known = z3.And(z3.Not(na), z3.Not(nb))
    cmp = py_op(va, vb)
    return (z3.And(known, cmp), z3.And(known, z3.Not(cmp)))


def _like_atom(node: exp.Like, row: Row, esc_node: exp.Expression | None = None) -> "TF":
    """3VL `x LIKE 'pat'` (literal pattern, string operand).

    Simple shapes go through the dialect's `like_fragment`; the rest (and ESCAPE, passed as `esc_node`) use
    the exact `like_match` encoding, only with no COLLATE in the schema. Otherwise abstain."""
    d = row.dialect
    if node.args.get("escape") is not None:
        raise Abstain("LIKE ... ESCAPE")
    pat_node = node.expression
    if not (isinstance(pat_node, exp.Literal) and pat_node.is_string):
        raise Abstain("LIKE with non-literal pattern")
    val, vnull = lower_scalar(node.this, row, "str")
    if val.sort() != z3.StringSort():
        raise Abstain("LIKE on a non-string operand", kind="class")
    known = z3.Not(vnull)                 # NULL iff x is NULL
    try:
        if esc_node is not None:
            raise Abstain("LIKE ... ESCAPE")
        match = d.like_fragment(val, pat_node.this)
    except Abstain:
        esc = None
        if esc_node is not None:
            if not (isinstance(esc_node, exp.Literal) and esc_node.is_string):
                raise Abstain("LIKE ESCAPE with a non-literal escape")
            esc = esc_node.this
        if _row_collated(row):
            raise
        d.pattern_operand_ok(node.this, _row_col(row))
        match = d.like_match(val, pat_node.this, esc)
    return (z3.And(known, match), z3.And(known, z3.Not(match)))


def _glob_atom(node: exp.Glob, row: Row) -> "TF":
    """`x GLOB 'pat'` (case-sensitive; '*' and '?' only)."""
    pat_node = node.expression
    if not (isinstance(pat_node, exp.Literal) and pat_node.is_string):
        raise Abstain("GLOB with non-literal pattern")
    if _row_collated(row):
        raise Abstain("GLOB under a COLLATE schema")
    row.dialect.pattern_operand_ok(node.this, _row_col(row))
    val, vnull = lower_scalar(node.this, row, "str")
    if val.sort() != z3.StringSort():
        raise Abstain("GLOB on a non-string operand", kind="class")
    match = row.dialect.glob_match(val, pat_node.this)
    known = z3.Not(vnull)
    return (z3.And(known, match), z3.And(known, z3.Not(match)))


def lower_pred(node: exp.Expression, row: Row) -> "TF":
    if isinstance(node, exp.Paren):
        return lower_pred(node.this, row)
    if isinstance(node, exp.And):
        t1, f1 = lower_pred(node.this, row)
        t2, f2 = lower_pred(node.expression, row)
        return (z3.And(t1, t2), z3.Or(f1, f2))
    if isinstance(node, exp.Or):
        t1, f1 = lower_pred(node.this, row)
        t2, f2 = lower_pred(node.expression, row)
        return (z3.Or(t1, t2), z3.And(f1, f2))
    if isinstance(node, exp.Not):
        t, f = lower_pred(node.this, row)
        return (f, t)
    if isinstance(node, exp.Is):
        if isinstance(node.expression, exp.Null):
            _, n = lower_scalar(node.this, row)
            return (n, z3.Not(n))
        if isinstance(node.expression, exp.Boolean):
            raise Abstain("IS TRUE / IS FALSE")       # truthiness, not = 1
        return _null_safe(node, row)                   # a IS b
    if isinstance(node, exp.NullSafeEQ):               # IS NOT DISTINCT FROM
        return _null_safe(node, row)
    if isinstance(node, exp.NullSafeNEQ):              # IS DISTINCT FROM
        t, f = _null_safe(node, row)
        return f, t
    if isinstance(node, exp.Glob):
        return _glob_atom(node, row)
    if isinstance(node, exp.Escape) and isinstance(node.this, exp.Like):
        return _like_atom(node.this, row, esc_node=node.expression)
    if isinstance(node, exp.EQ):
        return _cmp(node, row, lambda a, b: a == b)
    if isinstance(node, exp.NEQ):
        return _cmp(node, row, lambda a, b: a != b)
    if isinstance(node, exp.GT):
        return _cmp(node, row, lambda a, b: a > b, ordering=True)
    if isinstance(node, exp.GTE):
        return _cmp(node, row, lambda a, b: a >= b, ordering=True)
    if isinstance(node, exp.LT):
        return _cmp(node, row, lambda a, b: a < b, ordering=True)
    if isinstance(node, exp.LTE):
        return _cmp(node, row, lambda a, b: a <= b, ordering=True)
    if isinstance(node, exp.In):
        if node.args.get("query") is not None:
            raise Abstain("IN (subquery)")
        col = node.this
        atoms: list[TF] = []
        for e in node.expressions:
            atoms.append(_cmp(exp.EQ(this=col.copy(), expression=e.copy()), row,
                              lambda a, b: a == b))
        T = z3.Or([a[0] for a in atoms]) if atoms else z3.BoolVal(False)
        F = z3.And([a[1] for a in atoms]) if atoms else z3.BoolVal(True)
        return (T, F)
    if isinstance(node, exp.Between):
        low = _cmp(exp.GTE(this=node.this.copy(), expression=node.args["low"].copy()),
                   row, lambda a, b: a >= b)
        high = _cmp(exp.LTE(this=node.this.copy(), expression=node.args["high"].copy()),
                    row, lambda a, b: a <= b)
        return (z3.And(low[0], high[0]), z3.Or(low[1], high[1]))
    if isinstance(node, exp.Like):
        return _like_atom(node, row)
    if isinstance(node, exp.ILike):
        raise Abstain("ILIKE")   # not modeled; don't guess
    raise Abstain(f"unsupported predicate {type(node).__name__}")


# ------------------------------------------------------------- statement


@dataclass
class Stmt:
    op: str                       # "update" | "delete"
    table: str
    where: exp.Expression | None
    sets: dict[str, exp.Expression] = field(default_factory=dict)  # col(lower)->rhs


def _row_local(tree: exp.Expression) -> bool:
    if tree.find(exp.Select) is not None or tree.find(exp.Join) is not None:
        return False
    if isinstance(tree, exp.Update) and tree.args.get("from"):
        return False
    return True


def parse_stmt(sql: str, dialect=None) -> Stmt | None:
    from specdb.dialect.base import identifier_key
    from specdb.dialect.base import resolve
    d = resolve(dialect)
    try:
        tree = d.parse(sql)
    except sqlglot.errors.SqlglotError:   # unparseable: abstain
        return None
    if not isinstance(tree, (exp.Update, exp.Delete)):
        return None
    if not _row_local(tree):
        return None
    d.mark_functions(sql, tree)                  # verified COALESCE / IFNULL / NULLIF
    tbl = tree.args.get("this")
    if isinstance(tbl, exp.Table):
        table = tbl.name
    else:
        t = tree.find(exp.Table)
        table = t.name if t else None
    if not table:
        return None
    where = tree.args.get("where")
    where = where.this if isinstance(where, exp.Where) else None
    sets: dict[str, exp.Expression] = {}
    if isinstance(tree, exp.Update):
        for eq in tree.args.get("expressions") or []:
            if isinstance(eq, exp.EQ) and isinstance(eq.this, exp.Column):
                sets[identifier_key(eq.this.name)] = eq.expression
    op = "update" if isinstance(tree, exp.Update) else "delete"
    return Stmt(op=op, table=table, where=where, sets=sets)


# --------------------------------------------------------------- verdict


@dataclass
class SymVerdict:
    faithful: bool
    klass: str            # "faithful*", or the difference ("selection", "effect", "frame", "existence", ...)
    witness: dict | None = None


_SOLVER_TIMEOUT_MS = 5000


def z3_solver(timeout_ms: int | None = None, budget: str = "full") -> z3.Solver:
    """The solver every query uses. `budget` picks the deterministic rlimit (`core.z3budget`); wall-clock
    timeout is only a backstop, since timeouts depend on machine load."""
    from specdb.core import z3budget
    s = z3.Solver()
    limit = z3budget.rlimit(budget)
    if limit:
        s.set("rlimit", limit)
        s.set("timeout", z3budget.backstop_ms())
    else:       # SPECDB_Z3_RLIMIT_<KIND>=0: wall clock only
        s.set("timeout", timeout_ms or _SOLVER_TIMEOUT_MS)
    return s


def solve(s: z3.Solver, budget: str = "full"):
    """`s.check()`, logged when SPECDB_Z3_STATS names a file (calibration)."""
    from specdb.core import z3budget
    return z3budget.check(s, budget)


def _check(*assertions: z3.BoolRef, timeout_ms: int | None = None, budget: str = "full") -> tuple[str, z3.Solver]:
    """Solve under the budget; out of budget -> Abstain (execution decides)."""
    s = z3_solver(timeout_ms, budget)
    s.add(*assertions)
    r = solve(s, budget)
    if r == z3.unknown:
        raise Abstain("solver budget")
    return ("sat" if r == z3.sat else "unsat"), s


def _sel(where: exp.Expression | None, row: Row) -> z3.BoolRef:
    if where is None:
        return z3.BoolVal(True)
    T, _ = lower_pred(where, row)
    return T


def _newval(col: str, stmt: Stmt, row: Row) -> tuple[z3.ExprRef, z3.BoolRef]:
    """New value of `col`: the SET rhs if written, else the old value."""
    if col in stmt.sets:
        c = row.shape.get(col)
        hint = c.sort if c else "real"
        return lower_scalar(stmt.sets[col], row, hint)
    return row.column(col)


# an exact value model can bring its own z3 sort; it registers how to lift Int / Real / String into it and
# when two values are the same stored value
VALUE_SORTS: dict = {}     # z3 sort -> (lift(expr) -> expr, same(a, b) -> BoolRef)


def _unify(x: z3.ExprRef, y: z3.ExprRef) -> tuple[z3.ExprRef, z3.ExprRef]:
    """Make two exprs the same sort (Int/Real -> Real, or lift into a registered sort). Abstain if
    incompatible (string vs number)."""
    if x.sort() == y.sort():
        return x, y
    numeric = (z3.IntSort(), z3.RealSort())
    if x.sort() in numeric and y.sort() in numeric:
        return _num(x), _num(y)
    for srt, (lift, _same) in VALUE_SORTS.items():
        if x.sort() == srt:
            return x, lift(y)
        if y.sort() == srt:
            return lift(x), y
    raise Abstain(f"incompatible sorts {x.sort()} vs {y.sort()}", kind="class")


def same_value(x: z3.ExprRef, y: z3.ExprRef) -> z3.BoolRef:
    """Same stored value (post-state / key equality)."""
    x, y = _unify(x, y)
    reg = VALUE_SORTS.get(x.sort())
    return reg[1](x, y) if reg is not None else x == y


def _transition(stmt: Stmt, row: Row) -> tuple[z3.BoolRef, dict[str, tuple]]:
    """Post-state (exists, {col -> (value, null)}). Folding selection into per-column values is what lets
    an idempotent write (SET c=v where c is already v) come out faithful; separate selection / effect
    checks would get that wrong."""
    sel = _sel(stmt.where, row)
    if stmt.op == "delete":
        return z3.Not(sel), {lc: row.column(lc) for lc in row.shape}
    vals: dict[str, tuple] = {}
    for lc in row.shape:
        ov, on = row.column(lc)
        nv, nn = _newval(lc, stmt, row)
        ov, nv = _unify(ov, nv)
        vals[lc] = (z3.If(sel, nv, ov), z3.If(sel, nn, on))
    return z3.BoolVal(True), vals


def _faithful_stmts(g: Stmt, c: Stmt, shape: dict[str, Col],
                    no_3vl: bool = False,
                    no_frame: bool = False, dialect=None, lookups=None) -> SymVerdict | None:
    """Post-state equality of two row-local `Stmt`s (core of `symbolic_faithful_ir`). A statement error
    abstains here; the bounded check decides it."""
    from specdb.dialect.base import identifier_key
    from specdb.dialect.base import resolve
    if not resolve(dialect).row_model_safe(shape, statement_columns([g, c])):
        return None
    if identifier_key(g.table) != identifier_key(c.table):
        return None
    try:
        row = Row(shape, no_null=no_3vl, dialect=dialect, lookups=lookups)
        exg, vg = _transition(g, row)
        exc, vc = _transition(c, row)

        # existence first (one side removes a row the other keeps), for a clean klass
        res, s = _check(*row.constraints, exg != exc)
        if res == "sat":
            return SymVerdict(False, "existence", _model(s, row))

        # per-column equality on surviving rows. `no_frame` (diagnostic): only gold's written columns, so
        # extra writes go unnoticed
        cols_checked = set(g.sets) if no_frame else set(row.shape)
        diffs: list[tuple[str, z3.BoolRef]] = []
        for lc in row.shape:
            if lc not in cols_checked:
                continue
            pgv, pgn = vg[lc]
            pcv, pcn = vc[lc]
            equal = z3.And(pgn == pcn, z3.Or(pgn, same_value(pgv, pcv)))
            diffs.append((lc, z3.Not(equal)))

        res, s2 = _check(*row.constraints, exg, z3.Or([d for _, d in diffs]))
        if res == "sat":
            m = s2.model()
            # classify by the diverging column and who writes it
            klass = "effect"
            for lc, d in diffs:
                if z3.is_true(m.eval(d, model_completion=True)):
                    if lc not in g.sets and lc not in c.sets:
                        klass = "selection"    # unwritten column changed -> scope
                    elif lc in c.sets and lc not in g.sets:
                        klass = "frame"        # candidate wrote outside the effect
                    break
            return SymVerdict(False, klass, _model(s2, row))

        return SymVerdict(True, "faithful")
    except (Abstain, StatementError):
        return None


def statement_columns(stmts):
    """Columns the statements read or write (for dialect guards)."""
    from specdb.dialect.base import identifier_key
    columns = {lc for st in stmts for lc in st.sets}
    for st in stmts:
        for node in [st.where, *st.sets.values()]:
            if node is not None:
                columns |= {identifier_key(c.name) for c in node.find_all(exp.Column)}
    return columns


# ----------------------------------------------- IR contract -> symbolic Stmt
# IRs are lowered straight to `Stmt` (no render + reparse); the nodes match what
# `parse_stmt(render_sql(ir))` gives, so the encoding is the same.


_IR_CMP = {"=": exp.EQ, "!=": exp.NEQ, ">": exp.GT, ">=": exp.GTE,
           "<": exp.LT, "<=": exp.LTE}
_IR_ARITH = {"+": exp.Add, "-": exp.Sub, "*": exp.Mul, "/": exp.Div}


def _ir_literal(value: Any) -> exp.Expression:
    """Python literal -> the sqlglot node its render parses to."""
    from specdb.contracts import ir as IR
    if isinstance(value, IR.Lookup):
        node = exp.Placeholder()
        node.meta["lookup"] = value
        return node
    if value is None:
        return exp.Null()
    if isinstance(value, bool):
        return exp.Literal.number("1" if value else "0")
    if isinstance(value, (int, float)):
        return exp.Literal.number(repr(value))
    return exp.Literal.string(str(value))


def _ir_value_expr(ve) -> exp.Expression:
    """SET rhs (literal / column copy / `column op literal`)."""
    from specdb.contracts import ir as IR
    if isinstance(ve, IR.Lookup):
        return _ir_literal(ve)
    if ve.kind == "column":
        return exp.column(ve.column)
    if ve.kind == "arith":
        cls = _IR_ARITH.get(ve.op)
        if cls is None:
            raise Abstain(f"bad arith op {ve.op}")
        return cls(this=exp.column(ve.column), expression=_ir_literal(ve.value))
    return _ir_literal(ve.value)


def _ir_cond(c) -> exp.Expression:
    """Selector atom (`ir.Cond`) -> predicate node."""
    op = c.op.lower().strip()
    col = exp.column(c.column)
    if op == "is null":
        return exp.Is(this=col, expression=exp.Null())
    if op == "is not null":
        return exp.Not(this=exp.Is(this=col, expression=exp.Null()))
    if op == "in":
        return exp.In(this=col, expressions=[_ir_literal(v) for v in (c.value or [])])
    if op == "between":
        lo, hi = c.value
        return exp.Between(this=col, low=_ir_literal(lo), high=_ir_literal(hi))
    if op == "like":
        return exp.Like(this=col, expression=_ir_literal(c.value))
    cls = _IR_CMP.get(op)
    if cls is None:
        raise Abstain(f"unsupported IR op {op}")
    return cls(this=col, expression=_ir_literal(c.value))


def _ir_where(where_dnf) -> exp.Expression | None:
    """DNF -> one predicate node, or None for no WHERE."""
    node = None
    for g in where_dnf:
        conds = [x for x in g]
        if not conds:
            continue
        grp = None
        for c in conds:
            atom = _ir_cond(c)
            grp = atom if grp is None else exp.And(this=grp, expression=atom)
        node = grp if node is None else exp.Or(this=node, expression=grp)
    return node


def stmt_from_ir(ir_obj) -> "Stmt | None":
    """Row-local UPDATE/DELETE IR -> `Stmt`. None (abstain) for INSERT or anything with a subquery."""
    from specdb.dialect.base import identifier_key
    from specdb.contracts import ir as IR
    if isinstance(ir_obj, IR.InsertIR):
        return None
    if getattr(ir_obj, "subquery", None) is not None:
        return None            # one-hop membership is not row-local
    if any(isinstance(c.value, IR.ScalarSubquery) or getattr(c, "lhs", None) is not None
           for group in ir_obj.where_dnf for c in group):
        return None
    if isinstance(ir_obj, IR.UpdateIR) and any(
            a.expr.kind == "scalar_subquery" for a in ir_obj.assignments):
        return None
    try:
        where = _ir_where(ir_obj.where_dnf)
        if isinstance(ir_obj, IR.DeleteIR):
            return Stmt(op="delete", table=ir_obj.table, where=where, sets={})
        if isinstance(ir_obj, IR.UpdateIR):
            sets = {identifier_key(a.column): _ir_value_expr(a.expr) for a in ir_obj.assignments}
            return Stmt(op="update", table=ir_obj.table, where=where, sets=sets)
    except Abstain:
        return None
    return None


def symbolic_faithful_ir(intent_ir, impl_ir, shape: dict[str, Col],
                         no_3vl: bool = False,
                         no_frame: bool = False, dialect=None, shape_for=None) -> SymVerdict | None:
    """Row-local faithfulness of two IR contracts: lower both and compare post-states. None = abstain
    (INSERT / subquery / out of fragment); the caller falls back to execution."""
    from specdb.dialect.base import identifier_key
    safe_shape_for = shape_for or (lambda t: shape if identifier_key(t) == identifier_key(intent_ir.table) else None)
    safe_shape_for = fk_neutral_shapes(([intent_ir], [impl_ir]), safe_shape_for, dialect)
    shape = safe_shape_for(intent_ir.table) or shape
    if shape_for is not None:
        shape_for = safe_shape_for
    if not program_schema_safe(([intent_ir], [impl_ir]), safe_shape_for, dialect):
        return None
    lookups = lookup_values([intent_ir], [impl_ir], shape_for, dialect)
    g = stmt_from_ir(intent_ir)
    c = stmt_from_ir(impl_ir)
    if g is None or c is None:
        return None
    return _faithful_stmts(g, c, shape, no_3vl=no_3vl, no_frame=no_frame,
                           dialect=dialect, lookups=lookups)


def lookup_values(intent_irs, impl_irs, shape_for, dialect=None):
    """Validate keyed reads (before any fast path) and give each one shared symbolic (value, null).

    Reading a table written at this or an earlier step abstains; a later write can't change what was read.
    NULL is always possible (no matching row), even for a NOT NULL column."""
    from specdb.dialect.base import identifier_key
    from specdb.contracts import ir as IR
    from specdb.dialect.base import resolve
    d = resolve(dialect)
    values = {}
    for irs in (intent_irs, impl_irs):
        written = set()
        for ir in irs:
            written.add(identifier_key(ir.table))
            for lookup in IR.lookups(ir):
                if lookup.table in written:
                    raise Abstain("lookup_reads_written_table")
    for ir in intent_irs + impl_irs:
        for lookup in IR.lookups(ir):
            if lookup in values:
                continue
            shape = shape_for(lookup.table) if shape_for is not None else None
            if not shape or lookup.column not in shape or any(k not in shape for k, _ in lookup.keys):
                raise Abstain("lookup_shape_missing")
            if not d.lookup_unique(shape, lookup.keys):
                raise Abstain("lookup_not_unique")
            if not d.lookup_model_safe(shape, lookup.column, lookup.keys):
                raise Abstain("lookup_storage_classes")
            col = shape[lookup.column]
            sort = {"int": z3.IntSort(), "bool": z3.IntSort(), "real": z3.RealSort(),
                    "str": z3.StringSort()}[col.sort]
            name = f"lookup_{len(values)}"
            values[lookup] = (z3.Const(name, sort), z3.Bool(name + "_null"))
    return values


def fk_neutral_shapes(programs, shape_for, dialect=None):
    """If no write fires an FK (Dialect.fk_neutral), FKs can't change the outcome, so drop the
    `foreign_keys` guard from every shape; else return `shape_for` as is. Only call this where both whole
    programs are visible."""
    from specdb.dialect.base import resolve
    d = resolve(dialect)
    irs = [ir for program in programs for ir in program]
    if not irs or not all(d.fk_neutral(ir, shape_for(ir.table)) for ir in irs):
        return shape_for
    cache = {}

    def stripped(table):
        if table not in cache:
            shape = shape_for(table)
            cache[table] = shape and {
                k: (replace(c, symbolic_unsafe=tuple(r for r in c.symbolic_unsafe if r != "foreign_keys"))
                    if "foreign_keys" in c.symbolic_unsafe else c) for k, c in shape.items()}
        return cache[table]
    return stripped


def program_schema_safe(programs, shape_for, dialect=None, typing: bool = True):
    """Every target / read passes the dialect guards (check before any fast path). `typing=False` skips the
    typed encoding's value-domain rule."""
    from specdb.dialect.base import identifier_key
    from specdb.contracts import ir as IR
    from specdb.dialect.base import resolve
    d = resolve(dialect)
    tables = {identifier_key(ir.table) for program in programs for ir in program}
    tables |= {identifier_key(ir.source) for program in programs for ir in program if isinstance(ir, IR.CopyIR)}
    tables |= {lookup.table for program in programs for ir in program for lookup in IR.lookups(ir)}
    reads = {ir.source for program in programs for ir in program if isinstance(ir, IR.CopyIR)}
    reads |= {lookup.table for program in programs for ir in program for lookup in IR.lookups(ir)}
    return (all(shape_for(t) for t in tables) and
            all(d.symbolic_schema_safe(shape_for(t)) for t in reads) and
            all(d.program_step_safe(ir, shape_for(ir.table),
                                    shape_for(ir.source) if isinstance(ir, IR.CopyIR) else None, typing=typing)
                for program in programs for ir in program))


def insert_lookup_faithful_ir(g, c, shape, lookups, dialect=None):
    """Two INSERTs with lookups: same inserted multiset under every lookup valuation?

    Defaults / storage as in the literal INSERT tier. Cross-sort lookups and one-sided auto keys abstain."""
    from specdb.dialect.base import identifier_key
    import itertools
    from specdb.contracts import ir as IR
    from specdb.dialect.base import resolve
    if not all(resolve(dialect).statement_schema_safe(ir, shape) for ir in (g, c)):
        return None
    if not isinstance(g, IR.InsertIR) or not isinstance(c, IR.InsertIR) or not shape:
        return None
    if identifier_key(g.table) != identifier_key(c.table):
        return SymVerdict(False, "target")
    if len(g.rows) != len(c.rows):
        return SymVerdict(False, "existence")
    try:
        row = Row(shape, dialect=dialect, lookups=lookups)
        d = row.dialect
        allocation = [d.automatic_key_count(shape, ir.rows) for ir in (g, c)]
        if any(n is None for n in allocation):
            return None
        ordered = any(allocation)
        if ordered and len(g.rows) > 1 and allocation != [len(g.rows), len(c.rows)]:
            return None

        def full(payload):
            allocated = d.automatic_key_columns(shape, payload)
            if allocated is None:
                raise Abstain("unknown INSERT key allocation")
            payload = {identifier_key(k): v for k, v in payload.items()}
            if any(k not in shape for k in payload):
                raise Abstain("unknown INSERT column")
            out = {}
            for lc, col in shape.items():
                if lc in allocated:
                    out[lc] = None  # allocated key (explicit NULL too)
                    continue
                if lc not in payload:
                    known, value = d.default_value(col.dflt) if col.has_default else (True, None)
                    if not known:
                        raise Abstain("unknown default")
                else:
                    value = payload[lc]
                if isinstance(value, IR.Lookup):
                    v, n = lookups[value]
                    expected = row.val[lc].sort()
                    if v.sort() != expected and not (v.sort() in (z3.IntSort(), z3.RealSort())
                                                    and expected in (z3.IntSort(), z3.RealSort())):
                        raise Abstain("lookup storage sort", kind="class")
                    out[lc] = ("lookup", v, n)
                else:
                    out[lc] = ("stored", d.stored_pair(col, value))
            return out

        ga, ca = [full(r) for r in g.rows], [full(r) for r in c.rows]
        for lc in shape:
            if any(r[lc] is None for r in ga + ca) and not all(r[lc] is None for r in ga + ca):
                return None

        def signatures(rows, empty_sources=False):
            out = []
            for payload in rows:
                fields = []
                for lc in shape:
                    field = payload[lc]
                    if field is None or field[0] == "stored":
                        fields.append(field)
                    elif empty_sources:
                        fields.append(("stored", d.stored_pair(shape[lc], None)))
                    else:
                        fields.append(("lookup", field[1].sexpr(), field[2].sexpr()))
                out.append(tuple(fields))
            return out if ordered else Counter(out)

        from collections import Counter
        if signatures(ga) == signatures(ca):
            return SymVerdict(True, "faithful")
        # all lookups NULL (empty sources) is an admissible counterexample; catches numeric lookup vs
        # literal mismatches without guessing the lookup's storage class
        if signatures(ga, True) != signatures(ca, True):
            res, s = _check(*(n for _, n in lookups.values()))
            if res == "sat":
                return SymVerdict(False, "effect", _model(s, row))

        def equal(a, b):
            tests = []
            for lc in shape:
                av, bv = a[lc], b[lc]
                if av is None:
                    continue
                if av[0] == bv[0] == "stored":
                    tests.append(z3.BoolVal(av[1] == bv[1]))
                elif av[0] == bv[0] == "lookup":
                    tests.append(z3.And(av[2] == bv[2],
                                        z3.Or(av[2], same_value(av[1], bv[1]))))
                else:
                    lookup, stored = (av, bv) if av[0] == "lookup" else (bv, av)
                    tests.append(d.lookup_literal_equal(shape[lc], lookup[1], lookup[2], stored[1]))
            return z3.And(tests)

        candidates = [ca] if ordered else itertools.permutations(ca)
        same = z3.Or([z3.And([equal(a, b) for a, b in zip(ga, perm)])
                      for perm in candidates])
        res, s = _check(z3.Not(same))
        return SymVerdict(res == "unsat", "faithful" if res == "unsat" else "effect",
                          None if res == "unsat" else _model(s, row))
    except (Abstain, StatementError):
        return None


def _model(solver: z3.Solver, row: Row) -> dict:
    m = solver.model()
    out: dict[str, Any] = {}
    for lc in row.shape:
        try:
            null = bool(z3.is_true(m.eval(row.null[lc], model_completion=True)))
            if null:
                out[lc] = None
            else:
                out[lc] = str(m.eval(row.val[lc], model_completion=True))
        except z3.Z3Exception:
            pass
    if row.lookups:
        from specdb.contracts import ir as IR
        out["lookups"] = [{"lookup": IR._lookup_to_dict(lookup),
                           "value": None if z3.is_true(m.eval(n, model_completion=True))
                           else str(m.eval(v, model_completion=True))}
                          for lookup, (v, n) in row.lookups.items()]
    return out


# ----------------------------------------------- row-wise copy (INSERT ... SELECT)


def copy_faithful_ir(g, c, src_shape: dict[str, Col], tgt_shape: dict[str, Col],
                     dialect=None, shape_for=None) -> SymVerdict | None:
    """Two row-wise copies (IR.CopyIR), checked on one symbolic source row.

    Same source and target: equivalent iff on every admissible source row the selectors agree and, where
    they hold, every target column gets the same stored value (unstated -> default). Same scan, so equal
    per-row images -> equal inserted multisets -> same key conflicts. None = abstain (different sources,
    subquery, auto key, unknown default, unmodeled value)."""
    from specdb.dialect.base import identifier_key
    from specdb.contracts import ir as IR
    from specdb.dialect.base import resolve
    d = resolve(dialect)
    if not (isinstance(g, IR.CopyIR) and isinstance(c, IR.CopyIR)) or not src_shape or not tgt_shape:
        return None
    if not all(d.symbolic_schema_safe(s) for s in (src_shape, tgt_shape)):
        return None
    if not all(d.row_model_safe(s) for s in (src_shape, tgt_shape)):
        return None
    if not all(d.program_step_safe(ir, tgt_shape, src_shape) for ir in (g, c)):
        return None
    lookups = lookup_values([g], [c], shape_for, d)
    if identifier_key(g.table) != identifier_key(c.table):
        return SymVerdict(False, "target", None)
    if identifier_key(g.source) != identifier_key(c.source) or g.subquery is not None or c.subquery is not None:
        return None
    for ir_obj in (g, c):
        if any(isinstance(x.value, IR.ScalarSubquery) or getattr(x, "lhs", None) is not None
               for grp in ir_obj.where_dnf for x in grp):
            return None
    gm = {identifier_key(col): v for col, v in zip(g.columns, g.values)}
    cm = {identifier_key(col): v for col, v in zip(c.columns, c.values)}
    if any(d.automatic_key_count(tgt_shape, [payload]) != 0 for payload in (gm, cm)):
        return None  # scan order can change which row gets which key
    if any(k not in tgt_shape for k in gm):
        return None
    if any(k not in tgt_shape for k in cm):
        return SymVerdict(False, "effect", None)      # candidate names a column the target lacks
    try:
        row = Row(src_shape, dialect=d, lookups=lookups)
        sg = _sel(_ir_where(g.where_dnf), row)
        sc = _sel(_ir_where(c.where_dnf), row)
        res, s = _check(*row.constraints, sg != sc)
        if res == "sat":
            return SymVerdict(False, "selection", _model(s, row))
        diffs = []
        for tc, col in tgt_shape.items():
            a, b = gm.get(tc), cm.get(tc)
            if a is None and b is None:
                continue                                   # both leave it to the DB
            if a is None or b is None:
                if col.rowid_alias:
                    return None                            # auto key vs a stated one
                known, dv = d.default_value(col.dflt) if col.has_default else (True, None)
                if not known:
                    return None
                lit = IR.ValueExpr(kind="literal", value=dv)
                a, b = a or lit, b or lit
            va, na = lower_scalar(_ir_value_expr(a), row, col.sort)
            vb, nb = lower_scalar(_ir_value_expr(b), row, col.sort)
            diffs.append(z3.Not(z3.And(na == nb, z3.Or(na, same_value(va, vb)))))
        if diffs:
            res, s2 = _check(*row.constraints, sg, z3.Or(diffs))
            if res == "sat":
                return SymVerdict(False, "effect", _model(s2, row))
        return SymVerdict(True, "faithful")
    except (Abstain, StatementError):
        return None
