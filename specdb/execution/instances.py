"""Instance synthesis: DB copies where a wrong candidate likely differs from the reference.

Puts rows on both sides of every WHERE literal (an off-by-one is invisible if no row sits there). Rows are
clone-and-edit: copy an existing row of the target table (so NOT NULL, types and FKs hold) and override a few
columns, which works on any schema. One DB per family, so we can tell which one separated a candidate:

- pristine: the seed unchanged
- boundary: per (column, numeric literal L), clones at L-1, L, L+1; for strings, a match and a near miss
- null: each non-PK predicate column set to NULL (3-valued logic)
- dup: duplicates of the first rows (multiset / rows-affected semantics)
- text_fn: values a string function in either statement changes (REPLACE pattern, INSTR substring, TRIM,
  UPPER / LOWER); built by SpecDB's execution check, not by the labeler (`FALLBACK_FAMILIES`)
- range: clones of a gold-matching row whose INTEGER source column sits at the 64-bit boundary where the two
  programs' arithmetic stores different values (`range_instances`); SpecDB's execution check only

With `extra_sql` (the candidate) the families cover both statements' atoms, and the boundary family adds rows
for atoms and SET columns where the two differ (an added condition, a swapped WHERE column, a collateral SET
of a value that's already there). Instances depend only on the two texts and are the same for both runs.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
import sqlglot.expressions as exp


# ----------------------------------------------------------------- predicate

_CMP_OPS: dict[type, str] = {
    exp.GT: ">",
    exp.LT: "<",
    exp.GTE: ">=",
    exp.LTE: "<=",
    exp.EQ: "=",
    exp.NEQ: "!=",
}


@dataclass
class PredTarget:
    """One selector atom from the gold WHERE. `kind`:

      cmp       column op literal (BETWEEN becomes >= and <=)
      in        column IN (...); `members` = the literals
      like      column LIKE 'pat'; `pattern` = the mask, `fixed` = it with leading/trailing % stripped
      subquery  column IN (SELECT sub_column FROM sub_table WHERE ...); `sub_targets` = inner atoms,
                `sub_where_sql` = inner WHERE text (for row sampling)

    `negated`: under an odd number of NOTs (info only; boundary rows straddle the literal either way)."""

    column: str
    op: str
    literal: Any = None  # python int/float/str, or None for IS NULL / valueless atoms
    kind: str = "cmp"
    negated: bool = False
    members: list[Any] | None = None
    pattern: str | None = None
    fixed: str | None = None
    sub_table: str | None = None
    sub_column: str | None = None
    sub_targets: list["PredTarget"] | None = None
    sub_where_sql: str | None = None


def _py_literal(node: exp.Expression) -> Any:
    if not isinstance(node, exp.Literal):
        return None
    if node.is_string:
        return node.this
    try:
        return int(node.this)
    except ValueError:
        try:
            return float(node.this)
        except ValueError:
            return node.this


def _extract_atoms(where_root: exp.Expression, allow_subquery: bool) -> list[PredTarget]:
    """Selector atoms at this level of `where_root` (not inside a nested SELECT). Uses find_all, so OR
    branches and NOT-wrapped conditions count too. IN-subquery atoms carry their inner atoms (one level)."""
    targets: list[PredTarget] = []
    seen: set[tuple] = set()

    def _below_sub(node: exp.Expression) -> bool:
        # a SELECT between node and where_root -> the atom belongs to a subquery
        cur = node.parent
        while cur is not None and cur is not where_root:
            if isinstance(cur, exp.Select):
                return True
            cur = cur.parent
        return False

    def _neg(node: exp.Expression) -> bool:
        depth = 0
        cur = node.parent
        while cur is not None and cur is not where_root:
            if isinstance(cur, exp.Not):
                depth += 1
            cur = cur.parent
        return depth % 2 == 1

    def _add(col: str | None, op: str, lit: Any, negated: bool = False, **kw: Any) -> None:
        if not col:
            return
        key = (col.lower(), op, repr(lit), kw.get("kind", "cmp"),
               kw.get("sub_table"), kw.get("sub_column"))
        if key in seen:
            return
        seen.add(key)
        targets.append(PredTarget(column=col, op=op, literal=lit, negated=negated, **kw))

    for cmp_type, op in _CMP_OPS.items():
        for node in where_root.find_all(cmp_type):
            if _below_sub(node):
                continue
            col = node.this
            rhs = node.expression
            if isinstance(col, exp.Column) and isinstance(rhs, exp.Literal):
                _add(col.name, op, _py_literal(rhs), _neg(node))
            # column on the right (e.g. 30 < age) -- mirror the op
            elif isinstance(rhs, exp.Column) and isinstance(col, exp.Literal):
                mirror = {">": "<", "<": ">", ">=": "<=", "<=": ">="}.get(op, op)
                _add(rhs.name, mirror, _py_literal(col), _neg(node))

    for node in where_root.find_all(exp.Is):
        if _below_sub(node):
            continue
        if isinstance(node.this, exp.Column) and isinstance(node.expression, exp.Null):
            _add(node.this.name, "is", None, _neg(node))

    for node in where_root.find_all(exp.Between):
        if _below_sub(node):
            continue
        if isinstance(node.this, exp.Column):
            neg = _neg(node)
            _add(node.this.name, ">=", _py_literal(node.args.get("low")), neg)
            _add(node.this.name, "<=", _py_literal(node.args.get("high")), neg)

    for node in where_root.find_all(exp.Like):
        if _below_sub(node):
            continue
        col = node.this
        pat = node.expression
        if isinstance(col, exp.Column) and isinstance(pat, exp.Literal) and pat.is_string:
            fixed = pat.this.strip("%")
            _add(col.name, "like", pat.this, _neg(node),
                 kind="like", pattern=pat.this, fixed=fixed)

    for node in where_root.find_all(exp.In):
        if _below_sub(node):
            continue
        col = node.this
        if not isinstance(col, exp.Column):
            continue
        neg = _neg(node)
        query = node.args.get("query")
        if query is not None and allow_subquery:
            sel = query.this if isinstance(query, exp.Subquery) else query
            if not isinstance(sel, exp.Select):
                continue
            sub_table = None
            frm = sel.args.get("from")
            if frm is not None:
                for tnode in frm.find_all(exp.Table):
                    sub_table = tnode.name
                    break
            sub_column = None
            if sel.expressions:
                e0 = sel.expressions[0]
                inner_col = e0.this if isinstance(e0, exp.Alias) else e0
                if isinstance(inner_col, exp.Column):
                    sub_column = inner_col.name
            inner = sel.args.get("where")
            sub_where_sql = inner.sql(dialect="sqlite") if isinstance(inner, exp.Where) else None
            sub_atoms = _extract_atoms(inner, allow_subquery=False) if isinstance(inner, exp.Where) else []
            if sub_table and sub_column:
                _add(col.name, "in_subquery", None, neg, kind="subquery",
                     sub_table=sub_table, sub_column=sub_column,
                     sub_targets=sub_atoms, sub_where_sql=sub_where_sql)
        elif query is None:
            exprs = node.args.get("expressions") or []
            members = [_py_literal(e) for e in exprs if isinstance(e, exp.Literal)]
            if members:
                _add(col.name, "in", None, neg, kind="in", members=members)

    return targets


def predicate_targets(update_sql: str) -> tuple[str | None, list[PredTarget]]:
    """(target table, selector atoms) of an UPDATE/DELETE: cmp, IN list, LIKE, BETWEEN, IS NULL and one-hop
    IN subqueries -- every boundary the contract grammar can express.
    """
    try:
        tree = sqlglot.parse_one(update_sql, read="sqlite")
    except sqlglot.ParseError:
        return None, []
    if isinstance(tree, (exp.Update, exp.Delete)):
        tbl = tree.args.get("this")
    else:
        return None, []
    table = tbl.name if isinstance(tbl, exp.Table) else None
    where = tree.args.get("where")
    if not isinstance(where, exp.Where):
        return table, []
    return table, _extract_atoms(where, allow_subquery=True)


def _arith_columns(update_sql: str) -> set[str]:
    """Source and target columns of arithmetic SETs, for sign/zero edge rows (`col = src * k`)."""
    try:
        tree = sqlglot.parse_one(update_sql, read="sqlite")
    except sqlglot.ParseError:
        return set()
    if not isinstance(tree, exp.Update):
        return set()
    cols: set[str] = set()
    for eq in tree.args.get("expressions", []):
        rhs = getattr(eq, "expression", None)
        if isinstance(rhs, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
            for c in rhs.find_all(exp.Column):
                cols.add(c.name)
            if isinstance(getattr(eq, "this", None), exp.Column):
                cols.add(eq.this.name)
    return cols


def _atom_key(t: PredTarget) -> tuple:
    """Identity of an atom, incl. IN members and LIKE pattern: IN ('NL','AL') and IN ('NL','AL','AA') are
    different atoms, or a widened IN never gets a clone for the extra member."""
    return (t.column.lower(), t.op, repr(t.literal), t.kind,
            tuple(repr(m) for m in (t.members or ())),
            (t.pattern or ""),
            (t.sub_table or "").lower(), (t.sub_column or "").lower())


def _where_clause(sql: str) -> str:
    """The 'WHERE ...' text of an UPDATE/DELETE, or '' (whole-table scope)."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.ParseError:
        return ""
    w = tree.args.get("where") if isinstance(tree, (exp.Update, exp.Delete)) else None
    return w.sql(dialect="sqlite") if isinstance(w, exp.Where) else ""


def _set_columns(sql: str) -> set[str]:
    """Lowercased column names written by an UPDATE's SET clause."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.ParseError:
        return set()
    if not isinstance(tree, exp.Update):
        return set()
    out: set[str] = set()
    for eq in tree.args.get("expressions", []):
        tgt = getattr(eq, "this", None)
        if isinstance(tgt, exp.Column):
            out.add(tgt.name.lower())
    return out


def _literal_set_values(update_sql: str) -> dict[str, Any]:
    """Lowercased SET column -> the literal it writes (literal/NULL SETs only).

    Used to unhide the gold's write: if matched rows already hold the SET literal, the gold is a no-op on them
    and a scope-mutated candidate looks identical everywhere. Perturbing those columns away from the literal
    makes the write visible again. Gold text only, so label-blind."""
    try:
        tree = sqlglot.parse_one(update_sql, read="sqlite")
    except sqlglot.ParseError:
        return {}
    if not isinstance(tree, exp.Update):
        return {}
    out: dict[str, Any] = {}
    for eq in tree.args.get("expressions", []):
        tgt = getattr(eq, "this", None)
        rhs = getattr(eq, "expression", None)
        if not isinstance(tgt, exp.Column):
            continue
        if isinstance(rhs, exp.Literal):
            out[tgt.name.lower()] = _py_literal(rhs)
        elif isinstance(rhs, exp.Null):
            out[tgt.name.lower()] = None
    return out


# ------------------------------------------------------------------- schema


@dataclass
class ColumnInfo:
    name: str
    affinity: str  # INTEGER / REAL / TEXT / NUMERIC / BLOB
    notnull: bool
    pk: int  # 0 = not pk, else 1-based position in the pk


def _affinity(decl_type: str) -> str:
    t = (decl_type or "").upper()
    if "INT" in t:
        return "INTEGER"
    if any(k in t for k in ("CHAR", "CLOB", "TEXT")):
        return "TEXT"
    if "BLOB" in t or not t:
        return "BLOB"
    if any(k in t for k in ("REAL", "FLOA", "DOUB")):
        return "REAL"
    return "NUMERIC"


def table_schema(conn: sqlite3.Connection, table: str) -> list[ColumnInfo]:
    rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    # rows: (cid, name, type, notnull, dflt_value, pk)
    return [ColumnInfo(r[1], _affinity(r[2]), bool(r[3]), int(r[5])) for r in rows]


def _pk_columns(cols: list[ColumnInfo]) -> list[ColumnInfo]:
    """All PK columns in key order. A clone has to freshen every unpinned one, or a composite PK collides
    with its template and every injected row is silently lost."""
    return sorted((c for c in cols if c.pk), key=lambda c: c.pk)


# --------------------------------------------------------------- clone-edit


def _template_row(conn: sqlite3.Connection, table: str) -> dict[str, Any] | None:
    cur = conn.execute(f'SELECT * FROM "{table}" LIMIT 1')
    row = cur.fetchone()
    if row is None:
        return None
    names = [d[0] for d in cur.description]
    return dict(zip(names, row))


def _matching_row(conn: sqlite3.Connection, table: str, gold_sql: str) -> dict[str, Any] | None:
    """A row satisfying the gold WHERE, the base for boundary clones: perturbing one column of an in-scope row
    (not some row failing the other conjuncts) is what exposes a dropped/loosened conjunct."""
    try:
        tree = sqlglot.parse_one(gold_sql, read="sqlite")
    except sqlglot.ParseError:
        return None
    where = tree.args.get("where") if isinstance(tree, (exp.Update, exp.Delete)) else None
    if not isinstance(where, exp.Where):
        return None
    try:
        cur = conn.execute(f'SELECT * FROM "{table}" {where.sql(dialect="sqlite")} LIMIT 1')
    except sqlite3.Error:
        return None
    row = cur.fetchone()
    if row is None:
        return None
    names = [d[0] for d in cur.description]
    return dict(zip(names, row))


def _next_pk(conn: sqlite3.Connection, table: str, pk_col: str) -> int:
    cur = conn.execute(f'SELECT MAX("{pk_col}") FROM "{table}"')
    hi = cur.fetchone()[0]
    return (int(hi) if hi is not None else 0) + 1


def _insert_clone(
    conn: sqlite3.Connection,
    table: str,
    cols: list[ColumnInfo],
    template: dict[str, Any],
    overrides: dict[str, Any],
) -> bool:
    """Insert one clone -> True, or False on a constraint violation (just fewer edge rows, not fatal). The
    caller folds PK freshening into `overrides` (see `_emit`).

    Columns match case-insensitively: override keys come from the SQL (`manager_id`), the schema may say
    `MANAGER_ID`, and a case-sensitive merge would silently drop the override."""
    over = {k.lower(): v for k, v in overrides.items()}
    tmpl = {k.lower(): v for k, v in template.items()}
    names = [c.name for c in cols]
    placeholders = ", ".join("?" for _ in names)
    col_sql = ", ".join(f'"{n}"' for n in names)
    vals = [over[c.name.lower()] if c.name.lower() in over
            else tmpl.get(c.name.lower()) for c in cols]
    try:
        conn.execute(
            f'INSERT INTO "{table}" ({col_sql}) VALUES ({placeholders})',
            vals,
        )
        return True
    except sqlite3.Error:
        return False


def _boundary_values(lit: Any, op: str) -> list[Any]:
    """Edge values around one predicate literal."""
    if isinstance(lit, bool):  # guard: bool is an int subclass
        return [lit]
    if isinstance(lit, int):
        return [lit - 1, lit, lit + 1]
    if isinstance(lit, float):
        eps = abs(lit) * 1e-6 or 1e-6
        return [lit - eps, lit, lit + eps]
    if isinstance(lit, str):
        return [lit, lit + "_x"]  # exact match + near miss
    return []


def _case_variant(s: str) -> str | None:
    """ASCII case flip of `s`, or None if that changes nothing. Separates the case-insensitive LIKE from
    case-sensitive `=` / `GLOB` / IN."""
    if not isinstance(s, str):
        return None
    flipped = s.swapcase()
    return flipped if flipped != s else None


def _non_member(members: list[Any]) -> Any:
    """A value not in `members` (the IN family's out-of-scope clone)."""
    m0 = members[0]
    if isinstance(m0, bool):
        return not m0
    if isinstance(m0, (int, float)):
        hi = max(m for m in members if isinstance(m, (int, float)) and not isinstance(m, bool))
        return hi + 1
    return str(m0) + "_x"


def _flip_one_char(s: str) -> str | None:
    """`s` with its first char changed (for a LIKE near miss), or None if empty."""
    if not isinstance(s, str) or not s:
        return None
    c = s[0]
    repl = "Z" if c not in ("Z", "z") else "Q"
    return repl + s[1:]


def _like_example(pattern: str, fixed: str) -> str:
    """A string from `fixed` matching `pattern`'s % shape: `p%` -> fixed+"z", `%s` -> "z"+fixed, `%i%` ->
    "z"+fixed+"z", no % -> fixed."""
    lead = pattern.startswith("%")
    trail = pattern.endswith("%")
    if lead and trail:
        return "z" + fixed + "z"
    if trail:
        return fixed + "z"
    if lead:
        return "z" + fixed
    return fixed


def _fail_value(t: PredTarget) -> Any:
    """A value failing atom `t`, or None. Put on a gold-matching row it makes the atom false there: a
    statement with the atom skips the row, one without it still writes it."""
    if t.kind == "in":
        return _non_member(t.members) if t.members else None
    if t.kind == "like":
        flipped = _flip_one_char(t.fixed or "")
        if flipped is None or flipped == (t.fixed or ""):
            return None
        return _like_example(t.pattern or "", flipped)
    if t.kind == "subquery":
        return None  # _inject_subquery handles these
    lit, op = t.literal, t.op
    if op == "is":
        return 0  # any non-NULL fails IS NULL
    if isinstance(lit, bool):
        return not lit
    if isinstance(lit, str):
        return lit if op == "!=" else lit + "_x"
    if isinstance(lit, int):
        return {"=": lit + 1, "!=": lit, ">": lit, ">=": lit - 1,
                "<": lit, "<=": lit + 1}.get(op)
    if isinstance(lit, float):
        eps = abs(lit) * 1e-6 or 1e-6
        return {"=": lit + eps, "!=": lit, ">": lit, ">=": lit - eps,
                "<": lit, "<=": lit + eps}.get(op)
    return None


def _perturb_value(v: Any, affinity: str) -> Any:
    """A value visibly different from `v`: a collateral/omitted SET write only shows on a row whose current
    value differs from what it writes."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return v + 1
    if isinstance(v, str):
        return v + "_x"
    # NULL / blob: any non-NULL value of the right affinity
    return 1 if affinity in ("INTEGER", "REAL", "NUMERIC") else "_x"


_UNSET = object()  # sentinel: no direct-pin value for a column group yet


def _atom_satisfy_value(t: PredTarget) -> tuple[bool, Any]:
    """(ok, value) satisfying atom `t` (inverse of `_fail_value`); ok=False if we can't make one (subquery,
    non-numeric inequality)."""
    if t.kind == "in":
        return (True, t.members[0]) if t.members else (False, None)
    if t.kind == "like":
        return True, _like_example(t.pattern or "", t.fixed or "")
    if t.kind == "subquery":
        return False, None  # _inject_subquery handles these
    lit, op = t.literal, t.op
    if op == "is":
        return True, None  # IS NULL
    if isinstance(lit, bool):
        return (True, lit) if op in ("=", ">=", "<=") else (True, not lit)
    if op == "=":
        return True, lit
    if op == "!=":
        return True, _perturb_value(lit, "TEXT")  # any value distinct from lit
    # inequalities: numeric only (K-1 / K / K+1); non-numeric -> unsupported.
    if isinstance(lit, (int, float)):
        return True, {">": lit + 1, ">=": lit, "<": lit - 1, "<=": lit}.get(op)
    return False, None


def _satisfy_group(atoms: list[PredTarget]) -> tuple[bool, Any]:
    """One value satisfying every atom on a column. Pins (=, IS NULL, !=, IN, LIKE) win; numeric inequalities
    fold into [lo, hi] (BETWEEN -> lo). (False, _) if an atom can't be satisfied or the range is empty."""
    lo = hi = None
    pinned: Any = _UNSET
    for t in atoms:
        if t.kind in ("in", "like") or t.op in ("=", "is", "!="):
            ok, v = _atom_satisfy_value(t)
            if not ok:
                return False, None
            pinned = v  # last pin wins (there's almost always just one)
        elif t.op in (">", ">=", "<", "<="):
            ok, v = _atom_satisfy_value(t)
            if not ok:
                return False, None  # non-numeric inequality
            if t.op in (">", ">="):
                lo = v if lo is None else max(lo, v)
            else:
                hi = v if hi is None else min(hi, v)
        else:
            return False, None
    if pinned is not _UNSET:
        return True, pinned
    if lo is not None and hi is not None:
        return (False, None) if lo > hi else (True, lo)
    if lo is not None:
        return True, lo
    if hi is not None:
        return True, hi
    return False, None


def _full_scope_overrides(
    gold_targets: list[PredTarget],
    cols: list[ColumnInfo],
    diff_atoms: list[PredTarget],
    pk_names: set[str],
) -> dict[str, Any] | None:
    """Overrides for one clone satisfying every gold atom at once, so a conjunctive gold matching no seed row
    still gets a row to act on. None if a gold atom is a subquery or can't be satisfied. A gold atom on a PK
    column stays in (the caller uses it as the clone's key; fine, since in an empty scope no row holds it).

    `diff_atoms` on columns the gold doesn't pin get a failing value, so a scope-narrowing candidate skips the
    row the gold writes. Label-blind: just another row both see."""
    if any(t.kind == "subquery" for t in gold_targets):
        return None
    col_names = {c.name.lower() for c in cols}
    groups: dict[str, list[PredTarget]] = {}
    for t in gold_targets:
        if t.column.lower() in col_names:
            groups.setdefault(t.column, []).append(t)
    if not groups:
        return None
    overrides: dict[str, Any] = {}
    for col, atoms in groups.items():
        ok, val = _satisfy_group(atoms)
        if not ok:
            return None  # an unsatisfiable gold atom -> no reliable full-scope row
        overrides[col] = val
    pinned = {c.lower() for c in overrides}
    for t in diff_atoms:
        cl = t.column.lower()
        if cl in pinned or cl not in col_names or cl in pk_names:
            continue  # gold-pinned / absent / PK: leave alone
        fv = _fail_value(t)
        if fv is not None:
            overrides[t.column] = fv
            pinned.add(cl)
    return overrides


def _full_scope_row(
    conn: sqlite3.Connection,
    table: str,
    gold_targets: list[PredTarget],
    diff_atoms: list[PredTarget],
    cols: list[ColumnInfo],
    pk_cols: list[ColumnInfo],
    base: dict[str, Any],
    emit,
) -> None:
    """Add one row satisfying every gold atom, for a conjunctive gold that's empty on pristine. The clone
    freshens the PK columns the gold doesn't pin. If the gold pins the whole PK to a key some row already
    has, a clone can't get in, so that row's other gold columns get edited into scope instead."""
    pk_names = {c.name.lower() for c in pk_cols}
    fs = _full_scope_overrides(gold_targets, cols, diff_atoms, pk_names)
    if not fs:
        return
    fs_lower = {k.lower(): k for k in fs}
    pinned_pk = [c for c in pk_cols if c.name.lower() in fs_lower]
    if pk_cols and len(pinned_pk) == len(pk_cols):
        # whole PK pinned -> a clone would collide with an existing holder
        where = " AND ".join(f'"{c.name}"=?' for c in pk_cols)
        key = [fs[fs_lower[c.name.lower()]] for c in pk_cols]
        try:
            hit = conn.execute(
                f'SELECT 1 FROM "{table}" WHERE {where} LIMIT 1', key).fetchone()
        except sqlite3.Error:
            hit = None
        if hit is not None:
            sets = {k: v for k, v in fs.items() if k.lower() not in pk_names}
            if sets:
                assigns = ", ".join(f'"{k}"=?' for k in sets)
                try:
                    conn.execute(f'UPDATE "{table}" SET {assigns} WHERE {where}',
                                 [*sets.values(), *key])
                except sqlite3.Error:
                    pass
            return
    emit(fs, base, {c.name for c in pinned_pk})


def _query_one(conn: sqlite3.Connection, table: str, where_sql: str | None) -> dict[str, Any] | None:
    """One row of `table` matching `where_sql` (a whole 'WHERE ...'), or None, also on any SQL error (e.g.
    the clause names a table this reduced DB lacks)."""
    if not where_sql:
        return None
    try:
        cur = conn.execute(f'SELECT * FROM "{table}" {where_sql} LIMIT 1')
    except sqlite3.Error:
        return None
    row = cur.fetchone()
    if row is None:
        return None
    names = [d[0] for d in cur.description]
    return dict(zip(names, row))


def _fresh_join_values(conn: sqlite3.Connection, table: str, col: str) -> tuple[Any, Any]:
    """Two fresh values for `table.col` that don't collide with existing data (join keys for subquery rows)."""
    try:
        hi = conn.execute(f'SELECT MAX("{col}") FROM "{table}"').fetchone()[0]
    except sqlite3.Error:
        hi = None
    if isinstance(hi, (int, float)) and not isinstance(hi, bool):
        return int(hi) + 1_000_001, int(hi) + 1_000_002
    return "_sqjoin_in_", "_sqjoin_out_"


# ------------------------------------------------------------- synthesis


@dataclass
class Instance:
    name: str
    path: Path


DEFAULT_FAMILIES = ("pristine", "boundary", "null", "dup")


# ------------------------------------------------------------ range family


RANGE_FAMILY = "range"     # the declared integer range under arithmetic SETs, see range_instances
_RANGE_WINDOW = 1024       # stored values scanned on each side of a boundary
_RANGE_TIE = 10 ** 7       # spacing of the 12-significant-digit rounding ties above 2**63
_RANGE_TIES = 4            # tie windows per boundary offset
_RANGE_SEEDS = 4           # clones per column


class _Unmodeled(Exception):
    """A statement or expression the one-row simulation does not model."""


def _statements(text: str | None) -> list[exp.Expression]:
    if not text:
        return []
    try:
        return [s for s in sqlglot.parse(text, read="sqlite") if s is not None]
    except sqlglot.errors.SqlglotError:
        return []


def _table_of(stmt: exp.Expression) -> str | None:
    t = stmt.args.get("this")
    return t.name.lower() if isinstance(t, exp.Table) else None


_ARITH = {exp.Add: "+", exp.Sub: "-", exp.Mul: "*", exp.Div: "/"}
_CMP = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=", exp.LT: "<", exp.LTE: "<="}


def _arith_sets(stmts: list[exp.Expression], table: str):
    """The SET right sides on `table` that compute with an operator."""
    for s in stmts:
        if isinstance(s, exp.Update) and _table_of(s) == table:
            for eq in s.args.get("expressions", []):
                rhs = getattr(eq, "expression", None)
                if rhs is not None and any(True for _ in rhs.find_all(*_ARITH)):
                    yield rhs


def _value(node, row: dict, d):
    """A SET expression on one row (lowercased column -> stored value), with the dialect's stored arithmetic."""
    if isinstance(node, exp.Paren):
        return _value(node.this, row, d)
    if isinstance(node, exp.Column):
        k = node.name.lower()
        if k not in row:
            raise _Unmodeled(f"column {k}")
        return row[k]
    if isinstance(node, exp.Literal):
        return _py_literal(node)
    if isinstance(node, exp.Null):
        return None
    if isinstance(node, exp.Neg):
        v = _value(node.this, row, d)
        if v is not None and not isinstance(v, (int, float)):
            raise _Unmodeled("negated text")
        return None if v is None else -v
    op = _ARITH.get(type(node))
    if op is None:
        raise _Unmodeled(type(node).__name__)
    a, b = _value(node.this, row, d), _value(node.expression, row, d)
    if a is None or b is None:
        return None
    try:
        return d.arith(op, a, b)
    except ValueError as e:
        raise _Unmodeled(str(e))


def _compare(op: str, a, b) -> bool:
    """Two stored values under a comparison; text sorts after every number, as the storage classes do."""
    if isinstance(a, str) != isinstance(b, str):
        if op in ("=", "!="):
            return op == "!="
        a, b = (1, 0) if isinstance(a, str) else (0, 1)
    return {"=": a == b, "!=": a != b, ">": a > b, ">=": a >= b, "<": a < b, "<=": a <= b}[op]


def _truth(node, row: dict, d):
    """Three-valued truth of a WHERE condition on one row: True, False or None (unknown)."""
    if isinstance(node, exp.Paren):
        return _truth(node.this, row, d)
    if isinstance(node, (exp.And, exp.Or)):
        a, b = _truth(node.this, row, d), _truth(node.expression, row, d)
        if isinstance(node, exp.And):
            return False if False in (a, b) else (None if None in (a, b) else True)
        return True if True in (a, b) else (None if None in (a, b) else False)
    if isinstance(node, exp.Not):
        a = _truth(node.this, row, d)
        return None if a is None else not a
    if isinstance(node, exp.Is):
        if not isinstance(node.expression, exp.Null):
            raise _Unmodeled("IS")
        return _value(node.this, row, d) is None
    if isinstance(node, exp.Between):
        v, lo, hi = (_value(node.this, row, d), _value(node.args["low"], row, d), _value(node.args["high"], row, d))
        if None in (v, lo, hi):
            return None
        return _compare("<=", lo, v) and _compare("<=", v, hi)
    if isinstance(node, exp.In):
        if node.args.get("query") is not None or not node.expressions:
            raise _Unmodeled("IN")
        v = _value(node.this, row, d)
        members = [_value(e, row, d) for e in node.expressions]
        if v is None:
            return None
        if any(m is not None and _compare("=", v, m) for m in members):
            return True
        return None if None in members else False
    op = _CMP.get(type(node))
    if op is None:
        raise _Unmodeled(type(node).__name__)
    a, b = _value(node.this, row, d), _value(node.expression, row, d)
    return None if a is None or b is None else _compare(op, a, b)


def _holds(where, row: dict, d) -> bool:
    """Whether the row is in a statement's scope. A condition the simulation does not model counts as
    satisfied: every instance is confirmed by execution, so the approximation can only lose a seed."""
    if where is None:
        return True
    try:
        return _truth(where.this, row, d) is True
    except _Unmodeled:
        return True


def _static_where(stmts: list[exp.Expression], table: str, row: dict, col: str, d) -> dict[int, bool]:
    """The truth, on the base row, of every WHERE condition that reads neither the scanned column nor a column
    the program writes: it is the same for every scanned value, so it is evaluated once (keyed by statement id)."""
    written = {col} | {a.this.name.lower() for s in stmts if isinstance(s, exp.Update) and _table_of(s) == table
                       for a in s.args.get("expressions", []) if isinstance(getattr(a, "this", None), exp.Column)}
    out: dict[int, bool] = {}
    for s in stmts:
        w = s.args.get("where") if isinstance(s, (exp.Update, exp.Delete)) and _table_of(s) == table else None
        if w is not None and not any(c.name.lower() in written for c in w.find_all(exp.Column)):
            out[id(s)] = _holds(w, row, d)
    return out


def _final_row(stmts: list[exp.Expression], table: str, row: dict, d, static: dict[int, bool] | None = None) -> dict | None:
    """The row after the program's statements on `table`, on an instance holding this row alone; None once
    deleted. _Unmodeled for a statement or expression outside the simulation. `static`: WHERE truths that do
    not depend on the scanned value (`_static_where`)."""
    state = dict(row)
    static = static or {}
    for s in stmts:
        if _table_of(s) != table:
            continue
        applies = static[id(s)] if id(s) in static else _holds(s.args.get("where"), state, d)
        if isinstance(s, exp.Delete):
            if applies:
                return None
        elif isinstance(s, exp.Update):
            if not applies:
                continue
            new = {}
            for eq in s.args.get("expressions", []):
                tgt = getattr(eq, "this", None)
                if not isinstance(tgt, exp.Column):
                    raise _Unmodeled("SET target")
                new[tgt.name.lower()] = _value(eq.expression, state, d)
            state.update(new)
        else:
            raise _Unmodeled(type(s).__name__)
    return state


def _boundary_offsets(stmts: list[exp.Expression], table: str) -> tuple[set[int], set[int], bool, int]:
    """One program's arithmetic SETs on `table`, left to right: the running sums of the integer literals it adds
    or subtracts, the running products of those it multiplies by, whether it subtracts, and the total added --
    the offsets at which a stored value reaches the integer boundary along the program."""
    sums, products, total, product, subtracts = set(), set(), 0, 1, False
    for rhs in _arith_sets(stmts, table):
        terms = [n for n in rhs.walk() if type(n) in (exp.Add, exp.Sub, exp.Mul) and isinstance(n.expression, exp.Literal)
                 and isinstance(_py_literal(n.expression), int)]
        for n in reversed(terms):               # walk() is outermost first; the innermost term is leftmost
            k = _py_literal(n.expression)
            if isinstance(n, exp.Mul):
                if abs(k) > 1:
                    product *= abs(k)
                    products.add(product)
            else:
                total += k if isinstance(n, exp.Add) else -k
                subtracts |= isinstance(n, exp.Sub) or k < 0
                sums.add(abs(total))
    return sums, products, subtracts, abs(total)


def _range_seeds(gold: list, cand: list, table: str, col: str, base: dict, cols: list, d) -> list[int]:
    """Values of the INTEGER column `col` on the base row at which the two programs' stored results differ. The
    scan covers the dialect's integer boundary less each program's running offsets, and the 12-significant-digit
    rounding ties above it: an integer sum that leaves the range is computed in floating point, and two programs
    that reach the boundary with different operands round differently."""
    rng = d.integer_range()
    if rng is None:
        return []
    lo, hi = rng
    row = {k.lower(): v for k, v in base.items()}
    gs, gp, gsub, gtotal = _boundary_offsets(gold, table)
    cs, cp, csub, ctotal = _boundary_offsets(cand, table)
    sums, products = gs | cs, gp | cp
    centers = [hi - s for s in sorted(sums)] + [hi // p for p in sorted(products)]
    if gsub or csub:
        centers += [lo + s for s in sorted(sums)]
    first = (hi // _RANGE_TIE) * _RANGE_TIE + _RANGE_TIE // 2
    for s in sorted({gtotal, ctotal}):       # the rounding ties matter for the stored total
        centers += [first + i * _RANGE_TIE - s for i in range(_RANGE_TIES)]
    static = {"g": _static_where(gold, table, row, col, d), "c": _static_where(cand, table, row, col, d)}

    def final(stmts, x):
        r = dict(row)
        r[col] = x
        s = _final_row(stmts, table, r, d, static["g" if stmts is gold else "c"])
        return None if s is None else {k: d.canonical_cell(v) for k, v in s.items()}

    def overflowed(x) -> bool:
        """Some cell became a float along either program: the only way their stored results can differ."""
        for s in (final(gold, x), final(cand, x)):
            if s is not None and any(isinstance(v, float) and not isinstance(row.get(k), float) for k, v in s.items()):
                return True
        return False

    seeds: list[int] = []
    try:
        for c in dict.fromkeys(centers):
            a, b = max(lo, c - _RANGE_WINDOW), min(hi, c + _RANGE_WINDOW)
            if a > b or not (overflowed(a) or overflowed(b)):
                continue
            for x in range(a, b + 1):
                if final(gold, x) != final(cand, x):
                    seeds.append(x)
                    break
            if len(seeds) >= _RANGE_SEEDS:
                break
    except _Unmodeled:
        return []
    return seeds


def _complete_parents(conn: sqlite3.Connection, table: str, depth: int = 3) -> None:
    """give every row of `table` that references a missing parent a parent row, cloned from a row of
    the parent table with the referenced key set to the child's value (parents of parents up to `depth`), so
    that an injected clone of a stored row stays admissible under enforced foreign keys on a sampled seed.
    A reference that cannot be completed is left as it is (the instance is then skipped as inadmissible)."""
    todo = [table]
    for _ in range(depth):
        added: list[str] = []
        for t in todo:
            groups: dict[int, list] = {}
            for fk in conn.execute(f'PRAGMA foreign_key_list("{t}")'):     # (id, seq, parent, from, to, ...)
                groups.setdefault(fk[0], []).append(fk)
            try:
                violations = conn.execute(f'PRAGMA foreign_key_check("{t}")').fetchall()
            except sqlite3.Error:
                continue
            for _, rowid, parent, fkid in violations:
                group = sorted(groups.get(fkid, []), key=lambda f: f[1])
                if not group:
                    continue
                vals = conn.execute(f'SELECT {", ".join(chr(34) + f[3] + chr(34) for f in group)} FROM "{t}" '
                                    f'WHERE rowid = ?', (rowid,)).fetchone()
                if vals is None or None in vals:
                    continue
                pcols = [f[4] for f in group]
                if None in pcols:                       # the reference names the parent's primary key implicitly
                    pcols = [r[1] for r in sorted(conn.execute(f'PRAGMA table_info("{parent}")'), key=lambda r: r[5]) if r[5]]
                    if len(pcols) != len(vals):
                        continue
                template, cols = _template_row(conn, parent), table_schema(conn, parent)
                if template is None or not cols:
                    continue
                over = dict(zip(pcols, vals))
                for c in cols:                          # a unique column keeps the row from colliding with its template
                    if c.name.lower() in _unique_columns(conn, parent) and c.name.lower() not in {p.lower() for p in pcols}:
                        v = template.get(c.name)
                        over[c.name] = (_next_pk(conn, parent, c.name) if isinstance(v, (int, float)) and not isinstance(v, bool)
                                        else f"{v}_p{rowid}")
                if _insert_clone(conn, parent, cols, template, over):
                    added.append(parent)
        todo = list(dict.fromkeys(added))
        if not todo:
            return


def _unique_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Lowercased columns under a UNIQUE constraint or unique index (the primary key included)."""
    out: set[str] = set()
    for idx in conn.execute(f'PRAGMA index_list("{table}")'):
        if idx[2]:                                       # unique
            out |= {r[2].lower() for r in conn.execute(f'PRAGMA index_info("{idx[1]}")') if r[2]}
    return out


def range_instances(seed: Path, gold_program: str, cand_program: str | None, workdir: Path,
                    max_clones: int = 24) -> list[Instance]:
    """for each table an arithmetic SET of the gold program writes, an instance adding clones of a
    gold-matching row whose INTEGER source column holds a value at the dialect's integer boundary where the two
    programs' stored results differ (`_range_seeds`). No instance when the programs never reach the boundary.
    Label-blind: derived from the two program texts and the stored schema alone."""
    from specdb.dialect.base import resolve
    d = resolve(None)
    gold, cand = _statements(gold_program), _statements(cand_program)
    tables = [t for t in dict.fromkeys(_table_of(s) for s in gold if isinstance(s, exp.Update))
              if t and any(True for _ in _arith_sets(gold, t))]
    plans = []
    with closing(sqlite3.connect(f"file:{seed}?mode=ro", uri=True)) as conn:
        for table in tables:
            first = next(s for s in gold if isinstance(s, exp.Update) and _table_of(s) == table).sql(dialect="sqlite")
            cols = table_schema(conn, table)
            base = (_matching_row(conn, table, first) or _template_row(conn, table)) if cols else None
            if base is None:
                continue
            by_lower = {c.name.lower(): c for c in cols}
            sources = {c.name.lower() for rhs in _arith_sets(gold + cand, table) for c in rhs.find_all(exp.Column)}
            probes = {}
            for col in sorted(sources):
                c = by_lower.get(col)
                if c is None or c.affinity != "INTEGER" or c.pk:
                    continue
                seeds = _range_seeds(gold, cand, table, col, base, cols, d)
                if seeds:
                    probes[c.name] = seeds
            if probes:
                plans.append((table, first, probes))
    out: list[Instance] = []
    workdir.mkdir(parents=True, exist_ok=True)
    for table, first, probes in plans:
        path = workdir / f"inst_range_{table}.sqlite"
        shutil.copy(seed, path)
        with closing(sqlite3.connect(path)) as conn:
            _inject(conn, table, [], RANGE_FAMILY, max_clones, first, range_values=probes)
            _complete_parents(conn, table)
            conn.commit()
        out.append(Instance(name=f"range_{table}", path=path))
    return out


TEXT_FN_FAMILY = "text_fn"     # opt-in, see text_probes
# the families SpecDB's execution fallback builds (the labeler's frozen path keeps DEFAULT_FAMILIES);
# + the integer-range family
FALLBACK_FAMILIES = DEFAULT_FAMILIES + (TEXT_FN_FAMILY, RANGE_FAMILY)


def text_probes(sqls: list[str], table: str | None) -> dict[str, list[str]]:
    """text values that make a string function in either statement change its argument.

    A copy written as `REPLACE(col, ' lb (kg)', '')` or `SUBSTR(col, INSTR(col, ' ') + 1)` equals the
    plain copy on every stored value that lacks the pattern, so no other family separates the two.
    For each string function applied to a column -- REPLACE (its pattern), INSTR (its substring), TRIM
    (its characters, a space by default), UPPER / LOWER (a mixed-case value) -- one value that the
    function changes. Derived from the statement texts only, so the probes are label-blind.
    Returns {column (lower): [values]}."""
    out: dict[str, list[str]] = {}
    lit = lambda e: e.this if isinstance(e, exp.Literal) and e.is_string and e.this else None  # noqa: E731
    for s in sqls:
        try:
            trees = [t for t in sqlglot.parse(s, read="sqlite") if t is not None]   # a program text: several
        except sqlglot.errors.SqlglotError:
            continue
        for n in (n for t in trees for n in t.walk()):
            if not isinstance(n, (exp.Replace, exp.StrPosition, exp.Trim, exp.Upper, exp.Lower)):
                continue
            col = n.this
            if not isinstance(col, exp.Column) or (col.table and table and col.table.lower() != table.lower()):
                continue
            if isinstance(n, exp.Replace):
                vals = [f"a{p}b"] if (p := lit(n.args.get("expression"))) else []
            elif isinstance(n, exp.StrPosition):
                vals = [f"a{p}b"] if (p := lit(n.args.get("substr"))) else []
            elif isinstance(n, exp.Trim):
                p = lit(n.args.get("expression")) or " "
                vals = [f"{p}a{p}"]
            else:
                vals = ["aB"]
            got = out.setdefault(col.name.lower(), [])
            got += [v for v in vals if v not in got]
    return {k: v for k, v in out.items() if v}


def synthesize_instances(
    seed: Path,
    gold_sql: str,
    workdir: Path,
    families: tuple[str, ...] = DEFAULT_FAMILIES,
    max_clones: int = 24,
    extra_sql: str | None = None,
) -> list[Instance]:
    """One DB per family under `workdir`. A family that can't inject anything (empty table etc.) ends up a
    pristine copy.

    `extra_sql` (usually the candidate) makes it candidate-aware: families cover both statements' atoms, and
    where the two differ (extra atoms, extra/omitted SET columns) we add clones and in-place edits of
    gold-matching rows. Otherwise a candidate adding a condition on a column the gold never mentions, which the
    matching rows happen to satisfy, stays invisible. Still label-blind: built from the two texts only and
    applied before either runs, so equivalent statements can't diverge.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    table, targets = predicate_targets(gold_sql)
    targets = list(targets)
    diff_atoms: list[PredTarget] = []
    diff_set_cols: list[str] = []
    if extra_sql and table:
        cand_table, cand_targets = predicate_targets(extra_sql)
        if cand_table and cand_table.lower() == table.lower():
            gold_keys = {_atom_key(t) for t in targets}
            cand_keys = {_atom_key(t) for t in cand_targets}
            for t in cand_targets:
                if _atom_key(t) not in gold_keys:
                    targets.append(t)      # union: boundary/null clones aim here too
                    diff_atoms.append(t)   # cand-only: in-place failing edits
            # gold-only atoms (candidate dropped/changed a conjunct)
            diff_atoms += [t for t in targets if _atom_key(t) in gold_keys - cand_keys]
            diff_set_cols = sorted(_set_columns(gold_sql) ^ _set_columns(extra_sql))
    instances: list[Instance] = []
    probes = (text_probes([gold_sql] + ([extra_sql] if extra_sql else []), table)
              if TEXT_FN_FAMILY in families and table else {})

    for fam in families:
        if fam == TEXT_FN_FAMILY and not probes:
            continue                       # no string function on a column: nothing to probe
        if fam == RANGE_FAMILY:            # its own instances, one per written table that reaches the boundary
            instances += range_instances(seed, gold_sql, extra_sql, workdir, max_clones)
            continue

        path = workdir / f"inst_{fam}.sqlite"
        shutil.copy(seed, path)
        if fam != "pristine" and table:
            try:
                # close explicitly: `with connect()` only commits, and on a WAL seed the injected rows
                # sit in -wal until GC, so a later copy of the file (run_program) could miss them
                with closing(sqlite3.connect(path)) as conn:
                    # FKs off: clones may carry dangling FK values and reduced seeds drop parent tables
                    _inject(conn, table, targets, fam, max_clones, gold_sql,
                            diff_atoms=diff_atoms, diff_set_cols=diff_set_cols, text_probes=probes)
                    conn.commit()
            except sqlite3.Error:
                pass  # leave it as a pristine copy
        instances.append(Instance(name=fam, path=path))
    return instances


def _inject(
    conn: sqlite3.Connection,
    table: str,
    targets: list[PredTarget],
    family: str,
    max_clones: int,
    gold_sql: str,
    diff_atoms: list[PredTarget] = (),
    diff_set_cols: list[str] = (),
    text_probes: dict[str, list[str]] | None = None,
    range_values: dict[str, list[int]] | None = None,
) -> None:
    cols = table_schema(conn, table)
    template = _template_row(conn, table)
    if template is None or not cols:
        return
    # clone from an in-scope row so the other conjuncts still hold (that's what catches a loosened
    # predicate); any row if nothing matches
    gold_match = _matching_row(conn, table, gold_sql)
    base = gold_match or template
    pk_cols = _pk_columns(cols)
    pk_names = {c.name.lower() for c in pk_cols}
    # fresh integer PKs start at MAX+1; non-integer PKs get a `<value>_c<n>` suffix
    pk_next = {c.name: _next_pk(conn, table, c.name)
               for c in pk_cols if c.affinity == "INTEGER"}
    col_names = {c.name.lower() for c in cols}
    pred_cols = [t for t in targets if t.column.lower() in col_names]
    injected = 0
    clone_seq = 0  # monotonic per successful clone -> distinct fresh PK tuples

    def _emit(overrides: dict[str, Any], from_row: dict[str, Any],
              pin_pk: set[str] = frozenset()) -> bool:
        # freshen every PK column not pinned, so the PK tuple is unique. `pin_pk`: PK columns the gold
        # means to set (only _full_scope_row pins); a pinned key that collides just fails the INSERT.
        nonlocal injected, clone_seq
        if injected >= max_clones:
            return False
        merged = dict(overrides)
        # don't freshen a PK column set in `overrides` either: that's an intended scope value (e.g. a
        # boundary on a composite-PK column) and a fresh key would destroy the witness. The other PK
        # columns keep it unique.
        keep = {c.lower() for c in pin_pk} | {k.lower() for k in overrides}
        for c in pk_cols:
            if c.name.lower() in keep:
                continue
            if c.name in pk_next:
                merged[c.name] = pk_next[c.name] + clone_seq
            else:
                bv = merged.get(c.name, from_row.get(c.name))
                merged[c.name] = f"{bv}_c{clone_seq}"
        if _insert_clone(conn, table, cols, from_row, merged):
            injected += 1
            clone_seq += 1
            return True
        return False

    if family == RANGE_FAMILY:
        # a gold-matching row at each boundary value of an INTEGER source column (range_instances).
        # A key column the gold fixes by equality keeps its value, or the clone leaves the gold's scope.
        _, atoms = predicate_targets(gold_sql)
        pins = {t.column for t in atoms if t.kind == "cmp" and t.op == "=" and t.column.lower() in pk_names}
        for col, vals in (range_values or {}).items():
            for v in vals:
                _emit({col: v}, base, pin_pk=pins)
        return

    if family == TEXT_FN_FAMILY:
        # each probe on a clone of an in-scope row, and on one gold-matching row in place (a
        # key-scoped write never reaches a fresh-key clone). Text columns only: a probe is a string.
        by_lower = {c.name.lower(): c for c in cols}
        where = None
        try:
            tree = sqlglot.parse_one(gold_sql, read="sqlite")
            w = tree.args.get("where") if isinstance(tree, (exp.Update, exp.Delete)) else None
            where = w.sql(dialect="sqlite") if isinstance(w, exp.Where) else None
        except sqlglot.errors.SqlglotError:
            pass
        for col, vals in (text_probes or {}).items():
            c = by_lower.get(col)
            if c is None or c.affinity != "TEXT" or c.pk:
                continue
            for v in vals:
                _emit({c.name: v}, base)
            if gold_match is not None and where:
                try:
                    conn.execute(f'UPDATE "{table}" SET "{c.name}" = ? WHERE rowid IN '
                                 f'(SELECT rowid FROM "{table}" {where} LIMIT 1)', (vals[0],))
                except sqlite3.Error:
                    pass
        return

    if family == "boundary":
        # unhide the gold's write: if matched rows already hold the SET literal, clones inheriting it make
        # the gold a no-op and a scope mutant invisible. Perturb those columns on the clone template only.
        setvals = _literal_set_values(gold_sql)
        if setvals:
            _bl = {c.name.lower(): c for c in cols}
            vis = dict(base)
            for k in list(vis):
                cl = k.lower()
                if cl in setvals and vis[k] == setvals[cl] and cl not in pk_names:
                    vis[k] = _perturb_value(vis[k], _bl[cl].affinity)
            base = vis
        # in-place edits of gold-matching rows, which clones can't do for a PK-keyed scope (a fresh-PK clone
        # can't re-enter `pk = K`). Before any injection, so only original seed rows get edited: otherwise,
        # for a gold empty on pristine, it'd knock the one injected in-scope row back out of scope.
        _inplace_edits(conn, table, gold_sql, diff_atoms, diff_set_cols, cols,
                       pk_names, set_literals=setvals)
        # one clone satisfying every gold atom, so a conjunctive gold matching no seed row still has a row
        # to act on (else every within-scope mutant passes). Before the per-atom loop so max_clones can't
        # starve it; only when nothing matches, so it can't undo the differential edits above.
        if gold_match is None:
            _, gold_targets = predicate_targets(gold_sql)
            _full_scope_row(conn, table, gold_targets, list(diff_atoms), cols,
                            pk_cols, base, _emit)
        for t in pred_cols:
            if injected >= max_clones:
                break
            if t.kind == "in":
                _emit_in_family(_emit, base, t)
            elif t.kind == "like":
                _emit_like_family(_emit, base, t)
            elif t.kind == "subquery":
                _inject_subquery(conn, _emit, base, t)
            else:  # cmp (incl. BETWEEN >= / <=)
                for v in _boundary_values(t.literal, t.op):
                    _emit({t.column: v}, base)
        # sign/zero edges for arithmetic SETs: a source of 0 or -1 catches a wrong arith op
        for acol in _arith_columns(gold_sql):
            if acol.lower() in col_names:
                _emit({acol: 0}, base)
                _emit({acol: -1}, base)
        # frame-violation clones: the extra/omitted SET column holds a different value, so the write shows
        by_lower = {c.name.lower(): c for c in cols}
        for cl in diff_set_cols:
            c = by_lower.get(cl)
            if c is None or c.name.lower() in pk_names:
                continue
            _emit({c.name: _perturb_value(base.get(c.name), c.affinity)}, base)
    elif family == "null":
        # NULL each predicate column (3-valued logic) except PKs: a NULL PK isn't a real state (SQLite's
        # nullable non-INTEGER PK is a quirk), and it'd wrongly fail `pk IN (SELECT pk FROM t WHERE C)`
        # rewrites of `WHERE C`, which differ only when `NULL IN (..)` is unknown.
        for t in pred_cols:
            if t.column.lower() in pk_names:
                continue
            _emit({t.column: None}, base)
    elif family == "dup":
        # duplicates of the first rows (fresh PK only), for multiset / rows-affected semantics
        cur = conn.execute(f'SELECT * FROM "{table}" LIMIT {max_clones}')
        names = [d[0] for d in cur.description]
        for row in cur.fetchall():
            r = dict(zip(names, row))
            _emit(r, r)


# ------------------------------------------------------- boundary families


_PERTURB = object()  # sentinel: perturb the row's current value at edit time


def _inplace_edits(
    conn: sqlite3.Connection,
    table: str,
    gold_sql: str,
    diff_atoms: list[PredTarget],
    diff_set_cols: list[str],
    cols: list[ColumnInfo],
    pk_names: set[str],
    max_edits: int = 12,
    set_literals: dict[str, Any] | None = None,
) -> None:
    """In-place edits of gold-matching rows: an atom in only one statement gets a failing value, a SET
    column only one writes gets perturbed, and `set_literals` columns get unhidden (see
    `_literal_set_values`). Label-blind (runs before either statement). Spread over up to 4 matching rows
    (one for a PK-keyed scope, so edits stack -- fine, they all fail together). Never edits PKs; a
    constraint error just skips that edit."""
    edits: list[tuple[str, Any]] = []
    by_lower = {c.name.lower(): c for c in cols}
    for t in diff_atoms:
        c = by_lower.get(t.column.lower())
        if c is None or c.name.lower() in pk_names:
            continue
        v = _fail_value(t)
        if v is not None:
            edits.append((c.name, v))
    for cl in diff_set_cols:
        c = by_lower.get(cl)
        if c is None or c.name.lower() in pk_names:
            continue
        edits.append((c.name, _PERTURB))
    # unhide edits go on every sampled row: a divergence needs one row that both escapes the mutant's
    # scope and gets changed by the gold
    unhide: list[tuple[str, Any]] = []
    for cl, lit in (set_literals or {}).items():
        c = by_lower.get(cl)
        if c is None or c.name.lower() in pk_names:
            continue
        unhide.append((c.name, lit))
    if not edits and not unhide:
        return
    try:
        rows = conn.execute(
            f'SELECT rowid FROM "{table}" {_where_clause(gold_sql)} LIMIT 4').fetchall()
    except sqlite3.Error:
        return  # WITHOUT ROWID table or unresolvable WHERE -> clones only
    if not rows:
        return  # empty scope: nothing to edit, clones cover it
    rowids = [r[0] for r in rows]
    for i, (col_name, val) in enumerate(edits[:max_edits]):
        rid = rowids[i % len(rowids)]
        try:
            if val is _PERTURB:
                cur = conn.execute(
                    f'SELECT "{col_name}" FROM "{table}" WHERE rowid=?', (rid,)).fetchone()
                if cur is None:
                    continue
                val = _perturb_value(cur[0], by_lower[col_name.lower()].affinity)
            conn.execute(f'UPDATE "{table}" SET "{col_name}"=? WHERE rowid=?', (val, rid))
        except sqlite3.Error:
            continue
    for col_name, lit in unhide:
        for rid in rowids:
            try:
                cur = conn.execute(
                    f'SELECT "{col_name}" FROM "{table}" WHERE rowid=?', (rid,)).fetchone()
                if cur is None or cur[0] != lit:
                    continue  # write already observable on this row
                conn.execute(f'UPDATE "{table}" SET "{col_name}"=? WHERE rowid=?',
                             (_perturb_value(cur[0], by_lower[col_name.lower()].affinity), rid))
            except sqlite3.Error:
                continue


def _emit_in_family(emit, base: dict[str, Any], t: PredTarget) -> None:
    """IN clones: up to 3 members (in scope), a non-member (out), and a case variant of a string member
    (out for the case-sensitive IN, in for a case-insensitive candidate like LIKE)."""
    members = t.members or []
    for m in members[:3]:
        emit({t.column: m}, base)
    if members:
        emit({t.column: _non_member(members)}, base)
        if isinstance(members[0], str):
            cv = _case_variant(members[0])
            if cv is not None:
                emit({t.column: cv}, base)


def _emit_like_family(emit, base: dict[str, Any], t: PredTarget) -> None:
    """LIKE clones: a wildcard match with extra chars (an `=` on the fixed part misses it), a near miss with
    one fixed char flipped (catches over-broad candidates), and a case variant (in for LIKE, not `GLOB`/`=`)."""
    fixed = t.fixed or ""
    match = _like_example(t.pattern or "", fixed)
    emit({t.column: match}, base)
    flipped = _flip_one_char(fixed)
    if flipped is not None and flipped != fixed:
        emit({t.column: _like_example(t.pattern or "", flipped)}, base)
    cv = _case_variant(match)
    if cv is not None:
        emit({t.column: cv}, base)


def _sub_inserter(conn: sqlite3.Connection, sub_table: str):
    """(emit, lowercased sub-table columns). emit(overrides, from_row, join_col) clones a row into
    `sub_table`, freshening unpinned PK columns, and returns the join value it got (fresh if the join column
    is an unpinned PK), or None on a constraint failure."""
    scols = table_schema(conn, sub_table)
    spk_cols = _pk_columns(scols)
    spk_next = {c.name: _next_pk(conn, sub_table, c.name)
                for c in spk_cols if c.affinity == "INTEGER"}
    seq = [0]

    def emit(overrides: dict[str, Any], from_row: dict[str, Any], join_col: str) -> Any:
        merged = dict(overrides)
        pinned = {k.lower() for k in merged}
        for c in spk_cols:
            if c.name.lower() in pinned:
                continue
            if c.name in spk_next:
                merged[c.name] = spk_next[c.name] + seq[0]
            else:
                bv = from_row.get(c.name)
                merged[c.name] = f"{bv}_c{seq[0]}"
        if not _insert_clone(conn, sub_table, scols, from_row, merged):
            return None
        seq[0] += 1
        return merged.get(join_col)

    return emit, {c.name.lower() for c in scols}


def _inject_subquery(conn: sqlite3.Connection, emit_target, base: dict[str, Any],
                     t: PredTarget) -> None:
    """Subquery-scope rows, so changing the inner predicate shows:

      (a) a sub_table row satisfying the inner WHERE, with a fresh join key, + a target row with that key:
          in the gold scope, so a candidate that tightens or mis-joins misses it;
      (b) a sub_table row failing it, a second fresh key, + a target row: out of gold scope, but dropping the
          inner predicate pulls it in.

    Quietly does less if a constraint blocks an insert or sub_table isn't there."""
    sub_table, sub_col, outer_col = t.sub_table, t.sub_column, t.column
    if not (sub_table and sub_col):
        return
    try:
        emit_sub, sub_col_names = _sub_inserter(conn, sub_table)
    except sqlite3.Error:
        return
    if sub_col.lower() not in sub_col_names:
        return
    sub_tpl = _template_row(conn, sub_table)
    if sub_tpl is None:
        return

    inner = t.sub_where_sql
    matching = _query_one(conn, sub_table, inner) or sub_tpl
    nonmatching = None
    if inner and inner.upper().startswith("WHERE "):
        cond = inner[len("WHERE "):]
        nonmatching = _query_one(conn, sub_table, f"WHERE NOT ({cond})")

    j_in, j_out = _fresh_join_values(conn, sub_table, sub_col)
    jv = emit_sub({sub_col: j_in}, matching, sub_col)
    if jv is not None:
        emit_target({outer_col: jv}, base)
    if nonmatching is not None:
        jv2 = emit_sub({sub_col: j_out}, nonmatching, sub_col)
        if jv2 is not None:
            emit_target({outer_col: jv2}, base)
