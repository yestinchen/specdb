"""Program symbolic check: the row-local encoder over a sequence of UPDATE / DELETEs on one table.

Per row, the program is f_n o ... o f_1, each f_i firing iff its selector holds on the current value, so
same-row dependence (`x = x + 1` then `y = x`) is exact. Faithful iff every admissible input row ends in the
same (exists, value / NULL per column) state. Several tables are checked one by one when they don't interact
(no FK action, no subquery between them). Abstains (None; bounded search or execution decides) on an INSERT
the row model can't express, a non-row-local step, or interacting tables.

Faithful means: on every instance where the reference program completes, the candidate completes with the
same final state. Two parts of the check follow from it.
- Failure. A step fails on a row when it writes NULL into a NOT NULL column of that row (`_compose` returns
  the condition). A row on which the reference completes and the candidate fails is a difference; approval
  also needs equal final states on every row. A table with a CHECK constraint abstains when either side runs
  more than one statement on it.
- INSERT (`_insert_table_faithful`). A table's state is one symbolic existing row, present or absent, plus
  the rows the program inserts; later steps apply their transition to each. An INSERT fails on a NOT NULL
  violation or on a row equal to an alive row on a complete unique key. Approval needs the two programs to
  fail under exactly the same conditions and, where they complete, equal existing and inserted rows. This
  part only approves; differences are left to the bounded program search.
"""

from __future__ import annotations

import itertools

import sqlglot
import sqlglot.expressions as exp
import z3

from specdb.dialect.base import identifier_key

from specdb.symbolic.solver import Col, Row, Stmt, stmt_from_ir, _sel, _newval, _check, _unify, _model, Abstain, lookup_values


# --------------------------------------------------------------- virtual row


class _StateRow:
    """`Row` look-alike whose `column(lc)` gives the current composed (value, null), not the base vars,
    so selector / SET lowering composes for free."""

    def __init__(self, base: Row, state: dict[str, tuple]):
        self.shape = base.shape
        self.constraints = base.constraints
        self.no_null = base.no_null
        # lowering helpers read the dialect off the row
        self.dialect = getattr(base, "dialect", None)
        self.lookups = base.lookups
        self._state = state
        # `.val` / `.null` for helpers that reach in directly
        self.val = {lc: v for lc, (v, _) in state.items()}
        self.null = {lc: n for lc, (_, n) in state.items()}

    def column(self, name: str) -> tuple[z3.ExprRef, z3.BoolRef]:
        lc = identifier_key(name)
        if lc not in self._state:
            raise Abstain(f"unknown column {name}")
        return self._state[lc]


def _step(st: Stmt, base: Row, exists: z3.BoolRef, state: dict[str, tuple],
          columns=None) -> tuple[z3.BoolRef, dict[str, tuple], z3.BoolRef]:
    """One UPDATE / DELETE applied to a tracked row: (exists, state, fails). The step fails on
    the row when it is selected and a NOT NULL column is assigned NULL. `columns`
    restricts the state to those columns (an inserted row models only the columns statements
    name); every assigned column must be among them."""
    vr = _StateRow(base, state)
    sel = _sel(st.where, vr)
    fire = z3.And(exists, sel)
    if st.op == "delete":
        return z3.And(exists, z3.Not(sel)), state, z3.BoolVal(False)
    if columns is not None and any(lc not in columns for lc in st.sets):
        raise Abstain("an assigned column outside the tracked row's model")
    new_state: dict[str, tuple] = {}
    fails = []
    for lc in (base.shape if columns is None else columns):
        ov, on = state[lc]
        nv, nn = _newval(lc, st, vr)
        ov, nv = _unify(ov, nv)
        new_state[lc] = (z3.If(fire, nv, ov), z3.If(fire, nn, on))
        if lc in st.sets and base.shape[lc].notnull:
            fails.append(z3.And(fire, nn))
    return exists, new_state, z3.Or(*fails) if fails else z3.BoolVal(False)


def _compose(steps: list[Stmt], base: Row) -> tuple[z3.BoolRef, dict[str, tuple], z3.BoolRef]:
    """Fold the program into (exists, {col -> (value, null)}, fails) over one symbolic
    row. `exists` starts True (the input row is present); an UPDATE preserves
    existence and rewrites selected columns using the CURRENT values; a DELETE
    clears existence when its selector holds on the current values. `fails`: some step
    fails on the row (`_step`), so the program does not complete on an instance holding it."""
    exists: z3.BoolRef = z3.BoolVal(True)
    state: dict[str, tuple] = {lc: base.column(lc) for lc in base.shape}
    err: z3.BoolRef = z3.BoolVal(False)
    for st in steps:
        exists, state, fails = _step(st, base, exists, state)
        err = z3.Or(err, fails)
    return exists, state, err


# --------------------------------------------------------- IR program bridge

# Programs are compared IR vs IR: an ordered list of per-statement contracts. SQL only comes in at the lift
# (`lifter.extract_ir`), same as the single-statement check.


def _ir_table(ir) -> str:
    return identifier_key(ir.table)


def _ir_is_insert(ir) -> bool:
    from specdb.contracts import ir as IR
    return isinstance(ir, IR.InsertIR)


def _group_by_table_ir(irs: list) -> dict[str, list]:
    """Per-table subsequences, in program order."""
    groups: dict[str, list] = {}
    for ir in irs:
        groups.setdefault(_ir_table(ir), []).append(ir)
    return groups


def _stmts_from_irs(irs: list) -> list[Stmt] | None:
    """UPDATE/DELETE IRs -> symbolic `Stmt`s (empty = identity). None if one isn't row-local (INSERT,
    subquery), so the caller abstains for that table."""
    out: list[Stmt] = []
    for ir in irs:
        st = stmt_from_ir(ir)
        if st is None:
            return None
        out.append(st)
    return out


def _compare_one_table(g: list[Stmt], c: list[Stmt], shape: dict[str, Col], lookups=None):
    """Compose both single-table subprograms and prove per-row final-state equality. None = abstain."""
    from specdb.symbolic.solver import SymVerdict, statement_columns
    from specdb.dialect.base import resolve
    if not resolve(None).row_model_safe(shape, statement_columns(g + c)):
        return None
    # An intermediate state can violate a CHECK constraint, which is not modeled
    if next(iter(shape.values())).check and (len(g) > 1 or len(c) > 1):
        return None
    try:
        row = Row(shape, lookups=lookups)
        exg, vg, errg = _compose(g, row)
        exc, vc, errc = _compose(c, row)
        # A row on which the reference completes and the candidate fails
        res, s0 = _check(*row.constraints, z3.Not(errg), errc)
        if res == "sat":
            return SymVerdict(False, "failure", _model(s0, row))
        res, s = _check(*row.constraints, exg != exc)
        if res == "sat":
            return SymVerdict(False, "existence", _model(s, row))
        diffs: list[tuple[str, z3.BoolRef]] = []
        for lc in row.shape:
            pgv, pgn = vg[lc]
            pcv, pcn = vc[lc]
            pgv, pcv = _unify(pgv, pcv)
            equal = z3.And(pgn == pcn, z3.Or(pgn, pgv == pcv))
            diffs.append((lc, z3.Not(equal)))
        res, s2 = _check(*row.constraints, exg, z3.Or([d for _, d in diffs]))
        if res == "sat":
            return SymVerdict(False, "effect", _model(s2, row))
        return SymVerdict(True, "faithful")
    except Abstain:
        return None


# ------------------------------------------------------ INSERT steps


class _Inserted:
    """A row an INSERT added: `state` holds z3 (value, null) pairs for the modeled columns,
    `fixed` the stored (class, value) of every other column (no statement names those)."""

    def __init__(self, state: dict, fixed: dict):
        self.exists: z3.BoolRef = z3.BoolVal(True)
        self.state, self.fixed = state, fixed


def _const(col: Col, stored: tuple) -> tuple:
    """A stored (class, value) as the z3 (value, null) pair of the column's sort; abstains when
    the stored class is not the class the column's sort models."""
    from specdb.core.z3text import string_val
    klass, value = stored
    if klass == "null":
        zero = {"int": z3.IntVal(0), "real": z3.RealVal(0), "str": string_val("")}.get(col.sort)
        if zero is None:
            raise Abstain("inserted value outside the typed model", kind="class")
        return zero, z3.BoolVal(True)
    if col.sort == "int" and klass == "integer":
        return z3.IntVal(value), z3.BoolVal(False)
    if col.sort == "real" and klass == "integer":
        return z3.RealVal(value), z3.BoolVal(False)
    if col.sort == "real" and klass == "real":
        return z3.RealVal(value), z3.BoolVal(False)       # as the dialect lowers a real literal
    if col.sort == "str" and klass == "text":
        return string_val(value), z3.BoolVal(False)
    raise Abstain("inserted value outside the typed model", kind="class")


def _key_specs(irs: list, shape: dict[str, Col], alias: str | None) -> list:
    """Per inserted row, in order: "assigned" or the explicit integer key (None: no alias)."""
    from specdb.contracts import ir as IR
    out = []
    for ir in irs:
        if not isinstance(ir, IR.InsertIR):
            continue
        for payload in ir.rows:
            row = {identifier_key(k): v for k, v in payload.items()}
            if alias is None:
                out.append(None)
            elif row.get(alias) is None:
                out.append("assigned")
            elif isinstance(row[alias], bool) or not isinstance(row[alias], int):
                raise Abstain("a non-integer value for the integer primary key")
            else:
                out.append(row[alias])
    return out


def _simulate(irs: list, row: Row, present: z3.BoolRef, shape: dict[str, Col], modeled: list,
              keys: list, alias: str | None, assigned: list, dialect) -> tuple:
    """One program's steps on the existing row and on every row it inserts:
    (exists, state, inserted rows, fails, key constraints)."""
    from specdb.contracts import ir as IR
    from specdb.symbolic.solver import same_value
    exists, state = present, {lc: row.column(lc) for lc in shape}
    inserted: list[_Inserted] = []
    err: z3.BoolRef = z3.BoolVal(False)
    cons: list = []
    n_assigned = 0
    for ir in irs:
        if not isinstance(ir, IR.InsertIR):
            st = stmt_from_ir(ir)
            if st is None:
                raise Abstain("statement not row-local")
            exists, state, fails = _step(st, row, exists, state)
            err = z3.Or(err, fails)
            for t in inserted:
                t.exists, t.state, fails = _step(st, row, t.exists, t.state, modeled)
                err = z3.Or(err, fails)
            continue
        for payload in ir.rows:
            given = {identifier_key(k): v for k, v in payload.items()}
            if any(k not in shape for k in given):
                raise Abstain("INSERT names a column the table lacks")
            t_state, t_fixed = {}, {}
            for lc, col in shape.items():
                if lc == alias and given.get(lc) is None:
                    # the DBMS assigns the key: above every key the table holds (one above the
                    # largest, which may be negative; nothing else is assumed about it)
                    key = assigned[n_assigned]
                    n_assigned += 1
                    cons.append(z3.Implies(exists, key > state[lc][0]))
                    cons.extend(z3.Implies(t.exists, key > t.state[lc][0]) for t in inserted)
                    t_state[lc] = (key, z3.BoolVal(False))
                    continue
                if lc in given:
                    value = given[lc]
                    if not isinstance(value, (int, float, str, bool, type(None))):
                        raise Abstain("INSERT value is not a literal")
                else:
                    known, value = dialect.default_value(col.dflt) if col.has_default else (True, None)
                    if not known:
                        raise Abstain("unknown column default")
                stored = dialect.stored_pair(col, value)
                if stored[0] == "null" and col.notnull:
                    err = z3.BoolVal(True)          # NOT NULL: the INSERT fails on every instance
                if lc in modeled:
                    t_state[lc] = _const(col, stored)
                else:
                    t_fixed[lc] = stored
            new = _Inserted(t_state, t_fixed)
            # a complete non-NULL unique key equal to an alive row's: the INSERT fails
            for other_exists, other in [(exists, state)] + [(t.exists, t.state) for t in inserted]:
                for key_cols in keys:
                    same = [z3.And(z3.Not(new.state[lc][1]), z3.Not(other[lc][1]),
                                   same_value(new.state[lc][0], other[lc][0])) for lc in key_cols]
                    err = z3.Or(err, z3.And(other_exists, *same))
            inserted.append(new)
    return exists, state, inserted, err, cons


def _insert_table_faithful(g_irs: list, c_irs: list, shape: dict[str, Col], dialect=None) -> bool:
    """The two per-table sequences, at least one with an INSERT, are proved faithful
    (True) or left undecided (False). See the module docstring for the model. Conditions:

      * every statement is row-local or a literal INSERT, and fires no foreign key; the table has
        no trigger, generated column, conflict clause, CHECK, STRICT typing, AUTOINCREMENT, or
        UNIQUE index that is partial, over an expression or not BINARY;
      * no UPDATE writes a key column (the caller's `program_step_safe`), so an existing row
        keeps its key, two existing rows never start to conflict, and each row evolves alone;
      * assigned keys: both sides insert rows with the same key specification (assigned, or the
        same explicit integer) in the same order, and no DELETE precedes an assigned-key INSERT.
        The table then holds the same keys before each of those INSERTs on both sides, so the
        assigned keys coincide; each is above the existing row's key and every key inserted before;
      * a hidden row id (a rowid table without an alias) is assigned to every inserted row and is
        compared state: no DELETE precedes an INSERT, and the i-th inserted rows are compared.

    Obligation, for the existing row present or absent: the candidate fails exactly when the
    reference fails (stronger than the definition needs: it keeps a candidate that differs only
    where a broken contract fails from being approved); where neither fails, the existing row
    ends equal and the inserted rows end equal under one pairing."""
    from specdb.contracts import ir as IR
    from specdb.dialect.base import resolve
    from specdb.symbolic.solver import same_value, statement_columns
    d = resolve(dialect)
    if not shape:
        return False
    first = next(iter(shape.values()))
    if (first.check or first.unique_partial or first.strict or first.insert_conflict
            or first.generated_columns or any(c.triggered or c.collate for c in shape.values())
            or any(set(c.symbolic_unsafe) - {"foreign_keys"} for c in shape.values())
            or not all(d.fk_neutral(ir, shape) for ir in g_irs + c_irs)):
        return False
    if any(IR.lookups(ir) for ir in g_irs + c_irs):
        return False
    try:
        stmts = [stmt_from_ir(ir) for ir in g_irs + c_irs if not isinstance(ir, IR.InsertIR)]
        if any(st is None for st in stmts):
            return False
        keys = [list(k) for k in dict.fromkeys(first.unique_keys)]
        alias = next((lc for lc, c in shape.items() if c.rowid_alias), None)
        modeled = [lc for lc in shape
                   if lc in statement_columns(stmts) or lc == alias or any(lc in k for k in keys)]
        if any(lc not in shape for k in keys for lc in k) or not d.row_model_safe(shape, set(modeled)):
            return False
        specs = [_key_specs(side, shape, alias) for side in (g_irs, c_irs)]
        n_assigned = specs[0].count("assigned")
        if n_assigned or "assigned" in specs[1]:
            if specs[0] != specs[1]:
                return False
            for side in (g_irs, c_irs):
                last = max(i for i, ir in enumerate(side) if isinstance(ir, IR.InsertIR) and any(
                    {identifier_key(k): v for k, v in r.items()}.get(alias) is None for r in ir.rows))
                if any(isinstance(ir, IR.DeleteIR) for ir in side[:last]):
                    return False
        # A table with a hidden row id (no integer primary key alias) assigns one to every
        # inserted row, and the row id is part of the compared state: the same condition, and
        # the inserted rows are paired in insertion order only.
        hidden = first.hidden_rowid
        if hidden:
            for side in (g_irs, c_irs):
                inserts = [i for i, ir in enumerate(side) if isinstance(ir, IR.InsertIR)]
                if inserts and any(isinstance(ir, IR.DeleteIR) for ir in side[:inserts[-1]]):
                    return False
        assigned = [z3.Int(f"assigned_key_{i}") for i in range(n_assigned)]
        row = Row(shape, dialect=d)
        present = z3.Bool("existing_row_present")
        exg, vg, ing, errg, cons_g = _simulate(g_irs, row, present, shape, modeled, keys, alias, assigned, d)
        exc, vc, inc, errc, cons_c = _simulate(c_irs, row, present, shape, modeled, keys, alias, assigned, d)
        if len(ing) != len(inc):
            return False
        admissible = [*row.constraints, *cons_g, *cons_c]
        base = [*admissible, z3.Not(errg)]

        def differ(a: dict, b: dict, columns) -> z3.BoolRef:
            out = []
            for lc in columns:
                (av, an), (bv, bn) = a[lc], b[lc]
                out.append(z3.Not(z3.And(an == bn, z3.Or(an, same_value(av, bv)))))
            return z3.Or(*out) if out else z3.BoolVal(False)

        if _check(*base)[0] != "sat":
            return False                # the reference fails on every instance: nothing to compare
        if _check(*admissible, errg != errc)[0] != "unsat":
            return False
        if _check(*base, z3.Or(exg != exc, z3.And(exg, differ(vg, vc, list(shape)))))[0] != "unsat":
            return False
        if not ing:
            return True
        # the inserted rows end equal under one pairing (insertion order first)
        orders = (itertools.permutations(range(len(inc))) if len(inc) <= 4 and not hidden
                  else [tuple(range(len(inc)))])
        for order in orders:
            if any(ing[i].fixed != inc[j].fixed for i, j in enumerate(order)):
                continue
            pairs = [z3.Or(ing[i].exists != inc[j].exists,
                           z3.And(ing[i].exists, differ(ing[i].state, inc[j].state, modeled)))
                     for i, j in enumerate(order)]
            if _check(*base, z3.Or(*pairs))[0] == "unsat":
                return True
        return False
    except (Abstain, ValueError, OverflowError, z3.Z3Exception):
        return False


# ------------------------------------------------- multi-table decomposition


def _norm(sql: str) -> str:
    try:
        from specdb.dialect.base import default_dialect
        d = default_dialect()
        return d.key_sql(d.parse(sql))
    except sqlglot.errors.SqlglotError:
        return sql.strip()


def _without_repeated_deletes(irs: list) -> list[str]:
    """Rendered statements, dropping an immediately repeated DELETE that doesn't read its own table: the
    repeat matches no row, so it changes nothing and fires no trigger or FK action."""
    from specdb.contracts import ir as IR
    from specdb.dialect.base import identifier_key
    out: list[str] = []
    for ir in irs:
        sql = IR.render_sql(ir)
        if out and sql == out[-1] and isinstance(ir, IR.DeleteIR):
            tree = sqlglot.parse_one(sql, read="sqlite")
            reads = {identifier_key(t.name) for sub in tree.find_all(exp.Select) for t in sub.find_all(exp.Table)}
            if identifier_key(ir.table) not in reads:
                continue
        out.append(sql)
    return out


def program_identity(intent_irs: list, impl_irs: list) -> bool:
    """Same statements in the same order (canonical forms; a repeated self-contained DELETE counted once)
    -> same effects, schema effects included, on any DB. So it's safe to check before the schema guards."""
    from specdb.contracts import ir as IR
    if any(IR.lookups(x) for x in intent_irs + impl_irs):
        return False        # keyed-read uniqueness is only validated on the stored state
    try:
        return _without_repeated_deletes(intent_irs) == _without_repeated_deletes(impl_irs)
    except (ValueError, sqlglot.errors.SqlglotError):      # unrenderable contract: no identity
        return False


def _may_fail_on_the_way(irs: list, shape) -> bool:
    """A step of these UPDATE / DELETE contracts can fail on some row state: the table has a
    CHECK constraint, or an UPDATE assigns a NOT NULL column anything but a non-NULL literal."""
    from specdb.contracts import ir as IR
    if not shape or next(iter(shape.values())).check:
        return True
    for ir in irs:
        for a in getattr(ir, "assignments", ()):
            col = shape.get(identifier_key(a.column))
            if col is None or (col.notnull and not (
                    isinstance(a.expr, IR.ValueExpr) and a.expr.kind == "literal" and a.expr.value is not None)):
                return True
    return False


def symbolic_faithful_program_ir(intent_irs: list, impl_irs: list, shape_for, db=None):
    """Whole-program IR-vs-IR verdict, table by table, or None to abstain.

    In the guarded model (no subquery, no join, no trigger / FK effect) no statement reads another table, so
    a table's final state depends only on its own ordered subsequence. So cross-table interleavings are
    faithful without z3, and same-table UPDATE/DELETE reorders go to the row-local composition check.
    Reordered INSERTs on one table abstain (rowids follow insertion order). `shape_for(table)` -> Col-shape
    or None.

    With `db`, a table that fails only the typed value-domain rule (an INTEGER-affinity column that may hold
    REAL / TEXT) goes to `bounded.row_sequence_faithful` (exact value model, one tuple) instead."""
    from specdb.symbolic.solver import SymVerdict
    from specdb.contracts import ir as IR
    from specdb.symbolic.solver import fk_neutral_shapes, program_schema_safe
    from specdb.dialect.base import resolve
    if program_identity(intent_irs, impl_irs):          # before every schema guard
        return SymVerdict(True, "faithful")
    shape_for = fk_neutral_shapes((intent_irs, impl_irs), shape_for)
    exact_ok = False
    if not program_schema_safe((intent_irs, impl_irs), shape_for):
        # ok if only the value-domain rule fails and no step fires an FK
        exact_ok = (db is not None and program_schema_safe((intent_irs, impl_irs), shape_for, typing=False)
                    and all(resolve(None).fk_neutral(ir, shape_for(ir.table)) for ir in intent_irs + impl_irs))
        if not exact_ok:
            return None
    lookups = lookup_values(intent_irs, impl_irs, shape_for)
    gg = _group_by_table_ir(intent_irs)
    cg = _group_by_table_ir(impl_irs)
    # tables are independent: a proved difference anywhere is unfaithful; an abstain only matters if no
    # table differs
    abstain = False
    for table in sorted(set(gg) | set(cg)):
        gt, ct = gg.get(table, []), cg.get(table, [])
        if [IR.render_sql(x) for x in gt] == [IR.render_sql(x) for x in ct]:
            continue                      # identical typed literals and ordered effects
        if any(_ir_is_insert(x) for x in gt + ct):
            # The sequences differ and one inserts: proved faithful on the model of existing row + inserted
            # rows, or undecided (it reports no difference: the bounded program search does). The exact-model
            # path and looked-up values abstain.
            if exact_ok or lookups or not _insert_table_faithful(gt, ct, shape_for(table)):
                abstain = True
            continue
        # UPDATE/DELETE only (empty = identity): compare per row
        if exact_ok and not all(resolve(None).program_step_safe(x, shape_for(table)) for x in gt + ct):
            from specdb.symbolic.bounded import row_sequence_faithful
            # The exact-model comparison has no failure condition. With several
            # statements on a side, a step may fail on a state the final comparison never sees:
            # abstain unless every assignment to a NOT NULL column is a non-NULL literal and
            # the table has no CHECK constraint.
            if (len(gt) > 1 or len(ct) > 1) and _may_fail_on_the_way(gt + ct, shape_for(table)):
                abstain = True
                continue
            v = row_sequence_faithful(db, table, gt, ct)
            if v is None:
                abstain = True
                continue
            if not v.faithful:
                return SymVerdict(False, f"table:{table}", v.witness)
            continue
        gp = _stmts_from_irs(gt)
        cp = _stmts_from_irs(ct)
        shape = shape_for(table)
        if gp is None or cp is None or not shape:
            abstain = True
            continue
        v = _compare_one_table(gp, cp, shape, lookups)
        if v is None:
            abstain = True
            continue
        if not v.faithful:
            return SymVerdict(False, f"table:{table}", v.witness)
    # An approval over unbounded integers stands only where the dialect's bounded integers cannot overflow
    # differently on the two sides
    if abstain or not resolve(None).exact_arithmetic_comparable(intent_irs, impl_irs, shape_for):
        return None
    return SymVerdict(True, "faithful")
