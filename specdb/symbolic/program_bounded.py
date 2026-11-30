"""Bounded program search: look for a witness over whole programs, then confirm it by execution.

Covers what the program checks abstain on (a step fires an FK, INSERT subsequences differ, a step reads
another table on the exact-model path), but only ever says UNFAITHFUL:
- bounded DB: k symbolic tuples per involved table (tables a step writes or reads, their FK parents
  transitively, children of written tables), admissible incl. FKs
- run each program step by step: UPDATE / DELETE via the bounded transition, INSERT adds its literal rows
  (omitted rowid alias = max + 1; an AUTOINCREMENT table takes a key above every key it ever held); a
  NOT NULL / UNIQUE / FK (NO ACTION / RESTRICT) violation after a step aborts, like the DBMS
- a state where the reference runs cleanly and the candidate aborts or ends elsewhere is a witness; we
  build it as a real DB and run both. Only a difference execution confirms gets reported.

So it's sound whatever the bounded model approximates. Abstains on CASCADE / SET NULL / SET DEFAULT,
deferred FKs, triggers and collations. An FK between columns of different types is compared by the dialect
(`foreign_key_match`). `insert_witness` runs the search for one INSERT statement against one candidate.
"""
from __future__ import annotations

import re
import sqlite3
import tempfile

from specdb.core.sqlrun import scratch_dir   # RAM scratch, no disk syncs
from contextlib import closing
from fractions import Fraction
from pathlib import Path

import sqlglot.expressions as exp
import z3

from specdb.contracts import ir as IR
from specdb.dialect.base import identifier_key, resolve
from specdb.symbolic import bounded as B
from specdb.symbolic.solver import Abstain, _check
from specdb.symbolic.witness import REFINE_ROUNDS

MAX_TABLES = 6
KS = (1, 2, 3)


def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _catalog(db) -> tuple[dict, dict, set]:
    """(table key -> stored name, table key -> [(child cols, parent key, parent cols, on_update,
    on_delete)], tables with a deferred FK)."""
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
        names = {identifier_key(r[0]): r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        fks, deferred = {}, set()
        for k, t in names.items():
            groups: dict = {}
            for r in con.execute(f"PRAGMA foreign_key_list({_q(t)})"):
                groups.setdefault(r[0], []).append(r)
            fks[k] = [([identifier_key(x[3]) for x in g], identifier_key(g[0][2]),
                       [identifier_key(x[4]) if x[4] else None for x in g], g[0][5], g[0][6])
                      for g in groups.values()]
            (ddl,) = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
            if re.search(r"DEFERRABLE\s+INITIALLY\s+DEFERRED", ddl or "", re.I):
                deferred.add(k)
    return names, fks, deferred


def _involved(steps, names, fks) -> set | None:
    written = {identifier_key(s.table) for s in steps}
    read = set()
    for s in steps:
        if not isinstance(s, IR.InsertIR):
            read |= {identifier_key(t.name) for t in B._ast_from_ir(s).find_all(exp.Table)}
    tabs = written | read
    # a child table only matters if a step can break its refs (DELETE from the parent, or UPDATE of a
    # referenced column; unknown column list counts). Otherwise the witness just has no child rows.
    def breaks(p, pcols):
        for s in steps:
            if identifier_key(s.table) != p:
                continue
            if isinstance(s, IR.DeleteIR):
                return True
            if isinstance(s, IR.UpdateIR):
                cols = {identifier_key(a.column) for a in s.assignments}
                if any(c is None for c in pcols) or cols & set(pcols):
                    return True
        return False
    children = {c for c, lst in fks.items() for (_, p, pcols, _, _) in lst if p in written and breaks(p, pcols)}
    tabs |= children
    changed = True
    while changed:                          # FK parents, transitively
        changed = False
        for t in list(tabs):
            for (_, p, _, _, _) in fks.get(t, []):
                if p in names and p not in tabs:
                    tabs.add(p)
                    changed = True
    return tabs if all(t in names for t in tabs) else None


def _post_constraints(meta, rows) -> list:
    """NOT NULL and UNIQUE on a post-state (per-row admissibility is asserted once, on the base row)."""
    out = []
    for r in rows:
        for lc, c in meta.shape.items():
            if c.notnull and lc in r.null:
                out.append(z3.Implies(r.present, z3.Not(r.null[lc])))
    out += B._table_constraints(meta, [_Bare(r) for r in rows])
    return out


class _Bare:
    """Post-state tuple without its per-row constraints (for `_table_constraints`)."""

    def __init__(self, r):
        self.present, self.val, self.null, self.shape = r.present, r.val, r.null, r.shape
        self.constraints = []


class _NewRow:
    """Tuple an INSERT adds."""

    def __init__(self, base, tag, vals: dict):
        self.shape, self.tag, self.exact, self.rowid_col = base.shape, tag, set(), base.rowid_col
        self.present = z3.BoolVal(True)
        self.val = {lc: v for lc, (v, _) in vals.items()}
        self.null = {lc: n for lc, (_, n) in vals.items()}
        self.constraints = []

    def column(self, lc):
        return self.val[lc], self.null[lc]


def _assigned_key(name: str, held: list, extra: list) -> z3.ArithRef:
    """The key the DBMS assigns: one above the largest of `held` [(condition, key)], 1 when none holds."""
    key = z3.Int(name)
    extra.append(z3.And(*[z3.Implies(cond, key > v) for cond, v in held]))
    extra.append(z3.Or(key == 1, *[z3.And(cond, v == key - 1) for cond, v in held]))
    return key


def _insert(ir: IR.InsertIR, meta, rows: list, env, tag: str, extra: list, ever: list) -> list:
    """`ever`: (condition, key) of every key the table held before this statement and holds no
    longer in `rows` or not as that row's key now -- an AUTOINCREMENT table never reassigns one."""
    base = rows[0]
    new = []
    for i, payload in enumerate(ir.rows):
        if any(isinstance(v, IR.Lookup) for v in payload.values()):
            raise Abstain("program search: INSERT with a looked-up value")
        given = {identifier_key(c): v for c, v in payload.items()}
        vals = {}
        for lc, c in meta.shape.items():
            if lc in given and given[lc] is not None:
                v = int(given[lc]) if isinstance(given[lc], bool) else given[lc]
                lit = exp.Literal.string(v) if isinstance(v, str) else exp.Literal.number(v)
                vals[lc] = B._b_scalar(lit, env, c.sort)
            elif lc == meta.ipk:
                held = [(r.present, r.val[lc]) for r in rows + new]
                if meta.autoincrement:
                    held += ever
                vals[lc] = (_assigned_key(f"ins_{tag}_{i}_{lc}", held, extra), z3.BoolVal(False))
            elif lc in meta.defaults and meta.defaults[lc] is not None and str(meta.defaults[lc]).upper() != "NULL":
                try:
                    vals[lc] = B._b_scalar(exp.maybe_parse(str(meta.defaults[lc]), dialect="sqlite"), env, c.sort)
                except Abstain:
                    raise Abstain("program search: an unmodeled column default")
            else:
                vals[lc] = (B._b_scalar(exp.Null(), env, c.sort)[0], z3.BoolVal(True))
        if "rowid" in base.val and "rowid" not in meta.shape:
            held = [(r.present, r.val["rowid"]) for r in rows + new]
            vals["rowid"] = (_assigned_key(f"ins_{tag}_{i}_rowid", held, extra), z3.BoolVal(False))
        new.append(_NewRow(base, f"{tag}_{i}", vals))
    return rows + new


def _run(steps, env, metas, base, fk_list, tag, extra, fk: bool = True) -> tuple:
    """(final tuples per table, abort condition) of one program on the bounded DB."""
    state = {t: list(rows) for t, rows in base.items()}
    err = z3.BoolVal(False)
    # AUTOINCREMENT tables -- every key held so far (the base rows', then each state's)
    ever = {t: [(r.present, r.val[m.ipk]) for r in base[t]] for t, m in metas.items() if m.autoincrement and m.ipk}
    for i, ir in enumerate(steps):
        t = identifier_key(ir.table)
        env.tables = dict(state)
        env.memo = {}               # subquery choices are shared within one statement's state only
        if isinstance(ir, IR.InsertIR):
            state[t] = _insert(ir, metas[t], state[t], env, f"{tag}{i}", extra, ever.get(t, []))
        else:
            st = B._bstmt_from_tree(B._ast_from_ir(ir), True)
            if st is None or st.from_src:
                raise Abstain("program search: statement not lowerable")
            post = B._transition(st, env)
            state = {tab: [B._StateRow(base[tab][j] if j < len(base[tab]) else state[tab][j],
                                       f"{tag}{i}_{tab}_{j}", pres, vals)
                           for j, (pres, vals) in enumerate(entries)]
                     for tab, entries in post.items()}
        if t in ever:
            ever[t] = ever[t] + [(r.present, r.val[metas[t].ipk]) for r in state[t]]
        ok = _post_constraints(metas[t], state[t])
        if fk:                              # FKs enforced: a violating step aborts
            ok += B._fk_constraints(fk_list, state, env.dialect.foreign_key_match)
        err = z3.Or(err, z3.Not(z3.And(*ok)))
    return state, err


def _differ(gs, cs, metas) -> z3.BoolRef:
    parts = []
    for t in gs:
        g, c = gs[t], cs[t]
        for a, b in zip(g, c):
            cols = [lc for lc in metas[t].shape if lc in a.val and lc in b.val]
            same = z3.And(*[z3.And(a.null[lc] == b.null[lc], z3.Or(a.null[lc], B._eq_vals(a.val[lc], b.val[lc])))
                            for lc in cols])
            parts.append(z3.Or(a.present != b.present, z3.And(a.present, z3.Not(same))))
        if len(g) != len(c):
            parts.append(z3.BoolVal(True))      # unequal INSERT counts; execution confirms
    return z3.Or(*parts) if parts else z3.BoolVal(False)


def _py(d, v):
    val, _cls = d.witness_value(v)
    return float(val) if isinstance(val, Fraction) else val


def _instance(db, witness: dict, names: dict, dest: Path) -> bool:
    """DB with `db`'s schema (tables, indexes, triggers) holding only the witness rows."""
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as src:
        ddl = [r[0] for r in src.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND "
                                         "name NOT LIKE 'sqlite_%' ORDER BY type = 'table' DESC, rowid")]
    with closing(sqlite3.connect(dest)) as con:
        try:
            for sql in ddl:
                con.execute(sql)
            for t, rows in witness.items():
                for row in rows:
                    cols = list(row)
                    con.execute(f"INSERT INTO {_q(names[t])} ({', '.join(_q(c) for c in cols)}) "
                                f"VALUES ({', '.join('?' * len(cols))})", [row[c] for c in cols])
            if con.execute("PRAGMA foreign_key_check").fetchall():
                return False
        except sqlite3.Error:       # DBMS rejects the schema or witness: no instance
            return False
        con.commit()
    return True



def _literals(steps: list[str]) -> tuple:
    """The programs' literals: the witness search's domain pool, as in the bounded check."""
    import sqlglot
    out = set()
    for sql in steps:
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.ParseError:
            continue
        out |= {(lit.is_string, str(lit.this)) for lit in tree.find_all(exp.Literal)}
    return tuple(sorted(out))


def _witness(d, m, base, metas) -> dict:
    """Model's rows per table, in tuple order (= the instance's insertion order)."""
    witness = {}
    for t, rows in base.items():
        out = []
        for r in rows:
            if not z3.is_true(m.eval(r.present, model_completion=True)):
                continue
            row = {}
            for lc, c in metas[t].shape.items():
                if z3.is_true(m.eval(r.null[lc], model_completion=True)):
                    row[c.name] = None
                else:
                    row[c.name] = _py(d, m.eval(r.val[lc], model_completion=True))
            out.append(row)
        if out:
            witness[t] = out
    return witness


def _block(m, base) -> z3.BoolRef:
    """Block exactly this model's bounded DB. A permutation of its tuples stays allowed: it's a
    different insertion order."""
    diff = []
    for rows in base.values():
        for r in rows:
            diff.append(r.present != m.eval(r.present, model_completion=True))
            for lc in r.val:
                diff.append(z3.And(r.present, r.null[lc] != m.eval(r.null[lc], model_completion=True)))
                diff.append(z3.And(r.present, z3.Not(r.null[lc]), r.val[lc] != m.eval(r.val[lc], model_completion=True)))
    return z3.Or(*diff)


def _confirm(db, witness, names, gold_steps, cand_steps, fk) -> str | None:
    """Confirmed difference, "" if execution shows none, None if it can't run."""
    from specdb.execution.engine import _state_equal
    from specdb.execution.program_oracle import run_program
    with tempfile.TemporaryDirectory(dir=scratch_dir()) as td:
        inst = Path(td) / "w.sqlite"
        if not _instance(db, witness, names, inst):
            return ""
        try:
            g = run_program(inst, gold_steps, None, fk=fk)
            if g.error or g.state is None:
                return ""
            c = run_program(inst, cand_steps, None, fk=fk)
        except sqlite3.Error:      # e.g. a malformed FK in the schema
            return None
        if c.error:
            return f"candidate error: {c.error}"
        eq, changed = _state_equal(g.state, c.state)
        return "" if eq else f"final state differs on {changed}"

def program_witness(db, gold: list, cand: list, gold_steps: list[str], cand_steps: list[str],
                    dialect=None, fk: bool = True) -> dict | None:
    """Confirmed counterexample {"witness", "k", "reason"}, or None (abstain). `fk`: whether the eval
    enforces FKs; drives both the modeled aborts and the confirming run."""
    d = resolve(dialect, db)
    if any(not isinstance(s, (IR.UpdateIR, IR.DeleteIR, IR.InsertIR)) for s in gold + cand):
        return None
    try:
        names, fks, deferred = _catalog(db)
        tabs = _involved(gold + cand, names, fks)
    except (sqlite3.Error, Abstain, ValueError):
        return None
    if not tabs or len(tabs) > MAX_TABLES or tabs & deferred:
        return None
    for t in tabs:
        for (_, p, _, on_update, on_delete) in fks.get(t, []):
            if p in tabs and not {str(on_update).upper(), str(on_delete).upper()} <= {"NO ACTION", "RESTRICT"}:
                return None             # CASCADE / SET NULL / SET DEFAULT not modeled
    if d.has_triggers(db, [names[t] for t in tabs]):
        return None
    inserted = {identifier_key(s.table) for s in gold + cand if isinstance(s, IR.InsertIR)}
    metas = {}
    for t in sorted(tabs):
        m = d.load_table_meta(db, names[t], fk_neutral=True, no_insert=t not in inserted, assigned_keys=True)
        if m is None or m.collate:
            return None
        metas[t] = m
    consts = _literals(gold_steps + cand_steps)
    for k in KS:
        base = {t: [B.BRow(metas[t], f"pw{k}_{t}_{j}", d, ()) for j in range(k)] for t in sorted(tabs)}
        env = B.Env(tables=dict(base), meta=metas, extended=True, dialect=d, exact={}, consts=consts)
        try:
            cons = []
            for t in base:
                cons += B._table_constraints(metas[t], base[t])
            cons += B._fk_constraints(metas, base, d.foreign_key_match)
            extra: list = []
            gs, gerr = _run(gold, env, metas, base, metas, "g", extra, fk)
            cs, cerr = _run(cand, env, metas, base, metas, "c", extra, fk)
            env.tables = dict(base)
            # env.aux: transition side conditions (a scalar subquery's choice among its matches)
            goal = [*cons, *extra, *env.aux, z3.Not(gerr), z3.Or(cerr, _differ(gs, cs, metas))]
            # try the per-column literal domains first (a subset of admissible states), then the full space
            dom = B._domain_space(env)
        except (Abstain, B.StatementError, z3.Z3Exception, KeyError):
            return None
        for space in ([dom] if dom else []) + [[]]:
            q = [*goal, *space]
            # a model execution doesn't confirm (subquery choice != DBMS scan order, approximated value)
            # gets blocked and we solve again
            for _ in range(REFINE_ROUNDS):
                try:
                    res, s = (_check(*q, timeout_ms=B._SPACE_TIMEOUT_MS, budget="space") if space else _check(*q))
                except (Abstain, z3.Z3Exception):
                    if space:
                        break               # domain query over budget: go to the full space
                    return None
                if res != "sat":
                    break
                m = s.model()
                witness = _witness(d, m, base, metas)
                found = _confirm(db, witness, names, gold_steps, cand_steps, fk)
                if found is None:           # can't confirm on this schema: abstain
                    return None
                if found:
                    return {"witness": witness, "k": k, "reason": found[:200]}
                q.append(_block(m, base))
    return None


def _key_on_one_side(d, db, intent_ir, impl) -> bool:
    """Two INSERTs, one of which states a key the other lets the DBMS assign. They differ on some
    instance (the search would confirm it), yet agree wherever the stated key is the next one. An
    extracted contract often states the stored database's next key for a request that names
    none, so this case is left to the execution check, as before."""
    if not (isinstance(intent_ir, IR.InsertIR) and isinstance(impl, IR.InsertIR)):
        return False
    shape = d.load_shape(db, intent_ir.table) or {}
    try:
        counts = [[bool(d.automatic_key_columns(shape, row)) for row in ir.rows] for ir in (intent_ir, impl)]
    except (TypeError, AttributeError):
        return True
    return counts[0] != counts[1]


def insert_witness(db, intent_ir, cand_sql: str, dialect=None, fk: bool = True):
    """One statement against one candidate, at least one of them an INSERT, as two
    one-step programs through `program_witness`. A `SymVerdict` (unfaithful, with the confirmed
    witness instance), or None: this never approves. It decides the pairs the exact INSERT
    comparison leaves open -- a target table with its own foreign key or AUTOINCREMENT, an INSERT
    against an UPDATE or DELETE -- except a key stated on one side only (`_key_on_one_side`). The reference executed for
    the confirmation is the contract's rendering; the candidate is its own SQL text."""
    from specdb.contracts import lifter as X
    from specdb.contracts.canonical import canonical
    from specdb.symbolic.solver import SymVerdict
    d = resolve(dialect, db)
    if not isinstance(intent_ir, (IR.UpdateIR, IR.DeleteIR, IR.InsertIR)):
        return None
    try:
        impl = X.extract_ir(cand_sql, dialect=d, shape_for=lambda t: d.load_shape(db, t))
        if impl is None:
            return None
        impl = canonical(impl, db, d)
        if not isinstance(intent_ir, IR.InsertIR) and not isinstance(impl, IR.InsertIR):
            return None
        if _key_on_one_side(d, db, intent_ir, impl):
            return None
        w = program_witness(db, [intent_ir], [impl], [IR.render_sql(intent_ir)], [cand_sql], dialect=d, fk=fk)
    except (Abstain, ValueError, KeyError, z3.Z3Exception):
        return None
    return None if w is None else SymVerdict(False, "insert_witness", w["witness"])
