"""Contract vs candidate: the structural and row-local checks.

`ir_verdict(contract, candidate_sql, shape)`:
- lift the candidate into the contract IR; outside the fragment -> abstain
- structural diff (operation, target, effect, selector) is only an explanation, not the verdict: a faithful
  rewrite (De Morgan, IN vs OR, > k vs >= k+1) differs structurally but is fine
- verdict: identical contracts are faithful; then the INSERT / target / affinity tiers; else both contracts
  go to the row-local symbolic encoding (`symbolic_faithful_ir`). If that can't decide we abstain and later
  checks decide.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from specdb.dialect.base import identifier_key

from specdb.contracts import ir as IR  # noqa: E402
from specdb.contracts import lifter as X  # noqa: E402
from specdb.symbolic.solver import Abstain, symbolic_faithful_ir, lookup_values, insert_lookup_faithful_ir
from specdb.dialect.base import NO_WRITE, resolve  # noqa: E402


@dataclass
class IRVerdict:
    decided: bool                       # False -> caller falls back
    faithful: bool | None               # None when not decided
    decided_by: str                     # which tier: ir_*, abstain_*, candidate_invalid
    diff: list[dict[str, str]] = field(default_factory=list)  # intent-level departures
    witness: dict | None = None         # symbolic pre-state, if any


def _op_of(ir) -> str:
    if isinstance(ir, IR.UpdateIR):
        return "update"
    if isinstance(ir, IR.DeleteIR):
        return "delete"
    if isinstance(ir, IR.InsertIR):
        return "insert"
    return "?"


def _effect_map(ir) -> dict[str, str]:
    """Column -> rendered value expr, lowercased keys."""
    if isinstance(ir, IR.UpdateIR):
        return {identifier_key(a.column): IR._render_value_expr(a.expr, ir.table) for a in ir.assignments}
    if isinstance(ir, IR.InsertIR):
        out: dict[str, str] = {}
        for i, row in enumerate(ir.rows):
            for c, v in row.items():
                out[f"{i}.{identifier_key(c)}"] = IR._render_literal(v)
        return out
    return {}


def _selector_render(ir) -> str:
    if isinstance(ir, IR.InsertIR):
        return ""
    return IR._render_selector(ir.where_dnf, ir.subquery, ir.table)


def structural_diff(a, b) -> list[dict[str, str]]:
    """Intent-level departures of impl IR `b` from intent IR `a`. Diagnostic."""
    diff: list[dict[str, str]] = []
    if _op_of(a) != _op_of(b):
        diff.append({"component": "operation",
                     "detail": f"request implies {_op_of(a).upper()}, SQL is {_op_of(b).upper()}"})
    if identifier_key((getattr(a, "table", "") or "")) != identifier_key((getattr(b, "table", "") or "")):
        diff.append({"component": "target",
                     "detail": f"request targets {getattr(a,'table','?')}, SQL targets {getattr(b,'table','?')}"})
    ea, eb = _effect_map(a), _effect_map(b)
    for col in sorted(set(ea) | set(eb)):
        if ea.get(col) != eb.get(col):
            if col not in ea:
                diff.append({"component": "effect", "detail": f"SQL also writes {col} = {eb[col]} (not in request)"})
            elif col not in eb:
                diff.append({"component": "effect", "detail": f"SQL omits the write to {col} = {ea[col]}"})
            else:
                diff.append({"component": "effect", "detail": f"{col}: request {ea[col]} vs SQL {eb[col]}"})
    sa, sb = _selector_render(a), _selector_render(b)
    if sa != sb:
        diff.append({"component": "selector", "detail": f"request scope [{sa}] vs SQL scope [{sb}]"})
    return diff


# ----------------------------------------------------------- INSERT tier
# how a VALUES literal is stored and a DEFAULT reads is up to the dialect


def insert_verdict(intent, impl, shape, dialect=None, lookups=None,
                   unspecified: frozenset[str] = frozenset()) -> IRVerdict | None:
    """Exact compare of two INSERTs on one table: inserted rows after store conversion and defaults.

    None = abstain (expression, instance-dependent key, unknown default, unmodeled value). `unspecified`:
    columns the request leaves open; only affects these new rows. Auto keys compare in insertion order;
    mixed auto/explicit allocation abstains unless the inputs are identical in order."""
    d = resolve(dialect)
    if not unspecified and d.insert_pair_identity(intent, impl, shape):
        return IRVerdict(True, True, "ir_insert")
    if all(d.statement_schema_safe(ir, shape) for ir in (intent, impl)):
        return _insert_rows_verdict(intent, impl, shape, d, lookups, unspecified)
    # A table with its own foreign key or AUTOINCREMENT. Two INSERTs that store the
    # same rows run the same uniqueness and foreign-key checks and the statement is atomic, so
    # equal rows are faithful there too. Different rows are not decided here: whether an
    # instance exists on which the request's INSERT completes depends on the parent tables
    # (the witness search, `program_bounded.insert_witness`, decides those).
    if unspecified or IR.lookups(intent) or IR.lookups(impl):
        return None
    if not all(d.statement_schema_safe(ir, shape, equal_rows=True) for ir in (intent, impl)):
        return None
    v = _insert_rows_verdict(intent, impl, shape, d, lookups, unspecified)
    return v if v is not None and v.faithful else None


def _insert_rows_verdict(intent, impl, shape, d, lookups, unspecified) -> IRVerdict | None:
    """The comparison of `insert_verdict` once the schema guard has passed."""
    if unspecified and (IR.lookups(intent) or IR.lookups(impl)):
        return None  # partial payload mustn't weaken keyed-read validation
    if IR.lookups(intent) or IR.lookups(impl):
        sv = insert_lookup_faithful_ir(intent, impl, shape, lookups or {}, d)
        return (IRVerdict(True, sv.faithful, "ir_insert", [] if sv.faithful else
                          [{"component": sv.klass, "detail": "lookup INSERT rows differ"}], witness=sv.witness)
                if sv is not None else None)
    if not (isinstance(intent, IR.InsertIR) and isinstance(impl, IR.InsertIR)) or not shape:
        return None
    if identifier_key((intent.table or "")) != identifier_key((impl.table or "")):
        return IRVerdict(decided=True, faithful=False, decided_by="ir_insert",
                         diff=[{"component": "target", "detail": f"request targets {intent.table}, SQL targets {impl.table}"}])
    if len(intent.rows) != len(impl.rows):
        return IRVerdict(decided=True, faithful=False, decided_by="ir_insert",
                         diff=[{"component": "existence", "detail": f"request inserts {len(intent.rows)} row(s), SQL inserts {len(impl.rows)}"}])
    allocation = [d.automatic_key_count(shape, ir.rows) for ir in (intent, impl)]
    if any(n is None for n in allocation):
        return None
    ordered = any(allocation)
    if ordered and len(intent.rows) > 1 and (
            allocation != [len(intent.rows), len(impl.rows)] or unspecified):
        return None
    cols = [c for c in shape if c not in unspecified]

    unknown = [k for r in impl.rows for k in r if identifier_key(k) not in shape]
    if unknown:
        # column the table lacks: this INSERT aborts, the request's doesn't
        return IRVerdict(decided=True, faithful=False, decided_by="ir_insert",
                         diff=[{"component": "effect", "detail": f"SQL names a column the table lacks: {unknown[0]}"}])
    if any(identifier_key(k) not in shape for r in intent.rows for k in r):
        return None

    def full_row(row: dict, position: int) -> tuple | None:
        """Stored row over every column, or None if some value isn't decidable."""
        lc = {identifier_key(k): v for k, v in row.items()}
        allocated = d.automatic_key_columns(shape, row)
        if allocated is None:
            return None
        out = []
        for c in cols:
            col = shape[c]
            if c in allocated:
                out.append(("<auto>", position))  # allocated key by position (explicit NULL too)
                continue
            if c in lc:
                v = lc[c]
                if not isinstance(v, (int, float, str, type(None), bool)):
                    return None                      # expression / subquery
                out.append(d.store_norm(col, v))
            else:
                known, dv = d.default_value(col.dflt) if col.has_default else (True, None)
                if not known:
                    return None
                if dv is None and col.notnull and not col.pk:
                    out.append(("<abort>",))         # statement aborts: a different outcome
                else:
                    out.append(d.store_norm(col, dv))
        return tuple(out)

    try:
        ra = [full_row(r, i) for i, r in enumerate(intent.rows)]
        rb = [full_row(r, i) for i, r in enumerate(impl.rows)]
    except (Abstain, ValueError, OverflowError):
        # unmodeled value, or a number too big for the store conversion
        return None
    if any(r is None for r in ra + rb):
        return None
    # rowid alias written explicitly on one side only -> instance-dependent
    auto_i = {i for i, c in enumerate(cols) if shape[c].rowid_alias}
    for rows in (ra, rb):
        for r in rows:
            for i in auto_i:
                if not (isinstance(r[i], tuple) and r[i][0] == "<auto>"):
                    # explicit here: decidable only if the other side states it too
                    other = rb if rows is ra else ra
                    if any(isinstance(o[i], tuple) and o[i][0] == "<auto>" for o in other):
                        return None
    from collections import Counter
    ca, cb = Counter(map(str, ra)), Counter(map(str, rb))
    same = list(map(str, ra)) == list(map(str, rb)) if ordered else ca == cb
    if same:
        return IRVerdict(decided=True, faithful=True, decided_by="ir_insert", diff=[])
    return IRVerdict(decided=True, faithful=False, decided_by="ir_insert",
                     diff=[{"component": "effect", "detail": "inserted rows differ after affinity conversion and default filling"}])


def _affinity_verdict(intent, impl, shape, dialect=None) -> IRVerdict | None:
    """Same selectors, but the candidate writes a literal stored in a class no request value can equal
    (SQLite: non-numeric text into a numeric-affinity column) -> unfaithful."""
    if not (isinstance(intent, IR.UpdateIR) and isinstance(impl, IR.UpdateIR)) or not shape:
        return None
    if _selector_render(intent) != _selector_render(impl):
        return None
    d = resolve(dialect)
    ia = {identifier_key(a.column): a for a in intent.assignments}
    for a in impl.assignments:
        col = shape.get(identifier_key(a.column))
        if col is None or a.expr.kind != "literal":
            continue
        ref = ia.get(identifier_key(a.column))
        if ref is not None and ref.expr.kind != "literal":
            continue
        if d.class_mismatch_write(col, a.expr.value, NO_WRITE if ref is None else ref.expr.value):
            return IRVerdict(decided=True, faithful=False, decided_by="ir_affinity",
                             diff=[{"component": "effect", "detail": f"SQL writes text {a.expr.value!r} into numeric column {a.column}"}])
    return None


def _literal_update_identity(intent, impl, shape, dialect):
    """Same selector, same stored constants -> faithful; no need to model old values."""
    if not isinstance(intent, IR.UpdateIR) or not isinstance(impl, IR.UpdateIR):
        return None
    if _selector_render(intent) != _selector_render(impl):
        return None
    values = []
    for ir in (intent, impl):
        payload = {}
        for a in ir.assignments:
            key = dialect.identifier_key(a.column)
            if key not in shape or not isinstance(a.expr, IR.ValueExpr) or a.expr.kind != "literal":
                return None
            try:
                payload[key] = dialect.stored_pair(shape[key], a.expr.value)
            except Abstain:
                return None
        values.append(payload)
    if values[0] == values[1]:
        return IRVerdict(True, True, "ir_structural")
    return None


def contract_identity(intent, candidate_sql: str, shape_for, dialect, db=None) -> bool:
    """Candidate is the contract's own statement: same SQL, or same in canonical form.

    Canonical rewrites keep rows, named columns and values, so side effects too (triggers, FK checks):
    canonical identity is identity of effect."""
    from specdb.contracts.canonical import canonical
    from specdb.contracts.surface import canonical_sql
    if dialect.sql_identity(IR.render_sql(intent), candidate_sql, shape_for):
        return True
    cand = canonical_sql(candidate_sql, db)
    return cand is not None and dialect.sql_identity(IR.render_sql(canonical(intent, db, dialect)), cand, shape_for)


def ir_verdict(intent_ir_or_dict, candidate_sql: str, shape, dialect=None,
               allow_lookup: bool = False, shape_for=None, db=None) -> IRVerdict:
    """Intent IR vs the IR lifted from candidate_sql.

    `dialect` defaults to SQLite. `allow_lookup` lets the lift use keyed reads; `shape_for(table)` gives a
    looked-up table's shape. The lifted candidate is canonicalized like every contract."""
    d = resolve(dialect)
    intent = (IR.from_dict(intent_ir_or_dict)
              if isinstance(intent_ir_or_dict, dict) else intent_ir_or_dict)
    # doesn't compile -> fails on every instance (lifter's parser is laxer than the DBMS, e.g. bare `order`)
    if db is not None and d.statement_compiles(db, candidate_sql) is False:
        return IRVerdict(True, False, "candidate_invalid")
    impl = X.extract_ir(candidate_sql, dialect=d, allow_lookup=allow_lookup,
                        shape_for=shape_for or (lambda t: shape if identifier_key(t) == identifier_key(intent.table) else None))
    if impl is None:
        return IRVerdict(decided=False, faithful=None, decided_by="abstain_extract")
    from specdb.contracts.canonical import canonical
    impl = canonical(impl, db, d)
    safe_shape_for = shape_for or (lambda t: shape if identifier_key(t) == identifier_key(intent.table) else None)
    if not (IR.lookups(intent) or IR.lookups(impl)) and contract_identity(
            intent, candidate_sql, safe_shape_for, d, db):
        return IRVerdict(True, True, "ir_structural")
    if d.insert_pair_identity(intent, impl, shape):
        return IRVerdict(True, True, "ir_insert")
    # schema effects break structural equality too (a trigger can see which UPDATE columns were named)
    from specdb.symbolic.solver import fk_neutral_shapes, program_schema_safe
    # no FK fires -> skip the table-level guard
    safe_shape_for = fk_neutral_shapes(([intent], [impl]), safe_shape_for, d)
    shape = safe_shape_for(intent.table) or shape
    if shape_for is not None:
        shape_for = safe_shape_for
    if not program_schema_safe(([intent], [impl]), safe_shape_for, d):
        return IRVerdict(False, None, "abstain_schema")
    try:
        lookups = lookup_values([intent], [impl], shape_for, d)
    except Abstain as e:
        return IRVerdict(False, None, str(e))
    # copies need both tables' shapes (copy_faithful_ir); we only have the target's, so decide identical
    # copies and abstain otherwise
    if isinstance(intent, IR.CopyIR) or isinstance(impl, IR.CopyIR):
        if type(intent) is type(impl) and IR.render_sql(intent) == IR.render_sql(impl):
            return IRVerdict(decided=True, faithful=True, decided_by="ir_structural", diff=[])
        return IRVerdict(decided=False, faithful=None, decided_by="abstain_copy")

    diff = structural_diff(intent, impl)

    # identical structure after canonical rendering -> faithful, no solver
    if _op_of(intent) == _op_of(impl) and not diff:
        return IRVerdict(decided=True, faithful=True, decided_by="ir_structural", diff=[])

    constants = _literal_update_identity(intent, impl, shape, d)
    if constants is not None:
        return constants

    # exact INSERT tier first; the row-local encoder doesn't do INSERT
    iv = insert_verdict(intent, impl, shape, d, lookups)
    if iv is not None:
        return iv
    # same op on another table: the request changes a row of its table on some instance, which a
    # statement on another table can't reproduce -> unfaithful
    if _op_of(intent) == _op_of(impl) and identifier_key((getattr(intent, "table", "") or "")) != identifier_key((getattr(impl, "table", "") or "")):
        return IRVerdict(decided=True, faithful=False, decided_by="ir_target",
                         diff=[d for d in diff if d["component"] == "target"] or diff)
    # text into a numeric-affinity column stays TEXT, which no request value equals (same selectors only)
    av = _affinity_verdict(intent, impl, shape, d)
    if av is not None:
        return av

    # post-state equivalence over one symbolic row, lowered straight from the IR (no SQL round-trip)
    sv = symbolic_faithful_ir(intent, impl, shape, dialect=d, shape_for=shape_for)
    # An approval over unbounded integers stands only where the dialect's bounded integers cannot
    # overflow differently on the two sides
    if sv is None or (sv.faithful and not d.exact_arithmetic_comparable([intent], [impl], safe_shape_for)):
        return IRVerdict(decided=False, faithful=None, decided_by="abstain_symbolic", diff=diff)
    return IRVerdict(decided=True, faithful=sv.faithful,
                     decided_by="ir_symbolic", diff=([] if sv.faithful else diff), witness=sv.witness)


