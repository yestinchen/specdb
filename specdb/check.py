"""SpecDB: check a candidate write against the request contract.

`check_statement` runs the checks in order; the first one that decides gives the verdict:

    no usable contract   it doesn't render or doesn't run on the database                     -> unfaithful
    modeled checks       compile, structural identity, row-local symbolic (`ir_verdict`), then the INSERT
                         check or the limited-row check (`modeled_checks`): a witness blocks; an approval by
                         the limited-row check, an incomplete bound and a nondeterministic candidate fall
                         through; a pair with an INSERT the exact comparison leaves open goes to the INSERT
                         witness search, which blocks on a confirmed witness and never approves
    execution check      contract vs candidate on a sampled copy + constructed instances; faithful only
                         if every instance agrees

A write on a table with a CHECK constraint goes straight to the execution check (the modeled checks do not
model CHECK). A block on a witness executes the witness rows as a database with foreign keys on and records
the evidence class: "executed witness" when execution separates the two statements, else "symbolic witness"
with the execution outcome (the block stands on the modeled semantics either way).

`check_program`: no usable contract (a step doesn't render, or the program fails on the database), compile
check, program symbolic check (per-table composition of the steps, with the failure condition), bounded
program search (a witness confirmed by execution blocks), then execution. Everything runs on the frozen clock;
program execution enforces FKs (statement execution doesn't, but drops instances with new FK violations).

    from specdb.check import check_statement
    from specdb.contracts.lifter import extract_ir
    contract = extract_ir("UPDATE t SET age = 31 WHERE name = 'Alex'")
    check_statement("shop.sqlite", contract, "UPDATE t SET age = 31 WHERE id = 1")
    # -> {"pred": "unfaithful", "check": "ir_symbolic", "status": "ok", "evidence": "executed witness"}
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path

import sqlglot
import z3

from specdb.contracts import ir as IR
from specdb.contracts.canonical import canonical
from specdb.contracts.lifter import extract_ir
from specdb.dialect.base import resolve as resolve_dialect
from specdb.execution import sampled
from specdb.execution.engine import judge, run_update
from specdb.execution.instances import FALLBACK_FAMILIES
from specdb.execution.program_oracle import judge_program, run_program
from specdb.symbolic import witness as W
from specdb.symbolic.bounded import _lookup_pair, bounded_faithful, insert_payload_faithful, op_mismatch_verdict
from specdb.symbolic.ir_method import ir_verdict
from specdb.symbolic.program import symbolic_faithful_program_ir
from specdb.symbolic.program_bounded import insert_witness, program_witness
from specdb.symbolic.solver import Abstain, StatementError, load_shape

# A check that cannot decide a pair (an unsupported contract shape, a statement error, a solver failure)
# abstains, and the next check decides. Anything else is a bug and raises.
ABSTAIN = (Abstain, StatementError, z3.Z3Exception, ValueError, KeyError)
EXEC_ROWS = 200        # rows per table of the sampled copy the execution check runs on
_SAMPLE_DIR = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
_REQUEST_CACHE: dict = {}      # per process: results that depend only on the contract


@contextmanager
def execution_seed(db: str, statements: list[str], rows: int = EXEC_ROWS):
    """DB the execution check runs on: a sampled copy built for these statements, or `db` itself if `rows`
    is 0."""
    if not rows:
        yield Path(db)
        return
    with tempfile.TemporaryDirectory(prefix="specdb_sample_", dir=_SAMPLE_DIR) as td:
        yield sampled.sampled_db(db, statements, Path(td) / "sample.sqlite", rows=rows)


def witness_evidence(outcome: str) -> dict:
    """The evidence class of a block on a witness, from the outcome of executing the witness rows: the block
    rests on the modeled semantics either way; the class says whether execution confirmed it."""
    if outcome == "separates":
        return {"evidence": "executed witness"}
    return {"evidence": "symbolic witness", "witness_execution": outcome}


# ------------------------------------------------------------------ statements

def _contract_runs(db: str, contract) -> tuple[str | None, str | None]:
    """(contract SQL, None) when the contract renders and runs on the database, else (None, why)."""
    try:
        sql = IR.render_sql(contract)
    except ValueError as e:
        return None, f"render_error:{type(e).__name__}"
    key = ("runs", db, sql)
    if key not in _REQUEST_CACHE:
        res = run_update(Path(db), sql)
        _REQUEST_CACHE[key] = (None, f"intent_exec_error:{res.error}") if res.error else (sql, None)
    return _REQUEST_CACHE[key]


def _insert_witness(db: str, contract, cand_sql: str) -> tuple[str, str, None] | None:
    """A pair with an INSERT on either side that the exact comparison and the limited-row check leave open:
    the witness search over the two one-step programs, confirmed by execution with foreign keys enforced."""
    v = insert_witness(db, contract, cand_sql, fk=True)
    return None if v is None else ("unfaithful", "insert_witness", None)


def modeled_checks(db: str, contract, cand_sql: str) -> tuple[str, str, dict | None] | None:
    """INSERT check or limited-row check -> (verdict, check, witness), or None to fall through to execution.
    Only a witness blocks; an approval by the limited-row check, an incomplete bound and a nondeterministic
    candidate fall through to the execution check."""
    if _lookup_pair(contract, cand_sql, allow_lookup=False):
        return None
    if op_mismatch_verdict(db, contract, cand_sql) is not None:       # INSERT against UPDATE / DELETE
        return "unfaithful", "op_mismatch", None
    if isinstance(contract, IR.InsertIR):
        v = insert_payload_faithful(db, contract, cand_sql)
        if v is None:
            return _insert_witness(db, contract, cand_sql)
        return ("faithful" if v.faithful else "unfaithful"), "insert_payload", None
    v = bounded_faithful(db, contract, cand_sql, k=3, fk=True, extended=True)
    if v is None:
        return _insert_witness(db, contract, cand_sql)
    if v.faithful or v.klass == "nondeterministic":
        return None
    return "unfaithful", ("bounded_sat_abstract" if v.klass.endswith("_abstract") else "bounded_sat"), v.witness


def _execution(db: str, contract_sql: str, cand_sql: str, exec_rows: int, status: str, **extra) -> dict:
    with execution_seed(db, [contract_sql, cand_sql], exec_rows) as seed:
        ex = judge(seed, contract_sql, cand_sql, FALLBACK_FAMILIES, coverage=True, admissible_only=True)
    return {"pred": "faithful" if ex.faithful else "unfaithful", "check": "execution", "status": status, **extra}


def check_statement(db: str, contract, cand_sql: str, shapes: dict | None = None, exec_rows: int = EXEC_ROWS) -> dict:
    """SpecDB on one statement -> {pred: faithful | unfaithful, check, status, evidence?}. `contract` is a
    contract IR (None -> blocked); `shapes` caches table shapes across calls."""
    shapes = {} if shapes is None else shapes
    if contract is None:
        return {"pred": "unfaithful", "check": "no_contract", "status": "no_contract"}
    contract_sql, err = _contract_runs(db, contract)
    if contract_sql is None:
        return {"pred": "unfaithful", "check": "contract_invalid", "status": err}
    target = getattr(contract, "table", None)
    if target is None:
        return {"pred": "unfaithful", "check": "contract_no_target", "status": "no_target"}
    if resolve_dialect(None, db).has_check(db, target):
        return _execution(db, contract_sql, cand_sql, exec_rows, "ok", routed="check_table")
    key = (db, target.lower())
    if key not in shapes:
        shapes[key] = load_shape(db, target)
    try:
        v = ir_verdict(contract, cand_sql, shapes[key], db=db)
        err = None
    except ABSTAIN as e:
        v, err = None, f"ir_error:{type(e).__name__}"
    if v is not None and v.decided:
        out = {"pred": "faithful" if v.faithful else "unfaithful", "check": v.decided_by, "status": "ok"}
        if v.faithful or not v.witness:          # a proof, or a block without a witness (structural / target)
            return out
        return {**out, **witness_evidence(W.confirm(db, W.rows_by_table(v.witness, target), contract_sql, cand_sql))}
    try:
        m = modeled_checks(db, contract, cand_sql)
    except ABSTAIN:
        m = None
    if m is not None:
        pred, check, witness = m
        out = {"pred": pred, "check": check, "status": err or "ok"}
        if pred == "faithful" or not check.startswith("bounded_sat") or not witness:
            return out
        return {**out, **witness_evidence(W.confirm(db, W.rows_by_table(witness, target), contract_sql, cand_sql))}
    return _execution(db, contract_sql, cand_sql, exec_rows, err or "ok")


# ------------------------------------------------------------------ programs

def lift_program(steps: list[str], db: str) -> list | None:
    """Candidate program steps as canonical statement contracts, or None if one doesn't lift."""
    irs = []
    for s in steps:
        ir = extract_ir(s)
        if ir is None:
            return None
        irs.append(canonical(ir, db))
    return irs


def contract_error(db: str, contract: list) -> str | None:
    """Why the program contract is no usable contract (None when it is): a step that doesn't render, or the
    error the program raises on the database with foreign keys enforced."""
    try:
        steps = [IR.render_sql(i) for i in contract]
    except ValueError as e:
        return f"render_error: {e}"
    return run_program(Path(db), steps, None, fk=True).error


def modeled_program_checks(contract: list, cand_irs: list | None, db: str, cand_steps: list[str]) -> tuple[str, str, dict]:
    """(verdict, check, evidence): faithful / unfaithful, or abstain -> execution check. A block carries the
    evidence class of its witness (`witness_evidence`)."""
    if any(resolve_dialect(None, db).statement_compiles(db, s) is False for s in cand_steps):
        return "unfaithful", "candidate_invalid", {}
    if cand_irs is None:
        return "abstain", "candidate_not_lifted", {}
    shapes: dict = {}

    def shape_for(t: str):
        if t not in shapes:
            shapes[t] = load_shape(db, t)
        return shapes[t]

    ref_steps = [IR.render_sql(i) for i in contract]
    try:
        v = symbolic_faithful_program_ir(contract, cand_irs, shape_for, db=db)
    except (Abstain, ValueError, KeyError, z3.Z3Exception):        # outside the modeled fragment
        v = None
    if v is not None:
        evidence = {}
        if not v.faithful and v.witness is not None:
            rows = W.rows_by_table(v.witness, v.klass.removeprefix("table:"))
            evidence = witness_evidence(W.confirm_program(db, rows, ref_steps, list(cand_steps), True))
        return ("faithful" if v.faithful else "unfaithful"), "program_symbolic", evidence
    try:
        w = program_witness(db, contract, cand_irs, ref_steps, list(cand_steps), fk=True)
    except (Abstain, ValueError, KeyError, z3.Z3Exception):
        w = None
    if w is not None:
        return "unfaithful", "program_bounded_witness", witness_evidence("separates")
    return "abstain", "abstain", {}


def check_program(db: str, contract: list, cand_steps: list[str], exec_rows: int = EXEC_ROWS) -> dict:
    """SpecDB on one program -> {pred, check, evidence?, error?}. `contract` is the list of statement
    contracts."""
    err = contract_error(db, contract)
    if err:
        return {"pred": "unfaithful", "check": "contract_invalid", "error": err[:200]}
    verdict, check, evidence = modeled_program_checks(contract, lift_program(cand_steps, db), db, cand_steps)
    if verdict != "abstain":
        return {"pred": verdict, "check": check, **evidence}
    ref_steps = [IR.render_sql(i) for i in contract]
    try:
        with execution_seed(db, ref_steps + list(cand_steps), exec_rows) as seed:
            v = judge_program(seed, ref_steps, cand_steps, FALLBACK_FAMILIES, fk=True, coverage=True,
                              admissible_only=True)
        return {"pred": "faithful" if v.faithful and v.n_informative else "unfaithful", "check": "execution"}
    except (ValueError, sqlite3.Error, sqlglot.errors.ParseError, sqlglot.errors.TokenError) as e:
        return {"pred": "unfaithful", "check": "checker_error", "error": f"{type(e).__name__}: {e}"[:200]}
