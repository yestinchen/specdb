"""Execution check of a program against another.

Faithful iff, run step by step on one connection, it ends in the same post-state as the reference on every
instance where the reference runs cleanly (a statement is the one-step case). Instances are synthesized per
step and merged, so mis-scoping any one step shows up.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
import tempfile

from specdb.core.sqlrun import scratch_dir   # RAM scratch, no disk syncs
from pathlib import Path

import sqlglot

from specdb.execution.instances import Instance, synthesize_instances, range_instances, DEFAULT_FAMILIES, RANGE_FAMILY
from specdb.execution.engine import (
    RunResult, Verdict, InstanceVerdict,
    statement_tables, snapshot_state, _state_equal,
)


# ------------------------------------------------------------- execution


def run_program(db_path: Path, steps: list[str],
                tables: set[str] | None = None, fk: bool = False) -> RunResult:
    """Run the steps in order on one connection over a throwaway copy of `db_path`; snapshot `tables` at the
    end. rows_affected is the last step's (advisory). `fk` (for full databases): the dialect's execution setup
    (FKs on) and the frozen clock; without it FKs stay off (reduced seeds) and the clock isn't frozen."""
    with tempfile.TemporaryDirectory(dir=scratch_dir()) as td:
        work = Path(td) / "run.sqlite"
        shutil.copy(db_path, work)
        try:
            with closing(sqlite3.connect(work)) as conn, conn:      # closed before the directory goes
                if fk:
                    from specdb.core.frozen_clock import freeze_clock
                    from specdb.dialect.base import resolve
                    resolve(None, db_path).configure_execution(conn)
                    freeze_clock(conn)
                affected: int | None = None
                for stmt in steps:
                    cur = conn.execute(stmt)
                    affected = cur.rowcount
                conn.commit()
                state = snapshot_state(conn, tables)
            return RunResult(state=state, rows_affected=affected, error=None)
        except sqlite3.Error as e:
            return RunResult(state=None, rows_affected=None, error=str(e))


# ------------------------------------------------------------- instances


def _program_text(steps: list[str]) -> str:
    return "\n".join(s if s.rstrip().endswith(";") else s + ";" for s in steps)


def synthesize_program_instances(
    seed: Path,
    gold_steps: list[str],
    cand_steps: list[str],
    workdir: Path,
    families: tuple[str, ...] = DEFAULT_FAMILIES,
    *, coverage: bool = False, coverage_stats: dict | None = None,
) -> list[Instance]:
    """Per-step instances (boundary/null/dup for each gold step, candidate-aware via the whole candidate
    program), merged: one shared pristine copy, the rest named `s{i}_{fam}`. `coverage` adds the SQL-derived
    instances (stats into `coverage_stats`). All built before either program runs, so equivalent programs
    still agree on them."""
    workdir.mkdir(parents=True, exist_ok=True)
    cand_text = _program_text(cand_steps)
    instances: list[Instance] = []

    pristine = workdir / "inst_pristine.sqlite"
    shutil.copy(seed, pristine)
    instances.append(Instance(name="pristine", path=pristine))

    non_pristine = tuple(f for f in families if f not in ("pristine", RANGE_FAMILY))
    for i, step in enumerate(gold_steps):
        sub = workdir / f"step{i}"
        try:
            per = synthesize_instances(seed, step, sub, non_pristine,
                                       extra_sql=cand_text)
        except (sqlite3.Error, sqlglot.errors.SqlglotError):
            # a step that doesn't parse, or whose build hits a SQL error, just adds no instances
            continue
        for inst in per:
            instances.append(Instance(name=f"s{i}_{inst.name}", path=inst.path))
    if RANGE_FAMILY in families:       # once per program (the whole gold program reaches the boundary), not per step
        instances.extend(range_instances(seed, _program_text(gold_steps), cand_text, workdir / "range"))
    if coverage:
        from specdb.execution.coverage_instances import synthesize_coverage
        instances.extend(synthesize_coverage(seed, gold_steps + cand_steps,
                                              workdir / "coverage", stats=coverage_stats))
    return instances


# ------------------------------------------------------------- verdict


def _all_tables(gold_steps: list[str], cand_steps: list[str]) -> set[str] | None:
    tables: set[str] = set()
    for stmt in list(gold_steps) + list(cand_steps):
        tables |= statement_tables(stmt)
    return tables or None


def judge_program(
    seed: Path,
    gold_steps: list[str],
    cand_steps: list[str],
    families: tuple[str, ...] = DEFAULT_FAMILIES,
    instances: list[Instance] | None = None,
    fk: bool = False,
    *, coverage: bool = False, admissible_only: bool = False,
) -> Verdict:
    """Program version of `engine.judge`: informative iff the gold program runs cleanly; any final post-state
    difference there -> unfaithful. `fk`: dialect execution setup (FKs on) and compare every table, since FK
    actions can change tables neither program names. `coverage` / `admissible_only` as in `engine.judge`."""
    own_tmp = None
    if instances is None:
        own_tmp = tempfile.TemporaryDirectory(dir=scratch_dir())
        instances = synthesize_program_instances(
            seed, gold_steps, cand_steps, Path(own_tmp.name), families, coverage=coverage)
    baseline_fk = None
    if admissible_only:
        import sqlite3
        from contextlib import closing
        from specdb.execution.coverage_instances import admissible, fk_violations
        with closing(sqlite3.connect(f"file:{seed}?mode=ro", uri=True)) as conn:
            baseline_fk, _ = fk_violations(conn)

    tables = None if fk else _all_tables(gold_steps, cand_steps)

    per: list[InstanceVerdict] = []
    agree_count = 0
    informative = 0
    gold_err_global = None
    try:
        for inst in instances:
            if admissible_only:
                with closing(sqlite3.connect(f"file:{inst.path}?mode=ro", uri=True)) as conn:
                    valid, reason = admissible(conn, baseline_fk)
                if not valid:
                    per.append(InstanceVerdict(inst.name, agree=True, reason=f"non-informative ({reason})"))
                    continue
            g = run_program(inst.path, gold_steps, tables, fk=fk)
            if g.error or g.state is None:
                gold_err_global = gold_err_global or g.error
                per.append(InstanceVerdict(inst.name, agree=True,
                                           reason=f"non-informative (gold error: {g.error})"))
                continue
            informative += 1
            c = run_program(inst.path, cand_steps, tables, fk=fk)
            if c.error or c.state is None:
                per.append(InstanceVerdict(inst.name, agree=False,
                                           reason=f"candidate error: {c.error}"))
                continue
            eq, changed = _state_equal(g.state, c.state)
            rc_match = (g.rows_affected == c.rows_affected)
            if eq:
                agree_count += 1
                per.append(InstanceVerdict(inst.name, agree=True,
                                           reason="final post-states equal",
                                           rowcount_match=rc_match))
            else:
                per.append(InstanceVerdict(inst.name, agree=False,
                                           reason=f"final post-state diverges on {changed}",
                                           rowcount_match=rc_match,
                                           changed_tables=changed))
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()

    faithful = informative > 0 and all(iv.agree for iv in per)
    return Verdict(
        faithful=faithful,
        thoroughness=agree_count,
        n_informative=informative,
        per_instance=per,
        gold_error=gold_err_global if informative == 0 else None,
    )
