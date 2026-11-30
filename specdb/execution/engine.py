"""Execution check of one statement against another over database instances.

Faithful iff the post-states (order-insensitive row multiset per table) match on every informative instance
(one where the reference runs cleanly), and there's at least one. Rows affected is recorded but only advisory.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
import tempfile

from specdb.core.sqlrun import scratch_dir   # RAM scratch, no disk syncs
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
import sqlglot.expressions as exp

from specdb.execution.instances import Instance, synthesize_instances, DEFAULT_FAMILIES
from specdb.core.frozen_clock import freeze_clock


# ----------------------------------------------------------------- state


def _user_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def statement_tables(sql: str) -> set[str]:
    """Every table a statement references: the target plus anything named in a subquery or join.

    The target alone bounds the side effect, but a reduced seed also needs the tables a WHERE subquery reads,
    or the gold fails with `no such table`. Snapshotting the extra read-only tables is harmless: they're the
    same on both sides."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.ParseError:
        return set()
    return {tbl.name for tbl in tree.find_all(exp.Table) if tbl.name}


def snapshot_state(conn: sqlite3.Connection,
                   tables: set[str] | None = None,
                   col_proj: dict[str, set[str]] | None = None) -> dict[str, Counter]:
    """Order-insensitive row multiset per table, for `tables` or else all user tables.

    `col_proj`: lowercased table -> the columns the contract states. Only those get captured for that table
    (like a labeler ignores unstated columns); a missing/extra row still shows. If none of them exist, the
    full row is compared (fail strict). Both sides of a judge() get the same projection. Cells are compared
    as the dialect canonicalizes them (SQLite: REAL at 12 significant digits), the equality the labels use."""
    from specdb.dialect.base import resolve
    canonical = resolve(None).canonical_cell
    names = sorted(tables) if tables else _user_tables(conn)
    state: dict[str, Counter] = {}
    for table in names:
        sel = "*"
        stated = (col_proj or {}).get(table.lower())
        if stated is not None:
            try:
                info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            except sqlite3.Error:   # the name comes from candidate SQL (statement_tables)
                info = []
            stated_l = {c.lower() for c in stated}
            parts = [f'"{r[1]}"' for r in info if r[1].lower() in stated_l]
            if parts:
                sel = ", ".join(parts)
        try:
            cur = conn.execute(f'SELECT {sel} FROM "{table}"')
        except sqlite3.Error:
            continue
        state[table] = Counter(repr(tuple(canonical(v) for v in r)) for r in cur.fetchall())
    return state


# ------------------------------------------------------------- execution


@dataclass
class RunResult:
    state: dict[str, Counter] | None
    rows_affected: int | None
    error: str | None


def run_update(db_path: Path, sql: str,
               tables: set[str] | None = None) -> RunResult:
    """Run one statement on a throwaway copy of `db_path`; snapshot only `tables` if given."""
    with tempfile.TemporaryDirectory(dir=scratch_dir()) as td:
        work = Path(td) / "run.sqlite"
        shutil.copy(db_path, work)
        try:
            # `closing` -- `with sqlite3.connect(...)` only commits; an open connection to the
            # file the temporary directory then deletes keeps its space on tmpfs until the process exits
            with closing(sqlite3.connect(work)) as conn, conn:
                freeze_clock(conn)
                # decode non-UTF-8 text lossily (real dumps have Latin-1 bytes): a decode crash would fail
                # the whole verdict on data that has nothing to do with the write
                conn.text_factory = lambda b: b.decode("utf-8", "replace")
                # FKs off (default) so reduced single-table seeds work; a non-key UPDATE never trips one
                cur = conn.execute(sql)
                affected = cur.rowcount
                conn.commit()
                state = snapshot_state(conn, tables)
            return RunResult(state=state, rows_affected=affected, error=None)
        except sqlite3.Error as e:
            return RunResult(state=None, rows_affected=None, error=str(e))


def _snapshot_run(conn: sqlite3.Connection, sql: str,
                  tables: set[str] | None,
                  col_proj: dict[str, set[str]] | None = None) -> RunResult:
    """Run one statement in a SAVEPOINT, snapshot, roll back. Same result as `run_update`.

    The savepoint is the throwaway copy: ROLLBACK TO restores rows, rowid counters and sqlite_sequence, so
    judging N statements on an instance costs one connection, not N file copies (the judge hot path)."""
    try:
        conn.execute("SAVEPOINT j")
        cur = conn.execute(sql)
        affected = cur.rowcount
        state = snapshot_state(conn, tables, col_proj)
        conn.execute("ROLLBACK TO j")
        conn.execute("RELEASE j")
        return RunResult(state=state, rows_affected=affected, error=None)
    except sqlite3.Error as e:
        try:
            conn.execute("ROLLBACK TO j")
            conn.execute("RELEASE j")
        except sqlite3.Error:
            pass
        return RunResult(state=None, rows_affected=None, error=str(e))


# --------------------------------------------------------------- verdict


@dataclass
class InstanceVerdict:
    instance: str
    agree: bool
    reason: str
    rowcount_match: bool | None = None
    changed_tables: list[str] = field(default_factory=list)


@dataclass
class Verdict:
    faithful: bool
    thoroughness: int  # informative instances they agreed on
    n_informative: int
    n_written: int = 0  # informative instances on which the gold wrote >=1 row
    per_instance: list[InstanceVerdict] = field(default_factory=list)
    gold_error: str | None = None


def _state_equal(a: dict[str, Counter], b: dict[str, Counter]) -> tuple[bool, list[str]]:
    tables = set(a) | set(b)
    changed = sorted(t for t in tables if a.get(t) != b.get(t))
    return (not changed), changed


def judge(
    seed: Path,
    gold_sql: str,
    cand_sql: str,
    families: tuple[str, ...] = DEFAULT_FAMILIES,
    instances: list[Instance] | None = None,
    col_proj: dict[str, set[str]] | None = None,
    *, coverage: bool = False, admissible_only: bool = False,
) -> Verdict:
    """Side-effect equivalence of `cand_sql` vs `gold_sql` over instances.

    Informative instance = the gold runs cleanly on it; any post-state difference there -> unfaithful.
    Synthesis also targets atoms/SET columns only the candidate mentions (still label-blind, see
    instances.py); pass `instances` to skip synthesis. `coverage` adds the constraint-checked SQL-derived
    instances; `admissible_only` drops instances with an FK violation the seed doesn't have. Both off by
    default.
    """
    own_tmp = None
    if instances is None:
        own_tmp = tempfile.TemporaryDirectory(dir=scratch_dir())
        instances = synthesize_instances(seed, gold_sql, Path(own_tmp.name), families,
                                         extra_sql=cand_sql)
        if coverage:
            from specdb.execution.coverage_instances import synthesize_coverage
            instances.extend(synthesize_coverage(seed, [gold_sql, cand_sql],
                                                  Path(own_tmp.name) / 'coverage'))

    # FK violations the seed already has don't count against an instance
    baseline_fk = None
    if admissible_only:
        from contextlib import closing
        from specdb.execution.coverage_instances import admissible, fk_violations
        with closing(sqlite3.connect(f'file:{seed}?mode=ro', uri=True)) as conn:
            baseline_fk, _ = fk_violations(conn)

    # snapshot only the tables the two statements name: keeps it tractable on BIRD
    tables = statement_tables(gold_sql) | statement_tables(cand_sql)
    tables = tables or None

    per: list[InstanceVerdict] = []
    agree_count = 0
    informative = 0
    n_written = 0
    gold_err_global = None
    try:
        for inst in instances:
            if admissible_only:
                with closing(sqlite3.connect(f'file:{inst.path}?mode=ro', uri=True)) as conn:
                    valid, reason = admissible(conn, baseline_fk)
                if not valid:
                    per.append(InstanceVerdict(inst.name, True, f'non-informative ({reason})'))
                    continue
            # one connection per instance for both statements (savepoints, see _snapshot_run)
            try:
                conn = sqlite3.connect(inst.path, isolation_level=None)
                conn.text_factory = lambda b: b.decode("utf-8", "replace")
                # both run on this connection one after the other; a clock tick in between would show
                # up in trigger-written timestamps, so stop the clock
                freeze_clock(conn)
            except sqlite3.Error as e:
                gold_err_global = gold_err_global or str(e)
                per.append(InstanceVerdict(inst.name, agree=True,
                                           reason=f"non-informative (open error: {e})"))
                continue
            try:
                g = _snapshot_run(conn, gold_sql, tables, col_proj)
                if g.error or g.state is None:
                    gold_err_global = gold_err_global or g.error
                    per.append(InstanceVerdict(inst.name, agree=True,
                                               reason=f"non-informative (gold error: {g.error})"))
                    continue
                informative += 1
                if g.rows_affected and g.rows_affected > 0:
                    n_written += 1
                c = _snapshot_run(conn, cand_sql, tables, col_proj)
                if c.error or c.state is None:
                    per.append(InstanceVerdict(inst.name, agree=False,
                                               reason=f"candidate error: {c.error}"))
                    continue
                eq, changed = _state_equal(g.state, c.state)
                rc_match = (g.rows_affected == c.rows_affected)
                if eq:
                    agree_count += 1
                    per.append(InstanceVerdict(inst.name, agree=True,
                                               reason="post-states equal",
                                               rowcount_match=rc_match))
                else:
                    per.append(InstanceVerdict(inst.name, agree=False,
                                               reason=f"post-state diverges on {changed}",
                                               rowcount_match=rc_match,
                                               changed_tables=changed))
            finally:
                conn.close()
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()

    faithful = informative > 0 and all(iv.agree for iv in per)
    return Verdict(
        faithful=faithful,
        thoroughness=agree_count,
        n_informative=informative,
        n_written=n_written,
        per_instance=per,
        gold_error=gold_err_global if informative == 0 else None,
    )
