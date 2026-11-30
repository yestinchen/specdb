"""Run SQL on a scratch copy of a database (RAM by default; SPECDB_SCRATCH overrides).

Copy, apply the dialect's execution setup (FKs on), freeze the clock, set the opcode budget, run, commit,
snapshot. A `sqlite3.Error` (incl. the budget's `interrupted`) is a data outcome: the result carries the
message instead of a snapshot.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from specdb.core.frozen_clock import freeze_clock

# VM steps one program may take: an unbudgeted cross join on a big table can pin a worker for hours
OPCODE_BUDGET = 200_000_000
_TICK = 1000


def scratch_dir() -> str:
    return os.environ.get("SPECDB_SCRATCH", "/dev/shm")


@contextmanager
def scratch_copy(db: Path | str) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(dir=scratch_dir()) as td:
        w = Path(td) / "w.sqlite"
        shutil.copy(db, w)
        yield w


def guard(con: sqlite3.Connection, budget: int = OPCODE_BUDGET) -> None:
    """Frozen clock and opcode budget on a connection that decides a label."""
    freeze_clock(con)
    left = [budget // _TICK]

    def tick():
        left[0] -= 1
        return 1 if left[0] <= 0 else 0
    con.set_progress_handler(tick, _TICK)


@dataclass
class Run:
    state: Any = None          # snapshot(con) after the program, None on error
    error: str | None = None   # the sqlite3.Error message when a statement raised


def run_program(db: Path | str, steps: list[str], snapshot: Callable[[sqlite3.Connection], Any],
                budget: int = OPCODE_BUDGET) -> Run:
    # `with con` only commits; close before the scratch file is deleted, or workers hold on to deleted
    # files until GC and fill up the RAM scratch
    with scratch_copy(db) as w, closing(sqlite3.connect(w)) as con, con:
        from specdb.dialect.base import resolve
        resolve(None, db).configure_execution(con)
        guard(con, budget)
        try:
            for s in steps:
                con.execute(s)
            con.commit()
            # in the try: a snapshot hitting the budget (or a table the program dropped) is the program's error
            return Run(state=snapshot(con))
        except sqlite3.Error as e:
            return Run(error=str(e))
