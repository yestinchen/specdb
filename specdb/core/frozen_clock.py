"""Frozen wall clock for every SQLite connection that decides a label or a verdict.

The labeler and the execution check compare post-states from two separate runs, so anything time-dependent
(`DATETIME('NOW')` in a trigger, `date('now')` in a candidate) differs if a second ticks in between, and a
faithful write looks unfaithful. So we override `date/time/datetime/julianday/strftime` on the connection
(SQLite lets an app function shadow a built-in) to read one fixed instant for 'now'. The override calls the
real built-in on a scratch connection with 'now' swapped out, so modifiers and formats still work.

Not covered: CURRENT_TIMESTAMP / CURRENT_DATE / CURRENT_TIME are keywords and can't be overridden.
"""
from __future__ import annotations

import os
import sqlite3

# any fixed instant works; this one reproduces the published labels
FROZEN_TS = "2026-01-01 00:00:00"

_FNS = ("date", "time", "datetime", "julianday", "strftime")

# one plain connection per process runs the real built-ins
_scratch: sqlite3.Connection | None = None


def _real() -> sqlite3.Connection:
    global _scratch
    if _scratch is None:
        _scratch = sqlite3.connect(":memory:", check_same_thread=False)
    return _scratch


def _impl(name: str, ts: str):
    def fn(*args):
        a = [ts if isinstance(x, str) and x.strip().lower() == "now" else x
             for x in args]
        q = f"SELECT {name}({','.join('?' * len(a))})"
        try:
            return _real().execute(q, a).fetchone()[0]
        except sqlite3.Error:
            return None
    return fn


def freeze_clock(con: sqlite3.Connection, ts: str = FROZEN_TS) -> None:
    """Make `con`'s date/time functions read `ts` instead of the wall clock.
    `SPECDB_FREEZE_CLOCK=0` turns it off (debugging only, nothing sets it)."""
    if os.environ.get("SPECDB_FREEZE_CLOCK") == "0":
        return
    for name in _FNS:
        # deterministic=True: it really is with the clock stopped, and SQLite won't take a
        # non-deterministic function in a DEFAULT. Let a failure raise: an unfrozen clock mustn't go unnoticed.
        con.create_function(name, -1, _impl(name, ts), deterministic=True)
