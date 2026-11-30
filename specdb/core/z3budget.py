"""Deterministic step budgets for the checks' z3 queries.

A wall-clock timeout makes a verdict depend on machine load; z3's `rlimit` counts solver steps, so running
out is the same on every run. Kinds: `full` (whole-space check), `space` (a witness sub-space).
SPECDB_Z3_RLIMIT_<KIND> overrides one (0 = no step limit, backstop only). SPECDB_Z3_STATS logs every query.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import z3

# Steps only roughly track time, so we use both: 10M steps bounds the work the same way every run, the 1 s
# cap stops a slow query. Over either, the query abstains (sub-space -> next space; whole space -> execution
# decides). Only a query near the 1 s cap can flip with machine load.
RLIMITS: dict[str, int | None] = {"full": 10_000_000, "space": 10_000_000}
BACKSTOP_MS = 1000


def backstop_ms() -> int:
    """Wall-clock cap per query in ms (SPECDB_Z3_BACKSTOP_MS overrides)."""
    return int(os.environ.get("SPECDB_Z3_BACKSTOP_MS", BACKSTOP_MS))


def rlimit(kind: str) -> int | None:
    env = os.environ.get(f"SPECDB_Z3_RLIMIT_{kind.upper()}")
    if env is not None:
        return int(env) or None
    return RLIMITS.get(kind)


def _count(s: z3.Solver):
    st = s.statistics()
    return st.get_key_value("rlimit count") if "rlimit count" in st.keys() else None


def check(s: z3.Solver, kind: str):
    path = os.environ.get("SPECDB_Z3_STATS")
    if not path:
        return s.check()
    q = hashlib.sha1(s.sexpr().encode()).hexdigest()[:16]
    before = _count(s)
    t0 = time.perf_counter()
    r = s.check()
    ms = (time.perf_counter() - t0) * 1000
    after = _count(s)
    used = after - before if after is not None and before is not None else None   # the counter is per context
    reason = s.reason_unknown() if r == z3.unknown else None
    if os.environ.get("SPECDB_Z3_DUMP"):          # debugging: dump the query text too
        with open(f"{path}.{os.getpid()}.smt", "a") as fh:
            fh.write(f";; ==== {q}\n{s.sexpr()}\n")
    with open(f"{path}.{os.getpid()}", "a") as fh:
        fh.write(json.dumps({"kind": kind, "res": str(r), "ms": round(ms, 2), "rlimit": used,
                             "q": q, "why": reason}) + "\n")
    return r
