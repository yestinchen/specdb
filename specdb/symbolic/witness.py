"""Only trust a bounded-check witness the DBMS could actually store.

The model can be looser than storage: a DATE column may hold any text, but SQLite's affinity stores '1.0'
as a number, so that witness is a state no DB has. `unrealizable` asks the dialect which values would land
in another class; bounded.py (`_realizable`) blocks them and re-solves a few rounds, abstaining if
nothing realizable turns up. UNSAT proofs are unaffected: they cover the full space."""
from __future__ import annotations

import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import z3

REFINE_ROUNDS = 3
_RAT = re.compile(r"^(-?\d+)/(\d+)$")


def _present(model, r) -> bool:
    return z3.is_true(model.eval(r.present, model_completion=True))


def unrealizable(env, model) -> list[tuple]:
    """[(BRow, column)] whose witness value the DBMS would store in another class."""
    bad = []
    for tab, rows in env.tables.items():
        present = [r for r in rows if _present(model, r)]
        if not present:
            continue
        vals = []
        for r in present:
            row = {}
            for lc in r.shape:
                if z3.is_true(model.eval(r.null[lc], model_completion=True)):
                    row[lc] = (None, "null")
                else:
                    row[lc] = env.dialect.witness_value(model.eval(r.val[lc], model_completion=True))
            vals.append((r, row))
        bad += env.dialect.storage_mismatches(env.meta[tab], vals)
    return bad


def block(model, bad) -> z3.BoolRef:
    """Exclude exactly the unrealizable values of this model (row present, value as modeled)."""
    return z3.And(*[z3.Not(z3.And(r.present, z3.Not(r.null[lc]),
                                  r.val[lc] == model.eval(r.val[lc], model_completion=True)))
                    for r, lc in bad])


# ------------------------------------------------------------------ executed witnesses

def value(v):
    """A witness value as the dialect rendered it -> a Python value for an INSERT."""
    if v is None or not isinstance(v, str):
        return v
    if len(v) >= 2 and v[0] == v[-1] == '"':
        return re.sub(r"\\u\{([0-9a-fA-F]+)\}", lambda m: chr(int(m.group(1), 16)), v[1:-1])
    m = _RAT.match(v)
    if m:
        return int(m.group(1)) / int(m.group(2))
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    return v


def rows_by_table(witness: dict, table: str) -> dict:
    """A witness as {table: [row, ...]}: the row-local check gives one row of its target table."""
    if witness and all(isinstance(x, list) for x in witness.values()):
        return witness
    return {table: [witness]}


def instance(db, witness: dict, dest: Path) -> bool:
    """A database with the schema of `db` (tables, indexes, triggers, views) holding only the witness rows
    (plus one minimal parent row per missing foreign key); False when the rows cannot form a database the
    schema admits. Built from the DDL, never by copying the stored database (a copy of a large
    database per witness filled the RAM scratch). Column names are matched by lower case; a `rowid` entry
    sets the rowid of a table without an INTEGER PRIMARY KEY."""
    q = lambda s: '"' + s.replace('"', '""') + '"'  # noqa: E731
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as src:
        ddl = [r[0] for r in src.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND "
                                         "name NOT LIKE 'sqlite_%' ORDER BY type = 'table' DESC, rowid")]
    if dest.exists():
        dest.unlink()
    with closing(sqlite3.connect(dest)) as con:
        con.execute("PRAGMA foreign_keys = OFF")
        try:
            for sql in ddl:
                con.execute(sql)
        except sqlite3.Error:       # a schema SQLite cannot rebuild (e.g. a view on a missing table)
            return False
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                            "AND name NOT LIKE 'sqlite_%'")]
        lower = {t.lower(): t for t in tables}
        try:
            for t, rows in witness.items():
                real = lower.get(t.lower())
                if real is None:
                    return False
                cols = {c[1].lower(): c[1] for c in con.execute(f"PRAGMA table_info({q(real)})")}
                for row in rows:
                    items = [(cols[k.lower()], value(v)) for k, v in row.items() if k.lower() in cols]
                    rowid = row.get("rowid")
                    extra = rowid is not None and "rowid" not in cols
                    names = [q(c) for c, _ in items] + (["rowid"] if extra else [])
                    vals = [v for _, v in items] + ([int(rowid)] if extra else [])
                    con.execute(f"INSERT INTO {q(real)} ({', '.join(names)}) VALUES ({', '.join('?' * len(vals))})", vals)
            for _ in range(3):      # parents of the witness rows' foreign keys: one minimal row per missing key
                viol = con.execute("PRAGMA foreign_key_check").fetchall()
                if not viol:
                    break
                for child, rowid, parent, fkid in viol:
                    fk = [r for r in con.execute(f"PRAGMA foreign_key_list({q(child)})") if r[0] == fkid]
                    keyvals = con.execute(f"SELECT {', '.join(q(r[3]) for r in fk)} FROM {q(child)} WHERE rowid = ?",
                                          (rowid,)).fetchone()
                    pcols = [r[4] for r in fk]
                    if any(p is None for p in pcols):
                        pcols = [c[1] for c in con.execute(f"PRAGMA table_info({q(parent)})") if c[5]]
                    fill = {}
                    for c in con.execute(f"PRAGMA table_info({q(parent)})"):
                        if c[3] and c[4] is None and c[1] not in pcols:      # NOT NULL without default
                            fill[c[1]] = 0 if "INT" in (c[2] or "").upper() or "REAL" in (c[2] or "").upper() else ""
                    names = [q(c) for c in pcols] + [q(c) for c in fill]
                    vals = list(keyvals) + list(fill.values())
                    con.execute(f"INSERT OR IGNORE INTO {q(parent)} ({', '.join(names)}) "
                                f"VALUES ({', '.join('?' * len(vals))})", vals)
            if con.execute("PRAGMA foreign_key_check").fetchall():
                return False
            if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                return False
            con.commit()
        except sqlite3.Error:
            return False
    return True


def confirm(db, witness: dict, contract_sql: str, cand_sql: str) -> str:
    """Execute the contract SQL and the candidate on the witness database (foreign keys on):
    "separates" (the final states differ, or the candidate fails where the contract runs),
    "agrees", "inadmissible" (no admissible database holds the rows), "cannot_run" (the contract
    itself fails on the witness, or the schema cannot be checked)."""
    return confirm_program(db, witness, [contract_sql], [cand_sql], fk=True)


def confirm_program(db, witness: dict, contract_steps: list[str], candidate_steps: list[str], fk: bool) -> str:
    """Replay both ordered programs on separate copies of the same admissible witness."""
    from specdb.core.sqlrun import scratch_dir
    from specdb.execution.engine import _state_equal
    from specdb.execution.program_oracle import run_program
    with tempfile.TemporaryDirectory(dir=scratch_dir()) as td:
        inst = Path(td) / "w.sqlite"
        if not instance(db, witness, inst):
            return "inadmissible"
        try:
            g = run_program(inst, contract_steps, None, fk=fk)
            if g.error or g.state is None:
                return "cannot_run"
            c = run_program(inst, candidate_steps, None, fk=fk)
        except sqlite3.Error:
            return "cannot_run"
        if c.error:
            return "separates"
        eq, _ = _state_equal(g.state, c.state)
        return "agrees" if eq else "separates"
