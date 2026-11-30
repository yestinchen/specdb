"""The five-part contract the benchmarks store.

  target       table(s) to change
  selector     the intended WHERE, as DNF groups
  effect       UPDATE: column -> value; DELETE: {}; INSERT: the rows
  frame        columns that must not change (all of them for DELETE / INSERT)
  cardinality  at_most_1 | any; INSERT: exactly_N (N rows)
  op           update | delete | insert

`from_ir` / `ir_from_contract` convert to and from the IR.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from specdb.contracts.ir import (
    UpdateIR, DeleteIR, InsertIR, from_dict,
    _render_selector, _value_expr_to_dict, _cond_to_dict, _subquery_to_dict,
    _insert_columns,
)


# ----------------------------------------------------------------- schema probe


@dataclass
class TableShape:
    columns: list[str]            # declared order, original case
    pk: list[str]                 # primary-key columns (original case)


def table_shape(db: Path | str, table: str) -> TableShape | None:
    """Columns + PK of `table` via PRAGMA (schema only, so cheap even on big BIRD files).
    None if there's no such table."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute(f'PRAGMA table_info("{table}")').fetchall()
    finally:
        con.close()
    if not rows:
        return None
    # (cid, name, type, notnull, dflt_value, pk)
    cols = [r[1] for r in rows]
    pk = [r[1] for r in sorted((r for r in rows if r[5]), key=lambda r: r[5])]
    return TableShape(columns=cols, pk=pk)


# --------------------------------------------------------------- the contract


@dataclass
class Contract:
    target: str
    selector: list[dict[str, Any]]           # flattened conds (all groups), for column checks
    effect: Any                              # UPDATE: col->value; DELETE: {}; INSERT: {"rows": [...]}
    frame: list[str]                         # columns guaranteed unchanged
    cardinality: str                         # at_most_1 | any | exactly_N (or whatever the caller passes)
    selector_dnf: list[list[dict[str, Any]]] = field(default_factory=list)
    subquery: dict[str, Any] | None = None
    side_effects: list[str] = field(default_factory=list)
    op: str = "update"
    selector_sql: str = ""                   # rendered predicate, for human review

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "target": self.target,
            "selector": self.selector,
            "selector_dnf": self.selector_dnf,
            "subquery": self.subquery,
            "selector_sql": self.selector_sql,
            "effect": self.effect,
            "frame": self.frame,
            "cardinality": self.cardinality,
            "side_effects": self.side_effects,
        }


def _all_groups(ir: UpdateIR | DeleteIR) -> list[list]:
    return [g for g in ir.where_dnf if g]


def _cardinality(ir: UpdateIR | DeleteIR, shape: TableShape | None) -> str:
    """at_most_1 if every OR group has an equality on a single-column PK, else any."""
    if shape and len(shape.pk) == 1:
        pk = shape.pk[0].lower()
        groups = _all_groups(ir)
        if groups and all(
            any(c.column.lower() == pk and c.op == "=" for c in g) for g in groups
        ):
            return "at_most_1"
    return "any"


def _effect_value(expr) -> Any:
    """A bare literal stays as is; arith / column copy becomes its expr dict."""
    return expr.value if expr.kind == "literal" else _value_expr_to_dict(expr)


def _selector_parts(ir: UpdateIR | DeleteIR):
    dnf = [[_cond_to_dict(c) for c in g] for g in ir.where_dnf]
    flat = [cd for g in dnf for cd in g]
    sub = _subquery_to_dict(ir.subquery) if ir.subquery is not None else None
    sql = _render_selector(ir.where_dnf, ir.subquery, ir.table)
    return flat, dnf, sub, sql


def from_ir(ir: UpdateIR | DeleteIR | InsertIR, db: Path | str | None = None,
            cardinality: str | None = None) -> Contract:
    """Five-part contract from an IR. `frame` needs all the table's columns: read from `db` if
    given, else guessed from the columns the statement names. `cardinality` overrides the inferred bound."""
    shape = table_shape(db, ir.table) if db else None

    if isinstance(ir, InsertIR):
        card = cardinality or f"exactly_{len(ir.rows)}"
        touched = _insert_columns(ir.rows)
        all_cols = shape.columns if shape else touched
        # frame = columns the INSERT doesn't name
        frame = [c for c in all_cols if c.lower() not in {t.lower() for t in touched}]
        return Contract(
            target=ir.table, selector=[], effect={"rows": [dict(r) for r in ir.rows]},
            frame=frame, cardinality=card, op="insert", selector_sql="",
        )

    flat, dnf, sub, sql = _selector_parts(ir)

    if isinstance(ir, DeleteIR):
        card = cardinality or _cardinality(ir, shape)
        all_cols = shape.columns if shape else list(dict.fromkeys(c["column"] for c in flat))
        return Contract(
            target=ir.table, selector=flat, effect={}, frame=list(all_cols),
            cardinality=card, selector_dnf=dnf, subquery=sub, op="delete",
            selector_sql=sql,
        )

    # UpdateIR
    effect = {a.column: _effect_value(a.expr) for a in ir.assignments}
    effect_lower = {k.lower() for k in effect}
    if shape:
        all_cols = shape.columns
    else:
        touched = list(effect) + [c["column"] for c in flat]
        all_cols = list(dict.fromkeys(touched))
    frame = [c for c in all_cols if c.lower() not in effect_lower]
    card = cardinality or _cardinality(ir, shape)
    return Contract(
        target=ir.table, selector=flat, effect=effect, frame=frame,
        cardinality=card, selector_dnf=dnf, subquery=sub, op="update",
        selector_sql=sql,
    )


def ir_from_contract(c: dict[str, Any]) -> UpdateIR | DeleteIR | InsertIR | None:
    """The IR a stored contract came from (inverse of `from_ir(...).to_dict()`). The benchmark
    stores the contract, not the gold IR, so this is how the reference contract gets read back.
    None if malformed (callers record contract_unrenderable)."""
    if not isinstance(c, dict) or not c.get("target"):
        return None
    op = str(c.get("op", "update")).lower().strip()
    d: dict[str, Any] = {
        "op": op,
        "table": c["target"],
        "where_dnf": c.get("selector_dnf") or [],
        "subquery": c.get("subquery"),
    }
    try:
        if op == "insert":
            d["rows"] = (c.get("effect") or {}).get("rows") or []
        elif op == "update":
            assigns = []
            for col, v in (c.get("effect") or {}).items():
                if isinstance(v, dict) and "kind" in v:
                    assigns.append({"column": col, "expr": v})
                else:
                    assigns.append({"column": col, "value": v})
            d["assignments"] = assigns
        return from_dict(d)
    except ValueError:   # malformed IR
        return None


# --------------------------------------------------------------- well-formedness


