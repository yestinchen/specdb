"""Support check: one call to the extractor's model asks if the request supports each part of the
contract and if the contract covers everything asked. Flagged if any part is unsupported, the contract is
incomplete, or the reply is unreadable.

Parts (`contract_parts`): op+table, each assignment, each condition, the connector, INSERT cells,
subquery. Prompt has the request, schema names, linked db values + target-table samples, `describe()`
of the contract, and the numbered parts.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from specdb.contracts.value_link import link_values
from specdb.core.llm import chat, extract_json
from specdb.core.schema import schema_digest

SYSTEM = """You audit one mechanical database operation extracted from a user's
request. You get the REQUEST, the schema, optional DB EVIDENCE (values from the
database linked to the request), a DESCRIPTION of the whole operation, and a
numbered list of ATOMS asserted by the extracted operation (target, written values,
row conditions, how conditions combine). Answer two questions.

(1) For each atom decide whether the request (or an explicit DB/schema link of a
request phrase) actually asks for it. Mark supported=false ONLY when the request
states something genuinely different or never mentions the atom's value/condition
at all (a hallucinated or altered atom). Formatting, casing, synonyms, and
DB-linked forms of a stated value are supported.

(2) Decide whether the description carries out everything the request asks for --
every condition on which rows are affected and every value written. Synonyms,
casing, and formatting differences are fine. Answer complete=false if the
description leaves out any condition or change the request states, or affects a
broader or narrower set of rows than the request asks for.

Output {"atoms":[{"id","supported"}], "complete": true|false}."""

SCHEMA = {
    "type": "object",
    "properties": {"atoms": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "supported": {"type": "boolean"}},
        "required": ["id", "supported"], "additionalProperties": False}},
        "complete": {"type": "boolean"}},
    "required": ["atoms", "complete"], "additionalProperties": False,
}


# ------------------------------------------------------------------ description

_OPWORD = {"=": "equals", "==": "equals", "!=": "does not equal", "<>": "does not equal",
           "<": "is less than", "<=": "is at most", ">": "is greater than", ">=": "is at least",
           "like": "matches the pattern", "not like": "does not match the pattern", "in": "is one of",
           "not in": "is not one of", "is": "is", "is not": "is not"}
_ARITHWORD = {"*": "multiplied by", "+": "plus", "-": "minus", "/": "divided by"}


def _fmt(v: Any) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return f'"{v}"'


def _atom(a: dict) -> str:
    op = (a.get("op") or "=").lower()
    col = a.get("column")
    if op in ("is null", "is not null"):
        return f'column "{col}" {op}'
    return f'column "{col}" {_OPWORD.get(op, op)} {_fmt(a.get("value"))}'


def _rhs(a: dict) -> str:
    expr = a.get("expr")
    if isinstance(expr, dict):
        kind = expr.get("kind")
        if kind == "column":
            return f'the value of column "{expr.get("column")}"'
        if kind == "arith":
            opw = _ARITHWORD.get(expr.get("op"), str(expr.get("op")))
            return f'column "{expr.get("column")}" {opw} {_fmt(expr.get("value"))}'
        if kind == "literal":
            return _fmt(expr.get("value"))
        return f"a computed {kind} expression"
    return _fmt(a.get("value"))


def _where(dnf: Any) -> str:
    groups = [g for g in (dnf or []) if g]
    if not groups:
        return ""
    texts = [" and ".join(_atom(a) for a in g) for g in groups]
    return texts[0] if len(groups) == 1 else " or ".join(f"({t})" for t in texts)


def describe(ir: dict) -> str:
    """Plain-English description of a contract dict."""
    op = (ir.get("op") or "").lower()
    table = ir.get("table")
    if op == "update":
        sets = ", ".join(f'set column "{a.get("column")}" to {_rhs(a)}' for a in ir.get("assignments") or [])
        w = _where(ir.get("where_dnf"))
        return f'In table "{table}", {sets or "make no change"}{f" for rows where {w}" if w else " for every row"}.'
    if op == "delete":
        w = _where(ir.get("where_dnf"))
        return f'From table "{table}", delete rows where {w}.' if w else f'Delete every row from table "{table}".'
    if op == "insert":
        descs = ["a row with " + ", ".join(f'"{c}" = {_fmt(v)}' for c, v in row.items())
                 for row in ir.get("rows") or []]
        return f'Into table "{table}", insert {"; ".join(descs) if descs else "a row"}.'
    return f"Operation {op} on table {table}."


# ------------------------------------------------------------------ parts

def _ident(value: Any) -> str | None:
    return str(value).casefold() if value is not None else None


def _stable(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _number(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    f = float(value)
    if not math.isfinite(f):
        return repr(f)
    return int(f) if f.is_integer() else f


def _canon_value(value: Any, op: str | None = None) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _number(value)
    if isinstance(value, list):
        vals = [_canon_value(v) for v in value]
        return tuple(sorted(vals, key=_stable)) if op == "in" else tuple(vals)
    if isinstance(value, dict):
        out = []
        for key, item in sorted(value.items()):
            if key in {"table", "sub_table", "column", "sub_column"}:
                item = _ident(item)
            elif key in {"sub_where", "where", "where_dnf"}:
                item = _canon_nested(item)
            else:
                item = _canon_value(item)
            out.append((key, item))
        return tuple(out)
    return value


def _canon_nested(value: Any) -> Any:
    if not isinstance(value, list):
        return _canon_value(value)
    if value and all(isinstance(x, dict) for x in value):
        return tuple(sorted((_canon_cond(x) for x in value), key=_stable))
    return tuple(_canon_nested(x) for x in value)


def _canon_cond(cond: dict) -> tuple:
    op = str(cond.get("op") or "=").strip().casefold()
    op = "!=" if op == "<>" else op
    return (_ident(cond.get("column")), op, _canon_value(cond.get("value"), op))


def contract_parts(ext: dict) -> list[dict]:
    """Parts of a contract dict, each with a stable path."""
    parts = [{"claim_type": "op_table", "path": "op_table", "text": f'{ext.get("op")} on table {ext.get("table")}'}]
    if str(ext.get("op", "")).casefold() == "insert":
        rows = ext.get("rows") or []
        if len(rows) == 1:
            for col, val in sorted(rows[0].items()):
                parts.append({"claim_type": "insert_cell", "path": f"row[{_ident(col)}]", "column": col,
                              "value": val, "text": f'insert {val!r} into column {col}'})
        elif rows:
            parts.append({"claim_type": "insert_cell", "path": "rows", "text": f"insert {len(rows)} rows"})
        return parts
    for a in ext.get("assignments") or []:
        col = a.get("column")
        val = a.get("expr") if isinstance(a.get("expr"), dict) else a.get("value")
        parts.append({"claim_type": "assignment", "path": f"assign[{_ident(col)}]", "column": col, "value": val,
                      "text": f'set column {col} to {val!r}'})
    groups = [g for g in (ext.get("where_dnf") or []) if g]
    n_atoms = 0
    for gi, group in enumerate(groups):
        for ci, cond in enumerate(group):
            n_atoms += 1
            parts.append({"claim_type": "filter_atom", "path": f"where_dnf[{gi}][{ci}]",
                          "canon": list(_canon_cond(cond)), "column": cond.get("column"),
                          "op": cond.get("op", "="), "value": cond.get("value"),
                          "text": f'only rows where {cond.get("column")} {cond.get("op", "=")} {cond.get("value")!r}'})
    if n_atoms >= 2 or len(groups) >= 2:
        parts.append({"claim_type": "connector", "path": "connector", "value": "or" if len(groups) >= 2 else "and",
                      "text": f'conditions combined with {"OR" if len(groups) >= 2 else "AND"}'})
    if ext.get("subquery") is not None:
        parts.append({"claim_type": "subquery", "path": "subquery", "text": "scope uses a subquery"})
    return parts


# ------------------------------------------------------------------ database evidence

def db_evidence(db: str, table: str | None, nl: str) -> dict:
    """Db values linked to the request + target table columns with sample values."""
    ev: dict[str, Any] = {"columns": [], "samples": {}, "value_links": link_values(nl, db, extended=True) or ""}
    if not table:
        return ev
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        info = list(con.execute(f'PRAGMA table_info("{table}")'))
        ev["columns"] = [f"{r[1]}:{r[2] or '?'}{' pk' if r[5] else ''}" for r in info]
        for r in info[:10]:
            try:
                ev["samples"][r[1]] = [str(v[0])[:40] for v in con.execute(
                    f'SELECT DISTINCT "{r[1]}" FROM "{table}" LIMIT 5')]
            except sqlite3.Error:
                continue
    except sqlite3.Error:      # `table` comes from the model, may not exist
        pass
    finally:
        con.close()
    return ev


# ------------------------------------------------------------------ check

def support_check(request_id: str, nl: str, db: str, ext: dict, *, url: str, model: str, timeout: float,
                  cache: dict, cache_fh, require_cached: bool = False) -> tuple[bool, float, str]:
    """(flagged, score, status) for one request + contract dict. `score` = share of parts (plus whole-request
    completeness) not flagged. `require_cached`: no recorded reply -> error."""
    parts = contract_parts(ext)
    desc = describe(ext)
    key = (f"{request_id}::db::" +
           hashlib.sha1(json.dumps([nl, desc, parts], sort_keys=True, default=str).encode()).hexdigest()[:12] + "::one")
    rep = cache.get(key)
    if rep is not None and (rep.get("support") is None or rep.get("whole_coverage") is None):
        rep = None                                    # recorded failure: ask again
    if rep is None:
        if require_cached:
            raise SystemExit(f"--require-cached: no recorded support-check reply for {request_id}")
        ev = db_evidence(db, ext.get("table"), nl)
        evidence = []
        if ev.get("value_links"):
            evidence.append("DB EVIDENCE (linked values):\n" + ev["value_links"])
        if ev.get("samples"):
            evidence.append("DB EVIDENCE (sample values): " + json.dumps(ev["samples"], default=str)[:1200])
        listing = "\n".join(f"{i}. {p['text']}" for i, p in enumerate(parts))
        user = (f"REQUEST: {nl}\nSchema: {schema_digest(Path(db), sample_rows=0)}\n"
                f"{chr(10).join(evidence) + chr(10) if evidence else ''}DESCRIPTION: {desc}\n"
                f"ATOMS:\n{listing}\nReturn atoms for ids 0..{len(parts) - 1}.")
        obj = extract_json(chat(SYSTEM, user, temperature=0.0, max_tokens=1000, timeout=timeout, url=url,
                                model=model, json_schema=SCHEMA))
        rep = {"support": None, "coverage": None, "whole_coverage": None}
        if isinstance(obj, dict):
            rep["support"] = obj.get("atoms")
            rep["whole_coverage"] = {"complete": obj["complete"]} if "complete" in obj else None
        cache[key] = rep
        if cache_fh is not None:
            cache_fh.write(json.dumps({"key": key, "rep": rep}) + "\n")
            cache_fh.flush()
    status = "ok" if rep["support"] is not None and rep.get("whole_coverage") is not None else "incomplete"
    # flags by path; parts sharing a path (two assignments to one column) share the last flag
    supported = {r["id"]: r for r in rep["support"] or [] if isinstance(r, dict)}
    flags = {"coverage": not (rep.get("whole_coverage") or {}).get("complete", True)}
    for i, p in enumerate(parts):
        flags[p["path"]] = not supported.get(i, {}).get("supported", True)
    paths = [p["path"] for p in parts] + ["coverage"]
    score = 1.0 - sum(flags[p] for p in paths) / len(paths)
    return score < 1 or status != "ok", score, status
