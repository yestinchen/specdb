"""SpecDB on SpecProgram end to end: request + candidate program -> faithful / unfaithful.

The extractor writes the contract as a SQL program in the contract grammar (one statement contract per
step); `check_program` checks each candidate against it. `--reference-contract` uses the benchmark's reference program instead.
No contract -> pairs blocked.

    python -m experiments.programs --benchmark data/benchmarks/specprogram.jsonl \\
        --extractor-url http://localhost:8003 --extractor-model qwen3.5-9b \\
        --contract-cache data/cache/contracts_specprogram_qwen9b_sql.json \\
        --out data/results/specprogram_qwen9b_sql.json --rows-out data/results/specprogram_qwen9b_sql_rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path


from common import runlog
from common.paths import load_benchmark
from specdb.check import check_program
from specdb.contracts import ir as IR
from specdb.contracts import surface as contract_format
from specdb.core.llm import chat
from specdb.core.sqltext import split_statements
from specdb.symbolic.solver import load_shape



# ------------------------------------------------------------------ request contract

def _program_system() -> str:
    """SQL-format system prompt, reworded for a statement sequence."""
    grammar = contract_format.SQL_SYSTEM.split("Use this restricted grammar", 1)[1]
    return ("You convert a natural-language data-maintenance request into a SQL PROGRAM: the "
            "data-maintenance statements that carry it out, in execution order, using ONLY the "
            "request and the schema. Output ONLY the statements, separated by semicolons: no "
            "explanation, no code fence. Write each statement in this restricted grammar" + grammar)


def extract_program(prompt: str, schema_ddl: str, db: str, url: str, model: str, timeout: float) -> list | None:
    """Program contract (one statement contract per step), or None if any step is out of grammar."""
    raw = chat(_program_system(), f"Schema:\n{schema_ddl}\n\nRequest: {prompt}\n\nSQL program:",
               temperature=0.0, max_tokens=1400, timeout=timeout, url=url, model=model)
    stmts = [x.strip().rstrip(";").strip() for x in split_statements(contract_format._strip_fence(raw or ""))]
    stmts = [x for x in stmts if x]
    if not stmts:
        return None
    out = []
    for st in stmts:
        ir, status = contract_format.parse_reply(st, "sql", db=db)
        if status != "ok":
            return None
        out.append(ir)
    return out


# Repairs for three encoding slips, each only on input that can't mean what it literally says: an assigned
# string that's exactly `<table column> <op> <number>`, a literal wrapped in its own quotes, a numeric
# string compared with a numeric column.
_ARITH_TEXT = re.compile(r"^\s*\"?([A-Za-z_][\w ]*)\"?\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*$")
_WRAPPED = re.compile(r"^(['\"`])(.*)\1$", re.S)


def repair(irs: list, shapes: dict) -> list:
    for ir in irs:
        cols = shapes.get(ir.table.lower()) or {}
        for a in getattr(ir, "assignments", None) or []:
            e = a.expr
            if e.kind != "literal" or not isinstance(e.value, str):
                continue
            m = _ARITH_TEXT.match(e.value)
            if m and m.group(1).strip().lower() in cols:
                a.expr = IR.ValueExpr("arith", column=m.group(1).strip(), op=m.group(2),
                                      value=float(m.group(3)) if "." in m.group(3) else int(m.group(3)))
                continue
            w = _WRAPPED.match(e.value)
            if w and w.group(1) not in w.group(2):
                e.value = w.group(2)
        for g in getattr(ir, "where_dnf", None) or []:
            for c in g:
                col = cols.get(c.column.lower())
                if isinstance(c.value, str) and col is not None and getattr(col, "sort", "str") in ("int", "real"):
                    try:
                        c.value = float(c.value) if "." in c.value else int(c.value)
                    except ValueError:
                        pass
    return irs


# ------------------------------------------------------------------ one pair

def verify_pair(r: dict, exec_rows: int) -> dict:
    row = {"task_id": r["task_id"], "base": r["base"], "label": r["label"], "family": r["gen_family"]}
    ext = r["_contract"]
    if ext is None:
        return {**row, "specdb": "unfaithful", "check": "no_contract"}
    contract = [contract_format.contract(d, db=r["db"]) for d in ext]
    if r["_repair"]:
        shapes = {}
        for i in contract:
            if i.table.lower() not in shapes:
                shapes[i.table.lower()] = load_shape(r["db"], i.table) or {}
        repair(contract, shapes)
    cand = r["candidate_steps"]
    v = check_program(r["db"], contract, cand, exec_rows)
    row.update(specdb=v["pred"], check=v["check"], **({"error": v["error"]} if "error" in v else {}))
    return row


def _verify_chunk(rows: list[dict], exec_rows: int) -> list[dict]:
    return [verify_pair(r, exec_rows) for r in rows]


def _score(rows: list[dict], key: str) -> dict:
    return {"FN": sum(r["label"] == "unfaithful" and r[key] == "faithful" for r in rows),
            "FP": sum(r["label"] == "faithful" and r[key] != "faithful" for r in rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description="SpecDB end to end on SpecProgram")
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--extractor-url", default="http://localhost:8003")
    ap.add_argument("--extractor-model", default="qwen3.5-9b")
    ap.add_argument("--reference-contract", action="store_true",
                    help="each request's contract is the benchmark's reference program contract")
    ap.add_argument("--contract-cache", type=Path, help="recorded extractions (JSON: request -> contract)")
    ap.add_argument("--require-cached", action="store_true", help="a cache miss is an error (no model call)")
    ap.add_argument("--exec-rows", type=int, default=200,
                    help="rows per table of the sampled copy the execution checks run on")
    ap.add_argument("--jobs", type=int, default=24, help="worker processes of the checks")
    ap.add_argument("--extract-jobs", type=int, default=12, help="concurrent extraction calls")
    ap.add_argument("--chat-timeout", type=float, default=180.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows-out", type=Path, required=True)
    ap.add_argument("--contract-sql-out", type=Path,
                    help="each request's extracted program contract as SQL ({base, raw})")
    args = ap.parse_args()
    if not args.reference_contract and args.contract_cache is None:
        ap.error("--contract-cache is required unless --reference-contract")
    run = runlog.start("programs", args, inputs=[args.benchmark])
    rows = load_benchmark(args.benchmark)
    print(f"{len(rows)} pairs / {len({r['base'] for r in rows})} requests", flush=True)

    if args.reference_contract:
        for r in rows:
            r["_contract"], r["_repair"] = r["program_ir"], False
    else:
        cache = json.loads(args.contract_cache.read_text()) if args.contract_cache.exists() else {}
        uniq = {r["prompt"]: (r["schema_ddl"], r["db"]) for r in rows}
        todo = {p: s for p, s in uniq.items() if p not in cache}
        print(f"extraction: {len(uniq)} requests, {len(todo)} to run", flush=True)
        if todo and args.require_cached:
            raise SystemExit(f"--require-cached: {len(todo)} requests have no recorded extraction")
        if todo:
            def one(item):
                p, (s, db) = item
                irs = extract_program(p, s, db, args.extractor_url, args.extractor_model, args.chat_timeout)
                return p, ([IR.to_dict(i) for i in irs] if irs else None)
            try:
                with ThreadPoolExecutor(max_workers=args.extract_jobs) as tx:
                    for i, f in enumerate(as_completed([tx.submit(one, it) for it in todo.items()]), 1):
                        p, v = f.result()          # transport failure stops the run
                        cache[p] = v
                        if i % 25 == 0 or i == len(todo):
                            print(f"  extracted [{i}/{len(todo)}]", flush=True)
            finally:                                # save progress so a rerun resumes
                args.contract_cache.parent.mkdir(parents=True, exist_ok=True)
                args.contract_cache.write_text(json.dumps(cache))
        for r in rows:
            r["_contract"], r["_repair"] = cache.get(r["prompt"]), True
    if args.contract_sql_out:
        refs = {}
        for r in rows:
            if r["base"] not in refs:
                ext = r["_contract"]
                try:
                    sql = (";\n".join(IR.render_sql(contract_format.contract(d, db=r["db"])) for d in ext) + ";"
                           if ext else None)
                except ValueError:
                    sql = None
                refs[r["base"]] = {"base": r["base"], "raw": sql}
        args.contract_sql_out.write_text("".join(json.dumps(v) + "\n" for v in refs.values()))

    chunks = [rows[i::args.jobs] for i in range(args.jobs)]
    scored: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(_verify_chunk, c, args.exec_rows) for c in chunks if c]
        for i, f in enumerate(as_completed(futs), 1):
            scored.extend(f.result())
            if i % 8 == 0 or i == len(futs):
                print(f"  verified [{i}/{len(futs)} chunks]", flush=True)
    scored.sort(key=lambda r: r["task_id"])
    report = {"benchmark": str(args.benchmark), "pairs": len(scored),
              "extractor": None if args.reference_contract else {"url": args.extractor_url, "model": args.extractor_model},
              "reference_contract": args.reference_contract,
              "results": {"specdb": _score(scored, "specdb")},
              "checks": dict(Counter(r["check"] for r in scored))}
    args.rows_out.parent.mkdir(parents=True, exist_ok=True)
    args.rows_out.write_text("".join(json.dumps(s) + "\n" for s in scored))
    args.out.write_text(json.dumps(runlog.stamp(report, run), indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("pairs", "results", "checks")}, indent=1))
    runlog.finish(run, outputs=[args.rows_out, args.out], counts={"pairs": len(scored)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
